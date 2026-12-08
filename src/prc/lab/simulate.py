"""Twelve review rounds for one design on one world.

Every design sees the same plans in the same order: an initial labelled set of style-A plans, a
validation set, then rounds of submissions. From the shift round on, half of the submissions come
from a new submitter who draws in style B. Plans a design routes go to a reviewer, who returns the
true verdict; a random share of automatic decisions is audited the same way. Learning designs then
spend a fixed budget of reviewer minutes on component labels and retrain.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch

from ..credit.shapley import blame
from ..measure.facts import _clear_dims, match_doors, match_rooms
from ..perception.models import (
    TagReader,
    UNet,
    VerdictNet,
    crop,
    predict_verdicts,
    setup_torch,
    train_reader,
    train_segmenter,
    train_verdicts,
)
from ..pipeline import COMPONENTS, Calibration, Models, analyse, segment_plans
from ..rules.engine import evaluate
from ..world.plans import ROOT, TYPES, Plan, load_config, make_plan

CACHE = ROOT / ".cache"


def load_lab() -> dict:
    return json.loads((ROOT / "configs" / "lab.json").read_text())


@dataclass(frozen=True)
class DesignConfig:
    name: str
    kind: str  # human | composite | end_to_end
    learn: str = "none"  # none | credit | uniform | segmenter | verdicts
    style_gate: bool = True
    route_uncertainty: bool = True
    notes: str = ""


@dataclass
class World:
    seed: int
    labelled: list[Plan]
    validation: list[Plan]
    rounds: list[list[Plan]]
    shift_round: int


def make_world(seed: int) -> World:
    cfg = load_config()
    rng = np.random.default_rng(seed)
    labelled = [make_plan(rng, "A", cfg) for _ in range(cfg["initial_labelled"])]
    validation = [make_plan(rng, "A", cfg) for _ in range(cfg["validation"])]
    rounds = []
    for r in range(1, cfg["rounds"] + 1):
        share = cfg["shift"]["style_b_share"] if r >= cfg["shift"]["round"] else 0.0
        rounds.append([make_plan(rng, "B" if rng.random() < share else "A", cfg) for _ in range(cfg["plans_per_round"])])
    return World(seed, labelled, validation, rounds, cfg["shift"]["round"])


# ---------------------------------------------------------------- labels a reviewer can supply


def tag_examples(plan: Plan) -> tuple[list[np.ndarray], list[int]]:
    crops, labels = [], []
    for r in plan.rooms:
        y, x = r["tag_px"]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                crops.append(crop(plan.image, (y + dy, x + dx)))
                labels.append(TYPES.index(r["type"]))
    return crops, labels


def door_records(plan: Plan, layout) -> list[tuple[float, float]]:
    """(pixels, true metres) for door openings the layout found."""
    out = []
    for d, k in zip(layout.doors, match_doors(layout, plan), strict=True):
        if k >= 0:
            out.append((float(d["extent_px"]), plan.doors[k]["width"]))
    return out


def measurement_records(plan: Plan, layout) -> list[tuple[float, float]]:
    """(pixels, true metres) for clear widths and depths of rooms the layout found correctly."""
    out = []
    for i, (k, iou) in enumerate(match_rooms(layout, plan)):
        if k < 0 or iou < 0.8:
            continue
        w, d = _clear_dims(layout.rooms_px[i])
        r = plan.rooms[k]
        out += [(float(w), r["x1"] - r["x0"]), (float(d), r["y1"] - r["y0"])]
    return out


# ---------------------------------------------------------------- initial models (cached per seed)


def _cache_key(seed: int) -> str:
    h = hashlib.sha256()
    for name in ("world.json", "code.json"):
        h.update((ROOT / "configs" / name).read_bytes())
    tr = load_lab()["training"]
    h.update(json.dumps({k: tr[k] for k in ("segmenter_epochs", "reader_epochs", "verdict_epochs")}, sort_keys=True).encode())
    h.update((ROOT / "src" / "prc" / "perception" / "models.py").read_bytes())
    h.update((ROOT / "src" / "prc" / "world" / "plans.py").read_bytes())
    return f"{seed}-{h.hexdigest()[:12]}"


def initial_models(w: World) -> dict:
    """Segmenter, reader and end-to-end model trained on the initial labelled set. Cached, because
    every design starts from the same ones."""
    setup_torch()
    path = CACHE / f"initial-{_cache_key(w.seed)}.pt"
    tr = load_lab()["training"]
    if path.exists():
        return torch.load(path, weights_only=True)
    imgs = np.stack([p.image for p in w.labelled])
    seg = train_segmenter(imgs, np.stack([p.mask for p in w.labelled]), w.seed, tr["segmenter_epochs"])
    crops, labels = zip(*[tag_examples(p) for p in w.labelled], strict=True)
    reader = train_reader(np.stack(sum(crops, [])), np.array(sum(labels, [])), w.seed, tr["reader_epochs"])
    passed = np.array([evaluate(p.facts).passed for p in w.labelled])
    vnet = train_verdicts(imgs, passed, w.seed, tr["verdict_epochs"])
    state = {"seg": seg.state_dict(), "read": reader.state_dict(), "e2e": vnet.state_dict()}
    CACHE.mkdir(exist_ok=True)
    tmp = path.with_suffix(f".{w.seed}.tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    return state


def load_models(state: dict, n_rules: int) -> tuple[UNet, TagReader, VerdictNet]:
    seg, reader, vnet = UNet(), TagReader(), VerdictNet(n_rules)
    seg.load_state_dict(state["seg"])
    reader.load_state_dict(state["read"])
    vnet.load_state_dict(state["e2e"])
    for m in (seg, reader, vnet):
        m.eval()
    return seg, reader, vnet


# ---------------------------------------------------------------- one design


def _min_margin(margins) -> float:
    return float(np.min(np.abs(margins)))


def _mean(xs) -> float | None:
    return float(np.mean(xs)) if len(xs) else None


def _unsure(a, d: DesignConfig, u: float, rmin: float) -> bool:
    return d.route_uncertainty and (a.seg_uncertain > u or a.read_conf < rmin or a.orphans > 0)


def _conformal(recent: list[tuple[float, float]], q: float, n_min: int) -> tuple[float, float] | None:
    """Uncertainty thresholds from reviewed plans of one style that the pipeline got right: route a
    new plan when it is less certain than all but (1 - q) of those."""
    if len(recent) < n_min:
        return None
    u, r = np.asarray(recent[-200:]).T
    return float(np.quantile(u, q)), float(np.quantile(r, 1 - q))


def run(w: World, d: DesignConfig, seed: int) -> dict:
    setup_torch()
    lab = load_lab()
    rows: list[dict] = []
    series: list[dict] = []
    if d.kind == "human":
        for r, plans in enumerate(w.rounds, 1):
            for p in plans:
                t = evaluate(p.facts).compliant
                rows.append({"round": r, "style": p.style, "routed": True, "audited": False, "correct": None,
                             "truth": t, "decision": t, "reason": "human", "auto_ok": None, "no_route_fa": False})  # fmt: skip
        return {"rows": rows, "series": series, "label_minutes": 0.0, "credit": []}

    n_rules = len(evaluate(w.labelled[0].facts).passed)
    seg, reader, vnet = load_models(initial_models(w), n_rules)
    cal = Calibration(load_config()["nominal_m_per_px"])
    models = Models(seg, reader, cal)
    rt, gate, costs, tr = lab["routing"], lab["style_gate"], lab["label_minutes"], lab["training"]
    rng = np.random.default_rng(seed * 7919 + 17)

    seg_pool = [(p.image, p.mask, p.style) for p in w.labelled]
    tag_pool: list[tuple[np.ndarray, int]] = []
    for p in w.labelled:
        c, lbl = tag_examples(p)
        tag_pool += list(zip(c, lbl, strict=True))
    verdict_pool = [(p.image, np.array(evaluate(p.facts).passed)) for p in w.labelled]
    golden: list[Plan] = list(w.labelled)  # plans with reviewer-supplied measurements

    def recalibrate() -> None:
        """Measurement records from the golden plans, read with the current segmenter: when the
        segmenter changes, the pixels it hands the measurer change, so the calibration is redone."""
        cal.records.clear()
        cal.door_records.clear()
        pg = segment_plans(models, golden)
        for i, p in enumerate(golden):
            lay = analyse(p, models, pg[i]).layout
            cal.records.setdefault(p.style, []).extend(measurement_records(p, lay))
            cal.door_records.setdefault(p.style, []).extend(door_records(p, lay))
        cal.scale.clear()
        cal.offset.clear()
        cal.door.clear()
        cal.fit()

    recalibrate()

    # routing thresholds from the validation set: the loosest margin with no false approval
    u = rmin = 0.0
    if d.kind == "composite":
        pv = segment_plans(models, w.validation)
        va = [analyse(p, models, pv[i]) for i, p in enumerate(w.validation)]
        vt = [evaluate(p.facts) for p in w.validation]
        u = float(np.quantile([a.seg_uncertain for a in va], rt["uncertain_q"]))
        rmin = float(np.quantile([a.read_conf for a in va], rt["read_q"]))
        k = rt["k_grid"][-1]
        for kk in rt["k_grid"]:
            fa = sum(
                1
                for a, t in zip(va, vt, strict=True)
                if not _unsure(a, d, u, rmin) and _min_margin(a.verdict.margin) >= kk and a.verdict.compliant and not t.compliant
            )
            if fa == 0:
                k = kk
                break
        val_acc = float(np.mean([a.verdict.passed == t.passed for a, t in zip(va, vt, strict=True)]))
    else:
        pvv = predict_verdicts(vnet, np.stack([p.image for p in w.validation]))
        vt_arr = np.array([evaluate(p.facts).passed for p in w.validation])
        k = rt["e2e_grid"][-1]
        for kk in rt["e2e_grid"]:
            auto = np.all(np.abs(pvv - 0.5) >= kk, 1)
            if not np.any(auto & np.all(pvv > 0.5, 1) & ~np.all(vt_arr, 1)):
                k = kk
                break
        val_acc = float(np.mean(np.all((pvv > 0.5) == vt_arr, 1)))
    k0, k_cap = k, (rt["k_max"] if d.kind == "composite" else 0.49)
    step = rt["k_step"] if d.kind == "composite" else 0.05
    clean_rounds = 0
    label_minutes = 0.0
    credit_rows = []

    # shadow mode for a drafting style the models were not trained on: its plans all go to a
    # reviewer until the pipeline's verdicts on the latest reviewed ones are as good as on validation
    target = val_acc - gate["slack"]
    shadow: dict[str, list[bool]] = {}
    opened: set[str] = set()
    ok_recent: dict[str, list[tuple[float, float]]] = {}  # (seg_uncertain, read_conf) of right, reviewed plans

    def update_gate(style: str) -> None:
        # opens at the target; closes only well below it, so one bad round does not flap it
        h = shadow.get(style, [])[-gate["window"] :]
        if len(h) < gate["window"]:
            return
        acc = float(np.mean(h))
        if acc >= target:
            opened.add(style)
        elif acc < target - gate["slack"]:
            opened.discard(style)

    def known(style: str) -> bool:
        return not d.style_gate or style == "A" or style in opened

    for r, plans in enumerate(w.rounds, 1):
        truth = [evaluate(p.facts) for p in plans]
        an: list = []
        probs = None
        if d.kind == "composite":
            probs = segment_plans(models, plans)
            an = [analyse(p, models, probs[i]) for i, p in enumerate(plans)]
            passed = [a.verdict.passed for a in an]
            compliant = [a.verdict.compliant for a in an]
            tight = [_min_margin(a.verdict.margin) < k for a in an]
            thr = {st: (_conformal(ok_recent.get(st, []), rt["conformal_q"], rt["conformal_min"]) or (u, rmin)) for st in ("A", "B")}
            unsure = [_unsure(a, d, *thr[p.style]) for a, p in zip(an, plans, strict=True)]
        else:
            pv = predict_verdicts(vnet, np.stack([p.image for p in plans]))
            passed = [tuple(bool(x) for x in row) for row in pv > 0.5]
            compliant = [all(x) for x in passed]
            tight = [bool(x) for x in np.any(np.abs(pv - 0.5) < k, 1)]
            unsure = [False] * len(plans)
        gated = [not known(p.style) for p in plans]
        round_rows = []
        for i, p in enumerate(plans):
            routed = gated[i] or tight[i] or unsure[i]
            audited = (not routed) and rng.random() < lab["audit_share"]
            row = {
                "round": r, "style": p.style, "routed": routed, "audited": audited,
                "correct": passed[i] == truth[i].passed, "truth": truth[i].compliant, "decision": compliant[i],
                "reason": "style" if gated[i] else ("uncertain" if unsure[i] else ("margin" if tight[i] else "auto")),
                "auto_ok": None if routed else (compliant[i] == truth[i].compliant),
                "no_route_fa": compliant[i] and not truth[i].compliant,
            }  # fmt: skip
            rows.append(row)
            round_rows.append(row)
        for i, x in enumerate(round_rows):
            if (x["routed"] or x["audited"]) and x["style"] != "A":
                shadow.setdefault(x["style"], []).append(x["correct"])
            if (x["routed"] or x["audited"]) and x["correct"] and d.kind == "composite":
                ok_recent.setdefault(x["style"], []).append((an[i].seg_uncertain, an[i].read_conf))
        for st in shadow:
            update_gate(st)

        # audits steer the margin threshold
        audit_fa = sum(1 for x in round_rows if x["audited"] and x["decision"] and not x["truth"])
        audit_err = sum(1 for x in round_rows if x["audited"] and not x["auto_ok"])
        if audit_fa:
            k = min(k + step, k_cap)
            clean_rounds = 0
        elif audit_err == 0:
            clean_rounds += 1
            if clean_rounds >= 3 and k > k0:
                k = max(k0, k - step / 2)
                clean_rounds = 0

        # lab-truth credit for every wrong verdict this round (a measurement, not a cost)
        credit = {"round": r, "wrong": 0, "shares": dict.fromkeys(COMPONENTS, 0.0), "top_repairs": 0, "other_repairs": 0.0}
        blames: dict[int, dict] = {}
        if d.kind == "composite":
            for i, p in enumerate(plans):
                if not round_rows[i]["correct"]:
                    b = blame(p, models, probs[i])
                    blames[i] = b
                    if b["wrong"]:
                        credit["wrong"] += 1
                        for c in COMPONENTS:
                            credit["shares"][c] += b["shares"][c]
                        credit["top_repairs"] += int(b["top_repairs"])
                        credit["other_repairs"] += b["other_repairs"]
        credit_rows.append(credit)

        # learning: spend the reviewers' label budget
        seen = [i for i, x in enumerate(round_rows) if x["routed"] or x["audited"]]
        wrong_seen = [i for i in seen if not round_rows[i]["correct"]]
        bought: dict[str, list[int]] = {"seg": [], "read": [], "meas": [], "verdicts": []}
        budget = float(lab["label_budget_minutes"])
        if d.learn == "verdicts":
            bought["verdicts"] = seen  # a verdict comes free with every review
            budget = 0.0
        elif d.learn == "credit":
            for i in (int(x) for x in rng.permutation(wrong_seen)):
                if budget < costs["assess"] + costs["read"]:
                    break
                budget -= costs["assess"]  # the reviewer corrects the extracted facts
                b = blames.get(i, {})
                c = b["top"] if b.get("wrong") else "seg"
                if budget >= costs[c]:
                    bought[c].append(i)
                    budget -= costs[c]
        elif d.learn == "uniform":
            order = [int(x) for x in rng.permutation(seen)]
            for c in ("seg", "read", "meas"):
                n = int((budget / 3) // costs[c])
                bought[c] = order[:n]
                order = order[n:] + order[:n]
            budget -= sum(len(bought[c]) * costs[c] for c in ("seg", "read", "meas"))
        elif d.learn == "segmenter":
            for i in (int(x) for x in rng.permutation(wrong_seen)):
                if budget < costs["seg"]:
                    break
                bought["seg"].append(i)
                budget -= costs["seg"]
        if d.learn in ("credit", "segmenter"):
            # minutes left over: masks for the reviewed plans the segmenter was least sure about
            for i in sorted((i for i in seen if i not in bought["seg"]), key=lambda i: (-an[i].seg_uncertain, i)):
                if budget < costs["seg"]:
                    break
                bought["seg"].append(i)
                budget -= costs["seg"]
        if d.learn in ("credit", "uniform", "segmenter"):
            label_minutes += lab["label_budget_minutes"] - budget

        ft_seed = seed * 1000 + r
        new_seg = [(plans[i].image, plans[i].mask, plans[i].style) for i in bought["seg"]]
        if new_seg:
            # replay balanced across drafting styles, so learning the new one does not erase the old
            take = min(len(seg_pool), tr["replay"] * len(new_seg))
            styles = np.array([x[2] for x in seg_pool])
            weights = np.array([1.0 / np.sum(styles == st) for st in styles])
            old = [seg_pool[j] for j in rng.choice(len(seg_pool), size=take, replace=False, p=weights / weights.sum())]
            batch = new_seg + old
            models.segmenter = train_segmenter(np.stack([x[0] for x in batch]), np.stack([x[1] for x in batch]), ft_seed,
                                               tr["finetune_epochs"], model=models.segmenter, lr=tr["finetune_lr"])  # fmt: skip
            seg_pool += new_seg
        golden += [plans[i] for i in dict.fromkeys(bought["seg"] + bought["meas"])]
        if new_seg or bought["meas"]:
            recalibrate()
        if bought["read"]:
            for i in bought["read"]:
                c, lbl = tag_examples(plans[i])
                tag_pool += list(zip(c, lbl, strict=True))
            sel = rng.choice(len(tag_pool), size=min(len(tag_pool), 6000), replace=False)
            models.reader = train_reader(
                np.stack([tag_pool[j][0] for j in sel]), np.array([tag_pool[j][1] for j in sel]), ft_seed, tr["reader_epochs"]
            )
        if bought["verdicts"]:
            new_v = [(plans[i].image, np.array(truth[i].passed)) for i in bought["verdicts"]]
            verdict_pool += new_v
            if len(new_v) > tr["verdict_batch"]:
                new_v = [new_v[j] for j in sorted(rng.choice(len(new_v), size=tr["verdict_batch"], replace=False))]
            take = min(len(verdict_pool), len(new_v))
            old = [verdict_pool[j] for j in rng.choice(len(verdict_pool), size=take, replace=False)]
            batch = new_v + old
            vnet = train_verdicts(np.stack([x[0] for x in batch]), np.stack([x[1] for x in batch]), ft_seed,
                                  tr["finetune_epochs"], model=vnet, lr=tr["finetune_lr"])  # fmt: skip

        if d.kind == "composite" and (new_seg or bought["read"]):
            # the models changed: re-read their confidence on the validation set
            pv = segment_plans(models, w.validation)
            va = [analyse(p, models, pv[i]) for i, p in enumerate(w.validation)]
            u = float(np.quantile([a.seg_uncertain for a in va], rt["uncertain_q"]))
            rmin = float(np.quantile([a.read_conf for a in va], rt["read_q"]))

        series.append({
            "round": r, "k": k, "auto": sum(not x["routed"] for x in round_rows) / len(round_rows),
            "accuracy": float(np.mean([x["correct"] for x in round_rows])),
            "accuracy_A": _mean([x["correct"] for x in round_rows if x["style"] == "A"]),
            "accuracy_B": _mean([x["correct"] for x in round_rows if x["style"] == "B"]),
            "false_approvals": sum(1 for x in round_rows if not x["routed"] and x["decision"] and not x["truth"]),
            "bought": {c: len(v) for c, v in bought.items()},
            "routed_by": {q: sum(1 for x in round_rows if x["reason"] == q) for q in ("style", "uncertain", "margin", "auto")},
            "b_gate_open": known("B"),
        })  # fmt: skip
    return {"rows": rows, "series": series, "label_minutes": label_minutes, "credit": credit_rows}
