"""README, case images and console data, generated from results/."""

from __future__ import annotations

import json
import shutil

import numpy as np
from PIL import Image

from ..world.plans import ROOT

RESULTS = ROOT / "results"
LABEL = {
    "human_only": "Reviewers only",
    "end_to_end": "End-to-end CNN",
    "first_deployment": "First deployment",
    "platform": "Platform",
    "uniform_labels": "Labels split evenly",
    "segmenter_labels": "All labels to the vision model",
    "no_style_gate": "No shadow mode for new styles",
    "margin_only_routing": "Route on rule margins only",
}
MAIN = ("human_only", "end_to_end", "first_deployment", "platform")
COMP = {"seg": "segmenter", "read": "tag reader", "meas": "measurement"}


def _load() -> tuple[dict, str]:
    if (RESULTS / "heldout.json").exists():
        h = json.loads((RESULTS / "heldout.json").read_text())
        return h, f"held-out worlds {', '.join(map(str, h['seeds']))}"
    d = json.loads((RESULTS / "dev.json").read_text())
    return d, f"dev worlds {', '.join(map(str, d['seeds']))}"


def _pct(x, digits=0) -> str:
    return "–" if x is None else f"{100 * x:.{digits}f}%"


def _num(x, digits=1) -> str:
    return "–" if x is None else f"{x:,.{digits}f}"


def scoreboard(s: dict) -> str:
    rows = [
        ("Plans decided without a reviewer", "automation", _pct),
        ("Wrong approvals per 1,000 plans", "false_approvals_per_1k", lambda v: _num(v, 1)),
        ("Wrong rejections per 1,000 plans", "false_rejections_per_1k", lambda v: _num(v, 1)),
        ("Reviewer hours per 1,000 plans (reviews, audits, labels)", "review_hours_per_1k", lambda v: _num(v, 0)),
        ("Verdict right on every rule, all plans", "accuracy", lambda v: _pct(v, 1)),
        ("… on the new drafting style, after it arrives", "accuracy_B_post", lambda v: _pct(v, 1)),
        ("… on the new style, last three rounds", "accuracy_B_last3", lambda v: _pct(v, 1)),
        ("Wrong approvals per 1,000 if nothing were routed", "no_routing_false_approvals_per_1k", lambda v: _num(v, 1)),
    ]
    out = ["| | " + " | ".join(LABEL[m] for m in MAIN) + " |", "|---|" + "--:|" * len(MAIN)]
    for label, key, f in rows:
        cells = [
            f(s[m].get(key))
            if m != "human_only" or key in ("automation", "false_approvals_per_1k", "false_rejections_per_1k", "review_hours_per_1k")
            else "–"
            for m in MAIN
        ]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def ablations(s: dict) -> str:
    out = [
        "| Changed from the platform | Automation | Wrong approvals /1k | Reviewer hours /1k | New style, last 3 rounds |",
        "|---|--:|--:|--:|--:|",
    ]
    for k in ("platform", "uniform_labels", "segmenter_labels", "no_style_gate", "margin_only_routing"):
        m = s[k]
        name = "**Platform**" if k == "platform" else LABEL[k]
        out.append(
            f"| {name} | {_pct(m['automation'])} | {_num(m['false_approvals_per_1k'])} | {_num(m['review_hours_per_1k'], 0)} | {_pct(m['accuracy_B_last3'], 1)} |"
        )
    return "\n".join(out)


def claims_table(claims: list[dict] | None) -> str:
    if not claims:
        return "_Held-out run pending._"
    out = ["| | Claim | Needed | Got |", "|---|---|--:|--:|"]
    for c in claims:
        need = ("≤ " + str(c["max"])) if "max" in c else ("≥ " + str(c["min"]))
        out.append(f"| {'held' if c['held'] else '**missed**'} | {c['text']} | {need} | {c['value']:.3g} |")
    return "\n".join(out)


def credit_phases(series: dict) -> list[dict]:
    """Blame shares for the platform before and after the new style arrives."""
    credit = series["platform"]["credit"]
    out = []
    for name, sel in (("Before the new style (rounds 1–4)", lambda r: r < 5), ("First round with it (round 5)", lambda r: r == 5),
                      ("Rounds 6–12", lambda r: r > 5)):  # fmt: skip
        rows = [c for c in credit if sel(c["round"])]
        wrong = sum(c["wrong"] for c in rows)
        if wrong:
            out.append({"phase": name, "wrong": wrong, **{k: sum(c["shares"][k] for c in rows) / wrong for k in COMP}})
    return out


# ---------------------------------------------------------------- example cases


def _colour_mask(mask: np.ndarray) -> np.ndarray:
    c = np.full(mask.shape + (3,), 255, np.uint8)
    c[mask == 1] = (31, 42, 77)
    c[mask == 2] = (214, 64, 50)
    return c


def render_cases(n_max: int = 3) -> list[dict]:
    """One wrong verdict per component, from dev world 1 with the starting models, drawn as
    plan / what the segmenter saw / truth, with the counterfactual blame."""
    from ..credit.shapley import blame
    from ..lab.simulate import door_records, initial_models, load_models, make_world, measurement_records
    from ..pipeline import Calibration, Models, analyse, segment_plans
    from ..rules.engine import evaluate
    from ..world.plans import load_config

    w = make_world(1)
    seg, reader, _ = load_models(initial_models(w), 6)
    m = Models(seg, reader, Calibration(load_config()["nominal_m_per_px"]))
    p0 = segment_plans(m, w.labelled)
    for i, p in enumerate(w.labelled):
        lay = analyse(p, m, p0[i]).layout
        m.calibration.records.setdefault("A", []).extend(measurement_records(p, lay))
        m.calibration.door_records.setdefault("A", []).extend(door_records(p, lay))
    m.calibration.fit()
    plans = [p for r in w.rounds[3:6] for p in r]
    probs = segment_plans(m, plans)
    out_dir = ROOT / "docs" / "cases"
    out_dir.mkdir(parents=True, exist_ok=True)
    found: dict[str, dict] = {}
    for i, p in enumerate(plans):
        a = analyse(p, m, probs[i])
        t = evaluate(p.facts)
        if a.verdict.passed == t.passed:
            continue
        b = blame(p, m, probs[i])
        if not b.get("wrong") or b["shares"][b["top"]] < 0.99 or b["top"] in found:
            continue
        img = (255 * (1 - p.image)).astype(np.uint8)
        tiles = [np.stack([img] * 3, -1), _colour_mask(probs[i].argmax(0)), _colour_mask(p.mask)]
        gap = np.full((img.shape[0], 6, 3), 255, np.uint8)
        pic = np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])
        Image.fromarray(pic).resize((pic.shape[1] * 3, pic.shape[0] * 3), Image.NEAREST).save(out_dir / f"{b['top']}.png")
        wrong_rules = [f for f in (set(a.verdict.findings) ^ set(t.findings))]
        found[b["top"]] = {
            "component": b["top"],
            "style": p.style,
            "image": f"cases/{b['top']}.png",
            "pipeline_said": "compliant" if a.verdict.compliant else "; ".join(a.verdict.findings) or "non-compliant",
            "truth": "compliant" if t.compliant else "; ".join(t.findings),
            "differs_on": sorted(wrong_rules),
            "shares": {k: round(v, 3) for k, v in b["shares"].items()},
        }
        if len(found) >= n_max:
            break
    return [found[k] for k in ("seg", "read", "meas") if k in found]


# ---------------------------------------------------------------- render


def render(with_cases: bool = True) -> None:
    res, source = _load()
    dev = json.loads((RESULTS / "dev.json").read_text())
    s = res["summary"]
    series = next(w["series"] for w in res["worlds"] if "series" in w)
    cases_path = ROOT / "docs" / "cases" / "cases.json"
    if with_cases:
        cases = render_cases()
        cases_path.write_text(json.dumps(cases, indent=1) + "\n")
    else:
        cases = json.loads(cases_path.read_text()) if cases_path.exists() else []
    phases = credit_phases(series)
    p, h, e, f = s["platform"], s["human_only"], s["end_to_end"], s["first_deployment"]
    claims = res.get("claims")
    held = f"{sum(c['held'] for c in claims)}/{len(claims)}" if claims else "–"
    hours_saved = 1 - p["review_hours_per_1k"] / h["review_hours_per_1k"]
    subs = {
        "SOURCE": source,
        "SCOREBOARD": scoreboard(s),
        "ABLATIONS": ablations(s),
        "CLAIMS": claims_table(claims),
        "CLAIMS_HELD": held,
        "AUTO_P": _pct(p["automation"]),
        "AUTO_E": _pct(e["automation"]),
        "AUTO_F": _pct(f["automation"]),
        "FA_P": _num(p["false_approvals_per_1k"]),
        "FA_F": _num(f["false_approvals_per_1k"]),
        "FA_E": _num(e["false_approvals_per_1k"]),
        "FA_NOROUTE": _num(p["no_routing_false_approvals_per_1k"]),
        "HOURS_SAVED": _pct(hours_saved),
        "HOURS_P": _num(p["review_hours_per_1k"], 0),
        "HOURS_H": _num(h["review_hours_per_1k"], 0),
        "B_LAST3_P": _pct(p["accuracy_B_last3"], 1),
        "B_LAST3_U": _pct(s["uniform_labels"]["accuracy_B_last3"], 1),
        "B_LAST3_S": _pct(s["segmenter_labels"]["accuracy_B_last3"], 1),
        "B_LAST3_F": _pct(f["accuracy_B_last3"], 1),
        "TOP_REPAIR": _pct(p.get("top_repair_rate")),
        "OTHER_REPAIR": _pct(p.get("other_repair_rate")),
        "BLAME_TABLE": "\n".join(
            ["| Phase | Wrong verdicts | Segmenter | Tag reader | Measurement |", "|---|--:|--:|--:|--:|"]
            + [f"| {x['phase']} | {x['wrong']} | {_pct(x['seg'])} | {_pct(x['read'])} | {_pct(x['meas'])} |" for x in phases]
        ),
        "CASES": "\n\n".join(
            f"**{COMP[c['component']].capitalize()}** (style {c['style']}): the pipeline said _{c['pipeline_said']}_; the truth is "
            f"_{c['truth']}_. Swapping in the true {COMP[c['component']]} alone fixes the verdict.\n\n![{c['component']}](docs/{c['image']})"
            for c in cases
        ),
        "DEV_HASH": dev["hash"],
        "FORGET": f"{100 * (p['accuracy_pre'] - p['accuracy_A_post']):.0f}",
    }
    text = (ROOT / "docs" / "README.template.md").read_text()
    for k, v in subs.items():
        text = text.replace("{{" + k + "}}", str(v))
    (ROOT / "README.md").write_text(text)

    web = ROOT / "web" / "public"
    (web / "data").mkdir(parents=True, exist_ok=True)
    (web / "cases").mkdir(parents=True, exist_ok=True)
    for c in cases:
        shutil.copy(ROOT / "docs" / c["image"], web / c["image"])
    report = {
        "source": source,
        "labels": LABEL,
        "summary": s,
        "series": {k: v["rounds"] for k, v in series.items()},
        "credit": series["platform"]["credit"],
        "phases": phases,
        "cases": cases,
        "claims": claims or [],
        "shift_round": 5,
    }
    (web / "data" / "report.json").write_text(json.dumps(report, indent=1) + "\n")
