"""Dev study and the locked held-out run."""

from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from datetime import date

import numpy as np

from ..world.plans import ROOT
from .evaluate import score
from .simulate import DesignConfig, initial_models, load_lab, make_world, run

RESULTS = ROOT / "results"
FIELDS = {f.name for f in fields(DesignConfig)}
KEEP = ("end_to_end", "first_deployment", "platform", "uniform_labels", "segmenter_labels")


def load(name: str) -> dict:
    return json.loads((ROOT / "configs" / name).read_text())


def all_designs() -> dict[str, DesignConfig]:
    d = load("designs.json")
    out = {}
    for group in ("designs", "ablations"):
        for k, v in d[group].items():
            out[k] = DesignConfig(name=k, **{a: b for a, b in v.items() if a in FIELDS})
    return out


def _initial(seed: int) -> int:
    initial_models(make_world(seed))
    return seed


def run_design(seed: int, name: str, keep_series: bool = False) -> dict:
    w = make_world(seed)
    out = run(w, all_designs()[name], seed)
    res = {"seed": seed, "design": name, "metrics": score(out, w.shift_round)}
    if keep_series:
        res["series"] = {"rounds": out["series"], "credit": out["credit"]}
    return res


def _tidy(x):
    if isinstance(x, dict):
        return {k: _tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_tidy(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def run_seeds(seeds: list[int], keep_first: bool = False) -> list[dict]:
    lab = load_lab()
    names = list(all_designs())
    with ProcessPoolExecutor(max_workers=lab["workers"]) as ex:
        list(ex.map(_initial, seeds))  # train and cache the shared starting models once per seed
        # longest jobs first so the pool stays busy
        order = sorted(names, key=lambda n: n in ("human_only", "first_deployment", "end_to_end"))
        jobs = [(s, n, keep_first and i == 0 and n in KEEP) for i, s in enumerate(seeds) for n in order]
        results = [f.result() for f in [ex.submit(run_design, *j) for j in jobs]]
    worlds = []
    for s in seeds:
        rows = [r for r in results if r["seed"] == s]
        world = {"seed": s, "designs": {r["design"]: r["metrics"] for r in sorted(rows, key=lambda r: names.index(r["design"]))}}
        for r in rows:
            if "series" in r:
                world.setdefault("series", {})[r["design"]] = r["series"]
        worlds.append(world)
    return worlds


def aggregate(worlds: list[dict]) -> dict:
    agg = {}
    for name in worlds[0]["designs"]:
        rows = [w["designs"][name] for w in worlds]
        agg[name] = {}
        for k in rows[0]:
            vals = [r[k] for r in rows if r.get(k) is not None]
            agg[name][k] = float(np.mean(vals)) if vals else None
        if "rounds_to_recover" in rows[0]:
            agg[name]["recover_rate"] = float(np.mean([r["rounds_to_recover"] is not None for r in rows]))
    return agg


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def run_dev() -> dict:
    lab = load_lab()
    worlds = run_seeds(lab["dev_seeds"], keep_first=True)
    out = _tidy({"seeds": lab["dev_seeds"], "summary": aggregate(worlds), "worlds": worlds})
    out["hash"] = _hash(out["summary"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "dev.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


def _metric(summary: dict, ref: str) -> float:
    design, key = ref.split(".", 1)
    return summary[design][key]


def check(summary: dict, claim: dict) -> tuple[bool, float]:
    a = _metric(summary, claim["metric"])
    if "ratio_to" in claim:
        b = _metric(summary, claim["ratio_to"])
        value = a / b if b else float("inf")
    elif "minus" in claim:
        value = a - _metric(summary, claim["minus"])
    else:
        value = a
    ok = True
    if "max" in claim:
        ok &= value <= claim["max"]
    if "min" in claim:
        ok &= value >= claim["min"]
    return bool(ok), float(value)


def run_heldout(force: str | None = None) -> dict:
    lock = RESULTS / "heldout.lock"
    if lock.exists() and not force:
        print("Held-out already ran. Pass --force with a reason; it is logged.", file=sys.stderr)
        raise SystemExit(2)
    lab, claims = load_lab(), load("claims.json")
    worlds = run_seeds(lab["heldout_seeds"], keep_first=True)
    summary = _tidy(aggregate(worlds))
    checked = []
    for c in claims["claims"]:
        ok, value = check(summary, c)
        checked.append({**c, "held": ok, "value": round(value, 6)})
    out = _tidy({"seeds": lab["heldout_seeds"], "summary": summary, "claims": checked, "worlds": worlds, "claims_hash": _hash(claims)})
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "heldout.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    lock.write_text(f"{date.today().isoformat()} claims {out['claims_hash']}\n")
    held = sum(c["held"] for c in checked)
    log = ROOT / "docs" / "HELDOUT_LOG.md"
    note = f"\n- {date.today().isoformat()}: held-out run, claims {out['claims_hash']}, {held}/{len(checked)} held" + (
        f" (forced: {force})" if force else ""
    )
    log.write_text((log.read_text() if log.exists() else "# Held-out log\n") + note + "\n")
    return out


def reproduce(seed: int, tol: float) -> list[str]:
    """Rerun every design on one dev world and list the metrics that moved by more than ``tol``
    (rates) or more than ``tol`` x 50 (per-1,000 counts and hours). Torch kernels can differ in the
    last bits across CPUs, so this is a tolerance check, not a byte comparison."""
    dev = json.loads((RESULTS / "dev.json").read_text())
    ref = next(w for w in dev["worlds"] if w["seed"] == seed)["designs"]
    got = {r["design"]: r["metrics"] for r in (_tidy(run_design(seed, n)) for n in all_designs())}
    bad = []
    for design, metrics in ref.items():
        for k, v in metrics.items():
            g = got[design].get(k)
            if v is None or g is None:
                if v != g:
                    bad.append(f"{design}.{k}: {v} vs {g}")
                continue
            limit = tol * 50 if ("per_1k" in k or "rounds" in k) else tol
            if abs(g - v) > limit:
                bad.append(f"{design}.{k}: {v} vs {g}")
    return bad
