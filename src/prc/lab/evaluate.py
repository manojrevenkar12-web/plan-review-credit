"""Scoring one design's run against the truth."""

from __future__ import annotations

import numpy as np

from ..pipeline import COMPONENTS
from .simulate import load_lab


def _rate(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def score(out: dict, shift_round: int) -> dict:
    lab = load_lab()
    rows = out["rows"]
    n = len(rows)
    per_k = 1000.0 / n
    auto = [r for r in rows if not r["routed"]]
    fa = sum(1 for r in auto if r["decision"] and not r["truth"])
    fr = sum(1 for r in auto if not r["decision"] and r["truth"])
    reviewed = sum(1 for r in rows if r["routed"] or r["audited"])
    hours = (reviewed * lab["review_minutes"] + out["label_minutes"]) / 60.0
    post = [r for r in rows if r["round"] >= shift_round]
    pre = [r for r in rows if r["round"] < shift_round]
    m = {
        "automation": len(auto) / n,
        "false_approvals_per_1k": fa * per_k,
        "false_rejections_per_1k": fr * per_k,
        "review_hours_per_1k": hours * per_k,
        "label_hours_per_1k": out["label_minutes"] / 60.0 * per_k,
        "accuracy": _rate([r["correct"] for r in rows]),
        "accuracy_pre": _rate([r["correct"] for r in pre]),
        "accuracy_A_post": _rate([r["correct"] for r in post if r["style"] == "A"]),
        "accuracy_B_post": _rate([r["correct"] for r in post if r["style"] == "B"]),
        "accuracy_B_last3": _rate([r["correct"] for r in rows if r["style"] == "B" and r["round"] > max(x["round"] for x in rows) - 3]),
        "automation_post": _rate([not r["routed"] for r in post]),
        "false_approvals_post_per_1k": sum(1 for r in post if not r["routed"] and r["decision"] and not r["truth"])
        * 1000.0
        / max(1, len(post)),
        "no_routing_false_approvals_per_1k": sum(1 for r in rows if r.get("no_route_fa")) * per_k,
    }
    # rounds until style-B accuracy is back within 5 points of the pre-shift accuracy
    m["rounds_to_recover"] = None
    if m["accuracy_pre"] is not None and out["series"]:
        for s in out["series"]:
            if s["round"] >= shift_round and s["accuracy_B"] is not None and s["accuracy_B"] >= m["accuracy_pre"] - 0.05:
                m["rounds_to_recover"] = float(s["round"] - shift_round + 1)
                break
    credit = out.get("credit") or []
    wrong = sum(c["wrong"] for c in credit)
    if wrong:
        for c in COMPONENTS:
            m[f"blame_{c}"] = sum(x["shares"][c] for x in credit) / wrong
        m["top_repair_rate"] = sum(x["top_repairs"] for x in credit) / wrong
        m["other_repair_rate"] = sum(x["other_repairs"] for x in credit) / wrong
    return m
