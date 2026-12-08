"""Which component caused a wrong verdict.

For a plan whose verdict is wrong, run the pipeline with every subset of components replaced by the
truth (2^3 = 8 runs; only the rule engine and the cheap steps rerun). The value of a subset is
whether the verdict is right. Each component's Shapley value is its average marginal contribution
to fixing the verdict, so the three shares add up to one wrong verdict.

In the lab the truth comes from the generator. In production it comes from the reviewer's
corrections (the mask they fix, the room types they relabel, the dimensions they measure); the
arithmetic is the same.
"""

from __future__ import annotations

from math import factorial

import numpy as np

from ..pipeline import COMPONENTS, Models, all_subsets, analyse
from ..rules.engine import evaluate
from ..world.plans import Plan


def verdict_errors(plan: Plan, models: Models, probs: np.ndarray) -> dict[frozenset[str], bool]:
    truth = evaluate(plan.facts).passed
    return {s: analyse(plan, models, probs, s).verdict.passed != truth for s in all_subsets()}


def shapley(err: dict[frozenset[str], bool]) -> dict[str, float]:
    n = len(COMPONENTS)
    out = {}
    for c in COMPONENTS:
        v = 0.0
        for s, e in err.items():
            if c in s:
                continue
            w = factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
            v += w * (float(e) - float(err[s | {c}]))
        out[c] = v
    return out


def blame(plan: Plan, models: Models, probs: np.ndarray) -> dict:
    """Shapley shares, the top component, and whether fixing that component alone fixes the verdict."""
    err = verdict_errors(plan, models, probs)
    if not err[frozenset()]:
        return {"wrong": False}
    phi = shapley(err)
    top = max(COMPONENTS, key=lambda c: (phi[c], -COMPONENTS.index(c)))
    others = [c for c in COMPONENTS if c != top]
    return {
        "wrong": True,
        "shares": phi,
        "top": top,
        "top_repairs": not err[frozenset({top})],
        "other_repairs": float(np.mean([not err[frozenset({c})] for c in others])),
    }
