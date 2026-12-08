"""The building code as deterministic rules.

The rule engine never guesses. It takes extracted facts (rooms with type, area, clear dimension and
travel distance; doors with width and the rooms they join; exits; gross area) and returns, per rule,
pass or fail and a margin: how far the deciding value is from the limit, in units of the rule's
measurement tolerance. A margin near zero means the verdict depends on measurement precision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from ..world.plans import ROOT

CATEGORICAL_MARGIN = 5.0


@lru_cache(maxsize=1)
def load_code() -> dict:
    return json.loads((ROOT / "configs" / "code.json").read_text())


def rule_ids() -> list[str]:
    return [r["id"] for r in load_code()["rules"]]


@dataclass(frozen=True)
class Verdict:
    passed: tuple[bool, ...]  # one per rule, in code order
    margin: tuple[float, ...]  # signed: positive means pass, in tolerance units
    findings: tuple[str, ...]  # human-readable reasons for failures

    @property
    def compliant(self) -> bool:
        return all(self.passed)


def evaluate(facts: dict, tol: dict[str, float] | None = None) -> Verdict:
    """``tol`` (optional) overrides a rule's tolerance, e.g. with the measured uncertainty of the
    extraction that produced the facts; the code's own tolerance stays the floor."""
    code = load_code()
    tol = tol or {}
    hab = set(code["habitable"])
    passed, margin, findings = [], [], []
    rooms, doors = facts["rooms"], facts["doors"]
    for rule in code["rules"]:
        k = rule["kind"]
        rule = {**rule, "tol": max(rule.get("tol", 1.0), tol.get(rule["id"], 0.0))}
        if k in ("min_area", "min_dim", "travel"):
            key = {"min_area": "area", "min_dim": "min_dim", "travel": "travel"}[k]
            vals = [(i, r[key]) for i, r in enumerate(rooms) if r["type"] in hab]
            if not vals:
                passed.append(True)
                margin.append(CATEGORICAL_MARGIN)
                continue
            if k == "travel":
                i, v = max(vals, key=lambda x: x[1])
                m = (rule["value"] - v) / rule["tol"]
            else:
                i, v = min(vals, key=lambda x: x[1])
                m = (v - rule["value"]) / rule["tol"]
            m = max(min(m, 50.0), -50.0)
            passed.append(m >= 0)
            margin.append(m)
            if m < 0:
                findings.append(f"{rule['id']}: {rooms[i]['type']} {key} {v:.2f} vs {rule['value']}")
        elif k == "door_width":
            if not doors:
                passed.append(True)
                margin.append(CATEGORICAL_MARGIN)
                continue
            j, d = min(enumerate(doors), key=lambda x: x[1]["width"])
            m = (d["width"] - rule["value"]) / rule["tol"]
            passed.append(m >= 0)
            margin.append(max(min(m, 50.0), -50.0))
            if m < 0:
                findings.append(f"{rule['id']}: door {j} clear width {d['width']:.2f} m")
        elif k == "forbidden_door":
            bad = [
                d for d in doors if d["a"] >= 0 and d["b"] >= 0 and {rooms[d["a"]]["type"], rooms[d["b"]]["type"]} == {rule["a"], rule["b"]}
            ]
            passed.append(not bad)
            margin.append(-CATEGORICAL_MARGIN if bad else CATEGORICAL_MARGIN)
            if bad:
                findings.append(f"{rule['id']}: {rule['a']} opens into {rule['b']}")
        elif k == "exits":
            if facts["exits"] >= rule["value"]:
                passed.append(True)
                margin.append(CATEGORICAL_MARGIN)
            else:
                m = (rule["area"] - facts["gross_m2"]) / rule["tol"]
                passed.append(m >= 0)
                margin.append(max(min(m, 50.0), -50.0))
                if m < 0:
                    findings.append(f"{rule['id']}: {facts['gross_m2']:.0f} m2 with {facts['exits']} exit")
        else:
            raise ValueError(f"unknown rule kind {k}")
    return Verdict(tuple(passed), tuple(float(x) for x in margin), tuple(findings))
