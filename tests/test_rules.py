from prc.rules.engine import evaluate, load_code


def facts(**kw):
    base = {
        "rooms": [
            {"type": "living", "area": 14.0, "min_dim": 3.2, "travel": 6.0},
            {"type": "bedroom", "area": 9.0, "min_dim": 2.8, "travel": 9.0},
            {"type": "bathroom", "area": 3.0, "min_dim": 1.6, "travel": 30.0},
            {"type": "kitchen", "area": 7.0, "min_dim": 2.2, "travel": 5.0},
        ],
        "doors": [{"width": 1.0, "a": 0, "b": 1}, {"width": 0.95, "a": 0, "b": 2}, {"width": 1.05, "a": 0, "b": -1}],
        "exits": 1,
        "gross_m2": 90.0,
    }
    base.update(kw)
    return base


def test_compliant_plan_passes_every_rule():
    v = evaluate(facts())
    assert v.compliant and not v.findings
    assert all(m > 0 for m in v.margin)


def test_non_habitable_rooms_are_exempt_from_size_and_travel():
    # the bathroom is small and far from the exit, which the code allows
    assert evaluate(facts()).passed[:4] == (True, True, True, True)


def test_each_rule_can_fail():
    ids = [r["id"] for r in load_code()["rules"]]
    small = facts()
    small["rooms"][1] = {"type": "bedroom", "area": 6.5, "min_dim": 2.2, "travel": 19.5}
    v = evaluate(small)
    assert not v.passed[ids.index("R1")] and not v.passed[ids.index("R2")] and not v.passed[ids.index("R4")]
    narrow = facts(doors=[{"width": 0.7, "a": 0, "b": 1}, {"width": 1.05, "a": 0, "b": -1}])
    assert not evaluate(narrow).passed[ids.index("R3")]
    wet = facts(doors=[{"width": 1.0, "a": 2, "b": 3}, {"width": 1.05, "a": 0, "b": -1}])
    assert not evaluate(wet).passed[ids.index("R5")]
    big = facts(gross_m2=130.0)
    assert not evaluate(big).passed[ids.index("R6")]
    assert evaluate(facts(gross_m2=130.0, exits=2)).passed[ids.index("R6")]


def test_margin_is_signed_distance_in_tolerances():
    rule = next(r for r in load_code()["rules"] if r["id"] == "R1")
    f = facts()
    f["rooms"][1]["area"] = rule["value"] + 0.5 * rule["tol"]
    v = evaluate(f)
    assert abs(v.margin[0] - 0.5) < 1e-9 and v.passed[0]
