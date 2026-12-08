from itertools import combinations

from prc.credit.shapley import shapley
from prc.pipeline import COMPONENTS


def errs(fn):
    return {frozenset(s): fn(frozenset(s)) for n in range(4) for s in combinations(COMPONENTS, n)}


def test_one_culprit_takes_all_the_blame():
    phi = shapley(errs(lambda s: "meas" not in s))
    assert phi == {"seg": 0.0, "read": 0.0, "meas": 1.0}


def test_either_fix_works_splits_the_blame():
    # wrong only while both seg and read are wrong: fixing either repairs it
    phi = shapley(errs(lambda s: not ({"seg", "read"} & s)))
    assert abs(phi["seg"] - 0.5) < 1e-12 and abs(phi["read"] - 0.5) < 1e-12 and phi["meas"] == 0.0


def test_both_needed_splits_the_blame():
    # wrong unless seg and meas are both fixed
    phi = shapley(errs(lambda s: not {"seg", "meas"} <= s))
    assert abs(phi["seg"] - 0.5) < 1e-12 and abs(phi["meas"] - 0.5) < 1e-12


def test_shares_add_up_to_the_error():
    phi = shapley(errs(lambda s: len(s) < 2))
    assert abs(sum(phi.values()) - 1.0) < 1e-12
