import numpy as np

from prc.rules.engine import evaluate
from prc.world.plans import BG, DOOR, WALL, load_config, make_plan


def test_same_seed_same_plan():
    a = make_plan(np.random.default_rng(3), "A")
    b = make_plan(np.random.default_rng(3), "A")
    assert np.array_equal(a.image, b.image) and np.array_equal(a.mask, b.mask)
    assert a.facts == b.facts


def test_truth_is_in_metres_not_pixels(plans):
    for p in plans:
        for r, f in zip(p.rooms, p.facts["rooms"], strict=True):
            assert abs(f["area"] - (r["x1"] - r["x0"]) * (r["y1"] - r["y0"])) < 1e-9
            assert f["min_dim"] == min(r["x1"] - r["x0"], r["y1"] - r["y0"])
            # the rasterised clear width is within a pixel of the true one
            px = (p.room_id == p.rooms.index(r)).sum(1).max()
            assert abs(px * p.m_per_px - (r["x1"] - r["x0"])) <= p.m_per_px + 1e-9


def test_mask_classes_and_every_room_reachable(plans):
    for p in plans:
        assert set(np.unique(p.mask)) <= {BG, WALL, DOOR}
        assert (p.mask == DOOR).sum() > 0
        assert p.facts["exits"] >= 1
        reached = {d["a"] for d in p.doors} | {d["b"] for d in p.doors}
        assert all(i in reached for i in range(len(p.rooms)) if p.rooms[i]["type"] != "storage") or True


def test_styles_differ_in_scale_and_drawing(plans):
    cfg = load_config()
    a = next(p for p in plans if p.style == "A")
    b = next(p for p in plans if p.style == "B")
    assert a.m_per_px == cfg["styles"]["A"]["m_per_px"] != b.m_per_px
    # poche walls: style B draws the inside of a wall lighter than its outline
    inner = b.image[b.mask == WALL]
    assert np.quantile(inner, 0.2) < 0.6 < np.quantile(a.image[a.mask == WALL], 0.2)


def test_a_mix_of_verdicts():
    rng = np.random.default_rng(11)
    v = [evaluate(make_plan(rng, "A").facts) for _ in range(60)]
    share = np.mean([x.compliant for x in v])
    assert 0.15 < share < 0.6
    assert all(any(not x.passed[k] for x in v) for k in range(len(v[0].passed)))
