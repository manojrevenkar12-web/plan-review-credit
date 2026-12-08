import numpy as np

from prc.measure.facts import clean, find_layout, match_rooms, measure, orphan_rooms
from prc.rules.engine import evaluate
from prc.world.plans import BG, WALL


def test_true_mask_measures_close_to_truth(plans):
    for p in plans:
        lay = find_layout(p.mask, p.m_per_px)
        assert len(lay.rooms_px) == len(p.rooms)
        types = [p.rooms[k]["type"] for k, _ in match_rooms(lay, p)]
        f = measure(lay, types, p.m_per_px)
        assert f["exits"] == p.facts["exits"]
        assert len(f["doors"]) == len(p.doors)
        assert abs(f["gross_m2"] - p.gross_m2) < 0.05 * p.gross_m2
        for i, (k, iou) in enumerate(match_rooms(lay, p)):
            assert iou > 0.95
            assert abs(f["rooms"][i]["min_dim"] - p.rooms[k]["min_dim"]) <= 2 * p.m_per_px
        assert orphan_rooms(lay) == 0


def test_an_unsure_door_still_separates_rooms(plans):
    """A door the segmenter calls background, but with some door probability, is a barrier."""
    p = plans[0]
    m = p.mask.copy()
    doors = m == 2
    m[doors] = BG
    assert len(find_layout(m, p.m_per_px).rooms_px) < len(p.rooms)  # rooms leak into each other
    assert len(find_layout(m, p.m_per_px, barrier=doors).rooms_px) == len(p.rooms)


def test_clean_drops_ink_not_attached_to_the_walls(plans):
    p = plans[1]
    m = p.mask.copy()
    k = p.rooms[0]["tag_px"]
    m[k[0], k[1]] = WALL
    assert clean(m)[k] == BG
    assert np.array_equal(clean(p.mask), p.mask)


def test_wrong_scale_inflates_rooms(plans):
    p = next(x for x in plans if x.style == "B")
    lay = find_layout(p.mask, p.m_per_px)
    types = [p.rooms[k]["type"] for k, _ in match_rooms(lay, p)]
    right = measure(lay, types, p.m_per_px)
    nominal = measure(lay, types, 0.14)
    assert nominal["rooms"][0]["area"] > 1.4 * right["rooms"][0]["area"]
    assert evaluate(right).passed is not None
