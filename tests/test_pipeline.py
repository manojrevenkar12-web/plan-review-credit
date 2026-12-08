import numpy as np

from prc.perception.models import TagReader, UNet, setup_torch, train_segmenter
from prc.pipeline import COMPONENTS, Calibration, Models, analyse
from prc.rules.engine import evaluate
from prc.world.plans import TYPES


def _models():
    setup_torch()
    return Models(UNet(), TagReader(), Calibration(0.14))


def test_all_oracles_give_the_true_verdict(plans):
    m = _models()
    probs = np.zeros((3,) + plans[0].mask.shape, np.float32)
    probs[0] = 1.0  # a segmenter that sees nothing
    for p in plans[:6]:
        a = analyse(p, m, probs, frozenset(COMPONENTS))
        assert a.verdict.passed == evaluate(p.facts).passed


def test_segmenter_oracle_finds_every_room(plans):
    m = _models()
    probs = np.zeros((3,) + plans[0].mask.shape, np.float32)
    for p in plans[:4]:
        a = analyse(p, m, probs, frozenset({"seg", "read"}))
        assert len(a.facts["rooms"]) == len(p.rooms)
        assert sorted(r["type"] for r in a.facts["rooms"]) == sorted(r["type"] for r in p.rooms)
        assert all(t in TYPES for t in (r["type"] for r in a.facts["rooms"]))


def test_calibration_learns_scale_and_offset():
    c = Calibration(0.14)
    c.records["B"] = [(px, px * 0.11 + 0.02) for px in range(15, 45)]
    c.door_records["B"] = [(px, px * 0.11 - 0.05) for px in range(5, 13)]
    c.fit()
    s, o = c.get("B")
    assert abs(s - 0.11) < 1e-9 and abs(o - 0.02) < 1e-9
    assert c.get_door("B")[0] == s and abs(c.get_door("B")[1] + 0.05) < 1e-9
    assert c.get("C") == (0.14, 0.0)


def test_training_is_deterministic(plans):
    setup_torch()
    x = np.stack([p.image for p in plans[:4]])
    y = np.stack([p.mask for p in plans[:4]])
    a = train_segmenter(x, y, seed=5, epochs=1)
    b = train_segmenter(x, y, seed=5, epochs=1)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert ka == kb and bool((va == vb).all())
