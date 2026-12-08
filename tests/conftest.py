import numpy as np
import pytest

from prc.world.plans import load_config, make_plan


@pytest.fixture(scope="session")
def plans():
    rng = np.random.default_rng(7)
    cfg = load_config()
    return [make_plan(rng, "A", cfg) for _ in range(12)] + [make_plan(rng, "B", cfg) for _ in range(6)]
