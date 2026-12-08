"""The model bundle the review API serves: segmenter, reader and per-style calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..perception.models import TagReader, UNet, setup_torch
from ..pipeline import Calibration, Models
from ..world.plans import ROOT, load_config

DEFAULT_PATH = ROOT / "models" / "bundle.pt"


def save(models: Models, version: str, path: Path = DEFAULT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cal = models.calibration
    meta = {"version": version, "nominal": cal.nominal, "scale": cal.scale, "offset": cal.offset,
            "door": {k: list(v) for k, v in cal.door.items()}}  # fmt: skip
    torch.save({"seg": models.segmenter.state_dict(), "read": models.reader.state_dict(), "meta": json.dumps(meta)}, path)


def load(path: Path = DEFAULT_PATH) -> tuple[Models, str]:
    setup_torch()
    state = torch.load(path, weights_only=True)
    meta = json.loads(state["meta"])
    seg, reader = UNet(), TagReader()
    seg.load_state_dict(state["seg"])
    reader.load_state_dict(state["read"])
    seg.eval()
    reader.eval()
    cal = Calibration(meta["nominal"], dict(meta["scale"]), dict(meta["offset"]), {k: tuple(v) for k, v in meta["door"].items()})
    return Models(seg, reader, cal), meta["version"]


def untrained(seed: int = 0) -> Models:
    """Random weights: enough to exercise the API in tests, useless for verdicts."""
    setup_torch()
    torch.manual_seed(seed)
    seg, reader = UNet(), TagReader()
    seg.eval()
    reader.eval()
    return Models(seg, reader, Calibration(load_config()["nominal_m_per_px"]))


def train_bundle(seed: int = 1, path: Path = DEFAULT_PATH) -> dict:
    """Train on a world's initial labelled set (style A) and save. Style B stays uncalibrated, so
    the API routes it to a reviewer, as the platform does."""
    from ..lab.simulate import door_records, initial_models, load_models, make_world, measurement_records
    from ..pipeline import analyse, segment_plans

    w = make_world(seed)
    seg, reader, _ = load_models(initial_models(w), 6)
    models = Models(seg, reader, Calibration(load_config()["nominal_m_per_px"]))
    probs = segment_plans(models, w.labelled)
    for i, p in enumerate(w.labelled):
        lay = analyse(p, models, probs[i]).layout
        models.calibration.records.setdefault(p.style, []).extend(measurement_records(p, lay))
        models.calibration.door_records.setdefault(p.style, []).extend(door_records(p, lay))
    models.calibration.fit()
    version = f"sim-{seed}"
    save(models, version, path)
    pv = segment_plans(models, w.validation)
    acc = float(np.mean([analyse(p, models, pv[i]).verdict.passed == _truth(p) for i, p in enumerate(w.validation)]))
    return {"version": version, "path": str(path), "validation_verdict_accuracy": round(acc, 4)}


def _truth(plan):
    from ..rules.engine import evaluate

    return evaluate(plan.facts).passed
