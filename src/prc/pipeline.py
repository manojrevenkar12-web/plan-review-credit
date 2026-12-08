"""The composite review pipeline, and the same pipeline with any component swapped for the truth.

Components: ``seg`` (wall/door segmenter), ``read`` (room-tag reader), ``meas`` (measurer and its
per-style calibration). The rule engine is exact and is not a component. Swapping a component for
its oracle is how credit is assigned: see ``credit/shapley.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .measure.facts import Layout, find_layout, match_doors, match_rooms, measure, orphan_rooms
from .perception.models import TagReader, UNet, crop, read_tags, segment
from .rules.engine import Verdict, evaluate
from .world.plans import TYPES, Plan

COMPONENTS = ("seg", "read", "meas")
MATCH_IOU = 0.6
BARRIER_P = 0.05  # a pixel this likely to be wall or door keeps rooms apart


@dataclass
class Calibration:
    """Per drafting style: metres per pixel and an offset on clear dimensions, learned from
    measurement records. Unknown styles use the nominal scale."""

    nominal: float
    scale: dict[str, float] = field(default_factory=dict)
    offset: dict[str, float] = field(default_factory=dict)
    door: dict[str, tuple[float, float]] = field(default_factory=dict)
    sd: dict[str, float] = field(default_factory=dict)
    sd_door: dict[str, float] = field(default_factory=dict)
    records: dict[str, list[tuple[float, float]]] = field(default_factory=dict)  # room (pixels, true metres)
    door_records: dict[str, list[tuple[float, float]]] = field(default_factory=dict)  # door (pixels, true metres)

    def get(self, style: str) -> tuple[float, float]:
        return self.scale.get(style, self.nominal), self.offset.get(style, 0.0)

    def uncertainty(self, style: str) -> dict[str, float]:
        """Per-rule tolerances from the residual spread of this style's measurement records."""
        if style not in self.scale:
            return {}
        sd = self.sd.get(style, 0.0)
        sd_door = self.sd_door.get(style, sd)
        return {"R1": 5.4 * sd, "R2": sd, "R3": sd_door, "R4": 3 * sd}

    def get_door(self, style: str) -> tuple[float, float]:
        return self.door.get(style, (self.get(style)[0], 0.0))

    @staticmethod
    def _line(rec) -> tuple[float, float]:
        px, m = np.asarray(rec).T
        (s, o), *_ = np.linalg.lstsq(np.stack([px, np.ones_like(px)], 1), m, rcond=None)
        return float(s), float(o)

    def fit(self, min_records: int = 6) -> None:
        for style, rec in self.records.items():
            if len(rec) >= min_records:
                self.scale[style], self.offset[style] = self._line(rec)
                px, m = np.asarray(rec).T
                self.sd[style] = float(np.std(m - (px * self.scale[style] + self.offset[style])))
        for style, rec in self.door_records.items():
            # openings vary too little for a free slope (regression dilution would shrink it and
            # widen narrow doors), so doors share the room scale and learn only an offset
            if len(rec) >= min_records and style in self.scale:
                px, m = np.asarray(rec).T
                s = self.scale[style]
                self.door[style] = (s, float(np.mean(m - px * s)))
                self.sd_door[style] = float(np.std(m - px * s))


@dataclass
class Models:
    segmenter: UNet
    reader: TagReader
    calibration: Calibration


@dataclass
class Analysis:
    verdict: Verdict
    facts: dict
    layout: Layout
    type_probs: np.ndarray
    seg_uncertain: float  # share of building pixels the segmenter is unsure about
    read_conf: float  # lowest top-class probability over rooms
    orphans: int  # rooms no door reaches (a consistency check)


def _types_from_truth(layout: Layout, plan: Plan) -> list[str]:
    out = []
    for k, _ in match_rooms(layout, plan):
        out.append(plan.rooms[k]["type"] if k >= 0 else "storage")
    return out


def _oracle_measure(layout: Layout, plan: Plan, types: list[str]) -> dict:
    """Exact measurement of whatever the segmentation found: true scale, true dimensions for rooms
    and doors that match a true one, pixels at the true scale for anything else."""
    facts = measure(layout, types, plan.m_per_px)
    for i, (k, iou) in enumerate(match_rooms(layout, plan)):
        if k >= 0 and iou >= MATCH_IOU:
            facts["rooms"][i]["area"] = plan.rooms[k]["area"]
            facts["rooms"][i]["min_dim"] = plan.rooms[k]["min_dim"]
    for j, k in enumerate(match_doors(layout, plan)):
        if k >= 0:
            facts["doors"][j]["width"] = plan.doors[k]["width"]
    facts["gross_m2"] = plan.gross_m2
    return facts


def analyse(plan: Plan, models: Models, probs: np.ndarray, oracle: frozenset[str] = frozenset()) -> Analysis:
    """One plan through the pipeline. ``probs`` are the segmenter's class probabilities for this plan
    (computed in batch by the caller); components named in ``oracle`` are replaced by the truth."""
    if "seg" in oracle:
        mask, barrier = plan.mask, None
    else:
        mask = probs.argmax(0).astype(np.uint8)
        barrier = (probs[1] + probs[2]) > BARRIER_P
    scale, offset = models.calibration.get(plan.style)
    layout = find_layout(mask, plan.m_per_px if "meas" in oracle else scale, barrier)
    crops = np.stack([crop(plan.image, c) for c in layout.centers]) if layout.centers else np.zeros((0, 9, 9))
    tp = read_tags(models.reader, crops)
    if "read" in oracle:
        types = _types_from_truth(layout, plan)
    else:
        types = [TYPES[int(i)] for i in tp.argmax(1)]
    if "seg" in oracle and "meas" in oracle:
        facts = {**plan.facts, "rooms": [{**r, "type": t} for r, t in zip(plan.facts["rooms"], _reorder(layout, plan, types), strict=True)]}
    elif "meas" in oracle:
        facts = _oracle_measure(layout, plan, types)
    else:
        facts = measure(layout, types, scale, offset, models.calibration.get_door(plan.style))
    building = ~layout.outside
    unsure = float((probs.max(0)[building] < 0.85).mean()) if building.any() else 1.0
    read_conf = float(tp.max(1).min()) if len(tp) else 0.0
    tol = {} if "meas" in oracle else models.calibration.uncertainty(plan.style)
    return Analysis(evaluate(facts, tol), facts, layout, tp, unsure, read_conf, orphan_rooms(layout))


def _reorder(layout: Layout, plan: Plan, types: list[str]) -> list[str]:
    """Types in true-room order, for the case where segmentation and measurement are both exact
    (then found rooms and true rooms correspond one to one)."""
    out = [r["type"] for r in plan.rooms]
    for i, (k, _) in enumerate(match_rooms(layout, plan)):
        if k >= 0:
            out[k] = types[i]
    return out


def all_subsets() -> list[frozenset[str]]:
    return [frozenset(c) for n in range(len(COMPONENTS) + 1) for c in combinations(COMPONENTS, n)]


def segment_plans(models: Models, plans: list[Plan]) -> np.ndarray:
    return segment(models.segmenter, np.stack([p.image for p in plans]))
