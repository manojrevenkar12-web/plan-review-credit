"""Plan review API.

POST /v1/plans/review                 a plan image -> verdict per rule, facts, route or decide
POST /v1/plans/{plan_id}/corrections  a reviewer's corrections -> which component was at fault
GET  /v1/label-queue                  what to label next, by component
GET  /metrics                         Prometheus counters

Run: uvicorn prc.service.app:create_app --factory --port 8080 --app-dir src
"""

from __future__ import annotations

import base64
import io
import json
from collections import Counter, OrderedDict
from itertools import combinations
from math import factorial

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from PIL import Image
from pydantic import BaseModel, Field

from ..measure.facts import find_layout, measure, orphan_rooms
from ..perception.models import crop, read_tags, segment
from ..pipeline import Models
from ..rules.engine import evaluate, load_code
from ..world.plans import ROOT, TYPES, load_config

SERVICE = json.loads((ROOT / "configs" / "service.json").read_text())


class ReviewRequest(BaseModel):
    plan_id: str = Field(min_length=1, max_length=64)
    style: str = Field(min_length=1, max_length=8, description="drafting style declared by the submitter")
    image_png_b64: str = Field(description="grayscale PNG, dark ink on white, image_px square")


class Corrections(BaseModel):
    types: dict[int, str] = Field(default_factory=dict, description="room index -> corrected type")
    rooms: dict[int, dict[str, float]] = Field(default_factory=dict, description="room index -> {area, min_dim}")
    doors: dict[int, float] = Field(default_factory=dict, description="door index -> clear width in metres")
    exits: int | None = None
    mask_png_b64: str | None = Field(default=None, description="corrected mask: 0 background, 1 wall, 2 door")


def _decode(b64: str, npx: int, kind: str) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(base64.b64decode(b64, validate=True)))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, f"{kind}: not a PNG ({e.__class__.__name__})") from e
    arr = np.asarray(img.convert("L"))
    if arr.shape != (npx, npx):
        raise HTTPException(422, f"{kind}: expected {npx}x{npx} pixels, got {arr.shape[1]}x{arr.shape[0]}")
    return arr


class Engine:
    def __init__(self, models: Models, version: str):
        self.models, self.version = models, version
        self.npx = load_config()["image_px"]
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.decisions: Counter = Counter()
        self.blame_total: Counter = Counter()
        self.queue: dict[str, list[str]] = {"seg": [], "read": [], "meas": []}

    # -------------------------------------------------- review
    def facts_for(self, image: np.ndarray, style: str, mask: np.ndarray, types: list[str] | None = None) -> tuple[dict, object, np.ndarray]:
        scale, offset = self.models.calibration.get(style)
        layout = find_layout(mask, scale)
        crops = np.stack([crop(image, c) for c in layout.centers]) if layout.centers else np.zeros((0, 9, 9))
        tp = read_tags(self.models.reader, crops)
        types = types or [TYPES[int(i)] for i in tp.argmax(1)]
        return measure(layout, types, scale, offset, self.models.calibration.get_door(style)), layout, tp

    def review(self, req: ReviewRequest) -> dict:
        image = 1.0 - _decode(req.image_png_b64, self.npx, "image").astype(np.float32) / 255.0
        probs = segment(self.models.segmenter, image[None])[0]
        mask = probs.argmax(0).astype(np.uint8)
        facts, layout, tp = self.facts_for(image, req.style, mask)
        v = evaluate(facts)
        building = ~layout.outside
        unsure = float((probs.max(0)[building] < 0.85).mean()) if building.any() else 1.0
        read_conf = float(tp.max(1).min()) if len(tp) else 0.0
        orphans = orphan_rooms(layout)
        reasons = []
        if req.style not in SERVICE["known_styles"]:
            reasons.append(f"drafting style {req.style} is in shadow mode")
        if min(abs(m) for m in v.margin) < SERVICE["k"]:
            reasons.append("a rule is within measurement tolerance")
        if unsure > SERVICE["seg_uncertain_max"]:
            reasons.append("segmenter unsure about walls or doors")
        if read_conf < SERVICE["read_conf_min"]:
            reasons.append("a room tag is hard to read")
        if orphans:
            reasons.append(f"{orphans} room(s) without a door")
        decision = "review" if reasons else ("approve" if v.compliant else "reject")
        self.decisions[decision] += 1
        self.cache[req.plan_id] = {"image": image, "style": req.style, "mask": mask, "facts": facts, "layout": layout}
        while len(self.cache) > SERVICE["cache_plans"]:
            self.cache.popitem(last=False)
        rules = load_code()["rules"]
        return {
            "plan_id": req.plan_id,
            "model_version": self.version,
            "decision": decision,
            "compliant": v.compliant,
            "route_reasons": reasons,
            "rules": [
                {"id": r["id"], "text": r["text"], "passed": p, "margin": round(m, 3)}
                for r, p, m in zip(rules, v.passed, v.margin, strict=True)
            ],
            "findings": list(v.findings),
            "facts": {
                "rooms": [
                    {
                        "index": i,
                        "type": x["type"],
                        "type_confidence": round(float(tp[i].max()), 3),
                        "area_m2": round(x["area"], 2),
                        "min_dim_m": round(x["min_dim"], 2),
                        "travel_m": None if not np.isfinite(x["travel"]) else round(x["travel"], 2),
                    }
                    for i, x in enumerate(facts["rooms"])
                ],  # fmt: skip
                "doors": [
                    {"index": j, "width_m": round(dd["width"], 2), "joins": [dd["a"], dd["b"]]} for j, dd in enumerate(facts["doors"])
                ],
                "exits": facts["exits"],
                "gross_m2": round(facts["gross_m2"], 1),
            },
            "confidence": {"seg_uncertain": round(unsure, 4), "read_conf": round(read_conf, 3), "orphans": orphans},
        }

    # -------------------------------------------------- credit from corrections
    def _with(self, plan: dict, corr: Corrections, comps: frozenset[str], fixed_mask: np.ndarray | None) -> tuple:
        mask = fixed_mask if ("seg" in comps and fixed_mask is not None) else plan["mask"]
        facts, layout, _ = self.facts_for(plan["image"], plan["style"], mask)
        facts = json.loads(json.dumps(facts))  # copy
        if "read" in comps:
            for i, t in corr.types.items():
                if 0 <= i < len(facts["rooms"]):
                    facts["rooms"][i]["type"] = t
        if "meas" in comps:
            for i, vals in corr.rooms.items():
                if 0 <= i < len(facts["rooms"]):
                    facts["rooms"][i].update({k: float(v) for k, v in vals.items() if k in ("area", "min_dim", "travel")})
            for j, wv in corr.doors.items():
                if 0 <= j < len(facts["doors"]):
                    facts["doors"][j]["width"] = float(wv)
            if corr.exits is not None:
                facts["exits"] = corr.exits
        return evaluate(facts).passed

    def corrections(self, plan_id: str, corr: Corrections) -> dict:
        plan = self.cache.get(plan_id)
        if plan is None:
            raise HTTPException(404, f"plan {plan_id} not reviewed recently")
        bad = [t for t in corr.types.values() if t not in TYPES]
        if bad:
            raise HTTPException(422, f"unknown room types {bad}; known: {TYPES}")
        fixed = None
        if corr.mask_png_b64:
            fixed = _decode(corr.mask_png_b64, self.npx, "mask").astype(np.uint8)
            if not set(np.unique(fixed)) <= {0, 1, 2}:
                raise HTTPException(422, "mask: values must be 0, 1 or 2")
        present = [
            c
            for c, has in (
                ("seg", fixed is not None),
                ("read", bool(corr.types)),
                ("meas", bool(corr.rooms or corr.doors or corr.exits is not None)),
            )
            if has
        ]
        if not present:
            raise HTTPException(422, "no corrections given")
        subsets = [frozenset(s) for n in range(len(present) + 1) for s in combinations(present, n)]
        verdicts = {s: self._with(plan, corr, s, fixed) for s in subsets}
        truth = verdicts[frozenset(present)]
        err = {s: verdicts[s] != truth for s in subsets}
        n = len(present)
        shares = {}
        for c in present:
            shares[c] = sum(
                factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n) * (float(err[s]) - float(err[s | {c}]))
                for s in subsets
                if c not in s
            )
        wrong = err[frozenset()]
        top = max(present, key=lambda c: shares[c]) if wrong else None
        if top:
            self.blame_total[top] += 1
            self.queue[top].append(plan_id)
        return {
            "plan_id": plan_id,
            "verdict_was_wrong": wrong,
            "shares": {c: round(v, 4) for c, v in shares.items()},
            "label_next": top,
            "corrected_verdict": [{"id": r["id"], "passed": p} for r, p in zip(load_code()["rules"], truth, strict=True)],
        }


def create_app(engine: Engine | None = None) -> FastAPI:
    if engine is None:
        from .bundle import DEFAULT_PATH, load, untrained

        if DEFAULT_PATH.exists():
            engine = Engine(*load(DEFAULT_PATH))
        else:
            engine = Engine(untrained(), "untrained")
    app = FastAPI(title="plan-review-credit", version="1.0")
    app.state.engine = engine

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": engine.version}

    @app.post("/v1/plans/review")
    def review(req: ReviewRequest) -> dict:
        return engine.review(req)

    @app.post("/v1/plans/{plan_id}/corrections")
    def corrections(plan_id: str, corr: Corrections) -> dict:
        return engine.corrections(plan_id, corr)

    @app.get("/v1/label-queue")
    def label_queue() -> dict:
        return {c: {"plans": q[-50:], "count": len(q)} for c, q in engine.queue.items()}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        lines = ["# TYPE prc_decisions_total counter"]
        lines += [f'prc_decisions_total{{decision="{k}"}} {v}' for k, v in sorted(engine.decisions.items())]
        lines += ["# TYPE prc_blame_total counter"]
        lines += [f'prc_blame_total{{component="{k}"}} {v}' for k, v in sorted(engine.blame_total.items())]
        return "\n".join(lines) + "\n"

    return app
