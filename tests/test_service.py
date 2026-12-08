import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from prc.service.app import Engine, create_app
from prc.service.bundle import untrained


def png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def client():
    return TestClient(create_app(Engine(untrained(), "test")))


def test_review_returns_rules_facts_and_a_route(plans):
    c = client()
    p = plans[0]
    r = c.post("/v1/plans/review", json={"plan_id": "p1", "style": "A", "image_png_b64": png(255 * (1 - p.image))})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in ("approve", "reject", "review")
    assert [x["id"] for x in body["rules"]] == ["R1", "R2", "R3", "R4", "R5", "R6"]
    assert "confidence" in body and "facts" in body


def test_unknown_style_is_routed(plans):
    c = client()
    p = plans[-1]
    r = c.post("/v1/plans/review", json={"plan_id": "pb", "style": "B", "image_png_b64": png(255 * (1 - p.image))})
    assert r.json()["decision"] == "review"
    assert any("shadow" in x for x in r.json()["route_reasons"])


def test_bad_input_is_rejected():
    c = client()
    assert c.post("/v1/plans/review", json={"plan_id": "x", "style": "A", "image_png_b64": "bm90IGEgcG5n"}).status_code == 422
    small = png(np.zeros((10, 10)))
    assert c.post("/v1/plans/review", json={"plan_id": "x", "style": "A", "image_png_b64": small}).status_code == 422
    assert c.post("/v1/plans/nope/corrections", json={"types": {"0": "bedroom"}}).status_code == 404


def test_corrections_assign_blame_with_the_true_mask(plans):
    c = client()
    p = plans[2]
    c.post("/v1/plans/review", json={"plan_id": "p2", "style": "A", "image_png_b64": png(255 * (1 - p.image))})
    mask = png(p.mask)
    r = c.post("/v1/plans/p2/corrections", json={"mask_png_b64": mask, "types": {"0": "living"}})
    assert r.status_code == 200
    body = r.json()
    if body["verdict_was_wrong"]:
        assert abs(sum(body["shares"].values()) - 1.0) < 1e-9
        assert body["label_next"] in ("seg", "read")
        q = c.get("/v1/label-queue").json()
        assert "p2" in q[body["label_next"]]["plans"]
    assert "prc_decisions_total{decision=" in c.get("/metrics").text
