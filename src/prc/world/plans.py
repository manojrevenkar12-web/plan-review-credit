"""Synthetic floor plans with their own truth.

A plan is drawn in metres (wall centre lines, clear room rectangles, doors with widths) and then
rasterised into an image an applicant would submit and a label mask the lab keeps. Every number the
code cares about (area, clear dimension, door width, travel distance) is computed from the metres,
not the pixels, so pixel measurement has real quantisation error.

Two drafting styles: A (solid walls, swing doors, one tag font) is what the first models are trained
on; B (poche walls, sliding doors, another tag font, finer scale) arrives later from a new submitter.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TYPES = ["living", "bedroom", "kitchen", "bathroom", "storage", "hall"]
BG, WALL, DOOR = 0, 1, 2


def load_config(name: str = "world.json") -> dict:
    return json.loads((ROOT / "configs" / name).read_text())


def _glyphs() -> dict[str, np.ndarray]:
    """Tag glyphs (5x5) per drafting style. Style B is a different font: each glyph is the style-A
    glyph mirrored with two pixels changed, so a reader trained on A sees something close but wrong."""
    g = np.random.default_rng(20260).random((len(TYPES), 5, 5)) < 0.5
    g[:, 2, 2] = True
    out = {"A": g.astype(np.float32)}
    b = g[:, :, ::-1].copy()
    b[:, 0, 0] = ~b[:, 0, 0]
    b[:, 4, 4] = ~b[:, 4, 4]
    out["B"] = b.astype(np.float32)
    return out


GLYPHS = _glyphs()


@dataclass
class Plan:
    style: str
    m_per_px: float
    image: np.ndarray  # float32 (H, W), ink in [0, 1]
    mask: np.ndarray  # uint8 (H, W): 0 background, 1 wall, 2 door
    room_id: np.ndarray  # int16 (H, W): index of the clear room interior, -1 elsewhere
    door_id: np.ndarray  # int16 (H, W): index of the door opening, -1 elsewhere
    rooms: list[dict]
    doors: list[dict]
    gross_m2: float
    facts: dict = field(default_factory=dict)  # true facts, see true_facts()


def _bsp(rng, rect, cfg, t):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    lo, hi = cfg["min_room_m"], cfg["max_room_m"]
    can = max(w, h) >= 2 * lo + t
    must = max(w, h) > hi
    if not can or (not must and rng.random() < 0.55):
        return [rect]
    if w >= h:
        x = x0 + lo + t / 2 + (w - 2 * lo - t) * rng.beta(2.2, 2.2)
        return _bsp(rng, (x0, y0, x, y1), cfg, t) + _bsp(rng, (x, y0, x1, y1), cfg, t)
    y = y0 + lo + t / 2 + (h - 2 * lo - t) * rng.beta(2.2, 2.2)
    return _bsp(rng, (x0, y0, x1, y), cfg, t) + _bsp(rng, (x0, y, x1, y1), cfg, t)


def _assign_types(rng, rooms: list[dict]) -> None:
    order = sorted(range(len(rooms)), key=lambda i: -rooms[i]["area"])
    rooms[order[0]]["type"] = "living"
    rest = order[1:]
    for i in rest:
        r = rooms[i]
        lo, hi = sorted((r["x1"] - r["x0"], r["y1"] - r["y0"]))
        if hi / max(lo, 1e-6) > 2.3 and lo < 2.0:
            r["type"] = "hall"
    free = [i for i in rest if "type" not in rooms[i]]
    kitchens = [i for i in free if rooms[i]["area"] >= 5.0]
    if kitchens:
        k = kitchens[int(rng.integers(len(kitchens)))]
        rooms[k]["type"] = "kitchen"
        free.remove(k)
    baths = [i for i in free if rooms[i]["area"] >= 2.4]
    if baths:
        b = min(baths, key=lambda i: rooms[i]["area"] + rng.uniform(0, 3))
        rooms[b]["type"] = "bathroom"
        free.remove(b)
    for i in free:
        rooms[i]["type"] = "storage" if rooms[i]["area"] < 4.2 else "bedroom"


def _shared(a, b, t):
    """Shared wall between two centre-line rectangles: (orientation, coord, lo, hi) or None."""
    if abs(a[2] - b[0]) < 1e-9 or abs(b[2] - a[0]) < 1e-9:
        x = a[2] if abs(a[2] - b[0]) < 1e-9 else a[0]
        lo, hi = max(a[1], b[1]) + t / 2, min(a[3], b[3]) - t / 2
        return ("v", x, lo, hi) if hi - lo > 0 else None
    if abs(a[3] - b[1]) < 1e-9 or abs(b[3] - a[1]) < 1e-9:
        y = a[3] if abs(a[3] - b[1]) < 1e-9 else a[1]
        lo, hi = max(a[0], b[0]) + t / 2, min(a[2], b[2]) - t / 2
        return ("h", y, lo, hi) if hi - lo > 0 else None
    return None


def _place_door(rng, wall, width, a, b):
    o, c, lo, hi = wall
    if hi - lo < width + 0.3:
        return None
    m = rng.uniform(lo + 0.15 + width / 2, hi - 0.15 - width / 2)
    center = (c, m) if o == "v" else (m, c)
    return {"a": a, "b": b, "width": float(width), "orient": o, "center": center}


def travel_distances(rooms: list[dict], doors: list[dict], points_of) -> list[float]:
    """Longest route from any point in each room to the nearest exit.

    Rooms are convex in the true plan, so inside a room the route is a straight line between door
    centres. ``points_of(i)`` gives the candidate far points of room i (corners for the truth, pixel
    centres for a measured plan). Rooms without a route get infinity."""
    n = len(doors)
    dist = [np.inf] * n
    heap = [(0.0, k) for k, d in enumerate(doors) if d["b"] == -1]
    for _, k in heap:
        dist[k] = 0.0
    by_room: dict[int, list[int]] = {}
    for k, d in enumerate(doors):
        for r in (d["a"], d["b"]):
            if r >= 0:
                by_room.setdefault(r, []).append(k)
    heapq.heapify(heap)
    while heap:
        dk, k = heapq.heappop(heap)
        if dk > dist[k]:
            continue
        for r in (doors[k]["a"], doors[k]["b"]):
            for j in by_room.get(r, []):
                nd = dk + float(np.hypot(*np.subtract(doors[k]["center"], doors[j]["center"])))
                if nd < dist[j] - 1e-12:
                    dist[j] = nd
                    heapq.heappush(heap, (nd, j))
    out = []
    for i in range(len(rooms)):
        ks = [k for k in by_room.get(i, []) if np.isfinite(dist[k])]
        if not ks:
            out.append(float("inf"))
            continue
        pts = np.asarray(points_of(i), dtype=float)
        best = np.full(len(pts), np.inf)
        for k in ks:
            best = np.minimum(best, np.hypot(*(pts - np.asarray(doors[k]["center"])).T) + dist[k])
        out.append(float(best.max()))
    return out


def true_facts(rooms: list[dict], doors: list[dict], gross_m2: float) -> dict:
    corners = lambda i: [(rooms[i][a], rooms[i][b]) for a in ("x0", "x1") for b in ("y0", "y1")]  # noqa: E731
    travel = travel_distances(rooms, doors, corners)
    return {
        "rooms": [{"type": r["type"], "area": r["area"], "min_dim": r["min_dim"], "travel": travel[i]} for i, r in enumerate(rooms)],
        "doors": [{"width": d["width"], "a": d["a"], "b": d["b"]} for d in doors],
        "exits": sum(d["b"] == -1 for d in doors),
        "gross_m2": gross_m2,
    }


def make_plan(rng: np.random.Generator, style: str, cfg: dict | None = None) -> Plan:
    cfg = cfg or load_config()
    st = cfg["styles"][style]
    s, t, npx = st["m_per_px"], st["wall_m"], cfg["image_px"]
    ext = npx * s
    while True:
        W, H = rng.uniform(*cfg["building_m"], size=2)
        if max(W, H) < ext - 1.4:
            break
    ox, oy = rng.uniform(0.6, ext - W - 0.6), rng.uniform(0.6, ext - H - 0.6)
    cl = _bsp(rng, (ox, oy, ox + W, oy + H), cfg, t)
    rooms = []
    for x0, y0, x1, y1 in cl:
        r = {"x0": x0 + t / 2, "y0": y0 + t / 2, "x1": x1 - t / 2, "y1": y1 - t / 2, "cl": (x0, y0, x1, y1)}
        r["area"] = (r["x1"] - r["x0"]) * (r["y1"] - r["y0"])
        r["min_dim"] = min(r["x1"] - r["x0"], r["y1"] - r["y0"])
        rooms.append(r)
    _assign_types(rng, rooms)

    # interior doors: a random spanning tree over shared walls, plus a few extra
    walls = []
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            w = _shared(rooms[i]["cl"], rooms[j]["cl"], t)
            if w and w[3] - w[2] >= 1.3:
                walls.append((i, j, w))
    rng.shuffle(walls)
    # most architects avoid a bathroom door onto the kitchen: those walls go last
    wet = {"bathroom", "kitchen"}
    late = [w for w in walls if {rooms[w[0]]["type"], rooms[w[1]]["type"]} == wet and rng.random() > 0.2]
    walls = [w for w in walls if w not in late] + late
    parent = list(range(len(rooms)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    dm = cfg["door_m"]
    doors = []
    for i, j, w in walls:
        tree = find(i) != find(j)
        if tree or rng.random() < cfg["extra_door_p"]:
            narrow = rng.random() < dm["narrow_p"]
            d = _place_door(rng, w, rng.uniform(*(dm["narrow"] if narrow else dm["typical"])), i, j)
            if d:
                doors.append(d)
                parent[find(i)] = find(j)

    # exits on the outer wall, never from a bathroom or storage room
    outer = []
    for i, r in enumerate(rooms):
        if r["type"] in ("bathroom", "storage"):
            continue
        x0, y0, x1, y1 = r["cl"]
        for o, c, lo, hi, edge in (
            ("v", x0, y0 + t / 2, y1 - t / 2, abs(x0 - ox) < 1e-9),
            ("v", x1, y0 + t / 2, y1 - t / 2, abs(x1 - ox - W) < 1e-9),
            ("h", y0, x0 + t / 2, x1 - t / 2, abs(y0 - oy) < 1e-9),
            ("h", y1, x0 + t / 2, x1 - t / 2, abs(y1 - oy - H) < 1e-9),
        ):
            if edge and hi - lo >= 1.4:
                outer.append((i, (o, c, lo, hi)))
    order = rng.permutation(len(outer))
    n_exits = 2 if rng.random() < cfg["second_exit_p"] else 1
    used_rooms: set[int] = set()
    for k in order:
        if len(used_rooms) >= n_exits:
            break
        i, w = outer[k]
        if i in used_rooms:
            continue
        d = _place_door(rng, w, rng.uniform(*dm["exit"]), i, -1)
        if d:
            doors.append(d)
            used_rooms.add(i)

    plan = _rasterise(rng, style, cfg, rooms, doors, (ox, oy, W, H))
    plan.facts = true_facts(rooms, doors, (W + t) * (H + t))
    return plan


def _rasterise(rng, style, cfg, rooms, doors, bbox) -> Plan:
    st = cfg["styles"][style]
    s, t, npx = st["m_per_px"], st["wall_m"], cfg["image_px"]
    c = (np.arange(npx) + 0.5) * s
    X, Y = np.meshgrid(c, c)  # X varies along columns, Y along rows
    mask = np.zeros((npx, npx), np.uint8)
    for r in rooms:
        x0, y0, x1, y1 = r["cl"]
        for xe, ya, yb in ((x0, y0, y1), (x1, y0, y1)):
            mask[(np.abs(X - xe) <= t / 2) & (Y >= ya - t / 2) & (Y <= yb + t / 2)] = WALL
        for ye, xa, xb in ((y0, x0, x1), (y1, x0, x1)):
            mask[(np.abs(Y - ye) <= t / 2) & (X >= xa - t / 2) & (X <= xb + t / 2)] = WALL
    door_id = np.full((npx, npx), -1, np.int16)
    for k, d in enumerate(doors):
        cx, cy = d["center"]
        if d["orient"] == "v":
            sel = (np.abs(X - cx) <= t / 2) & (np.abs(Y - cy) <= d["width"] / 2)
        else:
            sel = (np.abs(Y - cy) <= t / 2) & (np.abs(X - cx) <= d["width"] / 2)
        mask[sel] = DOOR
        door_id[sel] = k
    room_id = np.full((npx, npx), -1, np.int16)
    for i, r in enumerate(rooms):
        sel = (X > r["x0"]) & (X < r["x1"]) & (Y > r["y0"]) & (Y < r["y1"]) & (mask == BG)
        room_id[sel] = i

    img = np.zeros((npx, npx), np.float32)
    wall = mask == WALL
    if st["walls"] == "solid":
        img[wall] = 0.95
    else:  # poche: outline dark, fill light
        pad = np.pad(wall, 1)
        inner = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        img[wall & ~inner] = 0.9
        img[wall & inner] = 0.42
    for d in doors:
        cx, cy = d["center"]
        w = d["width"]
        if st["doors"] == "swing":
            # quarter arc into room a, hinged at one end of the opening
            ra = rooms[d["a"]]
            if d["orient"] == "v":
                hx, hy = cx, cy - w / 2
                side = -1 if (ra["x0"] + ra["x1"]) / 2 < cx else 1
                sel = (np.abs(np.hypot(X - hx, Y - hy) - w) < s * 0.55) & ((X - cx) * side > t / 2) & (Y >= hy)
                leaf = (np.abs(Y - hy) < s * 0.5) & ((X - cx) * side > t / 2) & ((X - cx) * side < t / 2 + w)
            else:
                hx, hy = cx - w / 2, cy
                side = -1 if (ra["y0"] + ra["y1"]) / 2 < cy else 1
                sel = (np.abs(np.hypot(X - hx, Y - hy) - w) < s * 0.55) & ((Y - cy) * side > t / 2) & (X >= hx)
                leaf = (np.abs(X - hx) < s * 0.5) & ((Y - cy) * side > t / 2) & ((Y - cy) * side < t / 2 + w)
            img[sel & (mask == BG)] = np.maximum(img[sel & (mask == BG)], 0.55)
            img[leaf & (mask == BG)] = np.maximum(img[leaf & (mask == BG)], 0.6)
        else:  # sliding: one thin line through the opening
            if d["orient"] == "v":
                sel = (np.abs(X - cx) <= s * 0.5) & (np.abs(Y - cy) <= w / 2)
            else:
                sel = (np.abs(Y - cy) <= s * 0.5) & (np.abs(X - cx) <= w / 2)
            img[sel] = 0.62
    glyphs = GLYPHS[st["glyphs"]]
    for i, r in enumerate(rooms):
        # wet-room hatching and furniture outlines: clutter the reader and segmenter must ignore
        inside = room_id == i
        if r["type"] in ("bathroom", "kitchen"):
            hatch = inside & ((np.add.outer(np.arange(npx), np.arange(npx)) % 4) == 0)
            img[hatch] = np.maximum(img[hatch], 0.22)
        if r["type"] in ("bedroom", "living") and rng.random() < 0.7:
            fw, fh = rng.uniform(0.8, 1.6), rng.uniform(0.6, 1.2)
            fx = rng.uniform(r["x0"] + 0.1, max(r["x0"] + 0.11, r["x1"] - fw - 0.1))
            fy = rng.uniform(r["y0"] + 0.1, max(r["y0"] + 0.11, r["y1"] - fh - 0.1))
            box = (X >= fx) & (X <= fx + fw) & (Y >= fy) & (Y <= fy + fh)
            edge = box & ~((X >= fx + s) & (X <= fx + fw - s) & (Y >= fy + s) & (Y <= fy + fh - s))
            img[edge & inside] = np.maximum(img[edge & inside], 0.38)
        cxp = int(((r["x0"] + r["x1"]) / 2) / s)
        cyp = int(((r["y0"] + r["y1"]) / 2) / s)
        r["tag_px"] = (cyp, cxp)
        g = glyphs[TYPES.index(r["type"])]
        img[cyp - 2 : cyp + 3, cxp - 2 : cxp + 3] = np.maximum(img[cyp - 2 : cyp + 3, cxp - 2 : cxp + 3], g * 0.85)
    ox, oy, W, H = bbox
    dy = int((oy - 0.45) / s)
    if dy >= 1:  # a dimension line under the building
        xa, xb = int(ox / s), int((ox + W) / s)
        img[dy, xa:xb] = np.maximum(img[dy, xa:xb], 0.5)
        img[dy - 1 : dy + 2, xa] = 0.5
        img[dy - 1 : dy + 2, min(xb, npx - 1)] = 0.5
    img += rng.normal(0, cfg["noise_sd"], img.shape).astype(np.float32)
    specks = rng.integers(0, npx, size=(12, 2))
    img[specks[:, 0], specks[:, 1]] = 0.8
    img = np.clip(img, 0, 1).astype(np.float32)
    for r in rooms:
        r.pop("cl", None)
    return Plan(style, s, img, mask, room_id, door_id, rooms, doors, (bbox[2] + t) * (bbox[3] + t))
