"""From a wall/door mask to the facts the code needs.

The measurer finds rooms (enclosed free space), doors (door pixels in a wall) and exits (doors that
reach the outside), then measures them in metres using a scale per drafting style. Its own error
comes from pixels (a clear width is known only to about half a pixel) and from the scale it assumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..world.plans import BG, DOOR, WALL, Plan, travel_distances

MIN_ROOM_M2 = 0.9
MIN_DOOR_M = 0.45
FOUR = ndimage.generate_binary_structure(2, 1)
EIGHT = ndimage.generate_binary_structure(2, 2)


@dataclass
class Layout:
    """Rooms and doors found in a mask, in pixels."""

    room_labels: np.ndarray  # int32 (H, W): room index + 1, 0 elsewhere
    outside: np.ndarray  # bool (H, W)
    rooms_px: list[np.ndarray]  # pixel coordinates (row, col) per room
    doors: list[dict]  # {"a", "b", "px": coords, "center_px", "extent_px"}
    building_px: int
    centers: list[tuple[int, int]] = field(default_factory=list)


def clean(mask: np.ndarray, barrier: np.ndarray | None = None) -> np.ndarray:
    """Keep only the connected wall-and-door structure; stray wall or door pixels inside rooms
    (furniture, hatching, scan specks read as ink) become background. A building's walls are one
    connected network, so anything not attached to its largest piece is noise."""
    ink = mask != BG
    lab, n = ndimage.label(ink if barrier is None else ink | barrier, EIGHT)
    if n <= 1:
        return mask
    sizes = ndimage.sum_labels(lab > 0, lab, index=np.arange(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.5 * sizes.max()))
    out = mask.copy()
    out[ink & ~keep] = BG
    return out


def find_layout(mask: np.ndarray, m_per_px: float, barrier: np.ndarray | None = None) -> Layout:
    """Rooms, doors and exits in a wall/door mask.

    ``barrier`` (optional) marks pixels that might be wall or door even if background is the most
    likely class; rooms may not leak through them, so a door the segmenter is unsure about still
    separates two rooms."""
    mask = clean(mask, barrier)
    closed = mask != BG
    free = ~closed
    if barrier is not None:
        free &= ~barrier
    lab, n = ndimage.label(free, FOUR)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    outside = np.isin(lab, list(border))
    min_px = MIN_ROOM_M2 / (m_per_px**2)
    rooms_px, room_labels = [], np.zeros(mask.shape, np.int32)
    sizes = ndimage.sum_labels(free, lab, index=np.arange(1, n + 1))
    for k in range(1, n + 1):
        if k in border or sizes[k - 1] < min_px:
            continue
        sel = lab == k
        room_labels[sel] = len(rooms_px) + 1
        rooms_px.append(np.argwhere(sel))
    centers = [tuple(int(v) for v in np.round(p.mean(0))) for p in rooms_px]
    # a room's tag sits at its centre; for a non-convex blob use the pixel nearest the mean
    for i, p in enumerate(rooms_px):
        if room_labels[centers[i]] != i + 1:
            j = int(np.argmin(np.hypot(*(p - np.asarray(centers[i])).T)))
            centers[i] = (int(p[j, 0]), int(p[j, 1]))
    dlab, dn = ndimage.label(mask == DOOR, EIGHT)
    doors = []
    for k in range(1, dn + 1):
        sel = dlab == k
        px = np.argwhere(sel)
        if len(px) < 2:
            continue
        ring = ndimage.binary_dilation(sel, EIGHT, iterations=2) & ~sel & ~closed
        near = [int(v) - 1 for v in np.unique(room_labels[ring]) if v > 0]
        out = bool(outside[ring].any())
        if out and near:
            a, b = near[0], -1
        elif len(near) >= 2:
            a, b = near[0], near[1]
        else:
            continue
        op = _opening(mask, px)
        if op is None or op[0] * m_per_px < MIN_DOOR_M:
            continue  # not an opening in a wall, or a notch where walls meet
        doors.append({"a": a, "b": b, "px": px, "center_px": op[1], "extent_px": op[0]})
    building_px = int((~outside).sum())
    return Layout(room_labels, outside, rooms_px, doors, building_px, centers)


def _run(line: np.ndarray, c: int, reach: int) -> int | None:
    """Length of the non-wall run through index c, if walls bound it on both sides within reach."""
    if line[c] == WALL:
        return None
    lo = c
    while line[lo - 1] != WALL if lo - 1 >= 0 else False:
        lo -= 1
        if c - lo > reach:
            return None
    hi = c
    while line[hi + 1] != WALL if hi + 1 < len(line) else False:
        hi += 1
        if hi - c > reach:
            return None
    if lo == 0 or hi == len(line) - 1:
        return None
    return hi - lo + 1


def _opening(mask: np.ndarray, px: np.ndarray, reach: int = 12) -> tuple[int, np.ndarray] | None:
    """Clear opening of a door in pixels and its centre: the shortest run of non-wall pixels, through
    a door pixel, that walls close on both sides (wall end to wall end), taken at the door pixel
    nearest the blob's centre that has one. The wall line, not the outline of the door pixels,
    decides where and in which direction to measure, so a door leaf or swing arc read as door does
    not bend the measurement. None if no wall closes it: not a door in a wall."""
    centre = px.mean(0)
    best = None
    for y, x in px[np.argsort(np.hypot(*(px - centre).T))][:12]:
        runs = [r for r in (_run(mask[y, :], x, reach), _run(mask[:, x], y, reach)) if r is not None]
        if runs:
            best = (min(runs), np.array([y, x], float))
            break
    return best


def orphan_rooms(layout: Layout) -> int:
    """Rooms no door reaches. A real dwelling has none, so a count above zero means a door was
    missed or a wall was invented: a consistency check the router uses."""
    reached = {d["a"] for d in layout.doors} | {d["b"] for d in layout.doors}
    return sum(1 for i in range(len(layout.rooms_px)) if i not in reached)


def _clear_dims(p: np.ndarray) -> tuple[int, int]:
    """Clear width (along x) and depth (along y) in pixels: the typical row and column runs, robust
    to stray pixels. A row's pixel count is the width; a column's is the depth."""
    per_row = np.bincount(p[:, 0] - p[:, 0].min())
    per_col = np.bincount(p[:, 1] - p[:, 1].min())
    return int(np.median(per_row[per_row > 0])), int(np.median(per_col[per_col > 0]))


def measure(layout: Layout, types: list[str], scale: float, offset: float = 0.0, door: tuple[float, float] | None = None) -> dict:
    """Facts in metres from a layout, a type per room, a metres-per-pixel scale, a clear-dimension
    offset (metres added to every clear dimension) and a door calibration (metres per pixel of
    opening, offset). The calibration learns all three per drafting style."""
    door = door or (scale, 0.0)
    rooms = []
    for i, p in enumerate(layout.rooms_px):
        w, d = _clear_dims(p)
        a, b = w * scale + offset, d * scale + offset
        area = len(p) * scale**2 * (a * b) / max((w * scale) * (d * scale), 1e-9)
        rooms.append({"type": types[i], "area": float(area), "min_dim": float(min(a, b))})
    doors = []
    for d in layout.doors:
        doors.append({"width": float(d["extent_px"] * door[0] + door[1]), "a": d["a"], "b": d["b"],
                      "center": (float(d["center_px"][1] * scale), float(d["center_px"][0] * scale))})  # fmt: skip

    def points_of(i):
        p = layout.rooms_px[i]
        if len(p) > 160:
            p = p[:: len(p) // 160 + 1]
        return (p[:, ::-1] + 0.5) * scale

    travel = travel_distances(rooms, doors, points_of)
    for r, t in zip(rooms, travel, strict=True):
        r["travel"] = t
    return {
        "rooms": rooms,
        "doors": [{"width": d["width"], "a": d["a"], "b": d["b"]} for d in doors],
        "exits": sum(d["b"] == -1 for d in doors),
        "gross_m2": float(layout.building_px * scale**2),
    }


def match_rooms(layout: Layout, plan: Plan) -> list[tuple[int, float]]:
    """For each found room: (true room index or -1, IoU with it). Lab-only: reads the truth."""
    out = []
    for p in layout.rooms_px:
        ids = plan.room_id[p[:, 0], p[:, 1]]
        ids = ids[ids >= 0]
        if len(ids) == 0:
            out.append((-1, 0.0))
            continue
        k = int(np.bincount(ids).argmax())
        inter = int((ids == k).sum())
        union = len(p) + int((plan.room_id == k).sum()) - inter
        out.append((k, inter / union))
    return out


def match_doors(layout: Layout, plan: Plan) -> list[int]:
    out = []
    for d in layout.doors:
        ids = plan.door_id[d["px"][:, 0], d["px"][:, 1]]
        ids = ids[ids >= 0]
        out.append(int(np.bincount(ids).argmax()) if len(ids) else -1)
    return out
