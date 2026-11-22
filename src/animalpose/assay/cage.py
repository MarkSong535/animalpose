"""Whether each cup holds an animal, seen from the side (port of ``rust/src/assay/cage.rs``): the side
camera looks through the cup's wire, so an animal inside darkens the cup's interior in most frames,
while an empty cup shows only its bars.

For each cup, over frames sampled across the side video: the share of the interior (a narrower
cylinder inside the cup, projected through the calibrated side camera) darker than ``dark_rel``
times the median grey of the cup's outline around it. The cup is occupied when the median of that
share is above ``occupied_dark``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from animalpose.assay import camera as cam_ops
from animalpose.assay._compat import TAU, as_usize
from animalpose.assay.config import Cage, Cup

INTERIOR_RADIUS = 0.7  # the interior measured: this share of the cup's radius...
INTERIOR_HEIGHT = (0.04, 0.6)  # ...between these shares of its height


@dataclass
class CupState:
    """What the side view shows of one cup."""

    dark: float  # median share of the interior that is dark
    occupied: bool  # dark is above cage.occupied_dark


def convex_hull(pts: list) -> list:
    """``convex_hull`` (Andrew's monotone chain), counter-clockwise in image coordinates' math sense."""
    p = sorted((float(a), float(b)) for a, b in pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and cross(h[-2], h[-1], q) <= 0.0:
                h.pop()
            h.append(q)
        h.pop()
        return h

    return half(p) + half(list(reversed(p)))


def inside(outline: list, pts: np.ndarray) -> np.ndarray:
    """``cv2.pointPolygonTest(outline, p) >= 0`` for a convex outline, over points ``(..., 2)``."""
    ok = np.ones(pts.shape[:-1], bool)
    for i in range(len(outline)):
        a, b = outline[i], outline[(i + 1) % len(outline)]
        ok &= (b[0] - a[0]) * (pts[..., 1] - a[1]) - (b[1] - a[1]) * (pts[..., 0] - a[0]) >= 0.0
    return ok


def cylinder(cam, cup: Cup, radius: float, z: tuple[float, float]) -> list:
    """The image outline of a cylinder of ``radius`` around the cup's axis, between two heights."""
    pts = []
    for h in z:
        for i in range(48):
            a = i / 48.0 * TAU
            pts.append([cup.center[0] + radius * math.cos(a), cup.center[1] + radius * math.sin(a), h])
    return convex_hull([tuple(p) for p in cam_ops.project(cam, np.array(pts))])


def pixels(outline: list, w: int, h: int) -> np.ndarray:
    """The pixels (row-major indices) inside ``outline``, within an image of ``w × h``."""
    xs = [p[0] for p in outline]
    ys = [p[1] for p in outline]
    x0, x1 = min(xs, default=math.inf), max(xs, default=-math.inf)
    y0, y1 = min(ys, default=math.inf), max(ys, default=-math.inf)

    def clamp(v, hi):
        return min(as_usize(max(v, 0.0)), hi)

    ya, yb = clamp(math.floor(y0) if math.isfinite(y0) else y0, h), clamp(math.ceil(y1) if math.isfinite(y1) else y1, h)
    xa, xb = clamp(math.floor(x0) if math.isfinite(x0) else x0, w), clamp(math.ceil(x1) if math.isfinite(x1) else x1, w)
    if yb <= ya or xb <= xa:
        return np.zeros(0, np.int64)
    yy, xx = np.mgrid[ya:yb, xa:xb]
    pts = np.stack([xx + 0.5, yy + 0.5], -1).astype(np.float64)
    ok = inside(outline, pts)
    return (yy[ok] * w + xx[ok]).astype(np.int64)


def _median(v: np.ndarray) -> float | None:
    """The upper middle value."""
    if len(v) == 0:
        return None
    return float(np.sort(v)[len(v) // 2])


def occupancy(frames: list[np.ndarray], cam, cups: list[Cup], cfg: Cage) -> list[CupState]:
    """``occupancy``: the state of every cup over ``frames`` (grey side-view frames)."""
    out = []
    for cup in cups:
        if not frames:
            out.append(CupState(math.nan, False))
            continue
        h, w = frames[0].shape
        z = (INTERIOR_HEIGHT[0] * cup.height, INTERIOR_HEIGHT[1] * cup.height)
        interior = pixels(cylinder(cam, cup, INTERIOR_RADIUS * cup.radius, z), w, h)
        around = pixels(cylinder(cam, cup, cup.radius, (0.0, cup.height)), w, h)
        around = around[~np.isin(around, interior)]
        shares = []
        for f in frames:
            if f.shape != (h, w) or len(interior) == 0 or len(around) == 0:
                continue
            flat = f.ravel()
            level = _median(flat[around].astype(np.float64))
            level = 255.0 if level is None else level
            dark = int((flat[interior].astype(np.float64) < cfg.dark_rel * level).sum())
            shares.append(dark / len(interior))
        dark = _median(np.array(shares))
        dark = math.nan if dark is None else dark
        out.append(CupState(dark=dark, occupied=dark > cfg.occupied_dark))
    return out
