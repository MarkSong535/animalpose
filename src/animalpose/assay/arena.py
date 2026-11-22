"""Arena geometry: named zones, the floor, and the layout file that caches them per camera setup
(port of ``rust/src/assay/arena.rs``).

A layout is found once per setup (from the calibration, by the arena network, or by classical vision
on the median background, see :mod:`animalpose.assay.maze`) and saved as ``zones/<rig>.json`` with a
picture to check by eye. A file with ``"source": "manual"`` is a hand-edited layout and always wins.

Images are ``uint8`` arrays ``(h, w)``; masks are ``uint8`` 0/1 arrays of the same shape.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from animalpose.assay import camera as cam_ops
from animalpose.assay._compat import as_usize, deg, rad, rem_euclid, rround, rround_arr, seqsum

# The current way automatic layouts are found; a cached layout from an older method is found again.
METHOD = 3
# Share of the track a candidate must hold, and how far past its edge a position still counts.
TRACK_INSIDE = 0.95
TRACK_SLACK = 0.03


# MARK: Polygons and layouts


def contains(poly, pts) -> np.ndarray:
    """``Polygon::contains`` (even-odd) for points ``(..., 2)``."""
    pts = np.asarray(pts, np.float64)
    px, py = pts[..., 0], pts[..., 1]
    inside = np.zeros(px.shape, bool)
    v = [tuple(map(float, p)) for p in poly]
    j = len(v) - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(len(v)):
            a, b = v[i], v[j]
            cross = ((a[1] > py) != (b[1] > py)) & (px < (b[0] - a[0]) * (py - a[1]) / (b[1] - a[1]) + a[0])
            inside ^= cross
            j = i
    return inside


def contains1(poly, p) -> bool:
    return bool(contains(poly, np.asarray(p, np.float64)))


def segment_distance(p, a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    len2 = dx * dx + dy * dy
    t = min(max(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2, 0.0), 1.0) if len2 > 0.0 else 0.0
    ex, ey = p[0] - a[0] - t * dx, p[1] - a[1] - t * dy
    return math.sqrt(ex * ex + ey * ey)


def edge_distance(poly, p) -> float:
    out = math.inf
    for i in range(len(poly)):
        d = segment_distance(p, poly[i], poly[(i + 1) % len(poly)])
        out = d if out != out else (out if d != d else min(out, d))
    return out


@dataclass
class Zone:
    """A named region and what kind of place it is (``center``, ``open_arm``, ...)."""

    name: str
    kind: str
    polygon: list  # [[x, y], ...]


@dataclass
class Layout:
    """The cached geometry of one camera setup, in top-image pixels (``Layout``)."""

    rig: str = ""
    method: int = 0
    source: str = ""  # auto, model or manual (edited by hand; never overwritten)
    status: str = ""  # ok, or needs_review
    reason: str = ""
    image_size: list = field(default_factory=lambda: [0, 0])
    floor: list = field(default_factory=list)  # corners in order around the floor
    zones: list = field(default_factory=list)
    finder: str = ""
    wall_scores: dict = field(default_factory=dict)

    def zone(self, p) -> Zone | None:
        return next((z for z in self.zones if contains1(z.polygon, p)), None)

    def zone_index(self, pts: np.ndarray) -> np.ndarray:
        """The first zone holding each point ``(n, 2)``, ``-1`` for none (or a NaN point)."""
        out = np.full(len(pts), -1, np.int64)
        for i in range(len(self.zones) - 1, -1, -1):
            out[contains(self.zones[i].polygon, pts)] = i
        return out

    def covers(self, p) -> bool:
        return any(contains1(z.polygon, p) for z in self.zones)

    def outside_by(self, p) -> float:
        """Distance from ``p`` to the nearest zone, 0 inside one."""
        if self.covers(p):
            return 0.0
        out = math.inf
        for z in self.zones:
            d = edge_distance(z.polygon, p)
            out = d if out != out else (out if d != d else min(out, d))
        return out

    def to_json(self) -> dict:
        """The ``Serialize`` form, fields in the Rust struct's order."""
        return {
            "rig": self.rig, "method": int(self.method), "source": self.source, "status": self.status,
            "reason": self.reason, "image_size": [int(v) for v in self.image_size],
            "floor": [[float(p[0]), float(p[1])] for p in self.floor],
            "zones": [{"name": z.name, "kind": z.kind, "polygon": [[float(p[0]), float(p[1])] for p in z.polygon]}
                      for z in self.zones],
            "finder": self.finder,
            "wall_scores": {k: float(v) for k, v in sorted(self.wall_scores.items())},
        }

    @classmethod
    def from_json(cls, d: dict) -> Layout:
        if not isinstance(d, dict):
            raise ValueError("a layout must be a JSON object")
        zones = []
        for z in d.get("zones") or []:
            zones.append(Zone(str(z["name"]), str(z["kind"]), [[float(p[0]), float(p[1])] for p in z["polygon"]]))
        return cls(
            rig=d.get("rig") or "", method=int(d.get("method") or 0), source=d.get("source") or "",
            status=d.get("status") or "", reason=d.get("reason") or "",
            image_size=list(d.get("image_size") or [0, 0]),
            floor=[[float(p[0]), float(p[1])] for p in d.get("floor") or []], zones=zones,
            finder=d.get("finder") or "", wall_scores=dict(d.get("wall_scores") or {}),
        )

    @classmethod
    def load(cls, path: Path) -> Layout | None:
        """``Layout::load``: the layout at ``path``, ``None`` when there is none."""
        try:
            text = Path(path).read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise ValueError(f"cannot open {path}") from exc
        try:
            return cls.from_json(json.loads(text))
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"cannot read {path}") from exc


# MARK: Floor homography


def solve(a: list[float], b: list[float], n: int) -> list[float] | None:
    """``dense::solve``: Gaussian elimination with partial pivoting (the last of equal pivots)."""
    m = list(a)
    x = list(b)
    for col in range(n):
        pivot = col
        for i in range(col, n):
            if abs(m[i * n + col]) >= abs(m[pivot * n + col]):
                pivot = i
        if m[pivot * n + col] == 0.0 or not math.isfinite(m[pivot * n + col]):
            return None
        if pivot != col:
            for j in range(n):
                m[col * n + j], m[pivot * n + j] = m[pivot * n + j], m[col * n + j]
            x[col], x[pivot] = x[pivot], x[col]
        d = m[col * n + col]
        for i in range(col + 1, n):
            f = m[i * n + col] / d
            if f == 0.0:
                continue
            for j in range(col, n):
                m[i * n + j] -= f * m[col * n + j]
            x[i] -= f * x[col]
    for i in range(n - 1, -1, -1):
        s = x[i]
        for j in range(i + 1, n):
            s -= m[i * n + j] * x[j]
        x[i] = s / m[i * n + i]
    return x


def homography(src, dst) -> list[list[float]]:
    """The homography mapping ``src`` onto ``dst`` (four point pairs), row-major 3×3."""
    if len(src) != 4 or len(dst) != 4:
        raise ValueError("a homography needs four point pairs")
    a: list[float] = []
    b: list[float] = []
    for s, d in zip(src, dst):
        s0, s1, d0, d1 = float(s[0]), float(s[1]), float(d[0]), float(d[1])
        a += [s0, s1, 1.0, 0.0, 0.0, 0.0, -d0 * s0, -d0 * s1]
        b.append(d0)
        a += [0.0, 0.0, 0.0, s0, s1, 1.0, -d1 * s0, -d1 * s1]
        b.append(d1)
    h = solve(a, b, 8)
    if h is None:
        raise ValueError("the floor corners are degenerate")
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]]


def apply(h, p: np.ndarray) -> np.ndarray:
    """``apply`` over points ``(..., 2)``."""
    p = np.asarray(p, np.float64)
    x, y = p[..., 0], p[..., 1]
    w = h[2][0] * x + h[2][1] * y + h[2][2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([(h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w], -1)


def _len(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


@dataclass
class Floor:
    """Maps top-image pixels to floor coordinates ``(u, v)`` in ``[0, 1]²`` (``Floor``)."""

    h: list
    size: tuple[float, float]  # floor length and width, in the units distances are reported in

    def uv(self, image) -> np.ndarray:
        return apply(self.h, image)

    @classmethod
    def from_corners(cls, corners) -> Floor:
        h = homography(corners, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        c = corners
        return cls(h, ((_len(c[0], c[1]) + _len(c[3], c[2])) / 2.0, (_len(c[1], c[2]) + _len(c[0], c[3])) / 2.0))

    @classmethod
    def from_camera(cls, top, width: float, height: float) -> Floor:
        """The floor of a calibrated box seen by the top camera, through the plane at ``height``."""
        corners = [cam_ops.project1(top, (x, y, height)) for x, y in box_corners(width)]
        floor = cls.from_corners(corners)
        floor.size = (1.0, width)
        return floor


def box_corners(width: float):
    w = width / 2.0
    return [(-0.5, -w), (0.5, -w), (0.5, w), (-0.5, w)]


def box_uv(p, width: float) -> tuple[float, float]:
    """Box coordinates ``(x, y)`` to ``(u, v)``."""
    return (p[0] + 0.5, p[1] / width + 0.5)


# MARK: Masks


def _dilate(mask: np.ndarray, k: int) -> np.ndarray:
    """``fast_dilate``: a ``k × k`` square, outside the image unset."""
    if k <= 1 or mask.size == 0:
        return mask.copy()
    return cv2.dilate(mask, np.ones((k, k), np.uint8))


def _erode(mask: np.ndarray, k: int) -> np.ndarray:
    """``fast_erode``: a ``k × k`` square, outside the image set."""
    if k <= 1 or mask.size == 0:
        return mask.copy()
    return cv2.erode(mask, np.ones((k, k), np.uint8))


def _close(mask: np.ndarray, k: int) -> np.ndarray:
    return _erode(_dilate(mask, k), k)


def morph_open(mask: np.ndarray, k: int) -> np.ndarray:
    return _dilate(_erode(mask, k), k)


def morph_close(mask: np.ndarray, k: int) -> np.ndarray:
    return _erode(_dilate(mask, k), k)


_EIGHT = np.ones((3, 3), bool)


def label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected labels in raster order of first pixels: 0 background, 1..=n components."""
    labels, n = ndimage.label(mask > 0, structure=_EIGHT)
    return labels, int(n)


def component_at(mask: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """The component of ``mask`` holding pixel ``seed`` ``(x, y)``, as a 0/1 mask."""
    x, y = seed
    if mask[y, x] == 0:
        return np.zeros_like(mask, np.uint8)
    labels, _ = label(mask)
    return (labels == labels[y, x]).astype(np.uint8)


def largest(mask: np.ndarray) -> np.ndarray:
    """The largest 8-connected component (the first of equals), as a 0/1 mask."""
    labels, n = label(mask)
    if n == 0:
        return np.zeros_like(mask, np.uint8)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    sizes[0] = 0
    return (labels == int(np.argmax(sizes))).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Background pixels not reachable (4-connected) from the border become foreground."""
    return ndimage.binary_fill_holes(mask > 0).astype(np.uint8)


def _border(mask: np.ndarray) -> np.ndarray:
    """The border pixels as Rust lists them: top and bottom rows per x, then left and right per y."""
    h, w = mask.shape
    xs = np.arange(w)
    ys = np.arange(h)
    top_bottom = np.stack([mask[0, xs], mask[h - 1, xs]], 1).ravel()
    left_right = np.stack([mask[ys, 0], mask[ys, w - 1]], 1).ravel()
    return np.concatenate([top_bottom, left_right])


def border_share(mask: np.ndarray) -> float:
    edge = _border(mask)
    return int((edge > 0).sum()) / len(edge)


def polygon_area(c) -> float:
    n = len(c)
    terms = [c[i][0] * c[(i + 1) % n][1] - c[(i + 1) % n][0] * c[i][1] for i in range(n)]
    return abs(seqsum(terms)) / 2.0


def rect_fill(mask: np.ndarray) -> float:
    area = float(int((mask > 0).sum()))
    c = floor_from_mask(mask)
    return area / max(polygon_area(c), 1.0) if c is not None else 0.0


def side_lengths(c) -> tuple[float, float]:
    return ((_len(c[0], c[1]) + _len(c[3], c[2])) / 2.0, (_len(c[1], c[2]) + _len(c[0], c[3])) / 2.0)


def _oriented_box(px: np.ndarray, py: np.ndarray, quantiles: tuple[float, float] | None):
    """The PCA-oriented box of points over their extent (or two quantiles of it)."""
    n = float(len(px))
    c = (seqsum(px) / n, seqsum(py) / n)
    dx, dy = px - c[0], py - c[1]
    sxx, sxy, syy = seqsum(dx * dx), seqsum(dx * dy), seqsum(dy * dy)
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    u = (math.cos(theta), math.sin(theta))
    v = (-math.sin(theta), math.cos(theta))

    def rng(a):
        s = dx * a[0] + dy * a[1]
        if quantiles is None:
            return float(np.min(s)), float(np.max(s))
        s = np.sort(s)
        return float(s[int((len(s) - 1) * quantiles[0])]), float(s[int((len(s) - 1) * quantiles[1])])

    (u0, u1), (v0, v1) = rng(u), rng(v)

    def at(a, b):
        return [c[0] + a * u[0] + b * v[0], c[1] + a * u[1] + b * v[1]]

    return [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)]


def floor_from_mask(mask: np.ndarray):
    """The floor of a rectangular arena: the oriented box (by PCA) of the mask, corners in order."""
    ys, xs = np.nonzero(mask > 0)
    if len(xs) < 16:
        return None
    return _oriented_box(xs + 0.5, ys + 0.5, None)


def track_box(track: np.ndarray):
    """The oriented box of the track's 2nd–98th percentile extent."""
    if len(track) < 20:
        return None
    return _oriented_box(track[:, 0].astype(np.float64), track[:, 1].astype(np.float64), (0.02, 0.98))


def share_inside(mask: np.ndarray, track: np.ndarray) -> float:
    h, w = mask.shape
    x = np.trunc(track[:, 0]).astype(np.int64)
    y = np.trunc(track[:, 1]).astype(np.int64)
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    inside = int((mask[y[ok], x[ok]] > 0).sum())
    return inside / max(len(track), 1)


def sobel(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sobel gradients ``(gx, gy)`` with the border replicated (``sobel``)."""
    v = np.pad(np.asarray(img, np.float64), 1, mode="edge")
    tl, tc, tr = v[:-2, :-2], v[:-2, 1:-1], v[:-2, 2:]
    ml, mr = v[1:-1, :-2], v[1:-1, 2:]
    bl, bc, br = v[2:, :-2], v[2:, 1:-1], v[2:, 2:]
    gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
    gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)
    return gx, gy


# MARK: Finding the arena


@dataclass
class Found:
    """An arena found in the background, and how sure the finder is about it."""

    mask: np.ndarray
    method: str  # walls or brightness
    floor: list | None
    doubts: list[str]


def arena_around(bg: np.ndarray, track: np.ndarray) -> np.ndarray | None:
    found = find_arena(bg, track, "any")
    return None if found is None else found.mask


def find_arena(bg: np.ndarray, track, shape: str, inside: float = TRACK_INSIDE) -> Found | None:
    """``find_arena``: the arena as the smallest region of the background that encloses the track.

    ``shape`` is ``box`` (a rectangular box) or ``any``."""
    from animalpose.assay.maze import blur5

    track = np.asarray(track, np.float64).reshape(-1, 2)
    h, w = bg.shape
    if len(track) < 20 or w < 8 or h < 8:
        return None
    candidates: list[tuple[np.ndarray, str]] = []
    _wall_candidates(bg, blur5, track, candidates)
    _brightness_candidates(bg, track, candidates)
    slack = max(as_usize(rround(w * TRACK_SLACK)), 3) | 1
    valid = []
    for mask, method in candidates:
        area = int((mask > 0).sum())
        if area == 0 or area > 0.95 * (w * h):
            continue
        if shape == "box" and rect_fill(mask) < 0.8:
            continue
        if share_inside(_dilate(mask, slack), track) < inside:
            continue
        valid.append((area, border_share(mask) > 0.01, mask, method))
    if not valid:
        return None
    valid.sort(key=lambda v: (v[1], v[0]))
    _, off_image, mask, method = valid[0]
    floor = None
    if shape == "box":
        floor = box_floor(bg, mask)
        if floor is None:
            floor = floor_from_mask(mask)
    doubts = []
    if off_image:
        doubts.append("the arena runs off the image, so it may include the table; check the zones picture")
    if shape == "box":
        walked = track_box(track)
        if floor is not None and walked is not None:
            a, t = side_lengths(floor), side_lengths(walked)
            if t[0] < 0.5 * a[0] or t[1] < 0.5 * a[1]:
                doubts.append(
                    f"the animal walked only {100.0 * t[0] / a[0]:.0f}% × {100.0 * t[1] / a[1]:.0f}% of the arena's "
                    "extent; check that it is not the table")
    return Found(mask=mask, method=method, floor=floor, doubts=doubts)


def _wall_candidates(bg, blur5, track, out) -> None:
    """Regions enclosed by the background's edges that the track visits."""
    h, w = bg.shape
    gx, gy = sobel(blur5(bg))
    magnitude = np.hypot(gx, gy)
    srt = np.sort(magnitude.ravel())
    scale = max(w / 640.0, 0.25)
    close = max(as_usize(rround(w * 0.03)), 3) | 1
    min_hits = max(len(track) // 200, 3)
    tx = rround_arr(track[:, 0])
    ty = rround_arr(track[:, 1])
    ok = (tx >= 0) & (ty >= 0) & (tx < w) & (ty < h)
    tx, ty = tx[ok].astype(np.int64), ty[ok].astype(np.int64)
    for q in (0.80, 0.88, 0.94):
        t = srt[int((len(srt) - 1) * q)]
        if t <= 0.0:
            continue
        edges = (magnitude > t).astype(np.uint8)
        for r in (1.0, 2.0, 3.0, 5.0):
            k = int(2.0 * rround(r * scale) + 1.0)
            walls = _dilate(edges, k)
            labels, n = label(walls == 0)
            hits = np.bincount(labels[ty, tx], minlength=n + 1)
            chosen = hits >= min_hits
            chosen[0] = False
            if not chosen.any():
                continue
            walked = chosen[labels].astype(np.uint8)
            region = fill_holes(_close(_dilate(walked, k), close))
            out.append((region, "walls"))


def _np_median(v: np.ndarray) -> float:
    """``dense::median``: the mean of the two middle values for an even count."""
    v = np.sort(v)
    n = len(v)
    if n == 0:
        return math.nan
    return float(v[n // 2]) if n % 2 == 1 else 0.5 * (float(v[n // 2 - 1]) + float(v[n // 2]))


def _brightness_candidates(bg, track, out) -> None:
    """The region around the track's median position over grey-level thresholds of both polarities."""
    h, w = bg.shape
    sx = as_usize(min(max(_np_median(track[:, 0]), 0.0), float(w - 1)))
    sy = as_usize(min(max(_np_median(track[:, 1]), 0.0), float(h - 1)))
    for t in range(8, 249, 8):
        for bright in (True, False):
            mask = ((bg > t) == bright).astype(np.uint8)
            region = fill_holes(component_at(morph_open(mask, 3), (sx, sy)))
            if region.any():
                out.append((region, "brightness"))


def box_floor(bg: np.ndarray, mask: np.ndarray):
    """``box_floor``: the floor of a box arena, oriented along its walls, each side moved out to
    the first straight wall edge within 12% of the box size."""
    from animalpose.assay.maze import blur5

    h, w = bg.shape
    gx, gy = sobel(blur5(bg))
    mag = np.hypot(gx, gy)
    srt = np.sort(mag.ravel())
    strong = srt[int((len(srt) - 1) * 0.9)]
    band = max(as_usize(rround(w * 0.03)), 3) | 1
    outer, inner = _dilate(mask, band), _erode(mask, band)
    sel = (outer > 0) & (inner == 0) & (mag > strong)
    d = rem_euclid(deg(np.arctan2(gy[sel], gx[sel])), 90.0)
    bins = np.minimum(d.astype(np.int64), 89)
    votes = np.bincount(bins, weights=mag[sel], minlength=90)[:90]

    def smooth(k):
        s = -0.0
        for dd in range(5):
            s += votes[(k + 88 + dd) % 90]
        return s

    sm = [smooth(k) for k in range(90)]
    peak = 0
    for k in range(90):
        if sm[k] >= sm[peak]:
            peak = k
    total, weight = 0.0, 0.0
    for dd in range(-2, 3):
        k = (peak + dd) % 90
        total += (peak + dd) * votes[k]
        weight += votes[k]
    theta = rad(total / weight if weight > 0.0 else float(peak))
    u = (math.cos(theta), math.sin(theta))
    v = (-math.sin(theta), math.cos(theta))
    ys, xs = np.nonzero(mask > 0)
    if len(xs) < 16:
        return None
    px, py = xs + 0.5, ys + 0.5
    su = np.sort(px * u[0] + py * u[1])
    sv = np.sort(px * v[0] + py * v[1])

    def quantiles(vals):
        return float(vals[int((len(vals) - 1) * 0.005)]), float(vals[int((len(vals) - 1) * 0.995)])

    (u0, u1), (v0, v1) = quantiles(su), quantiles(sv)
    gy_all, gx_all = np.mgrid[0:h, 0:w]
    X, Y = gx_all.ravel() + 0.5, gy_all.ravel() + 0.5
    GX, GY = gx.ravel(), gy.ravel()

    def profile(a, b, b0, b1):
        corners = [(0.0, 0.0), (float(w), 0.0), (0.0, float(h)), (float(w), float(h))]
        proj = [c[0] * a[0] + c[1] * a[1] for c in corners]
        lo = math.floor(min(proj))
        hi = max(proj)
        size = as_usize(hi - lo) + 2
        m0, m1 = b0 + 0.1 * (b1 - b0), b1 - 0.1 * (b1 - b0)
        t = X * b[0] + Y * b[1]
        keep = ~((t < m0) | (t > m1))
        s = X[keep] * a[0] + Y[keep] * a[1]
        idx = (s - lo).astype(np.int64)
        p = np.bincount(idx, weights=np.abs(GX[keep] * a[0] + GY[keep] * a[1]), minlength=size)[:size]
        return float(lo), p

    def snap(lo, p, frm, to, outward):
        reach = 0.12 * abs(to - frm)

        def idx(s):
            return min(as_usize(max(rround(s - lo), 0.0)), len(p) - 1)

        if outward > 0.0:
            a, b = idx(to - 0.03 * abs(to - frm)), idx(to + reach)
        else:
            a, b = idx(to - reach), idx(to + 0.03 * abs(to - frm))
        lo_i, hi_i = min(a, b), max(a, b)
        top = 0.0
        for val in p[lo_i:hi_i + 1]:
            top = max(top, val) if val == val else top
        if top <= 0.0:
            return to
        i = idx(to)
        while True:
            local = (i == 0 or p[i] >= p[i - 1]) and (i + 1 >= len(p) or p[i] >= p[i + 1])
            if local and p[i] >= 0.5 * top:
                return lo + i
            nxt = i + int(outward)
            if nxt < lo_i or nxt > hi_i:
                return to
            i = nxt

    lo_u, pu = profile(u, v, v0, v1)
    lo_v, pv = profile(v, u, u0, u1)
    nu0, nu1 = snap(lo_u, pu, u1, u0, -1.0), snap(lo_u, pu, u0, u1, 1.0)
    nv0, nv1 = snap(lo_v, pv, v1, v0, -1.0), snap(lo_v, pv, v0, v1, 1.0)
    u0, u1, v0, v1 = min(nu0, u0), max(nu1, u1), min(nv0, v0), max(nv1, v1)

    def at(a, b):
        return [a * u[0] + b * v[0], a * u[1] + b * v[1]]

    return [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)]


def otsu_threshold(img: np.ndarray) -> int:
    """``background::otsu_threshold``."""
    hist = np.bincount(img.ravel(), minlength=256)
    total = float(img.size)
    if total == 0.0:
        return 0
    s = 0.0
    for i in range(256):
        s += i * float(hist[i]) / total
    sum_b = w_b = 0.0
    best = -1.0
    threshold = 0
    for i in range(255):
        w_b += float(hist[i]) / total
        if w_b == 0.0:
            continue
        w_f = 1.0 - w_b
        if w_f == 0.0:
            break
        sum_b += i * float(hist[i]) / total
        m_b = sum_b / w_b
        m_f = (s - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) * (m_b - m_f)
        if between > best:
            best = between
            threshold = i
    return threshold


def arena_mask(bg: np.ndarray) -> np.ndarray:
    """The arena as the largest region of the background, the polarity that covers the centre."""
    t = otsu_threshold(bg)
    h, w = bg.shape
    k = max(as_usize(rround(w * 0.01)), 3) | 1

    def pick(bright: bool):
        mask = ((bg > t) == bright).astype(np.uint8)
        return fill_holes(largest(morph_open(morph_close(mask, k), k)))

    def centre(m):
        return m[h // 2, w // 2] > 0

    candidates = [pick(True), pick(False)]
    for m in candidates:
        if centre(m) and border_share(m) < 0.5:
            return m
    for m in candidates:
        if centre(m):
            return m
    return pick(True)


def median_u8(frames: list[np.ndarray]) -> np.ndarray | None:
    """Per-pixel median of grey frames: the ``n // 2``-th smallest value."""
    if not frames:
        return None
    stack = np.stack(frames)
    n = len(frames)
    return np.partition(stack, n // 2, axis=0)[n // 2].astype(np.uint8)


def render(bg: np.ndarray, layout: Layout, track) -> np.ndarray:
    """The layout drawn over the background (BGR), for a check by eye."""
    h, w = bg.shape
    px = np.repeat((bg // 2)[..., None], 3, axis=2).astype(np.uint8)

    def line(a, b, c):
        steps = max(as_usize(math.ceil(max(abs(b[0] - a[0]), abs(b[1] - a[1])))), 1)
        s = np.arange(steps + 1) / steps
        x = a[0] + (b[0] - a[0]) * s
        y = a[1] + (b[1] - a[1]) * s
        ok = np.isfinite(x) & np.isfinite(y)
        xi, yi = np.trunc(x[ok]).astype(np.int64), np.trunc(y[ok]).astype(np.int64)
        for dx, dy in ((0, 0), (1, 0), (0, 1)):
            xx, yy = xi + dx, yi + dy
            keep = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            px[yy[keep], xx[keep]] = c

    def outline(poly, c):
        for i in range(len(poly)):
            line(poly[i], poly[(i + 1) % len(poly)], c)

    track = np.asarray(track, np.float64).reshape(-1, 2)
    if len(track):
        xi, yi = np.trunc(track[:, 0]).astype(np.int64), np.trunc(track[:, 1]).astype(np.int64)
        for dx, dy in ((0, 0), (1, 0), (0, 1)):
            xx, yy = xi + dx, yi + dy
            keep = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            px[yy[keep], xx[keep]] = (0, 200, 230)
    outline(layout.floor, (255, 255, 255))
    colours = {"open_arm": (80, 200, 80), "closed_arm": (60, 60, 230), "center": (0, 200, 255)}
    for z in layout.zones:
        outline(z.polygon, colours.get(z.kind, (230, 160, 60)))
    return px
