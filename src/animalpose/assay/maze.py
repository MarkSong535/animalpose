"""The plus maze, found once per setup from the median background of the empty maze (port of
``rust/src/assay/maze.rs``).

1. Clean-up: CLAHE, then a 5×5 Gaussian blur.
2. Maze mask: the smallest region holding the track (:func:`animalpose.assay.arena.find_arena`), or
   without a track the largest region at the centre.
3. Arm axes: the mask's edge orientations cluster into two directions, 90° ± ``maze.axis_tol_deg``
   apart (otherwise the setup is flagged).
4. Each arm's centre line: a least-squares fit to the mask's midpoints across that direction.
5. Arm width: the median width across each axis, the crossing excluded.
6. Centre: a square at the crossing of the centre lines; arms: the four rectangles beyond it.
7. Open or closed: walls show as strong edges along an arm plus a band of different brightness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from animalpose.assay._compat import as_usize, deg, display, rad, rem_euclid, rround_arr, seqsum
from animalpose.assay.arena import METHOD, Layout, Zone, arena_mask, find_arena
from animalpose.assay.config import Maze
from animalpose.assay.features import median


def clahe(img: np.ndarray, clip: float, tiles: int) -> np.ndarray:
    """``clahe``: contrast-limited adaptive histogram equalisation, bilinear between tile centres."""
    h, w = img.shape
    tiles = max(tiles, 1)
    tw, th = -(-w // tiles), -(-h // tiles)
    luts = np.zeros((tiles * tiles, 256), np.uint8)
    for ty in range(tiles):
        for tx in range(tiles):
            tile = img[ty * th:min((ty + 1) * th, h), tx * tw:min((tx + 1) * tw, w)]
            count = float(tile.size)
            if count == 0.0:
                continue
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
            limit = max(clip * count / 256.0, 1.0)
            over = hist > limit
            excess = seqsum(hist[over] - limit)
            hist[over] = limit
            cdf = np.cumsum(hist + excess / 256.0)
            luts[ty * tiles + tx] = np.clip(rround_arr(cdf / count * 255.0), 0, 255).astype(np.uint8)
    fy = np.clip((np.arange(h) + 0.5) / th - 0.5, 0.0, float(tiles - 1))
    y0 = np.floor(fy).astype(np.int64)
    wy = (fy - np.floor(fy))[:, None]
    y1 = np.minimum(y0 + 1, tiles - 1)
    fx = np.clip((np.arange(w) + 0.5) / tw - 0.5, 0.0, float(tiles - 1))
    x0 = np.floor(fx).astype(np.int64)
    wx = (fx - np.floor(fx))[None, :]
    x1 = np.minimum(x0 + 1, tiles - 1)
    v = img.astype(np.int64)

    def lut(ty, tx):
        return luts[ty[:, None] * tiles + tx[None, :], v].astype(np.float64)

    top = lut(y0, x0) * (1.0 - wx) + lut(y0, x1) * wx
    bottom = lut(y1, x0) * (1.0 - wx) + lut(y1, x1) * wx
    return np.clip(rround_arr(top * (1.0 - wy) + bottom * wy), 0, 255).astype(np.uint8)


def blur5(img: np.ndarray) -> np.ndarray:
    """``blur5``: 5×5 binomial blur, borders clamped."""
    k = (1.0, 4.0, 6.0, 4.0, 1.0)
    src = np.asarray(img, np.float64)

    def pass_(a: np.ndarray, axis: int) -> np.ndarray:
        pad = [(0, 0), (0, 0)]
        pad[axis] = (2, 2)
        p = np.pad(a, pad, mode="edge")
        n = a.shape[axis]
        acc = np.zeros_like(a)
        for i, kv in enumerate(k):
            acc = acc + kv * (p[:, i:i + n] if axis == 1 else p[i:i + n, :])
        return acc / 16.0

    out = pass_(pass_(src, 1), 0)
    return np.clip(rround_arr(out), 0, 255).astype(np.uint8)


def sobel(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``sobel`` of a float image, border replicated."""
    from animalpose.assay.arena import sobel as _sobel

    return _sobel(values)


def circ(a: float, b: float) -> float:
    d = rem_euclid(a - b, 180.0)
    return min(d, 180.0 - d)


def edge_directions(mask: np.ndarray):
    """The two dominant edge directions of a mask (degrees in ``[0, 180)``)."""
    gx, gy = sobel((mask > 0).astype(np.float64))
    m = np.hypot(gx, gy)
    sel = m > 0.0
    edge = rem_euclid(deg(np.arctan2(gy[sel], gx[sel])) + 90.0, 180.0)
    hist = np.bincount(np.floor(edge).astype(np.int64) % 180, weights=m[sel], minlength=180)[:180]
    smooth = []
    for i in range(180):
        s = -0.0
        for d in range(-3, 4):
            s += hist[(i + d) % 180]
        smooth.append(s)

    def refine(peak):
        s = c = 0.0
        for d in range(-4, 5):
            wgt = hist[(peak + d) % 180]
            s += wgt * (peak + d + 0.5)
            c += wgt
        return rem_euclid(s / c if c > 0.0 else float(peak), 180.0)

    p1 = 0
    for i in range(180):
        if smooth[i] >= smooth[p1]:
            p1 = i
    p2 = None
    for i in range(180):
        if circ(float(i), float(p1)) >= 45.0 and (p2 is None or smooth[i] >= smooth[p2]):
            p2 = i
    if p2 is None or not smooth[p2] > 0.0:
        return None
    return refine(p1), refine(p2)


@dataclass
class Axis:
    """Centre line ``r = a + b s`` across direction ``d``, the arm's extent and slice widths."""

    d: tuple[float, float]
    n: tuple[float, float]
    a: float
    b: float
    s_min: float
    s_max: float
    widths: list[float]

    def point(self, s: float):
        r = self.a + self.b * s
        return (s * self.d[0] + r * self.n[0], s * self.d[1] + r * self.n[1])

    def s_of(self, p) -> float:
        return p[0] * self.d[0] + p[1] * self.d[1]

    def dir(self):
        v = (self.d[0] + self.b * self.n[0], self.d[1] + self.b * self.n[1])
        length = float(np.hypot(v[0], v[1]))
        return (v[0] / length, v[1] / length)


def axis(mask: np.ndarray, degrees: float) -> Axis | None:
    t = rad(degrees)
    d = (math.cos(t), math.sin(t))
    n = (-math.sin(t), math.cos(t))
    ys, xs = np.nonzero(mask > 0)
    x, y = xs + 0.5, ys + 0.5
    s = rround_arr(x * d[0] + y * d[1]).astype(np.int64)
    r = x * n[0] + y * n[1]
    if len(s) == 0:
        return None
    keys, inv = np.unique(s, return_inverse=True)
    lo = np.full(len(keys), np.inf)
    hi = np.full(len(keys), -np.inf)
    np.minimum.at(lo, inv, r)
    np.maximum.at(hi, inv, r)
    widths_all = hi - lo + 1.0
    typical = median(widths_all)
    if typical is None:
        return None
    keep = widths_all <= 1.5 * typical
    ss = keys[keep].astype(np.float64)
    mid = (lo[keep] + hi[keep]) / 2.0
    wid = widths_all[keep]
    if len(ss) < 4:
        return None
    m = float(len(ss))
    ms, mr = seqsum(ss) / m, seqsum(mid) / m
    sxx = seqsum((ss - ms) * (ss - ms))
    sxy = seqsum((ss - ms) * (mid - mr))
    b = sxy / sxx if sxx > 0.0 else 0.0
    return Axis(d=d, n=n, a=mr - b * ms, b=b, s_min=float(np.min(ss)), s_max=float(np.max(ss)),
                widths=wid.tolist())


def intersect(p, u, q, v):
    det = u[0] * (-v[1]) - u[1] * (-v[0])
    if abs(det) < 1e-9:
        return None
    rx, ry = q[0] - p[0], q[1] - p[1]
    t = (rx * (-v[1]) - ry * (-v[0])) / det
    return (p[0] + t * u[0], p[1] + t * u[1])


def rect(c, along, frm: float, to: float, half: float) -> list:
    across = (-along[1], along[0])

    def at(s, r):
        return [c[0] + s * along[0] + r * across[0], c[1] + s * along[1] + r * across[1]]

    return [at(frm, -half), at(to, -half), at(to, half), at(frm, half)]


_COS15 = math.cos(rad(15.0))


def wall_score(img: np.ndarray, gx: np.ndarray, gy: np.ndarray, c, along, frm: float, to: float, w: float) -> float:
    """``wall_score``: oriented edge strength in two bands along an arm's long edges, plus how much
    those bands differ in brightness from the arm's floor."""
    height, width = img.shape
    across = (-along[1], along[0])
    band = 0.15 * w
    lo, hi = min(frm, to), max(frm, to)
    reach = max(abs(hi), abs(lo)) + w
    x0 = as_usize(float(np.fmax(np.floor(c[0] - reach), 0.0)))
    x1 = min(as_usize(float(np.ceil(c[0] + reach))), width)
    y0 = as_usize(float(np.fmax(np.floor(c[1] - reach), 0.0)))
    y1 = min(as_usize(float(np.ceil(c[1] + reach))), height)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = (xx + 0.5) - c[0]
    dy = (yy + 0.5) - c[1]
    s = dx * along[0] + dy * along[1]
    r = dx * across[0] + dy * across[1]
    inside = ~((s < lo) | (s > hi))
    in_band = inside & (np.abs(np.abs(r) - w / 2.0) <= band / 2.0)
    in_floor = inside & ~in_band & (np.abs(r) < w / 2.0 - band / 2.0)
    grey = img[y0:y1, x0:x1].astype(np.float64)
    gxs, gys = gx[y0:y1, x0:x1], gy[y0:y1, x0:x1]
    m = np.hypot(gxs, gys)
    with np.errstate(invalid="ignore", divide="ignore"):
        g_across = np.abs(gxs * across[0] + gys * across[1])
        strong = in_band & (m > 0.0) & (g_across / m >= _COS15)
    nband = float(in_band.sum())
    floor = grey[in_floor]
    if nband == 0.0 or len(floor) < 2:
        return 0.0
    edge = seqsum(m[strong])
    band_sum = seqsum(grey[in_band])
    mean = seqsum(floor) / len(floor)
    sd = max(math.sqrt(seqsum((floor - mean) ** 2) / len(floor)), 1.0)
    return edge / nband + abs(band_sum / nband - mean) / sd


def detect(bg: np.ndarray, cfg: Maze, rig: str, track) -> Layout:
    """``detect``: the plus maze in the background image; ``needs_review`` when unclear."""
    enhanced = blur5(clahe(bg, cfg.clahe_clip, cfg.clahe_tiles))
    found = find_arena(enhanced, track, "any")
    finder = "largest" if found is None else found.method
    mask = arena_mask(enhanced) if found is None else found.mask
    h, w_img = bg.shape
    layout = Layout(rig=rig, source="auto", method=METHOD, status="needs_review", finder=finder,
                    image_size=[w_img, h])
    dirs = edge_directions(mask)
    if dirs is None:
        layout.reason = "no maze found in the background"
        return layout
    d1, d2 = dirs
    if abs(circ(d1, d2) - 90.0) > cfg.axis_tol_deg:
        layout.reason = f"the arms are {circ(d1, d2):.0f}° apart, not 90°"
        return layout
    a1, a2 = axis(mask, d1), axis(mask, d2)
    if a1 is None or a2 is None:
        layout.reason = "the arms could not be measured"
        return layout
    w = median(a1.widths + a2.widths)
    w = 0.0 if w is None else w
    c = intersect(a1.point(0.0), a1.dir(), a2.point(0.0), a2.dir())
    if c is None:
        layout.reason = "the arm centre lines do not cross"
        return layout
    e1, e2 = a1.dir(), a2.dir()
    zones = [Zone("center", "center", [
        [c[0] - e1[0] * w / 2.0 - e2[0] * w / 2.0, c[1] - e1[1] * w / 2.0 - e2[1] * w / 2.0],
        [c[0] + e1[0] * w / 2.0 - e2[0] * w / 2.0, c[1] + e1[1] * w / 2.0 - e2[1] * w / 2.0],
        [c[0] + e1[0] * w / 2.0 + e2[0] * w / 2.0, c[1] + e1[1] * w / 2.0 + e2[1] * w / 2.0],
        [c[0] - e1[0] * w / 2.0 + e2[0] * w / 2.0, c[1] - e1[1] * w / 2.0 + e2[1] * w / 2.0],
    ])]
    gx, gy = sobel(enhanced.astype(np.float64))
    scores = []
    for k, a in enumerate((a1, a2)):
        sc = a.s_of(c)
        dr = a.dir()
        scale = dr[0] * a.d[0] + dr[1] * a.d[1]
        plus = (a.s_max - sc) / scale
        minus = (a.s_min - sc) / scale
        axis_scores = []
        for j, (frm, to) in enumerate(((w / 2.0, plus), (-w / 2.0, minus))):
            name = f"arm{k + 1}{'ab'[j]}"
            score = wall_score(enhanced, gx, gy, c, dr, frm, to, w)
            layout.wall_scores[name] = score
            axis_scores.append(score)
            zones.append(Zone(name, "", rect(c, dr, frm, to, w / 2.0)))
        scores.append((-0.0 + axis_scores[0] + axis_scores[1]) / 2.0)
    closed = int(scores[1] > scores[0])
    hi, lo = scores[closed], scores[1 - closed]
    decided = hi >= cfg.wall_ratio * max(lo, 1e-9)
    for z in zones[1:]:
        axis_index = int(z.name.startswith("arm2"))
        z.kind = "closed_arm" if axis_index == closed else "open_arm"
    layout.zones = zones
    layout.floor = []
    if decided:
        layout.status = "ok"
    else:
        layout.reason = (f"the walls are unclear: closed/open score ratio {hi / max(lo, 1e-9):.2f} is below "
                         f"{display(cfg.wall_ratio)}")
    return layout
