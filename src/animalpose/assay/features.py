"""Per-frame measurements of the test animal, computed once and shared by every rule (port of
``rust/src/assay/features.rs``).

Positions come from the 3D keypoints (box units, z up) when at least ``qa.min_valid3d`` of the
frames have them; otherwise from the top view in pixels, where heights are unknown. Distances are
divided by the body length (BL), so the rules read the same in both.

A per-frame value that Rust holds as ``Option<f64>`` is a float array here, NaN for ``None``; an
``Option<Vec3>`` is an ``(n, 3)`` array with NaN rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from animalpose.assay._compat import as_usize, deg, odd_window, rround
from animalpose.assay.config import AssayConfig


@dataclass
class Pose:
    """The test animal's keypoints over the video (``Pose``)."""

    dims3: bool  # box units with heights, or top-view pixels (z = 0)
    k: int
    xyz: np.ndarray  # (n, K, 3), NaN where missing
    valid3d: float  # share of frames with a 3D spine_mid

    def at(self, t: int, k: int | None):
        """``Pose::at``: the point, if all three coordinates are finite."""
        if k is None or t >= len(self.xyz):
            return None
        p = self.xyz[t, k]
        return p if np.isfinite(p).all() else None

    def track(self, k: int | None) -> np.ndarray:
        """``(n, 3)`` keypoint ``k`` over the frames, NaN rows where missing."""
        if k is None:
            return np.full((self.frames(), 3), np.nan)
        p = self.xyz[:, k].copy()
        p[~np.isfinite(p).all(axis=1)] = np.nan
        return p

    def frames(self) -> int:
        return len(self.xyz)


def norm(a: np.ndarray) -> np.ndarray:
    """``norm`` of ``(..., 3)`` vectors, summed in order."""
    return np.sqrt(a[..., 0] * a[..., 0] + a[..., 1] * a[..., 1] + a[..., 2] * a[..., 2])


def dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return norm(a - b)


def angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``angle`` between ``(..., 3)`` vectors in degrees; NaN where either has zero length."""
    na, nb = norm(a), norm(b)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]) / (na * nb)
        out = deg(np.arccos(np.clip(c, -1.0, 1.0)))
    return np.where((na > 0) & (nb > 0), out, np.nan)


def angle1(a, b) -> float | None:
    """``angle`` of two vectors, ``None`` when either has zero length."""
    v = float(angle(np.asarray(a, np.float64), np.asarray(b, np.float64)))
    return None if v != v else v


def fill_gaps(xyz: np.ndarray, max_gap: int) -> None:
    """``fill_gaps``: linear interpolation over gaps of at most ``max_gap`` frames, per keypoint."""
    n, k = xyz.shape[:2]
    for j in range(k):
        valid = np.flatnonzero(np.isfinite(xyz[:, j]).all(axis=1))
        for lo, t in zip(valid[:-1], valid[1:]):
            gap = int(t - lo - 1)
            if 0 < gap <= max_gap:
                a, b = xyz[lo, j].copy(), xyz[t, j].copy()
                for g in range(1, gap + 1):
                    w = g / (gap + 1)
                    xyz[lo + g, j] = a + (b - a) * w


def pose(input, cfg: AssayConfig) -> Pose:
    """``pose``: the test animal's pose, gaps up to ``gap.max_fill_s`` filled."""
    k = input.kpts()
    n = input.n_frames
    spine = input.index("spine_mid")
    valid3d = 0.0
    if input.world is not None and spine is not None and n > 0:
        idx = np.arange(n) * k + spine
        ok = idx < len(input.world)
        rows = input.world[idx[ok]]
        valid3d = int(np.isfinite(rows).all(axis=1).sum()) / n
    if input.world is not None and valid3d >= cfg.min_valid3d:
        w = np.full((n * k, 3), np.nan)
        m = min(len(input.world), n * k)
        w[:m] = input.world[:m]
        dims3, xyz = True, w.reshape(n, k, 3)
    else:
        if input.top is None:
            raise ValueError("no track of the test animal")
        xyz = np.full((n, k, 3), np.nan)
        for j in range(k):
            p, _ = input.top.dense(j, n)
            ok = ~np.isnan(p[:, 0])
            xyz[ok, j, 0] = p[ok, 0]
            xyz[ok, j, 1] = p[ok, 1]
            xyz[ok, j, 2] = 0.0
        dims3 = False
    fill_gaps(xyz, as_usize(rround(cfg.features.max_fill_s * input.fps)))
    return Pose(dims3=dims3, k=k, xyz=xyz, valid3d=valid3d)


def derivative(values: np.ndarray, window: int, fps: float) -> np.ndarray:
    """``derivative``: Savitzky–Golay first derivative over an odd window, ``(n, 3)``; NaN where the
    window is incomplete or holds a missing value."""
    h = (max(window, 3) | 1) // 2
    nrm = 0.0
    for i in range(1, h + 1):
        nrm += 2.0 * float(i * i)
    n = len(values)
    out = np.full((n, 3), np.nan)
    if n <= 2 * h:
        return out
    d = np.zeros((n - 2 * h, 3))
    for i in range(1, h + 1):
        d = d + float(i) * (values[h + i:n - h + i] - values[h - i:n - h - i])
    bad = np.isnan(d).any(axis=1)
    d = d / nrm * fps
    d[bad] = np.nan
    out[h:n - h] = d
    return out


def percentile(values, pct: float) -> float | None:
    """``percentile``: linear between the two nearest ranks of the finite values."""
    v = np.asarray(values, np.float64).ravel()
    v = np.sort(v[np.isfinite(v)])
    if len(v) == 0:
        return None
    pos = min(max(pct / 100.0, 0.0), 1.0) * float(len(v) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(v[lo] + (v[hi] - v[lo]) * (pos - float(lo)))


def median(values) -> float | None:
    return percentile(values, 50.0)


def window_stats(values: np.ndarray, half: int):
    """Sliding centred windows of ``values`` (NaN unknown): the sorted known values per frame
    ``(n, 2·half+1)`` (unknown last), their count, and the window length after clipping at the
    ends of the video."""
    v = np.asarray(values, np.float64)
    n = len(v)
    pad = np.full(n + 2 * half, np.nan)
    pad[half:half + n] = np.where(np.isfinite(v), v, np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1)
    t = np.arange(n)
    length = np.minimum(t + half + 1, n) - np.maximum(t - half, 0)
    return win, np.sort(win, axis=1), np.isfinite(win).sum(axis=1), length


def row_percentile(sorted_rows: np.ndarray, count: np.ndarray, pct: float) -> np.ndarray:
    """``percentile`` of each row's first ``count`` values; NaN for an empty row."""
    pos = min(max(pct / 100.0, 0.0), 1.0) * (count - 1).astype(np.float64)
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    ok = count > 0
    lo = np.where(ok, lo, 0)
    hi = np.where(ok, hi, 0)
    a = np.take_along_axis(sorted_rows, lo[:, None], 1)[:, 0]
    b = np.take_along_axis(sorted_rows, hi[:, None], 1)[:, 0]
    return np.where(ok, a + (b - a) * (pos - lo.astype(np.float64)), np.nan)


def window_median(values: np.ndarray, half: int) -> np.ndarray:
    """``window_median`` at every frame: the median over the centred window, if at least half the
    window is known; NaN otherwise."""
    if len(values) == 0:
        return np.zeros(0)
    _, srt, count, length = window_stats(values, half)
    med = row_percentile(srt, count, 50.0)
    return np.where((count * 2 >= length) & (count > 0), med, np.nan)


@dataclass
class Features:
    """The per-frame features (``Features``), NaN where unknown."""

    bl: float = 0.0  # body length, in the pose's units
    speed: np.ndarray = field(default_factory=lambda: np.zeros(0))  # BL/s
    compact: np.ndarray = field(default_factory=lambda: np.zeros(0))  # nose-to-tail-base / BL
    nose_z: np.ndarray = field(default_factory=lambda: np.zeros(0))  # nose height / BL; 3D only
    paw_d: np.ndarray = field(default_factory=lambda: np.zeros(0))  # nearest front paw to the nose / BL
    paw_speed: np.ndarray = field(default_factory=lambda: np.zeros(0))  # fastest front paw vs the body
    nose_body: np.ndarray = field(default_factory=lambda: np.zeros(0))
    nose_tail: np.ndarray = field(default_factory=lambda: np.zeros(0))
    paw_ear: np.ndarray = field(default_factory=lambda: np.zeros(0))
    paw_d_rate: np.ndarray = field(default_factory=lambda: np.zeros(0))
    head: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # nose - mean(ears), (n, 3)
    motion: np.ndarray = field(default_factory=lambda: np.zeros(0))  # share of outline pixels moving


def _min_of(at, frm: str, to: list[str]) -> np.ndarray:
    """``min_of``: the nearest of ``to`` to ``frm`` per frame (NaN when ``frm`` or all of ``to`` are missing)."""
    a = at(frm)
    out = None
    for b in to:
        d = dist(a, at(b))
        out = d if out is None else np.fmin(out, d)
    return out


def compute(pose: Pose, names: list[str], cfg: AssayConfig, fps: float) -> Features:
    """``compute``: the section-5 features, one value per frame."""
    n = pose.frames()

    def at(name: str) -> np.ndarray:
        return pose.track(names.index(name) if name in names else None)

    window = odd_window(cfg.features.speed_window_s, fps)
    spine = at("spine_mid")
    raw_speed = norm(derivative(spine, window, fps))
    nose, tail = at("nose"), at("tail_base")
    length = dist(nose, tail)
    fast = percentile(raw_speed[~np.isnan(raw_speed)], cfg.features.walk_speed_pct)
    heights = nose[~np.isnan(nose[:, 0]), 2]
    low = percentile(heights, cfg.features.walk_nose_pct) if pose.dims3 else None
    walk = np.zeros(n, bool)
    if fast is not None:
        with np.errstate(invalid="ignore"):
            walk = ~np.isnan(raw_speed) & (raw_speed > fast)
            if low is not None:
                walk &= ~np.isnan(nose[:, 0]) & (nose[:, 2] < low)
    walking = length[walk & ~np.isnan(length)]
    bl = median(walking)
    if bl is None:
        bl = median(length[~np.isnan(length)])
    bl = 0.0 if bl is None else bl
    if bl != bl or bl <= 0.0:
        raise ValueError("no frame shows both the nose and the tail base, so the body length is unknown")
    paws = ["left_front_paw", "right_front_paw"]
    paw_d = _min_of(at, "nose", paws) / bl
    paw_window = odd_window(cfg.features.paw_window_s, fps)
    rel_speed = [norm(derivative(at(p) - spine, paw_window, fps)) for p in paws]
    paw_d_vec = np.stack([paw_d, np.zeros(n), np.zeros(n)], axis=1)
    paw_d_rate = derivative(paw_d_vec, window, fps)[:, 0]
    paw_ear = None
    for p in paws:
        d = _min_of(at, p, ["left_ear", "right_ear"])
        paw_ear = d if paw_ear is None else np.fmin(paw_ear, d)
    le, re = at("left_ear"), at("right_ear")
    mid = np.stack([(le[:, 0] + re[:, 0]) / 2.0, (le[:, 1] + re[:, 1]) / 2.0, (le[:, 2] + re[:, 2]) / 2.0], axis=1)
    return Features(
        bl=float(bl),
        speed=raw_speed / bl,
        compact=length / bl,
        nose_z=nose[:, 2] / bl if pose.dims3 else np.full(n, np.nan),
        paw_d=paw_d,
        paw_speed=np.fmax(rel_speed[0], rel_speed[1]) / bl,
        nose_body=_min_of(at, "nose", ["left_shoulder", "right_shoulder", "left_hip", "right_hip",
                                       "spine_lower"]) / bl,
        nose_tail=dist(nose, tail) / bl,
        paw_ear=paw_ear / bl,
        paw_d_rate=paw_d_rate,
        head=nose - mid,
        motion=np.full(n, np.nan),
    )
