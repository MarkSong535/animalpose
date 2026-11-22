"""The learned classifier of the test animal in the three-chamber box (port of
``rust/src/assay/learned.rs``): ``social`` (investigating a cup that holds an animal),
``grooming``, or ``nothing``. Per-frame signals of the pose and of the cups are summarised over a
centred window, and a small model trained on side-view-checked clips scores each frame.

The model is a JSON file (``assay.learned.model``, or the one built in): gradient-boosted regression
trees, one sum per class, turned into probabilities by a softmax. A tree splits on one window
feature; a missing value (NaN) takes the tree's ``missing`` branch.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from animalpose.assay import camera as cam_ops
from animalpose.assay._compat import as_usize, deg, first_argmin, frames_of, last_argmax, odd_window, rround
from animalpose.assay.arena import Floor, box_uv, contains
from animalpose.assay.config import repo_root
from animalpose.assay.features import angle, derivative, norm, row_percentile, window_stats
from animalpose.assay.modules import Context, OnFloor, cup_occupancy, cup_outline, d2, floor_of

SIGNALS = (
    "speed", "compact", "nose_z", "paw_d", "paw_speed", "nose_body", "nose_tail", "paw_ear", "head_speed",
    "gap_occ", "ang_occ", "on_occ", "gap_any", "ang_any", "caged_d", "caged_nose_d", "side_caged_d",
    "side_caged_nose_d", "side_head_speed", "side_head_up", "side_nose_in_cup", "body_path_02", "body_path_06",
    "body_path_10", "body_disp_10", "nose_path_02", "nose_path_06", "nose_path_10", "head_path_06", "straight_10",
    "turn_06", "gap_rate_06", "nose_vz_06", "nose_seen",
)

FAR = 10.0  # the gap and angle given when no cup holds an animal (BL, degrees)
IMPUTE_S = 2.0  # gaps in a signal up to this long are filled (s)

_HERE = Path(__file__).resolve().parent
_NAME = "learned_three_chamber.json"


def built_in_path() -> Path:
    """The built-in model: the Rust engine's copy in a checkout, else the one in this package."""
    root = repo_root()
    if root is not None and (root / "rust" / "src" / "assay" / _NAME).is_file():
        return root / "rust" / "src" / "assay" / _NAME
    return _HERE / _NAME


def built_in_bytes() -> bytes:
    return built_in_path().read_bytes()


def impute(v: np.ndarray, max_gap: int) -> None:
    """``impute``: fills NaN runs of up to ``max_gap`` frames, linearly between known values and
    with the nearest known value before the first or after the last."""
    known = np.flatnonzero(np.isfinite(v))
    if len(known) == 0:
        return
    first, last = int(known[0]), int(known[-1])
    v[max(first - max_gap, 0):first] = v[first]
    v[last + 1:min(last + 1 + max_gap, len(v))] = v[last]
    gaps = np.diff(known)
    for i in np.flatnonzero((gaps > 1) & (gaps - 1 <= max_gap)):
        a, b = int(known[i]), int(known[i + 1])
        t = np.arange(a + 1, b)
        f = (t - a) / float(b - a)
        v[a + 1:b] = v[a] + (v[b] - v[a]) * f


def path(p: np.ndarray, k: int, fps: float) -> np.ndarray:
    """``path``: mean distance moved per second over the last ``k`` frames."""
    step = np.full(len(p), np.nan)
    step[1:] = np.hypot(p[1:, 0] - p[:-1, 0], p[1:, 1] - p[:-1, 1])
    return _window_from(step, k) * fps / k


def _window_from(step: np.ndarray, k: int) -> np.ndarray:
    """Sum of ``step[t+1-k..=t]`` in order, NaN for ``t < k``."""
    n = len(step)
    out = np.full(n, np.nan)
    if n > k:
        win = np.lib.stride_tricks.sliding_window_view(step, k)  # row j covers j..j+k-1
        sums = np.cumsum(win, axis=1)[:, -1]
        out[k:] = sums[1: n - k + 1]
    return out


def displacement(p: np.ndarray, k: int, fps: float) -> np.ndarray:
    """``displacement``: straight-line distance per second over the last ``k`` frames."""
    out = np.full(len(p), np.nan)
    if len(p) > k:
        out[k:] = np.hypot(p[k:, 0] - p[:-k, 0], p[k:, 1] - p[:-k, 1]) * fps / k
    return out


def _side_cups(ctx: Context, cam, occupancy) -> list[tuple[list, float]]:
    """``side_cups``: each occupied cup's outline in the side image, and box units per pixel there."""
    out = []
    for c, o in zip(ctx.cfg.cups, occupancy):
        if o is False:
            continue
        z = c.height / 2.0
        px = [cam_ops.project1(cam, (c.center[0] + dx * c.radius, c.center[1] + dy * c.radius, z))
              for dx, dy in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))]

        def dd(a, b):
            return float(np.hypot(a[0] - b[0], a[1] - b[1]))

        a, b = dd(px[0], px[1]), dd(px[2], px[3])
        span = a if b != b else (b if a != a else max(a, b))
        out.append((cup_outline(cam, c), 2.0 * c.radius / max(span, 1e-9)))
    return out


def _side_point(tracks, j: int, n: int) -> np.ndarray:
    """Keypoint ``j`` from the first of ``tracks`` that sees it, per frame."""
    out = np.full((n, 2), np.nan)
    for tr in reversed(tracks):
        p, _ = tr.dense(j, n)
        ok = ~np.isnan(p[:, 0])
        out[ok] = p[ok]
    return out


def side_free(ctx: Context, occupancy, bl: float) -> list[np.ndarray]:
    """``side_free``: the test animal's head in the side image, ``[side_head_speed, side_head_up,
    side_nose_in_cup]``, pixels scaled by the nearest cup's width in the image, then BL."""
    n = ctx.n()
    out = [np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)]
    cam = ctx.input.rig.side if ctx.input.rig is not None else None
    nose, neck = ctx.input.index("nose"), ctx.input.index("neck")
    if cam is None or nose is None or neck is None:
        return out
    occupied = _side_cups(ctx, cam, occupancy)
    all_ = _side_cups(ctx, cam, [True] * len(ctx.cfg.cups))
    centres = []
    for outline, s in all_:
        cx = cy = 0.0
        for p in outline:
            cx, cy = cx + p[0], cy + p[1]
        m = float(max(len(outline), 1))
        centres.append(((cx / m, cy / m), s))
    a = _side_point(ctx.input.side_test, nose, n)
    b = _side_point(ctx.input.side_test, neck, n)
    ok = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])
    scale = np.full(n, np.nan)
    if centres:
        dists = np.stack([np.hypot(a[:, 0] - c[0], a[:, 1] - c[1]) for c, _ in centres], 1)
        dists = np.where(np.isnan(dists), np.inf, dists)
        scale = np.array([s for _, s in centres])[np.argmin(dists, axis=1)]
    rel = np.full((n, 3), np.nan)
    rel[ok, 0] = (a[ok, 0] - b[ok, 0]) * scale[ok] / bl
    rel[ok, 1] = (a[ok, 1] - b[ok, 1]) * scale[ok] / bl
    rel[ok, 2] = 0.0
    out[1][ok] = ((b[:, 1] - a[:, 1]) * scale / bl)[ok]
    in_cup = np.zeros(n, bool)
    for outline, _ in occupied:
        in_cup |= contains(outline, a)
    out[2][ok] = in_cup[ok].astype(np.float64)
    window = odd_window(ctx.cfg.features.paw_window_s, ctx.fps())
    out[0] = norm(derivative(rel, window, ctx.fps()))
    return out


def side_caged(ctx: Context, occupancy, bl: float) -> tuple[np.ndarray, np.ndarray]:
    """``side_caged``: from the side camera, the test animal's nose to the nearest keypoint (and to
    the nose) of an animal that stays inside an occupied cup's outline, in BL."""
    n = ctx.n()
    d = np.full(n, np.nan)
    dn = np.full(n, np.nan)
    cam = ctx.input.rig.side if ctx.input.rig is not None else None
    nose = ctx.input.index("nose")
    if cam is None or nose is None:
        return d, dn
    cups = _side_cups(ctx, cam, occupancy)
    if not cups:
        return d, dn
    k = ctx.input.kpts()
    caged = []
    for tr in ctx.input.side_others:
        c = np.stack([(tr.boxes[:, 0] + tr.boxes[:, 2]) / 2.0, (tr.boxes[:, 1] + tr.boxes[:, 3]) / 2.0], -1)
        c = c[np.isfinite(c).all(axis=1)]
        for outline, scale in cups:
            inside = int(contains(outline, c).sum()) if len(c) else 0
            if len(c) >= 3 and inside >= 0.8 * len(c):
                caged.append((tr, scale))
                break
    free = _side_point(ctx.input.side_test, nose, n)
    has = ~np.isnan(free[:, 0])
    for tr, scale in caged:
        for j in range(k):
            p, _ = tr.dense(j, n)
            v = np.hypot(free[:, 0] - p[:, 0], free[:, 1] - p[:, 1]) * scale / bl
            ok = has & ~np.isnan(p[:, 0])
            d[ok] = np.fmin(d[ok], v[ok])
            if j == nose:
                dn[ok] = np.fmin(dn[ok], v[ok])
    return d, dn


def signals(ctx: Context) -> list[np.ndarray]:
    """``signals``: the test animal's per-frame signals ``[signal][frame]``, NaN where unknown."""
    n = ctx.n()
    f = ctx.features
    out = [f.speed.copy(), f.compact.copy(), f.nose_z.copy(), f.paw_d.copy(), f.paw_speed.copy(), f.nose_body.copy(),
           f.nose_tail.copy(), f.paw_ear.copy()]
    rel = ctx.at("nose") - ctx.at("spine_mid")
    window = odd_window(ctx.cfg.features.paw_window_s, ctx.fps())
    out.append(norm(derivative(rel, window, ctx.fps())) / f.bl)
    width = ctx.cfg.arena.width
    on = OnFloor(ctx, floor_of(ctx, "learned"))
    occupancy, _ = cup_occupancy(ctx, on)
    cups = [(on.metric(np.array(box_uv(c.center, width))), c.radius * on.size[0], occ is not False)
            for c, occ in zip(ctx.cfg.cups, occupancy)]
    nose, head, spine = on.at("nose"), on.at("head_center"), on.at("spine_mid")
    has_nose, has_spine = ~np.isnan(nose[:, 0]), ~np.isnan(spine[:, 0])
    gap = [np.full(n, np.nan), np.full(n, np.nan)]
    ang = [np.full(n, np.nan), np.full(n, np.nan)]
    on_occ = np.full(n, np.nan)
    zero = np.zeros(n)
    for which, only_occupied in ((0, True), (1, False)):
        chosen = [c for c in cups if c[2] or not only_occupied]
        if not chosen:
            gap[which][has_nose] = FAR
            ang[which][has_nose] = 180.0
            if which == 0:
                on_occ[has_nose] = 0.0
            continue
        g = np.stack([(d2(nose, c[0]) - c[1]) / on.bl for c in chosen], 1)
        best = np.argmin(np.where(np.isnan(g), np.inf, g), axis=1)
        rows = np.arange(n)
        gap[which] = np.where(has_nose, g[rows, best], np.nan)
        cx = np.array([c[0][0] for c in chosen])[best]
        cy = np.array([c[0][1] for c in chosen])[best]
        r = np.array([c[1] for c in chosen])[best]
        a = angle(np.stack([nose[:, 0] - head[:, 0], nose[:, 1] - head[:, 1], zero], -1),
                  np.stack([cx - nose[:, 0], cy - nose[:, 1], zero], -1))
        ang[which] = np.where(has_nose, a, np.nan)
        if which == 0:
            inside = (np.hypot(spine[:, 0] - cx, spine[:, 1] - cy) < r).astype(np.float64)
            on_occ = np.where(has_nose, np.where(has_spine, inside, np.nan), np.nan)
    caged_floor = None
    if ctx.input.rig is not None:
        try:
            caged_floor = Floor.from_camera(ctx.input.rig.top, width, 0.03)
        except ValueError:
            caged_floor = None
    if caged_floor is None:
        caged_floor = on.floor
    k = ctx.input.kpts()
    nose_k = ctx.input.index("nose")
    caged_d = np.full(n, np.nan)
    caged_nose_d = np.full(n, np.nan)
    if caged_floor is not None:
        occupied = [c for c in cups if c[2]]
        for tr in ctx.input.top_others:
            pts = []
            for j in range(k):
                p, _ = tr.dense(j, n)
                q = on.metric(caged_floor.uv(p))
                q[np.isnan(p[:, 0])] = np.nan
                pts.append(q)
            pts = np.stack(pts, 1)  # (n, K, 2)
            present = ~np.isnan(pts[..., 0])
            count = present.sum(axis=1)
            sx = np.zeros(n)
            sy = np.zeros(n)
            for j in range(k):
                sx = sx + np.where(present[:, j], pts[:, j, 0], 0.0)
                sy = sy + np.where(present[:, j], pts[:, j, 1], 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                cx, cy = sx / count, sy / count
            near = np.zeros(n, bool)
            for c in occupied:
                near |= np.hypot(cx - c[0][0], cy - c[0][1]) <= c[1] * 1.25
            use = has_nose & (count > 0) & near
            for j in range(k):
                dj = np.hypot(nose[:, 0] - pts[:, j, 0], nose[:, 1] - pts[:, j, 1]) / on.bl
                ok = use & present[:, j]
                caged_d[ok] = np.fmin(caged_d[ok], dj[ok])
                if j == nose_k:
                    caged_nose_d[ok] = np.fmin(caged_nose_d[ok], dj[ok])
    side_d, side_nose_d = side_caged(ctx, occupancy, on.bl)
    side_head, side_up, side_in = side_free(ctx, occupancy, on.bl)
    fps = ctx.fps()
    max_gap = as_usize(rround(IMPUTE_S * fps))
    k02, k06, k10 = frames_of(0.2, fps), frames_of(0.6, fps), frames_of(1.0, fps)

    def track(name: str) -> np.ndarray:
        p = on.at(name)
        x, y = p[:, 0].copy(), p[:, 1].copy()
        impute(x, max_gap)
        impute(y, max_gap)
        return np.stack([x / on.bl, y / on.bl], -1)

    body = track("spine_mid")
    nose_p = track("nose")
    head_rel = nose_p - body
    body_path_10 = path(body, k10, fps)
    body_disp_10 = displacement(body, k10, fps)
    with np.errstate(invalid="ignore", divide="ignore"):
        straight_10 = np.where(body_path_10 > 1e-6, body_disp_10 / body_path_10, np.nan)
    heading = np.arctan2(head_rel[:, 1], head_rel[:, 0])
    turn = np.full(n, np.nan)
    if n > 1:
        dh = heading[1:] - heading[:-1]
        r = np.fmod(dh + math.pi, 2.0 * math.pi)
        r = np.where(r < 0, r + 2.0 * math.pi, r)
        turn[1:] = np.abs(np.abs(r) - math.pi)
    turn_06 = deg(_window_from(turn, k06)) * fps / k06
    gap_imp = gap[0].copy()
    impute(gap_imp, max_gap)
    gap_rate_06 = np.full(n, np.nan)
    if n > k06:
        gap_rate_06[k06:] = (gap_imp[k06:] - gap_imp[:-k06]) * fps / k06
    nz = f.nose_z.copy()
    impute(nz, max_gap)
    dz = np.full(n, np.nan)
    dz[1:] = np.abs(nz[1:] - nz[:-1])
    nose_vz_06 = _window_from(dz, k06) * fps / k06
    nose_seen = np.where(has_nose, 1.0, np.nan)
    out += [gap[0], ang[0], on_occ, gap[1], ang[1], caged_d, caged_nose_d, side_d, side_nose_d, side_head, side_up,
            side_in, path(body, k02, fps), path(body, k06, fps), body_path_10, body_disp_10, path(nose_p, k02, fps),
            path(nose_p, k06, fps), path(nose_p, k10, fps), path(head_rel, k06, fps), straight_10, turn_06,
            gap_rate_06, nose_vz_06]
    out = [np.array(v, np.float64) for v in out]
    for v in out:
        impute(v, max_gap)
    out.append(nose_seen)
    assert len(out) == len(SIGNALS)
    return out


WINDOW_EXTRA = ("p10_gap_occ", "near_occ", "sd_head_speed", "p10_caged_d", "caged_seen", "p10_side_caged_d",
                "side_caged_seen", "p90_body_path_02", "p90_nose_path_02", "p90_head_path_06", "p10_gap_rate_06",
                "known")


def window_features(sig: list[np.ndarray], half: int) -> tuple[list[str], np.ndarray]:
    """``window_features``: window statistics of the signals at every frame, ``(names, [frame][feature])``."""
    n = len(sig[0]) if sig else 0
    idx = SIGNALS.index
    names = [f"med_{s}" for s in SIGNALS] + list(WINDOW_EXTRA)
    if n == 0:
        return names, np.zeros((0, len(names)))
    cols = []
    stats = {}

    def get(s):
        if s not in stats:
            stats[s] = window_stats(sig[s], half)
        return stats[s]

    for s in range(len(SIGNALS)):
        _, srt, count, length = get(s)
        enough = 2 * count >= length
        cols.append(np.where(enough & (count > 0), row_percentile(srt, count, 50.0), np.nan))
        if s not in (idx("gap_occ"), idx("head_speed"), idx("caged_d"), idx("side_caged_d"), idx("body_path_02"),
                     idx("nose_path_02"), idx("head_path_06"), idx("gap_rate_06"), idx("nose_seen")):
            stats.pop(s)
    win, srt, count, length = get(idx("gap_occ"))
    enough = 2 * count >= length
    cols.append(np.where(enough & (count > 0), row_percentile(srt, count, 10.0), np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        cols.append(np.where(enough, (win < 0.4).sum(axis=1) / count, np.nan))
    win, srt, count, length = get(idx("head_speed"))
    known = np.isfinite(win)
    vals = np.where(known, win, 0.0)
    total = np.cumsum(vals, axis=1)[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = total / count
        dev = np.where(known, (win - m[:, None]) * (win - m[:, None]), 0.0)
        sd = np.sqrt(np.cumsum(dev, axis=1)[:, -1] / (count - 1))
    cols.append(np.where((2 * count >= length) & (count > 1), sd, np.nan))
    for name in ("caged_d", "side_caged_d"):
        _, srt, count, length = get(idx(name))
        cols.append(np.where(count > 0, row_percentile(srt, count, 10.0), np.nan))
        cols.append(count / length)
    for name, pct in (("body_path_02", 90.0), ("nose_path_02", 90.0), ("head_path_06", 90.0), ("gap_rate_06", 10.0)):
        _, srt, count, length = get(idx(name))
        cols.append(np.where((2 * count >= length) & (count > 0), row_percentile(srt, count, pct), np.nan))
    _, _, count, length = get(idx("nose_seen"))
    cols.append(count / length)
    return names, np.stack(cols, 1)


# MARK: Model


@dataclass
class Model:
    """A trained model: per class, a baseline plus the sum of its trees."""

    features: list[str]
    classes: list[str]
    window_s: float
    baseline: list[float]
    trees: list[list[dict]]  # trees[class] = [{"feature", "threshold", "left", "right", "missing_left", "value"}]
    trained_on: str = ""
    _arrays: list = field(default_factory=list, repr=False)

    @classmethod
    def load(cls, path: Path | None) -> Model:
        """``Model::load``: the model at ``path``, or the built-in one."""
        if path is not None:
            try:
                text = Path(path).read_text()
            except OSError as exc:
                raise ValueError(f"reading the learned model {path}: {exc}") from exc
        else:
            text = built_in_bytes().decode()
        try:
            raw = json.loads(text)
            m = cls(features=list(raw["features"]), classes=list(raw["classes"]), window_s=float(raw["window_s"]),
                    baseline=[float(b) for b in raw["baseline"]],
                    trees=[[{"nodes": t["nodes"]} for t in ts] for ts in raw["trees"]],
                    trained_on=str(raw.get("trained_on") or ""))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"parsing the learned model: {exc}") from exc
        if len(m.trees) != len(m.classes) or len(m.baseline) != len(m.classes):
            raise ValueError(f"the learned model has {len(m.classes)} classes but {len(m.trees)} tree sets")
        m._arrays = [[_tree_arrays(t["nodes"]) for t in ts] for ts in m.trees]
        return m

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Class probabilities for rows ``(m, F)`` of the model's features, ``(m, C)``."""
        x = np.atleast_2d(np.asarray(x, np.float64))
        raw = []
        for trees, b in zip(self._arrays, self.baseline):
            total = np.zeros(len(x))
            for tree in trees:
                total = total + _eval(tree, x)
            raw.append(b + total)
        raw = np.stack(raw, 1)
        top = raw.max(axis=1, keepdims=True)
        e = np.exp(raw - top)
        s = np.zeros(len(x))
        for c in range(e.shape[1]):
            s = s + e[:, c]
        return e / s[:, None]


def _tree_arrays(nodes: list[dict]):
    feature = np.array([-1 if nd.get("feature") is None else int(nd["feature"]) for nd in nodes], np.int64)
    thr = np.array([float(nd.get("threshold", 0.0) or 0.0) for nd in nodes])
    left = np.array([int(nd.get("left", 0) or 0) for nd in nodes], np.int64)
    right = np.array([int(nd.get("right", 0) or 0) for nd in nodes], np.int64)
    miss = np.array([bool(nd.get("missing_left", False)) for nd in nodes])
    value = np.array([float(nd.get("value", 0.0) or 0.0) for nd in nodes])
    return feature, thr, left, right, miss, value


def _eval(tree, x: np.ndarray) -> np.ndarray:
    """``Tree::eval`` for every row: follow the splits to a leaf, NaN taking the missing branch."""
    feature, thr, left, right, miss, value = tree
    node = np.zeros(len(x), np.int64)
    rows = np.arange(len(x))
    for _ in range(len(feature)):
        f = feature[node]
        split = f >= 0
        if not split.any():
            break
        v = x[rows, np.where(split, f, 0)]
        go_left = np.where(np.isnan(v), miss[node], v <= thr[node])
        node = np.where(split, np.where(go_left, left[node], right[node]), node)
    return value[node]


@dataclass
class Learned:
    """What the classifier says about each frame."""

    label: list  # the winning class per frame; None where the window has too little pose
    prob: list  # per frame, the probability of each class (classes order), or None
    classes: list[str]
    cup: list  # the cup the nose is nearest (index into assay.cups)
    notes: list[str]


def run(ctx: Context, top: Context | None, export: bool):
    """``run``: the classifier over the video. ``ctx`` carries the assay's pose; ``top`` the top
    view's 2D pose of the same animal (``None`` when the assay's pose is already the top view). The
    model reads both sets of window features, ``m_*`` and ``t_*``. ``export`` also returns every
    feature and the raw signals, for training."""
    cfg = ctx.cfg.learned
    model = Model.load(cfg.model)
    half = frames_of(model.window_s, ctx.fps()) // 2
    sig_m = signals(ctx)
    sig_t = signals(top) if top is not None else [v.copy() for v in sig_m]
    wnames, rows_m = window_features(sig_m, half)
    _, rows_t = window_features(sig_t, half)
    known = len(wnames) - 1
    names = [f"m_{nm}" for nm in wnames] + [f"t_{nm}" for nm in wnames]
    rows = np.concatenate([rows_m, rows_t], axis=1)
    cols = []
    for f in model.features:
        if f not in names:
            raise ValueError(f"the learned model wants feature {json.dumps(f)}, which is not computed")
        cols.append(names.index(f))
    n = ctx.n()
    out = Learned(label=[None] * n, prob=[None] * n, classes=list(model.classes), cup=[None] * n,
                  notes=[f"learned: {' / '.join(model.classes)} classifier ({model.trained_on or 'built in'})"])
    width = ctx.cfg.arena.width
    on = OnFloor(ctx, floor_of(ctx, "learned"))
    with np.errstate(invalid="ignore"):
        call = (rows[:, known] >= 0.5) | (rows[:, len(wnames) + known] >= 0.5)
    which = np.flatnonzero(call)
    if len(which):
        p = model.predict(rows[which][:, cols])
        nose = on.at("nose")
        centres = [on.metric(np.array(box_uv(c.center, width))) for c in ctx.cfg.cups]
        for i, t in enumerate(which.tolist()):
            probs = p[i].tolist()
            out.label[t] = model.classes[last_argmax(probs)]
            out.prob[t] = probs
            if not np.isnan(nose[t, 0]) and centres:
                d = [float(np.hypot(nose[t, 0] - c[0], nose[t, 1] - c[1])) for c in centres]
                out.cup[t] = first_argmin(d)
    exp = None
    if export:
        all_names = names + [f"sig_m_{s}" for s in SIGNALS] + [f"sig_t_{s}" for s in SIGNALS]
        exp = (all_names, np.concatenate([rows, np.stack(sig_m, 1), np.stack(sig_t, 1)], axis=1))
    return out, exp
