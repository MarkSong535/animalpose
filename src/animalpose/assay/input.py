"""What the rules read, taken from a finished analysis folder so a rerun needs no network and no GPU
(port of ``rust/src/assay/input.rs``): ``tracks.npz`` of a single view, or for a multiview folder
``animals3d.npz``, ``view<N>_tracks.npz``, ``identities.json``, ``views.json`` and ``cameras.json``.

Arrays are read as the Rust engine reads them: every float array goes through ``float32`` (its
``.npy`` reader keeps ``f32``), integers widen to float.
"""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from animalpose.assay.config import AssayConfig
from animalpose.multiview.camera import Camera
from animalpose.skeleton import CANONICAL

CANONICAL_NAMES = list(CANONICAL.names)


@dataclass
class Track2d:
    """One tracked animal in one view, in that view's pixels (``Track2d``)."""

    id: int
    first: int  # first frame; rows cover first..first + rows
    rows: int
    keypoints: np.ndarray  # (rows, K, 2), NaN where unobserved
    conf: np.ndarray  # (rows, K)
    boxes: np.ndarray  # (rows, 4) xyxy

    def copy(self) -> Track2d:
        return Track2d(self.id, self.first, self.rows, self.keypoints.copy(), self.conf.copy(), self.boxes.copy())

    def row(self, frame: int) -> int | None:
        r = frame - self.first
        return r if 0 <= r < self.rows else None

    def point(self, frame: int, k: int):
        """``Track2d::point``: keypoint ``k`` at ``frame`` and its confidence, if observed."""
        r = self.row(frame)
        if r is None or k >= self.keypoints.shape[1]:
            return None
        p = self.keypoints[r, k]
        if not (np.isfinite(p[0]) and np.isfinite(p[1])):
            return None
        return (float(p[0]), float(p[1])), float(self.conf[r, k])

    def bbox(self, frame: int):
        r = self.row(frame)
        if r is None:
            return None
        b = self.boxes[r]
        return tuple(float(v) for v in b) if np.isfinite(b).all() else None

    def seen(self) -> int:
        """Frames with any observed keypoint (by its x)."""
        return int(np.isfinite(self.keypoints[..., 0]).any(axis=1).sum()) if self.rows else 0

    def row_points(self, k: int) -> np.ndarray:
        """``(rows, 2)`` keypoint ``k`` per row, NaN where unobserved."""
        p = self.keypoints[:, k].copy()
        p[~np.isfinite(p).all(axis=1)] = np.nan
        return p

    def dense(self, k: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Keypoint ``k`` over frames ``0..n`` ``(n, 2)`` and its confidence ``(n,)``, NaN where unseen."""
        pts = np.full((n, 2), np.nan)
        conf = np.full(n, np.nan)
        lo, hi = max(self.first, 0), min(self.first + self.rows, n)
        if hi > lo:
            pts[lo:hi] = self.row_points(k)[lo - self.first:hi - self.first]
            conf[lo:hi] = self.conf[lo - self.first:hi - self.first, k]
            conf[np.isnan(pts[:, 0])] = np.nan
        return pts, conf

    def dense_boxes(self, n: int) -> np.ndarray:
        out = np.full((n, 4), np.nan)
        lo, hi = max(self.first, 0), min(self.first + self.rows, n)
        if hi > lo:
            out[lo:hi] = self.boxes[lo - self.first:hi - self.first]
        return out


@dataclass
class Rig:
    """The cameras of a multiview rig, by role."""

    top: Camera
    side: Camera | None


@dataclass
class Input:
    """Everything the modules read (``Input``)."""

    n_frames: int = 0
    fps: float = 30.0
    names: list[str] = field(default_factory=list)
    top: Track2d | None = None  # the test animal in the top (or only) view
    top_others: list[Track2d] = field(default_factory=list)
    world: np.ndarray | None = None  # (n*K, 3) of the test animal in box units, NaN where missing
    side_test: list[Track2d] = field(default_factory=list)
    side_others: list[Track2d] = field(default_factory=list)
    rig: Rig | None = None
    top_video: str | Path | None = None  # as given (a path's text is part of the run's key)
    side_video: str | Path | None = None
    cups: list | None = None  # cage.CupState per cup, when the side view measured them

    def index(self, name: str) -> int | None:
        return self.names.index(name) if name in self.names else None

    def kpts(self) -> int:
        return len(self.names)


# MARK: Reading .npz the way the Rust reader does

_SUPPORTED = {"f4", "f8", "i8", "i4", "u1", "b1"}


def read_npz(path: Path) -> dict[str, np.ndarray]:
    """Every member of an ``.npz``; a dtype the Rust reader cannot read is an error there too."""
    out = {}
    try:
        archive = np.load(path, allow_pickle=False)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"cannot open {path}") from exc
    with archive:
        for key in archive.files:
            arr = archive[key]
            descr = arr.dtype.str
            if descr[0] == ">":
                raise ValueError(f"{path}: big-endian .npy dtype {descr!r} is not supported")
            if descr[1:] not in _SUPPORTED and arr.dtype.kind not in "US":
                raise ValueError(f"{path}: unsupported .npy dtype {descr[1:]!r}")
            out[key] = arr
    return out


def floats(npz: dict, key: str) -> np.ndarray | None:
    """``floats``: a float array through f32, an integer array widened; ``None`` otherwise."""
    arr = npz.get(key)
    if arr is None:
        return None
    if arr.dtype.kind == "f":
        return arr.astype(np.float32).astype(np.float64).ravel()
    if arr.dtype.str[1:] in ("i8", "i4"):
        return arr.astype(np.float64).ravel()
    return None


def texts(npz: dict, key: str) -> list[str] | None:
    arr = npz.get(key)
    if arr is None or arr.dtype.kind != "U":
        return None
    return [str(s).rstrip("\0") for s in arr.ravel()]


_TRACK = re.compile(r"^track([+-]?\d+)_frames$")


def read_tracks(path: Path) -> tuple[list[Track2d], np.ndarray, list[str]]:
    """``read_tracks``: the tracks of one view's ``tracks.npz``, its frame times and keypoint names."""
    npz = read_npz(path)
    names = texts(npz, "keypoint_names") or list(CANONICAL_NAMES)
    k = len(names)
    times = floats(npz, "times")
    times = np.zeros(0) if times is None else times
    tracks = []
    for key in npz:
        m = _TRACK.match(key)
        if not m:
            continue
        tid = int(m.group(1))
        p = f"track{tid}"
        frames = floats(npz, key)
        frames = np.zeros(0) if frames is None else frames
        rows = len(frames)
        f0 = frames[0] if rows else 0.0
        first = int(f0) if f0 == f0 and f0 > 0 else 0
        kp = floats(npz, f"{p}_smoothed")
        if kp is None:
            kp = floats(npz, f"{p}_keypoints")
        if kp is None:
            raise ValueError("a track without keypoints")
        conf = floats(npz, f"{p}_smoothed_conf")
        if conf is None:
            conf = floats(npz, f"{p}_conf")
        if conf is None:
            conf = np.ones(rows * k)
        boxes = floats(npz, f"{p}_boxes")
        if boxes is None:
            boxes = np.full(rows * 4, np.nan)
        if len(kp) != rows * k * 2 or len(conf) != rows * k or len(boxes) != rows * 4:
            raise ValueError(f"{path}: track {tid} has inconsistent arrays")
        tracks.append(Track2d(tid, first, rows, kp.reshape(rows, k, 2), conf.reshape(rows, k), boxes.reshape(rows, 4)))
    tracks.sort(key=lambda t: t.id)
    return tracks, times, names


def fps_of(times: np.ndarray) -> float | None:
    """The frame rate from the median (upper middle) positive frame interval."""
    d = np.diff(np.asarray(times, np.float64))
    d = np.sort(d[d > 0])
    return None if len(d) == 0 else float(1.0 / d[len(d) // 2])


def free_animal(input: Input, caged) -> int:
    """``free_animal``: rebuilds the test animal frame by frame from every top-view track.

    In each frame the test animal is the animal not ``caged`` (under a cup), and of several such the
    one nearest its last position; with none outside, an animal within half a body length of its
    last position is still it (climbing onto a cup). Its frames are taken out of the other tracks,
    so those hold only what is under the cups. Returns how many times it moved to another track.
    """
    k = input.kpts()
    n = input.n_frames
    body = next((input.index(name) for name in ("spine_mid", "neck", "spine_lower", "nose")
                 if input.index(name) is not None), None)
    if body is None:
        return 0
    all_ = ([input.top] if input.top is not None else []) + list(input.top_others)
    input.top = None
    input.top_others = []
    nose, tail = input.index("nose"), input.index("tail_base")
    lengths = []
    for tr in all_:
        if nose is None or tail is None:
            break
        a, b, c = tr.row_points(nose), tr.row_points(tail), tr.row_points(body)
        ok = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0]) & ~np.isnan(c[:, 0])
        for r in np.flatnonzero(ok):
            if not caged((float(c[r, 0]), float(c[r, 1]))):
                lengths.append(float(np.hypot(a[r, 0] - b[r, 0], a[r, 1] - b[r, 1])))
    lengths.sort()
    reach = lengths[len(lengths) // 2] / 2.0 if lengths else 0.0
    test = Track2d(-1, 0, n, np.full((n, k, 2), np.nan), np.zeros((n, k)), np.full((n, 4), np.nan))
    dense = [tr.dense(body, n)[0] for tr in all_]
    cache: dict[tuple[float, float], bool] = {}

    def is_caged(p):
        if p not in cache:
            cache[p] = bool(caged(p))
        return cache[p]

    last = None
    src = None
    switches = 0
    for t in range(n):
        here = []
        for i, d in enumerate(dense):
            if not np.isnan(d[t, 0]):
                p = (float(d[t, 0]), float(d[t, 1]))
                here.append((i, p, is_caged(p)))

        def dist(p):
            return 0.0 if last is None else float(np.hypot(p[0] - last[0], p[1] - last[1]))

        def nearest(free: bool):
            best = None
            for h in here:
                if (not h[2]) == free and (best is None or dist(h[1]) < dist(best[1])):
                    best = h
            return None if best is None else (best[0], best[1])

        pick = nearest(True)
        if pick is None:
            caged_pick = nearest(False)
            if caged_pick is not None and last is not None and dist(caged_pick[1]) <= reach:
                pick = caged_pick
        if pick is None:
            continue
        i, p = pick
        tr = all_[i]
        r = t - tr.first
        test.keypoints[t] = tr.keypoints[r]
        test.conf[t] = tr.conf[r]
        test.boxes[t] = tr.boxes[r]
        tr.keypoints[r] = np.nan
        switches += int(src is not None and src != i)
        last, src = p, i
        dense[i][t] = np.nan
    input.top = test
    input.top_others = all_
    return switches


def _others(tracks: list[Track2d], test: Track2d | None) -> list[Track2d]:
    return [t for t in tracks if test is None or t.id != test.id]


def _longest(tracks: list[Track2d]) -> Track2d | None:
    """The track seen in the most frames; of equals the last (``max_by_key``)."""
    best = None
    for t in tracks:
        if best is None or t.seen() >= best.seen():
            best = t
    return best


def roles(cameras: list[Camera], cfg: AssayConfig) -> tuple[int, int | None]:
    """``roles``: the view whose camera looks most straight down, and the one that looks most level."""

    def named(name: str):
        if not name:
            return None
        return next((i for i, c in enumerate(cameras) if c.name.lower() == name.lower()), None)

    down = [-float(c.R[2, 2]) for c in cameras]
    top = named(cfg.arena.top_view)
    if top is None:
        top = 0
        for i in range(len(cameras)):
            if down[i] >= down[top]:
                top = i
    side = named(cfg.arena.side_view)
    if side is None:
        rest = [i for i in range(len(cameras)) if i != top]
        side = min(rest, key=lambda i: abs(down[i])) if rest else None
    return top, side


def read_dir(dir: Path, cfg: AssayConfig, video: Path | None) -> Input:
    """``read_dir``: reads an analysis folder."""
    dir = Path(dir)
    if (dir / "animals3d.npz").is_file():
        return _read_multiview(dir, cfg)
    tracks, times, names = read_tracks(dir / "tracks.npz")
    top = _longest(tracks)
    n_frames = max(len(times), max((t.first + t.rows for t in tracks), default=0))
    fps = fps_of(times)
    return Input(n_frames=n_frames, fps=fps if fps is not None else 30.0, names=names, top=top,
                 top_others=_others(tracks, top), top_video=video or None)


def _uint(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _read_multiview(dir: Path, cfg: AssayConfig) -> Input:
    try:
        cams_raw = json.loads((dir / "cameras.json").read_text())
    except OSError as exc:
        raise ValueError("this multiview folder has no cameras.json; analyze it again") from exc
    cameras = [Camera.from_dict(d) for d in cams_raw]
    top_i, side_i = roles(cameras, cfg)
    views = json.loads((dir / "views.json").read_text())
    identities = json.loads((dir / "identities.json").read_text())

    def animal_of(view: int, track: int):
        for e in identities if isinstance(identities, list) else []:
            if isinstance(e, dict) and _uint(e.get("view")) == view and e.get("track") == track \
                    and not isinstance(e.get("track"), bool):
                return _uint(e.get("animal"))
        return None

    top_tracks, times, names = read_tracks(dir / f"view{top_i}_tracks.npz")
    k = len(names)
    npz = read_npz(dir / "animals3d.npz")
    spine = names.index("spine_mid") if "spine_mid" in names else 0

    def in_3d(t: Track2d) -> int:
        g = animal_of(top_i, t.id)
        v = None if g is None else floats(npz, f"animal{g}_keypoints3d")
        if v is None:
            return 0
        width = 3 * max(k, 1)
        rows = [v[i:i + width] for i in range(0, len(v), width)]
        return sum(1 for row in rows if spine * 3 < len(row) and np.isfinite(row[spine * 3]))

    scored = [(in_3d(t), t.seen(), t) for t in top_tracks]
    top = None
    best = None
    for s in scored:
        if best is None or (s[0], s[1]) >= (best[0], best[1]):
            best = s
    if best is not None and best[0] > 0:
        top = best[2]
    else:
        top = _longest(top_tracks)
    gid = animal_of(top_i, top.id) if top is not None else None
    top_others = _others(top_tracks, top)
    world = None
    if gid is not None:
        w = floats(npz, f"animal{gid}_keypoints3d")
        if w is not None:
            world = w[: len(w) // 3 * 3].reshape(-1, 3)
    n_frames = max(len(times), (len(world) // max(k, 1)) if world is not None else 0)
    side_test, side_others = [], []
    if side_i is not None:
        tracks, _, _ = read_tracks(dir / f"view{side_i}_tracks.npz")
        for t in tracks:
            if gid is not None and animal_of(side_i, t.id) == gid:
                side_test.append(t)
            else:
                side_others.append(t)

    def video_of(i: int):
        if isinstance(views, list) and i < len(views) and isinstance(views[i], dict):
            v = views[i].get("video")
            return v if isinstance(v, str) else None
        return None

    fps = fps_of(times)
    return Input(
        n_frames=n_frames, fps=fps if fps is not None else 30.0, names=names, top=top, top_others=top_others,
        world=world, side_test=side_test, side_others=side_others,
        rig=Rig(top=cameras[top_i], side=cameras[side_i] if side_i is not None else None),
        top_video=video_of(top_i), side_video=video_of(side_i) if side_i is not None else None, cups=None,
    )
