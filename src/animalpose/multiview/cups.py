"""Animals under cups (three-chamber cups, cages) kept apart from the free animals in every view.

A tracker that keeps a fixed number of identities hands a free animal's identity to a still animal
under a cup, or to a dark empty cup, whenever the two pass close; the free animal's track then jumps
in and out of the cup. Before views are fused, the tracks are rebuilt from their detections:

* the top view (:func:`split_caged`): everything whose body is inside a cup's footprint becomes that
  cup's track, and the rest are linked frame to frame by position;
* every other view (:func:`follow`): each detection is matched, frame by frame, to the top-view
  animal it is epipolar-consistent with. A side camera sees a free animal in front of a cup and the
  animal inside it at the same place in its image; the top view tells them apart.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from animalpose.multiview.camera import Camera, essential_matrix
from animalpose.skeleton import CANONICAL

# The body point of a detection, first one present: where the animal is.
BODY = ("spine_mid", "neck", "spine_lower", "nose")
# A body this far from a cup's centre, in cup radii, is under it.
INSIDE = 1.15
# Keypoints a detection pair needs in common (confidence above 0.3) to be compared across views.
MIN_POINTS = 3
# The largest epipolar distance (px) at which a detection is matched to a top-view animal in its frame.
FOLLOW_GATE = 20.0


def top_view(cameras: list[Camera]) -> int:
    """The camera that looks most straight down (world z up)."""
    return int(np.argmax([-c.R[2, 2] for c in cameras]))


def floor_points(cam: Camera, uv: np.ndarray, height: float = 0.0) -> np.ndarray:
    """Pixels ``(N, 2)`` -> world ``(x, y)`` where their rays meet the plane ``z = height``."""
    xn = cam.undistort_points(np.asarray(uv, float).reshape(-1, 2))
    rays = np.c_[xn, np.ones(len(xn))] @ cam.R  # camera -> world directions
    c = cam.center
    s = (height - c[2]) / rays[:, 2]
    return c[:2] + s[:, None] * rays[:, :2]


def _body(kp: np.ndarray) -> np.ndarray:
    """``(T, 2)`` body position per row, NaN where no body point is seen."""
    out = np.full((len(kp), 2), np.nan)
    for name in reversed(BODY):
        p = kp[:, CANONICAL.index(name)]
        ok = np.isfinite(p).all(1)
        out[ok] = p[ok]
    return out


def _gather(tracks: dict, rows: list[tuple[int, int, int]], track_id: int):
    """A track from ``(frame, source track, source row)`` rows, dense from its first to its last
    frame like the tracker's own (NaN boxes and keypoints, zero confidence where unseen)."""
    rows = sorted(rows)
    src = tracks[rows[0][1]]
    frames = np.arange(rows[0][0], rows[-1][0] + 1, dtype=src.frames.dtype)
    k = src.keypoints.shape[1]
    boxes = np.full((len(frames), 4), np.nan)
    kp = np.full((len(frames), k, 2), np.nan)
    conf = np.zeros((len(frames), k))
    for f, t, r in rows:
        i = f - frames[0]
        boxes[i], kp[i], conf[i] = tracks[t].boxes[r], tracks[t].keypoints[r], tracks[t].conf[r]
    return type(src)(track_id, frames, boxes, kp, conf)


def _instances(result) -> list[tuple]:
    """Every detection: ``(frame, track id, row, body position, mean confidence, box diagonal)``."""
    inst = []
    for tid, tr in result.tracks.items():
        pos = _body(tr.keypoints)
        diag = np.hypot(tr.boxes[:, 2] - tr.boxes[:, 0], tr.boxes[:, 3] - tr.boxes[:, 1])
        conf = np.nanmean(np.where(np.isfinite(tr.conf), tr.conf, np.nan), axis=1)
        for r in np.flatnonzero(np.isfinite(pos).all(1)):
            inst.append((int(tr.frames[r]), tid, int(r), pos[r], float(np.nan_to_num(conf[r])), float(diag[r])))
    return inst


def _link(free: list[tuple], groups: list, max_gap: int) -> None:
    """Appends to ``groups`` the detections ``free`` linked frame to frame by position: Hungarian
    assignment to the open tracks, gated at 1.5 median box diagonals, a gap of up to ``max_gap``
    frames allowed. One detection and one open track are linked whatever the distance: there is
    nothing to confuse it with, and a fast animal at a low frame rate moves further than the gate."""
    diags = [i[5] for i in free if np.isfinite(i[5])]
    gate = 1.5 * (float(np.median(diags)) if diags else 50.0)
    by_frame: dict[int, list] = {}
    for i in free:
        by_frame.setdefault(i[0], []).append(i)
    open_: list[dict] = []  # {"group", "pos", "frame"}
    for f in sorted(by_frame):
        here = by_frame[f]
        live = [o for o in open_ if f - o["frame"] <= max_gap + 1]
        taken: set[int] = set()
        if live:
            cost = np.array([[np.linalg.norm(i[3] - o["pos"]) for o in live] for i in here])
            limit = np.inf if cost.shape == (1, 1) else gate
            for a, b in zip(*linear_sum_assignment(np.where(cost <= limit, cost, 1e9))):
                if cost[a, b] <= limit:
                    o = live[b]
                    groups[o["group"]].append((f, here[a][1], here[a][2]))
                    o.update(pos=here[a][3], frame=f)
                    taken.add(a)
        for a, i in enumerate(here):
            if a not in taken:
                open_.append({"group": len(groups), "pos": i[3], "frame": f})
                groups.append([(f, i[1], i[2])])


def cup_outline(cam: Camera, cup: tuple[float, ...]) -> np.ndarray:
    """The image outline of a cup ``(x, y, radius, height)`` widened to ``INSIDE`` radii: the convex
    hull of its rim and base circles, ``(N, 1, 2)`` for ``cv2.pointPolygonTest``."""
    x, y, r, h = cup
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = np.c_[x + INSIDE * r * np.cos(a), y + INSIDE * r * np.sin(a)]
    pts = np.vstack([cam.project(np.c_[ring, np.full(48, z)]) for z in (0.0, h)])
    return cv2.convexHull(pts.astype(np.float32))


def split_caged(result, cam: Camera, cups: list[tuple[float, ...]], max_gap: int = 90):
    """``result`` (the top view's tracking) with its tracks rebuilt: one track per occupied cup,
    and the free animals linked frame to frame by position (see :func:`_link`). ``cups`` are
    ``(x, y, radius, height)`` in world units (the floor at ``z = 0``). The new tracks carry boxes, keypoints and
    confidences (what fusion and the outputs read). Returns ``(result, caged)``, ``caged`` the new
    ids per cup."""
    inst = _instances(result)
    centres = np.array([c[:2] for c in cups], float).reshape(-1, 2)
    radii = np.array([c[2] for c in cups], float)
    under = np.full(len(inst), -1)
    if inst and len(cups):
        xy = floor_points(cam, np.array([i[3] for i in inst]))
        d = np.linalg.norm(xy[:, None] - centres[None], axis=-1) / radii
        under = np.where(d.min(1) < INSIDE, d.argmin(1), -1)
    groups: list[list[tuple[int, int, int]]] = []
    caged: dict[int, int] = {}
    # Under a cup: one track per cup, the most confident detection when two share a frame.
    for c in range(len(cups)):
        best: dict[int, tuple] = {}
        for i, u in zip(inst, under):
            if u == c and (i[0] not in best or i[4] > best[i[0]][4]):
                best[i[0]] = i
        if best:
            caged[c] = len(groups)
            groups.append([(f, i[1], i[2]) for f, i in best.items()])
    _link([i for i, u in zip(inst, under) if u < 0], groups, max_gap)
    tracks = {g: _gather(result.tracks, rows, g) for g, rows in enumerate(groups)}
    return replace(result, tracks=tracks), caged


def _pair_distance(ka, ca, kb, cb, cam_a: Camera, cam_b: Camera, E: np.ndarray, conf_thresh: float = 0.3) -> float:
    """Median symmetric epipolar distance (px) between one detection in each view, over the
    keypoints both see with confidence above ``conf_thresh``, or over every keypoint both show when
    fewer than ``MIN_POINTS`` are that confident (a dim camera); inf with fewer than ``MIN_POINTS``."""
    seen = np.isfinite(ka).all(-1) & np.isfinite(kb).all(-1)
    ok = seen & (ca > conf_thresh) & (cb > conf_thresh)
    if ok.sum() < MIN_POINTS:
        ok = seen
    if ok.sum() < MIN_POINTS:
        return np.inf
    xa = np.c_[cam_a.undistort_points(ka[ok]), np.ones(ok.sum())]
    xb = np.c_[cam_b.undistort_points(kb[ok]), np.ones(ok.sum())]
    la, lb = xa @ E.T, xb @ E
    num = np.abs(np.sum(xb * la, axis=1))
    d = 0.5 * (num / np.linalg.norm(la[:, :2], axis=1) * cam_b.K[0, 0]
               + num / np.linalg.norm(lb[:, :2], axis=1) * cam_a.K[0, 0])
    return float(np.median(d))


def follow(result, cam: Camera, ref, ref_cam: Camera, caged: dict[int, tuple[float, ...]] | None = None,
           gate: float = FOLLOW_GATE, max_gap: int = 90):
    """``result`` (one view's tracking) with its tracks rebuilt to follow ``ref`` (the top view's,
    after :func:`split_caged`): in every frame each detection is matched (Hungarian on the epipolar
    distance, accepted up to ``gate`` px) to a ``ref`` track seen in that frame, and takes that
    track's id; the detections left over are linked by position as tracks of their own. ``caged``
    maps a ``ref`` track to its cup ``(x, y, radius, height)``: only a detection inside the cup's
    outline in this view can be that animal (a free animal passes in front of the cup)."""
    E = essential_matrix(ref_cam, cam)
    outlines = {tid: cup_outline(cam, cup) for tid, cup in (caged or {}).items()}
    def allowed(tid: int, i: tuple) -> bool:
        o = outlines.get(tid)
        return o is None or cv2.pointPolygonTest(o, (float(i[3][0]), float(i[3][1])), False) >= 0
    ref_rows: dict[int, list[tuple[int, int]]] = {}
    for tid, tr in ref.tracks.items():
        for r in np.flatnonzero(np.isfinite(tr.keypoints).any(axis=(1, 2))):
            ref_rows.setdefault(int(tr.frames[r]), []).append((tid, int(r)))
    inst = _instances(result)
    by_frame: dict[int, list[int]] = {}
    for n, i in enumerate(inst):
        by_frame.setdefault(i[0], []).append(n)
    matched: dict[int, list[tuple[int, int, int]]] = {}
    left: list[tuple] = []
    for f in sorted(by_frame):
        here, refs = by_frame[f], ref_rows.get(f, [])
        taken: set[int] = set()
        if refs:
            cost = np.array([[_pair_distance(ref.tracks[rt].keypoints[rr], ref.tracks[rt].conf[rr],
                                             result.tracks[inst[n][1]].keypoints[inst[n][2]],
                                             result.tracks[inst[n][1]].conf[inst[n][2]], ref_cam, cam, E)
                              if allowed(rt, inst[n]) else np.inf
                              for rt, rr in refs] for n in here])
            for a, b in zip(*linear_sum_assignment(np.where(cost <= gate, cost, 1e9))):
                if cost[a, b] <= gate:
                    i = inst[here[a]]
                    matched.setdefault(refs[b][0], []).append((f, i[1], i[2]))
                    taken.add(a)
        left += [inst[n] for a, n in enumerate(here) if a not in taken]
    groups: list[list[tuple[int, int, int]]] = []
    _link(left, groups, max_gap)
    tracks = {tid: _gather(result.tracks, rows, tid) for tid, rows in sorted(matched.items())}
    first = max(list(ref.tracks) + [-1]) + 1
    tracks.update({first + g: _gather(result.tracks, rows, first + g) for g, rows in enumerate(groups)})
    return replace(result, tracks=tracks)


def identities_by_id(tracks: list, top: int) -> dict[tuple[int, int], int]:
    """Global ids once every view follows the top view (:func:`follow`): a track carrying a top-view
    track's id is that animal; the tracks of other views that matched nothing are each their own.
    Numbered like :func:`animalpose.multiview.fusion.fuse_identities`, most frames first."""
    ref = {t.track_id for t in tracks if t.view == top}
    clusters: dict[tuple, list] = {}
    for t in tracks:
        key = ("ref", t.track_id) if t.track_id in ref else ("own", t.view, t.track_id)
        clusters.setdefault(key, []).append(t)
    ordered = sorted(clusters.values(), key=lambda c: -sum(len(t.frames) for t in c))
    return {(t.view, t.track_id): g for g, c in enumerate(ordered) for t in c}
