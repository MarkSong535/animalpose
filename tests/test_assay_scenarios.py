"""Synthetic analysis folders for the assay tests: the scenarios of ``rust/src/assay/tests.rs``
(a scripted open-field animal, a top-view three-chamber session), plus a multiview three-chamber
session with cameras, 3D keypoints and a side view, and a plus maze with walls for the classical
vision path. Shared by ``tests/test_assay_*.py`` (this module holds no tests itself)."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import cv2
import numpy as np

from animalpose.multiview.camera import Camera
from animalpose.skeleton import CANONICAL

NAMES = list(CANONICAL.names)
K = len(NAMES)
FPS = 30.0
FRAMES = 300


def idx(name: str) -> int:
    return NAMES.index(name)


def scripted() -> np.ndarray:
    """A 40 px animal in a 400 × 400 px open field: it walks along the top edge for 5 s, then sits
    hunched in the centre and grooms its face (front paws stroking at the nose, 4 Hz) for 5 s."""
    kp = np.full((FRAMES, K, 2), np.nan)
    for t in range(FRAMES):
        walking = t < FRAMES // 2
        if walking:
            p, length = (100.0 + 200.0 * t / (FRAMES // 2), 40.0), 40.0
        else:
            p, length = (200.0, 200.0), 24.0
        nose = (p[0] + length / 2.0, p[1])

        def put(name, v):
            kp[t, idx(name)] = v

        put("spine_mid", p)
        put("nose", nose)
        put("tail_base", (p[0] - length / 2.0, p[1]))
        put("head_center", (nose[0] - 5.0, p[1]))
        put("left_ear", (nose[0] - 6.0, p[1] - 3.0))
        put("right_ear", (nose[0] - 6.0, p[1] + 3.0))
        put("spine_lower", (p[0] - length / 4.0, p[1]))
        for side, sign in (("left", -1.0), ("right", 1.0)):
            put(f"{side}_shoulder", (p[0] + length / 4.0, p[1] + sign * 6.0))
            put(f"{side}_hip", (p[0] - length / 4.0, p[1] + sign * 6.0))
            if walking:
                paw = (p[0] + length / 4.0, p[1] + sign * 8.0)
            else:
                stroke = 3.0 * math.sin(2 * math.pi * 4.0 * t / FPS)
                paw = (nose[0] - 3.0 + stroke, p[1] + sign * 2.0)
            put(f"{side}_front_paw", paw)
            put(f"{side}_hind_paw", (p[0] - length / 4.0, p[1] + sign * 8.0))
    return kp


def body_track(pose) -> np.ndarray:
    """One animal's keypoints per frame from its nose and heading (60 px nose to tail base); NaN where
    ``pose(t)`` is None."""
    kp = np.full((FRAMES, K, 2), np.nan)
    for t in range(FRAMES):
        got = pose(t)
        if got is None:
            continue
        nose, d = got

        def back(s):
            return (nose[0] - s * d[0], nose[1] - s * d[1])

        def side(s, w):
            return (nose[0] - s * d[0] - w * d[1], nose[1] - s * d[1] + w * d[0])

        for name, p in (("nose", nose), ("head_center", back(6.0)), ("left_ear", side(8.0, -4.0)),
                        ("right_ear", side(8.0, 4.0)), ("neck", back(12.0)), ("spine_upper", back(20.0)),
                        ("spine_mid", back(30.0)), ("spine_lower", back(45.0)), ("tail_base", back(60.0))):
            kp[t, idx(name)] = p
    return kp


def write_tracks(path: Path, tracks: list[np.ndarray], boxes: list[np.ndarray | None] | None = None,
                 conf: float = 0.9, frames: int = FRAMES, fps: float = FPS) -> None:
    """A ``tracks.npz`` as ``predict`` writes it (float32 arrays, int64 frames)."""
    members = {"times": (np.arange(frames) / fps).astype(np.float32), "keypoint_names": np.array(NAMES)}
    for i, kp in enumerate(tracks):
        tid = i + 1
        members[f"track{tid}_frames"] = np.arange(frames, dtype=np.int64)
        members[f"track{tid}_keypoints"] = kp.astype(np.float32)
        members[f"track{tid}_conf"] = np.full((frames, K), conf, np.float32)
        b = None if boxes is None else boxes[i]
        if b is not None:
            members[f"track{tid}_boxes"] = b.astype(np.float32)
    np.savez_compressed(path, **members)


def open_field(dir: Path) -> None:
    kp = scripted()
    p = kp[:, idx("spine_mid")]
    boxes = np.stack([p[:, 0] - 30, p[:, 1] - 30, p[:, 0] + 30, p[:, 1] + 30], 1)
    write_tracks(dir / "tracks.npz", [kp], [boxes])


def manual_layout(zones: Path, rig: str, floor, extra: dict | None = None) -> None:
    zones.mkdir(parents=True, exist_ok=True)
    layout = {"rig": rig, "method": 0, "source": "manual", "status": "ok", "reason": "", "image_size": [0, 0],
              "floor": [list(map(float, p)) for p in floor], "zones": [], "finder": "", "wall_scores": {}}
    layout.update(extra or {})
    (zones / f"{rig}.json").write_text(json.dumps(layout))


def three_chamber_top(dir: Path) -> None:
    """The top-view three-chamber session of ``a_three_chamber_run_scores_cup_investigation``."""

    def test_pose(t):
        if t <= 89:
            return (158.0, 240.0), (-1.0, 0.0)
        if t <= 149:
            return (200.0 + 200.0 * (t - 90) / 60.0, 100.0), (1.0, 0.0)
        if t <= 179:
            return (500.0, 182.0), (1.0, 0.0)
        if t <= 239:
            return (500.0, 182.0), (0.0, 1.0)
        return (500.0, 182.0 + 4.4 * min(t - 240, 20)), (0.0, 1.0)

    test = body_track(test_pose)
    caged = body_track(lambda t: ((115.0, 240.0), (1.0, 0.0)) if t % 10 < 7 else None)
    a, b = test.copy(), caged.copy()
    a[100:200], b[100:200] = caged[100:200], test[100:200]
    caged_r = body_track(lambda t: ((485.0, 240.0), (1.0, 0.0)) if t % 10 < 6 else None)
    write_tracks(dir / "tracks.npz", [a, b, caged_r])


def three_chamber_config(width: float = 0.8, extra: str = "") -> str:
    return (f"assay:\n  experiment: three_chamber\n  arena: {{width: {width!r}}}\n  cups:\n"
            f"  - {{name: L, center: [{-1.0 / 3.0!r}, 0.0], radius: 0.08, height: 0.15}}\n"
            f"  - {{name: R, center: [{1.0 / 3.0!r}, 0.0], radius: 0.08, height: 0.15}}\n{extra}")


# MARK: Multiview


def rig_cameras(width: float = 0.8) -> tuple[Camera, Camera]:
    top = Camera.look_at((0.0, 0.0, 1.6), (0.0, 0.0, 0.0), focal=480.0, size=(640, 480), name="top")
    side = Camera.look_at((0.0, -1.6, 0.35), (0.0, 0.0, 0.08), focal=520.0, size=(640, 480),
                          dist=np.array([0.02, -0.01, 0.0, 0.0, 0.0]), name="side")
    return top, side


def multiview(dir: Path, side_video: bool = True, width: float = 0.8) -> None:
    """A three-chamber session in 3D: the test mouse (box units, 0.12 long) visits cup L, grooms, rears
    and sniffs cup R; a caged mouse sits under cup L. Top and side tracks are the projections, with
    the side view losing the test mouse now and then; ``views.json`` points at a rendered side video
    showing the caged mouse as a dark blob inside cup L."""
    rng = np.random.default_rng(7)
    top_cam, side_cam = rig_cameras(width)
    n = FRAMES
    body_len = 0.12

    def test_at(t):
        if t < 80:  # facing cup L from its right, nose at the wire
            nose, d, z = (-1 / 3 + 0.08 + 0.006, 0.0), (-1.0, 0.0), 0.02
        elif t < 120:
            s = (t - 80) / 40.0
            nose, d, z = (-0.13 + 0.4 * s, 0.15), (1.0, 0.0), 0.02
        elif t < 190:  # grooming: hunched, still
            nose, d, z = (0.1, 0.15), (1.0, 0.0), 0.015
        elif t < 220:  # rearing
            nose, d, z = (0.15, 0.2), (0.0, 1.0), 0.1
        else:  # at cup R
            nose, d, z = (1 / 3 - 0.08 - 0.015, 0.0), (1.0, 0.0), 0.02
        return np.array(nose), np.array(d), z

    world = np.full((n, K, 3), np.nan)
    for t in range(n):
        nose, d, z = test_at(t)
        hunch = 0.6 if 120 <= t < 190 else 1.0
        length = body_len * hunch
        perp = np.array([-d[1], d[0]])

        def put(name, s, w=0.0, h=0.015):
            p = nose - s * length * d + w * perp
            world[t, idx(name)] = (p[0], p[1], h)

        rearing = 190 <= t < 220
        world[t, idx("nose")] = (nose[0], nose[1], z)
        put("head_center", 0.1, 0.0, z * 0.9)
        put("left_ear", 0.13, -0.012, z * 0.9)
        put("right_ear", 0.13, 0.012, z * 0.9)
        put("neck", 0.2, 0.0, z * 0.8)
        put("spine_upper", 0.33)
        put("spine_mid", 0.5)
        put("spine_lower", 0.75)
        put("tail_base", 1.0, 0.0, 0.01)
        put("left_shoulder", 0.3, -0.015)
        put("right_shoulder", 0.3, 0.015)
        put("left_hip", 0.75, -0.015)
        put("right_hip", 0.75, 0.015)
        if 120 <= t < 190:
            stroke = 0.004 * math.sin(2 * math.pi * 4.0 * t / FPS)
            for nm, w in (("left_front_paw", -0.004), ("right_front_paw", 0.004)):
                p = nose - (0.05 * length + stroke) * d + w * perp
                world[t, idx(nm)] = (p[0], p[1], z)
        elif rearing:
            for nm, w in (("left_front_paw", -0.01), ("right_front_paw", 0.01)):  # on the wall
                p = nose - 0.06 * d + w * perp
                world[t, idx(nm)] = (p[0], p[1], 0.03)
        else:
            put("left_front_paw", 0.3, -0.02, 0.0)
            put("right_front_paw", 0.3, 0.02, 0.0)
        put("left_hind_paw", 0.8, -0.02, 0.0)
        put("right_hind_paw", 0.8, 0.02, 0.0)
    world += rng.normal(0, 0.0004, world.shape)
    lost3d = rng.random(n) < 0.08
    caged = np.full((n, K, 3), np.nan)
    for t in range(n):
        c = np.array([-1 / 3 + 0.035 + 0.004 * math.sin(t / 15.0), 0.0])
        d = np.array([1.0, 0.0])
        for nm, s, h in (("nose", 0.0, 0.02), ("left_ear", 0.012, 0.022), ("right_ear", 0.012, 0.022),
                         ("head_center", 0.01, 0.02), ("neck", 0.02, 0.02), ("spine_mid", 0.045, 0.02),
                         ("tail_base", 0.09, 0.01)):
            p = c + (0.04 - s) * d
            w = -0.008 if nm == "left_ear" else 0.008 if nm == "right_ear" else 0.0
            caged[t, idx(nm)] = (p[0], p[1] + w, h)

    def project(cam, pts):
        uv = cam.project(pts.reshape(-1, 3)).reshape(pts.shape[:-1] + (2,))
        uv[np.isnan(pts[..., 0])] = np.nan
        return uv

    def boxes_of(kp):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanmin(kp, axis=1), np.nanmax(kp, axis=1)
        return np.concatenate([lo - 4, hi + 4], axis=1)

    test_world = world.copy()
    test_world[lost3d] = np.nan
    true_world = world.copy()
    top_test = project(top_cam, np.where(np.isnan(true_world), 0.0, true_world))
    top_test[np.isnan(true_world[..., 0])] = np.nan
    top_test += rng.normal(0, 0.3, top_test.shape)
    top_caged = project(top_cam, caged)
    side_test = project(side_cam, np.where(np.isnan(true_world), 0.0, true_world))
    side_test[np.isnan(true_world[..., 0])] = np.nan
    side_lost = rng.random(n) < 0.15
    side_test[side_lost] = np.nan
    side_caged = project(side_cam, caged)
    side_caged[(np.arange(n) % 9) == 0] = np.nan
    write_tracks(dir / "view0_tracks.npz", [top_test, top_caged], [boxes_of(top_test), boxes_of(top_caged)])
    write_tracks(dir / "view1_tracks.npz", [side_test, side_caged], [boxes_of(side_test), boxes_of(side_caged)])
    # npz track ids are 1-based (track1, track2); identities name animal 0 the test, 1 the caged.
    (dir / "identities.json").write_text(json.dumps([
        {"view": 0, "track": 1, "animal": 0}, {"view": 0, "track": 2, "animal": 1},
        {"view": 1, "track": 1, "animal": 0}, {"view": 1, "track": 2, "animal": 1}]))
    # The caged mouse is seen from above only: it has no 3D.
    np.savez_compressed(dir / "animals3d.npz", animal0_keypoints3d=test_world.astype(np.float32))
    (dir / "cameras.json").write_text(json.dumps([top_cam.to_dict(), side_cam.to_dict()]))
    views = [{"view": "top", "video": str(dir / "top.mp4")},
             {"view": "side", "video": str(dir / "side.mp4") if side_video else str(dir / "missing_side.mp4")}]
    (dir / "views.json").write_text(json.dumps(views))
    render_videos(dir, top_cam, side_cam, top_test, side_caged, side_video)


def _writer(path: Path, size=(640, 480), fps=FPS):
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def render_videos(dir: Path, top_cam, side_cam, top_test, side_caged, side_video: bool) -> None:
    """A light floor with the box and its cups from above, and a side wall with two wire cups (the
    left one holding a dark blob) from the side."""
    from animalpose.assay.cage import cylinder, pixels
    from animalpose.assay.config import Cup

    cups = [Cup("L", (-1 / 3, 0.0), 0.08, 0.15), Cup("R", (1 / 3, 0.0), 0.08, 0.15)]
    top_bg = np.full((480, 640), 60, np.uint8)
    corners = top_cam.project(np.array([[-0.5, -0.4, 0], [0.5, -0.4, 0], [0.5, 0.4, 0], [-0.5, 0.4, 0]]))
    cv2.fillConvexPoly(top_bg, np.round(corners).astype(np.int32), 210)
    w = _writer(dir / "top.mp4")
    for t in range(FRAMES):
        img = top_bg.copy()
        p = top_test[t]
        ok = ~np.isnan(p[:, 0])
        for q in p[ok]:
            cv2.circle(img, (int(q[0]), int(q[1])), 5, 40, -1)
        w.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    w.release()
    if not side_video:
        return
    side_bg = np.full((480, 640), 170, np.uint8)
    flat = side_bg.ravel()
    for cup in cups:
        for i in pixels(cylinder(side_cam, cup, cup.radius, (0.0, cup.height)), 640, 480):
            if (i % 640) % 7 == 0:
                flat[i] = 40
    w = _writer(dir / "side.mp4")
    for t in range(FRAMES):
        img = side_bg.copy()
        blob = Cup("", (-1 / 3 + 0.01 * math.sin(t / 15.0), 0.0), 0.045, 0.06)
        img.ravel()[pixels(cylinder(side_cam, blob, blob.radius, (0.0, blob.height)), 640, 480)] = 20
        w.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    w.release()


def plus_maze_video(path: Path, frames: int = 60) -> None:
    """A plus maze on a dark floor (the Rust maze test's picture, scaled up) with walls along the
    vertical arms."""
    img = np.full((400, 440), 30, np.uint8)
    img[180:224, 40:400] = 150
    img[20:380, 198:242] = 150
    for y0, y1 in ((20, 180), (224, 380)):
        img[y0:y1, 198:206] = 240
        img[y0:y1, 234:242] = 240
    w = _writer(path, size=(440, 400))
    for _ in range(frames):
        w.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    w.release()


def plus_maze_tracks(dir: Path, frames: int = 300) -> None:
    """An animal that walks the four arms of :func:`plus_maze_video`'s maze."""
    path = []
    for t in range(frames):
        s = (t % 100) / 100.0
        arm = (t // 100) % 4 if t < 300 else 0
        if arm == 0:
            p = (220.0, 200.0 - 160.0 * math.sin(math.pi * s))
            d = (0.0, -1.0) if s < 0.5 else (0.0, 1.0)
        elif arm == 1:
            p = (220.0 + 160.0 * math.sin(math.pi * s), 202.0)
            d = (1.0, 0.0) if s < 0.5 else (-1.0, 0.0)
        else:
            p = (220.0, 202.0 + 150.0 * math.sin(math.pi * s))
            d = (0.0, 1.0) if s < 0.5 else (0.0, -1.0)
        path.append((p, d))
    kp = np.full((frames, K, 2), np.nan)
    for t, (p, d) in enumerate(path):
        nose = (p[0] + 15 * d[0], p[1] + 15 * d[1])
        perp = (-d[1], d[0])
        for name, s, w in (("nose", 0, 0), ("head_center", 4, 0), ("left_ear", 6, -3), ("right_ear", 6, 3),
                           ("neck", 8, 0), ("spine_mid", 15, 0), ("spine_lower", 22, 0), ("tail_base", 30, 0),
                           ("left_front_paw", 10, -5), ("right_front_paw", 10, 5), ("left_hind_paw", 24, -5),
                           ("right_hind_paw", 24, 5), ("left_shoulder", 10, -4), ("right_shoulder", 10, 4),
                           ("left_hip", 22, -4), ("right_hip", 22, 4)):
            kp[t, idx(name)] = (nose[0] - s * d[0] + w * perp[0], nose[1] - s * d[1] + w * perp[1])
    sp = kp[:, idx("spine_mid")]
    boxes = np.stack([sp[:, 0] - 25, sp[:, 1] - 25, sp[:, 0] + 25, sp[:, 1] + 25], 1)
    write_tracks(dir / "tracks.npz", [kp], [boxes], frames=frames)
