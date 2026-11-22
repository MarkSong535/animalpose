"""The pieces of the Python assay port one at a time, on small hand-made inputs: reading analysis
folders, the arena and maze finders' edge cases, the arena network's checks, the learned model's
loading, the trainer's label table, the Rust numeric conventions and the config readers."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from animalpose.assay import _compat, arena, features, learned, maze, temporal
from animalpose.assay import input as inputs
from animalpose.assay.config import AssayConfig, Cup, checkpoint_path, defaults, node, repo_path
from animalpose.multiview.camera import Camera

sys.path.insert(0, str(Path(__file__).parent))
import test_assay_scenarios as sc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# MARK: Reading analysis folders (input.py)


def _track(first=0, rows=3, k=2):
    kp = np.arange(rows * k * 2, dtype=float).reshape(rows, k, 2)
    kp[1, 1] = np.nan
    return inputs.Track2d(7, first, rows, kp, np.full((rows, k), 0.8), np.arange(rows * 4, dtype=float).reshape(rows, 4))


def test_a_track_answers_by_frame_and_copies_deeply():
    t = _track(first=10)
    assert t.point(10, 0) == ((0.0, 1.0), 0.8)
    assert t.point(11, 1) is None and t.point(9, 0) is None and t.point(10, 5) is None
    assert t.bbox(12) == (8.0, 9.0, 10.0, 11.0) and t.bbox(13) is None
    c = t.copy()
    c.keypoints[0, 0, 0] = 99.0
    assert t.keypoints[0, 0, 0] == 0.0 and c.id == t.id and c.first == 10
    boxes = t.dense_boxes(12)
    assert np.isnan(boxes[:10]).all() and boxes[11].tolist() == [4.0, 5.0, 6.0, 7.0]
    assert np.isnan(_track(first=20).dense_boxes(12)).all()
    assert inputs.Track2d(1, 0, 0, np.zeros((0, 2, 2)), np.zeros((0, 2)), np.zeros((0, 4))).seen() == 0


def test_an_npz_the_rust_reader_cannot_read_is_refused(tmp_path):
    bad = tmp_path / "bad.npz"
    bad.write_text("not a zip")
    with pytest.raises(ValueError, match="cannot open"):
        inputs.read_npz(bad)
    np.savez(tmp_path / "be.npz", a=np.zeros(3, ">f4"))
    with pytest.raises(ValueError, match="big-endian .npy dtype '>f4' is not supported"):
        inputs.read_npz(tmp_path / "be.npz")
    np.savez(tmp_path / "f2.npz", a=np.zeros(3, np.float16))
    with pytest.raises(ValueError, match="unsupported .npy dtype 'f2'"):
        inputs.read_npz(tmp_path / "f2.npz")
    np.savez(tmp_path / "ok.npz", flags=np.ones(2, bool), names=np.array(["a"]), n=np.arange(2, dtype=np.int32))
    z = inputs.read_npz(tmp_path / "ok.npz")
    assert inputs.floats(z, "flags") is None and inputs.texts(z, "flags") is None
    assert inputs.floats(z, "n").tolist() == [0.0, 1.0] and inputs.texts(z, "names") == ["a"]


def test_tracks_need_keypoints_of_the_right_size_and_default_their_confidence(tmp_path):
    p = tmp_path / "tracks.npz"
    np.savez(p, track1_frames=np.arange(2))
    with pytest.raises(ValueError, match="a track without keypoints"):
        inputs.read_tracks(p)
    np.savez(p, track1_frames=np.arange(2), track1_keypoints=np.zeros((3, sc.K, 2), np.float32))
    with pytest.raises(ValueError, match="track 1 has inconsistent arrays"):
        inputs.read_tracks(p)
    np.savez(p, track3_frames=np.arange(5, 7), track3_smoothed=np.ones((2, sc.K, 2), np.float32))
    tracks, times, names = inputs.read_tracks(p)
    assert names == sc.NAMES and len(times) == 0
    (t,) = tracks
    assert t.id == 3 and t.first == 5 and (t.conf == 1.0).all() and np.isnan(t.boxes).all()
    assert inputs.fps_of(np.zeros(3)) is None


def test_finding_the_free_animal_needs_a_body_keypoint():
    inp = inputs.Input(n_frames=2, names=["left_ear", "right_ear"], top=_track(rows=2))
    assert inputs.free_animal(inp, lambda p: False) == 0
    assert inp.top is not None and inp.top_others == []


def test_without_nose_and_tail_the_free_animal_keeps_only_animals_outside_the_cups():
    """No body length can be measured, so an animal under a cup is never taken for the test animal."""
    n = 4
    free = np.full((n, 1, 2), np.nan)
    free[:2, 0] = [[0.0, 0.0], [1.0, 0.0]]
    caged = np.full((n, 1, 2), np.nan)
    caged[:, 0] = [5.0, 5.0]
    tracks = [inputs.Track2d(i + 1, 0, n, kp, np.ones((n, 1)), np.full((n, 4), np.nan))
              for i, kp in enumerate((free, caged))]
    inp = inputs.Input(n_frames=n, names=["spine_mid"], top=tracks[0], top_others=[tracks[1]])
    assert inputs.free_animal(inp, lambda p: p[0] > 4.0) == 0
    seen = ~np.isnan(inp.top.keypoints[:, 0, 0])
    assert seen.tolist() == [True, True, False, False]


def test_camera_roles_can_be_named_in_the_config():
    top, side = sc.rig_cameras()
    cfg = defaults("three_chamber")
    assert inputs.roles([side, top], cfg) == (1, 0)
    cfg.arena.top_view, cfg.arena.side_view = "SIDE", "top"
    assert inputs.roles([side, top], cfg) == (0, 1)
    cfg.arena.side_view = ""
    assert inputs.roles([top], defaults("three_chamber")) == (0, None)


def test_a_multiview_folder_reads_its_views_and_identities_defensively(tmp_path):
    d = tmp_path / "s1"
    d.mkdir()
    sc.multiview(d, side_video=False)
    (d / "views.json").write_text(json.dumps({"not": "a list"}))
    (d / "identities.json").write_text(json.dumps([{"view": 0, "track": True, "animal": 0}, "junk"]))
    inp = inputs.read_dir(d, defaults("three_chamber"), None)
    assert inp.top_video is None and inp.side_video is None
    # No identity names a 3D animal: the longest top track (of equals the last) is the test animal.
    assert inp.world is None and inp.top.id == 2 and len(inp.side_others) == 2 and not inp.side_test


# MARK: Videos (video.py)


def _video(path: Path, frames: int = 6, size=(64, 48)) -> None:
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for t in range(frames):
        img = np.full((size[1], size[0], 3), 20 * t, np.uint8)
        w.write(img)
    w.release()


def test_grey_matches_opencv():
    import cv2

    from animalpose.assay.video import grey

    bgr = np.random.default_rng(0).integers(0, 256, (16, 16, 3)).astype(np.uint8)
    assert (grey(bgr) == cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)).all()


def test_without_ffmpeg_opencv_reads_the_video(tmp_path, monkeypatch):
    from animalpose.assay import video

    monkeypatch.setattr(video, "ffmpeg", lambda: None)
    monkeypatch.setattr(video, "ffprobe", lambda: None)
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=9)
    info = video.probe(clip)
    assert (info.width, info.height, info.frames) == (64, 48, 9) and abs(info.fps - 30.0) < 1e-6
    frames = list(video.read(clip, 4))
    assert len(frames) == 4 and frames[0].shape == (48, 64) and frames[0].dtype == np.uint8
    assert len(list(video.read(clip))) == 9
    picked = video.frames_evenly(clip, 3)
    assert [t for t, _ in picked] == [1, 4, 7]
    assert abs(int(picked[1][1].mean()) - 80) <= 3  # frame 4 is grey level 80
    with pytest.raises(ValueError, match="no video file"):
        video.probe(tmp_path / "none.mp4")
    junk = tmp_path / "junk.mp4"
    junk.write_text("not a video")
    with pytest.raises(ValueError, match="cannot read"):
        video.probe(junk)
    with pytest.raises(ValueError, match="cannot read"):
        list(video._cv2_frames(junk, None))


def test_the_tools_are_found_on_the_path_or_in_the_usual_places(monkeypatch, tmp_path):
    from animalpose.assay import video

    monkeypatch.setenv("ANIMALPOSE_FFMPEG", str(tmp_path / "my-ffmpeg"))
    assert video.ffmpeg() == str(tmp_path / "my-ffmpeg")
    monkeypatch.delenv("ANIMALPOSE_FFPROBE", raising=False)
    monkeypatch.setattr(video.shutil, "which", lambda name: None)
    expected = next((str(Path(d) / "ffprobe") for d in ("/opt/homebrew/bin", "/usr/local/bin")
                     if (Path(d) / "ffprobe").is_file()), None)
    assert video.ffprobe() == expected
    assert video._passthrough(str(tmp_path / "no-such-ffmpeg")) == ["-vsync", "0"]


def _fake_probe(monkeypatch, payload: dict | None, returncode: int = 0, stderr: bytes = b""):
    from animalpose.assay import video

    class Done:
        def __init__(self):
            self.returncode = returncode
            self.stdout = json.dumps(payload).encode() if payload is not None else b""
            self.stderr = stderr

    monkeypatch.setattr(video, "ffprobe", lambda: "ffprobe")
    monkeypatch.setattr(video.subprocess, "run", lambda *a, **k: Done())
    return video


def test_ffprobe_answers_are_read_leniently(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"x")
    video = _fake_probe(monkeypatch, {"streams": [{"width": "640", "height": 480, "avg_frame_rate": "0/0",
                                                   "r_frame_rate": "25", "nb_frames": "N/A",
                                                   "nb_read_packets": "12"}]})
    info = video.probe(clip)
    assert (info.width, info.height, info.fps, info.frames) == (640, 480, 25.0, 12)
    video = _fake_probe(monkeypatch, {"streams": [{"width": 8, "height": 8, "avg_frame_rate": "x/y",
                                                   "r_frame_rate": 3}]})
    info = video.probe(clip)
    assert info.fps is None and info.frames == 0
    video = _fake_probe(monkeypatch, {"streams": [{"width": None, "height": 8}]})
    with pytest.raises(ValueError, match="ffprobe reported no size"):
        video.probe(clip)
    video = _fake_probe(monkeypatch, {"streams": []})
    with pytest.raises(ValueError, match="has no video stream"):
        video.probe(clip)
    video = _fake_probe(monkeypatch, None, returncode=1, stderr=b"Invalid data found\n")
    with pytest.raises(ValueError, match="ffprobe cannot read .*: Invalid data found$"):
        video.probe(clip)


def _have_ffmpeg() -> bool:
    from animalpose.assay.video import ffmpeg, ffprobe

    return ffmpeg() is not None and ffprobe() is not None


@pytest.mark.skipif(not _have_ffmpeg(), reason="needs ffmpeg")
def test_ffmpeg_errors_are_reported(tmp_path):
    from animalpose.assay import video

    junk = tmp_path / "junk.mp4"
    junk.write_text("not a video")
    with pytest.raises(ValueError, match="ffmpeg could not decode"):
        list(video._ffmpeg_frames(junk, video.VideoInfo(4, 4, 30.0, 1), None, None))
    clip = tmp_path / "clip.mp4"
    _video(clip, frames=2)
    with pytest.raises(ValueError, match="ffmpeg ended in the middle of a frame"):
        list(video._ffmpeg_frames(clip, video.VideoInfo(1000, 1000, 30.0, 2), None, None))
    assert [f.shape for f in video.read(clip)] == [(48, 64)] * 2


def test_a_video_without_frames_has_no_background(tmp_path, monkeypatch):
    from animalpose.assay import motion

    monkeypatch.setattr(motion, "sample", lambda video, n: [])
    with pytest.raises(ValueError, match="has no frames"):
        motion.background(tmp_path / "empty.mp4", 10)


# MARK: Arena geometry and finders (arena.py)


def test_zones_index_points_and_measure_how_far_outside_a_point_is():
    layout = arena.Layout(zones=[arena.Zone("a", "x", [[0, 0], [2, 0], [2, 2], [0, 2]]),
                                 arena.Zone("b", "x", [[1, 0], [4, 0], [4, 2], [1, 2]])])
    idx = layout.zone_index(np.array([[0.5, 1.0], [1.5, 1.0], [3.0, 1.0], [9.0, 9.0], [np.nan, 1.0]]))
    assert idx.tolist() == [0, 0, 1, -1, -1]
    assert layout.outside_by((1.0, 1.0)) == 0.0 and abs(layout.outside_by((5.0, 1.0)) - 1.0) < 1e-12


def test_layout_files_must_hold_an_object(tmp_path):
    (tmp_path / "list.json").write_text("[]")
    with pytest.raises(ValueError, match="cannot read"):
        arena.Layout.load(tmp_path / "list.json")
    (tmp_path / "dir.json").mkdir()
    with pytest.raises(ValueError, match="cannot open"):
        arena.Layout.load(tmp_path / "dir.json")
    with pytest.raises(ValueError, match="a layout must be a JSON object"):
        arena.Layout.from_json([])


def test_homographies_need_four_distinct_corners():
    assert arena.solve([0.0, 0.0, 0.0, 1.0], [1.0, 1.0], 2) is None
    with pytest.raises(ValueError, match="needs four point pairs"):
        arena.homography([[0, 0]] * 3, [[0, 0]] * 3)
    with pytest.raises(ValueError, match="degenerate"):
        arena.Floor.from_corners([[0, 0], [0, 0], [0, 0], [0, 0]])


def test_mask_helpers_on_empty_and_tiny_inputs():
    m = np.zeros((10, 10), np.uint8)
    m[2:5, 2:5] = 1
    assert (arena.morph_open(m, 1) == m).all() and (arena.morph_close(m, 1) == m).all()
    assert not arena.component_at(m, (8, 8)).any() and arena.component_at(m, (3, 3)).sum() == 9
    assert not arena.largest(np.zeros((4, 4), np.uint8)).any()
    assert arena.floor_from_mask(m) is None and arena.rect_fill(m) == 0.0
    assert arena.track_box(np.zeros((5, 2))) is None
    assert arena.box_floor(np.zeros((10, 10), np.uint8), m) is None
    assert math.isnan(arena._np_median(np.zeros(0))) and arena._np_median(np.array([3.0, 1.0])) == 2.0
    assert arena.otsu_threshold(np.zeros((0, 0), np.uint8)) == 0
    assert arena.otsu_threshold(np.full((4, 4), 7, np.uint8)) == 0
    assert arena.median_u8([]) is None


def test_the_arena_mask_falls_back_to_the_region_over_the_centre():
    dark = np.zeros((40, 40), np.uint8)
    assert arena.arena_mask(dark).all()  # nothing but floor: the whole picture
    ring = np.full((40, 40), 200, np.uint8)
    ring[10:30, 10:30] = 20
    m = arena.arena_mask(ring)
    assert m[20, 20] and not m[2, 2]


def test_the_region_around_a_track_is_found_without_a_box_shape():
    img = np.full((120, 160), 30, np.uint8)
    img[20:100, 30:130] = 200
    a = np.arange(100) * 0.3
    track = np.stack([80 + 30 * np.cos(a), 60 + 20 * np.sin(a)], 1)
    mask = arena.arena_around(img, track)
    ys, xs = np.nonzero(mask)
    assert abs(xs.min() - 30) <= 3 and abs(xs.max() - 129) <= 3
    assert arena.arena_around(img, track[:5]) is None
    # A flat picture has no walls and no brighter region: nothing holds the track.
    assert arena.find_arena(np.full((120, 160), 90, np.uint8), track, "box") is None


def test_an_arena_running_off_the_picture_or_barely_walked_is_doubted():
    img = np.full((120, 160), 30, np.uint8)
    img[0:100, 0:130] = 200  # runs off the top and left edges
    a = np.arange(100) * 0.3
    track = np.stack([60 + 5 * np.cos(a), 50 + 5 * np.sin(a)], 1)
    found = arena.find_arena(img, track, "box")
    assert found is not None and found.floor is not None
    assert any("runs off the image" in d for d in found.doubts)
    assert any(d.startswith("the animal walked only") for d in found.doubts)


def test_a_round_arena_is_found_as_a_disc_or_boxed_around():
    """With ``any`` the disc is the arena; with ``box`` its floor is a quadrilateral around the disc."""
    import cv2

    img = np.full((160, 160), 30, np.uint8)
    cv2.circle(img, (80, 80), 60, 200, -1)
    a = np.arange(100) * 0.3
    track = np.stack([80 + 30 * np.cos(a), 80 + 30 * np.sin(a)], 1)
    boxed = arena.find_arena(img, track, "box")
    assert all(math.hypot(x - 80, y - 80) > 55 for x, y in boxed.floor)
    found = arena.find_arena(img, track, "any")
    assert found is not None and abs(int(found.mask.sum()) - int((img > 100).sum())) < 0.1 * int((img > 100).sum())


def test_the_arena_mask_takes_the_bright_region_when_neither_covers_the_centre():
    img = np.full((100, 100), 200, np.uint8)
    img[:, :30] = 20  # the largest dark region, away from the centre
    img[45:55, 45:55] = 20  # the centre is dark...
    img[47:53, 55:] = 20  # ...and open to the border, so the bright region has no hole there
    m = arena.arena_mask(img)
    assert not m[50, 50] and m[10, 60] and not m[10, 10]


def test_layouts_are_drawn_with_their_zones_and_track():
    bg = np.full((50, 60), 100, np.uint8)
    layout = arena.Layout(floor=[[5, 5], [55, 5], [55, 45], [5, 45]],
                          zones=[arena.Zone("c", "center", [[20, 20], [30, 20], [30, 30], [20, 30]]),
                                 arena.Zone("x", "other", [[0, 0], [9, 0], [0, 9]])])
    px = arena.render(bg, layout, np.array([[40.0, 40.0], [70.0, 1.0]]))
    assert px.shape == (50, 60, 3)
    assert px[5, 30].tolist() == [255, 255, 255] and px[20, 25].tolist() == [0, 200, 255]
    assert px[40, 40].tolist() == [0, 200, 230] and px[0, 4].tolist() == [230, 160, 60]
    assert px[25, 25].tolist() == [50, 50, 50]


# MARK: The plus maze finder (maze.py)


def test_a_maze_finder_says_why_it_cannot_lay_out_a_maze():
    cfg = defaults("plus_maze").maze
    flat = maze.detect(np.full((64, 64), 90, np.uint8), cfg, "maze", np.zeros((0, 2)))
    assert flat.status == "needs_review" and flat.reason == "no maze found in the background"
    img = np.full((200, 200), 30, np.uint8)
    import cv2

    cv2.line(img, (20, 100), (180, 100), 200, 20)
    cv2.line(img, (50, 48), (150, 152), 200, 20)  # crossing at ~46°
    slanted = maze.detect(img, cfg, "maze", np.zeros((0, 2)))
    assert slanted.status == "needs_review" and slanted.reason.endswith("apart, not 90°")
    assert maze.axis(np.zeros((5, 5), np.uint8), 0.0) is None
    tiny = np.zeros((10, 10), np.uint8)
    tiny[4:6, 4:6] = 1
    assert maze.axis(tiny, 0.0) is None
    assert maze.intersect((0, 0), (1, 0), (0, 1), (1, 0)) is None
    assert maze.wall_score(img, img * 0.0, img * 0.0, (500.0, 500.0), (1.0, 0.0), 0.0, 10.0, 4.0) == 0.0
    assert maze.wall_score(img, img * 0.0, img * 0.0, (100.0, 100.0), (1.0, 0.0), 0.0, 10.0, 1.0) == 0.0
    assert maze.clahe(np.full((4, 4), 9, np.uint8), 2.0, 8).shape == (4, 4)


# MARK: The arena network's checks (arena_model.py)


def _definition(**kw):
    from animalpose.assay.arena_model import ArenaDef

    d = dict(name="box", points=["a", "b", "c", "d"], input_size=(64, 64), floor=[1, 2, 3, 4], zones=[])
    d.update(kw)
    return ArenaDef(**d)


def test_an_arena_definition_is_checked():
    with pytest.raises(ValueError, match="2 points, at least 3 needed"):
        _definition(points=["a", "b"], floor=[]).check()
    with pytest.raises(ValueError, match="the floor needs 4 points"):
        _definition(floor=[1, 2, 3]).check()
    with pytest.raises(ValueError, match=r"input \[60, 64\] is not a multiple of 32"):
        _definition(input_size=(60, 64)).check()
    with pytest.raises(ValueError, match="names a point outside 1..=4"):
        _definition(floor=[1, 2, 3, 5]).check()
    with pytest.raises(ValueError, match="zone z has under 3 points"):
        _definition(zones=[{"name": "z", "kind": "x", "polygon": [1, 2]}]).check()
    _definition(zones=[{"name": "z", "kind": "x", "polygon": [1, 2, "1-3 x 2-4"]}]).check()


def test_a_detection_is_doubted_point_by_point():
    from animalpose.assay.arena_model import ArenaModel, Detection

    model = ArenaModel(_definition(), None, 8)
    det = Detection(points=[[0, 0], [100, 0], [100, 80], [-30, 80]], conf=[0.9, 0.1, 0.9, 0.9],
                    spread=[0.0, 0.0, 9.0, 0.0], frames=4)
    layout = model.layout(det, "box", np.zeros((80, 100), np.uint8), defaults("open_field").maze)
    assert layout.status == "needs_review" and layout.source == "model"
    assert layout.reason == "b found with confidence 0.10; c moves 9 px between frames; d is outside the image"
    good = Detection(points=[[0, 0], [100, 0], [100, 80], [0, 80]], conf=[0.9] * 4, spread=[0.0] * 4, frames=4)
    layout = model.layout(good, "box", np.zeros((80, 100), np.uint8), defaults("open_field").maze)
    assert layout.status == "ok" and layout.finder == "arena model box (4 frames)"
    bent = Detection(points=[[0, 0], [100, 80], [100, 0], [0, 80]], conf=[0.9] * 4, spread=[0.0] * 4, frames=4)
    assert model.layout(bent, "box", np.zeros((80, 100), np.uint8),
                        defaults("open_field").maze).reason == "the floor is not a convex quadrilateral"
    with pytest.raises(ValueError, match="no frames to find the arena in"):
        model.detect([])


ARENA_PT = ROOT / "samples" / "models" / "arena" / "sample-arena-grooming.pt"
needs_arena = pytest.mark.skipif(not ARENA_PT.is_file(), reason="no sample arena model")


@needs_arena
def test_an_arena_checkpoint_is_checked_before_it_is_used(tmp_path):
    import torch

    from animalpose.assay.arena_model import ArenaModel

    ckpt = torch.load(ARENA_PT, map_location="cpu", weights_only=False)

    def save(name, **change):
        c = {**ckpt, **change}
        torch.save(c, tmp_path / name)
        return tmp_path / name

    with pytest.raises(ValueError, match="cannot read .*no checkpoint at"):
        ArenaModel.load(tmp_path / "none.pt")
    with pytest.raises(ValueError, match="holds a pose network, not an arena detector"):
        ArenaModel.load(save("pose.pt", kind="pose"))
    cfg = ckpt["model_cfg"]
    with pytest.raises(ValueError, match="carries no arena definition"):
        ArenaModel.load(save("plain.pt", model_cfg={k: v for k, v in cfg.items() if k != "arena"}))
    broken = {**cfg, "arena": {k: v for k, v in cfg["arena"].items() if k != "points"}}
    with pytest.raises(ValueError, match="the arena definition in .* is not valid"):
        ArenaModel.load(save("broken.pt", model_cfg=broken))
    with pytest.raises(ValueError, match="arena points but 9 network outputs"):
        ArenaModel.load(save("count.pt", model_cfg={**cfg, "num_keypoints": 9}))
    state = dict(ckpt["state_dict"])
    state.pop(next(k for k in state if k.endswith("weight")))
    with pytest.raises(ValueError, match="missing weights"):
        ArenaModel.load(save("weights.pt", state_dict=state))
    net = ArenaModel.load(ARENA_PT)
    with pytest.raises(ValueError, match="the frame is empty"):
        net.locate(np.zeros((1, 5), np.uint8))


def _maze_picture():
    """A plus maze whose arm floors are 20 px wide, the north-south arms walled on both sides."""
    img = np.full((240, 240), 30, np.uint8)
    img[110:130, 20:220] = 150
    img[20:220, 110:130] = 150
    for y0, y1 in ((20, 110), (130, 220)):
        img[y0:y1, 100:110] = 240
        img[y0:y1, 130:140] = 240
    return img


def _arms(north="closed_arm", east="open_arm"):
    """Zones as an arena network draws them: arms from the centre's edge (points 0 and 3) to their end
    (points 1 and 2)."""
    from animalpose.assay.arena import Zone

    return [Zone("center", "center", [[110, 110], [130, 110], [130, 130], [110, 130]]),
            Zone("north", north, [[110, 110], [110, 20], [130, 20], [130, 110]]),
            Zone("east", east, [[130, 110], [220, 110], [220, 130], [130, 130]]),
            Zone("south", north, [[130, 130], [130, 220], [110, 220], [110, 130]]),
            Zone("west", east, [[110, 130], [20, 130], [20, 110], [110, 110]])]


def test_the_walls_confirm_or_swap_the_arms_a_network_found():
    from animalpose.assay.arena_model import confirm_arms

    cfg = defaults("plus_maze").maze
    zones, scores = _arms(), {}
    assert confirm_arms(zones, _maze_picture(), cfg, scores) is None
    assert sorted(scores) == ["east", "north", "south", "west"] and scores["north"] > 1.5 * scores["east"]
    swapped = _arms(north="open_arm", east="closed_arm")
    assert confirm_arms(swapped, _maze_picture(), cfg, {}) is None
    assert [z.kind for z in swapped] == [z.kind for z in _arms()]
    flat = np.full((240, 240), 90, np.uint8)
    assert confirm_arms(_arms(), flat, cfg, {}) == "no wall evidence along the arms; arms as defined"
    walled = _maze_picture()
    for x0, x1 in ((20, 110), (130, 220)):
        walled[100:110, x0:x1] = 240
        walled[130:140, x0:x1] = 240
    assert confirm_arms(_arms(), walled, cfg, {}).startswith("the walls do not tell open from closed arms")
    odd = _arms()
    odd[1].polygon = odd[1].polygon[:3]
    assert confirm_arms(odd, _maze_picture(), cfg, {}) == "arm north is not a quadrilateral; its kind is unchecked"
    assert confirm_arms(_arms()[1:], _maze_picture(), cfg, {}) is None  # no centre: nothing to check against
    assert confirm_arms(_arms()[:1], _maze_picture(), cfg, {}) is None  # no arms


def test_a_network_layout_with_arms_is_checked_against_the_walls():
    from animalpose.assay.arena_model import ArenaModel, Detection

    zones = [{"name": "center", "kind": "center", "polygon": [1, 2, 3, 4]},
             {"name": "arm", "kind": "open_arm", "polygon": [1, 2, 3, 4]}]
    model = ArenaModel(_definition(floor=[], zones=zones), None, 8)
    det = Detection(points=[[10, 10], [60, 10], [60, 60], [10, 60]], conf=[0.9] * 4, spread=[0.0] * 4, frames=2)
    layout = model.layout(det, "maze", np.full((80, 100), 90, np.uint8), defaults("plus_maze").maze)
    assert layout.status == "needs_review" and layout.reason == "no wall evidence along the arms; arms as defined"
    assert set(layout.wall_scores) == {"arm"} and layout.floor == []


def test_a_strip_outside_the_picture_has_no_score():
    from animalpose.assay.arena_model import beside_score

    assert math.isnan(beside_score(np.zeros((30, 30), np.uint8), (5.0, 5.0), (1.0, 0.0), 0.0, 3.0, 40.0))


# MARK: The learned classifier (learned.py)


def test_learned_models_that_cannot_be_used_are_refused(tmp_path):
    with pytest.raises(ValueError, match="reading the learned model"):
        learned.Model.load(tmp_path / "none.json")
    (tmp_path / "bad.json").write_text("{\"features\": []}")
    with pytest.raises(ValueError, match="parsing the learned model"):
        learned.Model.load(tmp_path / "bad.json")
    (tmp_path / "short.json").write_text(json.dumps({"features": [], "classes": ["a", "b"], "window_s": 3,
                                                     "baseline": [0, 0], "trees": [[]]}))
    with pytest.raises(ValueError, match="2 classes but 1 tree sets"):
        learned.Model.load(tmp_path / "short.json")
    assert learned.window_features([np.zeros(0) for _ in learned.SIGNALS], 3)[1].shape == (0, len(
        learned.window_features([np.zeros(1) for _ in learned.SIGNALS], 3)[0]))


def test_the_built_in_model_ships_with_the_package(monkeypatch):
    path = learned.built_in_path()
    monkeypatch.setattr(learned, "repo_root", lambda: None)
    packaged = learned.built_in_path()
    assert packaged.parent == Path(learned.__file__).parent and packaged.read_bytes() == path.read_bytes()


def test_a_learned_model_asking_for_an_unknown_feature_stops_the_run(tmp_path):
    from animalpose.assay.output import Options, run_dir

    model = json.loads(learned.built_in_bytes())
    model["features"][0] = "m_wingspan"
    (tmp_path / "model.json").write_text(json.dumps(model))
    d = tmp_path / "session-analysis"
    d.mkdir()
    sc.three_chamber_top(d)
    sc.manual_layout(tmp_path / "zones", "three_chamber", [[0, 0], [600, 0], [600, 480], [0, 480]])
    cfg = AssayConfig.from_config({"assay": {"experiment": "three_chamber", "arena": {"width": 0.8},
                                             "learned": {"model": str(tmp_path / "model.json")},
                                             "cups": [{"center": [-1 / 3, 0.0]}, {"center": [1 / 3, 0.0]}]}})
    with pytest.raises(ValueError, match='the learned model wants feature "m_wingspan", which is not computed'):
        run_dir(d, cfg, Options(zones_dir=tmp_path / "zones"))


# MARK: Training the learned classifier (train_learned.py)


def test_the_label_table_reads_analysis_folders_and_refuses_unusable_labels(tmp_path):
    from animalpose.assay.train_learned import table

    a = tmp_path / "a" / "assay"
    a.mkdir(parents=True)
    (a / "learned_features.csv").write_text("frame,m_x,t_x,sig_m_x\n0,1,2,3\n1,,4,5\n2,6,7,8\n")
    labels = [{"analysis": "a", "frame": 1, "label": "social"}, {"analysis": "a", "frame": 9, "label": "dancing"},
              {"analysis": "a", "frame": 0, "label": "nothing", "group": "m1"}]
    names, X, y, groups = table(labels, ["nothing", "social"], [-1, 0, 1], tmp_path)
    assert names == ["m_x", "t_x"] and y.tolist() == [1, 1, 1, 0, 0, 0]
    assert np.isnan(X[1, 0]) and X[2].tolist() == [6.0, 7.0] and X[3].tolist() == [1.0, 2.0]
    assert groups[0] == str(a / "learned_features.csv") and groups[3] == "m1"
    with pytest.raises(ValueError, match="no label is one of the classes"):
        table(labels[1:2], ["nothing"], [0], tmp_path)
    with pytest.raises(ValueError, match="a label needs `analysis` or `features` \\(frame 3\\)"):
        table([{"frame": 3, "label": "x"}], ["x"], [0], tmp_path)
    with pytest.raises(FileNotFoundError, match="run the assay with assay.learned.export: true"):
        table([{"features": "none.csv", "frame": 0, "label": "x"}], ["x"], [0], tmp_path)
    (tmp_path / "plain.csv").write_text("frame,sig_m_x\n0,1\n")
    with pytest.raises(ValueError, match="no window features"):
        table([{"features": "plain.csv", "frame": 0, "label": "x"}], ["x"], [0], tmp_path)


def test_cross_validation_skips_a_group_holding_every_label():
    from animalpose.assay.train_learned import cross_validate, report

    X = np.array([[0.0], [1.0]])
    y = np.array([0, 1])
    assert cross_validate(["f"], X, y, np.array(["g", "g"]), ["a", "b"], [0], {}) == []
    assert report([], ["a"]) == ["held-out accuracy 0.0% (0/0)", "  a: precision 0/0, recall 0/0"]


def test_the_cli_trains_a_model(tmp_path, capsys):
    from animalpose.cli import main

    rng = np.random.default_rng(0)
    lines = ["frame,m_gap,m_speed"]
    for t in range(200):
        c = t // 100
        lines.append(f"{t},{[2.0, 0.05][c] + rng.normal(0, 0.05):.4f},{[0.8, 0.2][c] + rng.normal(0, 0.02):.4f}")
    (tmp_path / "f.csv").write_text("\n".join(lines) + "\n")
    labels = [{"features": "f.csv", "frame": t, "label": ["nothing", "social"][t // 100]} for t in range(5, 200, 10)]
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    out = tmp_path / "model.json"
    assert main(["learned", "train", "--labels", str(tmp_path / "labels.json"), "--out", str(out),
                 "--classes", "nothing, social", "--offsets", "0", "--iters", "20", "--lr", "0.3", "--min-leaf", "2",
                 "--balanced"]) == 0
    assert "20 labelled frames (20 rows with offsets), 1 groups, 2 features" in capsys.readouterr().out
    model = learned.Model.load(out)
    assert model.classes == ["nothing", "social"] and model.features == ["m_gap", "m_speed"]


def test_the_cli_prints_its_version(capsys):
    from animalpose import __version__
    from animalpose.cli import main

    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == f"animalpose {__version__}"


# MARK: Rust numeric conventions (_compat.py), temporal.py, features.py, cage.py


def test_rust_rounding_saturation_folds_and_printing():
    assert _compat.rround(2.5) == 3.0 and _compat.rround(-2.5) == -3.0 and math.isnan(_compat.rround(math.nan))
    assert _compat.as_usize(math.inf) == 2**64 - 1 and _compat.as_usize(-3.0) == 0
    assert _compat.fmin_fold([3.0, math.nan, 1.0]) == 1.0 and _compat.fmax_fold([math.nan, 2.0]) == 2.0
    assert _compat.fmin_fold([2.0], math.nan) == 2.0 and math.isnan(_compat.fmin_fold([], math.nan))
    assert _compat.display(math.nan) == "NaN" and _compat.display(-math.inf) == "-inf"
    assert _compat.display(math.inf) == "inf" and _compat.display(1e20) == "100000000000000000000"
    assert _compat.ryu(1.5e-5) == "0.000015" and _compat.ryu(-2e-5) == "-0.00002"
    assert _compat.ryu(1e20) == "1e20" and _compat.ryu(1.5e-7) == "1.5e-7" and _compat.ryu(0.25) == "0.25"
    assert _compat.json_compact({"b": Path("x"), "a": [1e-5, math.nan, True]}) == '{"a":[0.00001,null,true],"b":"x"}'


def test_tri_states_from_values_and_label_dwell_on_unknown_frames():
    assert temporal.state([True, None, 0]).tolist() == [1, temporal.UNKNOWN, 0]
    assert temporal.dwell(np.array([1, -1, 0, 0], np.int8), 2).tolist() == [1, -1, 1, 0]
    assert temporal.dwell_label(["a", None, "b"], 1) == ["a", None, "b"]


def test_a_pose_point_is_returned_only_when_complete():
    xyz = np.array([[[1.0, 2.0, 3.0], [np.nan, 0.0, 0.0]]])
    pose = features.Pose(dims3=True, k=2, xyz=xyz, valid3d=1.0)
    assert pose.at(0, 0).tolist() == [1.0, 2.0, 3.0]
    assert pose.at(0, 1) is None and pose.at(0, None) is None and pose.at(5, 0) is None
    assert np.isnan(pose.track(None)).all() and pose.track(None).shape == (1, 3)
    assert features.derivative(np.zeros((3, 3)), 5, 30.0).shape == (3, 3)
    assert features.window_median(np.zeros(0), 2).shape == (0,)


def test_cups_out_of_view_or_without_frames_have_no_darkness():
    from animalpose.assay.cage import occupancy, pixels

    cam = Camera.look_at((0.0, -2.0, 0.3), (0.0, 0.0, 0.1), focal=600.0, size=(64, 48), name="side")
    cup = Cup("L", (0.0, 0.0), 0.08, 0.2)
    assert pixels([[500.0, 500.0], [600.0, 500.0], [600.0, 600.0]], 64, 48).size == 0
    (none,) = occupancy([], cam, [cup], defaults("three_chamber").cage)
    assert math.isnan(none.dark) and not none.occupied
    far = Cup("far", (50.0, 0.0), 0.08, 0.2)
    (out,) = occupancy([np.zeros((48, 64), np.uint8)], cam, [far], defaults("three_chamber").cage)
    assert math.isnan(out.dark) and not out.occupied


# MARK: Config readers (config.py)


def test_config_values_are_read_with_the_rust_typing(tmp_path):
    tree = {"assay": {"experiment": "open_field", "cups": [{"center": [0.1, 0.2]}, "junk", {"center": [1.0]},
                                                           {"center": [0, 0]}, {"center": [0, 0]}],
                      "maze": {"bg_frames": True, "clahe_tiles": 4.0}, "cage": {"frames": -3},
                      "contact": {"sensitivity_bl": 0.2}, "modules": "grooming",
                      "openfield": {"strict": 1}},
            "list": [{"a": 5}]}
    assert node(tree, "list.0.a") == 5 and node(tree, "list.3.a") is None and node(tree, "list.x") is None
    assert node(tree, "assay.experiment.deeper") is None
    cfg = AssayConfig.from_config(tree)
    assert cfg.modules == ["grooming"] and cfg.openfield.strict is True
    assert cfg.maze.bg_frames == 1 and cfg.maze.clahe_tiles == 4 and cfg.cage.frames == 200
    assert cfg.contact.sensitivity_bl == [0.2]
    assert [c.name for c in cfg.cups] == ["L", "X", "X"]  # named by their place in the list
    assert cfg.with_(experiment="other").experiment == "other" and cfg.experiment == "open_field"
    tree["assay"]["modules"] = 3
    assert AssayConfig.from_config(tree).modules == []


def test_checkpoints_are_found_beside_the_config_or_in_a_release_bundle(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "arena.pt").write_bytes(b"x")
    (tmp_path / "configs" / "local.pt").write_bytes(b"x")
    monkeypatch.chdir(tmp_path / "configs")
    source = tmp_path / "configs" / "assay.yaml"
    assert checkpoint_path(source, "weights/arena.pt") == tmp_path / "weights" / "arena.pt"
    monkeypatch.chdir(tmp_path)
    assert checkpoint_path(source, "local.pt") == tmp_path / "configs" / "local.pt"
    missing = checkpoint_path(None, "nowhere.pt")
    assert missing.name == "nowhere.pt" and not missing.is_file()
    assert repo_path("nowhere.pt") == missing
    import animalpose.assay.config as config_mod

    monkeypatch.setattr(config_mod, "repo_root", lambda: None)
    assert repo_path("nowhere.pt") == Path("nowhere.pt")


# MARK: Module pieces (modules.py) and layouts (output.py)


def test_layouts_provide_what_a_module_needs():
    from animalpose.assay.output import provides

    floor = [[0, 0], [1, 0], [1, 1], [0, 1]]
    maze_zones = [arena.Zone(k, k, []) for k in ("center", "open_arm", "closed_arm")]
    assert provides(arena.Layout(floor=floor), "floor") and not provides(arena.Layout(), "floor")
    assert provides(arena.Layout(zones=maze_zones), "plus_maze")
    assert not provides(arena.Layout(zones=maze_zones[:2], floor=floor), "plus_maze")
    assert provides(arena.Layout(zones=maze_zones[:1]), "zones") and provides(arena.Layout(floor=floor), "zones")
    assert not provides(arena.Layout(), "zones")


def test_a_context_without_a_top_track_and_label_summaries_of_unknown_frames():
    from animalpose.assay.modules import Context, label_summary

    ctx = Context(input=inputs.Input(n_frames=3, names=["nose"]), cfg=defaults("open_field"), pose=None,
                  features=None)
    p, c = ctx.top("nose")
    assert p.shape == (3, 2) and np.isnan(p).all() and np.isnan(c).all()
    assert ctx.top("nose") is ctx.top("nose")
    s = label_summary(["a", None, "a", "b"], 2.0)
    assert s == {"a": [1.0, 2, 0.0], "b": [0.5, 1, 1.5]}


def test_contact_needs_the_head_keypoints():
    from animalpose.assay.modules import Contact, Context

    top, side = sc.rig_cameras()
    inp = inputs.Input(n_frames=2, names=["nose", "spine_mid"], rig=inputs.Rig(top, side))
    pose = features.Pose(dims3=True, k=2, xyz=np.zeros((2, 2, 3)), valid3d=1.0)
    cfg = defaults("three_chamber")
    cfg.cups = [Cup("L", (0.0, 0.0), 0.08, 0.15)]
    with pytest.raises(ValueError, match="contact needs nose, ears and spine_mid keypoints"):
        Contact().run(Context(input=inp, cfg=cfg, pose=pose, features=None))


def test_a_ray_from_inside_a_cup_or_straight_down_its_axis():
    from animalpose.assay.camera import project1
    from animalpose.assay.modules import on_cup

    side = Camera.look_at((0.0, -0.5, 0.3), (0.0, 0.0, 0.1), focal=500.0, size=(640, 480), name="side")
    big = Cup("big", (0.0, 0.0), 1.0, 0.5)  # the camera stands inside it
    p, wire = on_cup(side, project1(side, (0.0, 0.5, 0.1)), big, (0.0, 0.0, 0.0))
    assert wire and abs(math.hypot(p[0], p[1]) - 1.0) < 1e-6 and p[1] > 0
    low = Cup("low", (0.0, 0.0), 0.1, 0.01)  # the ray passes over its rim
    p, wire = on_cup(side, project1(side, (0.0, 0.0, 0.1)), low, (0.0, -1.0, 0.0))
    assert not wire and abs(p[1]) < 1e-9
    top = Camera.look_at((0.0, 0.0, 2.0), (0.0, 0.0, 0.0), focal=500.0, size=(640, 480), name="top")
    assert on_cup(top, (320.0, 240.0), Cup("c", (0.0, 0.0), 0.1, 0.2), (0.0, 0.0, 0.0)) is None


@pytest.mark.skipif(not ARENA_PT.is_file(), reason="no sample arena model")
def test_the_arena_detector_needs_frames_and_a_picture(tmp_path, monkeypatch):
    from animalpose.assay import output
    from animalpose.assay.output import Options, detect_arena, save_layout

    monkeypatch.setattr(output.motion, "sample", lambda video, n: [])
    cfg = defaults("grooming")
    cfg.arena.model = ARENA_PT
    with pytest.raises(ValueError, match="has no frames"):
        detect_arena(ARENA_PT, tmp_path / "clip.mp4", inputs.Input(), cfg, Options(zones_dir=tmp_path), [])
    monkeypatch.setattr(output.cv2, "imencode", lambda ext, img: (False, None))
    with pytest.raises(ValueError, match="cannot draw the zones"):
        save_layout(arena.Layout(), tmp_path / "z.json", np.zeros((4, 4), np.uint8), np.zeros((0, 2)))
