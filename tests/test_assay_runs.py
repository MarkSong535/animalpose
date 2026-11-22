"""The synthetic scenarios of ``test_assay_parity.py`` scored in-process by the Python assay alone (no
Rust engine): a 3D multiview three-chamber session with a side video, a plus maze and an open-field
box found by classical vision, and an arena found by the sample arena network. The video scenarios
need ``ffmpeg`` and ``ffprobe`` (the assay reads videos with them) and skip without."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from animalpose.cli import main

sys.path.insert(0, str(Path(__file__).parent))
import test_assay_scenarios as sc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARENA_MODELS = ROOT / "samples" / "models" / "arena"


def _ffmpeg() -> bool:
    from animalpose.assay.video import ffmpeg, ffprobe

    return ffmpeg() is not None and ffprobe() is not None


needs_ffmpeg = pytest.mark.skipif(not _ffmpeg(), reason="the assay reads videos with ffmpeg")


def _table(path: Path) -> tuple[list[str], list[list[str]]]:
    rows = [line.split(",") for line in path.read_text().splitlines()]
    return rows[0], rows[1:]


def _manifest(d: Path) -> dict:
    return json.loads((d / "assay" / "run_manifest.json").read_text())


def _score(d: Path, config: str, *extra: str) -> dict:
    cfg = d.parent / f"{d.name}.yaml"
    cfg.write_text(config)
    assert main(["assay", "--config", str(cfg), "--analysis", str(d), "--force", *extra]) == 0
    return _manifest(d)


@pytest.fixture(scope="module")
def multiview(tmp_path_factory):
    d = tmp_path_factory.mktemp("mv") / "s1"
    d.mkdir()
    sc.multiview(d)
    return d


@needs_ffmpeg
def test_a_multiview_session_is_scored_in_3d_with_the_cups_seen_from_the_side(multiview):
    m = _score(multiview, sc.three_chamber_config(0.8, "  learned: {export: true}\n"))
    s = m["summary"]
    assert s["dims"] == "3d" and s["valid3d"] > 0.9 and abs(s["body_length"] - 0.12) < 0.005
    assert m["notes"][0].startswith("cups (side view): L occupied") and "R empty" in m["notes"][0]
    assert s["cup_L"] == s["social_cup_L"] == "occupied" and s["cup_R"] == "empty"
    # The test mouse sniffs cup L first, grooms, rears, then sits at the empty cup R.
    assert s["social_L_bouts"] == 1 and s["social_L_latency_s"] == 0.0 and s["social_R_s"] == 0.0
    assert s["sociability_index"] == 1.0
    assert s["rearing_bouts"] == 1 and 6.0 < s["rearing_latency_s"] < 7.0
    assert s["grooming_bouts"] == 1 and 3.5 < s["grooming_latency_s"] < 4.5
    assert s["contact_L_at_0.30BL_s"] > 0.5 and s["contact_R_at_0.30BL_s"] == 0.0
    head, rows = _table(multiview / "assay" / "behavior_v3.csv")
    col = head.index
    assert rows[200][col("rearing")] == "1" and rows[200][col("behavior")] == "rearing"
    assert rows[40][col("social_L")] == "1" and rows[40][col("cup_L_occupied")] == "1"
    assert rows[40][col("cup_R_occupied")] == "0"
    assert rows[150][col("groom_type")] != ""
    feats = (multiview / "assay" / "learned_features.csv").read_text().splitlines()
    assert "t_med_speed" in feats[0].split(",") and len(feats) == sc.FRAMES + 1
    # A cached motion feature is reused on the next run.
    assert (multiview / "assay" / "motion_cache.json").is_file()


@needs_ffmpeg
def test_the_rules_alone_score_a_multiview_session_and_a_bad_side_video_falls_back_to_the_tracks(multiview,
                                                                                                    tmp_path):
    m = _score(multiview, sc.three_chamber_config(0.8, "  learned: {enabled: false}\n"))
    s = m["summary"]
    assert not any(n.startswith("learned") for n in m["notes"])
    assert s["social_L_s"] > 1.0 and s["rearing_bouts"] == 1
    head, _ = _table(multiview / "assay" / "behavior_v3.csv")
    assert "learned" not in head and "p_social" not in head and "social_rule_L" in head
    assert "grooming: no trained classifier; grooming = grooming_rule" in m["notes"]
    d = tmp_path / "s2"
    d.mkdir()
    sc.multiview(d, side_video=False)
    m = _score(d, sc.three_chamber_config(0.8, "  learned: {enabled: false}\n"))
    assert m["notes"][0].startswith("cups: cannot read the side video") and "occupancy from the tracks" in m["notes"][0]
    assert m["summary"]["cup_L"] == "occupied"


def test_a_multiview_folder_without_enough_3d_is_scored_in_2d(tmp_path):
    d = tmp_path / "s1"
    d.mkdir()
    sc.multiview(d, side_video=False)
    views = json.loads((d / "views.json").read_text())
    for v in views:
        v.pop("video")
    (d / "views.json").write_text(json.dumps(views))
    m = _score(d, sc.three_chamber_config(0.8, "  learned: {enabled: false}\n  qa: {min_valid3d: 0.99}\n"))
    assert m["summary"]["dims"] == "2d"
    assert any(n.startswith("only 94% of frames have 3D (needs 99%)") for n in m["notes"])
    assert any("contact: needs 3D" in n for n in m["notes"])


def test_a_multiview_folder_needs_its_cameras(tmp_path, capsys):
    d = tmp_path / "s1"
    d.mkdir()
    sc.multiview(d, side_video=False)
    (d / "cameras.json").unlink()
    cfg = tmp_path / "tc.yaml"
    cfg.write_text(sc.three_chamber_config())
    assert main(["assay", "--config", str(cfg), "--analysis", str(d)]) == 1
    assert "has no cameras.json; analyze it again" in capsys.readouterr().err


@needs_ffmpeg
def test_a_plus_maze_is_found_by_classical_vision_and_its_arms_scored(tmp_path):
    video = tmp_path / "maze.mp4"
    sc.plus_maze_video(video)
    d = tmp_path / "maze-analysis"
    d.mkdir()
    sc.plus_maze_tracks(d)
    m = _score(d, "assay:\n  experiment: plus_maze\n  arena: {rig: maze}\n", "--video", str(video))
    zones = json.loads((tmp_path / "zones" / "maze.json").read_text())
    assert zones["status"] == "ok" and zones["source"] == "auto"
    assert sorted(z["kind"] for z in zones["zones"]).count("closed_arm") == 2
    assert (tmp_path / "zones" / "maze.png").is_file()
    assert any(n.startswith("zones found automatically; check") for n in m["notes"])
    s = m["summary"]
    assert s["open_arm_entries"] >= 1 and s["closed_arm_entries"] >= 1
    assert s["open_arm_s"] > 0 and s["closed_arm_s"] > 0
    head, rows = _table(d / "assay" / "behavior_v3.csv")
    col = head.index
    locs = {r[col("location")] for r in rows}
    assert {"open_arm", "closed_arm", "center"} <= locs
    # The cached layout is reused on the next run.
    m = _score(d, "assay:\n  experiment: plus_maze\n  arena: {rig: maze}\n", "--video", str(video))
    assert not any(n.startswith("zones found automatically") for n in m["notes"])


def _box_video(path: Path) -> None:
    """The open-field box of the parity test: a light floor in a darker frame, a dark animal walking
    along its top edge, then sitting in the middle."""
    img = np.full((480, 640), 40, np.uint8)
    img[:410, :410] = 120
    img[:400, :400] = 225
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for t in range(sc.FRAMES):
        f = img.copy()
        cv2.circle(f, (int(100 + 200 * t / 150), 40) if t < 150 else (200, 200), 11, 30, -1)
        w.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    w.release()


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    root = tmp_path_factory.mktemp("box")
    video = root / "clip.mp4"
    _box_video(video)
    return root, video


@needs_ffmpeg
def test_an_open_field_box_is_found_by_classical_vision_with_motion_for_grooming(box, tmp_path):
    _, video = box
    d = tmp_path / "clip-analysis"
    d.mkdir()
    sc.open_field(d)
    m = _score(d, "assay:\n  experiment: open_field\n  arena: {rig: box}\n", "--video", str(video))
    floor = json.loads((tmp_path / "zones" / "box.json").read_text())
    assert floor["source"] == "auto" and len(floor["floor"]) == 4
    xs = [p[0] for p in floor["floor"]]
    assert abs(min(xs)) < 15 and abs(max(xs) - 400) < 15
    s = m["summary"]
    assert abs(s["center_s"] - 5.0) < 0.6 and s["grooming_bouts"] == 1
    cache = json.loads((d / "assay" / "motion_cache.json").read_text())
    assert len(cache["values"]) == sc.FRAMES and cache["key"]["frames"] == sc.FRAMES
    assert any(v is not None and v > 0 for v in cache["values"])
    # Scored again: the motion cache is carried over and reused.
    m2 = _score(d, "assay:\n  experiment: open_field\n  arena: {rig: box}\n", "--video", str(video))
    assert m2["summary"]["grooming_s"] == s["grooming_s"]


def _arena_model(name: str) -> Path:
    path = ARENA_MODELS / f"sample-arena-{name}.pt"
    if not path.is_file():
        pytest.skip("no sample arena model")
    return path


@needs_ffmpeg
def test_an_arena_network_finds_the_floor_and_a_wrong_checksum_is_refused(box, tmp_path, capsys):
    model = _arena_model("open-field")
    _, video = box
    d = tmp_path / "clip-analysis"
    d.mkdir()
    sc.open_field(d)
    config = f"checkpoints:\n  arena: {model}\nassay:\n  experiment: open_field\n  arena: {{rig: box}}\n"
    m = _score(d, config, "--video", str(video))
    found = list((tmp_path / "zones").glob("box.*.json"))
    assert len(found) == 1 and found[0].with_suffix(".png").is_file()
    layout = json.loads(found[0].read_text())
    assert layout["source"] == "model" and layout["status"] == "ok"
    xs = [p[0] for p in layout["floor"]]
    assert 0 <= min(xs) < 100 and 300 < max(xs) <= 420  # the sample network is rough, not wrong
    assert f"arena: {layout['finder']}; picture {found[0].with_suffix('.png')}" in m["notes"]
    assert abs(m["summary"]["center_s"] - 5.0) < 0.6
    assert "arena" in m["key"]["models_sha256"]
    shutil.rmtree(d / "assay")
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(config + "checksums:\n  arena: '" + "ab" * 32 + "'\n")
    assert main(["assay", "--config", str(cfg), "--analysis", str(d), "--video", str(video)]) == 1
    assert "the config expects " + "ab" * 32 in capsys.readouterr().err


@needs_ffmpeg
def test_an_arena_network_that_misses_the_maze_hands_over_to_classical_vision(tmp_path):
    model = _arena_model("open-field")
    video = tmp_path / "maze.mp4"
    sc.plus_maze_video(video)
    d = tmp_path / "maze-analysis"
    d.mkdir()
    sc.plus_maze_tracks(d)
    m = _score(d, f"checkpoints:\n  arena: {model}\nassay:\n  experiment: plus_maze\n  arena: {{rig: maze}}\n",
               "--video", str(video))
    notes = m["notes"]
    assert any(n.startswith("arena: arena model") and "needs a review" in n for n in notes)
    assert "arena: the detector's layout has no plus_maze; finding it another way" in notes
    assert json.loads((tmp_path / "zones" / "maze.json").read_text())["status"] == "ok"
    assert m["summary"]["open_arm_entries"] >= 1


@needs_ffmpeg
def test_an_old_automatic_layout_is_found_again_and_an_unwalked_arena_is_doubted(box, tmp_path):
    """A layout found by an older method is replaced; a track that no region holds leaves the
    largest region as the arena, marked for a review."""
    _, video = box
    d = tmp_path / "clip-analysis"
    d.mkdir()
    sc.open_field(d)
    sc.manual_layout(tmp_path / "zones", "box", [[0, 0], [9, 0], [9, 9], [0, 9]], {"source": "auto", "method": 0})
    config = "assay:\n  experiment: open_field\n  arena: {rig: box}\n  modules: [open_field]\n"
    m = _score(d, config, "--video", str(video))
    assert "zones of box found again with the current method" in m["notes"]
    assert json.loads((tmp_path / "zones" / "box.json").read_text())["method"] > 0
    kp = np.load(d / "tracks.npz")["track1_keypoints"].astype(np.float64) + 2000.0
    sc.write_tracks(d / "tracks.npz", [kp])
    (tmp_path / "zones" / "box.json").unlink()
    m = _score(d, config, "--video", str(video))
    assert "arena: no region encloses the track; the largest region was used" in m["notes"]
    layout = json.loads((tmp_path / "zones" / "box.json").read_text())
    assert layout["status"] == "needs_review" and layout["finder"] == "largest"
    assert m["summary"]["center_s"] == 0.0
