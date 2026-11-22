"""The Python assay port against the Rust engine: both CLIs score the same synthetic analysis folders
and their outputs are compared cell by cell. Skipped when ``rust/target/release/animalpose`` is not
built (``cd rust && cargo build --release``) or ``ffmpeg`` is missing for the video scenarios.

Tolerance: cells equal as text, or as numbers within 1e-6 relative — except that a number printed
with four decimals may differ by one unit in its last place when the arena network's points (torch vs
the Rust tensor code, ~1e-6 px apart) put a value on a rounding tie. Summaries, notes (with the two
folders' paths made equal) and run parameters must match, and so must the run keys' config and
model hashes.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_assay_scenarios as sc  # noqa: E402
from test_assay_compare import compare  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUST = Path(os.environ.get("ANIMALPOSE_RUST_BIN", ROOT / "rust" / "target" / "release" / "animalpose"))

pytestmark = pytest.mark.skipif(not RUST.is_file(), reason="the Rust engine is not built")


def _ffmpeg() -> bool:
    from animalpose.assay.video import ffmpeg, ffprobe

    return ffmpeg() is not None and ffprobe() is not None


needs_ffmpeg = pytest.mark.skipif(not _ffmpeg(), reason="the Rust engine reads videos with ffmpeg")


def _run(cmd: list[str]) -> str:
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


def check(a: Path, b: Path) -> dict:
    r = compare(a, b)
    assert r["header_equal"], (r["header_a"], r["header_b"])
    assert r["rows"][0] == r["rows"][1]
    assert not r["columns"], r["columns"]
    assert r["summary_keys_equal"] and not r["summary"], r["summary"]

    def same_paths(notes):
        return [n.replace("/py/", "/X/").replace("/rs/", "/X/") for n in notes]

    assert same_paths(r["notes"][0]) == same_paths(r["notes"][1])
    assert r["parameters_equal"]
    assert r["key_equal"]["code"] and r["key_equal"]["config_sha256"] and r["key_equal"]["models_sha256"]
    for f in ("learned_features.csv",):
        if (a / f).exists() or (b / f).exists():
            assert (a / f).read_bytes() == (b / f).read_bytes(), f
    return r


@pytest.fixture
def scored(tmp_path):
    """Scores ``<side>/<name>/<sub>`` with both engines (the zones folder beside ``<sub>``)."""

    def go(name, sub, make, config, video=None, sets=()):
        cfg = tmp_path / f"{name}.yaml"
        cfg.write_text(config)
        out = []
        for side, cmd in (("py", [sys.executable, "-m", "animalpose"]), ("rs", [str(RUST)])):
            d = tmp_path / side / name / sub
            if not d.exists():
                d.mkdir(parents=True)
                make(d)
            extra = (["--video", str(video)] if video else []) + [a for s in sets for a in ("--set", s)]
            _run([*cmd, "assay", "--config", str(cfg), "--analysis", str(d), "--force", *extra])
            out.append(d / "assay")
        return check(*out)

    return go


def _manual(rig, floor):
    def make(d):
        sc.manual_layout(d.parent / "zones", rig, floor)

    return make


def test_the_open_field_scenario_matches(scored):
    def make(d):
        sc.open_field(d)
        _manual("open_field", [[0, 0], [400, 0], [400, 400], [0, 400]])(d)

    r = scored("of", "clip-analysis", make, "assay:\n  experiment: open_field\n")
    assert r["key_equal"]["inputs"] is False  # two folders, two paths


def test_the_three_chamber_top_view_matches_with_the_rules_and_the_learned_classifier(scored):
    def make(d):
        sc.three_chamber_top(d)
        _manual("three_chamber", [[0, 0], [600, 0], [600, 480], [0, 480]])(d)

    scored("tc", "session-analysis", make, sc.three_chamber_config(0.8, "  learned: {enabled: false}\n"))
    scored("tc", "session-analysis", make, sc.three_chamber_config(0.8, "  learned: {export: true}\n"),
           sets=["assay.social.occupied=L"])


@needs_ffmpeg
def test_a_multiview_session_matches_in_3d(scored, tmp_path):
    """3D keypoints, a side camera with lens distortion, the cups' occupancy from the side video,
    contact, social (rule and learned with the top view's 2D pose), grooming with motion, rearing."""

    def make(d):
        sc.multiview(d)

    scored("mv", "s1", make, sc.three_chamber_config(0.8, "  learned: {export: true}\n"))
    scored("mv", "s1", make, sc.three_chamber_config(0.8, "  learned: {enabled: false}\n"))


@needs_ffmpeg
def test_a_plus_maze_found_by_classical_vision_matches(scored, tmp_path):
    video = tmp_path / "maze.mp4"
    sc.plus_maze_video(video)
    scored("pm", "maze-analysis", sc.plus_maze_tracks, "assay:\n  experiment: plus_maze\n  arena: {rig: maze}\n",
           video=video)
    py, rs = (json.loads((tmp_path / side / "pm" / "zones" / "maze.json").read_text()) for side in ("py", "rs"))
    assert py == rs


@needs_ffmpeg
def test_an_arena_found_by_classical_vision_and_by_the_arena_network_matches(scored, tmp_path):
    import cv2
    import numpy as np

    video = tmp_path / "clip.mp4"
    img = np.full((480, 640), 40, np.uint8)
    img[:410, :410] = 120
    img[:400, :400] = 225
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for t in range(sc.FRAMES):
        f = img.copy()
        cv2.circle(f, (int(100 + 200 * t / 150), 40) if t < 150 else (200, 200), 11, 30, -1)
        w.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    w.release()
    scored("ar", "clip-analysis", sc.open_field, "assay:\n  experiment: open_field\n  arena: {rig: box}\n",
           video=video)
    py, rs = (json.loads((tmp_path / side / "ar" / "zones" / "box.json").read_text()) for side in ("py", "rs"))
    assert py == rs
    model = ROOT / "samples" / "models" / "arena" / "sample-arena-grooming.pt"
    if not model.is_file():
        pytest.skip("no sample arena model")
    shutil.rmtree(tmp_path / "py" / "ar" / "zones")
    shutil.rmtree(tmp_path / "rs" / "ar" / "zones")
    scored("ar", "clip-analysis", sc.open_field,
           f"checkpoints:\n  arena: {model}\nassay:\n  experiment: grooming\n  arena: {{rig: grooming}}\n",
           video=video)
    py, rs = (json.loads(next((tmp_path / side / "ar" / "zones").glob("grooming.*.json")).read_text())
              for side in ("py", "rs"))
    assert py["status"] == rs["status"] and py["reason"] == rs["reason"]
    assert np.abs(np.array(py["floor"]) - np.array(rs["floor"])).max() < 1e-3
