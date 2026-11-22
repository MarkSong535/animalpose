"""Whole runs of the Python assay on synthetic folders that take the less common paths: slow videos,
strict centre rules, hand-made zones and mazes, cached motion, missing inputs, bad layouts and the
errors a user sees. None needs a video decoder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from animalpose.assay import modules
from animalpose.assay.config import AssayConfig, Cup, defaults
from animalpose.assay.output import Options, _cell, csv_field, key, run_dir, stamp, top_track
from animalpose.cli import main

sys.path.insert(0, str(Path(__file__).parent))
import test_assay_scenarios as sc  # noqa: E402

SQUARE = [[0, 0], [400, 0], [400, 400], [0, 400]]


def _table(path: Path) -> tuple[list[str], list[list[str]]]:
    rows = [line.split(",") for line in path.read_text().splitlines()]
    return rows[0], rows[1:]


def _open_field(tmp: Path, name: str = "clip-analysis", fps: float = sc.FPS, floor=SQUARE, extra=None) -> Path:
    d = tmp / name
    d.mkdir()
    kp = sc.scripted()
    p = kp[:, sc.idx("spine_mid")]
    boxes = np.stack([p[:, 0] - 30, p[:, 1] - 30, p[:, 0] + 30, p[:, 1] + 30], 1)
    sc.write_tracks(d / "tracks.npz", [kp], [boxes], fps=fps)
    if floor is not None:
        sc.manual_layout(tmp / "zones", "open_field", floor, extra)
    return d


def _run(d: Path, cfg: AssayConfig, tree: dict | None = None, **kw):
    opts = Options(zones_dir=d.parent / "zones", config=tree or {"assay": {"experiment": cfg.experiment}}, **kw)
    return run_dir(d, cfg, opts)


def _summary(d: Path) -> dict:
    return json.loads((d / "assay" / "run_manifest.json").read_text())["summary"]


# MARK: Open field and grooming


def test_a_slow_video_is_groomed_by_posture_alone(tmp_path):
    d = _open_field(tmp_path, fps=10.0)
    report = _run(d, defaults("open_field"))
    assert "grooming: 10 fps is too slow for stroke motion; only the posture gates apply" in report.notes
    s = _summary(d)
    assert abs(s["fps"] - 10.0) < 1e-3 and s["grooming_bouts"] == 1
    assert not (d / "assay" / "motion_cache.json").exists()


def test_the_strict_centre_rule_needs_the_head_inside_too(tmp_path):
    d = _open_field(tmp_path)
    cfg = defaults("open_field")
    cfg.openfield.center_frac = 0.02  # 8 px around the middle: the sitting animal's spine, not its head
    _run(d, cfg)
    assert _summary(d)["center_s"] > 4.5
    cfg.openfield.strict = True
    assert _run(d, cfg, force=True).ran
    assert _summary(d)["center_s"] == 0.0
    head, rows = _table(d / "assay" / "behavior_v3.csv")
    assert rows[225][head.index("zone")] == "periphery"


def test_a_cached_motion_feature_is_reused_and_a_short_one_padded(tmp_path):
    """The motion feature of a folder's previous run is read back when its key (video stamp,
    settings, frames) matches; a cache from a shorter video is padded with unknowns."""
    d = _open_field(tmp_path)
    cfg = defaults("open_field")
    video = tmp_path / "gone.mp4"  # never read: the cache answers
    (d / "assay").mkdir()
    k = {"video": stamp(str(video)), "motion": cfg.motion_json(), "frames": sc.FRAMES}
    values = [0.5] * 100
    (d / "assay" / "motion_cache.json").write_text(json.dumps({"key": k, "values": values}))
    report = _run(d, cfg, video=str(video))
    assert not any("no motion inside the outline" in n for n in report.notes)
    cache = json.loads((d / "assay" / "motion_cache.json").read_text())
    assert cache["values"] == values  # carried over unchanged
    # A cache whose values are not numbers is ignored (motion unknown), not trusted.
    (d / "assay" / "motion_cache.json").write_text(json.dumps({"key": k, "values": ["x"] * sc.FRAMES}))
    report = _run(d, cfg, video=str(video), force=True)
    assert "grooming: no motion inside the outline (video not at hand); paw speed only" in report.notes


def test_a_folder_name_with_a_comma_is_quoted_in_the_summary(tmp_path):
    d = _open_field(tmp_path, name="clip,1")
    _run(d, defaults("open_field"))
    lines = (d / "assay" / "behavior_summary_v3.csv").read_text().splitlines()
    assert lines[2].startswith('"clip,1",open_field,300,')
    assert csv_field('say "hi"') == '"say ""hi"""' and csv_field("plain") == "plain"
    assert _cell(True) == "true" and _cell(False) == "false" and _cell(None) == "" and _cell(2.0) == "2"
    assert _cell(0.12345) == "0.1235"


def test_the_run_key_hashes_models_and_marks_missing_ones(tmp_path):
    d = _open_field(tmp_path)
    model = tmp_path / "learned.json"
    model.write_text((Path(modules.__file__).parent / "learned_three_chamber.json").read_text())
    tree = {"assay": {"experiment": "open_field", "learned": {"model": str(model)}}}
    k = key(d, Options(zones_dir=tmp_path, config=tree, models=[("pose", tmp_path / "none.pt")]))
    assert k["models_sha256"]["pose"] is None and len(k["models_sha256"]["learned"]) == 64
    tree["assay"]["learned"]["model"] = str(tmp_path / "gone.json")
    k = key(d, Options(zones_dir=tmp_path, config=tree))
    assert k["models_sha256"]["learned"] is None
    k = key(d, Options(zones_dir=tmp_path, config={"assay": {"learned": {"enabled": False}}}))
    assert "learned" not in k["models_sha256"]
    _run(d, defaults("open_field"), tree, models=[("pose", tmp_path / "none.pt")])
    header = (d / "assay" / "behavior_summary_v3.csv").read_text().splitlines()[0]
    assert "models learned:missing pose:missing" in header


def test_hand_made_zones_name_where_the_animal_is(tmp_path):
    """The ``grooming`` setup scores the named zones of a hand-made layout, and positions on its floor."""
    zones = [{"name": "left", "kind": "chamber", "polygon": [[0, 0], [200, 0], [200, 400], [0, 400]]},
             {"name": "right", "kind": "chamber", "polygon": [[200, 0], [400, 0], [400, 400], [200, 400]]}]
    d = _open_field(tmp_path, floor=None)
    sc.manual_layout(tmp_path / "zones", "grooming", SQUARE, {"zones": zones})
    _run(d, defaults("grooming"))
    head, rows = _table(d / "assay" / "behavior_v3.csv")
    col = head.index
    assert rows[10][col("zone")] == "left" and rows[10][col("location")] == "left"
    assert rows[280][col("zone")] == "right"
    assert abs(float(rows[280][col("floor_u")]) - 0.5) < 1e-6
    s = _summary(d)
    assert s["left_entries"] == 1 and s["right_entries"] == 1 and s["left_latency_s"] == 0.0
    assert abs(s["left_s"] + s["right_s"] - 10.0) < 1e-3
    # A degenerate floor gives zones but no floor positions, and says why.
    sc.manual_layout(tmp_path / "zones", "grooming", [[0, 0]] * 4, {"zones": zones})
    report = _run(d, defaults("grooming"), force=True)
    assert "zones: no floor positions (the floor corners are degenerate)" in report.notes
    assert "floor_u" not in _table(d / "assay" / "behavior_v3.csv")[0]


def test_without_an_arena_the_zones_module_adds_nothing_and_says_so(tmp_path):
    d = _open_field(tmp_path, floor=None)
    report = _run(d, defaults("grooming"))
    assert "zones: no arena for this setup (add an arena detector to the profile, or a zones file)" in report.notes
    assert _table(d / "assay" / "behavior_v3.csv")[0][:5] == ["frame", "time", "scored", "location", "behavior"]


# MARK: Errors


def test_a_floor_needs_a_video_when_no_zones_are_drawn(tmp_path):
    d = _open_field(tmp_path, floor=None)
    with pytest.raises(ValueError, match="finding the arena needs the top view's video"):
        _run(d, defaults("open_field"))
    assert not (d / "assay").exists()


def test_a_layout_without_a_floor_stops_the_open_field_module(tmp_path):
    d = _open_field(tmp_path, floor=[], extra={"zones": [{"name": "a", "kind": "chamber",
                                                          "polygon": [[0, 0], [9, 0], [0, 9]]}]})
    with pytest.raises(ValueError, match="assay module open_field: the open field needs a camera model or a floor"):
        _run(d, defaults("open_field"))


def test_an_unknown_module_is_refused(tmp_path, capsys):
    d = _open_field(tmp_path)
    cfg = tmp_path / "x.yaml"
    cfg.write_text("assay:\n  experiment: open_field\n  modules: [open_field, dancing]\n")
    assert main(["assay", "--config", str(cfg), "--analysis", str(d)]) == 1
    assert 'unknown assay module "dancing"' in capsys.readouterr().err


def test_the_test_animal_needs_a_track_and_a_body_length(tmp_path):
    d = _open_field(tmp_path)
    sc.write_tracks(d / "tracks.npz", [])
    with pytest.raises(ValueError, match="no track of the test animal"):
        _run(d, defaults("open_field"))
    kp = sc.scripted()
    kp[:, sc.idx("tail_base")] = np.nan
    sc.write_tracks(d / "tracks.npz", [kp])
    with pytest.raises(ValueError, match="the body length is unknown"):
        _run(d, defaults("open_field"))


def test_the_top_track_of_a_folder_without_one_is_empty():
    from animalpose.assay.input import Input

    assert top_track(Input(names=sc.NAMES)).shape == (0, 2)


# MARK: Plus maze from a hand-made layout


def _maze_zones(status: str = "ok") -> dict:
    """The zones of :func:`test_assay_scenarios.plus_maze_video`'s maze, drawn by hand."""
    def box(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    return {"status": status, "reason": "" if status == "ok" else "walls unclear", "zones": [
        {"name": "center", "kind": "center", "polygon": box(198, 180, 242, 224)},
        {"name": "west", "kind": "open_arm", "polygon": box(40, 180, 198, 224)},
        {"name": "east", "kind": "open_arm", "polygon": box(242, 180, 400, 224)},
        {"name": "north", "kind": "closed_arm", "polygon": box(198, 20, 242, 180)},
        {"name": "south", "kind": "closed_arm", "polygon": box(198, 224, 242, 380)},
    ]}


def test_a_plus_maze_from_hand_made_zones_scores_arms_entries_and_head_dips(tmp_path):
    d = tmp_path / "maze-analysis"
    d.mkdir()
    sc.plus_maze_tracks(d)
    kp = np.load(d / "tracks.npz")["track1_keypoints"].astype(np.float64)
    kp[150:153, sc.idx("nose")] = np.nan  # on the east arm, nose lost: head dip unknown
    kp[140:146, sc.idx("nose"), 1] -= 40.0  # nose over the edge of the east arm: a head dip
    sc.write_tracks(d / "tracks.npz", [kp])
    sc.manual_layout(tmp_path / "zones", "plus_maze", [], _maze_zones())
    _run(d, defaults("plus_maze"))
    head, rows = _table(d / "assay" / "behavior_v3.csv")
    col = head.index
    assert rows[25][col("zone")] == "closed_arm" and rows[25][col("zone_raw")] == "north"
    assert rows[150][col("zone")] == "open_arm" and rows[150][col("zone_raw")] == "east"
    assert rows[151][col("head_dip")] == "" and rows[142][col("head_dip")] == "1"
    assert rows[120][col("head_dip")] == "0"
    s = _summary(d)
    assert s["open_arm_entries"] == 1 and s["closed_arm_entries"] == 2 and s["head_dips"] == 1
    assert abs(s["open_time_pct"] - 100.0 * s["open_arm_s"] / (s["open_arm_s"] + s["closed_arm_s"])) < 1e-9
    assert s["open_arm_latency_s"] > 3.0 and s["distance_BL"] > 10.0


def test_plus_maze_zones_that_need_a_review_stop_the_run(tmp_path, capsys):
    d = tmp_path / "maze-analysis"
    d.mkdir()
    sc.plus_maze_tracks(d)
    sc.manual_layout(tmp_path / "zones", "plus_maze", [], _maze_zones("needs_review"))
    cfg = tmp_path / "pm.yaml"
    cfg.write_text("assay:\n  experiment: plus_maze\n")
    assert main(["assay", "--config", str(cfg), "--analysis", str(d)]) == 1
    err = capsys.readouterr().err
    assert "the plus maze zones need a review (walls unclear); edit zones/plus_maze.json" in err


def test_the_plus_maze_module_needs_zones():
    ctx = modules.Context(input=None, cfg=defaults("plus_maze"), pose=None, features=None, layout=None)
    with pytest.raises(ValueError, match="the plus maze has no zones"):
        modules.PlusMaze().run(ctx)


# MARK: Three chamber, top view


def _three_chamber(tmp: Path, floor=([0, 0], [600, 0], [600, 480], [0, 480])) -> tuple[Path, AssayConfig]:
    d = tmp / "session-analysis"
    d.mkdir()
    sc.three_chamber_top(d)
    sc.manual_layout(tmp / "zones", "three_chamber", list(floor))
    cfg = defaults("three_chamber")
    cfg.arena.width = 0.8
    cfg.cups = [Cup("L", (-1 / 3, 0.0), 0.08, 0.15), Cup("R", (1 / 3, 0.0), 0.08, 0.15)]
    return d, cfg


def test_naming_no_cup_occupied_scores_no_investigation_and_flags_unknown_names(tmp_path):
    d, cfg = _three_chamber(tmp_path)
    cfg.social.occupied = "none, X"
    report = _run(d, cfg)
    assert "social: assay.social.occupied names X, which is not a cup" in report.notes
    s = _summary(d)
    assert s["social_cup_L"] == s["social_cup_R"] == "empty"
    assert s["social_s"] == 0.0 and s["sociability_index"] is None
    # The learned classifier still runs, with every cup empty.
    assert any(n.startswith("learned: ") for n in report.notes)


def test_a_top_view_session_with_a_degenerate_floor_cannot_place_the_cups(tmp_path):
    d, cfg = _three_chamber(tmp_path, floor=([5, 5],) * 4)
    cfg.learned.enabled = False
    with pytest.raises(ValueError, match="assay module social: the floor corners are degenerate"):
        _run(d, cfg)


def test_social_needs_cups():
    ctx = modules.Context(input=None, cfg=defaults("three_chamber"), pose=None, features=None)
    out = modules.Social().run(ctx)
    assert out.notes == ["social: needs the cups (assay.cups); not scored"] and not out.columns


def test_cups_seen_by_every_track_are_all_occupied_and_the_reader_is_warned(tmp_path):
    d, cfg = _three_chamber(tmp_path)
    cfg.learned.enabled = False
    report = _run(d, cfg)
    assert any(n.startswith("social: every cup shows an animal") for n in report.notes)


# MARK: Multiview folders without 3D for the test animal


def test_a_multiview_folder_without_3d_finds_the_test_animal_from_above(tmp_path):
    d = tmp_path / "s1"
    d.mkdir()
    sc.multiview(d, side_video=False)
    world = np.load(d / "animals3d.npz")["animal0_keypoints3d"]
    np.savez_compressed(d / "animals3d.npz", animal7_keypoints3d=world)  # no identity points at it
    cfg = AssayConfig.from_config({"assay": {"experiment": "three_chamber", "arena": {"width": 0.8},
                                             "learned": {"enabled": False},
                                             "cups": [{"name": "L", "center": [-1 / 3, 0.0]},
                                                      {"name": "R", "center": [1 / 3, 0.0]}]}})
    report = _run(d, cfg)
    assert any(n.startswith("test animal: the animal outside the cups") for n in report.notes)
    s = _summary(d)
    assert s["dims"] == "2d" and s["valid3d"] == 0.0
    assert s["social_L_s"] > 1.0


def test_a_multiview_folder_with_one_animal_cannot_tell_the_cups(tmp_path):
    d = tmp_path / "s1"
    d.mkdir()
    sc.multiview(d, side_video=False)
    for view in (0, 1):
        z = dict(np.load(d / f"view{view}_tracks.npz"))
        np.savez_compressed(d / f"view{view}_tracks.npz", **{k: v for k, v in z.items() if not k.startswith("track2")})
    cfg = AssayConfig.from_config({"assay": {"experiment": "three_chamber", "arena": {"width": 0.8},
                                             "learned": {"enabled": False},
                                             "cups": [{"center": [-1 / 3, 0.0]}, {"center": [1 / 3, 0.0]}]}})
    report = _run(d, cfg)
    assert ("social: no animal tracked under the cups (set assay.social.occupied); sociability index not computed"
            in report.notes)
    s = _summary(d)
    assert s["social_cup_L"] == "unknown" and s["cup_L"] == "empty"



def _multiview_cfg(**assay) -> AssayConfig:
    tree = {"experiment": "three_chamber", "arena": {"width": 0.8},
            "cups": [{"name": "L", "center": [-1 / 3, 0.0]}, {"name": "R", "center": [1 / 3, 0.0]}]}
    tree.update(assay)
    return AssayConfig.from_config({"assay": tree})


def test_contact_is_unknown_while_the_test_animals_head_or_the_caged_animals_ears_are_lost(tmp_path):
    """Without its ears the test mouse's head direction is unknown, so whether the two face each other
    is unknown too; a caged mouse whose ears are lost is not used in that frame."""
    d = tmp_path / "s1"
    d.mkdir()
    sc.multiview(d, side_video=False)
    world = np.load(d / "animals3d.npz")["animal0_keypoints3d"].copy()
    for name in ("left_ear", "right_ear"):
        world[20:60, sc.idx(name)] = np.nan
    np.savez_compressed(d / "animals3d.npz", animal0_keypoints3d=world)
    side = dict(np.load(d / "view1_tracks.npz"))
    side["track2_keypoints"][61:79, sc.idx("left_ear")] = np.nan
    np.savez_compressed(d / "view1_tracks.npz", **side)
    _run(d, _multiview_cfg(learned={"enabled": False}))
    head, rows = _table(d / "assay" / "behavior_v3.csv")
    col = head.index
    assert rows[10][col("test_faces_L")] == "1" and rows[10][col("caged_faces_L")] == "1"
    assert rows[40][col("test_faces_L")] == "" and rows[40][col("nose_nose_L_BL")] != ""
    assert rows[70][col("nose_nose_L_BL")] == "" and rows[70][col("caged_L_x")] == ""
    assert rows[40][col("mutual_contact_L")] == "" and rows[10][col("mutual_contact_L")] == "0"


def test_the_learned_classifier_runs_in_3d_with_every_cup_named_empty(tmp_path):
    d = tmp_path / "s1"
    d.mkdir()
    sc.multiview(d, side_video=False)
    report = _run(d, _multiview_cfg(social={"occupied": "none"}))
    assert any(n.startswith("learned: ") for n in report.notes)
    s = _summary(d)
    assert s["dims"] == "3d" and s["social_cup_L"] == "empty" and s["social_s"] == 0.0
    head, rows = _table(d / "assay" / "behavior_v3.csv")
    assert all(r[head.index("social_L")] == "0" for r in rows)
