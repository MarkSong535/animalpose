"""The Python assay port (``animalpose.assay``) on its own: the unit tests of ``rust/src/assay/*.rs``
and the end-to-end checks of ``rust/src/assay/tests.rs``, run without the Rust engine."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from animalpose.assay import temporal
from animalpose.assay.arena import Floor, Layout, contains, edge_distance, find_arena, floor_from_mask, median_u8
from animalpose.assay.cage import cylinder, occupancy, pixels
from animalpose.assay.config import AssayConfig, Cup, defaults
from animalpose.assay.features import angle1, derivative, fill_gaps, percentile
from animalpose.assay.learned import SIGNALS, Model, displacement, impute, path, window_features
from animalpose.assay.modules import cup_outline, on_cup
from animalpose.assay.output import Options, recording_safe, run_dir
from animalpose.config import load_config
from animalpose.multiview.camera import Camera

sys.path.insert(0, str(Path(__file__).parent))
import test_assay_scenarios as sc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def tri(s: str) -> np.ndarray:
    return np.array([1 if c == "1" else 0 if c == "0" else -1 for c in s], np.int8)


# MARK: temporal.rs


def test_hysteresis_enters_and_leaves_at_different_distances():
    d = np.array([0.2, 0.05, 0.06, 0.07, 0.08, 0.04])
    assert (temporal.hysteresis(d, 0.05, 0.075) == tri("011101")).all()
    assert (temporal.hysteresis(np.array([np.nan, 0.0]), 0.05, 0.075) == tri("?1")).all()


def test_dwell_needs_the_new_state_to_hold():
    assert (temporal.dwell(tri("0001000110000"), 2) == tri("0000000011000")).all()
    assert temporal.dwell_label(["a", "b", "a", "b", "b", "b"], 2) == ["a", "a", "a", "a", "b", "b"]


def test_gaps_merge_and_short_bouts_drop():
    s = tri("1100110000011")
    temporal.merge_gaps(s, 2)
    assert (s == tri("1111110000011")).all()
    temporal.drop_short(s, 3)
    assert (s == tri("1111110000000")).all()
    u = tri("11??11")
    temporal.merge_gaps(u, 2)
    assert (u == tri("111111")).all()


def test_priority_and_totals():
    out = temporal.resolve([("mutual_contact", tri("1000?")), ("grooming", tri("01100"))], 5)
    assert out == ["mutual_contact", "grooming", "grooming", "other", "unknown"]
    t = temporal.totals(tri("0011011"), 10.0)
    assert t.bouts == 2 and abs(t.seconds - 0.4) < 1e-12 and t.latency == 0.2


# MARK: features.rs, config.rs


def test_gaps_fill_up_to_the_limit_and_derivatives_are_exact_on_lines():
    nan = [np.nan] * 3
    xyz = np.array([[0, 0, 0], nan, nan, [3, 0, 0], nan, nan, nan, [7, 0, 0]], float)[:, None]
    fill_gaps(xyz, 2)
    assert xyz[1, 0].tolist() == [1, 0, 0] and xyz[2, 0].tolist() == [2, 0, 0]
    assert np.isnan(xyz[5, 0, 0])
    line = np.stack([2.0 * np.arange(9), np.zeros(9), np.zeros(9)], 1)
    d = derivative(line, 5, 10.0)
    assert np.isnan(d[0]).all() and abs(d[4, 0] - 20.0) < 1e-9
    assert percentile([1.0, 2.0, 3.0, 4.0], 50.0) == 2.5
    assert round(angle1((1, 0, 0), (0, 1, 0))) == 90


def test_presets_and_overrides():
    a = AssayConfig.from_config({"assay": {"experiment": "open_field", "groom": {"min_bout_s": 2.0},
                                           "cups": [{"center": [-0.3, 0.0]},
                                                    {"name": "Right", "center": [0.3, 0.0], "radius": 0.1}]}})
    assert a.modules == ["open_field", "grooming", "rearing"]
    assert a.groom.min_bout_s == 2.0 and a.contact.dist_bl == 0.05
    assert a.cups[0].name == "L" and a.cups[1].name == "Right" and a.cups[1].radius == 0.1
    assert AssayConfig.from_config({}) is None
    custom = AssayConfig.from_config({"assay": {"experiment": "home_cage", "modules": ["grooming"]}})
    assert custom.modules == ["grooming"]


def test_the_example_config_spells_out_the_defaults():
    cfg = AssayConfig.from_config(load_config(ROOT / "configs" / "assay_example.yaml"))
    assert len(cfg.cups) == 2
    cfg.cups = []
    assert cfg == defaults("open_field")


# MARK: learned.rs


def _stump_model(tmp: Path) -> Model:
    raw = {"features": ["m_med_speed"], "classes": ["nothing", "social", "grooming"], "window_s": 3.0,
           "baseline": [0.0, -1.0, 0.0],
           "trees": [[{"nodes": [{"feature": 0, "threshold": 0.5, "left": 1, "right": 2}, {"value": 2.0},
                                 {"value": -2.0}]}],
                     [{"nodes": [{"feature": 0, "threshold": 0.5, "left": 1, "right": 2, "missing_left": True},
                                 {"value": -2.0}, {"value": 3.0}]}],
                     [{"nodes": [{"value": 0.5}]}]]}
    (tmp / "model.json").write_text(json.dumps(raw))
    return Model.load(tmp / "model.json")


def test_trees_split_on_thresholds_send_missing_values_their_way_and_softmax_the_sums(tmp_path):
    m = _stump_model(tmp_path)
    p = m.predict(np.array([[0.2], [0.9], [np.nan]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert [m.classes[int(np.argmax(r))] for r in p] == ["nothing", "social", "grooming"]
    e = np.exp([2.0, -3.0, 0.5])
    assert abs(p[0, 0] - e[0] / e.sum()) < 1e-12


def test_the_built_in_model_loads_and_reads_only_computed_features():
    m = Model.load(None)
    assert len(m.classes) == 3
    names, rows = window_features([np.zeros(20) for _ in SIGNALS], 7)
    assert rows.shape[0] == 20
    for f in m.features:
        assert f.removeprefix("m_").removeprefix("t_") in names, f


def test_the_packaged_model_is_the_rust_engines():
    rust = ROOT / "rust" / "src" / "assay" / "learned_three_chamber.json"
    if not rust.is_file():
        pytest.skip("no Rust sources")
    ours = ROOT / "src" / "animalpose" / "assay" / "learned_three_chamber.json"
    assert ours.read_bytes() == rust.read_bytes(), "copy the retrained model into src/animalpose/assay/"


def test_gaps_are_filled_linearly_inside_and_with_the_nearest_value_at_the_ends():
    nan = np.nan
    v = np.array([nan, 1.0, nan, nan, 4.0, nan, nan, nan, nan, 9.0, nan])
    impute(v, 3)
    assert v[:5].tolist() == [1.0, 1.0, 2.0, 3.0, 4.0]
    assert np.isnan(v[5:9]).all() and v[10] == 9.0
    p = np.stack([np.arange(6.0), np.zeros(6)], 1)
    assert abs(path(p, 2, 5.0)[3] - 5.0) < 1e-12
    assert abs(displacement(p, 5, 5.0)[5] - 5.0) < 1e-12
    assert np.isnan(path(p, 2, 5.0)[1])


def test_window_statistics_need_half_the_window_known():
    n = 15
    sig = [np.full(n, np.nan) for _ in SIGNALS]
    gap, seen = SIGNALS.index("gap_occ"), SIGNALS.index("nose_seen")
    sig[gap][:10] = np.arange(10) / 10.0
    sig[seen][:10] = 1.0
    names, rows = window_features(sig, 3)

    def at(t, name):
        return rows[t, names.index(name)]

    assert abs(at(3, "med_gap_occ") - 0.3) < 1e-12
    assert abs(at(3, "p10_gap_occ") - 0.06) < 1e-12
    assert abs(at(3, "near_occ") - 4.0 / 7.0) < 1e-12
    assert abs(at(3, "known") - 1.0) < 1e-12
    assert np.isnan(at(13, "med_gap_occ")) and at(13, "known") == 0.0
    assert np.isnan(at(3, "med_speed"))


# MARK: arena.rs, maze.rs, arena_model.rs


def test_polygons_and_homographies():
    sq = [[0, 0], [2, 0], [2, 2], [0, 2]]
    assert contains(sq, np.array([1.0, 1.0])) and not contains(sq, np.array([3.0, 1.0]))
    assert abs(edge_distance(sq, (3.0, 1.0)) - 1.0) < 1e-12
    quad = [[10, 20], [110, 30], [100, 120], [5, 100]]
    floor = Floor.from_corners(quad)
    for corner, uv in zip(quad, [[0, 0], [1, 0], [1, 1], [0, 1]]):
        assert np.abs(floor.uv(np.array(corner, float)) - uv).max() < 1e-9


def test_the_arena_is_the_region_that_holds_the_track_not_the_desk():
    img = np.full((160, 200), 20, np.uint8)
    img[10:150, 10:190] = 200  # the desk
    img[50:100, 70:140] = 90  # the box's walls...
    img[54:96, 74:136] = 180  # ...and its floor
    a = np.arange(200) * 0.37
    track = np.stack([105 + 28 * np.cos(a), 75 + 18 * np.sin(a)], 1)
    found = find_arena(img, track, "any")
    xs = [c[0] for c in floor_from_mask(found.mask)]
    assert abs(min(xs) - 74) < 4 and abs(max(xs) - 136) < 4
    assert find_arena(img, np.zeros((0, 2)), "any") is None
    frames = [img, img, np.zeros_like(img)]
    assert (median_u8(frames) == img).all()


def test_arms_centre_and_closed_arms_are_found():
    from animalpose.assay.maze import detect

    img = np.full((200, 220), 30, np.uint8)
    img[90:112, 20:200] = 150
    img[10:190, 99:121] = 150
    for y0, y1 in ((10, 90), (112, 190)):
        img[y0:y1, 99:103] = 240
        img[y0:y1, 117:121] = 240
    cfg = defaults("plus_maze").maze
    layout = detect(img, cfg, "maze", np.zeros((0, 2)))
    assert layout.status == "ok", layout.reason

    def kind(p):
        z = layout.zone(p)
        return "" if z is None else z.kind

    assert kind((110, 101)) == "center"
    assert kind((110, 40)) == kind((110, 170)) == "closed_arm"
    assert kind((40, 101)) == kind((185, 101)) == "open_arm"
    assert kind((40, 40)) == ""
    flat = img.copy()
    flat[flat == 240] = 150
    assert detect(flat, cfg, "maze", np.zeros((0, 2))).status == "needs_review"


def test_a_floor_must_be_a_convex_quadrilateral():
    from animalpose.assay.arena_model import convex

    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert convex(square, 50.0) and not convex(square, 500.0)
    assert not convex([[0, 0], [10, 10], [10, 0], [0, 10]], 1.0)


def test_a_safetensors_arena_checkpoint_loads_like_its_pt(tmp_path):
    """The Rust arena trainer writes ``.safetensors`` (f32, no ``num_batches_tracked``)."""
    import torch

    from animalpose.assay.arena_model import ArenaModel
    from animalpose.export.safetensors import metadata_for, write_safetensors

    pt = ROOT / "samples" / "models" / "arena" / "sample-arena-grooming.pt"
    if not pt.is_file():
        pytest.skip("no sample arena model")
    ckpt = torch.load(pt, map_location="cpu", weights_only=False)
    tensors = {k: v.float() for k, v in ckpt["state_dict"].items() if not k.endswith("num_batches_tracked")}
    st = tmp_path / "arena_grooming.safetensors"
    write_safetensors(st, tensors, metadata_for("arena", ckpt["model_cfg"], {}))
    a, b = ArenaModel.load(pt), ArenaModel.load(st)
    assert a.definition == b.definition
    frame = np.random.default_rng(0).integers(0, 255, (240, 320)).astype(np.uint8)
    (pa, ca), (pb, cb) = a.locate(frame), b.locate(frame)
    assert np.abs(np.array(pa) - np.array(pb)).max() < 1e-4 and np.abs(np.array(ca) - np.array(cb)).max() < 1e-6
    bad = tmp_path / "pose.safetensors"
    write_safetensors(bad, tensors, metadata_for("pose", ckpt["model_cfg"], {}))
    with pytest.raises(ValueError, match="not an arena detector"):
        ArenaModel.load(bad)


# MARK: cage.rs, modules.rs


def test_an_animal_inside_a_cup_darkens_its_interior_and_an_empty_cup_does_not():
    cam = Camera.look_at((0.0, -2.0, 0.3), (0.0, 0.0, 0.1), focal=600.0, size=(640, 480), name="side")
    cups = [Cup("L", (-0.33, 0.0), 0.08, 0.2), Cup("R", (0.33, 0.0), 0.08, 0.2)]
    frames = []
    for t in range(20):
        img = np.full(640 * 480, 170, np.uint8)
        for cup in cups:
            px = pixels(cylinder(cam, cup, cup.radius, (0.0, cup.height)), 640, 480)
            img[px[(px % 640) % 7 == 0]] = 40
        blob = Cup("", (-0.33 + 0.01 * (t % 3), 0.0), 0.045, 0.06)
        img[pixels(cylinder(cam, blob, blob.radius, (0.0, blob.height)), 640, 480)] = 20
        frames.append(img.reshape(480, 640))
    state = occupancy(frames, cam, cups, defaults("three_chamber").cage)
    assert state[0].occupied and not state[1].occupied
    assert state[0].dark > 0.3 and state[1].dark < 0.2


def test_a_ray_lands_on_the_near_side_of_the_cup():
    from animalpose.assay.camera import project1

    cam = Camera(np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]),
                 np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), np.array([0.0, 0.05, 2.0]), name="side")
    cup = Cup("L", (0.0, 0.0), 0.1, 0.2)
    px = project1(cam, (0.0, -0.1, 0.05))
    p, wire = on_cup(cam, px, cup, (0.0, -0.5, 0.05))
    assert wire and abs(p[1] + 0.1) < 1e-6
    far, _ = on_cup(cam, px, cup, (0.0, 0.5, 0.05))
    assert abs(far[1] - 0.1) < 1e-6
    _, wire = on_cup(cam, project1(cam, (0.5, 0.0, 0.05)), cup, (0.0, -0.5, 0.05))
    assert not wire
    outline = cup_outline(cam, cup)
    assert contains(outline, np.array(project1(cam, (0.0, -0.1, 0.1))))
    assert not contains(outline, np.array(project1(cam, (0.4, -0.1, 0.1))))


# MARK: tests.rs, end to end


def _csv(path: Path):
    rows = [line.split(",") for line in path.read_text().splitlines()]
    return rows[0], rows[1:]


def test_an_open_field_run_scores_location_and_grooming_and_resumes(tmp_path):
    d = tmp_path / "clip-analysis"
    d.mkdir()
    sc.open_field(d)
    zones = tmp_path / "zones"
    sc.manual_layout(zones, "open_field", [[0, 0], [400, 0], [400, 400], [0, 400]])
    opts = Options(zones_dir=zones, config={"assay": {"experiment": "open_field"}})
    report = run_dir(d, defaults("open_field"), opts)
    assert report.ran and any("rearing: needs 3D" in n for n in report.notes)
    head, rows = _csv(d / "assay" / "behavior_v3.csv")
    assert len(rows) == sc.FRAMES
    col = head.index
    assert rows[50][col("location")] == "periphery" and rows[50][col("behavior")] == "other"
    assert rows[225][col("location")] == "center" and rows[225][col("behavior")] == "grooming"
    assert rows[225][col("groom_type")] == "paw_face"
    lines = (d / "assay" / "behavior_summary_v3.csv").read_text().splitlines()
    assert lines[0].startswith("# animalpose ") and "config_sha256:" in lines[0]
    s = json.loads((d / "assay" / "run_manifest.json").read_text())["summary"]
    assert 3.5 <= s["grooming_s"] <= 5.0 and s["grooming_bouts"] == 1
    assert abs(s["center_s"] - 5.0) < 0.5 and s["dims"] == "2d" and abs(s["body_length"] - 40.0) < 1.0
    # The same inputs and settings: skipped. Forced: redone, and the old results kept.
    assert not run_dir(d, defaults("open_field"), opts).ran
    opts.force = True
    assert run_dir(d, defaults("open_field"), opts).ran
    assert len(list(d.glob("assay.backup-*"))) == 1 and not (d / "assay.staging").exists()


def test_a_three_chamber_run_scores_cup_investigation_from_the_top_view(tmp_path):
    d = tmp_path / "session-analysis"
    d.mkdir()
    sc.three_chamber_top(d)
    zones = tmp_path / "zones"
    sc.manual_layout(zones, "three_chamber", [[0, 0], [600, 0], [600, 480], [0, 480]])
    cfg = defaults("three_chamber")
    assert cfg.runs("social") and cfg.learned.enabled
    cfg.learned.enabled = False
    cfg.arena.width = 0.8
    cfg.cups = [Cup("L", (-1 / 3, 0.0), 0.08, 0.15), Cup("R", (1 / 3, 0.0), 0.08, 0.15)]
    opts = Options(zones_dir=zones, config={"assay": {"experiment": "three_chamber"}})
    report = run_dir(d, cfg, opts)
    assert any("contact: needs 3D" in n for n in report.notes)
    assert any("test animal: the animal outside the cups" in n for n in report.notes)
    head, rows = _csv(d / "assay" / "behavior_v3.csv")
    col = head.index
    assert rows[45][col("behavior")] == "social" and rows[45][col("social_L")] == "1"
    assert abs(float(rows[45][col("nose_cup_L_BL")]) - 10.0 / 60.0) < 0.01
    assert rows[120][col("behavior")] == "other"
    assert rows[165][col("social_R")] == "0" and rows[165][col("faces_cup_R")] == "0"
    assert rows[210][col("social_R")] == "1" and rows[270][col("social_R")] == "0"
    s = json.loads((d / "assay" / "run_manifest.json").read_text())["summary"]
    assert abs(s["social_L_s"] - 3.0) < 0.2 and abs(s["social_R_s"] - 2.3) < 0.25
    assert s["social_L_bouts"] == s["social_R_bouts"] == 1
    assert s["social_cup_L"] == s["social_cup_R"] == "occupied" and s["sociability_index"] is None
    cfg.social.occupied = "L"
    opts.force = True
    run_dir(d, cfg, opts)
    s = json.loads((d / "assay" / "run_manifest.json").read_text())["summary"]
    assert s["social_cup_R"] == "empty" and s["social_R_s"] == 0.0 and s["sociability_index"] == 1.0
    cfg.learned.enabled = True
    cfg.learned.export = True
    report = run_dir(d, cfg, opts)
    assert any(n.startswith("learned: ") for n in report.notes)
    head, rows = _csv(d / "assay" / "behavior_v3.csv")
    col = head.index
    for name in ("social_rule_L", "social_rule_R", "grooming_rule"):
        col(name)
    for row in rows:
        assert row[col("social_R")] != "1"
        if row[col("learned")] in ("social", "grooming", "nothing"):
            assert abs(sum(float(row[col(f"p_{c}")]) for c in ("social", "grooming", "nothing")) - 1.0) < 1e-3
    feats = (d / "assay" / "learned_features.csv").read_text().splitlines()
    assert feats[0].startswith("frame,m_med_speed,") and len(feats) == sc.FRAMES + 1


def test_the_cli_scores_folders_and_reports_failures(tmp_path, capsys):
    from animalpose.cli import main

    d = tmp_path / "clip-analysis"
    d.mkdir()
    sc.open_field(d)
    sc.manual_layout(tmp_path / "zones", "open_field", [[0, 0], [400, 0], [400, 400], [0, 400]])
    cfg = tmp_path / "of.yaml"
    cfg.write_text("assay:\n  experiment: open_field\n")
    assert main(["assay", "--config", str(cfg), "--analysis", str(d)]) == 0
    assert "scored ->" in capsys.readouterr().out
    assert main(["assay", "--config", str(cfg), "--analysis", str(d)]) == 0
    assert "current, skipped" in capsys.readouterr().out
    # An override is part of the config's hash: the folder is scored again.
    assert main(["assay", "--config", str(cfg), "--analysis", str(d), "--set", "assay.zones.dwell_s=0.2"]) == 0
    assert "scored ->" in capsys.readouterr().out
    assert main(["assay", "--config", str(cfg), "--analysis", str(d), str(tmp_path / "nope")]) == 1
    err = capsys.readouterr().err
    assert "nope: failed:" in err and "1 folder(s) failed" in err
    none = tmp_path / "none.yaml"
    none.write_text("assay: {experiment: none}\n")
    assert main(["assay", "--config", str(none), "--analysis", str(d)]) == 1
    assert "sets no assay.experiment" in capsys.readouterr().err


def test_recording_safe_names():
    assert recording_safe("a b/c") == "a-b-c" and recording_safe("--") == "arena"
    assert recording_safe("x" * 80) == "x" * 64


def test_a_hand_made_layout_round_trips(tmp_path):
    sc.manual_layout(tmp_path, "rig", [[0, 0], [1, 0], [1, 1], [0, 1]],
                     {"zones": [{"name": "a", "kind": "chamber", "polygon": [[0, 0], [1, 0], [0, 1]]}]})
    layout = Layout.load(tmp_path / "rig.json")
    assert layout.source == "manual" and layout.zones[0].kind == "chamber"
    assert Layout.from_json(layout.to_json()) == layout
    assert Layout.load(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(ValueError, match="cannot read"):
        Layout.load(tmp_path / "bad.json")
    assert math.isinf(Layout().outside_by((0, 0)))
