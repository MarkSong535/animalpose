"""``animalpose train arena`` end to end on a tiny synthetic arena: a bright quadrilateral floor on a
dark frame, its corners known, a handful of frames in two experiments. Proves the command runs every
kind of run, writes the checkpoint and reports, and that the predictor reads the checkpoint back."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from animalpose import arena as arenas
from animalpose.cli import build_parser, main
from animalpose.train.arena import ArenaDetector, parse_runs, splits

ROOT = Path(__file__).resolve().parents[1]
W, H = 160, 120
DEFINITION = """name: box
experiment: open_field
ask: the 4 corners
order: box
points: [corner 1, corner 2, corner 3, corner 4]
floor: [1, 2, 3, 4]
zones:
  - {name: centre, kind: center, polygon: ["1-3 x 2-4", 2, 3]}
"""


def corners(rng) -> np.ndarray:
    base = np.array([[40, 25], [120, 28], [124, 95], [36, 92]], float)
    return base + rng.uniform(-6, 6, base.shape)


def frame(pts, rng) -> np.ndarray:
    img = np.full((H, W, 3), 25, np.uint8)
    cv2.fillConvexPoly(img, np.round(pts).astype(np.int32), (200, 200, 200))
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def arena_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("arena")
    (root / "defs").mkdir()
    (root / "defs" / "box.yaml").write_text(DEFINITION)
    rng = np.random.default_rng(0)
    videos = {}
    for exp, stems in {"expA": ["v1", "v2", "v3"], "expB": ["w1", "w2"]}.items():
        for stem in stems:
            pts = corners(rng)
            folder = root / "videos" / exp
            folder.mkdir(parents=True, exist_ok=True)
            out = cv2.VideoWriter(str(folder / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
            for _ in range(6):
                out.write(frame(pts, rng))
            out.release()
            clicked = pts[rng.permutation(4)]  # clicks in any order: the definition orders them
            videos[f"{exp}/{stem}"] = {"frames": {str(f): clicked.tolist() for f in (0, 2, 4)},
                                       "unusable": [], "done": True, "size": [W, H]}
    (root / "labels").mkdir()
    (root / "labels" / "box.json").write_text(json.dumps({"type": "box", "points": 4, "videos": videos}))
    return root


def test_train_arena_end_to_end(arena_data):
    out = arena_data / "out"
    code = main(["train", "arena", "--labels", str(arena_data / "labels"), "--out", str(out),
                 "--definitions", str(arena_data / "defs"), "--videos", str(arena_data / "videos"),
                 "--type", "all", "--steps", "24", "--run", "all", "--device", "cpu", "--batch-size", "4",
                 "--workers", "0", "--input-size", "128", "96", "--backbone", "tiny", "--log-every", "8"])
    assert code == 0

    # Frames were read from the videos once and cached as grey PNGs.
    assert len(list((out / "frames" / "box").glob("*.png"))) == 15

    report = json.loads((out / "report_box.json").read_text())
    assert set(report) == {"type", "points", "frames", "runs"}
    assert report["frames"] == 15 and report["points"] == ["corner 1", "corner 2", "corner 3", "corner 4"]
    assert set(report["runs"]) == {"heldout", "loeo:expA", "loeo:expB"}
    for stats in report["runs"].values():
        assert set(stats) == {"frames", "median_px", "p90_px", "max_px", "within_5px", "worst"}
        assert all(np.isfinite(stats[k]) for k in ("median_px", "p90_px", "max_px"))
        assert set(stats["worst"][0]) == {"video", "frame", "max_px", "min_conf"}
    assert "loeo:expA" in (out / "report.txt").read_text()

    path = out / "runs" / "arena_box.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["kind"] == "arena" and ckpt["trained_on_frames"] == 15
    defn = arenas.load("box", arena_data / "defs")
    assert ckpt["model_cfg"]["arena"] == defn.as_model_cfg((128, 96))
    assert ckpt["model_cfg"]["num_keypoints"] == 4
    assert ckpt["model_cfg"]["backbone"] == {"name": "tiny", "out_channels": 64, "pretrained": False}
    floats = [v for v in ckpt["state_dict"].values() if v.is_floating_point()]
    assert floats and all(v.dtype == torch.float16 for v in floats)

    det = ArenaDetector(path)
    assert det.points == defn.points and det.input_size == (128, 96)
    img = cv2.imread(str(sorted((out / "frames" / "box").glob("*.png"))[0]), cv2.IMREAD_GRAYSCALE)
    pts, conf = det.locate(img)
    assert pts.shape == (4, 2) and conf.shape == (4,)
    assert np.isfinite(pts).all() and ((conf >= 0) & (conf <= 1)).all()
    layout = det.layout(pts)
    assert len(layout["floor"]) == 4 and layout["zones"][0]["kind"] == "center"


def test_the_assay_arena_model_reads_the_checkpoint(arena_data):
    """The Python port of the apps' ArenaModel (``animalpose.assay.arena_model``) loads it too."""
    assay = pytest.importorskip("animalpose.assay.arena_model")
    path = arena_data / "out" / "runs" / "arena_box.pt"
    net = assay.ArenaModel.load(path)
    img = cv2.imread(str(sorted((arena_data / "out" / "frames" / "box").glob("*.png"))[0]), cv2.IMREAD_GRAYSCALE)
    pts, _ = net.locate(img)
    ours, _ = ArenaDetector(path).locate(img)
    assert np.abs(np.asarray(pts) - ours).max() < 0.05


def test_the_predictor_reads_a_safetensors_export(arena_data, tmp_path):
    """The Rust trainer writes `.safetensors` (no num_batches_tracked); the predictor reads those too."""
    from animalpose.export.safetensors import metadata_for, write_safetensors

    ckpt = torch.load(arena_data / "out" / "runs" / "arena_box.pt", map_location="cpu", weights_only=False)
    tensors = {k: v.float() for k, v in ckpt["state_dict"].items() if not k.endswith("num_batches_tracked")}
    path = tmp_path / "arena_box.safetensors"
    write_safetensors(path, tensors, metadata_for("arena", ckpt["model_cfg"], {"trained_on_frames": 15}))
    det = ArenaDetector(path)
    img = np.full((H, W), 30, np.uint8)
    a, _ = det.locate(img)
    b, _ = ArenaDetector(arena_data / "out" / "runs" / "arena_box.pt").locate(img)
    assert det.trained_on_frames == 15
    assert np.abs(a - b).max() < 0.5  # half vs full precision weights


def test_runs_and_splits():
    assert parse_runs("all") == ("heldout", "loeo", "final")
    assert parse_runs("final,loeo:x") == ("final", "loeo:x")
    with pytest.raises(ValueError):
        parse_runs("nope")
    samples = [{"exp": e, "video": f"{e}/{v}"} for e in ("a", "b") for v in range(6)]
    runs = {name: (tr, te) for name, tr, te in splits(samples, ("heldout", "loeo:b", "final"))}
    assert list(runs) == ["heldout", "loeo:b", "final"]
    assert {s["video"] for s in runs["heldout"][1]} == {"a/2", "b/2"}
    assert {s["exp"] for s in runs["loeo:b"][1]} == {"b"} and not runs["final"][1]
    assert [r for r, _, _ in splits(samples[:6], ("loeo",))] == []  # one experiment: no loeo


def test_cli_keeps_the_config_trainers():
    args = build_parser().parse_args(["train", "pose", "configs/pose.yaml", "train.steps=2"])
    assert args.model == "pose" and args.config == "configs/pose.yaml" and args.overrides == ["train.steps=2"]
    args = build_parser().parse_args(["train", "arena", "--type", "open_field", "--run", "final"])
    assert args.model == "arena" and args.type == "open_field" and args.runs == "final" and callable(args.run)


def test_the_script_is_a_wrapper():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "train_arena.py"), "--help"],
                         capture_output=True, text=True, check=True).stdout
    assert "--labels" in out and "--run" in out


def _opts(arena_data, out, **kw):
    from animalpose.train.arena import ArenaOptions

    base = dict(labels=arena_data / "labels", out=out, definitions=arena_data / "defs", videos=arena_data / "videos",
                type="box", steps=2, runs=("final",), device="cpu", batch_size=2, workers=0, input_size=(64, 64),
                backbone="tiny", pretrained=False, log_every=1)
    base.update(kw)
    return ArenaOptions(**base)


@pytest.fixture(scope="module")
def checkpoint(arena_data):
    """A briefly trained detector of the box arena (independent of the end-to-end test's)."""
    from animalpose.train.arena import train_arenas

    out = arena_data / "tiny"
    train_arenas(_opts(arena_data, out, input_size=(128, 96)), lambda text: None)
    return out / "runs" / "arena_box.pt"


def test_training_reports_what_it_cannot_do(arena_data, tmp_path):
    from animalpose.train.arena import train_arenas

    with pytest.raises(ValueError, match="--input-size 60 64: both must be positive multiples of 32"):
        train_arenas(_opts(arena_data, tmp_path / "a", input_size=(60, 64)))
    log = []
    assert train_arenas(_opts(arena_data, tmp_path / "b", type="plus"), log.append) == {}
    assert log[0] == "plus: no labels"
    log = []
    assert train_arenas(_opts(arena_data, tmp_path / "c", videos=tmp_path / "no-videos"), log.append) == {}
    assert log[0] == "box: no labelled frame could be read"
    one = tmp_path / "one"
    one.mkdir()
    labels = json.loads((arena_data / "labels" / "box.json").read_text())
    labels["videos"] = {"expA/v1": labels["videos"]["expA/v1"]}
    (one / "box.json").write_text(json.dumps(labels))
    log = []
    reports = train_arenas(_opts(arena_data, tmp_path / "d", labels=one, runs=("heldout",)), log.append)
    assert "     nothing to train on" in log and reports["box"]["runs"] == {}


def test_training_can_start_from_another_checkpoint(arena_data, checkpoint, tmp_path):
    from animalpose.train.arena import train_arenas

    log = []
    init = checkpoint
    train_arenas(_opts(arena_data, tmp_path, init=init, input_size=(128, 96)), log.append)
    started = [line for line in log if "initialised" in line]
    assert len(started) == 1 and started[0].endswith(f"tensors from {init}")
    n, total = (int(v) for v in started[0].split()[1:4:2])
    assert n == total  # same network: every tensor carried over
    assert (tmp_path / "runs" / "arena_box.pt").is_file()


def test_videos_are_found_by_experiment_or_by_name_or_in_the_definition_folder(tmp_path):
    from animalpose.train.arena import video_path

    defn = arenas.Arena(name="box", points=["a", "b", "c"], order="polygon", sources={"folder": str(tmp_path / "src")})
    (tmp_path / "flat").mkdir()
    (tmp_path / "flat" / "v1.mp4").write_bytes(b"")
    assert video_path(defn, "expA", "v1", tmp_path / "flat") == tmp_path / "flat" / "v1.mp4"
    assert video_path(defn, "expA", "v2", tmp_path / "flat") == tmp_path / "flat" / "expA" / "v2.mp4"
    assert video_path(defn, "expA", "v1") == tmp_path / "src" / "v1.mp4"


def test_the_predictor_refuses_other_checkpoints_and_reads_colour_frames(checkpoint, tmp_path):
    from animalpose.train.arena import read_checkpoint

    path = checkpoint
    with pytest.raises(ValueError, match="no checkpoint at"):
        read_checkpoint(tmp_path / "none.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    torch.save({**ckpt, "kind": "pose"}, tmp_path / "pose.pt")
    with pytest.raises(ValueError, match="holds a pose network, not an arena detector"):
        ArenaDetector(tmp_path / "pose.pt")
    state = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("embed.")}
    torch.save({**ckpt, "state_dict": state}, tmp_path / "partial.pt")
    with pytest.raises(ValueError, match="missing"):
        ArenaDetector(tmp_path / "partial.pt")
    det = ArenaDetector(path)
    grey = np.full((H, W), 90, np.uint8)
    a, _ = det.locate(grey)
    b, _ = det.locate(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
    assert np.allclose(a, b)


def test_the_cli_hands_config_training_to_the_api(monkeypatch):
    import animalpose.cli.train as cli_train

    calls = []
    monkeypatch.setattr(cli_train, "train", lambda *a: calls.append(("train", *a)))
    monkeypatch.setattr(cli_train, "finetune", lambda *a: calls.append(("finetune", *a)))
    assert main(["train", "pose", "configs/pose.yaml", "train.steps=2"]) == 0
    assert main(["finetune", "pose", "configs/pose.yaml", "runs/pose.pt", "device=cpu"]) == 0
    assert calls == [("train", "pose", "configs/pose.yaml", ["train.steps=2"]),
                     ("finetune", "pose", "configs/pose.yaml", "runs/pose.pt", ["device=cpu"])]
