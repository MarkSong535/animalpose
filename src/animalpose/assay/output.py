"""Runs an experiment setup on an analysis folder and writes its results into ``<folder>/assay/``
(port of ``rust/src/assay/output.rs``):

* ``behavior_v3.csv``: one row per frame (``frame, time, scored, location, behavior``, then each
  module's columns);
* ``behavior_summary_v3.csv``: a header line with the code version, config hash and model hashes,
  then one row for the video;
* ``run_manifest.json``: the same hashes, the inputs' sizes and times, notes and timing.

Every file is written as ``<name>.tmp`` and renamed. The folder is built as ``assay.staging`` and
swapped in only when complete; a previous ``assay`` is moved to ``assay.backup-<time>``, never
deleted. A folder whose manifest matches the code, config, models and inputs is skipped unless
forced. The motion feature, the one costly measurement, is cached by video and parameters.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from animalpose.assay import arena_model, cage, features, learned, maze, modules, motion, temporal
from animalpose.assay import input as inputs
from animalpose.assay._compat import fmt4, fmt_fixed, json_compact, jsonable
from animalpose.assay.arena import (
    METHOD,
    Floor,
    Layout,
    arena_mask,
    find_arena,
    floor_from_mask,
    median_u8,
    render,
)
from animalpose.assay.config import AssayConfig, checkpoints
from animalpose.assay.modules import Column, Context

_HASHES: dict[tuple[str, int, int], str] = {}
SETTLED_NS = 2_000_000_000  # a hash is remembered only for a file not modified in the last 2 s


def recording_safe(name: str) -> str:
    """A file-name-safe version of ``name``: letters, digits, ``-`` and ``_``."""
    s = "".join(c if c.isalnum() or c in "-_" else "-" for c in name[:64]).strip("-")
    return s or "arena"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_cached(path: Path) -> str:
    """The hex SHA-256 of a file, computed once per path, size and modification time (a file
    written in the last two seconds is hashed again: Git's "racily clean" rule)."""
    try:
        st = os.stat(path)
    except OSError as exc:
        raise ValueError(f"cannot read {path}") from exc
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key in _HASHES:
        return _HASHES[key]
    digest = sha256_file(Path(path))
    if time.time_ns() - st.st_mtime_ns >= SETTLED_NS:
        _HASHES[key] = digest
    return digest


def write_atomic(path: Path, data: bytes) -> None:
    """Writes ``data`` to ``path`` through ``<path>.tmp`` and a rename."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _mtime(st: os.stat_result) -> float:
    """``SystemTime::duration_since(UNIX_EPOCH).as_secs_f64()``."""
    secs, nanos = divmod(st.st_mtime_ns, 1_000_000_000)
    return float(secs) + float(nanos) / 1e9


def stamp_as(path: Path, name: str) -> dict:
    """``path``'s size and modification time, recorded under ``name``."""
    try:
        st = os.stat(path)
    except OSError:
        return {"path": name, "missing": True}
    return {"path": name, "size": st.st_size, "mtime": _mtime(st)}


def stamp(path) -> dict:
    return stamp_as(Path(path), os.fspath(path))


@dataclass
class Options:
    """How to run."""

    zones_dir: Path  # where layouts are cached
    video: str | Path | None = None  # the top view's video (single-view folders), as given
    models: list[tuple[str, Path]] = field(default_factory=list)  # checkpoints by kind, hashed
    config: dict = field(default_factory=dict)  # the resolved pipeline config, hashed
    force: bool = False


@dataclass
class Report:
    """The result of one run."""

    dir: Path
    ran: bool  # False when the results were current and the run was skipped
    notes: list[str]


def code_version() -> str:
    from animalpose import __version__

    return f"animalpose {__version__}"


def key(dir: Path, opts: Options) -> dict:
    """What the results depend on: code, config, models and the inputs' sizes and times."""
    inputs_ = [stamp_as(dir / name, name) for name in
               ("tracks.npz", "animals3d.npz", "identities.json", "cameras.json", "views.json")
               if (dir / name).exists()]
    for entry in os.scandir(dir):
        if entry.name.startswith("view") and entry.name.endswith("_tracks.npz"):
            inputs_.append(stamp_as(Path(entry.path), entry.name))
    inputs_.sort(key=lambda v: json.dumps(v["path"], ensure_ascii=False))
    if opts.video is not None:
        inputs_.append(stamp(opts.video))
    models: dict[str, str | None] = {}
    for kind, path in opts.models:
        try:
            models[kind] = sha256_cached(path)
        except ValueError:
            models[kind] = None
    assay = opts.config.get("assay") if isinstance(opts.config, dict) else None
    lrn = assay.get("learned") if isinstance(assay, dict) else None
    lrn = lrn if isinstance(lrn, dict) else {}
    if lrn.get("enabled") is not False or lrn.get("export") is True:
        model = lrn.get("model")
        if isinstance(model, str):
            try:
                models["learned"] = sha256_cached(Path(model))
            except ValueError:
                models["learned"] = None
        else:
            models["learned"] = hashlib.sha256(learned.built_in_bytes()).hexdigest()
    return {
        "code": code_version(),
        "config_sha256": hashlib.sha256(json_compact(opts.config).encode()).hexdigest(),
        "models_sha256": dict(sorted(models.items())),
        "inputs": inputs_,
    }


# MARK: Layouts


def provides(layout: Layout, need: str) -> bool:
    """Whether ``layout`` has what a module needs."""

    def has(kind):
        return any(z.kind == kind for z in layout.zones)

    if need == "plus_maze":
        return has("center") and has("open_arm") and has("closed_arm")
    if need == "floor":
        return len(layout.floor) == 4
    return bool(layout.zones) or len(layout.floor) == 4


def top_track(input: inputs.Input) -> np.ndarray:
    """The top view's body positions, at most ~5000 of them."""
    spine = input.index("spine_mid")
    if input.top is None or spine is None:
        return np.zeros((0, 2))
    p = input.top.row_points(spine)
    seen = p[~np.isnan(p[:, 0])]
    step = max(len(seen) // 5000, 1)
    return seen[::step]


def save_layout(layout: Layout, file: Path, bg: np.ndarray, track: np.ndarray) -> Path:
    """Writes ``layout`` as ``file`` and its picture next to it; returns the picture's path."""
    file.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(file, json.dumps(layout.to_json(), indent=2).encode())
    ok, png = cv2.imencode(".png", render(bg, layout, track))
    if not ok:
        raise ValueError("cannot draw the zones")
    picture = file.with_suffix(".png")
    write_atomic(picture, png.tobytes())
    return picture


def detect_arena(model: Path, video: Path, input, cfg: AssayConfig, opts: Options, notes: list[str]) -> Layout:
    """The arena of ``video`` by the detector at ``model``, saved with a picture."""
    if cfg.arena.model_sha256 is not None:
        actual = sha256_cached(model)
        if actual.lower() != cfg.arena.model_sha256.lower():
            raise ValueError(f"the arena checkpoint {model} has SHA-256 {actual}, the config expects "
                             f"{cfg.arena.model_sha256}")
    net = arena_model.ArenaModel.load(model)
    frames = motion.sample(video, arena_model.FRAMES)
    bg = median_u8(frames)
    if bg is None:
        raise ValueError(f"{video} has no frames")
    layout = net.layout(net.detect(frames), cfg.arena.rig, bg, cfg.maze)
    video = Path(video)
    video_id = recording_safe(f"{video.parent.name}-{video.stem}")
    file = opts.zones_dir / f"{recording_safe(cfg.arena.rig)}.{video_id}.json"
    png = save_layout(layout, file, bg, top_track(input))
    if layout.status == "ok":
        notes.append(f"arena: {layout.finder}; picture {png}")
    else:
        notes.append(f"arena: {layout.finder} needs a review ({layout.reason}); picture {png}")
    return layout


def layout_for(need: str, input, cfg: AssayConfig, opts: Options, notes: list[str]) -> Layout | None:
    """The layout a module needs (``floor``, ``plus_maze`` or ``zones``), from the first source that
    has it: a hand-made ``zones/<rig>.json``, the setup's arena detector, an automatic layout found
    earlier with the current method, or classical vision on the background (cached for the setup).
    ``zones`` come only from the first two."""
    rig = recording_safe(cfg.arena.rig)
    file = opts.zones_dir / f"{rig}.json"
    cached = Layout.load(file)
    if cached is not None and cached.source == "manual":
        return cached
    video = input.top_video or opts.video
    if cfg.arena.model is not None and video is not None:
        layout = detect_arena(cfg.arena.model, video, input, cfg, opts, notes)
        if provides(layout, need):
            return layout
        notes.append(f"arena: the detector's layout has no {need}; finding it another way")
    if need == "zones":
        return None
    if cached is not None:
        if cached.method >= METHOD:
            return cached
        notes.append(f"zones of {rig} found again with the current method")
    if video is None:
        raise ValueError("finding the arena needs the top view's video")
    bg = motion.background(video, cfg.maze.bg_frames)
    track = top_track(input)
    if need == "plus_maze":
        layout = maze.detect(bg, cfg.maze, cfg.arena.rig, track)
    else:
        found = find_arena(bg, track, "box")
        if found is not None:
            mask, floor, finder, doubts = found.mask, found.floor, found.method, found.doubts
        else:
            mask, floor, finder = arena_mask(bg), None, "largest"
            doubts = ["no track to find the arena by; the largest region was used" if len(track) < 20
                      else "no region encloses the track; the largest region was used"]
        if floor is None:
            floor = floor_from_mask(mask)
        if floor is None:
            raise ValueError("no arena floor found in the background")
        notes.extend(f"arena: {d}" for d in doubts)
        layout = Layout(rig=cfg.arena.rig, source="auto", method=METHOD, status="ok" if not doubts else "needs_review",
                        reason="; ".join(doubts), finder=finder, image_size=[bg.shape[1], bg.shape[0]],
                        floor=[list(p) for p in floor])
    png = save_layout(layout, file, bg, track)
    notes.append(f"zones found automatically; check {png} by eye")
    return layout


def motion_cached(input, cfg: AssayConfig, cache: Path):
    """The motion feature, read from ``cache`` when it was measured with the same video and settings."""
    if input.top_video is None or input.top is None:
        return None
    k = {"video": stamp(input.top_video), "motion": cfg.motion_json(), "frames": input.n_frames}
    try:
        v = json.loads(cache.read_bytes())
    except (OSError, ValueError):
        v = None
    if isinstance(v, dict) and v.get("key") == jsonable(k):
        values = v.get("values")
        if isinstance(values, list) and all(x is None or isinstance(x, (int, float)) for x in values):
            return values
        return None
    values = motion.measure(input.top_video, input.top, input.n_frames, input.fps, cfg.motion)
    write_atomic(cache, json_compact({"key": k, "values": values}).encode())
    return values


def csv_field(s: str) -> str:
    if any(c in s for c in ',"\n'):
        return '"' + s.replace('"', '""') + '"'
    return s


def _cell(v) -> str:
    """A summary value as the summary CSV writes it."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return csv_field("true" if v else "false")
    if isinstance(v, str):
        return csv_field(v)
    f = float(v)
    if f == math.trunc(f) and abs(f) < 1e15:
        return fmt_fixed(f, 0)
    return fmt4(f)


def run_dir(dir: Path, cfg: AssayConfig, opts: Options) -> Report:
    """``run_dir``: runs ``cfg`` on the analysis folder ``dir``."""
    started = time.perf_counter()
    dir = Path(dir)
    out = dir / "assay"
    k = key(dir, opts)
    if not opts.force:
        try:
            old = json.loads((out / "run_manifest.json").read_bytes())
        except (OSError, ValueError):
            old = None
        if isinstance(old, dict) and old.get("key") == k and old.get("status") == "ok":
            return Report(dir=out, ran=False, notes=[])
    input = inputs.read_dir(dir, cfg, opts.video)
    if input.top_video is None:
        input.top_video = opts.video
    notes: list[str] = []
    side = input.rig.side if input.rig is not None else None
    if input.side_video is not None and side is not None and cfg.cups:
        try:
            frames = motion.sample(input.side_video, cfg.cage.frames)
        except (OSError, ValueError) as e:
            notes.append(f"cups: cannot read the side video {input.side_video} ({e}); occupancy from the tracks")
        else:
            states = cage.occupancy(frames, side, cfg.cups, cfg.cage)
            notes.append("cups (side view): " + ", ".join(
                f"{c.name} {'occupied' if s.occupied else 'empty'} (dark {fmt_fixed(s.dark, 2)})"
                for c, s in zip(cfg.cups, states)))
            input.cups = states
    layout = None
    # Top view only, with cups: the test animal is whichever animal is outside the cups.
    if cfg.cups and input.world is None and input.top is not None:
        floor = None
        if input.rig is not None:
            try:
                floor = Floor.from_camera(input.rig.top, cfg.arena.width, 0.0)
            except ValueError:
                floor = None
        else:
            layout = layout_for("floor", input, cfg, opts, notes)
            if layout is not None and len(layout.floor) == 4:
                try:
                    floor = Floor.from_corners(layout.floor)
                except ValueError:
                    floor = None
        if floor is not None:
            width = cfg.arena.width

            def caged(p):
                uv = floor.uv(np.array(p, np.float64))
                b = (float(uv[0]) - 0.5, (float(uv[1]) - 0.5) * width)
                return any(float(np.hypot(b[0] - c.center[0], b[1] - c.center[1])) < c.radius * 1.15
                           for c in cfg.cups)

            switches = inputs.free_animal(input, caged)
            notes.append(f"test animal: the animal outside the cups in each frame ({switches} track changes joined)")
    pose = features.pose(input, cfg)
    if input.world is not None and not pose.dims3:
        notes.append(f"only {100.0 * pose.valid3d:.0f}% of frames have 3D (needs {100.0 * cfg.min_valid3d:.0f}%): "
                     "scored in 2D")
    feats = features.compute(pose, input.names, cfg, input.fps)
    mods = []
    for m in cfg.modules:
        mod = modules.create(m)
        if mod is None:
            raise ValueError(f"unknown assay module {json.dumps(m)}")
        mods.append(mod)
    staging = dir / "assay.staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    if cfg.runs("grooming") and input.fps >= cfg.groom.min_motion_fps:
        cache = out / "motion_cache.json"
        staged = staging / "motion_cache.json"
        if cache.is_file():
            shutil.copyfile(cache, staged)
        m = motion_cached(input, cfg, staged)
        if m is not None:
            feats.motion = np.array([np.nan if v is None else float(v) for v in m], np.float64)
            if len(feats.motion) != input.n_frames:
                feats.motion = np.resize(np.append(feats.motion, np.full(input.n_frames, np.nan)), input.n_frames)
    for mod in mods:
        kind = mod.needs_layout()
        if kind is None:
            continue
        needed = (not pose.dims3 and input.rig is None) if kind == "floor" else True
        if needed and layout is None:
            layout = layout_for(kind, input, cfg, opts, notes)
    ctx = Context(input=input, cfg=cfg, pose=pose, features=feats, layout=layout)
    wants = cfg.runs("social") or cfg.runs("grooming")
    lrn = None
    if cfg.cups and wants and (cfg.learned.enabled or cfg.learned.export):
        top_ctx = None
        if pose.dims3 and input.top is not None:
            top_only = replace(cfg, min_valid3d=math.inf)
            top_pose = features.pose(input, top_only)
            top_feats = features.compute(top_pose, input.names, cfg, input.fps)
            top_ctx = Context(input=input, cfg=cfg, pose=top_pose, features=top_feats, layout=layout)
        result, export = learned.run(ctx, top_ctx, cfg.learned.export)
        if export is not None:
            names, rows = export
            lines = ["frame," + ",".join(names)]
            for t, row in enumerate(rows.tolist()):
                lines.append(str(t) + "".join("," + (f"{v:.5f}" if math.isfinite(v) else "") for v in row))
            write_atomic(staging / "learned_features.csv", ("\n".join(lines) + "\n").encode())
        lrn = result if cfg.learned.enabled else None
    if lrn is not None:
        notes.extend(lrn.notes)
    ctx.learned = lrn
    columns: list[Column] = []
    states: list[tuple[str, np.ndarray]] = []
    location = None
    summary: list[tuple[str, object]] = []
    for mod in mods:
        try:
            o = mod.run(ctx)
        except (ValueError, OSError) as exc:
            raise ValueError(f"assay module {mod.name}: {exc}") from exc
        columns += o.columns
        states += o.states
        if location is None:
            location = o.location
        summary += o.summary
        notes += o.notes
    if lrn is not None:
        columns.append(modules.text_col("learned", lrn.label))
        for j, cls in enumerate(lrn.classes):
            columns.append(modules.num_col(f"p_{cls}", [np.nan if p is None else p[j] for p in lrn.prob],
                                           [p is not None for p in lrn.prob]))
    n, fps = input.n_frames, input.fps
    ordered = []
    for p in cfg.priority:
        hit = next(((nm, s) for nm, s in states if nm == p), None)
        if hit is not None:
            ordered.append(hit)
    ordered += [(nm, s) for nm, s in states if nm not in cfg.priority]
    behavior = temporal.resolve(ordered, n)
    spine = input.index("spine_mid")
    scored = (~np.isnan(pose.track(spine)[:, 0])).tolist() if spine is not None else [False] * n

    # Per-frame table.
    cells = [c.cells() for c in columns]
    lines = ["frame,time,scored,location,behavior" + "".join("," + csv_field(c.name) for c in columns)]
    for t in range(n):
        loc = "" if location is None else ("unknown" if location[t] is None else location[t])
        row = f"{t},{fmt4(t / fps)},{int(scored[t])},{loc},{behavior[t]}"
        lines.append(row + "".join("," + csv_field(col[t]) for col in cells))
    write_atomic(staging / "behavior_v3.csv", ("\n".join(lines) + "\n").encode())

    # Summary row.
    row = [("folder", dir.name or None), ("experiment", cfg.experiment), ("frames", n), ("fps", fps),
           ("scored_s", sum(scored) / fps), ("dims", "3d" if pose.dims3 else "2d"), ("valid3d", pose.valid3d),
           ("body_length", feats.bl)]
    row += summary
    row = [(name, jsonable(v)) for name, v in row]
    models = " ".join(f"{kind}:{'missing' if v is None else v[:12]}" for kind, v in k["models_sha256"].items())
    text = f"# {k['code']} config_sha256:{k['config_sha256']} models {models}\n"
    text += ",".join(csv_field(name) for name, _ in row) + "\n"
    text += ",".join(_cell(v) for _, v in row) + "\n"
    write_atomic(staging / "behavior_summary_v3.csv", text.encode())

    manifest = {
        "key": k, "status": "ok", "experiment": cfg.experiment, "modules": cfg.modules,
        "parameters": jsonable(cfg.as_json()), "notes": notes, "summary": dict(row),
        "seconds": time.perf_counter() - started,
    }
    write_atomic(staging / "run_manifest.json", json.dumps(manifest, indent=2, sort_keys=True).encode())

    # Swap the finished folder in; keep the one it replaces.
    if out.exists():
        os.rename(out, dir / f"assay.backup-{time.time_ns() // 1_000_000}")
    os.rename(staging, out)
    return Report(dir=out, ran=True, notes=notes)


def run_config(dir: Path, config: Path, overrides: list[str], video: Path | None, zones_dir: Path,
               force: bool) -> Report | None:
    """``run_config``: runs the experiment a pipeline config sets up on ``dir``; ``None`` when the
    config sets none."""
    from animalpose.config import load_config

    tree = load_config(config, overrides)
    cfg = AssayConfig.from_config(tree, config)
    if cfg is None:
        return None
    opts = Options(zones_dir=Path(zones_dir), video=video or None, models=checkpoints(tree, config),
                   config=tree, force=force)
    return run_dir(Path(dir), cfg, opts)
