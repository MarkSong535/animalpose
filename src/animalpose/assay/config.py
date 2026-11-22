"""Every threshold of the experiment layer, read from ``assay.*`` in the pipeline config (port of
``rust/src/assay/config.rs``). Nothing is a constant in the code: a key that is not set takes the
default listed here.

The config is read with the Rust engine's typing (``Config::f64_at`` and friends): a key that is
absent or ``null`` takes the default, a number of the wrong type (a string, a bool) too.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from animalpose import paths

# The experiments the app offers, and the modules each one runs.
PRESETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("open_field", ("open_field", "grooming", "rearing")),
    ("plus_maze", ("plus_maze", "grooming", "rearing")),
    ("three_chamber", ("contact", "social", "zones", "grooming", "rearing")),
    ("grooming", ("zones", "grooming", "rearing")),
)


# MARK: Rust-typed reads of a config tree


def node(tree, dotted: str):
    """``Config::get``: the value at a dotted key, ``None`` when absent or null (``Value::path``)."""
    at = tree
    for part in dotted.split("."):
        if isinstance(at, dict):
            if part not in at:
                return None
            at = at[part]
        elif isinstance(at, list) and part.isdigit() and int(part) < len(at):
            at = at[int(part)]
        else:
            return None
    return at


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def str_at(tree, key: str, default: str) -> str:
    v = node(tree, key)
    return v if isinstance(v, str) else default


def f64_at(tree, key: str, default: float) -> float:
    v = node(tree, key)
    return float(v) if _is_num(v) else default


def usize_at(tree, key: str, default: int) -> int:
    v = node(tree, key)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v if v >= 0 else default
    if isinstance(v, float) and v == v and abs(v) != float("inf"):
        return int(v) if int(v) >= 0 else default
    return default


def bool_at(tree, key: str, default: bool) -> bool:
    v = node(tree, key)
    return default if v is None else bool(v)


def str_list(v) -> list[str]:
    """``Value::str_list``: the strings of a list, or a lone string."""
    if isinstance(v, list):
        return [x for x in v if isinstance(x, str)]
    if isinstance(v, str):
        return [v]
    return []


def f64_list(v) -> list[float]:
    """``Value::f64_list``."""
    if isinstance(v, list):
        return [float(x) for x in v if _is_num(x)]
    return [float(v)] if _is_num(v) else []


def opt_str_list_at(tree, key: str) -> list[str] | None:
    v = node(tree, key)
    return None if v is None else str_list(v)


def f64_list_at(tree, key: str, default: list[float]) -> list[float]:
    v = node(tree, key)
    got = f64_list(v) if v is not None else []
    return got or list(default)


def repo_root() -> Path | None:
    """The checkout this package runs from, if any (``data::repo_root``)."""
    root = paths.REPO
    return root if (root / "src" / "animalpose").is_dir() and (root / "rust").is_dir() else None


def repo_path(path: str) -> Path:
    """``cli::train::repo_path``: as given when absolute or present, else under the checkout."""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    root = repo_root()
    return root / candidate if root else candidate


def checkpoint_path(source: str | Path | None, path: str) -> Path:
    """``cli::predict::checkpoint_path``: a checkpoint named in the config at ``source``."""
    file = repo_path(path)
    if Path(path).is_absolute() or Path(path).is_file():
        return file
    config_dir = Path(source).parent if source is not None else None
    if config_dir is not None and (config_dir / path).is_file():
        return config_dir / path
    # Release model bundles keep the repository layout (configs/ and weights/ as siblings).
    if config_dir is not None and config_dir.name == "configs" and (config_dir.parent / path).is_file():
        return config_dir.parent / path
    return file


def checkpoints(tree, source) -> list[tuple[str, Path]]:
    """``cli::predict::checkpoints``: the checkpoints a config loads, by kind."""
    out = []
    for kind in ("detector", "pose", "temporal", "behavior", "arena"):
        v = node(tree, f"checkpoints.{kind}")
        if isinstance(v, str):
            out.append((kind, checkpoint_path(source, v)))
    return out


# MARK: The settings


@dataclass
class Cup:
    """A cup of the three-chamber box (box units)."""

    name: str  # column suffix: L, R, ...
    center: tuple[float, float]  # centre of the cup on the floor (x, y)
    radius: float  # radius of the wire cylinder
    height: float  # height of the rim


@dataclass
class Contact:
    dist_bl: float = 0.05  # nose-to-nose distance that starts contact (BL)
    exit_factor: float = 1.5  # contact ends above dist_bl * exit_factor
    facing_deg: float = 60.0  # largest head-to-target angle, for both animals
    sensitivity_bl: list[float] = field(default_factory=lambda: [0.10, 0.20, 0.30])
    min_bout_s: float = 0.2
    merge_gap_s: float = 0.2


@dataclass
class Social:
    dist_bl: float = 0.25  # nose to the cup's wire that starts an investigation (BL)
    exit_factor: float = 1.5
    facing_deg: float = 60.0  # head (head centre to nose) against the direction to the cup
    min_bout_s: float = 0.2
    merge_gap_s: float = 0.2
    occupied: str = ""  # the cups holding an animal (L, "L,R", none); empty finds them


@dataclass
class Cage:
    occupied_frac: float = 0.20
    kp_conf: float = 0.5
    ear_conf: float = 0.3
    inside_frac: float = 0.5
    dark_rel: float = 0.5
    occupied_dark: float = 0.28
    frames: int = 200


@dataclass
class Maze:
    bg_frames: int = 200
    axis_tol_deg: float = 10.0
    wall_ratio: float = 1.5
    paw_conf: float = 0.5
    head_dip_bl: float = 0.1
    clahe_clip: float = 2.0
    clahe_tiles: int = 8


@dataclass
class OpenField:
    center_frac: float = 0.5
    dwell_s: float = 0.2
    strict: bool = False


@dataclass
class Groom:
    speed_bl_s: float = 0.25
    compact: float = 0.8
    motion: float = 0.08
    paw_speed_bl_s: float = 0.5
    paw_bl: float = 0.25
    nose_body_bl: float = 0.3
    window_s: float = 1.0
    min_bout_s: float = 1.5
    merge_gap_s: float = 0.5
    min_motion_fps: float = 15.0
    type_paw_bl: float = 0.2
    type_sit_z_bl: float = 0.3
    type_body_compact: float = 0.6


@dataclass
class Rear:
    nose_z_bl: float = 0.65
    paw_bl: float = 0.4
    min_bout_s: float = 0.3
    merge_gap_s: float = 0.2


@dataclass
class Features:
    speed_window_s: float = 0.3
    paw_window_s: float = 0.1
    walk_speed_pct: float = 60.0
    walk_nose_pct: float = 50.0
    max_fill_s: float = 0.5


@dataclass
class Motion:
    bg_diff: float = 25.0
    frame_diff: float = 15.0
    lag_s: float = 0.2
    bg_frames: int = 200


@dataclass
class Arena:
    rig: str = ""
    width: float = 1.0
    top_view: str = ""
    side_view: str = ""
    model: Path | None = None  # checkpoints.arena, resolved
    model_sha256: str | None = None  # checksums.arena


@dataclass
class Zones:
    dwell_s: float = 0.2


@dataclass
class Learned:
    enabled: bool = True
    model: Path | None = None  # empty uses the built-in three-chamber model
    export: bool = False


@dataclass
class AssayConfig:
    """The experiment setup: its modules, their priorities and every threshold (``AssayConfig``)."""

    experiment: str
    modules: list[str]
    priority: list[str]
    min_valid3d: float = 0.8
    contact: Contact = field(default_factory=Contact)
    social: Social = field(default_factory=Social)
    cage: Cage = field(default_factory=Cage)
    maze: Maze = field(default_factory=Maze)
    openfield: OpenField = field(default_factory=OpenField)
    groom: Groom = field(default_factory=Groom)
    rear: Rear = field(default_factory=Rear)
    features: Features = field(default_factory=Features)
    motion: Motion = field(default_factory=Motion)
    arena: Arena = field(default_factory=Arena)
    zones: Zones = field(default_factory=Zones)
    cups: list[Cup] = field(default_factory=list)
    learned: Learned = field(default_factory=Learned)

    @classmethod
    def from_config(cls, tree: dict, source: str | Path | None = None) -> AssayConfig | None:
        """``AssayConfig::from_config``: the experiment in ``tree``, ``None`` when it sets none."""
        experiment = str_at(tree, "assay.experiment", "").strip()
        if not experiment or experiment == "none":
            return None
        return read(tree, experiment, source)

    def runs(self, module: str) -> bool:
        return module in self.modules

    def with_(self, **changes) -> AssayConfig:
        return replace(self, **changes)

    def as_json(self) -> dict:
        """The ``Serialize`` form written to the run manifest (``parameters``)."""
        out = asdict(self)
        out["arena"]["model"] = None if self.arena.model is None else str(self.arena.model)
        out["learned"]["model"] = None if self.learned.model is None else str(self.learned.model)
        for c in out["cups"]:
            c["center"] = list(c["center"])
        return out

    def motion_json(self) -> dict:
        return {f.name: getattr(self.motion, f.name) for f in fields(Motion)}


def read(tree: dict, experiment: str, source=None) -> AssayConfig:
    """``AssayConfig::read``."""

    def f(key: str, default: float) -> float:
        return f64_at(tree, f"assay.{key}", default)

    modules = opt_str_list_at(tree, "assay.modules")
    if modules is None:
        modules = next((list(m) for name, m in PRESETS if name == experiment), [])
    priority = opt_str_list_at(tree, "assay.priority")
    if priority is None:
        priority = ["mutual_contact", "social", "grooming", "rearing"]
    assay = node(tree, "assay")
    raw_cups = assay.get("cups") if isinstance(assay, dict) else None
    cups = []
    for i, cup in enumerate(raw_cups if isinstance(raw_cups, list) else []):
        if not isinstance(cup, dict) or cup.get("center") is None:
            continue
        center = f64_list(cup["center"])
        if len(center) != 2:
            continue
        name = cup.get("name")
        radius, height = cup.get("radius"), cup.get("height")
        cups.append(Cup(
            name=name if isinstance(name, str) else (["L", "R", "C"][i] if i < 3 else "X"),
            center=(center[0], center[1]),
            radius=float(radius) if _is_num(radius) else 0.08,
            height=float(height) if _is_num(height) else 0.15,
        ))
    arena_model = node(tree, "checkpoints.arena")
    arena_sha = node(tree, "checksums.arena")
    learned_model = str_at(tree, "assay.learned.model", "").strip()
    return AssayConfig(
        experiment=experiment,
        modules=modules,
        priority=priority,
        min_valid3d=f("qa.min_valid3d", 0.8),
        contact=Contact(
            dist_bl=f("contact.dist_bl", 0.05),
            exit_factor=f("contact.exit_factor", 1.5),
            facing_deg=f("contact.facing_deg", 60.0),
            sensitivity_bl=f64_list_at(tree, "assay.contact.sensitivity_bl", [0.10, 0.20, 0.30]),
            min_bout_s=f("contact.min_bout_s", 0.2),
            merge_gap_s=f("contact.merge_gap_s", 0.2),
        ),
        social=Social(
            dist_bl=f("social.dist_bl", 0.25),
            exit_factor=f("social.exit_factor", 1.5),
            facing_deg=f("social.facing_deg", 60.0),
            min_bout_s=f("social.min_bout_s", 0.2),
            merge_gap_s=f("social.merge_gap_s", 0.2),
            occupied=str_at(tree, "assay.social.occupied", "").strip(),
        ),
        cage=Cage(
            occupied_frac=f("cage.occupied_frac", 0.20),
            kp_conf=f("cage.kp_conf", 0.5),
            ear_conf=f("cage.ear_conf", 0.3),
            inside_frac=f("cage.inside_frac", 0.5),
            dark_rel=f("cage.dark_rel", 0.5),
            occupied_dark=f("cage.occupied_dark", 0.28),
            frames=usize_at(tree, "assay.cage.frames", 200),
        ),
        maze=Maze(
            bg_frames=usize_at(tree, "assay.maze.bg_frames", 200),
            axis_tol_deg=f("maze.axis_tol_deg", 10.0),
            wall_ratio=f("maze.wall_ratio", 1.5),
            paw_conf=f("maze.paw_conf", 0.5),
            head_dip_bl=f("maze.head_dip_bl", 0.1),
            clahe_clip=f("maze.clahe_clip", 2.0),
            clahe_tiles=usize_at(tree, "assay.maze.clahe_tiles", 8),
        ),
        openfield=OpenField(
            center_frac=f("openfield.center_frac", 0.5),
            dwell_s=f("openfield.dwell_s", 0.2),
            strict=bool_at(tree, "assay.openfield.strict", False),
        ),
        groom=Groom(
            speed_bl_s=f("groom.speed_bl_s", 0.25),
            compact=f("groom.compact", 0.8),
            motion=f("groom.motion", 0.08),
            paw_speed_bl_s=f("groom.paw_speed_bl_s", 0.5),
            paw_bl=f("groom.paw_bl", 0.25),
            nose_body_bl=f("groom.nose_body_bl", 0.3),
            window_s=f("groom.window_s", 1.0),
            min_bout_s=f("groom.min_bout_s", 1.5),
            merge_gap_s=f("groom.merge_gap_s", 0.5),
            min_motion_fps=f("groom.min_motion_fps", 15.0),
            type_paw_bl=f("groom.type_paw_bl", 0.2),
            type_sit_z_bl=f("groom.type_sit_z_bl", 0.3),
            type_body_compact=f("groom.type_body_compact", 0.6),
        ),
        rear=Rear(
            nose_z_bl=f("rear.nose_z_bl", 0.65),
            paw_bl=f("rear.paw_bl", 0.4),
            min_bout_s=f("rear.min_bout_s", 0.3),
            merge_gap_s=f("rear.merge_gap_s", 0.2),
        ),
        features=Features(
            speed_window_s=f("features.speed_window_s", 0.3),
            paw_window_s=f("features.paw_window_s", 0.1),
            walk_speed_pct=f("features.walk_speed_pct", 60.0),
            walk_nose_pct=f("features.walk_nose_pct", 50.0),
            max_fill_s=f("gap.max_fill_s", 0.5),
        ),
        motion=Motion(
            bg_diff=f("motion.bg_diff", 25.0),
            frame_diff=f("motion.frame_diff", 15.0),
            lag_s=f("motion.lag_s", 0.2),
            bg_frames=usize_at(tree, "assay.motion.bg_frames", 200),
        ),
        arena=Arena(
            rig=str_at(tree, "assay.arena.rig", experiment),
            width=f("arena.width", 1.0),
            top_view=str_at(tree, "assay.arena.top_view", ""),
            side_view=str_at(tree, "assay.arena.side_view", ""),
            model=(checkpoint_path(source, arena_model)
                   if isinstance(arena_model, str) and arena_model.strip() else None),
            model_sha256=arena_sha.strip() if isinstance(arena_sha, str) else None,
        ),
        zones=Zones(dwell_s=f("zones.dwell_s", 0.2)),
        cups=cups,
        learned=Learned(
            enabled=bool_at(tree, "assay.learned.enabled", True),
            model=Path(learned_model) if learned_model else None,
            export=bool_at(tree, "assay.learned.export", False),
        ),
    )


def defaults(experiment: str) -> AssayConfig:
    """``config::defaults``: every key at its default."""
    return read({}, experiment)
