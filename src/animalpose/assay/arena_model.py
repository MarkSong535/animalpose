"""Arena detectors: the arena of a video found by a trained network (port of
``rust/src/assay/arena_model.rs``; the network is trained by ``scripts/train_arena.py``).

The network is the pose network (:class:`animalpose.pose.model.PoseNet`) over the whole top-view
frame, one heatmap and offset per arena point. Its checkpoint (kind ``arena``) carries the arena
definition (:mod:`animalpose.arena`): the point names, the input size, and the floor and zones as
point references.

A video's arena is the per-point median over :data:`FRAMES` frames sampled across it. The result is
checked before it is trusted: each point found with confidence, the frames agreeing on it, the floor
a convex quadrilateral inside the image. A layout that fails a check is ``needs_review``, with the
reason. Open and closed maze arms are confirmed against the walls seen in the video.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from animalpose import arena as arenas
from animalpose.assay._compat import fmax_fold, seqsum
from animalpose.assay.arena import Layout, Zone
from animalpose.assay.config import Maze
from animalpose.assay.features import median

FRAMES = 16  # frames sampled across a video to find its arena
MIN_CONF = 0.3  # a point found with lower (median) confidence makes the layout needs_review
MAX_SPREAD = 0.02  # a point moving more than this share of the width between frames too


@dataclass
class ArenaDef:
    """The arena definition a model carries (``animalpose.arena.Arena.as_model_cfg``)."""

    name: str
    points: list[str]
    input_size: tuple[int, int]  # network input (width, height)
    floor: list
    zones: list[dict]
    experiment: str = ""

    @classmethod
    def from_cfg(cls, d: dict) -> ArenaDef:
        return cls(name=str(d["name"]), points=list(d["points"]), input_size=tuple(int(v) for v in d["input_size"]),
                   floor=list(d.get("floor") or []), zones=[dict(z) for z in d.get("zones") or []],
                   experiment=str(d.get("experiment") or ""))

    def check(self) -> None:
        n = len(self.points)
        if n < 3:
            raise ValueError(f"arena {self.name}: {n} points, at least 3 needed")
        if self.floor and len(self.floor) != 4:
            raise ValueError(f"arena {self.name}: the floor needs 4 points")
        if self.input_size[0] % 32 or self.input_size[1] % 32:
            raise ValueError(f"arena {self.name}: input {list(self.input_size)} is not a multiple of 32")
        for r in list(self.floor) + [r for z in self.zones for r in z["polygon"]]:
            if not all(1 <= i <= n for i in arenas.indices(r)):
                raise ValueError(f"arena {self.name}: {r!r} names a point outside 1..={n}")
        for z in self.zones:
            if len(z["polygon"]) < 3:
                raise ValueError(f"arena {self.name}: zone {z['name']} has under 3 points")

    def floor_points(self, pts) -> list:
        return [list(arenas.resolve(r, pts)) for r in self.floor]

    def zone_list(self, pts) -> list[Zone]:
        return [Zone(str(z["name"]), str(z["kind"]), [list(arenas.resolve(r, pts)) for r in z["polygon"]])
                for z in self.zones]


@dataclass
class Detection:
    """Each point's median position and confidence over the frames, and how far it moved."""

    points: list
    conf: list[float]
    spread: list[float]
    frames: int


class ArenaModel:
    """An arena detector checkpoint, loaded with the pose network it is."""

    def __init__(self, definition: ArenaDef, net, stride: int):
        self.definition = definition
        self.net = net
        self.stride = stride

    @classmethod
    def load(cls, path: Path) -> ArenaModel:
        from animalpose.train.arena import read_checkpoint
        from animalpose.train.checkpoint import build_model

        try:  # a .pt (the Python trainer) or a .safetensors (the Rust trainer)
            ckpt = read_checkpoint(path)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"cannot read {path}: {exc}") from exc
        kind = ckpt.get("kind")
        if kind != "arena":
            raise ValueError(f"{path} holds a {kind} network, not an arena detector")
        cfg = ckpt.get("model_cfg") or {}
        if "arena" not in cfg:
            raise ValueError(f"{path} carries no arena definition")
        try:
            definition = ArenaDef.from_cfg(cfg["arena"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"the arena definition in {path} is not valid") from exc
        definition.check()
        k = int(cfg.get("num_keypoints", 4))
        if len(definition.points) != k:
            raise ValueError(f"{path}: {len(definition.points)} arena points but {k} network outputs")
        if isinstance(cfg.get("backbone"), dict):  # the weights come from the checkpoint, not a download
            cfg = {**cfg, "backbone": {**cfg["backbone"], "pretrained": False}}
        net = build_model("arena", cfg)
        state = {key: v.float() if v.is_floating_point() else v for key, v in ckpt["state_dict"].items()}
        missing, unexpected = net.load_state_dict(state, strict=False)
        # The Rust trainer writes no BatchNorm num_batches_tracked counters (unused in eval).
        missing = [key for key in missing if not key.endswith("num_batches_tracked")]
        if missing or unexpected:
            raise ValueError(f"{path}: missing weights {missing[:5]}, unexpected {unexpected[:5]}")
        net = net.float().eval()
        return cls(definition, net, int(net.stride))

    def _input(self, frame: np.ndarray) -> np.ndarray:
        """The frame scaled to the input size as the trainer does (input pixel ``(x, y)`` samples frame
        ``(x·sx, y·sy)``, bilinear, in f32), grey in [0, 1]."""
        w, h = self.definition.input_size
        fh, fw = frame.shape
        sx, sy = fw / w, fh / h
        fy = np.minimum(np.arange(h) * sy, float(fh - 1))
        fx = np.minimum(np.arange(w) * sx, float(fw - 1))
        y0 = np.floor(fy).astype(np.int64)
        x0 = np.floor(fx).astype(np.int64)
        ty = (fy - np.floor(fy)).astype(np.float32)[:, None]
        tx = (fx - np.floor(fx)).astype(np.float32)[None, :]
        y1 = np.minimum(y0 + 1, fh - 1)
        x1 = np.minimum(x0 + 1, fw - 1)
        f = frame.astype(np.float32)
        one = np.float32(1.0)
        top = f[y0][:, x0] * (one - tx) + f[y0][:, x1] * tx
        bottom = f[y1][:, x0] * (one - tx) + f[y1][:, x1] * tx
        return (top * (one - ty) + bottom * ty) / np.float32(255.0)

    def locate(self, frame: np.ndarray) -> tuple[list, list[float]]:
        """The arena points in one grey frame (frame pixels) and their confidences."""
        import torch

        w, h = self.definition.input_size
        fh, fw = frame.shape
        if fw <= 1 or fh <= 1:
            raise ValueError("the frame is empty")
        sx, sy = fw / w, fh / h
        plane = self._input(frame)
        x = torch.from_numpy(np.repeat(plane[None, None], 3, axis=1).copy())
        with torch.no_grad():
            out = self.net(x)
        heat = out["heat"][0].float().numpy()  # (K, H, W)
        offset = out["offset"][0].float().numpy().reshape(heat.shape[0], 2, -1)
        k, gh, gw = heat.shape
        flat = heat.reshape(k, -1)
        idx = np.argmax(flat, axis=1)
        pts, conf = [], []
        for j in range(k):
            i = int(idx[j])
            px = (float(i % gw) + float(offset[j, 0, i])) * float(self.stride)
            py = (float(i // gw) + float(offset[j, 1, i])) * float(self.stride)
            pts.append([px * sx, py * sy])
            v = np.float32(flat[j, i])
            conf.append(float(np.float32(1.0) / (np.float32(1.0) + np.exp(-v))))
        return pts, conf

    def detect(self, frames: list[np.ndarray]) -> Detection:
        """The arena over several frames of one video."""
        if not frames:
            raise ValueError("no frames to find the arena in")
        found = [self.locate(f) for f in frames]
        k = len(self.definition.points)

        def med(v):
            m = median(np.array(v, np.float64))
            return math.nan if m is None else m

        det = Detection([], [], [], len(frames))
        for i in range(k):
            p = [med([f[0][i][0] for f in found]), med([f[0][i][1] for f in found])]
            det.points.append(p)
            det.conf.append(med([f[1][i] for f in found]))
            det.spread.append(med([float(np.hypot(f[0][i][0] - p[0], f[0][i][1] - p[1])) for f in found]))
        return det

    def layout(self, det: Detection, rig: str, background: np.ndarray, maze: Maze) -> Layout:
        """The layout of a detection: floor and zones from the definition, checked; open and closed
        arms confirmed against the walls in ``background``."""
        h, w = float(background.shape[0]), float(background.shape[1])
        doubts = []
        for i, name in enumerate(self.definition.points):
            if det.conf[i] < MIN_CONF:
                doubts.append(f"{name} found with confidence {det.conf[i]:.2f}")
            if det.spread[i] > MAX_SPREAD * w:
                doubts.append(f"{name} moves {det.spread[i]:.0f} px between frames")
            p = det.points[i]
            margin = 0.02 * w
            if not (-margin <= p[0] <= w + margin) or not (-margin <= p[1] <= h + margin):
                doubts.append(f"{name} is outside the image")
        floor = self.definition.floor_points(det.points)
        if len(floor) == 4 and not convex(floor, 0.02 * w * h):
            doubts.append("the floor is not a convex quadrilateral")
        zones = self.definition.zone_list(det.points)
        scores: dict[str, float] = {}
        note = confirm_arms(zones, background, maze, scores)
        if note is not None:
            doubts.append(note)
        return Layout(rig=rig, method=0, source="model", status="ok" if not doubts else "needs_review",
                      reason="; ".join(doubts), image_size=[background.shape[1], background.shape[0]], floor=floor,
                      zones=zones, wall_scores=scores,
                      finder=f"arena model {self.definition.name} ({det.frames} frames)")


def convex(q, min_area: float) -> bool:
    """A convex quadrilateral of at least ``min_area``."""
    crosses = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        crosses.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    area = 0.5 * abs(seqsum([q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4)]))
    return (all(c > 0.0 for c in crosses) or all(c < 0.0 for c in crosses)) and area >= min_area


def beside_score(img: np.ndarray, c, along, frm: float, to: float, w: float) -> float:
    """``beside_score``: how much the strips beside an arm look like the arm rather than the room,
    0..1 (about 1 beside a closed arm's walls, about 0 beside an open arm); NaN when a strip is
    empty. Strips: floor (within 0.35 widths of the axis), beside (0.1-0.6 widths past the edge),
    room (2-3 widths past the edge); score ``|beside - room| / (|beside - floor| + |beside - room|)``."""
    across = (-along[1], along[0])
    lo, hi = min(frm, to), max(frm, to)
    half = w / 2.0
    reach = max(abs(hi), abs(lo)) + half + 3.0 * w
    height, width = img.shape[:2]
    x0, x1 = int(max(np.floor(c[0] - reach), 0.0)), min(int(max(np.ceil(c[0] + reach), 0.0)), width)
    y0, y1 = int(max(np.floor(c[1] - reach), 0.0)), min(int(max(np.ceil(c[1] + reach), 0.0)), height)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    dx, dy = xs + 0.5 - c[0], ys + 0.5 - c[1]
    s = dx * along[0] + dy * along[1]
    r = np.abs(dx * across[0] + dy * across[1])
    inside = (s >= lo) & (s <= hi)
    grey = img[y0:y1, x0:x1].astype(np.float64)
    strips = [inside & (r < 0.35 * w),
              inside & (r >= half + 0.1 * w) & (r <= half + 0.6 * w) & ~(r < 0.35 * w),
              inside & (r >= half + 2.0 * w) & (r <= half + 3.0 * w) & ~(r < 0.35 * w)]
    if any(not m.any() for m in strips):
        return float("nan")
    floor, beside, room = (float(grey[m].sum()) / int(m.sum()) for m in strips)
    d_floor, d_room = abs(beside - floor), abs(beside - room)
    return d_room / (d_floor + d_room + 1e-9)


def confirm_arms(zones: list[Zone], background: np.ndarray, maze: Maze, scores: dict) -> str | None:
    """``confirm_arms``: open and closed arms checked against the walls in the video (beside a
    closed arm stand its walls, beside an open arm lies the room: :func:`beside_score`); swapped
    when the walls say so, a note when they do not tell."""
    from animalpose.assay.maze import blur5

    arms = [i for i, z in enumerate(zones) if z.kind in ("open_arm", "closed_arm")]
    center = next((z for z in zones if z.kind == "center"), None)
    if center is None:
        return None
    if not arms or not center.polygon:
        return None
    n = float(len(center.polygon))
    c = (seqsum([p[0] for p in center.polygon]) / n, seqsum([p[1] for p in center.polygon]) / n)
    blurred = blur5(background)
    opn, closed = [], []
    for i in arms:
        p = zones[i].polygon
        if len(p) != 4:
            return f"arm {zones[i].name} is not a quadrilateral; its kind is unchecked"
        end = ((p[1][0] + p[2][0]) / 2.0, (p[1][1] + p[2][1]) / 2.0)
        inner = ((p[0][0] + p[3][0]) / 2.0, (p[0][1] + p[3][1]) / 2.0)
        length = max(float(np.hypot(end[0] - c[0], end[1] - c[1])), 1e-9)
        along = ((end[0] - c[0]) / length, (end[1] - c[1]) / length)
        frm = (inner[0] - c[0]) * along[0] + (inner[1] - c[1]) * along[1]
        width = float(np.hypot(p[1][0] - p[2][0], p[1][1] - p[2][1]))
        s = beside_score(blurred, c, along, frm, length, width)
        scores[zones[i].name] = s
        (closed if zones[i].kind == "closed_arm" else opn).append(s)

    def mean(v):
        return seqsum(v) / max(len(v), 1)

    o, cl = mean(opn), mean(closed)
    evidence = fmax_fold([cl], o)
    if evidence != evidence or evidence <= 0.0 or o != o or cl != cl:
        return "no wall evidence along the arms; arms as defined"
    if cl >= maze.wall_ratio * o:
        return None
    if o >= maze.wall_ratio * cl:
        for i in arms:
            zones[i].kind = "closed_arm" if zones[i].kind == "open_arm" else "open_arm"
        return None
    return f"the walls do not tell open from closed arms (scores {cl:.2f} closed vs {o:.2f} open); arms as defined"
