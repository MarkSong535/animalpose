"""The rules, one module per behavior or location (port of ``rust/src/assay/modules.rs``). A module
reads the shared features and the arena, and adds columns to the per-frame table, behavior states
for the priority resolution, a location, and summary fields. New experiments reuse these or add a
module to :func:`create`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from animalpose.assay import camera as cam_ops
from animalpose.assay._compat import TAU, ascii_lower, fmt4, fmt_fixed, seqsum
from animalpose.assay.arena import Floor, Layout, box_uv, contains
from animalpose.assay.cage import convex_hull
from animalpose.assay.config import AssayConfig, Cup
from animalpose.assay.features import Features, Pose, angle, angle1, dist, median, window_median
from animalpose.assay.input import Input, Track2d
from animalpose.assay.temporal import (
    UNKNOWN,
    and_,
    bouts,
    clean,
    compare,
    dwell,
    dwell_label,
    frames,
    from_mask,
    hysteresis,
    not_,
    or_,
    totals,
)


@dataclass
class Context:
    """What every module reads."""

    input: Input
    cfg: AssayConfig
    pose: Pose
    features: Features
    layout: Layout | None = None
    learned: object | None = None  # learned.Learned, when the classifier ran
    _top: dict = field(default_factory=dict, repr=False)

    def n(self) -> int:
        return self.input.n_frames

    def fps(self) -> float:
        return self.input.fps

    def at(self, name: str) -> np.ndarray:
        """The pose's keypoint ``name`` over the frames, ``(n, 3)`` with NaN rows (``Context::at``)."""
        return self.pose.track(self.input.index(name))

    def top(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Keypoint ``name`` of the test animal in the top image ``(n, 2)`` and its confidence."""
        if name not in self._top:
            k = self.input.index(name)
            if self.input.top is None or k is None:
                self._top[name] = (np.full((self.n(), 2), np.nan), np.full(self.n(), np.nan))
            else:
                self._top[name] = self.input.top.dense(k, self.n())
        return self._top[name]


# MARK: Columns and outcomes


@dataclass
class Column:
    """One column of the per-frame table: ``bool`` (tri-state ``int8``), ``num`` (floats, with the
    frames that hold a value) or ``text`` (strings, ``None`` printed as ``unknown``)."""

    kind: str
    name: str
    values: object
    present: np.ndarray | None = None

    def cells(self) -> list[str]:
        if self.kind == "bool":
            return ["" if v == UNKNOWN else str(int(v)) for v in np.asarray(self.values).tolist()]
        if self.kind == "num":
            v = np.asarray(self.values, np.float64)
            present = ~np.isnan(v) if self.present is None else self.present
            return [fmt4(x) if p else "" for x, p in zip(v.tolist(), present.tolist())]
        return ["unknown" if v is None else v for v in self.values]


def bool_col(name: str, values) -> Column:
    return Column("bool", name, np.asarray(values, np.int8))


def num_col(name: str, values, present=None) -> Column:
    return Column("num", name, np.asarray(values, np.float64), None if present is None else np.asarray(present, bool))


def text_col(name: str, values) -> Column:
    return Column("text", name, list(values))


@dataclass
class Outcome:
    """What a module adds."""

    columns: list[Column] = field(default_factory=list)
    states: list[tuple[str, np.ndarray]] = field(default_factory=list)
    location: list | None = None
    summary: list[tuple[str, object]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def learned_state(ctx: Context, cls: str, cup: int | None, merge_gap_s: float, min_bout_s: float):
    """``learned_state``: the learned classifier's frames of ``cls`` (at cup ``cup`` only), cleaned
    like a rule's; ``None`` when the classifier did not run."""
    lr = ctx.learned
    if lr is None:
        return None
    raw = np.full(ctx.n(), UNKNOWN, np.int8)
    for t in range(ctx.n()):
        c = lr.label[t]
        if c is not None:
            raw[t] = int(c == cls and (cup is None or lr.cup[t] == cup))
    return clean(raw, ctx.fps(), merge_gap_s, min_bout_s)


def state_summary(name: str, states: np.ndarray, fps: float) -> list[tuple[str, object]]:
    t = totals(states, fps)
    return [(f"{name}_s", t.seconds), (f"{name}_bouts", t.bouts), (f"{name}_latency_s", t.latency)]


def label_summary(labels: list, fps: float) -> dict[str, list]:
    """``label_summary``: per label (sorted), its seconds, entries and first entry (s)."""
    out: dict[str, list] = {}
    prev = None
    for t, lab in enumerate(labels):
        if lab is None:
            prev = None
            continue
        e = out.setdefault(lab, [0.0, 0, None])
        e[0] += 1.0 / fps
        if prev != lab:
            e[1] += 1
            if e[2] is None:
                e[2] = t / fps
        prev = lab
    return dict(sorted(out.items()))


# MARK: Floor positions


class OnFloor:
    """Positions on the floor (``OnFloor``): ``(u, v)`` in ``[0, 1]²`` from the 3D points (box units;
    ``floor`` is ``None``) or from the top view through a floor homography, plus the body length and
    wall distances in the floor's metric units."""

    def __init__(self, ctx: Context, floor: Floor | None):
        self.ctx = ctx
        self.floor = floor
        self.size = (1.0, ctx.cfg.arena.width) if floor is None else floor.size
        self._uv: dict[str, np.ndarray] = {}
        if floor is None:
            self.bl = ctx.features.bl
        else:
            a, b = self.metric(self.uv("nose")), self.metric(self.uv("tail_base"))
            d = np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])
            ok = ~np.isnan(self.uv("nose")[:, 0]) & ~np.isnan(self.uv("tail_base")[:, 0])
            m = median(d[ok])
            self.bl = math.nan if m is None else m

    def uv(self, name: str) -> np.ndarray:
        """``(n, 2)`` floor position of keypoint ``name``, NaN rows where unseen."""
        if name not in self._uv:
            if self.floor is None:
                p = self.ctx.at(name)
                out = np.stack([p[:, 0] + 0.5, p[:, 1] / self.ctx.cfg.arena.width + 0.5], -1)
            else:
                p, _ = self.ctx.top(name)
                out = self.floor.uv(p)
                out[np.isnan(p[:, 0])] = np.nan
            self._uv[name] = out
        return self._uv[name]

    def metric(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64)
        return np.stack([p[..., 0] * self.size[0], p[..., 1] * self.size[1]], -1)

    def at(self, name: str) -> np.ndarray:
        return self.metric(self.uv(name))

    def wall_bl(self, p: np.ndarray) -> np.ndarray:
        """Distance from floor ``(u, v)`` points to the nearest wall, in body lengths."""
        m = self.metric(p)
        out = np.full(m.shape[:-1], np.inf)
        for v in (m[..., 0], self.size[0] - m[..., 0], m[..., 1], self.size[1] - m[..., 1]):
            out = np.fmin(out, v)
        return out / self.bl


def floor_of(ctx: Context, what: str) -> Floor | None:
    """``floor_of``: ``None`` when the 3D points are used (box units), else a homography from the
    calibrated top camera or from the layout's floor corners."""
    width = ctx.cfg.arena.width
    if ctx.pose.dims3:
        return None
    if ctx.input.rig is not None:
        heights = np.zeros(0)
        if ctx.input.world is not None:
            spine = ctx.input.index("spine_mid") or 0
            z = ctx.input.world[spine::max(ctx.input.kpts(), 1), 2]
            heights = z[np.isfinite(z)]
        m = median(heights)
        return Floor.from_camera(ctx.input.rig.top, width, 0.0 if m is None else m)
    if ctx.layout is not None and len(ctx.layout.floor) == 4:
        return Floor.from_corners(ctx.layout.floor)
    raise ValueError(f"{what} needs a camera model or a floor in the layout")


def d2(a: np.ndarray, b) -> np.ndarray:
    """Planar distance."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return np.hypot(a[..., 0] - b[..., 0], a[..., 1] - b[..., 1])


# MARK: Modules


class Module:
    name = ""
    layout = None  # floor, plus_maze or zones: the layout this module needs found

    def needs_layout(self) -> str | None:
        return self.layout

    def run(self, ctx: Context) -> Outcome:
        raise NotImplementedError


class OpenField(Module):
    """``center`` (the middle ``openfield.center_frac`` of the floor) or ``periphery``."""

    name = "open_field"
    layout = "floor"

    def run(self, ctx: Context) -> Outcome:
        cfg = ctx.cfg.openfield
        notes = []
        floor = floor_of(ctx, "the open field")
        if floor is not None:
            notes.append("open field: positions from the top view (no valid 3D)")
        on = OnFloor(ctx, floor)
        lo, hi = 0.5 - cfg.center_frac / 2.0, 0.5 + cfg.center_frac / 2.0

        def inside(p):
            return (lo <= p[:, 0]) & (p[:, 0] <= hi) & (lo <= p[:, 1]) & (p[:, 1] <= hi)

        spine = on.uv("spine_mid")
        seen = ~np.isnan(spine[:, 0])
        raw = from_mask(inside(spine), seen)
        if cfg.strict:
            head = on.uv("head_center")
            raw = np.where(seen, and_(raw, from_mask(inside(head), ~np.isnan(head[:, 0]))), UNKNOWN).astype(np.int8)
        center = dwell(raw, frames(cfg.dwell_s, ctx.fps()))
        zone = [None if c == UNKNOWN else ("center" if c == 1 else "periphery") for c in center.tolist()]
        wall = on.wall_bl(spine)
        m = on.metric(spine)
        step = np.hypot(m[1:, 0] - m[:-1, 0], m[1:, 1] - m[:-1, 1]) / on.bl
        ok = seen[1:] & seen[:-1] & (center[1:] != UNKNOWN)
        d_center = seqsum(step[ok & (center[1:] == 1)])
        d_periphery = seqsum(step[ok & (center[1:] == 0)])
        t = totals(center, ctx.fps())
        walls = wall[seen]
        return Outcome(
            columns=[text_col("zone", zone), num_col("u", spine[:, 0], seen), num_col("v", spine[:, 1], seen),
                     num_col("wall_dist_BL", wall, seen)],
            location=zone,
            summary=[("center_s", t.seconds), ("center_entries", t.bouts), ("center_latency_s", t.latency),
                     ("distance_center_BL", d_center), ("distance_periphery_BL", d_periphery),
                     ("mean_wall_dist_BL", seqsum(walls) / len(walls) if len(walls) else None)],
            notes=notes,
        )


class PlusMaze(Module):
    """``open_arm`` / ``closed_arm`` / ``center``, with the four-paw entry rule and head dips."""

    name = "plus_maze"
    layout = "plus_maze"

    def run(self, ctx: Context) -> Outcome:
        cfg = ctx.cfg.maze
        layout = ctx.layout
        if layout is None:
            raise ValueError("the plus maze has no zones")
        if layout.status != "ok":
            raise ValueError(f"the plus maze zones need a review ({layout.reason}); edit zones/{layout.rig}.json "
                             "and set \"source\": \"manual\"")
        n = ctx.n()
        fps = ctx.fps()
        nose, _ = ctx.top("nose")
        tail, _ = ctx.top("tail_base")
        spine, _ = ctx.top("spine_mid")
        ok = ~np.isnan(nose[:, 0]) & ~np.isnan(tail[:, 0])
        bl = median(np.hypot(nose[ok, 0] - tail[ok, 0], nose[ok, 1] - tail[ok, 1]))
        bl = math.nan if bl is None else bl
        arms = [z for z in layout.zones if z.kind.endswith("_arm")]
        center = next((z for z in layout.zones if z.kind == "center"), None)
        paws = [ctx.top(p) for p in ("left_front_paw", "right_front_paw", "left_hind_paw", "right_hind_paw")]
        confident = np.ones(n, bool)
        for p, c in paws:
            with np.errstate(invalid="ignore"):
                confident &= ~np.isnan(p[:, 0]) & (c >= cfg.paw_conf)
        by_paws = np.full(n, -1, np.int64)
        by_body = np.full(n, -1, np.int64)
        both = ~np.isnan(spine[:, 0]) & ~np.isnan(tail[:, 0])
        for i in range(len(arms) - 1, -1, -1):
            poly = arms[i].polygon
            all_paws = np.ones(n, bool)
            for p, _ in paws:
                all_paws &= contains(poly, p)
            by_paws[all_paws] = i
            by_body[both & contains(poly, spine) & contains(poly, tail)] = i
        in_center = (~np.isnan(spine[:, 0]) & contains(center.polygon, spine)) if center is not None \
            else np.zeros(n, bool)
        zone_raw: list = []
        prev = None
        for t in range(n):
            i = by_paws[t] if confident[t] else by_body[t]
            found = arms[i].name if i >= 0 else ("center" if in_center[t] else None)
            now = found if found is not None else prev
            prev = now
            zone_raw.append(now)

        def kind_of(name):
            return next((z.kind for z in layout.zones if z.name == name), None)

        kinds = {name: kind_of(name) for name in set(z for z in zone_raw if z is not None)}
        zone = [None if z is None else kinds[z] for z in zone_raw]
        head_dip = np.zeros(n, np.int8)
        for t in range(n):
            if zone[t] != "open_arm":
                continue
            if np.isnan(nose[t, 0]):
                head_dip[t] = UNKNOWN
            else:
                head_dip[t] = int(layout.outside_by((float(nose[t, 0]), float(nose[t, 1]))) > cfg.head_dip_bl * bl)
        per_kind = label_summary(zone, fps)
        per_arm = label_summary(zone_raw, fps)

        def get(k):
            return per_kind.get(k, [0.0, 0, None])

        def entries(kind):
            return sum(v[1] for name, v in per_arm.items() if kind_of(name) == kind)

        opn, closed = get("open_arm"), get("closed_arm")
        open_in, closed_in = entries("open_arm"), entries("closed_arm")
        okd = ~np.isnan(spine[1:, 0]) & ~np.isnan(spine[:-1, 0])
        steps = np.hypot(spine[:-1, 0] - spine[1:, 0], spine[:-1, 1] - spine[1:, 1]) / bl
        distance = seqsum(steps[okd])

        def share(a, b):
            return 100.0 * a / (a + b) if a + b > 0.0 else None

        return Outcome(
            columns=[text_col("zone", zone), text_col("zone_raw", zone_raw), bool_col("head_dip", head_dip)],
            location=zone,
            summary=[("open_arm_s", opn[0]), ("closed_arm_s", closed[0]), ("center_s", get("center")[0]),
                     ("open_arm_entries", open_in), ("closed_arm_entries", closed_in),
                     ("open_time_pct", share(opn[0], closed[0])),
                     ("open_entries_pct", share(float(open_in), float(closed_in))),
                     ("open_arm_latency_s", opn[2]), ("head_dips", len(bouts(head_dip))), ("distance_BL", distance)],
        )


class Zones(Module):
    """Where the animal is in the setup's arena: the named zone its body is in (``zone``, kept for
    ``zones.dwell_s`` before it changes) and, with a floor, ``floor_u``, ``floor_v`` and
    ``floor_wall_BL``. Without an arena it adds nothing and says so."""

    name = "zones"
    layout = "zones"

    def run(self, ctx: Context) -> Outcome:
        layout = ctx.layout
        if layout is None:
            return Outcome(notes=["zones: no arena for this setup (add an arena detector to the profile, or a zones "
                                  "file)"])
        out = Outcome()
        if layout.zones:
            spine, _ = ctx.top("spine_mid")
            idx = layout.zone_index(spine)
            raw = [None if math.isnan(spine[t, 0]) else (layout.zones[idx[t]].name if idx[t] >= 0 else "outside")
                   for t in range(ctx.n())]
            zone = dwell_label(raw, frames(ctx.cfg.zones.dwell_s, ctx.fps()))
            for name, (s, entries, latency) in label_summary(zone, ctx.fps()).items():
                out.summary += [(f"{name}_s", s), (f"{name}_entries", entries), (f"{name}_latency_s", latency)]
            out.columns.append(text_col("zone", zone))
            out.location = zone
        if len(layout.floor) == 4:
            try:
                floor = Floor.from_corners(layout.floor)
            except ValueError as err:
                out.notes.append(f"zones: no floor positions ({err})")
            else:
                on = OnFloor(ctx, floor)
                spine = on.uv("spine_mid")
                seen = ~np.isnan(spine[:, 0])
                out.columns += [num_col("floor_u", spine[:, 0], seen), num_col("floor_v", spine[:, 1], seen),
                                num_col("floor_wall_BL", on.wall_bl(spine), seen)]
        return out


class Grooming(Module):
    """The grooming gates of section 9.1 over a centred window, then bouts and grooming type."""

    name = "grooming"

    def run(self, ctx: Context) -> Outcome:
        g = ctx.cfg.groom
        f = ctx.features
        n = ctx.n()
        fps = ctx.fps()
        half = frames(g.window_s, fps) // 2

        def med(v):
            return window_median(v, half)

        use_motion = fps >= g.min_motion_fps
        have_motion = bool((~np.isnan(f.motion)).any())
        notes = []
        if not use_motion:
            notes.append(f"grooming: {fps:.0f} fps is too slow for stroke motion; only the posture gates apply")
        elif not have_motion:
            notes.append("grooming: no motion inside the outline (video not at hand); paw speed only")
        if not ctx.pose.dims3:
            notes.append("grooming: 2D, the not-rearing gate uses no height")
        yes = np.ones(n, np.int8)
        still = compare(med(f.speed), lambda s: s < g.speed_bl_s)
        hunched = compare(med(f.compact), lambda c: c < g.compact)
        paws_moving = compare(med(f.paw_speed), lambda s: s > g.paw_speed_bl_s)
        if use_motion and have_motion:
            moving = or_(compare(med(f.motion), lambda m: m > g.motion), paws_moving)
        elif use_motion:
            moving = paws_moving
        else:
            moving = yes
        touching = or_(compare(med(f.paw_d), lambda d: d <= g.paw_bl),
                       or_(compare(med(f.nose_body), lambda d: d <= g.nose_body_bl),
                           compare(med(f.nose_tail), lambda d: d <= g.nose_body_bl)))
        if ctx.pose.dims3:
            rearing = and_(compare(med(f.nose_z), lambda z: z >= ctx.cfg.rear.nose_z_bl),
                           compare(med(f.paw_d), lambda d: d > ctx.cfg.rear.paw_bl))
            not_rearing = not_(rearing)
        else:
            not_rearing = yes
        raw = still
        for s in (hunched, moving, touching, not_rearing):
            raw = and_(raw, s)
        rule = clean(raw, fps, g.merge_gap_s, g.min_bout_s)
        learned = learned_state(ctx, "grooming", None, g.merge_gap_s, g.min_bout_s)
        grooming = rule.copy() if learned is None else learned
        nose = ctx.at("nose")
        both = np.ones(n, bool)
        for p in ("left_front_paw", "right_front_paw"):
            d = dist(ctx.at(p), nose) / f.bl
            with np.errstate(invalid="ignore"):
                both &= ~np.isnan(d) & (d <= g.type_paw_bl)
        with np.errstate(invalid="ignore"):
            paws_at_nose = both & (np.isnan(f.nose_z) | (f.nose_z >= g.type_sit_z_bl))
            head = (f.paw_ear <= g.type_paw_bl) & (f.paw_d_rate < 0.0)
            body = (f.nose_body <= g.nose_body_bl) & (f.compact < g.type_body_compact)
            tail = f.nose_tail <= g.nose_body_bl
        kind = []
        for t in range(n):
            if grooming[t] != 1:
                kind.append("")
            elif paws_at_nose[t]:
                kind.append("paw_face")
            elif head[t]:
                kind.append("head")
            elif body[t]:
                kind.append("body")
            elif tail[t]:
                kind.append("tail_genital")
            else:
                kind.append("unclassified")
        summary = state_summary("grooming", grooming, fps)
        for name, (s, _, _) in label_summary(kind, fps).items():
            if name:
                summary.append((f"groom_{name}_s", s))
        notes.append("grooming: from the learned classifier; the posture rule is grooming_rule" if learned is not None
                     else "grooming: no trained classifier; grooming = grooming_rule")
        return Outcome(
            columns=[bool_col("grooming_rule", rule), bool_col("grooming", grooming), text_col("groom_type", kind)],
            states=[("grooming", grooming)],
            summary=summary,
            notes=notes,
        )


class Rearing(Module):
    """Nose high with the front paws away from the face (on the wall); 3D only."""

    name = "rearing"

    def run(self, ctx: Context) -> Outcome:
        if not ctx.pose.dims3:
            return Outcome(notes=["rearing: needs 3D, not scored"])
        r = ctx.cfg.rear
        f = ctx.features
        raw = and_(compare(f.nose_z, lambda z: z >= r.nose_z_bl), compare(f.paw_d, lambda d: d > r.paw_bl))
        rearing = clean(raw, ctx.fps(), r.merge_gap_s, r.min_bout_s)
        return Outcome(columns=[bool_col("rearing", rearing)], summary=state_summary("rearing", rearing, ctx.fps()),
                       states=[("rearing", rearing)])


# MARK: Three-chamber contact


def cup_outline(cam, cup: Cup) -> list:
    """The side image outline of a cup: the convex hull of its rim and base circles."""
    pts = []
    for i in range(48):
        a = i / 48.0 * TAU
        for z in (0.0, cup.height):
            pts.append([cup.center[0] + cup.radius * math.cos(a), cup.center[1] + cup.radius * math.sin(a), z])
    return convex_hull([tuple(p) for p in cam_ops.project(cam, np.array(pts))])


def on_cup(cam, px, cup: Cup, towards):
    """``on_cup``: the 3D point a side-camera pixel shows on the cup's wire, the crossing nearer
    ``towards``; a ray that misses the wire lands on the vertical plane through the axis facing the
    camera, and the flag says so."""
    xn = cam_ops.undistort_point(cam, px)
    o = cam_ops.center(cam)
    d = cam_ops.ray(cam, xn)
    ox, oy = o[0] - cup.center[0], o[1] - cup.center[1]
    a = d[0] * d[0] + d[1] * d[1]
    b = 2.0 * (ox * d[0] + oy * d[1])
    c = ox * ox + oy * oy - cup.radius * cup.radius
    disc = b * b - 4.0 * a * c

    def at(s):
        return (o[0] + s * d[0], o[1] + s * d[1], o[2] + s * d[2])

    if a > 0.0 and disc >= 0.0:
        best = None
        for s in ((-b - math.sqrt(disc)) / (2.0 * a), (-b + math.sqrt(disc)) / (2.0 * a)):
            if not s > 0.0:
                continue
            p = at(s)
            if not (0.0 <= p[2] <= cup.height):
                continue
            dp = _dist3(p, towards)
            if best is None or dp < best[0]:
                best = (dp, p)
        if best is not None:
            return best[1], True
    nrm = (o[0] - cup.center[0], o[1] - cup.center[1])
    denom = nrm[0] * d[0] + nrm[1] * d[1]
    if abs(denom) < 1e-12:
        return None
    s = -(ox * nrm[0] + oy * nrm[1]) / denom
    return (at(s), False) if s > 0.0 else None


def _dist3(a, b) -> float:
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


class Contact(Module):
    """Both animals facing each other with their noses within ``contact.dist_bl``, per cup."""

    name = "contact"

    def run(self, ctx: Context) -> Outcome:
        cfg = ctx.cfg
        side = ctx.input.rig.side if ctx.input.rig is not None else None
        if side is None or not ctx.pose.dims3 or not cfg.cups:
            return Outcome(notes=["contact: needs 3D, a side view and the cups (assay.cups); not scored"])
        n, fps = ctx.n(), ctx.fps()
        idx = ctx.input.index
        nose, le, re, spine = idx("nose"), idx("left_ear"), idx("right_ear"), idx("spine_mid")
        if None in (nose, le, re, spine):
            raise ValueError("contact needs nose, ears and spine_mid keypoints")
        out = Outcome()
        any_ = np.zeros(n, np.int8)
        nose_track = ctx.at("nose")
        head = ctx.features.head
        for cup in cfg.cups:
            outline = cup_outline(side, cup)
            mine: list[Track2d] = []
            for tr in ctx.input.side_others:
                p = tr.row_points(spine)
                p = p[~np.isnan(p[:, 0])]
                if len(p) and int(contains(outline, p).sum()) >= cfg.cage.inside_frac * len(p):
                    mine.append(tr)
            seen = np.zeros(n, bool)
            dense = []
            for tr in mine:
                pn, cn = tr.dense(nose, n)
                ps, _ = tr.dense(spine, n)
                pl, cl = tr.dense(le, n)
                pr, cr = tr.dense(re, n)
                seen |= ~np.isnan(pn[:, 0]) | ~np.isnan(ps[:, 0])
                dense.append((pn, cn, pl, cl, pr, cr))
            occupied = n > 0 and int(seen.sum()) >= cfg.cage.occupied_frac * n
            name = cup.name
            caged = np.full((n, 3), np.nan)
            test_faces = np.full(n, UNKNOWN, np.int8)
            cage_faces = np.full(n, UNKNOWN, np.int8)
            gap = np.full(n, np.nan)
            facing_dist = np.full(n, np.nan)
            for t in range(n):
                if not occupied:
                    facing_dist[t] = math.inf
                    continue
                if np.isnan(nose_track[t, 0]):
                    continue
                nt = tuple(float(v) for v in nose_track[t])
                best = None
                for pn, cn, pl, cl, pr, cr in dense:
                    if np.isnan(pn[t, 0]) or np.isnan(pl[t, 0]) or np.isnan(pr[t, 0]):
                        continue
                    if cn[t] >= cfg.cage.kp_conf and cl[t] >= cfg.cage.ear_conf and cr[t] >= cfg.cage.ear_conf:
                        if best is None or cn[t] >= best[1]:
                            best = (pn[t], cn[t], pl[t], pr[t])
                if best is None:
                    continue
                pc, _, lft, rgt = best
                hit = on_cup(side, (float(pc[0]), float(pc[1])), cup, nt)
                if hit is None:
                    continue
                nc, on_wire = hit
                caged[t] = nc
                tf = None
                if not np.isnan(head[t, 0]):
                    a = angle1((head[t, 0], head[t, 1], 0.0), (nc[0] - nt[0], nc[1] - nt[1], 0.0))
                    tf = None if a is None else a < cfg.contact.facing_deg
                ptn = cam_ops.project1(side, nt)
                head_c = (pc[0] - (lft[0] + rgt[0]) / 2.0, pc[1] - (lft[1] + rgt[1]) / 2.0, 0.0)
                same_side = ((nc[0] - cup.center[0]) * (nt[0] - cup.center[0])
                             + (nc[1] - cup.center[1]) * (nt[1] - cup.center[1])) > 0.0
                a = angle1(head_c, (ptn[0] - pc[0], ptn[1] - pc[1], 0.0))
                cf = None if a is None else (a < cfg.contact.facing_deg and same_side)
                test_faces[t] = UNKNOWN if tf is None else int(tf)
                cage_faces[t] = UNKNOWN if cf is None else int(cf)
                d = _dist3(nt, nc) / ctx.features.bl
                gap[t] = d
                if tf is False or cf is False:
                    both = 0
                elif tf is True and cf is True:
                    both = 1
                else:
                    both = UNKNOWN
                if both == UNKNOWN:
                    facing_dist[t] = math.nan
                elif both == 1 and on_wire:
                    facing_dist[t] = d
                else:
                    facing_dist[t] = math.inf

            def contact_at(enter):
                return clean(hysteresis(facing_dist, enter, enter * cfg.contact.exit_factor), fps,
                             cfg.contact.merge_gap_s, cfg.contact.min_bout_s)

            contact = contact_at(cfg.contact.dist_bl)
            any_ = or_(any_, contact)
            out.columns += [
                bool_col(f"cup_{name}_occupied", np.full(n, int(occupied), np.int8)),
                num_col(f"caged_{name}_x", caged[:, 0]), num_col(f"caged_{name}_y", caged[:, 1]),
                num_col(f"caged_{name}_z", caged[:, 2]),
                bool_col(f"test_faces_{name}", test_faces), bool_col(f"caged_faces_{name}", cage_faces),
                num_col(f"nose_nose_{name}_BL", gap), bool_col(f"mutual_contact_{name}", contact),
            ]
            out.summary.append((f"cup_{name}", "occupied" if occupied else "empty"))
            out.summary += state_summary(f"mutual_contact_{name}", contact, fps)
            for s in cfg.contact.sensitivity_bl:
                out.summary.append((f"contact_{name}_at_{fmt_fixed(s, 2)}BL_s", totals(contact_at(s), fps).seconds))
        out.summary += state_summary("mutual_contact", any_, fps)
        out.states.append(("mutual_contact", any_))
        return out


# MARK: Three-chamber social investigation


def cup_occupancy(ctx: Context, on: OnFloor) -> tuple[list, list[str]]:
    """``cup_occupancy``: whether each cup holds an animal — named in ``assay.social.occupied``, seen
    from the side (:mod:`animalpose.assay.cage`), or a top-view track that stays under the cup;
    ``None`` when nothing tells. Also the notes for the reader."""
    cfg = ctx.cfg
    n = ctx.n()
    width = cfg.arena.width
    notes = []
    others_floor = on.floor
    if others_floor is None and ctx.input.rig is not None:
        try:
            others_floor = Floor.from_camera(ctx.input.rig.top, width, 0.0)
        except ValueError:
            others_floor = None
    body = [i for i in (ctx.input.index(nm) for nm in ("spine_mid", "neck", "spine_lower", "nose", "tail_base"))
            if i is not None]

    def other_rows(tr: Track2d) -> np.ndarray:
        """``other_at`` over the track's rows: the first body point seen, on the floor (metric)."""
        p = np.full((tr.rows, 2), np.nan)
        for i in reversed(body):
            q = tr.row_points(i)
            ok = ~np.isnan(q[:, 0])
            p[ok] = q[ok]
        out = on.metric(others_floor.uv(p))
        out[np.isnan(p[:, 0])] = np.nan
        return out

    wanted = [s.strip() for s in cfg.social.occupied.split(",") if s.strip()]
    none = any(ascii_lower(w) == "none" for w in wanted)
    for w in wanted:
        if ascii_lower(w) != "none" and not any(ascii_lower(c.name) == ascii_lower(w) for c in cfg.cups):
            notes.append(f"social: assay.social.occupied names {w}, which is not a cup")
    if not wanted and ctx.input.cups is None and not ctx.input.top_others:
        notes.append("social: no animal tracked under the cups (set assay.social.occupied); sociability index not "
                     "computed")
    occupancy = []
    rows = None
    for ci, cup in enumerate(cfg.cups):
        if wanted:
            occupancy.append(not none and any(ascii_lower(cup.name) == ascii_lower(w) for w in wanted))
            continue
        if ctx.input.cups is not None and ci < len(ctx.input.cups):
            occupancy.append(bool(ctx.input.cups[ci].occupied))
            continue
        if not ctx.input.top_others or others_floor is None:
            occupancy.append(None)
            continue
        if rows is None:
            rows = [other_rows(tr) for tr in ctx.input.top_others]
        c = on.metric(np.array(box_uv(cup.center, width)))
        r = cup.radius * on.size[0]
        seen = np.zeros(n, bool)
        for tr, p in zip(ctx.input.top_others, rows):
            ok = ~np.isnan(p[:, 0])
            if not ok.any():
                continue
            if int((d2(p[ok], c) <= r * 1.25).sum()) >= cfg.cage.inside_frac * int(ok.sum()):
                frames_ = tr.first + np.flatnonzero(ok)
                frames_ = frames_[(frames_ >= 0) & (frames_ < n)]
                seen[frames_] = True
        occupancy.append(n > 0 and int(seen.sum()) >= cfg.cage.occupied_frac * n)
    return occupancy, notes


class Social(Module):
    """The test animal investigating a cup: its nose within ``social.dist_bl`` of the cup's wire, its
    head turned to the cup, and not standing on it."""

    name = "social"
    layout = "floor"

    def run(self, ctx: Context) -> Outcome:
        cfg = ctx.cfg
        sc = cfg.social
        if not cfg.cups:
            return Outcome(notes=["social: needs the cups (assay.cups); not scored"])
        n, fps = ctx.n(), ctx.fps()
        width = cfg.arena.width
        on = OnFloor(ctx, floor_of(ctx, "social"))
        occupancy, notes = cup_occupancy(ctx, on)
        if ctx.learned is not None:
            notes.append("social: from the learned classifier, at the cup nearest the nose; the distance rule is "
                         "social_rule_*")
        out = Outcome(notes=notes)
        any_ = np.zeros(n, np.int8)
        seconds = []
        nose, head, spine = on.at("nose"), on.at("head_center"), on.at("spine_mid")
        has_nose, has_head, has_spine = ~np.isnan(nose[:, 0]), ~np.isnan(head[:, 0]), ~np.isnan(spine[:, 0])
        for ci, cup in enumerate(cfg.cups):
            name = cup.name
            c = on.metric(np.array(box_uv(cup.center, width)))
            r = cup.radius * on.size[0]
            occupied = occupancy[ci]
            g = (d2(nose, c) - r) / on.bl
            gap = np.where(has_nose, g, np.nan)
            zero = np.zeros(n)
            a = angle(np.stack([nose[:, 0] - head[:, 0], nose[:, 1] - head[:, 1], zero], -1),
                      np.stack([c[0] - nose[:, 0], c[1] - nose[:, 1], zero], -1))
            with np.errstate(invalid="ignore"):
                faces = np.where(g <= 0.0, 1, np.where(has_head & ~np.isnan(a), (a < sc.facing_deg).astype(np.int8),
                                                       UNKNOWN)).astype(np.int8)
                on_top = np.where(has_spine, (d2(spine, c) < r).astype(np.int8), UNKNOWN)
            faces[~has_nose] = UNKNOWN
            value = np.where((on_top == 1) | (faces == 0), math.inf, np.where(faces == 1, np.fmax(g, 0.0), np.nan))
            value[~has_nose] = np.nan
            if occupied is False:
                rule = np.zeros(n, np.int8)
            else:
                rule = clean(hysteresis(value, sc.dist_bl, sc.dist_bl * sc.exit_factor), fps, sc.merge_gap_s,
                             sc.min_bout_s)
            learned = learned_state(ctx, "social", ci, sc.merge_gap_s, sc.min_bout_s)
            if occupied is False:
                social = np.zeros(n, np.int8)
            elif learned is not None:
                social = learned
            else:
                social = rule.copy()
            any_ = or_(any_, social)
            seconds.append((occupied, totals(social, fps).seconds))
            out.columns += [num_col(f"nose_cup_{name}_BL", gap, has_nose), bool_col(f"faces_cup_{name}", faces),
                            bool_col(f"social_rule_{name}", rule), bool_col(f"social_{name}", social)]
            out.summary.append((f"social_cup_{name}",
                                {True: "occupied", False: "empty", None: "unknown"}[occupied]))
            out.summary += state_summary(f"social_{name}", social, fps)
        out.summary += state_summary("social", any_, fps)
        if not cfg.social.occupied and ctx.input.cups is None and len(seconds) > 1 \
                and all(s[0] is True for s in seconds):
            out.notes.append("social: every cup shows an animal; a dark empty cup can look like one from above, so "
                             "if a cup is empty, set assay.social.occupied")
        occ = [s[1] for s in seconds if s[0] is True]
        emp = [s[1] for s in seconds if s[0] is False]
        index = (occ[0] - emp[0]) / (occ[0] + emp[0]) if len(occ) == 1 and len(emp) == 1 and occ[0] + emp[0] > 0.0 \
            else None
        out.summary.append(("sociability_index", index))
        out.states.append(("social", any_))
        return out


MODULES = {"open_field": OpenField, "plus_maze": PlusMaze, "contact": Contact, "social": Social,
           "grooming": Grooming, "rearing": Rearing, "zones": Zones}


def create(name: str) -> Module | None:
    """The module called ``name``."""
    cls = MODULES.get(name)
    return None if cls is None else cls()
