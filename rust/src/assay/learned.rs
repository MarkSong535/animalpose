//! The learned classifier of the test animal in the three-chamber box: `social` (investigating a
//! cup that holds an animal), `grooming`, or `nothing`. Per-frame signals of the pose and of the
//! cups are summarised over a centred window (`assay.learned.window_s`), and a small model
//! trained on side-view-checked clips scores each frame.
//!
//! The model is a JSON file (`assay.learned.model`, or the one built in): gradient-boosted
//! regression trees, one sum per class, turned into probabilities by a softmax. A tree splits on
//! one window feature; a missing value (NaN) takes the tree's `missing` branch.

use std::path::Path;

use anyhow::{bail, Context as _, Result};
use serde::{Deserialize, Serialize};

use super::arena::{box_uv, Floor, Polygon, Pt};
use super::features::{angle, derivative, median, norm, percentile};
use super::modules::{cup_occupancy, cup_outline, d2, floor_of, Context, OnFloor};
use super::temporal::frames;
use crate::multiview::camera::Camera;

/// The built-in model for the three-chamber box.
pub const BUILT_IN: &str = include_str!("learned_three_chamber.json");

/// Per-frame signals, in the order of [`SIGNALS`].
pub const SIGNALS: [&str; 34] = [
    "speed",
    "compact",
    "nose_z",
    "paw_d",
    "paw_speed",
    "nose_body",
    "nose_tail",
    "paw_ear",
    "head_speed",
    "gap_occ",
    "ang_occ",
    "on_occ",
    "gap_any",
    "ang_any",
    "caged_d",
    "caged_nose_d",
    "side_caged_d",
    "side_caged_nose_d",
    "side_head_speed",
    "side_head_up",
    "side_nose_in_cup",
    "body_path_02",
    "body_path_06",
    "body_path_10",
    "body_disp_10",
    "nose_path_02",
    "nose_path_06",
    "nose_path_10",
    "head_path_06",
    "straight_10",
    "turn_06",
    "gap_rate_06",
    "nose_vz_06",
    "nose_seen",
];

/// The gap and angle given when no cup holds an animal (BL, degrees).
const FAR: f64 = 10.0;

/// Gaps in a signal up to this long are filled (s): linearly inside, with the nearest value at
/// the ends of the video.
pub const IMPUTE_S: f64 = 2.0;

/// Fills the gaps (NaN runs) of `v` up to `max_gap` frames: linearly between two known values,
/// with the nearest known value before the first or after the last.
pub fn impute(v: &mut [f64], max_gap: usize) {
    let known: Vec<usize> = (0..v.len()).filter(|t| v[*t].is_finite()).collect();
    let (Some(&first), Some(&last)) = (known.first(), known.last()) else {
        return;
    };
    for t in first.saturating_sub(max_gap)..first {
        v[t] = v[first];
    }
    for t in last + 1..(last + 1 + max_gap).min(v.len()) {
        v[t] = v[last];
    }
    for w in known.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b - a > 1 && b - a - 1 <= max_gap {
            for t in a + 1..b {
                let f = (t - a) as f64 / (b - a) as f64;
                v[t] = v[a] + (v[b] - v[a]) * f;
            }
        }
    }
}

/// Mean distance moved per second over the last `k` frames (`[t-k, t]`), from per-frame points.
fn path(p: &[[f64; 2]], k: usize, fps: f64) -> Vec<f64> {
    (0..p.len())
        .map(|t| {
            if t < k {
                return f64::NAN;
            }
            (t + 1 - k..=t)
                .map(|i| (p[i][0] - p[i - 1][0]).hypot(p[i][1] - p[i - 1][1]))
                .sum::<f64>()
                * fps
                / k as f64
        })
        .collect()
}

/// Straight-line distance per second over the last `k` frames.
fn displacement(p: &[[f64; 2]], k: usize, fps: f64) -> Vec<f64> {
    (0..p.len())
        .map(|t| {
            if t < k {
                return f64::NAN;
            }
            (p[t][0] - p[t - k][0]).hypot(p[t][1] - p[t - k][1]) * fps / k as f64
        })
        .collect()
}

/// The test animal's per-frame signals, `[signal][frame]`, NaN where unknown. `gap_*` is the nose
/// to the nearest cup's wire (BL), `ang_*` the head's angle to that cup, `on_occ` 1 when the body
/// is over the occupied cup; `_occ` counts only cups that hold an animal (or may), `_any` all.
/// `caged_d` is the nose to the nearest keypoint of an animal under an occupied cup (top view,
/// BL), `caged_nose_d` to that animal's nose; NaN when no caged animal is seen. The `side_`
/// pair is the same seen from the side camera, which sees the caged animal through the wire
/// (pixels scaled by the cup's width in the image). From the side camera too: `side_head_speed`,
/// the nose moving against the neck (BL/s); `side_head_up`, the nose above the neck (BL); and
/// `side_nose_in_cup`, 1 when the nose is inside an occupied cup's outline in the image.
pub fn signals(ctx: &Context) -> Result<Vec<Vec<f64>>> {
    let n = ctx.n();
    let f = ctx.features;
    let nan = |v: &[Option<f64>]| -> Vec<f64> { v.iter().map(|x| x.unwrap_or(f64::NAN)).collect() };
    let mut out = vec![
        nan(&f.speed),
        nan(&f.compact),
        nan(&f.nose_z),
        nan(&f.paw_d),
        nan(&f.paw_speed),
        nan(&f.nose_body),
        nan(&f.nose_tail),
        nan(&f.paw_ear),
    ];
    // The head moving against the body (sniffing, washing), BL/s.
    let rel: Vec<Option<[f64; 3]>> = (0..n)
        .map(|t| {
            let (a, b) = (ctx.at(t, "nose")?, ctx.at(t, "spine_mid")?);
            Some([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
        })
        .collect();
    let window = ((ctx.cfg.features.paw_window_s * ctx.fps()).round() as usize).max(3) | 1;
    out.push(
        derivative(&rel, window, ctx.fps())
            .into_iter()
            .map(|d| d.map_or(f64::NAN, |d| norm(d) / f.bl))
            .collect(),
    );
    // The cups.
    let width = ctx.cfg.arena.width;
    let floor = floor_of(ctx, "learned")?;
    let on = OnFloor::new(ctx, floor);
    let (occupancy, _) = cup_occupancy(ctx, &on);
    let at = |t: usize, name: &str| on.uv(t, name).map(|p| on.metric(p));
    let cups: Vec<([f64; 2], f64, bool)> = ctx
        .cfg
        .cups
        .iter()
        .zip(&occupancy)
        .map(|(c, occ)| {
            (
                on.metric(box_uv(c.center, width)),
                c.radius * on.size[0],
                occ.unwrap_or(true),
            )
        })
        .collect();
    let mut gap = [vec![f64::NAN; n], vec![f64::NAN; n]];
    let mut ang = [vec![f64::NAN; n], vec![f64::NAN; n]];
    let mut on_occ = vec![f64::NAN; n];
    for t in 0..n {
        let Some(nose) = at(t, "nose") else { continue };
        let head = at(t, "head_center");
        let spine = at(t, "spine_mid");
        for (which, only_occupied) in [(0, true), (1, false)] {
            let nearest = cups
                .iter()
                .filter(|c| c.2 || !only_occupied)
                .map(|c| ((d2(nose, c.0) - c.1) / on.bl, c))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((g, (c, r, _))) = nearest else {
                gap[which][t] = FAR;
                ang[which][t] = 180.0;
                if which == 0 {
                    on_occ[t] = 0.0;
                }
                continue;
            };
            gap[which][t] = g;
            ang[which][t] = head
                .and_then(|h| {
                    angle(
                        [nose[0] - h[0], nose[1] - h[1], 0.0],
                        [c[0] - nose[0], c[1] - nose[1], 0.0],
                    )
                })
                .unwrap_or(f64::NAN);
            if which == 0 {
                on_occ[t] = spine.map_or(f64::NAN, |s| f64::from(u8::from(d2(s, *c) < *r)));
            }
        }
    }
    // The caged animals: other top-view tracks under an occupied cup, mapped to the floor at a
    // mouse's mid-height (the calibrated top camera) or through the floor homography.
    let caged_floor = ctx
        .input
        .rig
        .as_ref()
        .and_then(|r| Floor::from_camera(&r.top, width, 0.03).ok())
        .or_else(|| on.floor.clone());
    let k = ctx.input.kpts();
    let nose_k = ctx.input.index("nose");
    let mut caged_d = vec![f64::NAN; n];
    let mut caged_nose_d = vec![f64::NAN; n];
    if let Some(cf) = &caged_floor {
        let occupied: Vec<&([f64; 2], f64, bool)> = cups.iter().filter(|c| c.2).collect();
        for t in 0..n {
            let Some(nose) = at(t, "nose") else { continue };
            for tr in &ctx.input.top_others {
                let pts: Vec<(usize, [f64; 2])> = (0..k)
                    .filter_map(|j| tr.point(t, j, k).map(|(p, _)| (j, on.metric(cf.uv(p)))))
                    .collect();
                if pts.is_empty() {
                    continue;
                }
                let cx = pts.iter().map(|p| p.1[0]).sum::<f64>() / pts.len() as f64;
                let cy = pts.iter().map(|p| p.1[1]).sum::<f64>() / pts.len() as f64;
                if !occupied.iter().any(|c| d2([cx, cy], c.0) <= c.1 * 1.25) {
                    continue;
                }
                for (j, p) in &pts {
                    let d = d2(nose, *p) / on.bl;
                    caged_d[t] = caged_d[t].min(d);
                    if Some(*j) == nose_k {
                        caged_nose_d[t] = caged_nose_d[t].min(d);
                    }
                }
            }
        }
    }
    let (side_d, side_nose_d) = side_caged(ctx, &occupancy, on.bl);
    let [side_head, side_up, side_in] = side_free(ctx, &occupancy, on.bl);
    // Motion over consecutive frames (BL/s), from positions with their gaps filled.
    let fps = ctx.fps();
    let max_gap = (IMPUTE_S * fps).round() as usize;
    let frames_of = |s: f64| ((s * fps).round() as usize).max(1);
    let (k02, k06, k10) = (frames_of(0.2), frames_of(0.6), frames_of(1.0));
    let track = |name: &str| -> Vec<[f64; 2]> {
        let (mut x, mut y): (Vec<f64>, Vec<f64>) = (0..n)
            .map(|t| at(t, name).map_or((f64::NAN, f64::NAN), |p| (p[0], p[1])))
            .unzip();
        impute(&mut x, max_gap);
        impute(&mut y, max_gap);
        x.into_iter()
            .zip(y)
            .map(|(x, y)| [x / on.bl, y / on.bl])
            .collect()
    };
    let body = track("spine_mid");
    let nose_p = track("nose");
    let head_rel: Vec<[f64; 2]> = nose_p
        .iter()
        .zip(&body)
        .map(|(a, b)| [a[0] - b[0], a[1] - b[1]])
        .collect();
    let body_path_10 = path(&body, k10, fps);
    let body_disp_10 = displacement(&body, k10, fps);
    let straight_10: Vec<f64> = body_path_10
        .iter()
        .zip(&body_disp_10)
        .map(|(p, d)| if *p > 1e-6 { d / p } else { f64::NAN })
        .collect();
    // Turning of the body axis (tail end to nose), degrees per second.
    let heading: Vec<f64> = head_rel.iter().map(|r| r[1].atan2(r[0])).collect();
    let turn_06: Vec<f64> = (0..n)
        .map(|t| {
            if t < k06 {
                return f64::NAN;
            }
            (t + 1 - k06..=t)
                .map(|i| {
                    let d = heading[i] - heading[i - 1];
                    (d + std::f64::consts::PI)
                        .rem_euclid(2.0 * std::f64::consts::PI)
                        .abs()
                        - std::f64::consts::PI
                })
                .map(f64::abs)
                .sum::<f64>()
                .to_degrees()
                * fps
                / k06 as f64
        })
        .collect();
    let mut gap_imp = gap[0].clone();
    impute(&mut gap_imp, max_gap);
    let gap_rate_06: Vec<f64> = (0..n)
        .map(|t| {
            if t < k06 {
                return f64::NAN;
            }
            (gap_imp[t] - gap_imp[t - k06]) * fps / k06 as f64
        })
        .collect();
    let mut nz: Vec<f64> = (0..n).map(|t| f.nose_z[t].unwrap_or(f64::NAN)).collect();
    impute(&mut nz, max_gap);
    let nose_vz_06: Vec<f64> = (0..n)
        .map(|t| {
            if t < k06 {
                return f64::NAN;
            }
            (t + 1 - k06..=t)
                .map(|i| (nz[i] - nz[i - 1]).abs())
                .sum::<f64>()
                * fps
                / k06 as f64
        })
        .collect();
    let nose_seen: Vec<f64> = (0..n)
        .map(|t| {
            if at(t, "nose").is_some() {
                1.0
            } else {
                f64::NAN
            }
        })
        .collect();
    let [gap_occ, gap_any] = gap;
    let [ang_occ, ang_any] = ang;
    out.extend([
        gap_occ,
        ang_occ,
        on_occ,
        gap_any,
        ang_any,
        caged_d,
        caged_nose_d,
        side_d,
        side_nose_d,
        side_head,
        side_up,
        side_in,
        path(&body, k02, fps),
        path(&body, k06, fps),
        body_path_10,
        body_disp_10,
        path(&nose_p, k02, fps),
        path(&nose_p, k06, fps),
        path(&nose_p, k10, fps),
        path(&head_rel, k06, fps),
        straight_10,
        turn_06,
        gap_rate_06,
        nose_vz_06,
    ]);
    // Short gaps in every signal filled; `nose_seen` stays raw (it says what was observed).
    for v in &mut out {
        impute(v, max_gap);
    }
    out.push(nose_seen);
    debug_assert_eq!(out.len(), SIGNALS.len());
    Ok(out)
}

/// Each occupied cup's outline in the side image, and box units per pixel at the cup.
fn side_cups(ctx: &Context, cam: &Camera, occupancy: &[Option<bool>]) -> Vec<(Polygon, f64)> {
    ctx.cfg
        .cups
        .iter()
        .zip(occupancy)
        .filter(|(_, o)| o.unwrap_or(true))
        .map(|(c, _)| {
            let z = c.height / 2.0;
            let px: Vec<Pt> = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
                .iter()
                .map(|[dx, dy]| {
                    cam.project(&[c.center[0] + dx * c.radius, c.center[1] + dy * c.radius, z])
                })
                .collect();
            let span = d2(px[0], px[1]).max(d2(px[2], px[3]));
            (cup_outline(cam, c), 2.0 * c.radius / span.max(1e-9))
        })
        .collect()
}

/// The test animal's head in the side image: `[side_head_speed, side_head_up, side_nose_in_cup]`.
/// Pixels become box units at the scale of the nearest cup in the image (all cups when none
/// holds an animal), then BL.
fn side_free(ctx: &Context, occupancy: &[Option<bool>], bl: f64) -> [Vec<f64>; 3] {
    let n = ctx.n();
    let mut out = [vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]];
    let Some(cam) = ctx.input.rig.as_ref().and_then(|r| r.side.as_ref()) else {
        return out;
    };
    let k = ctx.input.kpts();
    let (Some(nose), Some(neck)) = (ctx.input.index("nose"), ctx.input.index("neck")) else {
        return out;
    };
    let occupied = side_cups(ctx, cam, occupancy);
    let all = side_cups(ctx, cam, &vec![Some(true); ctx.cfg.cups.len()]);
    let point = |t: usize, j: usize| {
        ctx.input
            .side_test
            .iter()
            .find_map(|tr| tr.point(t, j, k).map(|(p, _)| p))
    };
    let mut rel: Vec<Option<[f64; 3]>> = vec![None; n];
    for t in 0..n {
        let (Some(a), Some(b)) = (point(t, nose), point(t, neck)) else {
            continue;
        };
        let scale = all
            .iter()
            .map(|(outline, s)| {
                let c = outline
                    .0
                    .iter()
                    .fold([0.0, 0.0], |acc, p| [acc[0] + p[0], acc[1] + p[1]]);
                let m = outline.0.len().max(1) as f64;
                (d2(a, [c[0] / m, c[1] / m]), *s)
            })
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .map_or(f64::NAN, |x| x.1);
        rel[t] = Some([(a[0] - b[0]) * scale / bl, (a[1] - b[1]) * scale / bl, 0.0]);
        // Image y grows downward.
        out[1][t] = (b[1] - a[1]) * scale / bl;
        out[2][t] = f64::from(u8::from(occupied.iter().any(|(o, _)| o.contains(a))));
    }
    let window = ((ctx.cfg.features.paw_window_s * ctx.fps()).round() as usize).max(3) | 1;
    out[0] = derivative(&rel, window, ctx.fps())
        .into_iter()
        .map(|d| d.map_or(f64::NAN, norm))
        .collect();
    out
}

/// From the side camera: the test animal's nose to the nearest keypoint (and to the nose) of an
/// animal that stays inside an occupied cup's outline, in BL (box units / `bl`). NaN where either
/// is not seen, or without a side camera.
fn side_caged(ctx: &Context, occupancy: &[Option<bool>], bl: f64) -> (Vec<f64>, Vec<f64>) {
    let n = ctx.n();
    let mut d = vec![f64::NAN; n];
    let mut dn = vec![f64::NAN; n];
    let Some(cam) = ctx.input.rig.as_ref().and_then(|r| r.side.as_ref()) else {
        return (d, dn);
    };
    let k = ctx.input.kpts();
    let Some(nose) = ctx.input.index("nose") else {
        return (d, dn);
    };
    let cups = side_cups(ctx, cam, occupancy);
    if cups.is_empty() {
        return (d, dn);
    }
    let centre = |b: &[f64; 4]| [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0];
    // A caged animal: most of its observed boxes centred inside one occupied cup's outline.
    let caged: Vec<(&super::input::Track2d, f64)> = ctx
        .input
        .side_others
        .iter()
        .filter_map(|tr| {
            cups.iter().find_map(|(outline, scale)| {
                let seen: Vec<Pt> = tr
                    .boxes
                    .iter()
                    .map(centre)
                    .filter(|c| c[0].is_finite() && c[1].is_finite())
                    .collect();
                let inside = seen.iter().filter(|c| outline.contains(**c)).count();
                (seen.len() >= 3 && inside as f64 >= 0.8 * seen.len() as f64)
                    .then_some((tr, *scale))
            })
        })
        .collect();
    for t in 0..n {
        let Some(free) = ctx
            .input
            .side_test
            .iter()
            .find_map(|tr| tr.point(t, nose, k).map(|(p, _)| p))
        else {
            continue;
        };
        for (tr, scale) in &caged {
            for j in 0..k {
                let Some((p, _)) = tr.point(t, j, k) else {
                    continue;
                };
                let v = d2(free, p) * scale / bl;
                d[t] = d[t].min(v);
                if j == nose {
                    dn[t] = dn[t].min(v);
                }
            }
        }
    }
    (d, dn)
}

/// Window statistics of the signals at every frame: the median of each signal, plus the 10th
/// percentile of `gap_occ`, the share of frames with the nose near an occupied cup, the spread of
/// `head_speed`, the 10th percentile of `caged_d` and the share of frames it is seen (also from the
/// side), the 90th percentiles of the fast motions, the fastest approach to an occupied cup, and
/// the share of frames with the nose seen before gap filling (`known`, last). Returns the names and `[frame][feature]`.
pub fn window_features(sig: &[Vec<f64>], half: usize) -> (Vec<String>, Vec<Vec<f64>>) {
    let n = sig.first().map_or(0, Vec::len);
    let idx = |name: &str| SIGNALS.iter().position(|s| *s == name).expect("a signal");
    let (gap, head, caged, side, seen) = (
        idx("gap_occ"),
        idx("head_speed"),
        idx("caged_d"),
        idx("side_caged_d"),
        idx("nose_seen"),
    );
    let mut names: Vec<String> = SIGNALS.iter().map(|s| format!("med_{s}")).collect();
    names.extend(
        [
            "p10_gap_occ",
            "near_occ",
            "sd_head_speed",
            "p10_caged_d",
            "caged_seen",
            "p10_side_caged_d",
            "side_caged_seen",
            "p90_body_path_02",
            "p90_nose_path_02",
            "p90_head_path_06",
            "p10_gap_rate_06",
            "known",
        ]
        .map(str::to_owned),
    );
    let rows = (0..n)
        .map(|t| {
            let lo = t.saturating_sub(half);
            let hi = (t + half + 1).min(n);
            let known = |s: usize| -> Vec<f64> {
                sig[s][lo..hi]
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .collect()
            };
            // A statistic needs half the window known.
            let enough = |v: &[f64]| 2 * v.len() >= hi - lo;
            let mut row: Vec<f64> = (0..SIGNALS.len())
                .map(|s| {
                    let v = known(s);
                    if enough(&v) {
                        median(&v).unwrap_or(f64::NAN)
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            let g = known(gap);
            row.push(if enough(&g) {
                percentile(&g, 10.0).unwrap_or(f64::NAN)
            } else {
                f64::NAN
            });
            row.push(if enough(&g) {
                g.iter().filter(|v| **v < 0.4).count() as f64 / g.len() as f64
            } else {
                f64::NAN
            });
            let h = known(head);
            row.push(if enough(&h) && h.len() > 1 {
                let m = h.iter().sum::<f64>() / h.len() as f64;
                (h.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (h.len() - 1) as f64).sqrt()
            } else {
                f64::NAN
            });
            let c = known(caged);
            row.push(if c.is_empty() {
                f64::NAN
            } else {
                percentile(&c, 10.0).unwrap_or(f64::NAN)
            });
            row.push(c.len() as f64 / (hi - lo) as f64);
            let c = known(side);
            row.push(if c.is_empty() {
                f64::NAN
            } else {
                percentile(&c, 10.0).unwrap_or(f64::NAN)
            });
            row.push(c.len() as f64 / (hi - lo) as f64);
            for (name, pct) in [
                ("body_path_02", 90.0),
                ("nose_path_02", 90.0),
                ("head_path_06", 90.0),
                ("gap_rate_06", 10.0),
            ] {
                let v = known(idx(name));
                row.push(if enough(&v) {
                    percentile(&v, pct).unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                });
            }
            // The share of the window with the nose actually seen (before gap filling).
            row.push(known(seen).len() as f64 / (hi - lo) as f64);
            row
        })
        .collect();
    (names, rows)
}

// MARK: Model

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Node {
    /// Feature index; absent on a leaf.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) feature: Option<usize>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) threshold: f64,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub(crate) left: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub(crate) right: usize,
    /// Where a NaN goes: `true` left.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) missing_left: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(crate) value: f64,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Tree {
    pub(crate) nodes: Vec<Node>,
}

impl Tree {
    pub(crate) fn eval(&self, x: &[f64]) -> f64 {
        let mut i = 0;
        loop {
            let node = &self.nodes[i];
            let Some(f) = node.feature else {
                return node.value;
            };
            let v = x[f];
            let left = if v.is_nan() {
                node.missing_left
            } else {
                v <= node.threshold
            };
            i = if left { node.left } else { node.right };
        }
    }
}

/// A trained model: per class, a baseline plus the sum of its trees.
#[derive(Debug, Deserialize, Serialize)]
pub struct Model {
    pub features: Vec<String>,
    pub classes: Vec<String>,
    pub window_s: f64,
    pub(crate) baseline: Vec<f64>,
    /// `trees[class]`.
    pub(crate) trees: Vec<Vec<Tree>>,
    /// What the training data was: a note for the reader.
    #[serde(default)]
    pub trained_on: String,
}

impl Model {
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let text = match path {
            Some(p) => std::fs::read_to_string(p)
                .with_context(|| format!("reading the learned model {}", p.display()))?,
            None => BUILT_IN.to_owned(),
        };
        let m: Self = serde_json::from_str(&text).context("parsing the learned model")?;
        if m.trees.len() != m.classes.len() || m.baseline.len() != m.classes.len() {
            bail!(
                "the learned model has {} classes but {} tree sets",
                m.classes.len(),
                m.trees.len()
            );
        }
        Ok(m)
    }

    /// Class probabilities for one row of the model's features.
    pub fn predict(&self, x: &[f64]) -> Vec<f64> {
        let raw: Vec<f64> = self
            .trees
            .iter()
            .zip(&self.baseline)
            .map(|(trees, b)| b + trees.iter().map(|t| t.eval(x)).sum::<f64>())
            .collect();
        let top = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = raw.iter().map(|r| (r - top).exp()).collect();
        let sum: f64 = e.iter().sum();
        e.iter().map(|v| v / sum).collect()
    }
}

/// Every feature's name, and its value per frame (`[frame][feature]`).
pub type Export = (Vec<String>, Vec<Vec<f64>>);

/// What the classifier says about each frame.
#[derive(Clone, Debug, Default)]
pub struct Learned {
    /// The winning class per frame; `None` where the window has too little pose.
    pub label: Vec<Option<String>>,
    /// The probability of each class per frame, in `classes` order.
    pub prob: Vec<Option<Vec<f64>>>,
    pub classes: Vec<String>,
    /// The cup the nose is nearest (index into `assay.cups`), for splitting `social` by cup.
    pub cup: Vec<Option<usize>>,
    pub notes: Vec<String>,
}

/// Runs the classifier over the video. `ctx` carries the assay's pose (3D when there is
/// enough); `top` the top view's 2D pose of the same animal, or `None` when the assay's pose is
/// already the top view. The model reads both sets of window features, `m_*` (the assay's pose)
/// and `t_*` (the top view). `export` also returns every feature and the raw signals, for
/// training.
pub fn run(
    ctx: &Context,
    top: Option<&Context>,
    export: bool,
) -> Result<(Learned, Option<Export>)> {
    let cfg = &ctx.cfg.learned;
    let model = Model::load(cfg.model.as_deref())?;
    let half = frames(model.window_s, ctx.fps()) / 2;
    let sig_m = signals(ctx)?;
    let sig_t = match top {
        Some(t) => signals(t)?,
        None => sig_m.clone(),
    };
    let (wnames, rows_m) = window_features(&sig_m, half);
    let (_, rows_t) = window_features(&sig_t, half);
    let known = wnames.len() - 1;
    let mut names: Vec<String> = wnames.iter().map(|n| format!("m_{n}")).collect();
    names.extend(wnames.iter().map(|n| format!("t_{n}")));
    let rows: Vec<Vec<f64>> = rows_m
        .into_iter()
        .zip(rows_t)
        .map(|(mut a, b)| {
            a.extend(b);
            a
        })
        .collect();
    let cols: Vec<usize> = model
        .features
        .iter()
        .map(|f| {
            names.iter().position(|n| n == f).with_context(|| {
                format!("the learned model wants feature {f:?}, which is not computed")
            })
        })
        .collect::<Result<_>>()?;
    let n = ctx.n();
    let mut out = Learned {
        classes: model.classes.clone(),
        label: vec![None; n],
        prob: vec![None; n],
        cup: vec![None; n],
        notes: vec![format!(
            "learned: {} classifier ({})",
            model.classes.join(" / "),
            if model.trained_on.is_empty() {
                "built in"
            } else {
                &model.trained_on
            }
        )],
    };
    let width = ctx.cfg.arena.width;
    let floor = floor_of(ctx, "learned")?;
    let on = OnFloor::new(ctx, floor);
    for (t, row) in rows.iter().enumerate() {
        // No pose in most of the window, in either view: no call.
        if !(row[known] >= 0.5 || row[wnames.len() + known] >= 0.5) {
            continue;
        }
        let x: Vec<f64> = cols.iter().map(|c| row[*c]).collect();
        let p = model.predict(&x);
        let best = (0..p.len())
            .max_by(|a, b| p[*a].total_cmp(&p[*b]))
            .unwrap_or(0);
        out.label[t] = Some(model.classes[best].clone());
        out.prob[t] = Some(p);
        out.cup[t] = on.uv(t, "nose").map(|p| on.metric(p)).and_then(|nose| {
            (0..ctx.cfg.cups.len()).min_by(|a, b| {
                let d = |i: usize| d2(nose, on.metric(box_uv(ctx.cfg.cups[i].center, width)));
                d(*a).total_cmp(&d(*b))
            })
        });
    }
    // The export also carries the raw signals, for trying other window statistics.
    let export = export.then(|| {
        let mut all = names.clone();
        all.extend(SIGNALS.iter().map(|s| format!("sig_m_{s}")));
        all.extend(SIGNALS.iter().map(|s| format!("sig_t_{s}")));
        let rows = rows
            .into_iter()
            .enumerate()
            .map(|(t, mut row)| {
                row.extend(sig_m.iter().map(|s| s[t]));
                row.extend(sig_t.iter().map(|s| s[t]));
                row
            })
            .collect();
        (all, rows)
    });
    Ok((out, export))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One stump per class on feature 0 (NaN goes right), and a leaf-only tree.
    fn model() -> Model {
        serde_json::from_str(
            r#"{"features": ["m_med_speed"], "classes": ["nothing", "social", "grooming"],
                "window_s": 3.0, "baseline": [0.0, -1.0, 0.0],
                "trees": [
                  [{"nodes": [{"feature": 0, "threshold": 0.5, "left": 1, "right": 2},
                              {"value": 2.0}, {"value": -2.0}]}],
                  [{"nodes": [{"feature": 0, "threshold": 0.5, "left": 1, "right": 2,
                               "missing_left": true}, {"value": -2.0}, {"value": 3.0}]}],
                  [{"nodes": [{"value": 0.5}]}]
                ]}"#,
        )
        .unwrap()
    }

    #[test]
    fn trees_split_on_thresholds_send_missing_values_their_way_and_softmax_the_sums() {
        let m = model();
        let best = |x: f64| {
            let p = m.predict(&[x]);
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            m.classes[(0..3).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap()].clone()
        };
        assert_eq!(best(0.2), "nothing");
        assert_eq!(best(0.9), "social");
        // NaN: left in the social tree (−2 − 1), right in the nothing tree (−2): grooming wins.
        assert_eq!(best(f64::NAN), "grooming");
        let p = m.predict(&[0.2]);
        let e = [2.0f64.exp(), (-3.0f64).exp(), 0.5f64.exp()];
        assert!((p[0] - e[0] / e.iter().sum::<f64>()).abs() < 1e-12);
    }

    #[test]
    fn the_built_in_model_loads_and_reads_only_computed_features() {
        let m = Model::load(None).unwrap();
        assert_eq!(m.classes.len(), 3);
        let (names, rows) = window_features(&vec![vec![0.0; 20]; SIGNALS.len()], 7);
        assert_eq!(rows.len(), 20);
        for f in &m.features {
            let bare = f.trim_start_matches("m_").trim_start_matches("t_");
            assert!(names.iter().any(|n| n == bare), "the model reads {f}");
        }
    }

    #[test]
    fn gaps_are_filled_linearly_inside_and_with_the_nearest_value_at_the_ends() {
        let nan = f64::NAN;
        let mut v = vec![nan, 1.0, nan, nan, 4.0, nan, nan, nan, nan, 9.0, nan];
        impute(&mut v, 3);
        assert_eq!(&v[..5], &[1.0, 1.0, 2.0, 3.0, 4.0]);
        // A 4-frame gap is longer than the limit: left alone.
        assert!(v[5..9].iter().all(|x| x.is_nan()));
        assert_eq!(v[10], 9.0);
        let p: Vec<[f64; 2]> = (0..6).map(|t| [t as f64, 0.0]).collect();
        assert!((path(&p, 2, 5.0)[3] - 5.0).abs() < 1e-12);
        assert!((displacement(&p, 5, 5.0)[5] - 5.0).abs() < 1e-12);
        assert!(path(&p, 2, 5.0)[1].is_nan());
    }

    #[test]
    fn window_statistics_need_half_the_window_known() {
        let n = 15;
        let mut sig = vec![vec![f64::NAN; n]; SIGNALS.len()];
        let gap = SIGNALS.iter().position(|s| *s == "gap_occ").unwrap();
        let seen = SIGNALS.iter().position(|s| *s == "nose_seen").unwrap();
        for t in 0..10 {
            sig[gap][t] = t as f64 / 10.0;
            sig[seen][t] = 1.0;
        }
        let (names, rows) = window_features(&sig, 3);
        let at = |t: usize, name: &str| rows[t][names.iter().position(|n| n == name).unwrap()];
        // Frames 0–6 of 0..=9 known: median 0.3, 10th percentile 0.06, 4 of 7 below 0.4.
        assert!((at(3, "med_gap_occ") - 0.3).abs() < 1e-12);
        assert!((at(3, "p10_gap_occ") - 0.06).abs() < 1e-12);
        assert!((at(3, "near_occ") - 4.0 / 7.0).abs() < 1e-12);
        assert!((at(3, "known") - 1.0).abs() < 1e-12);
        // Frame 13: only frames 10–14 in the window, none known.
        assert!(at(13, "med_gap_occ").is_nan());
        assert_eq!(at(13, "known"), 0.0);
        assert!(at(3, "med_speed").is_nan());
    }

    /// A free mouse in 3D with its nose poking into cup L's wire, a caged mouse just inside it,
    /// and a side camera that sees both: the side-view signals measure the caged mouse beside the
    /// nose and the nose inside the cup; without a side camera they are unknown.
    fn scene(side_camera: bool) -> (crate::assay::input::Input, crate::assay::AssayConfig) {
        use crate::assay::config::Cup;
        use crate::assay::input::{Input, Rig, Track2d};
        use crate::data::synthetic::CANONICAL_NAMES;
        use crate::multiview::camera::Camera;
        let names: Vec<String> = CANONICAL_NAMES.iter().map(|s| (*s).to_owned()).collect();
        let (k, n) = (names.len(), 30usize);
        let idx = |s: &str| names.iter().position(|m| m == s).unwrap();
        let mut cfg = crate::assay::config::defaults("three_chamber");
        cfg.arena.width = 0.8;
        cfg.min_valid3d = 0.5;
        cfg.social.occupied = "L".into();
        cfg.cups = ["L", "R"]
            .iter()
            .zip([-0.3, 0.3])
            .map(|(name, x)| Cup {
                name: (*name).into(),
                center: [x, 0.0],
                radius: 0.08,
                height: 0.2,
            })
            .collect();
        let k_mat = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]];
        let top = Camera::new(
            k_mat,
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            [0.0, 0.0, 2.0],
            &[],
            (640, 480),
            "top",
        );
        let side = Camera::new(
            k_mat,
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
            [0.0, 0.05, 2.0],
            &[],
            (640, 480),
            "side",
        );
        // The free mouse faces -x, nose at x = -0.225 (just inside the wire at -0.22).
        let free: Vec<(&str, [f64; 3])> = vec![
            ("nose", [-0.225, 0.0, 0.03]),
            ("head_center", [-0.205, 0.0, 0.035]),
            ("left_ear", [-0.195, -0.012, 0.04]),
            ("right_ear", [-0.195, 0.012, 0.04]),
            ("neck", [-0.185, 0.0, 0.035]),
            ("left_front_paw", [-0.2, -0.01, 0.0]),
            ("right_front_paw", [-0.2, 0.01, 0.0]),
            ("spine_upper", [-0.165, 0.0, 0.035]),
            ("spine_mid", [-0.135, 0.0, 0.035]),
            ("spine_lower", [-0.105, 0.0, 0.03]),
            ("tail_base", [-0.075, 0.0, 0.02]),
        ];
        // The caged mouse inside cup L, its nose 3 cm from the free mouse's.
        let caged: Vec<(&str, [f64; 3])> = vec![
            ("nose", [-0.255, 0.0, 0.03]),
            ("neck", [-0.29, 0.0, 0.035]),
            ("spine_mid", [-0.32, 0.0, 0.035]),
            ("tail_base", [-0.35, 0.0, 0.02]),
        ];
        let wiggle = |t: usize, p: [f64; 3]| [p[0] + 0.002 * (t as f64 * 0.7).sin(), p[1], p[2]];
        let mut world = vec![[f64::NAN; 3]; n * k];
        let track = |pts: &[(&str, [f64; 3])], id: i64| {
            let mut kp = vec![[f64::NAN; 2]; n * k];
            let mut boxes = Vec::new();
            for t in 0..n {
                let px: Vec<[f64; 2]> = pts
                    .iter()
                    .map(|(_, p)| side.project(&wiggle(t, *p)))
                    .collect();
                for ((name, _), q) in pts.iter().zip(&px) {
                    kp[t * k + idx(name)] = *q;
                }
                let (x0, x1) = px
                    .iter()
                    .fold((f64::MAX, f64::MIN), |a, q| (a.0.min(q[0]), a.1.max(q[0])));
                let (y0, y1) = px
                    .iter()
                    .fold((f64::MAX, f64::MIN), |a, q| (a.0.min(q[1]), a.1.max(q[1])));
                boxes.push([x0, y0, x1, y1]);
            }
            Track2d {
                id,
                first: 0,
                rows: n,
                keypoints: kp,
                conf: vec![0.9; n * k],
                boxes,
            }
        };
        for t in 0..n {
            for (name, p) in &free {
                world[t * k + idx(name)] = wiggle(t, *p);
            }
        }
        let input = Input {
            n_frames: n,
            fps: 5.0,
            names: names.clone(),
            world: Some(world),
            side_test: if side_camera {
                vec![track(&free, 1)]
            } else {
                Vec::new()
            },
            side_others: if side_camera {
                vec![track(&caged, 2)]
            } else {
                Vec::new()
            },
            rig: Some(Rig {
                top,
                side: side_camera.then_some(side),
            }),
            ..Input::default()
        };
        (input, cfg)
    }

    #[test]
    fn the_side_camera_sees_the_caged_mouse_beside_the_nose_and_the_nose_inside_its_cup() {
        for side_camera in [true, false] {
            let (input, cfg) = scene(side_camera);
            let pose = crate::assay::features::pose(&input, &cfg).unwrap();
            assert!(pose.dims3);
            let feats =
                crate::assay::features::compute(&pose, &input.names, &cfg, input.fps).unwrap();
            let ctx = Context {
                input: &input,
                cfg: &cfg,
                pose: &pose,
                features: &feats,
                layout: None,
                learned: None,
            };
            let sig = signals(&ctx).unwrap();
            let at =
                |name: &str, t: usize| sig[SIGNALS.iter().position(|s| *s == name).unwrap()][t];
            // The nose 0.5 cm inside the wire: a gap of about -0.03 BL to the occupied cup L.
            assert!(
                (at("gap_occ", 10) + 0.033).abs() < 0.01,
                "{}",
                at("gap_occ", 10)
            );
            assert!(at("ang_occ", 10) < 10.0, "facing the cup");
            assert_eq!(at("on_occ", 10), 0.0);
            assert!(
                at("caged_d", 10).is_nan(),
                "no top-view track under the cup"
            );
            if side_camera {
                // 3 cm from nose to nose; the body length is 15 cm.
                let d = at("side_caged_nose_d", 10);
                assert!((d - 0.2).abs() < 0.05, "{d}");
                assert!(at("side_caged_d", 10) <= d);
                assert_eq!(at("side_nose_in_cup", 10), 1.0);
                assert!(at("side_head_up", 10).abs() < 0.2);
                assert!(at("side_head_speed", 10).is_finite());
            } else {
                for name in [
                    "side_caged_d",
                    "side_caged_nose_d",
                    "side_head_speed",
                    "side_nose_in_cup",
                ] {
                    assert!(at(name, 10).is_nan(), "{name} without a side camera");
                }
            }
            // The classifier runs on it and exports every feature and signal.
            let (learned, export) = run(&ctx, None, true).unwrap();
            assert_eq!(learned.classes, ["nothing", "social", "grooming"]);
            assert!(learned.label.iter().any(Option::is_some));
            assert!(learned.cup[10] == Some(0), "nearest cup is L");
            let (names, rows) = export.unwrap();
            assert!(names.iter().any(|n| n == "sig_m_side_caged_d"));
            assert_eq!(rows.len(), input.n_frames);
        }
    }
}
