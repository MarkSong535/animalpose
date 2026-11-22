//! `multiview/cups.py`: animals under cups (three-chamber cups, cages) kept apart from the free
//! animals in every view.
//!
//! A tracker that keeps a fixed number of identities hands a free animal's identity to a still
//! animal under a cup, or to a dark empty cup, whenever the two pass close; the free animal's track
//! then jumps in and out of the cup. Before views are fused, the tracks are rebuilt from their
//! detections:
//!
//! * the top view ([`split_caged`]): everything whose body is inside a cup's footprint becomes that
//!   cup's track, and the rest are linked frame to frame by position;
//! * every other view ([`follow`]): each detection is matched, frame by frame, to the top-view
//!   animal it is epipolar-consistent with. A side camera sees a free animal in front of a cup and
//!   the animal inside it at the same place in its image; the top view tells them apart.

use std::collections::BTreeMap;

use anyhow::Result;

use super::camera::Camera;
use super::dense::{mulv3, transpose3};
use super::fusion::{epipolar_cost_with, ViewTrack};
use crate::algos::hungarian::linear_sum_assignment;
use crate::cli::predict::{TrackOut, VideoOut};
use crate::data::synthetic::CANONICAL_NAMES;

/// `BODY`: the body point of a detection, first one present.
pub const BODY: [&str; 4] = ["spine_mid", "neck", "spine_lower", "nose"];
/// `INSIDE`: a body this far from a cup's centre, in cup radii, is under it.
pub const INSIDE: f64 = 1.15;
/// `MIN_POINTS`: keypoints a detection pair needs in common to be compared across views.
pub const MIN_POINTS: usize = 3;
/// `FOLLOW_GATE`: the largest epipolar distance (px) at which a detection is matched to a top-view
/// animal in its frame.
pub const FOLLOW_GATE: f64 = 20.0;

/// A cup: `(x, y, radius, height)` in world units, the floor at `z = 0`.
pub type Cup = (f64, f64, f64, f64);

/// `top_view`: the camera that looks most straight down (world z up).
pub fn top_view(cameras: &[Camera]) -> usize {
    (0..cameras.len())
        .max_by(|a, b| (-cameras[*a].r[2][2]).total_cmp(&(-cameras[*b].r[2][2])))
        .unwrap_or(0)
}

/// `floor_points` for one pixel: world `(x, y)` where its ray meets the plane `z = height`.
pub fn floor_point(cam: &Camera, uv: [f64; 2], height: f64) -> [f64; 2] {
    let xn = cam.undistort_point(uv);
    let d = mulv3(&transpose3(&cam.r), &[xn[0], xn[1], 1.0]);
    let c = cam.center();
    let s = (height - c[2]) / d[2];
    [c[0] + s * d[0], c[1] + s * d[1]]
}

/// `cup_outline`: the image outline of a cup widened to [`INSIDE`] radii, the convex hull of its
/// rim and base circles.
pub fn cup_outline(cam: &Camera, cup: Cup) -> Vec<[f64; 2]> {
    let (x, y, r, h) = cup;
    let mut pts = Vec::with_capacity(96);
    for z in [0.0, h] {
        for i in 0..48 {
            let a = i as f64 / 48.0 * std::f64::consts::TAU;
            pts.push(cam.project(&[x + INSIDE * r * a.cos(), y + INSIDE * r * a.sin(), z]));
        }
    }
    convex_hull(pts)
}

/// The convex hull, counter-clockwise (monotone chain).
pub(crate) fn convex_hull(mut p: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let half = |pts: &mut dyn Iterator<Item = [f64; 2]>| {
        let mut h: Vec<[f64; 2]> = Vec::new();
        for q in pts {
            while h.len() >= 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
        h
    };
    let mut lower = half(&mut p.iter().copied());
    lower.extend(half(&mut p.iter().rev().copied()));
    lower
}

/// `cv2.pointPolygonTest(outline, p) >= 0` for a convex outline: inside or on the edge.
pub(crate) fn inside(outline: &[[f64; 2]], p: [f64; 2]) -> bool {
    (0..outline.len()).all(|i| {
        let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0.0
    })
}

/// One detection: where it is and how sure the network was (`_instances`).
#[derive(Clone)]
struct Instance {
    frame: usize,
    track: i64,
    row: usize,
    pos: [f64; 2],
    conf: f64,
    diag: f64,
}

/// `_instances`: every detection of `result` that shows a body point.
fn instances(result: &VideoOut) -> Vec<Instance> {
    let k = CANONICAL_NAMES.len();
    let body: Vec<usize> = BODY
        .iter()
        .map(|n| {
            CANONICAL_NAMES
                .iter()
                .position(|m| m == n)
                .expect("a canonical name")
        })
        .collect();
    let mut out = Vec::new();
    for (tid, tr) in &result.tracks {
        for (r, frame) in tr.frames.iter().enumerate() {
            let at = |i: usize| {
                let p = [
                    tr.keypoints[(r * k + i) * 2],
                    tr.keypoints[(r * k + i) * 2 + 1],
                ];
                (p[0].is_finite() && p[1].is_finite()).then_some(p)
            };
            let Some(pos) = body.iter().find_map(|i| at(*i)) else {
                continue;
            };
            let row: Vec<f64> = tr.conf[r * k..(r + 1) * k]
                .iter()
                .copied()
                .filter(|c| c.is_finite())
                .collect();
            let conf = if row.is_empty() {
                0.0
            } else {
                row.iter().sum::<f64>() / row.len() as f64
            };
            let b = &tr.boxes[r * 4..(r + 1) * 4];
            out.push(Instance {
                frame: *frame,
                track: *tid,
                row: r,
                pos,
                conf,
                diag: (b[2] - b[0]).hypot(b[3] - b[1]),
            });
        }
    }
    out
}

/// `_gather`: a track from `(frame, source track, source row)` rows, dense from its first to its
/// last frame like the tracker's own (NaN boxes and keypoints, zero confidence where unseen).
fn gather(
    tracks: &BTreeMap<i64, TrackOut>,
    mut rows: Vec<(usize, i64, usize)>,
    id: i64,
) -> TrackOut {
    rows.sort_unstable();
    let k = CANONICAL_NAMES.len();
    let (first, last) = (rows[0].0, rows[rows.len() - 1].0);
    let n = last - first + 1;
    let mut out = TrackOut {
        id,
        frames: (first..=last).collect(),
        boxes: vec![f64::NAN; n * 4],
        keypoints: vec![f64::NAN; n * k * 2],
        conf: vec![0.0; n * k],
        ..TrackOut::default()
    };
    for (f, t, r) in rows {
        let (src, i) = (&tracks[&t], f - first);
        out.boxes[i * 4..(i + 1) * 4].copy_from_slice(&src.boxes[r * 4..(r + 1) * 4]);
        out.keypoints[i * k * 2..(i + 1) * k * 2]
            .copy_from_slice(&src.keypoints[r * k * 2..(r + 1) * k * 2]);
        out.conf[i * k..(i + 1) * k].copy_from_slice(&src.conf[r * k..(r + 1) * k]);
    }
    out
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let m = v.len() / 2;
    Some(if v.len() % 2 == 1 {
        v[m]
    } else {
        (v[m - 1] + v[m]) / 2.0
    })
}

/// Hungarian assignment of rows to columns of `cost`, kept where the cost is at most `limit`.
fn assign(cost: &[Vec<f64>], limit: f64) -> Result<Vec<(usize, usize)>> {
    let masked: Vec<Vec<f64>> = cost
        .iter()
        .map(|row| {
            row.iter()
                .map(|c| if *c <= limit { *c } else { 1e9 })
                .collect()
        })
        .collect();
    Ok(linear_sum_assignment(&masked)?
        .into_iter()
        .filter(|(a, b)| cost[*a][*b] <= limit)
        .collect())
}

/// `_link`: appends to `groups` the detections `free` linked frame to frame by position: Hungarian
/// assignment to the open tracks, gated at 1.5 median box diagonals, a gap of up to `max_gap`
/// frames allowed. One detection and one open track are linked whatever the distance.
fn link(
    free: &[Instance],
    groups: &mut Vec<Vec<(usize, i64, usize)>>,
    max_gap: usize,
) -> Result<()> {
    let gate = 1.5
        * median(
            free.iter()
                .map(|i| i.diag)
                .filter(|d| d.is_finite())
                .collect(),
        )
        .unwrap_or(50.0);
    let mut by_frame: BTreeMap<usize, Vec<&Instance>> = BTreeMap::new();
    for i in free {
        by_frame.entry(i.frame).or_default().push(i);
    }
    // (group, last position, last frame)
    let mut open: Vec<(usize, [f64; 2], usize)> = Vec::new();
    for (f, here) in by_frame {
        let live: Vec<usize> = (0..open.len())
            .filter(|o| f - open[*o].2 <= max_gap + 1)
            .collect();
        let mut taken = vec![false; here.len()];
        if !live.is_empty() {
            let cost: Vec<Vec<f64>> = here
                .iter()
                .map(|i| {
                    live.iter()
                        .map(|o| (i.pos[0] - open[*o].1[0]).hypot(i.pos[1] - open[*o].1[1]))
                        .collect()
                })
                .collect();
            let limit = if here.len() == 1 && live.len() == 1 {
                f64::INFINITY
            } else {
                gate
            };
            for (a, b) in assign(&cost, limit)? {
                let o = live[b];
                groups[open[o].0].push((f, here[a].track, here[a].row));
                open[o].1 = here[a].pos;
                open[o].2 = f;
                taken[a] = true;
            }
        }
        for (a, i) in here.iter().enumerate() {
            if !taken[a] {
                open.push((groups.len(), i.pos, f));
                groups.push(vec![(f, i.track, i.row)]);
            }
        }
    }
    Ok(())
}

/// `split_caged`: `result` (the top view's tracking) with its tracks rebuilt: one track per
/// occupied cup, and the free animals linked frame to frame by position. Returns the rebuilt result
/// and the new track id of each occupied cup.
pub fn split_caged(
    result: &VideoOut,
    cam: &Camera,
    cups: &[Cup],
    max_gap: usize,
) -> Result<(VideoOut, BTreeMap<usize, i64>)> {
    let inst = instances(result);
    let under: Vec<Option<usize>> = inst
        .iter()
        .map(|i| {
            let xy = floor_point(cam, i.pos, 0.0);
            cups.iter()
                .enumerate()
                .map(|(c, (x, y, r, _))| (c, (xy[0] - x).hypot(xy[1] - y) / r))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .filter(|(_, d)| *d < INSIDE)
                .map(|(c, _)| c)
        })
        .collect();
    let mut groups: Vec<Vec<(usize, i64, usize)>> = Vec::new();
    let mut caged = BTreeMap::new();
    // Under a cup: one track per cup, the most confident detection when two share a frame.
    for c in 0..cups.len() {
        let mut best: BTreeMap<usize, &Instance> = BTreeMap::new();
        for (i, u) in inst.iter().zip(&under) {
            if *u == Some(c) && best.get(&i.frame).map_or(true, |b| i.conf > b.conf) {
                best.insert(i.frame, i);
            }
        }
        if !best.is_empty() {
            caged.insert(c, groups.len() as i64);
            groups.push(best.values().map(|i| (i.frame, i.track, i.row)).collect());
        }
    }
    let free: Vec<Instance> = inst
        .iter()
        .zip(&under)
        .filter(|(_, u)| u.is_none())
        .map(|(i, _)| i.clone())
        .collect();
    link(&free, &mut groups, max_gap)?;
    let tracks = groups
        .into_iter()
        .enumerate()
        .map(|(g, rows)| (g as i64, gather(&result.tracks, rows, g as i64)))
        .collect();
    Ok((
        VideoOut {
            tracks,
            ..result.clone()
        },
        caged,
    ))
}

/// One detection as a one-frame [`ViewTrack`], for [`epipolar_cost_with`].
fn one_frame(tr: &TrackOut, row: usize, view: usize) -> ViewTrack {
    let k = CANONICAL_NAMES.len();
    ViewTrack {
        view,
        track_id: tr.id,
        frames: vec![tr.frames[row]],
        keypoints: vec![tr.keypoints[row * k * 2..(row + 1) * k * 2]
            .chunks_exact(2)
            .map(|p| [p[0], p[1]])
            .collect()],
        conf: vec![tr.conf[row * k..(row + 1) * k].to_vec()],
    }
}

/// `follow`: `result` (one view's tracking) with its tracks rebuilt to follow `reference` (the top
/// view's, after [`split_caged`]): in every frame each detection is matched (Hungarian on the
/// epipolar distance, accepted up to `gate` px) to a reference track seen in that frame, and takes
/// that track's id; the detections left over are linked by position as tracks of their own.
/// `caged` maps a reference track to its cup: only a detection inside the cup's outline in this
/// view can be that animal (a free animal passes in front of the cup).
pub fn follow(
    result: &VideoOut,
    cam: &Camera,
    reference: &VideoOut,
    ref_cam: &Camera,
    caged: &BTreeMap<i64, Cup>,
    gate: f64,
    max_gap: usize,
) -> Result<VideoOut> {
    let k = CANONICAL_NAMES.len();
    let outlines: BTreeMap<i64, Vec<[f64; 2]>> = caged
        .iter()
        .map(|(tid, cup)| (*tid, cup_outline(cam, *cup)))
        .collect();
    let mut ref_rows: BTreeMap<usize, Vec<(i64, usize)>> = BTreeMap::new();
    for (tid, tr) in &reference.tracks {
        for (r, f) in tr.frames.iter().enumerate() {
            if tr.keypoints[r * k * 2..(r + 1) * k * 2]
                .iter()
                .any(|x| x.is_finite())
            {
                ref_rows.entry(*f).or_default().push((*tid, r));
            }
        }
    }
    let inst = instances(result);
    let mut by_frame: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (n, i) in inst.iter().enumerate() {
        by_frame.entry(i.frame).or_default().push(n);
    }
    let mut matched: BTreeMap<i64, Vec<(usize, i64, usize)>> = BTreeMap::new();
    let mut left: Vec<Instance> = Vec::new();
    for (f, here) in by_frame {
        let refs = ref_rows.get(&f).cloned().unwrap_or_default();
        let mut taken = vec![false; here.len()];
        if !refs.is_empty() {
            let cost: Vec<Vec<f64>> = here
                .iter()
                .map(|n| {
                    let i = &inst[*n];
                    let mine = one_frame(&result.tracks[&i.track], i.row, 1);
                    refs.iter()
                        .map(|(rt, rr)| {
                            if outlines.get(rt).is_some_and(|o| !inside(o, i.pos)) {
                                return f64::INFINITY;
                            }
                            let theirs = one_frame(&reference.tracks[rt], *rr, 0);
                            // Every keypoint both show when too few are confident (a dim camera).
                            let d =
                                epipolar_cost_with(&theirs, &mine, ref_cam, cam, 0.3, MIN_POINTS);
                            if d.is_finite() {
                                d
                            } else {
                                epipolar_cost_with(
                                    &theirs,
                                    &mine,
                                    ref_cam,
                                    cam,
                                    f64::NEG_INFINITY,
                                    MIN_POINTS,
                                )
                            }
                        })
                        .collect()
                })
                .collect();
            for (a, b) in assign(&cost, gate)? {
                let i = &inst[here[a]];
                matched
                    .entry(refs[b].0)
                    .or_default()
                    .push((f, i.track, i.row));
                taken[a] = true;
            }
        }
        left.extend(
            here.iter()
                .zip(&taken)
                .filter(|(_, t)| !**t)
                .map(|(n, _)| inst[*n].clone()),
        );
    }
    let mut groups: Vec<Vec<(usize, i64, usize)>> = Vec::new();
    link(&left, &mut groups, max_gap)?;
    let first = reference.tracks.keys().max().map_or(0, |m| m + 1);
    let mut tracks: BTreeMap<i64, TrackOut> = matched
        .into_iter()
        .map(|(tid, rows)| (tid, gather(&result.tracks, rows, tid)))
        .collect();
    for (g, rows) in groups.into_iter().enumerate() {
        let id = first + g as i64;
        tracks.insert(id, gather(&result.tracks, rows, id));
    }
    Ok(VideoOut {
        tracks,
        ..result.clone()
    })
}

/// `identities_by_id`: global ids once every view follows the top view ([`follow`]): a track
/// carrying a top-view track's id is that animal; the tracks of other views that matched nothing
/// are each their own. Numbered like [`super::fusion::fuse_identities`], most frames first.
pub fn identities_by_id(tracks: &[ViewTrack], top: usize) -> super::fusion::Identities {
    let reference: std::collections::BTreeSet<i64> = tracks
        .iter()
        .filter(|t| t.view == top)
        .map(|t| t.track_id)
        .collect();
    // (is a reference id, view or 0, track id) -> members, in first-seen order
    let mut keys: Vec<(bool, usize, i64)> = Vec::new();
    let mut members: BTreeMap<(bool, usize, i64), Vec<&ViewTrack>> = BTreeMap::new();
    for t in tracks {
        let key = if reference.contains(&t.track_id) {
            (true, 0, t.track_id)
        } else {
            (false, t.view, t.track_id)
        };
        if !members.contains_key(&key) {
            keys.push(key);
        }
        members.entry(key).or_default().push(t);
    }
    let size =
        |k: &(bool, usize, i64)| -> usize { members[k].iter().map(|t| t.frames.len()).sum() };
    // A stable sort by frames covered, as Python's `sorted` keeps first-seen order on ties.
    keys.sort_by_key(|k| std::cmp::Reverse(size(k)));
    let mut out = super::fusion::Identities::new();
    for (g, k) in keys.iter().enumerate() {
        for t in &members[k] {
            out.insert((t.view, t.track_id), g);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: usize = 100;
    const CUPS: [Cup; 2] = [(-0.33, 0.0, 0.08, 0.15), (0.33, 0.0, 0.08, 0.15)];

    fn top() -> Camera {
        Camera::look_at(
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            600.0,
            (640, 480),
            None,
            "top",
        )
    }

    fn track(id: i64, positions: &[[f64; 2]], cam: &Camera) -> TrackOut {
        let k = CANONICAL_NAMES.len();
        let spine = CANONICAL_NAMES
            .iter()
            .position(|n| *n == "spine_mid")
            .unwrap();
        let mut kp = vec![f64::NAN; T * k * 2];
        let mut boxes = Vec::new();
        for (t, p) in positions.iter().enumerate() {
            let uv = cam.project(&[p[0], p[1], 0.0]);
            kp[(t * k + spine) * 2] = uv[0];
            kp[(t * k + spine) * 2 + 1] = uv[1];
            boxes.extend([uv[0] - 20.0, uv[1] - 20.0, uv[0] + 20.0, uv[1] + 20.0]);
        }
        TrackOut {
            id,
            frames: (0..T).collect(),
            boxes,
            keypoints: kp,
            conf: vec![0.8; T * k],
            ..TrackOut::default()
        }
    }

    /// `tests/test_cups.py::test_floor_points_invert_the_projection_and_the_top_camera_is_found`.
    #[test]
    fn floor_points_invert_the_projection() {
        let cam = top();
        for xy in [[0.2, -0.1], [-0.3, 0.25]] {
            let p = floor_point(&cam, cam.project(&[xy[0], xy[1], 0.0]), 0.0);
            assert!(
                (p[0] - xy[0]).abs() < 1e-9 && (p[1] - xy[1]).abs() < 1e-9,
                "{p:?}"
            );
        }
        let side = Camera::look_at(
            [0.0, -2.0, 0.3],
            [0.0, 0.0, 0.1],
            [0.0, 0.0, 1.0],
            600.0,
            (640, 480),
            None,
            "side",
        );
        assert_eq!(top_view(&[side, cam]), 1);
    }

    /// `tests/test_cups.py::test_a_free_animal_that_took_the_caged_animals_identity_is_one_track_again`.
    #[test]
    fn a_free_animal_that_took_the_caged_animals_identity_is_one_track_again() {
        let cam = top();
        let caged = vec![[-0.33, 0.01]; T];
        let free: Vec<[f64; 2]> = (0..T)
            .map(|t| [-0.1 + 0.4 * t as f64 / T as f64, 0.2])
            .collect();
        let swap = |a: &[[f64; 2]], b: &[[f64; 2]]| [&a[..50], &b[50..]].concat();
        let tracks = BTreeMap::from([
            (0, track(0, &swap(&free, &caged), &cam)),
            (1, track(1, &swap(&caged, &free), &cam)),
        ]);
        let result = VideoOut {
            tracks,
            n_frames: T,
            ..VideoOut::default()
        };
        let cups = CUPS;
        let (out, under) = split_caged(&result, &cam, &cups, 90).unwrap();
        assert_eq!(
            under.keys().copied().collect::<Vec<_>>(),
            [0],
            "only cup L holds an animal"
        );
        let k = CANONICAL_NAMES.len();
        let spine = CANONICAL_NAMES
            .iter()
            .position(|n| *n == "spine_mid")
            .unwrap();
        let at = |tr: &TrackOut, t: usize| {
            floor_point(
                &cam,
                [
                    tr.keypoints[(t * k + spine) * 2],
                    tr.keypoints[(t * k + spine) * 2 + 1],
                ],
                0.0,
            )
        };
        let cup = &out.tracks[&under[&0]];
        assert_eq!(cup.frames.len(), T);
        let rest: Vec<&TrackOut> = out.tracks.values().filter(|t| t.id != under[&0]).collect();
        assert_eq!(rest.len(), 1, "the free animal is one track");
        assert_eq!(rest[0].frames.len(), T);
        for t in 0..T {
            let (c, f) = (at(cup, t), at(rest[0], t));
            assert!((c[0] - caged[t][0]).abs() < 1e-9 && (c[1] - caged[t][1]).abs() < 1e-9);
            assert!((f[0] - free[t][0]).abs() < 1e-9 && (f[1] - free[t][1]).abs() < 1e-9);
        }
    }

    fn side() -> Camera {
        Camera::look_at(
            [0.0, -2.0, 0.3],
            [0.0, 0.0, 0.1],
            [0.0, 0.0, 1.0],
            600.0,
            (640, 480),
            None,
            "side",
        )
    }

    /// `tests/test_cups.py::animal`: four body points of an animal at `xy` facing +x.
    fn animal_track(id: i64, positions: &[[f64; 2]], cam: &Camera) -> TrackOut {
        let k = CANONICAL_NAMES.len();
        let idx = |n: &str| CANONICAL_NAMES.iter().position(|m| *m == n).unwrap();
        let mut kp = vec![f64::NAN; T * k * 2];
        let mut boxes = Vec::new();
        for (t, p) in positions.iter().enumerate() {
            for (name, dx, z) in [
                ("nose", 0.05, 0.03),
                ("neck", 0.025, 0.035),
                ("spine_mid", 0.0, 0.03),
                ("tail_base", -0.05, 0.02),
            ] {
                let uv = cam.project(&[p[0] + dx, p[1], z]);
                kp[(t * k + idx(name)) * 2] = uv[0];
                kp[(t * k + idx(name)) * 2 + 1] = uv[1];
            }
            let c = [
                kp[(t * k + idx("spine_mid")) * 2],
                kp[(t * k + idx("spine_mid")) * 2 + 1],
            ];
            boxes.extend([c[0] - 20.0, c[1] - 20.0, c[0] + 20.0, c[1] + 20.0]);
        }
        TrackOut {
            id,
            frames: (0..T).collect(),
            boxes,
            keypoints: kp,
            conf: vec![0.8; T * k],
            ..TrackOut::default()
        }
    }

    fn video(tracks: Vec<TrackOut>) -> VideoOut {
        VideoOut {
            tracks: tracks.into_iter().map(|t| (t.id, t)).collect(),
            n_frames: T,
            ..VideoOut::default()
        }
    }

    fn spine_at(tr: &TrackOut, row: usize) -> Option<[f64; 2]> {
        let k = CANONICAL_NAMES.len();
        let s = CANONICAL_NAMES
            .iter()
            .position(|n| *n == "spine_mid")
            .unwrap();
        let p = [
            tr.keypoints[(row * k + s) * 2],
            tr.keypoints[(row * k + s) * 2 + 1],
        ];
        p[0].is_finite().then_some(p)
    }

    /// `tests/test_cups.py::test_the_side_view_follows_the_top_views_animals_through_its_own_identity_swaps`.
    #[test]
    fn the_side_view_follows_the_top_views_animals_through_its_own_identity_swaps() {
        let (top, side) = (top(), side());
        let caged = vec![[-0.33, 0.01]; T];
        let free: Vec<[f64; 2]> = (0..T)
            .map(|t| [-0.1 + 0.4 * t as f64 / T as f64, -0.2])
            .collect();
        let reference = video(vec![
            animal_track(7, &caged, &top),
            animal_track(9, &free, &top),
        ]);
        let swap = |a: &[[f64; 2]], b: &[[f64; 2]]| [&a[..50], &b[50..]].concat();
        let a = animal_track(0, &swap(&free, &caged), &side);
        let mut b = animal_track(1, &swap(&caged, &free), &side);
        let k = CANONICAL_NAMES.len();
        for t in (0..50).step_by(5) {
            b.keypoints[t * k * 2..(t + 1) * k * 2].fill(f64::NAN);
        }
        let cups = BTreeMap::from([(7, CUPS[0])]);
        let out = follow(
            &video(vec![a, b]),
            &side,
            &reference,
            &top,
            &cups,
            FOLLOW_GATE,
            90,
        )
        .unwrap();
        assert_eq!(out.tracks.keys().copied().collect::<Vec<_>>(), [7, 9]);
        let expect_caged = animal_track(7, &caged, &side);
        let expect_free = animal_track(9, &free, &side);
        for (tid, expect, seen) in [(7, &expect_caged, T - 10), (9, &expect_free, T)] {
            let tr = &out.tracks[&tid];
            let mut n = 0;
            for (r, f) in tr.frames.iter().enumerate() {
                if let Some(p) = spine_at(tr, r) {
                    let q = spine_at(expect, *f).unwrap();
                    assert!((p[0] - q[0]).abs() < 1e-9 && (p[1] - q[1]).abs() < 1e-9);
                    n += 1;
                }
            }
            assert_eq!(n, seen, "track {tid}");
        }
    }

    /// `tests/test_cups.py::test_a_free_animal_in_front_of_a_cup_is_not_taken_for_the_animal_inside`.
    #[test]
    fn a_free_animal_in_front_of_a_cup_is_not_taken_for_the_animal_inside() {
        let (top, side) = (top(), side());
        let mut free_top = animal_track(9, &vec![[0.2, -0.2]; T], &top);
        free_top.keypoints.fill(f64::NAN);
        let reference = video(vec![
            animal_track(7, &vec![[-0.33, 0.01]; T], &top),
            free_top,
        ]);
        let seen = video(vec![animal_track(0, &vec![[0.2, -0.2]; T], &side)]);
        let cups = BTreeMap::from([(7, CUPS[0])]);
        let out = follow(&seen, &side, &reference, &top, &cups, 1e6, 90).unwrap();
        assert!(!out.tracks.contains_key(&7));
    }

    /// `tests/test_cups.py::test_a_dim_side_view_is_still_matched_on_its_keypoints`.
    #[test]
    fn a_dim_side_view_is_still_matched_on_its_keypoints() {
        let (top, side) = (top(), side());
        let free: Vec<[f64; 2]> = (0..T)
            .map(|t| [-0.1 + 0.4 * t as f64 / T as f64, -0.2])
            .collect();
        let reference = video(vec![
            animal_track(7, &vec![[-0.33, 0.01]; T], &top),
            animal_track(9, &free, &top),
        ]);
        let mut dim = animal_track(0, &free, &side);
        dim.conf.fill(0.2);
        let cups = BTreeMap::from([(7, CUPS[0])]);
        let out = follow(
            &video(vec![dim]),
            &side,
            &reference,
            &top,
            &cups,
            FOLLOW_GATE,
            90,
        )
        .unwrap();
        assert_eq!(out.tracks.keys().copied().collect::<Vec<_>>(), [9]);
        assert_eq!(out.tracks[&9].frames.len(), T);
    }

    /// `tests/test_cups.py::test_a_lone_free_animal_stays_one_track_through_a_long_jump`.
    #[test]
    fn a_lone_free_animal_stays_one_track_through_a_long_jump() {
        let cam = top();
        let nan = [f64::NAN, f64::NAN];
        let first: Vec<[f64; 2]> = (0..T)
            .map(|t| if t < 50 { [-0.1, 0.2] } else { nan })
            .collect();
        let second: Vec<[f64; 2]> = (0..T)
            .map(|t| if t < 50 { nan } else { [0.25, -0.2] })
            .collect();
        let result = video(vec![track(0, &first, &cam), track(1, &second, &cam)]);
        let (out, _) = split_caged(&result, &cam, &CUPS, 90).unwrap();
        assert_eq!(out.tracks.len(), 1);
        assert_eq!(out.tracks.values().next().unwrap().frames.len(), T);
    }

    /// `tests/test_cups.py::test_identities_come_from_the_ids_the_views_follow`.
    #[test]
    fn identities_come_from_the_ids_the_views_follow() {
        let vt = |view: usize, track_id: i64, n: usize| ViewTrack {
            view,
            track_id,
            frames: (0..n).collect(),
            keypoints: vec![vec![[0.0; 2]; CANONICAL_NAMES.len()]; n],
            conf: vec![vec![1.0; CANONICAL_NAMES.len()]; n],
        };
        let ids = identities_by_id(
            &[
                vt(0, 7, 90),
                vt(0, 9, 100),
                vt(1, 9, 80),
                vt(1, 7, 5),
                vt(1, 10, 30),
            ],
            0,
        );
        let expect: Vec<((usize, i64), usize)> = vec![
            ((0, 7), 1),
            ((0, 9), 0),
            ((1, 7), 1),
            ((1, 9), 0),
            ((1, 10), 2),
        ];
        assert_eq!(ids.into_iter().collect::<Vec<_>>(), expect);
    }
}
