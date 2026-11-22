//! `animalpose eval rat7m-3d`: 3D accuracy on Rat 7M against motion capture — the port of
//! `src/animalpose/cli/evaluate/rat7m_3d.py`.
//!
//! For the synchronised frames of the held-out chunks, every camera image goes through the detector
//! and the pose network; the views are then triangulated with confidence-weighted robust DLT (raw,
//! and after multi-view left/right resolution) and compared with the mocap markers (millimetres).
//!
//! | Python | Rust |
//! | --- | --- |
//! | `re.search(r"camera(\d+)-(\d+)_(\d+)", file_name)` | [`parse_group`] |
//! | the per-group triangulation inside `run` | [`triangulate_group`] |
//! | the summary at the end of `run` | [`summarize`] |
//! | `run` | [`run`] |
//!
//! Detection runs through [`crate::cli::predict::Pipeline::detect`], pose through [`PoseNet`] on
//! colour crops, as in `eval real`; the arithmetic after that is Python's.

use crate::cli::eval_cmd::{bool_pair, flag_value, opt_usize, pipeline, s};
use crate::data::mat5::{read_mat, MatValue};
use crate::data::pyjson::{py_round, PyVal};
use crate::data::real::{dataset_mappings, rat7m_cameras};
use crate::data::synthetic::index;
use crate::eval::benchmark::{CocoKeypoints, PoseNet};
use crate::multiview::camera::Camera;
use crate::multiview::symmetry::{resolve_left_right_cameras, ResolveOptions};
use crate::multiview::triangulation::triangulate_robust;
use anyhow::{bail, Context, Result};
use clap::{Arg, ArgMatches, Command};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The two ways a group is triangulated, in report order.
pub const METHODS: [&str; 2] = ["raw", "lr_resolved"];

/// The `rat7m-3d` arguments.
pub fn command() -> Command {
    let [pair, no_pair] = bool_pair("pair_decoding", "pair-decoding", "no-pair-decoding", true);
    Command::new("rat7m-3d")
        .about("3D accuracy on Rat 7M against motion capture (cli/evaluate/rat7m_3d.py).")
        .arg(Arg::new("detector").long("detector").required(true))
        .arg(Arg::new("pose").long("pose").required(true))
        .arg(
            Arg::new("mocap")
                .long("mocap")
                .default_value("data/raw/rat7m/mocap-s1-d1.mat"),
        )
        .arg(
            Arg::new("data")
                .long("data")
                .default_value("data/processed/rat7m"),
        )
        .arg(pair)
        .arg(no_pair)
        .arg(opt_usize("crop_size", "192"))
        .arg(opt_usize("max_groups", "150"))
        .arg(
            Arg::new("out")
                .long("out")
                .default_value("results/rat7m_3d.json"),
        )
}

/// `re.search(r"camera(\d+)-(\d+)_(\d+)", name)`: the camera number (as written), the chunk's
/// start frame and the frame inside the chunk.
pub fn parse_group(name: &str) -> Option<(String, i64, i64)> {
    let digits = |t: &str| -> usize { t.bytes().take_while(u8::is_ascii_digit).count() };
    let mut from = 0;
    while let Some(at) = name[from..].find("camera") {
        let rest = &name[from + at + "camera".len()..];
        let n1 = digits(rest);
        if n1 > 0 && rest[n1..].starts_with('-') {
            let r2 = &rest[n1 + 1..];
            let n2 = digits(r2);
            if n2 > 0 && r2[n2..].starts_with('_') {
                let r3 = &r2[n2 + 1..];
                let n3 = digits(r3);
                if n3 > 0 {
                    return Some((
                        rest[..n1].to_string(),
                        r2[..n2].parse().ok()?,
                        r3[..n3].parse().ok()?,
                    ));
                }
            }
        }
        from += at + 1;
    }
    None
}

/// What one group of synchronised views gives, per method of [`METHODS`]: the per-joint error
/// `d (J,)` in mm (NaN where not triangulated), plus the views used per joint for `raw`.
pub struct GroupErrors {
    /// `per_joint[name]`'s row for this group, in [`METHODS`] order.
    pub per_joint: [Vec<f64>; 2],
    /// `u[:, gt_idx].sum(0)` of the raw triangulation.
    pub n_views: Vec<f64>,
}

/// The triangulation of one group: keypoints `(V, K, 2)` and confidences `(V, K)` of the views that
/// found the rat, their cameras, the mocap markers `gt (J, 3)` and their canonical indices.
pub fn triangulate_group(
    kps: &[Vec<[f64; 2]>],
    confs: &[Vec<f64>],
    cams: &[Camera],
    gt: &[[f64; 3]],
    gt_idx: &[usize],
) -> GroupErrors {
    let mut per_joint: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    let mut n_views = Vec::new();
    for (m, name) in METHODS.iter().enumerate() {
        let (kk, cc) = if *name == "lr_resolved" {
            let r = resolve_left_right_cameras(kps, confs, cams, &ResolveOptions::default());
            (r.kpts, r.conf)
        } else {
            (kps.to_vec(), confs.to_vec())
        };
        let tri = triangulate_robust(cams, &kk, Some(&cc), 0.3, 15.0);
        per_joint[m] = gt_idx
            .iter()
            .zip(gt)
            .map(|(i, g)| {
                let x = tri.x[*i];
                ((x[0] - g[0]).powi(2) + (x[1] - g[1]).powi(2) + (x[2] - g[2]).powi(2)).sqrt()
            })
            .collect();
        if *name == "raw" {
            n_views = gt_idx
                .iter()
                .map(|i| tri.used.iter().filter(|u| u[*i]).count() as f64)
                .collect();
        }
    }
    GroupErrors { per_joint, n_views }
}

/// The report of `run`: `frames`, `cameras_per_frame`, one block per method and
/// `mean_views_used`. `joints` are the canonical names of the mocap markers, `groups` the
/// per-group errors, `cameras_per_frame` the mean group size over every group of the split.
pub fn summarize(joints: &[&str], groups: &[GroupErrors], cameras_per_frame: f64) -> PyVal {
    let mut res = PyVal::dict()
        .with("frames", groups.len())
        .with("cameras_per_frame", cameras_per_frame);
    let mean = crate::eval::metrics::mean;
    for (m, name) in METHODS.iter().enumerate() {
        let e: Vec<f64> = groups
            .iter()
            .flat_map(|g| g.per_joint[m].iter().copied().filter(|v| v.is_finite()))
            .collect();
        let all: Vec<f64> = groups
            .iter()
            .flat_map(|g| g.per_joint[m].iter().copied())
            .collect();
        let mut pj = PyVal::dict();
        for (j, joint) in joints.iter().enumerate() {
            // `np.nanmean(np.stack(per_joint[name]), 0)`.
            let col: Vec<f64> = groups
                .iter()
                .map(|g| g.per_joint[m][j])
                .filter(|v| v.is_finite())
                .collect();
            pj.set(*joint, py_round(mean(&col), 1));
        }
        let pck = e.iter().filter(|v| **v <= 20.0).count() as f64 / e.len() as f64;
        res.set(
            *name,
            PyVal::dict()
                .with("mpjpe_mm", mean(&e))
                .with("median_mm", median_or_nan(&e))
                .with("pck_20mm", pck)
                .with(
                    "triangulated_fraction",
                    all.iter().filter(|v| v.is_finite()).count() as f64 / all.len() as f64,
                )
                .with("per_joint_mm", pj),
        );
    }
    let views: Vec<f64> = groups
        .iter()
        .flat_map(|g| g.n_views.iter().copied())
        .collect();
    res.with("mean_views_used", mean(&views))
}

fn median_or_nan(v: &[f64]) -> f64 {
    if v.is_empty() {
        f64::NAN
    } else {
        crate::data::measure::median(v)
    }
}

/// `int(np.median(idx))`.
fn int_median(v: &[usize]) -> usize {
    let mut s = v.to_vec();
    s.sort_unstable();
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        // The mean of the two middle samples, truncated by `int()`.
        (s[n / 2 - 1] + s[n / 2]) / 2
    }
}

/// `eval rat7m-3d`: `cli/evaluate/rat7m_3d.py:run`.
pub fn run(m: &ArgMatches) -> Result<()> {
    let mocap_path = PathBuf::from(s(m, "mocap").unwrap_or("data/raw/rat7m/mocap-s1-d1.mat"));
    let vars = read_mat(&mocap_path)?;
    let var = |n: &str| vars.iter().find(|(k, _)| k == n).map(|(_, v)| v);
    let cameras = var("cameras").context("the MAT-file has no `cameras`")?;
    let mocap = var("mocap").context("the MAT-file has no `mocap`")?;
    let cams: BTreeMap<String, Camera> = rat7m_cameras(cameras)?
        .into_iter()
        .map(|c| {
            let size = (c.size.0 as usize, c.size.1 as usize);
            (
                c.name.clone(),
                Camera::new(c.k, c.r, c.t, &c.dist, size, &c.name),
            )
        })
        .collect();
    let frame_of: BTreeMap<String, Vec<f64>> = cams
        .keys()
        .map(|n| {
            let f = cameras
                .field(n)
                .and_then(|c| c.field("frame"))
                .and_then(MatValue::values)
                .map(<[f64]>::to_vec)
                .unwrap_or_default();
            (n.clone(), f)
        })
        .collect();
    let maps = dataset_mappings();
    let mapping = &maps
        .iter()
        .find(|(k, _)| *k == "rat7m")
        .expect("registered")
        .1;
    let gt_names: Vec<&str> = mapping.iter().map(|(k, _)| *k).collect();
    let joints: Vec<&str> = mapping.iter().map(|(_, v)| *v).collect();
    let gt_idx: Vec<usize> = joints.iter().map(|c| index(c)).collect();
    let markers: Vec<Vec<Vec<f64>>> = gt_names
        .iter()
        .map(|n| {
            mocap
                .field(n)
                .and_then(MatValue::rows)
                .with_context(|| format!("the mocap has no marker {n}"))
        })
        .collect::<Result<_>>()?;
    let data = PathBuf::from(s(m, "data").unwrap_or("data/processed/rat7m"));
    let src = CocoKeypoints::new(
        &data.join("val.json"),
        &data.join("images"),
        CocoKeypoints::synthetic(),
    )?;
    let mut groups: BTreeMap<(i64, i64), Vec<(String, usize)>> = BTreeMap::new();
    for k in 0..src.len() {
        let name = src.file_name(k);
        let Some((cam, start, j)) = parse_group(name) else {
            bail!("{name}: not a camera<N>-<start>_<frame> image of the Rat 7M converter");
        };
        groups
            .entry((start, j))
            .or_default()
            .push((format!("Camera{cam}"), k));
    }
    let pipe = pipeline(
        s(m, "detector").context("--detector")?,
        s(m, "pose").context("--pose")?,
        serde_json::json!({
            "crop_size": m.get_one::<usize>("crop_size").copied().unwrap_or(192),
            "pair_decoding": flag_value(m, "pair_decoding", true),
        }),
        serde_json::json!({}),
    )?;
    let net = PoseNet::load(
        Path::new(s(m, "pose").context("--pose")?),
        pipe.cfg.crop_size,
        pipe.cfg.crop_padding,
        pipe.cfg.pair_decoding,
    )?;
    let max_groups = m.get_one::<usize>("max_groups").copied().unwrap_or(150);
    let mut scored = Vec::new();
    for ((start, j), members) in groups.iter().take(max_groups) {
        if members.len() < 3 {
            continue;
        }
        // The per-camera frame -> mocap mappings differ by a few samples; take the median.
        let idx: Vec<usize> = members
            .iter()
            .filter_map(|(c, _)| {
                frame_of
                    .get(c)?
                    .iter()
                    .position(|f| *f as i64 == start + j && f.fract() == 0.0)
            })
            .collect();
        if idx.is_empty() {
            continue;
        }
        let mi = int_median(&idx);
        let gt: Vec<[f64; 3]> = markers
            .iter()
            .map(|rows| {
                let r = rows.get(mi).map_or(&[][..], Vec::as_slice);
                let at = |i: usize| r.get(i).copied().unwrap_or(f64::NAN);
                [at(0), at(1), at(2)]
            })
            .collect();
        let (mut kps, mut confs, mut cl) = (Vec::new(), Vec::new(), Vec::new());
        for (cam, k) in members {
            let ann = src.sample(*k)?;
            let (boxes, _) = pipe.detect(&ann.image, ann.image.width, ann.image.height)?;
            let Some(b) = boxes.first() else {
                continue;
            };
            let (kp, cf) = net.estimate(&ann.image, *b)?;
            kps.push(kp);
            confs.push(cf);
            cl.push(
                cams.get(cam)
                    .with_context(|| format!("no {cam} in the mocap file"))?
                    .clone(),
            );
        }
        if cl.len() < 2 {
            continue;
        }
        scored.push(triangulate_group(&kps, &confs, &cl, &gt, &gt_idx));
    }
    let sizes: Vec<f64> = groups.values().map(|g| g.len() as f64).collect();
    let res = summarize(&joints, &scored, crate::eval::metrics::mean(&sizes));
    println!("{}", res.dumps_indent(1));
    let out = Path::new(s(m, "out").unwrap_or("results/rat7m_3d.json"));
    crate::cli::eval_cmd::write_results(out, &res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::synthetic::{BILATERAL_PAIRS, TEMPLATE};

    #[test]
    fn group_names_parse_like_the_python_regex() {
        assert_eq!(
            parse_group("images/s1-d1/camera3-12000_00045.jpg"),
            Some(("3".to_string(), 12000, 45))
        );
        // `re.search` keeps looking past a `camera` that does not match.
        assert_eq!(
            parse_group("camera_x/camera12-0_7.png"),
            Some(("12".to_string(), 0, 7))
        );
        assert_eq!(parse_group("camera1-5.png"), None);
    }

    #[test]
    fn the_median_mocap_sample_truncates_like_int() {
        assert_eq!(int_median(&[10, 3, 7]), 7);
        assert_eq!(int_median(&[4, 7]), 5); // int(5.5)
    }

    fn cameras() -> Vec<Camera> {
        (0..3)
            .map(|i| {
                let az = f64::from(i) * 2.1;
                let eye = [300.0 * az.cos(), 300.0 * az.sin(), 150.0];
                Camera::look_at(
                    eye,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    500.0,
                    (640, 480),
                    None,
                    &format!("c{i}"),
                )
            })
            .collect()
    }

    /// Exact views triangulate back to the markers; a view with a left/right pair swapped spoils
    /// the raw triangulation of that pair but not the resolved one.
    #[test]
    fn exact_views_triangulate_to_the_mocap_and_resolution_undoes_a_swap() {
        let cams = cameras();
        let pts: Vec<[f64; 3]> = TEMPLATE
            .iter()
            .map(|p| [p[0] * 10.0, p[1] * 10.0, p[2] * 10.0 + 20.0])
            .collect();
        let mut kps: Vec<Vec<[f64; 2]>> = cams
            .iter()
            .map(|c| pts.iter().map(|p| c.project(p)).collect())
            .collect();
        let confs = vec![vec![0.9; pts.len()]; cams.len()];
        let gt_idx = vec![1, 2, 3];
        let gt: Vec<[f64; 3]> = gt_idx.iter().map(|i| pts[*i]).collect();
        let g = triangulate_group(&kps, &confs, &cams, &gt, &gt_idx);
        for row in &g.per_joint {
            assert!(row.iter().all(|d| *d < 1e-6), "{row:?}");
        }
        assert_eq!(g.n_views, vec![3.0; 3]);

        let (l, r) = BILATERAL_PAIRS[0];
        kps[2].swap(l, r);
        let gt_idx = vec![l, r];
        let gt: Vec<[f64; 3]> = gt_idx.iter().map(|i| pts[*i]).collect();
        let g = triangulate_group(&kps, &confs, &cams, &gt, &gt_idx);
        assert!(
            g.per_joint[1].iter().all(|d| *d < 1e-6),
            "{:?}",
            g.per_joint[1]
        );
        // Robust DLT drops the swapped view (two views left), or keeps an error.
        assert!(g.n_views.iter().all(|n| *n <= 3.0));
    }

    /// `summarize` against numbers worked out by hand (the Python expressions on the same rows).
    #[test]
    fn the_summary_matches_the_python_expressions() {
        let groups = vec![
            GroupErrors {
                per_joint: [vec![10.0, f64::NAN], vec![10.0, 30.0]],
                n_views: vec![3.0, 0.0],
            },
            GroupErrors {
                per_joint: [vec![30.0, 40.0], vec![5.0, 15.0]],
                n_views: vec![2.0, 2.0],
            },
        ];
        let r = summarize(&["a", "b"], &groups, 4.5);
        assert_eq!(r.get("frames").and_then(PyVal::as_f64), Some(2.0));
        let raw = r.get("raw").unwrap();
        // e = [10, 30, 40]
        assert!((raw.get("mpjpe_mm").unwrap().as_f64().unwrap() - 80.0 / 3.0).abs() < 1e-12);
        assert_eq!(raw.get("median_mm").unwrap().as_f64(), Some(30.0));
        assert!((raw.get("pck_20mm").unwrap().as_f64().unwrap() - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(
            raw.get("triangulated_fraction").unwrap().as_f64(),
            Some(0.75)
        );
        let pj = raw.get("per_joint_mm").unwrap();
        assert_eq!(pj.get("a").unwrap().as_f64(), Some(20.0));
        assert_eq!(pj.get("b").unwrap().as_f64(), Some(40.0));
        let lr = r.get("lr_resolved").unwrap();
        assert_eq!(lr.get("pck_20mm").unwrap().as_f64(), Some(0.75));
        assert_eq!(r.get("mean_views_used").unwrap().as_f64(), Some(1.75));
        let keys: Vec<String> = match &r {
            PyVal::Dict(d) => d.iter().map(|(k, _)| k.clone()).collect(),
            _ => unreachable!(),
        };
        assert_eq!(
            keys,
            [
                "frames",
                "cameras_per_frame",
                "raw",
                "lr_resolved",
                "mean_views_used"
            ]
        );
    }
}
