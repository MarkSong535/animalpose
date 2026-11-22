//! The mirror-mouse checks of side-view paw identity: `animalpose eval mirror-paws` (labelled
//! frames, `src/animalpose/cli/evaluate/mirror_paws.py`) and `animalpose eval mirror-videos`
//! (unlabelled videos, `src/animalpose/cli/evaluate/mirror_videos.py`).
//!
//! | Python | Rust |
//! | --- | --- |
//! | `mirror_paws.PAIRS` / `score` / `run` | [`PAIRS`] / [`score_paws`] / [`run_paws`] |
//! | `mirror_videos.PAWS` / `run` | [`PAWS`] / [`run_videos`] |
//! | the per-video scoring inside `mirror_videos.run` | [`score_video`] |
//!
//! The bottom view shares the side view's horizontal image axis ([`F_SHARED_X`]); its keypoints are
//! moved below [`MIRROR_SPLIT_Y`] before the left/right resolution, as in Python.
//!
//! Detection runs through [`Pipeline::detect`], pose through [`PoseNet`] on colour crops cut as
//! `cv2.warpAffine` cuts them, as in the other harnesses.
//!
//! `// differs from Python:` videos are decoded by `ffmpeg` ([`crate::data::video`]) instead of
//! `cv2.VideoCapture` (colours agree to a grey level or two), and the per-video lines print the
//! numbers as JSON rather than as a Python `dict` repr.

use crate::algos::geometry::Box4;
use crate::algos::image::Bgr;
use crate::cli::eval_cmd::{opt_f64, opt_usize, pipeline, read_results, s, stem, write_results};
use crate::cli::pairs::resolve_pair_identity;
use crate::cli::predict::Pipeline;
use crate::data::pyjson::{float_repr, py_round, PyVal};
use crate::data::real::MIRROR_SPLIT_Y;
use crate::data::synthetic::{index, CANONICAL_NAMES, NUM_KEYPOINTS};
use crate::eval::benchmark::{py_float, CocoKeypoints, PoseNet};
use crate::multiview::symmetry::{bilateral_pairs, resolve_left_right, ResolveOptions, F_SHARED_X};
use anyhow::{Context, Result};
use clap::{Arg, ArgMatches, Command};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// `mirror_paws.PAIRS`: the front and hind paw pairs, `(left, right)`.
pub fn pairs() -> [(usize, usize); 2] {
    [
        (index("left_front_paw"), index("right_front_paw")),
        (index("left_hind_paw"), index("right_hind_paw")),
    ]
}

/// `mirror_videos.PAWS`: the left keypoints of the bilateral pairs that are scored.
pub const PAWS: [&str; 2] = ["left_front_paw", "left_hind_paw"];

/// `resolve_left_right(K, C, {(0, 1): F_SHARED_X}, view_priority=[1, 0])` for one side and one
/// bottom view (bottom keypoints in bottom-image pixels).
fn resolve_with_bottom(
    side: &[[f64; 2]],
    side_conf: &[f64],
    bottom: &[[f64; 2]],
    bottom_conf: &[f64],
) -> crate::multiview::symmetry::Resolved {
    let shifted: Vec<[f64; 2]> = bottom
        .iter()
        .map(|p| [p[0], p[1] + f64::from(MIRROR_SPLIT_Y)])
        .collect();
    let mut f = BTreeMap::new();
    f.insert((0, 1), F_SHARED_X);
    resolve_left_right(
        &[side.to_vec(), shifted],
        &[side_conf.to_vec(), bottom_conf.to_vec()],
        &f,
        &ResolveOptions {
            view_priority: Some(vec![1, 0]),
            ..ResolveOptions::default()
        },
    )
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// `max(w, h)` of a box.
fn box_size(b: Box4) -> f64 {
    (b[2] - b[0]).max(b[3] - b[1])
}

// -------------------------------------------------------------------------------- mirror-paws

/// The `mirror-paws` arguments.
pub fn paws_command() -> Command {
    Command::new("mirror-paws")
        .about("Side-view paw identity on mirror-mouse OOD (cli/evaluate/mirror_paws.py).")
        .arg(Arg::new("pose").long("pose").required(true))
        .arg(
            Arg::new("detector")
                .long("detector")
                .default_value("weights/detector_general.pt"),
        )
        .arg(
            Arg::new("data")
                .long("data")
                .default_value("data/processed/mirror_mouse"),
        )
        .arg(Arg::new("split").long("split").default_value("val"))
        .arg(opt_usize("crop_size", "192"))
        .arg(Arg::new("tag").long("tag"))
        .arg(
            Arg::new("out")
                .long("out")
                .default_value("results/mirror_paws.json"),
        )
}

/// One scored side view: predicted and labelled keypoints `(K, 2)`, which are visible, box size.
#[derive(Clone, Debug)]
pub struct PawRow {
    /// Predicted keypoints.
    pub k: Vec<[f64; 2]>,
    /// Labelled keypoints.
    pub g: Vec<[f64; 2]>,
    /// `state == 2`.
    pub v: Vec<bool>,
    /// `max(w, h)` of the labelled box.
    pub s: f64,
}

/// `mirror_paws.score(rows)`: paw and whole-side PCK@0.1, and the shares of visible, separated
/// left/right pairs that collapsed onto one paw or came out swapped.
pub fn score_paws(rows: &[PawRow]) -> PyVal {
    let pairs = pairs();
    let paws: Vec<usize> = pairs.iter().flat_map(|(a, b)| [*a, *b]).collect();
    let (mut ok, mut n, mut ok_all, mut n_all) = (0usize, 0usize, 0usize, 0usize);
    let (mut coll, mut swap, mut npair) = (0usize, 0usize, 0usize);
    for r in rows {
        let hit: Vec<bool> =
            r.k.iter()
                .zip(&r.g)
                .map(|(k, g)| dist(*k, *g) <= 0.1 * r.s)
                .collect();
        for &j in &paws {
            if r.v[j] {
                n += 1;
                ok += usize::from(hit[j]);
            }
        }
        for (h, v) in hit.iter().zip(&r.v) {
            if *v {
                n_all += 1;
                ok_all += usize::from(*h);
            }
        }
        for &(a, b) in &pairs {
            if r.v[a] && r.v[b] && dist(r.g[a], r.g[b]) > 0.1 * r.s {
                npair += 1;
                coll += usize::from(dist(r.k[a], r.k[b]) < 0.04 * r.s);
                swap += usize::from(
                    dist(r.k[a], r.g[b]) <= 0.1 * r.s && dist(r.k[b], r.g[a]) <= 0.1 * r.s,
                );
            }
        }
    }
    let ratio = |a: usize, b: usize| a as f64 / b as f64;
    PyVal::dict()
        .with("paw_pck@0.1", ratio(ok, n))
        .with("side_pck@0.1", ratio(ok_all, n_all))
        .with("collapsed_pairs", ratio(coll, npair))
        .with("swapped_pairs", ratio(swap, npair))
        .with("n_paws", n)
}

/// `file_name.split("/", 1)[1]`: the image name without its split folder.
fn after_slash(name: &str) -> Result<&str> {
    name.split_once('/')
        .map(|(_, rest)| rest)
        .with_context(|| format!("{name}: expected <folder>/<image> file names"))
}

/// The detector pipeline and the colour-crop pose network of `PosePipeline(detector, pose,
/// PipelineConfig(crop_size=crop))`.
fn networks(m: &ArgMatches, pose: &str) -> Result<(Pipeline, PoseNet)> {
    let pipe = pipeline(
        s(m, "detector").unwrap_or("weights/detector_general.pt"),
        pose,
        serde_json::json!({"crop_size": m.get_one::<usize>("crop_size").copied().unwrap_or(192)}),
        serde_json::json!({}),
    )?;
    let net = PoseNet::load(
        Path::new(pose),
        pipe.cfg.crop_size,
        pipe.cfg.crop_padding,
        pipe.cfg.pair_decoding,
    )?;
    Ok((pipe, net))
}

/// `eval mirror-paws`: `cli/evaluate/mirror_paws.py:run`.
pub fn run_paws(m: &ArgMatches) -> Result<()> {
    let pose = s(m, "pose").context("--pose")?;
    let (_, mut net) = networks(m, pose)?;
    let data = PathBuf::from(s(m, "data").unwrap_or("data/processed/mirror_mouse"));
    let split = s(m, "split").unwrap_or("val");
    let images = data.join("images");
    let side = CocoKeypoints::new(
        &data.join(format!("side_{split}.json")),
        &images,
        CocoKeypoints::synthetic(),
    )?;
    let bot = CocoKeypoints::new(
        &data.join(format!("bottom_{split}.json")),
        &images,
        CocoKeypoints::synthetic(),
    )?;
    let mut bidx: BTreeMap<String, usize> = BTreeMap::new();
    for k in 0..bot.len() {
        bidx.insert(after_slash(bot.file_name(k))?.to_string(), k);
    }
    let names = ["argmax", "pairs", "argmax+bottom", "pairs+bottom"];
    let mut rows: Vec<Vec<PawRow>> = vec![Vec::new(); names.len()];
    for i in 0..side.len() {
        let a = side.sample(i)?;
        let name = after_slash(side.file_name(i))?;
        let b = match bidx.get(name) {
            Some(k) => Some(bot.sample(*k)?),
            None => None,
        };
        let g = a.keypoints[0].clone();
        let v: Vec<bool> = a.state[0].iter().map(|st| *st == 2).collect();
        let size = box_size(a.boxes[0]);
        for (d, dec) in ["argmax", "pairs"].iter().enumerate() {
            net.pair_decoding = *dec == "pairs";
            let (k, c) = net.estimate(&a.image, a.boxes[0])?;
            rows[d].push(PawRow {
                k: k.clone(),
                g: g.clone(),
                v: v.clone(),
                s: size,
            });
            let Some(b) = &b else {
                continue;
            };
            let (kb, cb) = net.estimate(&b.image, b.boxes[0])?;
            let res = resolve_with_bottom(&k, &c, &kb, &cb);
            rows[d + 2].push(PawRow {
                k: res.kpts[0].clone(),
                g: g.clone(),
                v: v.clone(),
                s: size,
            });
        }
    }
    let mut res = PyVal::dict();
    for (name, r) in names.iter().zip(&rows) {
        let sc = score_paws(r);
        let shown: Vec<String> = match &sc {
            PyVal::Dict(d) => d
                .iter()
                .filter(|(k, _)| k != "n_paws")
                .map(|(k, v)| format!("{k} {}", py_float(v.as_f64().unwrap_or(f64::NAN), 3)))
                .collect(),
            _ => Vec::new(),
        };
        println!("{name:<14} {}", shown.join(" "));
        res.set(*name, sc);
    }
    let out = PathBuf::from(s(m, "out").unwrap_or("results/mirror_paws.json"));
    let mut all = read_results(&out)?;
    all.set(s(m, "tag").map_or_else(|| stem(pose), str::to_string), res);
    write_results(&out, &all)
}

// ------------------------------------------------------------------------------ mirror-videos

/// The `mirror-videos` arguments.
pub fn videos_command() -> Command {
    Command::new("mirror-videos")
        .about("Side-view paw identity over time on unlabeled mirror-mouse videos (cli/evaluate/mirror_videos.py).")
        .arg(Arg::new("pose").long("pose").required(true))
        .arg(
            Arg::new("detector")
                .long("detector")
                .default_value("weights/detector_general.pt"),
        )
        .arg(
            Arg::new("videos")
                .long("videos")
                .default_value("data/raw/lp_mirror_mouse/extracted/mirror-mouse/videos_OOD"),
        )
        .arg(opt_usize("frames", "1500").help("frames per video (from the start)"))
        .arg(opt_usize("stride", "2").help("frame step (videos are 250 Hz)"))
        .arg(opt_f64("min_dx", "0.05"))
        .arg(opt_usize("crop_size", "192"))
        .arg(Arg::new("tag").long("tag"))
        .arg(
            Arg::new("out")
                .long("out")
                .default_value("results/mirror_videos.json"),
        )
}

/// One scored frame of a mirror video.
#[derive(Clone, Debug)]
pub struct MirrorFrame {
    /// Side-view keypoints `(K, 2)` (NaN when either view found no mouse).
    pub side_k: Vec<[f64; 2]>,
    /// The side view's per-pair left/right margins.
    pub margin: Vec<f64>,
    /// Side box size (NaN when no mouse).
    pub size: f64,
    /// Per pair: the bottom view says the side labels must be swapped.
    pub ref_swap: Vec<bool>,
    /// Per pair: the paws are far enough apart in x, and confident in both views.
    pub scored: Vec<bool>,
}

impl MirrorFrame {
    /// A frame where the side or the bottom view found no mouse.
    pub fn missing(pairs: usize) -> Self {
        Self {
            side_k: vec![[f64::NAN; 2]; NUM_KEYPOINTS],
            margin: vec![0.0; pairs],
            size: f64::NAN,
            ref_swap: vec![false; pairs],
            scored: vec![false; pairs],
        }
    }
}

/// The motion fractions of the temporal resolution that are scored.
pub const FRACS: [f64; 4] = [0.02, 0.05, 0.1, 0.2];

/// The keys of the agreement scores: `per_frame`, then `temporal_<f>` for [`FRACS`].
pub fn agreement_names() -> Vec<String> {
    std::iter::once("per_frame".to_string())
        .chain(FRACS.iter().map(|f| format!("temporal_{}", float_repr(*f))))
        .collect()
}

/// The per-video half of `mirror_videos.run`: the video's result dict and, per agreement name, the
/// scored hits (`h[:, paw_p][scored[:, paw_p]]`).
pub fn score_video(frames: &[MirrorFrame]) -> (PyVal, Vec<Vec<bool>>) {
    let pairs = bilateral_pairs();
    let np = pairs.len();
    let paw_p: Vec<usize> = pairs
        .iter()
        .enumerate()
        .filter(|(_, (l, _))| PAWS.contains(&CANONICAL_NAMES[*l]))
        .map(|(i, _)| i)
        .collect();
    let t = frames.len();
    // `np.nan_to_num(sizes, nan=np.nanmedian(sizes))`.
    let finite: Vec<f64> = frames
        .iter()
        .map(|f| f.size)
        .filter(|v| v.is_finite())
        .collect();
    let fill = if finite.is_empty() {
        f64::NAN
    } else {
        crate::data::measure::median(&finite)
    };
    let sizes: Vec<f64> = frames
        .iter()
        .map(|f| if f.size.is_nan() { fill } else { f.size })
        .collect();
    let side_k: Vec<[f64; 2]> = frames
        .iter()
        .flat_map(|f| f.side_k.iter().copied())
        .collect();
    let margins: Vec<f64> = frames
        .iter()
        .flat_map(|f| (0..np).map(|p| f.margin.get(p).copied().unwrap_or(0.0)))
        .collect();
    let scored_pairs: usize = frames
        .iter()
        .map(|f| paw_p.iter().filter(|p| f.scored[**p]).count())
        .sum();
    let mut hits: Vec<Vec<bool>> = vec![frames
        .iter()
        .flat_map(|f| f.ref_swap.iter().map(|s| !s))
        .collect()];
    for f in FRACS {
        let mut k = side_k.clone();
        let tsw = resolve_pair_identity(&mut k, &margins, &pairs, &sizes, f, NUM_KEYPOINTS);
        hits.push(
            (0..t * np)
                .map(|i| tsw[i] == frames[i / np].ref_swap[i % np])
                .collect(),
        );
    }
    let mut res = PyVal::dict()
        .with("frames", t)
        .with("scored_pairs", scored_pairs);
    let mut sels = Vec::new();
    for (name, h) in agreement_names().into_iter().zip(&hits) {
        let sel: Vec<bool> = (0..t)
            .flat_map(|r| paw_p.iter().map(move |p| (r, *p)))
            .filter(|(r, p)| frames[*r].scored[*p])
            .map(|(r, p)| h[r * np + p])
            .collect();
        res.set(name, bool_mean(&sel));
        sels.push(sel);
    }
    (res, sels)
}

/// `sel.mean()` of a boolean array (NaN when empty).
fn bool_mean(v: &[bool]) -> f64 {
    v.iter().filter(|b| **b).count() as f64 / v.len() as f64
}

/// The rows `y0..y1` of an image (`img[y0:y1]`).
fn rows(img: &Bgr, y0: u32, y1: u32) -> Bgr {
    let (y0, y1) = (y0.min(img.height), y1.min(img.height));
    let w = img.width as usize * 3;
    Bgr {
        width: img.width,
        height: y1 - y0,
        pixels: img.pixels[y0 as usize * w..y1 as usize * w].to_vec(),
    }
}

/// One frame of a mirror video through the detector and the pose network, side and bottom.
fn mirror_frame(pipe: &Pipeline, net: &PoseNet, img: &Bgr, min_dx: f64) -> Result<MirrorFrame> {
    let pairs = bilateral_pairs();
    let side = rows(img, 0, MIRROR_SPLIT_Y);
    let bottom = rows(img, MIRROR_SPLIT_Y, img.height);
    let (bs, _) = pipe.detect(&side, side.width, side.height)?;
    let (bb, _) = pipe.detect(&bottom, bottom.width, bottom.height)?;
    let (Some(b0), Some(c0)) = (bs.first(), bb.first()) else {
        return Ok(MirrorFrame::missing(pairs.len()));
    };
    let (ks, cs, ms) = net.estimate_with_margins(&side, *b0)?;
    let (kb, cb) = net.estimate(&bottom, *c0)?;
    let res = resolve_with_bottom(&ks, &cs, &kb, &cb);
    let size = box_size(*b0);
    let scored = pairs
        .iter()
        .map(|&(l, r)| {
            let dx = (ks[l][0] - ks[r][0]).abs();
            let conf_ok = cs[l].min(cs[r]).min(cb[l]).min(cb[r]) >= 0.3;
            dx >= min_dx * size && conf_ok
        })
        .collect();
    Ok(MirrorFrame {
        side_k: ks,
        margin: if ms.is_empty() {
            vec![0.0; pairs.len()]
        } else {
            ms
        },
        size,
        ref_swap: res.swapped[0].clone(),
        scored,
    })
}

/// `eval mirror-videos`: `cli/evaluate/mirror_videos.py:run`.
pub fn run_videos(m: &ArgMatches) -> Result<()> {
    let pose = s(m, "pose").context("--pose")?;
    let (pipe, net) = networks(m, pose)?;
    let n_frames = m.get_one::<usize>("frames").copied().unwrap_or(1500);
    let stride = m.get_one::<usize>("stride").copied().unwrap_or(2).max(1);
    let min_dx = m.get_one::<f64>("min_dx").copied().unwrap_or(0.05);
    let dir = PathBuf::from(s(m, "videos").unwrap_or("."));
    let mut videos: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "mp4"))
                .collect()
        })
        .unwrap_or_default();
    videos.sort();
    let names = agreement_names();
    let mut agree: Vec<Vec<bool>> = vec![Vec::new(); names.len()];
    let mut per_video = PyVal::dict();
    for video in &videos {
        let mut frames = Vec::new();
        for (t, img) in crate::data::video::VideoReader::open(video, Some(n_frames))?.enumerate() {
            let img = img?;
            if t % stride != 0 {
                continue;
            }
            frames.push(mirror_frame(&pipe, &net, &img, min_dx)?);
        }
        let (res_v, sels) = score_video(&frames);
        for (a, sel) in agree.iter_mut().zip(sels) {
            a.extend(sel);
        }
        let shown = match &res_v {
            PyVal::Dict(d) => PyVal::Dict(
                d.iter()
                    .map(|(k, v)| {
                        let v = match v {
                            PyVal::Float(x) => PyVal::Float(py_round(*x, 3)),
                            other => other.clone(),
                        };
                        (k.clone(), v)
                    })
                    .collect(),
            ),
            other => other.clone(),
        };
        let name = Path::new(video)
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        println!("{name} {}", shown.dumps());
        per_video.set(name, res_v);
    }
    let mut res = PyVal::dict();
    for (name, a) in names.iter().zip(&agree) {
        res.set(name.clone(), bool_mean(a));
    }
    res.set("scored_pairs", agree[0].len());
    println!(
        "{}",
        match &res {
            PyVal::Dict(d) => PyVal::Dict(d.clone()).dumps_indent(1),
            other => other.dumps(),
        }
    );
    res.set("per_video", per_video);
    let out = PathBuf::from(s(m, "out").unwrap_or("results/mirror_videos.json"));
    let mut all = read_results(&out)?;
    all.set(s(m, "tag").map_or_else(|| stem(pose), str::to_string), res);
    write_results(&out, &all)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(k: Vec<[f64; 2]>, g: Vec<[f64; 2]>, v: Vec<bool>) -> PawRow {
        PawRow { k, g, v, s: 100.0 }
    }

    /// Hand-worked rows: one with the front pair swapped and the hind pair collapsed, one exact.
    #[test]
    fn paw_scores_count_swaps_and_collapses_like_python() {
        let [(lf, rf), (lh, rh)] = pairs();
        let mut g = vec![[0.0, 0.0]; NUM_KEYPOINTS];
        g[lf] = [0.0, 0.0];
        g[rf] = [50.0, 0.0];
        g[lh] = [0.0, 50.0];
        g[rh] = [50.0, 50.0];
        let v = vec![true; NUM_KEYPOINTS];
        let mut k = g.clone();
        k.swap(lf, rf); // swapped front pair: both front paws miss
        k[lh] = [25.0, 50.0];
        k[rh] = [27.0, 50.0]; // collapsed: 2 px apart < 4 px, both miss their labels
        let rows = vec![row(k, g.clone(), v.clone()), row(g.clone(), g, v)];
        let r = score_paws(&rows);
        // paws: 8 visible, 4 hit (the exact row); side: 50 visible, 46 hit.
        assert_eq!(r.get("paw_pck@0.1").unwrap().as_f64(), Some(0.5));
        assert_eq!(r.get("side_pck@0.1").unwrap().as_f64(), Some(46.0 / 50.0));
        assert_eq!(r.get("collapsed_pairs").unwrap().as_f64(), Some(0.25));
        assert_eq!(r.get("swapped_pairs").unwrap().as_f64(), Some(0.25));
        assert_eq!(r.get("n_paws").unwrap().as_f64(), Some(8.0));
    }

    /// Pairs that are hidden or closer than 10 % of the box are not judged.
    #[test]
    fn hidden_or_touching_pairs_are_not_scored() {
        let [(_, rf), (lh, rh)] = pairs();
        let mut g = vec![[0.0, 0.0]; NUM_KEYPOINTS];
        g[rf] = [5.0, 0.0]; // front paws 5 px apart (< 10 px)
        g[rh] = [50.0, 0.0];
        let mut v = vec![true; NUM_KEYPOINTS];
        v[lh] = false;
        let r = score_paws(&[row(g.clone(), g, v)]);
        assert!(r.get("collapsed_pairs").unwrap().as_f64().unwrap().is_nan());
        assert_eq!(r.get("n_paws").unwrap().as_f64(), Some(3.0));
    }

    #[test]
    fn the_scored_pairs_are_the_front_and_hind_paws() {
        let names = agreement_names();
        assert_eq!(
            names,
            [
                "per_frame",
                "temporal_0.02",
                "temporal_0.05",
                "temporal_0.1",
                "temporal_0.2"
            ]
        );
        let pairs = bilateral_pairs();
        let paw: Vec<&str> = pairs
            .iter()
            .filter(|(l, _)| PAWS.contains(&CANONICAL_NAMES[*l]))
            .map(|(l, _)| CANONICAL_NAMES[*l])
            .collect();
        assert_eq!(paw, PAWS);
    }

    /// A still mouse whose paws the bottom view never swaps: per-frame agreement is the share of
    /// frames not swapped, the temporal pass (no margins, no motion) keeps every label.
    #[test]
    fn video_scores_compare_the_side_labels_with_the_bottom_reference() {
        let pairs = bilateral_pairs();
        let np = pairs.len();
        let mut base = vec![[0.0, 0.0]; NUM_KEYPOINTS];
        for (i, (l, r)) in pairs.iter().enumerate() {
            base[*l] = [10.0 * i as f64, 0.0];
            base[*r] = [10.0 * i as f64 + 40.0, 30.0];
        }
        let front = pairs
            .iter()
            .position(|(l, _)| *l == index("left_front_paw"))
            .unwrap();
        let frame = |swap: bool| MirrorFrame {
            side_k: base.clone(),
            margin: vec![0.0; np],
            size: 100.0,
            ref_swap: (0..np).map(|p| swap && p == front).collect(),
            scored: vec![true; np],
        };
        let frames = vec![
            frame(false),
            frame(true),
            MirrorFrame::missing(np),
            frame(false),
        ];
        let (res, sels) = score_video(&frames);
        assert_eq!(res.get("frames").unwrap().as_f64(), Some(4.0));
        assert_eq!(res.get("scored_pairs").unwrap().as_f64(), Some(6.0)); // 3 frames x 2 paw pairs
                                                                          // per_frame: 5 of the 6 scored pairs need no swap.
        assert_eq!(res.get("per_frame").unwrap().as_f64(), Some(5.0 / 6.0));
        assert_eq!(sels[0].len(), 6);
        // The Viterbi pass keeps the labels (no evidence to swap), so it agrees where the
        // reference does not swap.
        assert_eq!(res.get("temporal_0.1").unwrap().as_f64(), Some(5.0 / 6.0));
    }
}
