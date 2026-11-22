//! The benchmark harnesses of `src/animalpose/eval/benchmark.py`: scoring on held-out real COCO
//! sets ([`eval_coco`]), the temporal and behavior networks on held-out simulations
//! ([`eval_temporal`], [`eval_behavior`]), the stages scored on rendered scenes ([`eval_detection`],
//! [`eval_pose`], [`eval_tracking`], [`eval_multiview`], [`throughput`]) and the report
//! (`cli/evaluate/benchmark.py:to_markdown`, [`to_markdown`]).
//!
//! `// differs from Python:`
//! * Simulated windows are drawn from [`crate::data::synthetic::Rng`], not numpy's PCG64, so the
//!   temporal and behavior numbers come from different (identically distributed) held-out windows
//!   than Python's at the same seeds.
//! * [`eval_detection`], [`eval_pose`], [`eval_tracking`], [`eval_multiview`] and [`throughput`]
//!   score frames drawn by [`crate::data::render`] (`data/synthetic.py:render`), whose rasteriser
//!   differs from OpenCV's by single edge pixels, from scenes drawn with the same [`Rng`] caveat.
//!   [`throughput`] reports `device` as `cpu` or `mps` (the GPU this crate can use).
//! * [`eval_coco`] takes any [`AnnotationSource`] (Python duck-types `len` and `sample`), so
//!   `eval blur` hands it degraded images through the same scoring.

use crate::algos::decode::{
    pose_decode, pose_decode_pairs, HeatMaps, DEFAULT_PAIR_MIN_PEAK, DEFAULT_PAIR_RADIUS,
};
use crate::algos::geometry::{apply_affine, box_xyxy_to_cs, crop_affine, invert_affine, Box4};
use crate::algos::image::Bgr;
use crate::cli::predict::{Pipeline, PipelineCfg, VideoOut};
use crate::data::images::to_tensor;
use crate::data::measure::{read_bgr, warp_bgr};
use crate::data::pyjson::{loads, PyVal};
use crate::data::render::{make_cameras, render, render_video, simulate_scene, Frame, Scene};
use crate::data::synthetic::{
    behavior_batch, camera_from_view, temporal_batch, Camera as SimCamera, Corruption, Rng,
    SimulationPool, CANONICAL_NAMES, MILD_CORRUPTION,
};
use crate::data::synthetic::{BILATERAL_PAIRS, NUM_KEYPOINTS};
use crate::eval::metrics::{
    auroc, average_precision, f1_scores, linear_interpolate, pck, rmse, tracking_metrics,
};
use crate::models::Model;
use crate::multiview::camera::Camera;
use crate::multiview::pipeline::{MultiViewPipeline, MultiViewResult};
use crate::tensor::{Ctx, Graph};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// `eval/benchmark.py:SEED`: evaluation seeds start far from the training ones.
pub const SEED: u64 = 10_000;

/// One image of a COCO keypoint set in canonical order, `data/datasets.py:Annotation`.
pub struct Annotation {
    /// The 8-bit BGR image.
    pub image: Bgr,
    /// xyxy boxes (rounded through `float32` as numpy stores them).
    pub boxes: Vec<Box4>,
    /// `(N, K)` canonical keypoints, unlabeled ones at 0.
    pub keypoints: Vec<Vec<[f64; 2]>>,
    /// `(N, K)` state: 2 visible, 1 occluded-labelled, 0 unlabeled.
    pub state: Vec<Vec<i64>>,
    /// Track ids (`-1` when absent).
    pub ids: Vec<i64>,
}

/// `data/datasets.py:CocoKeypoints` with an explicit `{source name: canonical name}` mapping.
pub struct CocoKeypoints {
    root: PathBuf,
    /// `(file_name, annotations)` of every image with a labelled animal, by image id.
    images: Vec<(String, Vec<PyVal>)>,
    /// Keypoint names per category id.
    cats: Vec<(i64, Vec<String>)>,
    mapping: Vec<(String, String)>,
}

impl CocoKeypoints {
    /// `CocoKeypoints(json_path, image_root, mapping)`; `mapping` pairs dataset names with
    /// canonical ones (`"synthetic"`: every canonical name maps to itself).
    pub fn new(
        json_path: &Path,
        image_root: &Path,
        mapping: Vec<(String, String)>,
    ) -> Result<Self> {
        let data = loads(
            &std::fs::read_to_string(json_path)
                .with_context(|| format!("cannot read {}", json_path.display()))?,
        )?;
        let list = |k: &str| {
            data.get(k)
                .and_then(PyVal::as_list)
                .map(<[PyVal]>::to_vec)
                .unwrap_or_default()
        };
        let int = |v: Option<&PyVal>| v.and_then(PyVal::as_f64).unwrap_or(0.0) as i64;
        let cats = list("categories")
            .iter()
            .map(|c| {
                let names = c
                    .get("keypoints")
                    .and_then(PyVal::as_list)
                    .unwrap_or_default()
                    .iter()
                    .filter_map(|s| s.as_str().map(str::to_string))
                    .collect();
                (int(c.get("id")), names)
            })
            .collect();
        let mut by_image: std::collections::BTreeMap<i64, Vec<PyVal>> =
            std::collections::BTreeMap::new();
        for a in list("annotations") {
            if a.get("num_keypoints")
                .and_then(PyVal::as_f64)
                .unwrap_or(1.0)
                > 0.0
            {
                by_image.entry(int(a.get("image_id"))).or_default().push(a);
            }
        }
        let names: std::collections::BTreeMap<i64, String> = list("images")
            .iter()
            .map(|im| {
                (
                    int(im.get("id")),
                    im.get("file_name")
                        .and_then(PyVal::as_str)
                        .unwrap_or("")
                        .to_string(),
                )
            })
            .collect();
        Ok(Self {
            root: image_root.to_path_buf(),
            images: by_image
                .into_iter()
                .map(|(id, anns)| (names.get(&id).cloned().unwrap_or_default(), anns))
                .collect(),
            cats,
            mapping,
        })
    }

    /// The identity mapping of the `synthetic` vocabulary.
    pub fn synthetic() -> Vec<(String, String)> {
        CANONICAL_NAMES
            .iter()
            .map(|n| (n.to_string(), n.to_string()))
            .collect()
    }

    /// `len(source)`.
    pub fn len(&self) -> usize {
        self.images.len()
    }

    /// No labelled image at all.
    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    /// `source.images[source.ids[index]]["file_name"]`.
    pub fn file_name(&self, index: usize) -> &str {
        &self.images[index % self.images.len()].0
    }

    /// `source.sample(index)`.
    pub fn sample(&self, index: usize) -> Result<Annotation> {
        let (name, anns) = &self.images[index % self.images.len()];
        let image = read_bgr(&self.root.join(name))?;
        let k = CANONICAL_NAMES.len();
        let mut out = Annotation {
            image,
            boxes: Vec::new(),
            keypoints: Vec::new(),
            state: Vec::new(),
            ids: Vec::new(),
        };
        for a in anns {
            let cat = a.get("category_id").and_then(PyVal::as_f64).unwrap_or(0.0) as i64;
            let names = self
                .cats
                .iter()
                .find(|c| c.0 == cat)
                .map(|c| c.1.clone())
                .unwrap_or_default();
            let raw: Vec<f32> = a
                .get("keypoints")
                .and_then(PyVal::as_list)
                .unwrap_or_default()
                .iter()
                .map(|v| v.as_f64().unwrap_or(f64::NAN) as f32)
                .collect();
            let mut kp = vec![[0.0f64; 2]; k];
            let mut st = vec![0i64; k];
            for (j, n) in names.iter().enumerate() {
                let Some((_, c)) = self.mapping.iter().find(|(s, _)| s == n) else {
                    continue;
                };
                let Some(i) = CANONICAL_NAMES.iter().position(|x| x == c) else {
                    continue;
                };
                let (x, y, v) = (raw[3 * j], raw[3 * j + 1], raw[3 * j + 2]);
                let num = |f: f32| if f.is_finite() { f64::from(f) } else { 0.0 };
                kp[i] = [num(x), num(y)];
                let v = if v.is_finite() { v } else { 0.0 };
                st[i] = if v >= 2.0 {
                    2
                } else if v >= 1.0 {
                    1
                } else {
                    0
                };
            }
            let b: Vec<f64> = a
                .get("bbox")
                .and_then(PyVal::as_list)
                .unwrap_or_default()
                .iter()
                .map(|v| v.as_f64().unwrap_or(0.0))
                .collect();
            let f32r = |v: f64| f64::from(v as f32);
            out.boxes
                .push([f32r(b[0]), f32r(b[1]), f32r(b[0] + b[2]), f32r(b[1] + b[3])]);
            out.keypoints.push(kp);
            out.state.push(st);
            out.ids
                .push(a.get("track_id").and_then(PyVal::as_f64).unwrap_or(-1.0) as i64);
        }
        Ok(out)
    }
}

/// What [`eval_coco`] needs of a dataset: `len(source)` and `source.sample(index)`.
pub trait AnnotationSource {
    /// `len(source)`.
    fn len(&self) -> usize;
    /// `source.sample(index)`.
    fn sample(&self, index: usize) -> Result<Annotation>;
    /// `len(source) == 0`.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl AnnotationSource for CocoKeypoints {
    fn len(&self) -> usize {
        CocoKeypoints::len(self)
    }

    fn sample(&self, index: usize) -> Result<Annotation> {
        CocoKeypoints::sample(self, index)
    }
}

/// Keypoints `(K, 2)` in image pixels, their confidences and the per-pair left/right margins.
pub type PoseWithMargins = (Vec<[f64; 2]>, Vec<f64>, Vec<f64>);

/// The pose half of `pipeline.py:PosePipeline.estimate` on the colour frame: the crop is cut with
/// [`warp_bgr`] (`cv2.warpAffine`) from the BGR image, as Python cuts it, rather than from the grey
/// frame [`crate::cli::predict::Pipeline::estimate`] works on.
pub struct PoseNet {
    model: Model,
    stride: usize,
    /// `PipelineConfig.crop_size`.
    pub crop_size: u32,
    /// `PipelineConfig.crop_padding`.
    pub crop_padding: f64,
    /// `PipelineConfig.pair_decoding`.
    pub pair_decoding: bool,
}

impl PoseNet {
    /// Loads a pose checkpoint.
    pub fn load(
        path: &Path,
        crop_size: u32,
        crop_padding: f64,
        pair_decoding: bool,
    ) -> Result<Self> {
        let (cfg, kind, weights) =
            crate::models::load(path).with_context(|| format!("cannot read {}", path.display()))?;
        anyhow::ensure!(
            kind == crate::models::ModelKind::Pose,
            "{} holds a {kind} network, not a pose network",
            path.display()
        );
        let model = Model::build(kind, &cfg, &weights)?;
        let stride = match &model {
            Model::Pose(m) => m.stride(),
            _ => 1,
        };
        Ok(Self {
            model,
            stride,
            crop_size,
            crop_padding,
            pair_decoding,
        })
    }

    /// `estimate(image, [box])`: keypoints in image pixels and their confidences.
    pub fn estimate(&self, image: &Bgr, b: Box4) -> Result<(Vec<[f64; 2]>, Vec<f64>)> {
        let (kp, conf, _) = self.estimate_with_margins(image, b)?;
        Ok((kp, conf))
    }

    /// `estimate(image, [box], return_margins=True)`: also the per-pair left/right margins of
    /// pair decoding (empty with the independent argmax).
    pub fn estimate_with_margins(&self, image: &Bgr, b: Box4) -> Result<PoseWithMargins> {
        let (center, side) = box_xyxy_to_cs(b, 1.0, self.crop_padding);
        let m = crop_affine(center, side, self.crop_size, 0.0);
        let crop = warp_bgr(image, m, self.crop_size);
        let size = self.crop_size as usize;
        let mut g = Graph::new();
        let input = g.from_data(to_tensor(&crop)?, &[1, 3, size, size]);
        let mut ctx = Ctx::eval();
        let out = self.model.forward_named(&mut ctx, &mut g, &[input])?;
        let get = |name: &str| -> Result<Vec<f32>> {
            let id = out
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, id)| *id)
                .with_context(|| format!("the pose network returned no `{name}` output"))?;
            Ok(g.to_vec(id))
        };
        let (heat, offset) = (get("heat")?, get("offset")?);
        let cells = size / self.stride;
        let maps = HeatMaps::new(&heat, &offset, NUM_KEYPOINTS, cells, cells)?;
        let stride = self.stride as f64;
        let decoded = if self.pair_decoding {
            pose_decode_pairs(
                &maps,
                stride,
                &BILATERAL_PAIRS,
                DEFAULT_PAIR_RADIUS,
                DEFAULT_PAIR_MIN_PEAK,
            )
        } else {
            pose_decode(&maps, stride)
        };
        let back = invert_affine(m);
        Ok((
            decoded
                .keypoints
                .iter()
                .map(|p| apply_affine(back, *p))
                .collect(),
            decoded.conf,
            decoded.margin,
        ))
    }
}

/// `np.linspace(0, n - 1, k).astype(int)`.
fn spread(n: usize, k: usize) -> Vec<usize> {
    crate::cli::audit::linspace_int(0.0, n.saturating_sub(1) as f64, k)
}

/// `eval_coco(pipe, source, max_images, detect)`: pose with ground-truth boxes (PCK, RMSE, median
/// error, per-keypoint PCK), detection AP, and whether confidence separates visible from labelled
/// occluded points (AUROC).
pub fn eval_coco<S: AnnotationSource + ?Sized>(
    pipe: &Pipeline,
    pose: &PoseNet,
    source: &S,
    max_images: usize,
    detect: bool,
) -> Result<PyVal> {
    let n = source.len().min(max_images);
    let (mut preds, mut gts, mut vis, mut norms) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut vis_conf, mut occl_conf) = (Vec::new(), Vec::new());
    let (mut det_b, mut det_s, mut det_g) = (Vec::new(), Vec::new(), Vec::new());
    for i in spread(source.len(), n) {
        let ann = source.sample(i)?;
        if ann.boxes.is_empty() {
            continue;
        }
        for (a, b) in ann.boxes.iter().enumerate() {
            let (keypoints, conf) = pose.estimate(&ann.image, *b)?;
            for (k, p) in keypoints.iter().enumerate() {
                preds.push(*p);
                gts.push(ann.keypoints[a][k]);
                let st = ann.state[a][k];
                vis.push(st == 2);
                if st == 2 {
                    vis_conf.push(conf[k]);
                } else if st == 1 {
                    occl_conf.push(conf[k]);
                }
            }
            norms.push((b[2] - b[0]).max(b[3] - b[1]));
        }
        if detect {
            let (b, s) = pipe.detect(&ann.image, ann.image.width, ann.image.height)?;
            det_b.push(b);
            det_s.push(s);
            det_g.push(ann.boxes.clone());
        }
    }
    let k = CANONICAL_NAMES.len();
    let d: Vec<f64> = preds
        .iter()
        .zip(&gts)
        .map(|(p, g)| (p[0] - g[0]).hypot(p[1] - g[1]))
        .collect();
    let mut per_kp = PyVal::dict();
    for kk in 0..k {
        let rows: Vec<usize> = (0..norms.len()).filter(|r| vis[r * k + kk]).collect();
        if rows.len() >= 20 {
            let hits = rows
                .iter()
                .filter(|r| d[*r * k + kk] <= 0.1 * norms[**r])
                .count();
            per_kp.set(CANONICAL_NAMES[kk], hits as f64 / rows.len() as f64);
        }
    }
    let dv: Vec<f64> = d
        .iter()
        .zip(&vis)
        .filter(|(_, v)| **v)
        .map(|(x, _)| *x)
        .collect();
    let mut out = PyVal::dict()
        .with("n_instances", norms.len())
        .with("pck@0.1", pck(&preds, &gts, &vis, &norms, 0.1))
        .with("pck@0.05", pck(&preds, &gts, &vis, &norms, 0.05))
        .with("rmse_px", rmse(&preds, &gts, &vis))
        .with("median_err_px", crate::data::measure::median(&dv))
        .with("median_box_px", crate::data::measure::median(&norms))
        .with("per_keypoint_pck@0.1", per_kp);
    if !occl_conf.is_empty() {
        out.set(
            "conf_auroc_visible_vs_occluded",
            auroc(&vis_conf, &occl_conf),
        );
    }
    if detect {
        out.set("det_ap50", average_precision(&det_b, &det_s, &det_g, 0.5));
        out.set("det_ap75", average_precision(&det_b, &det_s, &det_g, 0.75));
    }
    Ok(out)
}

fn species() -> Vec<String> {
    vec!["mouse".into(), "rat".into()]
}

fn rms(a: &[[f64; 3]], b: &[[f64; 3]], dims: usize) -> f64 {
    let s: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| (0..dims).map(|d| (p[d] - q[d]).powi(2)).sum::<f64>())
        .sum();
    (s / a.len().max(1) as f64).sqrt()
}

/// `eval_temporal(model, dims, batches, window)`: the LSTM against raw observations and against
/// linear interpolation over gaps, on held-out simulated windows.
pub fn eval_temporal(model: &Model, dims: usize, batches: usize, window: usize) -> Result<PyVal> {
    let mut rng = Rng::new(SEED + 3);
    let pool = SimulationPool::new(16, 400, &species(), 3, &mut Rng::new(SEED + 3))?;
    let k = CANONICAL_NAMES.len();
    let (mut raw_o, mut sm_o, mut gt_o) = (Vec::new(), Vec::new(), Vec::new());
    let (mut lin_g, mut sm_g, mut gt_g) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..batches {
        let b = temporal_batch(16, window, dims, &pool, &mut rng, &Corruption::default());
        let mut g = Graph::new();
        let x = g.from_data(b.x.clone(), &[16, window, k, dims]);
        let c = g.from_data(b.conf.clone(), &[16, window, k]);
        let o = g.from_data(b.observed.clone(), &[16, window, k]);
        let mut ctx = Ctx::eval();
        let outs = model.forward_named(&mut ctx, &mut g, &[x, c, o])?;
        let coords = outs
            .iter()
            .find(|(n, _)| *n == "coords")
            .map(|(_, id)| *id)
            .context("the temporal model has no coords output")?;
        let out = g.to_vec(coords);
        let pt = |v: &[f32], i: usize| -> [f64; 3] {
            let mut p = [0.0; 3];
            for d in 0..dims {
                p[d] = f64::from(v[i * dims + d]);
            }
            p
        };
        for bi in 0..16 {
            let base = bi * window * k;
            let obs: Vec<bool> = (0..window * k)
                .map(|i| b.observed[base + i] > 0.0)
                .collect();
            let xs: Vec<f64> = (0..window * k * dims)
                .map(|i| f64::from(b.x[base * dims + i]))
                .collect();
            let lin = linear_interpolate(&xs, &obs, window, k, dims);
            for i in 0..window * k {
                let gi = base + i;
                if obs[i] {
                    raw_o.push(pt(&b.x, gi));
                    sm_o.push(pt(&out, gi));
                    gt_o.push(pt(&b.target, gi));
                } else if (0..dims).all(|d| lin[i * dims + d].is_finite()) {
                    let mut l = [0.0; 3];
                    l[..dims].copy_from_slice(&lin[i * dims..(i + 1) * dims]);
                    lin_g.push(l);
                    sm_g.push(pt(&out, gi));
                    gt_g.push(pt(&b.target, gi));
                }
            }
        }
    }
    let unit = if dims == 2 { "px" } else { "cm" };
    Ok(PyVal::dict()
        .with(format!("observed_raw_rmse_{unit}"), rms(&raw_o, &gt_o, dims))
        .with(format!("observed_smoothed_rmse_{unit}"), rms(&sm_o, &gt_o, dims))
        .with(format!("gap_linear_interp_rmse_{unit}"), rms(&lin_g, &gt_g, dims))
        .with(format!("gap_lstm_rmse_{unit}"), rms(&sm_g, &gt_g, dims))
        .with(
            "note",
            "gap metrics only over gaps that linear interpolation can fill (both ends observed or held)",
        ))
}

/// `eval_behavior(model, dims, batches, window)`: frame-wise F1 of the classifier on held-out
/// simulated windows.
pub fn eval_behavior(
    model: &Model,
    classes: &[String],
    dims: usize,
    batches: usize,
    window: usize,
) -> Result<PyVal> {
    let mut rng = Rng::new(SEED + 4);
    let pool = SimulationPool::new(24, 600, &species(), 3, &mut Rng::new(SEED + 4))?;
    let k = CANONICAL_NAMES.len();
    let (mut preds, mut gts) = (Vec::new(), Vec::new());
    for _ in 0..batches {
        let b = behavior_batch(16, window, dims, &pool, &mut rng, &MILD_CORRUPTION);
        let mut g = Graph::new();
        let x = g.from_data(b.x.clone(), &[16, window, k, dims]);
        let m = g.from_data(b.mask.clone(), &[16, window, k]);
        let mut ctx = Ctx::eval();
        let outs = model.forward_named(&mut ctx, &mut g, &[x, m])?;
        let logits = g.to_vec(outs[0].1);
        let c = classes.len();
        for (row, y) in logits.chunks_exact(c).zip(&b.labels) {
            let mut best = 0;
            for j in 1..c {
                if row[j] > row[best] {
                    best = j;
                }
            }
            preds.push(best);
            gts.push(usize::try_from(*y).unwrap_or(0));
        }
    }
    let r = f1_scores(&preds, &gts, classes.len());
    Ok(PyVal::dict()
        .with("macro_f1", r.macro_f1)
        .with("accuracy", r.accuracy)
        .with("per_class_f1", r.per_class_f1)
        .with(
            "confusion",
            PyVal::List(
                r.confusion
                    .iter()
                    .map(|row| PyVal::from(row.iter().map(|v| PyVal::Int(*v)).collect::<Vec<_>>()))
                    .collect(),
            ),
        )
        .with("classes", classes.to_vec()))
}

// ------------------------------------------------------------------- rendered synthetic scenes

/// `VIEWS`: the benchmark's fixed views, `(name, elevation, azimuth)` in degrees and `dict` order.
/// `side` sits at 12° here, where `VIEW_PRESETS` puts it at 8°.
pub const VIEWS: [(&str, f64, f64); 3] = [
    ("top", 90.0, -90.0),
    ("angled", 45.0, -135.0),
    ("side", 12.0, -90.0),
];

/// `[None, *VIEWS]`: random viewpoints first, then every fixed view.
fn view_list() -> Vec<Option<&'static str>> {
    std::iter::once(None)
        .chain(VIEWS.iter().map(|v| Some(v.0)))
        .collect()
}

/// `_frames(n, seed, size, view)`: `n` single frames, each of a fresh cohort of 1-4 mice or rats
/// (60 simulated frames) seen from `view` (`None`: a random camera) at a random instant in frames
/// 30..60. `each` gets the scene and the frame, as the Python generator yields them.
pub fn for_frames(
    n: usize,
    seed: u64,
    size: (usize, usize),
    view: Option<&str>,
    mut each: impl FnMut(&Scene, Frame) -> Result<()>,
) -> Result<()> {
    let preset = match view {
        Some(v) => Some(
            *VIEWS
                .iter()
                .find(|x| x.0 == v)
                .with_context(|| format!("unknown view {v:?}: choose top, angled or side"))?,
        ),
        None => None,
    };
    let mut rng = Rng::new(seed);
    let species = ["mouse", "rat"];
    for _ in 0..n {
        let animals = rng.integers(1, 5) as usize;
        let sp = *rng.choose(&species);
        let scene = simulate_scene(animals, 60, sp, &mut rng, None)?;
        let cam = match preset {
            Some((_, el, az)) => {
                camera_from_view(scene.sim.arena_cm, el, az, size, 1.6, "cam", 0.9)
            }
            None => {
                crate::data::render::random_camera(scene.sim.arena_cm, &mut rng, size, (10.0, 90.0))
            }
        };
        let t = rng.integers(30, 60) as usize;
        let frame = render(&scene, &cam, t, &mut rng, None, true);
        each(&scene, frame)?;
    }
    Ok(())
}

/// The box of animal `a` of a rendered frame, in `f64`.
fn frame_box(f: &Frame, a: usize) -> Box4 {
    f.boxes[a].map(f64::from)
}

/// `f.boxes[f.present]`.
fn present_boxes(f: &Frame) -> Vec<Box4> {
    (0..f.n_animals())
        .filter(|a| f.present[*a])
        .map(|a| frame_box(f, a))
        .collect()
}

/// `eval_detection(pipe, n, size)`: AP50 / AP75 over `n` random views and `n / 2` frames of every
/// fixed view.
pub fn eval_detection(pipe: &Pipeline, n: usize, size: (usize, usize)) -> Result<PyVal> {
    let mut out = PyVal::dict();
    for view in view_list() {
        let count = if view.is_none() { n } else { n / 2 };
        let (mut boxes, mut scores, mut gts) = (Vec::new(), Vec::new(), Vec::new());
        for_frames(count, SEED + 1, size, view, |_, f| {
            let (b, s) = pipe.detect(&f.image, f.image.width, f.image.height)?;
            boxes.push(b);
            scores.push(s);
            gts.push(present_boxes(&f));
            Ok(())
        })?;
        out.set(
            view.unwrap_or("random_views"),
            PyVal::dict()
                .with("ap50", average_precision(&boxes, &scores, &gts, 0.5))
                .with("ap75", average_precision(&boxes, &scores, &gts, 0.75)),
        );
    }
    Ok(out)
}

/// One scored animal of [`eval_pose`]: prediction, ground truth, visibility, box size, confidence.
struct PoseItem {
    kp: Vec<[f64; 2]>,
    gt: Vec<[f64; 2]>,
    vis: Vec<bool>,
    size: f64,
    conf: Vec<f64>,
}

/// The metrics `eval_pose` reports for one group of animals.
fn pose_metrics(items: &[&PoseItem]) -> PyVal {
    let p: Vec<[f64; 2]> = items.iter().flat_map(|i| i.kp.iter().copied()).collect();
    let g: Vec<[f64; 2]> = items.iter().flat_map(|i| i.gt.iter().copied()).collect();
    let v: Vec<bool> = items.iter().flat_map(|i| i.vis.iter().copied()).collect();
    let s: Vec<f64> = items.iter().map(|i| i.size).collect();
    let c: Vec<f64> = items.iter().flat_map(|i| i.conf.iter().copied()).collect();
    let pick = |want: bool| -> Vec<f64> {
        c.iter()
            .zip(&v)
            .filter(|(_, vv)| **vv == want)
            .map(|(x, _)| *x)
            .collect()
    };
    let (visible, hidden) = (pick(true), pick(false));
    PyVal::dict()
        .with("pck@0.1", pck(&p, &g, &v, &s, 0.1))
        .with("pck@0.05", pck(&p, &g, &v, &s, 0.05))
        .with("rmse_px", rmse(&p, &g, &v))
        .with("n_instances", items.len())
        .with("conf_visible", crate::eval::metrics::mean(&visible))
        .with(
            "conf_hidden",
            if hidden.is_empty() {
                PyVal::None
            } else {
                PyVal::Float(crate::eval::metrics::mean(&hidden))
            },
        )
}

/// `eval_pose(pipe, n, size)`: pose from ground-truth boxes (PCK, RMSE, mean confidence on visible
/// and hidden points) per species and pooled, for random views and every fixed view. Frames without
/// an annotatable animal cost no forward pass.
pub fn eval_pose(pipe: &Pipeline, n: usize, size: (usize, usize)) -> Result<PyVal> {
    let mut out = PyVal::dict();
    for view in view_list() {
        let count = if view.is_none() { n } else { n / 2 };
        let (mut mouse, mut rat) = (Vec::new(), Vec::new());
        for_frames(count, SEED + 2, size, view, |scene, f| {
            let k = NUM_KEYPOINTS;
            for a in (0..f.n_animals()).filter(|a| f.present[*a]) {
                let b = f.boxes[a];
                let est = pipe.estimate_bgr(&f.image, frame_box(&f, a))?;
                let item = PoseItem {
                    kp: est.keypoints,
                    gt: f.keypoints[a * k..(a + 1) * k]
                        .iter()
                        .map(|p| [f64::from(p[0]), f64::from(p[1])])
                        .collect(),
                    vis: f.visible[a * k..(a + 1) * k].to_vec(),
                    size: f64::from((b[2] - b[0]).max(b[3] - b[1])),
                    conf: est.conf,
                };
                if scene.sim.species == "rat" {
                    rat.push(item);
                } else {
                    mouse.push(item);
                }
            }
            Ok(())
        })?;
        let all: Vec<&PoseItem> = mouse.iter().chain(&rat).collect();
        let mut res = PyVal::dict();
        for (sp, items) in [
            ("mouse", mouse.iter().collect::<Vec<_>>()),
            ("rat", rat.iter().collect()),
            ("all", all),
        ] {
            if !items.is_empty() {
                res.set(sp, pose_metrics(&items));
            }
        }
        out.set(view.unwrap_or("random_views"), res);
    }
    Ok(out)
}

/// `_gt_track_lists(frames)` plus the tracked side: per frame the identities and boxes of the
/// annotatable animals, and of the tracks with a finite box there.
type TrackLists = (Vec<Vec<i64>>, Vec<Vec<Box4>>, Vec<Vec<i64>>, Vec<Vec<Box4>>);

fn track_lists(frames: &[Frame], res: &VideoOut) -> TrackLists {
    let gt_ids = frames
        .iter()
        .map(|f| {
            (0..f.n_animals())
                .filter(|a| f.present[*a])
                .map(|a| a as i64)
                .collect()
        })
        .collect();
    let gt_boxes = frames.iter().map(present_boxes).collect();
    let mut pr_ids = vec![Vec::new(); frames.len()];
    let mut pr_boxes = vec![Vec::new(); frames.len()];
    for (tid, tr) in &res.tracks {
        for (i, t) in tr.frames.iter().enumerate() {
            let b = &tr.boxes[i * 4..i * 4 + 4];
            if *t < frames.len() && b.iter().all(|v| v.is_finite()) {
                pr_ids[*t].push(*tid);
                pr_boxes[*t].push([b[0], b[1], b[2], b[3]]);
            }
        }
    }
    (gt_ids, gt_boxes, pr_ids, pr_boxes)
}

/// `eval_tracking(pipe, videos, frames, n_animals)`: MOTA, IDF1, identity switches and predicted
/// identities of the full detect + pose + track loop on rendered videos of `n_animals` mice, from
/// the `top` and `angled` presets, averaged over the videos.
pub fn eval_tracking(
    pipe: &Pipeline,
    videos: usize,
    frames: usize,
    n_animals: usize,
) -> Result<PyVal> {
    let mut out = PyVal::dict();
    for view in ["top", "angled"] {
        let mut agg = Vec::new();
        for v in 0..videos {
            let mut rng = Rng::new(SEED + 50 + v as u64);
            let scene = simulate_scene(n_animals, frames, "mouse", &mut rng, None)?;
            let cam = &make_cameras(scene.sim.arena_cm, &[view], (320, 256))?[0];
            let fr = render_video(&scene, cam, v as u64);
            let res = pipe.track(fr.iter().map(|f| Ok(f.image.clone())), None)?;
            let (gi, gb, pi, pb) = track_lists(&fr, &res);
            agg.push(tracking_metrics(&gi, &gb, &pi, &pb, 0.5));
        }
        let avg = |f: &dyn Fn(&crate::eval::metrics::TrackingMetrics) -> f64| -> f64 {
            crate::eval::metrics::mean(&agg.iter().map(f).collect::<Vec<_>>())
        };
        out.set(
            view,
            PyVal::dict()
                .with("mota", avg(&|m| m.mota))
                .with("idf1", avg(&|m| m.idf1))
                .with("id_switches", avg(&|m| m.id_switches as f64))
                .with("n_pred_ids", avg(&|m| m.n_pred_ids as f64))
                .with("n_gt_ids", n_animals),
        );
    }
    Ok(out)
}

/// The simulator's pinhole camera as a `multiview/camera.py:Camera` (no distortion), which is what
/// `make_cameras` hands the multi-view pipeline in Python.
pub fn multiview_camera(cam: &SimCamera) -> Camera {
    let k = [
        [cam.focal, 0.0, cam.cx],
        [0.0, cam.focal, cam.cy],
        [0.0, 0.0, 1.0],
    ];
    Camera::new(k, cam.r, cam.t, &[], (cam.width, cam.height), &cam.name)
}

/// `np.nanmedian` (NaN when nothing is finite).
fn nanmedian(v: &[f64]) -> f64 {
    let finite: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if finite.is_empty() {
        f64::NAN
    } else {
        crate::data::measure::median(&finite)
    }
}

/// The scoring half of `eval_multiview`: global identities matched to the simulated animals by
/// median keypoint error (Hungarian), then MPJPE, median error and triangulated share in cm.
pub fn score_multiview(scene: &Scene, res: &MultiViewResult) -> Result<PyVal> {
    let sim = &scene.sim;
    let (n_animals, t, k) = (sim.n_animals, sim.n_frames, NUM_KEYPOINTS);
    let gids: Vec<usize> = res.animals.keys().copied().collect();
    // `np.linalg.norm(X - sim.kpts3d[a], axis=-1)` over `(T, K)`.
    let dist = |x: &dyn Fn(usize, usize) -> [f64; 3], a: usize| -> Vec<f64> {
        let mut d = Vec::with_capacity(t * k);
        for f in 0..t {
            let gt = sim.kpts_at(a, f);
            for (kk, g) in gt.iter().enumerate() {
                let p = x(f, kk);
                d.push(
                    ((p[0] - g[0]).powi(2) + (p[1] - g[1]).powi(2) + (p[2] - g[2]).powi(2)).sqrt(),
                );
            }
        }
        d
    };
    let raw = |g: usize| {
        let kp = &res.animals[&g].tri.keypoints3d;
        move |f: usize, kk: usize| -> [f64; 3] {
            kp.get(f)
                .and_then(|r| r.get(kk))
                .copied()
                .unwrap_or([f64::NAN; 3])
        }
    };
    let mut cost = vec![vec![1e6; gids.len()]; n_animals];
    for (a, row) in cost.iter_mut().enumerate() {
        for (j, g) in gids.iter().enumerate() {
            let d = dist(&raw(*g), a);
            if d.iter().filter(|x| x.is_finite()).count() > 50 {
                row[j] = nanmedian(&d);
            }
        }
    }
    let pairs = if gids.is_empty() || n_animals == 0 {
        Vec::new()
    } else {
        crate::algos::hungarian::linear_sum_assignment(&cost)?
    };
    let (mut errs_raw, mut errs_s, mut coverage) = (Vec::new(), Vec::new(), Vec::new());
    for (a, j) in pairs {
        let g = gids[j];
        let d = dist(&raw(g), a);
        let finite: Vec<f64> = d.iter().copied().filter(|x| x.is_finite()).collect();
        coverage.push(finite.len() as f64 / d.len().max(1) as f64);
        errs_raw.extend(finite);
        if let Some(s) = &res.animals[&g].smoothed3d {
            let sm = |f: usize, kk: usize| -> [f64; 3] {
                let at = (f * k + kk) * 3;
                s.get(at..at + 3)
                    .map_or([f64::NAN; 3], |v| [v[0], v[1], v[2]])
            };
            errs_s.extend(dist(&sm, a));
        }
    }
    let opt = |v: Option<f64>| v.map_or(PyVal::None, PyVal::Float);
    let mut out = PyVal::dict()
        .with("n_global_ids", gids.len())
        .with("n_animals", n_animals)
        .with(
            "mpjpe_cm",
            opt((!errs_raw.is_empty()).then(|| crate::eval::metrics::mean(&errs_raw))),
        )
        .with(
            "median_error_cm",
            opt((!errs_raw.is_empty()).then(|| crate::data::measure::median(&errs_raw))),
        )
        .with(
            "triangulated_fraction",
            if coverage.is_empty() {
                0.0
            } else {
                crate::eval::metrics::mean(&coverage)
            },
        )
        .with(
            "body_length_cm",
            crate::eval::metrics::mean(
                &scene.appearance.iter().map(|a| a.size).collect::<Vec<_>>(),
            ),
        );
    if !errs_s.is_empty() {
        out.set(
            "mpjpe_smoothed_all_frames_cm",
            crate::eval::metrics::mean(&errs_s),
        );
    }
    Ok(out)
}

/// `eval_multiview` with the per-view tracker given: `track(view, frames)` stands in for
/// `pipe.track` (the Python tests monkeypatch it the same way to feed ground-truth tracks).
pub fn eval_multiview_with(
    cfg: &PipelineCfg,
    temporal3d: Option<Model>,
    frames: usize,
    n_animals: usize,
    mut track: impl FnMut(usize, &[Frame]) -> Result<VideoOut>,
) -> Result<PyVal> {
    let coats = ["black", "white", "agouti"];
    let mut rng = Rng::new(SEED + 77);
    let scene = simulate_scene(
        n_animals,
        frames,
        "rat",
        &mut rng,
        Some(&coats[..n_animals.min(3)]),
    )?;
    let cams = make_cameras(scene.sim.arena_cm, &["top", "side", "angled"], (320, 256))?;
    let mut per_view = Vec::with_capacity(cams.len());
    for (i, c) in cams.iter().enumerate() {
        let fr = render_video(&scene, c, i as u64);
        per_view.push(track(i, &fr)?);
    }
    let mut mv = MultiViewPipeline::new(cams.iter().map(multiview_camera).collect(), cfg);
    mv.temporal3d = temporal3d;
    score_multiview(&scene, &mv.run_tracks(per_view)?)
}

/// `eval_multiview(pipe, temporal3d, frames, n_animals)`: `n_animals` rats (black, white, agouti
/// coats) rendered from the `top`, `side` and `angled` presets, tracked per view, fused,
/// triangulated (and smoothed by the 3D temporal model when there is one), and scored in cm.
pub fn eval_multiview(
    pipe: &Pipeline,
    temporal3d: Option<Model>,
    frames: usize,
    n_animals: usize,
) -> Result<PyVal> {
    eval_multiview_with(&pipe.cfg, temporal3d, frames, n_animals, |_, fr| {
        pipe.track(fr.iter().map(|f| Ok(f.image.clone())), None)
    })
}

/// `throughput(pipe, n, size)`: detector milliseconds per frame, pose milliseconds per animal (on
/// the ground-truth boxes) and frames per second of the whole detect + pose + track loop, after a
/// three-frame warm-up. `device` is what the report names (`str(pipe.device)`).
pub fn throughput(pipe: &Pipeline, device: &str, n: usize, size: (usize, usize)) -> Result<PyVal> {
    let mut frames = Vec::with_capacity(n);
    for_frames(n, SEED + 9, size, None, |_, f| {
        frames.push(f);
        Ok(())
    })?;
    for f in frames.iter().take(3) {
        let (boxes, _) = pipe.detect(&f.image, f.image.width, f.image.height)?;
        for b in boxes {
            pipe.estimate_bgr(&f.image, b)?;
        }
    }
    let t0 = Instant::now();
    for f in &frames {
        pipe.detect(&f.image, f.image.width, f.image.height)?;
    }
    let t1 = Instant::now();
    let mut crops = 0usize;
    for f in &frames {
        let boxes = present_boxes(f);
        crops += boxes.len();
        for b in boxes {
            pipe.estimate_bgr(&f.image, b)?;
        }
    }
    let t2 = Instant::now();
    pipe.track(frames.iter().map(|f| Ok(f.image.clone())), None)?;
    let t3 = Instant::now();
    let secs = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64();
    Ok(PyVal::dict()
        .with("device", device)
        .with("detector_ms_per_frame", 1e3 * secs(t0, t1) / n as f64)
        .with(
            "pose_ms_per_animal",
            1e3 * secs(t1, t2) / crops.max(1) as f64,
        )
        .with("detect_pose_track_fps", n as f64 / secs(t2, t3)))
}

/// `_fmt(v)`: three decimals for floats, `str` otherwise.
fn fmt(v: Option<&PyVal>) -> String {
    match v {
        Some(PyVal::Float(x)) => py_float(*x, 3),
        Some(PyVal::Int(i)) => i.to_string(),
        Some(PyVal::Str(s)) => s.clone(),
        Some(PyVal::Bool(b)) => if *b { "True" } else { "False" }.into(),
        Some(PyVal::None) | None => "None".into(),
        Some(other) => other.dumps(),
    }
}

/// `f"{x:.{digits}f}"`, with Python's `nan` / `inf` spellings.
pub fn py_float(x: f64, digits: usize) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x > 0.0 { "inf" } else { "-inf" }.into()
    } else {
        format!("{x:.digits$}")
    }
}

fn items(v: Option<&PyVal>) -> Vec<(String, PyVal)> {
    match v {
        Some(PyVal::Dict(d)) => d.clone(),
        _ => Vec::new(),
    }
}

/// `cli/evaluate/benchmark.py:to_markdown(r)`.
pub fn to_markdown(r: &PyVal) -> String {
    let mut lines: Vec<String> = [
        "# Synthetic benchmark",
        "",
        "Held-out procedural rodent scenes (seeds disjoint from training). These numbers show the",
        "components work together; they are not real-video accuracy.",
        "",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    if let Some(det) = r.get("detection") {
        lines.extend(
            [
                "## Detection",
                "",
                "| view | AP50 | AP75 |",
                "|---|---|---|",
            ]
            .map(String::from),
        );
        for (k, v) in items(Some(det)) {
            lines.push(format!(
                "| {k} | {} | {} |",
                fmt(v.get("ap50")),
                fmt(v.get("ap75"))
            ));
        }
    }
    if let Some(pose) = r.get("pose") {
        lines.extend(
            [
                "",
                "## Pose (GT boxes, visible keypoints)",
                "",
                "| view | species | PCK@0.1 | PCK@0.05 | RMSE px | conf visible / hidden |",
                "|---|---|---|---|---|---|",
            ]
            .map(String::from),
        );
        for (view, d) in items(Some(pose)) {
            for (sp, m) in items(Some(&d)) {
                lines.push(format!(
                    "| {view} | {sp} | {} | {} | {} | {} / {} |",
                    fmt(m.get("pck@0.1")),
                    fmt(m.get("pck@0.05")),
                    fmt(m.get("rmse_px")),
                    fmt(m.get("conf_visible")),
                    fmt(m.get("conf_hidden"))
                ));
            }
        }
    }
    for (key, title) in [
        ("temporal2d", "Temporal LSTM, 2D"),
        ("temporal3d", "Temporal LSTM, 3D"),
    ] {
        if let Some(t) = r.get(key) {
            lines.extend([
                "".into(),
                format!("## {title}"),
                "".into(),
                "| metric | value |".into(),
                "|---|---|".into(),
            ]);
            for (k, v) in items(Some(t)) {
                if k != "note" {
                    lines.push(format!("| {k} | {} |", fmt(Some(&v))));
                }
            }
        }
    }
    for (key, title) in [
        ("behavior2d", "Behavior, 2D random views"),
        ("behavior3d", "Behavior, 3D"),
    ] {
        if let Some(m) = r.get(key) {
            lines.extend([
                "".into(),
                format!("## {title}"),
                "".into(),
                format!(
                    "macro-F1 {}, accuracy {}",
                    fmt(m.get("macro_f1")),
                    fmt(m.get("accuracy"))
                ),
                "".into(),
                "| class | F1 |".into(),
                "|---|---|".into(),
            ]);
            let classes = m
                .get("classes")
                .and_then(PyVal::as_list)
                .unwrap_or_default();
            let f1 = m
                .get("per_class_f1")
                .and_then(PyVal::as_list)
                .unwrap_or_default();
            for (c, f) in classes.iter().zip(f1) {
                lines.push(format!("| {} | {} |", fmt(Some(c)), fmt(Some(f))));
            }
        }
    }
    for (key, v) in items(Some(r)) {
        if !key.starts_with("tracking") {
            continue;
        }
        let mut title = key.replace('_', " ");
        if let Some(first) = title.get(..1) {
            title = first.to_uppercase() + &title[1..].to_lowercase();
        }
        lines.extend([
            "".into(),
            format!("## {title} (full detect+pose+track, 3 mice, 300 frames)"),
            "".into(),
            "| view | MOTA | IDF1 | ID switches | predicted ids (gt 3) |".into(),
            "|---|---|---|---|---|".into(),
        ]);
        for (k, m) in items(Some(&v)) {
            lines.push(format!(
                "| {k} | {} | {} | {} | {} |",
                fmt(m.get("mota")),
                fmt(m.get("idf1")),
                fmt(m.get("id_switches")),
                fmt(m.get("n_pred_ids"))
            ));
        }
    }
    if let Some(mv) = r.get("multiview") {
        lines.extend(
            [
                "",
                "## Multi-camera (3 views, 2 rats, full pipeline + fusion + triangulation)",
                "",
                "| metric | value |",
                "|---|---|",
            ]
            .map(String::from),
        );
        for (k, v) in items(Some(mv)) {
            lines.push(format!("| {k} | {} |", fmt(Some(&v))));
        }
    }
    if let Some(tp) = r.get("throughput").and_then(PyVal::as_list) {
        lines.extend(
            [
                "",
                "## Throughput (320x256 frames)",
                "",
                "| device | detector ms/frame | pose ms/animal | detect+pose+track FPS |",
                "|---|---|---|---|",
            ]
            .map(String::from),
        );
        for t in tp {
            lines.push(format!(
                "| {} | {} | {} | {} |",
                fmt(t.get("device")),
                fmt(t.get("detector_ms_per_frame")),
                fmt(t.get("pose_ms_per_animal")),
                fmt(t.get("detect_pose_track_fps"))
            ));
        }
    }
    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::predict::TrackOut;

    /// `(W, H)` of the simulator's cameras in these tests, as in `tests/test_eval_benchmark.py`.
    const RENDER: (usize, usize) = (160, 128);

    /// The tiny detector fixture (`animalpose fixtures`) and an untrained tiny 25-keypoint pose
    /// network written here (the `pose_tiny` fixture has five keypoints), on the CPU.
    fn tiny_pipeline() -> Option<Pipeline> {
        let models = crate::data::fixtures_dir()?.join("models");
        let det = models.join("detector_tiny.safetensors");
        if !det.is_file() {
            return None;
        }
        let pose = std::env::temp_dir().join(format!(
            "animalpose-bench-pose-{}-{:?}.safetensors",
            std::process::id(),
            std::thread::current().id()
        ));
        let cfg = crate::models::config::ModelConfig::from_json_str(
            r#"{"backbone": {"name": "tiny", "width": 4, "out_channels": 8}, "num_keypoints": 25, "embed_dim": 8}"#,
        )
        .unwrap();
        crate::models::save(
            &pose,
            crate::models::ModelKind::Pose,
            &cfg,
            &mut crate::models::weights::Weights::new(),
        )
        .unwrap();
        Some(
            crate::cli::eval_cmd::pipeline_on(
                &det.to_string_lossy(),
                &pose.to_string_lossy(),
                serde_json::json!({"det_size": [128, 160], "crop_size": 64}),
                serde_json::json!({"max_animals": 3}),
                "cpu",
            )
            .expect("the tiny fixtures build a pipeline"),
        )
        .inspect(|_| {
            let _ = std::fs::remove_file(&pose);
        })
    }

    fn keys(v: &PyVal) -> Vec<String> {
        match v {
            PyVal::Dict(d) => d.iter().map(|(k, _)| k.clone()).collect(),
            _ => Vec::new(),
        }
    }

    fn f(v: &PyVal, k: &str) -> f64 {
        v.get(k).and_then(PyVal::as_f64).unwrap_or(f64::NAN)
    }

    /// `test_the_benchmark_scores_simulations_the_trainers_never_saw`: a seed fixes the frames, and a
    /// different view draws different ones.
    #[test]
    fn frames_are_fixed_by_the_seed_and_the_view() {
        let images = |view| {
            let mut out = Vec::new();
            for_frames(2, SEED + 1, RENDER, view, |_, f| {
                out.push(f.image.pixels);
                Ok(())
            })
            .unwrap();
            out
        };
        let (a, b) = (images(Some("top")), images(Some("top")));
        assert_eq!(a, b);
        assert_ne!(images(Some("side"))[0], a[0]);
        assert!(for_frames(1, SEED, RENDER, Some("front"), |_, _| Ok(())).is_err());
    }

    /// Detection and pose: every view, the IoU threshold and PCK alpha orders, species pooled.
    #[test]
    fn detection_and_pose_cover_every_view() {
        let Some(pipe) = tiny_pipeline() else {
            return;
        };
        let det = eval_detection(&pipe, 4, RENDER).unwrap();
        assert_eq!(keys(&det), ["random_views", "top", "angled", "side"]);
        for view in keys(&det) {
            let m = det.get(&view).unwrap();
            assert_eq!(keys(m), ["ap50", "ap75"]);
            let (a50, a75) = (f(m, "ap50"), f(m, "ap75"));
            assert!(a50.is_nan() || (0.0..=1.0).contains(&a50), "{view}");
            assert!(a75.is_nan() || a75 <= a50, "{view}");
        }
        let pose = eval_pose(&pipe, 4, RENDER).unwrap();
        assert_eq!(keys(&pose), ["random_views", "top", "angled", "side"]);
        for view in keys(&pose) {
            let per = pose.get(&view).unwrap();
            let species = keys(per);
            assert!(species
                .iter()
                .all(|s| ["mouse", "rat", "all"].contains(&s.as_str())));
            if species.is_empty() {
                continue;
            }
            assert_eq!(species.last().map(String::as_str), Some("all"));
            let parts: f64 = ["mouse", "rat"]
                .iter()
                .filter_map(|s| per.get(s))
                .map(|m| f(m, "n_instances"))
                .sum();
            assert_eq!(f(per.get("all").unwrap(), "n_instances"), parts, "{view}");
            for s in &species {
                let m = per.get(s).unwrap();
                assert!(f(m, "rmse_px") > 0.0, "{view} {s}");
                assert!(0.0 <= f(m, "pck@0.05") && f(m, "pck@0.05") <= f(m, "pck@0.1"));
                assert!((0.0..=1.0).contains(&f(m, "conf_visible")), "{view} {s}");
            }
        }
    }

    #[test]
    fn tracking_is_scored_per_view_and_throughput_is_timed() {
        let Some(mut pipe) = tiny_pipeline() else {
            return;
        };
        for embedder in ["model", "color"] {
            pipe.cfg.embedder = embedder.into();
            let r = eval_tracking(&pipe, 1, 12, 2).unwrap();
            assert_eq!(keys(&r), ["top", "angled"]);
            for view in keys(&r) {
                let m = r.get(&view).unwrap();
                assert_eq!(
                    keys(m),
                    ["mota", "idf1", "id_switches", "n_pred_ids", "n_gt_ids"]
                );
                assert_eq!(f(m, "n_gt_ids"), 2.0);
                assert!(f(m, "mota") <= 1.0 && (0.0..=1.0).contains(&f(m, "idf1")));
                assert!(f(m, "id_switches") >= 0.0 && f(m, "n_pred_ids") >= 0.0);
            }
        }
        let t = throughput(&pipe, "cpu", 3, RENDER).unwrap();
        assert_eq!(t.get("device").and_then(PyVal::as_str), Some("cpu"));
        for k in [
            "detector_ms_per_frame",
            "pose_ms_per_animal",
            "detect_pose_track_fps",
        ] {
            assert!(f(&t, k) > 0.0, "{k}");
        }
    }

    /// The ground-truth 2D tracks of a rendered view, as `TrackResult`s (what the Python test
    /// monkeypatches `pipe.track` with).
    fn ground_truth(view: usize, frames: &[Frame]) -> VideoOut {
        let n = frames[0].n_animals();
        let k = NUM_KEYPOINTS;
        let mut out = VideoOut {
            n_frames: frames.len(),
            ..VideoOut::default()
        };
        for a in 0..n {
            let tid = (view * n + a) as i64;
            let mut tr = TrackOut {
                id: tid,
                frames: (0..frames.len()).collect(),
                ..TrackOut::default()
            };
            for fr in frames {
                tr.boxes.extend(fr.boxes[a].map(f64::from));
                for j in 0..k {
                    let p = fr.keypoints[a * k + j];
                    tr.keypoints.extend([f64::from(p[0]), f64::from(p[1])]);
                    tr.conf.push(f64::from(u8::from(fr.visible[a * k + j])));
                }
            }
            out.tracks.insert(tid, tr);
        }
        out
    }

    /// `test_multiview_triangulates_the_two_rats_from_three_views`: exact 2D tracks fuse into the two
    /// rats and triangulate back onto the simulation.
    #[test]
    fn multiview_triangulates_the_two_rats_from_three_views() {
        let cfg = PipelineCfg::default();
        let m = eval_multiview_with(&cfg, None, 20, 2, |v, fr| Ok(ground_truth(v, fr))).unwrap();
        assert_eq!(f(&m, "n_animals"), 2.0);
        assert_eq!(f(&m, "n_global_ids"), 2.0);
        let frac = f(&m, "triangulated_fraction");
        assert!(frac > 0.0 && frac <= 1.0, "{frac}");
        assert!(
            f(&m, "mpjpe_cm") < 0.01 && f(&m, "median_error_cm") < 0.01,
            "{}",
            m.dumps()
        );
        let rat = crate::data::synthetic::body_length_cm("rat").unwrap();
        assert!(rat * 0.8 < f(&m, "body_length_cm") && f(&m, "body_length_cm") < rat * 1.2);
        assert!(m.get("mpjpe_smoothed_all_frames_cm").is_none());
    }

    /// `test_multiview_reports_missing_errors_when_nothing_can_be_triangulated`.
    #[test]
    fn multiview_reports_missing_errors_when_nothing_is_triangulated() {
        let cfg = PipelineCfg::default();
        for has_tracks in [false, true] {
            let m = eval_multiview_with(&cfg, None, 2, 2, |_, fr| {
                let mut out = VideoOut {
                    n_frames: fr.len(),
                    ..VideoOut::default()
                };
                if has_tracks {
                    let k = NUM_KEYPOINTS;
                    out.tracks.insert(
                        0,
                        TrackOut {
                            id: 0,
                            frames: (0..fr.len()).collect(),
                            boxes: vec![0.0; fr.len() * 4],
                            keypoints: vec![0.0; fr.len() * k * 2],
                            conf: vec![0.0; fr.len() * k],
                            ..TrackOut::default()
                        },
                    );
                }
                Ok(out)
            })
            .unwrap();
            assert_eq!(f(&m, "triangulated_fraction"), 0.0);
            assert!(matches!(m.get("mpjpe_cm"), Some(PyVal::None)));
            assert!(matches!(m.get("median_error_cm"), Some(PyVal::None)));
        }
    }

    #[test]
    fn markdown_matches_the_python_report() {
        let r = PyVal::dict()
            .with(
                "temporal2d",
                PyVal::dict()
                    .with("observed_raw_rmse_px", 1.23456)
                    .with("gap_lstm_rmse_px", 2.0)
                    .with("note", "x"),
            )
            .with(
                "behavior2d",
                PyVal::dict()
                    .with("macro_f1", 0.5)
                    .with("accuracy", 0.75)
                    .with("per_class_f1", vec![0.25, f64::NAN])
                    .with("classes", vec!["resting", "walking"]),
            )
            .with(
                "tracking_model_embedding",
                PyVal::dict().with(
                    "top",
                    PyVal::dict()
                        .with("mota", 0.9)
                        .with("idf1", 0.8)
                        .with("id_switches", 1.5)
                        .with("n_pred_ids", 3.0),
                ),
            );
        // python: print(to_markdown(r)) for the same dict
        let want = "# Synthetic benchmark\n\nHeld-out procedural rodent scenes (seeds disjoint from training). These numbers show the\ncomponents work together; they are not real-video accuracy.\n\n\n## Temporal LSTM, 2D\n\n| metric | value |\n|---|---|\n| observed_raw_rmse_px | 1.235 |\n| gap_lstm_rmse_px | 2.000 |\n\n## Behavior, 2D random views\n\nmacro-F1 0.500, accuracy 0.750\n\n| class | F1 |\n|---|---|\n| resting | 0.250 |\n| walking | nan |\n\n## Tracking model embedding (full detect+pose+track, 3 mice, 300 frames)\n\n| view | MOTA | IDF1 | ID switches | predicted ids (gt 3) |\n|---|---|---|---|---|\n| top | 0.900 | 0.800 | 1.500 | 3.000 |\n";
        assert_eq!(to_markdown(&r), want);
    }
}
