//! `animalpose train arena`: arena detectors from the hand-labelled frames of
//! `scripts/label_arena.py`, the port of `src/animalpose/train/arena.py` (`animalpose train arena`
//! in Python takes the same flags and writes the same files).
//!
//! One network per arena definition (`configs/arenas/<type>.yaml`): the pose network (ResNet-18 +
//! FPN) over the whole top-view frame at 384x288, one heatmap and offset per arena point, trained
//! with the pose loss ([`crate::models::losses::pose_loss`]). It is saved as an `arena` checkpoint
//! whose model config carries the definition in its `arena` entry, which
//! [`crate::assay::arena_model::ArenaModel::load`] reads.
//!
//! Augmentation as in Python: rotations up to 12°, scale 0.8-1.2, shifts up to 10%, horizontal and
//! vertical flips (the points are put back into the definition's order; transforms that push a
//! point out of the frame are redrawn), brightness, contrast, gamma, blur, noise, and dark blobs
//! for a mouse or a hand. AdamW under `OneCycleLR(max_lr, pct_start=0.1)` with its momentum cycle.
//!
//! Runs per type: `heldout` (a fifth of each experiment's videos left out), `loeo:<e>` (experiment
//! `e` left out, types with several setups), `final` (every labelled frame: the network that
//! ships). Writes `<out>/runs/arena_<type>.safetensors`, `<out>/report_<type>.json` and
//! `<out>/report.txt`; frames are read from the videos once and cached in `<out>/frames/<type>/`,
//! the same cache the Python trainer reads and writes.
//!
//! `// differs from Python:`
//! * The checkpoint is `.safetensors` in `f32` (Python writes a half-precision `.pt`); the model
//!   config, its `arena` entry and the `trained_on_frames` extra are the same.
//! * There are no ImageNet weights here: `resnet18` starts from this port's initialisation unless
//!   `--init` names a checkpoint to copy matching tensors from (e.g. `weights/pose_general.pt`).
//! * Training runs on the CPU; `--device` only moves the evaluation forward passes to the GPU
//!   (`--features mps`). Augmentations draw from [`Rng`], not Python's `random`.
//! * Weight decay skips bias / norm parameters, as in every Rust trainer ([`crate::tensor::adamw_step`]).
//! * A video is found through `--videos` or the definition's `sources.folder`; the Python fallback
//!   to the `paths3d` module is not available.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use clap::{value_parser, Arg, ArgAction, ArgMatches, Command};
use serde_json::{json, Value};

use super::arena_def::{self, Definition, P};
use super::images::{batch_range, build_items, run_steps};
use super::{assign_slots, output, slots_of, visit_slots, Trainer};
use crate::algos::image::{Image, ToGray};
use crate::assay::arena_model::ArenaModel;
use crate::data::synthetic::Rng;
use crate::models::config::ModelConfig;
use crate::models::losses::{pose_loss, pose_targets};
use crate::models::weights::Weights;
use crate::models::{Model, ModelKind};
use crate::tensor::{adamw_step, AdamW, Ctx, Graph, NodeId, Schedule};

/// The network input `[width, height]` of the shipped recipe.
pub const INPUT_SIZE: [usize; 2] = [384, 288];
/// The kinds of run, in the order they are trained.
pub const RUNS: [&str; 3] = ["heldout", "loeo", "final"];

/// Everything `animalpose train arena` takes.
#[derive(Clone, Debug)]
pub struct Options {
    pub labels: PathBuf,
    pub out: PathBuf,
    pub definitions: PathBuf,
    /// An arena type, or `all`.
    pub arena_type: String,
    pub steps: usize,
    /// `heldout`, `loeo` (every `loeo:<e>`), `loeo:<e>`, `final`.
    pub runs: Vec<String>,
    pub device: String,
    /// `<videos>/<experiment>/<stem>.mp4` or `<videos>/<stem>.mp4`.
    pub videos: Option<PathBuf>,
    pub batch_size: usize,
    pub workers: usize,
    /// `[width, height]`, multiples of 32.
    pub input_size: [usize; 2],
    /// `resnet18` or `tiny`.
    pub backbone: String,
    /// Asked-for ImageNet weights (only reported here: see the module notes).
    pub pretrained: bool,
    pub init: Option<PathBuf>,
    pub lr: f64,
    pub seed: u64,
    pub log_every: usize,
}

impl Options {
    /// The defaults of the command line, for `labels` and `out`.
    pub fn new(labels: impl Into<PathBuf>, out: impl Into<PathBuf>) -> Self {
        Self {
            labels: labels.into(),
            out: out.into(),
            definitions: default_definitions(),
            arena_type: "all".into(),
            steps: 3000,
            runs: RUNS.iter().map(|s| (*s).to_owned()).collect(),
            device: "auto".into(),
            videos: None,
            batch_size: 16,
            workers: 8,
            input_size: INPUT_SIZE,
            backbone: "resnet18".into(),
            pretrained: true,
            init: None,
            lr: 5e-4,
            seed: 0,
            log_every: 500,
        }
    }
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_default()
}

fn default_definitions() -> PathBuf {
    crate::data::repo_root()
        .map(|r| r.join("configs/arenas"))
        .unwrap_or_else(|| PathBuf::from("configs/arenas"))
}

/// `--run`: `heldout`, `loeo`, `loeo:<experiment>`, `final`, `all`, or a comma list of them.
pub fn parse_runs(text: &str) -> Result<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    for part in text.split(',').map(str::trim) {
        let add: Vec<String> = if part == "all" {
            RUNS.iter().map(|s| (*s).to_owned()).collect()
        } else if RUNS.contains(&part) || part.starts_with("loeo:") {
            vec![part.to_owned()]
        } else {
            bail!("--run {part:?}: choose heldout, loeo, loeo:<experiment>, final or all");
        };
        for a in add {
            if !out.contains(&a) {
                out.push(a);
            }
        }
    }
    Ok(out)
}

/// The `arena` subcommand of `animalpose train`.
pub fn command() -> Command {
    let path = || value_parser!(PathBuf);
    Command::new("arena")
        .about("arena detectors from scripts/label_arena.py labels (one network per arena type)")
        .long_about(
            "Train arena detectors: the pose network over the whole top-view frame, one point per \
             arena landmark. Writes <out>/runs/arena_<type>.safetensors, <out>/report_<type>.json \
             and <out>/report.txt (the Python command writes arena_<type>.pt).",
        )
        .arg(Arg::new("labels").long("labels").value_name("DIR").value_parser(path())
            .help("folder of <type>.json label files (default: ~/upload/arena_labels)"))
        .arg(Arg::new("out").long("out").value_name("DIR").value_parser(path())
            .help("output folder: runs/, frames/ cache, reports (default: ~/upload/arena)"))
        .arg(Arg::new("definitions").long("definitions").value_name("DIR").value_parser(path())
            .help("folder of arena definitions (default: configs/arenas)"))
        .arg(Arg::new("type").long("type").default_value("all").help("an arena type, or all"))
        .arg(Arg::new("steps").long("steps").default_value("3000").value_parser(value_parser!(usize))
            .help("training steps per run"))
        .arg(Arg::new("run").long("run").default_value("all")
            .help("heldout, loeo, loeo:<experiment>, final or all; a comma list is fine"))
        .arg(Arg::new("device").long("device").default_value("auto")
            .help("auto, mps or cpu: training runs on the CPU, evaluation on the GPU when allowed"))
        .arg(Arg::new("videos").long("videos").value_name("DIR").value_parser(path())
            .help("where the labelled videos are: <videos>/<experiment>/<stem>.mp4 or <videos>/<stem>.mp4 \
                   (default: the definition's sources.folder)"))
        .arg(Arg::new("batch_size").long("batch-size").default_value("16").value_parser(value_parser!(usize)))
        .arg(Arg::new("workers").long("workers").default_value("8").value_parser(value_parser!(usize))
            .help("threads building the batches"))
        .arg(Arg::new("input_size").long("input-size").num_args(2).value_names(["W", "H"])
            .default_values(["384", "288"]).value_parser(value_parser!(usize))
            .help("network input, multiples of 32"))
        .arg(Arg::new("backbone").long("backbone").default_value("resnet18")
            .value_parser(["resnet18", "tiny"]))
        .arg(Arg::new("no_pretrained").long("no-pretrained").action(ArgAction::SetTrue)
            .help("accepted for the Python command's sake: this port has no ImageNet weights"))
        .arg(Arg::new("init").long("init").value_name("CHECKPOINT").value_parser(path())
            .help("copy every tensor of matching name and shape from this checkpoint (.pt or .safetensors)"))
        .arg(Arg::new("seed").long("seed").default_value("0").value_parser(value_parser!(u64)))
        .arg(Arg::new("log_every").long("log-every").default_value("500").value_parser(value_parser!(usize)))
}

/// [`Options`] from the parsed `arena` subcommand.
pub fn options(m: &ArgMatches) -> Result<Options> {
    let path = |key: &str| m.get_one::<PathBuf>(key).cloned();
    let size: Vec<usize> = m
        .get_many::<usize>("input_size")
        .context("--input-size W H")?
        .copied()
        .collect();
    let mut opts = Options::new(
        path("labels").unwrap_or_else(|| home().join("upload/arena_labels")),
        path("out").unwrap_or_else(|| home().join("upload/arena")),
    );
    if let Some(d) = path("definitions") {
        opts.definitions = d;
    }
    let text = |key: &str| m.get_one::<String>(key).cloned().unwrap_or_default();
    opts.arena_type = text("type");
    opts.steps = *m.get_one::<usize>("steps").context("--steps")?;
    opts.runs = parse_runs(&text("run"))?;
    opts.device = text("device");
    opts.videos = path("videos");
    opts.batch_size = *m.get_one::<usize>("batch_size").context("--batch-size")?;
    opts.workers = *m.get_one::<usize>("workers").context("--workers")?;
    opts.input_size = [size[0], size[1]];
    opts.backbone = text("backbone");
    opts.pretrained = !m.get_flag("no_pretrained");
    opts.init = path("init");
    opts.seed = *m.get_one::<u64>("seed").context("--seed")?;
    opts.log_every = (*m.get_one::<usize>("log_every").context("--log-every")?).max(1);
    Ok(opts)
}

/// `animalpose train arena ...`.
pub fn run_cli(m: &ArgMatches) -> Result<()> {
    let opts = options(m)?;
    train_arenas(&opts, &mut |line| println!("{line}")).map(|_| ())
}

// ---------------------------------------------------------------- labelled frames

/// One labelled frame: its points in the definition's saved order, frame pixels.
#[derive(Clone, Debug)]
pub struct Sample {
    pub exp: String,
    pub video: String,
    pub frame: String,
    pub path: PathBuf,
    pub pts: Vec<P>,
}

/// The cached grey frame of `frame` of `<exp>/<stem>`.
pub fn cache_name(exp: &str, stem: &str, frame: &str) -> String {
    format!("{exp}__{stem}__{frame}.png")
}

fn video_path(def: &Definition, exp: &str, stem: &str, videos: Option<&Path>) -> Result<PathBuf> {
    if let Some(v) = videos {
        let nested = v.join(exp).join(format!("{stem}.mp4"));
        let flat = v.join(format!("{stem}.mp4"));
        return Ok(if !nested.exists() && flat.exists() {
            flat
        } else {
            nested
        });
    }
    match &def.folder {
        Some(folder) => Ok(folder.join(format!("{stem}.mp4"))),
        None => bail!(
            "{exp}/{stem}: the definition {} has no sources.folder and --videos is not set",
            def.name
        ),
    }
}

/// Reads one cached grey frame.
pub fn read_grey(path: &Path) -> Result<Image> {
    let img = image::open(path)
        .with_context(|| format!("cannot read {}", path.display()))?
        .to_luma8();
    Ok(Image {
        width: img.width(),
        height: img.height(),
        pixels: img.into_raw(),
    })
}

fn write_grey(path: &Path, img: &Image) -> Result<()> {
    image::GrayImage::from_raw(img.width, img.height, img.pixels.clone())
        .context("a frame of the wrong size")?
        .save(path)
        .with_context(|| format!("cannot write {}", path.display()))
}

/// Every labelled frame of `def` (grey images cached as PNG under `cache`), points in saved order.
pub fn load_samples(
    def: &Definition,
    labels: &Path,
    cache: &Path,
    videos: Option<&Path>,
    log: &mut dyn FnMut(&str),
) -> Result<Vec<Sample>> {
    let file = labels.join(format!("{}.json", def.name));
    let data: Value = serde_json::from_str(
        &std::fs::read_to_string(&file)
            .with_context(|| format!("cannot read {}", file.display()))?,
    )
    .with_context(|| format!("{} is not JSON", file.display()))?;
    let entries = data
        .get("videos")
        .and_then(Value::as_object)
        .with_context(|| format!("{} has no videos", file.display()))?;
    std::fs::create_dir_all(cache).with_context(|| format!("cannot create {}", cache.display()))?;
    let mut keys: Vec<&String> = entries.keys().collect();
    keys.sort();
    let mut samples = Vec::new();
    for key in keys {
        let (exp, stem) = key
            .split_once('/')
            .with_context(|| format!("{key:?} is not <experiment>/<video>"))?;
        let Some(frames) = entries[key].get("frames").and_then(Value::as_object) else {
            continue;
        };
        let mut missing = Vec::new();
        for f in frames.keys() {
            if !cache.join(cache_name(exp, stem, f)).exists() {
                missing.push(
                    f.parse::<usize>()
                        .with_context(|| format!("{key}: frame {f:?} is not a number"))?,
                );
            }
        }
        if !missing.is_empty() {
            let read = video_path(def, exp, stem, videos)
                .and_then(|path| crate::data::video::frames_at(&path, &missing));
            match read {
                Ok(list) => {
                    for (index, bgr) in list {
                        let grey = bgr.to_gray();
                        let img = Image {
                            width: grey.width,
                            height: grey.height,
                            pixels: grey
                                .pixels
                                .iter()
                                .map(|v| v.round().clamp(0.0, 255.0) as u8)
                                .collect(),
                        };
                        write_grey(&cache.join(cache_name(exp, stem, &index.to_string())), &img)?;
                    }
                }
                Err(err) => log(&format!("  {key}: frames not read ({err:#})")),
            }
        }
        for (f, pts) in frames {
            let path = cache.join(cache_name(exp, stem, f));
            if !path.exists() {
                continue;
            }
            let pts: Vec<P> = serde_json::from_value(pts.clone())
                .with_context(|| format!("{key} frame {f}: the points are not [[x, y], ...]"))?;
            let pts = def
                .ordered(&pts)
                .with_context(|| format!("{key} frame {f}"))?;
            samples.push(Sample {
                exp: exp.to_owned(),
                video: key.clone(),
                frame: f.clone(),
                path,
                pts,
            });
        }
    }
    Ok(samples)
}

/// `(run, train, test)` sample indices for the runs asked for: heldout, loeo:<e>..., final.
pub fn splits(samples: &[Sample], wanted: &[String]) -> Vec<(String, Vec<usize>, Vec<usize>)> {
    let mut exps: Vec<&str> = samples.iter().map(|s| s.exp.as_str()).collect();
    exps.sort_unstable();
    exps.dedup();
    let mut held: Vec<&str> = Vec::new();
    for e in &exps {
        let mut vids: Vec<&str> = samples
            .iter()
            .filter(|s| s.exp == *e)
            .map(|s| s.video.as_str())
            .collect();
        vids.sort_unstable();
        vids.dedup();
        let pick: Vec<&str> = vids.iter().skip(2).step_by(5).copied().collect();
        held.extend(if pick.is_empty() {
            vids.into_iter().take(1).collect()
        } else {
            pick
        });
    }
    let all: Vec<usize> = (0..samples.len()).collect();
    let part = |keep: &dyn Fn(&Sample) -> bool| -> Vec<usize> {
        all.iter().copied().filter(|&i| keep(&samples[i])).collect()
    };
    let wants = |r: &str| wanted.iter().any(|w| w == r);
    let mut runs = Vec::new();
    if wants("heldout") {
        runs.push((
            "heldout".to_owned(),
            part(&|s| !held.contains(&s.video.as_str())),
            part(&|s| held.contains(&s.video.as_str())),
        ));
    }
    if exps.len() > 1 {
        for e in &exps {
            if wants("loeo") || wants(&format!("loeo:{e}")) {
                runs.push((
                    format!("loeo:{e}"),
                    part(&|s| s.exp != *e),
                    part(&|s| s.exp == *e),
                ));
            }
        }
    }
    if wants("final") {
        runs.push(("final".to_owned(), all.clone(), Vec::new()));
    }
    runs
}

// ---------------------------------------------------------------- augmentation

/// A 3x3 affine matrix acting on `[x, y, 1]`.
type M = [[f64; 3]; 3];

fn mul(a: &M, b: &M) -> M {
    let mut out = [[0.0; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    out
}

fn apply(m: &M, p: P) -> P {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2],
    ]
}

/// The inverse of an affine matrix.
fn invert(m: &M) -> M {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let (a, b, c, d) = (m[1][1] / det, -m[0][1] / det, -m[1][0] / det, m[0][0] / det);
    [
        [a, b, -(a * m[0][2] + b * m[1][2])],
        [c, d, -(c * m[0][2] + d * m[1][2])],
        [0.0, 0.0, 1.0],
    ]
}

/// The pure scale from a `w x h` frame to the input size.
fn base(img: &Image, size: [usize; 2]) -> M {
    [
        [size[0] as f64 / f64::from(img.width), 0.0, 0.0],
        [0.0, size[1] as f64 / f64::from(img.height), 0.0],
        [0.0, 0.0, 1.0],
    ]
}

/// `Frames.geometric`: a random affine on top of `base` that keeps every point inside the frame.
fn geometric(pts: &[P], base: &M, size: [usize; 2], rng: &mut Rng) -> M {
    let (w, h) = (size[0] as f64, size[1] as f64);
    for _ in 0..20 {
        // `cv2.getRotationMatrix2D((w/2, h/2), angle, scale)`.
        let angle = rng.uniform(-12.0, 12.0).to_radians();
        let scale = rng.uniform(0.8, 1.2);
        let (al, be) = (scale * angle.cos(), scale * angle.sin());
        let (cx, cy) = (w / 2.0, h / 2.0);
        let mut a: M = [
            [al, be, (1.0 - al) * cx - be * cy],
            [-be, al, be * cx + (1.0 - al) * cy],
            [0.0, 0.0, 1.0],
        ];
        a[0][2] += rng.uniform(-0.1, 0.1) * w;
        a[1][2] += rng.uniform(-0.1, 0.1) * h;
        if rng.random() < 0.5 {
            a = mul(&[[-1.0, 0.0, w], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], &a);
        }
        if rng.random() < 0.5 {
            a = mul(&[[1.0, 0.0, 0.0], [0.0, -1.0, h], [0.0, 0.0, 1.0]], &a);
        }
        let m = mul(&a, base);
        let inside = pts.iter().all(|p| {
            let q = apply(&m, *p);
            q[0] >= 2.0 && q[1] >= 2.0 && q[0] < w - 2.0 && q[1] < h - 2.0
        });
        if inside {
            return m;
        }
    }
    *base
}

/// OpenCV's `BORDER_REFLECT` (`fedcba|abcdefgh|hgfedcb`).
fn reflect(mut i: i64, n: i64) -> usize {
    if n <= 1 {
        return 0;
    }
    loop {
        if i < 0 {
            i = -i - 1;
        } else if i >= n {
            i = 2 * n - i - 1;
        } else {
            return i as usize;
        }
    }
}

/// OpenCV's `BORDER_REFLECT_101` (`gfedcb|abcdefgh|gfedcba`), `GaussianBlur`'s default.
fn reflect101(mut i: i64, n: i64) -> usize {
    if n <= 1 {
        return 0;
    }
    loop {
        if i < 0 {
            i = -i;
        } else if i >= n {
            i = 2 * n - i - 2;
        } else {
            return i as usize;
        }
    }
}

/// `cv2.warpAffine(img, m, size, INTER_LINEAR, BORDER_REFLECT)` of a grey frame, as `f32` levels.
fn warp(img: &Image, m: &M, size: [usize; 2]) -> Vec<f32> {
    let inv = invert(m);
    let (w, h) = (i64::from(img.width), i64::from(img.height));
    let px = |x: i64, y: i64| f32::from(img.pixels[reflect(y, h) * w as usize + reflect(x, w)]);
    let mut out = vec![0f32; size[0] * size[1]];
    for y in 0..size[1] {
        for x in 0..size[0] {
            let s = apply(&inv, [x as f64, y as f64]);
            let (x0, y0) = (s[0].floor(), s[1].floor());
            let (tx, ty) = ((s[0] - x0) as f32, (s[1] - y0) as f32);
            let (x0, y0) = (x0 as i64, y0 as i64);
            let top = px(x0, y0) * (1.0 - tx) + px(x0 + 1, y0) * tx;
            let bottom = px(x0, y0 + 1) * (1.0 - tx) + px(x0 + 1, y0 + 1) * tx;
            out[y * size[0] + x] = top * (1.0 - ty) + bottom * ty;
        }
    }
    out
}

/// `cv2.GaussianBlur(img, (0, 0), sigma)` of a float image: kernel size `round(8 sigma + 1) | 1`.
fn gaussian_blur(img: &mut [f32], w: usize, h: usize, sigma: f64) {
    let size = ((sigma * 8.0 + 1.0).round() as i64) | 1;
    let r = size / 2;
    let mut k: Vec<f64> = (-r..=r)
        .map(|i| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp())
        .collect();
    let total: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= total);
    let mut tmp = vec![0f32; img.len()];
    for y in 0..h {
        for x in 0..w {
            let s: f64 = (-r..=r)
                .map(|i| {
                    k[(i + r) as usize] * f64::from(img[y * w + reflect101(x as i64 + i, w as i64)])
                })
                .sum();
            tmp[y * w + x] = s as f32;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let s: f64 = (-r..=r)
                .map(|i| {
                    k[(i + r) as usize] * f64::from(tmp[reflect101(y as i64 + i, h as i64) * w + x])
                })
                .sum();
            img[y * w + x] = s as f32;
        }
    }
}

/// `cv2.ellipse(img, centre, axes, angle, 0, 360, value, -1)`: a filled rotated ellipse.
fn fill_ellipse(
    img: &mut [f32],
    w: usize,
    h: usize,
    c: [i64; 2],
    axes: [i64; 2],
    angle: f64,
    value: f32,
) {
    let (cos, sin) = (angle.to_radians().cos(), angle.to_radians().sin());
    let (a, b) = (axes[0].max(1) as f64, axes[1].max(1) as f64);
    let r = axes[0].max(axes[1]);
    for y in (c[1] - r).max(0)..=(c[1] + r).min(h as i64 - 1) {
        for x in (c[0] - r).max(0)..=(c[0] + r).min(w as i64 - 1) {
            let (dx, dy) = ((x - c[0]) as f64, (y - c[1]) as f64);
            let (u, v) = (dx * cos + dy * sin, -dx * sin + dy * cos);
            if (u / a).powi(2) + (v / b).powi(2) <= 1.0 {
                img[y as usize * w + x as usize] = value;
            }
        }
    }
}

/// `photometric`: brightness, contrast, gamma, sometimes blur, up to 3 dark blobs, noise.
fn photometric(img: &mut [f32], w: usize, h: usize, rng: &mut Rng) {
    let gain = rng.uniform(0.6, 1.4) as f32;
    let bias = rng.uniform(-40.0, 40.0) as f32;
    let gamma = rng.uniform(0.7, 1.4) as f32;
    for v in img.iter_mut() {
        *v = 255.0 * ((*v * gain + bias).clamp(0.0, 255.0) / 255.0).powf(gamma);
    }
    if rng.random() < 0.3 {
        let sigma = rng.uniform(0.5, 2.0);
        gaussian_blur(img, w, h, sigma);
    }
    for _ in 0..rng.integers(0, 4) {
        // a mouse, a hand, a cable
        let c = [
            rng.uniform(0.0, w as f64) as i64,
            rng.uniform(0.0, h as f64) as i64,
        ];
        let axes = [rng.uniform(5.0, 30.0) as i64, rng.uniform(3.0, 15.0) as i64];
        let angle = rng.uniform(0.0, 180.0);
        let value = rng.uniform(0.0, 80.0) as f32;
        fill_ellipse(img, w, h, c, axes, angle, value);
    }
    let sd = rng.uniform(0.0, 8.0);
    for v in img.iter_mut() {
        *v = (*v + rng.normal(0.0, sd) as f32).clamp(0.0, 255.0);
    }
}

/// One training input: the RGB `[0, 1]` planes and the points in input pixels, in saved order.
struct Item {
    input: Vec<f32>,
    pts: Vec<P>,
}

/// `Frames(train=True)`: the training set, drawn so every experiment is seen equally often.
struct Frames<'a> {
    def: &'a Definition,
    samples: &'a [Sample],
    images: &'a [Image],
    by_exp: Vec<Vec<usize>>,
    size: [usize; 2],
}

impl<'a> Frames<'a> {
    fn new(
        def: &'a Definition,
        samples: &'a [Sample],
        images: &'a [Image],
        subset: &[usize],
        size: [usize; 2],
    ) -> Self {
        let mut exps: Vec<&str> = Vec::new();
        let mut by_exp: Vec<Vec<usize>> = Vec::new();
        for &i in subset {
            match exps.iter().position(|e| *e == samples[i].exp) {
                Some(at) => by_exp[at].push(i),
                None => {
                    exps.push(&samples[i].exp);
                    by_exp.push(vec![i]);
                }
            }
        }
        Self {
            def,
            samples,
            images,
            by_exp,
            size,
        }
    }

    fn item(&self, rng: &mut Rng) -> Result<Item> {
        let list = &self.by_exp[rng.integers(0, self.by_exp.len() as i64) as usize];
        let s = list[rng.integers(0, list.len() as i64) as usize];
        let img = &self.images[s];
        let m = geometric(&self.samples[s].pts, &base(img, self.size), self.size, rng);
        let mut plane = warp(img, &m, self.size);
        let pts: Vec<P> = self.samples[s].pts.iter().map(|p| apply(&m, *p)).collect();
        let pts = self.def.ordered(&pts)?;
        photometric(&mut plane, self.size[0], self.size[1], rng);
        let input = (0..3)
            .flat_map(|_| plane.iter().map(|v| v / 255.0))
            .collect();
        Ok(Item { input, pts })
    }
}

// ---------------------------------------------------------------- train / evaluate

/// `torch.optim.lr_scheduler.OneCycleLR(max_lr, total_steps, pct_start)` with its defaults (cosine,
/// `div_factor` 25, `final_div_factor` 1e4, momentum 0.95 -> 0.85 -> 0.95): the learning-rate
/// multiplier of `max_lr` and Adam's beta1 at 0-based step `step`.
pub fn one_cycle(step: usize, total: usize, pct_start: f64) -> (f64, f64) {
    let anneal = |start: f64, end: f64, pct: f64| {
        end + (start - end) / 2.0 * ((std::f64::consts::PI * pct).cos() + 1.0)
    };
    let (initial, peak) = (1.0 / 25.0, 1.0);
    let floor = initial / 1e4;
    let end1 = pct_start * total as f64 - 1.0;
    let end2 = total as f64 - 1.0;
    let s = step as f64;
    let pct = |from: f64, to: f64| {
        if to - from <= 0.0 {
            1.0
        } else {
            (s - from) / (to - from)
        }
    };
    if s <= end1 {
        let p = pct(0.0, end1);
        (anneal(initial, peak, p), anneal(0.95, 0.85, p))
    } else {
        let p = pct(end1, end2);
        (anneal(peak, floor, p), anneal(0.85, 0.95, p))
    }
}

/// The model config the checkpoint carries (`model_cfg` of the Python `save`).
fn model_cfg(def: &Definition, opts: &Options) -> Result<ModelConfig> {
    ModelConfig::from_json(&json!({
        "backbone": {"name": opts.backbone, "out_channels": 64, "pretrained": false},
        "num_keypoints": def.points.len(),
        "embed_dim": 64,
        "arena": def.model_cfg(opts.input_size),
    }))
}

/// Copies every tensor of `path` whose name and size match a slot of `model`.
fn init_from(model: &mut Model, path: &Path) -> Result<(usize, usize)> {
    let (_, _, weights) = crate::models::load(path)
        .with_context(|| format!("cannot read --init {}", path.display()))?;
    let (mut hit, mut total) = (0, 0);
    visit_slots(model, &mut |slot| {
        total += 1;
        if let Some(t) = weights.get(&slot.name) {
            if t.shape == slot.shape.as_slice() {
                slot.data.clone_from(&t.data);
                hit += 1;
            }
        }
    });
    Ok((hit, total))
}

/// `loss.backward()` + `opt.step()` + `sched.step()` under the one-cycle schedule, for a loss
/// whose output gradients are known (the surrogate `sum(out * grad)` has its parameter gradient).
fn one_cycle_step(
    run: &mut Trainer,
    g: &mut Graph,
    seeds: &[(NodeId, &Vec<f32>)],
    step: usize,
    steps: usize,
) -> Result<()> {
    let mut total: Option<NodeId> = None;
    for (node, grad) in seeds {
        let shape = g.shape(*node).clone();
        ensure!(
            grad.len() == Graph::numel(&shape),
            "a loss gradient of the wrong size"
        );
        let seed = g.from_data(grad.to_vec(), &shape);
        let prod = g.mul(*node, seed);
        let sum = g.sum_all(prod);
        total = Some(match total {
            Some(t) => g.add(t, sum),
            None => sum,
        });
    }
    g.backward(total.context("no output to train")?)?;
    let mut grads: Vec<Vec<f32>> = vec![Vec::new(); run.params.len()];
    for (slot, grad) in g.param_grads() {
        if slot < grads.len() {
            grads[slot] = grad;
        }
    }
    let (scale, beta1) = one_cycle(step, steps, 0.1);
    run.opt.set_scale(scale as f32);
    run.opt.betas.0 = beta1 as f32;
    adamw_step(&mut run.params, &grads, &run.names, &mut run.opt);
    run.write_back();
    Ok(())
}

/// One training run over the `train` samples; the model config and weights it ends with.
#[allow(clippy::too_many_arguments)]
fn train_run(
    def: &Definition,
    samples: &[Sample],
    images: &[Image],
    train: &[usize],
    opts: &Options,
    run_no: u64,
    log: &mut dyn FnMut(&str),
) -> Result<(ModelConfig, Weights)> {
    let mcfg = model_cfg(def, opts)?;
    let mut model = Model::build(ModelKind::Arena, &mcfg, &Weights::new())
        .context("cannot build the arena network")?;
    let stride = match &model {
        Model::Pose(m) => m.stride(),
        _ => bail!("an arena network is a pose network"),
    };
    if let Some(init) = &opts.init {
        let (hit, total) = init_from(&mut model, init)?;
        log(&format!(
            "    initialised {hit} of {total} tensors from {}",
            init.display()
        ));
    }
    assign_slots(&mut model, 0);
    let mut slots = slots_of(&mut model);
    slots.sort_by_key(|s| s.slot);
    let (mut names, mut params) = (Vec::new(), Vec::new());
    for slot in slots.iter().filter(|s| s.trainable) {
        names.push(slot.name.clone());
        params.push(slot.data.clone());
    }
    let mut run = Trainer {
        model,
        names,
        params,
        clip: f64::INFINITY,
        opt: AdamW::new(opts.lr as f32, 1e-4),
        schedule: Schedule::new(opts.steps),
        ctx: Ctx::train(opts.seed.wrapping_add(run_no)),
    };
    let frames = Frames::new(def, samples, images, train, opts.input_size);
    let [w, h] = opts.input_size;
    let (k, bs) = (def.points.len(), opts.batch_size.max(1));
    let hw = (h / stride, w / stride);
    let seed = opts.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (run_no << 48);
    let build = |step: usize| -> Result<Vec<Item>> {
        build_items(batch_range(step, bs), opts.workers, &|i| {
            frames.item(&mut Rng::new(seed ^ i))
        })
    };
    let started = Instant::now();
    run_steps(opts.steps, &build, |step, items| {
        let b = items.len();
        let mut input = Vec::with_capacity(b * 3 * w * h);
        let mut kpts = Vec::with_capacity(b * k);
        for it in &items {
            input.extend_from_slice(&it.input);
            kpts.extend(it.pts.iter().map(|p| [p[0] as f32, p[1] as f32]));
        }
        let state = vec![2i64; b * k];
        let mut g = Graph::new();
        let x = g.from_data(input, &[b, 3, h, w]);
        let out = run.model.forward_named(&mut run.ctx, &mut g, &[x])?;
        let (heat, offset, emb) = (
            output(&out, "heat")?,
            output(&out, "offset")?,
            output(&out, "embedding")?,
        );
        let embed_dim = g.shape(emb).get(1).copied().unwrap_or(0);
        let tgt = pose_targets(&kpts, &state, b, k, hw, stride, 1.5, 0.5, 2.0);
        let loss = pose_loss(
            g.value(heat),
            g.value(offset),
            g.value(emb),
            embed_dim,
            &tgt,
            None,
            0.05,
            0.1,
            10.0,
            None,
        );
        one_cycle_step(
            &mut run,
            &mut g,
            &[(heat, &loss.grads[0]), (offset, &loss.grads[1])],
            step - 1,
            opts.steps,
        )?;
        if (step - 1) % opts.log_every == 0 || step == opts.steps {
            log(&format!(
                "    step {:5}  loss {:.4}  {:.0}s",
                step - 1,
                loss.total(),
                started.elapsed().as_secs_f64()
            ));
        }
        Ok(())
    })?;
    let mut weights = Weights::new();
    for slot in slots_of(&mut run.model) {
        weights.insert(&slot.name, &slot.shape, slot.data.clone());
    }
    Ok((mcfg, weights))
}

/// `numpy.percentile(values, q)` with linear interpolation, of sorted values.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q / 100.0 * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// `evaluate`: error per point in frame pixels over `test`, decoded as the apps decode.
fn evaluate(
    net: &ArenaModel,
    samples: &[Sample],
    images: &[Image],
    test: &[usize],
) -> Result<Value> {
    let mut errs = Vec::new();
    let mut per_frame: Vec<(f64, Value)> = Vec::new();
    for &i in test {
        let (pts, conf) = net.locate(&images[i])?;
        let e: Vec<f64> = pts
            .iter()
            .zip(&samples[i].pts)
            .map(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]))
            .collect();
        let worst = e.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_conf = conf.iter().copied().fold(f64::INFINITY, f64::min);
        per_frame.push((
            worst,
            json!({"video": samples[i].video, "frame": samples[i].frame, "max_px": worst, "min_conf": min_conf}),
        ));
        errs.extend(e);
    }
    errs.sort_by(f64::total_cmp);
    per_frame.sort_by(|a, b| b.0.total_cmp(&a.0));
    let within = errs.iter().filter(|e| **e <= 5.0).count() as f64 / errs.len().max(1) as f64;
    Ok(json!({
        "frames": test.len(),
        "median_px": percentile(&errs, 50.0),
        "p90_px": percentile(&errs, 90.0),
        "max_px": errs.last().copied().unwrap_or(f64::NAN),
        "within_5px": within,
        "worst": per_frame.into_iter().take(5).map(|(_, v)| v).collect::<Vec<_>>(),
    }))
}

/// `report.txt`'s table.
pub fn report_table(rows: &[(String, String, Value)]) -> String {
    let mut lines = vec![format!(
        "{:<14} {:<26} {:>6} {:>7} {:>6} {:>6} {:>6}",
        "type", "test", "frames", "median", "90%", "max", "<=5px"
    )];
    for (name, run, st) in rows {
        let f = |k: &str| st.get(k).and_then(Value::as_f64).unwrap_or(f64::NAN);
        lines.push(format!(
            "{name:<14} {run:<26} {:>6} {:>6.1}  {:>5.1}  {:>5.1}  {:>5.0}%",
            st.get("frames").and_then(Value::as_u64).unwrap_or(0),
            f("median_px"),
            f("p90_px"),
            f("max_px"),
            100.0 * f("within_5px")
        ));
    }
    format!(
        "Arena detector (pose network), error per point in frame pixels\n{}\n",
        lines.join("\n")
    )
}

/// Every run of every type asked for; returns `(type, report)` pairs.
pub fn train_arenas(opts: &Options, log: &mut dyn FnMut(&str)) -> Result<Vec<(String, Value)>> {
    let [w, h] = opts.input_size;
    ensure!(
        w % 32 == 0 && h % 32 == 0 && w > 0 && h > 0,
        "--input-size {w} {h}: both must be positive multiples of 32"
    );
    let gpu = crate::tensor::set_gpu(opts.device != "cpu");
    log(&format!(
        "training on the CPU; evaluation on the {}",
        if gpu { "GPU" } else { "CPU" }
    ));
    if opts.backbone == "resnet18" && opts.pretrained && opts.init.is_none() {
        log(
            "note: no ImageNet weights in this port; resnet18 starts from its initialisation \
             (--init weights/pose_general.pt copies a trained backbone)",
        );
    }
    std::fs::create_dir_all(opts.out.join("runs"))
        .with_context(|| format!("cannot create {}", opts.out.join("runs").display()))?;
    let names = if opts.arena_type == "all" {
        arena_def::available(&opts.definitions)?
    } else {
        vec![opts.arena_type.clone()]
    };
    let mut rows: Vec<(String, String, Value)> = Vec::new();
    let mut reports = Vec::new();
    let mut run_no = 0u64;
    for name in names {
        if !opts.labels.join(format!("{name}.json")).exists() {
            log(&format!("{name}: no labels"));
            continue;
        }
        let def = Definition::load(&name, &opts.definitions)?;
        let samples = load_samples(
            &def,
            &opts.labels,
            &opts.out.join("frames").join(&name),
            opts.videos.as_deref(),
            log,
        )?;
        if samples.is_empty() {
            log(&format!("{name}: no labelled frame could be read"));
            continue;
        }
        let images: Vec<Image> = samples
            .iter()
            .map(|s| read_grey(&s.path))
            .collect::<Result<_>>()?;
        let mut exps: Vec<&str> = samples.iter().map(|s| s.exp.as_str()).collect();
        exps.sort_unstable();
        exps.dedup();
        let mut videos: Vec<&str> = samples.iter().map(|s| s.video.as_str()).collect();
        videos.sort_unstable();
        videos.dedup();
        log(&format!(
            "== {name}: {} frames, {} videos, experiments [{}]",
            samples.len(),
            videos.len(),
            exps.iter()
                .map(|e| format!("'{e}'"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        let mut runs = serde_json::Map::new();
        for (run, train, test) in splits(&samples, &opts.runs) {
            log(&format!(
                "  -- {run}: train {} frames, test {}",
                train.len(),
                test.len()
            ));
            if train.is_empty() {
                log("     nothing to train on");
                continue;
            }
            run_no += 1;
            let (mcfg, mut weights) =
                train_run(&def, &samples, &images, &train, opts, run_no, log)?;
            if test.is_empty() {
                let path = opts
                    .out
                    .join("runs")
                    .join(format!("arena_{name}.safetensors"));
                weights.set_metadata(
                    "extra",
                    json!({"trained_on_frames": samples.len()}).to_string(),
                );
                crate::models::save(&path, ModelKind::Arena, &mcfg, &mut weights)
                    .with_context(|| format!("cannot write {}", path.display()))?;
                log(&format!("     saved {}", path.display()));
            } else {
                let net = ArenaModel::from_parts(&mcfg, &weights, &format!("the {run} network"))?;
                let stats = evaluate(&net, &samples, &images, &test)?;
                let f = |k: &str| stats.get(k).and_then(Value::as_f64).unwrap_or(f64::NAN);
                log(&format!(
                    "     {run}: median {:.1} px, 90% {:.1} px, max {:.1} px, {:.0}% within 5 px",
                    f("median_px"),
                    f("p90_px"),
                    f("max_px"),
                    100.0 * f("within_5px")
                ));
                rows.push((name.clone(), run.clone(), stats.clone()));
                runs.insert(run, stats);
            }
        }
        let report =
            json!({"type": name, "points": def.points, "frames": samples.len(), "runs": runs});
        let path = opts.out.join(format!("report_{name}.json"));
        std::fs::write(&path, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("cannot write {}", path.display()))?;
        reports.push((name, report));
    }
    let text = report_table(&rows);
    std::fs::write(opts.out.join("report.txt"), &text)
        .with_context(|| format!("cannot write {}", opts.out.join("report.txt").display()))?;
    log(&text);
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 160;
    const H: u32 = 120;

    /// A bright quadrilateral floor on a dark frame.
    fn render(corners: &[P]) -> Image {
        let mut img = Image::filled(W, H, 25);
        for y in 0..H {
            for x in 0..W {
                let p = [f64::from(x), f64::from(y)];
                let inside = (0..4).all(|i| {
                    let (a, b) = (corners[i], corners[(i + 1) % 4]);
                    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0.0
                });
                if inside {
                    img.set_pixel(x, y, 200);
                }
            }
        }
        img
    }

    fn corners(rng: &mut Rng) -> Vec<P> {
        [[40.0, 25.0], [120.0, 28.0], [124.0, 95.0], [36.0, 92.0]]
            .iter()
            .map(|p| [p[0] + rng.uniform(-6.0, 6.0), p[1] + rng.uniform(-6.0, 6.0)])
            .collect()
    }

    /// Definitions, labels (clicked in a shuffled order) and the frame cache of a tiny arena in two
    /// experiments; returns the folder.
    fn synthetic(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "animalpose-train-arena-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("defs")).unwrap();
        std::fs::create_dir_all(root.join("labels")).unwrap();
        let cache = root.join("out/frames/box");
        std::fs::create_dir_all(&cache).unwrap();
        std::fs::write(
            root.join("defs/box.yaml"),
            "name: box\nexperiment: open_field\norder: box\npoints: [corner 1, corner 2, corner 3, corner 4]\n\
             floor: [1, 2, 3, 4]\nzones:\n  - {name: centre, kind: center, polygon: [\"1-3 x 2-4\", 2, 3]}\n",
        )
        .unwrap();
        let mut rng = Rng::new(7);
        let mut videos = serde_json::Map::new();
        for (exp, stems) in [("expA", vec!["v1", "v2", "v3"]), ("expB", vec!["w1", "w2"])] {
            for stem in stems {
                let pts = corners(&mut rng);
                let img = render(&pts);
                let clicked: Vec<P> = [2, 0, 3, 1].iter().map(|&i| pts[i]).collect();
                let mut frames = serde_json::Map::new();
                for f in ["0", "2", "4"] {
                    write_grey(&cache.join(cache_name(exp, stem, f)), &img).unwrap();
                    frames.insert(f.into(), json!(clicked));
                }
                videos.insert(
                    format!("{exp}/{stem}"),
                    json!({"frames": frames, "size": [W, H]}),
                );
            }
        }
        std::fs::write(
            root.join("labels/box.json"),
            json!({"type": "box", "points": 4, "videos": videos}).to_string(),
        )
        .unwrap();
        root
    }

    #[test]
    fn train_arena_end_to_end() {
        let root = synthetic("e2e");
        let s = |p: PathBuf| p.to_string_lossy().into_owned();
        let args: Vec<String> = [
            "train",
            "arena",
            "--labels",
            &s(root.join("labels")),
            "--out",
            &s(root.join("out")),
            "--definitions",
            &s(root.join("defs")),
            "--type",
            "all",
            "--steps",
            "24",
            "--run",
            "all",
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--workers",
            "2",
            "--input-size",
            "64",
            "64",
            "--backbone",
            "tiny",
            "--log-every",
            "8",
        ]
        .iter()
        .map(|a| (*a).to_owned())
        .collect();
        crate::cli::run(&args).unwrap();

        let out = root.join("out");
        let report: Value =
            serde_json::from_str(&std::fs::read_to_string(out.join("report_box.json")).unwrap())
                .unwrap();
        assert_eq!(report["type"], "box");
        assert_eq!(report["frames"], 15);
        assert_eq!(
            report["points"],
            json!(["corner 1", "corner 2", "corner 3", "corner 4"])
        );
        let runs = report["runs"].as_object().unwrap();
        assert_eq!(
            runs.keys().collect::<Vec<_>>(),
            ["heldout", "loeo:expA", "loeo:expB"]
        );
        for stats in runs.values() {
            let keys: Vec<&String> = stats.as_object().unwrap().keys().collect();
            assert_eq!(
                keys,
                [
                    "frames",
                    "max_px",
                    "median_px",
                    "p90_px",
                    "within_5px",
                    "worst"
                ]
            );
            assert!(stats["median_px"].as_f64().unwrap().is_finite());
            let worst: Vec<&String> = stats["worst"][0].as_object().unwrap().keys().collect();
            assert_eq!(worst, ["frame", "max_px", "min_conf", "video"]);
        }
        assert!(std::fs::read_to_string(out.join("report.txt"))
            .unwrap()
            .contains("loeo:expB"));

        let path = out.join("runs/arena_box.safetensors");
        let net = ArenaModel::load(&path).unwrap();
        let def = Definition::load("box", &root.join("defs")).unwrap();
        let expected: crate::assay::arena_model::ArenaDef =
            serde_json::from_value(def.model_cfg([64, 64])).unwrap();
        assert_eq!(net.def, expected);
        let (_, _, weights) = crate::models::load(&path).unwrap();
        let extra: Value = serde_json::from_str(weights.metadata_value("extra").unwrap()).unwrap();
        assert_eq!(extra["trained_on_frames"], 15);

        let frame = read_grey(&out.join("frames/box").join(cache_name("expA", "v1", "0"))).unwrap();
        let (pts, conf) = net.locate(&frame).unwrap();
        assert_eq!(pts.len(), 4);
        assert!(pts.iter().all(|p| p[0].is_finite() && p[1].is_finite()));
        assert!(conf.iter().all(|c| (0.0..=1.0).contains(c)));
        let det = net.detect(&[frame.clone(), frame]).unwrap();
        assert_eq!(det.points.len(), 4);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn runs_and_splits_follow_python() {
        assert_eq!(parse_runs("all").unwrap(), ["heldout", "loeo", "final"]);
        assert_eq!(parse_runs("final,loeo:x").unwrap(), ["final", "loeo:x"]);
        assert!(parse_runs("nope").is_err());
        let samples: Vec<Sample> = ["a", "b"]
            .iter()
            .flat_map(|e| {
                (0..6).map(move |v| Sample {
                    exp: (*e).into(),
                    video: format!("{e}/{v}"),
                    frame: "0".into(),
                    path: PathBuf::new(),
                    pts: Vec::new(),
                })
            })
            .collect();
        let wanted: Vec<String> = ["heldout", "loeo:b", "final"]
            .iter()
            .map(|s| (*s).into())
            .collect();
        let runs = splits(&samples, &wanted);
        let names: Vec<&str> = runs.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(names, ["heldout", "loeo:b", "final"]);
        let held: Vec<&str> = runs[0]
            .2
            .iter()
            .map(|&i| samples[i].video.as_str())
            .collect();
        assert_eq!(held, ["a/2", "b/2"]);
        assert!(runs[1].2.iter().all(|&i| samples[i].exp == "b"));
        assert!(splits(&samples[..6], &["loeo".into()]).is_empty());
    }

    #[test]
    fn one_cycle_matches_torch() {
        // torch.optim.lr_scheduler.OneCycleLR(AdamW(lr=5e-4), max_lr=5e-4, total_steps=100,
        // pct_start=0.1): lr / max_lr and beta1 at steps 0, 9 and 99.
        let (s, b) = one_cycle(0, 100, 0.1);
        assert!((s - 0.04).abs() < 1e-9 && (b - 0.95).abs() < 1e-9);
        let (s, b) = one_cycle(9, 100, 0.1);
        assert!((s - 1.0).abs() < 1e-9 && (b - 0.85).abs() < 1e-9);
        let (s, b) = one_cycle(99, 100, 0.1);
        assert!((s - 4e-6).abs() < 1e-12 && (b - 0.95).abs() < 1e-9);
    }

    #[test]
    fn augmentation_keeps_points_inside_and_in_order() {
        let root = synthetic("aug");
        let def = Definition::load("box", &root.join("defs")).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let pts = vec![[40.0, 25.0], [120.0, 28.0], [124.0, 95.0], [36.0, 92.0]];
        let img = render(&pts);
        let samples = vec![Sample {
            exp: "e".into(),
            video: "e/v".into(),
            frame: "0".into(),
            path: PathBuf::new(),
            pts: pts.clone(),
        }];
        let images = vec![img];
        let frames = Frames::new(&def, &samples, &images, &[0], [128, 96]);
        for seed in 0..20 {
            let it = frames.item(&mut Rng::new(seed)).unwrap();
            assert_eq!(it.input.len(), 3 * 128 * 96);
            assert!(it.input.iter().all(|v| (0.0..=1.0).contains(v)));
            assert!(it
                .pts
                .iter()
                .all(|p| p[0] >= 2.0 && p[1] >= 2.0 && p[0] < 126.0 && p[1] < 94.0));
            assert_eq!(
                arena_def::order_polygon(&it.pts),
                it.pts,
                "saved order after flips"
            );
        }
        // Without augmentation the warp is the plain resize the apps use.
        let m = base(&images[0], [128, 96]);
        let plane = warp(&images[0], &m, [128, 96]);
        let c = apply(&m, [80.0, 60.0]);
        assert!(plane[c[1] as usize * 128 + c[0] as usize] > 150.0);
        assert!(plane[0] < 50.0);
    }

    #[test]
    fn frames_are_read_from_the_videos_once() {
        if !crate::data::video::ffmpeg_available() {
            eprintln!("skipped: no ffmpeg");
            return;
        }
        let root = synthetic("video");
        let cache = root.join("out/frames/box");
        std::fs::remove_dir_all(&cache).unwrap();
        let pts = vec![[40.0, 25.0], [120.0, 28.0], [124.0, 95.0], [36.0, 92.0]];
        let grey = render(&pts);
        let bgr = crate::algos::image::Bgr {
            width: W,
            height: H,
            pixels: grey.pixels.iter().flat_map(|v| [*v, *v, *v]).collect(),
        };
        for (exp, stem) in [
            ("expA", "v1"),
            ("expA", "v2"),
            ("expA", "v3"),
            ("expB", "w1"),
            ("expB", "w2"),
        ] {
            std::fs::create_dir_all(root.join("videos").join(exp)).unwrap();
            let mut writer = crate::data::video::VideoWriter::new(
                root.join("videos").join(exp).join(format!("{stem}.mp4")),
                10.0,
            );
            for _ in 0..6 {
                writer.write(&bgr).unwrap();
            }
            writer.finish().unwrap();
        }
        let def = Definition::load("box", &root.join("defs")).unwrap();
        let samples = load_samples(
            &def,
            &root.join("labels"),
            &cache,
            Some(&root.join("videos")),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(samples.len(), 15);
        let img = read_grey(&samples[0].path).unwrap();
        assert_eq!((img.width, img.height), (W, H));
        assert!(img.pixel(80, 60) > 150 && img.pixel(5, 5) < 60);
        let _ = std::fs::remove_dir_all(&root);
    }
}
