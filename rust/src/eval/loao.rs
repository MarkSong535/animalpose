//! `animalpose eval behavior-loao`: leave-one-animal-out behavior evaluation — the port of
//! `src/animalpose/cli/evaluate/behavior_loao.py`.
//!
//! For every animal, the behavior TCN is trained on all the other animals with `--config` (through
//! [`crate::cli::train::run`]) and scored on the held-out one: frame-wise macro-F1 on the
//! [`protocols`] per camera view, for a grid of post-processing variants (moving-median windows,
//! with and without the class prior re-estimated on the held-out animal). Summaries are given per
//! data source.
//!
//! | Python | Rust |
//! | --- | --- |
//! | `data/tracks.py:smooth_sessions` | [`smooth_sessions`] |
//! | the per-fold line and the summary of `run` | [`fold_line`] / [`summarize`] |
//! | `run` | [`run`] |
//!
//! `// differs from Python:`
//! * Only session directories (`--session-dirs`, made by `animalpose behavior sessions`) are read:
//!   `--root` names a home-cage DeepLabCut tree that `data/tracks.py:load_sessions` reads with
//!   `pandas.read_hdf` (PyTables HDF5: chunked, compound-typed tables whose column index is a
//!   pickled attribute), which has no reader here; any `--root` other than `none` is refused.
//! * Each fold's network is written to a temporary checkpoint and read back (Python keeps it in
//!   memory with `output=null`), and smoothed tracks are stored as `float32` like every session.

use crate::cli::eval_cmd::{
    bool_pair, flag_value, load_model, opt_f64, read_results, s, strings, write_results,
};
use crate::data::dlc::repr_str_list;
use crate::data::pyjson::{py_round, PyVal};
use crate::data::sessions::{load_session_dir, Session};
use crate::eval::behavior::{behavior_report, protocols, Report, BEHAVIORS_EXT};
use crate::models::Model;
use anyhow::{bail, Context, Result};
use clap::{Arg, ArgMatches, Command};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The `behavior-loao` arguments.
pub fn command() -> Command {
    let [prior, no_prior] = bool_pair("prior", "prior", "no-prior", true);
    Command::new("behavior-loao")
        .about("Leave-one-animal-out behavior evaluation (cli/evaluate/behavior_loao.py).")
        .arg(
            Arg::new("config")
                .long("config")
                .default_value("configs/behavior_real.yaml"),
        )
        .arg(
            Arg::new("root")
                .long("root")
                .default_value("data/raw/home_cage")
                .help("DLC home-cage tree (HDF5, not readable here: pass `none`)"),
        )
        .arg(Arg::new("session_dirs").long("session-dirs").num_args(0..))
        .arg(
            Arg::new("smooth")
                .long("smooth")
                .help("temporal checkpoint applied to the held-out tracks too"),
        )
        .arg(
            Arg::new("prob_smooth")
                .long("prob-smooth")
                .default_value("1,3,5,9,15")
                .help("moving-median windows (frames) to score"),
        )
        .arg(prior.help(
            "also score probabilities whose class prior is re-estimated on the held-out animal",
        ))
        .arg(no_prior)
        .arg(
            opt_f64("behavior_conf", "0.6").help("keypoint confidence above which a point is used"),
        )
        .arg(Arg::new("tag").long("tag").required(true))
        .arg(
            Arg::new("out")
                .long("out")
                .default_value("results/behavior_loao.json"),
        )
        .arg(Arg::new("overrides").num_args(0..))
}

/// `data/tracks.py:smooth_sessions(sessions, temporal, conf_thresh, window)`: tracks cleaned by a
/// temporal model; keypoints the source never tracks stay NaN with confidence 0.
pub fn smooth_sessions(
    sessions: &[Session],
    temporal: &Model,
    conf_thresh: f64,
    window: usize,
) -> Result<Vec<Session>> {
    let mut out = Vec::with_capacity(sessions.len());
    for s in sessions {
        let (t, k) = (s.frames, s.keypoints);
        let finite = |i: usize| s.coords[i * 2].is_finite() && s.coords[i * 2 + 1].is_finite();
        let tracked: Vec<bool> = (0..k).map(|j| (0..t).any(|f| finite(f * k + j))).collect();
        let observed: Vec<f64> = (0..t * k)
            .map(|i| f64::from(u8::from(f64::from(s.conf[i]) >= conf_thresh && finite(i))))
            .collect();
        let coords: Vec<f64> = s.coords.iter().map(|v| f64::from(*v)).collect();
        let conf: Vec<f64> = s.conf.iter().map(|v| f64::from(*v)).collect();
        let sm = crate::cli::smooth::smooth_sequence(
            temporal, &coords, &conf, &observed, t, window, 32,
        )?;
        let mut n = s.clone();
        for i in 0..t * k {
            let keep = tracked[i % k];
            n.coords[i * 2] = if keep {
                sm.coords[i * 2] as f32
            } else {
                f32::NAN
            };
            n.coords[i * 2 + 1] = if keep {
                sm.coords[i * 2 + 1] as f32
            } else {
                f32::NAN
            };
            n.conf[i] = if keep { sm.confidence[i] as f32 } else { 0.0 };
        }
        out.push(n);
    }
    Ok(out)
}

/// A [`Report`] as Python's `{variant: {protocol: metrics}}`.
pub fn report_to_py(r: &Report) -> PyVal {
    PyVal::Dict(
        r.iter()
            .map(|(var, per)| {
                (
                    var.clone(),
                    PyVal::Dict(
                        per.iter()
                            .map(|(p, m)| (p.clone(), m.to_py(true)))
                            .collect(),
                    ),
                )
            })
            .collect(),
    )
}

/// The line printed after each fold: per view and protocol, the raw macro-F1 and the best variant
/// (`max` of `(macro_f1, variant)` over the variants that scored frames).
pub fn fold_line(fold: &[(String, Report)], protos: &[(String, Vec<String>)]) -> PyVal {
    let mut shown = PyVal::dict();
    for (v, res) in fold {
        let mut per = PyVal::dict();
        for (pi, (proto, _)) in protos.iter().enumerate() {
            let mut best: Option<(f64, &str)> = None;
            for (var, r) in res {
                let m = &r[pi].1;
                if m.n_frames == 0 {
                    continue;
                }
                let cand = (m.macro_f1, var.as_str());
                if best.map_or(true, |b| {
                    cand.0.total_cmp(&b.0).then(cand.1.cmp(b.1)).is_gt()
                }) {
                    best = Some(cand);
                }
            }
            let (f, var) = best.unwrap_or((f64::NAN, "none"));
            let raw = res
                .iter()
                .find(|(n, _)| n == "raw")
                .map_or(f64::NAN, |(_, r)| r[pi].1.macro_f1);
            per.set(
                proto.clone(),
                PyVal::dict()
                    .with("raw", py_round(raw, 3))
                    .with("best", PyVal::List(vec![py_round(f, 3).into(), var.into()])),
            );
        }
        shown.set(v.clone(), per);
    }
    shown
}

/// The summary of `run`: for every source, protocol and variant, the mean, min and max macro-F1 over
/// the held-out (animal, view) pairs that scored frames. `folds` is `(animal, [(view, report)])`
/// in animal order, `source` maps each animal to its data source.
pub fn summarize(
    folds: &[(String, Vec<(String, Report)>)],
    source: &BTreeMap<String, String>,
    protos: &[(String, Vec<String>)],
) -> PyVal {
    let mut variants: Vec<String> = Vec::new();
    for (_, f) in folds {
        for (_, r) in f {
            for (v, _) in r {
                if !variants.contains(v) {
                    variants.push(v.clone());
                }
            }
        }
    }
    let mut sources: Vec<&String> = source.values().collect();
    sources.sort();
    sources.dedup();
    let mut summary = PyVal::dict();
    for src in sources {
        for (pi, (proto, _)) in protos.iter().enumerate() {
            for var in &variants {
                let vals: Vec<f64> = folds
                    .iter()
                    .filter(|(a, _)| source.get(a) == Some(src))
                    .flat_map(|(_, f)| f.iter())
                    .filter_map(|(_, r)| {
                        let m = &r.iter().find(|(v, _)| v == var)?.1[pi].1;
                        (m.n_frames > 0).then_some(m.macro_f1)
                    })
                    .collect();
                if !vals.is_empty() {
                    summary.set(
                        format!("{src}/{proto}/{var}"),
                        PyVal::dict()
                            .with("mean_macro_f1", crate::eval::metrics::mean(&vals))
                            .with("min", vals.iter().copied().fold(f64::INFINITY, f64::min))
                            .with(
                                "max",
                                vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                            )
                            .with("n_animal_views", vals.len()),
                    );
                }
            }
        }
    }
    summary
}

/// Trains the behavior TCN of `config` with `overrides` into a temporary checkpoint and reads it
/// back (`TRAINERS["behavior"](cfg)`).
fn train_fold(config: &str, overrides: &[String], held: &str) -> Result<(Model, Vec<String>)> {
    let safe: String = held
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let stem = std::env::temp_dir().join(format!("animalpose-loao-{}-{safe}", std::process::id()));
    let mut ov = overrides.to_vec();
    ov.push(format!("output={}", stem.display()));
    crate::cli::train::run("behavior", Path::new(config), &ov)?;
    let ckpt = stem.with_extension("safetensors");
    let loaded = load_model(&ckpt.to_string_lossy());
    let _ = std::fs::remove_file(&ckpt);
    let _ = std::fs::remove_file(stem.with_extension("history.json"));
    let (model, cfg, _) = loaded?;
    Ok((model, cfg.classes()))
}

/// `eval behavior-loao`: `cli/evaluate/behavior_loao.py:run`.
pub fn run(m: &ArgMatches) -> Result<()> {
    let root = s(m, "root").unwrap_or("data/raw/home_cage");
    if root != "none" {
        bail!(
            "unsupported: --root {root} names a home-cage DeepLabCut tree, which \
             src/animalpose/data/tracks.py:load_sessions reads with pandas.read_hdf (PyTables HDF5: \
             chunked compound tables with a pickled column index); no pure-Rust reader exists for \
             it. Pass --root none and write the recordings as session .npz directories \
             (animalpose behavior sessions) for --session-dirs, or run this check from the Python \
             package"
        );
    }
    let config = s(m, "config").unwrap_or("configs/behavior_real.yaml");
    let session_dirs = strings(m, "session_dirs");
    let user_overrides = strings(m, "overrides");
    let ext: Vec<&str> = BEHAVIORS_EXT.to_vec();
    let mut source: BTreeMap<String, String> = BTreeMap::new();
    let mut sessions: Vec<Session> = Vec::new();
    for d in &session_dirs {
        let extra = load_session_dir(d, 15.0, None, &ext)?;
        let name = Path::new(d)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        for s in &extra {
            source.insert(s.animal.clone(), name.clone());
        }
        sessions.extend(extra);
    }
    let animals: Vec<String> = source.keys().cloned().collect();
    if let Some(path) = s(m, "smooth") {
        let (model, _, _) = load_model(path)?;
        sessions = smooth_sessions(&sessions, &model, 0.6, 64)?;
    }
    let protos = protocols();
    let smoothing: Vec<usize> = s(m, "prob_smooth")
        .unwrap_or("1,3,5,9,15")
        .split(',')
        .filter(|w| !w.trim().is_empty())
        .map(|w| {
            w.trim()
                .parse::<usize>()
                .with_context(|| format!("bad window {w:?}"))
        })
        .collect::<Result<_>>()?;
    let prior = flag_value(m, "prior", true);
    let conf = m.get_one::<f64>("behavior_conf").copied().unwrap_or(0.6);
    let mut folds: Vec<(String, Vec<(String, Report)>)> = Vec::new();
    for held in &animals {
        let train: Vec<String> = animals.iter().filter(|a| *a != held).cloned().collect();
        let mut ov = user_overrides.clone();
        ov.extend([
            "data.real_root=null".to_string(),
            "data.real_animals=[]".to_string(),
            format!("data.session_dirs={}", repr_str_list(&session_dirs)),
            format!("data.session_groups={}", repr_str_list(&train)),
        ]);
        let (model, classes) = train_fold(config, &ov, held)?;
        let test: Vec<&Session> = sessions.iter().filter(|s| s.animal == *held).collect();
        let mut views: Vec<String> = test.iter().map(|s| s.view.clone()).collect();
        views.sort();
        views.dedup();
        let mut per_view = Vec::new();
        for v in views {
            let these: Vec<Session> = test
                .iter()
                .filter(|s| s.view == v)
                .map(|s| (*s).clone())
                .collect();
            let r = behavior_report(
                &model, &classes, &these, &protos, &smoothing, prior, 4.0, conf, None,
            )?;
            per_view.push((v, r));
        }
        println!("{held} {}", fold_line(&per_view, &protos).dumps());
        folds.push((held.clone(), per_view));
    }
    let summary = summarize(&folds, &source, &protos);
    let tag = s(m, "tag").context("--tag is required")?;
    println!("{tag} {}", summary.dumps());
    let out = PathBuf::from(s(m, "out").unwrap_or("results/behavior_loao.json"));
    let mut all = read_results(&out)?;
    let folds_py = PyVal::Dict(
        folds
            .iter()
            .map(|(a, f)| {
                (
                    a.clone(),
                    PyVal::Dict(
                        f.iter()
                            .map(|(v, r)| (v.clone(), report_to_py(r)))
                            .collect(),
                    ),
                )
            })
            .collect(),
    );
    let protos_py = PyVal::Dict(
        protos
            .iter()
            .map(|(n, c)| (n.clone(), PyVal::from(c.clone())))
            .collect(),
    );
    all.set(
        tag,
        PyVal::dict()
            .with("summary", summary)
            .with("folds", folds_py)
            .with("config", config)
            .with("overrides", user_overrides)
            .with("smooth", s(m, "smooth").map(str::to_string))
            .with("protocols", protos_py),
    );
    write_results(&out, &all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::behavior::ProtocolMetrics;

    fn metrics(f1: f64, n: usize) -> ProtocolMetrics {
        ProtocolMetrics {
            macro_f1: f1,
            accuracy: f1,
            per_class_f1: vec![],
            confusion: None,
            n_frames: n,
        }
    }

    fn report(raw: [f64; 2], smooth: [f64; 2], n: usize) -> Report {
        vec![
            (
                "raw".into(),
                vec![
                    ("shared4".into(), metrics(raw[0], n)),
                    ("labelled5".into(), metrics(raw[1], n)),
                ],
            ),
            (
                "smooth5".into(),
                vec![
                    ("shared4".into(), metrics(smooth[0], n)),
                    ("labelled5".into(), metrics(smooth[1], n)),
                ],
            ),
        ]
    }

    /// The per-fold line and the per-source summary against values worked out by hand.
    #[test]
    fn folds_and_summary_follow_the_python_expressions() {
        let protos = protocols();
        let folds = vec![
            (
                "A".to_string(),
                vec![("top".to_string(), report([0.5, 0.4], [0.6, 0.4], 10))],
            ),
            (
                "B".to_string(),
                vec![
                    ("side".to_string(), report([0.3, 0.2], [0.1, 0.25], 10)),
                    ("top".to_string(), report([0.9, 0.9], [0.9, 0.9], 0)),
                ],
            ),
            (
                "C".to_string(),
                vec![("top".to_string(), report([0.7, 0.7], [0.8, 0.8], 5))],
            ),
        ];
        let line = fold_line(&folds[0].1, &protos);
        assert_eq!(
            line.dumps(),
            r#"{"top": {"shared4": {"raw": 0.5, "best": [0.6, "smooth5"]}, "labelled5": {"raw": 0.4, "best": [0.4, "smooth5"]}}}"#
        );
        // A view that scored no frame has no best variant.
        let line = fold_line(&folds[1].1[1..], &protos);
        assert!(
            line.dumps().contains(r#""best": [NaN, "none"]"#),
            "{}",
            line.dumps()
        );

        let source: BTreeMap<String, String> = [("A", "mit"), ("B", "mit"), ("C", "abode")]
            .iter()
            .map(|(a, s)| (a.to_string(), s.to_string()))
            .collect();
        let sm = summarize(&folds, &source, &protos);
        let keys: Vec<String> = match &sm {
            PyVal::Dict(d) => d.iter().map(|(k, _)| k.clone()).collect(),
            _ => unreachable!(),
        };
        assert_eq!(keys[0], "abode/shared4/raw");
        assert_eq!(keys.len(), 8);
        let mit = sm.get("mit/shared4/raw").unwrap();
        // A top 0.5 and B side 0.3 (B top scored no frame).
        assert!((mit.get("mean_macro_f1").unwrap().as_f64().unwrap() - 0.4).abs() < 1e-12);
        assert_eq!(mit.get("min").unwrap().as_f64(), Some(0.3));
        assert_eq!(mit.get("max").unwrap().as_f64(), Some(0.5));
        assert_eq!(mit.get("n_animal_views").unwrap().as_f64(), Some(2.0));
    }

    #[test]
    fn a_dlc_root_is_refused_with_the_reason() {
        let m = command()
            .try_get_matches_from(["behavior-loao", "--tag", "x"])
            .unwrap();
        let err = run(&m).unwrap_err().to_string();
        assert!(
            err.starts_with("unsupported:") && err.contains("HDF5"),
            "{err}"
        );
    }
}
