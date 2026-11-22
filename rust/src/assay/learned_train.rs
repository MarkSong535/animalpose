//! Training the learned classifier ([`super::learned`]) from labelled frames: histogram gradient
//! boosting with a softmax over the classes, the same model family and settings as
//! `assay/train_learned.py` (scikit-learn's `HistGradientBoostingClassifier`).
//!
//! The features are the window features the assay exports (`assay.learned.export: true` writes
//! `assay/learned_features.csv`), so a model trained here reads exactly what the assay computes.
//! Each label names an analysis folder (or a features file), a frame and a class; frames a few
//! steps either side of it are added with the same label (`offsets`).
//!
//! The trees: each feature's values are cut into at most 255 bins at quantiles of the training
//! data, with missing values (NaN) in a bin of their own; a node splits on the bin edge with the
//! best gain `G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)` (gradients and hessians of the softmax
//! loss), sending the missing values to whichever side gains more (or, with none in training, to
//! the larger side). Leaves hold `−G/(H+λ)` times the learning rate.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

use super::learned::{Model, Node, Tree};

/// The boosting settings (`HistGradientBoostingClassifier` names in brackets).
#[derive(Clone, Debug)]
pub struct Params {
    /// Boosting rounds (`max_iter`).
    pub iters: usize,
    /// Shrinkage (`learning_rate`).
    pub lr: f64,
    /// Tree depth (`max_depth`).
    pub depth: usize,
    /// Smallest leaf (`min_samples_leaf`).
    pub min_leaf: usize,
    /// L2 penalty on leaf values (`l2_regularization`).
    pub l2: f64,
    /// Bins per feature, at most 255 (`max_bins`).
    pub max_bins: usize,
    /// Weight each class by `n / (classes × n_class)` (`class_weight="balanced"`).
    pub balanced: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            iters: 300,
            lr: 0.03,
            depth: 4,
            min_leaf: 15,
            l2: 2.0,
            max_bins: 255,
            balanced: false,
        }
    }
}

/// One labelled frame, as listed in a labels file.
#[derive(Clone, Debug, Deserialize)]
pub struct Label {
    /// An analysis folder (its `assay/learned_features.csv` is read) …
    #[serde(default)]
    pub analysis: Option<PathBuf>,
    /// … or a features file directly.
    #[serde(default)]
    pub features: Option<PathBuf>,
    pub frame: usize,
    pub label: String,
    /// Kept together in cross-validation (an animal, say); the folder or file by default.
    #[serde(default)]
    pub group: Option<String>,
}

impl Label {
    fn source(&self) -> Result<PathBuf> {
        match (&self.features, &self.analysis) {
            (Some(f), _) => Ok(f.clone()),
            (None, Some(a)) => Ok(a.join("assay").join("learned_features.csv")),
            (None, None) => bail!(
                "a label needs `analysis` or `features` (frame {})",
                self.frame
            ),
        }
    }

    fn group(&self) -> String {
        self.group.clone().unwrap_or_else(|| {
            self.source()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        })
    }
}

/// A features file: the column names and `[frame][column]`, NaN where empty.
fn read_features(path: &Path) -> Result<(Vec<String>, Vec<Vec<f64>>)> {
    let text = std::fs::read_to_string(path).with_context(|| {
        format!(
            "reading {} (run the assay with assay.learned.export: true)",
            path.display()
        )
    })?;
    let mut lines = text.lines();
    let header: Vec<String> = lines
        .next()
        .context("an empty features file")?
        .split(',')
        .map(str::to_owned)
        .collect();
    let rows = lines
        .map(|l| {
            l.split(',')
                .skip(1)
                .map(|v| v.trim().parse::<f64>().unwrap_or(f64::NAN))
                .collect()
        })
        .collect();
    Ok((header.into_iter().skip(1).collect(), rows))
}

/// The training table: one row per labelled frame (and its offsets).
pub struct Table {
    pub names: Vec<String>,
    pub x: Vec<Vec<f64>>,
    pub y: Vec<usize>,
    /// The label each row came from, for cross-validation by label.
    pub label: Vec<usize>,
    pub groups: Vec<String>,
}

/// Reads every label's features. The feature columns are the window features (`m_*`, `t_*`) of the
/// first file; `offsets` adds the frames that many steps away, with the same label.
pub fn table(labels: &[Label], classes: &[String], offsets: &[i64]) -> Result<Table> {
    ensure!(!labels.is_empty(), "no labels");
    let mut files: BTreeMap<PathBuf, (Vec<String>, Vec<Vec<f64>>)> = BTreeMap::new();
    for l in labels {
        let p = l.source()?;
        if let std::collections::btree_map::Entry::Vacant(e) = files.entry(p) {
            let f = read_features(e.key())?;
            e.insert(f);
        }
    }
    let first = files.get(&labels[0].source()?).expect("read above");
    let names: Vec<String> = first
        .0
        .iter()
        .filter(|n| n.starts_with("m_") || n.starts_with("t_"))
        .cloned()
        .collect();
    ensure!(
        !names.is_empty(),
        "no window features (m_*, t_*) in the features files"
    );
    let mut t = Table {
        names: names.clone(),
        x: Vec::new(),
        y: Vec::new(),
        label: Vec::new(),
        groups: Vec::new(),
    };
    for (li, l) in labels.iter().enumerate() {
        let Some(class) = classes.iter().position(|c| *c == l.label) else {
            continue;
        };
        let (header, rows) = &files[&l.source()?];
        let cols: Vec<usize> = names
            .iter()
            .map(|n| {
                header.iter().position(|h| h == n).with_context(|| {
                    format!(
                        "{} has no column {n}",
                        l.source().unwrap_or_default().display()
                    )
                })
            })
            .collect::<Result<_>>()?;
        ensure!(!rows.is_empty(), "{} has no frames", l.source()?.display());
        for d in offsets {
            let f = (l.frame as i64 + d).clamp(0, rows.len() as i64 - 1) as usize;
            t.x.push(cols.iter().map(|c| rows[f][*c]).collect());
            t.y.push(class);
            t.label.push(li);
            t.groups.push(l.group());
        }
    }
    ensure!(
        !t.y.is_empty(),
        "no label is one of the classes {classes:?}"
    );
    Ok(t)
}

/// Per feature, the bin edges: a value `v` falls in bin `edges.partition_point(|e| *e < v)`;
/// missing values in bin `edges.len() + 1`.
fn bin_edges(x: &[Vec<f64>], f: usize, max_bins: usize) -> Vec<f64> {
    let mut v: Vec<f64> = x.iter().map(|r| r[f]).filter(|v| v.is_finite()).collect();
    v.sort_by(f64::total_cmp);
    v.dedup();
    if v.len() <= 1 {
        return Vec::new();
    }
    if v.len() <= max_bins {
        return v.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    }
    let mut edges: Vec<f64> = (1..max_bins)
        .map(|i| {
            let pos = i as f64 / max_bins as f64 * (v.len() - 1) as f64;
            let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
            v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
        })
        .collect();
    edges.dedup();
    edges
}

struct Binned {
    /// `[row][feature]` bin, `u16::MAX` for missing.
    bins: Vec<Vec<u16>>,
    edges: Vec<Vec<f64>>,
}

const MISSING: u16 = u16::MAX;

fn bin(x: &[Vec<f64>], max_bins: usize) -> Binned {
    let d = x.first().map_or(0, Vec::len);
    let edges: Vec<Vec<f64>> = (0..d)
        .map(|f| bin_edges(x, f, max_bins.clamp(2, 255)))
        .collect();
    let bins = x
        .iter()
        .map(|r| {
            r.iter()
                .zip(&edges)
                .map(|(v, e)| {
                    if v.is_finite() {
                        e.partition_point(|b| *b < *v) as u16
                    } else {
                        MISSING
                    }
                })
                .collect()
        })
        .collect();
    Binned { bins, edges }
}

/// The best split of a node: feature, bin (left = bins ≤ it), where missing values go, gain.
struct Split {
    feature: usize,
    bin: usize,
    missing_left: bool,
    gain: f64,
}

fn score(g: f64, h: f64, l2: f64) -> f64 {
    g * g / (h + l2)
}

fn best_split(rows: &[usize], data: &Binned, g: &[f64], h: &[f64], p: &Params) -> Option<Split> {
    let (gt, ht): (f64, f64) = rows
        .iter()
        .fold((0.0, 0.0), |a, &i| (a.0 + g[i], a.1 + h[i]));
    let parent = score(gt, ht, p.l2);
    let mut best: Option<Split> = None;
    for (f, edges) in data.edges.iter().enumerate() {
        let nb = edges.len() + 1;
        let mut hg = vec![0.0; nb];
        let mut hh = vec![0.0; nb];
        let mut hn = vec![0usize; nb];
        let (mut mg, mut mh, mut mn) = (0.0, 0.0, 0usize);
        for &i in rows {
            let b = data.bins[i][f];
            if b == MISSING {
                mg += g[i];
                mh += h[i];
                mn += 1;
            } else {
                hg[b as usize] += g[i];
                hh[b as usize] += h[i];
                hn[b as usize] += 1;
            }
        }
        let (mut lg, mut lh, mut ln) = (0.0, 0.0, 0usize);
        // Every bin edge, plus (with missing values) "all present values left, missing right".
        let last = if mn > 0 { nb } else { nb - 1 };
        for b in 0..last {
            if b < nb {
                lg += hg[b];
                lh += hh[b];
                ln += hn[b];
            }
            let sides: &[bool] = if mn > 0 && b < nb - 1 {
                &[true, false]
            } else {
                &[false]
            };
            for &missing_left in sides {
                let (gl, hl, nl) = if missing_left {
                    (lg + mg, lh + mh, ln + mn)
                } else {
                    (lg, lh, ln)
                };
                let nr = rows.len() - nl;
                if nl < p.min_leaf || nr < p.min_leaf || hl < 1e-3 || ht - hl < 1e-3 {
                    continue;
                }
                let gain = score(gl, hl, p.l2) + score(gt - gl, ht - hl, p.l2) - parent;
                if gain > 1e-12 && best.as_ref().map_or(true, |s| gain > s.gain) {
                    best = Some(Split {
                        feature: f,
                        bin: b,
                        missing_left,
                        gain,
                    });
                }
            }
        }
    }
    best
}

fn grow(
    rows: Vec<usize>,
    depth: usize,
    data: &Binned,
    g: &[f64],
    h: &[f64],
    p: &Params,
    nodes: &mut Vec<Node>,
) -> usize {
    let me = nodes.len();
    let (gt, ht): (f64, f64) = rows
        .iter()
        .fold((0.0, 0.0), |a, &i| (a.0 + g[i], a.1 + h[i]));
    let leaf = Node {
        feature: None,
        threshold: 0.0,
        left: 0,
        right: 0,
        missing_left: false,
        value: -gt / (ht + p.l2) * p.lr,
    };
    nodes.push(leaf);
    if depth >= p.depth || rows.len() < 2 * p.min_leaf {
        return me;
    }
    let Some(s) = best_split(&rows, data, g, h, p) else {
        return me;
    };
    let edges = &data.edges[s.feature];
    let (mut l, mut r) = (Vec::new(), Vec::new());
    for i in rows {
        let b = data.bins[i][s.feature];
        let left = if b == MISSING {
            s.missing_left
        } else {
            (b as usize) <= s.bin
        };
        if left {
            l.push(i);
        } else {
            r.push(i);
        }
    }
    // Present values left of an edge; the "missing only" split keeps every present value left.
    let threshold = edges.get(s.bin).copied().unwrap_or(1e300);
    // No missing value reached this node: send them to the larger side, as scikit-learn does.
    let had_missing = l
        .iter()
        .chain(&r)
        .any(|&i| data.bins[i][s.feature] == MISSING);
    let missing_left = if had_missing {
        s.missing_left
    } else {
        l.len() >= r.len()
    };
    let left = grow(l, depth + 1, data, g, h, p, nodes);
    let right = grow(r, depth + 1, data, g, h, p, nodes);
    nodes[me] = Node {
        feature: Some(s.feature),
        threshold,
        left,
        right,
        missing_left,
        value: 0.0,
    };
    me
}

/// Fits the boosted trees on `x` (rows of features) and `y` (class indices `0..classes`).
pub(crate) fn fit(
    x: &[Vec<f64>],
    y: &[usize],
    classes: usize,
    p: &Params,
) -> (Vec<f64>, Vec<Vec<Tree>>) {
    let n = y.len();
    let mut counts = vec![0usize; classes];
    for &c in y {
        counts[c] += 1;
    }
    let w: Vec<f64> = y
        .iter()
        .map(|&c| {
            if p.balanced {
                n as f64 / (classes as f64 * counts[c].max(1) as f64)
            } else {
                1.0
            }
        })
        .collect();
    let wsum: f64 = w.iter().sum();
    let baseline: Vec<f64> = (0..classes)
        .map(|k| {
            let share: f64 = y
                .iter()
                .zip(&w)
                .filter(|(c, _)| **c == k)
                .map(|(_, w)| w)
                .sum::<f64>()
                / wsum;
            share.max(1e-12).ln()
        })
        .collect();
    let data = bin(x, p.max_bins);
    let mut raw: Vec<Vec<f64>> = vec![baseline.clone(); n];
    let mut trees: Vec<Vec<Tree>> = vec![Vec::new(); classes];
    for _ in 0..p.iters {
        let probs: Vec<Vec<f64>> = raw
            .iter()
            .map(|r| {
                let top = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = r.iter().map(|v| (v - top).exp()).collect();
                let s: f64 = e.iter().sum();
                e.into_iter().map(|v| v / s).collect()
            })
            .collect();
        for k in 0..classes {
            let g: Vec<f64> = (0..n)
                .map(|i| w[i] * (probs[i][k] - f64::from(u8::from(y[i] == k))))
                .collect();
            let h: Vec<f64> = (0..n)
                .map(|i| w[i] * probs[i][k] * (1.0 - probs[i][k]))
                .collect();
            let mut nodes = Vec::new();
            grow((0..n).collect(), 0, &data, &g, &h, p, &mut nodes);
            let tree = Tree { nodes };
            for (i, row) in x.iter().enumerate() {
                raw[i][k] += tree.eval(row);
            }
            trees[k].push(tree);
        }
    }
    (baseline, trees)
}

/// A trained model, ready to save.
pub fn model(
    t: &Table,
    classes: &[String],
    p: &Params,
    window_s: f64,
    trained_on: String,
) -> Model {
    let (baseline, trees) = fit(&t.x, &t.y, classes.len(), p);
    Model {
        features: t.names.clone(),
        classes: classes.to_vec(),
        window_s,
        baseline,
        trees,
        trained_on,
    }
}

/// Leave-one-group-out: each group is scored by a model trained without it, on its labelled
/// frames (offset 0 only). Returns `(truth, predicted)` per label.
pub fn cross_validate(
    t: &Table,
    classes: &[String],
    p: &Params,
    centre: usize,
    offsets: usize,
) -> Vec<(usize, usize)> {
    let groups: BTreeSet<&String> = t.groups.iter().collect();
    let mut out = Vec::new();
    for g in groups {
        let train: Vec<usize> = (0..t.y.len()).filter(|i| &t.groups[*i] != g).collect();
        let test: Vec<usize> = (0..t.y.len())
            .filter(|i| &t.groups[*i] == g && i % offsets == centre)
            .collect();
        if train.is_empty() || test.is_empty() {
            continue;
        }
        let x: Vec<Vec<f64>> = train.iter().map(|i| t.x[*i].clone()).collect();
        let y: Vec<usize> = train.iter().map(|i| t.y[*i]).collect();
        let (baseline, trees) = fit(&x, &y, classes.len(), p);
        let m = Model {
            features: t.names.clone(),
            classes: classes.to_vec(),
            window_s: 3.0,
            baseline,
            trees,
            trained_on: String::new(),
        };
        for i in test {
            let pr = m.predict(&t.x[i]);
            let best = (0..pr.len())
                .max_by(|a, b| pr[*a].total_cmp(&pr[*b]))
                .unwrap_or(0);
            out.push((t.y[i], best));
        }
    }
    out
}

/// Accuracy and per-class precision/recall, as printed lines.
pub fn report(pairs: &[(usize, usize)], classes: &[String]) -> Vec<String> {
    let ok = pairs.iter().filter(|(a, b)| a == b).count();
    let mut lines = vec![format!(
        "held-out accuracy {:.1}% ({ok}/{})",
        100.0 * ok as f64 / pairs.len().max(1) as f64,
        pairs.len()
    )];
    for (k, c) in classes.iter().enumerate() {
        let tp = pairs.iter().filter(|(a, b)| *a == k && *b == k).count();
        let called = pairs.iter().filter(|(_, b)| *b == k).count();
        let truth = pairs.iter().filter(|(a, _)| *a == k).count();
        lines.push(format!(
            "  {c}: precision {tp}/{called}, recall {tp}/{truth}"
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two classes split by one feature (with missing values on one side) and a third set apart
    /// by another: the boosted trees learn both rules and the saved model reads back the same.
    #[test]
    fn boosting_learns_thresholds_and_missing_values_and_round_trips() {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..300 {
            let a = (i % 100) as f64 / 100.0;
            let b = ((i * 7) % 50) as f64;
            let (row, c) = match i % 3 {
                0 => (vec![a * 0.4, b], 0),
                1 => (
                    vec![if i % 6 == 1 { f64::NAN } else { 0.6 + a * 0.4 }, b],
                    1,
                ),
                _ => (vec![a, 100.0 + b], 2),
            };
            x.push(row);
            y.push(c);
        }
        let p = Params {
            iters: 60,
            lr: 0.2,
            min_leaf: 5,
            ..Params::default()
        };
        let classes: Vec<String> = ["a", "b", "c"].map(str::to_owned).to_vec();
        let t = Table {
            names: vec!["m_one".into(), "m_two".into()],
            x: x.clone(),
            y: y.clone(),
            label: (0..300).collect(),
            groups: vec!["g".into(); 300],
        };
        let m = model(&t, &classes, &p, 3.0, "test".into());
        let right = x
            .iter()
            .zip(&y)
            .filter(|(r, c)| {
                let pr = m.predict(r);
                (0..3).max_by(|a, b| pr[*a].total_cmp(&pr[*b])).unwrap() == **c
            })
            .count();
        assert!(right >= 295, "{right}/300");
        let back: Model = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!(back.predict(&[f64::NAN, 3.0]), m.predict(&[f64::NAN, 3.0]));
        assert!(
            back.predict(&[f64::NAN, 3.0])[1] > 0.5,
            "missing values go with class b"
        );
    }
}
