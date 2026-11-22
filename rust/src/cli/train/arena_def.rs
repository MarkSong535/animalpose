//! Arena definitions as the trainer reads them: `configs/arenas/<type>.yaml`, the port of
//! `src/animalpose/arena.py` (`load`, `check`, `ordered`, `as_model_cfg`).
//!
//! The apps only need what a trained model carries ([`crate::assay::arena_model::ArenaDef`]); the
//! trainer also needs the click order (`box`, `polygon`, `three_chamber`, `plus`) to put labelled
//! and augmented points back into the definition's saved order, and `sources.folder` to find the
//! videos.

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};

use crate::assay::arena_model::ArenaDef;

/// A point in frame pixels.
pub type P = [f64; 2];

/// One `configs/arenas/<type>.yaml`.
#[derive(Clone, Debug)]
pub struct Definition {
    pub name: String,
    pub experiment: String,
    pub points: Vec<String>,
    pub order: String,
    /// Point references, as written (numbers or `"a-b x c-d"`).
    pub floor: Vec<Value>,
    /// `{name, kind, polygon}` dicts, as written.
    pub zones: Vec<Value>,
    /// `sources.folder`, where `<stem>.mp4` lives.
    pub folder: Option<PathBuf>,
}

/// `arena.available`: the definition names under `root`, sorted.
pub fn available(root: &Path) -> Result<Vec<String>> {
    let mut names: Vec<String> = std::fs::read_dir(root)
        .with_context(|| format!("cannot list the arena definitions in {}", root.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "yaml"))
        .filter_map(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .collect();
    names.sort();
    Ok(names)
}

impl Definition {
    /// `arena.load(name, root)`: `<root>/<name>.yaml`, or `name` itself when it is a YAML path.
    pub fn load(name: &str, root: &Path) -> Result<Self> {
        let path = if name.ends_with(".yaml") || name.ends_with(".yml") {
            PathBuf::from(name)
        } else {
            root.join(format!("{name}.yaml"))
        };
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read the arena definition {}", path.display()))?;
        let raw: Value = serde_yaml::from_str(&text)
            .with_context(|| format!("{} is not YAML", path.display()))?;
        let name = raw
            .get("name")
            .and_then(Value::as_str)
            .with_context(|| format!("{}: no name", path.display()))?
            .to_owned();
        let points: Vec<String> = raw
            .get("points")
            .and_then(Value::as_array)
            .with_context(|| format!("{}: no points", path.display()))?
            .iter()
            .map(|v| match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .collect();
        let list = |key: &str| -> Vec<Value> {
            raw.get(key)
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
        };
        let def = Self {
            experiment: raw
                .get("experiment")
                .and_then(Value::as_str)
                .unwrap_or(&name)
                .to_owned(),
            order: raw
                .get("order")
                .and_then(Value::as_str)
                .unwrap_or("polygon")
                .to_owned(),
            floor: list("floor"),
            zones: list("zones"),
            folder: raw
                .pointer("/sources/folder")
                .and_then(Value::as_str)
                .map(PathBuf::from),
            name,
            points,
        };
        def.check().with_context(|| format!("{}", path.display()))?;
        Ok(def)
    }

    /// `arena.check`: the order known, the fixed point counts, every reference in range.
    fn check(&self) -> Result<()> {
        let n = self.points.len();
        let fixed = match self.order.as_str() {
            "box" => Some(4),
            "three_chamber" | "plus" => Some(8),
            "polygon" => None,
            other => bail!(
                "order {other:?} is not one of [\"box\", \"plus\", \"polygon\", \"three_chamber\"]"
            ),
        };
        if let Some(fixed) = fixed {
            ensure!(
                n == fixed,
                "order {:?} needs {fixed} points, the definition has {n}",
                self.order
            );
        }
        let def: ArenaDef = serde_json::from_value(self.model_cfg([32, 32]))
            .context("the floor or a zone is not valid")?;
        def.check()
    }

    /// `Arena.as_model_cfg(input_size)`: what the trained model carries as `model_cfg["arena"]`.
    pub fn model_cfg(&self, input_size: [usize; 2]) -> Value {
        json!({
            "name": self.name,
            "experiment": self.experiment,
            "points": self.points,
            "floor": self.floor,
            "zones": self.zones,
            "input_size": input_size,
        })
    }

    /// `Arena.ordered`: the points in saved order, whatever order they were clicked in.
    pub fn ordered(&self, pts: &[P]) -> Result<Vec<P>> {
        ensure!(
            pts.len() == self.points.len(),
            "{} points, {} needed",
            pts.len(),
            self.points.len()
        );
        match self.order.as_str() {
            "box" | "polygon" => Ok(order_polygon(pts)),
            "three_chamber" => order_three_chamber(pts),
            "plus" => order_plus(pts),
            other => bail!("unknown order {other:?}"),
        }
    }
}

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}

fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn norm(a: P) -> f64 {
    a[0].hypot(a[1])
}

fn mean(pts: &[P]) -> P {
    let n = pts.len().max(1) as f64;
    [
        pts.iter().map(|p| p[0]).sum::<f64>() / n,
        pts.iter().map(|p| p[1]).sum::<f64>() / n,
    ]
}

/// The first index of the smallest key (Python's `min(..., key=...)`).
fn argmin(keys: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::INFINITY);
    for (i, k) in keys.into_iter().enumerate() {
        if k < best.1 {
            best = (i, k);
        }
    }
    best.0
}

/// `np.argsort` of the angles around `c` (stable, so ties keep their input order).
fn by_angle(pts: &[P], c: P) -> Vec<usize> {
    let mut order: Vec<usize> = (0..pts.len()).collect();
    order.sort_by(|&a, &b| {
        let ta = (pts[a][1] - c[1]).atan2(pts[a][0] - c[0]);
        let tb = (pts[b][1] - c[1]).atan2(pts[b][0] - c[0]);
        ta.total_cmp(&tb)
    });
    order
}

/// `arena.clockwise`: indices clockwise on screen (y down) around the centre, from the point
/// nearest the image's top-left.
pub fn clockwise(pts: &[P]) -> Vec<usize> {
    let order = by_angle(pts, mean(pts));
    let start = argmin(order.iter().map(|&i| pts[i][0] + pts[i][1]));
    order[start..]
        .iter()
        .chain(&order[..start])
        .copied()
        .collect()
}

pub fn order_polygon(pts: &[P]) -> Vec<P> {
    clockwise(pts).into_iter().map(|i| pts[i]).collect()
}

fn shoelace(poly: &[P]) -> f64 {
    let n = poly.len();
    0.5 * (0..n)
        .map(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        .abs()
}

fn nearest_on_segment(q: P, a: P, b: P) -> P {
    let d = sub(b, a);
    let t = if d == [0.0, 0.0] {
        0.0
    } else {
        (dot(sub(q, a), d) / dot(d, d)).clamp(0.0, 1.0)
    };
    [a[0] + t * d[0], a[1] + t * d[1]]
}

fn segment_distance(q: P, a: P, b: P) -> f64 {
    norm(sub(q, nearest_on_segment(q, a, b)))
}

/// `arena.order_three_chamber`: outer corners (the 4 points spanning the largest area), then the
/// two walls, each from its end on edge 1-2.
pub fn order_three_chamber(pts: &[P]) -> Result<Vec<P>> {
    ensure!(pts.len() == 8, "a three-chamber arena has 8 points");
    let mut corners = [0usize; 4];
    let mut best = f64::NEG_INFINITY;
    for a in 0..8 {
        for b in a + 1..8 {
            for c in b + 1..8 {
                for d in c + 1..8 {
                    let area = shoelace(&order_polygon(&[pts[a], pts[b], pts[c], pts[d]]));
                    if area > best {
                        best = area;
                        corners = [a, b, c, d];
                    }
                }
            }
        }
    }
    let mut ring = order_polygon(&corners.map(|i| pts[i]));
    let ends: Vec<P> = (0..8)
        .filter(|i| !corners.contains(i))
        .map(|i| pts[i])
        .collect();
    let edges = |ring: &[P], k: usize| (ring[k], ring[(k + 1) % 4]);
    let side: Vec<usize> = ends
        .iter()
        .map(|&q| {
            argmin((0..4).map(|e| {
                let (a, b) = edges(&ring, e);
                segment_distance(q, a, b)
            }))
        })
        .collect();
    let mut used = side.clone();
    used.sort_unstable();
    used.dedup();
    let count = side.iter().filter(|s| Some(*s) == used.first()).count();
    if !(used == [0, 2] || used == [1, 3]) || count != 2 {
        bail!("the wall ends must sit two on one outer edge and two on the opposite edge");
    }
    // Corner 1 starts an edge holding wall ends; take the candidate nearer the image's top-left.
    let sum = |p: P| p[0] + p[1];
    let start = if sum(ring[used[1]]) < sum(ring[used[0]]) {
        used[1]
    } else {
        used[0]
    };
    ring.rotate_left(start);
    let mut a = Vec::new();
    let mut b = Vec::new();
    let along = sub(ring[1], ring[0]);
    for &q in &ends {
        let (d0, d2) = (
            segment_distance(q, ring[0], ring[1]),
            segment_distance(q, ring[2], ring[3]),
        );
        if d2 < d0 {
            b.push(nearest_on_segment(q, ring[2], ring[3]));
        } else {
            a.push(nearest_on_segment(q, ring[0], ring[1]));
        }
    }
    ensure!(
        a.len() == 2 && b.len() == 2,
        "the wall ends must sit two on one outer edge and two on the opposite edge"
    );
    let pos = |q: &P| dot(sub(*q, ring[0]), along);
    a.sort_by(|x, y| pos(x).total_cmp(&pos(y)));
    b.sort_by(|x, y| pos(x).total_cmp(&pos(y)));
    Ok(ring.into_iter().chain([a[0], b[0], a[1], b[1]]).collect())
}

/// `arena.order_plus`: the 8 outer corners clockwise from the arm nearest the top.
pub fn order_plus(pts: &[P]) -> Result<Vec<P>> {
    ensure!(pts.len() == 8, "a plus maze has 8 points");
    let c = mean(pts);
    let mut order = by_angle(pts, c);
    let width = |o: &[usize]| -> f64 {
        (0..4)
            .map(|k| norm(sub(pts[o[2 * k]], pts[o[2 * k + 1]])))
            .sum()
    };
    let mut turned = order.clone();
    turned.rotate_left(1);
    if width(&turned) < width(&order) {
        order = turned;
    }
    let mut pairs: Vec<(usize, usize)> = (0..4).map(|k| (order[2 * k], order[2 * k + 1])).collect();
    let widths: Vec<f64> = pairs
        .iter()
        .map(|&(a, b)| norm(sub(pts[a], pts[b])))
        .collect();
    let gaps: Vec<f64> = (0..4)
        .map(|k| norm(sub(pts[pairs[k].1], pts[pairs[(k + 1) % 4].0])))
        .collect();
    if widths.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        >= gaps.iter().copied().fold(f64::INFINITY, f64::min)
    {
        bail!("the corners do not pair up into 4 arm ends");
    }
    let north = argmin(pairs.iter().map(|&(a, b)| {
        let m = sub(mean(&[pts[a], pts[b]]), c);
        m[1] / (norm(m) + 1e-9) // argmax of -y/|m|
    }));
    pairs.rotate_left(north);
    Ok(pairs
        .into_iter()
        .flat_map(|(a, b)| [pts[a], pts[b]])
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defs() -> PathBuf {
        crate::data::repo_root()
            .expect("the repository root")
            .join("configs/arenas")
    }

    #[test]
    fn the_shipped_definitions_load() {
        let names = available(&defs()).unwrap();
        assert!(names.contains(&"open_field".to_string()));
        for name in names {
            let def = Definition::load(&name, &defs()).unwrap();
            let cfg: ArenaDef = serde_json::from_value(def.model_cfg([384, 288])).unwrap();
            cfg.check().unwrap();
        }
    }

    #[test]
    fn a_box_is_ordered_clockwise_from_the_top_left() {
        let pts = [[100.0, 90.0], [10.0, 12.0], [12.0, 95.0], [98.0, 8.0]];
        assert_eq!(
            order_polygon(&pts),
            vec![[10.0, 12.0], [98.0, 8.0], [100.0, 90.0], [12.0, 95.0]]
        );
    }

    #[test]
    fn three_chamber_and_plus_orders_match_python() {
        // The same clicks through `animalpose.arena.order_three_chamber` / `order_plus`.
        let chamber = [
            [300.0, 20.0],
            [10.0, 10.0],
            [205.0, 200.0],
            [310.0, 210.0],
            [100.0, 12.0],
            [200.0, 15.0],
            [0.0, 200.0],
            [105.0, 205.0],
        ];
        let got = order_three_chamber(&chamber).unwrap();
        assert_eq!(
            &got[..4],
            &[[10.0, 10.0], [300.0, 20.0], [310.0, 210.0], [0.0, 200.0]]
        );
        // Wall ends are moved onto their edges: a then b, ordered along edge 1-2.
        let walls = [
            [99.961_995_249_406_19, 13.102_137_767_220_903],
            [105.051_975_051_975_03, 203.388_773_388_773_4],
            [199.946_555_819_477_45, 16.549_881_235_154_395],
            [204.786_902_286_902_3, 206.606_029_106_029_1],
        ];
        for (g, w) in got[4..].iter().zip(&walls) {
            assert!(
                (g[0] - w[0]).abs() < 1e-9 && (g[1] - w[1]).abs() < 1e-9,
                "{g:?} vs {w:?}"
            );
        }
        let plus = [
            [250.0, 70.0],
            [112.0, 235.0],
            [275.0, 420.0],
            [420.0, 262.0],
            [275.0, 70.0],
            [250.0, 420.0],
            [420.0, 235.0],
            [112.0, 262.0],
        ];
        assert_eq!(
            order_plus(&plus).unwrap(),
            vec![
                [250.0, 70.0],
                [275.0, 70.0],
                [420.0, 235.0],
                [420.0, 262.0],
                [275.0, 420.0],
                [250.0, 420.0],
                [112.0, 262.0],
                [112.0, 235.0]
            ]
        );
    }
}
