//! `animalpose eval crim13-identity`: two-mouse tracking scored against human identity labels
//! (CRIM13 OOD, Lightning Pose release) — the port of
//! `src/animalpose/cli/evaluate/crim13_identity.py`.
//!
//! Each labelled frame is located in its session's snippet video by thumbnail matching; a session
//! is used when at least `--min-matches` labelled frames agree on one offset. The whole snippet is
//! tracked (`max_animals = 2`), and at every located labelled frame the tracked animals are matched
//! to the black and the white mouse by keypoint distance (Hungarian).
//!
//! | Python | Rust |
//! | --- | --- |
//! | `EMBEDDERS` | [`EMBEDDERS`] |
//! | `thumb` / `load_labels` / `locate` / `score_session` / `run` | [`thumb`] / [`load_labels`] / [`locate`] / [`score_session`] / [`run`] |
//!
//! `// differs from Python:`
//! * Labelled frames are matched in sorted file order where Python takes `Path.glob`'s (file
//!   system) order; that order decides only which of two offsets with equal votes wins.
//! * The frames of a session are decoded again for every configuration instead of being held in
//!   memory (the decode is deterministic, so the tracker sees the same frames), and videos are
//!   decoded by `ffmpeg` ([`crate::data::video`]) rather than `cv2.VideoCapture`.
//! * A labelled mouse with no finite keypoint (NaN centroid) is left unmatched, where
//!   `scipy.optimize.linear_sum_assignment` raises on the NaN cost.

use crate::algos::image::Bgr;
use crate::cli::eval_cmd::{
    opt_f64, opt_usize, pipeline, read_results, s, stem, strings, write_results,
};
use crate::cli::predict::VideoOut;
use crate::data::measure::bgr_to_gray;
use crate::data::pyjson::{float_repr, PyVal};
use crate::data::raster::{resize_area, ImageF};
use crate::data::real::LpTable;
use crate::data::video::VideoReader;
use anyhow::{bail, Context, Result};
use clap::{Arg, ArgMatches, Command};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// `EMBEDDERS`: configuration name -> `pipeline.embedder`.
pub const EMBEDDERS: [(&str, &str); 3] = [
    ("no_appearance", "none"),
    ("color_histogram", "color"),
    ("learned_embedding", "model"),
];

/// Thumbnail width and height.
const THUMB: (usize, usize) = (64, 48);

/// The `crim13-identity` arguments.
pub fn command() -> Command {
    Command::new("crim13-identity")
        .about("Two-mouse tracking scored against human identity labels (cli/evaluate/crim13_identity.py).")
        .arg(Arg::new("pose").long("pose").required(true))
        .arg(
            Arg::new("detector")
                .long("detector")
                .default_value("weights/detector_general.pt"),
        )
        .arg(
            Arg::new("root")
                .long("root")
                .default_value("data/raw/lp_crim13/extracted/crim13"),
        )
        .arg(Arg::new("split").long("split").default_value("OOD"))
        .arg(
            Arg::new("configs")
                .long("configs")
                .num_args(1..)
                .default_values(EMBEDDERS.map(|e| e.0)),
        )
        .arg(opt_f64("w_app", "0.2"))
        .arg(opt_usize("crop_size", "192"))
        .arg(opt_f64("match_thresh", "1.5").help("mean abs grey difference of 64x48 thumbnails"))
        .arg(opt_usize("min_matches", "3"))
        .arg(opt_f64("max_dist", "0.5").help("max centroid distance, in mouse sizes"))
        .arg(Arg::new("tag").long("tag").default_value(""))
        .arg(
            Arg::new("out")
                .long("out")
                .default_value("results/crim13_identity.json"),
        )
}

/// `thumb(img)`: the 8-bit grey frame shrunk to 64x48 (`INTER_AREA`, rounded to 8 bits), as floats.
pub fn thumb(img: &Bgr) -> Vec<f32> {
    let g = bgr_to_gray(img);
    let f = ImageF {
        width: g.width as usize,
        height: g.height as usize,
        channels: 1,
        data: g.pixels,
    };
    let mut t = resize_area(&f, THUMB.0, THUMB.1);
    t.quantize();
    t.data
}

/// `int(re.search(r"img(\d+)", name).group(1))`.
pub fn img_index(name: &str) -> Option<i64> {
    let mut from = 0;
    while let Some(at) = name[from..].find("img") {
        let rest = &name[from + at + 3..];
        let n = rest.bytes().take_while(u8::is_ascii_digit).count();
        if n > 0 {
            return rest[..n].parse().ok();
        }
        from += at + 1;
    }
    None
}

/// The black and the white mouse of one labelled frame, `(2, P, 2)`.
pub type MicePose = [Vec<[f64; 2]>; 2];

/// `load_labels(csv)`: session -> {frame index: black / white keypoints}, the body parts sorted by
/// name.
pub fn load_labels(csv: &Path) -> Result<BTreeMap<String, BTreeMap<i64, MicePose>>> {
    let table = LpTable::read(csv)?;
    let mut parts: Vec<String> = table
        .columns
        .iter()
        .filter_map(|(_, bp, _)| bp.strip_prefix("black_mouse_").map(str::to_string))
        .collect();
    parts.sort();
    parts.dedup();
    let mut cols: Vec<Vec<(usize, usize)>> = Vec::new();
    for c in ["black", "white"] {
        cols.push(
            parts
                .iter()
                .map(|p| {
                    let bp = format!("{c}_mouse_{p}");
                    Ok((table.column(&bp, "x")?, table.column(&bp, "y")?))
                })
                .collect::<Result<_>>()?,
        );
    }
    let mut out: BTreeMap<String, BTreeMap<i64, MicePose>> = BTreeMap::new();
    for (rel, values) in &table.rows {
        let session = Path::new(rel)
            .parent()
            .and_then(Path::file_name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let Some(frame) = img_index(rel) else {
            bail!("{rel}: no img<N> in the image name");
        };
        let mouse = |c: usize| -> Vec<[f64; 2]> {
            cols[c]
                .iter()
                .map(|(x, y)| [values[*x], values[*y]])
                .collect()
        };
        out.entry(session)
            .or_default()
            .insert(frame, [mouse(0), mouse(1)]);
    }
    Ok(out)
}

/// `locate(frames_thumb, labeled, thresh)`: the offset `labelled frame index - snippet frame
/// index` most matches agree on, and its votes. `labeled` pairs each labelled frame's thumbnail with
/// its index.
pub fn locate(
    thumbs: &[Vec<f32>],
    labeled: &[(Vec<f32>, i64)],
    thresh: f64,
) -> Option<(i64, usize)> {
    let mut votes: Vec<(i64, usize)> = Vec::new();
    for (t, idx) in labeled {
        let mut best: Option<(usize, f64)> = None;
        for (j, f) in thumbs.iter().enumerate() {
            let d = f
                .iter()
                .zip(t)
                .map(|(a, b)| f64::from((a - b).abs()))
                .sum::<f64>()
                / f.len().max(1) as f64;
            if best.map_or(true, |(_, b)| d < b) {
                best = Some((j, d));
            }
        }
        if let Some((j, d)) = best {
            if d < thresh {
                let off = idx - j as i64;
                match votes.iter_mut().find(|(o, _)| *o == off) {
                    Some(v) => v.1 += 1,
                    None => votes.push((off, 1)),
                }
            }
        }
    }
    // `Counter.most_common(1)`: the highest count, the first one counted on ties.
    let mut top: Option<(i64, usize)> = None;
    for v in votes {
        if top.map_or(true, |t| v.1 > t.1) {
            top = Some(v);
        }
    }
    top
}

/// `np.nanmean` of finite values (NaN when there is none).
fn nanmean(v: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for x in v.filter(|x| !x.is_nan()) {
        s += x;
        n += 1;
    }
    if n == 0 {
        f64::NAN
    } else {
        s / n as f64
    }
}

/// `score_session(result, gt, offset, n_frames, max_dist)`: at every labelled frame inside the
/// snippet, tracks matched to the two mice; identity correctness by each track's majority mouse,
/// switches of the mouse a track covers, and labelled mice left without a track.
pub fn score_session(
    result: &VideoOut,
    gt: &BTreeMap<i64, MicePose>,
    offset: i64,
    n_frames: usize,
    max_dist: f64,
) -> Result<PyVal> {
    let mut seq: Vec<(i64, Vec<(i64, usize)>)> = Vec::new();
    let mut pairs: Vec<(i64, usize)> = Vec::new();
    let mut missed = 0usize;
    for (f_lab, kp) in gt {
        let t = f_lab - offset;
        if t < 0 || t >= n_frames as i64 {
            continue;
        }
        let gt_c: Vec<[f64; 2]> = kp
            .iter()
            .map(|m| {
                [
                    nanmean(m.iter().map(|p| p[0])),
                    nanmean(m.iter().map(|p| p[1])),
                ]
            })
            .collect();
        // `np.nanmax(np.nanmax(kp, 1) - np.nanmin(kp, 1))`.
        let mut size = f64::NAN;
        for m in kp {
            for c in 0..2 {
                let vals: Vec<f64> = m.iter().map(|p| p[c]).filter(|v| !v.is_nan()).collect();
                if vals.is_empty() {
                    continue;
                }
                let span = vals.iter().copied().fold(f64::MIN, f64::max)
                    - vals.iter().copied().fold(f64::MAX, f64::min);
                if size.is_nan() || span > size {
                    size = span;
                }
            }
        }
        // Python's `max(size, 1.0)` keeps a NaN size.
        let limit = if size.is_nan() {
            f64::NAN
        } else {
            max_dist * size.max(1.0)
        };
        let (mut tids, mut cents) = (Vec::new(), Vec::new());
        for (tid, tr) in &result.tracks {
            let Some(&first) = tr.frames.first() else {
                continue;
            };
            let i = t - first as i64;
            if i < 0 || i as usize >= tr.frames.len() {
                continue;
            }
            let i = i as usize;
            let k = tr.conf.len() / tr.frames.len();
            let row = &tr.keypoints[i * k * 2..(i + 1) * k * 2];
            if !row.iter().any(|v| v.is_finite()) {
                continue;
            }
            let ok: Vec<usize> = (0..k).filter(|j| tr.conf[i * k + j] >= 0.3).collect();
            if !ok.is_empty() {
                tids.push(*tid);
                let n = ok.len() as f64;
                cents.push([
                    ok.iter().map(|j| row[j * 2]).sum::<f64>() / n,
                    ok.iter().map(|j| row[j * 2 + 1]).sum::<f64>() / n,
                ]);
            }
        }
        if tids.is_empty() {
            missed += 2;
            continue;
        }
        let cost: Vec<Vec<f64>> = cents
            .iter()
            .map(|c| {
                gt_c.iter()
                    .map(|g| (c[0] - g[0]).hypot(c[1] - g[1]))
                    .collect()
            })
            .collect();
        let safe: Vec<Vec<f64>> = cost
            .iter()
            .map(|r| {
                r.iter()
                    .map(|v| if v.is_finite() { *v } else { 1e12 })
                    .collect()
            })
            .collect();
        let mut hit = [false; 2];
        for (r, c) in crate::algos::hungarian::linear_sum_assignment(&safe)? {
            if cost[r][c] <= limit {
                match seq.iter_mut().find(|(id, _)| *id == tids[r]) {
                    Some(s) => s.1.push((t, c)),
                    None => seq.push((tids[r], vec![(t, c)])),
                }
                pairs.push((tids[r], c));
                hit[c] = true;
            }
        }
        missed += 2 - hit.iter().filter(|h| **h).count();
    }
    // `Counter(m for _, m in s).most_common(1)[0][0]`: ties go to the mouse seen first.
    let major: BTreeMap<i64, usize> = seq
        .iter()
        .map(|(tid, s)| {
            let mut counts: Vec<(usize, usize)> = Vec::new();
            for (_, m) in s {
                match counts.iter_mut().find(|(k, _)| k == m) {
                    Some(c) => c.1 += 1,
                    None => counts.push((*m, 1)),
                }
            }
            let mut best = counts[0];
            for c in &counts {
                if c.1 > best.1 {
                    best = *c;
                }
            }
            (*tid, best.0)
        })
        .collect();
    let correct = pairs.iter().filter(|(tid, m)| major[tid] == *m).count();
    let switches: usize = seq
        .iter()
        .map(|(_, s)| s.windows(2).filter(|w| w[0].1 != w[1].1).count())
        .sum();
    Ok(PyVal::dict()
        .with("labeled_mice", pairs.len() + missed)
        .with("assigned", pairs.len())
        .with("correct", correct)
        .with("switches", switches)
        .with("missed", missed)
        .with("tracks", seq.len()))
}

/// The `*.png` files of a labelled-frame folder with their `img<N>` index, sorted by name.
fn labeled_frames(dir: &Path) -> Result<Vec<(PathBuf, i64)>> {
    let mut out: Vec<(PathBuf, i64)> = Vec::new();
    for e in std::fs::read_dir(dir).with_context(|| format!("cannot list {}", dir.display()))? {
        let p = e?.path();
        if p.extension().is_some_and(|x| x == "png") {
            let name = p
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let idx = img_index(&name).with_context(|| format!("{name}: no img<N> in the name"))?;
            out.push((p, idx));
        }
    }
    out.sort();
    Ok(out)
}

/// `eval crim13-identity`: `cli/evaluate/crim13_identity.py:run`.
pub fn run(m: &ArgMatches) -> Result<()> {
    let root = PathBuf::from(s(m, "root").unwrap_or("data/raw/lp_crim13/extracted/crim13"));
    let split = s(m, "split").unwrap_or("OOD");
    let labels = load_labels(&root.join(format!("labels_{split}.csv")))?;
    let det = s(m, "detector").unwrap_or("weights/detector_general.pt");
    let pose = s(m, "pose").context("--pose")?;
    let thresh = m.get_one::<f64>("match_thresh").copied().unwrap_or(1.5);
    let min_matches = m.get_one::<usize>("min_matches").copied().unwrap_or(3);
    let max_dist = m.get_one::<f64>("max_dist").copied().unwrap_or(0.5);
    let w_app = m.get_one::<f64>("w_app").copied().unwrap_or(0.2);
    let crop = m.get_one::<usize>("crop_size").copied().unwrap_or(192);
    let mut videos: Vec<PathBuf> = std::fs::read_dir(root.join(format!("videos_{split}")))
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "mp4"))
                .collect()
        })
        .unwrap_or_default();
    videos.sort();
    let mut sessions: Vec<(String, PathBuf, i64, usize, PyVal)> = Vec::new();
    for video in videos {
        let name = video
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let lab_dir = root.join(format!("labeled-data_{split}")).join(&name);
        if !labels.contains_key(&name) || !lab_dir.exists() {
            continue;
        }
        let mut thumbs = Vec::new();
        for f in VideoReader::open(&video, None)? {
            thumbs.push(thumb(&f?));
        }
        let labeled: Vec<(Vec<f32>, i64)> = labeled_frames(&lab_dir)?
            .into_iter()
            .map(|(p, idx)| Ok((thumb(&crate::data::measure::read_bgr(&p)?), idx)))
            .collect::<Result<_>>()?;
        let best = locate(&thumbs, &labeled, thresh);
        let mut status = PyVal::dict()
            .with("video", name.as_str())
            .with("frames", thumbs.len())
            .with("offset_votes", best.map_or(0, |b| b.1));
        match best {
            Some((offset, votes)) if votes >= min_matches => {
                status.set("offset", offset);
                println!("use {}", status.dumps());
                sessions.push((name, video, offset, thumbs.len(), status));
            }
            _ => println!("skip {}", status.dumps()),
        }
    }
    let mut res = PyVal::dict().with(
        "sessions",
        PyVal::List(sessions.iter().map(|s| s.4.clone()).collect()),
    );
    for name in strings(m, "configs") {
        let Some((_, embedder)) = EMBEDDERS.iter().find(|(n, _)| *n == name) else {
            bail!("unknown config {name:?}: choose no_appearance, color_histogram or learned_embedding");
        };
        let pipe = pipeline(
            det,
            pose,
            serde_json::json!({"crop_size": crop, "embedder": embedder}),
            serde_json::json!({"max_animals": 2, "w_app": w_app}),
        )?;
        let mut per = PyVal::dict();
        let keys = ["labeled_mice", "assigned", "correct", "switches", "missed"];
        let mut tot = [0i64; 5];
        for (stem_name, video, offset, n_frames, _) in &sessions {
            let out = pipe.track(VideoReader::open(video, None)?, None)?;
            let sc = score_session(&out, &labels[stem_name], *offset, *n_frames, max_dist)?;
            for (t, k) in tot.iter_mut().zip(keys) {
                *t += sc.get(k).and_then(PyVal::as_f64).unwrap_or(0.0) as i64;
            }
            per.set(stem_name.clone(), sc);
        }
        let mut entry = PyVal::dict()
            .with("identity_accuracy", tot[2] as f64 / tot[1].max(1) as f64)
            .with("coverage", tot[1] as f64 / tot[0].max(1) as f64);
        for (k, t) in keys.iter().zip(tot) {
            entry.set(*k, t);
        }
        println!("{name} {}", entry.dumps());
        entry.set("per_session", per);
        res.set(name, entry);
    }
    let out = PathBuf::from(s(m, "out").unwrap_or("results/crim13_identity.json"));
    let mut all = read_results(&out)?;
    let tag = s(m, "tag").unwrap_or("");
    all.set(
        format!("{tag}{}@w_app={}", stem(pose), float_repr(w_app)),
        res,
    );
    write_results(&out, &all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::predict::TrackOut;
    use crate::data::synthetic::NUM_KEYPOINTS;

    #[test]
    fn image_indices_follow_the_python_regex() {
        assert_eq!(img_index("labeled-data_OOD/s1/img000123.png"), Some(123));
        assert_eq!(img_index("imgx/img7.png"), Some(7));
        assert_eq!(img_index("frame12.png"), None);
    }

    #[test]
    fn labels_load_black_then_white_with_sorted_parts() {
        let dir = std::env::temp_dir().join(format!("animalpose-crim13-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let csv = dir.join("labels_OOD.csv");
        std::fs::write(
            &csv,
            "scorer,lp,lp,lp,lp,lp,lp,lp,lp\n\
             bodyparts,black_mouse_tail,black_mouse_tail,black_mouse_nose,black_mouse_nose,white_mouse_nose,white_mouse_nose,white_mouse_tail,white_mouse_tail\n\
             coords,x,y,x,y,x,y,x,y\n\
             labeled-data_OOD/sessA/img0010.png,1,2,3,4,5,6,7,8\n\
             labeled-data_OOD/sessB/img0003.png,,,9,9,10,10,11,11\n",
        )
        .unwrap();
        let l = load_labels(&csv).unwrap();
        let a = &l["sessA"][&10];
        // parts sorted: nose, tail
        assert_eq!(a[0], vec![[3.0, 4.0], [1.0, 2.0]]);
        assert_eq!(a[1], vec![[5.0, 6.0], [7.0, 8.0]]);
        assert!(l["sessB"][&3][0][1][0].is_nan());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn thumbnails_average_down_to_64_by_48() {
        let img = Bgr::from_pixels(128, 96, vec![100; 128 * 96 * 3]).unwrap();
        let t = thumb(&img);
        assert_eq!(t.len(), 64 * 48);
        assert!(t.iter().all(|v| *v == 100.0));
    }

    /// Three labelled frames: two agree on offset 5, one is far from every snippet frame.
    #[test]
    fn the_offset_is_the_one_most_labelled_frames_agree_on() {
        let thumbs: Vec<Vec<f32>> = (0..6).map(|i| vec![i as f32 * 10.0; 4]).collect();
        let labeled = vec![
            (vec![20.5; 4], 7),  // matches frame 2 (d = 0.5) -> offset 5
            (vec![40.0; 4], 9),  // matches frame 4 -> offset 5
            (vec![15.0; 4], 30), // d = 5 > thresh
        ];
        assert_eq!(locate(&thumbs, &labeled, 1.5), Some((5, 2)));
        assert_eq!(locate(&thumbs, &labeled[2..], 1.5), None);
    }

    fn track(id: i64, frames: std::ops::Range<usize>, at: impl Fn(usize) -> [f64; 2]) -> TrackOut {
        let fr: Vec<usize> = frames.collect();
        let k = NUM_KEYPOINTS;
        let mut kp = vec![f64::NAN; fr.len() * k * 2];
        let mut conf = vec![0.0; fr.len() * k];
        for (i, t) in fr.iter().enumerate() {
            let p = at(*t);
            for j in 0..2 {
                kp[(i * k + j) * 2] = p[0];
                kp[(i * k + j) * 2 + 1] = p[1];
                conf[i * k + j] = 0.9;
            }
        }
        TrackOut {
            id,
            frames: fr,
            boxes: vec![0.0; 0],
            keypoints: kp,
            conf,
            ..TrackOut::default()
        }
    }

    /// Track 1 follows the black mouse, then jumps to the white one for one labelled frame;
    /// track 2 follows the white mouse and ends early.
    #[test]
    fn sessions_score_identity_switches_and_misses() {
        let black = [10.0, 10.0];
        let white = [100.0, 100.0];
        let mut out = VideoOut::default();
        out.tracks
            .insert(1, track(1, 0..10, |t| if t == 6 { white } else { black }));
        out.tracks.insert(2, track(2, 0..5, |_| white));
        out.n_frames = 10;
        let mouse = |c: [f64; 2]| vec![[c[0] - 5.0, c[1] - 5.0], [c[0] + 5.0, c[1] + 5.0]];
        let mut gt = BTreeMap::new();
        for f in [12, 14, 16, 18, 40] {
            gt.insert(f, [mouse(black), mouse(white)]);
        }
        // offset 10: labelled frames 12..18 are snippet frames 2, 4, 6, 8; 40 is outside.
        let r = score_session(&out, &gt, 10, 10, 0.5).unwrap();
        let get = |k: &str| r.get(k).unwrap().as_f64().unwrap();
        // t=2: both matched; t=4: both; t=6: track 1 on white (track 2 ended) -> black missed;
        // t=8: track 1 on black, white missed.
        assert_eq!(get("assigned"), 6.0);
        assert_eq!(get("missed"), 2.0);
        assert_eq!(get("labeled_mice"), 8.0);
        assert_eq!(get("correct"), 5.0); // track 1's majority is black; its white frame is wrong
        assert_eq!(get("switches"), 2.0); // black -> white -> black
        assert_eq!(get("tracks"), 2.0);
    }

    /// On the CRIM13 OOD release when it is on disk (`animalpose data download`): the offsets and
    /// votes of the first three sessions. Python (`thumb` / `locate` of crim13_identity.py) gives
    /// `(1800, 199)`, `(1800, 235)` and `(1800, 290)` over 9000 frames each.
    #[test]
    #[ignore = "reads the CRIM13 videos (data/raw/lp_crim13) and needs ffmpeg"]
    fn locates_the_real_crim13_sessions() {
        let Some(root) = crate::data::repo_root() else {
            return;
        };
        let root = root.join("data/raw/lp_crim13/extracted/crim13");
        if !root.is_dir() {
            return;
        }
        let mut videos: Vec<PathBuf> = std::fs::read_dir(root.join("videos_OOD"))
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "mp4"))
            .collect();
        videos.sort();
        let want = [(1800, 199), (1800, 235), (1800, 290)];
        for (video, want) in videos.iter().zip(want) {
            let name = video.file_stem().unwrap().to_string_lossy().into_owned();
            let thumbs: Vec<Vec<f32>> = VideoReader::open(video, None)
                .unwrap()
                .map(|f| thumb(&f.unwrap()))
                .collect();
            let labeled: Vec<(Vec<f32>, i64)> =
                labeled_frames(&root.join("labeled-data_OOD").join(&name))
                    .unwrap()
                    .into_iter()
                    .map(|(p, idx)| (thumb(&crate::data::measure::read_bgr(&p).unwrap()), idx))
                    .collect();
            let got = locate(&thumbs, &labeled, 1.5);
            println!("{name} {} {got:?}", thumbs.len());
            assert_eq!(got, Some(want), "{name}");
        }
    }
}
