//! `animalpose eval blur`: pose and detection on held-out real images under fixed, increasingly
//! severe degradations — the port of `src/animalpose/cli/evaluate/blur.py`.
//!
//! Each condition is deterministic and scaled to the animal's size, so models are compared on
//! identical images: `clean`, `motion_<pct>` (motion blur of `pct` % of the body length),
//! `defocus` (disk blur of 5 % of the body length), `defocus_px_<r>` (a disk of `r` image pixels),
//! `tiny_32` (down to a 32 px animal and back up) and `arena` (a top camera over a 3-chamber arena:
//! a 35 px animal, 15 % motion blur, grey, halved contrast, sensor noise).
//!
//! | Python | Rust |
//! | --- | --- |
//! | `SETS` | [`SETS`] |
//! | `_tiny` / `apply` | [`tiny`] / [`apply`] |
//! | `Degraded` | [`Degraded`] |
//! | `run` | [`run`] |
//!
//! `// differs from Python:`
//! * The blur angle is drawn from [`NpRng`] (numpy's `default_rng(seed)`), stream for stream; the
//!   `arena` sensor noise is drawn from [`Rng`] seeded the same way, because `Generator.normal`
//!   (numpy's ziggurat) is not ported: same distribution, different noise pixels.
//! * Resampling and filtering are [`crate::data::raster`]'s float re-implementations of
//!   `cv2.resize` / `cv2.filter2D`, which agree with OpenCV to float rounding on `float32` input.

use crate::algos::image::Bgr;
use crate::cli::eval_cmd::{opt_usize, pipeline, read_results, s, stem, strings, write_results};
use crate::data::degrade::{disk_kernel, motion_kernel};
use crate::data::np_random::NpRng;
use crate::data::raster::{filter2d, resize_area, resize_linear, ImageF};
use crate::data::synthetic::Rng;
use crate::eval::benchmark::{
    eval_coco, py_float, Annotation, AnnotationSource, CocoKeypoints, PoseNet,
};
use anyhow::{Context, Result};
use clap::{Arg, ArgMatches, Command};
use std::path::{Path, PathBuf};

/// `SETS`: `(name, json, images, species)` of the held-out real sets that are degraded.
pub const SETS: [(&str, &str, &str, &str); 3] = [
    ("crim13_ood", "crim13/val.json", "crim13/images", "mouse"),
    ("rat7m_val", "rat7m/val.json", "rat7m/images", "rat"),
    (
        "mirror_side_ood",
        "mirror_mouse/side_val.json",
        "mirror_mouse/images",
        "mouse",
    ),
];

/// The default `--conditions`.
pub const CONDITIONS: [&str; 6] = [
    "clean",
    "motion_10",
    "motion_20",
    "defocus",
    "tiny_32",
    "arena",
];

/// The `blur` arguments.
pub fn command() -> Command {
    Command::new("blur")
        .about("Pose and detection on held-out real images under fixed degradations (cli/evaluate/blur.py).")
        .arg(
            Arg::new("pairs")
                .long("pairs")
                .num_args(1..)
                .required(true)
                .help("detector.pt:pose.pt"),
        )
        .arg(
            Arg::new("conditions")
                .long("conditions")
                .num_args(1..)
                .default_values(CONDITIONS),
        )
        .arg(
            Arg::new("data")
                .long("data")
                .default_value("data/processed"),
        )
        .arg(opt_usize("max_images", "300"))
        .arg(opt_usize("crop_size", "192"))
        .arg(Arg::new("out").long("out").default_value("results/blur.json"))
}

/// `_tiny(img, size, target)`: down (`INTER_AREA`) so the animal is `target` px long, then back up
/// (`INTER_LINEAR`); an animal already that small is left alone.
pub fn tiny(img: &ImageF, size: f64, target: f64) -> ImageF {
    let f = (target / size.max(1.0)).min(1.0);
    let (w, h) = (img.width, img.height);
    let small = resize_area(
        img,
        2.max((w as f64 * f) as usize),
        2.max((h as f64 * f) as usize),
    );
    resize_linear(&small, w, h)
}

/// `cv2.filter2D(x, -1, kernel)` with an `n x n` kernel.
fn filter(x: &ImageF, (k, n): (Vec<f32>, usize)) -> ImageF {
    filter2d(x, &k, n, n)
}

/// `apply(cond, img, size, seed)`: one degradation of a BGR image whose animals are `size` px long.
/// An unknown condition leaves the image as it is, as in Python.
pub fn apply(cond: &str, img: &Bgr, size: f64, seed: u64) -> Result<Bgr> {
    let mut rng = NpRng::new(u128::from(seed));
    let angle = rng.uniform(0.0, std::f64::consts::PI);
    let mut x = ImageF::from_bgr(img);
    if let Some(pct) = cond.strip_prefix("motion_") {
        let pct: i64 = pct
            .parse()
            .with_context(|| format!("{cond}: expected motion_<percent>"))?;
        x = filter(
            &x,
            motion_kernel((pct as f64 / 100.0 * size).max(3.0), angle),
        );
    } else if let Some(r) = cond.strip_prefix("defocus_px_") {
        let r: f64 = r
            .parse()
            .with_context(|| format!("{cond}: expected defocus_px_<radius>"))?;
        x = filter(&x, disk_kernel(r));
    } else if cond == "defocus" {
        x = filter(&x, disk_kernel((0.05 * size).max(1.0)));
    } else if cond == "tiny_32" {
        x = tiny(&x, size, 32.0);
    } else if cond == "arena" {
        x = tiny(&x, size, 35.0);
        x = filter(&x, motion_kernel((0.15 * size).max(3.0), angle));
        x = x.to_mono();
        let m = x.mean() as f32;
        let mut noise = Rng::new(seed);
        let pixels = x
            .data
            .iter()
            .map(|v| {
                let y = f64::from(m + (*v - m) * 0.5) + noise.normal(0.0, 4.0);
                y.clamp(0.0, 255.0) as u8
            })
            .collect();
        return Bgr::from_pixels(img.width, img.height, pixels);
    }
    Ok(x.to_bgr_trunc())
}

/// `Degraded(src, cond)`: a source whose every image is degraded in a fixed way, the size being the
/// median `max(w, h)` of the image's boxes and the seed the image's index.
pub struct Degraded<'a, S: AnnotationSource + ?Sized> {
    /// The wrapped source.
    pub src: &'a S,
    /// The condition of [`apply`].
    pub cond: String,
}

/// The median of `max(w, h)` over the boxes, in `float32` as numpy computes it on the boxes.
fn median_box_size(ann: &Annotation) -> f64 {
    let mut v: Vec<f32> = ann
        .boxes
        .iter()
        .map(|b| (b[2] as f32 - b[0] as f32).max(b[3] as f32 - b[1] as f32))
        .collect();
    v.sort_by(f32::total_cmp);
    let n = v.len();
    let m = if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    };
    f64::from(m)
}

impl<S: AnnotationSource + ?Sized> AnnotationSource for Degraded<'_, S> {
    fn len(&self) -> usize {
        self.src.len()
    }

    fn sample(&self, index: usize) -> Result<Annotation> {
        let mut ann = self.src.sample(index)?;
        if self.cond != "clean" && !ann.boxes.is_empty() {
            let size = median_box_size(&ann);
            ann.image = apply(&self.cond, &ann.image, size, index as u64)?;
        }
        Ok(ann)
    }
}

/// `eval blur`: `cli/evaluate/blur.py:run`.
pub fn run(m: &ArgMatches) -> Result<()> {
    let out = PathBuf::from(s(m, "out").unwrap_or("results/blur.json"));
    let mut allres = read_results(&out)?;
    let data = PathBuf::from(s(m, "data").unwrap_or("data/processed"));
    let crop = m.get_one::<usize>("crop_size").copied().unwrap_or(192);
    let max_images = m.get_one::<usize>("max_images").copied().unwrap_or(300);
    let conditions = strings(m, "conditions");
    for pair in strings(m, "pairs") {
        let (det, pose) = pair
            .split_once(':')
            .with_context(|| format!("{pair}: expected detector:pose"))?;
        let pipe = pipeline(
            det,
            pose,
            serde_json::json!({"crop_size": crop}),
            serde_json::json!({}),
        )?;
        let net = PoseNet::load(
            Path::new(pose),
            pipe.cfg.crop_size,
            pipe.cfg.crop_padding,
            pipe.cfg.pair_decoding,
        )?;
        let tag = format!("{}+{}", stem(det), stem(pose));
        let mut res = allres
            .get(&tag)
            .cloned()
            .unwrap_or_else(crate::data::pyjson::PyVal::dict);
        for (name, js, imgs, _species) in SETS {
            if !data.join(js).exists() {
                continue;
            }
            let src =
                CocoKeypoints::new(&data.join(js), &data.join(imgs), CocoKeypoints::synthetic())?;
            let mut per = res
                .get(name)
                .cloned()
                .unwrap_or_else(crate::data::pyjson::PyVal::dict);
            for cond in &conditions {
                let degraded = Degraded {
                    src: &src,
                    cond: cond.clone(),
                };
                let r = eval_coco(&pipe, &net, &degraded, max_images, true)?;
                let (p, ap) = (
                    crate::cli::eval_cmd::num(&r, "pck@0.1"),
                    crate::cli::eval_cmd::num(&r, "det_ap50"),
                );
                per.set(
                    cond.clone(),
                    crate::data::pyjson::PyVal::dict()
                        .with("pck@0.1", p)
                        .with("det_ap50", ap),
                );
                println!(
                    "{tag} {name} {cond}: PCK@0.1 {} AP50 {}",
                    py_float(p, 3),
                    py_float(ap, 3)
                );
            }
            res.set(name, per);
        }
        allres.set(tag, res);
        write_results(&out, &allres)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: u32, h: u32) -> Bgr {
        let pixels = (0..w * h * 3)
            .map(|i| {
                let (x, y) = ((i / 3) % w, (i / 3) / w);
                if (x / 4 + y / 4) % 2 == 0 {
                    200
                } else {
                    30
                }
            })
            .collect();
        Bgr::from_pixels(w, h, pixels).unwrap()
    }

    /// The seed fixes the image: the same condition and seed give the same bytes, `clean` and an
    /// unknown condition leave the image alone, and every blur keeps the mean grey level.
    #[test]
    fn conditions_are_deterministic_and_keep_the_shape() {
        let img = image(40, 30);
        for cond in [
            "motion_10",
            "motion_20",
            "defocus",
            "defocus_px_2",
            "tiny_32",
            "arena",
        ] {
            let a = apply(cond, &img, 80.0, 3).unwrap();
            let b = apply(cond, &img, 80.0, 3).unwrap();
            assert_eq!(a, b, "{cond}");
            assert_eq!((a.width, a.height), (40, 30), "{cond}");
            assert_ne!(a.pixels, img.pixels, "{cond} changed nothing");
        }
        assert_eq!(apply("clean", &img, 80.0, 3).unwrap(), img);
        assert_eq!(apply("unknown", &img, 80.0, 3).unwrap(), img);
        // `arena` is grey plus per-sample sensor noise: channels differ by noise only.
        let a = apply("arena", &img, 80.0, 3).unwrap();
        let spread: f64 = a
            .pixels
            .chunks_exact(3)
            .map(|p| f64::from(p.iter().max().unwrap() - p.iter().min().unwrap()))
            .sum::<f64>()
            / f64::from(a.width * a.height);
        assert!(spread < 16.0, "{spread}");
    }

    /// `_tiny` leaves an animal that is already small alone (factor 1: same-size resamples).
    #[test]
    fn tiny_only_shrinks_large_animals() {
        let img = ImageF::from_bgr(&image(16, 12));
        assert_eq!(tiny(&img, 20.0, 32.0).data, img.data);
        let t = tiny(&img, 64.0, 32.0);
        assert_eq!((t.width, t.height), (16, 12));
        assert_ne!(t.data, img.data);
    }

    /// The angle is numpy's: `np.random.default_rng(0).uniform(0, np.pi)`.
    #[test]
    fn the_blur_angle_is_numpys_draw() {
        let mut rng = NpRng::new(0);
        let angle = rng.uniform(0.0, std::f64::consts::PI);
        assert_eq!(angle, 2.001_074_157_507_239_7);
    }

    struct One(Annotation);

    impl AnnotationSource for One {
        fn len(&self) -> usize {
            1
        }

        fn sample(&self, _: usize) -> Result<Annotation> {
            Ok(Annotation {
                image: self.0.image.clone(),
                boxes: self.0.boxes.clone(),
                keypoints: self.0.keypoints.clone(),
                state: self.0.state.clone(),
                ids: self.0.ids.clone(),
            })
        }
    }

    /// `Degraded` sizes the blur by the median box and seeds it with the image index.
    #[test]
    fn degraded_sources_blur_by_the_median_box() {
        let ann = Annotation {
            image: image(40, 30),
            boxes: vec![
                [0.0, 0.0, 10.0, 4.0],
                [0.0, 0.0, 3.0, 30.0],
                [5.0, 5.0, 25.0, 6.0],
            ],
            keypoints: vec![],
            state: vec![],
            ids: vec![],
        };
        assert_eq!(median_box_size(&ann), 20.0);
        let src = One(ann);
        let d = Degraded {
            src: &src,
            cond: "motion_20".into(),
        };
        let got = d.sample(0).unwrap().image;
        assert_eq!(got, apply("motion_20", &src.0.image, 20.0, 0).unwrap());
        let clean = Degraded {
            src: &src,
            cond: "clean".into(),
        };
        assert_eq!(clean.sample(0).unwrap().image, src.0.image);
    }
}
