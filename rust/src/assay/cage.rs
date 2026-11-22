//! Whether each cup holds an animal, seen from the side: the side camera looks through the cup's
//! wire, so an animal inside darkens the cup's interior in most frames, while an empty cup shows
//! only its bars (and the free animal now and then, passing in front).
//!
//! For each cup, over frames sampled across the side video: the share of the interior (a narrower
//! cylinder inside the cup, projected through the calibrated side camera) darker than `dark_rel`
//! times the median grey of the cup's outline around it, which adapts to the lighting. The cup is
//! occupied when the median of that share is above `occupied_dark`.

use super::config::{Cage, Cup};
use crate::algos::image::Image;
use crate::multiview::camera::Camera;
use crate::multiview::cups::{convex_hull, inside};

/// The interior that is measured: this share of the cup's radius…
const INTERIOR_RADIUS: f64 = 0.7;
/// …between these shares of its height (above the floor's glare, below the rim).
const INTERIOR_HEIGHT: (f64, f64) = (0.04, 0.6);

/// What the side view shows of one cup.
#[derive(Clone, Debug, PartialEq)]
pub struct CupState {
    /// Median share of the interior that is dark, over the sampled frames.
    pub dark: f64,
    /// `dark` is above `cage.occupied_dark`.
    pub occupied: bool,
}

/// The image outline of a cylinder of `radius` around the cup's axis, between two heights.
fn cylinder(cam: &Camera, cup: &Cup, radius: f64, z: (f64, f64)) -> Vec<[f64; 2]> {
    let mut pts = Vec::with_capacity(96);
    for h in [z.0, z.1] {
        for i in 0..48 {
            let a = i as f64 / 48.0 * std::f64::consts::TAU;
            pts.push(cam.project(&[
                cup.center[0] + radius * a.cos(),
                cup.center[1] + radius * a.sin(),
                h,
            ]));
        }
    }
    convex_hull(pts)
}

/// The pixels (row-major indices) inside `outline`, within an image of `w` × `h`.
fn pixels(outline: &[[f64; 2]], w: u32, h: u32) -> Vec<usize> {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in outline {
        (x0, y0, x1, y1) = (x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1]));
    }
    let clamp = |v: f64, hi: u32| (v.max(0.0) as u32).min(hi);
    let mut out = Vec::new();
    for y in clamp(y0.floor(), h)..clamp(y1.ceil(), h) {
        for x in clamp(x0.floor(), w)..clamp(x1.ceil(), w) {
            if inside(outline, [x as f64 + 0.5, y as f64 + 0.5]) {
                out.push((y * w + x) as usize);
            }
        }
    }
    out
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(v[v.len() / 2])
}

/// The state of every cup over `frames` (grey side-view frames).
pub fn occupancy(frames: &[Image], cam: &Camera, cups: &[Cup], cfg: &Cage) -> Vec<CupState> {
    cups.iter()
        .map(|cup| {
            let Some(first) = frames.first() else {
                return CupState {
                    dark: f64::NAN,
                    occupied: false,
                };
            };
            let (w, h) = (first.width, first.height);
            let z = (
                INTERIOR_HEIGHT.0 * cup.height,
                INTERIOR_HEIGHT.1 * cup.height,
            );
            let interior = pixels(&cylinder(cam, cup, INTERIOR_RADIUS * cup.radius, z), w, h);
            let interior_set: std::collections::HashSet<usize> = interior.iter().copied().collect();
            let around: Vec<usize> =
                pixels(&cylinder(cam, cup, cup.radius, (0.0, cup.height)), w, h)
                    .into_iter()
                    .filter(|i| !interior_set.contains(i))
                    .collect();
            let shares: Vec<f64> = frames
                .iter()
                .filter(|f| {
                    f.width == w && f.height == h && !interior.is_empty() && !around.is_empty()
                })
                .map(|f| {
                    let level = median(around.iter().map(|i| f64::from(f.pixels[*i])).collect())
                        .unwrap_or(255.0);
                    let dark = interior
                        .iter()
                        .filter(|i| f64::from(f.pixels[**i]) < cfg.dark_rel * level)
                        .count();
                    dark as f64 / interior.len() as f64
                })
                .collect();
            let dark = median(shares).unwrap_or(f64::NAN);
            CupState {
                dark,
                occupied: dark > cfg.occupied_dark,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// A light wall with a cup at each side; an animal (a dark blob) sits inside the left one.
    #[test]
    fn an_animal_inside_a_cup_darkens_its_interior_and_an_empty_cup_does_not() {
        let cam = side();
        let cups = [
            Cup {
                name: "L".into(),
                center: [-0.33, 0.0],
                radius: 0.08,
                height: 0.2,
            },
            Cup {
                name: "R".into(),
                center: [0.33, 0.0],
                radius: 0.08,
                height: 0.2,
            },
        ];
        let mut frames = Vec::new();
        for t in 0..20 {
            let mut img = Image {
                width: 640,
                height: 480,
                pixels: vec![170; 640 * 480],
            };
            // Bars: thin dark vertical lines across both cups.
            for cup in &cups {
                for i in pixels(
                    &cylinder(&cam, cup, cup.radius, (0.0, cup.height)),
                    640,
                    480,
                ) {
                    if (i % 640) % 7 == 0 {
                        img.pixels[i] = 40;
                    }
                }
            }
            // The caged animal, moving a little inside the left cup.
            let dx = 0.01 * (t % 3) as f64;
            let blob = Cup {
                name: String::new(),
                center: [-0.33 + dx, 0.0],
                radius: 0.045,
                height: 0.06,
            };
            for i in pixels(
                &cylinder(&cam, &blob, blob.radius, (0.0, blob.height)),
                640,
                480,
            ) {
                img.pixels[i] = 20;
            }
            frames.push(img);
        }
        let state = occupancy(
            &frames,
            &cam,
            &cups,
            &crate::assay::config::defaults("three_chamber").cage,
        );
        assert!(state[0].occupied && !state[1].occupied, "{state:?}");
        assert!(state[0].dark > 0.3 && state[1].dark < 0.2, "{state:?}");
    }
}
