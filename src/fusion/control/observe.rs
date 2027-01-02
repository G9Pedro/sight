//! Matches picks to solved cameras and locates picked points in the solve frame.
use super::input::{FrameRef, Pick, Settings};
use super::math::{add_outer, dist, eig3, inv3, median, solve3, spread, widest};
use super::model::{CameraModel, View};
use crate::geom::{add, dot, mv3, sub, unit, Rng, M3, V2, V3};
use std::collections::HashMap;

/// Below this angle between rays a point has no usable depth.
const MIN_PARALLAX_RAD: f64 = 0.25 * std::f64::consts::PI / 180.;
/// Miss, in sigmas, beyond which one pick among several is dropped.
const PICK_LIMIT: f64 = 5.;
/// RMS miss, in sigmas, beyond which the picks of one point are not one point.
pub(super) const MAX_MISS: f64 = 6.;
const PAIR_TRIALS: usize = 300;

#[derive(Clone, Copy, Debug)]
pub(super) struct Sighting {
    pub view: usize,
    pub px: V2,
    pub sigma_px: f64,
    /// Sigma of the pick alone, without the pose's share.
    pub pick_px: f64,
    pub origin: V3,
    pub dir: V3,
    /// Angular sigma of the ray.
    pub sigma_rad: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Located {
    pub at: V3,
    pub cov: M3,
}

pub(super) struct Index<'a> {
    pub model: &'a CameraModel,
    by_frame: HashMap<&'a str, usize>,
    by_time: Vec<(f64, usize)>,
    tolerance: f64,
    pose_sigma: f64,
    capture: Option<String>,
}

impl<'a> Index<'a> {
    pub fn new(model: &'a CameraModel, s: &Settings, capture: Option<&str>) -> Self {
        let mut by_time: Vec<_> =
            model.views.iter().enumerate().filter_map(|(i, v)| Some((v.at?, i))).collect();
        by_time.sort_by(|a, b| a.0.total_cmp(&b.0));
        Index {
            model,
            by_frame: model.views.iter().enumerate().map(|(i, v)| (v.frame.as_str(), i)).collect(),
            by_time,
            tolerance: s.pick_tolerance_s,
            pose_sigma: s.pose_sigma_px.unwrap_or(model.reproj_px),
            capture: capture.map(String::from).or_else(|| model.capture.clone()),
        }
    }

    pub fn view(&self, i: usize) -> &'a View {
        &self.model.views[i]
    }

    fn find(&self, frame: &FrameRef) -> Result<usize, String> {
        match frame {
            FrameRef::Id(id) => self
                .by_frame
                .get(id.as_str())
                .copied()
                .ok_or_else(|| format!("no solved camera for frame {id}")),
            FrameRef::At(t) => {
                let k = self.by_time.partition_point(|(at, _)| at < t);
                [k.checked_sub(1), Some(k)]
                    .into_iter()
                    .flatten()
                    .filter_map(|i| self.by_time.get(i))
                    .map(|&(at, i)| ((at - t).abs(), i))
                    .filter(|(gap, _)| *gap <= self.tolerance)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, i)| i)
                    .ok_or_else(|| format!("no solved camera at {t} s"))
            }
        }
    }

    /// `Ok(None)` for a pick that belongs to another capture.
    pub fn sight(&self, p: &Pick) -> Result<Option<Sighting>, String> {
        if let (Some(a), Some(b)) = (&p.capture, &self.capture) {
            if a != b {
                return Ok(None);
            }
        }
        let i = self.find(&p.frame)?;
        let v = self.view(i);
        let (w, h) = (v.lens.width, v.lens.height);
        let (kx, ky) = p.size.map_or((1., 1.), |s| (w / s[0], h / s[1]));
        if (kx / ky - 1.).abs() > 0.005 {
            return Err(format!("pick on frame {} has a different aspect ratio than the camera", v.frame));
        }
        let px = [(p.px[0] + 0.5) * kx - 0.5, (p.px[1] + 0.5) * ky - 0.5];
        if px[0] < -0.5 || px[1] < -0.5 || px[0] > w - 0.5 || px[1] > h - 0.5 {
            return Err(format!("pick on frame {} lies outside the frame", v.frame));
        }
        let ray =
            v.lens.ray(&px).ok_or_else(|| format!("pick on frame {} is outside the lens model", v.frame))?;
        let sigma_px = (p.sigma_px * kx).hypot(v.pose_sigma_px.unwrap_or(self.pose_sigma));
        Ok(Some(Sighting {
            view: i,
            px,
            sigma_px,
            pick_px: p.sigma_px * kx,
            origin: v.center,
            dir: v.to_world(&ray),
            sigma_rad: sigma_px / (v.lens.fx * v.lens.fy).sqrt(),
        }))
    }
}

/// Point closest to a set of rays.
pub(super) fn meet<'s>(rays: impl Iterator<Item = (&'s V3, &'s V3, f64)>) -> Option<V3> {
    let mut a = [0.; 9];
    let mut b = [0.; 3];
    let mut origin: Option<V3> = None;
    for (o, d, w) in rays {
        // Work relative to the first origin to keep the sums well conditioned.
        let base = *origin.get_or_insert(*o);
        let mut m = [w, 0., 0., 0., w, 0., 0., 0., w];
        add_outer(&mut m, d, -w);
        let r = mv3(&m, &sub(o, &base));
        for i in 0..9 {
            a[i] += m[i];
        }
        for i in 0..3 {
            b[i] += r[i];
        }
    }
    let (values, _) = eig3(&a);
    if values[0] <= 1e-12 * values[2] {
        return None;
    }
    let x = solve3(&a, &b)?;
    Some(add(&origin?, &x, 1.))
}

fn meet_sightings(s: &[Sighting]) -> Option<V3> {
    meet(s.iter().map(|s| (&s.origin, &s.dir, 1. / (s.sigma_rad * s.sigma_rad))))
}

struct Normal {
    h: M3,
    g: V3,
    cost: f64,
}

fn normal(index: &Index, s: &[Sighting], x: &V3) -> Option<Normal> {
    let mut n = Normal { h: [0.; 9], g: [0.; 3], cost: 0. };
    for s in s {
        let (px, j) = index.view(s.view).project(x)?;
        for k in 0..2 {
            let w = 1. / s.sigma_px;
            let e = (px[k] - s.px[k]) * w;
            let row = j[k].map(|v| v * w);
            n.cost += e * e;
            add_outer(&mut n.h, &row, 1.);
            for i in 0..3 {
                n.g[i] += row[i] * e;
            }
        }
    }
    Some(n)
}

fn refine(index: &Index, s: &[Sighting], mut x: V3) -> Option<(V3, Normal)> {
    let mut n = normal(index, s, &x)?;
    let mut lambda = 1e-6;
    for _ in 0..50 {
        let mut h = n.h;
        for i in 0..3 {
            h[4 * i] *= 1. + lambda;
        }
        let Some(step) = solve3(&h, &n.g) else { break };
        let next = sub(&x, &step);
        match normal(index, s, &next) {
            Some(m) if m.cost <= n.cost => {
                let done = n.cost - m.cost <= 1e-12 * (1. + n.cost);
                (x, n) = (next, m);
                lambda = (lambda / 10.).max(1e-12);
                if done {
                    break;
                }
            }
            _ => {
                lambda *= 10.;
                if lambda > 1e6 {
                    break;
                }
            }
        }
    }
    Some((x, n))
}

fn miss(index: &Index, s: &Sighting, x: &V3) -> f64 {
    match index.view(s.view).project(x) {
        Some((p, _)) => (p[0] - s.px[0]).hypot(p[1] - s.px[1]) / s.sigma_px,
        None => f64::INFINITY,
    }
}

pub(super) enum Fix {
    Located {
        point: Located,
        miss: f64,
    },
    /// One view, or too little parallax.
    Loose,
    /// The rays do not meet in front of the cameras.
    Diverging,
}

pub(super) fn locate(index: &Index, s: &[Sighting]) -> Fix {
    let dirs: Vec<V3> = spread(s, 100).iter().map(|s| s.dir).collect();
    if s.len() < 2 || widest(&dirs) < MIN_PARALLAX_RAD {
        return Fix::Loose;
    }
    let Some((at, n)) = meet_sightings(s).and_then(|x| refine(index, s, x)) else {
        return Fix::Diverging;
    };
    let Some(cov) = inv3(&n.h) else { return Fix::Loose };
    let range = median(s.iter().map(|s| dist(&s.origin, &at)).collect());
    if eig3(&cov).0[2].sqrt() > 0.5 * range {
        return Fix::Loose;
    }
    Fix::Located { point: Located { at, cov }, miss: (n.cost / s.len() as f64).sqrt() }
}

/// Locates a point, dropping a minority of gross mis-picks when four or more picks allow it.
pub(super) fn locate_robust(index: &Index, s: &[Sighting]) -> (Fix, Vec<Sighting>, Vec<Sighting>) {
    let all = locate(index, s);
    let clean = match &all {
        Fix::Located { point, .. } => s.iter().all(|q| miss(index, q, &point.at) <= PICK_LIMIT),
        Fix::Loose => true,
        Fix::Diverging => false,
    };
    if clean || s.len() < 4 {
        return (all, s.to_vec(), vec![]);
    }
    let mut best: (f64, Vec<bool>) = (f64::INFINITY, vec![]);
    for (i, j) in pairs(s.len()) {
        let Some(x) = meet_sightings(&[s[i], s[j]]) else { continue };
        let misses: Vec<f64> = s.iter().map(|q| miss(index, q, &x)).collect();
        let score: f64 = misses.iter().map(|m| m.min(PICK_LIMIT).powi(2)).sum();
        if score < best.0 {
            best = (score, misses.iter().map(|m| *m <= PICK_LIMIT).collect());
        }
    }
    let kept: Vec<Sighting> = s.iter().zip(&best.1).filter(|(_, k)| **k).map(|(q, _)| *q).collect();
    if kept.len() == s.len() || kept.len() < 3 || (kept.len() as f64) < 0.7 * s.len() as f64 {
        return (all, s.to_vec(), vec![]);
    }
    match locate(index, &kept) {
        fix @ Fix::Located { .. } => {
            let dropped = s.iter().zip(&best.1).filter(|(_, k)| !**k).map(|(q, _)| *q).collect();
            (fix, kept, dropped)
        }
        _ => (all, s.to_vec(), vec![]),
    }
}

fn pairs(n: usize) -> Vec<(usize, usize)> {
    if n * (n - 1) / 2 <= PAIR_TRIALS {
        return (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect();
    }
    let mut rng = Rng::new(n as u64);
    (0..PAIR_TRIALS)
        .map(|_| {
            let i = (rng.next_f64() * n as f64) as usize % n;
            let j = (i + 1 + (rng.next_f64() * (n - 1) as f64) as usize % (n - 1)) % n;
            (i, j)
        })
        .collect()
}

/// Mean viewing direction of some sightings.
pub(super) fn mean_dir(s: &[Sighting]) -> V3 {
    let sum = s.iter().fold([0.; 3], |a, s| add(&a, &s.dir, 1.));
    if dot(&sum, &sum) > 1e-12 {
        unit(&sum)
    } else {
        s.first().map_or([0., 0., 1.], |s| s.dir)
    }
}
