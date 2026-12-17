//! Optimize camera overlap with masks, tracks and projected rims.

use super::{adjust_pose, CarveView, SurfaceCell};
use crate::auto_types::{CameraPose, IngestedPacket, SparseModel};
use crate::geom::{add, dot, lm_small, sub, unit, V2, V3};
use crate::scheduler::prelude::*;
use std::collections::HashMap;

struct CoarseProjection {
    first: V2,
    step: f64,
    width: usize,
    height: usize,
    mask: Vec<bool>,
}

impl CoarseProjection {
    fn new(view: &CarveView<'_>) -> Self {
        let [w, h] = view.outline.extent();
        let step = w.max(h) / 57.0;
        let width = (w / step).ceil() as usize + 12;
        let height = (h / step).ceil() as usize + 12;
        let first = view.outline.min.map(|v| v as f64 - step * 6.0);
        let mask = (0..width * height)
            .map(|i| {
                let u = first[0] + (i % width) as f64 * step;
                let v = first[1] + (i / width) as f64 * step;
                view.mask.is_foreground(u.round() as i64, v.round() as i64)
            })
            .collect();
        Self { first, step, width, height, mask }
    }

    fn iou(&self, pose: &CameraPose, points: &[V3], diameter: f64) -> f64 {
        let mut projected = vec![false; self.mask.len()];
        for point in points {
            let Some(q) = pose.project(point) else {
                continue;
            };
            let [x, y] = std::array::from_fn(|k| (q[k] - self.first[k]) / self.step);
            let depth = pose.to_camera(point)[2];
            let radius = (diameter * pose.focal / depth / self.step * 0.56).clamp(0.7, 3.2);
            for v in ((y - radius).ceil().max(0.0) as usize)
                ..=((y + radius).floor().min((self.height - 1) as f64) as usize)
            {
                for u in ((x - radius).ceil().max(0.0) as usize)
                    ..=((x + radius).floor().min((self.width - 1) as f64) as usize)
                {
                    if (u as f64 - x).powi(2) + (v as f64 - y).powi(2) <= radius * radius {
                        projected[v * self.width + u] = true;
                    }
                }
            }
        }
        let (intersection, union) = projected
            .iter()
            .zip(&self.mask)
            .fold((0, 0), |(i, u), (&a, &b)| (i + usize::from(a && b), u + usize::from(a || b)));
        intersection as f64 / union.max(1) as f64
    }
}

pub(super) fn foreground_tracks(
    model: &SparseModel,
    packet: &IngestedPacket,
    bases: &[CameraPose],
) -> Vec<V3> {
    let verified: HashMap<_, _> = bases.iter().filter(|p| p.registered).map(|p| (p.frame_idx, p)).collect();
    model
        .tracks
        .iter()
        .filter(|t| {
            t.reproj_err_px <= 2.5
                && t.xyz.iter().all(|x| x.is_finite())
                && t.obs
                    .iter()
                    .filter(|(i, _)| {
                        let Some(pose) = verified.get(i) else {
                            return false;
                        };
                        let Some(mask) = packet.masks.get(*i).and_then(Option::as_ref) else {
                            return false;
                        };
                        pose.project(&t.xyz)
                            .is_some_and(|[x, y]| mask.is_foreground(x.round() as i64, y.round() as i64))
                    })
                    .take(2)
                    .count()
                    == 2
        })
        .map(|t| t.xyz)
        .take(384)
        .collect()
}

pub(super) fn refine_overlap(
    views: &mut [CarveView<'_>],
    fixed: &[bool],
    tracks: &[V3],
    center: V3,
    radius: f64,
    cautious: bool,
) {
    let resolution = 37usize;
    let step = radius * 2.0 / resolution as f64;
    let origin = center.map(|v| v - radius);
    let size = resolution * resolution * resolution;
    let positions: Vec<_> = (0..size)
        .into_par_iter()
        .filter_map(|i| {
            let point = [
                origin[0] + (i % resolution) as f64 * step,
                origin[1] + (i / resolution % resolution) as f64 * step,
                origin[2] + (i / resolution / resolution) as f64 * step,
            ];
            let mut failures = 0;
            let mut boundary = false;
            for view in views.iter() {
                let d = view.distance(&point);
                failures += usize::from(d < -0.43 * step);
                if failures > (views.len() / 12).max(1) {
                    return None;
                }
                boundary |= d < 0.8 * step;
            }
            boundary.then_some(point)
        })
        .collect();
    if positions.len() < 60 {
        return;
    }
    views.par_iter_mut().zip(fixed.par_iter()).for_each(|(view, &fixed)| {
        if fixed {
            return;
        }
        let projection = CoarseProjection::new(view);
        let score = |pose: &CameraPose| {
            let alignment = tracks
                .iter()
                .map(|point| {
                    pose.project(point)
                        .map_or(1.0, |[u, v]| (-view.field.at(u, v) / projection.step).clamp(0.0, 1.0))
                })
                .sum::<f64>()
                / tracks.len().max(1) as f64;
            projection.iou(pose, &positions, step) - 0.22 * alignment
        };
        let mut best = view.pose.clone();
        let first = score(&best);
        if first >= 0.965 {
            return;
        }
        let mut best_score = first;
        for axis in 0..6 {
            for sign in [-1.0, 1.0] {
                let mut delta = [0.0; 6];
                let scale = if cautious { 0.0018 } else { 0.004 };
                delta[axis] =
                    sign * scale * if axis < 3 { 1.0 } else { view.pose.to_camera(&center)[2] * 0.6 };
                let pose = adjust_pose(&view.pose, &delta);
                let candidate = score(&pose);
                if candidate > best_score + 0.0025 {
                    best = pose;
                    best_score = candidate;
                }
            }
        }
        view.pose = best;
    });
}

pub(super) fn refine_rims(views: &mut [CarveView<'_>], locked: &[bool], surface: &[SurfaceCell]) -> bool {
    let stride = (surface.len() / 60_000).max(1);
    let samples: Vec<_> = surface.iter().step_by(stride).collect();
    let moved: usize = views
        .par_iter_mut()
        .zip(locked.par_iter())
        .map(|(view, &locked)| {
            if locked {
                return 0;
            }
            let base = view.pose.clone();
            let eye = base.center();
            let mut rim: Vec<V3> = samples
                .iter()
                .filter(|c| dot(&c.normal, &unit(&sub(&c.xyz, &eye))).abs() < 0.12)
                .filter(|c| base.project(&c.xyz).is_some_and(|[u, v]| view.field.at(u, v).abs() < 6.0))
                .map(|c| c.xyz)
                .collect();
            if rim.len() < 40 {
                return 0;
            }
            let keep = (rim.len() / 500).max(1);
            rim = rim.into_iter().step_by(keep).collect();
            let middle = rim.iter().fold([0.0; 3], |a, p| add(&a, p, 1.0 / rim.len() as f64));
            let depth = base.to_camera(&middle)[2].max(1e-9);
            let [w, h] = view.outline.extent();
            let reach = 0.5 * w.max(h);
            let units = [
                1.0 / base.focal,
                1.0 / base.focal,
                1.0 / base.focal,
                depth / base.focal,
                depth / base.focal,
                depth / reach,
            ];
            let tolerance = view.tolerance;
            let field = &view.field;
            let residual = |x: &[f64]| {
                let delta: Vec<_> = x.iter().zip(units).map(|(a, b)| a * b).collect();
                let pose = adjust_pose(&base, &delta);
                let mut r: Vec<_> = rim
                    .iter()
                    .map(|p| {
                        let e = pose.project(p).map_or(-12.0, |[u, v]| field.at(u, v) + tolerance);
                        e / (1.0 + (e / 3.0).abs()).sqrt()
                    })
                    .collect();
                r.extend(x.iter().map(|v| 0.3 * v));
                r
            };
            let start: f64 = residual(&[0.0; 6]).iter().map(|v| v * v).sum();
            let (x, cost) = lm_small(&[0.0; 6], &residual, 15);
            if !(cost).lt(&(start * 0.98)) || x.iter().any(|v| !v.is_finite() || v.abs() > 25.0) {
                return 0;
            }
            let delta: Vec<_> = x.iter().zip(units).map(|(a, b)| a * b).collect();
            view.pose = adjust_pose(&base, &delta);
            1
        })
        .sum();
    moved > 0
}
