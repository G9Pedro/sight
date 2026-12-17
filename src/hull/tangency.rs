//! Align silhouette tangencies, preserving registered camera anchors.

use super::{adjust_pose, camera_ray, percentile, Outline};
use crate::auto_types::CameraPose;
use crate::geom::{add, cross, dot, mul3, mv3, norm, sub, tr3, unit, M3, V2, V3};
use crate::scheduler::prelude::*;

pub(super) struct Frontier {
    pub(super) rays: Vec<V3>,
    pub(super) middle: V3,
}

fn tangent_support(frontier: &Frontier, pose: &CameraPose, u: &V3, v: &V3) -> Option<V2> {
    let a = mv3(&pose.r_w2c, u);
    let b = mv3(&pose.r_w2c, v);
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for ray in &frontier.rays {
        let denom = dot(&a, ray);
        if denom < 0.045 {
            return None;
        }
        let x = dot(&b, ray) / denom;
        min = min.min(x);
        max = max.max(x);
    }
    Some([min.atan(), max.atan()])
}

pub(super) fn tangent_error(a: &CameraPose, b: &CameraPose, p: &Frontier, q: &Frontier) -> Option<f64> {
    let baseline = sub(&b.center(), &a.center());
    if norm(&baseline) < 1e-6 {
        return None;
    }
    let baseline = unit(&baseline);
    let x = mv3(&tr3(&a.r_w2c), &p.middle);
    let y = mv3(&tr3(&b.r_w2c), &q.middle);
    let middle = add(&unit(&x), &unit(&y), 1.0);
    let toward = add(&middle, &baseline, -dot(&middle, &baseline));
    if norm(&toward) < 0.7 {
        return None;
    }
    let u = unit(&toward);
    let v = cross(&baseline, &u);
    let p = tangent_support(p, a, &u, &v)?;
    let q = tangent_support(q, b, &u, &v)?;
    let error = (p[0] - q[0]).abs() + (p[1] - q[1]).abs();
    Some(error / (1.0 + error / 0.04).sqrt())
}

pub(super) fn angle_pairs(count: usize, i: usize) -> Vec<usize> {
    let mut near: Vec<_> = [1, 2, 3, count / 7, count / 4]
        .into_iter()
        .filter(|&d| d > 0 && d < count / 2 + 1)
        .flat_map(|d| [(i + d) % count, (i + count - d) % count])
        .filter(|&j| j != i)
        .collect();
    near.sort_unstable();
    near.dedup();
    near
}

fn similarity(from: &[V3], to: &[V3]) -> Option<(M3, f64, V3)> {
    let n = from.len() as f64;
    let mean = |v: &[V3]| v.iter().fold([0.0; 3], |a, p| add(&a, p, 1.0 / n));
    let (mx, my) = (mean(from), mean(to));
    let mut m = [[0.0; 3]; 3];
    let mut spread = 0.0;
    for (x, y) in from.iter().zip(to) {
        let x = sub(x, &mx);
        let y = sub(y, &my);
        spread += dot(&x, &x);
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += x[i] * y[j];
            }
        }
    }
    let n4 = vec![
        vec![m[0][0] + m[1][1] + m[2][2], m[1][2] - m[2][1], m[2][0] - m[0][2], m[0][1] - m[1][0]],
        vec![m[1][2] - m[2][1], m[0][0] - m[1][1] - m[2][2], m[0][1] + m[1][0], m[2][0] + m[0][2]],
        vec![m[2][0] - m[0][2], m[0][1] + m[1][0], -m[0][0] + m[1][1] - m[2][2], m[1][2] + m[2][1]],
        vec![m[0][1] - m[1][0], m[2][0] + m[0][2], m[1][2] + m[2][1], -m[0][0] - m[1][1] + m[2][2]],
    ];
    let (values, vectors) = crate::linalg::sym_eig(&n4);
    let q = vectors.last()?;
    if (spread.is_nan() || spread <= 1e-12) || !values.iter().all(|v| v.is_finite()) {
        return None;
    }
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let r = [
        w * w + x * x - y * y - z * z,
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        w * w - x * x + y * y - z * z,
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        w * w - x * x - y * y + z * z,
    ];
    let scale =
        from.iter().zip(to).map(|(x, y)| dot(&sub(y, &my), &mv3(&r, &sub(x, &mx)))).sum::<f64>() / spread;
    let shift = add(&my, &mv3(&r, &mx), -scale);
    (scale.is_finite() && scale > 1e-9).then_some((r, scale, shift))
}

pub(super) fn align_initial(poses: &mut [CameraPose], bases: &[CameraPose]) {
    let anchors: Vec<_> = (0..poses.len()).filter(|&i| bases[i].registered).collect();
    if anchors.is_empty() {
        return;
    }
    let fitted = (anchors.len() >= 3)
        .then(|| {
            let from: Vec<_> = anchors.iter().map(|&i| poses[i].center()).collect();
            let to: Vec<_> = anchors.iter().map(|&i| bases[i].center()).collect();
            similarity(&from, &to)
        })
        .flatten();
    let (rotation, scale, shift) = fitted.unwrap_or_else(|| {
        let anchor = anchors[0];
        let reference = bases[anchor].center();
        let origin = poses[anchor].center();
        let rotation = mul3(&tr3(&bases[anchor].r_w2c), &poses[anchor].r_w2c);
        let mut ratios: Vec<_> = anchors
            .iter()
            .filter_map(|&i| {
                let length = norm(&sub(&poses[i].center(), &origin));
                (length > 1e-5).then(|| norm(&sub(&bases[i].center(), &reference)) / length)
            })
            .filter(|r| *r > 1e-6 && r.is_finite())
            .collect();
        let scale = if ratios.is_empty() { 1.0 } else { percentile(&mut ratios, 0.5) };
        (rotation, scale, add(&reference, &mv3(&rotation, &origin), -scale))
    });
    for (pose, verified) in poses.iter_mut().zip(bases) {
        if verified.registered {
            *pose = verified.clone();
            continue;
        }
        let position = add(&shift, &mv3(&rotation, &pose.center()), scale);
        pose.r_w2c = mul3(&pose.r_w2c, &tr3(&rotation));
        pose.t_w2c = mv3(&pose.r_w2c, &position).map(|v| -v);
        pose.registered = true;
    }
}

pub(super) fn refine_tangencies(
    poses: &mut Vec<CameraPose>,
    bases: &[CameraPose],
    outlines: &[Outline],
    constrained: bool,
) {
    let frontiers: Vec<_> = poses
        .iter()
        .zip(outlines)
        .map(|(p, o)| Frontier {
            rays: o.polygon.iter().map(|&q| camera_ray(p, q)).collect(),
            middle: camera_ray(p, o.centroid),
        })
        .collect();
    let pairs: Vec<_> = (0..poses.len()).map(|i| angle_pairs(poses.len(), i)).collect();
    let initial = poses.clone();
    for run in 0..5 {
        *poses = (0..poses.len())
            .into_par_iter()
            .map(|i| {
                if bases[i].registered {
                    return poses[i].clone();
                }
                let current = &poses[i];
                let length = current.t_w2c[2].abs().max(0.1);
                let angular_step = if constrained { 0.0025 } else { 0.012 } * 0.72_f64.powi(run);
                let translation_step = 0.50 * length * angular_step;
                let weight = if constrained { 0.38 } else { 0.13 };
                let score = |pose: &CameraPose| {
                    let mut loss = 0.0;
                    for &j in &pairs[i] {
                        loss += tangent_error(pose, &poses[j], &frontiers[i], &frontiers[j]).unwrap_or(0.045);
                    }
                    let modulus = norm(&sub(&pose.center(), &initial[i].center())) / length;
                    let angle =
                        pose.r_w2c.iter().zip(initial[i].r_w2c).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
                    loss / pairs[i].len().max(1) as f64 + weight * (modulus * modulus + angle).sqrt()
                };
                let mut best = current.clone();
                let mut best_loss = score(current);
                for axis in 0..6 {
                    for sign in [-1.0, 1.0] {
                        let mut delta = [0.0; 6];
                        delta[axis] = sign * if axis < 3 { angular_step } else { translation_step };
                        let candidate = adjust_pose(current, &delta);
                        let loss = score(&candidate);
                        if loss < best_loss {
                            best = candidate;
                            best_loss = loss;
                        }
                    }
                }
                best
            })
            .collect();
    }
}
