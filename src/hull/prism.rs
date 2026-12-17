//! Fit projected rectangular outlines and resolve box symmetries across views.

use super::outline::support;
use super::{adjust_pose, camera_from_center, camera_ray, percentile, Outline, CORNERS, SUPPORT_DIRECTIONS};
use crate::auto_types::CameraPose;
use crate::geom::{add, cross, dot, lm_small, mul3, norm, row, unit, V3};
use crate::linalg::solve_small;
use crate::scheduler::prelude::*;
use std::f64::consts::PI;

fn homography_pose(outline: &Outline, base: &CameraPose) -> Option<(CameraPose, f64)> {
    let quad = outline.quadrilateral()?;
    let local = [[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]];
    let mut rows = Vec::new();
    let mut rhs = Vec::new();
    for (&[x, y], p) in local.iter().zip(quad) {
        let [u, v, _] = camera_ray(base, p);
        rows.push(vec![x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]);
        rows.push(vec![0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]);
        rhs.extend([u, v]);
    }
    let h = solve_small(&rows, &rhs)?;
    let a = [h[0], h[3], h[6]];
    let b = [h[1], h[4], h[7]];
    let scale = norm(&b);
    if scale < 1e-4 {
        return None;
    }
    let x = unit(&a);
    let y = unit(&add(&b, &x, -dot(&b, &x)));
    let z = cross(&x, &y);
    let mut pose = base.clone();
    pose.r_w2c = std::array::from_fn(|k| [x, y, z][k % 3][k / 3]);
    pose.t_w2c = [h[2] / scale, h[5] / scale, 1.0 / scale];
    pose.registered = true;
    Some((pose, norm(&a) / scale))
}

fn fit_prism(base: &CameraPose, outline: &Outline, radius: V3, iterations: usize) -> (CameraPose, f64) {
    let directions = Outline::directions();
    let observed = directions.map(|dir| support(&outline.polygon, dir));
    let vertices = CORNERS.map(|c| std::array::from_fn(|k| if c[k] == 0 { -radius[k] } else { radius[k] }));
    let solve = |p: &[f64]| {
        let pose = adjust_pose(base, p);
        let projected: Vec<_> = vertices.iter().filter_map(|xyz| pose.project(xyz)).collect();
        let mut errors = if projected.len() == 8 {
            directions
                .iter()
                .zip(observed)
                .map(|(&d, actual)| {
                    let e = support(&projected, d) - actual;
                    e / (1.0 + (e / 12.0).abs()).sqrt()
                })
                .collect::<Vec<_>>()
        } else {
            vec![1e4; SUPPORT_DIRECTIONS]
        };
        errors.extend(p.iter().map(|v| v * 2.0));
        errors
    };
    let (p, score) = lm_small(&[0.0; 6], &solve, iterations);
    (adjust_pose(base, &p), (score / SUPPORT_DIRECTIONS as f64).sqrt())
}

pub(super) fn prism_poses(bases: &[CameraPose], outlines: &[Outline]) -> Option<(Vec<CameraPose>, V3)> {
    let fits: Vec<_> = outlines.iter().zip(bases).map(|(o, p)| homography_pose(o, p)).collect();
    let heights: Vec<_> = outlines.iter().map(|o| o.extent()[1]).collect();
    let mut aspect_samples = Vec::new();
    let mut narrowest = 1.0_f64;
    for (o, fit) in outlines.iter().zip(&fits) {
        let Some((pose, aspect)) = fit else { continue };
        let area_ratio = o.area as f64 / o.extent()[1].powi(2);
        let view_axis = row(&pose.r_w2c, 2)[2].abs();
        if view_axis > 0.62 && (0.20..1.40).contains(aspect) {
            aspect_samples.push(*aspect);
        }
        let min_width = (0..64)
            .map(|i| {
                let (s, c) = (i as f64 * PI / 64.0).sin_cos();
                support(&o.polygon, [c, s]) + support(&o.polygon, [-c, -s])
            })
            .fold(f64::INFINITY, f64::min);
        narrowest = narrowest.min(min_width / o.extent()[1]);
        if !area_ratio.is_finite() {
            return None;
        }
    }
    if aspect_samples.len() * 3 < outlines.len()
        || narrowest > 0.17
        || heights.iter().filter(|&&v| v > 60.0).count() * 2 < outlines.len()
    {
        return None;
    }
    let aspect = percentile(&mut aspect_samples, 0.48);
    let radius = [aspect, 1.0, (0.82 * narrowest).clamp(0.012, 0.15)];
    let hypotheses: Vec<_> = fits
        .into_par_iter()
        .zip(outlines.par_iter())
        .zip(bases.par_iter())
        .map(|((fit, outline), base)| {
            let [w, h] = outline.extent();
            let depth = 2.0 * base.focal / h.max(w);
            let centered = [
                (outline.centroid[0] - base.cx) * depth / base.focal,
                (outline.centroid[1] - base.cy) * depth / base.focal,
                depth,
            ];
            let init = fit.filter(|(p, _)| (2.0..40.0).contains(&p.t_w2c[2])).map(|(p, _)| p);
            prism_hypotheses(base, outline, radius, init, centered)
        })
        .collect();
    let choice = choose_sequence(&hypotheses);
    let fitted: Vec<_> =
        hypotheses.into_iter().zip(choice).map(|(mut options, k)| options.swap_remove(k)).collect();
    let mut errors: Vec<_> = fitted.iter().map(|p| p.1).collect();
    if percentile(&mut errors, 0.65) > 4.0 {
        return None;
    }
    Some((fitted.into_iter().map(|(pose, _)| pose).collect(), radius))
}

const BOX_SYMMETRIES: [[f64; 9]; 4] = [
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
    [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
    [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
];

fn rotation_gap(a: &[f64; 9], b: &[f64; 9]) -> f64 {
    let trace: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos()
}

fn direction_gap(a: &CameraPose, b: &CameraPose) -> f64 {
    dot(&unit(&a.center()), &unit(&b.center())).clamp(-1.0, 1.0).acos()
}

fn prism_hypotheses(
    base: &CameraPose,
    outline: &Outline,
    radius: V3,
    init: Option<CameraPose>,
    centered: V3,
) -> Vec<(CameraPose, f64)> {
    let mut found: Vec<_> = init.iter().map(|p| fit_prism(p, outline, radius, 36)).collect();
    for elevation in [0.05_f64, 0.4, 0.75, 1.1, 1.42] {
        for k in 0..5 {
            let (s, c) = (k as f64 * PI / 5.0).sin_cos();
            let direction = [s * elevation.cos(), elevation.sin(), c * elevation.cos()];
            let mut pose = camera_from_center(base, direction, [0.0; 3], 0.0);
            pose.t_w2c = centered;
            found.push(fit_prism(&pose, outline, radius, 34));
        }
    }
    found.retain(|(pose, error)| error.is_finite() && pose.t_w2c[2] > 0.0);
    found.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    let Some(best) = found.first().map(|f| f.1) else {
        return vec![(base.clone(), f64::INFINITY)];
    };
    let mut kept: Vec<(CameraPose, f64)> = Vec::new();
    for (pose, error) in found {
        if error > best * 1.6 + 0.2 || kept.len() >= 4 {
            break;
        }
        let duplicate = kept.iter().any(|(other, _)| {
            BOX_SYMMETRIES.iter().any(|s| rotation_gap(&other.r_w2c, &mul3(&pose.r_w2c, s)) < 0.08)
        });
        if !duplicate {
            kept.push((pose, error));
        }
    }
    kept.iter()
        .flat_map(|(pose, error)| {
            BOX_SYMMETRIES.iter().map(move |s| {
                let mut copy = pose.clone();
                copy.r_w2c = mul3(&pose.r_w2c, s);
                (copy, *error)
            })
        })
        .collect()
}

fn choose_sequence(hypotheses: &[Vec<(CameraPose, f64)>]) -> Vec<usize> {
    let n = hypotheses.len();
    let best: Vec<_> =
        hypotheses.iter().map(|h| h.iter().map(|o| o.1).fold(f64::INFINITY, f64::min)).collect();
    let mut steps: Vec<_> = (1..n)
        .filter_map(|i| {
            let previous = hypotheses[i - 1].first()?;
            hypotheses[i]
                .iter()
                .filter(|o| o.1 <= best[i])
                .map(|o| direction_gap(&previous.0, &o.0))
                .reduce(f64::min)
        })
        .collect();
    let smooth = if steps.is_empty() {
        0.0
    } else {
        0.6 * ((0.6 - percentile(&mut steps, 0.5)) / 0.3).clamp(0.0, 1.0)
    };
    let unary = |i: usize, k: usize| {
        let gap = hypotheses[i][k].1 - best[i];
        if gap.is_finite() {
            gap
        } else {
            0.0
        }
    };
    let mut cost: Vec<f64> = (0..hypotheses[0].len()).map(|k| unary(0, k)).collect();
    let mut back: Vec<Vec<usize>> = vec![vec![]];
    for i in 1..n {
        let mut next = Vec::with_capacity(hypotheses[i].len());
        let mut from = Vec::with_capacity(hypotheses[i].len());
        for (k, (pose, _)) in hypotheses[i].iter().enumerate() {
            let (j, c) = cost
                .iter()
                .enumerate()
                .map(|(j, c)| {
                    let gap = direction_gap(&hypotheses[i - 1][j].0, pose).min(1.0);
                    (j, c + smooth * gap)
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap_or((0, 0.0));
            next.push(c + unary(i, k));
            from.push(j);
        }
        cost = next;
        back.push(from);
    }
    let mut k = (0..cost.len()).min_by(|&a, &b| cost[a].total_cmp(&cost[b])).unwrap_or(0);
    let mut choice = vec![0; n];
    for i in (0..n).rev() {
        choice[i] = k;
        if i > 0 {
            k = back[i][k];
        }
    }
    choice
}
