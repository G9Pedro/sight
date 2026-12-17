//! Initialize camera poses from circular rims or multi-ring capture layouts.

use super::prism::prism_poses;
use super::tangency::{align_initial, angle_pairs, tangent_error, Frontier};
use super::{camera_from_center, camera_ray, percentile, Outline};
use crate::auto_types::CameraPose;
use crate::geom::{dot, lm_small, norm, sub, V3};
use crate::scheduler::prelude::*;
use std::f64::consts::TAU;

#[derive(Clone, Copy)]
struct Circle {
    center_camera: V3,
    axis_camera: V3,
    error: f64,
}

fn fit_rim(outline: &Outline, pose: &CameraPose) -> Option<Circle> {
    if outline.upper.len() < 16 {
        return None;
    }
    let [w, h] = outline.extent();
    let center_x = (outline.min[0] + outline.max[0]) as f64 * 0.5;
    let radius = w * 0.5;
    let samples: Vec<_> = outline
        .upper
        .iter()
        .filter(|p| (p[0] - center_x).abs() < radius * 0.96)
        .map(|&p| camera_ray(pose, p))
        .collect();
    if samples.len() < 12 {
        return None;
    }
    let start_pitch = (h / w * 0.80).clamp(0.10, 0.98).asin();
    let distance = pose.focal / radius;
    let start = [
        (center_x - pose.cx) / radius,
        (outline.min[1] as f64 + h * 0.43 - pose.cy) / radius,
        distance.ln(),
        start_pitch,
        0.0,
    ];
    let params = |p: &[f64]| {
        let (sin_pitch, cos_pitch) = p[3].sin_cos();
        let (sin_roll, cos_roll) = p[4].sin_cos();
        ([p[0], p[1], p[2].exp()], [sin_roll * cos_pitch, -cos_roll * cos_pitch, -sin_pitch])
    };
    let residual = |p: &[f64]| {
        let (c, n) = params(p);
        let dist = dot(&c, &n);
        let mut values: Vec<f64> = samples
            .iter()
            .map(|ray| {
                let denom = dot(ray, &n);
                let z = dist / denom.min(-0.02);
                let pt = ray.map(|v| v * z);
                let error = (norm(&sub(&pt, &c)) - 1.0) * pose.focal / c[2].max(0.1);
                error / (1.0 + (error / 12.0).abs()).sqrt()
            })
            .collect();
        values.extend([
            4.0 * (p[3] - start_pitch),
            3.0 * p[4],
            8.0 * (p[2] - start[2]),
            500.0 * (p[3] - p[3].clamp(0.06, 1.48)),
            200.0 * (p[4] - p[4].clamp(-0.8, 0.8)),
        ]);
        values
    };
    let (p, cost) = lm_small(&start, &residual, 36);
    let (center_camera, axis_camera) = params(&p);
    let error = (cost / samples.len() as f64).sqrt();
    (error.is_finite() && center_camera[2] > 2.0).then_some(Circle { center_camera, axis_camera, error })
}

fn ring_phase(outlines: &[Outline]) -> Vec<f64> {
    let (Some(first), Some(last)) = (outlines.first(), outlines.last()) else {
        return Vec::new();
    };
    let (first, last) = (first.frame, last.frame);
    let length = (last - first + 1) as f64;
    outlines.iter().map(|o| (o.frame - first) as f64 * TAU / length).collect()
}

fn circle_poses(bases: &[CameraPose], outlines: &[Outline], fits: &[Circle]) -> Vec<CameraPose> {
    let mut phase = ring_phase(outlines);
    let pitches: Vec<_> = fits.iter().map(|c| (-c.axis_camera[2]).asin()).collect();
    let mut groups = vec![0];
    for i in 1..pitches.len() {
        if pitches[i - 1] - pitches[i] > 0.30 && i - groups[groups.len() - 1] >= 4 {
            groups.push(i);
        }
    }
    if groups.len() >= 4 && pitches.len() - groups[groups.len() - 1] >= 4 {
        let count = groups.len();
        groups.push(pitches.len());
        for (group, range) in groups.windows(2).enumerate() {
            let section = range[0]..range[1];
            let rolls: Vec<_> =
                fits[section.clone()].iter().map(|c| c.axis_camera[0].atan2(-c.axis_camera[1])).collect();
            let mean_roll = rolls.iter().sum::<f64>() / rolls.len() as f64;
            for (i, roll) in section.zip(rolls) {
                phase[i] = group as f64 * TAU / count as f64 + 1.10 * (roll - mean_roll);
            }
        }
    }
    bases
        .iter()
        .zip(fits)
        .zip(phase)
        .map(|((base, c), az)| {
            let pitch = (-c.axis_camera[2]).asin();
            let roll = c.axis_camera[0].atan2(-c.axis_camera[1]);
            let (sin, cos) = az.sin_cos();
            let r = pitch.cos();
            let mut pose = camera_from_center(base, [r * sin, pitch.sin(), r * cos], [0.0; 3], roll);
            pose.t_w2c = c.center_camera;
            pose
        })
        .collect()
}

fn ring_poses(
    bases: &[CameraPose],
    outlines: &[Outline],
    elevations: &[f64],
    phases: &[f64],
    scaled: bool,
) -> Vec<CameraPose> {
    let mut sizes: Vec<_> = outlines
        .iter()
        .zip(bases)
        .map(|(o, p)| {
            let [w, h] = o.extent();
            w.max(h) / p.focal
        })
        .collect();
    let median = percentile(&mut sizes, 0.5);
    bases
        .iter()
        .zip(outlines)
        .zip(elevations.iter().zip(phases))
        .map(|((base, outline), (&elevation, &phase))| {
            let (sin, cos) = phase.sin_cos();
            let [w, h] = outline.extent();
            let distance = if scaled { (median * base.focal / w.max(h)).clamp(0.92, 1.08) } else { 1.0 };
            let radius = elevation.cos() * distance;
            let mut pose = camera_from_center(
                base,
                [radius * sin, distance * elevation.sin(), radius * cos],
                [0.0; 3],
                0.0,
            );
            let ray = camera_ray(base, outline.centroid);
            pose.t_w2c[0] = ray[0] * distance;
            pose.t_w2c[1] = ray[1] * distance;
            pose
        })
        .collect()
}

fn arc_breaks(outlines: &[Outline]) -> Vec<usize> {
    let jumps: Vec<f64> = outlines
        .windows(2)
        .map(|pair| {
            let [a, b] = [&pair[0], &pair[1]];
            let size = a.extent()[0].max(a.extent()[1]).max(1.0);
            let shift = (b.centroid[0] - a.centroid[0]).hypot(b.centroid[1] - a.centroid[1]) / size;
            let grow = (b.extent()[0].max(b.extent()[1]) / size).ln().abs();
            let fill = (b.area as f64 / a.area.max(1) as f64).ln().abs();
            shift + grow + 0.5 * fill
        })
        .collect();
    if jumps.len() < 8 {
        return vec![];
    }
    let mut sorted = jumps.clone();
    let threshold = (5.0 * percentile(&mut sorted, 0.5)).max(0.25);
    let mut order: Vec<_> = (0..jumps.len()).filter(|&i| jumps[i] > threshold).collect();
    order.sort_unstable_by(|&a, &b| jumps[b].total_cmp(&jumps[a]));
    let mut breaks: Vec<usize> = Vec::new();
    for i in order {
        let start = i + 1;
        let fits = std::iter::once(0)
            .chain(breaks.iter().copied())
            .chain(std::iter::once(outlines.len()))
            .all(|edge| start.abs_diff(edge) >= 4);
        if fits && breaks.len() < 3 {
            breaks.push(start);
        }
    }
    breaks.sort_unstable();
    breaks
}

fn ring_layouts(outlines: &[Outline]) -> Vec<(Vec<f64>, Vec<f64>)> {
    let n = outlines.len();
    let phase = ring_phase(outlines);
    let mut layouts: Vec<_> =
        [0.0, 0.08, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0, 1.25, -0.15, -0.32, -0.53, -0.75]
            .into_iter()
            .map(|e| (vec![e; n], phase.clone()))
            .collect();
    let breaks = arc_breaks(outlines);
    if breaks.is_empty() {
        return layouts;
    }
    let edges: Vec<_> = std::iter::once(0).chain(breaks).chain(std::iter::once(n)).collect();
    let rings = edges.len() - 1;
    let mut phases = vec![0.0; n];
    for range in edges.windows(2) {
        for (i, p) in (range[0]..range[1]).zip(ring_phase(&outlines[range[0]..range[1]])) {
            phases[i] = p;
        }
    }
    let levels = [0.22, 0.42, 0.65, 0.9];
    for mask in 0_u32..16 {
        if mask.count_ones() as usize != rings {
            continue;
        }
        let chosen: Vec<f64> = (0..4).filter(|k| mask >> k & 1 == 1).map(|k| levels[k]).collect();
        for descending in [false, true] {
            let mut elevations = vec![0.0; n];
            for (r, range) in edges.windows(2).enumerate() {
                let level = chosen[if descending { rings - 1 - r } else { r }];
                elevations[range[0]..range[1]].fill(level);
            }
            layouts.push((elevations, phases.clone()));
        }
    }
    layouts
}

pub(super) fn initial_poses(outlines: &[Outline], bases: &[CameraPose]) -> (Vec<CameraPose>, bool) {
    if let Some((mut poses, _)) = prism_poses(bases, outlines) {
        align_initial(&mut poses, bases);
        return (poses, true);
    }
    let fits: Option<Vec<_>> =
        outlines.par_iter().zip(bases.par_iter()).map(|(o, p)| fit_rim(o, p)).collect();
    if let Some(fits) = fits {
        let mut error: Vec<_> = fits.iter().map(|f| f.error).collect();
        let mut elevation: Vec<_> = fits.iter().map(|f| -f.axis_camera[2]).collect();
        let mut widths: Vec<_> = outlines.iter().map(|o| o.extent()[0]).collect();
        if percentile(&mut error, 0.78) < 2.0
            && percentile(&mut elevation, 0.88) - percentile(&mut elevation, 0.12) > 0.22
            && percentile(&mut widths, 0.87) < 1.20 * percentile(&mut widths, 0.12)
        {
            let mut poses = circle_poses(bases, outlines, &fits);
            align_initial(&mut poses, bases);
            return (poses, true);
        }
    }
    let frontiers: Vec<_> = bases
        .iter()
        .zip(outlines)
        .map(|(p, o)| Frontier {
            rays: o.polygon.iter().map(|&q| camera_ray(p, q)).collect(),
            middle: camera_ray(p, o.centroid),
        })
        .collect();
    let scored: Vec<_> = ring_layouts(outlines)
        .into_iter()
        .flat_map(|layout| [(layout.clone(), false), (layout, true)])
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|((elevations, phases), scaled)| {
            let poses = ring_poses(bases, outlines, &elevations, &phases, scaled);
            let mut errors = Vec::new();
            for i in 0..poses.len() {
                for j in angle_pairs(poses.len(), i) {
                    errors.push(
                        tangent_error(&poses[i], &poses[j], &frontiers[i], &frontiers[j]).unwrap_or(0.045),
                    );
                }
            }
            let tilt = elevations.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
            (errors, tilt + f64::from(u8::from(scaled)) * 1e-9, poses)
        })
        .collect();
    let Some(best) = scored
        .iter()
        .min_by(|a, b| a.0.iter().sum::<f64>().total_cmp(&b.0.iter().sum::<f64>()))
        .map(|s| s.0.clone())
    else {
        return (bases.to_vec(), false);
    };
    let Some((_, _, mut best)) = scored
        .into_iter()
        .filter(|s| {
            let count = best.len().max(1) as f64;
            let gaps: Vec<_> = s.0.iter().zip(&best).map(|(a, b)| a - b).collect();
            let mean = gaps.iter().sum::<f64>() / count;
            let spread = (gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / count).sqrt();
            let level = best.iter().sum::<f64>() / count;
            mean <= (2.0 * spread / count.sqrt()).max(0.25 * level) + 1e-12
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
    else {
        return (bases.to_vec(), false);
    };
    align_initial(&mut best, bases);
    (best, false)
}
