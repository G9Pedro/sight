use crate::auto_types::{
    CameraPose, DenseCloud, DensePoint, FeatureSet, IngestedPacket, MaskImage, SparseModel,
    VisualHull,
};
use crate::geom::{
    add, cross, dot, lm_small, mul3, mv3, norm, rodrigues, row, sub, tr3, unit, M3, V2, V3,
};
use crate::image::{load, Img};
use crate::linalg::solve_small;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

const SUPPORT_DIRECTIONS: usize = 32;
const GRID: usize = 256;
const CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];
const EDGES: [(usize, usize); 12] = [
    (0, 1),
    (0, 2),
    (0, 4),
    (1, 3),
    (1, 5),
    (2, 3),
    (2, 6),
    (3, 7),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
];

fn percentile(values: &mut [f64], fraction: f64) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * fraction).round() as usize]
}

fn turn(a: V2, b: V2, c: V2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn convex_hull(mut points: Vec<V2>) -> Vec<V2> {
    points.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let mut hull = Vec::new();
    for dir in 0..2 {
        let start = hull.len();
        for j in 0..points.len() {
            let p = points[if dir == 0 { j } else { points.len() - 1 - j }];
            while hull.len() >= start + 2
                && turn(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

fn support(points: &[V2], dir: V2) -> f64 {
    points
        .iter()
        .map(|p| p[0] * dir[0] + p[1] * dir[1])
        .fold(f64::NEG_INFINITY, f64::max)
}

fn camera_ray(pose: &CameraPose, p: V2) -> V3 {
    let target = [(p[0] - pose.cx) / pose.focal, (p[1] - pose.cy) / pose.focal];
    let mut u = target;
    for _ in 0..6 {
        let d = pose.distort_normalized(u[0], u[1]);
        u = std::array::from_fn(|k| u[k] + target[k] - d[k]);
    }
    [u[0], u[1], 1.0]
}

fn camera_from_center(base: &CameraPose, center: V3, target: V3, roll: f64) -> CameraPose {
    let fwd = unit(&sub(&target, &center));
    let right = unit(&cross(&fwd, &[0.0, 1.0, 0.0]));
    let down = cross(&fwd, &right);
    let r = std::array::from_fn(|k| [right, down, fwd][k / 3][k % 3]);
    let mut pose = base.clone();
    pose.r_w2c = mul3(&rodrigues(&[0.0, 0.0, roll]), &r);
    pose.t_w2c = mv3(&pose.r_w2c, &center).map(|v| -v);
    pose.registered = true;
    pose
}

struct Outline {
    frame: usize,
    polygon: Vec<V2>,
    upper: Vec<V2>,
    centroid: V2,
    min: [usize; 2],
    max: [usize; 2],
    area: usize,
}

impl Outline {
    fn new(frame: usize, mask: &MaskImage) -> Option<Self> {
        let w = mask.width as usize;
        let h = mask.height as usize;
        if w < 3 || h < 3 || mask.foreground.len() != w * h {
            return None;
        }
        let mut outline = Vec::new();
        let mut upper = vec![h; w];
        let mut min = [w, h];
        let mut max = [0, 0];
        let mut sum = [0, 0];
        let mut area = 0;
        for (y, scan) in mask.foreground.chunks_exact(w).enumerate() {
            let mut left = w;
            let mut right = 0;
            for (x, &value) in scan.iter().enumerate() {
                if value != 0 {
                    area += 1;
                    sum[0] += x;
                    sum[1] += y;
                    left = left.min(x);
                    right = x;
                    upper[x] = upper[x].min(y);
                }
            }
            if left <= right {
                outline.push([left as f64 - 0.5, y as f64]);
                outline.push([right as f64 + 0.5, y as f64]);
                min = [min[0].min(left), min[1].min(y)];
                max = [max[0].max(right), y];
            }
        }
        if area < 24 {
            return None;
        }
        let step = ((max[0] - min[0]) / 90).max(1);
        let upper = (min[0]..=max[0])
            .step_by(step)
            .filter(|&x| upper[x] < h)
            .map(|x| [x as f64, upper[x] as f64 - 0.5])
            .collect();
        let centroid = sum.map(|v| v as f64 / area as f64);
        Some(Self {
            frame,
            polygon: convex_hull(outline),
            upper,
            centroid,
            min,
            max,
            area,
        })
    }

    fn extent(&self) -> V2 {
        std::array::from_fn(|i| (self.max[i] - self.min[i] + 1) as f64)
    }

    fn directions() -> [V2; SUPPORT_DIRECTIONS] {
        std::array::from_fn(|k| {
            let (s, c) = (k as f64 * TAU / SUPPORT_DIRECTIONS as f64).sin_cos();
            [c, s]
        })
    }

    fn quadrilateral(&self) -> Option<[V2; 4]> {
        let mut v = self.polygon.clone();
        while v.len() > 4 {
            let k = (0..v.len()).min_by(|&i, &j| {
                let area =
                    |k| turn(v[(k + v.len() - 1) % v.len()], v[k], v[(k + 1) % v.len()]).abs();
                area(i).total_cmp(&area(j))
            })?;
            v.remove(k);
        }
        if v.len() != 4 {
            return None;
        }
        v.sort_unstable_by(|a, b| a[1].total_cmp(&b[1]));
        v[..2].sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
        v[2..].sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
        Some([v[0], v[1], v[3], v[2]])
    }
}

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
        (
            [p[0], p[1], p[2].exp()],
            [sin_roll * cos_pitch, -cos_roll * cos_pitch, -sin_pitch],
        )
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
    (error.is_finite() && center_camera[2] > 2.0).then_some(Circle {
        center_camera,
        axis_camera,
        error,
    })
}

fn ring_phase(outlines: &[Outline]) -> Vec<f64> {
    let first = outlines.first().unwrap().frame;
    let last = outlines.last().unwrap().frame;
    let length = (last - first + 1) as f64;
    outlines
        .iter()
        .map(|o| (o.frame - first) as f64 * TAU / length)
        .collect()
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
            let rolls: Vec<_> = fits[section.clone()]
                .iter()
                .map(|c| c.axis_camera[0].atan2(-c.axis_camera[1]))
                .collect();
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
            let mut pose =
                camera_from_center(base, [r * sin, pitch.sin(), r * cos], [0.0; 3], roll);
            pose.t_w2c = c.center_camera;
            pose
        })
        .collect()
}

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

fn adjust_pose(base: &CameraPose, x: &[f64]) -> CameraPose {
    let mut pose = base.clone();
    pose.r_w2c = mul3(&rodrigues(&[x[0], x[1], x[2]]), &base.r_w2c);
    pose.t_w2c = std::array::from_fn(|k| base.t_w2c[k] + x[k + 3]);
    pose
}

fn fit_prism(
    base: &CameraPose,
    outline: &Outline,
    radius: V3,
    iterations: usize,
) -> (CameraPose, f64) {
    let directions = Outline::directions();
    let observed = directions.map(|dir| support(&outline.polygon, dir));
    let vertices =
        CORNERS.map(|c| std::array::from_fn(|k| if c[k] == 0 { -radius[k] } else { radius[k] }));
    let solve = |p: &[f64]| {
        let pose = adjust_pose(base, p);
        let projected: Vec<_> = vertices
            .iter()
            .filter_map(|xyz| pose.project(xyz))
            .collect();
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
    (
        adjust_pose(base, &p),
        (score / SUPPORT_DIRECTIONS as f64).sqrt(),
    )
}

fn prism_poses(bases: &[CameraPose], outlines: &[Outline]) -> Option<(Vec<CameraPose>, V3)> {
    let fits: Vec<_> = outlines
        .iter()
        .zip(bases)
        .map(|(o, p)| homography_pose(o, p))
        .collect();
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
        .zip(outlines)
        .zip(bases)
        .map(|((fit, outline), base)| {
            let [w, h] = outline.extent();
            let depth = 2.0 * base.focal / h.max(w);
            let centered = [
                (outline.centroid[0] - base.cx) * depth / base.focal,
                (outline.centroid[1] - base.cy) * depth / base.focal,
                depth,
            ];
            let init = fit
                .filter(|(p, _)| (2.0..40.0).contains(&p.t_w2c[2]))
                .map(|(p, _)| p);
            prism_hypotheses(base, outline, radius, init, centered)
        })
        .collect();
    let choice = choose_sequence(&hypotheses);
    let fitted: Vec<_> = hypotheses
        .into_iter()
        .zip(choice)
        .map(|(mut options, k)| options.swap_remove(k))
        .collect();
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
    dot(&unit(&a.center()), &unit(&b.center()))
        .clamp(-1.0, 1.0)
        .acos()
}

fn prism_hypotheses(
    base: &CameraPose,
    outline: &Outline,
    radius: V3,
    init: Option<CameraPose>,
    centered: V3,
) -> Vec<(CameraPose, f64)> {
    let mut found: Vec<_> = init
        .iter()
        .map(|p| fit_prism(p, outline, radius, 36))
        .collect();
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
            BOX_SYMMETRIES
                .iter()
                .any(|s| rotation_gap(&other.r_w2c, &mul3(&pose.r_w2c, s)) < 0.08)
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
    let best: Vec<_> = hypotheses
        .iter()
        .map(|h| h.iter().map(|o| o.1).fold(f64::INFINITY, f64::min))
        .collect();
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
    let mut k = (0..cost.len())
        .min_by(|&a, &b| cost[a].total_cmp(&cost[b]))
        .unwrap_or(0);
    let mut choice = vec![0; n];
    for i in (0..n).rev() {
        choice[i] = k;
        if i > 0 {
            k = back[i][k];
        }
    }
    choice
}
fn template(packet: &IngestedPacket, model: &SparseModel, frame: usize) -> Option<CameraPose> {
    let existing = model.poses.iter().find(|p| p.frame_idx == frame);
    if existing.is_some_and(|p| p.registered && p.focal > 0.0) {
        return existing.cloned();
    }
    let mut pose = existing.cloned().unwrap_or_else(|| CameraPose {
        frame_idx: frame,
        id: packet.frames[frame].id.clone(),
        ..CameraPose::default()
    });
    if let Some(i) = &packet.intrinsics {
        pose.focal = i.focal;
        pose.cx = i.cx;
        pose.cy = i.cy;
        pose.k1 = i.k1;
        pose.k2 = i.k2;
        pose.p1 = i.p1;
        pose.p2 = i.p2;
    }
    (pose.focal.is_finite() && pose.focal > 0.0).then_some(pose)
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
            let distance = if scaled {
                (median * base.focal / w.max(h)).clamp(0.92, 1.08)
            } else {
                1.0
            };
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
    let mut layouts: Vec<_> = [
        0.0, 0.08, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0, 1.25, -0.15, -0.32, -0.53, -0.75,
    ]
    .into_iter()
    .map(|e| (vec![e; n], phase.clone()))
    .collect();
    let breaks = arc_breaks(outlines);
    if breaks.is_empty() {
        return layouts;
    }
    let edges: Vec<_> = std::iter::once(0)
        .chain(breaks)
        .chain(std::iter::once(n))
        .collect();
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
        let chosen: Vec<f64> = (0..4)
            .filter(|k| mask >> k & 1 == 1)
            .map(|k| levels[k])
            .collect();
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

struct Frontier {
    rays: Vec<V3>,
    middle: V3,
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

fn tangent_error(a: &CameraPose, b: &CameraPose, p: &Frontier, q: &Frontier) -> Option<f64> {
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

fn angle_pairs(count: usize, i: usize) -> Vec<usize> {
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
        vec![
            m[0][0] + m[1][1] + m[2][2],
            m[1][2] - m[2][1],
            m[2][0] - m[0][2],
            m[0][1] - m[1][0],
        ],
        vec![
            m[1][2] - m[2][1],
            m[0][0] - m[1][1] - m[2][2],
            m[0][1] + m[1][0],
            m[2][0] + m[0][2],
        ],
        vec![
            m[2][0] - m[0][2],
            m[0][1] + m[1][0],
            -m[0][0] + m[1][1] - m[2][2],
            m[1][2] + m[2][1],
        ],
        vec![
            m[0][1] - m[1][0],
            m[2][0] + m[0][2],
            m[1][2] + m[2][1],
            -m[0][0] - m[1][1] + m[2][2],
        ],
    ];
    let (values, vectors) = crate::linalg::sym_eig(&n4);
    let q = vectors.last()?;
    if !(spread > 1e-12) || !values.iter().all(|v| v.is_finite()) {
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
    let scale = from
        .iter()
        .zip(to)
        .map(|(x, y)| dot(&sub(y, &my), &mv3(&r, &sub(x, &mx))))
        .sum::<f64>()
        / spread;
    let shift = add(&my, &mv3(&r, &mx), -scale);
    (scale.is_finite() && scale > 1e-9).then_some((r, scale, shift))
}

fn align_initial(poses: &mut [CameraPose], bases: &[CameraPose]) {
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
        let scale = if ratios.is_empty() {
            1.0
        } else {
            percentile(&mut ratios, 0.5)
        };
        (
            rotation,
            scale,
            add(&reference, &mv3(&rotation, &origin), -scale),
        )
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

fn refine_tangencies(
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
    let pairs: Vec<_> = (0..poses.len())
        .map(|i| angle_pairs(poses.len(), i))
        .collect();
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
                        loss += tangent_error(pose, &poses[j], &frontiers[i], &frontiers[j])
                            .unwrap_or(0.045);
                    }
                    let modulus = norm(&sub(&pose.center(), &initial[i].center())) / length;
                    let angle = pose
                        .r_w2c
                        .iter()
                        .zip(initial[i].r_w2c)
                        .map(|(x, y)| (x - y).powi(2))
                        .sum::<f64>();
                    loss / pairs[i].len().max(1) as f64
                        + weight * (modulus * modulus + angle).sqrt()
                };
                let mut best = current.clone();
                let mut best_loss = score(current);
                for axis in 0..6 {
                    for sign in [-1.0, 1.0] {
                        let mut delta = [0.0; 6];
                        delta[axis] = sign
                            * if axis < 3 {
                                angular_step
                            } else {
                                translation_step
                            };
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

fn initial_poses(outlines: &[Outline], bases: &[CameraPose]) -> (Vec<CameraPose>, bool) {
    if let Some((mut poses, _)) = prism_poses(bases, outlines) {
        align_initial(&mut poses, bases);
        return (poses, true);
    }
    let fits: Option<Vec<_>> = outlines
        .par_iter()
        .zip(bases)
        .map(|(o, p)| fit_rim(o, p))
        .collect();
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
                        tangent_error(&poses[i], &poses[j], &frontiers[i], &frontiers[j])
                            .unwrap_or(0.045),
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

struct MaskField {
    first: [i32; 2],
    size: [usize; 2],
    distance: Vec<i16>,
}

impl MaskField {
    fn new(mask: &MaskImage, outline: &Outline, repair: bool, thin_margin: f64) -> Self {
        let padding = 9;
        let first = outline.min.map(|v| v as i32 - padding);
        let size =
            std::array::from_fn(|k| outline.max[k] - outline.min[k] + 1 + 2 * padding as usize);
        let [w, h] = size;
        let mut bits: Vec<_> = (0..w * h)
            .map(|i| {
                mask.is_foreground(
                    i as i64 % w as i64 + first[0] as i64,
                    i as i64 / w as i64 + first[1] as i64,
                )
            })
            .collect();
        if repair {
            let mut seen = vec![false; bits.len()];
            let mut component = Vec::new();
            for i in 0..bits.len() {
                if bits[i] || seen[i] {
                    continue;
                }
                component.clear();
                component.push(i);
                seen[i] = true;
                let mut cursor = 0;
                while cursor < component.len() {
                    let p = component[cursor];
                    let x = p % w;
                    let y = p / w;
                    for q in [
                        (x > 0).then(|| p - 1),
                        (x + 1 < w).then(|| p + 1),
                        (y > 0).then(|| p - w),
                        (y + 1 < h).then(|| p + w),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if !bits[q] && !seen[q] {
                            seen[q] = true;
                            component.push(q);
                        }
                    }
                    cursor += 1;
                }
                if component.len() <= 36 {
                    for &p in &component {
                        bits[p] = true;
                    }
                }
            }
        }
        let mut distance = vec![16000_i16; bits.len()];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                if [i - 1, i + 1, i - w, i + w]
                    .iter()
                    .any(|&k| bits[k] != bits[i])
                {
                    distance[i] = 4;
                }
            }
        }
        for y in 1..h {
            for x in 0..w {
                let i = y * w + x;
                let mut d = distance[i].min(distance[i - w] + 8);
                if x > 0 {
                    d = d.min(distance[i - 1] + 8).min(distance[i - w - 1] + 11);
                }
                if x + 1 < w {
                    d = d.min(distance[i - w + 1] + 11);
                }
                distance[i] = d;
            }
        }
        for y in (0..h - 1).rev() {
            for x in (0..w).rev() {
                let i = y * w + x;
                let mut d = distance[i].min(distance[i + w] + 8);
                if x + 1 < w {
                    d = d.min(distance[i + 1] + 8).min(distance[i + w + 1] + 11);
                }
                if x > 0 {
                    d = d.min(distance[i + w - 1] + 11);
                }
                distance[i] = d;
            }
        }
        for (d, b) in distance.iter_mut().zip(bits) {
            if !b {
                *d = -*d;
            }
        }
        if thin_margin > 0.0 {
            let reach = 5;
            let mut rows = vec![0_i16; distance.len()];
            for y in 0..h {
                for x in 0..w {
                    rows[y * w + x] = (x.saturating_sub(reach)..=(x + reach).min(w - 1))
                        .map(|k| distance[y * w + k].max(0))
                        .max()
                        .unwrap_or(0);
                }
            }
            let add = (thin_margin * 8.0).round() as i16;
            for y in 0..h {
                for x in 0..w {
                    let thickest = (y.saturating_sub(reach)..=(y + reach).min(h - 1))
                        .map(|k| rows[k * w + x])
                        .max()
                        .unwrap_or(0);
                    if thickest > 0 && thickest < 24 {
                        distance[y * w + x] += add;
                    }
                }
            }
        }
        Self {
            first,
            size,
            distance,
        }
    }

    fn at(&self, u: f64, v: f64) -> f64 {
        let [w, h] = self.size;
        let u = u - self.first[0] as f64;
        let v = v - self.first[1] as f64;
        if !(u >= 0.0 && v >= 0.0 && u < (w - 1) as f64 && v < (h - 1) as f64) {
            let x = (-u).max(u - (w - 1) as f64).max(0.0);
            let y = (-v).max(v - (h - 1) as f64).max(0.0);
            return -7.0 - x.hypot(y);
        }
        let x = u as usize;
        let y = v as usize;
        let i = y * w + x;
        let a = u - x as f64;
        let b = v - y as f64;
        let value = |i| f64::from(self.distance[i]);
        let top = value(i) + a * (value(i + 1) - value(i));
        let bottom = value(i + w) + a * (value(i + w + 1) - value(i + w));
        (top + b * (bottom - top)) * 0.125
    }
}

struct CarveView<'a> {
    pose: CameraPose,
    outline: &'a Outline,
    mask: &'a MaskImage,
    field: MaskField,
    tolerance: f64,
}

impl CarveView<'_> {
    fn distance(&self, point: &V3) -> f64 {
        let p = self.pose.to_camera(point);
        if p[2] <= 1e-6 {
            return -1e6;
        }
        let inv_z = 1.0 / p[2];
        let (x, y) = if self.pose.k1 == 0.0
            && self.pose.k2 == 0.0
            && self.pose.p1 == 0.0
            && self.pose.p2 == 0.0
        {
            (p[0] * inv_z, p[1] * inv_z)
        } else {
            let [dx, dy] = self.pose.distort_normalized(p[0] * inv_z, p[1] * inv_z);
            (dx, dy)
        };
        let signed = self.field.at(
            self.pose.cx + self.pose.focal * x,
            self.pose.cy + self.pose.focal * y,
        );
        (signed + self.tolerance) * p[2] / self.pose.focal
    }
}

fn reconstruction_bounds(views: &[CarveView<'_>]) -> Option<(V3, f64)> {
    let mut system = vec![vec![0.0; 3]; 3];
    let mut rhs = vec![0.0; 3];
    for view in views {
        let pose = &view.pose;
        let c = pose.center();
        let d = unit(&mv3(
            &tr3(&pose.r_w2c),
            &camera_ray(pose, view.outline.centroid),
        ));
        for i in 0..3 {
            for j in 0..3 {
                let p = f64::from(u8::from(i == j)) - d[i] * d[j];
                system[i][j] += p;
                rhs[i] += p * c[j];
            }
        }
    }
    let c = solve_small(&system, &rhs)?;
    let center = [c[0], c[1], c[2]];
    let mut samples: Vec<_> = views
        .iter()
        .filter_map(|view| {
            let z = view.pose.to_camera(&center)[2];
            let [w, h] = view.outline.extent();
            (z > 1e-8).then_some(z * w.max(h) / (2.0 * view.pose.focal))
        })
        .collect();
    if samples.len() < 2 {
        return None;
    }
    let radius = percentile(&mut samples, 0.80);
    (radius.is_finite() && radius > 1e-9).then_some((center, radius * 1.48))
}
struct Carver<'a> {
    views: &'a [CarveView<'a>],
    origin: V3,
    step: f64,
    votes: usize,
}

impl Carver<'_> {
    fn world(&self, grid: [usize; 3]) -> V3 {
        std::array::from_fn(|k| self.origin[k] + grid[k] as f64 * self.step)
    }

    fn field(&self, point: &V3) -> f64 {
        let mut nearest = [f64::INFINITY; 6];
        for view in self.views {
            let distance = view.distance(point);
            if distance >= nearest[self.votes] {
                continue;
            }
            let slot = nearest[..self.votes].partition_point(|&v| v <= distance);
            nearest.copy_within(slot..self.votes, slot + 1);
            nearest[slot] = distance;
        }
        nearest[self.votes]
    }

    fn mixed(&self, point: &V3, radius: f64) -> bool {
        let mut outside = 0;
        let mut uncertain = 0;
        for view in self.views {
            let d = view.distance(point);
            if d < -radius {
                outside += 1;
                if outside > self.votes {
                    return false;
                }
            }
            uncertain += usize::from(d <= radius);
        }
        uncertain > self.votes
    }

    fn tighten(&self, center: V3, radius: f64) -> (V3, f64) {
        let resolution = 64;
        let spacing = 2.0 * radius / resolution as f64;
        let reach = 1.6 * spacing;
        let occupied: Vec<_> = (0..resolution * resolution * resolution)
            .into_par_iter()
            .filter_map(|i| {
                let coord = [
                    i % resolution,
                    i / resolution % resolution,
                    i / resolution / resolution,
                ];
                let point =
                    std::array::from_fn(|k| self.origin[k] + (coord[k] as f64 + 0.5) * spacing);
                let mut outside = 0;
                for view in self.views {
                    outside += usize::from(view.distance(&point) < -reach);
                    if outside > self.votes {
                        return None;
                    }
                }
                Some(point)
            })
            .collect();
        if occupied.len() < 8 {
            return (center, radius);
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for point in occupied {
            for k in 0..3 {
                lo[k] = lo[k].min(point[k]);
                hi[k] = hi[k].max(point[k]);
            }
        }
        let extent = sub(&hi, &lo).into_iter().fold(0.0, f64::max) * 0.5 + 0.85 * spacing;
        let middle = std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5);
        if extent < radius && self.covers(middle, extent) {
            (middle, extent)
        } else {
            (center, radius)
        }
    }

    fn covers(&self, center: V3, radius: f64) -> bool {
        let clipped = self
            .views
            .iter()
            .filter(|view| {
                let mut lo = [f64::INFINITY; 2];
                let mut hi = [f64::NEG_INFINITY; 2];
                for corner in CORNERS {
                    let point = std::array::from_fn(|k| {
                        center[k] + if corner[k] == 0 { -radius } else { radius }
                    });
                    let Some(q) = view.pose.project(&point) else {
                        return true;
                    };
                    for k in 0..2 {
                        lo[k] = lo[k].min(q[k]);
                        hi[k] = hi[k].max(q[k]);
                    }
                }
                (0..2).any(|k| {
                    lo[k] > view.outline.min[k] as f64 - 1.0
                        || hi[k] < view.outline.max[k] as f64 + 1.0
                })
            })
            .count();
        clipped <= self.votes
    }
}

#[derive(Clone, Copy)]
struct SurfaceCell {
    grid: [usize; 3],
    xyz: V3,
    normal: V3,
    inside: u8,
}

fn corner_index(grid: [usize; 3]) -> u32 {
    (grid[0] + (GRID + 1) * (grid[1] + (GRID + 1) * grid[2])) as u32
}

fn surface_cell(
    carver: &Carver<'_>,
    grid: [usize; 3],
    block_origin: [usize; 3],
    block_stride: usize,
    samples: &mut [f64],
    bisect: usize,
) -> Option<SurfaceCell> {
    let corners = CORNERS.map(|s| std::array::from_fn(|k| grid[k] + s[k]));
    let world = corners.map(|q| carver.world(q));
    let values = std::array::from_fn::<_, 8, _>(|i| {
        let lx = corners[i][0] - block_origin[0];
        let ly = corners[i][1] - block_origin[1];
        let lz = corners[i][2] - block_origin[2];
        let idx = lx + block_stride * (ly + block_stride * lz);
        let v = samples[idx];
        if v.is_nan() {
            let f = carver.field(&world[i]);
            samples[idx] = f;
            f
        } else {
            v
        }
    });
    let inside = values
        .iter()
        .enumerate()
        .fold(0u8, |flags, (i, &v)| flags | (u8::from(v >= 0.0) << i));
    if inside == 0 || inside == 255 {
        return None;
    }
    let mut sum = [0.0; 3];
    let mut count = 0;
    for (a, b) in EDGES {
        if (values[a] >= 0.0) == (values[b] >= 0.0) {
            continue;
        }
        let axis = (a ^ b).trailing_zeros() as usize;
        let mut lo = 0.0;
        let mut hi = 1.0;
        let mut v0 = values[a];
        let mut v1 = values[b];
        let mut hit = world[a];
        for _ in 0..bisect {
            let t = (lo + hi) * 0.5;
            hit[axis] = world[a][axis] + carver.step * t;
            let value = carver.field(&hit);
            if (value >= 0.0) == (v0 >= 0.0) {
                lo = t;
                v0 = value;
            } else {
                hi = t;
                v1 = value;
            }
        }
        let t = lo + (hi - lo) * v0 / (v0 - v1);
        hit[axis] = world[a][axis] + carver.step * t;
        sum = add(&sum, &hit, 1.0);
        count += 1;
    }
    let xyz = sum.map(|v| v / f64::from(count));
    let outward = std::array::from_fn(|k| {
        let bit = 1 << k;
        (0..8)
            .filter(|i| i & bit == 0)
            .map(|i| values[i] - values[i | bit])
            .sum()
    });
    Some(SurfaceCell {
        grid,
        xyz,
        normal: unit(&outward),
        inside,
    })
}

fn refine_octree(
    carver: &Carver<'_>,
    grid: [usize; 3],
    step: usize,
    block_origin: [usize; 3],
    block_stride: usize,
    samples: &mut [f64],
    bisect: usize,
    surface: &mut Vec<SurfaceCell>,
) {
    if step == 1 {
        if let Some(cell) = surface_cell(carver, grid, block_origin, block_stride, samples, bisect) {
            surface.push(cell);
        }
        return;
    }
    let half = step / 2;
    let center = carver.world(grid.map(|p| p + half));
    if !carver.mixed(&center, 2.45 * half as f64 * carver.step) {
        return;
    }
    for s in CORNERS {
        let child = std::array::from_fn(|k| grid[k] + s[k] * half);
        refine_octree(
            carver,
            child,
            half,
            block_origin,
            block_stride,
            samples,
            bisect,
            surface,
        );
    }
}

fn surface_faces(surface: &[SurfaceCell]) -> Vec<[u32; 3]> {
    let indices: HashMap<_, _> = surface
        .iter()
        .enumerate()
        .map(|(i, c)| (corner_index(c.grid), i as u32))
        .collect();
    let mut faces = Vec::with_capacity(surface.len() * 2);
    for (i, cell) in surface.iter().enumerate() {
        for axis in 0..3 {
            let inside = cell.inside & 1 != 0;
            if inside == (cell.inside & (1 << (1 << axis)) != 0) {
                continue;
            }
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            let mut p = cell.grid;
            if p[a] == 0 || p[b] == 0 {
                continue;
            }
            p[a] -= 1;
            let ia = indices.get(&corner_index(p));
            p[b] -= 1;
            let iab = indices.get(&corner_index(p));
            p[a] += 1;
            let ib = indices.get(&corner_index(p));
            if let (Some(&a), Some(&ab), Some(&b)) = (ia, iab, ib) {
                let i = i as u32;
                if inside {
                    faces.extend([[i, a, ab], [i, ab, b]]);
                } else {
                    faces.extend([[i, ab, a], [i, b, ab]]);
                }
            }
        }
    }
    faces
}

fn raster_triangle(raster: &mut [bool], w: usize, h: usize, p: [V2; 3]) {
    let min_x = p
        .iter()
        .map(|point| point[0])
        .fold(f64::INFINITY, f64::min)
        .ceil()
        .max(0.0) as usize;
    let min_y = p
        .iter()
        .map(|point| point[1])
        .fold(f64::INFINITY, f64::min)
        .ceil()
        .max(0.0) as usize;
    let max_x = p
        .iter()
        .map(|point| point[0])
        .fold(f64::NEG_INFINITY, f64::max)
        .floor()
        .min((w - 1) as f64);
    let max_y = p
        .iter()
        .map(|point| point[1])
        .fold(f64::NEG_INFINITY, f64::max)
        .floor()
        .min((h - 1) as f64);
    if (min_x as f64) > max_x || (min_y as f64) > max_y {
        return;
    }
    let sign = turn(p[0], p[1], p[2]).signum();
    for y in min_y..=max_y as usize {
        for x in min_x..=max_x as usize {
            let index = y * w + x;
            if raster[index] {
                continue;
            }
            let q = [x as f64, y as f64];
            if sign * turn(p[0], p[1], q) >= -1e-10
                && sign * turn(p[1], p[2], q) >= -1e-10
                && sign * turn(p[2], p[0], q) >= -1e-10
            {
                raster[index] = true;
            }
        }
    }
}

fn audit(views: &[CarveView<'_>], surface: &[SurfaceCell], center: V3) -> (f64, usize) {
    let stride = (surface.len() / 4000).max(1);
    let samples: Vec<_> = surface.iter().step_by(stride).collect();
    let needed = (views.len() * 4).div_ceil(5);
    let supported = samples
        .par_iter()
        .filter(|cell| {
            views
                .iter()
                .filter(|view| {
                    view.pose
                        .project(&cell.xyz)
                        .is_some_and(|[u, v]| view.field.at(u, v) + view.tolerance >= -1.0)
                })
                .count()
                >= needed
        })
        .count();
    let framed = views
        .iter()
        .filter(|view| {
            view.pose.project(&center).is_some_and(|[u, v]| {
                u >= 0.0
                    && v >= 0.0
                    && u < f64::from(view.mask.width)
                    && v < f64::from(view.mask.height)
            })
        })
        .count();
    (supported as f64 / samples.len().max(1) as f64, framed)
}

fn measured_iou(view: &CarveView<'_>, surface: &[SurfaceCell], faces: &[[u32; 3]]) -> (f64, f64) {
    let skip = if view.mask.width.max(view.mask.height) > 700 {
        2
    } else {
        1
    };
    let w = (view.mask.width as usize).div_ceil(skip);
    let h = (view.mask.height as usize).div_ceil(skip);
    let pixels: Vec<_> = surface
        .iter()
        .map(|c| {
            view.pose
                .project(&c.xyz)
                .map(|p| p.map(|v| v / skip as f64))
        })
        .collect();
    let mut raster = vec![false; w * h];
    for &[a, b, c] in faces {
        if let (Some(a), Some(b), Some(c)) =
            (pixels[a as usize], pixels[b as usize], pixels[c as usize])
        {
            raster_triangle(&mut raster, w, h, [a, b, c]);
        }
    }
    let mut raw = [0_usize; 2];
    let mut repaired = [0_usize; 2];
    for (i, predicted) in raster.into_iter().enumerate() {
        let x = (i % w) * skip;
        let y = (i / w) * skip;
        let observed = view.mask.is_foreground(x as i64, y as i64);
        raw[0] += usize::from(predicted && observed);
        raw[1] += usize::from(predicted || observed);
        let filled = view.field.at(x as f64, y as f64) >= 0.0;
        repaired[0] += usize::from(predicted && filled);
        repaired[1] += usize::from(predicted || filled);
    }
    (
        raw[0] as f64 / raw[1].max(1) as f64,
        repaired[0] as f64 / repaired[1].max(1) as f64,
    )
}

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
        Self {
            first,
            step,
            width,
            height,
            mask,
        }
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
            .fold((0, 0), |(i, u), (&a, &b)| {
                (i + usize::from(a && b), u + usize::from(a || b))
            });
        intersection as f64 / union.max(1) as f64
    }
}

fn foreground_tracks(
    model: &SparseModel,
    packet: &IngestedPacket,
    bases: &[CameraPose],
) -> Vec<V3> {
    let verified: HashMap<_, _> = bases
        .iter()
        .filter(|p| p.registered)
        .map(|p| (p.frame_idx, p))
        .collect();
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
                        pose.project(&t.xyz).is_some_and(|[x, y]| {
                            mask.is_foreground(x.round() as i64, y.round() as i64)
                        })
                    })
                    .take(2)
                    .count()
                    == 2
        })
        .map(|t| t.xyz)
        .take(384)
        .collect()
}

fn refine_overlap(
    views: &mut [CarveView<'_>],
    fixed: &[bool],
    tracks: &[V3],
    center: V3,
    radius: f64,
    cautious: bool,
) {
    let resolution = 37;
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
    views.par_iter_mut().zip(fixed).for_each(|(view, &fixed)| {
        if fixed {
            return;
        }
        let projection = CoarseProjection::new(view);
        let score = |pose: &CameraPose| {
            let alignment = tracks
                .iter()
                .map(|point| {
                    pose.project(point).map_or(1.0, |[u, v]| {
                        (-view.field.at(u, v) / projection.step).clamp(0.0, 1.0)
                    })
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
                delta[axis] = sign
                    * scale
                    * if axis < 3 {
                        1.0
                    } else {
                        view.pose.to_camera(&center)[2] * 0.6
                    };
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

fn surface_cloud(
    packet: &IngestedPacket,
    views: &[CarveView<'_>],
    surface: &[SurfaceCell],
    faces: Vec<[u32; 3]>,
    size: f64,
) -> DenseCloud {
    let count = views.len().min(12);
    let images: Vec<(&CarveView<'_>, V3, Img)> = (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let view = &views[i * (views.len() - 1) / (count - 1)];
            let img = load(packet.frames[view.pose.frame_idx].path.to_str()?).ok()?;
            Some((view, view.pose.center(), img))
        })
        .collect();
    let points = surface
        .par_iter()
        .map(|c| {
            let mut color = [160; 3];
            let mut best = -1.0;
            for (view, center, image) in &images {
                let look = sub(center, &c.xyz);
                let front = dot(&c.normal, &unit(&look));
                if front > best {
                    if let Some([u, v]) = view.pose.project(&c.xyz) {
                        if view.mask.is_foreground(u.round() as i64, v.round() as i64) {
                            color = image.sample(u, v);
                            best = front;
                        }
                    }
                }
            }
            DensePoint {
                xyz: c.xyz.map(|v| v as f32),
                normal: c.normal.map(|v| v as f32),
                rgb: color,
                sigma_m: size as f32,
            }
        })
        .collect();
    DenseCloud {
        points,
        faces,
        kind: "dense MVS".into(),
    }
}

fn fuse(dense: &DenseCloud, hull: &mut DenseCloud, carver: &Carver<'_>) {
    let mut occupied = std::collections::HashSet::new();
    for point in &dense.points {
        let xyz = point.xyz.map(f64::from);
        if !xyz.iter().all(|v| v.is_finite()) || !point.sigma_m.is_finite() || point.sigma_m < 0.0 {
            continue;
        }
        let clearance = carver.field(&xyz);
        if clearance < (2.0 * carver.step).max(f64::from(point.sigma_m) * 1.25)
            || !carver.views.iter().all(|v| {
                v.pose
                    .project(&xyz)
                    .is_some_and(|[u, p]| v.mask.is_foreground(u.round() as i64, p.round() as i64))
            })
        {
            continue;
        }
        let key = xyz.map(|x| (x / carver.step).floor() as i64);
        if occupied.insert(key) {
            hull.points.push(*point);
        }
    }
}

fn carve_grid(
    views: &[CarveView<'_>],
    center: V3,
    radius: f64,
    votes: usize,
    grid_size: usize,
    bisect: usize,
) -> (V3, f64, Vec<SurfaceCell>) {
    let mut carver = Carver {
        views,
        origin: center.map(|v| v - radius),
        step: radius * 2.0 / grid_size as f64,
        votes,
    };
    let (carve_center, carve_radius) = carver.tighten(center, radius);
    carver.origin = carve_center.map(|v| v - carve_radius);
    carver.step = carve_radius * 2.0 / grid_size as f64;
    let initial = 16;
    let step = grid_size / initial;
    let stride = step + 1;
    let cache_len = stride * stride * stride;
    let surface = (0..initial * initial * initial)
        .into_par_iter()
        .flat_map_iter(|i| {
            let grid = [
                i % initial * step,
                i / initial % initial * step,
                i / initial / initial * step,
            ];
            let block_center = carver.world(grid.map(|p| p + step / 2));
            if !carver.mixed(&block_center, 2.45 * (step / 2) as f64 * carver.step) {
                return Vec::new();
            }
            let mut surface = Vec::new();
            let mut samples = vec![f64::NAN; cache_len];
            refine_octree(
                &carver,
                grid,
                step,
                grid,
                stride,
                &mut samples,
                bisect,
                &mut surface,
            );
            surface
        })
        .collect();
    (carver.origin, carver.step, surface)
}

fn refine_rims(views: &mut [CarveView<'_>], locked: &[bool], surface: &[SurfaceCell]) -> bool {
    let stride = (surface.len() / 60_000).max(1);
    let samples: Vec<_> = surface.iter().step_by(stride).collect();
    let moved: usize = views
        .par_iter_mut()
        .zip(locked)
        .map(|(view, &locked)| {
            if locked {
                return 0;
            }
            let base = view.pose.clone();
            let eye = base.center();
            let mut rim: Vec<V3> = samples
                .iter()
                .filter(|c| dot(&c.normal, &unit(&sub(&c.xyz, &eye))).abs() < 0.12)
                .filter(|c| {
                    base.project(&c.xyz)
                        .is_some_and(|[u, v]| view.field.at(u, v).abs() < 6.0)
                })
                .map(|c| c.xyz)
                .collect();
            if rim.len() < 40 {
                return 0;
            }
            let keep = (rim.len() / 500).max(1);
            rim = rim.into_iter().step_by(keep).collect();
            let middle = rim
                .iter()
                .fold([0.0; 3], |a, p| add(&a, p, 1.0 / rim.len() as f64));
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
                        let e = pose
                            .project(p)
                            .map_or(-12.0, |[u, v]| field.at(u, v) + tolerance);
                        e / (1.0 + (e / 3.0).abs()).sqrt()
                    })
                    .collect();
                r.extend(x.iter().map(|v| 0.3 * v));
                r
            };
            let start: f64 = residual(&[0.0; 6]).iter().map(|v| v * v).sum();
            let (x, cost) = lm_small(&[0.0; 6], &residual, 15);
            if !(cost < start * 0.98) || x.iter().any(|v| !v.is_finite() || v.abs() > 25.0) {
                return 0;
            }
            let delta: Vec<_> = x.iter().zip(units).map(|(a, b)| a * b).collect();
            view.pose = adjust_pose(&base, &delta);
            1
        })
        .sum();
    moved > 0
}

pub fn solve_silhouette_poses_and_hull(
    packet: &IngestedPacket,
    model: &mut SparseModel,
    dense: Option<&DenseCloud>,
) -> Result<Option<VisualHull>, String> {
    solve_silhouette_poses_and_hull_with_features(packet, model, dense, None)
}

pub fn solve_silhouette_poses_and_hull_with_features(
    packet: &IngestedPacket,
    model: &mut SparseModel,
    dense: Option<&DenseCloud>,
    pre_features: Option<&[FeatureSet]>,
) -> Result<Option<VisualHull>, String> {
    let (outlines, bases): (Vec<_>, Vec<_>) = (0..packet.frames.len())
        .into_par_iter()
        .filter_map(|frame| {
            let mask = packet.masks.get(frame)?.as_ref()?;
            Some((Outline::new(frame, mask)?, template(packet, model, frame)?))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .unzip();
    if outlines.len() < 2 {
        return Ok(None);
    }
    let registered = bases.iter().filter(|p| p.registered).count();
    let recover = registered < outlines.len();
    let (mut poses, cautious) = if recover {
        initial_poses(&outlines, &bases)
    } else {
        (bases.clone(), false)
    };
    if recover {
        refine_tangencies(&mut poses, &bases, &outlines, cautious);
    }
    let mut views: Vec<_> = poses
        .into_par_iter()
        .zip(&outlines)
        .filter_map(|(pose, outline)| {
            if !pose.registered {
                return None;
            }
            let mask = packet.masks[outline.frame].as_ref()?;
            let field = MaskField::new(mask, outline, cautious, 0.8);
            let tolerance = if cautious { 1.0 } else { 0.25 };
            Some(CarveView {
                pose,
                outline,
                mask,
                field,
                tolerance,
            })
        })
        .collect();
    if views.len() < 2 {
        return Ok(None);
    }
    let Some((center, radius)) = reconstruction_bounds(&views) else {
        return Ok(None);
    };
    if recover {
        let fixed: Vec<_> = bases.iter().map(|p| p.registered).collect();
        let tracks = foreground_tracks(model, packet, &bases);
        refine_overlap(&mut views, &fixed, &tracks, center, radius, cautious);
    }
    let mut order = Vec::with_capacity(views.len());
    while !views.is_empty() {
        let index = if order.is_empty() {
            0
        } else {
            let previous: &CarveView<'_> = order.last().unwrap();
            let axis = row(&previous.pose.r_w2c, 2);
            views
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    dot(&axis, &row(&a.pose.r_w2c, 2))
                        .abs()
                        .total_cmp(&dot(&axis, &row(&b.pose.r_w2c, 2)).abs())
                })
                .unwrap()
                .0
        };
        order.push(views.swap_remove(index));
    }
    let mut views = order;
    let votes = if views.len() >= 9 {
        (views.len() / if cautious { 27 } else { 35 }).clamp(1, 5)
    } else {
        0
    };
    let mut final_votes = votes;
    if recover {
        let mut preview = carve_grid(&views, center, radius, votes, 128, 1);
        let locked: Vec<_> = views
            .iter()
            .map(|v| {
                bases
                    .iter()
                    .any(|b| b.registered && b.frame_idx == v.pose.frame_idx)
            })
            .collect();
        refine_rims(&mut views, &locked, &preview.2);
        preview = carve_grid(&views, center, radius, votes, GRID, 0);
        let surface_pts: Vec<(V3, V3)> = preview.2.iter().map(|c| (c.xyz, c.normal)).collect();
        let mut pose_vec: Vec<CameraPose> = views.iter().map(|v| v.pose.clone()).collect();
        let orig_tol = if cautious { 1.0 } else { 0.25 };
        let rc_tol = if cautious { 0.45 } else { 0.25 };
        let mut rc_call = 0usize;
        let refined = {
            let mut recarve_fn = |updated: &[CameraPose]| -> Vec<(V3, V3)> {
                for (v, p) in views.iter_mut().zip(updated) {
                    v.pose = p.clone();
                    v.tolerance = rc_tol;
                }
                let (g, b) = if rc_call == 0 { (128, 1) } else { (GRID, 0) };
                rc_call += 1;
                carve_grid(&views, center, radius, votes, g, b)
                    .2
                    .iter()
                    .map(|c| (c.xyz, c.normal))
                    .collect()
            };
            crate::photo::refine_silhouette_poses_with_recarve(
                packet,
                &mut pose_vec,
                &locked,
                &surface_pts,
                pre_features,
                Some(&mut recarve_fn),
                &mut model.notes,
            )
        };
        if refined {
            let final_tol = if cautious { 0.20 } else { 0.05 };
            for (v, p) in views.iter_mut().zip(pose_vec) {
                v.pose = p;
                v.tolerance = final_tol;
            }
            final_votes = if cautious {
                votes.min(2)
            } else {
                votes.min(1)
            };
        } else {
            for v in &mut views {
                v.tolerance = orig_tol;
            }
        }
    }
    let carved = carve_grid(&views, center, radius, final_votes, GRID, 2);
    let (origin_grid, size, surface) = carved;
    let carver = Carver {
        views: &views,
        origin: origin_grid,
        step: size,
        votes: final_votes,
    };
    if surface.is_empty() {
        return Ok(None);
    }
    let faces = surface_faces(&surface);
    let per_view: Vec<_> = views
        .par_iter()
        .map(|v| measured_iou(v, &surface, &faces))
        .collect();
    let (supported, framed) = audit(&views, &surface, center);
    if framed * 2 < views.len() {
        return Ok(None);
    }
    model.notes.push(format!(
        "hull audit: {:.1}% of sampled vertices project into the foreground of at least 80% of {} views; hull center inside {}/{} view frustums; silhouette IoU {:.4} raw, {:.4} against hole-repaired masks",
        100.0 * supported,
        views.len(),
        framed,
        views.len(),
        per_view.iter().map(|v| v.0).sum::<f64>() / views.len() as f64,
        per_view.iter().map(|v| v.1).sum::<f64>() / views.len() as f64,
    ));
    let per_view: Vec<_> = per_view.into_iter().map(|v| v.0).collect();
    let silhouette_iou = per_view.iter().sum::<f64>() / views.len() as f64;
    let mut cloud = surface_cloud(packet, &views, &surface, faces, size);
    if let Some(dense) = dense {
        if registered > 0 {
            fuse(dense, &mut cloud, &carver);
        }
    }
    let (origin, scale) = if model.registered_count() == 0 {
        let origin = views
            .iter()
            .min_by_key(|v| v.pose.frame_idx)
            .unwrap()
            .pose
            .center();
        let mut distances: Vec<_> = views
            .iter()
            .map(|v| norm(&sub(&v.pose.center(), &center)))
            .collect();
        (origin, 1.0 / percentile(&mut distances, 0.5).max(1e-9))
    } else {
        ([0.0; 3], 1.0)
    };
    for view in views {
        let mut pose = view.pose;
        if !pose.cov_center.iter().any(|&v| v != 0.0) {
            let u = size * 2.0;
            pose.cov_center = [u * u, 0.0, 0.0, 0.0, u * u, 0.0, 0.0, 0.0, u * u];
        }
        let c = sub(&pose.center(), &origin).map(|v| v * scale);
        pose.t_w2c = mv3(&pose.r_w2c, &c).map(|v| -v);
        pose.cov_center = pose.cov_center.map(|v| v * scale * scale);
        if let Some(old) = model
            .poses
            .iter_mut()
            .find(|p| p.frame_idx == pose.frame_idx)
        {
            if !old.registered {
                *old = pose;
            }
        } else {
            model.poses.push(pose);
        }
    }
    model.poses.sort_unstable_by_key(|v| v.frame_idx);
    if scale != 1.0 || origin != [0.0; 3] {
        for point in &mut cloud.points {
            point.xyz =
                std::array::from_fn(|k| ((f64::from(point.xyz[k]) - origin[k]) * scale) as f32);
            point.sigma_m *= scale as f32;
        }
    }
    Ok(Some(VisualHull {
        cloud,
        silhouette_iou,
        voxel_size_m: size * scale,
    }))
}
