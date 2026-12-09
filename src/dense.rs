use crate::auto_types::{
    CameraPose, DenseCloud, DensePoint, IngestedPacket, MaskImage, SparseModel,
};
use crate::geom::{dot, mul3, mv3, norm, row, sub, tr3, unit, Rng, V3};
use crate::image::{load, Img};
use rayon::prelude::*;
use std::collections::HashMap;

const PATCH: [(isize, isize); 13] = [
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
];

struct Level {
    width: usize,
    height: usize,
    focal: f32,
    cx: f32,
    cy: f32,
    gray: Vec<f32>,
    valid: Vec<bool>,
}

impl Level {
    fn new(img: &Img, mask: Option<&MaskImage>, pose: &CameraPose, limit: usize) -> Self {
        let shrink = (img.w.max(img.h) as f64 / limit as f64).max(1.0);
        let width = ((img.w - 1) as f64 / shrink).floor() as usize + 1;
        let height = ((img.h - 1) as f64 / shrink).floor() as usize + 1;
        let mut gray = Vec::with_capacity(width * height);
        let mut valid = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let u = (x as f64 * shrink - pose.cx) / pose.focal;
                let v = (y as f64 * shrink - pose.cy) / pose.focal;
                let [a, b] = pose.distort_normalized(u, v);
                let px = pose.cx + pose.focal * a;
                let py = pose.cy + pose.focal * b;
                let in_bounds = px >= 0.0 && py >= 0.0 && px < img.w as f64 && py < img.h as f64;
                valid.push(
                    in_bounds
                        && mask.is_none_or(|m| {
                            let x = px.round() as i64;
                            let y = py.round() as i64;
                            m.is_foreground(x, y)
                        }),
                );
                let mut sum = img.gray(px, py);
                let blur = (shrink - 1.0) * 0.32;
                if blur > 0.0 {
                    for (dx, dy) in [(-blur, -blur), (blur, -blur), (-blur, blur), (blur, blur)] {
                        let sx = px + dx;
                        let sy = py + dy;
                        sum += if mask
                            .is_none_or(|m| m.is_foreground(sx.round() as i64, sy.round() as i64))
                        {
                            img.gray(sx, sy)
                        } else {
                            img.gray(px, py)
                        };
                    }
                    sum *= 0.2;
                }
                gray.push((sum / 255.0) as f32);
            }
        }
        Self {
            width,
            height,
            focal: (pose.focal / shrink) as f32,
            cx: (pose.cx / shrink) as f32,
            cy: (pose.cy / shrink) as f32,
            gray,
            valid,
        }
    }

    fn ray(&self, x: f32, y: f32) -> [f32; 3] {
        [(x - self.cx) / self.focal, (y - self.cy) / self.focal, 1.0]
    }

    fn pixel(&self, ray: [f32; 3]) -> [f32; 2] {
        [
            self.cx + self.focal * ray[0] / ray[2],
            self.cy + self.focal * ray[1] / ray[2],
        ]
    }

    fn index(&self, u: f32, v: f32) -> Option<usize> {
        if !(u >= 0.0 && v >= 0.0 && u < self.width as f32 && v < self.height as f32) {
            return None;
        }
        Some(v as usize * self.width + u as usize)
    }

    fn sample(&self, u: f32, v: f32) -> Option<f32> {
        let i = self.index(u, v)?;
        if i % self.width == self.width - 1 || i / self.width == self.height - 1 {
            return None;
        }
        let j = i + self.width;
        if !(self.valid[i] && self.valid[i + 1] && self.valid[j] && self.valid[j + 1]) {
            return None;
        }
        let x = u.fract();
        let y = v.fract();
        let a = self.gray[i] + x * (self.gray[i + 1] - self.gray[i]);
        let b = self.gray[j] + x * (self.gray[j + 1] - self.gray[j]);
        Some(a + y * (b - a))
    }
}

struct View<'a> {
    pose: &'a CameraPose,
    img: Img,
    levels: [Level; 2],
    center: V3,
}

struct Source {
    index: usize,
    rotation: [f32; 9],
    translation: [f32; 3],
}

#[derive(Clone, Copy)]
struct Plane {
    inverse_depth: f32,
    normal: [f32; 3],
    cost: f32,
}

impl Plane {
    const INVALID: Self = Self {
        inverse_depth: 0.0,
        normal: [0.0, 0.0, 1.0],
        cost: 2.0,
    };

    fn at(self, from: [f32; 3], to: [f32; 3]) -> f32 {
        let denom = dot32(self.normal, from);
        if denom < 0.15 {
            return 0.0;
        }
        self.inverse_depth * dot32(self.normal, to) / denom
    }
}

#[derive(Clone, Copy, Default)]
struct Sample {
    ray: [f32; 3],
    value: f32,
    weight: f32,
}

fn dot32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn rotate(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn patch(level: &Level, x: usize, y: usize) -> ([Sample; PATCH.len()], usize) {
    let mut samples = [Sample::default(); PATCH.len()];
    let mut count = 0;
    let center = level.gray[y * level.width + x];
    for (dx, dy) in PATCH {
        let u = x as isize + dx;
        let v = y as isize + dy;
        let Some(i) = level.index(u as f32, v as f32) else {
            continue;
        };
        if !level.valid[i] {
            continue;
        }
        let value = level.gray[i];
        let contrast = (value - center).abs() * 2.8;
        samples[count] = Sample {
            ray: level.ray(u as f32, v as f32),
            value,
            weight: 1.0 / (1.0 + (dx * dx + dy * dy) as f32 * 0.19 + contrast * contrast),
        };
        count += 1;
    }
    (samples, count)
}

fn score(
    plane: Plane,
    ray: [f32; 3],
    patch: &[Sample],
    sources: &[Source],
    views: &[View<'_>],
    level: usize,
) -> f32 {
    let denominator = dot32(plane.normal, ray);
    if denominator < 0.15 {
        return 2.0;
    }
    let plane_scale = plane.inverse_depth / denominator;
    let mut costs = [2.0; 4];
    let mut count = 0;
    for source in sources {
        let image = &views[source.index].levels[level];
        let displacement = source.translation.map(|v| v * plane_scale);
        let mut warp = source.rotation;
        for k in 0..9 {
            warp[k] += displacement[k / 3] * plane.normal[k % 3];
        }
        let mut moments = [0.0; 6];
        let mut support = 0;
        for sample in patch {
            let q = rotate(&warp, sample.ray);
            if q[2] <= 0.0 {
                continue;
            }
            let [u, v] = image.pixel(q);
            let Some(b) = image.sample(u, v) else {
                continue;
            };
            let a = sample.value;
            let w = sample.weight;
            moments[0] += w;
            moments[1] += w * a;
            moments[2] += w * b;
            moments[3] += w * a * a;
            moments[4] += w * b * b;
            moments[5] += w * a * b;
            support += 1;
        }
        if support < 7 || support * 3 < patch.len() * 2 {
            continue;
        }
        let [w, a, b, aa, bb, ab] = moments;
        let va = aa - a * a / w;
        let vb = bb - b * b / w;
        if va < 0.00025 * w || vb < 0.00025 * w {
            continue;
        }
        let zncc = ((ab - a * b / w) / (va * vb).sqrt()).clamp(-1.0, 1.0);
        costs[count] = 1.0 - zncc + 0.12 * (1.0 - support as f32 / patch.len() as f32);
        count += 1;
    }
    if count == 0 {
        return 2.0;
    }
    costs[..count].sort_unstable_by(f32::total_cmp);
    if count >= 2 {
        0.65 * costs[0] + 0.35 * costs[1]
    } else {
        costs[0] + if sources.len() > 1 { 0.07 } else { 0.0 }
    }
}

fn solve_level(
    views: &[View<'_>],
    index: usize,
    sources: &[Source],
    level: usize,
    range: [f32; 2],
    seed: f32,
    previous: &[Plane],
) -> Vec<Plane> {
    let image = &views[index].levels[level];
    let mut rng = Rng::new((index * 2 + level + 1) as u64);
    let mut planes = vec![Plane::INVALID; image.valid.len()];
    let span = range[1] - range[0];
    for sweep in 0..=if level == 0 { 5 } else { 4 } {
        for parity in 0..2 {
            for y in 0..image.height {
                for x in ((parity + y) % 2..image.width).step_by(2) {
                    let i = y * image.width + x;
                    if !image.valid[i] {
                        continue;
                    }
                    let (samples, count) = patch(image, x, y);
                    if count < 7 {
                        continue;
                    }
                    let ray = samples[0].ray;
                    let mut best = planes[i];
                    let mut try_plane = |depth: f32, normal: [f32; 3]| {
                        if depth >= range[0] && depth <= range[1] {
                            let mut p = Plane {
                                inverse_depth: depth,
                                normal,
                                cost: 2.0,
                            };
                            p.cost = score(p, ray, &samples[..count], sources, views, level);
                            if p.cost < best.cost {
                                best = p;
                            }
                        }
                        best
                    };
                    if sweep == 0 {
                        if level > 0 {
                            let coarse = &views[index].levels[0];
                            let [u, v] = coarse.pixel(ray);
                            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                                if let Some(j) = coarse.index(u.floor() + dx, v.floor() + dy) {
                                    let p = previous[j];
                                    let from = coarse
                                        .ray((j % coarse.width) as f32, (j / coarse.width) as f32);
                                    try_plane(p.at(from, ray), p.normal);
                                }
                            }
                        }
                        try_plane(seed, Plane::INVALID.normal);
                        let steps = if level == 0 { 5 } else { 1 };
                        for step in 0..steps {
                            let t = (step as f32 + rng.next_f64() as f32) / steps as f32;
                            try_plane(range[0] + span * t, Plane::INVALID.normal);
                        }
                    } else {
                        let mut current = planes[i];
                        for (dx, dy) in [(-1, 0), (0, -1), (1, 0), (0, 1)] {
                            let u = (x as isize + dx) as f32;
                            let v = (y as isize + dy) as f32;
                            if let Some(j) = image.index(u, v) {
                                let p = planes[j];
                                current = try_plane(p.at(image.ray(u, v), ray), p.normal);
                            }
                        }
                        let radius = span * 0.44_f32.powi(sweep + level as i32);
                        let d = current.inverse_depth;
                        let perturb = |rng: &mut Rng| rng.range(-1.0, 1.0) as f32;
                        current = try_plane(d + radius * perturb(&mut rng), current.normal);
                        let slope = 0.45 * 0.67_f32.powi(sweep - 1);
                        let [nx, ny, _] = current.normal;
                        let normal = [
                            (nx + slope * perturb(&mut rng)).clamp(-1.0, 1.0),
                            (ny + slope * perturb(&mut rng)).clamp(-1.0, 1.0),
                            1.0,
                        ];
                        try_plane(current.inverse_depth, normal);
                        let delta = radius * 0.38;
                        let current = try_plane(current.inverse_depth - delta, current.normal);
                        try_plane(current.inverse_depth + delta, current.normal);
                    }
                    planes[i] = best;
                }
            }
        }
    }
    planes
}

fn depth_range(
    view: &View<'_>,
    views: &[View<'_>],
    model: &SparseModel,
) -> Option<([f32; 2], f32)> {
    let pose = view.pose;
    let mut seen = Vec::new();
    let mut visible = Vec::new();
    for t in &model.tracks {
        let c = pose.to_camera(&t.xyz);
        if !(c[2] > 1e-8 && c[2].is_finite()) {
            continue;
        }
        if t.obs.iter().any(|&(i, _)| i == pose.frame_idx) {
            seen.push(c[2]);
        } else if pose.project(&t.xyz).is_some_and(|[u, v]| {
            u >= 0.0 && v >= 0.0 && u < view.img.w as f64 && v < view.img.h as f64
        }) {
            visible.push(c[2]);
        }
    }
    if seen.len() < 6 {
        seen.extend(visible);
    }
    seen.sort_unstable_by(f64::total_cmp);
    if !seen.is_empty() {
        let last = seen.len() - 1;
        return Some((
            [
                (1.0 / (1.35 * seen[last * 98 / 100])) as f32,
                (1.0 / (0.7 * seen[last * 2 / 100])) as f32,
            ],
            (1.0 / seen[seen.len() / 2]) as f32,
        ));
    }
    let mut baselines: Vec<_> = views
        .iter()
        .map(|v| norm(&sub(&v.center, &view.center)))
        .filter(|b| *b > 1e-8)
        .collect();
    baselines.sort_unstable_by(f64::total_cmp);
    let baseline = *baselines.first()?;
    Some((
        [(0.008 / baseline) as f32, (0.85 / baseline) as f32],
        (0.16 / baseline) as f32,
    ))
}

fn neighbours(
    views: &[View<'_>],
    index: usize,
    inverse_depth: f32,
    model: &SparseModel,
) -> Vec<Source> {
    let view = &views[index];
    let z = 1.0 / inverse_depth as f64;
    let forward = row(&view.pose.r_w2c, 2);
    let target = std::array::from_fn(|k| view.center[k] + z * forward[k]);
    let mut ranked = Vec::new();
    for (j, other) in views.iter().enumerate() {
        if index == j {
            continue;
        }
        let baseline = norm(&sub(&view.center, &other.center));
        let sight = sub(&target, &other.center);
        if baseline < z * 0.001 || dot(&sight, &row(&other.pose.r_w2c, 2)) <= 0.0 {
            continue;
        }
        let cosine = dot(&forward, &unit(&sight)).clamp(-1.0, 1.0);
        let angle = cosine.acos();
        if angle > 1.12 {
            continue;
        }
        let shared = model
            .tracks
            .iter()
            .filter(|track| {
                track.obs.iter().any(|&(i, _)| i == view.pose.frame_idx)
                    && track.obs.iter().any(|&(i, _)| i == other.pose.frame_idx)
            })
            .count();
        let overlap = other.pose.project(&target).is_some_and(|[u, v]| {
            u >= 0.0 && v >= 0.0 && u < other.img.w as f64 && v < other.img.h as f64
        });
        let merit = (1.0 + (shared as f64).ln_1p()) * (if overlap { 1.0 } else { 0.45 })
            / (1.0 + 8.0 * (angle - 0.20).abs() + 0.025 / angle.max(0.003));
        ranked.push((merit, j));
    }
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    ranked
        .into_iter()
        .take(3)
        .map(|(_, j)| {
            let other = views[j].pose;
            Source {
                index: j,
                rotation: mul3(&other.r_w2c, &tr3(&view.pose.r_w2c)).map(|v| v as f32),
                translation: mv3(&other.r_w2c, &sub(&view.center, &views[j].center))
                    .map(|v| v as f32),
            }
        })
        .collect()
}

fn center_variance(pose: &CameraPose, direction: &V3) -> f64 {
    dot(direction, &mv3(&pose.cov_center, direction)).max(0.0)
}

fn world_point(view: &View<'_>, ray: [f32; 3], depth: f64) -> V3 {
    let delta = mv3(&tr3(&view.pose.r_w2c), &ray.map(|r| f64::from(r) * depth));
    std::array::from_fn(|k| view.center[k] + delta[k])
}

fn consistent_points(
    views: &[View<'_>],
    neighbours: &[Vec<Source>],
    maps: &[Vec<Plane>],
    index: usize,
    packet: &IngestedPacket,
) -> Vec<(DensePoint, f64)> {
    let view = &views[index];
    let level = &view.levels[1];
    let inverse = tr3(&view.pose.r_w2c);
    let mut points = Vec::new();
    for (i, plane) in maps[index].iter().enumerate() {
        if plane.cost > 0.33 {
            continue;
        }
        let ray = level.ray((i % level.width) as f32, (i / level.width) as f32);
        let depth = 1.0 / f64::from(plane.inverse_depth);
        let world = world_point(view, ray, depth);
        let mut position = world;
        let mut normal = mv3(&inverse, &unit(&plane.normal.map(f64::from)));
        let direction = unit(&sub(&world, &view.center));
        let mut variance = 0.0;
        let mut covariance = center_variance(view.pose, &direction);
        let mut support = 1;
        for source in &neighbours[index] {
            let j = source.index;
            let other = &views[j];
            let p = other.pose.to_camera(&world);
            if p[2] <= 0.0 {
                continue;
            }
            let other_level = &other.levels[1];
            let [u, v] = other_level.pixel(p.map(|v| v as f32));
            let Some(at) = other_level.index(u.round(), v.round()) else {
                continue;
            };
            let q = maps[j][at];
            if q.cost > 0.38 {
                continue;
            }
            let source_ray = other_level.ray(u, v);
            let from = other_level.ray(
                (at % other_level.width) as f32,
                (at / other_level.width) as f32,
            );
            let observed = 1.0 / f64::from(q.at(from, source_ray));
            let displacement = (observed - p[2]).abs();
            if displacement > p[2] * 0.018 || !observed.is_finite() {
                continue;
            }
            let other_point = world_point(other, source_ray, observed);
            let back = view.pose.to_camera(&other_point);
            if back[2] <= 0.0 {
                continue;
            }
            let [bx, by] = level.pixel(back.map(|v| v as f32));
            if (bx - (i % level.width) as f32).hypot(by - (i / level.width) as f32) > 1.1 {
                continue;
            }
            let other_normal = mv3(&tr3(&other.pose.r_w2c), &unit(&q.normal.map(f64::from)));
            if dot(&normal, &other_normal) < 0.45 {
                continue;
            }
            for k in 0..3 {
                position[k] += other_point[k];
                normal[k] += other_normal[k];
            }
            variance += displacement * displacement;
            covariance += center_variance(other.pose, &direction);
            support += 1;
        }
        if support < 2 {
            continue;
        }
        let xyz = position.map(|v| v / support as f64);
        if packet.has_masks
            && !neighbours[index]
                .iter()
                .map(|s| views[s.index].pose)
                .chain([view.pose])
                .all(|p| {
                    packet
                        .masks
                        .get(p.frame_idx)
                        .and_then(Option::as_ref)
                        .is_none_or(|m| {
                            p.project(&xyz).is_some_and(|[u, v]| {
                                m.is_foreground(u.round() as i64, v.round() as i64)
                            })
                        })
                })
        {
            continue;
        }
        let normal = unit(&normal).map(|v| -v as f32);
        let Some([u, v]) = view.pose.project(&xyz) else {
            continue;
        };
        let pitch = depth / f64::from(level.focal);
        let sigma_m =
            (variance / (support - 1) as f64 + covariance / support as f64 + (0.5 * pitch).powi(2))
                .sqrt() as f32;
        points.push((
            DensePoint {
                xyz: xyz.map(|v| v as f32),
                normal,
                rgb: view.img.sample(u, v),
                sigma_m,
            },
            pitch,
        ));
    }
    points
}

pub fn reconstruct_dense(
    packet: &IngestedPacket,
    model: &SparseModel,
) -> Result<DenseCloud, String> {
    let registered: Vec<_> = model
        .poses
        .iter()
        .filter(|p| {
            p.registered
                && p.focal.is_finite()
                && p.focal > 0.0
                && p.frame_idx < packet.frames.len()
                && (!packet.has_masks || packet.masks.get(p.frame_idx).is_some_and(Option::is_some))
        })
        .collect();
    if registered.len() < 2 {
        return Err("dense: need at least two usable registered views".into());
    }
    let count = registered.len().min(18);
    let budget = (440.0 / (count as f64).sqrt()).clamp(112.0, 224.0) as usize;
    let views: Vec<View<'_>> = (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let pose = registered[i * (registered.len() - 1) / (count - 1)];
            let img = load(packet.frames[pose.frame_idx].path.to_str()?).ok()?;
            let mask = packet.masks.get(pose.frame_idx).and_then(Option::as_ref);
            let levels = [
                Level::new(&img, mask, pose, budget / 2),
                Level::new(&img, mask, pose, budget),
            ];
            Some(View {
                pose,
                img,
                levels,
                center: pose.center(),
            })
        })
        .collect();
    if views.len() < 2 {
        return Err("dense: fewer than two registered images could be decoded".into());
    }
    let ranges: Vec<_> = views
        .iter()
        .map(|v| depth_range(v, &views, model))
        .collect();
    let sources: Vec<_> = (0..views.len())
        .map(|i| ranges[i].map_or_else(Vec::new, |(_, seed)| neighbours(&views, i, seed, model)))
        .collect();
    let maps: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| match ranges[i] {
            Some((range, seed)) if !sources[i].is_empty() => {
                let coarse = solve_level(&views, i, &sources[i], 0, range, seed, &[]);
                solve_level(&views, i, &sources[i], 1, range, seed, &coarse)
            }
            _ => vec![Plane::INVALID; views[i].levels[1].valid.len()],
        })
        .collect();
    let per_view: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| consistent_points(&views, &sources, &maps, i, packet))
        .collect();
    let mut pitches: Vec<_> = per_view
        .iter()
        .filter_map(|p| p.get(p.len() / 2).map(|t| t.1))
        .collect();
    pitches.sort_unstable_by(f64::total_cmp);
    let cell = (pitches.get(pitches.len() / 2).copied().unwrap_or(1.0) * 0.8).max(1e-9);
    let mut voxels = HashMap::new();
    let mut points: Vec<DensePoint> = Vec::new();
    for (point, _) in per_view.into_iter().flatten() {
        let key = point.xyz.map(|v| (f64::from(v) / cell).floor() as i64);
        let i = *voxels.entry(key).or_insert_with(|| {
            points.push(point);
            points.len() - 1
        });
        if point.sigma_m < points[i].sigma_m {
            points[i] = point;
        }
    }
    Ok(DenseCloud {
        points,
        faces: Vec::new(),
        kind: "dense MVS".into(),
    })
}
