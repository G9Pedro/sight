//! Coarse-to-fine plane propagation and geometric consistency refinement.

pub(in crate::dense) struct LevelTarget<'a> {
    pub(in crate::dense) index: usize,
    pub(in crate::dense) sources: &'a [Source],
    pub(in crate::dense) level: usize,
}

use super::{build_patch, Matcher, Pixel};
use crate::dense::{
    dot32, normal_cos, HullBounds, Level, MvsConfig, Plane, Source, View, F3, LEVELS, MAX_COST, MAX_SOURCES,
};
use crate::geom::Rng;
use std::f64::consts::PI;

fn transferred(coarse: &Level, previous: &[Plane], ray: F3) -> [Plane; 4] {
    let [u, v] = coarse.pixel(ray);
    [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(dx, dy)| {
        let Some(i) = coarse.index(u.floor() + dx, v.floor() + dy) else {
            return Plane::INVALID;
        };
        let p = previous[i];
        Plane { inverse_depth: p.at(coarse.ray_at(i), ray), ..p }
    })
}

fn refine_depth_parabola(
    matcher: &Matcher<'_, '_>,
    pixel: &Pixel<'_>,
    range: [f32; 2],
    best: &mut Plane,
    h: f32,
) {
    let d0 = best.inverse_depth;
    let c0 = best.cost;
    let n = best.normal;
    let d_lo = (d0 - h).max(range[0]);
    let d_hi = (d0 + h).min(range[1]);
    let c_lo = if d_lo < d0 - 1e-9 {
        matcher.score(Plane { inverse_depth: d_lo, normal: n, cost: MAX_COST }, pixel)
    } else {
        MAX_COST
    };
    let c_hi = if d_hi > d0 + 1e-9 {
        matcher.score(Plane { inverse_depth: d_hi, normal: n, cost: MAX_COST }, pixel)
    } else {
        MAX_COST
    };
    if c_lo < best.cost {
        best.inverse_depth = d_lo;
        best.cost = c_lo;
    }
    if c_hi < best.cost {
        best.inverse_depth = d_hi;
        best.cost = c_hi;
    }
    if c_lo < MAX_COST && c_hi < MAX_COST && c0 < MAX_COST {
        let denom = c_lo - 2.0 * c0 + c_hi;
        if denom > 1e-5 {
            let shift = (0.5 * (c_lo - c_hi) / denom).clamp(-0.9, 0.9) * h;
            let d_opt = (d0 + shift).clamp(range[0], range[1]);
            if (d_opt - best.inverse_depth).abs() > h * 0.08 {
                let c_opt = matcher.score(Plane { inverse_depth: d_opt, normal: n, cost: MAX_COST }, pixel);
                if c_opt < best.cost {
                    best.inverse_depth = d_opt;
                    best.cost = c_opt;
                }
            }
        }
    }
}

pub(in crate::dense) fn solve_level(
    views: &[View<'_>],
    LevelTarget { index, sources, level }: LevelTarget<'_>,
    (global_range, global_seed): ([f32; 2], f32),
    previous: Option<&[Vec<Plane>]>,
    bounds: Option<&HullBounds>,
    config: MvsConfig,
) -> Vec<Plane> {
    let image = &views[index].levels[level];
    let matcher = Matcher {
        views,
        sources,
        reference: image,
        level,
        prior: previous.filter(|_| level + 1 == LEVELS).map(|p| (p, level - 1)),
        gc_weight: 0.9,
        config,
    };
    let mut rng = Rng::new((index * LEVELS + level + 1) as u64);
    let mut planes = vec![Plane::INVALID; image.valid.len()];
    let mut selected = vec![([0; MAX_SOURCES], 0); image.valid.len()];
    let baseline = sources.iter().map(|s| dot32(s.translation, s.translation).sqrt()).sum::<f32>()
        / sources.len() as f32;
    let disparity_step = 1.0 / (image.focal * baseline).max(1e-6);
    let sweeps = [4, 2, 1][level];
    let prefer_dilation = if level > 0 && image.width.max(image.height) >= 220 { 2 } else { 1 };
    for sweep in 0..=sweeps {
        let reverse = sweep % 2 == 0;
        for yi in 0..image.height {
            let y = if reverse { image.height - 1 - yi } else { yi };
            for xi in 0..image.width {
                let x = if reverse { image.width - 1 - xi } else { xi };
                let i = y * image.width + x;
                if image.valid[i] == 0 {
                    continue;
                }
                let (range, seed, front_seed) = if let Some(b) = bounds {
                    let lo = b.inv_min[i];
                    let hi = b.inv_max[i];
                    if !(lo > 0.0 && hi >= lo) {
                        continue;
                    }
                    if b.on_surface {
                        ([lo, hi], 0.5 * (lo + hi), Some((hi, b.front_normal[i])))
                    } else {
                        ([lo, hi], global_seed.max(lo).min(hi), None)
                    }
                } else {
                    (global_range, global_seed, None)
                };
                let span = (range[1] - range[0]).max(disparity_step * 0.25);
                let pd = build_patch(image, x, y, prefer_dilation);
                let min_cnt = if image.edge_dist[i] <= 2 { 5 } else { 7 };
                if pd.count < min_cnt || pd.va < 2.2 * config.min_variance * pd.w_sum {
                    continue;
                }
                let ray = image.ray(x as f32, y as f32);
                let mut candidates = [Plane::INVALID; 4];
                if sweep == 0 {
                    if let Some(previous) = previous {
                        candidates = transferred(&views[index].levels[level - 1], &previous[index], ray);
                        candidates.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
                    }
                    let select_seed = if candidates[0].inverse_depth > 0.0 {
                        candidates[0]
                    } else if let Some((hi, n)) = front_seed {
                        Plane { inverse_depth: hi, normal: n, cost: MAX_COST }
                    } else {
                        Plane { inverse_depth: seed, ..Plane::INVALID }
                    };
                    selected[i] = matcher.select(ray, select_seed);
                }
                let (selected_sources, count_sources) = &selected[i];
                let pixel = Pixel { x, y, ray, patch: &pd, sources: &selected_sources[..*count_sources] };
                let mut best = planes[i];
                let mut try_plane = |depth: f32, normal: F3| {
                    if depth >= range[0] && depth <= range[1] {
                        let mut p = Plane { inverse_depth: depth, normal, cost: MAX_COST };
                        p.cost = matcher.score(p, &pixel);
                        if p.cost < best.cost {
                            best = p;
                        }
                    }
                    best
                };
                if sweep == 0 {
                    let mut current = Plane::INVALID;
                    let mut last = Plane::INVALID;
                    for p in candidates.into_iter().take(if level == 1 { 4 } else { 2 }) {
                        if p.inverse_depth > 0.0
                            && ((p.inverse_depth - last.inverse_depth).abs() > disparity_step * 0.15
                                || normal_cos(p.normal, last.normal) < 0.985)
                        {
                            current = try_plane(p.inverse_depth, p.normal);
                            last = p;
                            if level == 2 && current.cost < 0.12 {
                                break;
                            }
                        }
                    }
                    if current.cost > 0.34 || level == 0 {
                        if let Some((hi, n)) = front_seed {
                            try_plane(hi, n);
                        }
                        try_plane(seed, Plane::INVALID.normal);
                        let steps = if level == 0 { config.init_steps_l0 } else { 2 };
                        for step in 0..steps {
                            let t = (step as f32 + rng.next_f64() as f32) / steps as f32;
                            try_plane(range[0] + (range[1] - range[0]) * t, Plane::INVALID.normal);
                        }
                    }
                } else {
                    let delta = if reverse { 1.0_f32 } else { -1.0_f32 };
                    let mut current = planes[i];
                    for (u, v) in [(x as f32 + delta, y as f32), (x as f32, y as f32 + delta)] {
                        if let Some(j) = image.index(u, v) {
                            let p = planes[j];
                            if p.inverse_depth <= 0.0 {
                                continue;
                            }
                            let depth = p.at(image.ray(u, v), ray);
                            if (depth - current.inverse_depth).abs() > disparity_step * 0.08
                                || normal_cos(p.normal, current.normal) < 0.99
                            {
                                current = try_plane(depth, p.normal);
                            }
                        }
                    }
                    if current.cost > 0.14 {
                        let far = delta * 4.0;
                        let (fu, fv) = if sweep % 2 == 1 {
                            (x as f32 + far, y as f32)
                        } else {
                            (x as f32, y as f32 + far)
                        };
                        if let Some(j) = image.index(fu, fv) {
                            let p = planes[j];
                            if p.inverse_depth > 0.0 {
                                let depth = p.at(image.ray(fu, fv), ray);
                                if (depth - current.inverse_depth).abs() > disparity_step * 0.10
                                    || normal_cos(p.normal, current.normal) < 0.985
                                {
                                    try_plane(depth, p.normal);
                                }
                            }
                        }
                    }
                    if best.inverse_depth > 0.0 {
                        let radius = if level == 0 {
                            span * 0.38_f32.powi(sweep) + 0.5 * disparity_step
                        } else if level == 1 {
                            disparity_step * 0.65_f32.powi(sweep - 1)
                        } else {
                            disparity_step * 0.55
                        };
                        refine_depth_parabola(&matcher, &pixel, range, &mut best, radius);
                        if level < 2 || best.cost >= 0.07 {
                            let slope = match level {
                                0 => 0.48 * 0.72_f32.powi(sweep - 1),
                                1 => 0.22 * 0.68_f32.powi(sweep - 1),
                                _ => 0.12,
                            };
                            let perturb = |rng: &mut Rng| rng.range(-1.0, 1.0) as f32;
                            let tilted = [
                                (best.normal[0] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                                (best.normal[1] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                                1.0,
                            ];
                            let d_t = if level == 0 {
                                (best.inverse_depth + radius * 0.35 * perturb(&mut rng))
                                    .clamp(range[0], range[1])
                            } else {
                                best.inverse_depth
                            };
                            let c_t = matcher
                                .score(Plane { inverse_depth: d_t, normal: tilted, cost: MAX_COST }, &pixel);
                            if c_t < best.cost {
                                best.inverse_depth = d_t;
                                best.normal = tilted;
                                best.cost = c_t;
                            }
                        }
                    }
                }
                planes[i] = best;
            }
        }
    }
    planes
}

pub(in crate::dense) fn refine_gc_level(
    views: &[View<'_>],
    LevelTarget { index, sources, level }: LevelTarget<'_>,
    global_range: [f32; 2],
    pass1_maps: &[Vec<Plane>],
    bounds: Option<&HullBounds>,
    config: MvsConfig,
) -> Vec<Plane> {
    let image = &views[index].levels[level];
    let matcher = Matcher {
        views,
        sources,
        reference: image,
        level,
        prior: Some((pass1_maps, level)),
        gc_weight: 1.0,
        config,
    };
    let mut rng = Rng::new(((index + 17) * 97 + level) as u64);
    let mut planes = pass1_maps[index].clone();
    let baseline = sources.iter().map(|s| dot32(s.translation, s.translation).sqrt()).sum::<f32>()
        / sources.len() as f32;
    let disparity_step = 1.0 / (image.focal * baseline).max(1e-6);
    let prefer_dilation = if image.width.max(image.height) >= 220 { 2 } else { 1 };
    for y in (0..image.height).rev() {
        for x in (0..image.width).rev() {
            let i = y * image.width + x;
            if image.valid[i] == 0 {
                continue;
            }
            let range = if let Some(b) = bounds {
                let lo = b.inv_min[i];
                let hi = b.inv_max[i];
                if !(lo > 0.0 && hi >= lo) {
                    continue;
                }
                [lo, hi]
            } else {
                global_range
            };
            let prev = pass1_maps[index][i];
            if prev.inverse_depth <= 0.0 || prev.cost > config.filter_cost_cap + 0.04 {
                continue;
            }
            let pd = build_patch(image, x, y, prefer_dilation);
            let min_cnt = if image.edge_dist[i] <= 2 { 5 } else { 7 };
            if pd.count < min_cnt || pd.va < 2.2 * config.min_variance * pd.w_sum {
                continue;
            }
            let ray = image.ray(x as f32, y as f32);
            let (sel_sources, sel_count) = matcher.select(ray, prev);
            let pixel = Pixel { x, y, ray, patch: &pd, sources: &sel_sources[..sel_count] };
            let mut best = Plane {
                inverse_depth: prev.inverse_depth,
                normal: prev.normal,
                cost: matcher.score(prev, &pixel),
            };
            for (u, v) in [(x as f32 + 1.0, y as f32), (x as f32, y as f32 + 1.0)] {
                if let Some(j) = image.index(u, v) {
                    let p = planes[j];
                    if p.inverse_depth <= 0.0 {
                        continue;
                    }
                    let d = p.at(image.ray(u, v), ray);
                    if d >= range[0]
                        && d <= range[1]
                        && ((d - best.inverse_depth).abs() > disparity_step * 0.07
                            || normal_cos(p.normal, best.normal) < 0.992)
                    {
                        let cand = Plane { inverse_depth: d, normal: p.normal, cost: MAX_COST };
                        let c = matcher.score(cand, &pixel);
                        if c < best.cost {
                            best = Plane { cost: c, ..cand };
                        }
                    }
                }
            }
            if best.cost < MAX_COST {
                refine_depth_parabola(&matcher, &pixel, range, &mut best, disparity_step * 0.22);
                let ang = (rng.next_f64() * PI) as f32;
                let slope = 0.065_f32;
                let (sa, ca) = (ang.sin(), ang.cos());
                let n0 = best.normal;
                let n_plus =
                    [(n0[0] + slope * ca).clamp(-2.5, 2.5), (n0[1] + slope * sa).clamp(-2.5, 2.5), 1.0];
                let c_plus = matcher.score(
                    Plane { inverse_depth: best.inverse_depth, normal: n_plus, cost: MAX_COST },
                    &pixel,
                );
                if c_plus < best.cost {
                    best.normal = n_plus;
                    best.cost = c_plus;
                } else if best.cost >= 0.10 {
                    let n_minus =
                        [(n0[0] - slope * ca).clamp(-2.5, 2.5), (n0[1] - slope * sa).clamp(-2.5, 2.5), 1.0];
                    let c_minus = matcher.score(
                        Plane { inverse_depth: best.inverse_depth, normal: n_minus, cost: MAX_COST },
                        &pixel,
                    );
                    if c_minus < best.cost {
                        best.normal = n_minus;
                        best.cost = c_minus;
                    } else if c_plus < MAX_COST && c_minus < MAX_COST {
                        let denom = c_minus - 2.0 * best.cost + c_plus;
                        if denom > 1e-4 {
                            let shift = (0.5 * (c_minus - c_plus) / denom).clamp(-0.85, 0.85) * slope;
                            let n_opt = [
                                (n0[0] + shift * ca).clamp(-2.5, 2.5),
                                (n0[1] + shift * sa).clamp(-2.5, 2.5),
                                1.0,
                            ];
                            let c_opt = matcher.score(
                                Plane { inverse_depth: best.inverse_depth, normal: n_opt, cost: MAX_COST },
                                &pixel,
                            );
                            if c_opt < best.cost {
                                best.normal = n_opt;
                                best.cost = c_opt;
                            }
                        }
                    }
                }
            }
            planes[i] = best;
        }
    }
    planes
}
