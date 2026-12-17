//! Cross-view depth agreement, reprojection and local depth map filtering.

use super::{dot32, fast_exp_neg, normal_cos, rotate, unit32, Level, MvsConfig, Plane, Source, F3};

pub(super) struct Evidence {
    pub(super) inverse_depth: f32,
    pub(super) source_ray: F3,
    pub(super) normal: F3,
    pub(super) cost: f32,
    pub(super) depth_error: f32,
}

#[inline]
pub(super) fn evidence(
    level: &Level,
    map: &[Plane],
    q: F3,
    inverse_depth: f32,
    max_cost: f32,
) -> Option<Evidence> {
    if q[2] <= 0.0 {
        return None;
    }
    let [u, v] = level.pixel(q);
    let at = level.index(u.round(), v.round())?;
    let observed = map[at];
    if observed.cost > max_cost {
        return None;
    }
    let source_ray = level.ray(u, v);
    let depth = observed.at(level.ray_at(at), source_ray);
    if depth <= 0.0 {
        return None;
    }
    Some(Evidence {
        inverse_depth: depth,
        source_ray,
        normal: observed.normal,
        cost: observed.cost,
        depth_error: ((inverse_depth / q[2]) / depth - 1.0).abs(),
    })
}

pub(super) fn evidence_subpixel(
    level: &Level,
    map: &[Plane],
    q: F3,
    inverse_depth: f32,
    max_cost: f32,
    max_depth_error: f32,
) -> Option<(Evidence, usize)> {
    if q[2] <= 0.0 {
        return None;
    }
    let [u, v] = level.pixel(q);
    if u < 0.0 || v < 0.0 || u > (level.width - 1) as f32 || v > (level.height - 1) as f32 {
        return None;
    }
    let x0 = u.floor() as usize;
    let y0 = v.floor() as usize;
    let x1 = (x0 + 1).min(level.width - 1);
    let y1 = (y0 + 1).min(level.height - 1);
    let fx = u - x0 as f32;
    let fy = v - y0 as f32;
    let source_ray = level.ray(u, v);
    let expected = inverse_depth / q[2];
    let corners = [
        (y0 * level.width + x0, (1.0 - fx) * (1.0 - fy)),
        (y0 * level.width + x1, fx * (1.0 - fy)),
        (y1 * level.width + x0, (1.0 - fx) * fy),
        (y1 * level.width + x1, fx * fy),
    ];
    let mut w_sum = 0.0_f32;
    let mut d_sum = 0.0_f32;
    let mut c_sum = 0.0_f32;
    let mut n_sum = [0.0_f32; 3];
    for (idx, bw) in corners {
        if bw <= 1e-4 {
            continue;
        }
        let obs = map[idx];
        if obs.cost > max_cost {
            continue;
        }
        let d = obs.at(level.ray_at(idx), source_ray);
        if d <= 0.0 {
            continue;
        }
        let err = (expected / d - 1.0).abs();
        if err >= max_depth_error {
            continue;
        }
        let n_u = unit32(obs.normal);
        let wt = bw / (obs.cost + 0.05);
        w_sum += wt;
        d_sum += wt * d;
        c_sum += wt * obs.cost;
        n_sum[0] += wt * n_u[0];
        n_sum[1] += wt * n_u[1];
        n_sum[2] += wt * n_u[2];
    }
    if w_sum <= 0.0 {
        return None;
    }
    let depth = d_sum / w_sum;
    let n_u = unit32(n_sum);
    let normal = if n_u[2] > 0.15 {
        [(n_u[0] / n_u[2]).clamp(-2.5, 2.5), (n_u[1] / n_u[2]).clamp(-2.5, 2.5), 1.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let nearest =
        (v.round() as usize).min(level.height - 1) * level.width + (u.round() as usize).min(level.width - 1);
    Some((
        Evidence {
            inverse_depth: depth,
            source_ray,
            normal,
            cost: c_sum / w_sum,
            depth_error: (expected / depth - 1.0).abs(),
        },
        nearest,
    ))
}

#[inline]
pub(super) fn back_projection(
    reference: &Level,
    source: &Source,
    observed: &Evidence,
    x: f32,
    y: f32,
) -> f32 {
    let shifted = [
        observed.source_ray[0] - source.translation[0] * observed.inverse_depth,
        observed.source_ray[1] - source.translation[1] * observed.inverse_depth,
        observed.source_ray[2] - source.translation[2] * observed.inverse_depth,
    ];
    let back = rotate(&source.inverse, shifted);
    if back[2] <= 0.0 {
        return f32::INFINITY;
    }
    let [bx, by] = reference.pixel(back);
    (bx - x).hypot(by - y)
}

pub(super) fn filter_depth_map(image: &Level, map: &[Plane], config: MvsConfig) -> Vec<Plane> {
    let cost_cap = config.filter_cost_cap;
    let w = image.width;
    let h = image.height;
    let mut cur = vec![Plane::INVALID; map.len()];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let p = map[i];
            if p.cost > cost_cap || p.inverse_depth <= 0.0 {
                continue;
            }
            let ray = image.ray(x as f32, y as f32);
            let mut local = [0.0_f32; 9];
            let mut l_cnt = 0usize;
            let mut agree = 0usize;
            for v in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                let r_off = v * w;
                for u in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = r_off + u;
                    let q = map[j];
                    if q.cost <= cost_cap && q.inverse_depth > 0.0 {
                        let d = q.at(image.ray(u as f32, v as f32), ray);
                        if d > 0.0 {
                            local[l_cnt] = d;
                            l_cnt += 1;
                            if (d - p.inverse_depth).abs() <= 0.024 * p.inverse_depth
                                && normal_cos(p.normal, q.normal) >= 0.65
                            {
                                agree += 1;
                            }
                        }
                    }
                }
            }
            let min_agree = if image.edge_dist[i] <= 1 { 2 } else { 3 };
            if agree < min_agree {
                continue;
            }
            let (_, med, _) = local[..l_cnt].select_nth_unstable_by(l_cnt / 2, f32::total_cmp);
            let med = *med;
            if (p.inverse_depth - med).abs() > 0.028 * med && agree < 4 {
                continue;
            }
            cur[i] = p;
        }
    }
    let filter_passes = if config.specimen { 2 } else { 3 };
    for _ in 0..filter_passes {
        let mut next = vec![Plane::INVALID; map.len()];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let i = row + x;
                let p = cur[i];
                if p.cost > cost_cap || p.inverse_depth <= 0.0 {
                    continue;
                }
                let ray = image.ray(x as f32, y as f32);
                let ci = image.tex[i];
                let ni = unit32(p.normal);
                let mut w_sum = 0.0_f32;
                let mut d_sum = 0.0_f32;
                let mut n_sum = [0.0_f32; 3];
                let mut c_sum = 0.0_f32;
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                for v in y0..=y1 {
                    let r_off = v * w;
                    let dy = (v as i32 - y as i32) as f32;
                    for u in x0..=x1 {
                        let j = r_off + u;
                        let q = cur[j];
                        if q.cost > cost_cap || q.inverse_depth <= 0.0 {
                            continue;
                        }
                        let d_ji = q.at(image.ray(u as f32, v as f32), ray);
                        if d_ji <= 0.0 {
                            continue;
                        }
                        let rd = (d_ji - p.inverse_depth) / p.inverse_depth;
                        if rd.abs() > 0.014 {
                            continue;
                        }
                        let nq = unit32(q.normal);
                        let nd = dot32(ni, nq);
                        if nd < 0.78 {
                            continue;
                        }
                        let cj = image.tex[j];
                        let cd2 = (ci.y - cj.y).powi(2) + (ci.c1 - cj.c1).powi(2) + (ci.c2 - cj.c2).powi(2);
                        let dx = (u as i32 - x as i32) as f32;
                        let s2 = dx * dx + dy * dy;
                        let nd2 = nd * nd;
                        let arg = s2 * 0.25 + cd2 * 55.0 + (rd / 0.0052).powi(2);
                        let wt = fast_exp_neg(arg) * (nd2 * nd2) / (q.cost + 0.06).powi(2);
                        w_sum += wt;
                        d_sum += wt * d_ji;
                        n_sum[0] += wt * nq[0];
                        n_sum[1] += wt * nq[1];
                        n_sum[2] += wt * nq[2];
                        c_sum += wt * q.cost;
                    }
                }
                if w_sum > 0.0 {
                    let inv_w = 1.0 / w_sum;
                    let d_new = d_sum * inv_w;
                    let na = unit32(n_sum);
                    let n_new = if na[2] > 0.15 {
                        [(na[0] / na[2]).clamp(-2.5, 2.5), (na[1] / na[2]).clamp(-2.5, 2.5), 1.0]
                    } else {
                        p.normal
                    };
                    next[i] = Plane {
                        inverse_depth: d_new,
                        normal: n_new,
                        cost: p.cost.min(c_sum * inv_w + 0.015),
                    };
                } else {
                    next[i] = p;
                }
            }
        }
        cur = next;
    }
    cur
}
