//! Robust costs, gauge constraints and Levenberg-Marquardt acceptance.
use super::reduction::{apply_compact_step, solve_step};
use super::{compact_layout, with_linearizer, LENS_FULL};
use crate::ba::{build_point_csr, project_px_lens, BaOptions, BaProblem, BaSummary, RobustLoss};
use crate::scheduler::prelude::*;

const BEHIND_PENALTY: f64 = 1e4;

pub fn obs_errors(p: &BaProblem) -> Vec<f64> {
    p.obs
        .par_iter_min(4096)
        .map(|o| {
            let c = &p.cameras[o.cam];
            match project_px_lens(&c.r, &c.t, &p.lenses[c.lens], &p.points[o.point]) {
                Some(q) => (q[0] - o.px[0]).hypot(q[1] - o.px[1]),
                None => f64::INFINITY,
            }
        })
        .collect()
}

fn prior_cost(p: &BaProblem) -> f64 {
    let mut s = 0.0;
    for l in &p.lenses {
        for k in 0..LENS_FULL {
            if l.physical.is_some() && k < crate::ba::LENS_PARAMS {
                if let Some((w, r)) = l.prior_term(k).filter(|_| l.is_free(k)) {
                    s += w * r * r;
                }
                continue;
            }
            let sig = l.sigma_at(k);
            if l.is_free(k) && sig > 0.0 {
                let d = (l.param(k) - l.prior_at(k)) / sig;
                s += d * d;
            }
        }
    }
    s
}

fn total_cost_weighted(p: &BaProblem, loss: RobustLoss, weights: Option<&[f64]>) -> (f64, f64) {
    let s2 = loss.scale() * loss.scale();
    let (c, sq, n) = p
        .obs
        .par_iter_min(4096)
        .enumerate()
        .map(|(oi, o)| {
            let ow = weights.and_then(|ws| ws.get(oi).copied()).unwrap_or(1.0);
            let cam = &p.cameras[o.cam];
            match project_px_lens(&cam.r, &cam.t, &p.lenses[cam.lens], &p.points[o.point]) {
                Some(q) => {
                    let e2 = (q[0] - o.px[0]).powi(2) + (q[1] - o.px[1]).powi(2);
                    if e2.is_finite() {
                        (ow * loss.rho(e2), e2, 1.0)
                    } else {
                        (ow * BEHIND_PENALTY * s2, 0.0, 0.0)
                    }
                }
                None => (ow * BEHIND_PENALTY * s2, 0.0, 0.0),
            }
        })
        .collect::<Vec<_>>()
        .into_iter()
        .fold((0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    (c + prior_cost(p), if n > 0.0 { (sq / n).sqrt() } else { 0.0 })
}

pub fn solve_robust_weighted(
    p: &mut BaProblem,
    o: &BaOptions,
    loss: RobustLoss,
    weights: Option<&[f64]>,
) -> BaSummary {
    let (c0, rms0) = total_cost_weighted(p, loss, weights);
    let mut summary = BaSummary {
        initial_rms_px: rms0,
        final_rms_px: rms0,
        initial_cost: c0,
        final_cost: c0,
        iterations: 0,
    };
    if p.obs.is_empty() || p.points.is_empty() {
        return summary;
    }
    let lay = compact_layout(p);
    let csr = build_point_csr(p);
    let problem = std::sync::RwLock::new(p);
    let read = || problem.read().unwrap_or_else(std::sync::PoisonError::into_inner);
    with_linearizer(&problem, &lay, &csr, loss, weights, |linearize| {
        let mut lambda = 1e-4_f64;
        let mut nu = 2.0_f64;
        let mut cost = c0;
        let mut points = Vec::new();
        let mut parts = Vec::new();
        for it in 0..o.max_iters {
            summary.iterations = it + 1;
            let mut lin = linearize(lambda, points, parts);
            let mut improved = false;
            for _ in 0..10 {
                let Some(dc) = solve_step(&read(), &lay, &mut lin, lambda) else {
                    lambda = (lambda * nu).min(1e10);
                    nu = (nu * 2.0).min(64.0);
                    continue;
                };
                let (q, pred) = apply_compact_step(&read(), &lay, &lin, &dc, lambda);
                let (c1, _) = total_cost_weighted(&q, loss, weights);
                if c1.is_finite() && c1 < cost {
                    let gain = cost - c1;
                    let rel = gain / cost.max(1e-300);
                    let rho_tr = if pred > 1e-30 { gain / pred } else { 1.0 };
                    **problem.write().unwrap_or_else(std::sync::PoisonError::into_inner) = q;
                    cost = c1;
                    let fac = (1.0 / 3.0_f64).max(1.0 - (2.0 * rho_tr - 1.0).powi(3));
                    lambda = (lambda * fac).clamp(1e-10, 1e10);
                    nu = 2.0;
                    improved = true;
                    if rel < o.rel_tol {
                        let (c, rms) = total_cost_weighted(&read(), loss, weights);
                        summary.final_cost = c;
                        summary.final_rms_px = rms;
                        return summary;
                    }
                    break;
                }
                lambda = (lambda * nu).min(1e10);
                nu = (nu * 2.0).min(64.0);
            }
            points = lin.points;
            parts = lin.parts;
            if !improved {
                break;
            }
        }
        let (c, rms) = total_cost_weighted(&read(), loss, weights);
        summary.final_cost = c;
        summary.final_rms_px = rms;
        summary
    })
}

pub fn solve_robust(p: &mut BaProblem, o: &BaOptions, loss: RobustLoss) -> BaSummary {
    solve_robust_weighted(p, o, loss, None)
}

pub fn solve(p: &mut BaProblem, o: &BaOptions) -> BaSummary {
    solve_robust(p, o, RobustLoss::Huber(o.huber_px))
}

pub fn fix_gauge(p: &mut BaProblem, anchor: usize) {
    if p.cameras.is_empty() {
        return;
    }
    let anchor = anchor.min(p.cameras.len() - 1);
    p.cameras[anchor].fixed = true;
    let fixed_count = p.cameras.iter().filter(|c| c.fixed).count();
    if fixed_count >= 2 {
        return;
    }
    let ca = crate::auto_types::camera_center_from_w2c(&p.cameras[anchor].r, &p.cameras[anchor].t);
    let mut best: Option<(usize, f64)> = None;
    for (i, c) in p.cameras.iter().enumerate() {
        if c.fixed {
            continue;
        }
        let cc = crate::auto_types::camera_center_from_w2c(&c.r, &c.t);
        let d = ((cc[0] - ca[0]).powi(2) + (cc[1] - ca[1]).powi(2) + (cc[2] - ca[2]).powi(2)).sqrt();
        if best.is_none_or(|b| d > b.1) {
            best = Some((i, d));
        }
    }
    if let Some((i, _)) = best {
        let c = &p.cameras[i];
        let cc = crate::auto_types::camera_center_from_w2c(&c.r, &c.t);
        let d = [cc[0] - ca[0], cc[1] - ca[1], cc[2] - ca[2]];
        let rd = crate::geom::mv3(&c.r, &d);
        let k = (0..3)
            .max_by(|&a, &b| rd[a].abs().partial_cmp(&rd[b].abs()).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0);
        p.cameras[i].fixed_t = [false; 3];
        p.cameras[i].fixed_t[k] = true;
    }
}
