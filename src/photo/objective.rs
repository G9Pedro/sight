//! Robust feature, contour, orbit and pose residuals for bundle adjustment.

use super::orbit::Orbit;
use super::{BaTrack, Constraints, SUPPORT_DIRS};
use crate::auto_types::CameraPose;
use crate::features::Gray;
use crate::geom::{dot, mul3, mv3, norm, sub, tr3, M3, V3};
use crate::scheduler::prelude::*;

pub(super) fn log_so3(r: &M3) -> V3 {
    let cos_th = ((r[0] + r[4] + r[8] - 1.0) * 0.5).clamp(-1.0, 1.0);
    let th = cos_th.acos();
    let v = [r[7] - r[5], r[2] - r[6], r[3] - r[1]];
    if th < 1e-7 {
        [0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]
    } else {
        let s = th / (2.0 * th.sin());
        [s * v[0], s * v[1], s * v[2]]
    }
}

#[derive(Clone, Copy)]
pub(super) enum LossKind {
    Cauchy(f64),
    Huber(f64),
}

impl LossKind {
    #[inline]
    pub(super) fn cost_w(self, e2: f64) -> (f64, f64) {
        match self {
            LossKind::Cauchy(c) => {
                let c2 = (c * c).max(1e-12);
                (c2 * (1.0 + e2 / c2).ln(), 1.0 / (1.0 + e2 / c2))
            }
            LossKind::Huber(h) => {
                let h = h.max(1e-6);
                let h2 = h * h;
                if e2 <= h2 {
                    (e2, 1.0)
                } else {
                    let e = e2.sqrt();
                    (2.0 * h * e - h2, h / e)
                }
            }
        }
    }
}

pub(super) struct ViewPriors {
    pub(super) w_sil: f64,
    pub(super) w_rad: f64,
    pub(super) w_rot: f64,
    pub(super) w_t: f64,
}

pub(super) fn view_priors_for(
    obs_cnt: usize,
    any_locked: bool,
    use_radius_prior: bool,
    sil_base: f64,
    rad_base: f64,
    pose_base: f64,
) -> ViewPriors {
    if obs_cnt >= 35 {
        ViewPriors {
            w_sil: sil_base,
            w_rad: if use_radius_prior { rad_base } else { 0.0 },
            w_rot: if any_locked { 0.0 } else { pose_base },
            w_t: if any_locked { 0.0 } else { pose_base },
        }
    } else if obs_cnt >= 22 {
        ViewPriors {
            w_sil: (sil_base * 1.8).clamp(0.18, 0.36).max(sil_base),
            w_rad: if use_radius_prior { rad_base * 1.2 } else { 0.0 },
            w_rot: if any_locked { 0.0 } else { pose_base * 1.5 },
            w_t: if any_locked { 0.0 } else { pose_base * 1.5 },
        }
    } else if obs_cnt >= 10 {
        ViewPriors {
            w_sil: (sil_base * 2.4).clamp(0.28, 0.48),
            w_rad: if use_radius_prior { rad_base * 1.4 } else { 0.0 },
            w_rot: if any_locked { 0.06 } else { (pose_base * 3.0).max(0.08) },
            w_t: if any_locked { 0.06 } else { (pose_base * 3.0).max(0.08) },
        }
    } else {
        ViewPriors {
            w_sil: 0.62,
            w_rad: if use_radius_prior { (rad_base * 1.8).max(4.5) } else { 0.0 },
            w_rot: 0.72,
            w_t: 0.72,
        }
    }
}

#[inline]
pub(super) fn contour_grad_weight(gray: &Gray, u: f64, v: f64) -> f64 {
    if u >= 2.0 && v >= 2.0 && u < gray.w as f64 - 3.0 && v < gray.h as f64 - 3.0 {
        let (_, gx, gy) = gray.sample_bicubic_with_grad(u, v);
        (0.75 + 4.5 * gx.hypot(gy)).clamp(0.75, 1.30)
    } else {
        1.0
    }
}

/// Values that remain fixed while a proposed update is compared to the current state.
pub(super) struct Objective<'a> {
    pub(super) constraints: &'a Constraints<'a>,
    pub(super) poses0: &'a [CameraPose],
    pub(super) tracks: &'a [BaTrack],
    pub(super) ch_pts: &'a [V3],
    pub(super) priors: &'a [ViewPriors],
    pub(super) orbit: &'a Orbit,
    pub(super) free_sphere: bool,
    pub(super) loss: LossKind,
}

impl Objective<'_> {
    pub(super) fn cost(&self, rs: &[M3], ts: &[V3], xs: &[V3], sphere_c: &V3, sphere_r: f64) -> Option<f64> {
        let Self { constraints, poses0, tracks, ch_pts, priors, orbit, free_sphere, loss } = *self;
        let Constraints { poses_ref, deadzone_rad, sdirs, obs_sup, fields, grays, up, .. } = *constraints;
        let Orbit { slope: r_slope, intercept: r_int, sigma: r_sigma, median: med_r, .. } = *orbit;
        let feat_cost: Option<f64> = tracks
            .par_iter()
            .enumerate()
            .map(|(j, tr)| {
                let mut acc = 0.0_f64;
                let x = &xs[j];
                for (oi, &(v, _, uv)) in tr.obs.iter().enumerate() {
                    let ow = tr.weights.get(oi).copied().unwrap_or(1.0);
                    let p0 = &poses0[v];
                    let rx = mv3(&rs[v], x);
                    let xc = [rx[0] + ts[v][0], rx[1] + ts[v][1], rx[2] + ts[v][2]];
                    if xc[2].is_nan() || xc[2] <= 1e-4 {
                        return None;
                    }
                    let xn = xc[0] / xc[2];
                    let yn = xc[1] / xc[2];
                    let d = p0.distort_normalized(xn, yn);
                    let du = p0.focal * d[0] + p0.cx - uv[0];
                    let dv = p0.fy() * d[1] + p0.cy - uv[1];
                    acc += ow * loss.cost_w(du * du + dv * dv).0;
                }
                Some(acc)
            })
            .collect::<Option<Vec<_>>>()
            .map(|costs| costs.into_iter().sum());
        let mut cost = feat_cost?;
        let deg1 = 1.0_f64.to_radians();
        let sil_loss = LossKind::Huber(2.0);
        for v in 0..rs.len() {
            let p0 = &poses0[v];
            let pr = &priors[v];
            if pr.w_sil > 0.0 && !ch_pts.is_empty() {
                let mut max_s = [f64::NEG_INFINITY; SUPPORT_DIRS];
                let mut max_uv = [[0.0; 2]; SUPPORT_DIRS];
                for p in ch_pts {
                    let rx = mv3(&rs[v], p);
                    let xc = [rx[0] + ts[v][0], rx[1] + ts[v][1], rx[2] + ts[v][2]];
                    if xc[2] <= 1e-4 {
                        continue;
                    }
                    let d = p0.distort_normalized(xc[0] / xc[2], xc[1] / xc[2]);
                    let u = p0.focal * d[0] + p0.cx;
                    let vv = p0.fy() * d[1] + p0.cy;
                    for k in 0..SUPPORT_DIRS {
                        let s = sdirs[k][0] * u + sdirs[k][1] * vv;
                        if s > max_s[k] {
                            max_s[k] = s;
                            max_uv[k] = [u, vv];
                        }
                    }
                }
                let fld = fields[v].as_ref();
                let sw = pr.w_sil * (32.0 / SUPPORT_DIRS as f64).sqrt();
                for k in 0..SUPPORT_DIRS {
                    if max_s[k].is_finite() {
                        let e = sw * (max_s[k] - obs_sup[v][k]);
                        cost += sil_loss.cost_w(e * e).0;
                        if let Some(field) = fld {
                            let sdf = field.at(max_uv[k][0], max_uv[k][1]);
                            if sdf.abs() <= 5.0 {
                                let gw = contour_grad_weight(&grays[v], max_uv[k][0], max_uv[k][1]);
                                let ec = 0.35 * sw * gw * sdf;
                                cost += sil_loss.cost_w(ec * ec).0;
                            }
                        }
                    }
                }
            }
            if pr.w_rad > 0.0 {
                let rt = tr3(&rs[v]);
                let c = mv3(&rt, &[-ts[v][0], -ts[v][1], -ts[v][2]]);
                let rel = sub(&c, sphere_c);
                let dist = norm(&rel).max(1e-9);
                let e = if free_sphere {
                    pr.w_rad * (dist - sphere_r) / r_sigma
                } else {
                    let el = (dot(&rel, up) / dist).clamp(-1.0, 1.0).asin();
                    pr.w_rad * (dist - (r_slope * el + r_int)) / r_sigma
                };
                cost += sil_loss.cost_w(e * e).0;
            }
            if pr.w_rot > 0.0 || pr.w_t > 0.0 {
                let r_rel = mul3(&rs[v], &tr3(&p0.r_w2c));
                let w_err = log_so3(&r_rel);
                let sr = pr.w_rot / deg1;
                let st = pr.w_t / (0.02 * med_r);
                for k in 0..3 {
                    let re = sr * w_err[k];
                    let te = st * (ts[v][k] - p0.t_w2c[k]);
                    cost += re * re + te * te;
                }
            }
            if deadzone_rad > 0.0 {
                let r_ref = mul3(&rs[v], &tr3(&poses_ref[v].r_w2c));
                let w_ref = log_so3(&r_ref);
                let th = norm(&w_ref);
                if th > deadzone_rad {
                    let e = (th - deadzone_rad) * (6.0 / deg1);
                    cost += e * e;
                }
            }
        }
        cost.is_finite().then_some(cost)
    }
}
