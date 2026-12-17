//! Recover cylinder dimensions and propagate limb uncertainty.
struct CylinderEvidence {
    sin_th: f64,
    sigma_sin_th: f64,
    sep_px: f64,
    sep_sigma_px: f64,
    tilt_deg: f64,
    tilt_sigma_deg: f64,
    rms_px: f64,
}

use super::statistics::quad_cov2;
use super::{CylinderConstraint, CylinderLimbFit, CylinderLimbObservation, EdgePairFit};
use crate::geom::{cross, dot, mv3, norm, sub, unit, Camera, RAD, V2, V3};
fn line_from_segment(seg: [[f64; 2]; 2], inside: [f64; 2]) -> Option<[f64; 3]> {
    let dx = seg[1][0] - seg[0][0];
    let dy = seg[1][1] - seg[0][1];
    let l = dx.hypot(dy);
    if l.is_nan() || l <= 1e-9 {
        return None;
    }
    let mut a = -dy / l;
    let mut b = dx / l;
    let mut c = -(a * seg[0][0] + b * seg[0][1]);
    if a * inside[0] + b * inside[1] + c < 0.0 {
        a = -a;
        b = -b;
        c = -c;
    }
    Some([a, b, c])
}

fn plane_normal_cam(line: [f64; 3], f: f64, cx: f64, cy: f64) -> V3 {
    unit(&[f * line[0], f * line[1], line[0] * cx + line[1] * cy + line[2]])
}

fn limbs_sin_theta_and_tilt(
    left: [[f64; 2]; 2],
    right: [[f64; 2]; 2],
    f_px: f64,
    cx: f64,
    cy: f64,
) -> Option<(f64, f64)> {
    let top_mid = [0.5 * (left[0][0] + right[0][0]), 0.5 * (left[0][1] + right[0][1])];
    let bot_mid = [0.5 * (left[1][0] + right[1][0]), 0.5 * (left[1][1] + right[1][1])];
    let mid = [0.5 * (top_mid[0] + bot_mid[0]), 0.5 * (top_mid[1] + bot_mid[1])];
    let l_l = line_from_segment(left, mid)?;
    let l_r = line_from_segment(right, mid)?;
    let n_l = plane_normal_cam(l_l, f_px, cx, cy);
    let n_r = plane_normal_cam(l_r, f_px, cx, cy);
    let sum_n = [n_l[0] + n_r[0], n_l[1] + n_r[1], n_l[2] + n_r[2]];
    let diff_n = [n_l[0] - n_r[0], n_l[1] - n_r[1], n_l[2] - n_r[2]];
    let half_angle = norm(&sum_n).atan2(norm(&diff_n));
    let sin_th = half_angle.sin();
    if !(sin_th > 1e-12 && sin_th < 1.0 - 1e-9) {
        return None;
    }
    let mut axis = unit(&cross(&n_l, &n_r));
    let r_top = unit(&[(top_mid[0] - cx) / f_px, (top_mid[1] - cy) / f_px, 1.0]);
    let r_bot = unit(&[(bot_mid[0] - cx) / f_px, (bot_mid[1] - cy) / f_px, 1.0]);
    let c_obs = cross(&r_bot, &r_top);
    let c_ax = cross(&r_bot, &axis);
    if dot(&c_obs, &c_ax) < 0.0 {
        axis = [-axis[0], -axis[1], -axis[2]];
    }
    let tilt_deg = axis[2].clamp(-1.0, 1.0).asin() * RAD;
    Some((sin_th, tilt_deg))
}

fn perturb_segment(seg: [[f64; 2]; 2], mu: [f64; 2], n: [f64; 2], dd: f64, da: f64) -> [[f64; 2]; 2] {
    let dx = seg[1][0] - seg[0][0];
    let dy = seg[1][1] - seg[0][1];
    let l = dx.hypot(dy).max(1e-9);
    let t = [dx / l, dy / l];
    let (s, c) = da.sin_cos();
    let t2 = [c * t[0] - s * n[0], c * t[1] - s * n[1]];
    let mu2 = [mu[0] + dd * n[0], mu[1] + dd * n[1]];
    let u0 = (seg[0][0] - mu[0]) * t[0] + (seg[0][1] - mu[1]) * t[1];
    let u1 = (seg[1][0] - mu[0]) * t[0] + (seg[1][1] - mu[1]) * t[1];
    [[mu2[0] + u0 * t2[0], mu2[1] + u0 * t2[1]], [mu2[0] + u1 * t2[0], mu2[1] + u1 * t2[1]]]
}

fn finish_cylinder_fit(
    CylinderEvidence { sin_th, sigma_sin_th, sep_px, sep_sigma_px, tilt_deg, tilt_sigma_deg, rms_px }: CylinderEvidence,
    constraint: CylinderConstraint,
) -> crate::error::Result<CylinderLimbFit> {
    if !(sin_th > 1e-12 && sin_th < 1.0 - 1e-9) {
        return Err("cylinder angular half-width out of valid range".into());
    }
    let half_angle_rad = sin_th.asin();
    let limb_sys_px = (0.35 / sep_px.max(4.0)).min(0.035);
    let eff_sep_sigma = sep_sigma_px.hypot(limb_sys_px);
    let eff_sigma_sin = sigma_sin_th.hypot(sin_th * limb_sys_px / sep_px.max(1.0));
    match constraint {
        CylinderConstraint::KnownRange { range_m, range_sigma_m } => {
            if !(range_m > 0.0 && range_m.is_finite()) {
                return Err("range_m must be positive and finite".into());
            }
            let r_sig = range_sigma_m.max(0.0);
            let diameter_m = 2.0 * range_m * sin_th;
            let d_from_ang = 2.0 * range_m * eff_sigma_sin;
            let d_from_rng = 2.0 * sin_th * r_sig;
            let diameter_sigma_m = d_from_ang.hypot(d_from_rng);
            Ok(CylinderLimbFit {
                diameter_m,
                diameter_sigma_m,
                range_m,
                range_sigma_m: r_sig,
                half_angle_rad,
                separation_px: sep_px,
                separation_sigma_px: eff_sep_sigma,
                tilt_deg,
                tilt_sigma_deg,
                rms_px,
            })
        }
        CylinderConstraint::KnownDiameter { diameter_m, diameter_sigma_m } => {
            if !(diameter_m > 0.0 && diameter_m.is_finite()) {
                return Err("diameter_m must be positive and finite".into());
            }
            let d_sig = diameter_sigma_m.max(0.0);
            let range_m = 0.5 * diameter_m / sin_th;
            let r_from_ang = 0.5 * diameter_m * eff_sigma_sin / (sin_th * sin_th);
            let r_from_diam = 0.5 * d_sig / sin_th;
            let range_sigma_m = r_from_ang.hypot(r_from_diam);
            Ok(CylinderLimbFit {
                diameter_m,
                diameter_sigma_m: d_sig,
                range_m,
                range_sigma_m,
                half_angle_rad,
                separation_px: sep_px,
                separation_sigma_px: eff_sep_sigma,
                tilt_deg,
                tilt_sigma_deg,
                rms_px,
            })
        }
    }
}

pub fn solve_vertical_cylinder_limbs(
    obs: &CylinderLimbObservation,
    f_px: f64,
    principal: Option<[f64; 2]>,
    constraint: CylinderConstraint,
) -> crate::error::Result<CylinderLimbFit> {
    if !(f_px > 1.0 && f_px.is_finite()) {
        return Err("f_px must be finite and > 1.0".into());
    }
    let pp = principal.unwrap_or(obs.midpoint);
    let (sin_th, tilt_deg) = limbs_sin_theta_and_tilt(obs.left_edge, obs.right_edge, f_px, pp[0], pp[1])
        .ok_or_else(|| "degenerate cylinder limb geometry".to_string())?;
    let eps_d = 1e-4;
    let eps_a = 1e-6;
    let eval_lr = |l: [[f64; 2]; 2], r: [[f64; 2]; 2]| -> (f64, f64) {
        limbs_sin_theta_and_tilt(l, r, f_px, pp[0], pp[1]).unwrap_or((sin_th, tilt_deg))
    };
    let (sp, tp) =
        eval_lr(perturb_segment(obs.left_edge, obs.mu_left, obs.n_left, eps_d, 0.0), obs.right_edge);
    let (sm, tm) =
        eval_lr(perturb_segment(obs.left_edge, obs.mu_left, obs.n_left, -eps_d, 0.0), obs.right_edge);
    let dsl_d = (sp - sm) / (2.0 * eps_d);
    let dtl_d = (tp - tm) / (2.0 * eps_d);

    let (sp, tp) =
        eval_lr(perturb_segment(obs.left_edge, obs.mu_left, obs.n_left, 0.0, eps_a), obs.right_edge);
    let (sm, tm) =
        eval_lr(perturb_segment(obs.left_edge, obs.mu_left, obs.n_left, 0.0, -eps_a), obs.right_edge);
    let dsl_a = (sp - sm) / (2.0 * eps_a);
    let dtl_a = (tp - tm) / (2.0 * eps_a);

    let (sp, tp) =
        eval_lr(obs.left_edge, perturb_segment(obs.right_edge, obs.mu_right, obs.n_right, eps_d, 0.0));
    let (sm, tm) =
        eval_lr(obs.left_edge, perturb_segment(obs.right_edge, obs.mu_right, obs.n_right, -eps_d, 0.0));
    let dsr_d = (sp - sm) / (2.0 * eps_d);
    let dtr_d = (tp - tm) / (2.0 * eps_d);

    let (sp, tp) =
        eval_lr(obs.left_edge, perturb_segment(obs.right_edge, obs.mu_right, obs.n_right, 0.0, eps_a));
    let (sm, tm) =
        eval_lr(obs.left_edge, perturb_segment(obs.right_edge, obs.mu_right, obs.n_right, 0.0, -eps_a));
    let dsr_a = (sp - sm) / (2.0 * eps_a);
    let dtr_a = (tp - tm) / (2.0 * eps_a);

    let var_sin =
        (quad_cov2([dsl_d, dsl_a], obs.cov_left) + quad_cov2([dsr_d, dsr_a], obs.cov_right)).max(0.0);
    let var_tilt =
        (quad_cov2([dtl_d, dtl_a], obs.cov_left) + quad_cov2([dtr_d, dtr_a], obs.cov_right)).max(0.0);
    finish_cylinder_fit(
        CylinderEvidence {
            sin_th,
            sigma_sin_th: var_sin.sqrt(),
            sep_px: obs.mid_width_px,
            sep_sigma_px: obs.sigma_px,
            tilt_deg,
            tilt_sigma_deg: var_tilt.sqrt(),
            rms_px: obs.rms_px,
        },
        constraint,
    )
}

pub fn solve_vertical_cylinder_from_edge_pair(
    fit: &EdgePairFit,
    f_px: f64,
    principal: Option<[f64; 2]>,
    constraint: CylinderConstraint,
) -> crate::error::Result<CylinderLimbFit> {
    if !(f_px > 1.0 && f_px.is_finite()) {
        return Err("f_px must be finite and > 1.0".into());
    }
    let pp = principal.unwrap_or(fit.midpoint);
    let (sin_th, tilt_deg) = limbs_sin_theta_and_tilt(fit.edge_a, fit.edge_b, f_px, pp[0], pp[1])
        .ok_or_else(|| "degenerate parallel edge-pair geometry".to_string())?;
    let eps = 1e-4;
    let shift = |seg: [[f64; 2]; 2], s: f64| -> [[f64; 2]; 2] {
        [
            [seg[0][0] + s * fit.normal[0], seg[0][1] + s * fit.normal[1]],
            [seg[1][0] + s * fit.normal[0], seg[1][1] + s * fit.normal[1]],
        ]
    };
    let sp = limbs_sin_theta_and_tilt(
        shift(fit.edge_a, -0.5 * eps),
        shift(fit.edge_b, 0.5 * eps),
        f_px,
        pp[0],
        pp[1],
    )
    .map_or(sin_th, |x| x.0);
    let sm = limbs_sin_theta_and_tilt(
        shift(fit.edge_a, 0.5 * eps),
        shift(fit.edge_b, -0.5 * eps),
        f_px,
        pp[0],
        pp[1],
    )
    .map_or(sin_th, |x| x.0);
    let dsin_dsep = (sp - sm) / (2.0 * eps);
    let sigma_sin = dsin_dsep.abs() * fit.sigma_px;
    finish_cylinder_fit(
        CylinderEvidence {
            sin_th,
            sigma_sin_th: sigma_sin,
            sep_px: fit.separation_px,
            sep_sigma_px: fit.sigma_px,
            tilt_deg,
            tilt_sigma_deg: 0.0,
            rms_px: fit.rms_px,
        },
        constraint,
    )
}

fn horizontal_sin_theta_from_rays(cam: &Camera, pa: V2, pb: V2) -> Option<f64> {
    let ra = cam.ray(&pa);
    let rb = cam.ray(&pb);
    let na = ra[0].hypot(ra[1]);
    let nb = rb[0].hypot(rb[1]);
    if !(na > 1e-6 && nb > 1e-6) {
        return None;
    }
    let ha = [ra[0] / na, ra[1] / na];
    let hb = [rb[0] / nb, rb[1] / nb];
    let diff = (ha[0] - hb[0]).hypot(ha[1] - hb[1]);
    let sum = (ha[0] + hb[0]).hypot(ha[1] + hb[1]);
    let half_ang = diff.atan2(sum);
    let sin_th = half_ang.sin();
    (sin_th > 1e-12 && sin_th < 1.0 - 1e-9).then_some(sin_th)
}

pub fn solve_vertical_cylinder_from_camera(
    fit: &EdgePairFit,
    cam: &Camera,
    axis_point: V3,
) -> crate::error::Result<CylinderLimbFit> {
    let center = cam.center();
    let d_vec = sub(&axis_point, &center);
    let range_m = d_vec[0].hypot(d_vec[1]);
    if range_m.is_nan() || range_m <= 1e-6 {
        return Err("camera center coincides with cylinder axis".into());
    }
    let ma = [0.5 * (fit.edge_a[0][0] + fit.edge_a[1][0]), 0.5 * (fit.edge_a[0][1] + fit.edge_a[1][1])];
    let mb = [0.5 * (fit.edge_b[0][0] + fit.edge_b[1][0]), 0.5 * (fit.edge_b[0][1] + fit.edge_b[1][1])];
    let sin_th = horizontal_sin_theta_from_rays(cam, ma, mb)
        .ok_or_else(|| "cylinder limb rays are nearly vertical or degenerate".to_string())?;
    let eps = 1e-4;
    let sp = horizontal_sin_theta_from_rays(
        cam,
        [ma[0] - 0.5 * eps * fit.normal[0], ma[1] - 0.5 * eps * fit.normal[1]],
        [mb[0] + 0.5 * eps * fit.normal[0], mb[1] + 0.5 * eps * fit.normal[1]],
    )
    .unwrap_or(sin_th);
    let sm = horizontal_sin_theta_from_rays(
        cam,
        [ma[0] + 0.5 * eps * fit.normal[0], ma[1] + 0.5 * eps * fit.normal[1]],
        [mb[0] - 0.5 * eps * fit.normal[0], mb[1] - 0.5 * eps * fit.normal[1]],
    )
    .unwrap_or(sin_th);
    let sigma_sin = ((sp - sm) / (2.0 * eps)).abs() * fit.sigma_px;
    let up_cam = mv3(&cam.r, &[0.0, 0.0, 1.0]);
    let tilt_deg = up_cam[2].clamp(-1.0, 1.0).asin() * RAD;
    finish_cylinder_fit(
        CylinderEvidence {
            sin_th,
            sigma_sin_th: sigma_sin,
            sep_px: fit.separation_px,
            sep_sigma_px: fit.sigma_px,
            tilt_deg,
            tilt_sigma_deg: 0.0,
            rms_px: fit.rms_px,
        },
        CylinderConstraint::KnownRange { range_m, range_sigma_m: 0.0 },
    )
}

pub fn solve_vertical_cylinder_limbs_from_camera(
    obs: &CylinderLimbObservation,
    cam: &Camera,
    axis_point: V3,
) -> crate::error::Result<CylinderLimbFit> {
    let center = cam.center();
    let d_vec = sub(&axis_point, &center);
    let range_m = d_vec[0].hypot(d_vec[1]);
    if range_m.is_nan() || range_m <= 1e-6 {
        return Err("camera center coincides with cylinder axis".into());
    }
    let ml = [
        0.5 * (obs.left_edge[0][0] + obs.left_edge[1][0]),
        0.5 * (obs.left_edge[0][1] + obs.left_edge[1][1]),
    ];
    let mr = [
        0.5 * (obs.right_edge[0][0] + obs.right_edge[1][0]),
        0.5 * (obs.right_edge[0][1] + obs.right_edge[1][1]),
    ];
    let sin_th = horizontal_sin_theta_from_rays(cam, ml, mr)
        .ok_or_else(|| "cylinder limb rays are nearly vertical or degenerate".to_string())?;
    let sep_vec = [mr[0] - ml[0], mr[1] - ml[1]];
    let sep_len = sep_vec[0].hypot(sep_vec[1]).max(1e-9);
    let n = [sep_vec[0] / sep_len, sep_vec[1] / sep_len];
    let eps = 1e-4;
    let sp = horizontal_sin_theta_from_rays(
        cam,
        [ml[0] - 0.5 * eps * n[0], ml[1] - 0.5 * eps * n[1]],
        [mr[0] + 0.5 * eps * n[0], mr[1] + 0.5 * eps * n[1]],
    )
    .unwrap_or(sin_th);
    let sm = horizontal_sin_theta_from_rays(
        cam,
        [ml[0] + 0.5 * eps * n[0], ml[1] + 0.5 * eps * n[1]],
        [mr[0] - 0.5 * eps * n[0], mr[1] - 0.5 * eps * n[1]],
    )
    .unwrap_or(sin_th);
    let sigma_sin = ((sp - sm) / (2.0 * eps)).abs() * obs.sigma_px;
    let up_cam = mv3(&cam.r, &[0.0, 0.0, 1.0]);
    let tilt_deg = up_cam[2].clamp(-1.0, 1.0).asin() * RAD;
    finish_cylinder_fit(
        CylinderEvidence {
            sin_th,
            sigma_sin_th: sigma_sin,
            sep_px: obs.mid_width_px,
            sep_sigma_px: obs.sigma_px,
            tilt_deg,
            tilt_sigma_deg: 0.0,
            rms_px: obs.rms_px,
        },
        CylinderConstraint::KnownRange { range_m, range_sigma_m: 0.0 },
    )
}
