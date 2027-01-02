//! Lens priors and observability heuristics from scene and view diversity.
pub struct CalibrationEvidence {
    pub registered: usize,
    pub rot_span: f64,
    pub roll_span: f64,
    pub thickness: f64,
    pub n_obs: usize,
}

use super::BaLens;

pub fn lens_params(pose: &crate::auto_types::CameraPose) -> [f64; 7] {
    [pose.focal, pose.cx, pose.cy, pose.k1, pose.k2, pose.p1, pose.p2]
}

pub fn lens_aspect(pose: &crate::auto_types::CameraPose) -> f64 {
    if pose.focal > 0.0 && pose.focal.is_finite() {
        pose.fy() / pose.focal
    } else {
        1.0
    }
}

pub(super) fn sym3_eigenvalues_and_min_vec(m: [f64; 6]) -> ([f64; 3], [f64; 3]) {
    let mut a = [[m[0], m[1], m[2]], [m[1], m[3], m[4]], [m[2], m[4], m[5]]];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..18 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-18 {
            break;
        }
        let diff = a[q][q] - a[p][p];
        let t = if diff.abs() < 1e-30 {
            1.0
        } else {
            let phi = diff / (2.0 * a[p][q]);
            let s = if phi >= 0.0 { 1.0 } else { -1.0 };
            s / (phi.abs() + (1.0 + phi * phi).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let tau = s / (1.0 + c);
        let apq = a[p][q];
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        a[p][p] -= t * apq;
        a[q][q] += t * apq;
        for (r, row) in a.into_iter().enumerate() {
            if r != p && r != q {
                let arp = row[p];
                let arq = row[q];
                a[r][p] = arp - s * (arq + tau * arp);
                a[p][r] = a[r][p];
                a[r][q] = arq + s * (arp - tau * arq);
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = vrp - s * (vrq + tau * vrp);
            row[q] = vrq + s * (vrp - tau * vrq);
        }
    }
    let mut ord = [(a[0][0], 0usize), (a[1][1], 1usize), (a[2][2], 2usize)];
    ord.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    let k = ord[0].1;
    let nv = [v[0][k], v[1][k], v[2][k]];
    let nl = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt().max(1e-12);
    ([ord[0].0.max(0.0), ord[1].0.max(0.0), ord[2].0.max(0.0)], [nv[0] / nl, nv[1] / nl, nv[2] / nl])
}

pub fn point_cloud_thickness(points: &[[f64; 3]]) -> f64 {
    if points.len() < 12 {
        return 0.0;
    }
    let mut xs: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[0]).collect();
    let mut ys: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[1]).collect();
    let mut zs: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[2]).collect();
    if xs.len() < 12 {
        return 0.0;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = [xs[xs.len() / 2], ys[ys.len() / 2], zs[zs.len() / 2]];
    let mut dists: Vec<f64> = points
        .iter()
        .filter(|p| p.iter().all(|v| v.is_finite()))
        .map(|p| ((p[0] - med[0]).powi(2) + (p[1] - med[1]).powi(2) + (p[2] - med[2]).powi(2)).sqrt())
        .collect();
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let cut = dists[(dists.len() * 65) / 100].max(1e-9);
    let mut mean = [0.0; 3];
    let mut core: Vec<[f64; 3]> = Vec::new();
    for &p in points {
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let d = ((p[0] - med[0]).powi(2) + (p[1] - med[1]).powi(2) + (p[2] - med[2]).powi(2)).sqrt();
        if d <= cut {
            mean[0] += p[0];
            mean[1] += p[1];
            mean[2] += p[2];
            core.push(p);
        }
    }
    if core.len() < 12 {
        return 0.0;
    }
    let cnt = core.len() as f64;
    mean[0] /= cnt;
    mean[1] /= cnt;
    mean[2] /= cnt;
    let mut cov = [0.0; 6];
    for p in &core {
        let dx = p[0] - mean[0];
        let dy = p[1] - mean[1];
        let dz = p[2] - mean[2];
        cov[0] += dx * dx;
        cov[1] += dx * dy;
        cov[2] += dx * dz;
        cov[3] += dy * dy;
        cov[4] += dy * dz;
        cov[5] += dz * dz;
    }
    let (evals, nvec) = sym3_eigenvalues_and_min_vec(cov);
    if evals[2].is_nan() || evals[2] <= 1e-18 {
        return 0.0;
    }
    let mut n_abs: Vec<f64> = core
        .iter()
        .map(|p| ((p[0] - mean[0]) * nvec[0] + (p[1] - mean[1]) * nvec[1] + (p[2] - mean[2]) * nvec[2]).abs())
        .collect();
    let mut r_abs: Vec<f64> = core
        .iter()
        .map(|p| ((p[0] - mean[0]).powi(2) + (p[1] - mean[1]).powi(2) + (p[2] - mean[2]).powi(2)).sqrt())
        .collect();
    n_abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    r_abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad_n = n_abs[n_abs.len() / 2];
    let mad_r = r_abs[r_abs.len() / 2].max(1e-9);
    (mad_n / mad_r).min((evals[0] / evals[2]).sqrt())
}

pub fn roll_span_rad(rots: &[[f64; 9]]) -> f64 {
    if rots.len() < 2 {
        return 0.0;
    }
    let mut best = 0.0f64;
    for i in 0..rots.len() {
        let r0 = rots[i];
        for r in &rots[i + 1..] {
            let r00 = r[0] * r0[0] + r[1] * r0[1] + r[2] * r0[2];
            let r01 = r[0] * r0[3] + r[1] * r0[4] + r[2] * r0[5];
            let r10 = r[3] * r0[0] + r[4] * r0[1] + r[5] * r0[2];
            let r11 = r[3] * r0[3] + r[4] * r0[4] + r[5] * r0[5];
            let a = (r10 - r01).atan2(r00 + r11).abs();
            if a > best {
                best = a;
            }
        }
    }
    best
}

pub fn calibrate_lens(
    mut p: [f64; 7],
    width: f64,
    height: f64,
    CalibrationEvidence { registered, rot_span, roll_span, thickness, n_obs }: CalibrationEvidence,
) -> BaLens {
    let d = width.max(height).max(1.0);
    let high_rot = rot_span >= 12f64.to_radians();
    let full_3d = rot_span >= 18f64.to_radians() && roll_span >= 22f64.to_radians() && thickness >= 0.08;
    if !high_rot {
        p[1] = (width - 1.0) / 2.0;
        p[2] = (height - 1.0) / 2.0;
        p[4] = 0.0;
    }
    if !full_3d {
        p[5] = 0.0;
        p[6] = 0.0;
    }
    let obs_scale = ((n_obs as f64 / 4000.0).max(1.0)).sqrt();
    let c_sigma = 0.03 * d / obs_scale.sqrt();
    let k2_sigma = if full_3d { 0.8 } else { 0.5 / obs_scale.sqrt() };
    let mut l = BaLens {
        p,
        free: [false; 7],
        prior: [p[0], (width - 1.0) / 2.0, (height - 1.0) / 2.0, 0.0, 0.0, 0.0, 0.0],
        sigma: [
            0.35 * p[0],
            c_sigma,
            c_sigma,
            if high_rot { 0.5 } else { 0.15 },
            k2_sigma,
            0.0022 / obs_scale,
            0.0022 / obs_scale,
        ],
        aspect: 1.0,
        aspect_free: false,
        aspect_prior: 1.0,
        aspect_sigma: 0.0035 / obs_scale,
        physical: None,
    };
    if registered >= 3 {
        l.free[0] = true;
        l.free[3] = true;
        l.free[4] = high_rot;
    }
    if high_rot && (registered >= 10 || (full_3d && registered >= 6)) {
        l.free[1] = true;
        l.free[2] = true;
    }
    if registered >= 8 && full_3d {
        l.free[5] = true;
        l.free[6] = true;
        l.aspect_free = true;
    }
    l
}

pub fn self_calibration_lens_with_diversity(
    p: [f64; 7],
    width: f64,
    height: f64,
    registered: usize,
    rot_span: f64,
) -> BaLens {
    calibrate_lens(
        p,
        width,
        height,
        crate::ba::CalibrationEvidence {
            registered,
            rot_span,
            roll_span: rot_span,
            thickness: 0.5,
            n_obs: 4000,
        },
    )
}

pub fn self_calibration_lens(p: [f64; 7], width: f64, height: f64, registered: usize) -> BaLens {
    self_calibration_lens_with_diversity(p, width, height, registered, 1.0)
}

pub(super) fn rot_span_rad(rots: &[[f64; 9]]) -> f64 {
    if rots.len() < 2 {
        return 0.0;
    }
    let mut best = 0.0f64;
    for i in 0..rots.len() {
        let r0 = rots[i];
        for r in &rots[i + 1..] {
            let tr = r[0] * r0[0]
                + r[1] * r0[1]
                + r[2] * r0[2]
                + r[3] * r0[3]
                + r[4] * r0[4]
                + r[5] * r0[5]
                + r[6] * r0[6]
                + r[7] * r0[7]
                + r[8] * r0[8];
            let a = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
            if a > best {
                best = a;
            }
        }
    }
    best
}

/// Compatibility entry point for existing callers. New code should use [calibrate_lens].
#[expect(clippy::too_many_arguments, reason = "Keep the public positional API source-compatible")]
pub fn self_calibration_lens_with_geometry(
    p: [f64; 7],
    width: f64,
    height: f64,
    registered: usize,
    rot_span: f64,
    roll_span: f64,
    thickness: f64,
    n_obs: usize,
) -> BaLens {
    calibrate_lens(
        p,
        width,
        height,
        CalibrationEvidence { registered, rot_span, roll_span, thickness, n_obs },
    )
}
