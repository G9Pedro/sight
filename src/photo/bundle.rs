//! Assemble, solve and accept damped joint camera and track updates.

type PoseProjection = (V2, [[f64; 6]; 2], [[f64; 3]; 2]);
type CameraContribution = (usize, [f64; 36], [f64; 6], [[f64; 3]; 6]);
type TrackContribution = (Vec<CameraContribution>, [[f64; 3]; 3], [f64; 3]);

use super::objective::{contour_grad_weight, log_so3, view_priors_for, LossKind, Objective, ViewPriors};
use super::orbit::{Orbit, OrbitConstraint};
use super::{inv3_mat, BaTrack, Constraints, SUPPORT_DIRS};
use crate::auto_types::CameraPose;
use crate::geom::{add, cross, dot, mul3, mv3, norm, rodrigues, sub, tr3, M3, V2, V3};
use crate::linalg::{chol_solve, chol_solve_lower, cholesky_lower_inplace, cholesky_ridged, Mat};
use crate::scheduler::prelude::*;

#[inline]
fn proj_jac_pose(r: &M3, t: &V3, p0: &CameraPose, x: &V3) -> Option<PoseProjection> {
    let rx = mv3(r, x);
    let xc = [rx[0] + t[0], rx[1] + t[1], rx[2] + t[2]];
    if xc[2].is_nan() || xc[2] <= 1e-6 {
        return None;
    }
    let iz = 1.0 / xc[2];
    let xn = xc[0] * iz;
    let yn = xc[1] * iz;
    let fx = p0.focal;
    let fy = p0.fy();
    let (k1, k2, p1, p2) = (p0.k1, p0.k2, p0.p1, p0.p2);
    let r2 = xn * xn + yn * yn;
    let rad = 1.0 + k1 * r2 + k2 * r2 * r2;
    let drad = k1 + 2.0 * k2 * r2;
    let dxp = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
    let dyp = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
    let uv = [fx * dxp + p0.cx, fy * dyp + p0.cy];
    if !uv[0].is_finite() || !uv[1].is_finite() {
        return None;
    }
    let a = rad + 2.0 * xn * xn * drad + 2.0 * p1 * yn + 6.0 * p2 * xn;
    let b = 2.0 * xn * yn * drad + 2.0 * p1 * xn + 2.0 * p2 * yn;
    let d = rad + 2.0 * yn * yn * drad + 6.0 * p1 * yn + 2.0 * p2 * xn;
    let g0 = [fx * a * iz, fx * b * iz, -fx * (a * xn + b * yn) * iz];
    let g1 = [fy * b * iz, fy * d * iz, -fy * (b * xn + d * yn) * iz];
    let mut jc = [[0.0; 6]; 2];
    let mut jp = [[0.0; 3]; 2];
    for (row, g) in [g0, g1].iter().enumerate() {
        jc[row][0] = g[2] * rx[1] - g[1] * rx[2];
        jc[row][1] = g[0] * rx[2] - g[2] * rx[0];
        jc[row][2] = g[1] * rx[0] - g[0] * rx[1];
        jc[row][3] = g[0];
        jc[row][4] = g[1];
        jc[row][5] = g[2];
        for k in 0..3 {
            jp[row][k] = g[0] * r[k] + g[1] * r[3 + k] + g[2] * r[6 + k];
        }
    }
    Some((uv, jc, jp))
}

pub(super) struct Round {
    pub(super) sil_base: f64,
    pub(super) rad_base: f64,
    pub(super) pose_base: f64,
    pub(super) loss: LossKind,
    pub(super) max_iters: usize,
}

pub(super) fn run_joint_ba(
    poses: &mut [CameraPose],
    constraints: &Constraints<'_>,
    tracks: &mut [BaTrack],
    ch_pts: &[V3],
    orbit: &Orbit,
    round: Round,
) -> bool {
    let Constraints { poses_ref, deadzone_rad, locked, sdirs, obs_sup, fields, grays, up } = *constraints;
    let Orbit {
        center: obj_center,
        slope: r_slope,
        intercept: r_int,
        sigma: r_sigma,
        median: med_r,
        constraint,
    } = *orbit;
    let use_radius_prior = constraint != OrbitConstraint::Unconstrained;
    let is_pure_sphere = constraint == OrbitConstraint::Sphere;
    let Round { sil_base, rad_base, pose_base, loss, max_iters } = round;
    let n = poses.len();
    let m = tracks.len();
    if n < 4 || m < 20 {
        return false;
    }
    let deg1 = 1.0_f64.to_radians();
    let sil_loss = LossKind::Huber(2.0);
    let any_locked = locked.iter().any(|&l| l);

    let poses0 = poses.to_vec();
    let mut rs: Vec<M3> = poses.iter().map(|p| p.r_w2c).collect();
    let mut ts: Vec<V3> = poses.iter().map(|p| p.t_w2c).collect();
    let mut xs: Vec<V3> = tracks.iter().map(|t| t.xyz).collect();
    let mut obs_per_v = vec![0usize; n];
    for tr in tracks.iter() {
        for &(v, _, _) in &tr.obs {
            obs_per_v[v] += 1;
        }
    }
    let priors: Vec<ViewPriors> = (0..n)
        .map(|v| view_priors_for(obs_per_v[v], any_locked, use_radius_prior, sil_base, rad_base, pose_base))
        .collect();

    let free_sphere = use_radius_prior && is_pure_sphere && rad_base > 0.0 && n >= 8;
    let mut sphere_c = obj_center;
    let mut sphere_r = med_r;

    let objective =
        Objective { constraints, poses0: &poses0, tracks, ch_pts, priors: &priors, orbit, free_sphere, loss };
    let Some(mut cur_cost) = objective.cost(&rs, &ts, &xs, &sphere_c, sphere_r) else {
        return false;
    };

    let nc = 6 * n;
    let nd = if free_sphere { nc + 4 } else { nc };
    let mut lambda = 1e-3_f64;

    for _iter in 0..max_iters {
        let track_lin: Vec<TrackContribution> = tracks
            .par_iter()
            .enumerate()
            .map(|(j, tr)| {
                let x = &xs[j];
                let mut hpp = [[0.0_f64; 3]; 3];
                let mut gp = [0.0_f64; 3];
                let mut cp_list = Vec::with_capacity(tr.obs.len());
                for (oi, &(v, _, uv)) in tr.obs.iter().enumerate() {
                    let ow = tr.weights.get(oi).copied().unwrap_or(1.0);
                    let p0 = &poses0[v];
                    let Some((q, jc, jp)) = proj_jac_pose(&rs[v], &ts[v], p0, x) else {
                        continue;
                    };
                    let res = [q[0] - uv[0], q[1] - uv[1]];
                    let e2 = res[0] * res[0] + res[1] * res[1];
                    let w = ow * loss.cost_w(e2).1;
                    let mut ucc = [0.0_f64; 36];
                    let mut gc_v = [0.0_f64; 6];
                    let mut hcp_v = [[0.0_f64; 3]; 6];
                    for row in 0..2 {
                        let r_val = res[row];
                        for a in 0..6 {
                            let ja = jc[row][a];
                            gc_v[a] += w * ja * r_val;
                            for b in a..6 {
                                let val = w * ja * jc[row][b];
                                ucc[a * 6 + b] += val;
                                if a != b {
                                    ucc[b * 6 + a] += val;
                                }
                            }
                            for b in 0..3 {
                                hcp_v[a][b] += w * ja * jp[row][b];
                            }
                        }
                        for a in 0..3 {
                            let ja = jp[row][a];
                            gp[a] += w * ja * r_val;
                            for b in 0..3 {
                                hpp[a][b] += w * ja * jp[row][b];
                            }
                        }
                    }
                    cp_list.push((v, ucc, gc_v, hcp_v));
                }
                (cp_list, hpp, gp)
            })
            .collect();

        let mut h_cc = vec![0.0_f64; nd * nd];
        let mut g_c = vec![0.0_f64; nd];
        let mut h_pp = Vec::with_capacity(m);
        let mut g_p = Vec::with_capacity(m);
        let mut h_cp: Vec<Vec<(usize, [[f64; 3]; 6])>> = Vec::with_capacity(m);

        for (cp_list, hpp, gp) in track_lin {
            let mut stripped = Vec::with_capacity(cp_list.len());
            for (v, ucc, gc_v, hcp_v) in cp_list {
                let bv = 6 * v;
                for a in 0..6 {
                    g_c[bv + a] += gc_v[a];
                    let row_off = (bv + a) * nd + bv;
                    for b in 0..6 {
                        h_cc[row_off + b] += ucc[a * 6 + b];
                    }
                }
                stripped.push((v, hcp_v));
            }
            h_pp.push(hpp);
            g_p.push(gp);
            h_cp.push(stripped);
        }

        for v in 0..n {
            let p0 = &poses0[v];
            let pr = &priors[v];
            let bv = 6 * v;
            if pr.w_sil > 0.0 && !ch_pts.is_empty() {
                let mut best_s = [f64::NEG_INFINITY; SUPPORT_DIRS];
                let mut best_idx = [usize::MAX; SUPPORT_DIRS];
                for (pi, p) in ch_pts.iter().enumerate() {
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
                        if s > best_s[k] {
                            best_s[k] = s;
                            best_idx[k] = pi;
                        }
                    }
                }
                let fld = fields[v].as_ref();
                let sw = pr.w_sil * (32.0 / SUPPORT_DIRS as f64).sqrt();
                for k in 0..SUPPORT_DIRS {
                    let pi = best_idx[k];
                    if pi == usize::MAX {
                        continue;
                    }
                    let Some((q, jc, _)) = proj_jac_pose(&rs[v], &ts[v], p0, &ch_pts[pi]) else {
                        continue;
                    };
                    let res = sw * (best_s[k] - obs_sup[v][k]);
                    let w = sil_loss.cost_w(res * res).1;
                    let mut j_row = [0.0_f64; 6];
                    for a in 0..6 {
                        j_row[a] = sw * (sdirs[k][0] * jc[0][a] + sdirs[k][1] * jc[1][a]);
                    }
                    for a in 0..6 {
                        g_c[bv + a] += w * j_row[a] * res;
                        let row_off = (bv + a) * nd + bv;
                        for b in 0..6 {
                            h_cc[row_off + b] += w * j_row[a] * j_row[b];
                        }
                    }
                    if let Some(field) = fld {
                        let (sdf, du, dv) = field.at_and_grad(q[0], q[1]);
                        if sdf.abs() <= 5.0 {
                            let gw = contour_grad_weight(&grays[v], q[0], q[1]);
                            let sc = 0.35 * sw * gw;
                            let rc = sc * sdf;
                            let wc = sil_loss.cost_w(rc * rc).1;
                            let mut jc_row = [0.0_f64; 6];
                            for a in 0..6 {
                                jc_row[a] = sc * (du * jc[0][a] + dv * jc[1][a]);
                            }
                            for a in 0..6 {
                                g_c[bv + a] += wc * jc_row[a] * rc;
                                let row_off = (bv + a) * nd + bv;
                                for b in 0..6 {
                                    h_cc[row_off + b] += wc * jc_row[a] * jc_row[b];
                                }
                            }
                        }
                    }
                }
            }
            if pr.w_rad > 0.0 {
                let rt = tr3(&rs[v]);
                let c = mv3(&rt, &[-ts[v][0], -ts[v][1], -ts[v][2]]);
                let rel = sub(&c, &sphere_c);
                let dist = norm(&rel).max(1e-9);
                let u_rel = [rel[0] / dist, rel[1] / dist, rel[2] / dist];
                let scale = pr.w_rad / r_sigma;
                if free_sphere {
                    let res = scale * (dist - sphere_r);
                    let w = sil_loss.cost_w(res * res).1;
                    let d_res_dc = [scale * u_rel[0], scale * u_rel[1], scale * u_rel[2]];
                    let a_cam = mv3(&rs[v], &d_res_dc);
                    let j_w = cross(&ts[v], &a_cam);
                    let j_cam = [j_w[0], j_w[1], j_w[2], -a_cam[0], -a_cam[1], -a_cam[2]];
                    let j_sph = [-scale * u_rel[0], -scale * u_rel[1], -scale * u_rel[2], -scale];
                    for a in 0..6 {
                        g_c[bv + a] += w * j_cam[a] * res;
                        let row_off = (bv + a) * nd;
                        for b in 0..6 {
                            h_cc[row_off + bv + b] += w * j_cam[a] * j_cam[b];
                        }
                        for s in 0..4 {
                            let val = w * j_cam[a] * j_sph[s];
                            h_cc[row_off + nc + s] += val;
                            h_cc[(nc + s) * nd + bv + a] += val;
                        }
                    }
                    for s1 in 0..4 {
                        g_c[nc + s1] += w * j_sph[s1] * res;
                        let row_off = (nc + s1) * nd + nc;
                        for s2 in 0..4 {
                            h_cc[row_off + s2] += w * j_sph[s1] * j_sph[s2];
                        }
                    }
                } else {
                    let sin_el = dot(&u_rel, up).clamp(-1.0, 1.0);
                    let el = sin_el.asin();
                    let cos_el = (1.0 - sin_el * sin_el).max(0.0).sqrt().max(0.05);
                    let res = scale * (dist - (r_slope * el + r_int));
                    let w = sil_loss.cost_w(res * res).1;
                    let d_el_dc = [
                        (up[0] - sin_el * u_rel[0]) / (dist * cos_el),
                        (up[1] - sin_el * u_rel[1]) / (dist * cos_el),
                        (up[2] - sin_el * u_rel[2]) / (dist * cos_el),
                    ];
                    let d_res_dc = [
                        scale * (u_rel[0] - r_slope * d_el_dc[0]),
                        scale * (u_rel[1] - r_slope * d_el_dc[1]),
                        scale * (u_rel[2] - r_slope * d_el_dc[2]),
                    ];
                    let a_cam = mv3(&rs[v], &d_res_dc);
                    let j_w = cross(&ts[v], &a_cam);
                    let j_row = [j_w[0], j_w[1], j_w[2], -a_cam[0], -a_cam[1], -a_cam[2]];
                    for a in 0..6 {
                        g_c[bv + a] += w * j_row[a] * res;
                        let row_off = (bv + a) * nd + bv;
                        for b in 0..6 {
                            h_cc[row_off + b] += w * j_row[a] * j_row[b];
                        }
                    }
                }
            }
            if pr.w_rot > 0.0 || pr.w_t > 0.0 {
                let r_rel = mul3(&rs[v], &tr3(&p0.r_w2c));
                let w_err = log_so3(&r_rel);
                let sr = pr.w_rot / deg1;
                let st = pr.w_t / (0.02 * med_r);
                for k in 0..3 {
                    g_c[bv + k] += sr * sr * w_err[k];
                    h_cc[(bv + k) * nd + (bv + k)] += sr * sr;
                    g_c[bv + 3 + k] += st * st * (ts[v][k] - p0.t_w2c[k]);
                    h_cc[(bv + 3 + k) * nd + (bv + 3 + k)] += st * st;
                }
            }
            if deadzone_rad > 0.0 {
                let r_ref = mul3(&rs[v], &tr3(&poses_ref[v].r_w2c));
                let w_ref = log_so3(&r_ref);
                let th = norm(&w_ref);
                if th > deadzone_rad {
                    let hk = 6.0 / deg1;
                    let hk2 = hk * hk;
                    let ex = th - deadzone_rad;
                    let u = [w_ref[0] / th, w_ref[1] / th, w_ref[2] / th];
                    let iso = 0.1 * hk2 * (ex / th);
                    for a in 0..3 {
                        g_c[bv + a] += hk2 * ex * u[a];
                        let row_off = (bv + a) * nd + bv;
                        for b in 0..3 {
                            let val = hk2 * u[a] * u[b] + if a == b { iso } else { 0.0 };
                            h_cc[row_off + b] += val;
                        }
                    }
                }
            }
        }

        let mut accepted = false;
        let prev_cost = cur_cost;
        let mut s_mat = vec![0.0_f64; nd * nd];
        let mut s_chol = vec![0.0_f64; nd * nd];
        let mut rhs = vec![0.0_f64; nd];
        let mut hpp_invs: Vec<Option<[[f64; 3]; 3]>> = vec![None; m];
        for _try in 0..8 {
            s_mat.copy_from_slice(&h_cc);
            rhs.copy_from_slice(&g_c);
            for j in 0..m {
                let mut hp = h_pp[j];
                for (a, row) in hp.iter_mut().enumerate() {
                    row[a] += lambda * row[a].max(1e-5) + 1e-10;
                }
                let Some(inv) = inv3_mat(&hp) else {
                    hpp_invs[j] = None;
                    continue;
                };
                hpp_invs[j] = Some(inv);
                let ig = [
                    inv[0][0] * g_p[j][0] + inv[0][1] * g_p[j][1] + inv[0][2] * g_p[j][2],
                    inv[1][0] * g_p[j][0] + inv[1][1] * g_p[j][1] + inv[1][2] * g_p[j][2],
                    inv[2][0] * g_p[j][0] + inv[2][1] * g_p[j][1] + inv[2][2] * g_p[j][2],
                ];
                let list = &h_cp[j];
                for (ia, &(va, ref ha)) in list.iter().enumerate() {
                    let bva = 6 * va;
                    for a in 0..6 {
                        rhs[bva + a] -= ha[a][0] * ig[0] + ha[a][1] * ig[1] + ha[a][2] * ig[2];
                    }
                    let mut ha_inv = [[0.0_f64; 3]; 6];
                    for a in 0..6 {
                        for b in 0..3 {
                            ha_inv[a][b] = ha[a][0] * inv[0][b] + ha[a][1] * inv[1][b] + ha[a][2] * inv[2][b];
                        }
                    }
                    for (ib, &(vb, ref hb)) in list[..=ia].iter().enumerate() {
                        let bvb = 6 * vb;
                        if ia == ib {
                            for (a, inverse_row) in ha_inv.iter().enumerate() {
                                let row_off = (bva + a) * nd + bvb;
                                for b in 0..=a {
                                    let v_sub = inverse_row[0] * hb[b][0]
                                        + inverse_row[1] * hb[b][1]
                                        + inverse_row[2] * hb[b][2];
                                    s_mat[row_off + b] -= v_sub;
                                }
                            }
                        } else if bva >= bvb {
                            for (a, inverse_row) in ha_inv.iter().enumerate() {
                                let row_off = (bva + a) * nd + bvb;
                                for b in 0..6 {
                                    let v_sub = inverse_row[0] * hb[b][0]
                                        + inverse_row[1] * hb[b][1]
                                        + inverse_row[2] * hb[b][2];
                                    s_mat[row_off + b] -= v_sub;
                                }
                            }
                        } else {
                            for (b, cross_row) in hb.iter().enumerate() {
                                let row_off = (bvb + b) * nd + bva;
                                for a in 0..6 {
                                    let v_sub = ha_inv[a][0] * cross_row[0]
                                        + ha_inv[a][1] * cross_row[1]
                                        + ha_inv[a][2] * cross_row[2];
                                    s_mat[row_off + a] -= v_sub;
                                }
                            }
                        }
                    }
                }
            }
            for i in 0..nd {
                let d = h_cc[i * nd + i].max(1e-5);
                s_mat[i * nd + i] += lambda * d + 1e-10;
                for j in 0..i {
                    s_mat[j * nd + i] = s_mat[i * nd + j];
                }
            }
            for (v, &fixed) in locked[..n].iter().enumerate() {
                if fixed {
                    for a in 0..6 {
                        let idx = 6 * v + a;
                        for b in 0..nd {
                            s_mat[idx * nd + b] = 0.0;
                            s_mat[b * nd + idx] = 0.0;
                        }
                        s_mat[idx * nd + idx] = 1.0;
                        rhs[idx] = 0.0;
                    }
                }
            }
            let neg_rhs: Vec<f64> = rhs.iter().map(|v| -v).collect();
            s_chol.copy_from_slice(&s_mat);
            let dx_c = if cholesky_lower_inplace(nd, &mut s_chol) {
                chol_solve_lower(nd, &s_chol, &neg_rhs)
            } else if let Some((chol, _)) = cholesky_ridged(&Mat { n: nd, a: s_mat.clone() }) {
                chol_solve(&chol, &neg_rhs)
            } else {
                lambda = (lambda * 4.0).min(1e8);
                continue;
            };
            if !dx_c.iter().all(|v| v.is_finite()) {
                lambda = (lambda * 4.0).min(1e8);
                continue;
            }
            let mut rs_cand = rs.clone();
            let mut ts_cand = ts.clone();
            for v in 0..n {
                if locked[v] {
                    continue;
                }
                let w = [dx_c[6 * v], dx_c[6 * v + 1], dx_c[6 * v + 2]];
                let dt = [dx_c[6 * v + 3], dx_c[6 * v + 4], dx_c[6 * v + 5]];
                rs_cand[v] = mul3(&rodrigues(&w), &rs[v]);
                ts_cand[v] = add(&ts[v], &dt, 1.0);
            }
            let (sc_cand, sr_cand) = if free_sphere {
                (
                    [sphere_c[0] + dx_c[nc], sphere_c[1] + dx_c[nc + 1], sphere_c[2] + dx_c[nc + 2]],
                    (sphere_r + dx_c[nc + 3]).max(1e-4),
                )
            } else {
                (sphere_c, sphere_r)
            };
            let xs_cand: Vec<V3> = (0..m)
                .into_par_iter()
                .map(|j| {
                    let Some(inv) = hpp_invs[j] else {
                        return xs[j];
                    };
                    let mut sum_g = g_p[j];
                    for &(v, ref hcp_v) in &h_cp[j] {
                        for b in 0..3 {
                            for a in 0..6 {
                                sum_g[b] += hcp_v[a][b] * dx_c[6 * v + a];
                            }
                        }
                    }
                    let dp = [
                        -(inv[0][0] * sum_g[0] + inv[0][1] * sum_g[1] + inv[0][2] * sum_g[2]),
                        -(inv[1][0] * sum_g[0] + inv[1][1] * sum_g[1] + inv[1][2] * sum_g[2]),
                        -(inv[2][0] * sum_g[0] + inv[2][1] * sum_g[1] + inv[2][2] * sum_g[2]),
                    ];
                    if dp.iter().all(|v| v.is_finite()) {
                        add(&xs[j], &dp, 1.0)
                    } else {
                        xs[j]
                    }
                })
                .collect();
            if let Some(cand_cost) = objective.cost(&rs_cand, &ts_cand, &xs_cand, &sc_cand, sr_cand) {
                if cand_cost < cur_cost {
                    rs = rs_cand;
                    ts = ts_cand;
                    xs = xs_cand;
                    sphere_c = sc_cand;
                    sphere_r = sr_cand;
                    cur_cost = cand_cost;
                    lambda = (lambda * 0.35).max(1e-8);
                    accepted = true;
                    break;
                }
            }
            lambda = (lambda * 4.0).min(1e8);
        }
        if !accepted || (prev_cost - cur_cost) / prev_cost.max(1e-9) < 1e-7 {
            break;
        }
    }

    for v in 0..n {
        if !locked[v] {
            poses[v].r_w2c = rs[v];
            poses[v].t_w2c = ts[v];
        }
    }
    for (tr, x) in tracks.iter_mut().zip(xs) {
        tr.xyz = x;
    }
    true
}
