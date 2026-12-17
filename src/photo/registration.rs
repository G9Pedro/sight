//! Estimate relative azimuth and recover weak views with masked photometric alignment.

struct ReferenceImage<'a> {
    pose_a: &'a CameraPose,
    center_a: &'a V3,
    gray_a: &'a Gray,
}

type MatchedViewPair<'a> = ((usize, usize), &'a Vec<(V2, V2)>);
type ScoredPair = (usize, usize, f64, Option<(f64, f64, f64)>);

use super::geometry::{pair_msac_score, rotate_pose_around};
use super::orbit::{fit_camera_sphere, Orbit, OrbitConstraint};
use super::{percentile, SUPPORT_DIRS};
use crate::auto_types::CameraPose;
use crate::features::Gray;
use crate::geom::{dot, lm_small, mul3, norm, rodrigues, sub, unit, V2, V3};
use crate::linalg::solve_small;
use crate::scheduler::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

fn solve_irls_azimuth(
    n: usize,
    edges: &[(usize, usize, f64, f64)],
    deg_cnt: &[usize],
    locked: &[bool],
    pw: f64,
) -> Vec<f64> {
    let mut delta = vec![0.0; n];
    if edges.is_empty() {
        return delta;
    }
    let pw2 = pw * pw;
    for _ in 0..25 {
        let mut a_mat = vec![vec![0.0; n]; n];
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            a_mat[i][i] = if locked[i] { 1e6 } else { pw2 };
        }
        for &(u, v, d_meas, prom) in edges {
            let r = (delta[v] - delta[u]) - d_meas;
            let w_h = if r.abs() < 1.0 { 1.0 } else { 1.0 / r.abs() };
            let mut w = w_h * (prom / 10.0).min(2.5);
            if deg_cnt[u] == 1 || deg_cnt[v] == 1 {
                w *= 0.3;
            }
            a_mat[u][u] += w;
            a_mat[v][v] += w;
            a_mat[u][v] -= w;
            a_mat[v][u] -= w;
            rhs[u] -= w * d_meas;
            rhs[v] += w * d_meas;
        }
        let Some(sol) = solve_small(&a_mat, &rhs) else {
            break;
        };
        if sol.iter().all(|v| v.is_finite()) {
            delta = sol;
        } else {
            break;
        }
    }
    if !locked.iter().any(|&l| l) {
        let mut copy = delta.clone();
        let med = percentile(&mut copy, 0.5);
        for d in &mut delta {
            *d -= med;
        }
    }
    for (i, d) in delta.iter_mut().enumerate() {
        if locked[i] {
            *d = 0.0;
        } else {
            *d = d.clamp(-6.0, 6.0);
        }
    }
    delta
}

fn fit_4dof_support(
    init: &CameraPose,
    ch_pts: &[V3],
    sdirs: &[V2; SUPPORT_DIRS],
    sup_obs: &[f64; SUPPORT_DIRS],
    scale_t: f64,
) -> (CameraPose, f64) {
    let base = init.clone();
    let fy = base.fy();
    let res = |x: &[f64]| -> Vec<f64> {
        let r = mul3(&rodrigues(&[0.0, 0.0, x[0]]), &base.r_w2c);
        let t =
            [base.t_w2c[0] + x[1] * scale_t, base.t_w2c[1] + x[2] * scale_t, base.t_w2c[2] + x[3] * scale_t];
        let mut pred = [f64::NEG_INFINITY; SUPPORT_DIRS];
        for p in ch_pts {
            let c = [
                r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + t[0],
                r[3] * p[0] + r[4] * p[1] + r[5] * p[2] + t[1],
                r[6] * p[0] + r[7] * p[1] + r[8] * p[2] + t[2],
            ];
            let z = c[2].max(1e-3 * scale_t);
            let u = base.cx + base.focal * c[0] / z;
            let v = base.cy + fy * c[1] / z;
            for (k, d) in sdirs.iter().enumerate() {
                let s = u * d[0] + v * d[1];
                if s > pred[k] {
                    pred[k] = s;
                }
            }
        }
        let mut out = Vec::with_capacity(SUPPORT_DIRS + 4);
        for k in 0..SUPPORT_DIRS {
            let e = pred[k] - sup_obs[k];
            out.push(e / (1.0 + e.abs() / 10.0).sqrt());
        }
        out.push(x[0] * 0.05);
        out.push(x[1] * 0.05);
        out.push(x[2] * 0.05);
        out.push(x[3] * 0.05);
        out
    };
    let (x, _) = lm_small(&[0.0; 4], &res, 24);
    let mut pose = base.clone();
    pose.r_w2c = mul3(&rodrigues(&[0.0, 0.0, x[0]]), &base.r_w2c);
    pose.t_w2c =
        [base.t_w2c[0] + x[1] * scale_t, base.t_w2c[1] + x[2] * scale_t, base.t_w2c[2] + x[3] * scale_t];
    let r = res(&x);
    let sil_err = (r[..SUPPORT_DIRS].iter().map(|v| v * v).sum::<f64>() / SUPPORT_DIRS as f64).sqrt();
    (pose, sil_err)
}

fn pairwise_zncc_zbuf(
    ReferenceImage { pose_a, center_a, gray_a }: ReferenceImage<'_>,
    poses: &[CameraPose],
    centers: &[V3],
    grays: &[Arc<Gray>],
    nbrs: &[usize],
    surf_pts: &[(V3, V3)],
) -> f64 {
    let (w, h) = (gray_a.w, gray_a.h);
    let gw = w.div_ceil(2);
    let gh = h.div_ceil(2);
    let mut zb: BTreeMap<usize, (f64, usize, f64, f64)> = BTreeMap::new();
    for (idx, (p, n)) in surf_pts.iter().enumerate() {
        let vd = unit(&sub(center_a, p));
        if dot(n, &vd) <= 0.12 {
            continue;
        }
        let pc = pose_a.to_camera(p);
        if pc[2] <= 1e-4 {
            continue;
        }
        let Some(uv) = pose_a.project(p) else { continue };
        if !(uv[0] >= 3.0 && uv[0] < (w - 4) as f64 && uv[1] >= 3.0 && uv[1] < (h - 4) as f64) {
            continue;
        }
        let key = (uv[1].round() as usize / 2) * gw + (uv[0].round() as usize / 2);
        if key >= gw * gh {
            continue;
        }
        match zb.get(&key) {
            Some(&(z_old, _, _, _)) if z_old <= pc[2] => {}
            _ => {
                zb.insert(key, (pc[2], idx, uv[0], uv[1]));
            }
        }
    }
    if zb.len() < 20 {
        return 0.0;
    }
    let vis: Vec<(usize, f64)> = zb
        .values()
        .map(|&(_, idx, u, v)| (idx, f64::from(gray_a.sample_bilinear(u as f32, v as f32))))
        .collect();
    let mut weighted_sum = 0.0;
    let mut weight_tot = 0.0;
    for &j in nbrs {
        let pj = &poses[j];
        let cj = &centers[j];
        let gj = &grays[j];
        let mut ga_v = Vec::new();
        let mut gj_v = Vec::new();
        for &(idx, va) in &vis {
            let (p, n) = &surf_pts[idx];
            let vd = unit(&sub(cj, p));
            if dot(n, &vd) <= 0.15 {
                continue;
            }
            let Some(uv) = pj.project(p) else { continue };
            if !(uv[0] >= 3.0 && uv[0] < (gj.w - 4) as f64 && uv[1] >= 3.0 && uv[1] < (gj.h - 4) as f64) {
                continue;
            }
            ga_v.push(va);
            gj_v.push(f64::from(gj.sample_bilinear(uv[0] as f32, uv[1] as f32)));
        }
        let cnt = ga_v.len();
        if cnt < 15 {
            continue;
        }
        let ma = ga_v.iter().sum::<f64>() / cnt as f64;
        let mj = gj_v.iter().sum::<f64>() / cnt as f64;
        let mut num = 0.0;
        let mut da = 0.0;
        let mut dj = 0.0;
        for (&a, &b) in ga_v.iter().zip(&gj_v) {
            let xa = a - ma;
            let xb = b - mj;
            num += xa * xb;
            da += xa * xa;
            dj += xb * xb;
        }
        let den = (da * dj).sqrt();
        if den > 1e-5 {
            weighted_sum += (num / den) * cnt as f64;
            weight_tot += cnt as f64;
        }
    }
    if weight_tot > 0.0 {
        weighted_sum / weight_tot
    } else {
        0.0
    }
}

pub(super) struct Registration<'a> {
    pub(super) locked: &'a [bool],
    pub(super) raw_pairs: &'a BTreeMap<(usize, usize), Vec<(V2, V2)>>,
    pub(super) obj_center: V3,
    pub(super) up: V3,
    pub(super) sym_ratio: f64,
    pub(super) hull_radius: f64,
    pub(super) min_depth: f64,
    pub(super) ch_pts: &'a [V3],
    pub(super) sdirs: &'a [V2; SUPPORT_DIRS],
    pub(super) obs_sup: &'a [[f64; SUPPORT_DIRS]],
    pub(super) grays: &'a [Arc<Gray>],
    pub(super) surf_sub: &'a [(V3, V3)],
}

pub(super) fn register_views(poses: &mut [CameraPose], evidence: Registration<'_>) -> ([usize; 2], usize) {
    let Registration {
        locked,
        raw_pairs,
        obj_center,
        up,
        sym_ratio,
        hull_radius,
        min_depth,
        ch_pts,
        sdirs,
        obs_sup,
        grays,
        surf_sub,
    } = evidence;
    let n = poses.len();
    let centers_s0: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let s_dome_s0 = fit_camera_sphere(&centers_s0, &up).center;
    let s1_pivot = if sym_ratio < 0.75 { s_dome_s0 } else { obj_center };
    let mut view_msac0 = vec![0.0_f64; n];
    let mut s1_kept_counts = [0usize; 2];
    for (pass_idx, &(d_max, d_step)) in [(10.0_f64, 0.5_f64), (4.0_f64, 0.25_f64)].iter().enumerate() {
        let steps = ((2.0 * d_max / d_step).round() as usize) + 1;
        let degs: Vec<f64> = (0..steps).map(|k| -d_max + k as f64 * d_step).collect();
        let mid_k = steps / 2;
        let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
        let mut pair_vec: Vec<MatchedViewPair<'_>> = raw_pairs.iter().map(|(&k, v)| (k, v)).collect();
        pair_vec.sort_unstable_by_key(|&(k, _)| k);

        let scored: Vec<ScoredPair> = pair_vec
            .par_iter()
            .map(|&((a, b), matches)| {
                let pa = &poses[a];
                let ca = &centers[a];
                let pb = &poses[b];
                let mut scs = Vec::with_capacity(steps);
                for &d in &degs {
                    let pbp = rotate_pose_around(pb, &s1_pivot, &up, d.to_radians());
                    let cbp = pbp.center();
                    scs.push(pair_msac_score(
                        pa,
                        ca,
                        &pbp,
                        &cbp,
                        matches,
                        super::geometry::ObjectBounds { obj_center: &obj_center, hull_radius, min_depth },
                        2.0,
                    ));
                }
                let sc0 = scs[mid_k];
                let mut best_k = 0;
                for k in 1..steps {
                    if scs[k] > scs[best_k] {
                        best_k = k;
                    }
                }
                let peak = scs[best_k];
                if peak < 7.0 || best_k == 0 || best_k + 1 == steps {
                    return (a, b, sc0, None);
                }
                let mut sorted = scs.clone();
                let med = percentile(&mut sorted, 0.5);
                let prom = peak - med;
                let far_cut = (d_step * 4.0).max(2.0);
                let second = degs
                    .iter()
                    .zip(&scs)
                    .filter(|&(&d, _)| (d - degs[best_k]).abs() > far_cut)
                    .map(|(_, &s)| s)
                    .fold(0.0_f64, f64::max);
                if prom < 3.5 || second >= 0.85 * peak {
                    return (a, b, sc0, None);
                }
                let (y0, y1, y2) = (scs[best_k - 1], scs[best_k], scs[best_k + 1]);
                let denom = y0 - 2.0 * y1 + y2;
                let sub = if denom.abs() > 1e-9 { (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5) } else { 0.0 };
                let best_d = degs[best_k] + sub * d_step;
                (a, b, sc0, Some((best_d, peak, prom)))
            })
            .collect();

        let mut pair_obs = Vec::new();
        for (a, b, sc0, opt) in scored {
            if pass_idx == 0 {
                view_msac0[a] += sc0;
                view_msac0[b] += sc0;
            }
            if let Some((best_d, _peak, prom)) = opt {
                pair_obs.push((a, b, best_d, prom));
            }
        }
        let mut adj: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
        for &(a, b, d, _) in &pair_obs {
            adj[a].insert(b, d);
            adj[b].insert(a, -d);
        }
        let mut kept = Vec::new();
        for &(a, b, d, prom) in &pair_obs {
            let mut min_cyc = f64::INFINITY;
            let mut has_common = false;
            for (&c, &dac) in &adj[a] {
                if let Some(&dcb) = adj[c].get(&b) {
                    has_common = true;
                    min_cyc = min_cyc.min(((dac + dcb) - d).abs());
                }
            }
            if has_common && min_cyc > 3.0 {
                continue;
            }
            kept.push((a, b, d, prom));
        }
        s1_kept_counts[pass_idx] = kept.len();
        let mut deg_cnt = vec![0usize; n];
        for &(a, b, _, _) in &kept {
            deg_cnt[a] += 1;
            deg_cnt[b] += 1;
        }
        let pw = if pass_idx == 0 {
            if sym_ratio > 0.7 {
                0.30
            } else {
                0.65
            }
        } else if sym_ratio > 0.7 {
            0.45
        } else {
            1.0
        };
        let delta = solve_irls_azimuth(n, &kept, &deg_cnt, locked, pw);
        for i in 0..n {
            if !locked[i] && delta[i].abs() > 1e-6 {
                poses[i] = rotate_pose_around(&poses[i], &s1_pivot, &up, delta[i].to_radians());
            }
        }
    }

    let centers_s1: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let dirs_s1: Vec<V3> = centers_s1.iter().map(|c| unit(&sub(c, &obj_center))).collect();
    let Orbit {
        center: s_dome_s1,
        slope: r_slope,
        intercept: r_int,
        sigma: r_sigma,
        median: med_r,
        constraint,
    } = fit_camera_sphere(&centers_s1, &up);
    let use_radius_prior = constraint != OrbitConstraint::Unconstrained;
    let dists_s1: Vec<f64> = centers_s1.iter().map(|c| norm(&sub(c, &s_dome_s1))).collect();
    let els_s1: Vec<f64> =
        centers_s1.iter().map(|c| dot(&unit(&sub(c, &s_dome_s1)), &up).clamp(-1.0, 1.0).asin()).collect();

    let mut msac_copy = view_msac0.clone();
    let med_msac = percentile(&mut msac_copy, 0.5);
    let wide_set: HashSet<usize> = (0..n)
        .filter(|&i| {
            let r_pred = r_slope * els_s1[i] + r_int;
            let r_diff = (dists_s1[i] - r_pred).abs();
            let r_z = r_diff / r_sigma;
            if sym_ratio < 0.75 {
                view_msac0[i] < 0.30 * med_msac || (use_radius_prior && r_diff > 0.015 * med_r && r_z > 3.0)
            } else {
                use_radius_prior && r_z > 2.2
            }
        })
        .collect();

    let poses_snap = poses.to_vec();
    let refined_poses: Vec<CameraPose> = (0..n)
        .into_par_iter()
        .map(|i| {
            if locked[i] {
                return poses_snap[i].clone();
            }
            let base = &poses_snap[i];
            let mut nbr_order: Vec<(usize, f64)> =
                (0..n).filter(|&j| j != i).map(|j| (j, dot(&dirs_s1[i], &dirs_s1[j]))).collect();
            nbr_order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut nbrs: Vec<usize> =
                nbr_order.iter().filter(|&&(j, _)| !wide_set.contains(&j)).take(8).map(|&(j, _)| j).collect();
            if nbrs.len() < 4 {
                nbrs = nbr_order.iter().take(8).map(|&(j, _)| j).collect();
            }

            let nbr_matches: Vec<(usize, Vec<(V2, V2)>)> = nbrs
                .iter()
                .filter_map(|&j| {
                    let key = (i.min(j), i.max(j));
                    let m = raw_pairs.get(&key)?;
                    let oriented = if i < j { m.clone() } else { m.iter().map(|&(a, b)| (b, a)).collect() };
                    Some((j, oriented))
                })
                .collect();

            let right_ax = [base.r_w2c[0], base.r_w2c[1], base.r_w2c[2]];
            let eval = |d_el: f64, d_az: f64| -> (f64, CameraPose) {
                let p1 = rotate_pose_around(base, &obj_center, &right_ax, d_el.to_radians());
                let p2 = rotate_pose_around(&p1, &obj_center, &up, d_az.to_radians());
                let (pf, se) = fit_4dof_support(&p2, ch_pts, sdirs, &obs_sup[i], med_r);
                let cf = pf.center();
                let mut ff = 0.0;
                for (j, matches) in &nbr_matches {
                    ff += pair_msac_score(
                        &pf,
                        &cf,
                        &poses_snap[*j],
                        &centers_s1[*j],
                        matches,
                        super::geometry::ObjectBounds { obj_center: &obj_center, hull_radius, min_depth },
                        2.5,
                    );
                }
                let zncc = if sym_ratio < 0.75 {
                    pairwise_zncc_zbuf(
                        ReferenceImage { pose_a: &pf, center_a: &cf, gray_a: &grays[i] },
                        &poses_snap,
                        &centers_s1,
                        grays,
                        &nbrs,
                        surf_sub,
                    )
                } else {
                    0.0
                };
                let r_pen = if use_radius_prior {
                    let rel = sub(&cf, &s_dome_s1);
                    let dist = norm(&rel);
                    let el = dot(&unit(&rel), &up).clamp(-1.0, 1.0).asin();
                    let pred = r_slope * el + r_int;
                    (dist - pred).abs() / r_sigma
                } else {
                    0.0
                };
                let w_r = if sym_ratio < 0.75 { 0.20 } else { 0.25 };
                let score = 2.0 * zncc + 0.06 * ff - 0.55 * se - w_r * r_pen;
                (score, pf)
            };

            let (mut best_sc, mut best_pose) = eval(0.0, 0.0);
            let mut best_da = (0.0_f64, 0.0_f64);
            let is_wide = wide_set.contains(&i);
            if sym_ratio < 0.75 {
                if is_wide {
                    for el_i in (-18..=12).step_by(3) {
                        for az_i in (-9..=9).step_by(3) {
                            if el_i == 0 && az_i == 0 {
                                continue;
                            }
                            let (sc, pf) = eval(el_i as f64, az_i as f64);
                            if sc > best_sc {
                                best_sc = sc;
                                best_pose = pf;
                                best_da = (el_i as f64, az_i as f64);
                            }
                        }
                    }
                } else {
                    for el_i in -2..=2 {
                        for az_i in -2..=2 {
                            if el_i == 0 && az_i == 0 {
                                continue;
                            }
                            let (sc, pf) = eval(el_i as f64, az_i as f64);
                            if sc > best_sc {
                                best_sc = sc;
                                best_pose = pf;
                                best_da = (el_i as f64, az_i as f64);
                            }
                        }
                    }
                }
                let refine_steps: &[f64] = if is_wide { &[1.0, 0.5, 0.25] } else { &[0.5, 0.25] };
                for &st in refine_steps {
                    let (ce, ca) = best_da;
                    for de in [-st, 0.0, st] {
                        for da in [-st, 0.0, st] {
                            if de == 0.0 && da == 0.0 {
                                continue;
                            }
                            let (sc, pf) = eval(ce + de, ca + da);
                            if sc > best_sc {
                                best_sc = sc;
                                best_pose = pf;
                                best_da = (ce + de, ca + da);
                            }
                        }
                    }
                }
            } else if is_wide {
                for el_i in -4..=4 {
                    for az_i in [-2, 0, 2] {
                        if el_i == 0 && az_i == 0 {
                            continue;
                        }
                        let (sc, pf) = eval(el_i as f64, az_i as f64);
                        if sc > best_sc {
                            best_sc = sc;
                            best_pose = pf;
                            best_da = (el_i as f64, az_i as f64);
                        }
                    }
                }
                for &st in &[0.5_f64, 0.25] {
                    let (ce, ca) = best_da;
                    for de in [-st, 0.0, st] {
                        for da in [-st, 0.0, st] {
                            if de == 0.0 && da == 0.0 {
                                continue;
                            }
                            let (sc, pf) = eval(ce + de, ca + da);
                            if sc > best_sc {
                                best_sc = sc;
                                best_pose = pf;
                                best_da = (ce + de, ca + da);
                            }
                        }
                    }
                }
            } else {
                return poses_snap[i].clone();
            }
            best_pose
        })
        .collect();

    poses.clone_from_slice(&refined_poses);
    (s1_kept_counts, wide_set.len())
}
