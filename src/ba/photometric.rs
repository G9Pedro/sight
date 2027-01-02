//! Multi-view patch selection, tangent-plane warps and track consistency.
type ProjectedPoint = (Pixel, WorldJacobian);
type AlignedPatch = ([f64; 2], [f64; PATCH_N], f64, usize);

mod patch;
mod refine;

use super::calibration::sym3_eigenvalues_and_min_vec;
use super::projection::project_jac_point;
use super::{build_point_csr, project_px_lens, refine_track, BaProblem, TrackObservation};
use crate::geom::{Pixel, WorldJacobian, WorldPoint};
use crate::scheduler::prelude::*;
pub use patch::{align_patch, align_patch_iclk, AlignmentLimits, TemplateGradients};
use patch::{
    extract_patch_template_stride, patch_weights, project_template_grads, sample_warped_patch_norm, PATCH_N,
};
pub(super) use refine::Polisher;
pub use refine::{refine_tracks, RefinedObservation, RefinedTrack};

#[inline]
fn tangent_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let a = if n[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let e1 = crate::geom::unit(&crate::geom::cross(&n, &a));
    let e2 = crate::geom::cross(&n, &e1);
    (e1, e2)
}

#[inline]
fn local_affine_warp(
    WorldJacobian(jr): &WorldJacobian,
    WorldJacobian(jv): &WorldJacobian,
    e1: &[f64; 3],
    e2: &[f64; 3],
) -> Option<[f64; 4]> {
    let dot3 = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mr00 = dot3(&jr[0], e1);
    let mr01 = dot3(&jr[0], e2);
    let mr10 = dot3(&jr[1], e1);
    let mr11 = dot3(&jr[1], e2);
    let det_r = mr00 * mr11 - mr01 * mr10;
    if !(det_r.abs()).gt(&(1e-12)) || !det_r.is_finite() {
        return None;
    }
    let id = 1.0 / det_r;
    let ir00 = mr11 * id;
    let ir01 = -mr01 * id;
    let ir10 = -mr10 * id;
    let ir11 = mr00 * id;
    let mv00 = dot3(&jv[0], e1);
    let mv01 = dot3(&jv[0], e2);
    let mv10 = dot3(&jv[1], e1);
    let mv11 = dot3(&jv[1], e2);
    let a00 = mv00 * ir00 + mv01 * ir10;
    let a01 = mv00 * ir01 + mv01 * ir11;
    let a10 = mv10 * ir00 + mv11 * ir10;
    let a11 = mv10 * ir01 + mv11 * ir11;
    let det_a = (a00 * a11 - a01 * a10).abs();
    let s2 = a00 * a00 + a01 * a01 + a10 * a10 + a11 * a11;
    let disc = (s2 * s2 - 4.0 * det_a * det_a).max(0.0).sqrt();
    let sv_max = (0.5 * (s2 + disc)).sqrt();
    let sv_min = (0.5 * (s2 - disc).max(0.0)).sqrt();
    if !sv_max.is_finite() || sv_min < 0.42 || sv_max > 2.4 || det_a < 0.18 {
        return None;
    }
    Some([a00, a01, a10, a11])
}

fn estimate_point_normals(points: &[[f64; 3]]) -> Vec<Option<[f64; 3]>> {
    let np = points.len();
    if np < 12 {
        return vec![None; np];
    }
    let mut xs: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[0]).collect();
    let mut ys: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[1]).collect();
    let mut zs: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[2]).collect();
    if xs.len() < 12 {
        return vec![None; np];
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let span_x = xs[(xs.len() * 85) / 100] - xs[(xs.len() * 15) / 100];
    let span_y = ys[(ys.len() * 85) / 100] - ys[(ys.len() * 15) / 100];
    let span_z = zs[(zs.len() * 85) / 100] - zs[(zs.len() * 15) / 100];
    let diag = (span_x * span_x + span_y * span_y + span_z * span_z).sqrt().max(1e-6);
    let cell = (diag / (np as f64).powf(0.38).max(4.0)).max(1e-5);
    let inv_c = 1.0 / cell;
    let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<usize>> = std::collections::HashMap::new();
    for (i, p) in points.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let key = (
            (p[0] * inv_c).floor().clamp(-1e7, 1e7) as i32,
            (p[1] * inv_c).floor().clamp(-1e7, 1e7) as i32,
            (p[2] * inv_c).floor().clamp(-1e7, 1e7) as i32,
        );
        grid.entry(key).or_default().push(i);
    }
    (0..np)
        .into_par_iter()
        .map(|i| {
            let p = points[i];
            if !p.iter().all(|v| v.is_finite()) {
                return None;
            }
            let gx = (p[0] * inv_c).floor().clamp(-1e7, 1e7) as i32;
            let gy = (p[1] * inv_c).floor().clamp(-1e7, 1e7) as i32;
            let gz = (p[2] * inv_c).floor().clamp(-1e7, 1e7) as i32;
            let mut nbrs: Vec<(f64, usize)> = Vec::with_capacity(32);
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                            for &j in bucket {
                                if j == i {
                                    continue;
                                }
                                let q = points[j];
                                let d2 =
                                    (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2);
                                nbrs.push((d2, j));
                            }
                        }
                    }
                }
            }
            if nbrs.len() < 6 {
                return None;
            }
            if nbrs.len() > 16 {
                nbrs.select_nth_unstable_by(15, |a, b| {
                    a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                nbrs.truncate(16);
            }
            let mut mean = p;
            for &(_, j) in &nbrs {
                mean[0] += points[j][0];
                mean[1] += points[j][1];
                mean[2] += points[j][2];
            }
            let cnt = (nbrs.len() + 1) as f64;
            mean[0] /= cnt;
            mean[1] /= cnt;
            mean[2] /= cnt;
            let mut cov = [0.0; 6];
            for idx in std::iter::once(i).chain(nbrs.iter().map(|x| x.1)) {
                let dx = points[idx][0] - mean[0];
                let dy = points[idx][1] - mean[1];
                let dz = points[idx][2] - mean[2];
                cov[0] += dx * dx;
                cov[1] += dx * dy;
                cov[2] += dx * dz;
                cov[3] += dy * dy;
                cov[4] += dy * dz;
                cov[5] += dz * dz;
            }
            let (evals, nvec) = sym3_eigenvalues_and_min_vec(cov);
            if evals[1] > 1e-18 && evals[0] / evals[1] < 0.25 {
                Some(nvec)
            } else {
                None
            }
        })
        .collect()
}

pub fn polish_problem_photometric(
    prob: &mut BaProblem,
    grays: &[Option<std::sync::Arc<crate::features::Gray>>],
) -> (usize, f64) {
    let (n, med, _) = polish_problem_photometric_detailed(prob, grays);
    (n, med)
}

pub(crate) fn polish_problem_photometric_detailed(
    prob: &mut BaProblem,
    grays: &[Option<std::sync::Arc<crate::features::Gray>>],
) -> (usize, f64, Vec<bool>) {
    let anchors: Vec<[f64; 2]> = prob.obs.iter().map(|o| o.px).collect();
    polish_problem_photometric_anchored(prob, &anchors, grays)
}

pub(super) fn polish_problem_photometric_anchored(
    prob: &mut BaProblem,
    anchors: &[[f64; 2]],
    grays: &[Option<std::sync::Arc<crate::features::Gray>>],
) -> (usize, f64, Vec<bool>) {
    let mut polished_mask = vec![false; prob.obs.len()];
    if prob.points.is_empty() || prob.obs.is_empty() || grays.iter().all(|g| g.is_none()) {
        return (0, 0.0, polished_mask);
    }
    let csr = build_point_csr(prob);
    let w = patch_weights();
    let centers: Vec<[f64; 3]> =
        prob.cameras.iter().map(|c| crate::auto_types::camera_center_from_w2c(&c.r, &c.t)).collect();
    let local_normals = estimate_point_normals(&prob.points);
    let cams = &prob.cameras;
    let lenses = &prob.lenses;
    let points = &prob.points;
    let obs = &prob.obs;

    let updates: Vec<Vec<(usize, [f64; 2], f64)>> = crate::scheduler::striped_map(points.len(), 16, |pi| {
        let slice = &csr.obs[csr.off[pi]..csr.off[pi + 1]];
        if slice.len() < 2 {
            return Vec::new();
        }
        let x = &points[pi];
        let mut n_acc = [0.0; 3];
        let mut valid_dirs = 0usize;
        for &oi in slice {
            let c = &centers[obs[oi].cam];
            let d = crate::geom::sub(c, x);
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if l > 1e-9 {
                n_acc[0] += d[0] / l;
                n_acc[1] += d[1] / l;
                n_acc[2] += d[2] / l;
                valid_dirs += 1;
            }
        }
        if valid_dirs < 2 {
            return Vec::new();
        }
        let n_norm = (n_acc[0] * n_acc[0] + n_acc[1] * n_acc[1] + n_acc[2] * n_acc[2]).sqrt();
        if n_norm.is_nan() || n_norm <= 1e-6 {
            return Vec::new();
        }
        let n_view = [n_acc[0] / n_norm, n_acc[1] / n_norm, n_acc[2] / n_norm];
        let n_hat = match local_normals[pi] {
            Some(mut np) => {
                let dp = np[0] * n_view[0] + np[1] * n_view[1] + np[2] * n_view[2];
                if dp < 0.0 {
                    np = [-np[0], -np[1], -np[2]];
                }
                if dp.abs() >= 0.25 {
                    np
                } else {
                    n_view
                }
            }
            None => n_view,
        };
        let (e1, e2) = tangent_basis(n_hat);

        let mut ref_cands: Vec<(usize, f64, WorldJacobian)> = Vec::with_capacity(slice.len());
        let mut obs_jacs: Vec<Option<ProjectedPoint>> = Vec::with_capacity(slice.len());
        for (idx, &oi) in slice.iter().enumerate() {
            let o = &obs[oi];
            let Some(g) = grays.get(o.cam).and_then(|gg| gg.as_ref()) else {
                obs_jacs.push(None);
                continue;
            };
            if o.px[0] < 6.0 || o.px[1] < 6.0 || o.px[0] > g.w as f64 - 7.0 || o.px[1] > g.h as f64 - 7.0 {
                obs_jacs.push(None);
                continue;
            }
            let cam = &cams[o.cam];
            let lens = &lenses[cam.lens];
            let Some((proj_uv, jp)) = project_jac_point(cam, lens, WorldPoint(*x)) else {
                obs_jacs.push(None);
                continue;
            };
            obs_jacs.push(Some((proj_uv, jp)));
            let z = cam.r[6] * x[0] + cam.r[7] * x[1] + cam.r[8] * x[2] + cam.t[2];
            let d = crate::geom::unit(&crate::geom::sub(&centers[o.cam], x));
            let cos_a = (d[0] * n_view[0] + d[1] * n_view[1] + d[2] * n_view[2]).clamp(0.15, 1.0);
            let scale_score = z / (lens.p[0].max(1.0) * cos_a * cos_a);
            ref_cands.push((idx, scale_score, jp));
        }
        if ref_cands.is_empty() {
            return Vec::new();
        }
        ref_cands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        for &(r_idx, _, jr) in ref_cands.iter().take(2) {
            let r_oi = slice[r_idx];
            let r_o = &obs[r_oi];
            let Some(g_r) = grays[r_o.cam].as_ref() else {
                continue;
            };
            let t10 = extract_patch_template_stride(g_r, r_o.px, 1.0, &w);
            let t15 = extract_patch_template_stride(g_r, r_o.px, 1.5, &w);
            let t20 = extract_patch_template_stride(g_r, r_o.px, 2.0, &w);
            let t25 = extract_patch_template_stride(g_r, r_o.px, 2.5, &w);
            let levels: [(f64, Option<patch::PatchTemplate>); 4] =
                [(1.0, t10), (1.5, t15), (2.0, t20), (2.5, t25)];
            let Some((primary_li, &(p_stride, Some((p_tmpl, p_gx, p_gy, _))))) =
                levels.iter().enumerate().find(|(_, lv)| lv.1.is_some())
            else {
                continue;
            };

            let mut warps: Vec<Option<[f64; 4]>> = vec![None; slice.len()];
            let mut aligned: Vec<Option<AlignedPatch>> = vec![None; slice.len()];
            warps[r_idx] = Some([1.0, 0.0, 0.0, 1.0]);
            aligned[r_idx] = Some((r_o.px, p_tmpl, 1.0, primary_li));
            let mut other_aligned = 0usize;
            let mut good_consensus = 1usize;

            for (idx, &oi) in slice.iter().enumerate() {
                if idx == r_idx {
                    continue;
                }
                let Some((Pixel(proj_uv), jv)) = obs_jacs[idx] else { continue };
                let Some(a) = local_affine_warp(&jr, &jv, &e1, &e2) else { continue };
                let o = &obs[oi];
                let anc = anchors[oi];
                let Some(g_v) = grays[o.cam].as_ref() else { continue };
                warps[idx] = Some(a);

                let use_proj_seed = (proj_uv[0] - anc[0]).hypot(proj_uv[1] - anc[1]) <= 1.85;
                let mut u_coarse = o.px;
                if let Some((ct, cgx, cgy, cinv_h)) = &levels[2].1 {
                    let seed0 = if use_proj_seed {
                        let z_o = sample_warped_patch_norm(g_v, o.px, a, 2.0, &w)
                            .map(|s| (0..PATCH_N).map(|k| w[k] * ct[k] * s[k]).sum::<f64>())
                            .unwrap_or(-2.0);
                        let z_p = sample_warped_patch_norm(g_v, proj_uv, a, 2.0, &w)
                            .map(|s| (0..PATCH_N).map(|k| w[k] * ct[k] * s[k]).sum::<f64>())
                            .unwrap_or(-2.0);
                        if z_p > z_o + 0.02 {
                            proj_uv
                        } else {
                            o.px
                        }
                    } else {
                        o.px
                    };
                    if let Some((uc, _, _)) = align_patch(
                        g_v,
                        anc,
                        seed0,
                        a,
                        2.0,
                        patch::TemplateGradients { tmpl: ct, gx: cgx, gy: cgy, inv_h: *cinv_h, w: &w },
                        patch::AlignmentLimits {
                            max_shift: 2.1,
                            min_zncc0: 0.40,
                            min_zncc_final: 0.62,
                            iters: 6,
                            check_peak: false,
                        },
                    ) {
                        u_coarse = uc;
                    }
                }

                let mut best_hit: Option<AlignedPatch> = None;
                for (li, level) in levels[..4].iter().enumerate().skip(primary_li) {
                    let Some((lt, lgx, lgy, linv_h)) = &level.1 else { continue };
                    let st = level.0;
                    let mut seed = u_coarse;
                    if use_proj_seed {
                        let z_c = sample_warped_patch_norm(g_v, u_coarse, a, st, &w)
                            .map(|s| (0..PATCH_N).map(|k| w[k] * lt[k] * s[k]).sum::<f64>())
                            .unwrap_or(-2.0);
                        let z_p = sample_warped_patch_norm(g_v, proj_uv, a, st, &w)
                            .map(|s| (0..PATCH_N).map(|k| w[k] * lt[k] * s[k]).sum::<f64>())
                            .unwrap_or(-2.0);
                        if z_p > z_c + 0.02 {
                            seed = proj_uv;
                        }
                    }
                    let min_zf = if li == 0 {
                        0.76
                    } else if li == 1 {
                        0.78
                    } else if li == 2 {
                        0.80
                    } else {
                        0.82
                    };
                    if let Some((u_new, s_new, z)) = align_patch(
                        g_v,
                        anc,
                        seed,
                        a,
                        st,
                        patch::TemplateGradients { tmpl: lt, gx: lgx, gy: lgy, inv_h: *linv_h, w: &w },
                        patch::AlignmentLimits {
                            max_shift: 2.1,
                            min_zncc0: 0.42,
                            min_zncc_final: min_zf,
                            iters: 12,
                            check_peak: true,
                        },
                    ) {
                        best_hit = Some((u_new, s_new, z, li));
                        break;
                    }
                }
                if let Some((u_new, s_new, z, li)) = best_hit {
                    other_aligned += 1;
                    if li == primary_li && z >= 0.80 {
                        good_consensus += 1;
                    }
                    aligned[idx] = Some((u_new, s_new, z, li));
                }
            }
            if other_aligned == 0 {
                continue;
            }

            if good_consensus >= 3 {
                let mut mean_t = [0.0; PATCH_N];
                let mut cnt = 0.0;
                for (_, s, z, li) in aligned.iter().flatten() {
                    if *li == primary_li && *z >= 0.80 {
                        for k in 0..PATCH_N {
                            mean_t[k] += s[k];
                        }
                        cnt += 1.0;
                    }
                }
                if cnt >= 3.0 {
                    let mut mu = 0.0;
                    for k in 0..PATCH_N {
                        mean_t[k] /= cnt;
                        mu += w[k] * mean_t[k];
                    }
                    let mut var = 0.0;
                    for k in 0..PATCH_N {
                        mean_t[k] -= mu;
                        var += w[k] * mean_t[k] * mean_t[k];
                    }
                    let std = var.sqrt();
                    if std > 0.25 && std.is_finite() {
                        for v in &mut mean_t {
                            *v /= std;
                        }
                        if let Some((mgx, mgy, minv_h)) = project_template_grads(&mean_t, &p_gx, &p_gy, &w) {
                            for (idx, &oi) in slice.iter().enumerate() {
                                let Some(a) = warps[idx] else { continue };
                                let Some((u_prev, _, _, li)) = aligned[idx] else { continue };
                                if li != primary_li {
                                    continue;
                                }
                                let o = &obs[oi];
                                let anc = anchors[oi];
                                let Some(g_v) = grays[o.cam].as_ref() else { continue };
                                if let Some((u2, s2, z2)) = align_patch(
                                    g_v,
                                    anc,
                                    u_prev,
                                    a,
                                    p_stride,
                                    patch::TemplateGradients {
                                        tmpl: &mean_t,
                                        gx: &mgx,
                                        gy: &mgy,
                                        inv_h: minv_h,
                                        w: &w,
                                    },
                                    patch::AlignmentLimits {
                                        max_shift: 2.1,
                                        min_zncc0: 0.72,
                                        min_zncc_final: 0.80,
                                        iters: 6,
                                        check_peak: true,
                                    },
                                ) {
                                    aligned[idx] = Some((u2, s2, z2, li));
                                }
                            }
                        }
                    }
                }
            }

            let mut gn_obs = Vec::with_capacity(slice.len());
            let mut old_errs = Vec::with_capacity(slice.len());
            for (idx, &oi) in slice.iter().enumerate() {
                let o = &obs[oi];
                let cam = &cams[o.cam];
                let lens = &lenses[cam.lens];
                let uv = aligned[idx].map(|v| v.0).unwrap_or(o.px);
                let eo = obs_jacs[idx]
                    .map(|(Pixel(q), _)| (q[0] - o.px[0]).hypot(q[1] - o.px[1]))
                    .unwrap_or(f64::INFINITY);
                old_errs.push(eo);
                gn_obs.push(TrackObservation::new(cam, lens, Pixel(uv)));
            }
            let WorldPoint(x_check) = refine_track(&gn_obs, WorldPoint(*x), 4).unwrap_or(WorldPoint(*x));

            let mut out = Vec::new();
            let mut accepted_non_ref = 0usize;
            for (idx, &oi) in slice.iter().enumerate() {
                let Some((u_new, _, _, _)) = aligned[idx] else { continue };
                let o = &obs[oi];
                let anc = anchors[oi];
                let shift = (u_new[0] - anc[0]).hypot(u_new[1] - anc[1]);
                if shift > 2.1 {
                    continue;
                }
                let cam = &cams[o.cam];
                let lens = &lenses[cam.lens];
                let en = match project_px_lens(&cam.r, &cam.t, lens, &x_check) {
                    Some(q) => (q[0] - u_new[0]).hypot(q[1] - u_new[1]),
                    None => f64::INFINITY,
                };
                if idx != r_idx && en > 0.55 && en > old_errs[idx] + 0.18 {
                    continue;
                }
                if idx != r_idx {
                    accepted_non_ref += 1;
                }
                out.push((oi, u_new, (u_new[0] - o.px[0]).hypot(u_new[1] - o.px[1])));
            }
            if accepted_non_ref > 0 {
                return out;
            }
        }
        Vec::new()
    });

    let mut shifts = Vec::new();
    for chunk in updates {
        for (oi, u_new, shift) in chunk {
            prob.obs[oi].px = u_new;
            polished_mask[oi] = true;
            if shift > 1e-6 {
                shifts.push(shift);
            }
        }
    }
    if shifts.is_empty() {
        return (0, 0.0, polished_mask);
    }
    shifts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = shifts[shifts.len() / 2];
    (shifts.len(), med, polished_mask)
}
