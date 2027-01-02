//! Spatial indexing, point-normal refinement and adaptive surfel consolidation.

struct SmoothingPass {
    radius_mult: f64,
    normal_gate_mult: f64,
    min_cn: f32,
    self_scale: f32,
}

type SurfelBuckets = FastMap<(i32, [i64; 3]), Vec<(SurfelAcc, f64)>>;

use super::fusion::{dilated_silhouette_ok, foreground_visible, DilatedMask, FusedTrack};
use super::sigma::TrackEvidence;
use super::{dot32, fast_exp_neg, FastMap};
use crate::auto_types::{CameraPose, DensePoint, MaskImage};
use crate::geom::{norm, unit};
use crate::scheduler::prelude::*;

#[derive(Clone, Copy)]
struct ConsolPt {
    xyz: [f32; 3],
    normal: [f32; 3],
    conf: f32,
}

struct FlatGrid {
    map: FastMap<[i64; 3], (u32, u32)>,
    indices: Vec<u32>,
    step: f64,
}

impl FlatGrid {
    fn build(pts: &[ConsolPt], subset: &[usize], step: f64) -> Self {
        let mut pairs: Vec<([i64; 3], u32)> = Vec::with_capacity(subset.len());
        let inv = 1.0 / step;
        for &idx in subset {
            let p = pts[idx].xyz;
            let key = [
                (f64::from(p[0]) * inv).floor() as i64,
                (f64::from(p[1]) * inv).floor() as i64,
                (f64::from(p[2]) * inv).floor() as i64,
            ];
            pairs.push((key, idx as u32));
        }
        pairs.sort_unstable_by_key(|&(k, _)| k);
        let mut map = FastMap::default();
        let mut indices = Vec::with_capacity(pairs.len());
        let mut s = 0usize;
        while s < pairs.len() {
            let k = pairs[s].0;
            let mut e = s + 1;
            while e < pairs.len() && pairs[e].0 == k {
                e += 1;
            }
            let start = indices.len() as u32;
            for item in &pairs[s..e] {
                indices.push(item.1);
            }
            map.insert(k, (start, indices.len() as u32));
            s = e;
        }
        Self { map, indices, step }
    }

    #[inline(always)]
    fn cell(&self, key: [i64; 3]) -> &[u32] {
        match self.map.get(&key) {
            Some(&(s, e)) => &self.indices[s as usize..e as usize],
            None => &[],
        }
    }
}

struct SurfelAcc {
    xyz: [f64; 3],
    normal: [f64; 3],
    rgb: [f64; 3],
    ref_normal: [f32; 3],
    best_normal: [f32; 3],
    best_sigma: f32,
    w_sum: f64,
    sigma_w_sum: f64,
    evidence: TrackEvidence,
    evidence_w: f64,
}

fn run_pn_pass(
    pts: &[ConsolPt],
    pitches: &[f64],
    uniform: bool,
    p90: f64,
    SmoothingPass { radius_mult, normal_gate_mult, min_cn, self_scale }: SmoothingPass,
) -> Vec<ConsolPt> {
    if uniform {
        let max_h = (p90 * radius_mult * 1.12).max(1e-9);
        let all_idx: Vec<usize> = (0..pts.len()).collect();
        let grid = FlatGrid::build(pts, &all_idx, max_h);
        let inv_step = 1.0 / grid.step;
        let inv_step_f = inv_step as f32;
        pts.par_iter()
            .enumerate()
            .map(|(i, &pi)| {
                let h_rad = (pitches[i] * radius_mult).max(1e-9) as f32;
                let h_rad2 = h_rad * h_rad;
                let r_ratio2 = (h_rad * inv_step_f) * (h_rad * inv_step_f);
                let normal_gate = (pitches[i] * normal_gate_mult).max(1e-9) as f32;
                let inv_2st2 = 1.0 / (2.0 * (0.48 * h_rad) * (0.48 * h_rad));
                let inv_2sn2 = 1.0 / (2.0 * (0.50 * normal_gate) * (0.50 * normal_gate));
                let ux = f64::from(pi.xyz[0]) * inv_step;
                let uy = f64::from(pi.xyz[1]) * inv_step;
                let uz = f64::from(pi.xyz[2]) * inv_step;
                let kx = ux.floor() as i64;
                let ky = uy.floor() as i64;
                let kz = uz.floor() as i64;
                let fx = (ux - kx as f64) as f32;
                let fy = (uy - ky as f64) as f32;
                let fz = (uz - kz as f64) as f32;
                let mut w_sum = 0.0_f32;
                let mut delta_sum = 0.0_f32;
                let mut n_sum = [0.0_f32; 3];
                let mut cnt = 0usize;
                for dz in -1..=1_i64 {
                    let ez = if dz < 0 {
                        fz
                    } else if dz > 0 {
                        1.0 - fz
                    } else {
                        0.0
                    };
                    let ez2 = ez * ez;
                    if ez2 > r_ratio2 {
                        continue;
                    }
                    for dy in -1..=1_i64 {
                        let ey = if dy < 0 {
                            fy
                        } else if dy > 0 {
                            1.0 - fy
                        } else {
                            0.0
                        };
                        let eyz2 = ez2 + ey * ey;
                        if eyz2 > r_ratio2 {
                            continue;
                        }
                        for dx in -1..=1_i64 {
                            let ex = if dx < 0 {
                                fx
                            } else if dx > 0 {
                                1.0 - fx
                            } else {
                                0.0
                            };
                            if eyz2 + ex * ex > r_ratio2 {
                                continue;
                            }
                            for &j_u32 in grid.cell([kx + dx, ky + dy, kz + dz]) {
                                let j = j_u32 as usize;
                                let pj = pts[j];
                                let cn = dot32(pi.normal, pj.normal);
                                if cn < min_cn {
                                    continue;
                                }
                                let dv =
                                    [pj.xyz[0] - pi.xyz[0], pj.xyz[1] - pi.xyz[1], pj.xyz[2] - pi.xyz[2]];
                                let d2 = dot32(dv, dv);
                                if d2 > h_rad2 {
                                    continue;
                                }
                                let n_avg = [
                                    pi.normal[0] + pj.normal[0],
                                    pi.normal[1] + pj.normal[1],
                                    pi.normal[2] + pj.normal[2],
                                ];
                                let delta = dot32(dv, n_avg) / (1.0 + cn);
                                if delta.abs() > normal_gate {
                                    continue;
                                }
                                let t2 = (d2 - delta * delta).max(0.0);
                                let cn2 = cn * cn;
                                let wa = cn2 * cn2 * cn2;
                                let wt = fast_exp_neg(t2 * inv_2st2 + delta * delta * inv_2sn2) * wa;
                                let wj = wt * pj.conf * if j == i { self_scale } else { 1.0 };
                                w_sum += wj;
                                delta_sum += wj * delta;
                                n_sum[0] += wj * pj.normal[0];
                                n_sum[1] += wj * pj.normal[1];
                                n_sum[2] += wj * pj.normal[2];
                                cnt += 1;
                            }
                        }
                    }
                }
                if cnt < 3 || (w_sum.is_nan() || w_sum <= 0.0) {
                    return pi;
                }
                let shift = (delta_sum / w_sum).clamp(-normal_gate * 0.72, normal_gate * 0.72);
                let xyz_new = [
                    pi.xyz[0] + shift * pi.normal[0],
                    pi.xyz[1] + shift * pi.normal[1],
                    pi.xyz[2] + shift * pi.normal[2],
                ];
                let nl = dot32(n_sum, n_sum).sqrt();
                let n_new =
                    if nl > 1e-12 { [n_sum[0] / nl, n_sum[1] / nl, n_sum[2] / nl] } else { pi.normal };
                ConsolPt { xyz: xyz_new, normal: n_new, conf: pi.conf }
            })
            .collect()
    } else {
        let mut by_oct: FastMap<i32, Vec<usize>> = FastMap::default();
        let mut octs = Vec::with_capacity(pts.len());
        for (idx, &pitch) in pitches.iter().enumerate() {
            let h_val = (pitch * radius_mult).max(1e-9);
            let oct = h_val.log2().floor() as i32;
            octs.push(oct);
            by_oct.entry(oct).or_default().push(idx);
        }
        let oct_grids: FastMap<i32, FlatGrid> = by_oct
            .into_iter()
            .map(|(oct, subset)| (oct, FlatGrid::build(pts, &subset, 2.0_f64.powi(oct + 1))))
            .collect();
        pts.par_iter()
            .enumerate()
            .map(|(i, &pi)| {
                let h_rad = (pitches[i] * radius_mult).max(1e-9) as f32;
                let h_rad2 = h_rad * h_rad;
                let normal_gate = (pitches[i] * normal_gate_mult).max(1e-9) as f32;
                let inv_2st2 = 1.0 / (2.0 * (0.48 * h_rad) * (0.48 * h_rad));
                let inv_2sn2 = 1.0 / (2.0 * (0.50 * normal_gate) * (0.50 * normal_gate));
                let oct_i = octs[i];
                let mut w_sum = 0.0_f32;
                let mut delta_sum = 0.0_f32;
                let mut n_sum = [0.0_f32; 3];
                let mut cnt = 0usize;
                for d_oct in -1..=1 {
                    let Some(grid) = oct_grids.get(&(oct_i + d_oct)) else {
                        continue;
                    };
                    let inv_step = 1.0 / grid.step;
                    let r_cells = if d_oct < 0 { 2 } else { 1 };
                    let key = [
                        (f64::from(pi.xyz[0]) * inv_step).floor() as i64,
                        (f64::from(pi.xyz[1]) * inv_step).floor() as i64,
                        (f64::from(pi.xyz[2]) * inv_step).floor() as i64,
                    ];
                    for dz in -r_cells..=r_cells {
                        for dy in -r_cells..=r_cells {
                            for dx in -r_cells..=r_cells {
                                for &j_u32 in grid.cell([key[0] + dx, key[1] + dy, key[2] + dz]) {
                                    let j = j_u32 as usize;
                                    let pj = pts[j];
                                    let cn = dot32(pi.normal, pj.normal);
                                    if cn < min_cn {
                                        continue;
                                    }
                                    let dv =
                                        [pj.xyz[0] - pi.xyz[0], pj.xyz[1] - pi.xyz[1], pj.xyz[2] - pi.xyz[2]];
                                    let d2 = dot32(dv, dv);
                                    if d2 > h_rad2 {
                                        continue;
                                    }
                                    let n_avg = [
                                        pi.normal[0] + pj.normal[0],
                                        pi.normal[1] + pj.normal[1],
                                        pi.normal[2] + pj.normal[2],
                                    ];
                                    let delta = dot32(dv, n_avg) / (1.0 + cn);
                                    if delta.abs() > normal_gate {
                                        continue;
                                    }
                                    let t2 = (d2 - delta * delta).max(0.0);
                                    let cn2 = cn * cn;
                                    let wa = cn2 * cn2 * cn2;
                                    let wt = fast_exp_neg(t2 * inv_2st2 + delta * delta * inv_2sn2) * wa;
                                    let wj = wt * pj.conf * if j == i { self_scale } else { 1.0 };
                                    w_sum += wj;
                                    delta_sum += wj * delta;
                                    n_sum[0] += wj * pj.normal[0];
                                    n_sum[1] += wj * pj.normal[1];
                                    n_sum[2] += wj * pj.normal[2];
                                    cnt += 1;
                                }
                            }
                        }
                    }
                }
                if cnt < 3 || (w_sum.is_nan() || w_sum <= 0.0) {
                    return pi;
                }
                let shift = (delta_sum / w_sum).clamp(-normal_gate * 0.72, normal_gate * 0.72);
                let xyz_new = [
                    pi.xyz[0] + shift * pi.normal[0],
                    pi.xyz[1] + shift * pi.normal[1],
                    pi.xyz[2] + shift * pi.normal[2],
                ];
                let nl = dot32(n_sum, n_sum).sqrt();
                let n_new =
                    if nl > 1e-12 { [n_sum[0] / nl, n_sum[1] / nl, n_sum[2] / nl] } else { pi.normal };
                ConsolPt { xyz: xyz_new, normal: n_new, conf: pi.conf }
            })
            .collect()
    }
}

pub(super) fn consolidate_surfels_adaptive(
    mut tracks: Vec<FusedTrack>,
    coarse_radius: f64,
    coarse_gate: f64,
    dedup_mult: f64,
    plane_prune_mult: f32,
    strict_masks: &[(&CameraPose, &MaskImage)],
    dilated_masks: Option<&[DilatedMask]>,
) -> Vec<(DensePoint, TrackEvidence)> {
    if tracks.len() < 32 {
        return tracks.into_iter().map(|t| (t.point, t.evidence)).collect();
    }
    let orig_xyz: Vec<[f32; 3]> = tracks.iter().map(|t| t.point.xyz).collect();
    let pitches: Vec<f64> = tracks.iter().map(|t| t.pitch).collect();
    let mut ps = pitches.clone();
    ps.sort_unstable_by(f64::total_cmp);
    let p10 = ps[ps.len() / 10].max(1e-9);
    let p50 = ps[ps.len() / 2].max(p10);
    let p90 = ps[ps.len() * 9 / 10].max(p10);
    let uniform = p90 / p10 < 3.2;
    let mut conf_med: Vec<f64> = tracks.iter().map(|t| t.conf).collect();
    conf_med.sort_unstable_by(f64::total_cmp);
    let c_scale = conf_med[conf_med.len() / 2].max(1e-18);
    let mut cpts: Vec<ConsolPt> = tracks
        .iter()
        .map(|t| ConsolPt {
            xyz: t.point.xyz,
            normal: t.point.normal,
            conf: (t.conf / c_scale).clamp(0.05, 50.0) as f32,
        })
        .collect();
    cpts = run_pn_pass(
        &cpts,
        &pitches,
        uniform,
        p90,
        SmoothingPass {
            radius_mult: coarse_radius,
            normal_gate_mult: coarse_gate,
            min_cn: 0.76,
            self_scale: 0.14,
        },
    );
    cpts = run_pn_pass(
        &cpts,
        &pitches,
        uniform,
        p90,
        SmoothingPass {
            radius_mult: coarse_radius * 0.88,
            normal_gate_mult: coarse_gate * 0.84,
            min_cn: 0.79,
            self_scale: 0.14,
        },
    );
    cpts = run_pn_pass(
        &cpts,
        &pitches,
        uniform,
        p90,
        SmoothingPass {
            radius_mult: coarse_radius * 0.75,
            normal_gate_mult: coarse_gate * 0.68,
            min_cn: 0.81,
            self_scale: 0.16,
        },
    );
    cpts = run_pn_pass(
        &cpts,
        &pitches,
        uniform,
        p90,
        SmoothingPass { radius_mult: 2.3, normal_gate_mult: 1.7, min_cn: 0.83, self_scale: 0.18 },
    );
    cpts = run_pn_pass(
        &cpts,
        &pitches,
        uniform,
        p90,
        SmoothingPass { radius_mult: 2.0, normal_gate_mult: 1.4, min_cn: 0.85, self_scale: 0.20 },
    );
    for (t, cp) in tracks.iter_mut().zip(&cpts) {
        t.point.xyz = cp.xyz;
        t.point.normal = cp.normal;
    }
    if !strict_masks.is_empty() || dilated_masks.is_some() {
        tracks.par_iter_mut().enumerate().for_each(|(i, t)| {
            let d = [
                t.point.xyz[0] - orig_xyz[i][0],
                t.point.xyz[1] - orig_xyz[i][1],
                t.point.xyz[2] - orig_xyz[i][2],
            ];
            if dot32(d, d) <= (0.25 * t.pitch as f32).powi(2) {
                return;
            }
            let ok = if !strict_masks.is_empty() {
                foreground_visible(&t.point.xyz.map(f64::from), strict_masks)
            } else if let Some(dm) = dilated_masks {
                dilated_silhouette_ok(t.point.xyz, dm)
            } else {
                true
            };
            if !ok {
                t.point.xyz = orig_xyz[i];
            }
        });
    }
    let mut merged: SurfelBuckets = FastMap::default();
    merged.reserve(tracks.len());
    let uniform_dedup = (p50 * dedup_mult).max(1e-9);
    for t in tracks {
        let p = t.point;
        let (oct, step) = if uniform {
            (0i32, uniform_dedup)
        } else {
            let cell = (t.pitch * dedup_mult).max(1e-9);
            let o = cell.log2().floor() as i32;
            (o, 2.0_f64.powi(o))
        };
        let key = p.xyz.map(|v| (f64::from(v) / step).floor() as i64);
        let w = t.conf;
        let sw = 1.0 / (f64::from(p.sigma_m) * f64::from(p.sigma_m)).max(1e-14);
        let bucket = merged.entry((oct, key)).or_default();
        let slot = bucket.iter_mut().find(|(acc, _)| dot32(acc.ref_normal, p.normal) > 0.70);
        let (entry, min_pitch) = if let Some(e) = slot {
            e
        } else {
            let next = bucket.len();
            bucket.push((
                SurfelAcc {
                    xyz: [0.0; 3],
                    normal: [0.0; 3],
                    rgb: [0.0; 3],
                    ref_normal: p.normal,
                    best_normal: p.normal,
                    best_sigma: f32::INFINITY,
                    w_sum: 0.0,
                    sigma_w_sum: 0.0,
                    evidence: t.evidence,
                    evidence_w: w,
                },
                t.pitch,
            ));
            &mut bucket[next]
        };
        if t.pitch < *min_pitch {
            *min_pitch = t.pitch;
        }
        for k in 0..3 {
            entry.xyz[k] += w * f64::from(p.xyz[k]);
            entry.normal[k] += w * f64::from(p.normal[k]);
            entry.rgb[k] += w * f64::from(p.rgb[k]);
        }
        if p.sigma_m < entry.best_sigma {
            entry.best_sigma = p.sigma_m;
            entry.best_normal = p.normal;
        }
        // Merged tracks share their views, so keep the best-supported one.
        if w > entry.evidence_w {
            entry.evidence = t.evidence;
            entry.evidence_w = w;
        }
        entry.w_sum += w;
        entry.sigma_w_sum += sw;
    }
    let mut out_pts: Vec<DensePoint> = Vec::with_capacity(merged.len());
    let mut out_evidence: Vec<TrackEvidence> = Vec::with_capacity(merged.len());
    let mut out_pitches: Vec<f64> = Vec::with_capacity(merged.len());
    for bucket in merged.into_values() {
        for (acc, pitch) in bucket {
            let inv_w = 1.0 / acc.w_sum;
            let xyz = acc.xyz.map(|v| (v * inv_w) as f32);
            if !strict_masks.is_empty() && !foreground_visible(&xyz.map(f64::from), strict_masks) {
                continue;
            }
            let normal = if norm(&acc.normal) > 0.3 * acc.w_sum {
                unit(&acc.normal).map(|v| v as f32)
            } else {
                acc.best_normal
            };
            let rgb = acc.rgb.map(|v| (v * inv_w).round().clamp(0.0, 255.0) as u8);
            let sigma_m = (1.0 / acc.sigma_w_sum.max(1e-14)).sqrt() as f32;
            out_pts.push(DensePoint { xyz, normal, rgb, sigma_m });
            out_pitches.push(pitch);
            out_evidence.push(acc.evidence);
        }
    }
    if out_pts.len() > 2000 {
        let prune_cpts: Vec<ConsolPt> =
            out_pts.iter().map(|p| ConsolPt { xyz: p.xyz, normal: p.normal, conf: 1.0 }).collect();
        if uniform {
            let step_iso = (p90 * 3.1).max(1e-9);
            let all_idx: Vec<usize> = (0..prune_cpts.len()).collect();
            let grid = FlatGrid::build(&prune_cpts, &all_idx, step_iso);
            let inv_step = 1.0 / grid.step;
            return out_pts
                .par_iter()
                .enumerate()
                .filter_map(|(i, &p)| {
                    let r = (out_pitches[i] * 3.0).max(1e-9) as f32;
                    let r2 = r * r;
                    let p_tol = out_pitches[i] as f32 * plane_prune_mult;
                    let key = [
                        (f64::from(p.xyz[0]) * inv_step).floor() as i64,
                        (f64::from(p.xyz[1]) * inv_step).floor() as i64,
                        (f64::from(p.xyz[2]) * inv_step).floor() as i64,
                    ];
                    let mut total_n = 0usize;
                    let mut plane_n = 0usize;
                    for dz in -1..=1 {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                for &j_u32 in grid.cell([key[0] + dx, key[1] + dy, key[2] + dz]) {
                                    let j = j_u32 as usize;
                                    if j == i {
                                        continue;
                                    }
                                    let pj = prune_cpts[j];
                                    let dv =
                                        [pj.xyz[0] - p.xyz[0], pj.xyz[1] - p.xyz[1], pj.xyz[2] - p.xyz[2]];
                                    if dot32(dv, dv) <= r2 {
                                        total_n += 1;
                                        let cn = dot32(p.normal, pj.normal);
                                        if cn >= 0.72 {
                                            let n_avg = [
                                                p.normal[0] + pj.normal[0],
                                                p.normal[1] + pj.normal[1],
                                                p.normal[2] + pj.normal[2],
                                            ];
                                            let delta = (dot32(dv, n_avg) / (1.0 + cn)).abs();
                                            if delta <= p_tol {
                                                plane_n += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if total_n < 2 || (total_n >= 6 && plane_n < 2) {
                        None
                    } else {
                        Some((p, out_evidence[i]))
                    }
                })
                .collect();
        } else {
            let mut by_oct: FastMap<i32, Vec<usize>> = FastMap::default();
            let mut octs = Vec::with_capacity(prune_cpts.len());
            for (idx, &pitch) in out_pitches.iter().enumerate() {
                let r = (pitch * 3.0).max(1e-9);
                let oct = r.log2().floor() as i32;
                octs.push(oct);
                by_oct.entry(oct).or_default().push(idx);
            }
            let oct_grids: FastMap<i32, FlatGrid> = by_oct
                .into_iter()
                .map(|(oct, subset)| (oct, FlatGrid::build(&prune_cpts, &subset, 2.0_f64.powi(oct + 1))))
                .collect();
            return out_pts
                .par_iter()
                .enumerate()
                .filter_map(|(i, &p)| {
                    let r = (out_pitches[i] * 3.0).max(1e-9) as f32;
                    let r2 = r * r;
                    let p_tol = out_pitches[i] as f32 * plane_prune_mult;
                    let oct_i = octs[i];
                    let mut total_n = 0usize;
                    let mut plane_n = 0usize;
                    for d_oct in -1..=1 {
                        let Some(grid) = oct_grids.get(&(oct_i + d_oct)) else {
                            continue;
                        };
                        let inv_step = 1.0 / grid.step;
                        let rc = if d_oct < 0 { 2 } else { 1 };
                        let key = [
                            (f64::from(p.xyz[0]) * inv_step).floor() as i64,
                            (f64::from(p.xyz[1]) * inv_step).floor() as i64,
                            (f64::from(p.xyz[2]) * inv_step).floor() as i64,
                        ];
                        for dz in -rc..=rc {
                            for dy in -rc..=rc {
                                for dx in -rc..=rc {
                                    for &j_u32 in grid.cell([key[0] + dx, key[1] + dy, key[2] + dz]) {
                                        let j = j_u32 as usize;
                                        if j == i {
                                            continue;
                                        }
                                        let pj = prune_cpts[j];
                                        let dv = [
                                            pj.xyz[0] - p.xyz[0],
                                            pj.xyz[1] - p.xyz[1],
                                            pj.xyz[2] - p.xyz[2],
                                        ];
                                        if dot32(dv, dv) <= r2 {
                                            total_n += 1;
                                            let cn = dot32(p.normal, pj.normal);
                                            if cn >= 0.72 {
                                                let n_avg = [
                                                    p.normal[0] + pj.normal[0],
                                                    p.normal[1] + pj.normal[1],
                                                    p.normal[2] + pj.normal[2],
                                                ];
                                                let delta = (dot32(dv, n_avg) / (1.0 + cn)).abs();
                                                if delta <= p_tol {
                                                    plane_n += 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if total_n < 2 || (total_n >= 6 && plane_n < 2) {
                        None
                    } else {
                        Some((p, out_evidence[i]))
                    }
                })
                .collect();
        }
    }
    out_pts.into_iter().zip(out_evidence).collect()
}
