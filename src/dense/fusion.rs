//! Silhouette checks, stereo track formation and carving votes.

use super::evidence::{back_projection, evidence_subpixel};
use super::sigma::{track_evidence, Sighting, TrackEvidence};
use super::{world_point, HullBounds, MvsConfig, Plane, Source, View, LEVELS};
use crate::auto_types::{CameraPose, DensePoint, MaskImage};
use crate::geom::{dot, mv3, sub, unit, V3};
use crate::scheduler::prelude::*;

fn center_variance(pose: &CameraPose, direction: &V3) -> f64 {
    dot(direction, &mv3(&pose.cov_center, direction)).max(0.0)
}

pub(super) fn foreground_visible(xyz: &V3, masks: &[(&CameraPose, &MaskImage)]) -> bool {
    masks.iter().all(|(pose, mask)| {
        pose.project(xyz).is_none_or(|[u, v]| {
            let x = u.round() as i64;
            let y = v.round() as i64;
            x < 0
                || y < 0
                || x >= i64::from(mask.width)
                || y >= i64::from(mask.height)
                || mask.is_foreground(x, y)
        })
    })
}

pub(super) struct DilatedMask {
    r: [f32; 9],
    t: [f32; 3],
    focal: f32,
    cx: f32,
    cy: f32,
    k1: f32,
    k2: f32,
    p1: f32,
    p2: f32,
    full_w: i32,
    full_h: i32,
    off_x: i32,
    off_y: i32,
    bw: usize,
    bh: usize,
    fg: Vec<u8>,
}

impl DilatedMask {
    pub(super) fn new(pose: &CameraPose, mask: &MaskImage, radius: usize) -> Self {
        let w = mask.width as usize;
        let h = mask.height as usize;
        let (off_x, off_y, bw, bh, fg) =
            if let Some([left, top, right, bottom]) = super::pyramid::foreground_bounds(mask) {
                let x0 = left.saturating_sub(radius);
                let y0 = top.saturating_sub(radius);
                let x1 = (right + radius).min(w - 1);
                let y1 = (bottom + radius).min(h - 1);
                let bw = x1 - x0 + 1;
                let bh = y1 - y0 + 1;
                let mut horiz = vec![0u8; bw * bh];
                for y in y0..=y1 {
                    let src_row = y * w;
                    let dst_row = (y - y0) * bw;
                    for x in x0..=x1 {
                        if mask.foreground[src_row + x] != 0 {
                            let lx = x - x0;
                            let lo = lx.saturating_sub(radius);
                            let hi = (lx + radius).min(bw - 1);
                            horiz[dst_row + lo..=dst_row + hi].fill(1);
                        }
                    }
                }
                let mut fg = vec![0u8; bw * bh];
                for by in 0..bh {
                    let lo = by.saturating_sub(radius);
                    let hi = (by + radius).min(bh - 1);
                    let dst = &mut fg[by * bw..by * bw + bw];
                    for yy in lo..=hi {
                        let src = &horiz[yy * bw..yy * bw + bw];
                        for bx in 0..bw {
                            dst[bx] |= src[bx];
                        }
                    }
                }
                (x0 as i32, y0 as i32, bw, bh, fg)
            } else {
                (0, 0, 0, 0, Vec::new())
            };
        Self {
            r: pose.r_w2c.map(|v| v as f32),
            t: pose.t_w2c.map(|v| v as f32),
            focal: pose.focal as f32,
            cx: pose.cx as f32,
            cy: pose.cy as f32,
            k1: pose.k1 as f32,
            k2: pose.k2 as f32,
            p1: pose.p1 as f32,
            p2: pose.p2 as f32,
            full_w: mask.width as i32,
            full_h: mask.height as i32,
            off_x,
            off_y,
            bw,
            bh,
            fg,
        }
    }

    #[inline(always)]
    fn project(&self, p: [f32; 3]) -> Option<[f32; 2]> {
        let cz = self.r[6] * p[0] + self.r[7] * p[1] + self.r[8] * p[2] + self.t[2];
        if cz.is_nan() || cz <= 1e-6 {
            return None;
        }
        let cx = self.r[0] * p[0] + self.r[1] * p[1] + self.r[2] * p[2] + self.t[0];
        let cy = self.r[3] * p[0] + self.r[4] * p[1] + self.r[5] * p[2] + self.t[1];
        let x = cx / cz;
        let y = cy / cz;
        let r2 = x * x + y * y;
        let rad = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
        let xd = x * rad + 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x);
        let yd = y * rad + self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y;
        Some([self.cx + self.focal * xd, self.cy + self.focal * yd])
    }

    #[inline(always)]
    fn contains(&self, x: i32, y: i32) -> bool {
        let bx = x - self.off_x;
        let by = y - self.off_y;
        if bx < 0 || by < 0 || (bx as usize) >= self.bw || (by as usize) >= self.bh {
            return false;
        }
        self.fg[by as usize * self.bw + bx as usize] != 0
    }
}

fn dilated_silhouette_fast_check(xyz: [f32; 3], masks: &[DilatedMask]) -> bool {
    let stride = (masks.len() / 12).max(1);
    let mut fails = 0usize;
    for m in masks.iter().step_by(stride) {
        if let Some([u, v]) = m.project(xyz) {
            let x = u.round() as i32;
            let y = v.round() as i32;
            if x >= 0 && y >= 0 && x < m.full_w && y < m.full_h && !m.contains(x, y) {
                fails += 1;
                if fails > 1 {
                    return false;
                }
            }
        }
    }
    true
}

pub(super) fn dilated_silhouette_ok(xyz: [f32; 3], masks: &[DilatedMask]) -> bool {
    let total = masks.len();
    let max_fail = (total * 4) / 100;
    let mut in_frame = 0usize;
    let mut fails = 0usize;
    for m in masks {
        if let Some([u, v]) = m.project(xyz) {
            let x = u.round() as i32;
            let y = v.round() as i32;
            if x >= 0 && y >= 0 && x < m.full_w && y < m.full_h {
                in_frame += 1;
                if !m.contains(x, y) {
                    fails += 1;
                    if fails > max_fail {
                        return false;
                    }
                }
            }
        }
    }
    in_frame > 0 && (in_frame - fails) * 100 >= in_frame * 96
}

pub(super) fn hull_enclosure_ok(
    xyz: [f32; 3],
    views: &[View<'_>],
    bounds: &[[HullBounds; LEVELS]],
    level: usize,
    hull_tol: f32,
) -> bool {
    let stride = (views.len() / 24).max(1);
    let mut checked = 0usize;
    let mut fails = 0usize;
    let total = views.len().div_ceil(stride);
    let max_fail = ((total * 6) / 100).max(1);
    for vi in (0..views.len()).step_by(stride) {
        let fc = &views[vi].fine_cam;
        let cz = fc.r[6] * xyz[0] + fc.r[7] * xyz[1] + fc.r[8] * xyz[2] + fc.t[2];
        if cz <= 1e-4 {
            continue;
        }
        let cx = fc.r[0] * xyz[0] + fc.r[1] * xyz[1] + fc.r[2] * xyz[2] + fc.t[0];
        let cy = fc.r[3] * xyz[0] + fc.r[4] * xyz[1] + fc.r[5] * xyz[2] + fc.t[1];
        let sc = fc.focal / cz;
        let ux = (fc.cx + sc * cx).round() as i32;
        let vy = (fc.cy + sc * cy).round() as i32;
        if ux < 0 || vy < 0 || ux >= fc.w || vy >= fc.h {
            continue;
        }
        checked += 1;
        let w = fc.w as usize;
        let b = &bounds[vi][level];
        let idx = vy as usize * w + ux as usize;
        let mut ok = false;
        let inv_min = b.inv_min[idx];
        let inv_max = b.inv_max[idx];
        if inv_min > 0.0 && inv_max >= inv_min {
            let z_front = 1.0 / inv_max;
            let z_back = 1.0 / inv_min;
            ok = cz >= z_front - hull_tol && cz <= z_back + hull_tol;
        } else {
            let y0 = (vy - 1).max(0) as usize;
            let y1 = (vy + 1).min(fc.h - 1) as usize;
            let x0 = (ux - 1).max(0) as usize;
            let x1 = (ux + 1).min(fc.w - 1) as usize;
            'nbr: for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let j = ny * w + nx;
                    let a = b.inv_min[j];
                    let bb = b.inv_max[j];
                    if a > 0.0 && bb >= a {
                        let z_front = 1.0 / bb;
                        let z_back = 1.0 / a;
                        if cz >= z_front - hull_tol && cz <= z_back + hull_tol {
                            ok = true;
                            break 'nbr;
                        }
                    }
                }
            }
        }
        if !ok {
            fails += 1;
            if fails > max_fail {
                return false;
            }
        }
    }
    checked > 0 && (checked - fails) * 100 >= checked * 94
}

pub(super) struct FusedTrack {
    pub(super) point: DensePoint,
    pub(super) pitch: f64,
    pub(super) conf: f64,
    pub(super) support: u32,
    pub(super) evidence: TrackEvidence,
}

#[derive(Clone, Copy, Default)]
pub(super) struct DepthVote {
    pub(super) z: f32,
    owner: u32,
}

pub(super) fn retain_depth_votes(maps: &mut [Vec<DepthVote>], keep: &[bool]) {
    maps.par_iter_mut().for_each(|map| {
        for vote in map {
            if vote.z > 0.0 && !keep[vote.owner as usize] {
                vote.z = 0.0;
            }
        }
    });
}

#[test]
fn rejected_tracks_lose_seed_and_peer_carving_votes() {
    let a = DepthVote { z: 2.0, owner: 0 };
    let b = DepthVote { z: 3.0, owner: 1 };
    let c = DepthVote { z: 4.0, owner: 2 };
    let mut maps = vec![vec![a, b], vec![c, a], vec![b, c, a]];
    retain_depth_votes(&mut maps, &[false, true, true]);
    assert_eq!(maps[0][0].z, 0.0);
    assert_eq!(maps[1][1].z, 0.0);
    assert_eq!(maps[2][2].z, 0.0);
    assert_eq!(maps[2][1].z, 4.0);
    retain_depth_votes(&mut maps, &[false, true, false]);
    assert_eq!(maps[1][0].z, 0.0);
    assert_eq!(maps[2][1].z, 0.0);
    assert_eq!(maps[0][1].z, 3.0);
    assert_eq!(maps[2][0].z, 3.0);
}

pub(super) fn stereo_fuse(
    views: &[View<'_>],
    peers: &[Vec<Source>],
    maps: &[Vec<Plane>],
    level: usize,
    masks: &[(&CameraPose, &MaskImage)],
    specimen_pre_masks: Option<&[DilatedMask]>,
    config: MvsConfig,
) -> (Vec<FusedTrack>, Vec<Vec<DepthVote>>) {
    let mut view_order: Vec<(f64, usize)> = (0..views.len())
        .map(|vi| {
            let img = &views[vi].levels[level];
            let mut ds = Vec::new();
            let stride = (maps[vi].len() / 2048).max(1);
            for p in maps[vi].iter().step_by(stride) {
                if p.cost <= config.max_plane_cost && p.inverse_depth > 0.0 {
                    ds.push(1.0 / (f64::from(p.inverse_depth) * f64::from(img.focal)));
                }
            }
            ds.sort_unstable_by(f64::total_cmp);
            let med = ds.get(ds.len() / 2).copied().unwrap_or(f64::INFINITY);
            (med, vi)
        })
        .collect();
    view_order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut visited: Vec<Vec<u8>> = views.iter().map(|v| vec![0u8; v.levels[level].valid.len()]).collect();
    let mut verified_depths: Vec<Vec<DepthVote>> =
        views.iter().map(|v| vec![DepthVote::default(); v.levels[level].valid.len()]).collect();
    let mut tracks = Vec::new();
    let mut obs: Vec<(usize, usize, V3, V3, f64, f64)> = Vec::with_capacity(32);
    for (_, vi) in view_order {
        let view = &views[vi];
        let image = &view.levels[level];
        let view_peers = &peers[vi];
        if view_peers.is_empty() {
            continue;
        }
        let required = if config.specimen {
            config.min_support.min(view_peers.len())
        } else if view_peers.len() >= 4 {
            3
        } else {
            2.min(view_peers.len())
        };
        let n_px = maps[vi].len();
        for i in 0..n_px {
            if visited[vi][i] != 0 {
                continue;
            }
            let plane = maps[vi][i];
            if plane.cost > config.max_plane_cost || plane.inverse_depth <= 0.0 {
                continue;
            }
            let (x, y) = ((i % image.width) as f32, (i / image.width) as f32);
            let ray = image.ray(x, y);
            let depth = 1.0 / f64::from(plane.inverse_depth);
            let world = world_point(view, ray, depth);
            let ref_normal = mv3(&view.inverse, &unit(&plane.normal.map(f64::from)));
            let dir0 = unit(&sub(&world, &view.center));
            let ref_var = center_variance(view.pose, &dir0);
            let pitch0 = depth / f64::from(image.focal);
            obs.clear();
            let mut w_sum = 0.0_f64;
            let mut cost_sum = f64::from(plane.cost);
            for source in view_peers {
                let other = &views[source.index];
                let q = source.to_source(ray, plane.inverse_depth);
                let Some((found, other_px)) = evidence_subpixel(
                    &other.levels[level],
                    &maps[source.index],
                    q,
                    plane.inverse_depth,
                    config.max_evidence_cost,
                    config.max_depth_error,
                ) else {
                    continue;
                };
                if back_projection(image, source, &found, x, y) >= config.max_back_proj_px {
                    continue;
                }
                let other_normal = mv3(&other.inverse, &unit(&found.normal.map(f64::from)));
                if dot(&ref_normal, &other_normal) <= config.min_normal_cos {
                    continue;
                }
                let other_depth = 1.0 / f64::from(found.inverse_depth);
                let other_point = world_point(other, found.source_ray, other_depth);
                let other_pitch = other_depth / f64::from(other.levels[level].focal);
                let cosine = dot(&dir0, &unit(&sub(&world, &other.center))).clamp(-1.0, 1.0);
                let sine_sq = (1.0 - cosine * cosine).max(1e-5);
                let variance = (other_pitch * (0.12 + f64::from(plane.cost + found.cost))).powi(2) / sine_sq
                    + ref_var
                    + center_variance(other.pose, &dir0);
                let weight = 1.0 / variance.max(1e-18);
                w_sum += weight;
                cost_sum += f64::from(found.cost);
                obs.push((source.index, other_px, other_point, other_normal, other_pitch, weight));
            }
            let support = obs.len();
            let enough = if config.specimen {
                support >= required || (support >= 2 && plane.cost <= config.strict_2view_cost)
            } else {
                support >= required
            };
            if !enough || (w_sum.is_nan() || w_sum <= 0.0) {
                continue;
            }
            let ref_weight = w_sum / support as f64;
            let total_w0 = w_sum + ref_weight;
            let mut mean_p = [ref_weight * world[0], ref_weight * world[1], ref_weight * world[2]];
            let mut mean_n =
                [ref_weight * ref_normal[0], ref_weight * ref_normal[1], ref_weight * ref_normal[2]];
            for &(_, _, pt, nm, _, wt) in &obs {
                for k in 0..3 {
                    mean_p[k] += wt * pt[k];
                    mean_n[k] += wt * nm[k];
                }
            }
            let p1 = mean_p.map(|v| v / total_w0);
            let (p_final, n_final, spread, total_w) = if support >= 3 {
                let h_scale2 = (1.35 * pitch0).powi(2).max(1e-18);
                let d0 = sub(&world, &p1);
                let hw0 = ref_weight / (1.0 + dot(&d0, &d0) / h_scale2);
                let mut fp = [hw0 * world[0], hw0 * world[1], hw0 * world[2]];
                let mut fnrm = [hw0 * ref_normal[0], hw0 * ref_normal[1], hw0 * ref_normal[2]];
                let mut fw_sum = hw0;
                let mut var_acc = hw0 * dot(&d0, &d0);
                for &(_, _, pt, nm, _, wt) in &obs {
                    let dk = sub(&pt, &p1);
                    let r2 = dot(&dk, &dk);
                    let hwk = wt / (1.0 + r2 / h_scale2);
                    for k in 0..3 {
                        fp[k] += hwk * pt[k];
                        fnrm[k] += hwk * nm[k];
                    }
                    fw_sum += hwk;
                    var_acc += hwk * r2;
                }
                let pf = fp.map(|v| v / fw_sum);
                let dp = sub(&pf, &p1);
                let sp = (var_acc / fw_sum - dot(&dp, &dp)).max(0.0);
                (pf, unit(&fnrm), sp, fw_sum)
            } else {
                let d0 = sub(&world, &p1);
                let mut var_acc = ref_weight * dot(&d0, &d0);
                for &(_, _, pt, _, _, wt) in &obs {
                    let dk = sub(&pt, &p1);
                    var_acc += wt * dot(&dk, &dk);
                }
                (p1, unit(&mean_n), (var_acc / total_w0).max(0.0), total_w0)
            };
            let n_obs = (support + 1) as f64;
            if spread > (config.max_spread_mult * pitch0).powi(2)
                || spread / n_obs > (config.max_sem_mult * pitch0).powi(2)
            {
                continue;
            }
            if !config.specimen && !foreground_visible(&p_final, masks) {
                continue;
            }
            let xyz_f32 = p_final.map(|v| v as f32);
            if let Some(dm) = specimen_pre_masks {
                if !dilated_silhouette_fast_check(xyz_f32, dm) {
                    continue;
                }
            }
            let Some([u, v]) = view.pose.project(&p_final) else {
                continue;
            };
            let cov = (support as f64) / total_w.max(1e-18);
            let sigma_m = (spread + cov + (0.25 * pitch0).powi(2)).sqrt() as f32;
            let fc0 = &view.fine_cam;
            let z0 = fc0.r[6] * xyz_f32[0] + fc0.r[7] * xyz_f32[1] + fc0.r[8] * xyz_f32[2] + fc0.t[2];
            visited[vi][i] = 1;
            let owner = tracks.len() as u32;
            if z0 > 0.0 && z0.is_finite() {
                verified_depths[vi][i] = DepthVote { z: z0, owner };
            }
            let mut min_pitch = pitch0;
            for &(vk, px_k, _, _, pitch_k, _) in &obs {
                if pitch_k < min_pitch {
                    min_pitch = pitch_k;
                }
                let fck = &views[vk].fine_cam;
                let zk = fck.r[6] * xyz_f32[0] + fck.r[7] * xyz_f32[1] + fck.r[8] * xyz_f32[2] + fck.t[2];
                if zk > 0.0 && zk.is_finite() && verified_depths[vk][px_k].z == 0.0 {
                    verified_depths[vk][px_k] = DepthVote { z: zk, owner };
                }
                if pitch_k >= 0.72 * pitch0 {
                    visited[vk][px_k] = 1;
                }
            }
            let mean_cost = cost_sum / n_obs;
            let conf = n_obs.powf(1.6) / ((min_pitch * (0.14 + mean_cost)).powi(2)).max(1e-18);
            let seed = Sighting { view: vi, pixel: i, point: world };
            let evidence = track_evidence(views, maps, level, &p_final, seed, &obs);
            tracks.push(FusedTrack {
                evidence,
                point: DensePoint {
                    xyz: xyz_f32,
                    normal: n_final.map(|v| -v as f32),
                    rgb: view.img.sample(u, v),
                    sigma_m,
                },
                pitch: min_pitch,
                conf,
                support: (support + 1) as u32,
            });
        }
    }
    (tracks, verified_depths)
}
