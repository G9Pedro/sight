//! Triangulate consistent observations, extend tracks and refine pixels.

pub(super) struct TrackDescriptors<'a> {
    pub(super) hp_pts: &'a [Vec<V2>],
    pub(super) hp_desc: &'a [Vec<f32>],
    pub(super) cl_pts: &'a [Vec<V2>],
    pub(super) cl_desc: &'a [Vec<f32>],
}

pub(super) struct TrackPolicy {
    pub(super) edge_px: f64,
    pub(super) track_px: f64,
    pub(super) prefer_three_plus: bool,
    pub(super) max_tracks: usize,
}

use super::geometry::{pose_ray_world, ObjectBounds};
use super::{inv3_mat, BaTrack};
use crate::auto_types::CameraPose;
use crate::ba::{self, BaCamera, BaLens, BaObs, BaProblem};
use crate::features::{dot128, Gray};
use crate::geom::{dot, norm, sub, tr3, unit, M3, V2, V3};
use crate::scheduler::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

fn uf_find_id(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let p = parent[x];
        parent[x] = parent[p];
        x = p;
    }
    x
}

fn triangulate_track_obs(
    poses: &[CameraPose],
    centers: &[V3],
    r_c2ws: &[M3],
    obs: &[(usize, u32, V2)],
    cos_min: f64,
    ObjectBounds { obj_center, hull_radius, min_depth }: ObjectBounds<'_>,
) -> Option<V3> {
    if obs.len() < 2 {
        return None;
    }
    let mut a_mat = [[0.0_f64; 3]; 3];
    let mut b_vec = [0.0_f64; 3];
    let mut rays = Vec::with_capacity(obs.len());
    for &(v, _, uv) in obs {
        let r = pose_ray_world(&poses[v], &r_c2ws[v], uv);
        rays.push(r);
        let c = &centers[v];
        for row in 0..3 {
            for col in 0..3 {
                let pij = (if row == col { 1.0 } else { 0.0 }) - r[row] * r[col];
                a_mat[row][col] += pij;
                b_vec[row] += pij * c[col];
            }
        }
    }
    let mut min_cos = 1.0_f64;
    for i in 0..rays.len() {
        for j in (i + 1)..rays.len() {
            min_cos = min_cos.min(dot(&rays[i], &rays[j]));
        }
    }
    if min_cos > cos_min {
        return None;
    }
    let a_inv = inv3_mat(&a_mat)?;
    let x0 = [
        a_inv[0][0] * b_vec[0] + a_inv[0][1] * b_vec[1] + a_inv[0][2] * b_vec[2],
        a_inv[1][0] * b_vec[0] + a_inv[1][1] * b_vec[1] + a_inv[1][2] * b_vec[2],
        a_inv[2][0] * b_vec[0] + a_inv[2][1] * b_vec[1] + a_inv[2][2] * b_vec[2],
    ];
    if !x0.iter().all(|v| v.is_finite()) || norm(&sub(&x0, obj_center)) > hull_radius * 1.25 {
        return None;
    }
    let gn_obs: Vec<ba::PointObservation> = obs
        .iter()
        .map(|&(v, _, uv)| {
            (poses[v].r_w2c, poses[v].t_w2c, ba::lens_params(&poses[v]), ba::lens_aspect(&poses[v]), uv)
        })
        .collect();
    let x = ba::refine_point_3d(&gn_obs, x0, 5).unwrap_or(x0);
    if !x.iter().all(|v| v.is_finite()) || norm(&sub(&x, obj_center)) > hull_radius {
        return None;
    }
    for &(v, _, _) in obs {
        if poses[v].to_camera(&x)[2] < min_depth {
            return None;
        }
    }
    Some(x)
}

pub(super) fn build_clean_tracks(
    poses: &[CameraPose],
    idx_pairs: &[super::IndexedPair],
    hp_pts: &[Vec<V2>],
    cl_pts: &[Vec<V2>],
    ObjectBounds { obj_center, hull_radius, min_depth }: ObjectBounds<'_>,
    TrackPolicy { edge_px, track_px, prefer_three_plus, max_tracks }: TrackPolicy,
) -> Vec<BaTrack> {
    let n = poses.len();
    let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let r_c2ws: Vec<M3> = poses.iter().map(|p| tr3(&p.r_w2c)).collect();
    let cos_edge = 3.0_f64.to_radians().cos();
    let cos_track = 3.8_f64.to_radians().cos();

    let mut good_edges: Vec<(f64, usize, u8, u32, usize, u32)> = idx_pairs
        .par_iter()
        .flat_map_iter(|(a, b, ms)| {
            let pa = &poses[*a];
            let pb = &poses[*b];
            let ca = &centers[*a];
            let cb = &centers[*b];
            let rc2wa = &r_c2ws[*a];
            let rc2wb = &r_c2ws[*b];
            let mut out = Vec::new();
            for &(src, ia, ib) in ms {
                let uva = if src == 0 { hp_pts[*a][ia as usize] } else { cl_pts[*a][ia as usize] };
                let uvb = if src == 0 { hp_pts[*b][ib as usize] } else { cl_pts[*b][ib as usize] };
                let ra = pose_ray_world(pa, rc2wa, uva);
                let rb = pose_ray_world(pb, rc2wb, uvb);
                let bb = dot(&ra, &rb);
                if bb > cos_edge {
                    continue;
                }
                let det = 1.0 - bb * bb;
                if det < 1e-6 {
                    continue;
                }
                let d = sub(cb, ca);
                let s1 = (dot(&d, &ra) - bb * dot(&d, &rb)) / det;
                let s2 = (bb * dot(&d, &ra) - dot(&d, &rb)) / det;
                if s1 < min_depth || s2 < min_depth {
                    continue;
                }
                let x = [
                    0.5 * (ca[0] + s1 * ra[0] + cb[0] + s2 * rb[0]),
                    0.5 * (ca[1] + s1 * ra[1] + cb[1] + s2 * rb[1]),
                    0.5 * (ca[2] + s1 * ra[2] + cb[2] + s2 * rb[2]),
                ];
                if norm(&sub(&x, obj_center)) > hull_radius {
                    continue;
                }
                let (Some(qa), Some(qb)) = (pa.project(&x), pb.project(&x)) else {
                    continue;
                };
                let ea = (qa[0] - uva[0]).hypot(qa[1] - uva[1]);
                let eb = (qb[0] - uvb[0]).hypot(qb[1] - uvb[1]);
                if ea < edge_px && eb < edge_px {
                    out.push((ea + eb, *a, src, ia, *b, ib));
                }
            }
            out
        })
        .collect();

    good_edges.sort_unstable_by(|x, y| {
        x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.4.cmp(&y.4)).then(x.3.cmp(&y.3))
    });

    let words = n.div_ceil(64).max(1);
    let mut key_to_id: HashMap<(usize, u8, u32), usize> = HashMap::new();
    let mut id_to_key: Vec<(usize, u8, u32)> = Vec::new();
    let mut parent: Vec<usize> = Vec::new();
    let mut view_bits: Vec<u64> = Vec::new();

    let get_id = |k: (usize, u8, u32),
                  key_to_id: &mut HashMap<(usize, u8, u32), usize>,
                  id_to_key: &mut Vec<(usize, u8, u32)>,
                  parent: &mut Vec<usize>,
                  view_bits: &mut Vec<u64>|
     -> usize {
        if let Some(&id) = key_to_id.get(&k) {
            return id;
        }
        let id = id_to_key.len();
        key_to_id.insert(k, id);
        id_to_key.push(k);
        parent.push(id);
        let base = view_bits.len();
        view_bits.resize(base + words, 0);
        view_bits[base + (k.0 / 64)] |= 1u64 << (k.0 % 64);
        id
    };

    for &(_, a, src, ia, b, ib) in &good_edges {
        let id_a = get_id((a, src, ia), &mut key_to_id, &mut id_to_key, &mut parent, &mut view_bits);
        let id_b = get_id((b, src, ib), &mut key_to_id, &mut id_to_key, &mut parent, &mut view_bits);
        let ra = uf_find_id(&mut parent, id_a);
        let rb = uf_find_id(&mut parent, id_b);
        if ra == rb {
            continue;
        }
        let ba = ra * words;
        let bb = rb * words;
        let mut conflict = false;
        for w in 0..words {
            if (view_bits[ba + w] & view_bits[bb + w]) != 0 {
                conflict = true;
                break;
            }
        }
        if !conflict {
            parent[ra] = rb;
            for w in 0..words {
                let va = view_bits[ba + w];
                view_bits[bb + w] |= va;
            }
        }
    }

    let mut groups: BTreeMap<usize, Vec<(usize, u8, u32)>> = BTreeMap::new();
    for (id, &key) in id_to_key.iter().enumerate() {
        let r = uf_find_id(&mut parent, id);
        groups.entry(r).or_default().push(key);
    }
    let group_list: Vec<Vec<(usize, u8, u32)>> = groups.into_values().filter(|g| g.len() >= 2).collect();

    let mut tracks: Vec<BaTrack> = group_list
        .into_par_iter()
        .filter_map(|nodes| {
            let src = nodes[0].1;
            let mut obs: Vec<(usize, u32, V2)> = nodes
                .into_iter()
                .map(|(v, s, idx)| {
                    let uv = if s == 0 { hp_pts[v][idx as usize] } else { cl_pts[v][idx as usize] };
                    (v, idx, uv)
                })
                .collect();
            obs.sort_unstable_by_key(|&(v, _, _)| v);
            let mut x = triangulate_track_obs(
                poses,
                &centers,
                &r_c2ws,
                &obs,
                cos_track,
                super::geometry::ObjectBounds { obj_center, hull_radius, min_depth },
            )?;
            loop {
                let mut worst_i = None;
                let mut worst_e = 0.0_f64;
                for (i, &(v, _, uv)) in obs.iter().enumerate() {
                    let e = match poses[v].project(&x) {
                        Some(q) => (q[0] - uv[0]).hypot(q[1] - uv[1]),
                        None => f64::INFINITY,
                    };
                    if e > worst_e {
                        worst_e = e;
                        worst_i = Some(i);
                    }
                }
                if worst_e <= track_px && worst_e.is_finite() {
                    let weights = vec![1.0_f64; obs.len()];
                    return Some(BaTrack { xyz: x, src, obs, weights });
                }
                if obs.len() <= 2 {
                    return None;
                }
                obs.remove(worst_i?);
                x = triangulate_track_obs(
                    poses,
                    &centers,
                    &r_c2ws,
                    &obs,
                    cos_track,
                    super::geometry::ObjectBounds { obj_center, hull_radius, min_depth },
                )?;
            }
        })
        .collect();

    if prefer_three_plus {
        let n3 = tracks.iter().filter(|t| t.obs.len() >= 3).count();
        if n3 >= 500 {
            let mut per_v3 = vec![0usize; n];
            for tr in &tracks {
                if tr.obs.len() >= 3 {
                    for &(v, _, _) in &tr.obs {
                        per_v3[v] += 1;
                    }
                }
            }
            tracks.retain(|tr| tr.obs.len() >= 3 || tr.obs.iter().any(|&(v, _, _)| per_v3[v] < 25));
        }
    }

    tracks.sort_unstable_by(|a, b| {
        b.obs
            .len()
            .cmp(&a.obs.len())
            .then_with(|| a.obs[0].0.cmp(&b.obs[0].0))
            .then_with(|| a.obs[0].2[0].total_cmp(&b.obs[0].2[0]))
            .then_with(|| a.obs[0].2[1].total_cmp(&b.obs[0].2[1]))
            .then_with(|| a.src.cmp(&b.src))
            .then_with(|| a.obs[0].1.cmp(&b.obs[0].1))
    });

    if tracks.len() > max_tracks {
        let mut selected = vec![false; tracks.len()];
        let mut per_v = vec![0usize; n];
        let mut count = 0usize;
        for (idx, tr) in tracks.iter().enumerate() {
            if tr.obs.iter().any(|&(v, _, _)| per_v[v] < 80) {
                selected[idx] = true;
                count += 1;
                for &(v, _, _) in &tr.obs {
                    per_v[v] += 1;
                }
                if count >= max_tracks {
                    break;
                }
            }
        }
        if count < max_tracks {
            for chosen in &mut selected[..tracks.len()] {
                if !*chosen {
                    *chosen = true;
                    count += 1;
                    if count >= max_tracks {
                        break;
                    }
                }
            }
        }
        tracks = tracks.into_iter().enumerate().filter_map(|(i, t)| selected[i].then_some(t)).collect();
    }
    tracks
}

pub(super) fn guided_complete_tracks(
    poses: &[CameraPose],
    tracks: &mut [BaTrack],
    TrackDescriptors { hp_pts, hp_desc, cl_pts, cl_desc }: TrackDescriptors<'_>,
    ObjectBounds { obj_center, hull_radius, min_depth }: ObjectBounds<'_>,
    rad_px: f64,
    min_cos: f32,
) -> usize {
    let n = poses.len();
    let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let r_c2ws: Vec<M3> = poses.iter().map(|p| tr3(&p.r_w2c)).collect();
    let dirs: Vec<V3> = centers.iter().map(|c| unit(&sub(c, obj_center))).collect();
    let cos52 = 52.0_f64.to_radians().cos();
    let cell = 8.0_f64;

    let mut used_hp: Vec<Vec<bool>> = hp_pts.iter().map(|p| vec![false; p.len()]).collect();
    let mut used_cl: Vec<Vec<bool>> = cl_pts.iter().map(|p| vec![false; p.len()]).collect();
    for tr in tracks.iter() {
        for &(v, idx, _) in &tr.obs {
            if tr.src == 0 {
                if let Some(u) = used_hp[v].get_mut(idx as usize) {
                    *u = true;
                }
            } else if let Some(u) = used_cl[v].get_mut(idx as usize) {
                *u = true;
            }
        }
    }

    let build_grids = |pts: &[Vec<V2>]| -> Vec<HashMap<(i32, i32), Vec<u32>>> {
        pts.iter()
            .map(|vp| {
                let mut g: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
                for (i, uv) in vp.iter().enumerate() {
                    let key = ((uv[0] / cell).floor() as i32, (uv[1] / cell).floor() as i32);
                    g.entry(key).or_default().push(i as u32);
                }
                g
            })
            .collect()
    };
    let grids_hp = build_grids(hp_pts);
    let grids_cl = build_grids(cl_pts);

    let mut added_total = 0usize;
    let cos_min = 3.0_f64.to_radians().cos();
    for tr in tracks.iter_mut() {
        let mut seen_v = vec![false; n];
        for &(v, _, _) in &tr.obs {
            seen_v[v] = true;
        }
        let (pts_all, desc_all, grids, used) = if tr.src == 0 {
            (hp_pts, hp_desc, &grids_hp, &mut used_hp)
        } else {
            (cl_pts, cl_desc, &grids_cl, &mut used_cl)
        };
        let mut mean_desc = [0.0_f32; 128];
        let mut valid_d = 0usize;
        for &(v, idx, _) in &tr.obs {
            let off = idx as usize * 128;
            if off + 128 <= desc_all[v].len() {
                for k in 0..128 {
                    mean_desc[k] += desc_all[v][off + k];
                }
                valid_d += 1;
            }
        }
        if valid_d == 0 {
            continue;
        }
        let dn = mean_desc.iter().map(|v| v * v).sum::<f32>().sqrt();
        if dn.is_nan() || dn <= 1e-9 {
            continue;
        }
        for v in &mut mean_desc {
            *v /= dn;
        }
        let mut attached = false;
        for v in 0..n {
            if seen_v[v] {
                continue;
            }
            if !tr.obs.iter().any(|&(ov, _, _)| dot(&dirs[v], &dirs[ov]) >= cos52) {
                continue;
            }
            if poses[v].to_camera(&tr.xyz)[2] < min_depth {
                continue;
            }
            let Some(proj) = poses[v].project(&tr.xyz) else { continue };
            let gx = (proj[0] / cell).floor() as i32;
            let gy = (proj[1] / cell).floor() as i32;
            let mut best: Option<(u32, f32, V2)> = None;
            let mut second_s = -1.0_f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grids[v].get(&(gx + dx, gy + dy)) {
                        for &cand in bucket {
                            if used[v][cand as usize] {
                                continue;
                            }
                            let uv = pts_all[v][cand as usize];
                            if (uv[0] - proj[0]).hypot(uv[1] - proj[1]) > rad_px {
                                continue;
                            }
                            let off = cand as usize * 128;
                            if off + 128 > desc_all[v].len() {
                                continue;
                            }
                            let s = dot128(&mean_desc, &desc_all[v][off..off + 128]);
                            if best.is_none_or(|b| s > b.1) {
                                if let Some(prev) = best {
                                    second_s = second_s.max(prev.1);
                                }
                                best = Some((cand, s, uv));
                            } else if s > second_s {
                                second_s = s;
                            }
                        }
                    }
                }
            }
            if let Some((cand, s1, uv)) = best {
                if s1 >= min_cos && (second_s < 0.0 || s1 - second_s >= 0.06) {
                    used[v][cand as usize] = true;
                    seen_v[v] = true;
                    tr.obs.push((v, cand, uv));
                    added_total += 1;
                    attached = true;
                }
            }
        }
        if attached {
            tr.obs.sort_unstable_by_key(|&(v, _, _)| v);
            tr.weights = vec![1.0_f64; tr.obs.len()];
            if let Some(nx) = triangulate_track_obs(
                poses,
                &centers,
                &r_c2ws,
                &tr.obs,
                cos_min,
                super::geometry::ObjectBounds { obj_center, hull_radius, min_depth },
            ) {
                tr.xyz = nx;
            }
        }
    }
    added_total
}

pub(super) fn polish_tracks_photometric(
    poses: &[CameraPose],
    tracks: &mut [BaTrack],
    grays: &[Arc<Gray>],
    obj_center: &V3,
    hull_radius: f64,
    min_depth: f64,
) -> (usize, f64) {
    if tracks.is_empty() {
        return (0, 0.0);
    }
    let mut prob = BaProblem::default();
    for p in poses {
        let li = prob.lenses.len();
        prob.lenses.push(BaLens::fixed_with_aspect(ba::lens_params(p), ba::lens_aspect(p)));
        prob.cameras.push(BaCamera { r: p.r_w2c, t: p.t_w2c, lens: li, fixed: true, fixed_t: [true; 3] });
    }
    let mut map: Vec<(usize, usize)> = Vec::new();
    for (ti, tr) in tracks.iter().enumerate() {
        let pi = prob.points.len();
        prob.points.push(tr.xyz);
        for (oi, &(v, _, uv)) in tr.obs.iter().enumerate() {
            prob.obs.push(BaObs { cam: v, point: pi, px: uv });
            map.push((ti, oi));
        }
    }
    let gray_opts: Vec<Option<Arc<Gray>>> = grays.iter().map(|g| Some(g.clone())).collect();
    let (n_pol, med_shift, pol_mask) = ba::polish_problem_photometric_detailed(&mut prob, &gray_opts);
    if n_pol > 0 {
        for tr in tracks.iter_mut() {
            tr.weights = vec![0.60_f64; tr.obs.len()];
        }
        for (k, &(ti, oi)) in map.iter().enumerate() {
            tracks[ti].obs[oi].2 = prob.obs[k].px;
            if pol_mask[k] {
                tracks[ti].weights[oi] = 1.0;
            }
        }
        let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
        let r_c2ws: Vec<M3> = poses.iter().map(|p| tr3(&p.r_w2c)).collect();
        let cos_min = 3.0_f64.to_radians().cos();
        tracks.par_iter_mut().for_each(|tr| {
            if let Some(nx) = triangulate_track_obs(
                poses,
                &centers,
                &r_c2ws,
                &tr.obs,
                cos_min,
                super::geometry::ObjectBounds { obj_center, hull_radius, min_depth },
            ) {
                tr.xyz = nx;
            }
        });
    }
    (n_pol, med_shift)
}

pub(super) fn prune_tracks(poses: &[CameraPose], tracks: Vec<BaTrack>, thr_px: f64) -> Vec<BaTrack> {
    tracks
        .into_iter()
        .filter_map(|mut tr| {
            let mut new_obs = Vec::with_capacity(tr.obs.len());
            let mut new_w = Vec::with_capacity(tr.obs.len());
            for (oi, &(v, idx, uv)) in tr.obs.iter().enumerate() {
                if poses[v].project(&tr.xyz).is_some_and(|q| (q[0] - uv[0]).hypot(q[1] - uv[1]) <= thr_px) {
                    new_obs.push((v, idx, uv));
                    new_w.push(tr.weights.get(oi).copied().unwrap_or(1.0));
                }
            }
            tr.obs = new_obs;
            tr.weights = new_w;
            (tr.obs.len() >= 2).then_some(tr)
        })
        .collect()
}
