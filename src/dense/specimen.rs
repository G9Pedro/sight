//! Specimen camera selection and hull-guided cloud fusion.

use super::fusion::DepthVote;
use super::{dot32, FastMap, View};
use crate::auto_types::{CameraPose, DenseCloud, DensePoint, VisualHull};
use crate::geom::{dot, sub, unit, V3};
use crate::scheduler::prelude::*;

pub(super) const MAX_SPECIMEN_VIEWS: usize = 84;

pub(super) fn select_specimen_views<'a>(
    registered: &[&'a CameraPose],
    hull_center: V3,
    limit: usize,
) -> Vec<&'a CameraPose> {
    if limit == 0 {
        return Vec::new();
    }
    if registered.len() <= limit {
        return registered.to_vec();
    }
    let dirs: Vec<V3> = registered.iter().map(|p| unit(&sub(&p.center(), &hull_center))).collect();
    let mut chosen = Vec::with_capacity(limit);
    let mut min_dist = vec![f64::INFINITY; registered.len()];
    let mut last = 0;
    chosen.push(last);
    for _ in 1..limit {
        let mut best_i = 0;
        let mut best_d = -1.0;
        for (i, d) in min_dist.iter_mut().enumerate() {
            let sep = 1.0 - dot(&dirs[i], &dirs[last]);
            if sep < *d {
                *d = sep;
            }
            if *d > best_d {
                best_d = *d;
                best_i = i;
            }
        }
        last = best_i;
        chosen.push(last);
    }
    chosen.sort_unstable();
    chosen.into_iter().map(|i| registered[i]).collect()
}

pub(super) fn fuse_specimen_cloud(
    dense_points: Vec<DensePoint>,
    verified_depths: &[Vec<DepthVote>],
    views: &[View<'_>],
    hull: &VisualHull,
    cell: f64,
) -> (DenseCloud, String) {
    let dense_count = dense_points.len();
    if dense_count < 200 {
        return (
            DenseCloud {
                kind: "visual hull".into(),
                ..hull.cloud.clone()
            },
            format!(
                "specimen dense: 0 dense + {} hull fallback (only {dense_count} stereo points, kept visual hull)",
                hull.cloud.points.len()
            ),
        );
    }
    let cover_radius = (hull.voxel_size_m * 4.2).max(cell * 3.2);
    let cover_r2 = (cover_radius * cover_radius) as f32;
    let inv_cov = 1.0 / cover_radius;
    let mut pairs: Vec<([i64; 3], [f32; 3])> = Vec::with_capacity(dense_points.len());
    for p in &dense_points {
        let key = p.xyz.map(|v| (f64::from(v) * inv_cov).floor() as i64);
        pairs.push((key, p.xyz));
    }
    pairs.sort_unstable_by_key(|&(k, _)| k);
    let mut grid_map: FastMap<[i64; 3], (u32, u32)> = FastMap::default();
    let mut grid_pts: Vec<[f32; 3]> = Vec::with_capacity(pairs.len());
    let mut s = 0usize;
    while s < pairs.len() {
        let k = pairs[s].0;
        let mut e = s + 1;
        while e < pairs.len() && pairs[e].0 == k {
            e += 1;
        }
        let start = grid_pts.len() as u32;
        for item in &pairs[s..e] {
            grid_pts.push(item.1);
        }
        grid_map.insert(k, (start, grid_pts.len() as u32));
        s = e;
    }
    let carve_margin = ((hull.voxel_size_m * 2.6).max(cell * 2.2)) as f32;
    let status: Vec<u8> = hull
        .cloud
        .points
        .par_iter()
        .map(|h| {
            let h_xyz = h.xyz;
            let h_nrm = h.normal;
            let mut carve_votes = 0usize;
            for (vi, view) in views.iter().enumerate() {
                let fc = &view.fine_cam;
                let to_cam = [fc.center[0] - h_xyz[0], fc.center[1] - h_xyz[1], fc.center[2] - h_xyz[2]];
                let d_tc = dot32(to_cam, to_cam).sqrt().max(1e-12);
                if dot32(h_nrm, to_cam) < 0.25 * d_tc {
                    continue;
                }
                let Some((ux, vy, cz)) = fc.project_fine(h_xyz) else {
                    continue;
                };
                let w = fc.w as usize;
                let depth_map = &verified_depths[vi];
                let mut valid_n = 0usize;
                let mut min_zd = f32::INFINITY;
                for dy in -1..=1 {
                    let row_off = (vy + dy) as usize * w;
                    for dx in -1..=1 {
                        let zd = depth_map[row_off + (ux + dx) as usize].z;
                        if zd > 0.0 {
                            valid_n += 1;
                            if zd < min_zd {
                                min_zd = zd;
                            }
                        }
                    }
                }
                if valid_n >= 4 && cz < min_zd - carve_margin {
                    carve_votes += 1;
                    if carve_votes >= 2 {
                        return 2;
                    }
                }
            }
            let key = h_xyz.map(|v| (f64::from(v) * inv_cov).floor() as i64);
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(&(st, en)) = grid_map.get(&[key[0] + dx, key[1] + dy, key[2] + dz]) {
                            for q in &grid_pts[st as usize..en as usize] {
                                let d0 = h_xyz[0] - q[0];
                                let d1 = h_xyz[1] - q[1];
                                let d2 = h_xyz[2] - q[2];
                                if d0 * d0 + d1 * d1 + d2 * d2 <= cover_r2 {
                                    return 1;
                                }
                            }
                        }
                    }
                }
            }
            0
        })
        .collect();
    let mut carved = 0usize;
    let mut replaced = 0usize;
    let mut fallback = 0usize;
    let mut final_points = dense_points;
    for (h, &s) in hull.cloud.points.iter().zip(&status) {
        match s {
            2 => carved += 1,
            1 => replaced += 1,
            _ => {
                fallback += 1;
                final_points.push(*h);
            }
        }
    }
    let note = format!(
        "specimen dense: {dense_count} dense + {fallback} hull fallback = {} points (carved {carved}, replaced {replaced} hull vertices)",
        final_points.len()
    );
    (DenseCloud { points: final_points, faces: Vec::new(), kind: "dense MVS".into() }, note)
}
