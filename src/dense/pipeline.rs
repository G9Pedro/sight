//! Coordinate standard and visual-hull reconstruction passes.

use super::evidence::filter_depth_map;
use super::fusion::{
    dilated_silhouette_ok, hull_enclosure_ok, retain_depth_votes, stereo_fuse, DilatedMask, FusedTrack,
};
use super::gpu::solve_levels_gpu;
use super::hull::rasterize_hull_bounds;
use super::matching::{refine_gc_level, solve_level};
use super::neighbours::{depth_range, fusion_peers, neighbours, shared_tracks, specimen_neighbours};
use super::pyramid::image_bounds;
use super::sidecar::EvidenceCloud;
use super::sigma::{finish_evidence, TrackEvidence};
use super::specimen::{fuse_specimen_cloud, select_specimen_views, MAX_SPECIMEN_VIEWS};
use super::surfels::consolidate_surfels_adaptive;
use super::{DenseQuality, HullBounds, Level, MvsConfig, Plane, Source, View, LEVELS};
use crate::auto_types::{
    CameraPose, DenseCloud, DensePoint, IngestedPacket, MaskImage, SparseModel, VisualHull,
};
use crate::scheduler::prelude::*;

/// Level zero has no predecessor. Every later level consumes exactly the
/// preceding depth maps, which are dropped before the next iteration.
fn coarse_to_fine(
    last: usize,
    solve: impl Fn(usize, Option<&[Vec<Plane>]>) -> Vec<Vec<Plane>>,
) -> Vec<Vec<Plane>> {
    (1..=last).fold(solve(0, None), |previous, level| solve(level, Some(&previous)))
}

pub fn reconstruct_dense_with_hull(
    packet: &IngestedPacket,
    model: &SparseModel,
    hull: &VisualHull,
    quality: DenseQuality,
) -> crate::error::Result<(DenseCloud, String)> {
    reconstruct_dense_with_hull_evidence(packet, model, hull, quality).map(|(c, note)| (c.cloud, note))
}

/// [`reconstruct_dense_with_hull`] with per-point sigma and support.
pub fn reconstruct_dense_with_hull_evidence(
    packet: &IngestedPacket,
    model: &SparseModel,
    hull: &VisualHull,
    quality: DenseQuality,
) -> crate::error::Result<(EvidenceCloud, String)> {
    let widths = quality.specimen_widths();
    let last_level = LEVELS - 1;
    let config = MvsConfig::SPECIMEN;
    let registered: Vec<_> = model
        .poses
        .iter()
        .filter(|p| {
            p.registered
                && p.focal.is_finite()
                && p.focal > 0.0
                && p.frame_idx < packet.frames.len()
                && (!packet.has_masks || packet.masks.get(p.frame_idx).is_some_and(Option::is_some))
        })
        .collect();
    if registered.len() < 2 {
        return Err("dense: need at least two usable registered views".into());
    }
    if hull.cloud.points.is_empty() {
        return Err("dense: hull has no vertices".into());
    }
    let hull_center = {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &hull.cloud.points {
            for k in 0..3 {
                lo[k] = lo[k].min(f64::from(p.xyz[k]));
                hi[k] = hi[k].max(f64::from(p.xyz[k]));
            }
        }
        std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]))
    };
    let mask_for = |pose: &CameraPose| packet.masks.get(pose.frame_idx).and_then(Option::as_ref);
    let dilated_masks: Vec<_> = registered
        .par_iter()
        .filter_map(|&pose| mask_for(pose).map(|mask| DilatedMask::new(pose, mask, 2)))
        .collect();
    let selected = select_specimen_views(&registered, hull_center, MAX_SPECIMEN_VIEWS);
    let views: Vec<_> = selected
        .into_par_iter()
        .filter_map(|pose| {
            let img = packet.frame_rgb(pose.frame_idx)?;
            let mask = mask_for(pose);
            let bounds = image_bounds(&img, mask, pose)?;
            let levels =
                std::array::from_fn(|lv| Level::new(&img, mask, pose, bounds, widths[lv], lv < last_level));
            Some(View::new(pose, img, levels))
        })
        .collect();
    if views.len() < 2 {
        return Err("dense: fewer than two registered images could be decoded".into());
    }
    let hull_bounds: Vec<_> = views.par_iter().map(|v| rasterize_hull_bounds(v, hull)).collect();
    let sources: Vec<_> =
        (0..views.len()).into_par_iter().map(|i| specimen_neighbours(&views, i, hull_center)).collect();
    let pass1 = coarse_to_fine(last_level, |level, previous| {
        (0..views.len())
            .into_par_iter()
            .map(|i| {
                if !sources[i].is_empty() {
                    solve_level(
                        &views,
                        crate::dense::matching::LevelTarget { index: i, sources: &sources[i], level },
                        ([0.0, 0.0], 0.0),
                        previous,
                        Some(&hull_bounds[i][level]),
                        config,
                    )
                } else {
                    vec![Plane::INVALID; views[i].levels[level].valid.len()]
                }
            })
            .collect()
    });
    let gc_maps: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| {
            if !sources[i].is_empty() {
                refine_gc_level(
                    &views,
                    crate::dense::matching::LevelTarget { index: i, sources: &sources[i], level: last_level },
                    [0.0, 0.0],
                    &pass1,
                    Some(&hull_bounds[i][last_level]),
                    config,
                )
            } else {
                vec![Plane::INVALID; views[i].levels[last_level].valid.len()]
            }
        })
        .collect();
    drop(pass1);
    let maps: Vec<_> = gc_maps
        .into_par_iter()
        .enumerate()
        .map(|(i, map)| filter_depth_map(&views[i].levels[last_level], &map, config))
        .collect();
    let peers: Vec<_> =
        (0..views.len()).into_par_iter().map(|i| fusion_peers(&views, i, Some(hull_center))).collect();
    let empty_masks: [(&CameraPose, &MaskImage); 0] = [];
    let hull_tol = (hull.voxel_size_m * 2.6).max(1e-4) as f32;
    let (raw_tracks, mut verified_depths) =
        stereo_fuse(&views, &peers, &maps, last_level, &empty_masks, Some(&dilated_masks), config);
    drop(maps);
    let mut kept_flags: Vec<bool> = raw_tracks
        .par_iter()
        .map(|tr| {
            dilated_silhouette_ok(tr.point.xyz, &dilated_masks)
                && hull_enclosure_ok(tr.point.xyz, &views, &hull_bounds, last_level, hull_tol)
        })
        .collect();
    drop(hull_bounds);
    retain_depth_votes(&mut verified_depths, &kept_flags);
    let mut pitches: Vec<f64> =
        raw_tracks.iter().zip(&kept_flags).filter_map(|(tr, &keep)| keep.then_some(tr.pitch)).collect();
    pitches.sort_unstable_by(f64::total_cmp);
    let cell = (pitches.get(pitches.len() / 2).copied().unwrap_or(hull.voxel_size_m) * 0.72)
        .max(hull.voxel_size_m * 0.55)
        .max(1e-9);
    let ghost_margin = ((hull.voxel_size_m * 3.8).max(cell * 3.0)) as f32;
    let view_stride = if views.len() > 48 { 2 } else { 1 };
    let uncarved: Vec<FusedTrack> = raw_tracks
        .into_par_iter()
        .zip(kept_flags.par_iter_mut())
        .filter_map(|(mut tr, keep)| {
            if !*keep {
                return None;
            }
            let p_xyz = tr.point.xyz;
            let mut behind = 0usize;
            let limit = (tr.support as usize).max(2).div_ceil(view_stride);
            for vi in (0..views.len()).step_by(view_stride) {
                let fc = &views[vi].fine_cam;
                let Some((ux, vy, cz)) = fc.project_fine(p_xyz) else {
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
                if valid_n >= 5 && cz < min_zd - ghost_margin {
                    behind += 1;
                    if behind > limit {
                        *keep = false;
                        return None;
                    }
                }
            }
            tr.pitch = tr.pitch.max(hull.voxel_size_m * 0.5);
            Some(tr)
        })
        .collect();
    retain_depth_votes(&mut verified_depths, &kept_flags);
    let dense_points =
        consolidate_surfels_adaptive(uncarved, 3.6, 3.3, 0.42, 1.65, &empty_masks, Some(&dilated_masks));
    let (dense_points, evidence, shared_sigma) = finish_evidence(dense_points, model);
    let (cloud, note) = fuse_specimen_cloud(dense_points, &verified_depths, &views, hull, cell);
    Ok((EvidenceCloud::with_hull_fill(cloud, evidence, shared_sigma, hull.voxel_size_m), note))
}

pub(super) fn usable_poses<'m>(packet: &IngestedPacket, model: &'m SparseModel) -> Vec<&'m CameraPose> {
    model
        .poses
        .iter()
        .filter(|p| {
            p.registered
                && p.focal.is_finite()
                && p.focal > 0.0
                && p.frame_idx < packet.frames.len()
                && (!packet.has_masks || packet.masks.get(p.frame_idx).is_some_and(Option::is_some))
        })
        .collect()
}

/// What the standard passes need to know about each view.
pub(super) struct Plan<'a> {
    pub ranges: Vec<Option<([f32; 2], f32)>>,
    pub sources: Vec<Vec<Source>>,
    pub peers: Vec<Vec<Source>>,
    pub masks: Vec<(&'a CameraPose, &'a MaskImage)>,
    /// Per-ray search intervals. `None` searches each view's whole range.
    pub bounds: Option<&'a [[HullBounds; LEVELS]]>,
}

pub fn reconstruct_dense(
    packet: &IngestedPacket,
    model: &SparseModel,
    quality: DenseQuality,
) -> crate::error::Result<DenseCloud> {
    reconstruct_dense_with_evidence(packet, model, quality).map(|c| c.cloud)
}

/// [`reconstruct_dense`] with per-point sigma and support.
pub fn reconstruct_dense_with_evidence(
    packet: &IngestedPacket,
    model: &SparseModel,
    quality: DenseQuality,
) -> crate::error::Result<EvidenceCloud> {
    let widths = quality.widths();
    let registered = usable_poses(packet, model);
    if registered.len() < 2 {
        return Err("dense: need at least two usable registered views".into());
    }
    let count = registered.len().min(quality.max_views());
    let mask_for = |pose: &CameraPose| packet.masks.get(pose.frame_idx).and_then(Option::as_ref);
    let masks: Vec<_> =
        registered.iter().filter_map(|&pose| mask_for(pose).map(|mask| (pose, mask))).collect();
    let views: Vec<_> = (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let pose = registered[i * (registered.len() - 1) / (count - 1)];
            let img = packet.frame_rgb(pose.frame_idx)?;
            let mask = mask_for(pose);
            let bounds = image_bounds(&img, mask, pose)?;
            let levels = std::array::from_fn(|lv| Level::new(&img, mask, pose, bounds, widths[lv], false));
            Some(View::new(pose, img, levels))
        })
        .collect();
    if views.len() < 2 {
        return Err("dense: fewer than two registered images could be decoded".into());
    }
    let ranges: Vec<_> = views.iter().map(|v| depth_range(v, &views, model, packet.has_masks)).collect();
    let shared = shared_tracks(&views, model);
    let sources: Vec<_> = (0..views.len())
        .map(|i| ranges[i].map_or_else(Vec::new, |(_, seed)| neighbours(&views, i, seed, &shared)))
        .collect();
    let peers = (0..views.len()).into_par_iter().map(|i| fusion_peers(&views, i, None)).collect();
    let gpu = !packet.has_masks;
    let points = solve_and_fuse(&views, Plan { ranges, sources, peers, masks, bounds: None }, gpu);
    Ok(evidence_cloud(points, model))
}

pub(super) fn evidence_cloud(points: Vec<(DensePoint, TrackEvidence)>, model: &SparseModel) -> EvidenceCloud {
    let (points, evidence, shared_sigma) = finish_evidence(points, model);
    let cloud = DenseCloud { points, faces: Vec::new(), kind: "dense MVS".into() };
    EvidenceCloud { cloud, evidence, shared_sigma }
}

/// Solve every view's depth map and fuse them into one cloud.
pub(super) fn solve_and_fuse(
    views: &[View<'_>],
    plan: Plan<'_>,
    gpu: bool,
) -> Vec<(DensePoint, TrackEvidence)> {
    let Plan { ranges, sources, peers, masks, bounds } = plan;
    let last_level = LEVELS - 1;
    let config = MvsConfig::STANDARD;
    let bounds_of = |i: usize, level: usize| bounds.map(|b| &b[i][level]);
    let gpu_maps = if gpu {
        crate::gpu::GpuContext::global()
            .and_then(|gpu| solve_levels_gpu(gpu, views, &sources, &ranges, last_level).ok())
    } else {
        None
    };
    let gc_maps: Vec<_> = if let Some(gm) = gpu_maps {
        gm
    } else {
        let pass1 = coarse_to_fine(last_level, |level, previous| {
            (0..views.len())
                .into_par_iter()
                .map(|i| match ranges[i] {
                    Some(range) if !sources[i].is_empty() => solve_level(
                        views,
                        crate::dense::matching::LevelTarget { index: i, sources: &sources[i], level },
                        range,
                        previous,
                        bounds_of(i, level),
                        config,
                    ),
                    _ => vec![Plane::INVALID; views[i].levels[level].valid.len()],
                })
                .collect()
        });
        let out: Vec<_> = (0..views.len())
            .into_par_iter()
            .map(|i| match ranges[i] {
                Some((r, _)) if !sources[i].is_empty() => refine_gc_level(
                    views,
                    crate::dense::matching::LevelTarget { index: i, sources: &sources[i], level: last_level },
                    r,
                    &pass1,
                    bounds_of(i, last_level),
                    config,
                ),
                _ => vec![Plane::INVALID; views[i].levels[last_level].valid.len()],
            })
            .collect();
        drop(pass1);
        out
    };
    let maps: Vec<_> = gc_maps
        .into_par_iter()
        .enumerate()
        .map(|(i, map)| filter_depth_map(&views[i].levels[last_level], &map, config))
        .collect();
    let (tracks, verified_depths) = stereo_fuse(views, &peers, &maps, last_level, &masks, None, config);
    drop(maps);
    let uncarved: Vec<FusedTrack> = tracks
        .into_par_iter()
        .filter_map(|tr| {
            let p_xyz = tr.point.xyz;
            let mut behind = 0usize;
            let limit = (tr.support as usize).max(2);
            for (vi, view) in views.iter().enumerate() {
                let fc = &view.fine_cam;
                let Some((ux, vy, cz)) = fc.project_fine(p_xyz) else {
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
                let margin = (0.04 * cz).max(5.0 * tr.pitch as f32);
                if valid_n >= 6 && cz < min_zd - margin {
                    behind += 1;
                    if behind > limit {
                        return None;
                    }
                }
            }
            Some(tr)
        })
        .collect();
    drop(verified_depths);
    consolidate_surfels_adaptive(uncarved, 4.0, 3.6, 0.65, 1.05, &masks, None)
}
