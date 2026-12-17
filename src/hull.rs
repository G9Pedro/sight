//! Visual hull reconstruction and shared silhouette geometry.

mod carving;
mod outline;
mod overlap;
mod poses;
mod prism;
mod surface;
mod tangency;

use crate::auto_types::{
    CameraPose, DenseCloud, FeatureSet, IngestedPacket, MaskImage, SparseModel, VisualHull,
};
use crate::geom::{cross, dot, mul3, mv3, norm, rodrigues, row, sub, unit, V2, V3};
use crate::scheduler::prelude::*;
use carving::{carve, reconstruction_bounds, surface_faces};
pub(crate) use outline::MaskField;
use overlap::{foreground_tracks, refine_overlap, refine_rims};
use poses::initial_poses;
use surface::{audit, fuse, measured_iou, surface_cloud};
use tangency::refine_tangencies;

const SUPPORT_DIRECTIONS: usize = 32;

const CORNERS: [[usize; 3]; 8] =
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];

fn percentile(values: &mut [f64], fraction: f64) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * fraction).round() as usize]
}

fn adjust_pose(base: &CameraPose, x: &[f64]) -> CameraPose {
    let mut pose = base.clone();
    pose.r_w2c = mul3(&rodrigues(&[x[0], x[1], x[2]]), &base.r_w2c);
    pose.t_w2c = std::array::from_fn(|k| base.t_w2c[k] + x[k + 3]);
    pose
}

fn camera_ray(pose: &CameraPose, p: V2) -> V3 {
    let target = [(p[0] - pose.cx) / pose.focal, (p[1] - pose.cy) / pose.focal];
    let mut u = target;
    for _ in 0..6 {
        let d = pose.distort_normalized(u[0], u[1]);
        u = std::array::from_fn(|k| u[k] + target[k] - d[k]);
    }
    [u[0], u[1], 1.0]
}

fn camera_from_center(base: &CameraPose, center: V3, target: V3, roll: f64) -> CameraPose {
    let fwd = unit(&sub(&target, &center));
    let right = unit(&cross(&fwd, &[0.0, 1.0, 0.0]));
    let down = cross(&fwd, &right);
    let r = std::array::from_fn(|k| [right, down, fwd][k / 3][k % 3]);
    let mut pose = base.clone();
    pose.r_w2c = mul3(&rodrigues(&[0.0, 0.0, roll]), &r);
    pose.t_w2c = mv3(&pose.r_w2c, &center).map(|v| -v);
    pose.registered = true;
    pose
}

struct Outline {
    frame: usize,
    polygon: Vec<V2>,
    upper: Vec<V2>,
    centroid: V2,
    min: [usize; 2],
    max: [usize; 2],
    area: usize,
}

fn template(packet: &IngestedPacket, model: &SparseModel, frame: usize) -> Option<CameraPose> {
    let existing = model.poses.iter().find(|p| p.frame_idx == frame);
    if existing.is_some_and(|p| p.registered && p.focal > 0.0) {
        return existing.cloned();
    }
    let mut pose = existing.cloned().unwrap_or_else(|| CameraPose {
        frame_idx: frame,
        id: packet.frames[frame].id.clone(),
        ..CameraPose::default()
    });
    if let Some(i) = &packet.intrinsics {
        pose.focal = i.focal;
        pose.cx = i.cx;
        pose.cy = i.cy;
        pose.k1 = i.k1;
        pose.k2 = i.k2;
        pose.p1 = i.p1;
        pose.p2 = i.p2;
    }
    (pose.focal.is_finite() && pose.focal > 0.0).then_some(pose)
}

struct CarveView<'a> {
    pose: CameraPose,
    outline: &'a Outline,
    mask: &'a MaskImage,
    field: MaskField,
    tolerance: f64,
}

impl CarveView<'_> {
    fn distance(&self, point: &V3) -> f64 {
        let p = self.pose.to_camera(point);
        if p[2] <= 1e-6 {
            return -1e6;
        }
        let [x, y] = self.pose.distort_normalized(p[0] / p[2], p[1] / p[2]);
        let signed = self.field.at(self.pose.cx + self.pose.focal * x, self.pose.cy + self.pose.focal * y);
        (signed + self.tolerance) * p[2] / self.pose.focal
    }
}

struct Carver<'a> {
    views: &'a [CarveView<'a>],
    origin: V3,
    step: f64,
    votes: usize,
}

#[derive(Clone, Copy)]
struct SurfaceCell {
    grid: [usize; 3],
    xyz: V3,
    normal: V3,
    inside: u8,
}

pub fn solve_silhouette_poses_and_hull(
    packet: &IngestedPacket,
    model: &mut SparseModel,
    dense: Option<&DenseCloud>,
) -> crate::error::Result<Option<VisualHull>> {
    solve_silhouette_poses_and_hull_with_features(packet, model, dense, None)
}

pub fn solve_silhouette_poses_and_hull_with_features(
    packet: &IngestedPacket,
    model: &mut SparseModel,
    dense: Option<&DenseCloud>,
    pre_features: Option<&[FeatureSet]>,
) -> crate::error::Result<Option<VisualHull>> {
    let (outlines, bases): (Vec<_>, Vec<_>) = (0..packet.frames.len())
        .into_par_iter()
        .filter_map(|frame| {
            let mask = packet.masks.get(frame)?.as_ref()?;
            Some((Outline::new(frame, mask)?, template(packet, model, frame)?))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .unzip();
    if outlines.len() < 2 {
        return Ok(None);
    }
    let registered = bases.iter().filter(|p| p.registered).count();
    let recover = registered < outlines.len();
    let (mut poses, cautious) =
        if recover { initial_poses(&outlines, &bases) } else { (bases.clone(), false) };
    if recover {
        refine_tangencies(&mut poses, &bases, &outlines, cautious);
    }
    let mut views: Vec<_> = poses
        .into_par_iter()
        .zip(outlines.par_iter())
        .filter_map(|(pose, outline)| {
            if !pose.registered {
                return None;
            }
            let mask = packet.masks[outline.frame].as_ref()?;
            let field = MaskField::new(mask, outline, cautious, 0.8);
            let tolerance = if cautious { 1.0 } else { 0.25 };
            Some(CarveView { pose, outline, mask, field, tolerance })
        })
        .collect();
    if views.len() < 2 {
        return Ok(None);
    }
    let Some((center, radius)) = reconstruction_bounds(&views) else {
        return Ok(None);
    };
    if recover {
        let fixed: Vec<_> = bases.iter().map(|p| p.registered).collect();
        let tracks = foreground_tracks(model, packet, &bases);
        refine_overlap(&mut views, &fixed, &tracks, center, radius, cautious);
    }
    let mut order: Vec<CarveView<'_>> = Vec::with_capacity(views.len());
    while !views.is_empty() {
        let index = if let Some(previous) = order.last() {
            let axis = row(&previous.pose.r_w2c, 2);
            views
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    dot(&axis, &row(&a.pose.r_w2c, 2))
                        .abs()
                        .total_cmp(&dot(&axis, &row(&b.pose.r_w2c, 2)).abs())
                })
                .ok_or("hull: no remaining camera for view ordering")?
                .0
        } else {
            0
        };
        order.push(views.swap_remove(index));
    }
    let mut views = order;
    let votes = if views.len() >= 9 { (views.len() / if cautious { 27 } else { 35 }).clamp(1, 5) } else { 0 };
    let mut carved = carve(&views, center, radius, votes);
    if recover {
        let locked: Vec<_> = views
            .iter()
            .map(|v| bases.iter().any(|b| b.registered && b.frame_idx == v.pose.frame_idx))
            .collect();
        if refine_rims(&mut views, &locked, &carved.2) {
            carved = carve(&views, center, radius, votes);
        }
        let surface_pts: Vec<(V3, V3)> = carved.2.iter().map(|c| (c.xyz, c.normal)).collect();
        let mut pose_vec: Vec<CameraPose> = views.iter().map(|v| v.pose.clone()).collect();
        let mut recarve_fn = |updated: &[CameraPose]| -> Vec<(V3, V3)> {
            for (v, p) in views.iter_mut().zip(updated) {
                v.pose = p.clone();
            }
            carve(&views, center, radius, votes).2.iter().map(|c| (c.xyz, c.normal)).collect()
        };
        if crate::photo::refine_silhouette_poses_with_recarve(
            packet,
            &mut pose_vec,
            &locked,
            &surface_pts,
            pre_features,
            Some(&mut recarve_fn),
            &mut model.notes,
        ) {
            for (v, p) in views.iter_mut().zip(pose_vec) {
                v.pose = p;
            }
            carved = carve(&views, center, radius, votes);
        }
    }
    let (origin_grid, size, surface) = carved;
    let carver = Carver { views: &views, origin: origin_grid, step: size, votes };
    if surface.is_empty() {
        return Ok(None);
    }
    let faces = surface_faces(&surface);
    let per_view: Vec<_> = views.par_iter().map(|v| measured_iou(v, &surface, &faces)).collect();
    let (supported, framed) = audit(&views, &surface, center);
    if framed * 2 < views.len() {
        return Ok(None);
    }
    model.notes.push(format!(
        "hull audit: {:.1}% of sampled vertices project into the foreground of at least 80% of {} views; hull center inside {}/{} view frustums; silhouette IoU {:.4} raw, {:.4} against hole-repaired masks",
        100.0 * supported,
        views.len(),
        framed,
        views.len(),
        per_view.iter().map(|v| v.0).sum::<f64>() / views.len() as f64,
        per_view.iter().map(|v| v.1).sum::<f64>() / views.len() as f64,
    ));
    let per_view: Vec<_> = per_view.into_iter().map(|v| v.0).collect();
    let silhouette_iou = per_view.iter().sum::<f64>() / views.len() as f64;
    let mut cloud = surface_cloud(packet, &views, &surface, faces, size);
    if let Some(dense) = dense {
        if registered > 0 {
            fuse(dense, &mut cloud, &carver);
        }
    }
    let (origin, scale) = if model.registered_count() == 0 {
        let origin = views
            .iter()
            .min_by_key(|v| v.pose.frame_idx)
            .ok_or("hull: no camera available to anchor the recovered coordinates")?
            .pose
            .center();
        let mut distances: Vec<_> = views.iter().map(|v| norm(&sub(&v.pose.center(), &center))).collect();
        (origin, 1.0 / percentile(&mut distances, 0.5).max(1e-9))
    } else {
        ([0.0; 3], 1.0)
    };
    for view in views {
        let mut pose = view.pose;
        if !pose.cov_center.iter().any(|&v| v != 0.0) {
            let u = size * 2.0;
            pose.cov_center = [u * u, 0.0, 0.0, 0.0, u * u, 0.0, 0.0, 0.0, u * u];
        }
        let c = sub(&pose.center(), &origin).map(|v| v * scale);
        pose.t_w2c = mv3(&pose.r_w2c, &c).map(|v| -v);
        pose.cov_center = pose.cov_center.map(|v| v * scale * scale);
        if let Some(old) = model.poses.iter_mut().find(|p| p.frame_idx == pose.frame_idx) {
            if !old.registered {
                *old = pose;
            }
        } else {
            model.poses.push(pose);
        }
    }
    model.poses.sort_unstable_by_key(|v| v.frame_idx);
    if scale != 1.0 || origin != [0.0; 3] {
        for point in &mut cloud.points {
            point.xyz = std::array::from_fn(|k| ((f64::from(point.xyz[k]) - origin[k]) * scale) as f32);
            point.sigma_m *= scale as f32;
        }
    }
    Ok(Some(VisualHull { cloud, silhouette_iou, voxel_size_m: size * scale }))
}
