//! Audit mask overlap, sample visible colors and fuse dense observations.

use super::outline::turn;
use super::{CarveView, Carver, SurfaceCell};
use crate::auto_types::{DenseCloud, DensePoint, IngestedPacket};
use crate::geom::{dot, sub, unit, V2, V3};
use crate::image::Img;
use crate::scheduler::prelude::*;

fn raster_triangle(raster: &mut [bool], w: usize, h: usize, p: [V2; 3]) {
    let min_x = p.iter().map(|point| point[0]).fold(f64::INFINITY, f64::min).ceil().max(0.0) as usize;
    let min_y = p.iter().map(|point| point[1]).fold(f64::INFINITY, f64::min).ceil().max(0.0) as usize;
    let max_x = p.iter().map(|point| point[0]).fold(f64::NEG_INFINITY, f64::max).floor().min((w - 1) as f64);
    let max_y = p.iter().map(|point| point[1]).fold(f64::NEG_INFINITY, f64::max).floor().min((h - 1) as f64);
    if (min_x as f64) > max_x || (min_y as f64) > max_y {
        return;
    }
    let sign = turn(p[0], p[1], p[2]).signum();
    for y in min_y..=max_y as usize {
        for x in min_x..=max_x as usize {
            let index = y * w + x;
            if raster[index] {
                continue;
            }
            let q = [x as f64, y as f64];
            if sign * turn(p[0], p[1], q) >= -1e-10
                && sign * turn(p[1], p[2], q) >= -1e-10
                && sign * turn(p[2], p[0], q) >= -1e-10
            {
                raster[index] = true;
            }
        }
    }
}

pub(super) fn audit(views: &[CarveView<'_>], surface: &[SurfaceCell], center: V3) -> (f64, usize) {
    let stride = (surface.len() / 4000).max(1);
    let samples: Vec<_> = surface.iter().step_by(stride).collect();
    let needed = (views.len() * 4).div_ceil(5);
    let supported = samples
        .par_iter()
        .filter(|cell| {
            views
                .iter()
                .filter(|view| {
                    view.pose
                        .project(&cell.xyz)
                        .is_some_and(|[u, v]| view.field.at(u, v) + view.tolerance >= -1.0)
                })
                .count()
                >= needed
        })
        .count();
    let framed = views
        .iter()
        .filter(|view| {
            view.pose.project(&center).is_some_and(|[u, v]| {
                u >= 0.0 && v >= 0.0 && u < f64::from(view.mask.width) && v < f64::from(view.mask.height)
            })
        })
        .count();
    (supported as f64 / samples.len().max(1) as f64, framed)
}

pub(super) fn measured_iou(view: &CarveView<'_>, surface: &[SurfaceCell], faces: &[[u32; 3]]) -> (f64, f64) {
    let skip = if view.mask.width.max(view.mask.height) > 700 { 2 } else { 1 };
    let w = (view.mask.width as usize).div_ceil(skip);
    let h = (view.mask.height as usize).div_ceil(skip);
    let pixels: Vec<_> =
        surface.iter().map(|c| view.pose.project(&c.xyz).map(|p| p.map(|v| v / skip as f64))).collect();
    let mut raster = vec![false; w * h];
    for &[a, b, c] in faces {
        if let (Some(a), Some(b), Some(c)) = (pixels[a as usize], pixels[b as usize], pixels[c as usize]) {
            raster_triangle(&mut raster, w, h, [a, b, c]);
        }
    }
    let mut raw = [0_usize; 2];
    let mut repaired = [0_usize; 2];
    for (i, predicted) in raster.into_iter().enumerate() {
        let x = (i % w) * skip;
        let y = (i / w) * skip;
        let observed = view.mask.is_foreground(x as i64, y as i64);
        raw[0] += usize::from(predicted && observed);
        raw[1] += usize::from(predicted || observed);
        let filled = view.field.at(x as f64, y as f64) >= 0.0;
        repaired[0] += usize::from(predicted && filled);
        repaired[1] += usize::from(predicted || filled);
    }
    (raw[0] as f64 / raw[1].max(1) as f64, repaired[0] as f64 / repaired[1].max(1) as f64)
}

pub(super) fn surface_cloud(
    packet: &IngestedPacket,
    views: &[CarveView<'_>],
    surface: &[SurfaceCell],
    faces: Vec<[u32; 3]>,
    size: f64,
) -> DenseCloud {
    let count = views.len().min(12);
    let images: Vec<(&CarveView<'_>, V3, std::sync::Arc<Img>)> = (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let view = &views[i * (views.len() - 1) / (count - 1)];
            let img = packet.frame_rgb(view.pose.frame_idx)?;
            Some((view, view.pose.center(), img))
        })
        .collect();
    let points = surface
        .par_iter()
        .map(|c| {
            let mut color = [160; 3];
            let mut best = -1.0;
            for (view, center, image) in &images {
                let look = sub(center, &c.xyz);
                let front = dot(&c.normal, &unit(&look));
                if front > best {
                    if let Some([u, v]) = view.pose.project(&c.xyz) {
                        if view.mask.is_foreground(u.round() as i64, v.round() as i64) {
                            color = image.sample(u, v);
                            best = front;
                        }
                    }
                }
            }
            DensePoint {
                xyz: c.xyz.map(|v| v as f32),
                normal: c.normal.map(|v| v as f32),
                rgb: color,
                sigma_m: size as f32,
            }
        })
        .collect();
    DenseCloud { points, faces, kind: "visual hull".into() }
}

pub(super) fn fuse(dense: &DenseCloud, hull: &mut DenseCloud, carver: &Carver<'_>) {
    let mut occupied = std::collections::HashSet::new();
    for point in &dense.points {
        let xyz = point.xyz.map(f64::from);
        if !xyz.iter().all(|v| v.is_finite()) || !point.sigma_m.is_finite() || point.sigma_m < 0.0 {
            continue;
        }
        let clearance = carver.field(&xyz);
        if clearance < (2.0 * carver.step).max(f64::from(point.sigma_m) * 1.25)
            || !carver.views.iter().all(|v| {
                v.pose
                    .project(&xyz)
                    .is_some_and(|[u, p]| v.mask.is_foreground(u.round() as i64, p.round() as i64))
            })
        {
            continue;
        }
        let key = xyz.map(|x| (x / carver.step).floor() as i64);
        if occupied.insert(key) {
            hull.points.push(*point);
        }
    }
    if !occupied.is_empty() {
        hull.kind = "dense MVS".into();
    }
}
