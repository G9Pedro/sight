//! Dense reconstruction confined to a region of interest.

mod anchor;
mod region;
mod select;
mod spec;
#[cfg(test)]
mod tests;

pub use spec::{PickFrame, RoiPick, RoiShape, RoiSpacing, RoiSpec, ROI_FILE};

use super::neighbours::{count_shared, fusion_peers, region_neighbours, region_peers};
use super::pipeline::{evidence_cloud, solve_and_fuse, usable_poses, Plan};
use super::pyramid::image_bounds;
use super::{DenseQuality, EvidenceCloud, HullBounds, Level, View, LEVELS};
use crate::auto_types::{CameraPose, IngestedPacket, MaskImage, SparseModel, Track3D};
use crate::error::{Error, Result};
use crate::geom::{mv3, V2, V3};
use crate::json::{json, Value};
use crate::scheduler::prelude::*;
use region::Region;

/// Working pixels held at once: what `ultra` holds for 72 views of 16:9 video.
/// Every view stays resident, at roughly 140 bytes per pixel.
const PIXEL_BUDGET: f64 = 72.0 * 1280.0 * 720.0;
/// Search this share of the region's size beyond its faces, so that surfaces
/// on a face are neither clamped nor starved of neighbours. Output is clipped.
const PADDING: f64 = 0.05;

pub(super) fn percentile(values: &mut [f64], q: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let i = ((values.len() - 1) as f64 * q).round() as usize;
    Some(*values.select_nth_unstable_by(i, f64::total_cmp).1)
}

/// A registered camera before its pixels are loaded.
pub(super) struct Camera<'a> {
    pose: &'a CameraPose,
    mask: Option<&'a MaskImage>,
    center: V3,
    size: V2,
    time: Option<f64>,
    /// Undistorted extent of the frame.
    frame: [f64; 4],
}

impl<'a> Camera<'a> {
    fn new(packet: &'a IngestedPacket, pose: &'a CameraPose) -> Option<Self> {
        let entry = packet.frames.get(pose.frame_idx)?;
        let size = if entry.width > 0 && entry.height > 0 {
            [f64::from(entry.width), f64::from(entry.height)]
        } else {
            // Library callers may leave the size unset.
            let img = packet.frame_rgb(pose.frame_idx)?;
            [img.w as f64, img.h as f64]
        };
        if size[0] < 2.0 || size[1] < 2.0 {
            return None;
        }
        let mut camera = Self {
            pose,
            mask: packet.masks.get(pose.frame_idx).and_then(Option::as_ref),
            center: pose.center(),
            size,
            time: entry.timestamp_s,
            frame: [0.0, 0.0, size[0] - 1.0, size[1] - 1.0],
        };
        if pose.k1 != 0.0 || pose.k2 != 0.0 || pose.p1 != 0.0 || pose.p2 != 0.0 {
            let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for i in 0..=16 {
                let t = f64::from(i) / 16.0;
                let (x, y) = (t * (size[0] - 1.0), t * (size[1] - 1.0));
                for p in [[x, 0.0], [x, size[1] - 1.0], [0.0, y], [size[0] - 1.0, y]] {
                    let [u, v] = camera.normalized(p);
                    let (u, v) = (pose.cx + pose.focal * u, pose.cy + pose.focal * v);
                    if u.is_finite() && v.is_finite() {
                        b = [b[0].min(u), b[1].min(v), b[2].max(u), b[3].max(v)];
                    }
                }
            }
            if b[2] > b[0] && b[3] > b[1] {
                camera.frame = b;
            }
        }
        Some(camera)
    }

    fn normalized(&self, px: V2) -> V2 {
        let p = self.pose;
        let lens = [p.focal, p.cx, p.cy, p.k1, p.k2, p.p1, p.p2];
        crate::ba::undistort_aspect(&lens, p.fy() / p.focal, px)
    }

    fn holds(&self, [u, v]: V2) -> bool {
        u >= -0.5 && v >= -0.5 && u <= self.size[0] - 0.5 && v <= self.size[1] - 0.5
    }

    fn project(&self, p: &V3) -> Option<(V2, f64)> {
        let z = self.pose.to_camera(p)[2];
        if z > 1e-9 {
            self.pose.project(p).map(|px| (px, z))
        } else {
            None
        }
    }

    /// Depth of `p` when it lands on usable pixels.
    fn sees(&self, p: &V3) -> Option<f64> {
        let c = self.pose.to_camera(p);
        // Far outside the field of view a distortion polynomial can fold back in.
        let f = self.frame;
        let reach = 1.5 * (self.size[0].max(self.size[1]) + (f[2] - f[0]).max(f[3] - f[1])) / self.pose.focal;
        if c[2] <= 1e-9 || c[0].hypot(c[1]) > reach * c[2] {
            return None;
        }
        let (px, z) = self.project(p)?;
        let open = self.mask.is_none_or(|m| m.is_foreground(px[0].round() as i64, px[1].round() as i64));
        (self.holds(px) && open).then_some(z)
    }
}

/// Per-ray search interval through the region.
fn ray_bounds(view: &View, level: &Level, region: &Region, near: f64) -> HullBounds {
    let caster = region.caster(&view.center);
    let n = level.valid.len();
    let (mut inv_min, mut inv_max) = (vec![0.0_f32; n], vec![0.0_f32; n]);
    for i in 0..n {
        if level.valid[i] == 0 {
            continue;
        }
        let dir = mv3(&view.inverse, &level.ray_at(i).map(f64::from));
        if let Some((t0, t1)) = caster.cast(&dir, near) {
            inv_min[i] = (1.0 / t1) as f32;
            inv_max[i] = (1.0 / t0) as f32;
        }
    }
    HullBounds { inv_min, inv_max, front_normal: Vec::new(), on_surface: false }
}

/// Nearest and farthest depth searched in a view.
fn searched(bounds: &HullBounds) -> [f64; 2] {
    let (mut lo, mut hi) = (f32::INFINITY, 0.0_f32);
    for (&a, &b) in bounds.inv_min.iter().zip(&bounds.inv_max) {
        if a > 0.0 {
            lo = lo.min(a);
            hi = hi.max(b);
        }
    }
    if hi > 0.0 {
        [1.0 / f64::from(hi), 1.0 / f64::from(lo)]
    } else {
        [0.0, 0.0]
    }
}

fn load<'a>(packet: &IngestedPacket, c: &select::Candidate<'a>, spacing: f64) -> Option<View<'a>> {
    let (pose, mask) = (c.camera.pose, c.camera.mask);
    let img = packet.frame_rgb(pose.frame_idx)?;
    let limit = if mask.is_some() { Some(image_bounds(&img, mask, pose)?) } else { None };
    let (crop, widths) = c.layout(spacing, limit)?;
    let levels = widths.map(|w| Level::new(&img, mask, pose, crop, w, false));
    Some(View::new(pose, img, levels))
}

/// Reconstruct only the inside of `spec`. Views, source pairs, working
/// resolution and each ray's depth interval all follow from the region.
/// Returns the cloud and a report of what was resolved and used.
pub fn reconstruct_dense_in_roi(
    packet: &IngestedPacket,
    model: &SparseModel,
    quality: DenseQuality,
    spec: &RoiSpec,
) -> Result<(crate::auto_types::DenseCloud, Value)> {
    reconstruct_dense_in_roi_with_evidence(packet, model, quality, spec).map(|(c, r)| (c.cloud, r))
}

/// [`reconstruct_dense_in_roi`] with per-point sigma and support.
pub fn reconstruct_dense_in_roi_with_evidence(
    packet: &IngestedPacket,
    model: &SparseModel,
    quality: DenseQuality,
    spec: &RoiSpec,
) -> Result<(EvidenceCloud, Value)> {
    let cameras: Vec<Camera> =
        usable_poses(packet, model).into_iter().filter_map(|p| Camera::new(packet, p)).collect();
    if cameras.len() < 2 {
        return Err(Error::Geometry("dense: need at least two usable registered views".into()));
    }
    let resolved = anchor::resolve(spec, &cameras, model)?;
    let region = resolved.region;
    let tracks: Vec<&Track3D> = model.tracks.iter().filter(|t| region.contains(&t.xyz)).collect();
    let samples = select::samples(&region, &tracks);
    let (chosen, offered) = select::select(&cameras, &resolved, &tracks, &samples, quality.max_views())?;
    let last = LEVELS - 1;
    let spacing = select::spacing(&chosen, resolved.spacing, quality.widths()[last], PIXEL_BUDGET);

    let (views, depths): (Vec<View>, Vec<f64>) = chosen
        .par_iter()
        .filter_map(|c| load(packet, c, spacing).map(|v| (v, c.depth)))
        .collect::<Vec<_>>()
        .into_iter()
        .unzip();
    if views.len() < 2 {
        return Err(Error::Geometry("dense: fewer than two views of the region could be decoded".into()));
    }

    let search = region.padded(PADDING * region.extent());
    let bounds: Vec<[HullBounds; LEVELS]> = views
        .par_iter()
        .zip(depths.par_iter())
        .map(|(v, &d)| std::array::from_fn(|l| ray_bounds(v, &v.levels[l], &search, select::near_plane(d))))
        .collect();
    let intervals: Vec<[f64; 2]> = bounds.iter().map(|b| searched(&b[last])).collect();
    let ranges: Vec<_> = intervals
        .iter()
        .zip(&depths)
        .map(|(&[near, far], &d)| {
            (near > 0.0).then_some(([(1.0 / far) as f32, (1.0 / near) as f32], (1.0 / d) as f32))
        })
        .collect();
    let shared = count_shared(&views, tracks.iter().copied());
    let sources = (0..views.len())
        .into_par_iter()
        .map(|i| region_neighbours(&views, i, depths[i], &samples, &shared))
        .collect();
    let outside = views.iter().all(|v| select::outside(&v.center, &region));
    let peers = (0..views.len())
        .map(|i| if outside { region_peers(&views, i, region.center) } else { fusion_peers(&views, i, None) })
        .collect();
    let masks = views
        .iter()
        .filter_map(|v| packet.masks.get(v.pose.frame_idx)?.as_ref().map(|m| (v.pose, m)))
        .collect();
    let plan = Plan { ranges, sources, peers, masks, bounds: Some(&bounds) };
    let mut points = solve_and_fuse(&views, plan, false);
    points.retain(|(p, _)| region.contains(&p.xyz.map(f64::from)));
    if points.is_empty() {
        return Err(Error::Geometry(format!(
            "roi: no dense points survived inside the region from {} views",
            views.len()
        )));
    }

    let used: Vec<Value> = views
        .iter()
        .zip(&intervals)
        .zip(&depths)
        .map(|((v, interval), &d)| {
            let l = &v.levels[last];
            json!({
                "frame": v.pose.id, "depth": interval, "gsd": d / f64::from(l.focal),
                "size": [l.width, l.height],
            })
        })
        .collect();
    let mut report = region.json();
    let mut achieved: Vec<f64> =
        views.iter().zip(&depths).map(|(v, &d)| d / f64::from(v.levels[last].focal)).collect();
    report["gsd"] = json!(percentile(&mut achieved, 0.5).unwrap_or(spacing));
    if let Some(g) = resolved.spacing {
        report["gsdRequested"] = json!(g);
    }
    report["tracks"] = json!(tracks.len());
    report["viewsSeeing"] = json!(offered);
    report["views"] = Value::Array(used);
    report["points"] = json!(points.len());
    Ok((evidence_cloud(points, model), report))
}
