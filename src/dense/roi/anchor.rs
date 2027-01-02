//! Resolve a stated region against the solved cameras and tracks.

use super::region::Region;
use super::spec::{PickFrame, RoiPick, RoiShape, RoiSpacing, RoiSpec};
use super::{percentile, Camera};
use crate::auto_types::SparseModel;
use crate::error::{Error, Result};
use crate::geom::{add, dist2, dot, mv3, row, sub, tr3, unit, V2, V3};

/// Tracks that decide the depth of a single pick.
const NEAREST: usize = 12;
const FEWEST: usize = 3;
/// Largest gap, in seconds, between a pick's time and the frame used for it.
const MAX_GAP_S: f64 = 2.0;

pub(super) struct Resolved {
    pub region: Region,
    pub spacing: Option<f64>,
    /// Frames the caller picked in. They are known to see the target.
    pub picked: Vec<usize>,
}

struct Sighting<'a> {
    camera: &'a Camera<'a>,
    px: V2,
    /// Decoded pixels per pixel of the pick.
    scale: f64,
}

fn locate<'a>(cameras: &'a [Camera<'a>], pick: &RoiPick) -> Result<Sighting<'a>> {
    let camera = match &pick.frame {
        PickFrame::Id(id) => cameras
            .iter()
            .find(|c| &c.pose.id == id)
            .ok_or_else(|| Error::InvalidInput(format!("roi: frame \"{id}\" is not a registered frame")))?,
        PickFrame::At(at) => {
            let gap = |c: &Camera| c.time.map_or(f64::INFINITY, |t| (t - at).abs());
            let nearest = cameras.iter().min_by(|a, b| gap(a).total_cmp(&gap(b)));
            match nearest {
                Some(c) if gap(c) <= MAX_GAP_S => c,
                Some(c) if gap(c).is_finite() => {
                    return Err(Error::InvalidInput(format!(
                        "roi: no registered frame within {MAX_GAP_S} s of at={at}"
                    )))
                }
                _ => {
                    return Err(Error::InvalidInput("roi: frames carry no timestamps; pick by frame".into()))
                }
            }
        }
    };
    let [w, h] = camera.size;
    let [sw, sh] = pick.size.unwrap_or(camera.size);
    let (sx, sy) = (w / sw, h / sh);
    if (sx / sy - 1.0).abs() > 0.02 {
        return Err(Error::InvalidInput(format!(
            "roi: pick size {sw}x{sh} does not match the aspect of frame \"{}\" ({w}x{h})",
            camera.pose.id
        )));
    }
    // Pixel centres sit at integers in both sizes.
    let px = [(pick.px[0] + 0.5) * sx - 0.5, (pick.px[1] + 0.5) * sy - 0.5];
    if !camera.holds(px) {
        return Err(Error::InvalidInput(format!(
            "roi: pick [{}, {}] lies outside frame \"{}\"",
            pick.px[0], pick.px[1], camera.pose.id
        )));
    }
    Ok(Sighting { camera, px, scale: sx })
}

impl Sighting<'_> {
    /// Camera-space ray with unit depth.
    fn ray(&self) -> V3 {
        let [x, y] = self.camera.normalized(self.px);
        [x, y, 1.0]
    }
    fn world_ray(&self) -> V3 {
        mv3(&tr3(&self.camera.pose.r_w2c), &self.ray())
    }
}

/// Depth of the surface under one pick, from the tracks around it.
fn depth_under(s: &Sighting, radius_px: f64, model: &SparseModel) -> Result<f64> {
    let frame = s.camera.pose.frame_idx;
    let mut seen = Vec::new();
    let mut other = Vec::new();
    for t in &model.tracks {
        let Some((px, z)) = s.camera.project(&t.xyz) else { continue };
        let d = dist2(&px, &s.px);
        if d > 2.0 * radius_px {
            continue;
        }
        if t.obs.iter().any(|&(i, _)| i == frame) {
            seen.push((d, z));
        } else {
            other.push((d, z));
        }
    }
    // Tracks this frame observed are known to be visible from it.
    let mut near = if seen.len() >= FEWEST { seen } else { [seen, other].concat() };
    if near.len() < FEWEST {
        return Err(Error::Geometry(format!(
            "roi: too few sparse points near the pick in frame \"{}\" to place it in depth; pick the same point in a second frame",
            s.camera.pose.id
        )));
    }
    near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut depths: Vec<f64> = near.iter().take(NEAREST).map(|n| n.1).collect();
    percentile(&mut depths, 0.5).ok_or_else(|| Error::Geometry("roi: no depth under the pick".into()))
}

fn triangulate(sightings: &[Sighting], radius_px: f64) -> Result<V3> {
    let obs: Vec<_> = sightings
        .iter()
        .map(|s| (s.camera.pose.r_w2c, s.camera.pose.t_w2c, s.camera.normalized(s.px)))
        .collect();
    let dirs: Vec<V3> = sightings.iter().map(|s| unit(&s.world_ray())).collect();
    let widest = dirs.iter().map(|d| dot(&dirs[0], d)).fold(1.0, f64::min);
    if widest > 1.0_f64.to_radians().cos() {
        return Err(Error::Geometry(
            "roi: the picks see the target from under 1 degree apart; pick in frames farther apart".into(),
        ));
    }
    let point = crate::sfm::triangulate(&obs)
        .ok_or_else(|| Error::Geometry("roi: the picks do not meet in one point".into()))?;
    for s in sightings {
        let miss = s.camera.project(&point).map_or(f64::INFINITY, |(px, _)| dist2(&px, &s.px));
        if miss > 0.5 * radius_px * s.scale {
            return Err(Error::Geometry(format!(
                "roi: the picks disagree; their common point misses the pick in frame \"{}\" by {miss:.0} px",
                s.camera.pose.id
            )));
        }
    }
    Ok(point)
}

pub(super) fn resolve(spec: &RoiSpec, cameras: &[Camera], model: &SparseModel) -> Result<Resolved> {
    spec.validate()?;
    match &spec.shape {
        RoiShape::Box { min, max } => Ok(Resolved {
            region: Region::from_box(*min, *max),
            spacing: match spec.spacing {
                Some(RoiSpacing::Model(g)) => Some(g),
                _ => None,
            },
            picked: Vec::new(),
        }),
        RoiShape::Picked { seen, radius_px } => {
            let sightings = seen.iter().map(|p| locate(cameras, p)).collect::<Result<Vec<_>>>()?;
            let first = sightings.first().ok_or("roi: seen needs at least one pick")?;
            let center = if sightings.len() == 1 {
                let z = depth_under(first, radius_px * first.scale, model)?;
                add(&first.camera.center, &first.world_ray(), z)
            } else {
                triangulate(&sightings, *radius_px)?
            };
            let pose = first.camera.pose;
            let pitch = pose.to_camera(&center)[2] / pose.focal * first.scale;
            let up = crate::orient::scene_frame(model)
                .map(|f| f.up)
                .filter(|u| u.iter().all(|v| v.is_finite()) && dot(u, u) > 0.5)
                .unwrap_or_else(|| sub(&[0.0; 3], &row(&pose.r_w2c, 1)));
            Ok(Resolved {
                region: Region::cylinder(center, up, radius_px * pitch),
                spacing: spec.spacing.map(|s| match s {
                    RoiSpacing::Model(g) => g,
                    RoiSpacing::Pixels(g) => g * pitch,
                }),
                picked: sightings.iter().map(|s| s.camera.pose.frame_idx).collect(),
            })
        }
    }
}
