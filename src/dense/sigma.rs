//! Uncertainty of a fused stereo point along its mean viewing ray.
//!
//! The variance sums four terms. The first three describe matching error:
//! the triangulation geometry of the supporting views, the disagreement
//! between their depth maps, and how far neighbouring depths depart from
//! the local plane. The fourth carries the reprojection residual of the
//! camera solve through the same geometry. Weights were fitted on rendered
//! scenes with known surfaces; see `docs/dense-evidence.md`.

use super::sidecar::{median, PointEvidence};
use super::{Level, Plane, View};
use crate::auto_types::{DensePoint, SparseModel};
use crate::geom::{add, dot, mv3, norm, sub, unit, V3};
use crate::linalg::inv3_sym;

/// Matching noise floor, in working pixels.
const MATCH_PX: f64 = 0.08;
const SPREAD_WEIGHT: f64 = 1.2;
const ROUGHNESS_WEIGHT: f64 = 0.8;
/// Pose error per unit of mean reprojection residual. Bundle adjustment
/// absorbs part of the pose error, so the residual understates it.
const POSE_WEIGHT: f64 = 1.5;
/// Half width of the window used for roughness, in working pixels.
const ROUGHNESS_RADIUS: isize = 3;
/// Depth jumps beyond this many pixel footprints are edges, not roughness.
const ROUGHNESS_LIMIT_PX: f64 = 8.0;

/// One supporting observation as fusion collects it:
/// view, pixel, point, normal, pixel footprint, weight.
pub(super) type Observation = (usize, usize, V3, V3, f64, f64);

/// The pixel a fused track was seeded from.
#[derive(Clone, Copy)]
pub(super) struct Sighting {
    pub(super) view: usize,
    pub(super) pixel: usize,
    pub(super) point: V3,
}

/// Evidence carried with a track until the cloud is final.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TrackEvidence {
    /// Sigma from matching alone.
    matching: f32,
    /// Sigma caused by one full-resolution pixel of pose error.
    per_pose_px: f32,
    support: u16,
}

pub(super) fn track_evidence(
    views: &[View<'_>],
    maps: &[Vec<Plane>],
    level: usize,
    point: &V3,
    seed: Sighting,
    obs: &[Observation],
) -> TrackEvidence {
    let sightings = || std::iter::once((seed.view, seed.point)).chain(obs.iter().map(|o| (o.0, o.2)));
    let geometry = Geometry::measure(
        point,
        sightings().map(|(v, seen)| {
            let view = &views[v];
            let focal = f64::from(view.levels[level].focal);
            Ray { center: view.center, seen, focal, scale: focal / view.pose.focal }
        }),
    );
    let image = &views[seed.view].levels[level];
    let roughness = roughness(image, &maps[seed.view], seed.pixel);
    TrackEvidence {
        matching: geometry.matching_sigma(roughness) as f32,
        per_pose_px: (geometry.per_px * geometry.scale) as f32,
        support: u16::try_from(obs.len() + 1).unwrap_or(u16::MAX),
    }
}

/// Split consolidated points from their evidence and add pose error.
pub(super) fn finish_evidence(
    consolidated: Vec<(DensePoint, TrackEvidence)>,
    model: &SparseModel,
) -> (Vec<DensePoint>, Vec<PointEvidence>, Option<f64>) {
    let residual = model.mean_reproj_px;
    let pose_px = if residual.is_finite() && residual > 0.0 { POSE_WEIGHT * residual } else { 0.0 };
    let shared = (pose_px > 0.0 && !consolidated.is_empty())
        .then(|| median(consolidated.iter().map(|(_, e)| pose_px * f64::from(e.per_pose_px)).collect()))
        .filter(|s| s.is_finite() && *s > 0.0);
    let (points, evidence) = consolidated.into_iter().map(|(p, e)| (p, e.with_pose(pose_px))).unzip();
    (points, evidence, shared)
}

impl TrackEvidence {
    fn with_pose(self, pose_px: f64) -> PointEvidence {
        let sigma = f64::from(self.matching).hypot(pose_px * f64::from(self.per_pose_px)) as f32;
        let sigma = if sigma.is_nan() { f32::MAX } else { sigma.clamp(f32::MIN_POSITIVE, f32::MAX) };
        PointEvidence { sigma, support: self.support }
    }
}

#[derive(Clone, Copy)]
struct Ray {
    center: V3,
    /// Where this view alone puts the point.
    seen: V3,
    /// Focal length in working pixels.
    focal: f64,
    /// Working pixels per full-resolution pixel.
    scale: f64,
}

struct Geometry {
    /// Sigma along the mean ray for one working pixel of image noise.
    per_px: f64,
    /// Standard deviation of the observations along the mean ray.
    spread: f64,
    /// Mean footprint of a working pixel.
    footprint: f64,
    scale: f64,
}

impl Geometry {
    fn measure<I: Iterator<Item = Ray> + Clone>(point: &V3, rays: I) -> Self {
        let mut information = [0.0; 9];
        let (mut axis, mut footprint, mut range, mut scale, mut n) = ([0.0; 3], 0.0, 0.0, 0.0, 0.0);
        for ray in rays.clone() {
            let offset = sub(point, &ray.center);
            let r = norm(&offset).max(f64::MIN_POSITIVE);
            let d = offset.map(|v| v / r);
            let w = (ray.focal / r).powi(2);
            for a in 0..3 {
                for b in 0..3 {
                    let identity = if a == b { 1.0 } else { 0.0 };
                    information[3 * a + b] += w * (identity - d[a] * d[b]);
                }
            }
            axis = add(&axis, &d, 1.0);
            footprint += r / ray.focal;
            range += r;
            scale += ray.scale;
            n += 1.0;
        }
        let axis = unit(&axis);
        let n = f64::max(n, 1.0);
        let range = range / n;
        let per_px = inv3_sym(&information)
            .map(|cov| dot(&axis, &mv3(&cov, &axis)))
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(range, |v| v.sqrt().min(range));
        let scatter: f64 = rays.map(|ray| dot(&sub(&ray.seen, point), &axis).powi(2)).sum();
        Self {
            per_px,
            spread: (scatter / (n - 1.0).max(1.0)).sqrt(),
            footprint: footprint / n,
            scale: scale / n,
        }
    }

    fn matching_sigma(&self, roughness: f64) -> f64 {
        let roughness = roughness.min(ROUGHNESS_LIMIT_PX * self.footprint);
        ((MATCH_PX * self.per_px).powi(2)
            + (SPREAD_WEIGHT * self.spread).powi(2)
            + (ROUGHNESS_WEIGHT * roughness).powi(2))
        .sqrt()
    }
}

/// RMS distance between the depth at `pixel` and the depths that the
/// planes of neighbouring pixels predict there.
fn roughness(image: &Level, map: &[Plane], pixel: usize) -> f64 {
    let Some(center) = map.get(pixel).filter(|p| p.inverse_depth > 0.0) else {
        return 0.0;
    };
    let depth = 1.0 / f64::from(center.inverse_depth);
    let ray = image.ray_at(pixel);
    let (x, y) = ((pixel % image.width) as isize, (pixel / image.width) as isize);
    let (mut sum, mut count) = (0.0, 0u32);
    for ny in (y - ROUGHNESS_RADIUS).max(0)..=(y + ROUGHNESS_RADIUS).min(image.height as isize - 1) {
        for nx in (x - ROUGHNESS_RADIUS).max(0)..=(x + ROUGHNESS_RADIUS).min(image.width as isize - 1) {
            let j = ny as usize * image.width + nx as usize;
            let Some(near) = map.get(j).filter(|p| p.inverse_depth > 0.0) else {
                continue;
            };
            let predicted = near.at(image.ray_at(j), ray);
            if predicted > 0.0 {
                sum += (1.0 / f64::from(predicted) - depth).powi(2);
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / f64::from(count)).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig(half_baseline: f64, jitter: f64, scale: f64) -> Vec<Ray> {
        [(-1.0, 0.3), (1.0, -0.2), (0.1, 1.0), (-0.2, -1.0), (0.0, 0.0)]
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| Ray {
                center: [x * half_baseline * scale, y * half_baseline * scale, 0.0],
                seen: [0.0, 0.0, (10.0 + jitter * (i as f64 - 2.0)) * scale],
                focal: 600.0,
                scale: 0.5,
            })
            .collect()
    }

    fn measure(half_baseline: f64, jitter: f64, scale: f64) -> Geometry {
        Geometry::measure(&[0.0, 0.0, 10.0 * scale], rig(half_baseline, jitter, scale).into_iter())
    }

    #[test]
    fn geometry_follows_the_stereo_law() {
        // Two cameras: sigma_z = sqrt(2) * z^2 / (f * baseline) per pixel.
        let rays = [-1.0, 1.0].map(|x| Ray {
            center: [x, 0.0, 0.0],
            seen: [0.0, 0.0, 100.0],
            focal: 1000.0,
            scale: 1.0,
        });
        let g = Geometry::measure(&[0.0, 0.0, 100.0], rays.into_iter());
        let expected = 2f64.sqrt() * 100.0 * 100.0 / (1000.0 * 2.0);
        assert!((g.per_px / expected - 1.0).abs() < 0.01, "{} vs {expected}", g.per_px);
    }

    #[test]
    fn every_term_widens_sigma() {
        let base = measure(2.0, 0.01, 1.0).matching_sigma(0.01);
        assert!(measure(1.0, 0.01, 1.0).matching_sigma(0.01) > base);
        assert!(measure(2.0, 0.05, 1.0).matching_sigma(0.01) > base);
        assert!(measure(2.0, 0.01, 1.0).matching_sigma(0.05) > base);
    }

    #[test]
    fn sigma_is_independent_of_units() {
        let base = measure(2.0, 0.01, 1.0).matching_sigma(0.01);
        for scale in [1e-6, 1e-3, 1e4] {
            let scaled = measure(2.0, 0.01, scale).matching_sigma(0.01 * scale) / scale;
            assert!((scaled / base - 1.0).abs() < 1e-6, "{scale}: {scaled} vs {base}");
        }
    }

    #[test]
    fn coincident_cameras_stay_finite() {
        let g = measure(0.0, 0.0, 1.0);
        assert!(g.per_px.is_finite() && g.per_px > 0.0 && g.per_px <= 10.0 + 1e-9);
    }

    #[test]
    fn pose_residual_adds_a_shared_term() {
        let track = TrackEvidence { matching: 3.0, per_pose_px: 2.0, support: 5 };
        let input = vec![(DensePoint::default(), track)];
        let mut model = SparseModel { mean_reproj_px: 2.0 / POSE_WEIGHT, ..SparseModel::default() };
        let (_, evidence, shared) = finish_evidence(input.clone(), &model);
        assert!((evidence[0].sigma - 5.0).abs() < 1e-5);
        assert_eq!(evidence[0].support, 5);
        assert!((shared.unwrap() - 4.0).abs() < 1e-9);
        for missing in [0.0, f64::NAN] {
            model.mean_reproj_px = missing;
            let (_, evidence, shared) = finish_evidence(input.clone(), &model);
            assert_eq!(evidence[0].sigma, 3.0);
            assert_eq!(shared, None);
        }
    }
}
