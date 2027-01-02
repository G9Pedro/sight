//! Measurements and uncertainty behind a solved [`SparseModel`].
//!
//! [`Track3D`] keeps only keypoint indices. Bundle adjustment moves those
//! pixels, so the observations it actually fitted live here, beside the full
//! pose covariance of each camera.
mod calibration;
pub use calibration::{CalibrationRecord, CalibrationVerdict, FocalHypothesis, LensCalibration};

use super::{camera_center_from_w2c, CameraPose, SparseModel, Track3D};
use crate::geom::{add, dot, mul3, mv3, norm, sub, tr3, M3, V2, V3};
use std::collections::HashMap;

/// Row-major covariance of `[rotation vector, center]`. The rotation vector
/// is in radians and left-multiplies the camera-to-world rotation. Both parts
/// use world axes.
pub type PoseCovariance = [f64; 36];

/// Relative tolerance within which later poses count as one similarity of the solved poses.
const SIMILARITY_TOLERANCE: f64 = 1e-6;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SolveEvidence {
    pub cameras: Vec<CameraEvidence>,
    /// One entry per track of the model, in the same order.
    pub tracks: Vec<TrackEvidence>,
    /// Verdicts on the lenses named by [`CameraEvidence::lens`].
    pub calibration: Vec<LensCalibration>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraEvidence {
    pub frame_idx: usize,
    /// Cameras with equal values share one solved lens.
    pub lens: usize,
    /// Pose at which `cov` was computed.
    pub r_w2c: M3,
    pub t_w2c: V3,
    /// `None` when the uncertainty is unknown.
    pub cov: Option<PoseCovariance>,
    /// Expected per-axis image shift, in pixels, caused by pose error.
    pub pose_sigma_px: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackEvidence {
    /// `(frame, keypoint)` that names the track. It is chosen before outlier
    /// removal, so it survives the loss of that observation.
    pub anchor: (usize, usize),
    pub seen: Vec<Observation>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Observation {
    pub frame_idx: usize,
    pub keypoint: usize,
    /// Pixel the solve fitted, after any subpixel refinement.
    pub px: V2,
    /// Per-axis standard deviation of `px`.
    pub sigma_px: Option<f64>,
}

impl Observation {
    pub fn key(&self) -> (usize, usize) {
        (self.frame_idx, self.keypoint)
    }
}

/// The observation that names a track: the lowest frame, then the lowest keypoint.
pub fn track_anchor(obs: &[(usize, usize)]) -> Option<(usize, usize)> {
    obs.iter().copied().min()
}

/// Carry a pose covariance through `x' = scale * rotation * x + offset`.
pub fn transform_covariance(cov: &PoseCovariance, rotation: &M3, scale: f64) -> PoseCovariance {
    let mut out = [0.0; 36];
    for bi in 0..2 {
        for bj in 0..2 {
            let block: M3 = std::array::from_fn(|k| cov[(3 * bi + k / 3) * 6 + 3 * bj + k % 3]);
            let gain = scale.powi((bi + bj) as i32);
            let moved = mul3(&mul3(rotation, &block), &tr3(rotation));
            for (k, v) in moved.iter().enumerate() {
                out[(3 * bi + k / 3) * 6 + 3 * bj + k % 3] = gain * v;
            }
        }
    }
    symmetrize(&mut out);
    out
}

/// Make both triangles bit-identical.
pub fn symmetrize(cov: &mut PoseCovariance) {
    for i in 0..6 {
        for j in 0..i {
            let mean = 0.5 * (cov[6 * i + j] + cov[6 * j + i]);
            cov[6 * i + j] = mean;
            cov[6 * j + i] = mean;
        }
    }
}

/// Whether a covariance is finite with a positive variance on every axis.
pub fn is_valid_covariance(cov: &PoseCovariance) -> bool {
    cov.iter().all(|v| v.is_finite()) && (0..6).all(|i| cov[7 * i] > 0.0)
}

impl SolveEvidence {
    /// Evidence for each track of `tracks`. Later stages may drop or reorder
    /// tracks, so entries that moved are found again by their observations.
    pub fn align<'a>(&'a self, tracks: &[Track3D]) -> Vec<Option<&'a TrackEvidence>> {
        let matches = |e: &TrackEvidence, t: &Track3D| {
            e.seen.len() == t.obs.len() && e.seen.iter().zip(&t.obs).all(|(o, k)| o.key() == *k)
        };
        let mut index: Option<HashMap<(usize, usize), &TrackEvidence>> = None;
        tracks
            .iter()
            .enumerate()
            .map(|(i, t)| {
                if let Some(e) = self.tracks.get(i).filter(|e| matches(e, t)) {
                    return Some(e);
                }
                let index = index.get_or_insert_with(|| {
                    self.tracks.iter().flat_map(|e| e.seen.iter().map(move |o| (o.key(), e))).collect()
                });
                t.obs.iter().find_map(|k| index.get(k).copied())
            })
            .collect()
    }

    /// Rotation and scale that map the solved frame onto the frame of `poses`.
    /// `None` when the poses no longer follow one similarity of the solved ones.
    pub fn similarity_to(&self, poses: &[CameraPose]) -> Option<(M3, f64)> {
        let current: HashMap<usize, &CameraPose> =
            poses.iter().filter(|p| p.registered).map(|p| (p.frame_idx, p)).collect();
        let pairs: Vec<(&CameraEvidence, &CameraPose)> =
            self.cameras.iter().filter_map(|c| Some((c, *current.get(&c.frame_idx)?))).collect();
        let (first, now) = *pairs.first()?;
        if pairs.iter().all(|(c, p)| c.r_w2c == p.r_w2c && c.t_w2c == p.t_w2c) {
            return Some(([1., 0., 0., 0., 1., 0., 0., 0., 1.], 1.0));
        }
        // x_cam = R x = R' (Q x), so Q = R'ᵀ R.
        let rotation = mul3(&tr3(&now.r_w2c), &first.r_w2c);
        let from: Vec<V3> = pairs.iter().map(|(c, _)| camera_center_from_w2c(&c.r_w2c, &c.t_w2c)).collect();
        let to: Vec<V3> = pairs.iter().map(|(_, p)| p.center()).collect();
        let mean = |v: &[V3]| v.iter().fold([0.0; 3], |a, x| add(&a, x, 1.0 / v.len() as f64));
        let (mf, mt) = (mean(&from), mean(&to));
        let (mut num, mut den) = (0.0, 0.0);
        for (a, b) in from.iter().zip(&to) {
            let a = mv3(&rotation, &sub(a, &mf));
            num += dot(&a, &sub(b, &mt));
            den += dot(&a, &a);
        }
        let scale = num / den;
        if !(scale.is_finite() && scale > 0.0) {
            return None;
        }
        let extent = scale * (den / pairs.len() as f64).sqrt();
        let tolerance = SIMILARITY_TOLERANCE * (extent + norm(&mt));
        let consistent = pairs.iter().zip(from.iter().zip(&to)).all(|((c, p), (a, b))| {
            let expected = add(&mt, &mv3(&rotation, &sub(a, &mf)), scale);
            let turned = mul3(&c.r_w2c, &tr3(&rotation));
            norm(&sub(&expected, b)) <= tolerance
                && turned.iter().zip(&p.r_w2c).all(|(x, y)| (x - y).abs() <= SIMILARITY_TOLERANCE)
        });
        consistent.then_some((rotation, scale))
    }
}

impl SparseModel {
    /// Pose covariance of each solved camera in the model's current frame,
    /// keyed by frame index. Empty when a later stage changed the shape of
    /// the solve without recording new evidence.
    pub fn pose_covariances(&self) -> HashMap<usize, PoseCovariance> {
        let Some((rotation, scale)) = self.evidence.similarity_to(&self.poses) else {
            return HashMap::new();
        };
        self.evidence
            .cameras
            .iter()
            .filter_map(|c| {
                let cov = transform_covariance(c.cov.as_ref()?, &rotation, scale);
                is_valid_covariance(&cov).then_some((c.frame_idx, cov))
            })
            .collect()
    }
}
