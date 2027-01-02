//! Keep what the final adjustment fitted so that it outlives the solve.
use super::schur::pose_uncertainty;
use super::BaProblem;
use crate::auto_types::evidence::{track_anchor, CameraEvidence, Observation, SolveEvidence, TrackEvidence};
use crate::auto_types::SparseModel;
use std::collections::HashMap;

/// Huber scale of the final adjustment, in pixels.
const HUBER_PX: f64 = 0.5;
/// Weight of observations that photometric refinement did not move.
const UNREFINED_WEIGHT: f64 = 0.25;
/// Fewest observations for which a class gets its own sigma.
const MIN_CLASS: usize = 30;

/// The final state of one adjustment and how it maps onto the model.
pub(super) struct Fitted<'a> {
    pub problem: &'a BaProblem,
    pub errors: &'a [f64],
    /// Whether each observation was refined photometrically.
    pub refined: &'a [bool],
    pub frame_of_cam: &'a [usize],
    pub track_of_point: &'a [usize],
    /// Keypoint of each `(point, frame)`.
    pub keypoints: &'a HashMap<(usize, usize), usize>,
}

impl Fitted<'_> {
    fn is_refined(&self, obs: usize) -> bool {
        self.refined.get(obs).copied().unwrap_or(false)
    }

    fn weights(&self) -> Option<Vec<f64>> {
        self.refined.contains(&true).then(|| (0..self.problem.obs.len()).map(|o| self.weight(o)).collect())
    }

    fn weight(&self, obs: usize) -> f64 {
        if self.is_refined(obs) {
            1.0
        } else {
            UNREFINED_WEIGHT
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Spread {
    squares: f64,
    dof: f64,
    count: usize,
}

impl Spread {
    fn add(&mut self, error: f64, dof: f64) {
        self.squares += error * error;
        self.dof += dof;
        self.count += 1;
    }

    fn sigma(&self) -> Option<f64> {
        let s = (self.squares / self.dof).sqrt();
        (self.dof > 0.0 && s.is_finite() && s > 0.0).then_some(s)
    }
}

/// Per-axis sigma of unrefined and refined observations. Each track spends
/// three degrees of freedom on its point; the rest are shared among its
/// observations, less where an observation carries more weight.
fn class_sigmas(fit: &Fitted) -> [Option<f64>; 2] {
    let p = fit.problem;
    let mut totals = vec![(0usize, 0.0); p.points.len()];
    for (i, (o, e)) in p.obs.iter().zip(fit.errors).enumerate() {
        if e.is_finite() {
            totals[o.point].0 += 1;
            totals[o.point].1 += fit.weight(i);
        }
    }
    let mut classes = [Spread::default(); 2];
    let mut pooled = Spread::default();
    for (i, (o, &e)) in p.obs.iter().zip(fit.errors).enumerate() {
        let (count, weight) = totals[o.point];
        if !e.is_finite() || count < 2 {
            continue;
        }
        let dof = 2.0 - 3.0 * fit.weight(i) / weight;
        classes[usize::from(fit.is_refined(i))].add(e, dof);
        pooled.add(e, dof);
    }
    classes.map(|c| if c.count >= MIN_CLASS { c.sigma().or(pooled.sigma()) } else { pooled.sigma() })
}

/// Evidence for the tracks the adjustment is about to publish. Call before
/// `model.tracks` is replaced.
pub(super) fn record(fit: &Fitted, model: &SparseModel) -> SolveEvidence {
    let p = fit.problem;
    let weights = fit.weights();
    let uncertainty = pose_uncertainty(p, HUBER_PX, weights.as_deref());
    let cameras = p
        .cameras
        .iter()
        .zip(fit.frame_of_cam)
        .zip(uncertainty)
        .map(|((c, &frame_idx), u)| CameraEvidence {
            frame_idx,
            lens: c.lens,
            r_w2c: c.r,
            t_w2c: c.t,
            cov: u.map(|u| u.cov),
            pose_sigma_px: u.map(|u| u.shift_px),
        })
        .collect();
    let sigmas = class_sigmas(fit);
    let mut tracks: Vec<TrackEvidence> = fit
        .track_of_point
        .iter()
        .map(|&t| TrackEvidence {
            anchor: model.tracks.get(t).and_then(|t| track_anchor(&t.obs)).unwrap_or_default(),
            seen: Vec::new(),
        })
        .collect();
    for (i, o) in p.obs.iter().enumerate() {
        let frame_idx = fit.frame_of_cam[o.cam];
        if let Some(&keypoint) = fit.keypoints.get(&(o.point, frame_idx)) {
            let sigma_px = sigmas[usize::from(fit.is_refined(i))];
            tracks[o.point].seen.push(Observation { frame_idx, keypoint, px: o.px, sigma_px });
        }
    }
    SolveEvidence { cameras, tracks, calibration: Vec::new() }
}
