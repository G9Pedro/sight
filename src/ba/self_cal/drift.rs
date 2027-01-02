//! Judge the focal length of a capture whose optics vary between frames.
//!
//! Focus breathing or stabilization biases a shared fit, and biases each half
//! of the capture differently. Once held-out observations support per-frame
//! variation, the focal length common to all frames is judged with that
//! variation removed.
use super::fit::*;
use super::{LensCalibration, Session, Verdict};
use crate::auto_types::SparseModel;
use crate::ba::physical_lens::PhysicalLens;
use crate::ba::{distort, undistort, BaLens, BaProblem};

/// The per-frame problem `p` seen through one shared lens. Each observation
/// keeps its ray, so the variation between frames cancels.
fn without_drift(p: &BaProblem, ph: &PhysicalLens) -> BaProblem {
    let mut focals: Vec<f64> = p.lenses.iter().map(|l| l.p[0]).collect();
    let mut shared = p.lenses.first().map_or(ph.pinhole(f64::NAN), |l| l.p);
    shared[0] = quantile(&mut focals, 0.5);
    [shared[1], shared[2]] = ph.center();
    let mut q = p.clone();
    for o in &mut q.obs {
        let [x, y] = undistort(&p.lenses[p.cameras[o.cam].lens].p, o.px);
        let [u, v] = distort(&shared, x, y);
        o.px = [shared[1] + shared[0] * u, shared[2] + shared[0] * v];
    }
    for c in &mut q.cameras {
        c.lens = 0;
    }
    q.lenses = vec![BaLens::fixed(shared)];
    q
}

impl Session {
    /// Whether per-frame drift may be tried on top of the shared fit. Drift
    /// itself can make a shared focal length look undetermined, but it cannot
    /// supply missing parallax.
    pub fn allows_drift(&self, model: &SparseModel) -> bool {
        model.calibration.iter().all(|c| c.parallax_deg >= super::verdict::MIN_PARALLAX_DEG)
    }

    /// Evidence for the focal length common to the per-frame lenses of `drifted`.
    fn evidence_without_drift(&self, drifted: &BaProblem, model: &SparseModel) -> Vec<LensCalibration> {
        let [(_, ph)] = self.lenses[..] else { return model.calibration.clone() };
        let mut judged = SparseModel { calibration: model.calibration.clone(), ..Default::default() };
        self.calibrate(&mut without_drift(drifted, &ph), &mut judged);
        for c in judged.calibration.iter_mut().filter(|c| c.verdict == Verdict::Observed) {
            c.model = published_model(drifted);
        }
        judged.calibration
    }

    /// Judge the focal length again with the per-frame variation of `drifted`
    /// removed. Variation that leaves it undetermined is refused and the
    /// shared verdict stands.
    pub fn accept_drift(&self, drifted: &BaProblem, model: &mut SparseModel) -> bool {
        let judged = self.evidence_without_drift(drifted, model);
        let keep = judged.iter().all(LensCalibration::observable);
        if keep {
            model.calibration = judged;
        }
        keep
    }

    /// Record the evidence for per-frame lenses that were chosen up front.
    pub fn judge_drift(&self, drifted: &BaProblem, model: &mut SparseModel) {
        model.calibration = self.evidence_without_drift(drifted, model);
    }
}

/// The terms that per-frame lenses carry.
fn published_model(p: &BaProblem) -> String {
    let mut model = String::from("f");
    for (k, name) in [(3, "k1"), (4, "k2")] {
        if p.lenses.iter().any(|l| l.p[k] != 0.0) {
            model = format!("{model}+{name}");
        }
    }
    model
}
