//! Cameras whose solved lens or range looks implausible.

use super::system::System;
use crate::geom::{norm, sub};
use crate::solve::Fit;

/// Below this field of view an unstated lens is nearly orthographic.
const NARROW_LENS_DEG: f64 = 6.0;
const NARROW_LENS: &str = "narrowLens";
const RANGE_MISMATCH: &str = "rangeMismatch";

#[derive(Clone, Debug)]
pub struct CameraCheck {
    /// `narrowLens` or `rangeMismatch`, for a view with no stated lens.
    pub flag: Option<&'static str>,
    /// Standard deviation of log range from evidence alone.
    pub range_sigma: f64,
    /// Largest share of any measurement's variance tied to this range.
    pub coupling: f64,
}

impl CameraCheck {
    /// Whether the solved range contradicts the one stated for the view.
    pub fn contradicts(&self) -> bool {
        self.flag == Some(RANGE_MISMATCH)
    }

    /// Whether the evidence itself determines this camera's range.
    pub fn determined(&self) -> bool {
        self.range_sigma.is_finite() && self.range_sigma < 1.0
    }
}

fn flag(fit: &Fit, v: usize) -> Option<&'static str> {
    let spec = &fit.c.specs[v];
    if spec.fov_deg.is_some() {
        return None;
    }
    let cam = fit.cam(v);
    let range = norm(&sub(&cam.center(), &fit.at(fit.c.origin_ref)));
    if spec.range_m.is_some_and(|m| m > 0.0 && (range > 2.2 * m || range < 0.4 * m)) {
        return Some(RANGE_MISMATCH);
    }
    (cam.hfov_deg(fit.c.sizes[v][0]) < NARROW_LENS_DEG).then_some(NARROW_LENS)
}

pub(super) fn any_flagged(fit: &Fit) -> bool {
    (0..fit.c.nv()).any(|v| flag(fit, v).is_some())
}

pub(super) fn check(fit: &Fit, evidence: Option<&System>) -> Vec<CameraCheck> {
    (0..fit.c.nv())
        .map(|v| {
            let flag = flag(fit, v);
            let range_sigma = match (flag, evidence) {
                (Some(_), Some(e)) => (fit.vf * e.variance(&[(7 * v + 6, 1.0)])).sqrt(),
                _ => f64::NAN,
            };
            CameraCheck { flag, range_sigma, coupling: 0.0 }
        })
        .collect()
}

/// Record how strongly a measurement depends on each flagged camera.
pub(super) fn couple(checks: &mut [CameraCheck], evidence: &System, g: &[(usize, f64)]) {
    for (v, check) in checks.iter_mut().enumerate().filter(|(_, c)| c.flag.is_some()) {
        let [gg, gr, rr] = evidence.pair(g, &[(7 * v + 6, 1.0)]);
        let tied = gr * gr / (gg * rr);
        if tied.is_finite() {
            check.coupling = check.coupling.max(tied.min(1.0));
        }
    }
}
