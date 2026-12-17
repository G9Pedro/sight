//! Evidence checks common to native reports and held-out proposal tests.
use super::Fit;

impl Fit {
    pub(crate) fn verified_rank(&self) -> bool {
        self.scov.as_ref().is_some_and(|cov| {
            cov.ridge == 0.0
                && cov.degenerate_blocks.is_empty()
                && cov.rank_diag.as_ref().is_some_and(|d| d.rank == d.dim)
        })
    }

    // A catalog identification cannot be verified by reprojection when it
    // supplies the entire scale. Inspect surviving controls after rejection.
    pub(crate) fn catalog_only(&self) -> bool {
        let c = &self.c;
        !c.bars.is_empty()
            && c.bars.iter().all(|bar| bar.source != "given")
            && c.rects.is_empty()
            && c.controls.len() < 2
            && c.circles.iter().all(|v| v.diameter.is_none())
            && c.cylinders.iter().all(|v| v.diameter.is_none())
            && c.bays.iter().all(|b| b.pitch.is_none())
    }
}

/// Lens sensitivity can widen a valid estimate, never repair a singular one.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn resolved(value: f64, local: f64, reported: f64) -> bool {
    value.is_finite() && local.is_finite() && local > 0.0 && reported.is_finite() && reported > 0.0
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn collapsed_covariance_stays_unresolved_after_widening() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(!resolved(2_012_911.075, bad, 0.001));
        assert!(!resolved(2_012_911.075, 0.001, bad));
    }
    assert!(resolved(1.2, 0.00001, 0.00002));
}
