//! Report fields for verdicts.

use super::{CameraCheck, Verdict, Verdicts, MIN_ARC_DEG};
use crate::json::{json, Value};
use crate::solve::r3;

impl Verdict {
    /// Add this verdict to a reported measurement.
    pub(crate) fn write(&self, item: &mut Value) {
        item["status"] = json!(self.status.name());
        if let Some(reason) = &self.reason {
            item["statusReason"] = json!(reason);
        }
        if let Some(share) = self.prior_share {
            item["priorShare"] = r3(share);
        }
        if !self.priors.is_empty() {
            item["priorDominated"] = json!(self.priors);
        }
        if let Some(arc) = self.arc_deg {
            item["arcDeg"] = r3(arc);
        }
    }
}

impl CameraCheck {
    pub(crate) fn write(&self, view: &mut Value) {
        if let Some(flag) = self.flag {
            view["flags"] = json!([flag]);
            view["rangeSigmaRel"] = r3(self.range_sigma);
            view["rangeCoupling"] = r3(self.coupling);
        }
    }
}

impl Verdicts {
    /// Physical rank of the evidence, without the solver's guesses.
    pub(crate) fn json(&self) -> Option<Value> {
        let rank = self.rank.as_ref()?;
        Some(json!({
            "rank": rank.rank(),
            "dim": rank.dim,
            "toleranceM": r3(self.tolerance_m),
            "minArcDeg": MIN_ARC_DEG,
            "weakModes": self.weak,
        }))
    }
}
