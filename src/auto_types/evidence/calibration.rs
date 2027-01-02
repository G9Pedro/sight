//! How well a solve determined its lenses. Field names and meanings follow
//! the `calibration` records of `model.json`.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CalibrationVerdict {
    /// The views determine the focal length.
    Observed,
    /// A supplied focal prior holds it.
    Prior,
    /// Solved, with too few views to check.
    #[default]
    Unverified,
    /// The views cannot determine it.
    Unobservable,
}
crate::json::strings!(CalibrationVerdict {
    Observed: "observed",
    Prior: "prior",
    Unverified: "unverified",
    Unobservable: "unobservable"
});

/// One focal length the solver grew to completion.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FocalHypothesis {
    pub focal_px: f64,
    /// Error on tracks held out of the fit.
    pub held_out_px: Option<f64>,
    pub registered: Option<usize>,
}
crate::json::record!(both FocalHypothesis {
    focal_px: "focalPx" field always,
    held_out_px: "heldOutPx" optional some,
    registered: "registered" optional some,
});

/// Verdict on one lens. `L` names the lens: a lens group of
/// [`super::CameraEvidence`] inside a solve, an id in `model.json`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LensCalibration<L = usize> {
    pub lens: L,
    /// Terms the solver freed, such as `f+k1`, or `fixed`.
    pub model: String,
    pub verdict: CalibrationVerdict,
    pub reasons: Vec<String>,
    /// 1-sigma of the focal length as a share of it.
    pub focal_sigma_rel: Option<f64>,
    pub split_half_focal_px: Option<[f64; 2]>,
    pub hypotheses: Vec<FocalHypothesis>,
    /// 90th percentile of track parallax. The export measures it when absent.
    pub parallax_deg: Option<f64>,
}

pub type CalibrationRecord = LensCalibration<String>;
crate::json::record!(both CalibrationRecord {
    lens: "lens" field always,
    model: "model" field always,
    verdict: "verdict" field always,
    reasons: "reasons" optional nonempty,
    focal_sigma_rel: "focalSigmaRel" optional some,
    split_half_focal_px: "splitHalfFocalPx" optional some,
    hypotheses: "hypotheses" optional nonempty,
    parallax_deg: "parallaxDeg" optional some,
});

fn positive(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

fn non_negative(v: f64) -> bool {
    v.is_finite() && v >= 0.0
}

impl<L> LensCalibration<L> {
    /// The same verdict under another lens name, without invalid measurements.
    pub fn renamed<M>(&self, lens: M) -> LensCalibration<M> {
        LensCalibration {
            lens,
            model: self.model.clone(),
            verdict: self.verdict,
            reasons: self.reasons.iter().filter(|r| !r.is_empty()).cloned().collect(),
            focal_sigma_rel: self.focal_sigma_rel.filter(|&v| positive(v)),
            split_half_focal_px: self.split_half_focal_px.filter(|h| h.iter().all(|&v| positive(v))),
            hypotheses: self
                .hypotheses
                .iter()
                .filter(|h| positive(h.focal_px))
                .map(|h| FocalHypothesis {
                    held_out_px: h.held_out_px.filter(|&v| non_negative(v)),
                    ..h.clone()
                })
                .collect(),
            parallax_deg: self.parallax_deg.filter(|&v| non_negative(v)),
        }
    }
}
