//! Inputs and published evidence of self-calibration.
use crate::auto_types::evidence as exported;
use crate::json::{json, Value};

/// Independent knowledge of a focal length, such as a datasheet or a solved
/// neighbouring shot. `focal_px` refers to the decoded frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FocalPrior {
    pub focal_px: f64,
    /// One standard deviation as a fraction of the focal length.
    pub sigma_rel: f64,
}

impl FocalPrior {
    pub fn new(focal_px: f64, sigma_rel: f64) -> crate::error::Result<Self> {
        if !(focal_px.is_finite() && focal_px > 0.0) {
            return Err(crate::Error::InvalidInput("focal prior: focal length must be positive".into()));
        }
        if !(sigma_rel.is_finite() && sigma_rel > 0.0 && sigma_rel <= 1.0) {
            return Err(crate::Error::InvalidInput(
                "focal prior: sigma must be a fraction in (0, 1], such as 0.03 or 3%".into(),
            ));
        }
        Ok(Self { focal_px, sigma_rel })
    }

    /// Parse `<focal px>:<sigma>`, where sigma is a fraction (`0.03`) or a percentage (`3%`).
    pub fn parse(text: &str) -> crate::error::Result<Self> {
        let bad = || {
            crate::Error::InvalidInput(format!(
                "focal prior \"{text}\" is not <focal px>:<sigma>, such as 5100:0.03 or 5100:3%"
            ))
        };
        let (f, s) = text.split_once(':').ok_or_else(bad)?;
        let f: f64 = f.trim().parse().map_err(|_| bad())?;
        let s = s.trim();
        let sigma = match s.strip_suffix('%') {
            Some(pct) => pct.trim().parse::<f64>().map_err(|_| bad())? / 100.0,
            None => s.parse().map_err(|_| bad())?,
        };
        Self::new(f, sigma)
    }

    pub(crate) fn json(&self) -> Value {
        json!({"focalPx": self.focal_px, "sigmaRel": self.sigma_rel})
    }
}

/// What supports the focal length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Verdict {
    /// The images determine it.
    Observed,
    /// Only the supplied prior determines it.
    PriorDominated,
    /// Neither determines it.
    #[default]
    Unobservable,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Observed => "observed",
            Verdict::PriorDominated => "prior",
            Verdict::Unobservable => "unobservable",
        }
    }
}

/// One reconstruction grown from its own focal seed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FocalHypothesis {
    pub seed_px: f64,
    /// Focal length after full growth and free refinement.
    pub focal_px: f64,
    pub registered: usize,
    /// RMS prediction error, each error capped at 6 px, on the tracks held
    /// out from every hypothesis. `None` when none could be held out.
    pub held_out_px: Option<f64>,
    pub selected: bool,
}

/// Insert a measurement, leaving unmeasured values out.
fn put(v: &mut Value, key: &str, x: Option<f64>) {
    if let Some(x) = x.filter(|x| x.is_finite()) {
        v[key] = json!(x);
    }
}

impl FocalHypothesis {
    fn json(&self) -> Value {
        let mut v = json!({
            "seedPx": self.seed_px,
            "focalPx": self.focal_px,
            "registered": self.registered,
            "selected": self.selected,
        });
        put(&mut v, "heldOutPx", self.held_out_px);
        v
    }
}

/// Contributions to `focal_sigma_rel`, each a relative standard deviation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SigmaParts {
    pub formal: f64,
    pub robust: f64,
    pub split_half: f64,
    pub half_to_full: f64,
    pub hypotheses: f64,
}

impl SigmaParts {
    /// The robust sigma combined with each independent disagreement.
    pub fn total(&self) -> f64 {
        self.robust.hypot(self.split_half).hypot(self.half_to_full).hypot(self.hypotheses)
    }
}

/// Evidence behind one self-calibrated lens.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LensCalibration {
    /// Index of the lens group, as `sfm::lens_groups` numbers them.
    pub lens: usize,
    pub width: f64,
    pub height: f64,
    /// Released terms, such as `f+k1+cx`.
    pub model: String,
    pub focal_px: f64,
    /// Relative focal sigma. Infinite when it cannot be estimated.
    pub focal_sigma_rel: f64,
    pub parts: SigmaParts,
    pub split_half_focal_px: Option<[f64; 2]>,
    pub hypotheses: Vec<FocalHypothesis>,
    /// 90th percentile of the triangulation angle per track.
    pub parallax_deg: f64,
    pub parallax_median_deg: f64,
    pub prior: Option<FocalPrior>,
    pub verdict: Verdict,
    pub reasons: Vec<String>,
}

impl LensCalibration {
    pub fn observable(&self) -> bool {
        self.verdict != Verdict::Unobservable
    }

    /// The published record. Unmeasured values are omitted.
    pub fn json(&self) -> Value {
        let hypotheses: Vec<Value> = self.hypotheses.iter().map(FocalHypothesis::json).collect();
        let mut parts = json!({});
        for (key, x) in [
            ("formal", self.parts.formal),
            ("robust", self.parts.robust),
            ("splitHalf", self.parts.split_half),
            ("halfToFull", self.parts.half_to_full),
            ("hypotheses", self.parts.hypotheses),
        ] {
            put(&mut parts, key, Some(x));
        }
        let mut v = json!({
            "lens": format!("l{}", self.lens),
            "size": [self.width, self.height],
            "model": self.model,
            "focalPx": self.focal_px,
            "sigmaParts": parts,
            "hypotheses": hypotheses,
            "parallaxDeg": self.parallax_deg,
            "parallaxMedianDeg": self.parallax_median_deg,
            "verdict": self.verdict.as_str(),
            "reasons": self.reasons,
        });
        put(&mut v, "focalSigmaRel", Some(self.focal_sigma_rel).filter(|&s| s > 0.0));
        if let Some(half) = self.split_half_focal_px {
            v["splitHalfFocalPx"] = json!(half);
        }
        if let Some(prior) = self.prior {
            v["prior"] = prior.json();
        }
        v
    }

    /// The record `model.json` carries, under the exported lens group `lens`.
    pub(crate) fn exported(&self, lens: usize) -> exported::LensCalibration {
        exported::LensCalibration {
            lens,
            model: self.model.clone(),
            verdict: match self.verdict {
                Verdict::Observed => exported::CalibrationVerdict::Observed,
                Verdict::PriorDominated => exported::CalibrationVerdict::Prior,
                Verdict::Unobservable => exported::CalibrationVerdict::Unobservable,
            },
            reasons: self.reasons.clone(),
            focal_sigma_rel: Some(self.focal_sigma_rel),
            split_half_focal_px: self.split_half_focal_px,
            hypotheses: self
                .hypotheses
                .iter()
                .map(|h| exported::FocalHypothesis {
                    focal_px: h.focal_px,
                    held_out_px: h.held_out_px,
                    registered: Some(h.registered),
                })
                .collect(),
            parallax_deg: Some(self.parallax_deg),
        }
    }

    pub(crate) fn hypotheses_summary(&self, held_out: usize) -> String {
        let list: Vec<String> = self
            .hypotheses
            .iter()
            .map(|h| {
                let error = h.held_out_px.map_or(String::new(), |e| format!(" {e:.2}px"));
                let mark = if h.selected { " *" } else { "" };
                format!("{:.0}->{:.0}px views {}{error}{mark}", h.seed_px, h.focal_px, h.registered)
            })
            .collect();
        format!("focal hypotheses on {held_out} held-out tracks: {}", list.join(", "))
    }

    pub(crate) fn summary(&self) -> String {
        let mut s = format!(
            "lens calibration: {} {} at {:.1} px, sigma {:.2}%, p90 parallax {:.1}°",
            self.verdict.as_str(),
            self.model,
            self.focal_px,
            100.0 * self.focal_sigma_rel,
            self.parallax_deg
        );
        if !self.reasons.is_empty() {
            s.push_str(": ");
            s.push_str(&self.reasons.join("; "));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focal_prior_needs_a_positive_focal_and_a_relative_sigma() {
        assert_eq!(FocalPrior::parse("5100:3%").ok(), FocalPrior::new(5100.0, 0.03).ok());
        assert_eq!(FocalPrior::parse("5100:0.05").ok(), FocalPrior::new(5100.0, 0.05).ok());
        for bad in ["5100", "0:0.1", "5100:0", "5100:5", "x:0.1", "5100:inf"] {
            assert!(FocalPrior::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn missing_evidence_is_omitted() {
        let c = LensCalibration {
            focal_sigma_rel: f64::INFINITY,
            hypotheses: vec![FocalHypothesis { focal_px: 800.0, ..Default::default() }],
            ..Default::default()
        };
        let v = c.json();
        assert!(v.get("focalSigmaRel").is_none() && v.get("splitHalfFocalPx").is_none());
        assert!(v["hypotheses"][0].get("heldOutPx").is_none());
        assert_eq!(v["lens"], "l0");
        assert_eq!(v["verdict"], "unobservable");
    }
}
