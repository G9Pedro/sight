//! Separate successful command execution from the evidence behind its output.
//! Codes are stable for automation. Warnings retain human-readable detail.
use crate::json::{json, Value};
use crate::solve::Fit;

#[derive(Default)]
pub(crate) struct Assessment {
    blockers: Vec<&'static str>,
    cautions: Vec<&'static str>,
}

impl Assessment {
    pub fn block(&mut self, code: &'static str) {
        if !self.blockers.contains(&code) {
            self.blockers.push(code);
        }
    }

    pub fn review(&mut self, code: &'static str) {
        if !self.cautions.contains(&code) {
            self.cautions.push(code);
        }
    }

    pub fn blocked(&self) -> bool {
        !self.blockers.is_empty()
    }

    pub fn json(&self) -> Value {
        let (status, action) = if self.blocked() {
            ("blocked", "Do not rely on this result. Resolve the blockers and refit.")
        } else if !self.cautions.is_empty() {
            ("review", "Check warnings and verify against independent observations.")
        } else {
            ("conditional", "Check the required tolerance and independently verify scale and calibration.")
        };
        json!({"status":status,"blockers":self.blockers,"cautions":self.cautions,"action":action})
    }

    pub fn fit(fit: &Fit, runaway: bool, scale_conflict: bool) -> Self {
        let mut check = Self::default();
        if !fit.verified_rank() {
            check.block("unverifiedRank");
        }
        if runaway {
            check.block("cameraRunaway");
        }
        if fit.dof <= 0 {
            check.block("noRedundancy");
        }
        if !fit.chi2.is_finite() || !fit.vf.is_finite() || fit.vf > 4. {
            check.block("inconsistentResiduals");
        }
        if !fit.prob.loose.is_empty() || !fit.prob.orphans.is_empty() {
            check.block("unconstrainedPoints");
        }
        if scale_conflict {
            check.block("scaleConflict");
        }
        if fit.bound_conflict() {
            check.block("boundConflict");
        }
        if fit.catalog_only() {
            check.block("unverifiedObjectScale");
        }
        check
    }

    pub fn reconstruction(result: &Value) -> Self {
        let mut check = Self::default();
        if result["status"] == "unavailable" {
            check.block("unavailable");
            return check;
        }
        match result["runtime"]["captureDiagnostics"]["path"]["verdict"].as_str() {
            Some("folded") => check.block("foldedPath"),
            Some("suspect") => check.review("pathFold"),
            _ => {}
        }
        if result["frame"] == "arbitrary_scale" {
            check.review("unknownMetricScale");
        }
        let runtime = &result["runtime"];
        if runtime["registered"].as_u64().unwrap_or(0) < runtime["frames"].as_u64().unwrap_or(0) {
            check.review("partialRegistration");
        }
        if result["warnings"].as_array().is_some_and(|w| !w.is_empty()) {
            check.review("warnings");
        }
        // Camera motion can absorb a changing focal length or optical center.
        // A small fit residual cannot independently confirm a fixed-lens input.
        if runtime["captureDiagnostics"]["fixedIntrinsicsAssumed"] == true {
            check.review("verifyFixedIntrinsicsAcrossFrames");
        }
        for lens in runtime["captureDiagnostics"]["calibration"].as_array().into_iter().flatten() {
            match lens["verdict"].as_str() {
                Some("observed") if lens["splitHalfFocalPx"].is_null() => check.review("focalUnverified"),
                Some("observed") => {}
                Some("prior") => check.review("focalPriorDominated"),
                _ => check.block("focalUnobservable"),
            }
        }
        let views = runtime["captureDiagnostics"]["views"].as_array();
        if views.is_none_or(|v| v.is_empty()) {
            check.review("insufficientDiagnostics");
        }
        for view in views.into_iter().flatten() {
            if view["registered"] != true {
                continue;
            }
            if view["affine"].is_null() || view["repeatedDescriptorFraction"].is_null() {
                check.review("insufficientDiagnostics");
            }
            for flag in view["flags"].as_array().into_iter().flatten() {
                match flag.as_str() {
                    Some("repeatedTexture") => check.review("repeatedTexture"),
                    Some("radialScale") => check.review("radialScale"),
                    Some("centerShift") => check.review("centerShift"),
                    Some("shear") => check.review("shear"),
                    _ => check.review("captureWarning"),
                }
            }
        }
        check
    }
}

// Deliberately a review heuristic, never a fixed upper bound in metres.
// A survey may legitimately cover many times the length of a scale bar.
pub fn extreme_span(value: f64, reference: f64) -> bool {
    reference > 0. && value.abs() / reference > 10_000.
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_large_survey_is_different_from_a_giant_scale_jump() {
        assert!(extreme_span(2_012_911.075, 6.058));
        assert!(!extreme_span(2_012_911.075, 1000.0));
        assert!(!extreme_span(2_012_911.075, 0.0));
    }

    #[test]
    fn stable_residuals_do_not_verify_a_shared_fixed_lens() {
        let mut result = json!({"runtime":{"captureDiagnostics":{"fixedIntrinsicsAssumed":true,"views":[{"registered":true,"affine":{},"repeatedDescriptorFraction":0.0,"flags":[]}]}}});
        let report = Assessment::reconstruction(&result).json();
        assert_eq!(report["status"], "review");
        assert_eq!(report["cautions"][0], "verifyFixedIntrinsicsAcrossFrames");
        result["runtime"]["captureDiagnostics"]["fixedIntrinsicsAssumed"] = json!(false);
        assert_eq!(Assessment::reconstruction(&result).json()["status"], "conditional");
    }

    #[test]
    fn repeated_path_folds_block_and_one_fold_asks_for_review() {
        let assess = |verdict: &str| {
            let r = json!({"runtime":{"captureDiagnostics":{"path":{"verdict":verdict},"views":[
                {"registered":true,"affine":{},"repeatedDescriptorFraction":0.0,"flags":[]}
            ]}}});
            Assessment::reconstruction(&r).json()
        };
        assert_eq!(assess("folded")["status"], "blocked");
        assert_eq!(assess("folded")["blockers"], json!(["foldedPath"]));
        assert_eq!(assess("suspect")["cautions"], json!(["pathFold"]));
        assert_eq!(assess("plausible")["status"], "conditional");
        assert_eq!(assess("unknown")["status"], "conditional");
    }

    #[test]
    fn an_unobservable_focal_length_blocks() {
        let judge = |lens: Value| {
            let views = json!([{"registered":true,"affine":{},"repeatedDescriptorFraction":0.0,"flags":[]}]);
            let r = json!({"runtime":{"captureDiagnostics":{"views":views,"calibration":[lens]}}});
            Assessment::reconstruction(&r).json()
        };
        let report = judge(json!({"verdict":"unobservable"}));
        assert_eq!(report["status"], "blocked");
        assert_eq!(report["blockers"], json!(["focalUnobservable"]));
        assert_eq!(
            judge(json!({"verdict":"observed","splitHalfFocalPx":[1.0,1.0]}))["status"],
            "conditional"
        );
        assert_eq!(judge(json!({"verdict":"observed"}))["cautions"], json!(["focalUnverified"]));
        assert_eq!(judge(json!({"verdict":"prior"}))["cautions"], json!(["focalPriorDominated"]));
    }

    #[test]
    fn periodic_features_surface_even_when_registration_succeeds() {
        let r = json!({"runtime":{"registered":12,"frames":12,"captureDiagnostics":{"views":[
            {"registered":true,"affine":{},"repeatedDescriptorFraction":0.9,"flags":["repeatedTexture"]}
        ]}}});
        let report = Assessment::reconstruction(&r).json();
        assert_eq!(report["status"], "review");
        assert_eq!(report["cautions"], json!(["repeatedTexture"]));
    }
}
