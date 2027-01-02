//! JSON form of a registration. `transform`, `registration`, `residuals`, `depth` and `reliability`
//! follow the contract's `registered` record.
use super::{GroupCheck, Ignored, Mode, Refusal, Registration, Rejection, Residual};
use crate::json::{json, Value};

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Absolute => "absolute",
            Mode::Relative => "relative",
        }
    }
}

fn residual(r: &Residual) -> Value {
    let mut v = json!({
        "control": r.control,
        "kind": r.kind.as_str(),
        "residualM": r.score.residual_m,
        "normalized": r.score.normalized,
    });
    if let Some(h) = &r.held_out {
        v["leaveOneOutM"] = json!(h.residual_m);
        v["leaveOneOutNormalized"] = json!(h.normalized);
    }
    v["used"] = json!(r.used);
    v
}

fn group(g: &GroupCheck) -> Value {
    let mut v = json!({ "group": g.group, "items": g.items });
    match &g.outcome {
        Ok((m, n)) => {
            v["leaveOneOutM"] = json!(m);
            v["leaveOneOutNormalized"] = json!(n);
        }
        Err(why) => v["skipped"] = json!(why),
    }
    v
}

fn rejection(r: &Rejection) -> Value {
    json!({ "control": r.control, "kind": r.kind.as_str(), "group": r.group, "code": r.code, "reason": r.reason })
}

fn ignored(i: &Ignored) -> Value {
    json!({ "control": i.control, "reason": i.reason })
}

fn list<T>(items: &[T], f: impl Fn(&T) -> Value) -> Value {
    Value::Array(items.iter().map(f).collect())
}

impl Registration {
    pub fn json(&self) -> Value {
        let method = match self.mode {
            Mode::Absolute => "control-points",
            Mode::Relative => "scale-bars",
        };
        let mut registration = json!({
            "method": method,
            "sigmaM": { "h": self.sigma_h, "v": self.sigma_v },
            "scaleSigmaPpm": self.scale_sigma * 1e6,
        });
        if let Some(r) = self.rotation_sigma {
            registration["rotationSigmaRad"] = json!(r);
        }
        registration["points"] = json!(self.points);
        let mut depth = json!({ "holdPlan": false, "parallaxDeg": self.depth.parallax_deg });
        if let Some((dir, range, sigma)) = self.depth.along {
            depth["dir"] = json!(dir);
            depth["rangeM"] = json!(range);
            depth["sigmaM"] = json!(sigma);
        }
        let mut v = json!({
            "ok": true,
            "mode": self.mode.as_str(),
            "transform": {
                "scale": self.transform.scale,
                "quat": self.transform.quat(),
                "offset": self.transform.offset,
            },
            "registration": registration,
            "residuals": list(&self.residuals, residual),
            "groups": list(&self.groups, group),
            "rejected": list(&self.rejected, rejection),
            "ignoredPicks": list(&self.ignored, ignored),
            "inflation": self.inflation,
        });
        if let Some(cov) = &self.covariance {
            v["covariance"] = json!({
                "pivot": self.pivot,
                "order": ["tx", "ty", "tz", "rx", "ry", "rz", "logScale"],
                "cov": cov,
            });
        }
        if !self.assumed.is_empty() {
            v["assumed"] = json!(self.assumed);
        }
        v["depth"] = depth;
        v["reliability"] = json!({
            "status": if self.review { "review" } else { "conditional" },
            "blockers": [],
            "cautions": self.cautions,
        });
        v
    }
}

impl Refusal {
    pub fn json(&self) -> Value {
        json!({
            "ok": false,
            "reason": self.reason,
            "rejected": list(&self.rejected, rejection),
            "ignoredPicks": list(&self.ignored, ignored),
            "reliability": { "status": "blocked", "blockers": [self.reason], "cautions": [] },
        })
    }
}

pub(super) fn outcome(r: &Result<Registration, Refusal>) -> Value {
    match r {
        Ok(r) => r.json(),
        Err(e) => e.json(),
    }
}
