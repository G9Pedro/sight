//! Group acceptance gate for an RMSE target. Pure statistics: callers decide
//! which checks are independent and which leak from the fit.
use super::chi2::quantile;
use crate::json::{json, Value};

/// Fewest independent checks that can support a claim.
pub const MIN_CHECKS: usize = 5;
/// Independent checks needed to certify rather than pass provisionally.
pub const CERTIFY_CHECKS: usize = 30;
/// Largest reference sigma as a share of the target.
pub const MAX_REFERENCE_RATIO: f64 = 0.5;

/// One scored check. Checks with equal `group` are correlated.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sample {
    pub residual: f64,
    pub sigma: f64,
    pub reference: f64,
    pub group: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Certified,
    Provisional,
    Rejected,
    Inconclusive,
}

impl Outcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::Certified => "certified",
            Self::Provisional => "provisional",
            Self::Rejected => "rejected",
            Self::Inconclusive => "inconclusive",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Verdict {
    pub outcome: Outcome,
    /// Independent checks.
    pub n: usize,
    pub rmse: Option<f64>,
    pub upper: Option<f64>,
    pub inflate: Option<f64>,
    pub reason: Option<String>,
}

impl Verdict {
    pub fn passes(&self) -> bool {
        matches!(self.outcome, Outcome::Certified | Outcome::Provisional)
    }

    pub(super) fn inconclusive(n: usize, reason: impl Into<String>) -> Self {
        Self {
            outcome: Outcome::Inconclusive,
            n,
            rmse: None,
            upper: None,
            inflate: None,
            reason: Some(reason.into()),
        }
    }

    /// Write the verdict's fields into `out`.
    pub(super) fn write(&self, out: &mut Value) {
        out["verdict"] = json!(self.outcome.name());
        out["n"] = json!(self.n);
        for (key, value) in [("rmseM", self.rmse), ("upperM", self.upper), ("inflate", self.inflate)] {
            if let Some(v) = value {
                out[key] = json!(v);
            }
        }
        if let Some(reason) = &self.reason {
            out["reason"] = json!(reason);
        }
    }
}

/// Mean over groups of the mean within each group, so a group counts once.
fn grouped_mean(samples: &[Sample], f: impl Fn(&Sample) -> f64) -> f64 {
    let mut groups = std::collections::BTreeMap::<usize, (f64, usize)>::new();
    for s in samples {
        let g = groups.entry(s.group).or_default();
        g.0 += f(s);
        g.1 += 1;
    }
    groups.values().map(|(sum, k)| sum / *k as f64).sum::<f64>() / groups.len() as f64
}

fn count(samples: &[Sample]) -> usize {
    samples.iter().map(|s| s.group).collect::<std::collections::BTreeSet<_>>().len()
}

fn mean_z2(samples: &[Sample], factor: f64) -> f64 {
    grouped_mean(samples, |s| s.residual.powi(2) / ((factor * s.sigma).powi(2) + s.reference.powi(2)))
}

/// Factor on the claimed sigma that brings the mean squared z to one.
fn inflation(samples: &[Sample]) -> f64 {
    let (mut lo, mut hi) = (1.0, 2.0);
    while mean_z2(samples, hi) > 1.0 && hi < 1e12 {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if mean_z2(samples, mid) > 1.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let scale = 10f64.powi(2 - hi.log10().floor() as i32);
    (hi * scale).ceil() / scale
}

/// Decide whether `samples` support an RMSE of at most `target` metres.
/// `withheld` names a weakness of the references that bars a pass but does
/// not hide a failure.
pub(super) fn judge(samples: &[Sample], target: f64, withheld: Option<String>) -> Verdict {
    let valid = |s: &Sample| {
        s.residual.is_finite()
            && s.sigma.is_finite()
            && s.sigma > 0.0
            && s.reference.is_finite()
            && s.reference > 0.0
    };
    if !samples.iter().all(valid) {
        return Verdict::inconclusive(0, "a check has no finite residual or positive sigma");
    }
    let n = count(samples);
    if n < MIN_CHECKS {
        return Verdict::inconclusive(n, format!("{n} independent held-out checks; {MIN_CHECKS} are needed"));
    }
    let dof = n as f64;
    let observed = grouped_mean(samples, |s| s.residual.powi(2));
    let reference = grouped_mean(samples, |s| s.reference.powi(2));
    let bound = |p: f64| (observed * dof / quantile(p, n) + reference).sqrt();
    let rmse = (observed + reference).sqrt();
    let upper = bound(0.05);
    let scored = |outcome, reason: Option<String>, inflate| Verdict {
        outcome,
        n,
        rmse: Some(rmse),
        upper: Some(upper),
        inflate,
        reason,
    };
    if !(rmse.is_finite() && upper.is_finite()) {
        return Verdict::inconclusive(n, "check residuals overflow");
    }
    if mean_z2(samples, 1.0) * dof > quantile(0.99, n) {
        let why = "held-out errors exceed the claimed sigma at 99% confidence";
        return scored(Outcome::Rejected, Some(why.into()), Some(inflation(samples)));
    }
    if bound(0.95) > target {
        return scored(Outcome::Rejected, Some(format!("held-out RMSE is above {target} m")), None);
    }
    if samples.iter().any(|s| s.reference > MAX_REFERENCE_RATIO * target) {
        let why = format!("every reference sigma must be at most {} m", MAX_REFERENCE_RATIO * target);
        return scored(Outcome::Inconclusive, Some(why), None);
    }
    if let Some(why) = withheld {
        return scored(Outcome::Inconclusive, Some(why), None);
    }
    if upper > target {
        let why = format!("the 95% upper bound on held-out RMSE is above {target} m");
        return scored(Outcome::Inconclusive, Some(why), None);
    }
    if n < CERTIFY_CHECKS {
        scored(Outcome::Provisional, Some(format!("{n} of the {CERTIFY_CHECKS} checks that certify")), None)
    } else {
        scored(Outcome::Certified, None, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: f64 = 0.0254;

    fn samples(n: usize, residual: f64, sigma: f64) -> Vec<Sample> {
        (0..n).map(|group| Sample { residual, sigma, reference: 0.006, group }).collect()
    }

    #[test]
    fn count_decides_between_withheld_provisional_and_certified() {
        assert_eq!(judge(&[], T, None).outcome, Outcome::Inconclusive);
        assert_eq!(judge(&samples(4, 0.004, 0.005), T, None).outcome, Outcome::Inconclusive);
        assert_eq!(judge(&samples(5, 0.004, 0.005), T, None).outcome, Outcome::Provisional);
        assert_eq!(judge(&samples(29, 0.004, 0.005), T, None).outcome, Outcome::Provisional);
        assert_eq!(judge(&samples(30, 0.004, 0.005), T, None).outcome, Outcome::Certified);
    }

    #[test]
    fn bounds_follow_the_chi_square_interval() {
        let v = judge(&samples(5, 0.01, 0.01), T, None);
        let rmse = 0.01f64.hypot(0.006);
        let upper = (0.0001 * 5.0 / 1.145_476_226_061_769 + 0.000036f64).sqrt();
        assert!((v.rmse.unwrap() - rmse).abs() < 1e-12);
        assert!((v.upper.unwrap() - upper).abs() < 1e-10);
    }

    #[test]
    fn correlated_checks_count_once() {
        let mut s = samples(8, 0.004, 0.005);
        for x in &mut s {
            x.group /= 2;
        }
        let v = judge(&s, T, None);
        assert_eq!((v.n, v.outcome), (4, Outcome::Inconclusive));
    }

    #[test]
    fn overconfident_or_inaccurate_groups_are_rejected() {
        let v = judge(&samples(10, 0.02, 0.002), T, None);
        assert_eq!(v.outcome, Outcome::Rejected);
        let k = v.inflate.unwrap();
        assert!((0.002f64 * k).hypot(0.006) >= 0.02 - 1e-9 && k < 9.6, "{k}");
        let v = judge(&samples(10, 0.08, 0.08), T, None);
        assert_eq!((v.outcome, v.inflate), (Outcome::Rejected, None));
        assert_eq!(judge(&samples(5, 0.02, 0.02), T, None).outcome, Outcome::Inconclusive);
    }

    #[test]
    fn weak_references_withhold_a_pass_only() {
        let mut s = samples(10, 0.002, 0.005);
        s[0].reference = 0.0127;
        assert!(judge(&s, T, None).passes());
        assert!(!judge(&s, T, Some("tier".into())).passes());
        s[0].reference = 0.0128;
        assert_eq!(judge(&s, T, None).outcome, Outcome::Inconclusive);
        let mut s = samples(10, 0.2, 0.2);
        s[0].reference = 0.02;
        assert_eq!(judge(&s, T, Some("tier".into())).outcome, Outcome::Rejected);
    }

    #[test]
    fn invalid_samples_never_pass() {
        for bad in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
            let mut s = samples(10, 0.002, 0.005);
            s[3].sigma = bad;
            assert!(!judge(&s, T, None).passes());
        }
    }
}
