//! Decide whether the images, a prior, or neither determine a focal length.
use super::fit::*;
use super::selection::Subject;
use super::{FocalPrior, LensCalibration, Verdict, FOCAL_SIGMA_LIMIT};
use crate::ba::schur::{posterior_sigma, LensCovariance};
use crate::ba::BaProblem;
use crate::scheduler::prelude::*;

/// Smallest 90th-percentile triangulation angle, in degrees.
pub(super) const MIN_PARALLAX_DEG: f64 = 3.0;
const MIN_SPLIT_VIEWS: usize = 8;
const MIN_HALF_SUPPORT: usize = 20;
/// A fit this many combined sigmas from its prior contradicts it.
const PRIOR_CONFLICT: f64 = 3.0;

/// Focal sigma with unreleased centre and k1 terms marginalized under their
/// nominal priors, inflated by the cluster design effect.
pub(super) fn marginal_sigma(s: &Subject, p: &BaProblem, cov: &LensCovariance) -> f64 {
    let mut q = p.clone();
    let mut free = p.lenses[s.lens].free;
    free[..4].fill(true);
    q.lenses[s.lens] = bounded_lens(&s.ph, p.lenses[s.lens].p, free, s.noise_var, None);
    match posterior_sigma(&q, s.lens, HUBER) {
        Some(sigma) if sigma[0].is_finite() => (sigma[0] * cov.design(0)).max(cov.robust[0]),
        _ => f64::INFINITY,
    }
}

/// Refit the focal length on some of the cameras, keeping every camera of other lenses.
fn half_fit(s: &Subject, p: &BaProblem, dropped: &[usize]) -> Option<(f64, f64)> {
    let cams: Vec<usize> = (0..p.cameras.len()).filter(|c| !dropped.contains(c)).collect();
    let mut q = camera_subset(p, &cams);
    if per_camera(&q).iter().any(|&n| n < MIN_HALF_SUPPORT) {
        return None;
    }
    let mut free = q.lenses[s.lens].free;
    free[0] = true;
    q.lenses[s.lens] = bounded_lens(&s.ph, q.lenses[s.lens].p, free, s.noise_var, None);
    fit(&mut q, 30);
    settle(&mut q, 3);
    let c = s.covariance(&q, &clusters(&q, &s.ph))?;
    Some((q.lenses[s.lens].p[0], c.robust[0]))
}

fn excess(d: f64, var: f64) -> f64 {
    (d * d - var).max(0.0).sqrt()
}

/// Disagreement beyond what covariance explains. Halves that differ reveal
/// zoom or drift in time. Halves that both leave the full fit in one direction
/// reveal a joint solution that neither part of the capture supports.
pub(super) fn split_half(s: &Subject, p: &BaProblem, c: &mut LensCalibration) {
    let own: Vec<usize> = (0..p.cameras.len()).filter(|&i| p.cameras[i].lens == s.lens).collect();
    if own.len() < MIN_SPLIT_VIEWS {
        return;
    }
    let (first, second) = own.split_at(own.len() / 2);
    let fits: Vec<Option<(f64, f64)>> = [second, first].par_iter().map(|d| half_fit(s, p, d)).collect();
    let (Some(a), Some(b)) = (fits[0], fits[1]) else { return };
    let full = p.lenses[s.lens].p[0];
    let (da, db) = ((a.0 / full).ln(), (b.0 / full).ln());
    let var = a.1 * a.1 + b.1 * b.1;
    c.split_half_focal_px = Some([a.0, b.0]);
    c.parts.split_half = 0.5 * excess(da - db, var);
    c.parts.half_to_full = excess(0.5 * (da + db), 0.25 * var);
}

/// Why the images alone do not determine the focal length.
pub(super) fn objections(s: &Subject, p: &BaProblem, c: &mut LensCalibration) -> Vec<String> {
    c.focal_sigma_rel = c.parts.total();
    let mut reasons = Vec::new();
    if !c.focal_sigma_rel.is_finite() {
        reasons.push("focal covariance cannot be estimated".to_string());
    } else if c.focal_sigma_rel > FOCAL_SIGMA_LIMIT {
        reasons.push(format!(
            "focal sigma {:.1}% exceeds {:.0}%",
            100.0 * c.focal_sigma_rel,
            100.0 * FOCAL_SIGMA_LIMIT
        ));
    }
    if s.ph.at_bound(&s.ph.encode(&p.lenses[s.lens].p), 0) {
        reasons.push("focal length at the admissible bound".into());
    }
    if c.parallax_deg < MIN_PARALLAX_DEG {
        reasons.push(format!("insufficient parallax (p90 {:.1}°)", c.parallax_deg));
    }
    reasons
}

/// Combine image evidence gathered without the prior with the prior itself.
pub(super) fn decide(c: &mut LensCalibration, mut reasons: Vec<String>, prior: Option<FocalPrior>) {
    c.prior = prior;
    let image = c.focal_sigma_rel;
    let Some(prior) = prior else {
        c.verdict = if reasons.is_empty() { Verdict::Observed } else { Verdict::Unobservable };
        c.reasons = reasons;
        return;
    };
    let combined = 1.0 / (1.0 / prior.sigma_rel.powi(2) + 1.0 / image.powi(2)).sqrt();
    let gap = (c.focal_px / prior.focal_px).ln().abs();
    if reasons.is_empty() {
        if gap > PRIOR_CONFLICT * image.hypot(prior.sigma_rel) {
            reasons.push(format!(
                "images give focal {:.0} px, which contradicts the prior {:.0} px",
                c.focal_px, prior.focal_px
            ));
            c.verdict = Verdict::Unobservable;
        } else {
            c.verdict = Verdict::Observed;
            c.focal_sigma_rel = combined;
        }
    } else if prior.sigma_rel <= FOCAL_SIGMA_LIMIT {
        c.verdict = Verdict::PriorDominated;
        c.focal_sigma_rel = combined;
    } else {
        reasons.push(format!(
            "prior sigma {:.1}% exceeds {:.0}%",
            100.0 * prior.sigma_rel,
            100.0 * FOCAL_SIGMA_LIMIT
        ));
        c.verdict = Verdict::Unobservable;
    }
    c.reasons = reasons;
}
