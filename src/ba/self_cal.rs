//! Self-calibration of unknown lenses inside physical bounds.
//!
//! SfM grows one reconstruction per focal seed and compares them on held-out
//! tracks. Bundle adjustment then releases only the terms the evidence
//! supports and publishes, per lens, whether the focal length is determined.
mod drift;
mod fit;
mod hypotheses;
mod report;
mod selection;
#[cfg(test)]
mod tests;
mod verdict;

use crate::auto_types::{IngestedPacket, SparseModel};
use crate::ba::physical_lens::PhysicalLens;
use crate::ba::{BaLens, BaProblem, LensCovariance, RobustLoss};
use fit::*;
pub(crate) use hypotheses::{compare, compare_starts, focal_seeds, hold_out, Grown, RawTrack};
pub use report::{FocalHypothesis, FocalPrior, LensCalibration, SigmaParts, Verdict};
use selection::{select, Subject};

/// Largest relative focal sigma accepted as determined.
pub const FOCAL_SIGMA_LIMIT: f64 = 0.05;
const MAX_TRACKS: usize = 12000;
const MIN_VIEWS: usize = 3;
const MIN_DISTORTION_VIEWS: usize = 6;
/// Pull toward the seed while a hypothesis grows, in log focal length.
const SEED_SIGMA: f64 = 0.25;

impl LensCalibration {
    /// Evidence gathered before the verdict. It blocks until judged.
    pub(crate) fn pending(lens: usize, ph: &PhysicalLens, f: f64, prior: Option<FocalPrior>) -> Self {
        Self {
            lens,
            width: ph.width,
            height: ph.height,
            model: "pending".into(),
            focal_px: f,
            focal_sigma_rel: f64::INFINITY,
            prior,
            verdict: Verdict::Unobservable,
            reasons: vec!["bundle adjustment did not finish".into()],
            ..Default::default()
        }
    }
}

/// Record the evidence per lens in the capture diagnostics.
pub(crate) fn publish(model: &SparseModel, diagnostics: &mut crate::json::Value) {
    if !model.calibration.is_empty() {
        let list: Vec<crate::json::Value> = model.calibration.iter().map(LensCalibration::json).collect();
        diagnostics["calibration"] = crate::json::Value::Array(list);
    }
}

/// Carry each verdict to the lens groups of the recorded evidence. A lens
/// that was split per frame gives its verdict to every part.
pub(crate) fn export(packet: &IngestedPacket, model: &mut SparseModel) {
    if model.calibration.is_empty() {
        return;
    }
    let groups = crate::sfm::lens_groups(packet);
    let mut out: Vec<crate::auto_types::evidence::LensCalibration> = Vec::new();
    for cam in &model.evidence.cameras {
        if out.iter().any(|c| c.lens == cam.lens) {
            continue;
        }
        let group = groups.get(cam.frame_idx);
        if let Some(c) = model.calibration.iter().find(|c| Some(&c.lens) == group) {
            out.push(c.exported(cam.lens));
        }
    }
    model.evidence.calibration = out;
}

/// The supplied prior, which describes a single lens.
pub(crate) fn prior_of(packet: &IngestedPacket) -> crate::error::Result<Option<FocalPrior>> {
    let Some(prior) = packet.focal_prior else { return Ok(None) };
    if packet.intrinsics.is_some() {
        return Err("focal prior: give either a focal prior or intrinsics".into());
    }
    if crate::sfm::lens_groups(packet).iter().any(|&g| g > 0) {
        return Err("focal prior: all frames must share one image size".into());
    }
    if let Some(f) = packet.frames.first() {
        let [lo, hi] = PhysicalLens::new(f.width as f64, f.height as f64).focal_range();
        if !(lo..=hi).contains(&prior.focal_px) {
            return Err(crate::Error::InvalidInput(format!(
                "focal prior: {} px is outside {lo:.0} to {hi:.0} px for {}x{} frames",
                prior.focal_px, f.width, f.height
            )));
        }
    }
    Ok(Some(prior))
}

/// Give cameras that texture matching could not solve the supplied prior,
/// which is then all that supports their focal length.
pub(crate) fn hold_prior(packet: &IngestedPacket, model: &mut SparseModel) {
    let (Some(prior), Some(f)) = (packet.focal_prior, packet.frames.first()) else { return };
    for pose in &mut model.poses {
        pose.focal = prior.focal_px;
    }
    let ph = PhysicalLens::new(f.width as f64, f.height as f64);
    let mut c = LensCalibration::pending(0, &ph, prior.focal_px, Some(prior));
    (c.parts.formal, c.parts.robust) = (f64::INFINITY, f64::INFINITY);
    verdict::decide(&mut c, vec!["no matched surface detail".into()], Some(prior));
    c.model = if c.observable() { "f(prior)" } else { "fixed(unobservable)" }.into();
    model.calibration = vec![c];
}

/// Lens used while SfM grows: focal length near its seed and, with enough
/// views, k1. Centre and higher terms wait for the evidence in [`calibrate`].
pub(crate) fn growth_lens(
    p: [f64; 7],
    (w, h): (f64, f64),
    views: usize,
    seed: f64,
    huber_px: f64,
    prior: Option<FocalPrior>,
) -> BaLens {
    let ph = PhysicalLens::new(w, h);
    let mut free = [false; 7];
    free[0] = views >= MIN_VIEWS;
    free[3] = views >= MIN_DISTORTION_VIEWS;
    let noise_var = (0.5 * huber_px).max(0.5).powi(2);
    let hold = prior.unwrap_or(FocalPrior { focal_px: seed, sigma_rel: SEED_SIGMA });
    let mut l = bounded_lens(&ph, ph.admit(&p), free, noise_var, Some(hold));
    if !free[3] {
        l.p[3] = 0.0;
    }
    l
}

fn views_of(p: &BaProblem, lens: usize) -> usize {
    p.cameras.iter().filter(|c| c.lens == lens).count()
}

/// Lens setup for one bundle adjustment of an uncalibrated capture.
pub(super) struct Session {
    lenses: Vec<(usize, PhysicalLens)>,
    prior: Option<FocalPrior>,
}

impl Session {
    /// `None` when the caller supplied intrinsics.
    pub fn new(packet: &IngestedPacket, groups: &[(usize, usize)]) -> crate::error::Result<Option<Self>> {
        let prior = prior_of(packet)?;
        if packet.intrinsics.is_some() {
            return Ok(None);
        }
        let ids = crate::sfm::lens_groups(packet);
        let mut lenses = Vec::with_capacity(groups.len());
        for &(g, _) in groups {
            let frame = ids.iter().position(|&i| i == g).and_then(|i| packet.frames.get(i));
            let frame = frame.filter(|f| f.width > 0 && f.height > 0).ok_or("lens has no image size")?;
            lenses.push((g, PhysicalLens::new(frame.width as f64, frame.height as f64)));
        }
        Ok(Some(Self { lenses, prior }))
    }

    /// Bound every lens before outlier removal. k1 stays free so that
    /// distorted corners survive the gate.
    pub fn prepare(&self, p: &mut BaProblem) {
        for (i, (_, ph)) in self.lenses.iter().enumerate() {
            let mut free = [false; 7];
            if views_of(p, i) >= MIN_VIEWS {
                free[0] = true;
                free[3] = true;
            }
            let mut q = ph.encode(&ph.admit(&p.lenses[i].p));
            for k in [1, 2, 4, 5, 6] {
                q[k] = 0.0;
            }
            if !free[3] {
                q[3] = 0.0;
            }
            p.lenses[i] = bounded_lens(ph, ph.decode(&q), free, 1.0, self.prior);
        }
    }

    /// Select each lens model, judge its focal length and record the evidence.
    pub fn calibrate(&self, p: &mut BaProblem, model: &mut SparseModel) {
        let mut work = factorable(sample(p, MAX_TRACKS));
        let thinned = work.cameras.len() != p.cameras.len();
        for (i, (_, ph)) in self.lenses.iter().enumerate() {
            let f = ph.clamp_focal(work.lenses[i].p[0]);
            let free = if views_of(&work, i) >= MIN_VIEWS { ONLY_FOCAL } else { [false; 7] };
            work.lenses[i] = bounded_lens(ph, ph.pinhole(f), free, 1.0, None);
        }
        fit_with(&mut work, 15, RobustLoss::Huber(3.0));
        fit(&mut work, 30);
        settle(&mut work, 4);
        let noise_var = noise_var(&work);
        let mut out = Vec::new();
        for (i, &(g, ph)) in self.lenses.iter().enumerate() {
            let earlier = model.calibration.iter().find(|c| c.lens == g);
            let mut c = LensCalibration::pending(g, &ph, work.lenses[i].p[0], self.prior);
            if let Some(e) = earlier {
                c.hypotheses = e.hypotheses.clone();
                c.parts.hypotheses = e.parts.hypotheses;
            }
            let subject = Subject { lens: i, ph, noise_var, prior: None };
            work = calibrate_lens(subject, work, self.prior, &mut c);
            out.push(c);
        }
        if !thinned {
            p.cameras = work.cameras;
        }
        p.lenses = work.lenses;
        retriangulate(p);
        fit(p, 20);
        model.calibration = out;
    }

    /// Record the published focal lengths.
    pub fn finish(&self, p: &BaProblem, model: &mut SparseModel) {
        let per_frame = p.lenses.len() != self.lenses.len();
        for (i, c) in model.calibration.iter_mut().enumerate() {
            if per_frame {
                let mut f: Vec<f64> = p.lenses.iter().map(|l| l.p[0]).collect();
                c.focal_px = quantile(&mut f, 0.5);
                if !c.model.ends_with("+per-frame") {
                    c.model.push_str("+per-frame");
                }
            } else if let Some(l) = p.lenses.get(i) {
                c.focal_px = l.p[0];
            }
            model.notes.push(c.summary());
        }
    }
}

fn hold(s: &Subject, mut work: BaProblem, f: f64) -> BaProblem {
    let f = s.ph.clamp_focal(f);
    if (f / work.lenses[s.lens].p[0] - 1.0).abs() > 1e-9 {
        refocus(&mut work, s.lens, f);
    }
    work.lenses[s.lens] = bounded_lens(&s.ph, s.ph.pinhole(f), [false; 7], s.noise_var, None);
    fit(&mut work, 20);
    work
}

fn measure(s: &Subject, work: &BaProblem, cov: Option<&LensCovariance>, c: &mut LensCalibration) {
    c.focal_px = work.lenses[s.lens].p[0];
    (c.parallax_median_deg, c.parallax_deg) = parallax(work, s.lens);
    (c.parts.formal, c.parts.robust) = match cov {
        Some(cov) => (cov.formal[0], verdict::marginal_sigma(s, work, cov)),
        None => (f64::INFINITY, f64::INFINITY),
    };
}

/// Judge one lens on image evidence alone, then apply any prior.
fn calibrate_lens(
    s: Subject,
    work: BaProblem,
    prior: Option<FocalPrior>,
    c: &mut LensCalibration,
) -> BaProblem {
    let cluster = clusters(&work, &s.ph);
    let enough = views_of(&work, s.lens) >= MIN_VIEWS;
    let cov = if enough { s.covariance(&work, &cluster) } else { None };
    measure(&s, &work, cov.as_ref(), c);
    c.model = "f".into();
    let mut work = work;
    let mut reasons =
        if enough { verdict::objections(&s, &work, c) } else { vec!["fewer than three views".into()] };
    if !enough {
        c.focal_sigma_rel = f64::INFINITY;
    }
    if let (true, Some(cov)) = (reasons.is_empty(), cov) {
        let chosen = select(s, work, cov, &cluster);
        work = chosen.work;
        c.model = chosen.model;
        settle(&mut work, 3);
        measure(&s, &work, Some(&chosen.cov), c);
        verdict::split_half(&s, &work, c);
        reasons = verdict::objections(&s, &work, c);
    } else if cov.is_some() {
        verdict::split_half(&s, &work, c);
        reasons = verdict::objections(&s, &work, c);
    }
    verdict::decide(c, reasons, prior);
    let f = work.lenses[s.lens].p[0];
    match (c.verdict, prior) {
        (Verdict::Observed, _) => {
            let l = &work.lenses[s.lens];
            work.lenses[s.lens] = Subject { prior, ..s }.make(l.p, l.free);
            work
        }
        (Verdict::PriorDominated, Some(prior)) => {
            // Weak image evidence may move the estimate only as far as its
            // honest sigma allows.
            c.model = "f(prior)".into();
            let (a, b) = (1.0 / c.parts.total().powi(2), 1.0 / prior.sigma_rel.powi(2));
            let a = if c.parallax_deg < verdict::MIN_PARALLAX_DEG || !a.is_finite() { 0.0 } else { a };
            c.focal_sigma_rel = 1.0 / (a + b).sqrt();
            let fused = ((a * f.ln() + b * prior.focal_px.ln()) / (a + b)).exp();
            hold(&s, work, fused)
        }
        _ => {
            c.model = "fixed(unobservable)".into();
            hold(&s, work, f)
        }
    }
}
