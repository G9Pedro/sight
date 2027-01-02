//! Registers a camera solve to site control by a weighted similarity transform.
//!
//! Control points, planes, scale bars, plumb lines and horizon picks are addressed by image pixels.
//! Each carries a required sigma and group. Items that cannot be used or disagree with the rest are
//! reported, and every group is held out in turn to check the fit and size its uncertainty.
mod apply;
mod evidence;
mod factor;
mod fit;
mod holdout;
mod init;
mod input;
mod joint;
mod lean;
mod math;
mod model;
mod observe;
mod read;
mod report;
mod robust;
mod score;
mod search;
#[cfg(test)]
mod tests;

pub use apply::{register_file, REGISTRATION_FILE};
pub(crate) use apply::{summarize, Stage};
pub use evidence::{Ignored, Rejection};
pub use holdout::GroupCheck;
pub use input::{Control, ControlItem, Evidence, FrameRef, Kind, Observation, Pick, Placement, Settings};
pub(crate) use joint::triangulate;
pub use joint::{
    register_joint, register_joint_file, Joint, JointOptions, LensReport, Summary, Tie, TiedModel, Verdict,
};
pub use math::Similarity;
pub use model::{CameraModel, Lens, Space, View};
pub use score::Score;

use crate::geom::{add, V3};

use evidence::{Gathered, Item};
use factor::{Factor, Frame, Seen};
use fit::{evaluate, system, undetermined, Setup, Spectrum};
use init::Anchor;
use math::{dist, mean, median, rms, var_along};
use robust::{clean, explains_better, Cleaned, Policy};

/// Normalized held-out RMS above which the stated sigmas are called into question.
const MAX_NORMALIZED_RMS: f64 = 2.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Absolute,
    Relative,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Residual {
    pub control: String,
    pub kind: Kind,
    pub score: Score,
    /// Score against a fit without this item's whole group.
    pub held_out: Option<Score>,
    pub used: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Depth {
    pub parallax_deg: f64,
    /// Mean viewing direction, range and sigma of free depth, when control points were located.
    pub along: Option<(V3, f64, f64)>,
}

#[derive(Clone, Debug)]
pub struct Registration {
    pub mode: Mode,
    pub transform: Similarity,
    pub sigma_h: f64,
    pub sigma_v: f64,
    pub scale_sigma: f64,
    pub rotation_sigma: Option<f64>,
    pub points: usize,
    pub inflation: f64,
    pub pivot: V3,
    /// 7x7 covariance of [tx, ty, tz, rx, ry, rz, log scale] about `pivot`. Absent when part of the
    /// transform was assumed.
    pub covariance: Option<Vec<f64>>,
    pub assumed: Vec<&'static str>,
    pub residuals: Vec<Residual>,
    pub groups: Vec<GroupCheck>,
    pub rejected: Vec<Rejection>,
    pub ignored: Vec<Ignored>,
    pub depth: Depth,
    pub review: bool,
    pub cautions: Vec<String>,
    /// Where the fit puts each control point it used.
    pub placed: Vec<(String, V3)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub reason: String,
    pub rejected: Vec<Rejection>,
    pub ignored: Vec<Ignored>,
}

/// Fits the transform from the solve frame of `model` into the site frame of `control`.
pub fn register(model: &CameraModel, control: &Control) -> Result<Registration, Refusal> {
    if let (Some(a), Some(b)) = (&model.capture, &control.capture) {
        if a != b {
            let reason = format!("control is for capture {b}, the model for {a}");
            return Err(Refusal { reason, rejected: vec![], ignored: vec![] });
        }
    }
    if model.capture.is_none() && control.capture.is_none() {
        let mut named =
            control.items.iter().flat_map(|i| i.evidence.picks()).filter_map(|p| p.capture.as_ref());
        if let Some(first) = named.next() {
            if let Some(other) = named.find(|c| *c != first) {
                let reason = format!("picks come from captures {first} and {other}; name one in `capture`");
                return Err(Refusal { reason, rejected: vec![], ignored: vec![] });
            }
        }
    }
    let g = evidence::gather(model, control);
    if model.views.is_empty() {
        return Err(Refusal { reason: "no solved cameras".into(), rejected: g.rejected, ignored: g.ignored });
    }
    let s = &control.settings;
    let anchor = Anchor {
        focus: g.focus,
        target: s.placement.at.unwrap_or_else(|| init::target(&g.items)),
        turn: -s.placement.heading_deg.to_radians(),
    };
    let mut cautions = vec![];
    let chosen = match absolute(model, control, &g, &anchor) {
        Ok(a) => Ok((Mode::Absolute, a)),
        Err(why) if control.relative_only => match relative(model, control, &g, &anchor) {
            Ok(a) => {
                cautions.push(format!("registered without absolute placement: {why}"));
                Ok((Mode::Relative, a))
            }
            Err(also) => Err(format!("{why}; {also}")),
        },
        Err(why) => Err(why),
    };
    match chosen {
        Ok((mode, attempt)) => Ok(finish(g, control, mode, attempt, cautions)),
        Err(reason) => {
            let reason = match g.rejected.first() {
                Some(r) => format!(
                    "{reason} ({} item(s) unusable, such as {}: {})",
                    g.rejected.len(),
                    r.control,
                    r.reason
                ),
                None => reason,
            };
            Err(Refusal { reason, rejected: g.rejected, ignored: g.ignored })
        }
    }
}

struct Attempt {
    cleaned: Cleaned,
    unusable: Vec<usize>,
}

fn count(items: &[Item], used: &[usize], kind: Kind) -> usize {
    used.iter().filter(|&&i| items[i].kind == kind).count()
}

fn frame_at(g: &Gathered, t: &Similarity) -> Frame {
    let mut pts: Vec<V3> = g.items.iter().flat_map(|i| i.factor.probes(t)).collect();
    if pts.is_empty() {
        pts.push(t.apply(&g.focus));
    }
    let pivot = mean(&pts);
    let extent = rms(pts.iter().map(|p| dist(p, &pivot)));
    Frame { pivot, extent: extent.max(1.), focus: g.focus }
}

fn attempt(g: &Gathered, start: Similarity, hold: bool, policy: &Policy) -> Result<Attempt, String> {
    let setup = Setup { frame: frame_at(g, &start), hold };
    let (used, unusable): (Vec<usize>, Vec<usize>) =
        (0..g.items.len()).partition(|&i| evaluate(&g.items[i], &start, &setup.frame).is_some());
    let n = count(&g.items, &used, policy.kind);
    if n < policy.keep {
        return Err(format!("{n} usable {} item(s), {} needed", policy.kind.as_str(), policy.keep));
    }
    if !hold {
        let spectrum = Spectrum::new(&system(&g.items, &used, &start, &setup.frame).h, setup.frame.extent);
        if spectrum.rank() < math::DOF {
            return Err(undetermined(&spectrum));
        }
    }
    Ok(Attempt { cleaned: clean(&g.items, &used, start, &setup, policy)?, unusable })
}

fn absolute(
    model: &CameraModel,
    control: &Control,
    g: &Gathered,
    anchor: &Anchor,
) -> Result<Attempt, String> {
    let s = &control.settings;
    let n = g.items.iter().filter(|i| i.kind == Kind::Point).count();
    if n < s.min_control_points {
        return Err(format!("{n} usable control points, {} needed", s.min_control_points));
    }
    let policy = Policy { limit: s.outlier_sigma, kind: Kind::Point, keep: s.min_control_points };
    let mut best: Option<Attempt> = None;
    let mut failure = None;
    for start in init::absolute_starts(model, &g.items, anchor) {
        match attempt(g, start, false, &policy) {
            Ok(a) => {
                if best
                    .as_ref()
                    .is_none_or(|b| explains_better(&g.items, &a.cleaned.fit, &b.cleaned.fit, policy.limit))
                {
                    best = Some(a);
                }
            }
            Err(e) => {
                failure.get_or_insert(e);
            }
        }
    }
    best.ok_or_else(|| failure.unwrap_or_else(|| "control gives no starting alignment".into()))
}

fn relative(
    model: &CameraModel,
    control: &Control,
    g: &Gathered,
    anchor: &Anchor,
) -> Result<Attempt, String> {
    let s = &control.settings;
    let n = g.items.iter().filter(|i| i.kind == Kind::ScaleBar).count();
    if n < s.min_scale_bars {
        return Err(format!("{n} usable scale bars, {} needed for relative output", s.min_scale_bars));
    }
    let policy = Policy { limit: s.outlier_sigma, kind: Kind::ScaleBar, keep: s.min_scale_bars };
    let start =
        init::relative_start(model, &g.items, anchor).ok_or("scale bars give no starting alignment")?;
    attempt(g, start, true, &policy)
}

fn depth(g: &Gathered, used: &[usize], t: &Similarity) -> Depth {
    let seen: Vec<(V3, f64, f64)> = used
        .iter()
        .filter_map(|&i| match &g.items[i].factor {
            Factor::Point { seen: Seen::At { point, dir, range }, .. } => {
                Some((t.direction(dir), range * t.scale, var_along(&point.cov, dir).sqrt() * t.scale))
            }
            _ => None,
        })
        .collect();
    let sum = seen.iter().fold([0.; 3], |a, s| add(&a, &s.0, 1.));
    let along = math::direction(&sum).and_then(|d| {
        let (range, sigma) =
            (median(seen.iter().map(|s| s.1).collect()), median(seen.iter().map(|s| s.2).collect()));
        (range > 0. && sigma > 0.).then_some((d, range, sigma))
    });
    Depth { parallax_deg: g.parallax_deg, along }
}

fn finish(g: Gathered, control: &Control, mode: Mode, a: Attempt, mut cautions: Vec<String>) -> Registration {
    let Cleaned { fit, mut dropped, kept } = a.cleaned;
    let s = &control.settings;
    let mut review = mode == Mode::Relative;
    let assumed = fit.spectrum.open();
    let fallback = (!assumed.is_empty()).then(|| s.placement.sigma_m.unwrap_or(fit.setup.frame.extent));
    if let Some(sigma) = fallback {
        let source =
            if s.placement.sigma_m.is_some() { "given" } else { "taken as the extent of the evidence" };
        cautions.push(format!(
            "relative placement: {} assumed; placement sigma {sigma:.3} m {source}",
            assumed.join(", ")
        ));
    }
    let held = holdout::hold_out(&g.items, &fit);
    let u = holdout::uncertainty(&g.items, &fit, &held, fallback);

    let mut residuals = vec![];
    let mut placed = vec![];
    for (k, &i) in fit.used.iter().enumerate() {
        let item = &g.items[i];
        residuals.push(Residual {
            control: item.id.clone(),
            kind: item.kind,
            score: fit.in_sample(k),
            held_out: held.scores.get(&i).copied(),
            used: true,
        });
        if let Factor::Point { seen: Seen::At { point, .. }, .. } = &item.factor {
            placed.push((item.id.clone(), fit.t.apply(&point.at)));
        }
    }
    let depth = depth(&g, &fit.used, &fit.t);
    let mut rejected = g.rejected;
    let reject = |i: usize, code, why: String| {
        Rejection::of(&g.items[i].id, g.items[i].kind, &g.items[i].group, code, why)
    };
    for &i in &a.unusable {
        rejected.push(reject(
            i,
            "unusable",
            "its rays cannot be compared with the control from this alignment".into(),
        ));
    }
    dropped.sort_by_key(|d| d.0);
    if !dropped.is_empty() {
        cautions.push(format!("{} control item(s) rejected as outliers", dropped.len()));
    }
    for (i, why) in dropped {
        let item = &g.items[i];
        if let Some(score) = fit.outside(item) {
            residuals.push(Residual {
                control: item.id.clone(),
                kind: item.kind,
                score,
                held_out: None,
                used: false,
            });
        }
        rejected.push(reject(i, "outlier", why));
    }

    let mut flag = |text: String| {
        review = true;
        cautions.push(text);
    };
    kept.into_iter().for_each(&mut flag);
    if !fit.converged {
        flag("the fit stopped before converging".into());
    }
    if fit.dof == 0 {
        flag("control leaves no redundancy to check the fit".into());
    } else if held.squares.is_empty() {
        flag("no group could be held out to check the fit".into());
    }
    if u.inflation > MAX_NORMALIZED_RMS {
        flag(format!("misses are {:.1} times their stated sigma", u.inflation));
    }
    if g.parallax_deg < s.min_parallax_deg {
        flag(format!(
            "{:.1} degrees of parallax is below {}: depth and its sigma may be optimistic",
            g.parallax_deg, s.min_parallax_deg
        ));
    }
    let kind = if mode == Mode::Absolute { Kind::Point } else { Kind::ScaleBar };
    Registration {
        mode,
        transform: fit.t,
        sigma_h: u.h,
        sigma_v: u.v,
        scale_sigma: u.scale,
        rotation_sigma: u.rotation,
        points: count(&g.items, &fit.used, kind),
        inflation: u.inflation,
        pivot: fit.setup.frame.pivot,
        covariance: assumed.is_empty().then(|| u.cov.to_vec()),
        assumed,
        residuals,
        groups: held.checks,
        rejected,
        ignored: g.ignored,
        depth,
        review,
        cautions,
        placed,
    }
}
