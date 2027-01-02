//! Signed plausibility check of the camera path inside one continuous take.
//!
//! Repeated structure, such as the rings of a tunnel lining, lets a solve slip
//! by whole periods with no reprojection error. The slip shows in the path: the
//! camera runs backward for a step or two and then resumes its travel. A real
//! turn differs because the new direction lasts.

mod report;
#[cfg(test)]
mod tests;

pub(crate) use report::screen;

use super::{scale3, V3};
use crate::geom::{add, dot, norm, sub, unit};

/// Fewest cameras that can show two separate folds.
pub(crate) const MIN_CAMERAS: usize = 6;
/// Steps on each side that set the local speed.
const WINDOW: usize = 3;
/// A step counts as travel above this share of the local speed.
const MIN_TRAVEL: f64 = 0.5;
/// Slow stretches are measured against at least this share of the take's speed.
const SLOW_FLOOR: f64 = 0.5;
/// A step reverses the leg when it points more than 120 degrees away.
const REVERSAL_COS: f64 = -0.5;
/// Longest interior leg, in moving steps, that counts as a fold.
const MAX_FOLD_STEPS: usize = 2;
/// Folds in one take that make the path implausible.
const BLOCKING_FOLDS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Verdict {
    Unknown,
    Plausible,
    Suspect,
    Folded,
}

impl Verdict {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Verdict::Unknown => "unknown",
            Verdict::Plausible => "plausible",
            Verdict::Suspect => "suspect",
            Verdict::Folded => "folded",
        }
    }
}

/// A short leg that runs against the travel around it. Indices refer to the
/// cameras given to [`check`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Fold {
    pub from: usize,
    pub to: usize,
    /// Length of the leg in units of the local step.
    pub extent: f64,
    /// True at either end of the take, where only one side is observed.
    pub at_end: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PathCheck {
    pub verdict: Verdict,
    pub reversals: usize,
    pub folds: Vec<Fold>,
}

struct Step {
    dir: V3,
    /// Travel in units of the local step.
    size: f64,
}

struct Leg {
    steps: Vec<usize>,
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

/// Check cameras given in time order. `times` must increase strictly. Motion
/// shorter than `noise`, in path units, is ignored.
pub(crate) fn check(centers: &[V3], times: &[f64], noise: f64) -> PathCheck {
    let unknown = PathCheck { verdict: Verdict::Unknown, reversals: 0, folds: vec![] };
    if centers.len() < MIN_CAMERAS || times.len() != centers.len() {
        return unknown;
    }
    let Some(steps) = moving_steps(centers, times, noise) else { return unknown };
    let legs = split_legs(&steps);
    let folds = find_folds(&legs, &steps);
    PathCheck { verdict: verdict(&folds), reversals: legs.len().saturating_sub(1), folds }
}

/// Steps long enough to carry a direction; `None` marks the rest.
fn moving_steps(centers: &[V3], times: &[f64], noise: f64) -> Option<Vec<Option<Step>>> {
    let moves: Vec<V3> = centers.windows(2).map(|w| sub(&w[1], &w[0])).collect();
    let spans: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
    let lengths: Vec<f64> = moves.iter().map(norm).collect();
    let speeds: Vec<f64> = lengths.iter().zip(&spans).map(|(l, t)| l / t).collect();
    if spans.iter().any(|t| t.is_nan() || *t <= 0.0) || speeds.iter().any(|s| !s.is_finite()) {
        return None;
    }
    let interval = median(&mut spans.clone());
    let typical = median(&mut speeds.clone());
    let mut window = Vec::with_capacity(2 * WINDOW + 1);
    let steps = (0..moves.len())
        .map(|i| {
            window.clear();
            window.extend_from_slice(&speeds[i.saturating_sub(WINDOW)..(i + WINDOW + 1).min(speeds.len())]);
            let local = median(&mut window).max(SLOW_FLOOR * typical) * interval;
            // A brief interval cannot inflate jitter and a long gap cannot
            // inflate slow drift.
            let travel = lengths[i] * interval / spans[i].max(interval);
            let moving = travel > 0.0 && travel >= noise && travel >= MIN_TRAVEL * local;
            moving.then(|| Step { dir: scale3(&moves[i], 1.0 / lengths[i]), size: travel / local })
        })
        .collect();
    Some(steps)
}

fn heading(leg: &Leg, steps: &[Option<Step>]) -> V3 {
    let sum = leg.steps.iter().rev().take(2).filter_map(|&i| steps[i].as_ref());
    unit(&sum.fold([0.0; 3], |acc, s| add(&acc, &s.dir, 1.0)))
}

fn split_legs(steps: &[Option<Step>]) -> Vec<Leg> {
    let mut legs: Vec<Leg> = vec![];
    for (i, step) in steps.iter().enumerate() {
        let Some(step) = step else { continue };
        match legs.last_mut() {
            Some(leg) if dot(&step.dir, &heading(leg, steps)) >= REVERSAL_COS => leg.steps.push(i),
            _ => legs.push(Leg { steps: vec![i] }),
        }
    }
    legs
}

fn find_folds(legs: &[Leg], steps: &[Option<Step>]) -> Vec<Fold> {
    if legs.len() < 2 {
        return vec![];
    }
    let last = legs.len() - 1;
    legs.iter()
        .enumerate()
        .filter_map(|(k, leg)| {
            let at_end = k == 0 || k == last;
            // An end leg may be the start of a real turn, so only one step counts.
            let limit = if at_end { 1 } else { MAX_FOLD_STEPS };
            if leg.steps.len() > limit {
                return None;
            }
            let extent = leg.steps.iter().filter_map(|&i| steps[i].as_ref()).map(|s| s.size).sum();
            Some(Fold { from: *leg.steps.first()?, to: leg.steps.last()? + 1, extent, at_end })
        })
        .collect()
}

fn verdict(folds: &[Fold]) -> Verdict {
    if folds.is_empty() {
        Verdict::Plausible
    } else if folds.len() >= BLOCKING_FOLDS && folds.iter().any(|f| !f.at_end) {
        Verdict::Folded
    } else {
        Verdict::Suspect
    }
}
