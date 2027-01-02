//! Refits without each group in turn and sizes the uncertainty from what that shows.
use super::evidence::Item;
use super::fit::Fit;
use super::math::*;
use super::robust::{groups, pooled};
use super::score::{dot7, Score};
use crate::geom::V3;
use crate::scheduler::striped_map;
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub struct GroupCheck {
    pub group: String,
    pub items: Vec<String>,
    /// RMS miss of the group's items and its normalized size, or why the group could not be left out.
    pub outcome: Result<(f64, f64), String>,
}

pub(super) struct Held {
    pub scores: HashMap<usize, Score>,
    pub checks: Vec<GroupCheck>,
    /// Mean squared normalized miss per group.
    pub squares: Vec<f64>,
}

fn fold(items: &[Item], fit: &Fit, members: &[usize]) -> Result<Vec<(usize, Score)>, String> {
    let rest: Vec<usize> = fit.used.iter().copied().filter(|i| !members.contains(i)).collect();
    if rest.is_empty() {
        return Err("it is the only group".into());
    }
    let other = fit.refit(items, &rest)?;
    let scores: Vec<_> = members.iter().filter_map(|&i| Some((i, other.predict(&items[i])?))).collect();
    if scores.is_empty() {
        return Err("nothing else determines what it measures".into());
    }
    Ok(scores)
}

pub(super) fn hold_out(items: &[Item], fit: &Fit) -> Held {
    let all = groups(items, &fit.used);
    let folds = striped_map(all.len(), 4, |g| fold(items, fit, &all[g].1));
    let mut held = Held { scores: HashMap::new(), checks: vec![], squares: vec![] };
    for ((group, members), result) in all.iter().zip(folds) {
        let outcome = result.map(|scores| {
            let list: Vec<Score> = scores.iter().map(|s| s.1).collect();
            let (chi2, dof) = pooled(&list);
            let ms = chi2 / dof.max(1) as f64;
            held.squares.push(ms);
            held.scores.extend(scores);
            (rms(list.iter().map(|s| s.residual_m)), ms.sqrt())
        });
        held.checks.push(GroupCheck {
            group: group.to_string(),
            items: members.iter().map(|&i| items[i].id.clone()).collect(),
            outcome,
        });
    }
    held
}

pub(super) struct Uncertainty {
    pub h: f64,
    pub v: f64,
    pub scale: f64,
    pub rotation: Option<f64>,
    pub inflation: f64,
    pub cov: M7,
}

fn inflation(fit: &Fit, held: &Held) -> f64 {
    let ms = if !held.squares.is_empty() {
        held.squares.iter().sum::<f64>() / held.squares.len() as f64
    } else if fit.dof > 0 {
        fit.chi2 / fit.dof as f64
    } else {
        1.
    };
    ms.max(1.).sqrt()
}

fn variance(cov: &M7, row: &Row) -> f64 {
    (0..DOF).map(|i| row[i] * dot7(&cov[i * DOF..(i + 1) * DOF], row)).sum::<f64>().max(0.)
}

/// Placement error over the evidence, scaled up when held-out groups miss by more than stated.
pub(super) fn uncertainty(items: &[Item], fit: &Fit, held: &Held, assumed: Option<f64>) -> Uncertainty {
    let k = inflation(fit, held);
    let cov: M7 = fit.cov.map(|c| c * k * k);
    let pivot = fit.setup.frame.pivot;
    let mut probes: Vec<V3> = fit.used.iter().flat_map(|&i| items[i].factor.probes(&fit.t)).collect();
    probes = spread(&probes, 64);
    if probes.is_empty() {
        probes.push(pivot);
    }
    let over = |axis: V3| {
        probes.iter().map(|p| variance(&cov, &point_row(&axis, p, &pivot))).sum::<f64>() / probes.len() as f64
    };
    let (mut h, mut v) = ((0.5 * (over([1., 0., 0.]) + over([0., 1., 0.]))).sqrt(), over(UP).sqrt());
    if let Some(a) = assumed {
        if fit.spectrum.leaves_open(0) || fit.spectrum.leaves_open(1) {
            h = h.max(a);
        }
        if fit.spectrum.leaves_open(2) {
            v = v.max(a);
        }
    }
    let sd = |i: usize| cov[i * (DOF + 1)].max(0.).sqrt();
    let rotation = (3..6).filter(|&i| !fit.spectrum.leaves_open(i)).map(sd).reduce(f64::max);
    Uncertainty { h: h.max(1e-6), v: v.max(1e-6), scale: sd(6), rotation, inflation: k, cov }
}
