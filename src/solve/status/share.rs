//! The share of a measurement's information that priors supply.

use super::frame::{self, Freedoms};
use super::roles::{select, source, Role};
use super::system::{System, Units};
use crate::json::IndexMap;
use crate::linalg::SparseRow;
use crate::solve::Fit;

/// The same evidence with and without priors, in one shared frame.
pub(super) struct Comparison<'a> {
    fit: &'a Fit,
    priors: Vec<usize>,
    with: System<'a>,
    without: System<'a>,
}

/// Frame rows for comparing with and without stated positions. Those
/// positions may be all that fixes origin, heading, tilt and scale, and
/// fixing them is not counted as prior information about shape.
fn shared_frame(fit: &Fit, roles: &[Role], units: &Units) -> Vec<SparseRow> {
    let c = &fit.c;
    let mut seen = vec![0usize; c.n()];
    c.seen.iter().flat_map(|s| s.keys()).for_each(|&r| seen[r] += 1);
    // A point seen once floats along its ray once priors are gone.
    let most = seen.iter().copied().max().unwrap_or(0).min(2);
    let steady = |r: usize| seen[r] > 0 && seen[r] >= most;
    let mut placed: Vec<usize> = c.controls.iter().map(|k| k.r).filter(|&r| steady(r)).collect();
    placed.sort_unstable();
    placed.dedup();
    let others: Vec<usize> = (0..c.n()).filter(|&r| steady(r)).collect();
    let anchors = frame::spread(fit, &placed, &others);
    // Control that levels the scene more tightly than its geometry does
    // still only places the frame.
    let leveled = c.controls.iter().filter(|k| k.z.is_some() && steady(k.r)).count() >= 3;
    let tilt = leveled || !frame::shape_fixes_up(fit);
    let scale = !roles.contains(&Role::Dimension);
    frame::hold(fit, &anchors, units.extent, Freedoms { tilt, scale })
}

/// The sources among `rows` that bear most on the gradient behind `u = Σ g`.
pub(super) fn strongest(fit: &Fit, rows: impl Iterator<Item = usize>, u: &[f64], top: usize) -> Vec<String> {
    let mut by: IndexMap<String, f64> = IndexMap::new();
    for i in rows {
        let r = &fit.rows[i];
        let s: f64 = r.entries.iter().map(|&(k, v)| v * u[k]).sum::<f64>() * r.weight;
        if s != 0.0 {
            *by.entry(source(fit, i)).or_insert(0.0) += s * s;
        }
    }
    let mut ranked: Vec<(String, f64)> = by.into_iter().filter(|e| e.1 > 0.0).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = ranked.iter().map(|e| e.1).sum();
    ranked
        .into_iter()
        .enumerate()
        .filter(|(i, e)| *i == 0 || e.1 >= 0.1 * total)
        .take(top)
        .map(|(_, e)| e.0)
        .collect()
}

impl<'a> Comparison<'a> {
    pub fn new(fit: &'a Fit, roles: &[Role], units: &'a Units) -> Option<Comparison<'a>> {
        let priors: Vec<usize> = (0..roles.len()).filter(|&i| roles[i].is_prior()).collect();
        let framed = roles.contains(&Role::PlacePrior) && !fit.c.controls.is_empty();
        let base = |r: Role| !(framed && r == Role::Gauge);
        let extra = if framed { shared_frame(fit, roles, units) } else { vec![] };
        let build = |keep: &dyn Fn(Role) -> bool| {
            let mut rows = select(fit, roles, units, keep);
            rows.extend(extra.iter().cloned());
            System::new(&rows, units)
        };
        Some(Comparison { fit, priors, with: build(&base)?, without: build(&|r| base(r) && !r.is_prior())? })
    }

    /// 1 − var(with priors) / var(without). For one unknown this equals the
    /// share of the variance that comes from the priors' own noise.
    pub fn share(&self, g: &[(usize, f64)]) -> f64 {
        let (with, without) = (self.with.variance(g), self.without.variance(g));
        if !(with.is_finite() && without.is_finite()) || without <= 0.0 {
            return 0.0;
        }
        (1.0 - with / without).clamp(0.0, 1.0)
    }

    /// The priors that bear most on `g`, strongest first.
    pub fn sources(&self, g: &[(usize, f64)], top: usize) -> Vec<String> {
        strongest(self.fit, self.priors.iter().copied(), &self.with.apply(g), top)
    }
}
