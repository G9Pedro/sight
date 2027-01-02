//! Systematic error that the global chi-squared test cannot see.
//!
//! A smooth error shared across many picks, such as undeclared lens
//! distortion, is mostly absorbed by the fitted geometry and leaves the
//! residuals nearly unchanged. Two post-fit checks recover its size:
//! residual structure against image position and time, and disagreement
//! between refits that each hold out one segment of views. Both widen the
//! reported uncertainty and leave the fitted values alone.
//!
//! The added covariance is low rank, `sum_i u_i u_i^T`, plus a uniform
//! excess on the nominal covariance, so it applies to any linear functional.

use super::Fit;
use crate::geom::V2;
#[cfg(not(target_arch = "wasm32"))]
use crate::json::{json, Value};
use crate::linalg::{SchurCov, SchurSystem, SparseRow};
use crate::problem::Class;

#[path = "systematic/crossval.rs"]
mod crossval;
#[path = "systematic/reduced.rs"]
mod reduced;
#[path = "systematic/stats.rs"]
mod stats;
#[path = "systematic/structure.rs"]
mod structure;

/// Fewer picks than this cannot separate a pattern from noise.
const MIN_SAMPLES: usize = 12;
/// Fewest redundant rows worth analysing.
const MIN_DOF: i64 = 8;
/// Picks beyond this many robust standard deviations are blunders.
const BLUNDER_SIGMAS: f64 = 6.0;
/// More blunders than this share means the model, not the picks, is off.
const MAX_BLUNDER_SHARE: f64 = 0.1;

/// One detected residual pattern.
#[derive(Clone, Debug)]
pub struct Pattern {
    pub name: &'static str,
    /// First view of the lens group the pattern belongs to.
    pub view: String,
    pub views: usize,
    /// Chi-squared statistic and its degrees of freedom.
    pub chi2: f64,
    pub dof: usize,
    /// Displacement at the image corner, as a fraction of the half diagonal.
    pub corner: f64,
    /// Whether the evidence is strong enough to warn about.
    pub significant: bool,
}

/// Outcome of leaving out each segment of views in turn.
#[derive(Clone, Debug)]
pub struct CrossValidation {
    pub segments: usize,
    /// Observed disagreement over the disagreement noise alone predicts.
    pub ratio: f64,
    pub significant: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Systematic {
    modes: Vec<Vec<f64>>,
    /// Extra share of the nominal variance.
    excess: f64,
    pub patterns: Vec<Pattern>,
    pub cross_validation: Option<CrossValidation>,
}

impl Systematic {
    /// Variance added to the functional with gradient `g`, whose nominal
    /// variance (variance factor included) is `nominal`.
    pub fn variance(&self, g: &[f64], nominal: f64) -> f64 {
        self.excess * nominal + self.modes.iter().map(|u| stats::dot(u, g).powi(2)).sum::<f64>()
    }

    pub(super) fn variance_sparse(&self, row: &[(usize, f64)], nominal: f64) -> f64 {
        let along = |u: &Vec<f64>| row.iter().map(|&(k, v)| u[k] * v).sum::<f64>().powi(2);
        self.excess * nominal + self.modes.iter().map(along).sum::<f64>()
    }

    /// Added covariance times `g`, for cross terms between functionals.
    /// `nominal` is the nominal covariance times `g`.
    pub fn mul_vec(&self, g: &[f64], nominal: &[f64]) -> Vec<f64> {
        let mut out: Vec<f64> = nominal.iter().map(|v| self.excess * v).collect();
        for u in &self.modes {
            stats::axpy(stats::dot(u, g), u, &mut out);
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.modes.is_empty() && self.excess == 0.0
    }

    /// What drives the added variance, for attribution.
    pub(super) fn source(&self) -> &'static str {
        const SEGMENTS: &str = "disagreement between view segments";
        let strongest = |significant: bool| {
            self.patterns
                .iter()
                .filter(|p| p.significant == significant)
                .max_by(|a, b| a.chi2.total_cmp(&b.chi2))
                .map(|p| p.name)
        };
        strongest(true)
            .or_else(|| (self.excess > 0.0).then_some(SEGMENTS))
            .or_else(|| strongest(false))
            .unwrap_or(SEGMENTS)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn warning(&self) -> Option<String> {
        let mut found: Vec<String> = self
            .patterns
            .iter()
            .filter(|p| p.significant)
            .map(|p| {
                format!(
                    "{} across {} view(s) starting at \"{}\" ({:.2}% of the half diagonal at the corner)",
                    p.name,
                    p.views,
                    p.view,
                    100.0 * p.corner
                )
            })
            .collect();
        if let Some(cv) = self.cross_validation.as_ref().filter(|c| c.significant) {
            found.push(format!(
                "refits without each of {} view segments disagree {:.1} times more than noise explains",
                cv.segments,
                cv.ratio.sqrt()
            ));
        }
        (!found.is_empty()).then(|| {
            format!(
                "SYSTEMATIC ERROR: {}. Errors are widened to cover it. Check the lens calibration (\"k1\": \"auto\" on each view fits radial distortion), whether views share a lens and whether the scene moved",
                found.join("; ")
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn json(&self) -> Option<Value> {
        let shown: Vec<Value> = self
            .patterns
            .iter()
            .filter(|p| p.significant)
            .map(|p| {
                json!({
                    "pattern": p.name,
                    "view": p.view,
                    "views": p.views,
                    "chi2": super::r3(p.chi2),
                    "dof": p.dof,
                    "cornerFraction": (p.corner * 1e5).round() / 1e5,
                })
            })
            .collect();
        if shown.is_empty() && self.cross_validation.is_none() {
            return None;
        }
        let mut out = json!({ "patterns": shown });
        if let Some(cv) = &self.cross_validation {
            out["crossValidation"] = json!({
                "segments": cv.segments,
                "varianceRatio": super::r3(cv.ratio),
                "inflation": super::r3((1.0 + self.excess).sqrt()),
            });
        }
        Some(out)
    }
}

/// One two-row image observation.
#[derive(Clone)]
struct Sample {
    row: usize,
    view: usize,
    /// Landmark or circle centre the observation constrains.
    point: usize,
    /// Position from the image centre in half diagonals.
    at: V2,
    /// Maps a pixel displacement to the two whitened rows.
    whitening: [V2; 2],
    half_diag: f64,
}

impl Sample {
    fn whiten(&self, d: V2) -> V2 {
        self.whitening.map(|w| (w[0] * d[0] + w[1] * d[1]) * self.half_diag)
    }
}

/// The linearized fit the checks work on, in whitened and weighted units.
struct Linear<'a> {
    fit: &'a Fit,
    rows: Vec<SparseRow>,
    residual: Vec<f64>,
    rebuilt: Option<SchurCov>,
    nominal: &'a SchurCov,
    samples: Vec<Sample>,
    noise: f64,
}

impl Linear<'_> {
    fn cov(&self) -> &SchurCov {
        self.rebuilt.as_ref().unwrap_or(self.nominal)
    }
}

fn project(row: &SparseRow, x: &[f64]) -> f64 {
    row.weight * row.entries.iter().map(|&(k, v)| v * x[k]).sum::<f64>()
}

fn accumulate(row: &SparseRow, scale: f64, out: &mut [f64]) {
    let s = row.weight * scale;
    for &(k, v) in &row.entries {
        out[k] += s * v;
    }
}

/// A rim pick slides along its circle, so only the displacement across the
/// rim reaches the residuals. That direction is the leading axis of the
/// two rows' Jacobian.
fn rim_whitening(x: &SparseRow, y: &SparseRow, inv: f64) -> Option<[V2; 2]> {
    let energy = |r: &SparseRow| r.entries.iter().map(|e| e.1 * e.1).sum::<f64>();
    let (a, c) = (energy(x), energy(y));
    let b: f64 =
        x.entries.iter().filter_map(|&(k, v)| y.entries.iter().find(|e| e.0 == k).map(|e| v * e.1)).sum();
    if a + c <= 0.0 {
        return None;
    }
    let (ny, nx) = (0.5 * (2.0 * b).atan2(a - c)).sin_cos();
    Some([[inv * nx * nx, inv * nx * ny], [inv * nx * ny, inv * ny * ny]])
}

fn samples(fit: &Fit) -> Vec<Sample> {
    let c = &fit.c;
    let centres: Vec<(V2, f64)> = (0..c.nv())
        .map(|v| {
            let cam = fit.cam(v);
            ([cam.cx, cam.cy], cam.half_diag())
        })
        .collect();
    let make = |row: usize, view: usize, point: usize, q: V2, whitening: [V2; 2]| {
        let ([cx, cy], half_diag) = centres[view];
        Sample {
            row,
            view,
            point,
            at: [(q[0] - cx) / half_diag, (q[1] - cy) / half_diag],
            whitening,
            half_diag,
        }
    };
    let mut out: Vec<Sample> =
        c.obs.iter().enumerate().map(|(i, o)| make(2 * i, o.v, o.r, o.q, o.whitening)).collect();
    let mut row = 2 * c.obs.len();
    let inv = 1.0 / c.click;
    for circle in &c.circles {
        for rim in &circle.rims {
            for &q in &rim.pts {
                if let [x, y] = fit.rows.get(row..row + 2).unwrap_or(&[]) {
                    if let Some(w) = rim_whitening(x, y, inv) {
                        out.push(make(row, rim.v, circle.r, q, w));
                    }
                }
                row += 2;
            }
            if rim.arc >= 200.0 {
                row += 1;
            }
        }
    }
    out.retain(|s| {
        s.row + 1 < fit.data_rows
            && matches!(fit.labels.get(s.row).map(|l| l.class), Some(Class::Click | Class::Rim))
            && !(fit.rows[s.row].entries.is_empty() && fit.rows[s.row + 1].entries.is_empty())
            && fit.rows[s.row].weight > 0.01
    });
    out
}

/// Rows of isolated blunders, so one bad pick cannot pass for a pattern.
fn blunders(fit: &Fit, samples: &[Sample]) -> Vec<usize> {
    let size = |s: &Sample| {
        let (a, b) = (&fit.rows[s.row], &fit.rows[s.row + 1]);
        (a.res * a.weight).hypot(b.res * b.weight)
    };
    let mut sizes: Vec<f64> = samples.iter().map(size).collect();
    let mid = sizes.len() / 2;
    let median = *sizes.select_nth_unstable_by(mid, f64::total_cmp).1;
    // The median of a 2D Gaussian radius is 1.1774 sigma.
    let limit = BLUNDER_SIGMAS * (median / 1.1774).max(1.0);
    let found: Vec<usize> = samples.iter().filter(|s| size(s) > limit).map(|s| s.row).collect();
    if found.len() as f64 > MAX_BLUNDER_SHARE * samples.len() as f64 {
        return vec![];
    }
    found
}

/// The fit's rows plus the bounds that hold it. Without those the fit is
/// away from equilibrium, and every refit would drift the same way.
fn held_rows(fit: &Fit) -> (Vec<SparseRow>, bool) {
    let mut rows = fit.rows.clone();
    for b in &fit.c.factors.bounds {
        let (res, entries) = fit.prob.bound_row(&fit.c, &fit.p, b);
        if !entries.is_empty() {
            rows.push(SparseRow { res, weight: 1.0, entries });
        }
    }
    let held = rows.len() > fit.rows.len();
    (rows, held)
}

/// Refit linearly without the blunders. `None` when they hold the geometry.
fn without_blunders<'a>(
    fit: &'a Fit,
    nominal: &'a SchurCov,
    samples: &[Sample],
    bad: &[usize],
) -> Option<Linear<'a>> {
    let (mut rows, _) = held_rows(fit);
    for &i in bad {
        rows[i].weight = 0.0;
        rows[i + 1].weight = 0.0;
    }
    let cov = SchurCov::build(&SchurSystem::assemble(fit.prob.partition.clone(), &rows), false)?;
    if cov.ridge != 0.0 || cov.degenerate_blocks.len() > nominal.degenerate_blocks.len() {
        return None;
    }
    let mut residual: Vec<f64> = rows.iter().map(|r| r.res * r.weight).collect();
    let mut pull = vec![0.0; fit.p.len()];
    for (row, &r) in rows.iter().zip(&residual) {
        accumulate(row, r, &mut pull);
    }
    let step = cov.mul_vec(&pull);
    for (row, r) in rows.iter().zip(residual.iter_mut()) {
        *r -= project(row, &step);
    }
    let chi2 = stats::dot(&residual[..fit.data_rows], &residual[..fit.data_rows]);
    let dof = (fit.dof - 2 * bad.len() as i64).max(1) as f64;
    let samples = samples.iter().filter(|s| rows[s.row].weight > 0.0).cloned().collect();
    Some(Linear { fit, rows, residual, rebuilt: Some(cov), nominal, samples, noise: (chi2 / dof).max(1.0) })
}

fn linear(fit: &Fit) -> Option<Linear<'_>> {
    let nominal = fit.scov.as_ref()?;
    if fit.c.nv() < 2 || fit.dof < MIN_DOF || nominal.ridge != 0.0 || !fit.chi2.is_finite() {
        return None;
    }
    if nominal.rank_diag.as_ref().is_some_and(|d| d.rank < d.dim) || fit.labels.len() < fit.data_rows {
        return None;
    }
    let samples = samples(fit);
    if samples.len() < MIN_SAMPLES {
        return None;
    }
    let bad = blunders(fit, &samples);
    let cleaned = if bad.is_empty() { None } else { without_blunders(fit, nominal, &samples, &bad) };
    let lin = match cleaned {
        Some(lin) => lin,
        None => {
            let (rows, held) = held_rows(fit);
            let rebuilt = if held {
                let cov = SchurCov::build(&SchurSystem::assemble(fit.prob.partition.clone(), &rows), false)?;
                if cov.ridge != 0.0 {
                    return None;
                }
                Some(cov)
            } else {
                None
            };
            let residual = rows.iter().map(|r| r.res * r.weight).collect();
            Linear { fit, rows, residual, rebuilt, nominal, samples, noise: fit.vf }
        }
    };
    (lin.samples.len() >= MIN_SAMPLES && lin.residual.iter().all(|r| r.is_finite())).then_some(lin)
}

/// Views in capture order: by timestamp when every view has one.
fn view_order(fit: &Fit) -> Vec<usize> {
    let mut order: Vec<usize> = (0..fit.c.nv()).collect();
    let specs = &fit.c.specs;
    if specs.iter().all(|s| s.t.is_some_and(f64::is_finite)) {
        let t = |v: usize| specs[v].t.unwrap_or(0.0);
        order.sort_by(|&a, &b| t(a).total_cmp(&t(b)));
    }
    order
}

pub(super) fn analyse(fit: &Fit) -> Systematic {
    let Some(mut lin) = linear(fit) else { return Systematic::default() };
    let order = view_order(fit);
    let found = structure::detect(&lin, &order);
    let mut out = Systematic { patterns: found.patterns, modes: found.modes, ..Default::default() };
    for (r, e) in lin.residual.iter_mut().zip(&found.explained) {
        *r -= e;
    }
    if let Some(cv) = crossval::run(&lin, &order) {
        out.excess = cv.excess;
        out.cross_validation = Some(cv.summary);
    }
    out.modes.retain(|u| u.iter().all(|v| v.is_finite()));
    out
}
