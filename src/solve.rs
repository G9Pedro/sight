//! Fit orchestration. See the submodules for optimization, initialization and inference.
use crate::geom::*;
use crate::json::IndexMap;
use crate::json::{json, Value};
use crate::linalg::*;
use crate::priors::Priors;
use crate::problem::*;
use crate::scene::*;
use crate::scheduler::prelude::*;
use std::cell::Cell;

#[path = "solve/bounds.rs"]
mod bounds;
#[cfg(not(target_arch = "wasm32"))]
#[path = "solve/claims.rs"]
pub mod claims;
#[cfg(not(target_arch = "wasm32"))]
#[path = "solve/correspondence.rs"]
mod correspondence;
#[cfg(not(target_arch = "wasm32"))]
#[path = "solve/elevation.rs"]
mod elevation;
#[path = "solve/evidence.rs"]
mod evidence;
#[path = "solve/factors.rs"]
mod factors;
#[path = "solve/initialize.rs"]
mod initialize;
#[path = "solve/leverage.rs"]
mod leverage;
#[path = "solve/measurement.rs"]
mod measurement;
#[cfg(not(target_arch = "wasm32"))]
#[path = "solve/model_start.rs"]
pub mod model_start;
#[path = "solve/optimize.rs"]
mod optimize;
#[path = "solve/planning.rs"]
mod planning;
#[path = "solve/reporting.rs"]
mod reporting;
#[path = "solve/search.rs"]
mod search;
#[cfg(not(target_arch = "wasm32"))]
#[path = "solve/status/mod.rs"]
pub mod status;
#[path = "solve/statistics.rs"]
pub mod statistics;
#[path = "solve/support.rs"]
mod support;
#[path = "solve/tails.rs"]
pub mod tails;
#[path = "solve/systematic.rs"]
mod systematic;
#[path = "solve/uncertainty.rs"]
mod uncertainty;

use initialize::{control_starts, one_view_start, reseed_circles, warm_start};
pub use optimize::{jac_cols, lm, lm_sparse, normal};
#[cfg(not(target_arch = "wasm32"))]
pub use planning::explain;
pub use planning::next;
pub use reporting::fit_rejecting;
#[cfg(not(target_arch = "wasm32"))]
pub use reporting::report;
pub use search::StartReport;
pub use systematic::{CrossValidation, Pattern, Systematic};

use crate::error::Result as R;
pub type Func<'a> = Box<dyn Fn(&[f64]) -> f64 + Sync + 'a>;

pub struct Fit {
    pub c: Compiled,
    pub prob: Problem,
    pub p: Vec<f64>,
    pub notes: Vec<String>,
    pub chi2: f64,
    pub dof: i64,
    pub vf: f64,
    pub cov: Option<Mat>,
    pub scov: Option<SchurCov>,
    pub rows: Vec<SparseRow>,
    pub cols: Vec<Vec<f64>>,
    pub labels: Vec<Label>,
    pub data_rows: usize,
    pub ms: f64,
    /// Set when the scene names a `model`.
    pub start: Option<StartReport>,
    /// Error found after the fit that `vf * scov` leaves out. Read the
    /// total through `Fit::variance`.
    pub systematic: Systematic,
}

struct Cand {
    st: Start,
    prob: Problem,
    cost: f64,
}

fn cost_of(c: &Compiled, prob: &Problem, p: &[f64]) -> f64 {
    prob.residuals(c, p, None).iter().map(|x| x * x).sum()
}

fn irls_weights(c: &Compiled, prob: &Problem, p: &[f64], tukey: bool) -> (Vec<f64>, bool) {
    let r = {
        let mut p_unw = prob.clone();
        p_unw.weights.clear();
        p_unw.residuals(c, p, None)
    };
    let mut w = vec![1.0; r.len()];
    let mut any = false;
    let mut pt_views = vec![0usize; c.n()];
    let mut vw_pts = vec![0usize; c.nv()];
    for o in &c.obs {
        pt_views[o.r] += 1;
        vw_pts[o.v] += 1;
    }
    let k_huber = 2.8;
    let c_tukey = 4.685;
    for (i, o) in c.obs.iter().enumerate() {
        let e = r[2 * i].hypot(r[2 * i + 1]);
        if !e.is_finite() {
            w[2 * i] = 1e-3;
            w[2 * i + 1] = 1e-3;
            any = true;
            continue;
        }
        let can_zero = tukey && pt_views[o.r] >= 3 && vw_pts[o.v] >= 6;
        let wi = if can_zero {
            if e >= c_tukey {
                1e-3
            } else if e > 1.5 {
                let u = e / c_tukey;
                (1.0 - u * u).max(1e-3)
            } else {
                1.0
            }
        } else if e > k_huber {
            (k_huber / e).sqrt()
        } else {
            1.0
        };
        if wi < 1.0 {
            w[2 * i] = wi;
            w[2 * i + 1] = wi;
            any = true;
        }
    }
    let mut row_off = 2 * c.obs.len();
    for circ in &c.circles {
        for rim in &circ.rims {
            for _ in &rim.pts {
                let e = r[row_off].hypot(r[row_off + 1]);
                if e > k_huber {
                    let wi = if tukey && rim.pts.len() >= 10 && e >= c_tukey {
                        1e-3
                    } else {
                        (k_huber / e).sqrt()
                    };
                    w[row_off] = wi;
                    w[row_off + 1] = wi;
                    any = true;
                }
                row_off += 2;
            }
            if rim.arc >= 200.0 {
                row_off += 1;
            }
        }
    }
    (w, any)
}

pub fn fit(
    sc: &Scene,
    sizes: &IndexMap<String, [f64; 2]>,
    priors: &Priors,
    inner: bool,
    warm: Option<&State>,
) -> R<Fit> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(model) = sc.model.as_ref().filter(|_| !inner) {
        return model_start::fit(sc, model, sizes, priors, warm);
    }
    fit_from(sc, sizes, priors, inner, warm, &mut search::Search::default())
}

fn fit_from(
    sc: &Scene,
    sizes: &IndexMap<String, [f64; 2]>,
    priors: &Priors,
    inner: bool,
    warm: Option<&State>,
    search: &mut search::Search,
) -> R<Fit> {
    #[cfg(not(target_arch = "wasm32"))]
    let t_start = std::time::Instant::now();
    let c = Compiled::new(sc, sizes, priors)?;
    let hints = c.hints();
    let seed = c.seed_view(&hints);
    let h0 = &hints[seed];
    let seed_tilts: Vec<f64> = match h0.tilt {
        Some(t) => vec![t],
        None if !c.horizons.is_empty() => vec![45.0, 60.0, 70.0, 78.0, 85.0],
        None => vec![15.0, 30.0, 45.0, 60.0, 75.0],
    };
    let unknown_lens = c.specs.iter().any(|s| s.firm_fov().is_none() && s.range_m.is_none());
    let fovs: Vec<Option<f64>> =
        if unknown_lens { vec![None, Some(20.0), Some(45.0), Some(75.0)] } else { vec![None] };
    let seed_rolls: Vec<f64> = if h0.has_ellipse && !h0.sure { vec![h0.rolls[0]] } else { h0.rolls.clone() };
    let inits: Vec<(f64, f64)> =
        seed_tilts.iter().flat_map(|t| seed_rolls.iter().map(move |r| (*t, *r))).collect();
    let make = |inits: &[(f64, f64)]| -> (Vec<Cand>, String) {
        let res: Vec<R<Start>> = inits.par_iter().map(|(t, r)| c.initialize(&hints, seed, *t, *r)).collect();
        let mut cands = vec![];
        let mut err = String::new();
        for st in res {
            match st {
                Err(e) => err = e.to_string(),
                Ok(st) => {
                    for fov in &fovs {
                        let prob = Problem::build(&c, &st, *fov);
                        let cost = cost_of(&c, &prob, &prob.start);
                        if cost.is_finite() {
                            cands.push(Cand { st: st.clone(), prob, cost });
                        }
                    }
                }
            }
        }
        cands.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        (cands, err)
    };
    let (mut cands, err) = search.candidates(&c, || make(&inits));
    let cold = !search.seeded_only();
    let bare = Start {
        wps: vec![],
        x: vec![[0.0; 3]; c.n()],
        radii: vec![1.0; c.circles.len()],
        orphans: Default::default(),
        loose: Default::default(),
        notes: vec![],
        ranges: None,
        cams: None,
    };
    let like = cands.first().map(|cd| cd.st.clone()).unwrap_or(bare);
    let from_control = if cold { control_starts(&c, &like) } else { vec![] };
    for (i, st) in from_control.into_iter().enumerate() {
        let prob = Problem::build(&c, &st, None);
        let cost = cost_of(&c, &prob, &prob.start);
        if cost.is_finite() {
            cands.insert(i.min(cands.len()), Cand { st, prob, cost });
        }
    }
    if cands.is_empty() {
        return Err(if err.is_empty() {
            "no starting cameras: check the views and points".into()
        } else {
            crate::Error::InvalidInput(err)
        });
    }
    let spare: Vec<Cand> = if cands.len() > 4 { cands.split_off(4) } else { vec![] };
    if cold && !inner && c.nv() > 1 && fovs.len() > 1 {
        if let Some((st, fov)) = one_view_start(sc, &c, sizes, priors, seed, &like) {
            let prob = Problem::build(&c, &st, Some(fov));
            let cost = cost_of(&c, &prob, &prob.start);
            if cost.is_finite() {
                cands.push(Cand { st, prob, cost });
            }
        }
    }
    if let Some(state) = warm.filter(|_| cold) {
        if let Some(st) = warm_start(&c, state, &like) {
            let prob = Problem::build(&c, &st, None);
            let cost = cost_of(&c, &prob, &prob.start);
            if cost.is_finite() {
                cands.push(Cand { st, prob, cost });
            }
        }
    }
    let tried = Cell::new(0);
    let run = |cands: Vec<Cand>| -> Option<(Start, Problem, Vec<f64>, f64)> {
        tried.set(tried.get() + cands.len());
        let fits: Vec<(Start, Problem, Vec<f64>, f64)> = cands
            .into_par_iter()
            .map(|cd| {
                let (p, cost) = lm_sparse(&c, &cd.prob, &cd.prob.start, 160);
                (cd.st, cd.prob, p, cost)
            })
            .collect();
        fits.into_iter().filter(|f| f.3.is_finite()).min_by(|a, b| a.3.total_cmp(&b.3))
    };
    let mut best = run(cands).ok_or("no start converged: check the views and points")?;
    if !c.circles.is_empty() {
        let q = reseed_circles(&c, &best.1, &best.2);
        let (q, cost) = lm_sparse(&c, &best.1, &q, 160);
        if cost < best.3 {
            best.2 = q;
            best.3 = cost;
        }
    }
    let misfit = |prob: &Problem, p: &[f64]| -> f64 {
        let mut labels = vec![];
        let r = prob.residuals(&c, p, Some(&mut labels));
        let m = labels.iter().filter(|l| l.class != Class::Gauge).count();
        let g = r.len() - m;
        let m = prob.first_bound_row(&c, m);
        r[..m].iter().map(|x| x * x).sum::<f64>() / ((m as f64) - (prob.p as f64 - g as f64)).max(1.0)
    };
    if !spare.is_empty() && misfit(&best.1, &best.2) > 4.0 {
        if let Some(b) = run(spare.into_iter().take(12).collect()) {
            if b.3 < best.3 {
                best = b;
            }
        }
    }
    if cold && h0.has_ellipse && c.specs[seed].tilt_deg.is_none() && misfit(&best.1, &best.2) > 4.0 {
        let mut rolls = vec![h0.rolls[0]];
        if !h0.sure {
            rolls.extend([0.0, -8.0, 8.0]);
        }
        let again: Vec<(f64, f64)> =
            [15.0, 30.0, 45.0, 60.0, 75.0].iter().flat_map(|t| rolls.iter().map(move |r| (*t, *r))).collect();
        let (mut more, _) = make(&again);
        more.truncate(6);
        if let Some(b) = run(more) {
            if b.3 < best.3 {
                best = b;
            }
        }
    }
    search.starts += tried.get();
    let (mut st, mut prob, mut p, _) = best;
    p = factors::resettle_silhouettes(&c, &mut prob, p);
    support::release(&c, &mut st, &mut prob, &mut p, !inner);
    if c.robust && !c.obs.is_empty() {
        for _ in 0..5 {
            let (w, any) = irls_weights(&c, &prob, &p, false);
            let changed = prob.weights.is_empty() != !any
                || prob.weights.iter().zip(&w).any(|(a, b)| (a - b).abs() > 1e-3);
            prob.weights = if any { w } else { vec![] };
            if !changed {
                break;
            }
            p = lm_sparse(&c, &prob, &p, 80).0;
        }
        if matches!(c.robust_mode, RobustMode::Tukey | RobustMode::Auto) {
            for _ in 0..4 {
                let (w, any) = irls_weights(&c, &prob, &p, true);
                let changed = prob.weights.is_empty() != !any
                    || prob.weights.iter().zip(&w).any(|(a, b)| (a - b).abs() > 1e-3);
                prob.weights = if any { w } else { vec![] };
                if !changed {
                    break;
                }
                p = lm_sparse(&c, &prob, &p, 80).0;
            }
        }
    }
    let (mut rows, mut labels, data_rows) = prob.linearize_sparse(&c, &p, true);
    let data_rows = prob.take_bounds(&c, &mut rows, &mut labels, data_rows);
    let gauge = rows.len() - data_rows;
    let chi2: f64 = rows[..data_rows].iter().map(|r| (r.res * r.weight).powi(2)).sum();
    let dof = data_rows as i64 - (prob.p as i64 - gauge as i64);
    let vf = if dof > 0 { (chi2 / dof as f64).max(1.0) } else { 1.0 };
    let scov = SchurCov::from_rows(&prob.partition, &rows, !inner);
    let cov = if prob.p <= 400 { scov.as_ref().map(|sc| sc.to_dense()) } else { None };
    let cols = if prob.p <= 400 {
        let mut cs = vec![vec![0.0; rows.len()]; prob.p];
        for (ri, row) in rows.iter().enumerate() {
            for &(k, v) in &row.entries {
                cs[k][ri] = v * row.weight;
            }
        }
        cs
    } else {
        vec![]
    };
    let mut out = Fit {
        notes: st.notes.clone(),
        c,
        prob,
        p,
        chi2,
        dof,
        vf,
        cov,
        scov,
        rows,
        cols,
        labels,
        data_rows,
        ms: 0.0,
        start: None,
        systematic: Systematic::default(),
    };
    if !inner {
        out.systematic = systematic::analyse(&out);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        out.ms = t_start.elapsed().as_secs_f64() * 1000.0;
    }
    Ok(out)
}

pub struct Report {
    pub json: Value,
    pub state: State,
}

fn r3(x: f64) -> Value {
    if x.is_finite() {
        json!((x * 1000.0).round() / 1000.0)
    } else {
        Value::Null
    }
}
