//! Turns a converged fit into an `EdgeSolution` and judges it.
use super::math::{median, pinv, scale_sym};
use super::observe::{ViewObs, ViewState};
use super::optimize::{optimize, Fit, Problem};
use super::solver::{arc_of, EdgeOptions, MIN_VIEWS};
use super::system::{
    accumulate, reduce, solve_reduced, translation_response, Prior, Reduced, Response, System,
};
use super::uncertainty::*;
use super::{Axis, EdgeKind, EdgeParam, EdgeSolution, EdgeSupport, SigmaHV, Status, Unit};
use crate::error::Result;
use crate::geom::V3;
use crate::json::Map;
use crate::linalg::{mat_sym_eig, Mat};

const MIN_ARC_DEG: f64 = 10.0;

pub(super) fn failed(params: &[EdgeParam], reason: String, gsd_m: f64) -> EdgeSolution {
    let n = params.len();
    let mut cov = vec![0.0; n * n];
    let mut sigma_m = SigmaHV::default();
    for (i, p) in params.iter().enumerate() {
        let s = if p.fixed { 0.0 } else { p.prior_sigma.unwrap_or(0.0) };
        cov[i * n + i] = s * s;
        if p.unit == Unit::Meters {
            let slot = if p.axis == Some(Axis::V) { &mut sigma_m.v } else { &mut sigma_m.h };
            *slot = slot.max(s);
        }
    }
    EdgeSolution {
        status: Status::Failed,
        values: params.iter().map(|p| p.value).collect(),
        cov,
        sigma_m,
        split_half_m: None,
        prior_dominated: Vec::new(),
        views: Vec::new(),
        offsets: Map::new(),
        groups: None,
        arc_deg: 0.0,
        gsd_m,
        rms_px: 0.0,
        support: 0.0,
        reason: Some(reason),
    }
}

struct Linear<'s, 'a> {
    prob: &'s Problem<'a>,
    sys: System<'s, 'a>,
    red: Reduced,
    resp: Response,
    cov: Mat,
}

impl Linear<'_, '_> {
    fn param(&self, i: usize) -> &EdgeParam {
        &self.prob.params[self.prob.ctx.free.index[i]]
    }

    /// Free parameters without a prior that the edges leave undetermined.
    fn unobservable(&self) -> Vec<String> {
        let (s, prior) = (&self.red.s, &self.prob.prior);
        let mut out: Vec<String> = Vec::new();
        let mut live = Vec::new();
        for (i, &pr) in prior.iter().enumerate() {
            let d = s.at(i, i);
            if d > 1e-9 * self.sys.h.at(i, i).max(1e-30) && d > 1e-12 {
                live.push(i);
            } else if pr == 0.0 {
                out.push(self.param(i).name.clone());
            }
        }
        let mut c = Mat::zeros(live.len());
        for (a, &i) in live.iter().enumerate() {
            for (b, &j) in live.iter().enumerate() {
                let own = if i == j { prior[i] } else { 0.0 };
                let norm = ((s.at(i, i) + prior[i]) * (s.at(j, j) + prior[j])).sqrt();
                c.set(a, b, (s.at(i, j) + own) / norm);
            }
        }
        let (values, vectors) = mat_sym_eig(&c);
        for (_, vec) in values.iter().zip(&vectors).filter(|(v, _)| **v < 1e-6) {
            for (a, _) in vec.iter().enumerate().filter(|(_, c)| c.abs() > 0.3) {
                let name = &self.param(live[a]).name;
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
        }
        out
    }

    /// The covariance, and each sigma before view clustering widens it.
    fn covariance(&self, views: &[ViewState], center: &V3) -> (Mat, Vec<f64>) {
        let p = self.sys.p;
        let centers: Vec<V3> = self.sys.blocks.iter().map(|b| views[b.obs.index].proj.center).collect();
        let (order, _) = arc_of(&centers, center);
        let infl = influences(&self.sys, &self.red, &self.cov);
        let ordered: Vec<Vec<f64>> = order.into_iter().map(|i| infl[i].clone()).collect();
        let mut cov = inflate_to(&self.cov, &sandwich(&ordered, p));
        if ordered.len() >= 12 {
            cov = inflate_to(&cov, &sandwich(&block_influences(&ordered, p, 4), p));
        }
        let g = gauge_covariance(&self.sys, &self.resp.gauge, &self.resp.map);
        let mids: Vec<_> = views.iter().map(|v| v.proj.project(center)).collect();
        let outward = |o: &ViewObs, k: usize| match (views[o.index].proj.project(&o.pts[k]), mids[o.index]) {
            (Some(q), Some(c)) if (q[0] - c[0]) * o.nrm[k][0] + (q[1] - c[1]) * o.nrm[k][1] < 0.0 => -1.0,
            _ => 1.0,
        };
        let bias = systematic_variance(&self.sys, &self.cov, outward, SYSTEMATIC_PX * self.prob.px_unit);
        for (c, g) in cov.a.iter_mut().zip(&g.a) {
            *c += g;
        }
        let mut formal = vec![0.0; p];
        for i in 0..p {
            // A tight prior bounds what a shared bias can do.
            let prior = self.prob.prior[i];
            let cap = if prior > 0.0 { (1.0 / prior / bias[i].max(1e-300)).min(1.0) } else { 1.0 };
            formal[i] = (self.cov.at(i, i) + g.at(i, i) + bias[i] * cap).max(0.0).sqrt();
            cov.add(i, i, bias[i] * cap);
        }
        (cov, formal)
    }

    fn prior_dominated(&self, eff: &Effects, has_base: bool) -> Vec<String> {
        let prior = &self.prob.prior;
        let mut m = self.red.s.clone();
        for (i, pr) in prior.iter().enumerate() {
            m.add(i, i, *pr);
        }
        let d: Vec<f64> = (0..m.n).map(|i| 1.0 / m.at(i, i).max(1e-30).sqrt()).collect();
        let inv = pinv(&scale_sym(&m, &d), 1e-12);
        (0..m.n)
            .filter(|&i| {
                let prm = self.param(i);
                if prior[i] > 0.0 && inv.at(i, i) * d[i] * d[i] * prior[i] > 0.5 {
                    return true;
                }
                // Without a base edge, a vertical extent rests on wherever the base was assumed.
                let e = eff.per_param[i];
                let vertical = prm.axis.map_or(e.v > 2.0 * e.h, |a| a == Axis::V);
                let absorbs = self.resp.map[i][2].abs() * e.h.hypot(e.v) > 0.5;
                vertical && !has_base && !e.rigid && absorbs
            })
            .map(|i| self.param(i).name.clone())
            .collect()
    }
}

#[derive(Default)]
struct Summary {
    rms_px: f64,
    support: f64,
    used: usize,
    base_views: usize,
    groups: Vec<EdgeSupport>,
}

fn summarize(obs: &[ViewObs], views: &[ViewState]) -> Summary {
    let mut out = Summary::default();
    let (mut ss, mut expected) = (0.0, 0);
    for o in obs {
        let mut tally = vec![(0usize, 0.0); o.edges.len()];
        for k in 0..o.r.len() {
            let e = o.edge[k];
            if o.w[k] > 0.05 && o.edges[e].weight > 0.0 {
                tally[e].0 += 1;
                tally[e].1 += o.r[k] * o.r[k];
            }
        }
        let mut base = false;
        for (e, &(n, sq)) in o.edges.iter().zip(&tally) {
            out.used += n;
            ss += sq;
            base |= n > 0 && e.kind == EdgeKind::Base;
        }
        out.base_views += usize::from(base);
        for &(group, exp) in &o.expected {
            expected += exp;
            let (used, sq) = o.edges.iter().position(|e| e.group == group).map_or((0, 0.0), |i| tally[i]);
            out.groups.push(EdgeSupport {
                view: views[o.index].view.id.clone(),
                group,
                expected: exp,
                used,
                rms_px: (used > 0).then(|| (sq / used as f64).sqrt()),
            });
        }
    }
    if out.used > 0 {
        out.rms_px = (ss / out.used as f64).sqrt();
    }
    if expected > 0 {
        out.support = (out.used as f64 / expected as f64).min(1.0);
    }
    out
}

fn split_half(prob: &Problem, fit: &Fit, live: &[&ViewState], center: &V3) -> Result<Option<Vec<f64>>> {
    if live.len() < 8 {
        return Ok(None);
    }
    let (order, _) = arc_of(&live.iter().map(|v| v.proj.center).collect::<Vec<_>>(), center);
    let (a, b) = order.split_at(order.len() / 2);
    let run = |ids: &[usize]| {
        let mut half: Vec<ViewState> = ids.iter().map(|&i| live[i].clone()).collect();
        optimize(prob, &mut half, &fit.x, true)
    };
    let (Some(a), Some(b)) = (run(a)?, run(b)?) else { return Ok(None) };
    // The difference of two halves has twice the sigma of their mean.
    Ok(Some(prob.ctx.free.index.iter().map(|&f| (a.x[f] - b.x[f]).abs() / 2.0).collect()))
}

fn failure(s: &Summary, arc: f64, all_dominated: bool) -> Option<String> {
    if s.support < 0.1 {
        Some(format!("only {:.0}% of expected edge samples support the fit", 100.0 * s.support))
    } else if s.used < 20 {
        Some(format!("only {} edge samples support the fit", s.used))
    } else if arc < MIN_ARC_DEG {
        Some(format!("views span {arc:.0} degrees of arc"))
    } else if all_dominated {
        Some("every parameter is held by its prior".into())
    } else {
        None
    }
}

fn cautions(prob: &Problem, fit: &Fit, s: &Summary, views: usize, arc: f64) -> Vec<String> {
    let mut weak = Vec::new();
    if s.support < 0.35 {
        weak.push(format!("low edge support {:.0}%", 100.0 * s.support));
    }
    if views < 6 {
        weak.push(format!("only {views} views"));
    }
    if arc < 30.0 {
        weak.push(format!("short arc of {arc:.0} degrees"));
    }
    if s.rms_px > 2.5 * prob.px_unit {
        weak.push(format!("residual {:.1} px", s.rms_px));
    }
    if fit.pose_scale > 3.0 {
        weak.push(format!("view offsets {:.1}x the expected pose error", fit.pose_scale));
    }
    for &f in &prob.ctx.free.index {
        let p = &prob.params[f];
        if p.min.is_some_and(|m| fit.x[f] <= m) || p.max.is_some_and(|m| fit.x[f] >= m) {
            weak.push(format!("{} is at its bound", p.name));
        }
    }
    weak
}

pub(super) fn report(
    prob: &Problem,
    fit: &Fit,
    views: &[ViewState],
    opt: &EdgeOptions,
) -> Result<EdgeSolution> {
    let free = &prob.ctx.free.index;
    let (p, n) = (free.len(), prob.params.len());
    let fail = |reason: String| Ok(failed(prob.params, reason, prob.ctx.gsd));
    let mut sys = accumulate(p, views, &fit.obs, &fit.gauges);
    sys.widen_pose(fit.pose_scale);
    let live_obs: Vec<&ViewObs> = sys.blocks.iter().map(|b| b.obs).collect();
    let live: Vec<&ViewState> = live_obs.iter().map(|o| &views[o.index]).collect();
    if live.len() < MIN_VIEWS {
        return fail("edges support the fit in fewer than two views".into());
    }
    let red = reduce(&sys);
    let resp = translation_response(&sys);
    let rhs = prob.prior_rhs(&fit.x);
    let prior = Prior { precision: &prob.prior, rhs: &rhs };
    let Some(cov) = solve_reduced(&sys, &red, &prior, &resp.gauge, 1e-10, true).and_then(|s| s.cov) else {
        return fail("the normal equations are singular".into());
    };
    let lin = Linear { prob, sys, red, resp, cov };
    let loose = lin.unobservable();
    if !loose.is_empty() {
        return fail(format!("edges do not determine {}; fix or give a prior", loose.join(", ")));
    }

    let center = prob.ctx.model.center(&fit.x);
    let eff = measure_effects(&live_obs, &prob.ctx.free, &fit.x)?;
    let (cov, formal) = lin.covariance(views, &center);
    if !cov.a.iter().all(|v| v.is_finite()) {
        return fail("covariance is not finite".into());
    }
    let mut full = vec![0.0; n * n];
    for (i, &fi) in free.iter().enumerate() {
        for (j, &fj) in free.iter().enumerate() {
            full[fi * n + fj] = cov.at(i, j);
        }
    }
    let sigma: Vec<f64> = (0..p).map(|i| cov.at(i, i).max(0.0).sqrt()).collect();

    let sum = summarize(&fit.obs, views);
    let rel = opt.scale_sigma_ppm.unwrap_or(0.0) * 1e-6;
    let gsd_m =
        median(&mut live.iter().map(|v| v.view.camera.gsd(&v.view.lens, &center)).collect::<Vec<_>>());
    let (_, arc_deg) = arc_of(&live.iter().map(|v| v.proj.center).collect::<Vec<_>>(), &center);
    let params: Vec<&EdgeParam> = free.iter().map(|&f| &prob.params[f]).collect();
    let dominated = lin.prior_dominated(&eff, sum.base_views >= live.len().min(3));

    let mut out = EdgeSolution {
        status: Status::Ok,
        values: fit.x.clone(),
        cov: full,
        sigma_m: axis_sigma(&params, &eff, &sigma, SYSTEMATIC_PX * gsd_m * prob.px_unit, rel),
        split_half_m: None,
        prior_dominated: dominated,
        views: live.iter().map(|v| v.view.id.clone()).collect(),
        offsets: live.iter().map(|v| (v.view.id.clone(), v.offset)).collect(),
        groups: None,
        arc_deg,
        gsd_m,
        rms_px: sum.rms_px,
        support: sum.support,
        reason: None,
    };
    if let Some(reason) = failure(&sum, arc_deg, out.prior_dominated.len() == p) {
        out.status = Status::Failed;
        out.reason = Some(reason);
        out.groups = Some(sum.groups);
        return Ok(out);
    }
    let mut weak = cautions(prob, fit, &sum, live.len(), arc_deg);
    out.groups = Some(sum.groups);
    if opt.split_half {
        if let Some(d) = split_half(prob, fit, &live, &center)? {
            out.split_half_m = Some(axis_sigma(&params, &eff, &d, 1e-4, rel));
            // View clustering folds this disagreement into `sigma`, so judge against
            // `formal`. Differences under a pixel are not worth a warning.
            let worst = (0..p)
                .map(|i| {
                    let floor =
                        if params[i].unit == Unit::Meters { 0.25 * gsd_m * prob.px_unit } else { 0.0 };
                    d[i] / formal[i].max(floor).max(1e-12)
                })
                .fold(0.0, f64::max);
            if worst > 4.0 {
                weak.push(format!("halves of the arc disagree by {worst:.1} sigma"));
            }
        }
    }
    if !weak.is_empty() {
        out.status = Status::Weak;
        out.reason = Some(weak.join("; "));
    }
    Ok(out)
}
