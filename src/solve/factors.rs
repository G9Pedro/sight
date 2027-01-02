//! Fitting and reporting of edge factors, silhouettes and bounds.
use super::*;
#[cfg(not(target_arch = "wasm32"))]
use crate::problem::bounds::Bound;
use crate::problem::bounds::BOUND_CONFLICT_SIGMA;

impl Fit {
    /// Whether some bound is violated by more than its tolerance allows.
    pub fn bound_conflict(&self) -> bool {
        self.c.factors.bounds.iter().any(|b| {
            b.excess(self.prob.bounded_value(&self.c, &self.p, b.quantity)).abs()
                > BOUND_CONFLICT_SIGMA * b.sigma
        })
    }
}

/// The side of a silhouette is read from the starting guess. Read it again from the fit.
pub(super) fn resettle_silhouettes(c: &Compiled, prob: &mut Problem, p: Vec<f64>) -> Vec<f64> {
    if c.cylinders.iter().all(|cy| cy.silhouettes.is_empty()) {
        return p;
    }
    let mut trial = prob.clone();
    let q = trial.reseed_silhouettes(c, &p);
    let (q, cost) = lm_sparse(c, &trial, &q, 160);
    if cost < cost_of(c, prob, &p) {
        *prob = trial;
        q
    } else {
        p
    }
}

/// Keep only what one view can carry when that view is fitted alone.
pub(super) fn restrict_to_view(sub: &mut Scene, view: &str) {
    for cy in sub.cylinders.values_mut() {
        cy.silhouettes.retain(|k, _| k == view);
        if cy.axis_point.is_none() && cy.axis_ends.is_none() {
            cy.silhouettes.clear();
        }
    }
    sub.cylinders.retain(|_, cy| !cy.limbs.is_empty() || !cy.silhouettes.is_empty());
    for e in &mut sub.edges {
        e.seen.retain(|k, _| k == view);
    }
    sub.edges.retain(|e| !e.seen.is_empty());
    let (circles, cylinders) = (&sub.circles, &sub.cylinders);
    sub.bounds
        .retain(|b| b.kind() != "diameter" || circles.contains_key(&b.a) || cylinders.contains_key(&b.a));
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn describe_cylinder(fit: &Fit, i: usize, out: &mut Value) {
    let cy = &fit.c.cylinders[i];
    if cy.silhouettes.is_empty() {
        return;
    }
    out["silhouettes"] = json!(cy.silhouettes.len());
    if let (Some(a), Some(b)) = (cy.axis_point, cy.axis_end) {
        out["axis"] = json!([fit.at(a).map(r3), fit.at(b).map(r3)]);
    }
    let mut sources: Vec<&str> = cy.silhouettes.iter().filter_map(|s| s.source.as_deref()).collect();
    sources.sort_unstable();
    sources.dedup();
    if !sources.is_empty() {
        out["sources"] = json!(sources);
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn report_factors(fit: &Fit, cams: &[Camera], out: &mut Value) {
    let (c, prob, p) = (&fit.c, &fit.prob, &fit.p);
    if !c.factors.edges.is_empty() {
        let edges: Vec<Value> = c
            .factors
            .edges
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let m = prob.edge_misfit(c, p, cams, i);
                let mut o = json!({
                    "name": e.name,
                    "a": c.refs[e.a],
                    "b": c.refs[e.b],
                    "samples": m.count,
                    "rmsPx": r3(m.rms()),
                });
                if let Some(s) = &e.source {
                    o["source"] = json!(s);
                }
                o
            })
            .collect();
        out["edges"] = json!(edges);
    }
    if !c.factors.bounds.is_empty() {
        out["bounds"] = json!(c.factors.bounds.iter().map(|b| describe_bound(fit, b)).collect::<Vec<_>>());
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn describe_bound(fit: &Fit, b: &Bound) -> Value {
    let value = fit.prob.bounded_value(&fit.c, &fit.p, b.quantity);
    let excess = b.excess(value).abs();
    let status = if excess > BOUND_CONFLICT_SIGMA * b.sigma {
        "conflict"
    } else if excess > 0.0 {
        "held"
    } else {
        "clear"
    };
    let mut o = json!({ "name": b.name, "kind": b.kind });
    if let Some(lo) = b.min {
        o["minM"] = json!(lo);
    }
    if let Some(hi) = b.max {
        o["maxM"] = json!(hi);
    }
    o["sigmaM"] = json!(b.sigma);
    o["valueM"] = r3(value);
    o["excessM"] = r3(excess);
    o["status"] = json!(status);
    if let Some(s) = &b.source {
        o["source"] = json!(s);
    }
    o
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn bound_warnings(fit: &Fit) -> Vec<String> {
    let mut out = vec![];
    for b in &fit.c.factors.bounds {
        let value = fit.prob.bounded_value(&fit.c, &fit.p, b.quantity);
        let excess = b.excess(value);
        if excess.abs() > BOUND_CONFLICT_SIGMA * b.sigma {
            let (word, limit) = if excess < 0.0 { ("at least", b.min) } else { ("at most", b.max) };
            out.push(format!(
                "BOUND CONFLICT: \"{}\" should be {word} {} m but the fit makes it {value:.3} m. Check the bound, its source and the points it names",
                b.name,
                limit.unwrap_or(value)
            ));
        }
    }
    out
}
