//! Bars seen in one view and running along it, whose length trades against
//! an undeclared height difference between their ends.
use super::Fit;
use crate::geom::{row, sub, Camera};
use crate::problem::{Bar, Compiled, RectOrient};
use std::collections::{HashMap, HashSet};

/// Least sensitivity (metres of length per metre of height error) worth reporting.
const MIN_SENSITIVITY: f64 = 0.4;

/// One declared relation z[a] − z[b], or z[a] against the datum when b is None.
struct Tie {
    a: usize,
    b: Option<usize>,
}

fn ties(c: &Compiled) -> Vec<Tie> {
    let mut out = vec![];
    let datum = (!c.abs_z).then_some(c.datum_ref);
    let mut group = |refs: &[usize]| {
        for &r in refs.iter().skip(1) {
            out.push(Tie { a: r, b: Some(refs[0]) });
        }
    };
    for l in &c.levels {
        group(&l.refs);
    }
    for rc in &c.rects {
        let [p0, p1, p2, p3] = rc.pts;
        match rc.orient {
            RectOrient::Horizontal => group(&rc.pts),
            RectOrient::Vertical => {
                group(&[p0, p1]);
                group(&[p3, p2]);
            }
            RectOrient::Any => {}
        }
    }
    for l in &c.levels {
        let is_datum = !c.abs_z && Some(&l.name) == c.datum_name.as_ref();
        if l.z.is_some() && !is_datum {
            out.push(Tie { a: l.refs[0], b: datum });
        }
    }
    for k in &c.controls {
        if k.z.is_some() {
            out.push(Tie { a: k.r, b: None });
        }
    }
    out.retain(|t| t.b != Some(t.a));
    out
}

/// Whether declared height ties connect z[a] and z[b], so that the fit
/// carries their uncertainty into the reported errors.
fn rise_declared(c: &Compiled, a: usize, b: usize) -> bool {
    // Node None is the absolute datum.
    let mut adjacency: HashMap<Option<usize>, Vec<Option<usize>>> = HashMap::new();
    for t in ties(c) {
        adjacency.entry(Some(t.a)).or_default().push(t.b);
        adjacency.entry(t.b).or_default().push(Some(t.a));
    }
    let mut reached = HashSet::from([Some(a)]);
    let mut stack = vec![Some(a)];
    while let Some(node) = stack.pop() {
        if node == Some(b) {
            return true;
        }
        for &next in adjacency.get(&node).into_iter().flatten() {
            if reached.insert(next) {
                stack.push(next);
            }
        }
    }
    false
}

/// Metres the fitted length moves per metre of error in the rise between its ends.
fn sensitivity(fit: &Fit, cam: &Camera, bar: &Bar) -> Option<f64> {
    let fwd = row(&cam.r, 2);
    let fh = fwd[0].hypot(fwd[1]);
    let d = sub(&fit.at(bar.b), &fit.at(bar.a));
    let plan = d[0].hypot(d[1]);
    if fh < 1e-6 || plan < 1e-6 {
        return None;
    }
    let along = ((d[0] * fwd[0] + d[1] * fwd[1]) / (plan * fh)).abs();
    Some(fh / fwd[2].abs().max(0.05) * along)
}

fn sole_view(c: &Compiled, bar: &Bar) -> Option<usize> {
    let mut views =
        (0..c.nv()).filter(|v| c.seen[*v].contains_key(&bar.a) || c.seen[*v].contains_key(&bar.b));
    let v = views.next()?;
    (views.next().is_none() && c.seen[v].contains_key(&bar.a) && c.seen[v].contains_key(&bar.b)).then_some(v)
}

pub(super) fn bar_warnings(fit: &Fit, cams: &[Camera]) -> Vec<String> {
    let c = &fit.c;
    let mut out = vec![];
    for b in &c.bars {
        let Some(v) = sole_view(c, b) else { continue };
        if c.angles.iter().any(|t| t.contains(&b.a) && t.contains(&b.b)) {
            continue;
        }
        let Some(per_m) = sensitivity(fit, &cams[v], b).filter(|s| *s > MIN_SENSITIVITY) else { continue };
        if rise_declared(c, b.a, b.b) {
            continue;
        }
        out.push(format!("BAR ALONG THE VIEW: bar \"{}\" is in view \"{}\" alone and runs along it: every 0.1 m its ends differ in height changes it by {:.2} m ({:.1}%), and every length scaled from it. Pick both ends at one height (tyres on the ground, both ends of a roof) and put them in one level group, put each end in a level group with its z, or take the scale from an object across the view", b.name, c.views[v], per_m * 0.1, per_m * 10.0 / b.l));
    }
    out
}
