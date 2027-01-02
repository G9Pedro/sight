//! Levenberg-Marquardt over the graph.
use super::assemble::System;
use super::factor::Node;
use super::layout::Layout;
use super::linearize::miss;
use super::place::place;
use super::state::State;
use super::Graph;
use crate::error::{Error, Result};
use crate::geom::{add, V3};
use crate::scheduler::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub max_iterations: usize,
    /// Stop when a step lowers the cost by less than this share, and by less than `settled`.
    pub tolerance: f64,
    /// Largest decrease in cost, in squared sigmas, that still counts as settled.
    pub settled: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { max_iterations: 60, tolerance: 1e-6, settled: 0.01 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    pub initial: f64,
    pub cost: f64,
    pub iterations: usize,
    pub converged: bool,
}

const MAX_DAMPING: f64 = 1e10;

pub(super) fn cost(g: &Graph, l: &Layout, s: &State) -> Option<f64> {
    let track = |t: usize| -> Option<f64> {
        let t = &g.tracks()[t];
        let c = &g.classes[t.class];
        let x = &s.points[t.point];
        g.seen(t).iter().map(|o| Some(c.loss.cost(miss(s, x, o, c.scale)?))).sum()
    };
    let mut total: f64 = l
        .landmarks
        .par_iter_min(256)
        .map(|m| m.tracks.iter().map(|&t| track(t)).sum::<Option<f64>>())
        .collect::<Option<Vec<f64>>>()?
        .iter()
        .sum();
    for &t in &l.tracks {
        total += track(t)?;
    }
    for f in g.factors.iter().filter(|f| f.active) {
        total += f.loss.cost(f.whitened(s)?.iter().map(|v| v * v).sum());
    }
    total.is_finite().then_some(total)
}

fn moved(l: &Layout, s: &State, dx: &[f64], dp: &[V3]) -> Option<State> {
    let mut next = s.clone();
    for b in &l.blocks {
        let d = &dx[b.start..b.start + b.len];
        match b.node {
            Node::Camera(c) => next.move_camera(c, d),
            Node::Point(p) => next.points[p] = add(&next.points[p], &[d[0], d[1], d[2]], 1.),
            Node::Var(v) => next.vars[v].value.iter_mut().zip(d).for_each(|(x, d)| *x += d),
            Node::Lens(g) => {
                for (&t, d) in l.terms[g].iter().zip(d) {
                    next.groups[g].offset[t] += d;
                }
                if !next.group_within_bounds(g) {
                    return None;
                }
                next.refresh_group(g);
            }
        }
    }
    for (m, d) in l.landmarks.iter().zip(dp) {
        next.points[m.point] = add(&next.points[m.point], d, 1.);
    }
    Some(next)
}

pub(super) fn descend(g: &Graph, l: &Layout, s: &mut State, set: &Settings) -> Result<Outcome> {
    let build = |s: &State| {
        System::new(g, l, s, true)
            .ok_or_else(|| Error::Geometry("graph: evidence cannot be evaluated at this state".into()))
    };
    let mut sys = build(s)?;
    let mut out = Outcome { initial: sys.cost, cost: sys.cost, iterations: 0, converged: false };
    let (mut lambda, mut grow) = (1e-4, 2.);
    while out.iterations < set.max_iterations {
        out.iterations += 1;
        let mut accepted = false;
        let placed = place(g, l, s);
        if placed > 0. {
            sys = build(s)?;
            out.cost = sys.cost;
        }
        while lambda < MAX_DAMPING {
            let trial = sys.reduce(l, lambda).and_then(|r| {
                let mut dx = r.solve(lambda)?;
                let mut dp = r.recover(l, &sys, &dx);
                let predicted = sys.predicted(l, &dx, &dp);
                if let Some(gauge) = &g.gauge {
                    gauge.hold(l, s, &mut dx, &mut dp);
                }
                let next = moved(l, s, &dx, &dp)?;
                let c = cost(g, l, &next)?;
                (c <= sys.cost).then_some((next, c, predicted))
            });
            let Some((next, c, predicted)) = trial else {
                lambda *= grow;
                grow *= 2.;
                continue;
            };
            let gain = sys.cost - c;
            let rho = if predicted > 0. { gain / predicted } else { 1. };
            lambda = (lambda * (1. - (2. * rho - 1.).powi(3)).max(1. / 3.)).max(1e-12);
            grow = 2.;
            *s = next;
            out.cost = c;
            if gain + placed <= (set.tolerance * (1. + c)).min(set.settled) {
                out.converged = true;
                return Ok(out);
            }
            sys = build(s)?;
            accepted = true;
            break;
        }
        if !accepted && placed > (set.tolerance * (1. + out.cost)).min(set.settled) {
            lambda = 1e-4;
            grow = 2.;
            continue;
        }
        if !accepted {
            // No step, however short, lowers the cost.
            out.converged = true;
            return Ok(out);
        }
    }
    Ok(out)
}

impl Graph {
    /// Moves the state to the minimum of the active evidence.
    pub fn solve(&mut self, set: &Settings) -> Result<Outcome> {
        self.validate()?;
        let l = Layout::new(self);
        let mut s = self.state.clone();
        let out = descend(self, &l, &mut s, set)?;
        self.state = s;
        Ok(out)
    }
}
