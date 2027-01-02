//! Exact motion of the whole scene. Damping each parameter on its own holds this motion back when
//! the factors that place the scene are much looser than the sightings that shape it.
use super::factor::{Factor, Node};
use super::gauge::{extent, Gauge, MODES};
use super::layout::Layout;
use super::small::eig;
use super::state::{Pose, State};
use super::Graph;
use crate::geom::{add, mul3, mv3, rodrigues, sub, tr3, M3, V3};

type Modes = [f64; MODES];

const ROUNDS: usize = 10;
/// Central difference, as a share of the scene's radius.
const NUDGE: f64 = 1e-6;
/// Directions weaker than this share of the strongest are left alone.
const FREE: f64 = 1e-10;
/// Decrease in cost below which further rounds are pointless.
const DONE: f64 = 1e-9;

/// The factors that depend on where the scene is, and the parts of the state they read.
struct Placed<'a> {
    factors: Vec<&'a Factor>,
    cameras: Vec<usize>,
    points: Vec<usize>,
    pivot: V3,
    unit: Modes,
}

struct Motion {
    pivot: V3,
    turn: M3,
    back: M3,
    k: f64,
    shift: V3,
}

impl Motion {
    fn new(pivot: V3, d: &Modes) -> Motion {
        let turn = rodrigues(&[d[3], d[4], d[5]]);
        Motion { pivot, turn, back: tr3(&turn), k: d[6].exp(), shift: [d[0], d[1], d[2]] }
    }
    fn point(&self, x: &V3) -> V3 {
        add(&add(&self.pivot, &mv3(&self.turn, &sub(x, &self.pivot)), self.k), &self.shift, 1.)
    }
    fn pose(&self, c: &Pose) -> Pose {
        Pose { center: self.point(&c.center), r_w2c: mul3(&c.r_w2c, &self.back), ..*c }
    }
}

fn squares(r: &[f64]) -> f64 {
    r.iter().map(|v| v * v).sum()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Placed<'_> {
    fn modes(&self, c: &Modes) -> Modes {
        std::array::from_fn(|k| c[k] * self.unit[k])
    }

    fn set(&self, s: &mut State, from: &(Vec<Pose>, Vec<V3>), c: &Modes) {
        let m = Motion::new(self.pivot, &self.modes(c));
        for (&i, p) in self.cameras.iter().zip(&from.0) {
            s.cameras[i] = m.pose(p);
        }
        for (&i, x) in self.points.iter().zip(&from.1) {
            s.points[i] = m.point(x);
        }
    }

    fn restore(&self, s: &mut State, from: &(Vec<Pose>, Vec<V3>)) {
        self.cameras.iter().zip(&from.0).for_each(|(&i, p)| s.cameras[i] = *p);
        self.points.iter().zip(&from.1).for_each(|(&i, x)| s.points[i] = *x);
    }

    fn residuals(&self, s: &State) -> Option<Vec<Vec<f64>>> {
        self.factors.iter().map(|f| f.whitened(s)).collect()
    }

    fn cost(&self, r: &[Vec<f64>]) -> f64 {
        self.factors.iter().zip(r).map(|(f, r)| f.loss.cost(squares(r))).sum()
    }

    /// Normal equations over the scaled modes.
    fn system(
        &self,
        s: &mut State,
        from: &(Vec<Pose>, Vec<V3>),
        r: &[Vec<f64>],
    ) -> Option<([f64; 49], Modes)> {
        let mut slopes = vec![];
        for k in 0..MODES {
            let mut at = |h: f64| {
                let mut c = [0.; MODES];
                c[k] = h;
                self.set(s, from, &c);
                self.residuals(s)
            };
            slopes.push((at(NUDGE)?, at(-NUDGE)?));
        }
        let (mut h, mut g) = ([0.; 49], [0.; MODES]);
        for (f, (factor, r)) in self.factors.iter().zip(r).enumerate() {
            let w = factor.loss.weight(squares(r));
            for (i, &ri) in r.iter().enumerate() {
                let j: Modes =
                    std::array::from_fn(|k| (slopes[k].0[f][i] - slopes[k].1[f][i]) / (2. * NUDGE));
                for a in 0..MODES {
                    g[a] += w * j[a] * ri;
                    for b in 0..MODES {
                        h[a * MODES + b] += w * j[a] * j[b];
                    }
                }
            }
        }
        Some((h, g))
    }

    /// Orthonormal directions in scaled modes that the gauge holds.
    fn held(&self, gauge: Option<&Gauge>) -> Vec<Modes> {
        let mut out: Vec<Modes> = vec![];
        for m in gauge.map_or(&[][..], |g| &g.held) {
            let mut v: Modes = std::array::from_fn(|k| m[k] / self.unit[k]);
            let size = dot(&v, &v).sqrt();
            for u in &out {
                let c = dot(u, &v);
                v.iter_mut().zip(u).for_each(|(v, u)| *v -= c * u);
            }
            let left = dot(&v, &v).sqrt();
            if left > 1e-9 * size {
                out.push(v.map(|x| x / left));
            }
        }
        out
    }
}

/// Removes the held directions from the normal equations.
fn restrict(h: &mut [f64; 49], g: &mut Modes, held: &[Modes]) {
    let free = |v: &mut [f64]| {
        for u in held {
            let c = dot(u, v);
            v.iter_mut().zip(u).for_each(|(v, u)| *v -= c * u);
        }
    };
    free(g);
    for _ in 0..2 {
        h.chunks_mut(MODES).for_each(free);
        for a in 0..MODES {
            for b in a + 1..MODES {
                h.swap(a * MODES + b, b * MODES + a);
            }
        }
    }
}

fn step(h: &[f64; 49], g: &Modes) -> Modes {
    let (values, vectors) = eig(h, MODES);
    let top = values.iter().copied().fold(0., f64::max);
    let mut c = [0.; MODES];
    for (v, e) in values.iter().zip(&vectors).filter(|(v, _)| **v > FREE * top) {
        let k = -dot(e, g) / v;
        c.iter_mut().zip(e).for_each(|(c, e)| *c += k * e);
    }
    c
}

/// Moves the whole scene to where the factors fit best. Returns the decrease in their cost.
pub(super) fn place(g: &Graph, l: &Layout, s: &mut State) -> f64 {
    if s.cameras.iter().any(|c| c.fixed) || g.gauge.as_ref().is_some_and(|g| g.held.len() >= MODES) {
        return 0.;
    }
    let placed_by = |f: &&Factor| {
        f.active && f.measure.nodes().iter().any(|n| matches!(n, Node::Camera(_) | Node::Point(_)))
    };
    let factors: Vec<&Factor> = g.factors.iter().filter(placed_by).collect();
    if factors.is_empty() {
        return 0.;
    }
    let mut nodes: Vec<Node> = factors.iter().flat_map(|f| f.measure.nodes().iter().copied()).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let (mid, radius) = extent(s);
    let radius = radius.max(1e-3 * l.depth);
    let p = Placed {
        factors,
        cameras: nodes
            .iter()
            .copied()
            .filter_map(|n| if let Node::Camera(c) = n { Some(c) } else { None })
            .collect(),
        points: nodes
            .iter()
            .copied()
            .filter_map(|n| if let Node::Point(i) = n { Some(i) } else { None })
            .collect(),
        pivot: g.gauge.as_ref().map_or(mid, |g| g.pivot),
        unit: std::array::from_fn(|k| if k < 3 { radius } else { 1. }),
    };
    let held = p.held(g.gauge.as_ref());
    let mut gain = 0.;
    for _ in 0..ROUNDS {
        let Some(r) = p.residuals(s) else { break };
        let before = p.cost(&r);
        let from = (
            p.cameras.iter().map(|&c| s.cameras[c]).collect::<Vec<_>>(),
            p.points.iter().map(|&i| s.points[i]).collect::<Vec<_>>(),
        );
        let system = p.system(s, &from, &r);
        let mut c = system.map_or([0.; MODES], |(mut h, mut g)| {
            restrict(&mut h, &mut g, &held);
            step(&h, &g)
        });
        let mut drop = 0.;
        for _ in 0..8 {
            p.set(s, &from, &c);
            let after = p.residuals(s).map_or(f64::INFINITY, |r| p.cost(&r));
            if after < before {
                drop = before - after;
                break;
            }
            c = c.map(|v| 0.5 * v);
        }
        p.restore(s, &from);
        if drop <= DONE {
            break;
        }
        Gauge::apply(s, &p.pivot, &p.modes(&c));
        gain += drop;
    }
    gain
}
