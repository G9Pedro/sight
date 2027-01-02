//! Normal equations, with independent points eliminated.
use super::factor::Node;
use super::layout::{Landmark, Layout, NONE};
use super::linearize::{linearize, project, Linear, Part};
use super::small::{outer, pseudo_inverse};
use super::state::State;
use super::Graph;
use crate::geom::{add, dot, mv3, M3, V3};
use crate::linalg::direct::{Factor as Cholesky, SparseSym, Symbolic};
use crate::scheduler::prelude::*;
use std::sync::Arc;

/// Normal equations of one eliminated point.
#[derive(Clone)]
pub(super) struct Local {
    pub v: M3,
    pub g: V3,
    /// Coupling with each column of the landmark.
    pub w: Vec<V3>,
}

pub(super) struct Accumulator {
    pub cells: Vec<f64>,
    pub g: Vec<f64>,
    pub cost: f64,
}

impl Accumulator {
    fn new(l: &Layout) -> Self {
        Accumulator { cells: vec![0.; l.cells.size], g: vec![0.; l.n], cost: 0. }
    }

    fn merge(mut self, o: Accumulator) -> Self {
        self.cells.iter_mut().zip(&o.cells).for_each(|(a, b)| *a += b);
        self.g.iter_mut().zip(&o.g).for_each(|(a, b)| *a += b);
        self.cost += o.cost;
        self
    }

    fn diagonal(&mut self, l: &Layout, b: usize, j: &[f64], r: f64) {
        let (at, start, n) = (l.cells.at(b, b), l.blocks[b].start, j.len());
        for i in 0..n {
            self.g[start + i] += j[i] * r;
            let row = &mut self.cells[at + i * n..at + (i + 1) * n];
            for k in i..n {
                row[k] += j[i] * j[k];
            }
        }
    }

    fn cross(&mut self, l: &Layout, a: usize, ja: &[f64], b: usize, jb: &[f64]) {
        let (a, ja, b, jb) = if a <= b { (a, ja, b, jb) } else { (b, jb, a, ja) };
        let (at, n) = (l.cells.at(a, b), jb.len());
        for (i, &x) in ja.iter().enumerate() {
            let row = &mut self.cells[at + i * n..at + (i + 1) * n];
            for (c, y) in row.iter_mut().zip(jb) {
                *c += x * y;
            }
        }
    }

    /// Adds one residual row over several blocks.
    fn row(&mut self, l: &Layout, parts: &[(usize, &[f64])], r: f64) {
        for (i, &(a, ja)) in parts.iter().enumerate() {
            if a == NONE {
                continue;
            }
            self.diagonal(l, a, ja, r);
            for &(b, jb) in &parts[i + 1..] {
                if b != NONE {
                    self.cross(l, a, ja, b, jb);
                }
            }
        }
    }
}

fn offset(m: &Landmark, b: usize) -> usize {
    m.blocks.binary_search(&b).map_or(0, |k| m.offsets[k])
}

fn couple(local: &mut Local, at: usize, j: &[f64], p: &V3) {
    for (w, &x) in local.w[at..].iter_mut().zip(j) {
        *w = add(w, p, x);
    }
}

fn point_part(p: &Part, i: usize) -> V3 {
    let r = p.row(i);
    [r[0], r[1], r[2]]
}

fn local(
    g: &Graph,
    l: &Layout,
    s: &State,
    m: &Landmark,
    factors: &[Option<Linear>],
    exact: bool,
    acc: &mut Accumulator,
) -> Option<Local> {
    let mut out = Local { v: [0.; 9], g: [0.; 3], w: vec![[0.; 3]; m.width] };
    let x = &s.points[m.point];
    for &t in &m.tracks {
        let t = &g.tracks()[t];
        for o in g.seen(t) {
            let p = project(g, l, s, t.class, x, o, exact)?;
            acc.cost += p.cost;
            let cam = o.camera as usize;
            let [c, lens] = l.sighting_blocks(g, cam);
            let nl = l.terms[s.group_of(cam)].len();
            let oc = if c != NONE { offset(m, c) } else { 0 };
            let ol = if lens != NONE { offset(m, lens) } else { 0 };
            for i in 0..2 {
                let (jp, r) = (&p.point[i], p.r[i]);
                outer(&mut out.v, jp, 1.);
                out.g = add(&out.g, jp, r);
                acc.row(l, &[(c, &p.pose[i]), (lens, &p.lens[i][..nl])], r);
                if c != NONE {
                    couple(&mut out, oc, &p.pose[i], jp);
                }
                if lens != NONE {
                    couple(&mut out, ol, &p.lens[i][..nl], jp);
                }
            }
        }
    }
    for &f in &m.factors {
        let lin = factors[f].as_ref()?;
        acc.cost += lin.cost;
        let own = lin.parts.iter().find(|p| p.node == Node::Point(m.point))?;
        let mut row = Vec::with_capacity(lin.parts.len());
        for (i, &r) in lin.r.iter().enumerate() {
            let jp = point_part(own, i);
            outer(&mut out.v, &jp, 1.);
            out.g = add(&out.g, &jp, r);
            row.clear();
            for p in lin.parts.iter().filter(|p| p.block != NONE) {
                row.push((p.block, p.row(i)));
                couple(&mut out, offset(m, p.block), p.row(i), &jp);
            }
            acc.row(l, &row, r);
        }
    }
    Some(out)
}

fn chunks(n: usize) -> Vec<std::ops::Range<usize>> {
    let k = crate::scheduler::current_num_threads().clamp(1, 8).min(n / 256 + 1);
    (0..k).map(|i| i * n / k..(i + 1) * n / k).collect()
}

fn gather(parts: Vec<Accumulator>, l: &Layout) -> Accumulator {
    parts.into_iter().reduce(Accumulator::merge).unwrap_or_else(|| Accumulator::new(l))
}

/// Undamped normal equations at one state.
pub(super) struct System {
    direct: Accumulator,
    pub locals: Vec<Local>,
    pub cost: f64,
}

impl System {
    pub fn new(g: &Graph, l: &Layout, s: &State, exact: bool) -> Option<System> {
        let mut scratch = s.clone();
        let mut factors: Vec<Option<Linear>> = (0..g.factors.len()).map(|_| None).collect();
        for (i, f) in g.factors.iter().enumerate() {
            if f.active {
                factors[i] = Some(linearize(g, l, &mut scratch, i)?);
            }
        }
        let parts: Vec<Option<(Accumulator, Vec<Local>)>> = chunks(l.landmarks.len())
            .into_par_iter()
            .map(|range| {
                let mut acc = Accumulator::new(l);
                let mut out = Vec::with_capacity(range.len());
                for m in &l.landmarks[range] {
                    out.push(local(g, l, s, m, &factors, exact, &mut acc)?);
                }
                Some((acc, out))
            })
            .collect();
        let mut acc = Accumulator::new(l);
        let mut locals = Vec::with_capacity(l.landmarks.len());
        for p in parts {
            let (a, out) = p?;
            acc = acc.merge(a);
            locals.extend(out);
        }
        for &t in &l.tracks {
            let t = &g.tracks()[t];
            for o in g.seen(t) {
                let p = project(g, l, s, t.class, &s.points[t.point], o, exact)?;
                acc.cost += p.cost;
                let cam = o.camera as usize;
                let [c, lens] = l.sighting_blocks(g, cam);
                let nl = l.terms[s.group_of(cam)].len();
                for i in 0..2 {
                    let row: [(usize, &[f64]); 3] =
                        [(c, &p.pose[i]), (lens, &p.lens[i][..nl]), (l.point[t.point], &p.point[i])];
                    acc.row(l, &row, p.r[i]);
                }
            }
        }
        for &f in &l.factors {
            let lin = factors[f].as_ref()?;
            acc.cost += lin.cost;
            for (i, &r) in lin.r.iter().enumerate() {
                let row: Vec<(usize, &[f64])> = lin.parts.iter().map(|p| (p.block, p.row(i))).collect();
                acc.row(l, &row, r);
            }
        }
        let cost = acc.cost;
        cost.is_finite().then_some(System { direct: acc, locals, cost })
    }

    /// The direct system with every landmark eliminated under damping `lambda`.
    pub fn reduce(&self, l: &Layout, lambda: f64) -> Option<Reduced> {
        let inverse: Vec<M3> = self
            .locals
            .iter()
            .map(|p| {
                let mut v = p.v;
                for i in 0..3 {
                    v[4 * i] *= 1. + lambda;
                }
                pseudo_inverse(&v)
            })
            .collect();
        let parts: Vec<Accumulator> = chunks(l.landmarks.len())
            .into_par_iter()
            .map(|range| {
                let mut acc = Accumulator::new(l);
                let mut y: Vec<V3> = vec![];
                for k in range {
                    eliminate(l, &l.landmarks[k], &self.locals[k], &inverse[k], &mut y, &mut acc);
                }
                acc
            })
            .collect();
        let mut acc = gather(parts, l);
        acc.cells.iter_mut().zip(&self.direct.cells).for_each(|(a, b)| *a += b);
        acc.g.iter_mut().zip(&self.direct.g).for_each(|(a, b)| *a += b);
        let (a, sym) = l.cells.matrix(&acc.cells)?;
        a.is_finite().then_some(Reduced { a, g: acc.g, sym, inverse })
    }

    /// Decrease in cost that the linear model predicts for a step.
    pub fn predicted(&self, l: &Layout, dx: &[f64], dp: &[V3]) -> f64 {
        let mut sum: f64 = self.direct.g.iter().zip(dx).map(|(g, d)| -2. * g * d).sum();
        sum -= l.cells.quad(&l.blocks, &self.direct.cells, dx);
        for ((m, p), d) in l.landmarks.iter().zip(&self.locals).zip(dp) {
            let pull = l.columns(m).zip(&p.w).fold([0.; 3], |a, (c, w)| add(&a, w, dx[c]));
            sum -= 2. * dot(&p.g, d) + dot(d, &mv3(&p.v, d)) + 2. * dot(d, &pull);
        }
        sum
    }
}

fn eliminate(l: &Layout, m: &Landmark, p: &Local, inv: &M3, y: &mut Vec<V3>, acc: &mut Accumulator) {
    y.clear();
    y.extend(p.w.iter().map(|w| mv3(inv, w)));
    let pull = mv3(inv, &p.g);
    for (i, &a) in m.blocks.iter().enumerate() {
        let (ba, oa) = (l.blocks[a], m.offsets[i]);
        for r in 0..ba.len {
            acc.g[ba.start + r] -= dot(&p.w[oa + r], &pull);
        }
        for (k, &b) in m.blocks.iter().enumerate().skip(i) {
            let (nb, ob) = (l.blocks[b].len, m.offsets[k]);
            let at = l.cells.at(a, b);
            let cell = &mut acc.cells[at..at + ba.len * nb];
            let ys = &y[ob..ob + nb];
            for r in 0..ba.len {
                let w = &p.w[oa + r];
                let from = if a == b { r } else { 0 };
                for c in from..nb {
                    cell[r * nb + c] -= dot(w, &ys[c]);
                }
            }
        }
    }
}

pub(super) struct Reduced {
    pub a: SparseSym,
    pub g: Vec<f64>,
    pub sym: Arc<Symbolic>,
    pub inverse: Vec<M3>,
}

impl Reduced {
    /// Equilibration that brings the diagonal to one. Empty columns stay zero.
    pub fn scale(&self) -> Vec<f64> {
        self.a.diagonal().into_iter().map(|d| if d > 0. { 1. / d.sqrt() } else { 0. }).collect()
    }

    /// Solves (A + lambda diag(A)) x = -g.
    pub fn solve(&self, lambda: f64) -> Option<Vec<f64>> {
        let scale = self.scale();
        let f = Cholesky::with_symbolic(self.sym.clone(), &self.a.scaled(&scale, lambda))?;
        let b: Vec<f64> = self.g.iter().zip(&scale).map(|(g, s)| -g * s).collect();
        let x: Vec<f64> = f.solve(&b).iter().zip(&scale).map(|(x, s)| x * s).collect();
        x.iter().all(|v| v.is_finite()).then_some(x)
    }

    pub fn recover(&self, l: &Layout, sys: &System, dx: &[f64]) -> Vec<V3> {
        l.landmarks
            .iter()
            .zip(&sys.locals)
            .zip(&self.inverse)
            .map(|((m, p), inv)| {
                let mut rhs = p.g.map(|v| -v);
                for (c, w) in l.columns(m).zip(&p.w) {
                    rhs = add(&rhs, w, -dx[c]);
                }
                mv3(inv, &rhs)
            })
            .collect()
    }
}
