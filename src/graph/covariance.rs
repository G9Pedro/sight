//! Covariance of the solved graph, applied on demand.
use super::assemble::System;
use super::factor::Node;
use super::gauge::{inner, point_modes, MODES};
use super::layout::{nodes_of, Layout, NONE};
use super::linearize::differentiate;
use super::state::State;
use super::Graph;
use crate::error::{Error, Result};
use crate::geom::{add, dot, mv3, M3, V3};
use crate::linalg::direct::{spectrum, Factor as Cholesky, SparseCov, SparseSym};
use std::cell::RefCell;

/// Derivative of one quantity with respect to the state.
#[derive(Clone, Debug, Default)]
pub struct Gradient {
    direct: Vec<(usize, f64)>,
    local: Vec<(usize, V3)>,
}

/// Inner constraints: the held motion is projected out of every answer.
struct Hold {
    basis: Vec<Vec<f64>>,
    weights: Vec<Vec<f64>>,
}

impl Hold {
    /// Pᵀ g
    fn strip(&self, g: &mut [f64]) {
        for (b, w) in self.basis.iter().zip(&self.weights) {
            let c = inner(b, g);
            g.iter_mut().zip(w).for_each(|(g, w)| *g -= c * w);
        }
    }
    /// P x
    fn project(&self, x: &mut [f64]) {
        for (b, w) in self.basis.iter().zip(&self.weights) {
            let c = inner(w, x);
            x.iter_mut().zip(b).for_each(|(x, b)| *x -= c * b);
        }
    }
}

/// Sparse weights on the direct system, and the pull on each landmark.
type Carried = (Vec<(usize, f64)>, Vec<(usize, V3, V3)>);

pub struct Covariance {
    layout: Layout,
    couplings: Vec<Vec<V3>>,
    inverse: Vec<M3>,
    scale: Vec<f64>,
    cov: SparseCov,
    matrix: SparseSym,
    hold: Option<Hold>,
    scratch: RefCell<State>,
    /// Multiplies every variance.
    pub inflation: f64,
}

/// Loading that makes a matrix with held directions factorable. Their share is projected out.
const HOLD_RIDGE: f64 = 1e-10;

impl Graph {
    pub fn covariance(&self) -> Result<Covariance> {
        self.validate()?;
        let layout = Layout::new(self);
        let fail = |what: &str| Error::Geometry(format!("graph covariance: {what}"));
        let sys =
            System::new(self, &layout, &self.state, false).ok_or_else(|| fail("evidence is undefined"))?;
        let r = sys.reduce(&layout, 0.).ok_or_else(|| fail("normal equations are not finite"))?;
        let scale = r.scale();
        let hold = self.gauge.as_ref().filter(|g| !g.held.is_empty()).map(|g| {
            let basis = g.held_basis(&layout, &self.state);
            let weights = g.weights(&layout, &basis);
            Hold { basis, weights }
        });
        let empty = scale.contains(&0.);
        let ridge = if hold.is_some() || empty { HOLD_RIDGE } else { 0. };
        let scaled = r.a.scaled(&scale, ridge);
        let cov = match Cholesky::with_symbolic(r.sym.clone(), &scaled) {
            Some(f) => SparseCov::from_factor(f),
            None => SparseCov::with_symbolic(&scaled, &r.sym).ok_or_else(|| fail("singular"))?,
        };
        Ok(Covariance {
            couplings: sys.locals.into_iter().map(|p| p.w).collect(),
            inverse: r.inverse,
            scale,
            cov,
            matrix: r.a,
            hold,
            scratch: RefCell::new(self.state.clone()),
            layout,
            inflation: 1.,
        })
    }
}

impl Covariance {
    pub fn dim(&self) -> usize {
        self.layout.n
    }

    /// Gradient of coordinate `k` of `node`. For a lens group `k` indexes [`super::LensTerm::ALL`].
    pub fn coordinate(&self, node: Node, k: usize) -> Gradient {
        let mut g = Gradient::default();
        let k = match node {
            Node::Lens(i) => match self.layout.terms.get(i).and_then(|t| t.iter().position(|&t| t == k)) {
                Some(k) => k,
                None => return g,
            },
            _ => k,
        };
        self.push(&mut g, node, k, 1.);
        g
    }

    fn push(&self, g: &mut Gradient, node: Node, k: usize, v: f64) {
        if !self.scratch.borrow().has(node) {
            return;
        }
        let b = self.layout.block(node);
        if b != NONE {
            let b = self.layout.blocks[b];
            if k < b.len {
                g.direct.push((b.start + k, v));
            }
        } else if let Node::Point(p) = node {
            let m = self.layout.landmark_of[p];
            if m != NONE && k < 3 {
                let mut d = [0.; 3];
                d[k] = v;
                g.local.push((m, d));
            }
        }
    }

    /// Gradients of any function of the state over the nodes it depends on.
    pub fn gradients(
        &self,
        nodes: &[Node],
        dim: usize,
        f: &dyn Fn(&State) -> Option<Vec<f64>>,
    ) -> Option<Vec<Gradient>> {
        let mut s = self.scratch.borrow_mut();
        if nodes.iter().any(|&n| !s.has(n)) {
            return None;
        }
        let mut all = nodes.to_vec();
        for n in nodes {
            if let Node::Camera(c) = n {
                all.push(Node::Lens(s.group_of(*c)));
            }
        }
        all.sort_unstable();
        all.dedup();
        let parts = differentiate(&self.layout, &mut s, &all, dim, f)?;
        Some((0..dim).map(|i| self.gradient_of(&parts, i)).collect())
    }

    fn gradient_of(&self, parts: &[super::linearize::Part], i: usize) -> Gradient {
        let mut g = Gradient::default();
        for p in parts {
            let row = p.row(i);
            if p.block != NONE {
                let start = self.layout.blocks[p.block].start;
                g.direct.extend(row.iter().enumerate().map(|(k, &v)| (start + k, v)));
            } else if let Node::Point(q) = p.node {
                g.local.push((self.layout.landmark_of[q], [row[0], row[1], row[2]]));
            }
        }
        g
    }

    /// Gradients of a factor's whitened residuals, whether or not it is active.
    pub fn factor_gradients(&self, g: &Graph, f: usize) -> Option<Vec<Gradient>> {
        let factor = g.factors.get(f)?;
        self.gradients(&nodes_of(g, f), factor.measure.dim(), &|s| factor.whitened(s))
    }

    /// The gradient carried onto the direct system, and the pull on each landmark.
    fn carry(&self, g: &Gradient) -> Carried {
        let mut direct = g.direct.clone();
        let mut local: Vec<(usize, V3)> = g.local.clone();
        local.sort_by_key(|e| e.0);
        local.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1 = add(&a.1, &b.1, 1.);
            }
            same
        });
        let local = local
            .into_iter()
            .map(|(m, gp)| {
                let pull = mv3(&self.inverse[m], &gp);
                for (c, w) in self.layout.columns(&self.layout.landmarks[m]).zip(&self.couplings[m]) {
                    direct.push((c, -dot(w, &pull)));
                }
                (m, gp, pull)
            })
            .collect();
        (direct, local)
    }

    fn dense(&self, entries: &[(usize, f64)]) -> Vec<f64> {
        let mut g = vec![0.; self.layout.n];
        for &(c, v) in entries {
            g[c] += v;
        }
        g
    }

    fn apply(&self, g: &[f64]) -> Vec<f64> {
        let mut b = g.to_vec();
        if let Some(h) = &self.hold {
            h.strip(&mut b);
        }
        b.iter_mut().zip(&self.scale).for_each(|(b, s)| *b *= s);
        let mut x = self.cov.mul_vec(&b);
        x.iter_mut().zip(&self.scale).for_each(|(x, s)| *x *= s);
        if let Some(h) = &self.hold {
            h.project(&mut x);
        }
        x
    }

    /// Covariance of several quantities, row-major.
    pub fn gram(&self, gs: &[Gradient]) -> Vec<f64> {
        let k = gs.len();
        let carried: Vec<_> = gs.iter().map(|g| self.carry(g)).collect();
        let mut out = vec![0.; k * k];
        if self.hold.is_none() && k <= 3 {
            let mut merged: Vec<(usize, [f64; 3])> = vec![];
            for (i, (d, _)) in carried.iter().enumerate() {
                for &(c, v) in d {
                    let mut e = [0.; 3];
                    e[i] = v * self.scale[c];
                    merged.push((c, e));
                }
            }
            merged.sort_by_key(|e| e.0);
            merged.dedup_by(|b, a| {
                let same = a.0 == b.0;
                if same {
                    a.1 = add(&a.1, &b.1, 1.);
                }
                same
            });
            let m = self.cov.gram(&merged);
            for i in 0..k {
                out[i * k..(i + 1) * k].copy_from_slice(&m[i][..k]);
            }
        } else {
            let dense: Vec<Vec<f64>> = carried.iter().map(|(d, _)| self.dense(d)).collect();
            for i in 0..k {
                let x = self.apply(&dense[i]);
                for j in i..k {
                    let v = inner(&x, &dense[j]);
                    out[i * k + j] = v;
                    out[j * k + i] = v;
                }
            }
        }
        for i in 0..k {
            for j in 0..k {
                for (m, _, pull) in &carried[i].1 {
                    if let Some((_, gp, _)) = carried[j].1.iter().find(|e| e.0 == *m) {
                        out[i * k + j] += dot(pull, gp);
                    }
                }
            }
        }
        out.iter_mut().for_each(|v| *v *= self.inflation);
        out
    }

    pub fn variance(&self, g: &Gradient) -> f64 {
        self.gram(std::slice::from_ref(g))[0].max(0.)
    }

    pub fn point(&self, p: usize) -> M3 {
        let gs: Vec<Gradient> = (0..3).map(|k| self.coordinate(Node::Point(p), k)).collect();
        let m = self.gram(&gs);
        std::array::from_fn(|i| m[i])
    }

    /// 6x6 covariance of a camera's [rotation, centre], or `None` when it was not solved.
    pub fn camera(&self, c: usize) -> Option<Vec<f64>> {
        let b = *self.layout.camera.get(c)?;
        (b != NONE).then(|| self.block(b))
    }

    fn block(&self, b: usize) -> Vec<f64> {
        let b = self.layout.blocks[b];
        if self.hold.is_some() {
            let gs: Vec<Gradient> =
                (0..b.len).map(|k| Gradient { direct: vec![(b.start + k, 1.)], local: vec![] }).collect();
            return self.gram(&gs);
        }
        let z = self.cov.selected();
        (0..b.len * b.len)
            .map(|e| {
                let (i, j) = (b.start + e / b.len, b.start + e % b.len);
                z.get(i, j).unwrap_or(0.) * self.scale[i] * self.scale[j] * self.inflation
            })
            .collect()
    }

    /// Sigma of each free term of a lens group, as (term index, sigma).
    pub fn lens(&self, group: usize) -> Vec<(usize, f64)> {
        let Some(&b) = self.layout.lens.get(group).filter(|&&b| b != NONE) else { return vec![] };
        let m = self.block(b);
        let t = &self.layout.terms[group];
        t.iter().enumerate().map(|(i, &k)| (k, m[i * (t.len() + 1)].max(0.).sqrt())).collect()
    }

    /// 7x7 covariance of the similarity about `pivot` that best fits the errors of `points`.
    pub fn placement(&self, points: &[usize], pivot: &V3) -> Option<Vec<f64>> {
        let s = self.scratch.borrow().clone();
        let points: Vec<usize> = points
            .iter()
            .copied()
            .filter(|&p| {
                p < s.points.len() && (self.layout.point[p] != NONE || self.layout.landmark_of[p] != NONE)
            })
            .collect();
        let modes: Vec<[V3; MODES]> = points.iter().map(|&p| point_modes(&s.points[p], pivot)).collect();
        let mut gram = vec![0.; MODES * MODES];
        for m in &modes {
            for i in 0..MODES {
                for j in 0..MODES {
                    gram[i * MODES + j] += dot(&m[i], &m[j]);
                }
            }
        }
        let (values, vectors) = super::small::eig(&gram, MODES);
        let top = values[MODES - 1];
        if top.is_nan() || top <= 0. {
            return None;
        }
        let mut inv = vec![0.; MODES * MODES];
        for (v, e) in values.iter().zip(&vectors).filter(|(v, _)| **v > 1e-10 * top) {
            for i in 0..MODES {
                for j in 0..MODES {
                    inv[i * MODES + j] += e[i] * e[j] / v;
                }
            }
        }
        let gs: Vec<Gradient> = (0..MODES)
            .map(|i| {
                let mut g = Gradient::default();
                for (&p, m) in points.iter().zip(&modes) {
                    let w = (0..MODES).fold([0.; 3], |a, j| add(&a, &m[j], inv[i * MODES + j]));
                    (0..3).for_each(|k| self.push(&mut g, Node::Point(p), k, w[k]));
                }
                g
            })
            .collect();
        Some(self.gram(&gs))
    }

    /// Number of directions of the direct system known less well than the given tolerances.
    pub fn weak_directions(&self, position: f64, angle: f64) -> Option<usize> {
        let s = self.scratch.borrow();
        let mut scale = vec![1.; self.layout.n];
        for b in &self.layout.blocks {
            for k in 0..b.len {
                scale[b.start + k] = match b.node {
                    Node::Camera(_) if k < 3 => angle,
                    Node::Camera(_) | Node::Point(_) => position,
                    Node::Lens(_) => 1.,
                    Node::Var(v) => 1e3 * s.vars[v].scale,
                };
            }
        }
        let held = self.hold.as_ref().map_or(0, |h| h.basis.len());
        Some(spectrum(&self.matrix, &scale, 1., 0)?.weak.saturating_sub(held))
    }

    /// Σ applied to a score over the direct system.
    pub(super) fn shift(&self, score: &[f64]) -> Vec<f64> {
        self.apply(score)
    }

    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    pub(super) fn inverse(&self, m: usize) -> &M3 {
        &self.inverse[m]
    }

    /// Variance along a dense direction of the direct system, without inflation.
    pub(super) fn nominal(&self, g: &[f64]) -> f64 {
        inner(g, &self.apply(g))
    }
}
