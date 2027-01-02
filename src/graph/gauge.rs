//! Directions of the whole scene that no evidence fixes.
use super::factor::Node;
use super::layout::Layout;
use super::state::State;
use crate::geom::{add, cross, mul3, mv3, norm, rodrigues, sub, tr3, V3};
use crate::linalg::{chol_solve_lower, cholesky_lower_inplace};

/// Shift along x, y, z, turn about x, y, z, and log scale.
pub const MODES: usize = 7;
const AXES: [V3; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

/// Motion of the whole scene about `pivot` that the solve must not make.
#[derive(Clone, Debug, PartialEq)]
pub struct Gauge {
    pub pivot: V3,
    /// Each held direction as weights on [tx, ty, tz, rx, ry, rz, log scale].
    pub held: Vec<[f64; MODES]>,
}

/// How a point moves under each mode.
pub fn point_modes(x: &V3, pivot: &V3) -> [V3; MODES] {
    let arm = sub(x, pivot);
    [AXES[0], AXES[1], AXES[2], cross(&AXES[0], &arm), cross(&AXES[1], &arm), cross(&AXES[2], &arm), arm]
}

impl Gauge {
    pub fn all(pivot: V3) -> Gauge {
        Gauge::axes(pivot, &[true; MODES])
    }

    pub fn axes(pivot: V3, held: &[bool; MODES]) -> Gauge {
        let held = (0..MODES)
            .filter(|&k| held[k])
            .map(|k| std::array::from_fn(|i| if i == k { 1. } else { 0. }))
            .collect();
        Gauge { pivot, held }
    }

    /// Motion of the direct parameters under each of `modes`.
    pub(super) fn basis(l: &Layout, s: &State, pivot: &V3, modes: &[[f64; MODES]]) -> Vec<Vec<f64>> {
        modes
            .iter()
            .map(|m| {
                let mut v = vec![0.; l.n];
                for b in &l.blocks {
                    let (x, at) = match b.node {
                        Node::Camera(c) => {
                            v[b.start..b.start + 3].copy_from_slice(&m[3..6]);
                            (s.cameras[c].center, b.start + 3)
                        }
                        Node::Point(p) => (s.points[p], b.start),
                        _ => continue,
                    };
                    v[at..at + 3].copy_from_slice(&combine(&point_modes(&x, pivot), m));
                }
                v
            })
            .collect()
    }

    pub(super) fn held_basis(&self, l: &Layout, s: &State) -> Vec<Vec<f64>> {
        Gauge::basis(l, s, &self.pivot, &self.held)
    }

    /// Weights that measure the scene's motion along each held direction over the positions in
    /// the direct system: `weights[k] . dx` is that motion.
    pub(super) fn weights(&self, l: &Layout, basis: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut mask = vec![0.; l.n];
        for b in &l.blocks {
            match b.node {
                Node::Camera(_) => mask[b.start + 3..b.start + 6].fill(1.),
                Node::Point(_) => mask[b.start..b.start + 3].fill(1.),
                _ => {}
            }
        }
        let masked: Vec<Vec<f64>> =
            basis.iter().map(|b| b.iter().zip(&mask).map(|(x, m)| x * m).collect()).collect();
        let k = masked.len();
        let mut gram = vec![0.; k * k];
        for i in 0..k {
            for j in 0..k {
                gram[i * k + j] = inner(&masked[i], &masked[j]);
            }
        }
        for i in 0..k {
            gram[i * (k + 1)] = gram[i * (k + 1)] * (1. + 1e-12) + 1e-300;
        }
        if !cholesky_lower_inplace(k, &mut gram) {
            return vec![];
        }
        (0..k)
            .map(|i| {
                let mut e = vec![0.; k];
                e[i] = 1.;
                let c = chol_solve_lower(k, &gram, &e);
                let mut w = vec![0.; l.n];
                for (m, c) in masked.iter().zip(c) {
                    w.iter_mut().zip(m).for_each(|(w, m)| *w += c * m);
                }
                w
            })
            .collect()
    }

    /// Removes motion along the held directions from a step.
    pub(super) fn hold(&self, l: &Layout, s: &State, dx: &mut [f64], dp: &mut [V3]) {
        let basis = self.held_basis(l, s);
        let weights = self.weights(l, &basis);
        if weights.is_empty() {
            return;
        }
        let mut total = [0.; MODES];
        for ((w, b), m) in weights.iter().zip(&basis).zip(&self.held) {
            let c = inner(w, dx);
            dx.iter_mut().zip(b).for_each(|(d, b)| *d -= c * b);
            total.iter_mut().zip(m).for_each(|(t, m)| *t += c * m);
        }
        for (d, m) in dp.iter_mut().zip(&l.landmarks) {
            *d = sub(d, &combine(&point_modes(&s.points[m.point], &self.pivot), &total));
        }
    }

    /// Moves the whole scene by `d`.
    pub fn apply(s: &mut State, pivot: &V3, d: &[f64; MODES]) {
        let turn = rodrigues(&[d[3], d[4], d[5]]);
        let back = tr3(&turn);
        let k = d[6].exp();
        let shift = [d[0], d[1], d[2]];
        let moved = |x: &V3| add(&add(pivot, &mv3(&turn, &sub(x, pivot)), k), &shift, 1.);
        for c in &mut s.cameras {
            c.center = moved(&c.center);
            c.r_w2c = mul3(&c.r_w2c, &back);
        }
        s.points.iter_mut().for_each(|p| *p = moved(p));
    }
}

fn combine(modes: &[V3; MODES], m: &[f64; MODES]) -> V3 {
    modes.iter().zip(m).fold([0.; 3], |a, (v, &k)| add(&a, v, k))
}

pub(super) fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Centre and RMS radius of the camera centres.
pub(super) fn extent(s: &State) -> (V3, f64) {
    let k = 1. / s.cameras.len().max(1) as f64;
    let mid = s.cameras.iter().fold([0.; 3], |a, c| add(&a, &c.center, k));
    let r = s.cameras.iter().map(|c| norm(&sub(&c.center, &mid)).powi(2)).sum::<f64>() * k;
    (mid, r.sqrt())
}
