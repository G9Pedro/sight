//! Whitening of residual blocks and the scores reported for them.
use super::factor::{Block, Noise};
use super::math::*;

/// Least share of variance an in-sample residual keeps in any direction.
const MIN_KEPT: f64 = 0.1;

#[derive(Clone, Debug)]
pub(super) enum Whitener {
    Lower { l: Vec<f64>, n: usize },
    Shared { w: Vec<f64>, u: Vec<f64>, shrink: f64 },
}

impl Whitener {
    pub fn new(noise: &Noise, n: usize) -> Option<Whitener> {
        match noise {
            Noise::Dense(c) => Some(Whitener::Lower { l: cholesky(c, n)?, n }),
            Noise::Shared { var, common } => {
                if var.iter().any(|v| !(*v > 0. && v.is_finite())) {
                    return None;
                }
                let w: Vec<f64> = var.iter().map(|v| 1. / v.sqrt()).collect();
                let u: Vec<f64> = common.iter().zip(&w).map(|(c, w)| c * w).collect();
                let uu: f64 = u.iter().map(|x| x * x).sum();
                // Symmetric inverse square root of I + u u^T.
                let shrink = if uu > 0. { (1. - 1. / (1. + uu).sqrt()) / uu } else { 0. };
                Some(Whitener::Shared { w, u, shrink })
            }
        }
    }

    pub fn apply(&self, x: &mut [f64]) {
        match self {
            Whitener::Lower { l, n } => forward(l, *n, x),
            Whitener::Shared { w, u, shrink } => {
                for (v, w) in x.iter_mut().zip(w) {
                    *v *= w;
                }
                if *shrink > 0. {
                    let k = shrink * u.iter().zip(x.iter()).map(|(a, b)| a * b).sum::<f64>();
                    for (v, u) in x.iter_mut().zip(u) {
                        *v -= k * u;
                    }
                }
            }
        }
    }
}

/// A block in whitened coordinates, with its share of the normal equations.
#[derive(Clone, Debug)]
pub(super) struct White {
    pub r: Vec<f64>,
    pub j: Vec<Row>,
    pub h: M7,
    pub g: Row,
    pub chi2: f64,
    pub residual_m: f64,
    /// Unit direction, in whitened coordinates, of an error shared by several rows.
    pub common: Option<Vec<f64>>,
}

impl White {
    pub fn new(b: &Block, w: &Whitener) -> White {
        let mut r = b.r.clone();
        w.apply(&mut r);
        let mut j = b.j.clone();
        let mut col = vec![0.; r.len()];
        for k in 0..DOF {
            if j.iter().all(|row| row[k] == 0.) {
                continue;
            }
            for (c, row) in col.iter_mut().zip(&j) {
                *c = row[k];
            }
            w.apply(&mut col);
            for (c, row) in col.iter().zip(&mut j) {
                row[k] = *c;
            }
        }
        let (mut h, mut g, mut chi2) = ([0.; DOF * DOF], [0.; DOF], 0.);
        for (row, e) in j.iter().zip(&r) {
            chi2 += e * e;
            axpy(&mut g, row, *e);
            for a in 0..DOF {
                for c in 0..DOF {
                    h[a * DOF + c] += row[a] * row[c];
                }
            }
        }
        let common = match w {
            Whitener::Shared { u, shrink, .. } if *shrink > 0. && u.len() > 1 => {
                let n = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                Some(u.iter().map(|x| x / n).collect())
            }
            _ => None,
        };
        White { r, j, h, g, chi2, residual_m: b.residual_m, common }
    }

    pub fn of(b: &Block) -> Option<(Whitener, White)> {
        let w = Whitener::new(&b.noise, b.r.len())?;
        let white = White::new(b, &w);
        white.chi2.is_finite().then_some((w, white))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    pub residual_m: f64,
    /// sqrt(chi2 / dof); signed for a single one-dimensional miss.
    pub normalized: f64,
    pub chi2: f64,
    pub dof: usize,
    /// Size of the error shared by several rows, in sigmas.
    pub(super) shared: Option<f64>,
}

impl Score {
    /// How many times larger than stated this miss is, relative to a typical one.
    pub(super) fn level(&self) -> f64 {
        (self.chi2 / median_chi2(self.dof)).sqrt()
    }

    /// Comparable across dimensions once every sigma is scaled by `level`; also catches a shared
    /// error diluted over many rows.
    pub(super) fn deviate(&self, level: f64) -> f64 {
        let dev = deviate(self.chi2 / (level * level), self.dof);
        match self.shared {
            // Two looks at one block: widen the shared look's tail accordingly.
            Some(s) => dev.max(deviate_of_tail((2. * tail_of_deviate(s / level)).min(1.))),
            None => dev,
        }
    }
}

/// Eigen-decomposition of a transform covariance, for scoring many blocks against it.
pub(super) struct Spread {
    /// Columns of a square root of the covariance.
    root: Vec<Row>,
}

impl Spread {
    pub fn new(cov: &M7) -> Spread {
        // Decompose the correlation so that meters and radians mix safely.
        let sd: Row = std::array::from_fn(|i| cov[i * (DOF + 1)].max(0.).sqrt());
        let corr: M7 = std::array::from_fn(|k| {
            let d = sd[k / DOF] * sd[k % DOF];
            if d > 0. {
                cov[k] / d
            } else {
                0.
            }
        });
        let (values, vectors) = eig(&corr, DOF);
        let root = values
            .iter()
            .zip(&vectors)
            .filter(|(v, _)| **v > 1e-12)
            .map(|(v, e)| std::array::from_fn(|i| sd[i] * e[i] * v.sqrt()))
            .collect();
        Spread { root }
    }

    /// Rescales `w.r` along the directions the transform moves, given each direction's absorbed variance.
    fn rescaled(&self, w: &White, gain: impl Fn(f64) -> f64) -> Vec<f64> {
        let mut r = w.r.clone();
        let m = self.root.len();
        if m == 0 {
            return r;
        }
        let mut s = vec![0.; m * m];
        for a in 0..m {
            let ha: Row = std::array::from_fn(|i| dot7(&w.h[i * DOF..(i + 1) * DOF], &self.root[a]));
            for b in 0..m {
                s[a * m + b] = dot7(&ha, &self.root[b]);
            }
        }
        let (values, vectors) = eig(&s, m);
        for (lambda, e) in values.iter().zip(&vectors) {
            if *lambda <= 1e-12 {
                continue;
            }
            let mut dir = [0.; DOF];
            for (k, root) in e.iter().zip(&self.root) {
                axpy(&mut dir, root, k / lambda.sqrt());
            }
            let along: Vec<f64> = w.j.iter().map(|row| dot7(row, &dir)).collect();
            let c: f64 = along.iter().zip(&w.r).map(|(a, b)| a * b).sum();
            let change = (gain(*lambda) - 1.) * c;
            for (v, a) in r.iter_mut().zip(&along) {
                *v += change * a;
            }
        }
        r
    }

    /// Score of a block held out of the fit: the fit's own uncertainty is added.
    pub fn predictive(&self, w: &White) -> Score {
        summarize(w, &self.rescaled(w, |l| 1. / (1. + l).sqrt()))
    }

    /// Score of a block inside the fit: the part of its error the fit absorbed is taken out.
    pub fn in_sample(&self, w: &White) -> Score {
        summarize(w, &self.rescaled(w, |l| 1. / (1. - l).max(MIN_KEPT).sqrt()))
    }
}

pub(super) fn dot7(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn raw(w: &White) -> Score {
    summarize(w, &w.r)
}

fn summarize(w: &White, r: &[f64]) -> Score {
    let dof = r.len();
    let chi2: f64 = r.iter().map(|v| v * v).sum();
    let normalized = if dof == 1 { r[0] } else { (chi2 / dof as f64).sqrt() };
    let shared = w.common.as_ref().map(|c| dot7(c, r).abs());
    Score { residual_m: w.residual_m, normalized, chi2, dof, shared }
}
