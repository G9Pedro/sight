//! Covariance operator (A + ridge I)⁻¹ that never forms the dense inverse.

use super::factor::{Factor, Pivots};
use super::inverse::SelectedInverse;
use super::matrix::{canonicalize, SparseSym};
use super::symbolic::Symbolic;
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

thread_local! {
    static WORK: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// Σ W over the columns of one landmark's coupling W, and Wᵀ Σ W.
#[derive(Debug)]
pub(crate) struct LandmarkCov {
    pub cross: Vec<[f64; 3]>,
    pub gram: [f64; 9],
}

/// Inverse of a normal matrix, applied on demand.
#[derive(Clone, Debug)]
pub struct SparseCov {
    factor: Arc<Factor>,
    selected: Arc<OnceLock<SelectedInverse>>,
    /// Factor entries visited by individual queries so far.
    spent: Arc<AtomicUsize>,
    /// Coupling of each eliminated landmark, filled on first use.
    landmarks: Arc<Vec<OnceLock<LandmarkCov>>>,
    /// Diagonal loading added to make the matrix factorable; 0 when none.
    pub ridge: f64,
    /// Columns removed to form a generalized inverse.
    pub dropped: usize,
}

impl SparseCov {
    pub fn new(a: &SparseSym) -> Option<SparseCov> {
        Self::with_symbolic(a, &Arc::new(Symbolic::new(a)))
    }

    pub fn from_factor(factor: Factor) -> SparseCov {
        let dropped = factor.dropped;
        SparseCov {
            factor: Arc::new(factor),
            selected: Arc::default(),
            spent: Arc::default(),
            landmarks: Arc::default(),
            ridge: 0.0,
            dropped,
        }
    }

    /// Same loading schedule as `cholesky_ridged`. When no loading works,
    /// fall back to a generalized inverse over the determined columns.
    pub fn with_symbolic(a: &SparseSym, sym: &Arc<Symbolic>) -> Option<SparseCov> {
        let sym = if sym.fits(a) { sym.clone() } else { Arc::new(Symbolic::new(a)) };
        if let Some(f) = Factor::build(sym.clone(), a, 0.0, Pivots::Positive) {
            return Some(Self::from_factor(f));
        }
        let base = (0..a.dim()).map(|i| a.diag(i).abs()).fold(0.0, f64::max).max(1e-300);
        let mut ridge = 1e-12 * base;
        for _ in 0..12 {
            if let Some(f) = Factor::build(sym.clone(), a, ridge, Pivots::Positive) {
                return Some(SparseCov { ridge, ..Self::from_factor(f) });
            }
            ridge *= 10.0;
        }
        let f = Factor::build(sym, a, 0.0, Pivots::Drop { floor: 1e-10 * base })?;
        (f.dropped < a.dim()).then(|| Self::from_factor(f))
    }

    pub fn dim(&self) -> usize {
        self.factor.dim()
    }

    pub fn factor(&self) -> &Factor {
        &self.factor
    }

    /// Σ g
    pub fn mul_vec(&self, g: &[f64]) -> Vec<f64> {
        self.factor.solve(g)
    }

    /// gᵀ Σ g
    pub fn quad_form(&self, g: &[f64]) -> f64 {
        let nz = g.iter().filter(|&&v| v != 0.0).count();
        if nz == 0 {
            return 0.0;
        }
        if nz > 64 && nz * 8 > g.len() {
            return self.factor.quad(g);
        }
        let sparse: Vec<(usize, f64)> = g.iter().copied().enumerate().filter(|e| e.1 != 0.0).collect();
        self.quad_sparse(&sparse)
    }

    /// gᵀ Σ g for g given by its nonzero entries.
    pub fn quad_sparse(&self, g: &[(usize, f64)]) -> f64 {
        let mut g: Vec<(usize, [f64; 1])> = g.iter().map(|&(i, v)| (i, [v])).collect();
        canonicalize(&mut g, |a, b| a[0] += b[0]);
        self.gram(&g)[0][0]
    }

    /// [aᵀ Σ a, aᵀ Σ b, bᵀ Σ b] for two sparse gradients.
    pub fn quad_pair(&self, a: &[(usize, f64)], b: &[(usize, f64)]) -> [f64; 3] {
        let mut g: Vec<(usize, [f64; 2])> =
            a.iter().map(|&(i, v)| (i, [v, 0.0])).chain(b.iter().map(|&(i, v)| (i, [0.0, v]))).collect();
        canonicalize(&mut g, |x, y| (0..2).for_each(|q| x[q] += y[q]));
        let m = self.gram(&g);
        [m[0][0], m[0][1], m[1][1]]
    }

    /// Gᵀ Σ G for K gradients over distinct columns.
    pub(crate) fn gram<const K: usize>(&self, g: &[(usize, [f64; K])]) -> [[f64; K]; K] {
        if g.is_empty() {
            return [[0.0; K]; K];
        }
        let selected = self.table();
        if g.len() <= 128 {
            if let Some(m) = selected.and_then(|z| z.gram(g)) {
                return m;
            }
        }
        let (m, visited) = WORK.with_borrow_mut(|work| {
            if work.len() < K * self.dim() {
                work.resize(K * self.dim(), 0.0);
            }
            self.factor.gram_sparse(g, work)
        });
        if selected.is_none() {
            self.spent.fetch_add(visited, Ordering::Relaxed);
        }
        m
    }

    /// The tabulated inverse, once single queries have cost about as much
    /// as tabulating it.
    pub(crate) fn table(&self) -> Option<&SelectedInverse> {
        self.selected.get().or_else(|| {
            let spent = self.spent.load(Ordering::Relaxed) as f64;
            (spent > self.factor.symbolic().work()).then(|| self.selected())
        })
    }

    pub(crate) fn with_landmarks(mut self, count: usize) -> SparseCov {
        self.landmarks = Arc::new((0..count).map(|_| OnceLock::new()).collect());
        self
    }

    /// Coupling of landmark `b`, when the tabulated inverse covers W.
    pub(crate) fn landmark(&self, b: usize, w: &[(usize, [f64; 3])]) -> Option<&LandmarkCov> {
        let cell = self.landmarks.get(b)?;
        if let Some(m) = cell.get() {
            return Some(m);
        }
        let cross = self.table()?.cross(w)?;
        let mut gram = [0.0; 9];
        for ((_, wi), ci) in w.iter().zip(&cross) {
            for (k, g) in gram.iter_mut().enumerate() {
                *g += wi[k / 3] * ci[k % 3];
            }
        }
        Some(cell.get_or_init(|| LandmarkCov { cross, gram }))
    }

    /// Entries of Σ inside the factor pattern, computed on first use.
    pub fn selected(&self) -> &SelectedInverse {
        self.selected.get_or_init(|| self.factor.selected_inverse())
    }

    /// Diagonal entry Σᵢᵢ.
    pub fn variance(&self, i: usize) -> f64 {
        self.selected().diag(i)
    }

    pub fn diagonal(&self) -> Vec<f64> {
        self.selected().diagonal()
    }

    /// Dense covariance of the listed parameters, row-major.
    pub fn block(&self, params: &[usize]) -> Vec<f64> {
        let m = params.len();
        let mut out = vec![0.0; m * m];
        let mut e = vec![0.0; self.dim()];
        for (j, &p) in params.iter().enumerate() {
            e[p] = 1.0;
            let col = self.mul_vec(&e);
            e[p] = 0.0;
            for (i, &q) in params.iter().enumerate() {
                out[i * m + j] = col[q];
            }
        }
        out
    }
}
