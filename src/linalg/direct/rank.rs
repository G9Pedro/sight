//! Numerical rank of a sparse normal matrix at any size.
//!
//! The number of eigenvalues at or below a threshold comes from the inertia
//! of A − τI (Sylvester's law), so it is exact even for repeated
//! eigenvalues. The extreme eigenvalues and the weak directions come from
//! shift-invert block Lanczos.

use super::factor::{Factor, Pivots};
use super::krylov::{largest, Search};
use super::matrix::SparseSym;
use super::symbolic::Symbolic;
use crate::linalg::RankDiag;
use std::sync::Arc;

/// Weak directions extracted for `RankDiag`. The rank itself always counts
/// every weak direction.
pub const DIAGNOSTIC_MODES: usize = 8;

/// Eigen-structure of S A S below a threshold.
#[derive(Clone, Debug)]
pub struct Spectrum {
    /// Dimension of the analyzed matrix.
    pub dim: usize,
    /// Eigenvalues at or below the threshold.
    pub weak: usize,
    pub threshold: f64,
    pub largest: f64,
    pub smallest: f64,
    /// The smallest eigenpairs found, ascending, in scaled coordinates.
    /// Holds min(weak, max_modes) entries.
    pub modes: Vec<(f64, Vec<f64>)>,
    /// Diagonal scaling S that was applied.
    pub scale: Vec<f64>,
}

impl Spectrum {
    pub fn rank(&self) -> usize {
        self.dim - self.weak
    }
}

/// Count and locate the eigenvalues of S A S at or below `threshold`.
/// With S holding the largest tolerable standard deviation of each
/// parameter and `threshold` 1, a weak mode is a direction whose standard
/// deviation exceeds that tolerance. `None` when the input is not finite
/// or the count cannot be established.
pub fn spectrum(a: &SparseSym, scale: &[f64], threshold: f64, max_modes: usize) -> Option<Spectrum> {
    if scale.len() != a.dim() || !(threshold > 0.0 && threshold.is_finite()) {
        return None;
    }
    let s = a.scaled(scale, 0.0);
    if !s.is_finite() {
        return None;
    }
    let sym = Arc::new(Symbolic::new(&s));
    let top = largest_eigenvalue(&s);
    let mut out = analyze(&s, &sym, threshold, top, max_modes)?;
    out.scale = scale.to_vec();
    Some(out)
}

/// Sparse counterpart of `analyze_normalized_rank`: eigenvalues of the
/// unit-diagonal matrix at or below `tol` times the largest are null.
pub fn normalized_rank(a: &SparseSym, tol: f64) -> Option<RankDiag> {
    normalized_rank_with(a, &Arc::new(Symbolic::new(a)), tol)
}

pub(crate) fn normalized_rank_with(a: &SparseSym, sym: &Arc<Symbolic>, tol: f64) -> Option<RankDiag> {
    let n = a.dim();
    if n == 0 {
        return Some(RankDiag { rank: 0, dim: 0, min_norm_eig: 1.0, cond_norm: 1.0, null_modes: vec![] });
    }
    if !a.is_finite() {
        return None;
    }
    let scale: Vec<f64> = (0..n)
        .map(|i| {
            let d = a.diag(i);
            if d > 1e-30 {
                1.0 / d.sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let live: Vec<usize> = (0..n).filter(|&i| scale[i] != 0.0).collect();
    let empty = n - live.len();
    let mut null_modes: Vec<(f64, Vec<f64>)> = (0..n)
        .filter(|&i| scale[i] == 0.0)
        .take(DIAGNOSTIC_MODES)
        .map(|i| {
            let mut v = vec![0.0; n];
            v[i] = 1.0;
            (0.0, v)
        })
        .collect();
    if live.is_empty() {
        return Some(RankDiag { rank: 0, dim: n, min_norm_eig: 0.0, cond_norm: f64::INFINITY, null_modes });
    }
    let budget = DIAGNOSTIC_MODES - null_modes.len();
    let scaled = a.scaled(&scale, 0.0);
    let (s, sym) = if empty == 0 {
        (scaled, sym.clone())
    } else {
        let sub = scaled.subset(&live);
        let sym = Arc::new(Symbolic::new(&sub));
        (sub, sym)
    };
    let top = largest_eigenvalue(&s).max(1e-30);
    let spec = analyze(&s, &sym, tol * top, top, budget)?;
    let rank = spec.rank();
    for (value, vector) in spec.modes {
        let mut full = vec![0.0; n];
        for (&i, x) in live.iter().zip(vector) {
            full[i] = x;
        }
        null_modes.push((value / top, full));
    }
    let low = if empty > 0 { 0.0 } else { spec.smallest.max(0.0) };
    Some(RankDiag {
        rank,
        dim: n,
        min_norm_eig: low / top,
        cond_norm: if low > 1e-18 * top { top / low } else { f64::INFINITY },
        null_modes,
    })
}

fn largest_eigenvalue(a: &SparseSym) -> f64 {
    let n = a.dim();
    if n == 0 {
        return 0.0;
    }
    let floor = (0..n).map(|i| a.diag(i)).fold(0.0, f64::max);
    let search =
        Search { n, want: 1, block: 1, max_steps: 200, settled: &|theta, res| res <= 1e-5 * theta.abs() };
    let ritz = largest(&search, &mut |x| a.mul(x));
    ritz.values.first().copied().unwrap_or(floor).max(floor)
}

/// Eigenvalues at or below `tau`, or `None` if no shifted factorization
/// was numerically trustworthy.
fn count_below(a: &SparseSym, sym: &Arc<Symbolic>, tau: f64, top: f64) -> Option<usize> {
    // A successful Cholesky of A − τI proves every eigenvalue exceeds τ.
    if Factor::build(sym.clone(), a, -tau, Pivots::Positive).is_some() {
        return Some(0);
    }
    let noise = 64.0 * f64::EPSILON * top.max(tau);
    for nudge in [0.0, 1e-3, -1e-3, 1e-2, -1e-2, 5e-2] {
        let shift = tau * (1.0 + nudge);
        let mode = Pivots::Signed { floor: (1e-6 * tau).max(noise), limit: 1e4 * top.max(tau) };
        if let Some(f) = Factor::build(sym.clone(), a, -shift, mode) {
            return Some(f.negative);
        }
    }
    None
}

fn analyze(a: &SparseSym, sym: &Arc<Symbolic>, tau: f64, top: f64, max_modes: usize) -> Option<Spectrum> {
    let n = a.dim();
    let mut out = Spectrum {
        dim: n,
        weak: 0,
        threshold: tau,
        largest: top,
        smallest: 0.0,
        modes: vec![],
        scale: vec![],
    };
    if n == 0 {
        return Some(out);
    }
    match count_below(a, sym, tau, top) {
        Some(0) => {
            let f = Factor::build(sym.clone(), a, 0.0, Pivots::Positive)?;
            let (pairs, _) = smallest(a, &f, 0.0, 1, tau);
            out.smallest = pairs.first()?.0;
        }
        Some(k) => {
            out.weak = k;
            let want = k.min(max_modes).max(1);
            let (f, shift) = shifted(a, sym, tau, top)?;
            let (pairs, _) = smallest(a, &f, shift, want, tau);
            out.smallest = pairs.first()?.0;
            out.modes = pairs.into_iter().take(k.min(max_modes)).collect();
        }
        None => {
            // Unstable inertia: grow a Krylov basis until it clears τ.
            let guess = Factor::build(sym.clone(), a, 0.0, Pivots::Drop { floor: tau })?.dropped;
            let (f, shift) = shifted(a, sym, tau, top)?;
            let mut want = (guess + 2).min(n);
            loop {
                let (pairs, converged) = smallest(a, &f, shift, want, tau);
                let k = pairs.iter().filter(|p| p.0 <= tau).count();
                if k < want || want == n {
                    if !converged {
                        return None;
                    }
                    out.weak = k;
                    out.smallest = pairs.first()?.0;
                    out.modes = pairs.into_iter().take(k.min(max_modes)).collect();
                    break;
                }
                want = (2 * want).min(n);
            }
        }
    }
    Some(out)
}

fn shifted(a: &SparseSym, sym: &Arc<Symbolic>, tau: f64, top: f64) -> Option<(Factor, f64)> {
    let mut shift = (0.1 * tau).max(1e3 * f64::EPSILON * top);
    for _ in 0..12 {
        if let Some(f) = Factor::build(sym.clone(), a, shift, Pivots::Positive) {
            return Some((f, shift));
        }
        shift *= 10.0;
    }
    None
}

/// The `want` smallest eigenpairs of A through (A + shift I)⁻¹.
fn smallest(a: &SparseSym, f: &Factor, shift: f64, want: usize, tau: f64) -> (Vec<(f64, Vec<f64>)>, bool) {
    let n = a.dim();
    let block = if want == 1 { 2 } else { want.clamp(2, 8) };
    // Resolve each eigenvalue to a small fraction of itself or of τ.
    let settled = |theta: f64, res: f64| {
        if theta <= 0.0 {
            return false;
        }
        let lambda = (1.0 / theta - shift).abs();
        let slack = 1e-4 * lambda.max(1e-2 * tau);
        res <= slack * theta * theta
    };
    let search = Search { n, want, block, max_steps: 400 + 40 * want, settled: &settled };
    let ritz = largest(&search, &mut |x| f.solve(x));
    let pairs = ritz.values.iter().zip(ritz.vectors).map(|(&t, v)| (1.0 / t - shift, v)).collect();
    (pairs, ritz.converged)
}
