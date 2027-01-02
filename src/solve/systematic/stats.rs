//! Small dense helpers for the systematic-error checks.

use crate::linalg::{chol_inverse, cholesky, mat_sym_eig, Mat};

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// Upper quantile of the chi-squared law with tail `p` (Wilson-Hilferty).
pub(super) fn chi2_limit(dof: f64, p: f64) -> f64 {
    chi2_at(dof, normal_limit(p))
}

fn chi2_at(dof: f64, z: f64) -> f64 {
    let h = 2.0 / (9.0 * dof);
    dof * (1.0 - h + z * h.sqrt()).max(0.0).powi(3)
}

/// Standard normal deviate with upper tail `p` (Abramowitz-Stegun 26.2.23).
fn normal_limit(p: f64) -> f64 {
    let t = (-2.0 * p.clamp(1e-300, 0.5).ln()).sqrt();
    t - (2.515517 + 0.802853 * t + 0.010328 * t * t)
        / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t)
}

/// Solution of a small symmetric information system, with directions the
/// data cannot separate left out.
pub(super) struct Solved {
    pub x: Vec<f64>,
    /// Explained chi-squared, `rhs . x`.
    pub gain: f64,
    pub rank: usize,
}

/// Pseudo-inverse of a small symmetric information matrix and its rank.
pub(super) fn inverse(info: &Mat) -> (Mat, usize) {
    let n = info.n;
    let scale: Vec<f64> =
        (0..n).map(|i| info.at(i, i)).map(|d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 }).collect();
    let mut corr = Mat::zeros(n);
    for i in 0..n {
        for j in 0..n {
            corr.set(i, j, info.at(i, j) * scale[i] * scale[j]);
        }
    }
    let (values, vectors) = mat_sym_eig(&corr);
    let mut out = Mat::zeros(n);
    let mut rank = 0;
    for (value, u) in values.iter().zip(&vectors) {
        if *value > 1e-4 {
            rank += 1;
            for i in 0..n {
                for j in 0..n {
                    out.add(i, j, u[i] * scale[i] * u[j] * scale[j] / value);
                }
            }
        }
    }
    (out, rank)
}

pub(super) fn solve(info: &Mat, rhs: &[f64]) -> Option<Solved> {
    let (inv, rank) = inverse(info);
    let x = inv.mul_vec(rhs);
    let gain = dot(&x, rhs);
    (gain.is_finite() && x.iter().all(|v| v.is_finite())).then_some(Solved { x, gain, rank })
}

/// Posterior mean and covariance of coefficients with independent zero-mean
/// Gaussian priors of variance `prior`, given information and score in units
/// of the noise variance.
pub(super) fn posterior(info: &Mat, score: &[f64], prior: &[f64]) -> Option<(Vec<f64>, Mat)> {
    let mut precision = info.clone();
    for (i, t) in prior.iter().enumerate() {
        precision.add(i, i, 1.0 / t);
    }
    let cov = chol_inverse(&cholesky(&precision)?);
    let mean = cov.mul_vec(score);
    mean.iter().all(|v| v.is_finite()).then_some((mean, cov))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_match_tables() {
        assert!((normal_limit(0.025) - 1.960).abs() < 2e-3);
        assert!((normal_limit(0.001) - 3.090).abs() < 2e-3);
        assert!((chi2_limit(1.0, 0.05) - 3.84).abs() < 0.15);
        assert!((chi2_limit(2.0, 0.01) - 9.21).abs() < 0.1);
        assert!((chi2_limit(10.0, 0.025) - 20.48).abs() < 0.1);
    }

    #[test]
    fn posterior_second_moment_keeps_the_excess() {
        // Estimate 3 with unit noise: prior variance 8 keeps 8/9 of the square.
        let mut m = Mat::zeros(1);
        m.a = vec![1.0];
        let (mean, cov) = posterior(&m, &[3.0], &[8.0]).unwrap();
        assert!((mean[0] * mean[0] + cov.at(0, 0) - 8.0).abs() < 1e-12);
    }

    #[test]
    fn solve_ignores_duplicated_columns() {
        let mut m = Mat::zeros(2);
        m.a = vec![4.0, 4.0, 4.0, 4.0];
        let s = solve(&m, &[2.0, 2.0]).unwrap();
        assert_eq!(s.rank, 1);
        assert!((s.gain - 1.0).abs() < 1e-12);
    }
}
