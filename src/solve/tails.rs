//! Upper tails of the normal and chi-squared laws for family-wise tests.

/// Probability that a clean scene raises at least one false alarm in a family of tests.
pub const FAMILY_ALPHA: f64 = 0.01;

/// Per-test level that holds the family-wise rate at `FAMILY_ALPHA` (Bonferroni).
pub fn per_test_alpha(tests: usize) -> f64 {
    FAMILY_ALPHA / tests.max(1) as f64
}

/// Complementary error function, relative error below 1.2e-7 (Numerical Recipes).
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = [
        0.17087277,
        -0.82215223,
        1.48851587,
        -1.13520398,
        0.27886807,
        -0.18628806,
        0.09678418,
        0.37409196,
        1.00002368,
    ]
    .iter()
    .fold(0.0, |acc, c| acc * t + c);
    let r = t * (-z * z - 1.26551223 + t * poly).exp();
    if x >= 0.0 {
        r
    } else {
        2.0 - r
    }
}

/// Two-sided tail of a standard normal.
pub fn normal_tail(z: f64) -> f64 {
    erfc(z.abs() / std::f64::consts::SQRT_2)
}

/// |z| exceeded with two-sided probability `alpha`.
pub fn normal_critical(alpha: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 40.0);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if normal_tail(mid) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Gate on a scalar standardized residual: never stricter than `floor`,
/// and wide enough that `tests` clean rows rarely trip it.
pub fn scalar_gate(tests: usize, floor: f64) -> f64 {
    normal_critical(per_test_alpha(tests)).max(floor)
}

/// Critical value of a chi-squared statistic with one or two degrees of
/// freedom, returned as its square root.
pub fn pick_gate(tests: usize, dof: usize, floor: f64) -> f64 {
    let alpha = per_test_alpha(tests);
    let crit = if dof >= 2 { (-2.0 * alpha.ln()).sqrt() } else { normal_critical(alpha) };
    crit.max(floor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critical_values_match_tables() {
        assert!((normal_critical(0.05) - 1.959964).abs() < 1e-5);
        assert!((normal_critical(0.001) - 3.290527).abs() < 1e-5);
        assert!((pick_gate(1, 2, 0.0).powi(2) - 9.21034).abs() < 1e-4);
    }

    #[test]
    fn gates_grow_with_the_family_and_respect_the_floor() {
        assert_eq!(scalar_gate(10, 4.0), 4.0);
        assert!(scalar_gate(80_000, 4.0) > 5.0);
        assert!(pick_gate(40_000, 2, 3.5) > pick_gate(400, 2, 3.5));
    }
}
