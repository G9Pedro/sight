//! Chi-square quantiles from the regularized incomplete gamma function.

/// Lanczos approximation of ln Γ(x), g = 7.
fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = x - 1.0;
    let sum = G[1..].iter().enumerate().fold(G[0], |s, (i, g)| s + g / (x + i as f64 + 1.0));
    let t = x + 7.5;
    0.5 * std::f64::consts::TAU.ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

fn series(a: f64, x: f64, front: f64) -> f64 {
    let (mut term, mut sum, mut k) = (1.0 / a, 1.0 / a, a);
    while term.abs() > sum.abs() * 1e-16 {
        k += 1.0;
        term *= x / k;
        sum += term;
    }
    front * sum
}

/// Upper tail by the modified Lentz continued fraction.
fn continued_fraction(a: f64, x: f64, front: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let guard = |v: f64| if v.abs() < TINY { TINY } else { v };
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    let mut i = 0.0;
    loop {
        i += 1.0;
        let an = -i * (i - a);
        b += 2.0;
        d = 1.0 / guard(an * d + b);
        c = guard(b + an / c);
        let step = d * c;
        h *= step;
        if (step - 1.0).abs() < 1e-15 {
            return front * h;
        }
    }
}

/// P(X ≤ x) for a chi-square variable with `dof` degrees of freedom.
fn cdf(x: f64, dof: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let (a, x) = (dof / 2.0, x / 2.0);
    let front = (a * x.ln() - x - ln_gamma(a)).exp();
    if x < a + 1.0 {
        series(a, x, front)
    } else {
        1.0 - continued_fraction(a, x, front)
    }
}

/// The `p` quantile of the chi-square distribution with `dof` ≥ 1.
pub(super) fn quantile(p: f64, dof: usize) -> f64 {
    let k = dof as f64;
    let (mut lo, mut hi) = (0.0, k.max(1.0));
    while cdf(hi, k) < p {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if cdf(mid, k) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::quantile;

    #[test]
    fn quantiles_match_tabulated_values() {
        for (p, dof, want) in [
            (0.05, 1, 0.003_932_140_000_019_522),
            (0.05, 5, 1.145_476_226_061_769),
            (0.95, 5, 11.070_497_693_516_35),
            (0.99, 5, 15.086_272_469_388_99),
            (0.05, 30, 18.492_660_981_953_47),
            (0.99, 30, 50.892_181_311_517_07),
            (0.05, 1000, 927.594_363_021_0),
        ] {
            let got = quantile(p, dof);
            assert!((got - want).abs() < 1e-8 * want.max(1.0), "p={p} dof={dof}: {got} vs {want}");
        }
    }
}
