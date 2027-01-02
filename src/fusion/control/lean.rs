//! Tests whether the items of one group lean the same way.
use super::fit::{Fit, System};
use super::math::*;
use super::score::{dot7, White};

/// Share of its information a direction must keep inside the fit to be judged there.
const MIN_KEPT: f64 = 0.1;

/// chi2 and degrees of freedom of one displacement shared by `blocks`.
///
/// Groups that place something are tested for a shared shift; the others for a shared turn and
/// change of scale. `inside` says whether `fit` used the blocks.
pub(super) fn lean(fit: &Fit, blocks: &[White], inside: bool) -> (f64, usize) {
    let mut s = System::new();
    for b in blocks {
        s.add(b, 1.);
    }
    let extent = fit.setup.frame.extent;
    let unit: Row = std::array::from_fn(|i| if i < 3 { 1. } else { 1. / extent });
    let info = |i: usize, j: usize| s.h[i * DOF + j] * unit[i] * unit[j];
    let places = (0..3).any(|i| info(i, i) > 0.);
    let axes: Vec<usize> = if places { vec![0, 1, 2] } else { vec![3, 4, 5, 6] };
    let n = axes.len();
    let a: Vec<f64> = (0..n * n).map(|k| info(axes[k / n], axes[k % n])).collect();
    let (values, vectors) = eig(&a, n);
    let top = values[n - 1];
    if top <= 0. {
        return (0., 0);
    }
    // Whiten the group's gradient so that independent noise gives unit variance.
    let basis: Vec<Row> = values
        .iter()
        .zip(&vectors)
        .filter(|(v, _)| **v > 1e-6 * top)
        .map(|(v, e)| {
            let mut d = [0.; DOF];
            for (k, &i) in axes.iter().enumerate() {
                d[i] = e[k] * unit[i] / v.sqrt();
            }
            d
        })
        .collect();
    let m = basis.len();
    let g: Vec<f64> = basis.iter().map(|d| dot7(d, &s.g)).collect();
    let through: Vec<Row> = basis
        .iter()
        .map(|d| {
            let hd = times(&s.h, d);
            times(&fit.cov, &hd)
        })
        .collect();
    let sign = if inside { -1. } else { 1. };
    let c: Vec<f64> = (0..m * m)
        .map(|k| {
            let (i, j) = (k / m, k % m);
            let own = if i == j { 1. } else { 0. };
            own + sign * dot7(&times(&s.h, &basis[i]), &through[j])
        })
        .collect();
    let (values, vectors) = eig(&c, m);
    let chi2 = values.iter().zip(&vectors).map(|(v, e)| dot7(e, &g).powi(2) / v.max(MIN_KEPT)).sum();
    (chi2, m)
}

fn times(a: &M7, x: &Row) -> Row {
    std::array::from_fn(|i| dot7(&a[i * DOF..(i + 1) * DOF], x))
}
