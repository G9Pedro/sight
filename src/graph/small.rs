//! 3x3 helpers.
use crate::geom::{M3, V3};
use crate::linalg::{mat_sym_eig, Mat};

/// Inverse of a symmetric positive definite 3x3, or `None` when it is singular.
pub(super) fn inverse(a: &M3) -> Option<M3> {
    let [a0, a1, a2, _, a4, a5, _, _, a8] = *a;
    let c0 = a4 * a8 - a5 * a5;
    let c1 = a2 * a5 - a1 * a8;
    let c2 = a1 * a5 - a2 * a4;
    let det = a0 * c0 + a1 * c1 + a2 * c2;
    if !(det > 1e-14 * a0 * a4 * a8 && det.is_finite()) {
        return None;
    }
    let k = 1. / det;
    let c4 = a0 * a8 - a2 * a2;
    let c5 = a1 * a2 - a0 * a5;
    let c8 = a0 * a4 - a1 * a1;
    Some([c0 * k, c1 * k, c2 * k, c1 * k, c4 * k, c5 * k, c2 * k, c5 * k, c8 * k])
}

/// Inverse over the determined directions of a symmetric 3x3.
pub(super) fn pseudo_inverse(a: &M3) -> M3 {
    if let Some(i) = inverse(a) {
        return i;
    }
    let (values, vectors) = eig(a, 3);
    let top = values[2].max(0.);
    let mut out = [0.; 9];
    for (v, e) in values.iter().zip(&vectors) {
        if *v > 1e-12 * top {
            for i in 0..3 {
                for j in 0..3 {
                    out[3 * i + j] += e[i] * e[j] / v;
                }
            }
        }
    }
    out
}

/// Ascending eigenvalues and their vectors.
pub(super) fn eig(a: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    mat_sym_eig(&Mat { n, a: a.to_vec() })
}

pub(super) fn outer(m: &mut M3, v: &V3, k: f64) {
    for i in 0..3 {
        let w = k * v[i];
        for j in 0..3 {
            m[3 * i + j] += w * v[j];
        }
    }
}

pub(super) fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.;
    }
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f64::total_cmp).1
}
