//! Thick-restarted block Lanczos for the largest eigenpairs of a symmetric
//! operator, with full reorthogonalization.

use super::dense_eig::eigen;
use super::factor::axpy;
use crate::linalg::dot_slice;

pub(crate) struct Ritz {
    pub values: Vec<f64>,
    pub vectors: Vec<Vec<f64>>,
    pub converged: bool,
}

pub(crate) struct Search<'a> {
    pub n: usize,
    /// Eigenpairs wanted, largest first.
    pub want: usize,
    pub block: usize,
    pub max_steps: usize,
    /// Whether a pair with this value and residual norm is settled.
    pub settled: &'a dyn Fn(f64, f64) -> bool,
}

fn noise(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect()
}

fn norm(v: &[f64]) -> f64 {
    dot_slice(v, v).sqrt()
}

/// Orthonormalize `v` against `basis`. False when nothing is left of it.
fn orthonormalize(v: &mut [f64], basis: &[Vec<f64>]) -> bool {
    let before = norm(v);
    if before == 0.0 || !before.is_finite() {
        return false;
    }
    for _ in 0..2 {
        for b in basis {
            let c = dot_slice(v, b);
            axpy(v, b, -c);
        }
    }
    let after = norm(v);
    if after <= 1e-10 * before {
        return false;
    }
    let inv = 1.0 / after;
    v.iter_mut().for_each(|x| *x *= inv);
    true
}

fn combine(basis: &[Vec<f64>], coef: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (b, &c) in basis.iter().zip(coef) {
        axpy(&mut out, b, c);
    }
    out
}

/// Projected eigenproblem, largest first. `cache[j][i]` holds T(i, j).
fn project(v: &[Vec<f64>], w: &[Vec<f64>], cache: &mut Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let m = v.len();
    for j in cache.len()..m {
        cache.push((0..=j).map(|i| 0.5 * (dot_slice(&v[i], &w[j]) + dot_slice(&v[j], &w[i]))).collect());
    }
    let mut t = vec![0.0; m * m];
    for (j, col) in cache.iter().enumerate() {
        for (i, &x) in col.iter().enumerate() {
            t[i * m + j] = x;
            t[j * m + i] = x;
        }
    }
    let (mut values, vectors) = eigen(m, &t);
    values.reverse();
    let coefs = vectors.chunks(m.max(1)).rev().map(<[f64]>::to_vec).collect();
    (values, coefs)
}

pub(crate) fn largest(search: &Search, op: &mut dyn FnMut(&[f64]) -> Vec<f64>) -> Ritz {
    let n = search.n;
    let want = search.want.min(n);
    if want == 0 {
        return Ritz { values: vec![], vectors: vec![], converged: true };
    }
    let block = search.block.clamp(1, n);
    let keep = (want + block.max(want / 2) + 2).min(n);
    let limit = (2 * keep + 2 * block).max(24).min(n);

    let mut seed = 1u64;
    let mut v: Vec<Vec<f64>> = Vec::with_capacity(limit);
    let mut w: Vec<Vec<f64>> = Vec::with_capacity(limit);
    let mut fresh = |v: &mut Vec<Vec<f64>>| {
        for _ in 0..4 {
            seed += 1;
            let mut x = noise(seed, n);
            if orthonormalize(&mut x, v) {
                v.push(x);
                return true;
            }
        }
        false
    };
    // Start wide enough to hold every wanted pair, so that a basis cut
    // short by the step budget still has them all.
    for _ in 0..block.max(want) {
        fresh(&mut v);
    }
    let mut steps = 0;
    loop {
        // Expand until the basis is full, checking along the way.
        let mut since = 0;
        let mut cache = vec![];
        let mut from = w.len();
        let (values, coefs, done) = loop {
            while w.len() < v.len() {
                let y = op(&v[w.len()]);
                w.push(y);
                steps += 1;
            }
            since += 1;
            // The expansion below truncates a block that would pass `limit`.
            let full = v.len() >= limit
                || (v.len() >= want && (v.len() + block > limit || steps >= search.max_steps));
            if full || (v.len() >= want && since % 3 == 0) {
                let (values, coefs) = project(&v, &w, &mut cache);
                let done = v.len() == n
                    || (0..want).all(|k| {
                        let theta = values[k];
                        let x = combine(&v, &coefs[k], n);
                        let mut r = combine(&w, &coefs[k], n);
                        axpy(&mut r, &x, -theta);
                        (search.settled)(theta, norm(&r))
                    });
                if done || full {
                    break (values, coefs, done);
                }
            }
            let start = v.len();
            for y in &w[from..start] {
                if v.len() >= limit {
                    break;
                }
                let mut x = y.clone();
                if orthonormalize(&mut x, &v) {
                    v.push(x);
                }
            }
            if v.len() == start && !fresh(&mut v) {
                let (values, coefs) = project(&v, &w, &mut cache);
                let complete = values.len() >= want;
                break (values, coefs, complete);
            }
            from = start;
        };
        let take = want.min(values.len());
        if done || take < want || steps >= search.max_steps {
            return Ritz {
                vectors: coefs[..take].iter().map(|c| combine(&v, c, n)).collect(),
                values: values[..take].to_vec(),
                converged: done,
            };
        }
        // Thick restart: retained pairs plus the residuals that extend them.
        let kept = keep.min(values.len());
        let nv: Vec<Vec<f64>> = coefs[..kept].iter().map(|c| combine(&v, c, n)).collect();
        let nw: Vec<Vec<f64>> = coefs[..kept].iter().map(|c| combine(&w, c, n)).collect();
        v = nv;
        w = nw;
        let mut added = 0;
        let mut residuals: Vec<(f64, Vec<f64>)> = (0..kept)
            .map(|k| {
                let mut r = w[k].clone();
                axpy(&mut r, &v[k], -values[k]);
                (norm(&r) / values[k].abs().max(1e-300), r)
            })
            .collect();
        // Prefer unsettled wanted pairs, then the guard pairs.
        residuals[..take].sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, mut r) in residuals {
            if added == block {
                break;
            }
            if orthonormalize(&mut r, &v) {
                v.push(r);
                added += 1;
            }
        }
        if added == 0 && !fresh(&mut v) {
            return Ritz { vectors: v[..take].to_vec(), values: values[..take].to_vec(), converged: true };
        }
    }
}
