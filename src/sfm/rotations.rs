//! Average relative rotations on SO(3).

use super::{scale3, M3, V3};
use crate::geom::{mul3, norm, rodrigues, tr3};
use crate::linalg::{chol_solve, cholesky_ridged, Mat};

pub fn log_so3(r: &M3) -> V3 {
    let cos_th = ((r[0] + r[4] + r[8] - 1.0) * 0.5).clamp(-1.0, 1.0);
    let th = cos_th.acos();
    let v = [r[7] - r[5], r[2] - r[6], r[3] - r[1]];
    if th < 1e-7 {
        [0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]
    } else {
        let s = th / (2.0 * th.sin());
        [s * v[0], s * v[1], s * v[2]]
    }
}

pub fn average_rotations_so3(
    n: usize,
    edges: &[(usize, usize, M3, f64)],
    init: &[M3],
    fixed: &[bool],
    iters: usize,
) -> Vec<M3> {
    if n < 2 || edges.is_empty() || init.len() != n {
        return init.to_vec();
    }
    let mut rots = init.to_vec();
    let mut anchored = fixed.to_vec();
    if anchored.len() != n {
        anchored = vec![false; n];
    }
    if !anchored.iter().any(|&f| f) {
        anchored[0] = true;
    }
    let dim = 3 * n;
    for it in 0..iters {
        let scale_r = if it < iters / 2 { 5.0_f64.to_radians() } else { 1.5_f64.to_radians() };
        let mut h = Mat::zeros(dim);
        let mut g = vec![0.0; dim];
        for &(i, j, r_ij, w_base) in edges {
            if i >= n || j >= n || i == j || (w_base.is_nan() || w_base <= 0.0) {
                continue;
            }
            let r_pred = mul3(&r_ij, &rots[i]);
            let r_err_mat = mul3(&r_pred, &tr3(&rots[j]));
            let r_err = log_so3(&r_err_mat);
            let e_norm = norm(&r_err);
            let q = e_norm / scale_r;
            let w_rob = if it < iters / 2 {
                1.0 / (1.0 + q * q)
            } else {
                let d = 1.0 + q * q;
                1.0 / (d * d)
            };
            let w = w_base * w_rob;
            for row in 0..3 {
                let re = r_err[row];
                let a = [r_ij[3 * row], r_ij[3 * row + 1], r_ij[3 * row + 2]];
                for u in 0..3 {
                    g[3 * i + u] += w * a[u] * re;
                    for v in 0..3 {
                        h.add(3 * i + u, 3 * i + v, w * a[u] * a[v]);
                    }
                    h.add(3 * i + u, 3 * j + row, -w * a[u]);
                    h.add(3 * j + row, 3 * i + u, -w * a[u]);
                }
                g[3 * j + row] -= w * re;
                h.add(3 * j + row, 3 * j + row, w);
            }
        }
        for (i, &fixed) in anchored[..n].iter().enumerate() {
            if fixed {
                for k in 0..3 {
                    let idx = 3 * i + k;
                    for c in 0..dim {
                        h.a[idx * dim + c] = 0.0;
                        h.a[c * dim + idx] = 0.0;
                    }
                    h.a[idx * dim + idx] = 1.0;
                    g[idx] = 0.0;
                }
            } else {
                for k in 0..3 {
                    let idx = 3 * i + k;
                    h.a[idx * dim + idx] += 1e-9;
                }
            }
        }
        let neg_g: Vec<f64> = g.iter().map(|v| -v).collect();
        let Some((chol, _)) = cholesky_ridged(&h) else {
            break;
        };
        let step = chol_solve(&chol, &neg_g);
        if !step.iter().all(|v| v.is_finite()) {
            break;
        }
        let mut max_step = 0.0_f64;
        for i in 0..n {
            if anchored[i] {
                continue;
            }
            let w = [step[3 * i], step[3 * i + 1], step[3 * i + 2]];
            let wn = norm(&w);
            let w_clamped = if wn > 0.35 { scale3(&w, 0.35 / wn) } else { w };
            max_step = max_step.max(norm(&w_clamped));
            rots[i] = mul3(&rodrigues(&w_clamped), &rots[i]);
        }
        if max_step < 1e-6 {
            break;
        }
    }
    rots
}

pub(super) fn rot_angle_between(r1: &M3, r2: &M3) -> f64 {
    let m = mul3(r1, &tr3(r2));
    let tr = m[0] + m[4] + m[8];
    ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos()
}
