//! Symmetric block storage and block-preconditioned conjugate gradients.
use super::{chol_solve_lower, cholesky_lower_inplace, dot_slice};
use std::collections::BTreeMap;

pub struct SparseBlockSym {
    pub block_off: Vec<usize>,
    pub block_dim: Vec<usize>,
    pub n: usize,
    pub blocks: BTreeMap<(usize, usize), Vec<f64>>,
}

impl SparseBlockSym {
    pub fn new(dims: &[usize]) -> SparseBlockSym {
        let mut block_off = Vec::with_capacity(dims.len());
        let mut off = 0;
        for &d in dims {
            block_off.push(off);
            off += d;
        }
        SparseBlockSym { block_off, block_dim: dims.to_vec(), n: off, blocks: BTreeMap::new() }
    }

    pub fn add_block(&mut self, bi: usize, bj: usize, vals: &[f64]) {
        if bi <= bj {
            let di = self.block_dim[bi];
            let dj = self.block_dim[bj];
            let entry = self.blocks.entry((bi, bj)).or_insert_with(|| vec![0.0; di * dj]);
            for (dst, &src) in entry.iter_mut().zip(vals) {
                *dst += src;
            }
        } else {
            let di = self.block_dim[bj];
            let dj = self.block_dim[bi];
            let entry = self.blocks.entry((bj, bi)).or_insert_with(|| vec![0.0; di * dj]);
            for r in 0..dj {
                for c in 0..di {
                    entry[c * dj + r] += vals[r * di + c];
                }
            }
        }
    }

    pub fn matvec(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (&(bi, bj), blk) in &self.blocks {
            let di = self.block_dim[bi];
            let dj = self.block_dim[bj];
            let oi = self.block_off[bi];
            let oj = self.block_off[bj];
            if bi == bj {
                for r in 0..di {
                    let row = &blk[r * dj..(r + 1) * dj];
                    out[oi + r] += dot_slice(row, &x[oj..oj + dj]);
                }
            } else {
                for r in 0..di {
                    let row = &blk[r * dj..(r + 1) * dj];
                    let xi = x[oi + r];
                    let mut acc = 0.0;
                    for c in 0..dj {
                        let v = row[c];
                        acc += v * x[oj + c];
                        out[oj + c] += v * xi;
                    }
                    out[oi + r] += acc;
                }
            }
        }
    }

    pub fn pcg_solve(&self, b: &[f64], max_iters: usize, rel_tol: f64) -> Option<Vec<f64>> {
        let n = self.n;
        if b.len() != n || !rel_tol.is_finite() || rel_tol < 0.0 {
            return None;
        }
        if n == 0 {
            return Some(vec![]);
        }
        let nb = self.block_dim.len();
        let mut precond: Vec<Option<Vec<f64>>> = Vec::with_capacity(nb);
        for bi in 0..nb {
            let d = self.block_dim[bi];
            if d == 0 {
                precond.push(None);
                continue;
            }
            let mut m = self.blocks.get(&(bi, bi)).cloned().unwrap_or_else(|| vec![0.0; d * d]);
            let mut ok = cholesky_lower_inplace(d, &mut m);
            if !ok {
                let mut ridge = 1e-10 * (0..d).map(|k| m[k * d + k].abs()).fold(1.0, f64::max);
                for _ in 0..8 {
                    let mut m2 = self.blocks.get(&(bi, bi)).cloned().unwrap_or_else(|| vec![0.0; d * d]);
                    for k in 0..d {
                        m2[k * d + k] += ridge;
                    }
                    if cholesky_lower_inplace(d, &mut m2) {
                        m = m2;
                        ok = true;
                        break;
                    }
                    ridge *= 10.0;
                }
            }
            if !ok {
                return None;
            }
            precond.push(Some(m));
        }
        let apply_precond = |r: &[f64], z: &mut [f64]| {
            for (bi, block) in precond[..nb].iter().enumerate() {
                let d = self.block_dim[bi];
                if d == 0 {
                    continue;
                }
                let o = self.block_off[bi];
                if let Some(l) = block {
                    let s = chol_solve_lower(d, l, &r[o..o + d]);
                    z[o..o + d].copy_from_slice(&s);
                }
            }
        };
        let b_norm = dot_slice(b, b).sqrt();
        if !b_norm.is_finite() {
            return None;
        }
        if b_norm == 0.0 {
            return Some(vec![0.0; n]);
        }
        let tol = rel_tol * b_norm;
        let mut x = vec![0.0; n];
        let mut r = b.to_vec();
        let mut z = vec![0.0; n];
        apply_precond(&r, &mut z);
        let mut p = z.clone();
        let mut rz = dot_slice(&r, &z);
        if !rz.is_finite() || rz <= 0.0 {
            return None;
        }
        let mut ap = vec![0.0; n];
        for _ in 0..max_iters {
            self.matvec(&p, &mut ap);
            let pap = dot_slice(&p, &ap);
            if pap <= 1e-300 || !pap.is_finite() {
                return None;
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            if dot_slice(&r, &r).sqrt() <= tol {
                return x.iter().all(|v| v.is_finite()).then_some(x);
            }
            apply_precond(&r, &mut z);
            let rz_new = dot_slice(&r, &z);
            if !rz_new.is_finite() || rz_new <= 0.0 {
                return None;
            }
            let beta = rz_new / rz;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }
        None
    }
}
