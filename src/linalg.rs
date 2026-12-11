use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Mat {
    pub n: usize,
    pub a: Vec<f64>,
}

impl Mat {
    pub fn zeros(n: usize) -> Mat {
        Mat { n, a: vec![0.0; n * n] }
    }
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }
    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] += v;
    }
    pub fn diag_max(&self) -> f64 {
        (0..self.n).map(|i| self.at(i, i).abs()).fold(0.0, f64::max)
    }
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.n)
            .map(|i| {
                let row = &self.a[i * self.n..(i + 1) * self.n];
                dot_slice(row, x)
            })
            .collect()
    }
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut k = 0;
    while k + 4 <= n {
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
        k += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while k < n {
        s += a[k] * b[k];
        k += 1;
    }
    s
}

pub fn cholesky_lower_inplace(n: usize, l: &mut [f64]) -> bool {
    for j in 0..n {
        let diag_idx = j * n + j;
        let row_j_prefix = &l[j * n..diag_idx];
        let d = l[diag_idx] - dot_slice(row_j_prefix, row_j_prefix);
        if !(d > 0.0) || !d.is_finite() {
            return false;
        }
        let d = d.sqrt();
        let inv_d = 1.0 / d;
        l[diag_idx] = d;
        if j + 1 < n {
            let (head, tail) = l.split_at_mut((j + 1) * n);
            let rowj = &head[j * n..j * n + j];
            let update = |row: &mut [f64]| {
                let s = row[j] - dot_slice(&row[..j], rowj);
                row[j] = s * inv_d;
            };
            if n - j > 128 {
                tail.par_chunks_mut(n).for_each(update);
            } else {
                tail.chunks_mut(n).for_each(update);
            }
        }
    }
    true
}

pub fn cholesky(m: &Mat) -> Option<Mat> {
    let n = m.n;
    let mut l = m.a.clone();
    if !cholesky_lower_inplace(n, &mut l) {
        return None;
    }
    for i in 0..n {
        let row = &mut l[i * n..(i + 1) * n];
        for v in &mut row[i + 1..n] {
            *v = 0.0;
        }
    }
    Some(Mat { n, a: l })
}

pub fn cholesky_ridged(m: &Mat) -> Option<(Mat, f64)> {
    if let Some(l) = cholesky(m) {
        return Some((l, 0.0));
    }
    let base = m.diag_max().max(1e-300);
    let mut ridge = 1e-12 * base;
    for _ in 0..12 {
        let mut r = m.clone();
        for i in 0..m.n {
            r.a[i * m.n + i] += ridge;
        }
        if let Some(l) = cholesky(&r) {
            return Some((l, ridge));
        }
        ridge *= 10.0;
    }
    None
}

pub fn chol_solve_lower(n: usize, l: &[f64], b: &[f64]) -> Vec<f64> {
    let mut y = b.to_vec();
    for i in 0..n {
        let row = &l[i * n..i * n + i];
        let s = y[i] - dot_slice(row, &y[..i]);
        y[i] = s / l[i * n + i];
    }
    for k in (0..n).rev() {
        let yk = y[k] / l[k * n + k];
        y[k] = yk;
        let row = &l[k * n..k * n + k];
        for i in 0..k {
            y[i] -= row[i] * yk;
        }
    }
    y
}

pub fn chol_solve(l: &Mat, b: &[f64]) -> Vec<f64> {
    chol_solve_lower(l.n, &l.a, b)
}

pub fn chol_inverse(l: &Mat) -> Mat {
    let n = l.n;
    let cols: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|j| {
            let mut e = vec![0.0; n];
            e[j] = 1.0;
            chol_solve(l, &e)
        })
        .collect();
    let mut out = Mat::zeros(n);
    for (j, c) in cols.iter().enumerate() {
        for i in 0..n {
            out.a[i * n + j] = c[i];
        }
    }
    out
}

pub struct SparseBlockSym {
    pub block_off: Vec<usize>,
    pub block_dim: Vec<usize>,
    pub n: usize,
    pub blocks: HashMap<(usize, usize), Vec<f64>>,
}

impl SparseBlockSym {
    pub fn new(dims: &[usize]) -> SparseBlockSym {
        let mut block_off = Vec::with_capacity(dims.len());
        let mut off = 0;
        for &d in dims {
            block_off.push(off);
            off += d;
        }
        SparseBlockSym {
            block_off,
            block_dim: dims.to_vec(),
            n: off,
            blocks: HashMap::new(),
        }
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
            for bi in 0..nb {
                let d = self.block_dim[bi];
                if d == 0 {
                    continue;
                }
                let o = self.block_off[bi];
                if let Some(l) = &precond[bi] {
                    let s = chol_solve_lower(d, l, &r[o..o + d]);
                    z[o..o + d].copy_from_slice(&s);
                }
            }
        };
        let b_norm = dot_slice(b, b).sqrt();
        if !(b_norm > 0.0) {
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
            if !(pap > 1e-300) || !pap.is_finite() {
                break;
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            if dot_slice(&r, &r).sqrt() <= tol {
                break;
            }
            apply_precond(&r, &mut z);
            let rz_new = dot_slice(&r, &z);
            if !rz_new.is_finite() || rz_new <= 0.0 {
                break;
            }
            let beta = rz_new / rz;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }
        x.iter().all(|v| v.is_finite()).then_some(x)
    }
}

pub fn solve_small(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut m: Vec<Vec<f64>> = a.iter().zip(b).map(|(r, &v)| r.iter().copied().chain(std::iter::once(v)).collect()).collect();
    for c in 0..n {
        let mut p = c;
        for r in c + 1..n {
            if m[r][c].abs() > m[p][c].abs() {
                p = r;
            }
        }
        if m[p][c].abs() < 1e-300 {
            return None;
        }
        m.swap(c, p);
        for r in 0..n {
            if r != c {
                let k = m[r][c] / m[c][c];
                if k != 0.0 {
                    for j in c..=n {
                        m[r][j] -= k * m[c][j];
                    }
                }
            }
        }
    }
    let x: Vec<f64> = (0..n).map(|i| m[i][n] / m[i][i]).collect();
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

pub fn sym_eig(input: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = input.len();
    let mut a: Vec<Vec<f64>> = input.to_vec();
    let mut v: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for _ in 0..100 {
        let mut off = 0.0;
        for i in 0..n {
            for j in i + 1..n {
                off += a[i][j] * a[i][j];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p][k];
                    let aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&x, &y| a[x][x].partial_cmp(&a[y][y]).unwrap_or(std::cmp::Ordering::Equal));
    let values = idx.iter().map(|&i| a[i][i]).collect();
    let vectors = idx.iter().map(|&i| (0..n).map(|k| v[k][i]).collect()).collect();
    (values, vectors)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cholesky_inverse_roundtrip() {
        let n = 300;
        let mut m = Mat::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let v = 1.0 / (1.0 + (i as f64 - j as f64).abs());
                m.a[i * n + j] = v + if i == j { n as f64 * 0.1 } else { 0.0 };
            }
        }
        let l = cholesky(&m).unwrap();
        let inv = chol_inverse(&l);
        for i in (0..n).step_by(37) {
            for j in (0..n).step_by(41) {
                let s: f64 = (0..n).map(|k| m.at(i, k) * inv.at(k, j)).sum();
                assert!((s - if i == j { 1.0 } else { 0.0 }).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn sparse_block_pcg_matches_dense_cholesky() {
        let dims = vec![6; 20];
        let n = 120;
        let mut sp = SparseBlockSym::new(&dims);
        let mut dense = Mat::zeros(n);
        for bi in 0..20 {
            let mut diag = vec![0.0; 36];
            for r in 0..6 {
                for c in 0..6 {
                    let v = if r == c { 10.0 + r as f64 } else { 0.2 / (1.0 + (r as f64 - c as f64).abs()) };
                    diag[r * 6 + c] = v;
                    dense.add(bi * 6 + r, bi * 6 + c, v);
                }
            }
            sp.add_block(bi, bi, &diag);
            if bi + 1 < 20 {
                let mut off = vec![0.0; 36];
                for r in 0..6 {
                    for c in 0..6 {
                        let v = -0.35 / (1.0 + (r as f64 - c as f64).abs());
                        off[r * 6 + c] = v;
                        dense.add(bi * 6 + r, (bi + 1) * 6 + c, v);
                        dense.add((bi + 1) * 6 + c, bi * 6 + r, v);
                    }
                }
                sp.add_block(bi, bi + 1, &off);
            }
        }
        let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();
        let l = cholesky(&dense).unwrap();
        let x_dense = chol_solve(&l, &b);
        let x_pcg = sp.pcg_solve(&b, 200, 1e-12).unwrap();
        let err = x_dense.iter().zip(&x_pcg).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(err < 1e-9, "pcg max err {err}");
    }
}
