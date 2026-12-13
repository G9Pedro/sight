use rayon::prelude::*;
use std::collections::BTreeMap;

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
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] = v;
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
        SparseBlockSym {
            block_off,
            block_dim: dims.to_vec(),
            n: off,
            blocks: BTreeMap::new(),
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
    let scale = a.iter().flat_map(|r| r.iter()).map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
    for _ in 0..100 {
        let mut off = 0.0;
        for i in 0..n {
            for j in i + 1..n {
                off += a[i][j] * a[i][j];
            }
        }
        if off < 1e-30 * scale * scale {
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

pub fn qr_least_squares(a_rows: &[f64], m: usize, n: usize, b_in: &[f64]) -> Option<Vec<f64>> {
    if m < n || n == 0 || a_rows.len() != m * n || b_in.len() != m {
        return None;
    }
    let mut r = a_rows.to_vec();
    let mut rhs = b_in.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut col_norms: Vec<f64> = (0..n).map(|j| (0..m).map(|i| r[i * n + j].powi(2)).sum::<f64>()).collect();
    for k in 0..n {
        let mut piv = k;
        let mut best = col_norms[k];
        for j in k + 1..n {
            if col_norms[j] > best {
                best = col_norms[j];
                piv = j;
            }
        }
        if piv != k {
            perm.swap(k, piv);
            col_norms.swap(k, piv);
            for i in 0..m {
                r.swap(i * n + k, i * n + piv);
            }
        }
        let mut norm2 = 0.0;
        for i in k..m {
            let v = r[i * n + k];
            norm2 += v * v;
        }
        if !(norm2 > 1e-300) {
            return None;
        }
        let alpha = if r[k * n + k] >= 0.0 { -norm2.sqrt() } else { norm2.sqrt() };
        let v0 = r[k * n + k] - alpha;
        let mut v = vec![0.0; m - k];
        v[0] = v0;
        let mut beta_den = v0 * v0;
        for i in k + 1..m {
            let vi = r[i * n + k];
            v[i - k] = vi;
            beta_den += vi * vi;
        }
        if !(beta_den > 1e-300) {
            continue;
        }
        let beta = 2.0 / beta_den;
        r[k * n + k] = alpha;
        for i in k + 1..m {
            r[i * n + k] = 0.0;
        }
        for j in k + 1..n {
            let mut dot = 0.0;
            for i in k..m {
                dot += v[i - k] * r[i * n + j];
            }
            let s = beta * dot;
            for i in k..m {
                r[i * n + j] -= s * v[i - k];
            }
            col_norms[j] = (k + 1..m).map(|i| r[i * n + j].powi(2)).sum();
        }
        let mut dot_b = 0.0;
        for i in k..m {
            dot_b += v[i - k] * rhs[i];
        }
        let sb = beta * dot_b;
        for i in k..m {
            rhs[i] -= sb * v[i - k];
        }
    }
    let max_diag = (0..n).map(|i| r[i * n + i].abs()).fold(0.0, f64::max);
    if !(max_diag > 1e-300) {
        return None;
    }
    let mut y = vec![0.0; n];
    for i in (0..n).rev() {
        let diag = r[i * n + i];
        if diag.abs() < 1e-13 * max_diag {
            return None;
        }
        let mut s = rhs[i];
        for j in i + 1..n {
            s -= r[i * n + j] * y[j];
        }
        y[i] = s / diag;
    }
    let mut x = vec![0.0; n];
    for i in 0..n {
        x[perm[i]] = y[i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

pub fn qr_solve_square(m: &Mat, b: &[f64]) -> Option<Vec<f64>> {
    qr_least_squares(&m.a, m.n, m.n, b)
}

pub fn mat_sym_eig(m: &Mat) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = m.n;
    if n == 0 {
        return (vec![], vec![]);
    }
    let mut a = m.a.clone();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale = a.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
    let tol = 1e-26 * scale * scale;
    for _ in 0..80 {
        let mut off = 0.0;
        for i in 0..n {
            let row = i * n;
            for j in i + 1..n {
                let x = a[row + j];
                off += x * x;
            }
        }
        if off <= tol {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-15 * scale {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = if theta == 0.0 { 1.0 } else { theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt()) };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                let tau = s / (1.0 + c);
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    let nkp = akp - s * (akq + tau * akp);
                    let nkq = akq + s * (akp - tau * akq);
                    a[k * n + p] = nkp;
                    a[p * n + k] = nkp;
                    a[k * n + q] = nkq;
                    a[q * n + k] = nkq;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = vkp - s * (vkq + tau * vkp);
                    v[k * n + q] = vkq + s * (vkp - tau * vkq);
                }
            }
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let vals: Vec<f64> = idx.iter().map(|&i| a[i * n + i]).collect();
    let vecs: Vec<Vec<f64>> = idx.iter().map(|&i| (0..n).map(|k| v[k * n + i]).collect()).collect();
    (vals, vecs)
}

#[derive(Clone, Debug)]
pub struct RankDiag {
    pub rank: usize,
    pub dim: usize,
    pub min_norm_eig: f64,
    pub cond_norm: f64,
    pub null_modes: Vec<(f64, Vec<f64>)>,
}

pub fn analyze_normalized_rank(m: &Mat, tol: f64) -> RankDiag {
    let n = m.n;
    if n == 0 {
        return RankDiag { rank: 0, dim: 0, min_norm_eig: 1.0, cond_norm: 1.0, null_modes: vec![] };
    }
    let mut inv_sqrt = vec![0.0; n];
    let mut zero_cols = vec![];
    for i in 0..n {
        let d = m.at(i, i);
        if d > 1e-30 {
            inv_sqrt[i] = 1.0 / d.sqrt();
        } else {
            zero_cols.push(i);
        }
    }
    let mut norm = Mat::zeros(n);
    for i in 0..n {
        if inv_sqrt[i] == 0.0 {
            continue;
        }
        for j in i..n {
            if inv_sqrt[j] == 0.0 {
                continue;
            }
            let v = m.at(i, j) * inv_sqrt[i] * inv_sqrt[j];
            norm.a[i * n + j] = v;
            norm.a[j * n + i] = v;
        }
    }
    let (vals, vecs) = mat_sym_eig(&norm);
    let max_ev = vals.last().copied().unwrap_or(0.0).max(1e-30);
    let min_ev = vals.first().copied().unwrap_or(0.0).max(0.0);
    let cut = tol * max_ev;
    let mut null_modes = vec![];
    let mut rank = 0;
    for (ev, vec) in vals.iter().zip(&vecs) {
        if *ev > cut {
            rank += 1;
        } else {
            null_modes.push((*ev / max_ev, vec.clone()));
        }
    }
    RankDiag {
        rank,
        dim: n,
        min_norm_eig: min_ev / max_ev,
        cond_norm: if min_ev > 1e-18 * max_ev { max_ev / min_ev } else { f64::INFINITY },
        null_modes,
    }
}

pub fn pinv_sym(m: &Mat, rel_tol: f64) -> (Mat, usize, Vec<f64>) {
    let n = m.n;
    let (vals, vecs) = mat_sym_eig(m);
    let max_ev = vals.iter().copied().fold(0.0, f64::max);
    let cut = rel_tol * max_ev;
    let mut out = Mat::zeros(n);
    let mut rank = 0;
    for (ev, u) in vals.iter().zip(&vecs) {
        if *ev > cut {
            rank += 1;
            let inv = 1.0 / *ev;
            for i in 0..n {
                let ui = u[i] * inv;
                if ui == 0.0 {
                    continue;
                }
                for j in i..n {
                    let v = ui * u[j];
                    out.a[i * n + j] += v;
                    if i != j {
                        out.a[j * n + i] += v;
                    }
                }
            }
        }
    }
    (out, rank, vals)
}

pub fn orthonormalize(vecs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = vec![];
    for v in vecs {
        let mut w = v.clone();
        for b in &basis {
            let d: f64 = w.iter().zip(b).map(|(x, y)| x * y).sum();
            for (wi, bi) in w.iter_mut().zip(b) {
                *wi -= d * bi;
            }
        }
        let n = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n > 1e-10 {
            for wi in &mut w {
                *wi /= n;
            }
            basis.push(w);
        }
    }
    basis
}

pub fn project_out_subspace(v: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = v.to_vec();
    for b in basis {
        let d: f64 = out.iter().zip(b).map(|(x, y)| x * y).sum();
        for (oi, bi) in out.iter_mut().zip(b) {
            *oi -= d * bi;
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub enum Slot {
    Global(usize),
    Block { blk: usize, comp: usize },
}

#[derive(Clone, Debug)]
pub struct SchurPartition {
    pub p: usize,
    pub n_a: usize,
    pub n_b: usize,
    pub slots: Vec<Slot>,
    pub global_of: Vec<usize>,
    pub block_of: Vec<[usize; 3]>,
}

impl SchurPartition {
    pub fn dense_only(p: usize) -> SchurPartition {
        SchurPartition {
            p,
            n_a: p,
            n_b: 0,
            slots: (0..p).map(Slot::Global).collect(),
            global_of: (0..p).collect(),
            block_of: vec![],
        }
    }

    pub fn new(p: usize, independent_triples: &[[usize; 3]]) -> SchurPartition {
        let mut slots = vec![Slot::Global(usize::MAX); p];
        let mut block_of = Vec::with_capacity(independent_triples.len());
        for (b, &tri) in independent_triples.iter().enumerate() {
            for c in 0..3 {
                slots[tri[c]] = Slot::Block { blk: b, comp: c };
            }
            block_of.push(tri);
        }
        let mut global_of = Vec::with_capacity(p.saturating_sub(3 * independent_triples.len()));
        for k in 0..p {
            if matches!(slots[k], Slot::Global(usize::MAX)) {
                slots[k] = Slot::Global(global_of.len());
                global_of.push(k);
            }
        }
        SchurPartition { p, n_a: global_of.len(), n_b: block_of.len(), slots, global_of, block_of }
    }
}

#[derive(Clone, Debug)]
pub struct SparseRow {
    pub res: f64,
    pub weight: f64,
    pub entries: Vec<(usize, f64)>,
}

#[derive(Clone, Debug)]
pub struct SchurBlock {
    pub v: [f64; 9],
    pub g: [f64; 3],
    pub w: Vec<(usize, [f64; 3])>,
}

#[derive(Clone, Debug)]
pub struct SchurSystem {
    pub part: SchurPartition,
    pub h_aa: Mat,
    pub g_a: Vec<f64>,
    pub blocks: Vec<SchurBlock>,
}

#[inline]
pub fn inv3_sym(m: &[f64; 9]) -> Option<[f64; 9]> {
    let a = m[0];
    let b = m[1];
    let c = m[2];
    let d = m[4];
    let e = m[5];
    let f = m[8];
    let c00 = d * f - e * e;
    let c01 = c * e - b * f;
    let c02 = b * e - c * d;
    let det = a * c00 + b * c01 + c * c02;
    let scale = (a.abs() + d.abs() + f.abs()).powi(3);
    if !(det.abs() > 1e-24 * scale.max(1e-300)) || !det.is_finite() {
        return None;
    }
    let id = 1.0 / det;
    let c11 = a * f - c * c;
    let c12 = b * c - a * e;
    let c22 = a * d - b * b;
    Some([c00 * id, c01 * id, c02 * id, c01 * id, c11 * id, c12 * id, c02 * id, c12 * id, c22 * id])
}

fn pinv3_sym(m: &[f64; 9], rel_tol: f64) -> ([f64; 9], bool) {
    if let Some(inv) = inv3_sym(m) {
        return (inv, false);
    }
    let inp = vec![vec![m[0], m[1], m[2]], vec![m[1], m[4], m[5]], vec![m[2], m[5], m[8]]];
    let (vals, vecs) = sym_eig(&inp);
    let max_ev = vals.iter().copied().fold(0.0, f64::max);
    let cut = rel_tol * max_ev;
    let mut out = [0.0; 9];
    for (ev, u) in vals.iter().zip(&vecs) {
        if *ev > cut {
            let inv = 1.0 / *ev;
            for i in 0..3 {
                for j in 0..3 {
                    out[3 * i + j] += inv * u[i] * u[j];
                }
            }
        }
    }
    (out, true)
}

impl SchurSystem {
    pub fn assemble(part: SchurPartition, rows: &[SparseRow]) -> SchurSystem {
        let n_a = part.n_a;
        let n_b = part.n_b;
        let mut h_aa = Mat::zeros(n_a);
        let mut g_a = vec![0.0; n_a];
        let mut blocks: Vec<SchurBlock> = (0..n_b).map(|_| SchurBlock { v: [0.0; 9], g: [0.0; 3], w: vec![] }).collect();
        let mut ga_buf: Vec<(usize, f64)> = Vec::with_capacity(16);
        let mut gb_buf: Vec<(usize, usize, f64)> = Vec::with_capacity(12);
        for row in rows {
            let w2 = row.weight * row.weight;
            if !(w2 > 0.0) || !row.res.is_finite() {
                continue;
            }
            ga_buf.clear();
            gb_buf.clear();
            for &(k, val) in &row.entries {
                if val == 0.0 || !val.is_finite() {
                    continue;
                }
                match part.slots[k] {
                    Slot::Global(ia) => ga_buf.push((ia, val)),
                    Slot::Block { blk, comp } => gb_buf.push((blk, comp, val)),
                }
            }
            for i in 0..ga_buf.len() {
                let (ia, va) = ga_buf[i];
                g_a[ia] += w2 * va * row.res;
                for j in i..ga_buf.len() {
                    let (ja, vb) = ga_buf[j];
                    let prod = w2 * va * vb;
                    h_aa.a[ia * n_a + ja] += prod;
                    if ia != ja {
                        h_aa.a[ja * n_a + ia] += prod;
                    }
                }
            }
            if !gb_buf.is_empty() {
                for i in 0..gb_buf.len() {
                    let (bi, ci, vi) = gb_buf[i];
                    let blk = &mut blocks[bi];
                    blk.g[ci] += w2 * vi * row.res;
                    for j in i..gb_buf.len() {
                        let (bj, cj, vj) = gb_buf[j];
                        if bi == bj {
                            let prod = w2 * vi * vj;
                            blk.v[3 * ci + cj] += prod;
                            if ci != cj {
                                blk.v[3 * cj + ci] += prod;
                            }
                        }
                    }
                    for &(ia, va) in &ga_buf {
                        let prod = w2 * va * vi;
                        if let Some(pos) = blk.w.iter().position(|(a, _)| *a == ia) {
                            blk.w[pos].1[ci] += prod;
                        } else {
                            let mut e = [0.0; 3];
                            e[ci] = prod;
                            blk.w.push((ia, e));
                        }
                    }
                }
            }
        }
        SchurSystem { part, h_aa, g_a, blocks }
    }

    pub fn solve_damped(&self, lambda: f64) -> Option<Vec<f64>> {
        let n_a = self.part.n_a;
        let mut s = self.h_aa.clone();
        let mut rhs = self.g_a.clone();
        let mut v_invs: Vec<[f64; 9]> = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let mut vd = blk.v;
            for c in 0..3 {
                let d = vd[4 * c].max(1e-12);
                vd[4 * c] += lambda * d + 1e-12;
            }
            let vi = inv3_sym(&vd)?;
            let m = blk.w.len();
            let mut wv = Vec::with_capacity(m);
            for &(_, ref wi) in &blk.w {
                wv.push([
                    wi[0] * vi[0] + wi[1] * vi[3] + wi[2] * vi[6],
                    wi[0] * vi[1] + wi[1] * vi[4] + wi[2] * vi[7],
                    wi[0] * vi[2] + wi[1] * vi[5] + wi[2] * vi[8],
                ]);
            }
            for i in 0..m {
                let ia = blk.w[i].0;
                rhs[ia] -= wv[i][0] * blk.g[0] + wv[i][1] * blk.g[1] + wv[i][2] * blk.g[2];
                for j in i..m {
                    let ja = blk.w[j].0;
                    let wj = &blk.w[j].1;
                    let val = wv[i][0] * wj[0] + wv[i][1] * wj[1] + wv[i][2] * wj[2];
                    s.a[ia * n_a + ja] -= val;
                    if ia != ja {
                        s.a[ja * n_a + ia] -= val;
                    }
                }
            }
            v_invs.push(vi);
        }
        for i in 0..n_a {
            let d = self.h_aa.at(i, i).max(1e-12);
            s.a[i * n_a + i] += lambda * d + 1e-12;
        }
        let neg_rhs: Vec<f64> = rhs.iter().map(|x| -x).collect();
        let dx_a = if let Some(l) = cholesky(&s) {
            chol_solve(&l, &neg_rhs)
        } else {
            qr_solve_square(&s, &neg_rhs)?
        };
        if !dx_a.iter().all(|x| x.is_finite()) {
            return None;
        }
        let mut dx = vec![0.0; self.part.p];
        for (ia, &k) in self.part.global_of.iter().enumerate() {
            dx[k] = dx_a[ia];
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            let vi = &v_invs[b];
            let mut rb = [-blk.g[0], -blk.g[1], -blk.g[2]];
            for &(ia, ref wi) in &blk.w {
                let d = dx_a[ia];
                rb[0] -= wi[0] * d;
                rb[1] -= wi[1] * d;
                rb[2] -= wi[2] * d;
            }
            let tri = self.part.block_of[b];
            for c in 0..3 {
                let val = vi[3 * c] * rb[0] + vi[3 * c + 1] * rb[1] + vi[3 * c + 2] * rb[2];
                if !val.is_finite() {
                    return None;
                }
                dx[tri[c]] = val;
            }
        }
        Some(dx)
    }

    pub fn to_dense_normal(&self) -> Mat {
        let p = self.part.p;
        let mut m = Mat::zeros(p);
        for ia in 0..self.part.n_a {
            let gi = self.part.global_of[ia];
            for ja in ia..self.part.n_a {
                let gj = self.part.global_of[ja];
                let v = self.h_aa.at(ia, ja);
                m.a[gi * p + gj] = v;
                m.a[gj * p + gi] = v;
            }
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            let tri = self.part.block_of[b];
            for r in 0..3 {
                for c in 0..3 {
                    m.a[tri[r] * p + tri[c]] = blk.v[3 * r + c];
                }
            }
            for &(ia, ref wi) in &blk.w {
                let gi = self.part.global_of[ia];
                for c in 0..3 {
                    m.a[gi * p + tri[c]] = wi[c];
                    m.a[tri[c] * p + gi] = wi[c];
                }
            }
        }
        m
    }
}

#[derive(Clone, Debug)]
pub struct SchurCov {
    pub part: SchurPartition,
    pub sigma_aa: Mat,
    pub v_invs: Vec<[f64; 9]>,
    pub w_blocks: Vec<Vec<(usize, [f64; 3])>>,
    pub degenerate_blocks: Vec<usize>,
    pub ridge: f64,
    pub rank_diag: Option<RankDiag>,
}

impl SchurCov {
    pub fn build(sys: &SchurSystem, compute_rank_diag: bool) -> Option<SchurCov> {
        let n_a = sys.part.n_a;
        let mut s = sys.h_aa.clone();
        let mut v_invs = Vec::with_capacity(sys.blocks.len());
        let mut w_blocks = Vec::with_capacity(sys.blocks.len());
        let mut degenerate_blocks = vec![];
        for (b, blk) in sys.blocks.iter().enumerate() {
            let (vi, deg) = pinv3_sym(&blk.v, 1e-11);
            if deg {
                degenerate_blocks.push(b);
            }
            let m = blk.w.len();
            let mut wv = Vec::with_capacity(m);
            for &(_, ref wi) in &blk.w {
                wv.push([
                    wi[0] * vi[0] + wi[1] * vi[3] + wi[2] * vi[6],
                    wi[0] * vi[1] + wi[1] * vi[4] + wi[2] * vi[7],
                    wi[0] * vi[2] + wi[1] * vi[5] + wi[2] * vi[8],
                ]);
            }
            for i in 0..m {
                let ia = blk.w[i].0;
                for j in i..m {
                    let ja = blk.w[j].0;
                    let wj = &blk.w[j].1;
                    let val = wv[i][0] * wj[0] + wv[i][1] * wj[1] + wv[i][2] * wj[2];
                    s.a[ia * n_a + ja] -= val;
                    if ia != ja {
                        s.a[ja * n_a + ia] -= val;
                    }
                }
            }
            v_invs.push(vi);
            w_blocks.push(blk.w.clone());
        }
        let rank_diag = if compute_rank_diag && n_a <= 260 {
            Some(analyze_normalized_rank(&s, 1e-8))
        } else {
            None
        };
        let (sigma_aa, ridge) = if let Some((l, r)) = cholesky_ridged(&s) {
            (chol_inverse(&l), r)
        } else if n_a <= 260 {
            let (pinv, rank, _) = pinv_sym(&s, 1e-10);
            if rank == 0 {
                return None;
            }
            (pinv, 0.0)
        } else {
            return None;
        };
        Some(SchurCov { part: sys.part.clone(), sigma_aa, v_invs, w_blocks, degenerate_blocks, ridge, rank_diag })
    }

    pub fn mul_vec(&self, g: &[f64]) -> Vec<f64> {
        let n_a = self.part.n_a;
        let mut r_a = vec![0.0; n_a];
        for (ia, &k) in self.part.global_of.iter().enumerate() {
            r_a[ia] = g[k];
        }
        for (b, tri) in self.part.block_of.iter().enumerate() {
            let gb = [g[tri[0]], g[tri[1]], g[tri[2]]];
            if gb[0] == 0.0 && gb[1] == 0.0 && gb[2] == 0.0 {
                continue;
            }
            let vi = &self.v_invs[b];
            let vb = [
                vi[0] * gb[0] + vi[1] * gb[1] + vi[2] * gb[2],
                vi[3] * gb[0] + vi[4] * gb[1] + vi[5] * gb[2],
                vi[6] * gb[0] + vi[7] * gb[1] + vi[8] * gb[2],
            ];
            for &(ia, ref wi) in &self.w_blocks[b] {
                r_a[ia] -= wi[0] * vb[0] + wi[1] * vb[1] + wi[2] * vb[2];
            }
        }
        let u_a = self.sigma_aa.mul_vec(&r_a);
        let mut u = vec![0.0; self.part.p];
        for (ia, &k) in self.part.global_of.iter().enumerate() {
            u[k] = u_a[ia];
        }
        for (b, tri) in self.part.block_of.iter().enumerate() {
            let mut rb = [g[tri[0]], g[tri[1]], g[tri[2]]];
            for &(ia, ref wi) in &self.w_blocks[b] {
                let ua = u_a[ia];
                if ua != 0.0 {
                    rb[0] -= wi[0] * ua;
                    rb[1] -= wi[1] * ua;
                    rb[2] -= wi[2] * ua;
                }
            }
            let vi = &self.v_invs[b];
            for c in 0..3 {
                u[tri[c]] = vi[3 * c] * rb[0] + vi[3 * c + 1] * rb[1] + vi[3 * c + 2] * rb[2];
            }
        }
        u
    }

    pub fn quad_form(&self, g: &[f64]) -> f64 {
        let u = self.mul_vec(g);
        g.iter().zip(&u).map(|(a, b)| a * b).sum()
    }

    pub fn to_dense(&self) -> Mat {
        let p = self.part.p;
        let cols: Vec<Vec<f64>> = (0..p)
            .into_par_iter()
            .map(|j| {
                let mut e = vec![0.0; p];
                e[j] = 1.0;
                self.mul_vec(&e)
            })
            .collect();
        let mut out = Mat::zeros(p);
        for (j, c) in cols.iter().enumerate() {
            for i in 0..p {
                out.a[i * p + j] = c[i];
            }
        }
        out
    }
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
    fn qr_least_squares_matches_exact_solution() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 2.0, -1.0, 3.0];
        let x_true = [1.5, -2.25, 0.75];
        let mut b = vec![0.0; 4];
        for i in 0..4 {
            b[i] = a[3 * i] * x_true[0] + a[3 * i + 1] * x_true[1] + a[3 * i + 2] * x_true[2];
        }
        let x = qr_least_squares(&a, 4, 3, &b).unwrap();
        for k in 0..3 {
            assert!((x[k] - x_true[k]).abs() < 1e-12);
        }
    }

    #[test]
    fn schur_solve_and_cov_match_dense_cholesky() {
        let p = 14 + 3 * 5;
        let ind: Vec<[usize; 3]> = (0..5).map(|i| [14 + 3 * i, 14 + 3 * i + 1, 14 + 3 * i + 2]).collect();
        let part = SchurPartition::new(p, &ind);
        let mut rows = vec![];
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for cam in 0..2 {
            for pt in 0..5 {
                for _ in 0..2 {
                    let mut entries = vec![];
                    for k in 0..7 {
                        entries.push((7 * cam + k, next() * 2.0));
                    }
                    for c in 0..3 {
                        entries.push((14 + 3 * pt + c, next() * 2.0));
                    }
                    rows.push(SparseRow { res: next(), weight: 1.2, entries });
                }
            }
        }
        for k in 0..14 {
            rows.push(SparseRow { res: next() * 0.1, weight: 0.5, entries: vec![(k, 1.0)] });
        }
        let sys = SchurSystem::assemble(part, &rows);
        let dense = sys.to_dense_normal();
        let mut dense_damped = dense.clone();
        let lam = 0.05;
        for i in 0..p {
            let d = dense.at(i, i).max(1e-12);
            dense_damped.a[i * p + i] += lam * d + 1e-12;
        }
        let mut g_full = vec![0.0; p];
        for row in &rows {
            let w2 = row.weight * row.weight;
            for &(k, v) in &row.entries {
                g_full[k] -= w2 * v * row.res;
            }
        }
        let dx_schur = sys.solve_damped(lam).unwrap();
        let l = cholesky(&dense_damped).unwrap();
        let dx_dense = chol_solve(&l, &g_full);
        for k in 0..p {
            assert!((dx_schur[k] - dx_dense[k]).abs() < 1e-10, "k={k}: {} vs {}", dx_schur[k], dx_dense[k]);
        }
        let scov = SchurCov::build(&sys, true).unwrap();
        let l0 = cholesky(&dense).unwrap();
        let dcov = chol_inverse(&l0);
        let g_test: Vec<f64> = (0..p).map(|_| next()).collect();
        let u_s = scov.mul_vec(&g_test);
        let u_d = dcov.mul_vec(&g_test);
        for k in 0..p {
            assert!((u_s[k] - u_d[k]).abs() < 1e-9, "cov k={k}: {} vs {}", u_s[k], u_d[k]);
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
