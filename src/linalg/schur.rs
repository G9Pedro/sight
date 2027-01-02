//! Eliminate independent three-coordinate landmarks from the normal equations.
use super::direct::{SparseCov, SparseSchur};
use super::landmark::LandmarkInverse;
use super::{
    analyze_normalized_rank, chol_inverse, chol_solve, cholesky, cholesky_ridged, pinv_sym, qr_solve_square,
    sym_eig, Mat, RankDiag,
};
use crate::scheduler::prelude::*;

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
        for (k, slot) in slots[..p].iter_mut().enumerate() {
            if matches!(*slot, Slot::Global(usize::MAX)) {
                *slot = Slot::Global(global_of.len());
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
    let scale = (m[0].abs() + m[4].abs() + m[8].abs()).powi(3);
    let upper = invert_point_block([m[0], m[1], m[2], m[4], m[5], m[8]], 1e-24 * scale.max(1e-300))?;
    Some(LandmarkInverse::from_upper(upper).0)
}

/// Shared Schur elimination primitive. Each caller owns its damping and
/// determinant policy. Packing is the upper triangle in row-major order.
#[inline]
pub(crate) fn invert_point_block([xx, xy, xz, yy, yz, zz]: [f64; 6], min_abs_det: f64) -> Option<[f64; 6]> {
    let c00 = yy * zz - yz * yz;
    let c01 = xz * yz - xy * zz;
    let c02 = xy * yz - xz * yy;
    let det = xx * c00 + xy * c01 + xz * c02;
    if !det.is_finite() || det.abs() <= min_abs_det {
        return None;
    }
    let inverse_det = 1.0 / det;
    let c11 = xx * zz - xz * xz;
    let c12 = xy * xz - xx * yz;
    let c22 = xx * yy - xy * xy;
    let inverse = [c00, c01, c02, c11, c12, c22].map(|x| x * inverse_det);
    inverse.iter().all(|x| x.is_finite()).then_some(inverse)
}

pub(super) fn pinv3_sym(m: &[f64; 9], rel_tol: f64) -> ([f64; 9], bool) {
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

impl SchurBlock {
    /// Subtract W V^-1 W^T and, for an optimization step, W V^-1 g.
    /// Covariance uses the same reduction with the undamped inverse.
    fn eliminate(&self, inverse: &[f64; 9], s: &mut Mat, rhs: Option<&mut [f64]>) {
        LandmarkInverse(*inverse).eliminate(self.w.iter().copied(), self.g, rhs, |i, row| {
            for &(column, other) in &self.w[i..] {
                let value = row.contribution(other);
                s.add(row.column, column, -value);
                if row.column != column {
                    s.add(column, row.column, -value);
                }
            }
        });
    }
}

impl SchurSystem {
    pub fn assemble(part: SchurPartition, rows: &[SparseRow]) -> SchurSystem {
        let n_a = part.n_a;
        let n_b = part.n_b;
        let mut h_aa = Mat::zeros(n_a);
        let mut g_a = vec![0.0; n_a];
        let mut blocks: Vec<SchurBlock> =
            (0..n_b).map(|_| SchurBlock { v: [0.0; 9], g: [0.0; 3], w: vec![] }).collect();
        let mut ga_buf: Vec<(usize, f64)> = Vec::with_capacity(16);
        let mut gb_buf: Vec<(usize, usize, f64)> = Vec::with_capacity(12);
        for row in rows {
            let w2 = row.weight * row.weight;
            if w2 <= 0.0 || !w2.is_finite() || !row.res.is_finite() {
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
                for (j, &right) in ga_buf.iter().enumerate().skip(i) {
                    let (ja, vb) = right;
                    let prod = w2 * va * vb;
                    h_aa.a[ia * n_a + ja] += prod;
                    if i != j {
                        h_aa.a[ja * n_a + ia] += prod;
                    }
                }
            }
            if !gb_buf.is_empty() {
                for i in 0..gb_buf.len() {
                    let (bi, ci, vi) = gb_buf[i];
                    let blk = &mut blocks[bi];
                    blk.g[ci] += w2 * vi * row.res;
                    for (j, &right) in gb_buf.iter().enumerate().skip(i) {
                        let (bj, cj, vj) = right;
                        if bi == bj {
                            let prod = w2 * vi * vj;
                            blk.v[3 * ci + cj] += prod;
                            if i != j {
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
            blk.eliminate(&vi, &mut s, Some(&mut rhs));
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
            let step = LandmarkInverse(v_invs[b]).recover(blk.g.map(|v| -v), blk.w.iter().copied(), &dx_a);
            for (index, value) in self.part.block_of[b].into_iter().zip(step) {
                if !value.is_finite() {
                    return None;
                }
                dx[index] = value;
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
    /// Dense inverse of the reduced system. Empty when `sparse` holds it;
    /// read the covariance through `mul_vec`, `quad_form`, `quad_sparse`,
    /// `quad_pair`, `gram` or `to_dense`.
    pub sigma_aa: Mat,
    pub v_invs: Vec<[f64; 9]>,
    pub w_blocks: Vec<Vec<(usize, [f64; 3])>>,
    pub degenerate_blocks: Vec<usize>,
    pub ridge: f64,
    pub rank_diag: Option<RankDiag>,
    /// Factored inverse of the reduced system on the sparse path.
    pub sparse: Option<SparseCov>,
}

impl SchurCov {
    pub fn build(sys: &SchurSystem, compute_rank_diag: bool) -> Option<SchurCov> {
        let n_a = sys.part.n_a;
        // Dense Jacobi is cubic; beyond this size use the sparse backend.
        if n_a > 260 {
            return SparseSchur::from_dense(sys).covariance(compute_rank_diag);
        }
        let mut s = sys.h_aa.clone();
        let mut v_invs = Vec::with_capacity(sys.blocks.len());
        let mut w_blocks = Vec::with_capacity(sys.blocks.len());
        let mut degenerate_blocks = vec![];
        for (b, blk) in sys.blocks.iter().enumerate() {
            let (vi, deg) = pinv3_sym(&blk.v, 1e-11);
            if deg {
                degenerate_blocks.push(b);
            }
            blk.eliminate(&vi, &mut s, None);
            v_invs.push(vi);
            w_blocks.push(blk.w.clone());
        }
        let rank_diag = compute_rank_diag.then(|| analyze_normalized_rank(&s, 1e-8));
        let (sigma_aa, ridge) = if let Some((l, r)) = cholesky_ridged(&s) {
            (chol_inverse(&l), r)
        } else {
            let (pinv, rank, _) = pinv_sym(&s, 1e-10);
            if rank == 0 {
                return None;
            }
            (pinv, 0.0)
        };
        Some(SchurCov {
            part: sys.part.clone(),
            sigma_aa,
            v_invs,
            w_blocks,
            degenerate_blocks,
            ridge,
            rank_diag,
            sparse: None,
        })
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
            let vb = LandmarkInverse(self.v_invs[b]).apply(gb);
            for &(ia, ref wi) in &self.w_blocks[b] {
                r_a[ia] -= wi[0] * vb[0] + wi[1] * vb[1] + wi[2] * vb[2];
            }
        }
        let u_a = match &self.sparse {
            Some(cov) => cov.mul_vec(&r_a),
            None => self.sigma_aa.mul_vec(&r_a),
        };
        let mut u = vec![0.0; self.part.p];
        for (ia, &k) in self.part.global_of.iter().enumerate() {
            u[k] = u_a[ia];
        }
        for (b, tri) in self.part.block_of.iter().enumerate() {
            let inverse = LandmarkInverse(self.v_invs[b]);
            let rhs = tri.map(|k| g[k]);
            let rows = self.w_blocks[b].iter().copied().filter(|(ia, _)| u_a[*ia] != 0.);
            let value = inverse.recover(rhs, rows, &u_a);
            for (&index, component) in tri.iter().zip(value) {
                u[index] = component;
            }
        }
        u
    }

    pub fn quad_form(&self, g: &[f64]) -> f64 {
        if let Some(cov) = &self.sparse {
            return self.sparse_quad(cov, g);
        }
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
            for (i, &channel) in c[..p].iter().enumerate() {
                out.a[i * p + j] = channel;
            }
        }
        out
    }
}
