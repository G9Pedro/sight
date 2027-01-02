//! Quadratic forms of `SchurCov` over sparse gradients, on either path.

use super::covariance::SparseCov;
use super::matrix::canonicalize;
use super::reduced::{Plan, SparseSchur};
use crate::linalg::landmark::LandmarkInverse;
use crate::linalg::{SchurCov, SchurPartition, Slot, SparseRow};
use std::array::from_fn;

type Entries = [(usize, f64)];
type Gram<const K: usize> = [[f64; K]; K];

impl SchurCov {
    /// Covariance of a problem from its Jacobian rows, at any size.
    pub fn from_rows(part: &SchurPartition, rows: &[SparseRow], compute_rank: bool) -> Option<SchurCov> {
        SparseSchur::assemble(part, rows, &mut Plan::default()).covariance(compute_rank)
    }

    /// gᵀ Σ g without forming Σ g.
    pub(crate) fn sparse_quad(&self, cov: &SparseCov, g: &[f64]) -> f64 {
        let entries = g.iter().copied().enumerate().filter(|e| e.1 != 0.0).map(|(k, v)| (k, [v]));
        self.joint::<1>(cov, entries)[0][0]
    }

    /// gᵀ Σ g for g given by its nonzero entries; repeats are summed.
    pub fn quad_sparse(&self, g: &Entries) -> f64 {
        self.joint_any([g])[0][0]
    }

    /// [aᵀ Σ a, aᵀ Σ b, bᵀ Σ b] for two sparse gradients, such as the two
    /// rows of one image measurement.
    pub fn quad_pair(&self, a: &Entries, b: &Entries) -> [f64; 3] {
        let m = self.joint_any([a, b]);
        [m[0][0], m[0][1], m[1][1]]
    }

    /// G Σ Gᵀ for a few sparse gradients, row-major.
    pub fn gram(&self, rows: &[Vec<(usize, f64)>]) -> Vec<Vec<f64>> {
        match rows {
            [a] => self.joint_any::<1>([a]).map(Vec::from).into(),
            [a, b] => self.joint_any::<2>([a, b]).map(Vec::from).into(),
            [a, b, c] => self.joint_any::<3>([a, b, c]).map(Vec::from).into(),
            _ => {
                let rows: Vec<&Entries> = rows.iter().map(Vec::as_slice).collect();
                self.solved_gram(&rows)
            }
        }
    }

    fn joint_any<const K: usize>(&self, rows: [&Entries; K]) -> Gram<K> {
        if let Some(cov) = &self.sparse {
            let entries = rows.iter().enumerate().flat_map(|(q, row)| {
                row.iter().map(move |&(k, v)| {
                    let mut e = [0.0; K];
                    e[q] = v;
                    (k, e)
                })
            });
            return self.joint(cov, entries);
        }
        let m = self.solved_gram(&rows);
        from_fn(|i| from_fn(|j| m[i][j]))
    }

    /// G Σ Gᵀ through one full solve per gradient.
    fn solved_gram(&self, rows: &[&Entries]) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; rows.len()]; rows.len()];
        let mut dense = vec![0.0; self.part.p];
        for (j, r) in rows.iter().enumerate() {
            dense.fill(0.0);
            r.iter().for_each(|&(i, v)| dense[i] += v);
            let u = self.mul_vec(&dense);
            for (row, s) in out.iter_mut().zip(rows) {
                row[j] = s.iter().map(|&(c, v)| v * u[c]).sum();
            }
        }
        out
    }

    /// Eᵀ V⁻¹ E + (R − W U)ᵀ Σ (R − W U), with U = V⁻¹ E.
    fn joint<const K: usize>(
        &self,
        cov: &SparseCov,
        entries: impl Iterator<Item = (usize, [f64; K])>,
    ) -> Gram<K> {
        let mut reduced: Vec<(usize, [f64; K])> = Vec::with_capacity(entries.size_hint().0);
        let mut local: Vec<(usize, [[f64; 3]; K])> = vec![];
        for (k, v) in entries {
            match self.part.slots[k] {
                Slot::Global(i) => reduced.push((i, v)),
                Slot::Block { blk, comp } => {
                    let at = local.iter().position(|e| e.0 == blk).unwrap_or_else(|| {
                        local.push((blk, [[0.0; 3]; K]));
                        local.len() - 1
                    });
                    for (e, x) in local[at].1.iter_mut().zip(v) {
                        e[comp] += x;
                    }
                }
            }
        }
        canonicalize(&mut reduced, |a, b| (0..K).for_each(|q| a[q] += b[q]));

        let mut total = [[0.0; K]; K];
        let single = local.len() == 1;
        for (b, e) in local {
            let inverse = LandmarkInverse(self.v_invs[b]);
            let u = e.map(|x| inverse.apply(x));
            add(&mut total, &outer(&e, &u), 1.0);
            let w = &self.w_blocks[b];
            if let Some(m) = single.then(|| cov.landmark(b, w)).flatten() {
                if let Some(cross) = cross_term(&reduced, w, &m.cross, &u) {
                    let gram = LandmarkInverse(m.gram);
                    add(&mut total, &outer(&u, &u.map(|x| gram.apply(x))), 1.0);
                    add(&mut total, &cov.gram(&reduced), 1.0);
                    add(&mut total, &cross, -1.0);
                    return total;
                }
            }
            reduced.extend(w.iter().map(|&(i, wi)| (i, u.map(|x| -dot3(wi, x)))));
        }
        add(&mut total, &cov.gram(&canonical(reduced)), 1.0);
        total
    }
}

fn canonical<const K: usize>(mut g: Vec<(usize, [f64; K])>) -> Vec<(usize, [f64; K])> {
    canonicalize(&mut g, |a, b| (0..K).for_each(|q| a[q] += b[q]));
    g
}

/// Rᵀ Σ W U + (Rᵀ Σ W U)ᵀ, when R lies on the columns of W.
fn cross_term<const K: usize>(
    reduced: &[(usize, [f64; K])],
    w: &[(usize, [f64; 3])],
    sigma_w: &[[f64; 3]],
    u: &[[f64; 3]; K],
) -> Option<Gram<K>> {
    let mut out = [[0.0; K]; K];
    for &(i, r) in reduced {
        let c = sigma_w[w.binary_search_by_key(&i, |e| e.0).ok()?];
        let cu = u.map(|x| dot3(c, x));
        for p in 0..K {
            for q in 0..K {
                out[p][q] += r[p] * cu[q] + r[q] * cu[p];
            }
        }
    }
    Some(out)
}

fn outer<const K: usize>(a: &[[f64; 3]; K], b: &[[f64; 3]; K]) -> Gram<K> {
    from_fn(|p| from_fn(|q| dot3(a[p], b[q])))
}

fn add<const K: usize>(total: &mut Gram<K>, m: &Gram<K>, sign: f64) {
    for (t, row) in total.iter_mut().flatten().zip(m.iter().flatten()) {
        *t += sign * row;
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
