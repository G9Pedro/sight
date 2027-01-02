//! Bilinear forms `g^T H^-1 h` of a normal matrix from one factorization.
//!
//! Cross-validation needs only the covariance among a few dozen probes in
//! each fold, so it factors the reduced camera system and never inverts it.

use super::stats::dot;
use crate::linalg::landmark::LandmarkInverse;
use crate::linalg::{cholesky_lower_inplace, inv3_sym, Mat, SchurBlock, SchurSystem, Slot};

pub(super) type Probe = Vec<(usize, f64)>;

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Remove the information of `held`, assembled over the same partition.
pub(super) fn subtract(sys: &mut SchurSystem, held: &SchurSystem) {
    for (a, b) in sys.h_aa.a.iter_mut().zip(&held.h_aa.a) {
        *a -= b;
    }
    for (block, gone) in sys.blocks.iter_mut().zip(&held.blocks) {
        if gone.w.is_empty() {
            continue;
        }
        for (a, b) in block.v.iter_mut().zip(&gone.v) {
            *a -= b;
        }
        for (column, w) in &gone.w {
            if let Some((_, kept)) = block.w.iter_mut().find(|(c, _)| c == column) {
                for k in 0..3 {
                    kept[k] -= w[k];
                }
            }
        }
    }
}

/// A right-hand side carried into the reduced system.
struct Reduced {
    /// `L^-1` times the reduced right-hand side.
    whitened: Vec<f64>,
    /// Landmark blocks touched, with their right-hand side and `V^-1` of it.
    local: Vec<(usize, [f64; 3], [f64; 3])>,
}

impl Reduced {
    fn form(&self, other: &Reduced) -> f64 {
        let mut sum = dot(&self.whitened, &other.whitened);
        for (b, _, solved) in &self.local {
            if let Some((_, rhs, _)) = other.local.iter().find(|(c, _, _)| c == b) {
                sum += dot3(solved, rhs);
            }
        }
        sum
    }
}

pub(super) struct Factored {
    sys: SchurSystem,
    inverses: Vec<LandmarkInverse>,
}

impl Factored {
    /// `fallback` supplies the inverse of a landmark block that was already
    /// singular in the full fit. Any other singular block fails the fold.
    pub fn new(mut sys: SchurSystem, fallback: impl Fn(usize) -> Option<[f64; 9]>) -> Option<Factored> {
        let mut inverses = Vec::with_capacity(sys.blocks.len());
        for (b, block) in sys.blocks.iter().enumerate() {
            let inverse = LandmarkInverse(inv3_sym(&block.v).or_else(|| fallback(b))?);
            eliminate(block, inverse, &mut sys.h_aa);
            inverses.push(inverse);
        }
        cholesky_lower_inplace(sys.h_aa.n, &mut sys.h_aa.a).then_some(Factored { sys, inverses })
    }

    fn reduce(&self, g: &Probe) -> Reduced {
        let mut rhs = vec![0.0; self.sys.h_aa.n];
        let mut local: Vec<(usize, [f64; 3], [f64; 3])> = vec![];
        for &(k, v) in g {
            match self.sys.part.slots[k] {
                Slot::Global(i) => rhs[i] += v,
                Slot::Block { blk, comp } => match local.iter_mut().find(|(b, _, _)| *b == blk) {
                    Some(entry) => entry.1[comp] += v,
                    None => {
                        let mut x = [0.0; 3];
                        x[comp] = v;
                        local.push((blk, x, x));
                    }
                },
            }
        }
        self.finish(rhs, local)
    }

    fn reduce_dense(&self, x: &[f64]) -> Reduced {
        let part = &self.sys.part;
        let rhs = part.global_of.iter().map(|&k| x[k]).collect();
        let local = part
            .block_of
            .iter()
            .enumerate()
            .map(|(b, tri)| (b, tri.map(|k| x[k])))
            .filter(|(_, g)| g.iter().any(|v| *v != 0.0))
            .map(|(b, g)| (b, g, g))
            .collect();
        self.finish(rhs, local)
    }

    fn finish(&self, mut rhs: Vec<f64>, mut local: Vec<(usize, [f64; 3], [f64; 3])>) -> Reduced {
        let n = rhs.len();
        for (b, g, solved) in &mut local {
            *solved = self.inverses[*b].apply(*g);
            for (column, w) in &self.sys.blocks[*b].w {
                rhs[*column] -= dot3(w, solved);
            }
        }
        let l = &self.sys.h_aa.a;
        for i in 0..n {
            let row = &l[i * n..i * n + i];
            rhs[i] = (rhs[i] - dot(row, &rhs[..i])) / l[i * n + i];
        }
        Reduced { whitened: rhs, local }
    }

    /// `G H^-1 G^T`, row major, and `G H^-1 pull`.
    pub fn forms(&self, probes: &[Probe], pull: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let reduced: Vec<Reduced> = probes.iter().map(|g| self.reduce(g)).collect();
        let pulled = self.reduce_dense(pull);
        let m = reduced.len();
        let mut cov = vec![0.0; m * m];
        let mut moved = Vec::with_capacity(m);
        for (i, a) in reduced.iter().enumerate() {
            for (j, b) in reduced.iter().enumerate().skip(i) {
                let v = a.form(b);
                cov[i * m + j] = v;
                cov[j * m + i] = v;
            }
            let mut sum = dot(&a.whitened, &pulled.whitened);
            for (b, _, solved) in &a.local {
                if let Ok(at) = pulled.local.binary_search_by_key(b, |e| e.0) {
                    sum += dot3(solved, &pulled.local[at].1);
                }
            }
            moved.push(sum);
        }
        (cov, moved)
    }
}

fn eliminate(block: &SchurBlock, inverse: LandmarkInverse, s: &mut Mat) {
    inverse.eliminate(block.w.iter().copied(), [0.0; 3], None, |i, row| {
        for &(column, other) in &block.w[i..] {
            let v = row.contribution(other);
            s.add(row.column, column, -v);
            if row.column != column {
                s.add(column, row.column, -v);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{SchurCov, SchurPartition, SparseRow};

    #[test]
    fn forms_match_the_explicit_covariance() {
        let part = SchurPartition::new(8, &[[2, 3, 4], [5, 6, 7]]);
        let row = |entries: Vec<(usize, f64)>| SparseRow { res: 0.0, weight: 1.0, entries };
        let mut rows: Vec<SparseRow> = (0..8).map(|k| row(vec![(k, 1.0 + k as f64 * 0.1)])).collect();
        rows.push(row(vec![(0, 1.0), (1, -0.5), (2, 0.7), (3, 0.2)]));
        rows.push(row(vec![(1, 0.8), (4, 1.1), (3, -0.4)]));
        rows.push(row(vec![(0, -0.6), (5, 0.9), (7, 0.3)]));
        let held = vec![row(vec![(1, 2.0), (6, 1.5), (5, 0.5)])];
        let all: Vec<SparseRow> = rows.iter().chain(&held).cloned().collect();
        let mut sys = SchurSystem::assemble(part.clone(), &all);
        subtract(&mut sys, &SchurSystem::assemble(part.clone(), &held));
        let cov = SchurCov::build(&SchurSystem::assemble(part, &rows), false).unwrap();
        let probes: Vec<Probe> = vec![vec![(0, 1.0), (2, -0.5)], vec![(2, 0.3), (6, 1.0), (3, 0.4)]];
        let pull: Vec<f64> = (0..8).map(|k| 0.5 - 0.2 * k as f64).collect();
        let (c, moved) = Factored::new(sys, |_| None).unwrap().forms(&probes, &pull);
        let dense = |g: &Probe| {
            let mut x = vec![0.0; 8];
            g.iter().for_each(|&(k, v)| x[k] = v);
            x
        };
        for i in 0..2 {
            let u = cov.mul_vec(&dense(&probes[i]));
            assert!((moved[i] - dot(&u, &pull)).abs() < 1e-10);
            for j in 0..2 {
                assert!((c[2 * i + j] - dot(&u, &dense(&probes[j]))).abs() < 1e-10);
            }
        }
    }
}
