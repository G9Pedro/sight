//! Leverage of sparse residual rows: the block J C Jᵀ of the fitted
//! covariance, evaluated without forming a dense vector per row.
use crate::linalg::SchurCov;

type Sparse = [(usize, f64)];

/// Quadratic forms of one covariance, on its dense or sparse path.
pub(crate) struct Leverage<'a> {
    cov: &'a SchurCov,
}

impl<'a> Leverage<'a> {
    pub fn new(cov: &'a SchurCov) -> Self {
        Self { cov }
    }

    /// gᵀ C g.
    pub fn one(&self, g: &Sparse) -> f64 {
        self.cov.quad_sparse(g)
    }

    /// [aᵀ C a, aᵀ C b, bᵀ C b].
    pub fn two(&self, a: &Sparse, b: &Sparse) -> [f64; 3] {
        self.cov.quad_pair(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Rng;
    use crate::linalg::{SchurPartition, SchurSystem, SparseRow};

    #[test]
    fn sparse_leverage_matches_the_dense_product() {
        let mut rng = Rng::new(3);
        let part = SchurPartition::new(10, &[[4, 5, 6], [7, 8, 9]]);
        let mut rows: Vec<SparseRow> =
            (0..10).map(|k| SparseRow { res: 0.0, weight: 1.0, entries: vec![(k, 1.0)] }).collect();
        for i in 0..12 {
            let base = 4 + 3 * (i % 2);
            let entries = [i % 4, (i + 1) % 4, base, base + 1, base + 2, base]
                .into_iter()
                .map(|k| (k, rng.gauss()))
                .collect();
            rows.push(SparseRow { res: 0.0, weight: 1.0, entries });
        }
        let dense_cov = SchurCov::build(&SchurSystem::assemble(part.clone(), &rows), false).unwrap();
        let sparse_cov = SchurCov::from_rows(&part, &rows, false).unwrap();
        for cov in [dense_cov, sparse_cov] {
            let dense = |g: &Sparse| {
                let mut d = vec![0.0; 10];
                g.iter().for_each(|&(k, v)| d[k] += v);
                d
            };
            let form = |a: &Sparse, b: &Sparse| -> f64 {
                dense(a).iter().zip(cov.mul_vec(&dense(b))).map(|(x, y)| x * y).sum()
            };
            let lev = Leverage::new(&cov);
            for pair in rows[10..].windows(3) {
                for (a, b) in [(&pair[0].entries, &pair[1].entries), (&pair[0].entries, &pair[2].entries)] {
                    let [aa, ab, bb] = lev.two(a, b);
                    assert!((aa - form(a, a)).abs() < 1e-10);
                    assert!((ab - form(a, b)).abs() < 1e-10);
                    assert!((bb - form(b, b)).abs() < 1e-10);
                    assert!((lev.one(a) - aa).abs() < 1e-12);
                }
            }
        }
    }
}
