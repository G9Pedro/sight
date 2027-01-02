//! Leverage of sparse residual rows: the block J C Jᵀ of the fitted
//! covariance, evaluated without forming a dense vector per row.
use crate::linalg::landmark::LandmarkInverse;
use crate::linalg::{SchurCov, Slot};

type Sparse = [(usize, f64)];

/// A sparse gradient reduced onto the global system, plus the landmark
/// part that was eliminated from it.
struct Reduced {
    global: Vec<(usize, f64)>,
    /// (block, V⁻¹ g_b, g_b)
    local: Vec<(usize, [f64; 3], [f64; 3])>,
}

/// Scratch space reused across rows on one worker.
pub(crate) struct Leverage<'a> {
    cov: &'a SchurCov,
    acc: Vec<f64>,
    touched: Vec<usize>,
    mark: Vec<bool>,
}

impl<'a> Leverage<'a> {
    pub fn new(cov: &'a SchurCov) -> Self {
        let n = cov.part.n_a;
        Self { cov, acc: vec![0.0; n], touched: vec![], mark: vec![false; n] }
    }

    fn add(&mut self, i: usize, v: f64) {
        if !self.mark[i] {
            self.mark[i] = true;
            self.touched.push(i);
        }
        self.acc[i] += v;
    }

    fn reduce(&mut self, g: &Sparse) -> Reduced {
        let cov = self.cov;
        let mut local: Vec<(usize, [f64; 3], [f64; 3])> = vec![];
        for &(k, v) in g {
            if v == 0.0 {
                continue;
            }
            match cov.part.slots[k] {
                Slot::Global(i) => self.add(i, v),
                Slot::Block { blk, comp } => match local.iter_mut().find(|l| l.0 == blk) {
                    Some(l) => l.2[comp] += v,
                    None => {
                        let mut b = [0.0; 3];
                        b[comp] = v;
                        local.push((blk, [0.0; 3], b));
                    }
                },
            }
        }
        for (blk, solved, b) in &mut local {
            *solved = LandmarkInverse(cov.v_invs[*blk]).apply(*b);
            for &(i, w) in &cov.w_blocks[*blk] {
                self.add(i, -(w[0] * solved[0] + w[1] * solved[1] + w[2] * solved[2]));
            }
        }
        let mut global = Vec::with_capacity(self.touched.len());
        for &i in &self.touched {
            global.push((i, self.acc[i]));
            self.acc[i] = 0.0;
            self.mark[i] = false;
        }
        self.touched.clear();
        Reduced { global, local }
    }

    fn cross(&self, a: &Reduced, b: &Reduced) -> f64 {
        let s = &self.cov.sigma_aa;
        let mut total = 0.0;
        for &(i, x) in &a.global {
            let row = &s.a[i * s.n..(i + 1) * s.n];
            let mut sum = 0.0;
            for &(j, y) in &b.global {
                sum += row[j] * y;
            }
            total += x * sum;
        }
        for (blk, _, g) in &a.local {
            if let Some((_, solved, _)) = b.local.iter().find(|l| l.0 == *blk) {
                total += g[0] * solved[0] + g[1] * solved[1] + g[2] * solved[2];
            }
        }
        total
    }

    /// gᵀ C g.
    pub fn one(&mut self, g: &Sparse) -> f64 {
        let a = self.reduce(g);
        self.cross(&a, &a)
    }

    /// [aᵀ C a, aᵀ C b, bᵀ C b].
    pub fn two(&mut self, a: &Sparse, b: &Sparse) -> [f64; 3] {
        let (a, b) = (self.reduce(a), self.reduce(b));
        [self.cross(&a, &a), self.cross(&a, &b), self.cross(&b, &b)]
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
        let cov = SchurCov::build(&SchurSystem::assemble(part, &rows), false).unwrap();
        let dense = |g: &Sparse| {
            let mut d = vec![0.0; 10];
            g.iter().for_each(|&(k, v)| d[k] += v);
            d
        };
        let form = |a: &Sparse, b: &Sparse| -> f64 {
            dense(a).iter().zip(cov.mul_vec(&dense(b))).map(|(x, y)| x * y).sum()
        };
        let mut lev = Leverage::new(&cov);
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
