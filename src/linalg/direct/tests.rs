use super::dense_eig::eigen;
use super::*;
use crate::linalg::{
    analyze_normalized_rank, chol_inverse, chol_solve, cholesky, sym_eig, Mat, SchurCov, SchurPartition,
    SchurSystem, SparseRow,
};
use std::sync::Arc;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

fn row(rng: &mut Rng, cols: impl IntoIterator<Item = usize>, weight: f64) -> SparseRow {
    SparseRow { res: rng.next(), weight, entries: cols.into_iter().map(|k| (k, rng.next() * 2.0)).collect() }
}

/// A strip of six-parameter cameras and three-parameter points, each point
/// seen by four cameras, with points chained to their predecessor.
fn strip(cams: usize, points: usize, anchored: bool) -> (usize, Vec<SparseRow>) {
    let mut rng = Rng(7);
    let xo = 6 * cams;
    let mut rows = vec![];
    for p in 0..points {
        let first = p * cams / points;
        for c in first..(first + 4).min(cams) {
            for _ in 0..2 {
                rows.push(row(&mut rng, (6 * c..6 * c + 6).chain(xo + 3 * p..xo + 3 * p + 3), 1.0));
            }
        }
        if p > 0 {
            let (a, b) = (xo + 3 * p + 2, xo + 3 * p - 1);
            rows.push(SparseRow { res: 0.1, weight: 3.0, entries: vec![(a, 1.0), (b, -1.0)] });
        }
    }
    if anchored {
        for k in 0..xo + 3 * points {
            rows.push(SparseRow { res: 0.0, weight: 0.3, entries: vec![(k, 1.0)] });
        }
    }
    (xo + 3 * points, rows)
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(1e-300f64, |m, v| m.max(v.abs()));
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol * scale, "entry {i}: {x} vs {y}");
    }
}

#[test]
fn assembly_matches_dense_and_reuses_patterns() {
    let (n, mut rows) = strip(6, 20, true);
    rows.push(SparseRow { res: 0.5, weight: 2.0, entries: vec![(9, 1.0), (2, 0.5), (9, -0.25)] });
    rows.push(SparseRow { res: f64::NAN, weight: 1.0, entries: vec![(0, 1.0)] });
    rows.push(SparseRow { res: 1.0, weight: 0.0, entries: vec![(0, 1.0)] });
    let dense = SchurSystem::assemble(SchurPartition::dense_only(n), &rows);
    let (a, g) = SparseSym::normal(n, &rows);
    close(&a.to_dense().a, &dense.h_aa.a, 1e-12);
    close(&g, &dense.g_a, 1e-12);
    let (again, _) = SparseSym::normal_with(n, &rows, Some(&a));
    close(again.values(), a.values(), 1e-14);
    let (grown, _) = SparseSym::normal_with(n, &rows, Some(&SparseSym::zeros(n)));
    close(grown.values(), a.values(), 1e-14);
    let x: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
    close(&a.mul(&x), &dense.h_aa.mul_vec(&x), 1e-12);
    close(&SparseSym::from_dense(&dense.h_aa).to_dense().a, &dense.h_aa.a, 1e-14);
}

#[test]
fn factor_and_inverse_match_dense() {
    let (n, rows) = strip(30, 120, true);
    let (a, _) = SparseSym::normal(n, &rows);
    let f = Factor::new(&a).unwrap();
    let natural = Symbolic::with_order(&a, &(0..n).rev().collect::<Vec<_>>());
    assert!(f.symbolic().work() <= natural.work());
    let l = cholesky(&a.to_dense()).unwrap();
    let inv = chol_inverse(&l);
    let mut rng = Rng(3);
    let b: Vec<f64> = (0..n).map(|_| rng.next()).collect();
    close(&f.solve(&b), &chol_solve(&l, &b), 1e-10);
    let cov = SparseCov::from_factor(f);
    let q: f64 = b.iter().zip(inv.mul_vec(&b)).map(|(x, y)| x * y).sum();
    close(&[cov.quad_form(&b)], &[q], 1e-10);
    let g = [(5, 0.7), (200, -1.2), (201, 0.4), (n - 1, 2.0)];
    let mut dense_g = vec![0.0; n];
    g.iter().for_each(|&(i, v)| dense_g[i] = v);
    let want: f64 = dense_g.iter().zip(inv.mul_vec(&dense_g)).map(|(x, y)| x * y).sum();
    close(&[cov.quad_sparse(&g)], &[want], 1e-10);
    let h = [(5, -0.3), (6, 1.1), (201, 0.8)];
    let mut dense_h = vec![0.0; n];
    h.iter().for_each(|&(i, v)| dense_h[i] = v);
    let solved = inv.mul_vec(&dense_h);
    let dot = |x: &[f64]| x.iter().zip(&solved).map(|(x, y)| x * y).sum::<f64>();
    let pair = [want, dot(&dense_g), dot(&dense_h)];
    close(&cov.quad_pair(&g, &h), &pair, 1e-10);
    let diag: Vec<f64> = (0..n).map(|i| inv.at(i, i)).collect();
    close(&cov.diagonal(), &diag, 1e-10);
    let z = cov.selected();
    for j in 0..n {
        for &i in a.column(j).0 {
            close(&[z.get(i, j).unwrap()], &[inv.at(i, j)], 1e-8);
        }
    }
    close(&[cov.quad_sparse(&g)], &[want], 1e-10);
    close(&cov.quad_pair(&g, &h), &pair, 1e-10);
    close(
        &[cov.quad_sparse(&g[1..3])],
        &[{
            let mut h = vec![0.0; n];
            h[200] = -1.2;
            h[201] = 0.4;
            h.iter().zip(inv.mul_vec(&h)).map(|(x, y)| x * y).sum::<f64>()
        }],
        1e-10,
    );
    let blk = cov.block(&[3, 250]);
    close(&blk, &[inv.at(3, 3), inv.at(3, 250), inv.at(250, 3), inv.at(250, 250)], 1e-10);
}

#[test]
fn ordering_beats_a_bad_order_and_handles_hubs() {
    // A hub first in natural order fills the whole factor.
    let n = 400;
    let mut t: Vec<(usize, usize, f64)> = (0..n).map(|i| (i, i, 1000.0)).collect();
    t.extend((1..n).map(|i| (i, 0, -1.0)));
    t.extend((2..n).map(|i| (i, i - 1, -1.0)));
    let a = SparseSym::from_triplets(n, &t);
    let good = Symbolic::new(&a);
    let bad = Symbolic::with_order(&a, &(0..n).collect::<Vec<_>>());
    assert!(good.work() * 20.0 < bad.work());
    let fallback = Symbolic::with_order(&a, &[0, 0]);
    assert_eq!(fallback.stored(), good.stored());
    let f = Factor::with_symbolic(Arc::new(fallback), &a).unwrap();
    let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect();
    close(&f.solve(&a.mul(&x)), &x, 1e-10);
}

#[test]
fn dense_eigensolver_matches_jacobi() {
    let mut rng = Rng(11);
    for n in [1, 2, 3, 7, 25] {
        let mut m = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let v = if n == 7 && i != j && (i < 3) != (j < 3) { 0.0 } else { rng.next() };
                m[i][j] = v;
                m[j][i] = v;
            }
        }
        let flat: Vec<f64> = m.iter().flatten().copied().collect();
        let (vals, vecs) = eigen(n, &flat);
        let (want, _) = sym_eig(&m);
        close(&vals, &want, 1e-10);
        for k in 0..n {
            let v = &vecs[k * n..(k + 1) * n];
            let av: Vec<f64> = m.iter().map(|r| r.iter().zip(v).map(|(a, b)| a * b).sum()).collect();
            let lv: Vec<f64> = v.iter().map(|x| x * vals[k]).collect();
            close(&av, &lv, 1e-9);
        }
    }
}

fn assert_same_rank(a: &SparseSym) -> usize {
    let dense = analyze_normalized_rank(&a.to_dense(), 1e-8);
    let sparse = normalized_rank(a, 1e-8).unwrap();
    assert_eq!((sparse.rank, sparse.dim), (dense.rank, dense.dim));
    if dense.rank == dense.dim {
        assert!(
            (sparse.cond_norm / dense.cond_norm - 1.0).abs() < 1e-3,
            "{} {}",
            sparse.cond_norm,
            dense.cond_norm
        );
    }
    assert_eq!(sparse.null_modes.len(), dense.null_modes.len().min(DIAGNOSTIC_MODES));
    sparse.dim - sparse.rank
}

#[test]
fn rank_matches_dense_eigensolver() {
    let (n, rows) = strip(20, 60, true);
    assert_eq!(assert_same_rank(&SparseSym::normal(n, &rows).0), 0);
    // Three untouched columns.
    assert_eq!(assert_same_rank(&SparseSym::normal(n + 3, &rows).0), 3);
    // A weakly held direction on each side of the threshold.
    for (w, weak) in [(1e-5, 1), (1e-3, 0)] {
        let mut r = rows.clone();
        let m = n + 2;
        r.push(SparseRow { res: 0.0, weight: 1.0, entries: vec![(n, 1.0), (n + 1, -1.0)] });
        r.push(SparseRow { res: 0.0, weight: w, entries: vec![(n, 1.0), (n + 1, 1.0)] });
        assert_eq!(assert_same_rank(&SparseSym::normal(m, &r).0), weak);
    }
}

#[test]
fn rank_counts_many_repeated_null_modes() {
    // Twenty disconnected pairs, each with one exactly null direction.
    let mut rng = Rng(5);
    let mut rows = vec![];
    for k in 0..20 {
        for _ in 0..3 {
            let v = rng.next();
            rows.push(SparseRow { res: 0.0, weight: 1.0, entries: vec![(2 * k, v), (2 * k + 1, -v)] });
        }
    }
    for k in 40..150 {
        rows.push(SparseRow { res: 0.0, weight: 1.0 + rng.next(), entries: vec![(k, 1.0)] });
        if k > 40 {
            rows.push(SparseRow { res: 0.0, weight: 0.5, entries: vec![(k, 1.0), (k - 1, -1.0)] });
        }
    }
    assert_eq!(assert_same_rank(&SparseSym::normal(150, &rows).0), 20);
}

#[test]
fn spectrum_applies_an_absolute_threshold() {
    let a = SparseSym::from_triplets(3, &[(0, 0, 4.0), (1, 1, 0.25), (2, 2, 100.0)]);
    let s = spectrum(&a, &[1.0, 1.0, 1.0], 1.0, 3).unwrap();
    assert_eq!((s.weak, s.rank()), (1, 2));
    assert!(s.modes[0].1[1].abs() > 0.999);
    assert_eq!(spectrum(&a, &[1.0, 3.0, 1.0], 1.0, 3).unwrap().weak, 0);
    assert!(spectrum(&a, &[1.0], 1.0, 3).is_none());
    assert!(spectrum(&a, &[1.0; 3], 0.0, 3).is_none());
}

#[test]
fn spectrum_returns_more_modes_than_one_krylov_block() {
    for n in [9, 10, 15, 17, 40] {
        let diagonal: Vec<_> = (0..n).map(|i| (i, i, 0.25)).collect();
        let a = SparseSym::from_triplets(n, &diagonal);
        for want in [9, n - 1, n] {
            let s = spectrum(&a, &vec![1.0; n], 1.0, want).unwrap();
            assert_eq!((s.weak, s.modes.len()), (n, want.min(n)));
            let values: Vec<f64> = s.modes.iter().map(|m| m.0).collect();
            close(&values, &vec![0.25; values.len()], 1e-6);
        }
    }
}

#[test]
fn empty_and_singular_inputs() {
    let empty = SparseSym::zeros(0);
    assert_eq!(normalized_rank(&empty, 1e-8).unwrap().rank, 0);
    assert!(SparseCov::new(&empty).unwrap().mul_vec(&[]).is_empty());
    assert_eq!(normalized_rank(&SparseSym::zeros(4), 1e-8).unwrap().rank, 0);
    let mut m = Mat::zeros(2);
    m.set(0, 0, f64::NAN);
    assert!(normalized_rank(&SparseSym::from_dense(&m), 1e-8).is_none());
    assert!(SparseCov::new(&SparseSym::from_dense(&m)).is_none());
    let cov = SparseCov::new(&SparseSym::from_triplets(2, &[(0, 0, 2.0)])).unwrap();
    assert!(cov.ridge > 0.0);
}

fn partitioned(cams: usize, points: usize) -> (SchurPartition, Vec<SparseRow>) {
    let mut rng = Rng(21);
    let xo = 6 * cams;
    let triples: Vec<[usize; 3]> =
        (0..points).map(|p| [xo + 3 * p, xo + 3 * p + 1, xo + 3 * p + 2]).collect();
    let mut rows = vec![];
    for (p, t) in triples.iter().enumerate() {
        for j in 0..3 {
            let c = (p + j) % cams;
            for _ in 0..2 {
                rows.push(row(&mut rng, (6 * c..6 * c + 6).chain(*t), 1.3));
            }
        }
    }
    for k in 0..xo {
        rows.push(SparseRow { res: rng.next(), weight: 0.5, entries: vec![(k, 1.0)] });
    }
    (SchurPartition::new(xo + 3 * points, &triples), rows)
}

#[test]
fn sparse_schur_matches_dense_schur() {
    let (part, mut rows) = partitioned(10, 40);
    // A degenerate landmark and a repeated entry.
    rows.retain(|r| !r.entries.iter().any(|e| e.0 == 62));
    rows.push(SparseRow { res: 0.2, weight: 1.0, entries: vec![(1, 0.5), (1, 0.25), (64, 1.0), (64, 0.5)] });
    let dense = SchurSystem::assemble(part.clone(), &rows);
    let mut plan = Plan::default();
    SparseSchur::assemble(&part, &rows, &mut plan);
    let sparse = SparseSchur::assemble(&part, &rows, &mut plan);
    for lambda in [1e-6, 0.1, 10.0] {
        close(&sparse.solve_damped(lambda).unwrap(), &dense.solve_damped(lambda).unwrap(), 1e-9);
    }
    let (a, b) = (sparse.covariance(true).unwrap(), SchurCov::build(&dense, true).unwrap());
    assert_eq!(a.degenerate_blocks, b.degenerate_blocks);
    assert_eq!(a.degenerate_blocks, vec![0]);
    assert_eq!(a.rank_diag.as_ref().unwrap().rank, b.rank_diag.as_ref().unwrap().rank);
    close(&a.to_dense().a, &b.to_dense().a, 1e-8);
    let g = [(3, 1.0), (70, 0.5), (71, -2.0), (100, 1.5), (70, 0.25)];
    close(&[a.quad_sparse(&g)], &[b.quad_sparse(&g)], 1e-9);
    close(&a.quad_pair(&g, &rows[8].entries), &b.quad_pair(&g, &rows[8].entries), 1e-9);
    let mut full = vec![0.0; part.p];
    g.iter().for_each(|&(i, v)| full[i] += v);
    close(&[a.quad_form(&full)], &[b.quad_form(&full)], 1e-9);
    let adopted = SparseSchur::from_dense(&dense).covariance(false).unwrap();
    close(&adopted.mul_vec(&full), &b.mul_vec(&full), 1e-9);
}

#[test]
fn dense_entry_point_reports_rank_past_the_old_cap() {
    let (part, rows) = partitioned(50, 60);
    assert!(part.n_a > 260);
    let cov = SchurCov::build(&SchurSystem::assemble(part, &rows), true).unwrap();
    let d = cov.rank_diag.unwrap();
    assert_eq!((d.rank, d.dim), (300, 300));
}

#[test]
fn tabulated_landmark_queries_match_dense() {
    let (part, rows) = partitioned(12, 40);
    let dense = SchurCov::build(&SchurSystem::assemble(part.clone(), &rows), false).unwrap();
    let sparse = SchurCov::from_rows(&part, &rows, false).unwrap();
    sparse.sparse.as_ref().unwrap().selected();
    for pair in rows[..60].chunks(2) {
        for r in pair {
            close(&[sparse.quad_sparse(&r.entries)], &[dense.quad_sparse(&r.entries)], 1e-9);
        }
        let both: Vec<_> = pair.iter().map(|r| r.entries.clone()).collect();
        let (a, b) = (sparse.gram(&both), dense.gram(&both));
        close(&a.concat(), &b.concat(), 1e-9);
        close(&sparse.quad_pair(&both[0], &both[1]), &[b[0][0], b[0][1], b[1][1]], 1e-9);
    }
    for (x, y) in [(0, 6), (0, 30), (1, 245)] {
        let (x, y) = (&rows[x].entries, &rows[y].entries);
        close(&sparse.quad_pair(x, y), &dense.quad_pair(x, y), 1e-9);
    }
    for k in [3, 5] {
        let many: Vec<_> = rows[..k].iter().map(|r| r.entries.clone()).collect();
        close(&sparse.gram(&many).concat(), &dense.gram(&many).concat(), 1e-9);
    }
    for k in 72..part.p {
        close(&[sparse.quad_sparse(&[(k, 1.0)])], &[dense.quad_sparse(&[(k, 1.0)])], 1e-9);
    }
}

#[test]
fn free_distance_network_has_six_gauge_modes() {
    let mut rng = Rng(9);
    let n = 60;
    let pts: Vec<[f64; 3]> = (0..n).map(|_| [rng.next(), rng.next(), rng.next()]).collect();
    let mut rows = vec![];
    for i in 0..n {
        for j in i + 1..(i + 9).min(n) {
            let d: [f64; 3] = std::array::from_fn(|k| pts[i][k] - pts[j][k]);
            let l = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            let entries = (0..3).flat_map(|k| [(3 * i + k, d[k] / l), (3 * j + k, -d[k] / l)]).collect();
            rows.push(SparseRow { res: 0.0, weight: 100.0 * (1.0 + rng.next()), entries });
        }
    }
    let (a, _) = SparseSym::normal(3 * n, &rows);
    assert_eq!(assert_same_rank(&a), 6);
    assert_eq!(spectrum(&a, &vec![1.0; 3 * n], 1.0, 8).unwrap().weak, 6);
}
