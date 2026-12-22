//! Prints the digests that `src/linalg_tests.blood` asserts.
use sight::linalg::*;

fn digest(x: &[f64]) -> u64 {
    x.iter().fold(14695981039346656037, |h, v| (h ^ v.to_bits()).wrapping_mul(1099511628211))
}

fn main() {
    let mut s = 12345u64;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    let ind: Vec<[usize; 3]> = (0..5).map(|i| [14 + 3 * i, 15 + 3 * i, 16 + 3 * i]).collect();
    let mut rows = vec![];
    for cam in 0..2 {
        for pt in 0..5 {
            for _ in 0..2 {
                let mut entries: Vec<_> = (0..7).map(|k| (7 * cam + k, next() * 2.0)).collect();
                entries.extend((0..3).map(|c| (14 + 3 * pt + c, next() * 2.0)));
                rows.push(SparseRow { res: next(), weight: 1.2, entries });
            }
        }
    }
    for k in 0..14 {
        rows.push(SparseRow { res: next() * 0.1, weight: 0.5, entries: vec![(k, 1.0)] });
    }
    let sys = SchurSystem::assemble(SchurPartition::new(29, &ind), &rows);
    let dense = sys.to_dense_normal();
    let nested: Vec<Vec<f64>> = dense.a.chunks(29).map(<[f64]>::to_vec).collect();
    let g: Vec<f64> = (0..29).map(|_| next()).collect();
    let mut out = vec![digest(&dense.a), digest(&sys.solve_damped(0.05).unwrap())];
    let cov = SchurCov::build(&sys, true).unwrap();
    out.push(digest(&cov.mul_vec(&g)));
    out.push(digest(&cov.to_dense().a));
    out.push(digest(&sym_eig(&nested).0));
    out.push(digest(&sym_eig(&nested).1.concat()));
    out.push(digest(&mat_sym_eig(&dense).0));
    out.push(digest(&mat_sym_eig(&dense).1.concat()));
    out.push(digest(&solve_small(&nested, &g).unwrap()));
    out.push(digest(&qr_least_squares(&dense.a, 29, 29, &g).unwrap()));
    out.push(digest(&pinv_sym(&dense, 1e-3).0.a));
    out.push(digest(&orthonormalize(&nested).concat()));
    let n = 2100;
    let mut m = Mat::zeros(n);
    for i in 0..n {
        for j in 0..n {
            m.set(i, j, 1.0 / (1.0 + (i as f64 - j as f64).abs()) + if i == j { 3.0 } else { 0.0 });
        }
    }
    out.push(digest(&cholesky(&m).unwrap().a));
    let mut sp = SparseBlockSym::new(&[6; 20]);
    for b in 0..20 {
        let gap = |k: usize| 1.0 + ((k / 6) as f64 - (k % 6) as f64).abs();
        let diag: Vec<f64> =
            (0..36).map(|k| if k % 7 == 0 { 10.0 + (k / 6) as f64 } else { 0.2 / gap(k) }).collect();
        sp.add_block(b, b, &diag);
        if b + 1 < 20 {
            sp.add_block(b, b + 1, &(0..36).map(|k| -0.35 / gap(k)).collect::<Vec<_>>());
        }
    }
    out.push(digest(&sp.pcg_solve(&[1.0; 120], 200, 1e-12).unwrap()));
    println!("{out:?}");
}
