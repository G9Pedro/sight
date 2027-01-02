//! Dense reference and sparse production Levenberg-Marquardt steps.
use super::*;

pub fn jac_cols(
    f: &(dyn Fn(&[f64]) -> Vec<f64> + Sync),
    p: &[f64],
    r0: &[f64],
    central: bool,
) -> Vec<Vec<f64>> {
    (0..p.len())
        .into_par_iter()
        .map(|k| {
            let mut q = p.to_vec();
            if central {
                let h = 1e-5 * p[k].abs().max(1.0);
                q[k] = p[k] + h;
                let a = f(&q);
                q[k] = p[k] - h;
                let b = f(&q);
                a.iter().zip(&b).map(|(x, y)| (x - y) / (2.0 * h)).collect()
            } else {
                let h = 1e-7 * p[k].abs().max(1.0);
                q[k] = p[k] + h;
                let a = f(&q);
                a.iter().zip(r0).map(|(x, y)| (x - y) / h).collect()
            }
        })
        .collect()
}

pub fn normal(cols: &[Vec<f64>]) -> Mat {
    let p = cols.len();
    let nz: Vec<Vec<(usize, f64)>> = cols
        .par_iter()
        .map(|c| c.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(i, v)| (i, *v)).collect())
        .collect();
    let rows: Vec<Vec<f64>> = (0..p)
        .into_par_iter()
        .map(|i| {
            let mut out = vec![0.0; p];
            for j in i..p {
                let (a, b) = (&nz[i], &nz[j]);
                if a.is_empty() || b.is_empty() || a[a.len() - 1].0 < b[0].0 || b[b.len() - 1].0 < a[0].0 {
                    continue;
                }
                let col = &cols[j];
                let mut s = 0.0;
                for &(r, v) in a {
                    s += v * col[r];
                }
                out[j] = s;
            }
            out
        })
        .collect();
    let mut m = Mat::zeros(p);
    for (i, row) in rows.iter().enumerate() {
        for (j, &value) in row.iter().enumerate().skip(i) {
            m.a[i * p + j] = value;
            m.a[j * p + i] = value;
        }
    }
    m
}

pub fn lm(f: &(dyn Fn(&[f64]) -> Vec<f64> + Sync), start: &[f64], iters: usize) -> (Vec<f64>, f64) {
    let mut p = start.to_vec();
    let mut r = f(&p);
    let mut cost: f64 = r.iter().map(|x| x * x).sum();
    if !cost.is_finite() {
        return (p, f64::INFINITY);
    }
    let mut lambda = 1e-3;
    let n = p.len();
    for _ in 0..iters {
        let cols = jac_cols(f, &p, &r, false);
        let jtj = normal(&cols);
        let g: Vec<f64> = cols.par_iter().map(|c| c.iter().zip(&r).map(|(a, b)| a * b).sum()).collect();
        let mut improved = false;
        for _ in 0..12 {
            let mut a = jtj.clone();
            for i in 0..n {
                a.a[i * n + i] += lambda * jtj.a[i * n + i].max(1e-12) + 1e-12;
            }
            let Some(l) = cholesky(&a) else {
                lambda *= 10.0;
                continue;
            };
            let d = chol_solve(&l, &g.iter().map(|x| -x).collect::<Vec<_>>());
            let q: Vec<f64> = p.iter().zip(&d).map(|(a, b)| a + b).collect();
            let rq = f(&q);
            let cq: f64 = rq.iter().map(|x| x * x).sum();
            if cq.is_finite() && cq < cost {
                let rel = (cost - cq) / cost.max(1e-300);
                p = q;
                r = rq;
                cost = cq;
                lambda = (lambda / 3.0).max(1e-12);
                improved = true;
                if rel < 1e-12 {
                    return (p, cost);
                }
                break;
            }
            lambda *= 4.0;
        }
        if !improved {
            break;
        }
    }
    (p, cost)
}

pub fn lm_sparse(c: &Compiled, prob: &Problem, start: &[f64], iters: usize) -> (Vec<f64>, f64) {
    let mut p = start.to_vec();
    let mut cost = cost_of(c, prob, &p);
    if !cost.is_finite() {
        return (p, f64::INFINITY);
    }
    let mut lambda = 1e-3;
    let mut nu = 2.0;
    let mut plan = direct::Plan::default();
    for _ in 0..iters {
        let (rows, _, data_rows) = prob.linearize_sparse(c, &p, false);
        let mut bounded = bounds::ActiveSet::new(c, prob, &p, &rows, data_rows);
        let sys = bounded.is_none().then(|| direct::SparseSchur::assemble(&prob.partition, &rows, &mut plan));
        let mut improved = false;
        for _ in 0..14 {
            let step = match (&sys, bounded.as_mut()) {
                (Some(sys), _) => sys.solve_damped(lambda),
                (None, Some(set)) => set.step(c, prob, &p, lambda, &mut plan),
                (None, None) => None,
            };
            let Some(d) = step else {
                lambda = (lambda * 8.0).min(1e12);
                continue;
            };
            let q: Vec<f64> = p.iter().zip(&d).map(|(a, b)| a + b).collect();
            let cq = cost_of(c, prob, &q);
            if cq.is_finite() && cq < cost {
                let mut lin_gain = 0.0;
                for row in bounded.as_ref().map_or(&rows[..], |set| set.model()) {
                    let w2 = row.weight * row.weight;
                    if w2.is_nan() || w2 <= 0.0 {
                        continue;
                    }
                    let jd: f64 = row.entries.iter().map(|&(k, v)| v * d[k]).sum();
                    lin_gain += w2 * (-2.0 * row.res * jd - jd * jd);
                }
                let rho = if lin_gain > 1e-18 { (cost - cq) / lin_gain } else { 0.5 };
                let rel = (cost - cq) / cost.max(1e-300);
                p = q;
                cost = cq;
                let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                lambda = (lambda * factor).clamp(1e-12, 1e10);
                nu = 2.0;
                improved = true;
                if rel < 1e-13 {
                    return (p, cost);
                }
                break;
            }
            lambda = (lambda * nu).min(1e12);
            nu = (nu * 2.0).min(64.0);
        }
        if !improved {
            break;
        }
    }
    (p, cost)
}
