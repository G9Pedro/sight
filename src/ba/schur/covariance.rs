//! Camera-center and point covariance recovery from the undamped Schur system.
use super::reduction::build_dense_schur;
use super::{compact_layout, with_linearizer};
use crate::ba::{build_point_csr, damped_inv_sym3, BaProblem, RobustLoss};
use crate::geom::mul3;
use crate::linalg::{chol_inverse, cholesky_ridged, Mat};
use crate::scheduler::prelude::*;

pub struct Covariances {
    pub centers: Vec<[f64; 9]>,
    pub points: Vec<[f64; 9]>,
    pub sigma2: f64,
}

pub fn covariances(p: &BaProblem, huber: f64) -> Option<Covariances> {
    if p.obs.is_empty() {
        return None;
    }
    let lay = compact_layout(p);
    let nf = lay.n_free;
    if nf > 1500 {
        return None;
    }
    let csr = build_point_csr(p);
    let mut lin = with_linearizer(
        &std::sync::RwLock::new(p),
        &lay,
        &csr,
        RobustLoss::Huber(huber),
        None,
        |linearize| linearize(0.0, Vec::new(), Vec::new()),
    );
    let (s, _) = build_dense_schur(p, &lay, &mut lin, 0.0);
    let inv = if nf > 0 {
        let (l, _) = cholesky_ridged(&Mat { n: nf, a: s })?;
        chol_inverse(&l)
    } else {
        Mat::zeros(0)
    };
    let nfree = nf + 3 * p.points.len();
    let dof = (2 * lin.valid_obs).saturating_sub(nfree).max(1);
    let sigma2 = lin.weighted_sq / dof as f64;
    let centers = p
        .cameras
        .iter()
        .enumerate()
        .map(|(ci, c)| {
            if c.fixed {
                return [0.0; 9];
            }
            let r = &c.r;
            let t = &c.t;
            let rt = [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]];
            let tx = [0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0];
            let a = mul3(&rt, &tx);
            let mut j = [[0.0; 6]; 3];
            for i in 0..3 {
                for k in 0..3 {
                    j[i][k] = -a[3 * i + k];
                    j[i][3 + k] = -rt[3 * i + k];
                }
            }
            let cc = &lay.cam_col[ci];
            let mut out = [0.0; 9];
            for a1 in 0..3 {
                for b1 in 0..3 {
                    let mut sum = 0.0;
                    for u in 0..6 {
                        let gu = cc[u];
                        if gu == usize::MAX {
                            continue;
                        }
                        for v in 0..6 {
                            let gv = cc[v];
                            if gv != usize::MAX {
                                sum += j[a1][u] * inv.a[gu * nf + gv] * j[b1][v];
                            }
                        }
                    }
                    out[3 * a1 + b1] = sigma2 * sum;
                }
            }
            out
        })
        .collect();

    let points = lin
        .points
        .par_iter()
        .map(|pt| {
            let Some(vi) = damped_inv_sym3(&pt.v, 0.0) else {
                return [0.0; 9];
            };
            let m = pt.cols.len();
            let wv: Vec<_> = pt.w.iter().map(|&row| vi.weight(row)).collect();
            let mut out = vi.0;
            for a in 0..3 {
                for b in 0..3 {
                    let mut sum = 0.0;
                    for i in 0..m {
                        if wv[i][a] == 0.0 {
                            continue;
                        }
                        let gi = pt.cols[i];
                        for j in 0..m {
                            sum += wv[i][a] * inv.a[gi * nf + pt.cols[j]] * wv[j][b];
                        }
                    }
                    out[3 * a + b] += sum;
                }
            }
            out.map(|v| v * sigma2)
        })
        .collect();
    Some(Covariances { centers, points, sigma2 })
}
