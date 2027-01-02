//! Marginal uncertainty of one lens, with every camera and point eliminated.
use super::reduction::build_dense_schur;
use super::{compact_layout, linearize_obs, with_linearizer, CompactLayout, LinearizedSystem, LENS_FULL};
use crate::ba::{build_point_csr, damped_inv_sym3, BaProblem, PointCsr, RobustLoss};
use crate::geom::{Pixel, WorldPoint};
use crate::linalg::{chol_solve, cholesky_ridged, Mat};
use crate::scheduler::prelude::*;

/// Largest reduced system factored densely.
pub(crate) const MAX_UNKNOWNS: usize = 1500;

/// Standard deviations of the free lens parameters in optimizer coordinates.
/// Fixed parameters read zero.
#[derive(Clone, Copy, Debug, Default)]
pub struct LensCovariance {
    /// Assumes independent pixel noise.
    pub formal: [f64; LENS_FULL],
    /// Sandwich estimate over clusters of tracks, never below `formal`.
    pub robust: [f64; LENS_FULL],
    /// Estimated pixel noise variance in px².
    pub noise_var: f64,
}

impl LensCovariance {
    /// Inflation of the formal sigma by correlated residuals.
    pub fn design(&self, k: usize) -> f64 {
        if self.formal[k] > 0.0 {
            (self.robust[k] / self.formal[k]).max(1.0)
        } else {
            1.0
        }
    }
}

struct Reduced {
    lay: CompactLayout,
    csr: PointCsr,
    lin: LinearizedSystem,
    factor: Mat,
    scale: Vec<f64>,
    noise_var: f64,
}

impl Reduced {
    fn new(p: &BaProblem, huber: f64) -> Option<Self> {
        let lay = compact_layout(p);
        let nf = lay.n_free;
        if nf == 0 || nf > MAX_UNKNOWNS || p.obs.is_empty() {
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
        lin.parts = Vec::new();
        // Equilibrate so that weak and strong columns share one factorization.
        let scale: Vec<f64> = (0..nf).map(|i| 1.0 / s[i * nf + i].abs().max(1e-300).sqrt()).collect();
        let mut m = Mat { n: nf, a: s };
        for i in 0..nf {
            for j in 0..nf {
                m.a[i * nf + j] *= scale[i] * scale[j];
            }
        }
        let (factor, _) = cholesky_ridged(&m)?;
        let dof = (2 * lin.valid_obs).saturating_sub(nf + 3 * p.points.len()).max(1);
        let noise_var = lin.weighted_sq / dof as f64;
        Some(Self { lay, csr, lin, factor, scale, noise_var })
    }

    /// Column `c` of the inverse reduced system.
    fn column(&self, c: usize) -> Vec<f64> {
        let mut e = vec![0.0; self.lay.n_free];
        e[c] = self.scale[c];
        chol_solve(&self.factor, &e).iter().zip(&self.scale).map(|(a, b)| a * b).collect()
    }

    fn columns(&self, lens: usize) -> Vec<(usize, Vec<f64>)> {
        let Some(cols) = self.lay.lens_col.get(lens) else { return vec![] };
        cols.iter().enumerate().filter(|(_, &c)| c != usize::MAX).map(|(k, &c)| (k, self.column(c))).collect()
    }

    fn formal(&self, lens: usize, cols: &[(usize, Vec<f64>)]) -> [f64; LENS_FULL] {
        let mut out = [0.0; LENS_FULL];
        for (k, u) in cols {
            out[*k] = (self.noise_var * u[self.lay.lens_col[lens][*k]].max(0.0)).sqrt();
        }
        out
    }

    /// How far each track's residuals move each lens parameter.
    fn influence(&self, p: &BaProblem, huber: f64, cols: &[(usize, Vec<f64>)]) -> Vec<Vec<f64>> {
        let loss = RobustLoss::Huber(huber);
        (0..p.points.len())
            .into_par_iter()
            .map(|pi| {
                let pt = &self.lin.points[pi];
                let mut acc = vec![0.0; cols.len()];
                let Some(vi) = damped_inv_sym3(&pt.v, 0.0) else { return acc };
                for &oi in &self.csr.obs[self.csr.off[pi]..self.csr.off[pi + 1]] {
                    let o = &p.obs[oi];
                    let cam = &p.cameras[o.cam];
                    let Some(j) =
                        linearize_obs(cam, &p.lenses[cam.lens], WorldPoint(p.points[pi]), Pixel(o.px), loss)
                    else {
                        continue;
                    };
                    let cc = self.lay.cam_col[o.cam]
                        .iter()
                        .enumerate()
                        .map(|(a, &g)| (g, j.pose[0][a], j.pose[1][a]));
                    let lc = self.lay.lens_col[cam.lens]
                        .iter()
                        .enumerate()
                        .map(|(a, &g)| (g, j.lens[0][a], j.lens[1][a]));
                    for (g, j0, j1) in cc.chain(lc) {
                        if g != usize::MAX {
                            let gr = j.weight * (j0 * j.residual[0] + j1 * j.residual[1]);
                            for (a, (_, u)) in acc.iter_mut().zip(cols) {
                                *a += u[g] * gr;
                            }
                        }
                    }
                }
                let vg = vi.apply(pt.g);
                for (g, w) in pt.couplings() {
                    let shift = w[0] * vg[0] + w[1] * vg[1] + w[2] * vg[2];
                    for (a, (_, u)) in acc.iter_mut().zip(cols) {
                        *a -= u[g] * shift;
                    }
                }
                acc
            })
            .collect()
    }
}

fn cluster_sigma(values: impl Iterator<Item = (usize, f64)>, clusters: usize) -> f64 {
    let mut sums = vec![0.0; clusters];
    let mut used = vec![false; clusters];
    for (c, v) in values {
        sums[c] += v;
        used[c] = true;
    }
    let vals: Vec<f64> = sums.into_iter().zip(used).filter(|x| x.1).map(|x| x.0).collect();
    let n = vals.len().max(2) as f64;
    let mean = vals.iter().sum::<f64>() / n;
    (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() * n / (n - 1.0)).sqrt()
}

/// Uncertainty of lens `lens` from image evidence alone: every lens prior is
/// removed. `cluster[i]` groups point `i` with tracks whose errors correlate.
pub fn lens_covariance(p: &BaProblem, lens: usize, huber: f64, cluster: &[usize]) -> Option<LensCovariance> {
    if cluster.len() != p.points.len() {
        return None;
    }
    let mut bare = p.clone();
    for l in &mut bare.lenses {
        l.sigma = [0.0; 7];
        l.aspect_sigma = 0.0;
        if let Some(physical) = &mut l.physical {
            physical.sigma = [0.0; 7];
        }
    }
    let reduced = Reduced::new(&bare, huber)?;
    let cols = reduced.columns(lens);
    let formal = reduced.formal(lens, &cols);
    let influence = reduced.influence(&bare, huber, &cols);
    let clusters = cluster.iter().copied().max().map_or(0, |m| m + 1);
    let mut robust = formal;
    for (i, (k, _)) in cols.iter().enumerate() {
        let s = cluster_sigma(cluster.iter().copied().zip(influence.iter().map(|v| v[i])), clusters);
        robust[*k] = if s.is_finite() { s.max(formal[*k]) } else { f64::INFINITY };
    }
    Some(LensCovariance { formal, robust, noise_var: reduced.noise_var })
}

/// Formal uncertainty of lens `lens` with its priors in place.
pub(crate) fn posterior_sigma(p: &BaProblem, lens: usize, huber: f64) -> Option<[f64; LENS_FULL]> {
    let reduced = Reduced::new(p, huber)?;
    Some(reduced.formal(lens, &reduced.columns(lens)))
}
