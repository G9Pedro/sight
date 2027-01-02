//! Full 6×6 pose covariance and the image shift it implies.
//!
//! The covariance is expressed in a free-network datum: the similarity that
//! best fits the observed structure is held fixed, so no camera is singled
//! out as exact. The image shift is evaluated on the predicted pixels of the
//! camera's own tracks, jointly with lens and structure, which makes it
//! independent of any datum. Both are widened when errors shared by
//! neighbouring tracks exceed what independent noise predicts.
use super::pose_datum::{datum_rows, PoseMap};
use super::pose_spread::cluster_influences;
use super::reduction::build_dense_schur;
use super::{compact_layout, fix_gauge, linearize_obs, with_linearizer, CompactLayout, LinearizedSystem};
use crate::auto_types::evidence::{is_valid_covariance, symmetrize, PoseCovariance};
use crate::ba::projection::ObservationJacobian;
use crate::ba::{build_point_csr, damped_inv_sym3, BaCamera, BaProblem, PointCsr, RobustLoss};
use crate::geom::{self, Pixel, WorldPoint};
use crate::linalg::{chol_inverse, cholesky, Mat};
use crate::scheduler::prelude::*;
use std::sync::RwLock;

#[cfg(test)]
mod tests;

/// Same dense limit as [`super::covariances`].
const MAX_PARAMS: usize = 1500;
/// Fewest observations for which a camera's six parameters are determined.
const MIN_OBSERVATIONS: usize = 4;
/// Smallest share of a column's information that may remain after eliminating the others.
const MIN_PIVOT: f64 = 1e-10;
/// Tracks per camera over which the image shift is averaged.
const SHIFT_SAMPLES: usize = 24;

#[derive(Clone, Copy, Debug)]
pub(crate) struct PoseUncertainty {
    pub cov: PoseCovariance,
    pub shift_px: f64,
}

/// The inverted reduced system of one solve.
pub(super) struct System<'a> {
    pub p: &'a BaProblem,
    pub lay: CompactLayout,
    pub csr: PointCsr,
    pub lin: LinearizedSystem,
    pub loss: RobustLoss,
    pub weights: Option<&'a [f64]>,
    /// Inverse of the reduced normal matrix, before scaling by `sigma2`.
    pub inverse: Mat,
    pub sigma2: f64,
    /// Observations per remaining degree of freedom, at least 1.
    pub leverage: f64,
}

impl System<'_> {
    pub fn observations(&self, point: usize) -> &[usize] {
        &self.csr.obs[self.csr.off[point]..self.csr.off[point + 1]]
    }

    pub fn weight(&self, obs: usize) -> f64 {
        self.weights.and_then(|w| w.get(obs).copied()).unwrap_or(1.0)
    }

    /// Columns and pixel derivatives of one observation's camera and lens.
    pub fn columns(&self, cam: usize, j: &ObservationJacobian) -> Vec<(usize, [f64; 2])> {
        let lens = self.p.cameras[cam].lens;
        let pose = self.lay.cam_col[cam].iter().enumerate().map(|(k, &g)| (g, [j.pose[0][k], j.pose[1][k]]));
        let optics =
            self.lay.lens_col[lens].iter().enumerate().map(|(k, &g)| (g, [j.lens[0][k], j.lens[1][k]]));
        pose.chain(optics).filter(|(g, _)| *g != usize::MAX).collect()
    }

    pub fn jacobian(&self, obs: usize) -> Option<ObservationJacobian> {
        let o = &self.p.obs[obs];
        let cam = &self.p.cameras[o.cam];
        linearize_obs(
            cam,
            &self.p.lenses[cam.lens],
            WorldPoint(self.p.points[o.point]),
            Pixel(o.px),
            self.loss,
        )
    }
}

/// Free every supported camera, pin unsupported ones and choose a minimal gauge.
/// Returns the problem, the supported cameras and whether the gauge is free to
/// be redefined. Two or more fixed cameras are an external datum and are kept.
fn regauge(p: &BaProblem) -> Option<(BaProblem, Vec<bool>, bool)> {
    let mut support = vec![0usize; p.cameras.len()];
    for o in &p.obs {
        support[o.cam] += 1;
    }
    let active: Vec<bool> = support.iter().map(|&n| n >= MIN_OBSERVATIONS).collect();
    let held = p.cameras.iter().filter(|c| c.fixed).count();
    let mut q = p.clone();
    if held >= 2 {
        return Some((q, active, false));
    }
    // Observations of unsupported cameras would otherwise act as fixed anchors.
    q.obs.retain(|o| active[o.cam]);
    let anchor = (0..active.len()).filter(|&i| active[i]).max_by_key(|&i| (support[i], usize::MAX - i))?;
    // `fix_gauge` counts fixed cameras and may pick any free one for scale,
    // so it sees only the supported cameras.
    let live: Vec<usize> = (0..active.len()).filter(|&i| active[i]).collect();
    let mut gauge = BaProblem {
        cameras: live
            .iter()
            .map(|&i| BaCamera { fixed: false, fixed_t: [false; 3], ..q.cameras[i].clone() })
            .collect(),
        ..Default::default()
    };
    fix_gauge(&mut gauge, live.iter().position(|&i| i == anchor)?);
    for c in &mut q.cameras {
        c.fixed = true;
        c.fixed_t = [false; 3];
    }
    for (&i, c) in live.iter().zip(gauge.cameras) {
        q.cameras[i] = c;
    }
    for (li, lens) in q.lenses.iter_mut().enumerate() {
        if !live.iter().any(|&i| q.cameras[i].lens == li) {
            lens.free = [false; 7];
            lens.aspect_free = false;
        }
    }
    Some((q, active, true))
}

fn invert(s: Vec<f64>, n: usize) -> Option<Mat> {
    let mut scale = Vec::with_capacity(n);
    for i in 0..n {
        let d = s[i * n + i];
        if !(d.is_finite() && d > 1e-9) {
            return None;
        }
        scale.push(1.0 / d.sqrt());
    }
    let mut m = Mat { n, a: s };
    for i in 0..n {
        for j in 0..n {
            m.a[i * n + j] *= scale[i] * scale[j];
        }
    }
    let l = cholesky(&m)?;
    if (0..n).any(|i| l.at(i, i).powi(2) < MIN_PIVOT) {
        return None;
    }
    let mut inv = chol_inverse(&l);
    for i in 0..n {
        for j in 0..n {
            inv.a[i * n + j] *= scale[i] * scale[j];
        }
    }
    inv.a.iter().all(|v| v.is_finite()).then_some(inv)
}

/// Uncertainty of each camera of `p`, or `None` for cameras it cannot be found for.
pub(crate) fn pose_uncertainty(
    p: &BaProblem,
    huber: f64,
    weights: Option<&[f64]>,
) -> Vec<Option<PoseUncertainty>> {
    estimate(p, huber, weights).unwrap_or_else(|| vec![None; p.cameras.len()])
}

fn estimate(p: &BaProblem, huber: f64, weights: Option<&[f64]>) -> Option<Vec<Option<PoseUncertainty>>> {
    let (q, active, free) = regauge(p)?;
    let kept: Option<Vec<f64>> = weights
        .map(|w| p.obs.iter().zip(w).filter(|(o, _)| !free || active[o.cam]).map(|(_, &w)| w).collect());
    let lay = compact_layout(&q);
    let nf = lay.n_free;
    if nf == 0 || nf > MAX_PARAMS {
        return None;
    }
    let csr = build_point_csr(&q);
    let loss = RobustLoss::Huber(huber);
    let mut lin = with_linearizer(&RwLock::new(&q), &lay, &csr, loss, kept.as_deref(), |l| {
        l(0.0, Vec::new(), Vec::new())
    });
    let (s, _) = build_dense_schur(&q, &lay, &mut lin, 0.0);
    lin.parts = Vec::new();
    let inverse = invert(s, nf)?;
    let points = (0..q.points.len()).filter(|&i| csr.off[i + 1] > csr.off[i]).count();
    let measured = 2 * lin.valid_obs;
    let dof = measured.checked_sub(nf + 3 * points).filter(|&d| d > 0)?;
    let sigma2 = lin.weighted_sq / dof as f64;
    if !(sigma2.is_finite() && sigma2 > 0.0) {
        return None;
    }
    let sys = System {
        p: &q,
        lay,
        csr,
        lin,
        loss,
        weights: kept.as_deref(),
        inverse,
        sigma2,
        leverage: measured as f64 / dof as f64,
    };
    let datum = if free { Some(datum_rows(&sys)?) } else { None };
    let influences = cluster_influences(&sys);
    let mut seen = vec![Vec::new(); q.cameras.len()];
    for (i, o) in q.obs.iter().enumerate() {
        seen[o.cam].push(i);
    }
    let shifts: Vec<Option<(f64, f64)>> =
        seen.par_iter().map(|obs| shift_variances(&sys, obs, &influences)).collect();
    let (formal, robust) = shifts.iter().flatten().fold((0.0, 0.0), |a, s| (a.0 + s.0, a.1 + s.1));
    let inflation = if formal > 0.0 && robust.is_finite() { (robust / formal).max(1.0) } else { 1.0 };
    Some(
        (0..q.cameras.len())
            .into_par_iter()
            .map(|cam| {
                if !active[cam] || (!free && q.cameras[cam].fixed) {
                    return None;
                }
                let (formal, _) = shifts[cam]?;
                let mut rows = PoseMap::of(&q.cameras[cam]).rows(&sys.lay.cam_col[cam], nf);
                if let Some(d) = &datum {
                    d.apply(cam, &mut rows);
                }
                let cov = covariance_of(&sys.inverse, &rows, sigma2 * inflation);
                let shift_px = (0.5 * formal * inflation).sqrt();
                (is_valid_covariance(&cov) && shift_px.is_finite() && shift_px > 0.0)
                    .then_some(PoseUncertainty { cov, shift_px })
            })
            .collect(),
    )
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn covariance_of(inverse: &Mat, rows: &[Vec<f64>; 6], scale: f64) -> PoseCovariance {
    let mut cov = [0.0; 36];
    for i in 0..6 {
        let product = inverse.mul_vec(&rows[i]);
        for j in i..6 {
            let v = scale * dot(&rows[j], &product);
            cov[6 * i + j] = v;
            cov[6 * j + i] = v;
        }
    }
    symmetrize(&mut cov);
    cov
}

/// Derivative of one predicted pixel with respect to the reduced parameters,
/// with the track's point following those parameters.
fn shift_rows(sys: &System, obs: usize) -> Option<[Vec<(usize, f64)>; 2]> {
    let o = &sys.p.obs[obs];
    let pt = &sys.lin.points[o.point];
    let inverse = damped_inv_sym3(&pt.v, 0.0)?;
    let j = sys.jacobian(obs)?;
    let own = sys.columns(o.cam, &j);
    Some(std::array::from_fn(|axis| {
        let pull = inverse.apply(j.point[axis]);
        let mut row: Vec<(usize, f64)> = pt.couplings().map(|(g, w)| (g, -geom::dot(&w, &pull))).collect();
        row.extend(own.iter().map(|&(g, d)| (g, d[axis])));
        row
    }))
}

fn quadratic(inverse: &Mat, row: &[(usize, f64)]) -> f64 {
    let n = inverse.n;
    row.iter()
        .map(|&(g, a)| {
            let line = &inverse.a[g * n..(g + 1) * n];
            a * row.iter().map(|&(h, b)| line[h] * b).sum::<f64>()
        })
        .sum()
}

/// Mean over sampled tracks of the summed two-axis variance of the predicted
/// pixel: formal, and from the spread between spatial clusters.
fn shift_variances(sys: &System, obs: &[usize], influences: &[Vec<f64>]) -> Option<(f64, f64)> {
    let step = obs.len().div_ceil(SHIFT_SAMPLES).max(1);
    let (mut formal, mut robust, mut count) = (0.0, 0.0, 0usize);
    for &o in obs.iter().step_by(step) {
        let Some(rows) = shift_rows(sys, o) else { continue };
        for row in &rows {
            formal += sys.sigma2 * quadratic(&sys.inverse, row);
            robust += influences
                .iter()
                .map(|u| row.iter().map(|&(g, a)| a * u[g]).sum::<f64>().powi(2))
                .sum::<f64>();
        }
        count += 1;
    }
    (count > 0 && formal > 0.0).then_some((formal / count as f64, robust / count as f64))
}
