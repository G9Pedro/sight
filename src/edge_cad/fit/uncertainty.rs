//! Covariance of a converged fit and its summary per axis.
use super::math::{dot2, pinv};
use super::observe::{reevaluate, FreeParams, ViewObs};
use super::system::{Reduced, System};
use super::{Axis, EdgeParam, SigmaHV, Unit};
use crate::error::Result;
use crate::geom::V3;
use crate::linalg::Mat;
use std::collections::HashSet;

/// Systematic edge bias shared by every view, in pixels per edge.
pub(super) const SYSTEMATIC_PX: f64 = 0.1;

/// Parameter influence of each view's residuals.
pub(super) fn influences(sys: &System, red: &Reduced, cov: &Mat) -> Vec<Vec<f64>> {
    sys.blocks
        .iter()
        .zip(&red.blocks)
        .map(|(bl, el)| {
            let o = bl.obs;
            let (mut s, mut e) = (vec![0.0; sys.p], [0.0; 2]);
            for (k, w) in o.weighted() {
                let w = w * o.r[k];
                e[0] += w * o.nrm[k][0];
                e[1] += w * o.nrm[k][1];
                for (acc, j) in s.iter_mut().zip(o.row(k, sys.p)) {
                    *acc += w * j;
                }
            }
            for (acc, w) in s.iter_mut().zip(&el.w) {
                *acc -= dot2(*w, e);
            }
            cov.mul_vec(&s)
        })
        .collect()
}

/// Cluster-robust covariance from per-cluster influences.
pub(super) fn sandwich(infl: &[Vec<f64>], p: usize) -> Mat {
    let mut c = Mat::zeros(p);
    if infl.len() < 2 {
        return c;
    }
    let f = infl.len() as f64 / (infl.len() - 1) as f64;
    for v in infl {
        for i in 0..p {
            for j in 0..p {
                c.add(i, j, f * v[i] * v[j]);
            }
        }
    }
    c
}

/// Sums influences of neighbouring views, so error drifting along the arc is
/// not averaged away.
pub(super) fn block_influences(infl: &[Vec<f64>], p: usize, blocks: usize) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; p]; blocks];
    for (k, v) in infl.iter().enumerate() {
        for (acc, x) in out[k * blocks / infl.len()].iter_mut().zip(v) {
            *acc += x;
        }
    }
    out
}

/// Raises each variance of `a` to at least that of `b`, keeping correlations.
pub(super) fn inflate_to(a: &Mat, b: &Mat) -> Mat {
    let f: Vec<f64> = (0..a.n)
        .map(|i| {
            let (va, vb) = (a.at(i, i), b.at(i, i));
            if va > 0.0 && vb > va {
                (vb / va).sqrt()
            } else {
                1.0
            }
        })
        .collect();
    super::math::scale_sym(a, &f)
}

/// Covariance added by the unknown translation the gauge fixed.
pub(super) fn gauge_covariance(sys: &System, gauge: &[V3], map: &[V3]) -> Mat {
    let (p, g) = (sys.p, gauge.len());
    let mut out = Mat::zeros(p);
    if g == 0 {
        return out;
    }
    // Information on the translation from the offset priors alone.
    let mut info = Mat::zeros(g);
    for bl in &sys.blocks {
        for (a, da) in gauge.iter().enumerate() {
            for (b, db) in gauge.iter().enumerate() {
                info.add(a, b, bl.lambda * dot2(bl.gauge_col(da), bl.gauge_col(db)));
            }
        }
    }
    let ct = pinv(&info, 1e-10);
    let rows: Vec<Vec<f64>> =
        map.iter().map(|m| gauge.iter().map(|d| crate::geom::dot(m, d)).collect()).collect();
    for (i, ri) in rows.iter().enumerate() {
        let ci = ct.mul_vec(ri);
        for (j, rj) in rows.iter().enumerate() {
            out.set(i, j, ci.iter().zip(rj).map(|(a, b)| a * b).sum());
        }
    }
    out
}

/// Variance from a bias of `px` pixels per edge shared by all views. Each
/// parameter takes the shift that moves its most sensitive edges by `px`, or
/// the response to every edge moving outward together.
pub(super) fn systematic_variance(
    sys: &System,
    cov: &Mat,
    outward: impl Fn(&ViewObs, usize) -> f64,
    px: f64,
) -> Vec<f64> {
    let p = sys.p;
    let (mut common, mut s2, mut s4) = (vec![0.0; p], vec![0.0; p], vec![0.0; p]);
    for bl in &sys.blocks {
        for (k, w) in bl.obs.weighted() {
            let sign = outward(bl.obs, k);
            for (i, &j) in bl.obs.row(k, p).iter().enumerate() {
                common[i] += w * j * sign;
                s2[i] += w * j * j;
                s4[i] += w * j * j * j * j;
            }
        }
    }
    let dc = cov.mul_vec(&common);
    (0..p)
        .map(|i| {
            // Information-weighted sensitivity, so samples the parameter barely
            // moves do not inflate the floor.
            let one = if s4[i] > 0.0 { px / (s4[i] / s2[i]).sqrt() } else { 0.0 };
            (px * dc[i]).powi(2).max(one * one)
        })
        .collect()
}

#[derive(Clone, Copy, Default)]
pub(super) struct Effect {
    /// Metres of horizontal and vertical sample motion per unit of the parameter.
    pub h: f64,
    pub v: f64,
    /// True when the parameter shifts every sample alike.
    pub rigid: bool,
}

pub(super) struct Effects {
    pub per_param: Vec<Effect>,
    pub extent: V3,
}

/// Sample motion per free parameter in one view, as `[sample][param]`.
fn motions(o: &ViewObs, free: &FreeParams, x: &[f64], out: &mut Vec<Vec<V3>>) -> Result<()> {
    let mut base = Vec::new();
    o.layout.evaluate(x, &mut base);
    let stride = (base.len() / 80).max(1);
    let mut seen = HashSet::new();
    let idx: Vec<usize> = (0..base.len())
        .filter(|&i| base[i].point.iter().all(|v| v.is_finite()))
        .filter(|&i| {
            (i % stride == 0 || !seen.contains(&base[i].group)) && {
                seen.insert(base[i].group);
                true
            }
        })
        .collect();
    let start = out.len();
    out.extend(idx.iter().map(|_| vec![[0.0; 3]; free.index.len()]));
    let (mut xp, mut buf) = (x.to_vec(), Vec::new());
    for (p, (&f, &h)) in free.index.iter().zip(&free.step).enumerate() {
        xp[f] = x[f] + h;
        reevaluate(o.layout.as_ref(), &xp, base.len(), &mut buf)?;
        xp[f] = x[f];
        for (k, &i) in idx.iter().enumerate() {
            if o.layout.affects(base[i].group).is_some_and(|a| !a.contains(&f)) {
                continue;
            }
            out[start + k][p] = std::array::from_fn(|a| {
                let d = (buf[i].point[a] - base[i].point[a]) / h;
                if d.is_finite() {
                    d
                } else {
                    0.0
                }
            });
        }
    }
    Ok(())
}

fn effect(rows: &[Vec<V3>], p: usize) -> Effect {
    let size = |r: &Vec<V3>| crate::geom::norm(&r[p]);
    let peak = rows.iter().map(size).fold(0.0, f64::max);
    let (mut h, mut v, mut n) = (0.0, 0.0, 0usize);
    for r in rows.iter().filter(|r| size(r) > 0.05 * peak) {
        let [a, b, c] = r[p];
        h += a * a + b * b;
        v += c * c;
        n += 1;
    }
    if n == 0 {
        return Effect::default();
    }
    let first = rows[0][p];
    let rigid =
        n == rows.len() && rows.iter().all(|r| (0..3).all(|a| (r[p][a] - first[a]).abs() <= 0.02 * peak));
    Effect { h: (h / n as f64).sqrt(), v: (v / n as f64).sqrt(), rigid }
}

/// How each parameter moves the model's samples, measured from the model itself.
pub(super) fn measure_effects(obs: &[&ViewObs], free: &FreeParams, x: &[f64]) -> Result<Effects> {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for pt in obs.iter().flat_map(|o| &o.pts) {
        for a in 0..3 {
            lo[a] = lo[a].min(pt[a]);
            hi[a] = hi[a].max(pt[a]);
        }
    }
    let mut rows = Vec::new();
    for o in obs.iter().step_by((obs.len() / 6).max(1)) {
        motions(o, free, x, &mut rows)?;
    }
    Ok(Effects {
        per_param: (0..free.index.len()).map(|p| effect(&rows, p)).collect(),
        extent: crate::geom::sub(&hi, &lo),
    })
}

/// Summarizes per-parameter sigma as metres on each axis, widened by relative
/// scale error over the model's extent.
pub(super) fn axis_sigma(
    params: &[&EdgeParam],
    eff: &Effects,
    sigma: &[f64],
    floor: f64,
    rel: f64,
) -> SigmaHV {
    let (mut h, mut v): (Option<f64>, Option<f64>) = (None, None);
    let raise = |slot: &mut Option<f64>, m: f64| *slot = Some(slot.unwrap_or(0.0).max(m));
    for ((p, e), &s) in params.iter().zip(&eff.per_param).zip(sigma) {
        let total = e.h.hypot(e.v);
        match p.axis {
            Some(axis) => {
                let m = if p.unit == Unit::Meters { s } else { s * total };
                raise(if axis == Axis::H { &mut h } else { &mut v }, m);
            }
            None if total > 0.0 => {
                // A metre parameter counts in full on its dominant axis.
                let gain = if p.unit == Unit::Meters { 1.0 / total } else { 1.0 };
                if e.h > 0.3 * total {
                    raise(&mut h, s * e.h * gain);
                }
                if e.v > 0.3 * total {
                    raise(&mut v, s * e.v * gain);
                }
            }
            None => {}
        }
    }
    let [ex, ey, ez] = eff.extent;
    SigmaHV {
        h: h.or(v).unwrap_or(0.0).max(floor).hypot(rel * ex.max(ey)),
        v: v.or(h).unwrap_or(0.0).max(floor).hypot(rel * ez),
    }
}
