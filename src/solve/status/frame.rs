//! Inner constraints that hold a reference frame without favoring one point.

use super::system::{row, Gradient};
use crate::geom::{add, cross, dot, norm, sub, V3};
use crate::linalg::SparseRow;
use crate::problem::RectOrient;
use crate::solve::Fit;

/// Whether the scene's geometry, apart from stated values, fixes up.
pub(super) fn shape_fixes_up(fit: &Fit) -> bool {
    let c = &fit.c;
    c.levels.iter().any(|l| l.refs.len() > 1)
        || !c.verticals.is_empty()
        || !c.horizons.is_empty()
        || !c.planes.is_empty()
        || !c.circles.is_empty()
        || !c.curves.is_empty()
        || !c.cylinders.is_empty()
        || c.rects.iter().any(|r| r.orient != RectOrient::Any)
}

/// Points that carry the frame. More would only fill in the factor.
const ANCHORS: usize = 12;
/// Stiffness of a frame row, in tolerable deviations.
const STIFFNESS: f64 = 1e4;

#[derive(Clone, Copy)]
pub(super) struct Freedoms {
    /// Rotation about the horizontal axes.
    pub tilt: bool,
    pub scale: bool,
}

/// Up to `ANCHORS` mutually distant points, taking `preferred` first.
pub(super) fn spread(fit: &Fit, preferred: &[usize], others: &[usize]) -> Vec<usize> {
    let mut chosen: Vec<usize> = vec![];
    for pool in [preferred, others] {
        let mut gap: Vec<f64> = pool
            .iter()
            .map(|&r| {
                chosen.iter().map(|&q| norm(&sub(&fit.at(r), &fit.at(q)))).fold(f64::INFINITY, f64::min)
            })
            .collect();
        while chosen.len() < ANCHORS {
            let best = (0..pool.len()).max_by(|&a, &b| gap[a].total_cmp(&gap[b]).then(b.cmp(&a)));
            let Some(best) = best.filter(|&b| gap[b] > 0.0) else { break };
            let at = fit.at(pool[best]);
            chosen.push(pool[best]);
            for (g, &r) in gap.iter_mut().zip(pool) {
                *g = g.min(norm(&sub(&fit.at(r), &at)));
            }
        }
        if chosen.len() >= 4 {
            break;
        }
    }
    chosen
}

/// Rows that fix the mean position, heading and, as asked, tilt and scale
/// of the anchor points.
pub(super) fn hold(fit: &Fit, anchors: &[usize], extent: f64, free: Freedoms) -> Vec<SparseRow> {
    if anchors.is_empty() {
        return vec![];
    }
    let n = anchors.len() as f64;
    let center = anchors.iter().fold([0.0; 3], |s, &r| add(&s, &fit.at(r), 1.0 / n));
    let arms: Vec<V3> = anchors.iter().map(|&r| sub(&fit.at(r), &center)).collect();
    let axes: [V3; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

    let mut modes: Vec<Vec<V3>> = axes.iter().map(|&a| vec![a; anchors.len()]).collect();
    modes.push(arms.iter().map(|d| cross(&axes[2], d)).collect());
    if free.tilt {
        modes.extend(axes[..2].iter().map(|a| arms.iter().map(|d| cross(a, d)).collect()));
    }
    if free.scale {
        modes.push(arms.clone());
    }
    let size = arms.iter().map(|d| dot(d, d)).sum::<f64>();
    let reach = STIFFNESS / extent;
    modes
        .into_iter()
        .enumerate()
        .filter_map(|(m, mode)| {
            let energy: f64 = mode.iter().map(|d| dot(d, d)).sum();
            // Collinear anchors leave some rotations undefined.
            if energy <= 0.0 || (m >= 3 && energy <= 1e-9 * size) {
                return None;
            }
            let k = reach / energy.sqrt();
            let entries: Gradient = anchors
                .iter()
                .zip(&mode)
                .flat_map(|(&r, d)| (0..3).map(move |i| (fit.prob.xo + 3 * r + i, k * d[i])))
                .filter(|e| e.1 != 0.0)
                .collect();
            Some(row(entries))
        })
        .collect()
}
