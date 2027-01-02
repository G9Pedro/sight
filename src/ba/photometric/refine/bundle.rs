//! Subpixel alignment stage of bundle adjustment.

use super::{median, refine_anchored};
use crate::ba::photometric::polish_problem_photometric_anchored;
use crate::ba::BaProblem;
use crate::features::Gray;
use crate::geom::{dist2, V2};
use std::sync::Arc;

/// Below this share of refined observations the bundle would rest on too few
/// tracks, so the smaller multi-scale patches take over.
const MIN_COVERAGE: f64 = 0.25;

/// Number of aligned observations, their median shift and a mask over `obs`.
pub(crate) type Polished = (usize, f64, Vec<bool>);

/// Chooses one alignment method for a bundle and keeps it for later passes.
pub(crate) struct Polisher<'a> {
    grays: &'a [Option<Arc<Gray>>],
    method: Option<Method>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Method {
    SharedNormal,
    SmallPatch,
}

impl<'a> Polisher<'a> {
    pub(crate) fn new(grays: &'a [Option<Arc<Gray>>]) -> Self {
        Polisher { grays, method: None }
    }

    /// Whether a second pass after the next solve is worthwhile. A second
    /// shared-normal pass measured no gain.
    pub(crate) fn repeats(&self) -> bool {
        self.method == Some(Method::SmallPatch)
    }

    /// Align the observations of `p`. `anchors` holds the detected keypoints
    /// and stays parallel to `p.obs`. Every point keeps at least two observations.
    pub(crate) fn polish(&mut self, p: &mut BaProblem, anchors: &mut Vec<V2>) -> Polished {
        self.repolish(p, anchors, &mut Vec::new())
    }

    /// Like `polish`, also keeping an earlier mask parallel to `p.obs`.
    pub(crate) fn repolish(
        &mut self,
        p: &mut BaProblem,
        anchors: &mut Vec<V2>,
        earlier: &mut Vec<bool>,
    ) -> Polished {
        if self.method != Some(Method::SmallPatch) {
            if let Some((done, kept)) = apply(p, anchors, self.grays) {
                self.method = Some(Method::SharedNormal);
                if !earlier.is_empty() {
                    *earlier = kept.iter().map(|&i| earlier[i]).collect();
                }
                return done;
            }
            if self.method.is_some() {
                return (0, 0.0, vec![false; p.obs.len()]);
            }
            self.method = Some(Method::SmallPatch);
        }
        polish_problem_photometric_anchored(p, anchors, self.grays)
    }
}

/// A rejected observation of a refined track still refers to the detected
/// keypoint, which need not be the point the aligned views agree on. Mixing
/// the two biases the solve, so those observations leave the problem.
/// Tracks that could not be refined stay whole.
fn apply(
    p: &mut BaProblem,
    anchors: &mut Vec<V2>,
    grays: &[Option<Arc<Gray>>],
) -> Option<(Polished, Vec<usize>)> {
    let tracks = refine_anchored(p, anchors, grays, false);
    let count: usize = tracks.iter().map(|t| t.obs.len()).sum();
    if count == 0 || (count as f64) < MIN_COVERAGE * p.obs.len() as f64 {
        return None;
    }
    let mut aligned = vec![false; p.obs.len()];
    let mut refined = vec![false; p.points.len()];
    let mut shifts = Vec::with_capacity(count);
    for t in tracks {
        p.points[t.point] = t.xyz;
        refined[t.point] = true;
        for o in t.obs {
            shifts.push(dist2(&o.px, &p.obs[o.obs].px));
            p.obs[o.obs].px = o.px;
            aligned[o.obs] = true;
        }
    }
    let kept: Vec<usize> = (0..p.obs.len()).filter(|&i| aligned[i] || !refined[p.obs[i].point]).collect();
    p.obs = kept.iter().map(|&i| p.obs[i]).collect();
    *anchors = kept.iter().map(|&i| anchors[i]).collect();
    let mask = kept.iter().map(|&i| aligned[i]).collect();
    Some(((count, median(&mut shifts)?, mask), kept))
}
