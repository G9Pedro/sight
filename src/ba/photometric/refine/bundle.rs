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

type Polished = (usize, f64, Vec<bool>);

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

    /// Returns the number of aligned observations, their median shift and a
    /// mask of aligned observations. `anchors` are the detected keypoints.
    pub(crate) fn polish(&mut self, p: &mut BaProblem, anchors: &[V2]) -> Polished {
        if self.method != Some(Method::SmallPatch) {
            if let Some(done) = apply(p, anchors, self.grays) {
                self.method = Some(Method::SharedNormal);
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

fn apply(p: &mut BaProblem, anchors: &[V2], grays: &[Option<Arc<Gray>>]) -> Option<Polished> {
    let tracks = refine_anchored(p, anchors, grays, false);
    let count: usize = tracks.iter().map(|t| t.obs.len()).sum();
    if count == 0 || (count as f64) < MIN_COVERAGE * p.obs.len() as f64 {
        return None;
    }
    let mut mask = vec![false; p.obs.len()];
    let mut shifts = Vec::with_capacity(count);
    for t in tracks {
        p.points[t.point] = t.xyz;
        for o in t.obs {
            shifts.push(dist2(&o.px, &p.obs[o.obs].px));
            p.obs[o.obs].px = o.px;
            mask[o.obs] = true;
        }
    }
    Some((count, median(&mut shifts)?, mask))
}
