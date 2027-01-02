//! Connected patches that were too small in rounds where nothing reached the minimum.
//! Hypotheses recur across rounds, so each region is recorded once per kind.
use super::{Rejected, Shape, Work, KINDS};
use crate::cad::reject::Reason;

/// Share of the minimum support a patch needs to count as a candidate. Matches the shortlist.
const CANDIDATE_SHARE: f64 = 0.4;
const FLOOR: usize = 10;

struct Patch {
    kind: usize,
    idx: Vec<u32>,
    rms: f64,
}

pub(super) struct Patches {
    seen: [Vec<bool>; 3],
    kept: Vec<Patch>,
    min_inliers: usize,
    floor: usize,
}

impl Patches {
    pub(super) fn new(n: usize, min_inliers: usize) -> Self {
        let floor = ((CANDIDATE_SHARE * min_inliers as f64).ceil() as usize).max(FLOOR);
        Patches { seen: std::array::from_fn(|_| vec![false; n]), kept: vec![], min_inliers, floor }
    }

    /// Record the largest patch of each kind from one empty round.
    pub(super) fn record(&mut self, w: &Work, mut patches: Vec<(usize, Shape, Vec<u32>)>) {
        patches.sort_by_key(|p| std::cmp::Reverse(p.0));
        let mut taken = [false; 3];
        for (len, shape, idx) in patches {
            let kind = shape.kind();
            if len < self.floor || std::mem::replace(&mut taken[kind], true) {
                continue;
            }
            let seen = &mut self.seen[kind];
            if idx.iter().filter(|i| seen[**i as usize]).count() * 2 >= len {
                continue;
            }
            for i in &idx {
                seen[*i as usize] = true;
            }
            let sse: f64 = idx.iter().map(|i| shape.at(&w.p[*i as usize]).0.powi(2)).sum();
            self.kept.push(Patch { kind, idx, rms: (sse / len as f64).sqrt() });
        }
    }

    /// Patches whose points a later fit claimed were not lost.
    pub(super) fn into_rejected(self, active: &[bool]) -> Vec<Rejected> {
        let min = self.min_inliers;
        self.kept
            .into_iter()
            .filter(|p| p.idx.iter().filter(|i| active[**i as usize]).count() * 2 > p.idx.len())
            .map(|p| Rejected {
                kind: KINDS[p.kind],
                code: Reason::UndersizedPatch,
                reason: format!(
                    "largest connected patch has {} points, fewer than the minimum {min}",
                    p.idx.len()
                ),
                inliers: p.idx.len(),
                rms: p.rms,
            })
            .collect()
    }
}
