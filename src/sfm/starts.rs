//! Choose the pairs a reconstruction starts from, using refined relative poses.
use super::relative_pose::{relative_poses, Relative};
use super::two_view::{midpoint_depths, pose_from_essential, ransac_epipolar, ray_angle};
use super::{scale3, Recon, M3, V2, V3};
use crate::auto_types::MatchPair;
use crate::geom::{mv3, tr3};
use crate::scheduler::prelude::*;

/// Frames examined as anchors, spread evenly over the capture.
const ANCHORS: usize = 8;
/// Partners of each anchor, at these shares of its strongest overlap.
const OVERLAPS: [f64; 4] = [1.0, 0.6, 0.35, 0.2];
const MIN_SUPPORT: usize = 30;
/// Triangulation angle, over the gate, beyond which more baseline earns nothing.
const FULL_BASELINE: f64 = 4.0;

/// A pair to start from and the refined poses that explain it.
#[derive(Clone, Debug)]
pub(super) struct Candidate {
    pub pair: usize,
    pub score: f64,
    pub poses: Vec<Relative>,
}

impl Candidate {
    pub fn ranked(&self) -> (usize, f64, M3, V3) {
        (self.pair, self.score, self.poses[0].r, self.poses[0].t)
    }
}

/// Pairs spread over the capture and over baselines. Ranking by match count
/// alone offers only neighbouring frames.
fn spread_pairs(n: usize, matches: &[MatchPair]) -> Vec<usize> {
    let mut of_frame: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k, m) in matches.iter().enumerate() {
        if m.correspondences.len() >= MIN_SUPPORT && m.i < n && m.j < n {
            of_frame[m.i].push(k);
            of_frame[m.j].push(k);
        }
    }
    let count = |k: usize| matches[k].correspondences.len();
    let anchors = ANCHORS.min(n);
    let mut picked = Vec::new();
    for a in 0..anchors {
        let (lo, hi) = (a * n / anchors, (a + 1) * n / anchors);
        let strength = |v: usize| of_frame[v].iter().map(|&k| count(k)).max().unwrap_or(0);
        let Some(v) = (lo..hi).max_by_key(|&v| (strength(v), std::cmp::Reverse(v))) else { continue };
        let list = &mut of_frame[v];
        list.sort_by_key(|&k| (std::cmp::Reverse(count(k)), k));
        let Some(&top) = list.first() else { continue };
        for share in OVERLAPS {
            let want = share * count(top) as f64;
            let nearest = list.iter().copied().min_by(|&x, &y| {
                (count(x) as f64 - want).abs().total_cmp(&(count(y) as f64 - want).abs()).then(x.cmp(&y))
            });
            if let Some(k) = nearest.filter(|k| !picked.contains(k)) {
                picked.push(k);
            }
        }
    }
    picked
}

impl Recon {
    fn pair_points(&self, m: &MatchPair) -> (Vec<V2>, Vec<V2>) {
        let (a, b) = (&self.views[m.i].norm, &self.views[m.j].norm);
        m.correspondences
            .iter()
            .filter_map(|c| Some((*a.get(c[0] as usize)?, *b.get(c[1] as usize)?)))
            .unzip()
    }

    /// Support times baseline, or `None` when the pose cannot start a reconstruction.
    fn start_score(&self, pose: &Relative, a: &[V2], b: &[V2]) -> Option<f64> {
        let c2 = scale3(&mv3(&tr3(&pose.r), &pose.t), -1.0);
        let mut angles: Vec<f64> = a
            .iter()
            .zip(b)
            .filter_map(|(p, q)| {
                let (l1, l2, x) = midpoint_depths(&pose.r, &pose.t, p, q);
                (l1 > 0.0 && l2 > 0.0).then(|| ray_angle(&[0.0; 3], &c2, &x))
            })
            .collect();
        if angles.len() < MIN_SUPPORT || angles.len() * 100 < a.len() * 60 {
            return None;
        }
        angles.sort_by(f64::total_cmp);
        let good = angles.iter().filter(|&&x| x >= self.min_angle).count();
        let median = angles[angles.len() / 2];
        if good < MIN_SUPPORT || median < 0.75 * self.min_angle {
            return None;
        }
        let baseline = (median / (FULL_BASELINE * self.min_angle)).min(1.0);
        Some(good as f64 * baseline / (1.0 + pose.cost))
    }

    fn candidate(&self, k: usize, m: &MatchPair) -> Option<Candidate> {
        let (a, b) = self.pair_points(m);
        let f = 0.5 * (self.focal(m.i) + self.focal(m.j));
        let seed = self.seed ^ ((m.i as u64) << 32 | m.j as u64);
        let linear = ransac_epipolar(&a, &b, self.thr_px / f, seed, true, 500)
            .and_then(|rs| pose_from_essential(&rs.model, &a, &b, &rs.inliers))
            .map(|(r, t, _)| (r, t));
        let mut poses = relative_poses(&a, &b, f, linear);
        let best = *poses.first()?;
        let mut score = self.start_score(&best, &a, &b)?;
        if let Some(rival) = poses.get(1) {
            // Prefer pairs whose depth order is unambiguous: a rival nearly as
            // good halves the score.
            score *= 1.0 - 0.5 * (best.cost / rival.cost.max(1e-12)).min(1.0);
        }
        if poses.get(1).is_some_and(|p| self.start_score(p, &a, &b).is_none()) {
            poses.truncate(1);
        }
        Some(Candidate { pair: k, score, poses })
    }

    /// Candidate starts, best first.
    pub(super) fn start_candidates(&self, matches: &[MatchPair]) -> Vec<Candidate> {
        let mut out: Vec<Candidate> = spread_pairs(self.views.len(), matches)
            .par_iter()
            .filter_map(|&k| self.candidate(k, &matches[k]))
            .collect();
        out.sort_by(|x, y| y.score.total_cmp(&x.score).then(x.pair.cmp(&y.pair)));
        out
    }
}

/// Up to `count` starts far apart in the capture, plus the depth-reversed
/// pose of the best one.
pub(super) fn diverse_starts(
    candidates: &[Candidate],
    matches: &[MatchPair],
    n: usize,
    count: usize,
) -> Vec<(usize, M3, V3)> {
    let middle = |c: &Candidate| (matches[c.pair].i + matches[c.pair].j) / 2;
    let gap = n / (2 * count.max(1));
    let mut chosen: Vec<&Candidate> = Vec::new();
    for c in candidates {
        if chosen.len() < count && chosen.iter().all(|o| middle(o).abs_diff(middle(c)) > gap) {
            chosen.push(c);
        }
    }
    let mut out: Vec<(usize, M3, V3)> = chosen.iter().map(|c| (c.pair, c.poses[0].r, c.poses[0].t)).collect();
    if let Some(c) = chosen.first() {
        out.extend(c.poses.get(1).map(|p| (c.pair, p.r, p.t)));
    }
    out
}
