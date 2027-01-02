//! Sparse reconstruction of a shot's tracks, used only to measure parallax.

use super::geometry::{apply, quantile, Lens};
use super::tracks::Tracks;
use crate::auto_types::{
    CameraPose, FeatureSet, FrameEntry, IngestedPacket, Intrinsics, Keypoint, MatchPair,
};
use crate::geom::{dist2, M3, V2, V3};
use crate::scheduler::prelude::*;

/// Most frames in one solve. Longer shots are solved in overlapping chunks.
const CHUNK_FRAMES: usize = 24;
const CHUNK_SHARED: usize = 3;
const PROFILE_FRAMES: usize = 12;
/// Focal lengths tried when the free solve degenerates, as multiples of the long side.
const PROFILE: [f64; 5] = [0.7, 1.1, 1.7, 2.6, 4.0];

/// One reconstructed stretch of a shot, in its own frame.
pub(super) struct Chunk {
    pub first: usize,
    pub last: usize,
    /// Camera centre per frame from `first`.
    centres: Vec<V3>,
    /// 3D point per track.
    points: std::collections::HashMap<usize, V3>,
}

impl Chunk {
    pub(super) fn covers(&self, i: usize, j: usize) -> bool {
        self.first <= i && j <= self.last
    }
    pub(super) fn centre(&self, k: usize) -> V3 {
        self.centres[k - self.first]
    }
    pub(super) fn point(&self, track: usize) -> Option<V3> {
        self.points.get(&track).copied()
    }
}

pub(super) struct Reconstruction {
    pub chunks: Vec<Chunk>,
    pub focal: f64,
}

/// Frames spaced so that neighbours differ visibly, with the whole shot covered.
fn solve_frames(t: &Tracks, size: (usize, usize)) -> Vec<usize> {
    let n = t.len();
    if n < 3 {
        return vec![];
    }
    let side = size.0.max(size.1) as f64;
    let c = [size.0 as f64 / 2.0, size.1 as f64 / 2.0];
    let o = [c[0] + size.0 as f64 / 4.0, c[1] + size.1 as f64 / 4.0];
    let mut path = vec![0.0];
    for k in 1..n {
        let s = &t.steps[k];
        let moved = dist2(&apply(s, &c), &c) + dist2(&apply(s, &o), &o);
        let kept = t.alive[k - 1].iter().filter(|&&id| t.list[id].at(k).is_some()).count();
        let lost = 1.0 - kept as f64 / t.alive[k - 1].len().max(1) as f64;
        path.push(path[k - 1] + moved / side + 0.25 * lost);
    }
    let total = path[n - 1];
    // About one solve frame per 4% of the side, between 12 and one per frame.
    let mut want = ((total / 0.04).ceil() as usize).max(12).min(n);
    if want <= 2 * CHUNK_FRAMES {
        want = want.min(CHUNK_FRAMES);
    }
    let mut out: Vec<usize> = (0..want)
        .map(|i| {
            let goal = total * i as f64 / (want - 1) as f64;
            let k = path.partition_point(|&v| v < goal).min(n - 1);
            if k > 0 && goal - path[k - 1] < path[k] - goal {
                k - 1
            } else {
                k
            }
        })
        .collect();
    out[0] = 0;
    out.dedup();
    if out.last() != Some(&(n - 1)) {
        out.push(n - 1);
    }
    out
}

/// Split solve frames into chunks of near-equal length that share a few frames.
fn chunks(frames: &[usize]) -> Vec<Vec<usize>> {
    let n = frames.len();
    if n <= CHUNK_FRAMES + 1 {
        return vec![frames.to_vec()];
    }
    let count = (n - CHUNK_SHARED).div_ceil(CHUNK_FRAMES - CHUNK_SHARED);
    let stride = (n - CHUNK_SHARED) as f64 / count as f64;
    (0..count)
        .map(|c| {
            let a = (c as f64 * stride).round() as usize;
            let b = (((c + 1) as f64 * stride).round() as usize + CHUNK_SHARED).min(n);
            frames[a..b].to_vec()
        })
        .collect()
}

struct Problem {
    frames: Vec<usize>,
    packet: IngestedPacket,
    feats: Vec<FeatureSet>,
    matches: Vec<MatchPair>,
}

fn problem(t: &Tracks, frames: &[usize], size: (usize, usize), with_f: bool) -> Problem {
    let (w, h) = (size.0 as u32, size.1 as u32);
    let packet = IngestedPacket {
        frames: frames
            .iter()
            .map(|&k| FrameEntry {
                id: format!("k{k}"),
                path: format!("keyframes/k{k}").into(),
                timestamp_s: Some(k as f64),
                take: Some("shot".into()),
                width: w,
                height: h,
                sharpness: 1.0,
            })
            .collect(),
        masks: vec![None; frames.len()],
        ..Default::default()
    };
    let mut slot: std::collections::HashMap<usize, Vec<(usize, u32)>> = Default::default();
    let feats: Vec<FeatureSet> = frames
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            let keypoints = t.alive[k]
                .iter()
                .enumerate()
                .map(|(kp, &id)| {
                    let p = t.list[id].at(k).unwrap_or_default();
                    slot.entry(id).or_default().push((i, kp as u32));
                    Keypoint {
                        x: p[0] as f32,
                        y: p[1] as f32,
                        scale: 2.0,
                        angle: 0.0,
                        response: 1.0,
                        descriptor: [0.0; 128],
                    }
                })
                .collect();
            FeatureSet { frame_idx: i, keypoints }
        })
        .collect();
    let find = |id: usize, f: usize| slot.get(&id)?.iter().find(|s| s.0 == f).map(|s| s.1);
    let mut pairs = vec![];
    for i in 0..frames.len() {
        for gap in [1, 2, 4, 8] {
            if i + gap < frames.len() {
                pairs.push((i, i + gap));
            }
        }
    }
    let matches = pairs
        .into_par_iter()
        .filter_map(|(i, j)| {
            let (p, q, ids) = t.pairs(frames[i], frames[j]);
            if p.len() < 20 {
                return None;
            }
            let mut correspondences: Vec<[u32; 2]> =
                ids.iter().filter_map(|&id| Some([find(id, i)?, find(id, j)?])).collect();
            // SfM tries the pairs with most matches first. Neighbours always have the most
            // and the least parallax, so thin them to let wider pairs start the solve.
            if j == i + 1 && frames.len() > 6 {
                let stride = (correspondences.len() / 100).max(1);
                correspondences = correspondences.into_iter().step_by(stride).collect();
            }
            let inlier_f: Option<M3> = (with_f && j - i >= 2)
                .then(|| crate::sfm::ransac_epipolar(&p, &q, 1.0, (i * 64 + j) as u64, false, 200))
                .flatten()
                .filter(|r| r.count >= 40)
                .map(|r| r.model);
            Some(MatchPair { i, j, correspondences, inlier_f, inlier_e: None })
        })
        .collect();
    Problem { frames: frames.to_vec(), packet, feats, matches }
}

struct Fit {
    chunk: Chunk,
    pose: CameraPose,
    error: f64,
}

fn fit(t: &Tracks, pr: &Problem, size: (usize, usize), focal: Option<f64>) -> Option<Fit> {
    let lens = Lens::centred(focal.unwrap_or(0.0), size);
    let mut packet = pr.packet.clone();
    packet.intrinsics = focal.map(|f| Intrinsics {
        width: size.0 as u32,
        height: size.1 as u32,
        focal: f,
        cx: lens.c[0],
        cy: lens.c[1],
        fixed: true,
        ..Default::default()
    });
    let model = crate::sfm::reconstruct_sparse(&packet, &pr.feats, &pr.matches).ok()?;
    if model.registered_count() * 10 < pr.frames.len() * 7 || model.tracks.len() < 50 {
        return None;
    }
    let pose = model.poses.iter().find(|p| p.registered)?.clone();
    let mut known: Vec<(usize, V3)> = model
        .poses
        .iter()
        .filter(|p| p.registered)
        .filter_map(|p| Some((*pr.frames.get(p.frame_idx)?, p.center())))
        .collect();
    known.sort_by_key(|k| k.0);
    let (first, last) = (known.first()?.0, known.last()?.0);
    let mut centres = Vec::with_capacity(last - first + 1);
    for w in known.windows(2) {
        let ((a, ca), (b, cb)) = (w[0], w[1]);
        for k in a..b {
            let s = t.share(a, k, b);
            centres.push([0, 1, 2].map(|d| ca[d] + s * (cb[d] - ca[d])));
        }
    }
    centres.push(known.last()?.1);
    let mut points = std::collections::HashMap::new();
    for tr in &model.tracks {
        let id = tr.obs.first().and_then(|&(i, kp)| t.alive[*pr.frames.get(i)?].get(kp));
        if let Some(&id) = id {
            points.insert(id, tr.xyz);
        }
    }
    Some(Fit { chunk: Chunk { first, last, centres, points }, pose, error: model.mean_reproj_px })
}

/// Whether a self-calibrated lens is physically plausible.
fn plausible(p: &CameraPose, size: (usize, usize)) -> bool {
    let side = size.0.max(size.1) as f64;
    let c: V2 = Lens::centred(p.focal, size).c;
    let off = (p.cx - c[0]).abs().max((p.cy - c[1]).abs()) / side;
    let r2 = (c[0] * c[0] + c[1] * c[1]) / (p.focal * p.focal);
    let corner = p.k1 * r2 + p.k2 * r2 * r2;
    (0.35 * side..=8.0 * side).contains(&p.focal) && off <= 0.1 && (-0.25..=0.15).contains(&corner)
}

fn thin(frames: &[usize], n: usize) -> Vec<usize> {
    if frames.len() <= n {
        return frames.to_vec();
    }
    (0..n).map(|i| frames[i * (frames.len() - 1) / (n - 1)]).collect()
}

/// Focal length of the fixed pinhole that explains the tracks best. Among near ties
/// the one closest to `prior` wins.
fn profile_focal(t: &Tracks, frames: &[usize], size: (usize, usize), prior: f64) -> Option<f64> {
    let side = size.0.max(size.1) as f64;
    let pr = problem(t, &thin(frames, PROFILE_FRAMES), size, false);
    let fits: Vec<(f64, f64)> = PROFILE
        .to_vec()
        .into_par_iter()
        .filter_map(|k| {
            let f = k * side;
            fit(t, &pr, size, Some(f)).map(|r| (f, r.error))
        })
        .collect();
    let best = fits.iter().map(|f| f.1).fold(f64::INFINITY, f64::min);
    fits.into_iter()
        .filter(|f| f.1 <= 1.08 * best)
        .map(|f| f.0)
        .min_by(|a, b| (a / prior).ln().abs().total_cmp(&(b / prior).ln().abs()))
}

/// Reconstruct the shot. `prior` breaks ties when the focal length is ambiguous.
pub(super) fn reconstruct(
    t: &Tracks,
    size: (usize, usize),
    focal: Option<f64>,
    prior: f64,
) -> Option<Reconstruction> {
    let frames = solve_frames(t, size);
    if frames.len() < 3 {
        return None;
    }
    let parts = chunks(&frames);
    let lead = parts.len() / 2;
    let (f, mut solved) = match focal {
        Some(f) => (f, None),
        None => {
            let free = fit(t, &problem(t, &parts[lead], size, true), size, None);
            match free.filter(|r| plausible(&r.pose, size)) {
                Some(r) => (r.pose.focal, Some(r.chunk)),
                None => (profile_focal(t, &parts[lead], size, prior)?, None),
            }
        }
    };
    let have = solved.is_some();
    let rest: Vec<Option<Chunk>> = (0..parts.len())
        .into_par_iter()
        .map(|c| {
            if have && c == lead {
                return None;
            }
            fit(t, &problem(t, &parts[c], size, false), size, Some(f)).map(|r| r.chunk)
        })
        .collect();
    let out: Vec<Chunk> = rest
        .into_iter()
        .enumerate()
        .filter_map(|(c, ch)| if c == lead && have { solved.take() } else { ch })
        .collect();
    let covered: usize = out.iter().map(|c| c.last - c.first).sum();
    (covered * 10 >= (t.len() - 1) * 6).then_some(Reconstruction { chunks: out, focal: f })
}

/// Component-wise median of points.
pub(super) fn median_point(pts: &[V3]) -> Option<V3> {
    if pts.is_empty() {
        return None;
    }
    Some([0, 1, 2].map(|d| quantile(&mut pts.iter().map(|p| p[d]).collect::<Vec<_>>(), 0.5)))
}
