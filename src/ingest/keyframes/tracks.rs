//! Chain tracked corners through a sequence and split it where continuity breaks.

use super::flow::{detect, track, AnalysisFrame, Pyramid};
use super::geometry::{apply, quantile, robust_similarity, IDENTITY};
use super::motion::{inside, Region};
use crate::geom::{dist2, M3, V2};

const CELLS: usize = 28;
/// Fewest surviving tracks that still join two frames.
const MIN_LINK: usize = 12;
/// Share of tracks that must survive a step for the frames to be continuous.
const MIN_SURVIVAL: f64 = 0.35;

#[derive(Clone, Debug)]
pub(super) struct Track {
    /// First frame, relative to the shot.
    pub start: usize,
    pub pts: Vec<V2>,
}

impl Track {
    pub(super) fn at(&self, k: usize) -> Option<V2> {
        self.pts.get(k.checked_sub(self.start)?).copied()
    }
}

/// Tracks of one continuous shot.
#[derive(Clone, Debug, Default)]
pub(super) struct Tracks {
    pub list: Vec<Track>,
    /// Indices of the tracks alive in each frame.
    pub alive: Vec<Vec<usize>>,
    /// Similarity carrying frame k-1 onto frame k.
    pub steps: Vec<M3>,
    /// Seconds of each frame, when known.
    pub times: Vec<f64>,
    /// Fixed image regions to ignore, such as burned-in captions.
    ignore: Vec<Region>,
}

fn ignored(ignore: &[Region], p: &V2) -> bool {
    ignore.iter().any(|r| inside(r, p))
}

impl Tracks {
    pub(super) fn len(&self) -> usize {
        self.alive.len()
    }

    /// How far frame `k` lies between frames `a` and `b`, by time where known.
    pub(super) fn share(&self, a: usize, k: usize, b: usize) -> f64 {
        match (self.times.get(a), self.times.get(k), self.times.get(b)) {
            (Some(ta), Some(tk), Some(tb)) if tb > ta => (tk - ta) / (tb - ta),
            _ => (k - a) as f64 / (b - a) as f64,
        }
    }

    /// Correspondences between frames `i` and `j` with their track indices.
    pub(super) fn pairs(&self, i: usize, j: usize) -> (Vec<V2>, Vec<V2>, Vec<usize>) {
        let (mut p, mut q, mut ids) = (vec![], vec![], vec![]);
        for &t in &self.alive[i] {
            if let (Some(a), Some(b)) = (self.list[t].at(i), self.list[t].at(j)) {
                p.push(a);
                q.push(b);
                ids.push(t);
            }
        }
        (p, q, ids)
    }

    fn begin(&mut self, pyr: &Pyramid, ignore: &[Region]) {
        self.ignore = ignore.to_vec();
        let pts: Vec<V2> = detect(pyr, &[], CELLS).into_iter().filter(|p| !ignored(ignore, p)).collect();
        let k = self.alive.len();
        let mut ids = Vec::with_capacity(pts.len());
        for p in pts {
            ids.push(self.list.len());
            self.list.push(Track { start: k, pts: vec![p] });
        }
        self.alive.push(ids);
        self.steps.push(IDENTITY);
    }

    fn extend(&mut self, moved: Vec<Option<V2>>, step: M3) {
        let k = self.alive.len();
        let mut ids = Vec::with_capacity(moved.len());
        for (&t, m) in self.alive[k - 1].iter().zip(moved) {
            if let Some(m) = m.filter(|m| !ignored(&self.ignore, m)) {
                self.list[t].pts.push(m);
                ids.push(t);
            }
        }
        self.alive.push(ids);
        self.steps.push(step);
    }

    fn top_up(&mut self, pyr: &Pyramid) {
        let k = self.alive.len() - 1;
        let live = self.positions(k);
        for p in detect(pyr, &live, CELLS) {
            if ignored(&self.ignore, &p) {
                continue;
            }
            self.alive[k].push(self.list.len());
            self.list.push(Track { start: k, pts: vec![p] });
        }
    }

    fn positions(&self, k: usize) -> Vec<V2> {
        self.alive[k].iter().filter_map(|&t| self.list[t].at(k)).collect()
    }
}

struct Link {
    moved: Vec<Option<V2>>,
    step: M3,
    survival: f64,
    count: usize,
}

impl Link {
    fn holds(&self) -> bool {
        self.count >= MIN_LINK && self.survival >= MIN_SURVIVAL
    }
}

/// Follow points across one or more consecutive rasters.
fn link(chain: &[&Pyramid], pts: &[V2], prior: &M3) -> Link {
    let mut cur: Vec<Option<V2>> = pts.iter().copied().map(Some).collect();
    let mut guess_map = *prior;
    for w in chain.windows(2) {
        let idx: Vec<usize> = (0..cur.len()).filter(|&i| cur[i].is_some()).collect();
        let from: Vec<V2> = idx.iter().filter_map(|&i| cur[i]).collect();
        let guess: Vec<V2> = from.iter().map(|p| apply(&guess_map, p)).collect();
        let mut to = track(w[0], w[1], &from, &guess);
        let kept = to.iter().flatten().count();
        if kept * 2 < from.len() && guess_map != IDENTITY {
            let retry = track(w[0], w[1], &from, &from);
            if retry.iter().flatten().count() > kept {
                to = retry;
            }
        }
        let (a, b) = matched(&from, &to);
        guess_map = robust_similarity(&a, &b, 6.0).map_or(IDENTITY, |s| s.0);
        for (&i, t) in idx.iter().zip(to) {
            cur[i] = t;
        }
    }
    let (a, b) = matched(pts, &cur);
    let size = chain[0].size();
    let side = size.0.max(size.1) as f64;
    let Some((step, _)) = robust_similarity(&a, &b, 0.02 * side) else {
        return Link { moved: vec![None; pts.len()], step: IDENTITY, survival: 0.0, count: 0 };
    };
    // Parallax spreads points around the dominant motion; chance matches scatter far wider.
    let mut res: Vec<f64> = a.iter().zip(&b).map(|(u, v)| dist2(&apply(&step, u), v)).collect();
    let gate = (6.0 * quantile(&mut res.clone(), 0.5)).max(0.04 * side);
    let mut it = res.drain(..);
    for c in cur.iter_mut() {
        if c.is_some() && it.next().is_some_and(|r| r > gate) {
            *c = None;
        }
    }
    let count = cur.iter().flatten().count();
    // Points carried out of frame say nothing about continuity.
    let expected = pts
        .iter()
        .zip(&cur)
        .filter(|(p, c)| {
            let q = apply(&step, p);
            c.is_some()
                || (q[0] > 8.0 && q[1] > 8.0 && q[0] < size.0 as f64 - 8.0 && q[1] < size.1 as f64 - 8.0)
        })
        .count();
    Link { moved: cur, step, survival: count as f64 / expected.max(1) as f64, count }
}

fn matched(from: &[V2], to: &[Option<V2>]) -> (Vec<V2>, Vec<V2>) {
    from.iter().zip(to).filter_map(|(a, b)| b.map(|b| (*a, b))).unzip()
}

/// Wide-baseline rescue: match descriptors when flow tracking fails.
fn link_by_features(
    a: &AnalysisFrame,
    b: &AnalysisFrame,
    pa: &Pyramid,
    pb: &Pyramid,
    pts: &[V2],
    ignore: &[Region],
) -> Option<Link> {
    let ka = crate::features::detect(&a.gray(), None, 800);
    let kb = crate::features::detect(&b.gray(), None, 800);
    let flat =
        |k: &[crate::auto_types::Keypoint]| -> Vec<f32> { k.iter().flat_map(|k| k.descriptor).collect() };
    let m = crate::features::mutual_ratio_matches(&flat(&ka), &flat(&kb), 0.8);
    if m.len() < 20 {
        return None;
    }
    let pos = |k: &crate::auto_types::Keypoint| [k.x as f64, k.y as f64];
    let (p, q): (Vec<V2>, Vec<V2>) = m
        .iter()
        .map(|c| (pos(&ka[c[0] as usize]), pos(&kb[c[1] as usize])))
        .filter(|(u, v)| !ignored(ignore, u) && !ignored(ignore, v))
        .unzip();
    let side = a.w.max(a.h) as f64;
    let (h, keep) = robust_similarity(&p, &q, 0.03 * side)?;
    let inliers = keep.iter().filter(|&&k| k).count();
    if inliers < 20 || inliers * 3 < p.len() {
        return None;
    }
    let l = link(&[pa, pb], pts, &h);
    if l.holds() {
        return Some(l);
    }
    // Carry each track with its nearest verified match.
    let good: Vec<(V2, V2)> = (0..p.len()).filter(|&i| keep[i]).map(|i| (p[i], q[i])).collect();
    let moved: Vec<Option<V2>> = pts
        .iter()
        .map(|u| {
            let (g, d) = good.iter().map(|g| (g, dist2(&g.0, u))).min_by(|x, y| x.1.total_cmp(&y.1))?;
            (d < 0.05 * side).then(|| [u[0] + g.1[0] - g.0[0], u[1] + g.1[1] - g.0[1]])
        })
        .collect();
    let count = moved.iter().flatten().count();
    Some(Link { moved, step: h, survival: 1.0, count })
}

/// Supplies extra rasters between frames `k-1` and `k`, in time order.
pub(super) type Bridge<'a> = &'a mut dyn FnMut(usize) -> Vec<AnalysisFrame>;

pub(super) struct Segment {
    pub start: usize,
    pub tracks: Tracks,
}

/// Split `frames` into continuous shots and track each.
pub(super) fn segment(frames: &[&AnalysisFrame], ignore: &[Region], bridge: Bridge) -> Vec<Segment> {
    let mut out: Vec<Segment> = vec![];
    let Some(first) = frames.first() else { return out };
    let mut prev = Pyramid::new(first);
    let mut cur = Segment { start: 0, tracks: Tracks::default() };
    cur.tracks.begin(&prev, ignore);
    let mut prior = IDENTITY;
    for k in 1..frames.len() {
        let next = Pyramid::new(frames[k]);
        let same = (frames[k].w, frames[k].h) == (frames[k - 1].w, frames[k - 1].h);
        let pts = cur.tracks.positions(cur.tracks.len() - 1);
        let mut joined = None;
        if same && pts.len() >= MIN_LINK {
            let mut l = link(&[&prev, &next], &pts, &prior);
            if !l.holds() {
                let extra: Vec<Pyramid> = bridge(k)
                    .iter()
                    .filter(|f| f.valid() && (f.w, f.h) == prev.size())
                    .map(Pyramid::new)
                    .collect();
                if !extra.is_empty() {
                    let chain: Vec<&Pyramid> = std::iter::once(&prev).chain(&extra).chain([&next]).collect();
                    l = link(&chain, &pts, &IDENTITY);
                }
            }
            if l.holds() {
                joined = Some(l);
            } else {
                joined = link_by_features(frames[k - 1], frames[k], &prev, &next, &pts, ignore);
            }
        } else if same && flat_continuation(frames[k - 1], frames[k]) {
            joined = Some(Link { moved: vec![None; pts.len()], step: IDENTITY, survival: 1.0, count: 0 });
        }
        match joined {
            Some(l) => {
                prior = l.step;
                cur.tracks.extend(l.moved, l.step);
                cur.tracks.top_up(&next);
            }
            None => {
                let mut fresh = Segment { start: k, tracks: Tracks::default() };
                fresh.tracks.begin(&next, ignore);
                out.push(std::mem::replace(&mut cur, fresh));
                prior = IDENTITY;
            }
        }
        prev = next;
    }
    out.push(cur);
    out
}

/// Textureless frames give no tracks, so judge them by appearance alone.
fn flat_continuation(a: &AnalysisFrame, b: &AnalysisFrame) -> bool {
    let diff: u64 = a.luma.iter().zip(&b.luma).map(|(&x, &y)| x.abs_diff(y) as u64).sum();
    (diff as f64) / (a.luma.len().max(1) as f64) < 12.0
}
