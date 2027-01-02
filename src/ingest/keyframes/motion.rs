//! Parallax and overlap between any two frames of one shot.

use super::geometry::{angle_at, quantile, two_view, Lens};
use super::solve::{median_point, reconstruct, Chunk};
use super::tracks::Tracks;
use crate::geom::{V2, V3};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocalSource {
    Supplied,
    Estimated,
    Assumed,
}

impl FocalSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supplied => "supplied",
            Self::Estimated => "estimated",
            Self::Assumed => "assumed",
        }
    }
}

/// What changed between two frames.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Change {
    /// Share of the earlier frame's tracked content still seen in the later one.
    pub overlap: f64,
    /// Median parallax angle, radians.
    pub parallax: f64,
}

/// Region of interest in one frame, `[x0, y0, x1, y1]` in analysis pixels.
pub(super) type Region = [f64; 4];

pub(super) fn inside(r: &Region, p: &V2) -> bool {
    p[0] >= r[0] && p[1] >= r[1] && p[0] <= r[2] && p[1] <= r[3]
}

/// Fewest shared points that give a usable median.
const MIN_SHARED: usize = 6;

pub(super) struct Motion<'a> {
    pub tracks: &'a Tracks,
    pub lens: Lens,
    pub source: FocalSource,
    chunks: Vec<Chunk>,
    seed: Option<V3>,
    cache: HashMap<(usize, usize), Vec<Option<f64>>>,
}

impl<'a> Motion<'a> {
    pub(super) fn new(tracks: &'a Tracks, size: (usize, usize), focal: Option<f64>) -> Self {
        let prior = 1.2 * size.0.max(size.1) as f64;
        let (chunks, f, source) = match (reconstruct(tracks, size, focal, prior), focal) {
            (Some(r), Some(f)) => (r.chunks, f, FocalSource::Supplied),
            (Some(r), None) => (r.chunks, r.focal, FocalSource::Estimated),
            (None, Some(f)) => (vec![], f, FocalSource::Supplied),
            (None, None) => (vec![], prior, FocalSource::Assumed),
        };
        Self { tracks, lens: Lens::centred(f, size), source, chunks, seed: None, cache: HashMap::new() }
    }

    pub(super) fn solved(&self) -> bool {
        !self.chunks.is_empty()
    }

    fn chunk(&self, i: usize, j: usize) -> Option<&Chunk> {
        self.chunks.iter().find(|c| c.covers(i, j))
    }

    /// Parallax per shared point, in radians.
    fn angles(&mut self, i: usize, j: usize, p: &[V2], q: &[V2], ids: &[usize]) -> Vec<Option<f64>> {
        if let Some(c) = self.chunk(i, j) {
            let (a, b) = (c.centre(i), c.centre(j));
            return ids.iter().map(|&t| c.point(t).map(|x| angle_at(&a, &b, &x))).collect();
        }
        if let Some(hit) = self.cache.get(&(i, j)) {
            return hit.clone();
        }
        let out = two_view(p, q, &self.lens, &mut self.seed);
        self.cache.insert((i, j), out.clone());
        out
    }

    /// Median parallax over the points of frame `i` inside `focus`.
    fn parallax(&mut self, i: usize, j: usize, focus: Option<&Region>) -> f64 {
        let (p, q, ids) = self.tracks.pairs(i, j);
        if p.len() < MIN_SHARED {
            return self.focal_parallax(i, j, focus).unwrap_or(0.0);
        }
        let angles = self.angles(i, j, &p, &q, &ids);
        let mut a: Vec<f64> = angles
            .iter()
            .zip(&p)
            .filter(|(_, v)| focus.is_none_or(|r| inside(r, v)))
            .filter_map(|(a, _)| *a)
            .collect();
        if a.len() >= if focus.is_some() { 3 } else { MIN_SHARED } {
            return quantile(&mut a, 0.5);
        }
        if let Some(v) = self.focal_parallax(i, j, focus) {
            return v;
        }
        if focus.is_some() {
            let mut all: Vec<f64> = angles.into_iter().flatten().collect();
            return quantile(&mut all, 0.5);
        }
        0.0
    }

    fn focus_point(&self, c: &Chunk, k: usize, focus: Option<&Region>) -> Option<V3> {
        let pts: Vec<V3> = self.tracks.alive[k]
            .iter()
            .filter(|&&t| focus.is_none_or(|r| self.tracks.list[t].at(k).is_some_and(|p| inside(r, &p))))
            .filter_map(|&t| c.point(t))
            .collect();
        if pts.len() < 3 {
            return None;
        }
        median_point(&pts)
    }

    /// Parallax at the middle of what frame `i` sees, summed across chunks.
    /// Two-view fits cover stretches that no chunk solved.
    fn focal_parallax(&mut self, i: usize, j: usize, focus: Option<&Region>) -> Option<f64> {
        if self.chunks.is_empty() {
            return None;
        }
        let (mut at, mut sum) = (i, 0.0);
        let mut region = focus;
        while at < j {
            let c = self.chunks.iter().filter(|c| c.first <= at && c.last > at).max_by_key(|c| c.last);
            let Some(c) = c else {
                let end = self.next_chunk(at, j);
                sum += self.two_view_parallax(at, end, region);
                at = end;
                region = None;
                continue;
            };
            let end = j.min(c.last);
            let x = self.focus_point(c, at, region).or_else(|| self.focus_point(c, at, None))?;
            sum += angle_at(&c.centre(at), &c.centre(end), &x);
            at = end;
            region = None;
        }
        Some(sum)
    }

    fn next_chunk(&self, at: usize, limit: usize) -> usize {
        self.chunks.iter().map(|c| c.first).filter(|&f| f > at).min().unwrap_or(limit).min(limit)
    }

    fn two_view_parallax(&mut self, i: usize, j: usize, focus: Option<&Region>) -> f64 {
        let (p, q, ids) = self.tracks.pairs(i, j);
        if p.len() < MIN_SHARED {
            return 0.0;
        }
        let angles = self.angles(i, j, &p, &q, &ids);
        let mut a: Vec<f64> = angles
            .iter()
            .zip(&p)
            .filter(|(_, v)| focus.is_none_or(|r| inside(r, v)))
            .filter_map(|(a, _)| *a)
            .collect();
        if a.len() < 3 {
            a = angles.into_iter().flatten().collect();
        }
        quantile(&mut a, 0.5)
    }

    pub(super) fn change(&mut self, i: usize, j: usize, focus: Option<&Region>) -> Change {
        if i == j {
            return Change { overlap: 1.0, parallax: 0.0 };
        }
        let (mut total, mut kept) = (0usize, 0usize);
        for &t in &self.tracks.alive[i] {
            let tr = &self.tracks.list[t];
            let Some(p) = tr.at(i) else { continue };
            if focus.is_some_and(|r| !inside(r, &p)) {
                continue;
            }
            // A corner that dies on its first step was never trackable.
            if tr.start == i && tr.pts.len() == 1 {
                continue;
            }
            total += 1;
            kept += usize::from(tr.at(j).is_some());
        }
        if total < MIN_SHARED {
            return match focus {
                Some(_) => self.change(i, j, None),
                None => Change { overlap: 1.0, parallax: self.focal_parallax(i, j, None).unwrap_or(0.0) },
            };
        }
        Change { overlap: kept as f64 / total as f64, parallax: self.parallax(i, j, focus) }
    }

    /// Angle swept around what the frames see, radians. `regions` gives the focus per frame.
    /// Each stretch of the path counts its net sweep, so moving back and forth adds nothing.
    pub(super) fn arc(&mut self, keys: &[usize], regions: &dyn Fn(usize) -> Option<Region>) -> f64 {
        let (Some(&a), Some(&b)) = (keys.first(), keys.last()) else { return 0.0 };
        if self.chunks.is_empty() {
            return keys.windows(2).map(|w| self.parallax(w[0], w[1], regions(w[0]).as_ref())).sum::<f64>()
                + 0.0;
        }
        let (mut at, mut total) = (a, 0.0);
        while at < b {
            let Some(c) = self.chunks.iter().filter(|c| c.first <= at && c.last > at).max_by_key(|c| c.last)
            else {
                let end = self.next_chunk(at, b);
                let mut from = at;
                for to in keys.iter().copied().filter(|&k| k > at && k < end).chain([end]) {
                    total += self.two_view_parallax(from, to, regions(from).as_ref());
                    from = to;
                }
                at = end;
                continue;
            };
            let end = b.min(c.last);
            let mut path = vec![at];
            path.extend(keys.iter().copied().filter(|&k| k > at && k < end));
            path.push(end);
            let mut from = 0;
            while from + 1 < path.len() {
                let mid = path[from + 1];
                let Some(x) = self
                    .focus_point(c, mid, regions(mid).as_ref())
                    .or_else(|| self.focus_point(c, mid, None))
                else {
                    break;
                };
                let sweep = |k: usize| angle_at(&c.centre(path[from]), &c.centre(path[k]), &x);
                // Close a stretch before it can fold back past a half turn.
                let mut to = from + 1;
                let mut widest = sweep(to);
                while to + 1 < path.len() && widest < 90f64.to_radians() {
                    to += 1;
                    widest = widest.max(sweep(to));
                }
                total += widest;
                from = to;
            }
            at = end;
        }
        total
    }
}
