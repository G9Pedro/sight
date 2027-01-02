//! Choose the views that see the region, and how finely to sample them.

use super::anchor::Resolved;
use super::region::Region;
use super::{percentile, Camera};
use crate::auto_types::Track3D;
use crate::error::{Error, Result};
use crate::geom::{dot, norm, row, sub, unit, V3};
use std::collections::HashMap;

/// Share of the region a view must hold.
const MIN_COVERAGE: f64 = 0.3;
/// Views this many times coarser than the sharpest add little and cost a slot.
const MAX_COARSENING: f64 = 2.5;
/// Tracks in the region before their absence says a view is occluded.
const EVIDENCE_TRACKS: usize = 30;
const MIN_EVIDENCE: f64 = 0.1;
/// Fusion asks for three agreeing peers once four are available.
const COMFORTABLE: usize = 5;
const MAX_SAMPLES: usize = 256;

pub(super) struct Candidate<'a> {
    pub camera: &'a Camera<'a>,
    /// Camera depth of the region's content.
    pub depth: f64,
    /// Model units per decoded pixel at that depth.
    pub pitch: f64,
    /// Undistorted pixel rectangle [left, top, right, bottom] around the region.
    pub crop: [f64; 4],
    coverage: f64,
    evidence: usize,
    direction: V3,
    score: f64,
    picked: bool,
}

/// Points that stand for the region's content when judging overlap.
pub(super) fn samples(region: &Region, tracks: &[&Track3D]) -> Vec<V3> {
    if tracks.len() >= EVIDENCE_TRACKS {
        let n = tracks.len().min(MAX_SAMPLES);
        (0..n).map(|i| tracks[i * tracks.len() / n].xyz).collect()
    } else {
        region.lattice(6)
    }
}

/// Rectangle around the part of the region in front of the camera.
fn crop(camera: &Camera, region: &Region, near: f64) -> Option<[f64; 4]> {
    let corners: Vec<V3> = region.outline().iter().map(|p| camera.pose.to_camera(p)).collect();
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut include = |c: V3| {
        let u = camera.pose.cx + camera.pose.focal * c[0] / c[2];
        let v = camera.pose.cy + camera.pose.focal * c[1] / c[2];
        b = [b[0].min(u), b[1].min(v), b[2].max(u), b[3].max(v)];
    };
    for &(i, j) in &region.outline_edges() {
        let (p, q) = (corners[i], corners[j]);
        if p[2] >= near {
            include(p);
        }
        if q[2] >= near {
            include(q);
        }
        if (p[2] >= near) != (q[2] >= near) {
            let t = (near - p[2]) / (q[2] - p[2]);
            include([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), near]);
        }
    }
    let f = camera.frame;
    let c = [b[0].max(f[0]), b[1].max(f[1]), b[2].min(f[2]), b[3].min(f[3])];
    (c[2] > c[0] && c[3] > c[1]).then_some(c)
}

fn assess<'a>(
    camera: &'a Camera<'a>,
    resolved: &Resolved,
    samples: &[V3],
    evidence: usize,
) -> Option<Candidate<'a>> {
    let region = &resolved.region;
    let mut depths: Vec<f64> = samples.iter().filter_map(|p| camera.sees(p)).collect();
    let coverage = depths.len() as f64 / samples.len().max(1) as f64;
    let depth = percentile(&mut depths, 0.5)?;
    let crop = crop(camera, region, near_plane(depth))?;
    Some(Candidate {
        camera,
        depth,
        pitch: depth / camera.pose.focal,
        crop,
        coverage,
        evidence,
        direction: unit(&sub(&camera.center, &region.center)),
        score: 0.0,
        picked: resolved.picked.contains(&camera.pose.frame_idx),
    })
}

/// Whether a camera stands far enough outside the region for the direction
/// to its centre to describe the viewpoint.
pub(super) fn outside(center: &V3, region: &Region) -> bool {
    norm(&sub(center, &region.center)) > 2.0 * region.extent()
}

/// Nearest depth searched when the camera stands inside the region.
pub(super) fn near_plane(depth: f64) -> f64 {
    0.2 * depth
}

fn evidence_per_frame(tracks: &[&Track3D]) -> HashMap<usize, usize> {
    let mut counts = HashMap::new();
    for t in tracks {
        for &(frame, _) in &t.obs {
            *counts.entry(frame).or_insert(0) += 1;
        }
    }
    counts
}

/// Keep the views passing `keep`, unless that would starve fusion.
fn narrow<'a>(views: Vec<Candidate<'a>>, keep: impl Fn(&Candidate) -> bool) -> Vec<Candidate<'a>> {
    let (mut kept, mut dropped): (Vec<_>, Vec<_>) = views.into_iter().partition(|v| v.picked || keep(v));
    if kept.len() < COMFORTABLE {
        dropped.sort_by(|a, b| b.score.total_cmp(&a.score));
        kept.extend(dropped.into_iter().take(COMFORTABLE - kept.len()));
    }
    kept
}

fn stat(views: &[Candidate], q: f64, f: impl Fn(&Candidate) -> f64) -> f64 {
    percentile(&mut views.iter().map(f).collect::<Vec<_>>(), q).unwrap_or(0.0)
}

/// Views worth reconstructing, in capture order, and how many saw any of the region.
pub(super) fn select<'a>(
    cameras: &'a [Camera<'a>],
    resolved: &Resolved,
    tracks: &[&Track3D],
    samples: &[V3],
    limit: usize,
) -> Result<(Vec<Candidate<'a>>, usize)> {
    let counts = evidence_per_frame(tracks);
    let mut views: Vec<Candidate> = cameras
        .iter()
        .filter_map(|c| assess(c, resolved, samples, counts.get(&c.pose.frame_idx).copied().unwrap_or(0)))
        .collect();
    let offered = views.len();
    if offered < 2 {
        return Err(Error::Geometry(format!(
            "roi: {offered} of {} registered views see the region; dense matching needs at least two",
            cameras.len()
        )));
    }

    let floor = MIN_COVERAGE.min(0.6 * stat(&views, 1.0, |v| v.coverage));
    views.retain(|v| v.picked || v.coverage >= floor);

    let sharpest = stat(&views, 0.1, |v| v.pitch);
    for v in &mut views {
        v.score = v.coverage * (sharpest / v.pitch).min(1.0);
    }
    let mut views = narrow(views, |v| v.pitch <= MAX_COARSENING * sharpest);

    // A view can face the region through a building. Sparse tracks inside the
    // region that this view never observed are the evidence for that.
    let typical = stat(&views, 0.9, |v| v.evidence as f64);
    if tracks.len() >= EVIDENCE_TRACKS && typical >= 10.0 {
        for v in &mut views {
            v.score *= 0.25 + 0.75 * (v.evidence as f64 / typical).min(1.0);
        }
        views = narrow(views, |v| v.evidence as f64 >= MIN_EVIDENCE * typical);
    }

    if views.len() < 2 {
        return Err(Error::Geometry("roi: fewer than two views see enough of the region".into()));
    }
    if !views.iter().all(|v| outside(&v.camera.center, &resolved.region)) {
        for v in &mut views {
            v.direction = sub(&[0.0; 3], &row(&v.camera.pose.r_w2c, 2));
        }
    }
    let mut views = spread(views, limit);
    views.sort_by_key(|v| v.camera.pose.frame_idx);
    Ok((views, offered))
}

/// Greedy choice that trades each view's quality against new directions.
fn spread(mut views: Vec<Candidate<'_>>, limit: usize) -> Vec<Candidate<'_>> {
    if views.len() <= limit {
        return views;
    }
    let mut gap = vec![std::f64::consts::PI; views.len()];
    let mut chosen = Vec::with_capacity(limit);
    while chosen.len() < limit {
        let merit = |i: usize| {
            let v: &Candidate = &views[i];
            let bonus = if v.picked { 1e3 } else { 0.0 };
            bonus + v.score * gap[i]
        };
        let Some(best) = (0..views.len()).max_by(|&a, &b| merit(a).total_cmp(&merit(b)).then(b.cmp(&a)))
        else {
            break;
        };
        let v = views.remove(best);
        gap.remove(best);
        for (g, other) in gap.iter_mut().zip(&views) {
            *g = g.min(dot(&v.direction, &other.direction).clamp(-1.0, 1.0).acos());
        }
        chosen.push(v);
    }
    chosen
}

/// Working pixels of context kept around the region for matching patches.
const MARGIN_PX: f64 = 8.0;
/// Smallest long side of the coarsest level, so patches still fit.
const MIN_COARSE_PX: f64 = 96.0;
/// Smallest side of a crop left after clipping to a mask.
const MIN_CLIPPED_PX: f64 = 8.0;

fn long_side(c: &[f64; 4]) -> f64 {
    (c[2] - c[0]).max(c[3] - c[1])
}

impl Candidate<'_> {
    fn shrink(&self, spacing: f64) -> f64 {
        (spacing / self.pitch).max(1.0)
    }

    fn pixels(&self, spacing: f64) -> f64 {
        let s = self.shrink(spacing);
        ((self.crop[2] - self.crop[0]) / s + 2.0 * MARGIN_PX)
            * ((self.crop[3] - self.crop[1]) / s + 2.0 * MARGIN_PX)
    }

    /// Crop with context, clipped to `limit`, and the long side of each
    /// pyramid level that keeps `spacing` over that final crop.
    pub fn layout(&self, spacing: f64, limit: Option<[f64; 4]>) -> Option<([f64; 4], [usize; 3])> {
        let s = self.shrink(spacing);
        let (c, f, m) = (self.crop, self.camera.frame, MARGIN_PX * s);
        let mut crop = [
            (c[0] - m).max(f[0]).floor(),
            (c[1] - m).max(f[1]).floor(),
            (c[2] + m).min(f[2]).ceil(),
            (c[3] + m).min(f[3]).ceil(),
        ];
        if let Some(l) = limit {
            crop = [crop[0].max(l[0]), crop[1].max(l[1]), crop[2].min(l[2]), crop[3].min(l[3])];
            if crop[2] - crop[0] < MIN_CLIPPED_PX || crop[3] - crop[1] < MIN_CLIPPED_PX {
                return None;
            }
        }
        let fine = (long_side(&crop) / s).round().max(2.0);
        let level = |div: f64| (fine / div).max(MIN_COARSE_PX.min(fine)).round() as usize;
        Some((crop, [level(4.0), level(2.0), level(1.0)]))
    }
}

/// One working pitch for every view, so that matched patches share a scale.
/// Without a request, the typical crop gets the preset's resolution.
pub(super) fn spacing(views: &[Candidate], requested: Option<f64>, width: usize, budget: f64) -> f64 {
    let finest = stat(views, 0.0, |v| v.pitch);
    let mut g = match requested {
        Some(g) => g,
        None => stat(views, 0.5, |v| v.pitch * long_side(&v.crop)) / width as f64,
    }
    .max(finest);
    let total = |g: f64| views.iter().map(|v| v.pixels(g)).sum::<f64>();
    let used = total(g);
    if used > budget {
        // Pixel count falls with the square of the pitch once every view shrinks.
        g = g.max(stat(views, 0.5, |v| v.pitch)) * (used / budget).sqrt();
        while total(g) > budget {
            g *= 1.05;
        }
    }
    g
}
