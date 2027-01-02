//! Follow a target region through one shot.

use super::geometry::{apply, quantile, robust_similarity};
use super::motion::{inside, Region};
use super::tracks::Tracks;
use crate::geom::{dist2, V2};

/// Share of the region that must stay in frame for the target to count as visible.
const MIN_VISIBLE: f64 = 0.5;

/// The target's region in every frame of the shot where it is visible.
pub(super) struct Followed {
    pub regions: Vec<Option<Region>>,
    /// Contiguous visible span `[first, last]` around the frame it was given in.
    pub span: (usize, usize),
}

fn visible(r: &Region, size: (usize, usize)) -> f64 {
    let w = (r[2].min(size.0 as f64) - r[0].max(0.0)).max(0.0);
    let h = (r[3].min(size.1 as f64) - r[1].max(0.0)).max(0.0);
    w * h / ((r[2] - r[0]) * (r[3] - r[1])).max(1e-9)
}

/// Share of the target area seen in region `a` that is still seen in region `b`.
pub(super) fn overlap(a: &Region, b: &Region, size: (usize, usize)) -> f64 {
    let seen = |r: &Region| -> Region {
        let (w, h) = ((r[2] - r[0]).max(1e-9), (r[3] - r[1]).max(1e-9));
        let u = |x: f64| ((x - r[0]) / w).clamp(0.0, 1.0);
        let v = |y: f64| ((y - r[1]) / h).clamp(0.0, 1.0);
        [u(0.0), v(0.0), u(size.0 as f64), v(size.1 as f64)]
    };
    let area = |r: &Region| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let (p, q) = (seen(a), seen(b));
    let both = [p[0].max(q[0]), p[1].max(q[1]), p[2].min(q[2]), p[3].min(q[3])];
    if area(&p) > 0.0 {
        (area(&both) / area(&p)).min(1.0)
    } else {
        0.0
    }
}

fn grown(r: &Region, k: f64) -> Region {
    let (dx, dy) = ((r[2] - r[0]) * k, (r[3] - r[1]) * k);
    [r[0] - dx, r[1] - dy, r[2] + dx, r[3] + dy]
}

/// Carry a region from frame `i` to its neighbour `j`.
fn carry(t: &Tracks, r: &Region, i: usize, j: usize, side: f64) -> Region {
    let (p, q, _) = t.pairs(i, j);
    let pick = |area: Option<Region>| -> (Vec<V2>, Vec<V2>) {
        p.iter().zip(&q).filter(|(v, _)| area.is_none_or(|a| inside(&a, v))).map(|(a, b)| (*a, *b)).unzip()
    };
    let (mut a, mut b) = pick(Some(*r));
    if a.len() < 8 {
        (a, b) = pick(Some(grown(r, 0.5)));
    }
    if a.len() < 8 {
        (a, b) = (p, q);
    }
    let c = [(r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0];
    let (mut hw, mut hh) = ((r[2] - r[0]) / 2.0, (r[3] - r[1]) / 2.0);
    let moved = if let Some((h, _)) = robust_similarity(&a, &b, (0.01 * side).max(2.0)) {
        let s = h[0].hypot(h[3]).clamp(0.8, 1.25);
        hw *= s;
        hh *= s;
        apply(&h, &c)
    } else if !a.is_empty() {
        let mut dx: Vec<f64> = a.iter().zip(&b).map(|(u, v)| v[0] - u[0]).collect();
        let mut dy: Vec<f64> = a.iter().zip(&b).map(|(u, v)| v[1] - u[1]).collect();
        [c[0] + quantile(&mut dx, 0.5), c[1] + quantile(&mut dy, 0.5)]
    } else {
        c
    };
    if dist2(&moved, &c) > 0.5 * side {
        return *r;
    }
    [moved[0] - hw, moved[1] - hh, moved[0] + hw, moved[1] + hh]
}

pub(super) fn follow(t: &Tracks, at: usize, region: Region, size: (usize, usize)) -> Followed {
    let n = t.len();
    let side = size.0.max(size.1) as f64;
    let mut regions = vec![None; n];
    regions[at] = Some(region);
    let (mut first, mut last) = (at, at);
    let mut r = region;
    for (k, slot) in regions.iter_mut().enumerate().skip(at + 1) {
        r = carry(t, &r, k - 1, k, side);
        if visible(&r, size) < MIN_VISIBLE {
            break;
        }
        *slot = Some(r);
        last = k;
    }
    r = region;
    for k in (0..at).rev() {
        r = carry(t, &r, k + 1, k, side);
        if visible(&r, size) < MIN_VISIBLE {
            break;
        }
        regions[k] = Some(r);
        first = k;
    }
    Followed { regions, span: (first, last) }
}
