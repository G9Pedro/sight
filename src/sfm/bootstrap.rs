//! Rank seed pairs, estimate a common focal length and compare reconstruction starts.

use super::{svd3, Recon, M3, V3};
use crate::auto_types::{IngestedPacket, MatchPair};
use crate::geom::{mul3, tr3};
use crate::scheduler::prelude::*;
use std::collections::HashMap;

pub(super) fn rank_init_pairs_masked(
    base: &Recon,
    matches: &[MatchPair],
    allowed: Option<&[bool]>,
    limit: usize,
) -> Vec<(usize, f64, M3, V3)> {
    let n = base.views.len();
    let eligible = |k: usize| -> bool {
        let m = &matches[k];
        if m.correspondences.len() < 20 {
            return false;
        }
        match allowed {
            Some(mask) => mask[m.i] && mask[m.j],
            None => true,
        }
    };
    let mut all: Vec<usize> = (0..matches.len()).filter(|&k| eligible(k)).collect();
    all.sort_by(|&a, &b| {
        matches[b].correspondences.len().cmp(&matches[a].correspondences.len()).then(a.cmp(&b))
    });
    let mut picked: Vec<usize> = vec![];
    let mut seen = vec![false; matches.len()];
    let mut per_frame = vec![0usize; n];
    for &k in &all {
        let m = &matches[k];
        if per_frame[m.i] < 4 || per_frame[m.j] < 4 {
            picked.push(k);
            seen[k] = true;
            per_frame[m.i] += 1;
            per_frame[m.j] += 1;
        }
    }
    for &k in &all {
        if picked.len() >= limit {
            break;
        }
        if !seen[k] {
            picked.push(k);
            seen[k] = true;
        }
    }
    picked.truncate(limit.max(60));
    let mut scored: Vec<(usize, f64, M3, V3)> = picked
        .par_iter()
        .filter_map(|&k| base.evaluate_pair(&matches[k]).map(|(s, r, t)| (k, s, r, t)))
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    scored
}

pub(super) fn self_calibrate_focal(packet: &IngestedPacket, matches: &[MatchPair]) -> Option<f64> {
    let f0 = packet.frames.first()?;
    let (w, h) = (f0.width as f64, f0.height as f64);
    let d = w.max(h);
    let (cx, cy) = ((w - 1.0) / 2.0, (h - 1.0) / 2.0);
    let fs: Vec<(M3, f64)> = matches
        .iter()
        .filter(|m| {
            m.correspondences.len() >= 40
                && packet.frames.get(m.i).is_some_and(|f| f.width == f0.width && f.height == f0.height)
        })
        .filter_map(|m| m.inlier_f.map(|f| (f, (m.correspondences.len() as f64).sqrt())))
        .collect();
    if fs.len() < 3 {
        return None;
    }
    let cost = |f: f64| -> f64 {
        let k = [f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0];
        let kt = tr3(&k);
        let mut costs: Vec<(f64, f64)> = fs
            .iter()
            .map(|(fm, w)| {
                let e = mul3(&mul3(&kt, fm), &k);
                let (_, s, _) = svd3(&e);
                let c = if s[0] > 1e-300 { (s[0] - s[1]) / (s[0] + s[1]) } else { 1.0 };
                (c, *w)
            })
            .collect();
        costs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let keep = (costs.len() * 3 / 4).max(1);
        costs[..keep].iter().map(|(c, w)| c * w).sum::<f64>() / costs[..keep].iter().map(|x| x.1).sum::<f64>()
    };
    let grid: Vec<f64> = (0..120).map(|i| d * 0.3 * (4.0f64 / 0.3).powf(i as f64 / 119.0)).collect();
    let vals: Vec<f64> = grid.par_iter().map(|&f| cost(f)).collect();
    let k = (0..grid.len())
        .min_by(|&a, &b| vals[a].partial_cmp(&vals[b]).unwrap_or(std::cmp::Ordering::Equal))?;
    let (mut lo, mut hi) = (grid[k.saturating_sub(1)], grid[(k + 1).min(grid.len() - 1)]);
    let g = 0.618_033_988_75;
    for _ in 0..40 {
        let a = hi - g * (hi - lo);
        let b = lo + g * (hi - lo);
        if cost(a) < cost(b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    let f = 0.5 * (lo + hi);
    (f.is_finite() && k > 0 && k + 1 < grid.len()).then_some(f)
}

fn diverse_pairs(
    base: &Recon,
    matches: &[MatchPair],
    pairs: &[(usize, f64, M3, V3)],
    tries: usize,
) -> Vec<(usize, f64, M3, V3)> {
    let mut out = vec![];
    let mut per_take: HashMap<(usize, usize), usize> = HashMap::new();
    for &p in pairs {
        if out.len() >= tries {
            break;
        }
        let m = &matches[p.0];
        let a = base.take_id[m.i];
        let b = base.take_id[m.j];
        let key = (a.min(b), a.max(b));
        let cnt = per_take.entry(key).or_default();
        if *cnt < 2 {
            *cnt += 1;
            out.push(p);
        }
    }
    for &p in pairs {
        if out.len() >= tries {
            break;
        }
        if !out.iter().any(|x| x.0 == p.0) {
            out.push(p);
        }
    }
    out
}

pub(super) fn attempt(
    base: &Recon,
    matches: &[MatchPair],
    pairs: &[(usize, f64, M3, V3)],
    max_views: usize,
    lens_free: bool,
    tries: usize,
    allowed: Option<&[bool]>,
) -> Option<(Recon, usize)> {
    let n = allowed.map_or(base.views.len(), |m| m.iter().filter(|&&a| a).count());
    let mut best: Option<(Recon, usize)> = None;
    let chosen = diverse_pairs(base, matches, pairs, tries);
    for (k, _, r, t) in chosen {
        let m = &matches[k];
        let mut rc = base.clone();
        if !rc.init_from(m.i, m.j, r, t) {
            continue;
        }
        rc.grow_masked(max_views, lens_free, 15, allowed);
        let reg = rc.registered();
        let jump = rc.max_take_jump_ratio();
        let better = match &best {
            None => true,
            Some((b, _)) => {
                let b_jump = b.max_take_jump_ratio();
                let cur_clean = jump <= 4.0;
                let b_clean = b_jump <= 4.0;
                if cur_clean != b_clean {
                    cur_clean
                } else if reg != b.registered() {
                    reg > b.registered()
                } else {
                    rc.inlier_score() > b.inlier_score()
                }
            }
        };
        if better {
            best = Some((rc, k));
        }
        if best.as_ref().is_some_and(|b| {
            b.0.registered() as f64 >= 0.85 * n.min(max_views) as f64 && b.0.max_take_jump_ratio() <= 4.0
        }) {
            break;
        }
    }
    best
}
