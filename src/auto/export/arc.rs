//! The angle cameras sweep around what they look at. Each camera proposes a
//! target on its optical axis at the median depth of the structure in the
//! middle of its frame. The arc is the median, over those targets, of the
//! angle all cameras span about one, so rotation alone sweeps nothing.
use super::document::{Camera, Lens, Track};
use crate::auto_types::qxyzw_to_rot_c2w;
use crate::geom::{add, dot, norm, sub, unit, RAD, V3};
use std::collections::HashMap;

const MIN_POINTS: usize = 10;
const MAX_TARGETS: usize = 40;
const MAX_CAMERAS: usize = 120;
const MAX_POINTS: usize = 6000;
/// Cameras of one track compared when measuring its parallax.
const MAX_RAYS: usize = 24;

/// At most `max` evenly spaced items, keeping both ends.
fn thin<T: Copy>(items: &[T], max: usize) -> Vec<T> {
    if items.len() <= max {
        return items.to_vec();
    }
    (0..max).map(|i| items[(i * (items.len() - 1) + (max - 1) / 2) / (max - 1)]).collect()
}

/// Index of the nearest sample to quantile `q` of `n` sorted values.
fn rank(n: usize, q: f64) -> usize {
    (q * n.saturating_sub(1) as f64).round() as usize
}

fn quantile(mut v: Vec<f64>, q: f64) -> Option<f64> {
    let k = rank(v.len(), q);
    (!v.is_empty()).then(|| *v.select_nth_unstable_by(k, f64::total_cmp).1)
}

/// Largest angle in degrees between the directions from `target` to `centers`.
fn sweep_deg(centers: &[V3], target: &V3) -> f64 {
    let dirs: Vec<V3> =
        centers.iter().map(|c| sub(c, target)).filter(|d| norm(d) > 0.0).map(|d| unit(&d)).collect();
    let mut least = 1.0f64;
    for (i, a) in dirs.iter().enumerate() {
        for b in &dirs[i + 1..] {
            least = least.min(dot(a, b));
        }
    }
    least.clamp(-1.0, 1.0).acos() * RAD
}

struct View {
    center: V3,
    axes: [V3; 3],
    half: [f64; 2],
}

impl View {
    fn new(c: &Camera, l: &Lens) -> Self {
        let m = qxyzw_to_rot_c2w(&c.quat);
        Self {
            center: c.center,
            axes: std::array::from_fn(|k| [m[k], m[3 + k], m[6 + k]]),
            half: [0.5 * l.width as f64 / l.fx, 0.5 * l.height as f64 / l.fy],
        }
    }

    fn target(&self, points: &[V3]) -> Option<V3> {
        let (mut middle, mut seen) = (Vec::new(), Vec::new());
        for p in points {
            let d = sub(p, &self.center);
            let z = dot(&self.axes[2], &d);
            if z <= 0.0 {
                continue;
            }
            let off = |k: usize| (dot(&self.axes[k], &d) / (z * self.half[k])).abs();
            let reach = off(0).max(off(1));
            if reach <= 1.0 {
                seen.push(z);
            }
            if reach <= 0.5 {
                middle.push(z);
            }
        }
        let pool = if middle.len() >= MIN_POINTS { middle } else { seen };
        if pool.len() < MIN_POINTS {
            return None;
        }
        Some(add(&self.center, &self.axes[2], quantile(pool, 0.5)?))
    }
}

/// Arc in degrees and the target it was measured about.
pub(super) fn measure(cameras: &[Camera], lenses: &[Lens], tracks: &[Track]) -> Option<(f64, V3)> {
    if cameras.len() < 2 {
        return None;
    }
    let lenses: HashMap<&str, &Lens> = lenses.iter().map(|l| (l.id.as_str(), l)).collect();
    let centers = thin(&cameras.iter().map(|c| c.center).collect::<Vec<_>>(), MAX_CAMERAS);
    let points = thin(&tracks.iter().map(|t| t.at).collect::<Vec<_>>(), MAX_POINTS);
    let mut found: Vec<(f64, V3)> = thin(&cameras.iter().collect::<Vec<_>>(), MAX_TARGETS)
        .into_iter()
        .filter_map(|c| {
            let target = View::new(c, lenses.get(c.lens.as_str())?).target(&points)?;
            Some((sweep_deg(&centers, &target), target))
        })
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found.get(rank(found.len(), 0.5)).copied()
}

/// 90th percentile of the widest angle between the rays of each track.
pub(super) fn parallax_deg(cameras: &[Camera], tracks: &[Track]) -> Option<f64> {
    let at: HashMap<&str, V3> = cameras.iter().map(|c| (c.frame.as_str(), c.center)).collect();
    let angles: Vec<f64> = thin(&tracks.iter().collect::<Vec<_>>(), MAX_POINTS)
        .into_iter()
        .filter_map(|t| {
            let centers: Vec<V3> = t.seen.iter().filter_map(|s| at.get(s.frame.as_str()).copied()).collect();
            (centers.len() >= 2).then(|| sweep_deg(&thin(&centers, MAX_RAYS), &t.at))
        })
        .collect();
    quantile(angles, 0.9)
}
