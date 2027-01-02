//! Depth ranges, view overlap and source selection for matching and fusion.

use super::{world_point, Source, View, MAX_SOURCES};
use crate::auto_types::{SparseModel, Track3D};
use crate::geom::{dot, mul3, mv3, norm, row, sub, tr3, unit, V3};
use std::collections::HashMap;
use std::f64::consts::PI;

fn foreground_depth(view: &View<'_>, views: &[View<'_>]) -> Option<f64> {
    let sight = |v: &View<'_>| {
        let level = &v.levels[0];
        let ray = level.ray((level.width - 1) as f32 * 0.5, (level.height - 1) as f32 * 0.5);
        mv3(&v.inverse, &ray.map(f64::from))
    };
    let a = sight(view);
    let aa = dot(&a, &a);
    let mut depths = Vec::new();
    for other in views {
        let b = sight(other);
        let bb = dot(&b, &b);
        let ab = dot(&a, &b);
        let determinant = aa * bb - ab * ab;
        if determinant < 0.015 * aa * bb {
            continue;
        }
        let delta = sub(&other.center, &view.center);
        let ad = dot(&a, &delta);
        let bd = dot(&b, &delta);
        let depth = (ad * bb - bd * ab) / determinant;
        let other_depth = (ad * ab - bd * aa) / determinant;
        if depth > 0.0 && other_depth > 0.0 {
            let gap = std::array::from_fn(|k| depth * a[k] - other_depth * b[k] - delta[k]);
            if norm(&gap) < 0.2 * depth.min(other_depth) {
                depths.push(depth);
            }
        }
    }
    depths.sort_unstable_by(f64::total_cmp);
    depths.get(depths.len() / 2).copied()
}

pub(super) fn depth_range(
    view: &View<'_>,
    views: &[View<'_>],
    model: &SparseModel,
    masked: bool,
) -> Option<([f32; 2], f32)> {
    let pose = view.pose;
    let mut seen = Vec::new();
    let mut visible = Vec::new();
    let level = &view.levels[0];
    for t in &model.tracks {
        let c = pose.to_camera(&t.xyz);
        if !(c[2] > 1e-8 && c[2].is_finite()) {
            continue;
        }
        let [u, v] = level.pixel(c.map(|v| v as f32));
        if !level.index(u.round(), v.round()).is_some_and(|i| level.valid[i] != 0) {
            continue;
        }
        if t.obs.iter().any(|&(i, _)| i == pose.frame_idx) {
            seen.push(c[2]);
        } else {
            visible.push(c[2]);
        }
    }
    if seen.len() < 6 {
        seen.extend(visible);
    }
    seen.sort_unstable_by(f64::total_cmp);
    if !seen.is_empty() {
        let last = seen.len() - 1;
        return Some((
            [(1.0 / (1.35 * seen[last * 98 / 100])) as f32, (1.0 / (0.7 * seen[last * 2 / 100])) as f32],
            (1.0 / seen[seen.len() / 2]) as f32,
        ));
    }
    if masked {
        if let Some(depth) = foreground_depth(view, views) {
            let radius =
                (0.85 * level.width.max(level.height) as f64 / f64::from(level.focal)).clamp(0.20, 0.69);
            return Some((
                [(1.0 / (depth * (1.0 + radius))) as f32, (1.0 / (depth * (1.0 - radius))) as f32],
                (1.0 / depth) as f32,
            ));
        }
    }
    let baseline = views
        .iter()
        .map(|v| norm(&sub(&v.center, &view.center)))
        .filter(|b| *b > 1e-8)
        .min_by(f64::total_cmp)?;
    Some(([(0.008 / baseline) as f32, (0.85 / baseline) as f32], (0.16 / baseline) as f32))
}

fn frustum_overlap(view: &View<'_>, other: &View<'_>, z: f64) -> (f64, f64) {
    let level = &view.levels[0];
    let destination = &other.levels[0];
    let mut valid = 0;
    let mut common = 0;
    let mut angles = 0.0;
    for y in 0..7 {
        for x in 0..7 {
            let u = (level.width - 1) * (2 * x + 1) / 14;
            let v = (level.height - 1) * (2 * y + 1) / 14;
            if level.valid[v * level.width + u] == 0 {
                continue;
            }
            valid += 1;
            let target = world_point(view, level.ray(u as f32, v as f32), z);
            let in_camera = other.pose.to_camera(&target);
            if in_camera[2] <= 0.0 {
                continue;
            }
            let [u, v] = destination.pixel(in_camera.map(|p| p as f32));
            if destination.index(u.round(), v.round()).is_some_and(|i| destination.valid[i] != 0) {
                let a = unit(&sub(&target, &view.center));
                let b = unit(&sub(&target, &other.center));
                common += 1;
                angles += dot(&a, &b).clamp(-1.0, 1.0).acos();
            }
        }
    }
    if common > 0 {
        (common as f64 / valid as f64, angles / common as f64)
    } else {
        (0.0, 0.0)
    }
}

fn make_source(views: &[View<'_>], index: usize, j: usize) -> Source {
    let view = &views[index];
    let other = views[j].pose;
    let delta = sub(&view.center, &views[j].center);
    let rotation = mul3(&other.r_w2c, &view.inverse);
    Source {
        index: j,
        rotation: rotation.map(|v| v as f32),
        inverse: tr3(&rotation).map(|v| v as f32),
        translation: mv3(&other.r_w2c, &delta).map(|v| v as f32),
    }
}

pub(super) fn neighbours(
    views: &[View<'_>],
    index: usize,
    inverse_depth: f32,
    shared: &[Vec<usize>],
) -> Vec<Source> {
    let view = &views[index];
    let z = 1.0 / inverse_depth as f64;
    let forward = row(&view.pose.r_w2c, 2);
    let target = std::array::from_fn(|k| view.center[k] + z * forward[k]);
    let mut candidates = Vec::new();
    for (j, other) in views.iter().enumerate() {
        let delta = sub(&view.center, &other.center);
        let baseline = norm(&delta);
        if index == j || baseline < z * 0.0005 {
            continue;
        }
        let (overlap, mut angle) = frustum_overlap(view, other, z);
        let tracks = shared[index][j];
        if overlap == 0.0 {
            if tracks == 0 {
                continue;
            }
            angle = dot(&forward, &unit(&sub(&target, &other.center))).clamp(-1.0, 1.0).acos();
        }
        candidates.push(candidate(view, other, j, angle, overlap, tracks));
    }
    select_sources(views, index, candidates, (0.76, 0.24))
}

fn candidate(
    view: &View<'_>,
    other: &View<'_>,
    j: usize,
    angle: f64,
    overlap: f64,
    tracks: usize,
) -> (f64, f64, usize) {
    let degrees = angle.to_degrees();
    let below = (5.0 - degrees).max(0.0);
    let above = (degrees - 40.0).max(0.0);
    let angle_weight = 1.0 / (1.0 + 0.05 * (degrees - 13.0).abs() + 0.24 * below + 0.18 * above);
    let merit = angle_weight * (0.08 + overlap).sqrt() * (1.0 + 0.22 * (tracks as f64).ln_1p());
    let rel = mv3(&view.pose.r_w2c, &sub(&other.center, &view.center));
    let az = rel[1].atan2(rel[0]);
    (merit, az, j)
}

fn holds(view: &View<'_>, p: &V3) -> bool {
    let c = view.pose.to_camera(p);
    let level = &view.levels[0];
    let [u, v] = level.pixel(c.map(|x| x as f32));
    c[2] > 0.0 && level.index(u.round(), v.round()).is_some_and(|i| level.valid[i] != 0)
}

/// Sources judged on points inside a region of interest.
pub(super) fn region_neighbours(
    views: &[View<'_>],
    index: usize,
    z: f64,
    samples: &[V3],
    shared: &[Vec<usize>],
) -> Vec<Source> {
    let view = &views[index];
    let own: Vec<&V3> = samples.iter().filter(|p| holds(view, p)).collect();
    let mut candidates = Vec::new();
    for (j, other) in views.iter().enumerate() {
        if index == j || norm(&sub(&view.center, &other.center)) < z * 0.0005 {
            continue;
        }
        let (mut common, mut angles) = (0usize, 0.0);
        for p in own.iter().filter(|p| holds(other, p)) {
            let a = unit(&sub(p, &view.center));
            let b = unit(&sub(p, &other.center));
            common += 1;
            angles += dot(&a, &b).clamp(-1.0, 1.0).acos();
        }
        if common > 0 {
            let overlap = common as f64 / own.len() as f64;
            candidates.push(candidate(view, other, j, angles / common as f64, overlap, shared[index][j]));
        }
    }
    select_sources(views, index, candidates, (0.76, 0.24))
}

/// Fusion peers that look at the region's centre from a compatible side.
pub(super) fn region_peers(views: &[View<'_>], index: usize, center: V3) -> Vec<Source> {
    let view = &views[index];
    let toward = unit(&sub(&center, &view.center));
    (0..views.len())
        .filter(|&j| {
            j != index
                && dot(&toward, &unit(&sub(&center, &views[j].center))) > 0.25
                && norm(&sub(&view.center, &views[j].center)) > 1e-7
        })
        .map(|j| make_source(views, index, j))
        .collect()
}

pub(super) fn specimen_neighbours(views: &[View<'_>], index: usize, hull_center: V3) -> Vec<Source> {
    let view = &views[index];
    let v_dir = unit(&sub(&view.center, &hull_center));
    let z = view.pose.to_camera(&hull_center)[2].max(1e-4);
    let mut candidates = Vec::new();
    for (j, other) in views.iter().enumerate() {
        if index == j {
            continue;
        }
        let delta = sub(&view.center, &other.center);
        let baseline = norm(&delta);
        if baseline < z * 0.02 {
            continue;
        }
        let o_dir = unit(&sub(&other.center, &hull_center));
        let deg = dot(&v_dir, &o_dir).clamp(-1.0, 1.0).acos().to_degrees();
        if !(4.0..=42.0).contains(&deg) {
            continue;
        }
        let (overlap, _) = frustum_overlap(view, other, z);
        if overlap < 0.15 {
            continue;
        }
        let below = (7.0 - deg).max(0.0);
        let above = (deg - 28.0).max(0.0);
        let angle_w = 1.0 / (1.0 + 0.05 * (deg - 14.0).abs() + 0.24 * below + 0.14 * above);
        let merit = angle_w * (0.1 + overlap).sqrt();
        let rel = mv3(&view.pose.r_w2c, &sub(&other.center, &view.center));
        let az = rel[1].atan2(rel[0]);
        candidates.push((merit, az, j));
    }
    select_sources(views, index, candidates, (0.55, 0.45))
}

/// Greedily balance photometric merit against angular coverage. Break ties
/// by frame index to keep the result independent of scheduling.
fn select_sources(
    views: &[View<'_>],
    index: usize,
    mut candidates: Vec<(f64, f64, usize)>,
    (base, diversity): (f64, f64),
) -> Vec<Source> {
    let mut picked: Vec<(f64, usize)> = Vec::new();
    while picked.len() < MAX_SOURCES {
        let Some(best_idx) = candidates
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                let score = |c: &(f64, f64, usize)| {
                    if picked.is_empty() {
                        return c.0;
                    }
                    let min_sep = picked
                        .iter()
                        .map(|p| {
                            let d = (c.1 - p.0).abs();
                            d.min(2.0 * PI - d)
                        })
                        .fold(PI, f64::min);
                    c.0 * (base + diversity * (min_sep / (PI / 3.0)).min(1.0))
                };
                score(a).total_cmp(&score(b)).then(b.2.cmp(&a.2))
            })
            .map(|(idx, _)| idx)
        else {
            break;
        };
        let (_, az, j) = candidates.swap_remove(best_idx);
        picked.push((az, j));
    }
    picked.into_iter().map(|(_, j)| make_source(views, index, j)).collect()
}

pub(super) fn fusion_peers(views: &[View<'_>], index: usize, hull_center: Option<V3>) -> Vec<Source> {
    let view = &views[index];
    if let Some(hc) = hull_center {
        let v_dir = unit(&sub(&view.center, &hc));
        let mut ranked: Vec<(f64, usize)> = views
            .iter()
            .enumerate()
            .filter_map(|(j, other)| {
                if j == index {
                    return None;
                }
                let o_dir = unit(&sub(&other.center, &hc));
                let deg = dot(&v_dir, &o_dir).clamp(-1.0, 1.0).acos().to_degrees();
                if !(3.0..=56.0).contains(&deg) {
                    return None;
                }
                Some((deg, j))
            })
            .collect();
        ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        ranked.into_iter().take(28).map(|(_, j)| make_source(views, index, j)).collect()
    } else {
        let v_fwd = row(&view.pose.r_w2c, 2);
        (0..views.len())
            .filter(|&j| {
                j != index
                    && dot(&v_fwd, &row(&views[j].pose.r_w2c, 2)) > 0.25
                    && norm(&sub(&view.center, &views[j].center)) > 1e-7
            })
            .map(|j| make_source(views, index, j))
            .collect()
    }
}

/// Number of tracks each pair of views observes in common.
pub(super) fn shared_tracks(views: &[View<'_>], model: &SparseModel) -> Vec<Vec<usize>> {
    count_shared(views, model.tracks.iter())
}

pub(super) fn count_shared<'t>(
    views: &[View<'_>],
    tracks: impl Iterator<Item = &'t Track3D>,
) -> Vec<Vec<usize>> {
    let by_frame: HashMap<_, _> = views.iter().enumerate().map(|(i, v)| (v.pose.frame_idx, i)).collect();
    let mut counts = vec![vec![0; views.len()]; views.len()];
    let mut members = Vec::new();
    for track in tracks {
        members.clear();
        members.extend(track.obs.iter().filter_map(|(frame, _)| by_frame.get(frame).copied()));
        members.sort_unstable();
        members.dedup();
        for (k, &i) in members.iter().enumerate() {
            for &j in &members[k + 1..] {
                counts[i][j] += 1;
                counts[j][i] += 1;
            }
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_types::CameraPose;
    use crate::dense::Level;
    use crate::image::Img;
    use std::sync::Arc;

    #[test]
    fn shared_tracks_count_views_past_the_32nd() {
        let poses: Vec<CameraPose> = (0..72)
            .map(|i| CameraPose {
                frame_idx: i + 5,
                r_w2c: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                t_w2c: [-(i as f64) * 0.1, 0., 0.],
                focal: 20.,
                cx: 8.,
                cy: 8.,
                registered: true,
                ..CameraPose::default()
            })
            .collect();
        let img = Arc::new(Img::new(16, 16, [90; 3]));
        let views: Vec<View> = poses
            .iter()
            .map(|p| {
                let levels =
                    std::array::from_fn(|_| Level::new(&img, None, p, [0., 0., 15., 15.], 16, false));
                View::new(p, img.clone(), levels)
            })
            .collect();
        let track = |members: &[usize]| Track3D {
            xyz: [4., 0., 5.],
            obs: members.iter().map(|&m| (m + 5, 0)).collect(),
            ..Track3D::default()
        };
        // View 8 aliases view 40 in a 32-bit mask; a repeated observation counts once.
        let model = SparseModel {
            tracks: vec![track(&[40, 41, 41, 70]), track(&[8, 40, 200])],
            ..SparseModel::default()
        };
        let counts = shared_tracks(&views, &model);
        let expected = [(40, 41), (40, 70), (41, 70), (8, 40)];
        for (i, row) in counts.iter().enumerate() {
            for (j, &c) in row.iter().enumerate() {
                let hit = expected.contains(&(i.min(j), i.max(j)));
                assert_eq!(c, usize::from(hit), "views {i} and {j}");
            }
        }
    }
}
