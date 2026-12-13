//! Scoring without ground truth: two reconstructions of the same place from interleaved halves of
//! one frame sequence are aligned and compared. This measures repeatability, not accuracy: a
//! systematic error both halves share (a wrong focal length, a bowed model) does not show here.

use super::metrics::{icp, quantile_sorted, spread_stats, thin, umeyama, KdTree, Sim};
use crate::geom::{norm, sub, V3};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

/// One half's result: camera centres keyed by the frame's position in the full sequence, and the cloud.
pub struct Half {
    pub cams: Vec<(usize, V3)>,
    pub cloud: Vec<[f32; 3]>,
}

/// Where the camera of the full sequence's frame `j` should be according to the other half's
/// path, which has frames j-1 and j+1 (and j-3, j+3 for a cubic through four of them).
fn path_at(path: &HashMap<usize, V3>, j: usize) -> Option<V3> {
    let (a, b) = (path.get(&j.checked_sub(1)?)?, path.get(&(j + 1))?);
    match (j.checked_sub(3).and_then(|i| path.get(&i)), path.get(&(j + 3))) {
        (Some(p0), Some(p3)) => Some(std::array::from_fn(|k| (-p0[k] + 9.0 * a[k] + 9.0 * b[k] - p3[k]) / 16.0)),
        _ => Some(std::array::from_fn(|k| 0.5 * (a[k] + b[k]))),
    }
}

fn robust_box(pts: &[[f32; 3]]) -> [[f64; 2]; 3] {
    std::array::from_fn(|k| {
        let mut v: Vec<f64> = thin(pts, 200_000).iter().map(|p| p[k] as f64).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        [quantile_sorted(&v, 0.01), quantile_sorted(&v, 0.99)]
    })
}

fn put(m: &mut Map<String, Value>, k: &str, v: f64) {
    m.insert(k.into(), if v.is_finite() { json!(v) } else { Value::Null });
}

/// Aligns half `b` to half `a` (camera paths first, trimmed ICP on the clouds after) and reports
/// how far apart the two clouds are where both have points. `focal_px` turns distances into
/// pixels at the viewing distance; `thresholds_px` are the mutual-completeness thresholds.
pub fn score_halves(a: &Half, b: &Half, focal_px: f64, thresholds_px: &[f64]) -> Result<Map<String, Value>, String> {
    let path: HashMap<usize, V3> = a.cams.iter().cloned().collect();
    let (src, dst): (Vec<V3>, Vec<V3>) = b.cams.iter().filter_map(|(j, c)| path_at(&path, *j).map(|p| (*c, p))).unzip();
    if src.len() < 4 {
        return Err(format!("only {} cameras of one half fall between registered cameras of the other: the halves cannot be aligned", src.len()));
    }
    if a.cloud.len() < 100 || b.cloud.len() < 100 {
        return Err("a half has no dense cloud to compare".into());
    }
    let init = umeyama(&src, &dst).ok_or("the camera paths do not fix an alignment (collinear?)")?;
    let tree_a = KdTree::new(&a.cloud);
    let sim: Sim = icp(&b.cloud, &tree_a, init, 0.7, 40);
    let moved: Vec<[f32; 3]> = b.cloud.iter().map(|p| sim.apply32(p)).collect();
    let (ba, bb) = (robust_box(&a.cloud), robust_box(&moved));
    let both: [[f64; 2]; 3] = std::array::from_fn(|k| [ba[k][0].max(bb[k][0]), ba[k][1].min(bb[k][1])]);
    let inside = |p: &&[f32; 3]| (0..3).all(|k| (p[k] as f64) >= both[k][0] && (p[k] as f64) <= both[k][1]);
    let a_in: Vec<[f32; 3]> = a.cloud.iter().filter(inside).cloned().collect();
    let b_in: Vec<[f32; 3]> = moved.iter().filter(inside).cloned().collect();
    if a_in.len() < 100 || b_in.len() < 100 {
        return Err("the two halves' clouds do not overlap after alignment".into());
    }
    // One pixel at the viewing distance, in half a's units.
    let look = thin(&a_in, 2000);
    let mut dists: Vec<f64> = a
        .cams
        .iter()
        .map(|(_, c)| {
            let mut d: Vec<f64> = look.iter().map(|p| norm(&sub(&[p[0] as f64, p[1] as f64, p[2] as f64], c))).collect();
            d.sort_by(|x, y| x.total_cmp(y));
            quantile_sorted(&d, 0.5)
        })
        .collect();
    dists.sort_by(|x, y| x.total_cmp(y));
    let view = quantile_sorted(&dists, 0.5);
    let px = view / focal_px;
    let tree_b = KdTree::new(&moved);
    let d_ab = tree_b.distances(&a_in);
    let d_ba = tree_a.distances(&b_in);
    let pooled: Vec<f64> = d_ab.iter().chain(d_ba.iter()).map(|d| d / px).collect();
    let [mean, median, p90] = spread_stats(&pooled);
    let mut m = Map::new();
    put(&mut m, "repeatMedianPx", median);
    put(&mut m, "repeatMeanPx", mean);
    put(&mut m, "repeatP90Px", p90);
    put(&mut m, "repeatMedianPermille", 1000.0 * median * px / view);
    put(&mut m, "repeatP90Permille", 1000.0 * p90 * px / view);
    for t in thresholds_px {
        let frac = |d: &[f64]| d.iter().filter(|x| **x <= t * px).count() as f64 / d.len() as f64;
        put(&mut m, &format!("mutualCompleteness@{t}px"), 0.5 * (frac(&d_ab) + frac(&d_ba)));
    }
    let resid: Vec<f64> = src.iter().zip(&dst).map(|(s, d)| norm(&sub(&sim.apply(s), d))).collect();
    put(&mut m, "pathResidualPermille", 1000.0 * spread_stats(&resid)[1] / view);
    put(&mut m, "overlapPoints", (a_in.len() + b_in.len()) as f64);
    put(&mut m, "overlapShare", (a_in.len() + b_in.len()) as f64 / (a.cloud.len() + b.cloud.len()) as f64);
    put(&mut m, "halvesScaleRatio", sim.s);
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::render;
    use crate::geom::{rodrigues, Rng};

    #[test]
    fn interleaved_halves_align_and_report_their_disagreement() {
        let sc = render::build("tower", 4, 320, 36).unwrap();
        let samples = sc.surface_samples(0.12);
        let frame_b = Sim { s: 2.3, r: rodrigues(&[0.5, -0.2, 1.9]), t: [-7.0, 3.0, 11.0] };
        let inv = |p: &V3| -> V3 {
            let d = [(p[0] - frame_b.t[0]) / frame_b.s, (p[1] - frame_b.t[1]) / frame_b.s, (p[2] - frame_b.t[2]) / frame_b.s];
            crate::geom::mv3(&crate::geom::tr3(&frame_b.r), &d)
        };
        let half = |parity: usize, noise: f64, own_frame: bool| {
            let mut rng = Rng::new(40 + parity as u64);
            let fix = |p: V3| if own_frame { inv(&p) } else { p };
            let cams = sc.cams.iter().enumerate().filter(|(i, _)| i % 2 == parity).map(|(i, c)| (i, fix(c.center))).collect();
            let cloud = samples
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 2 == parity)
                .map(|(_, s)| {
                    let p = fix([s.p[0] as f64 + noise * rng.gauss(), s.p[1] as f64 + noise * rng.gauss(), s.p[2] as f64 + noise * rng.gauss()]);
                    [p[0] as f32, p[1] as f32, p[2] as f32]
                })
                .collect();
            Half { cams, cloud }
        };
        let focal = sc.intr.f * 1920.0 / 320.0;
        // Same surface, different samples, different frames: only the sampling shows.
        let clean = score_halves(&half(0, 0.0, false), &half(1, 0.0, true), focal, &[2.0, 5.0]).unwrap();
        let get = |m: &Map<String, Value>, k: &str| m[k].as_f64().unwrap();
        assert!((get(&clean, "halvesScaleRatio") - 2.3).abs() < 0.01, "scale {}", get(&clean, "halvesScaleRatio"));
        assert!(get(&clean, "pathResidualPermille") < 5.0, "path {}", get(&clean, "pathResidualPermille"));
        assert!(get(&clean, "mutualCompleteness@5px") > 0.9);
        // Noise of 0.3 m in one half pushes the clouds apart by about that much.
        let noisy = score_halves(&half(0, 0.0, false), &half(1, 0.3, true), focal, &[2.0, 5.0]).unwrap();
        let px_m = sc.view_distance() / focal;
        let apart = get(&noisy, "repeatMedianPx") * px_m;
        assert!(get(&noisy, "repeatMedianPx") > 2.0 * get(&clean, "repeatMedianPx"));
        assert!(apart > 0.12 && apart < 0.45, "median distance {apart} m");
        assert!(get(&noisy, "mutualCompleteness@2px") < get(&clean, "mutualCompleteness@2px"));
        // Too few cameras to bridge the halves is an error, not a number.
        let mut few = half(1, 0.0, true);
        few.cams.truncate(2);
        assert!(score_halves(&half(0, 0.0, false), &few, focal, &[2.0]).is_err());
    }
}
