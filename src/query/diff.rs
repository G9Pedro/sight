//! Bidirectional cloud distances and error heatmaps.

use super::kdtree::KdTree;
use super::{load_context, percentile, r4, r6, CloudContext, R};
use crate::auto_types::{write_ply, DensePoint};
use crate::json::{json, Value};
use crate::scheduler::prelude::*;
use std::path::Path;
use std::time::Instant;

fn error_color(d: f64, scale: f64) -> [u8; 3] {
    let t = (d / scale.max(1e-9)).clamp(0.0, 1.0);
    // Emerald (0) -> Cyan (0.33) -> Amber (0.67) -> Crimson (1.0)
    if t < 0.33 {
        let f = t / 0.33;
        [(34.0 + 22.0 * f) as u8, (197.0 - 8.0 * f) as u8, (94.0 + 154.0 * f) as u8]
    } else if t < 0.67 {
        let f = (t - 0.33) / 0.34;
        [(56.0 + 189.0 * f) as u8, (189.0 - 31.0 * f) as u8, (248.0 - 237.0 * f) as u8]
    } else {
        let f = (t - 0.67) / 0.33;
        [(245.0 - 6.0 * f) as u8, (158.0 - 90.0 * f) as u8, (11.0 + 57.0 * f) as u8]
    }
}

fn dist_summary(dists: &mut [f64]) -> Value {
    if dists.is_empty() {
        return json!({});
    }
    let mean = dists.iter().sum::<f64>() / dists.len() as f64;
    let rmse = (dists.iter().map(|d| d * d).sum::<f64>() / dists.len() as f64).sqrt();
    let p50 = percentile(dists, 0.50);
    let p90 = percentile(dists, 0.90);
    let p95 = percentile(dists, 0.95);
    let p99 = percentile(dists, 0.99);
    let max = percentile(dists, 1.0);
    json!({
        "mean": r6(mean),
        "rmse": r6(rmse),
        "p50": r6(p50),
        "p90": r6(p90),
        "p95": r6(p95),
        "p99": r6(p99),
        "max": r6(max),
    })
}

pub(super) fn query_diff(
    ctx: &CloudContext,
    other_path: &Path,
    thresholds: &[f64],
    max_points: std::num::NonZeroUsize,
    out_heatmap: Option<&Path>,
) -> R<Value> {
    let t0 = Instant::now();
    let other_ctx = load_context(other_path)?;
    let q_step = (ctx.points.len() / max_points).max(1);
    let r_step = (other_ctx.points.len() / max_points).max(1);
    let q_pts: Vec<DensePoint> = ctx.points.iter().step_by(q_step).copied().collect();
    let r_pts: Vec<DensePoint> = other_ctx.points.iter().step_by(r_step).copied().collect();
    let q_xyz: Vec<[f32; 3]> = q_pts.iter().map(|p| p.xyz).collect();
    let r_xyz: Vec<[f32; 3]> = r_pts.iter().map(|p| p.xyz).collect();

    let tree_r = KdTree::build(&r_xyz);
    let tree_q = KdTree::build(&q_xyz);

    let acc: Vec<f64> = q_xyz.par_iter().map(|&p| (tree_r.nearest_sq(p, None).1 as f64).sqrt()).collect();
    let comp: Vec<f64> = r_xyz.par_iter().map(|&p| (tree_q.nearest_sq(p, None).1 as f64).sqrt()).collect();

    let mut acc_s = acc.clone();
    let mut comp_s = comp.clone();
    let acc_stats = dist_summary(&mut acc_s);
    let comp_stats = dist_summary(&mut comp_s);
    let chamfer = 0.5
        * (acc.iter().sum::<f64>() / acc.len().max(1) as f64
            + comp.iter().sum::<f64>() / comp.len().max(1) as f64);

    let f1_table: Vec<Value> = thresholds
        .iter()
        .map(|&th| {
            let prec = acc.iter().filter(|&&d| d <= th).count() as f64 / acc.len().max(1) as f64;
            let rec = comp.iter().filter(|&&d| d <= th).count() as f64 / comp.len().max(1) as f64;
            let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
            json!({
                "threshold": th,
                "precision": r4(prec),
                "recall": r4(rec),
                "f1": r4(f1),
            })
        })
        .collect();

    if let Some(hm_path) = out_heatmap {
        let p95 = acc_stats["p95"].as_f64().unwrap_or(0.05).max(1e-6);
        let colored: Vec<DensePoint> = q_pts
            .iter()
            .zip(&acc)
            .map(|(p, &d)| DensePoint {
                xyz: p.xyz,
                normal: p.normal,
                rgb: error_color(d, p95),
                sigma_m: d as f32,
            })
            .collect();
        write_ply(hm_path, &colored, &[])?;
    }

    Ok(json!({
        "ok": true,
        "query": "diff",
        "units": ctx.units,
        "queryPath": ctx.ply_path.to_string_lossy(),
        "referencePath": other_ctx.ply_path.to_string_lossy(),
        "evaluatedPoints": { "query": q_pts.len(), "reference": r_pts.len() },
        "chamfer": r6(chamfer),
        "accuracy": acc_stats,
        "completeness": comp_stats,
        "f1": f1_table,
        "heatmap": out_heatmap.map(|p| p.to_string_lossy().to_string()),
        "seconds": r4(t0.elapsed().as_secs_f64()),
    }))
}
