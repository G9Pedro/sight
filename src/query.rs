//! Load a cloud and dispatch spatial queries.

mod calibrate;
mod crop;
mod diff;
mod kdtree;
mod measure;
mod slice;
mod stats;
#[cfg(test)]
mod tests;
use crate::auto_types::DensePoint;
use crate::geom::{unit, V3};
use crate::json::{IndexMap, Value};
use crate::mesh_io::read_ply;
use crate::priors::Priors;
use crate::render::SceneFiles;
use calibrate::query_calibrate;
use crop::query_crop;
use diff::query_diff;
use measure::{query_measure, query_nearest};
use slice::query_slice;
use stats::compute_stats;
use std::path::{Path, PathBuf};

use crate::error::Result as R;

fn r4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

fn r6(x: f64) -> f64 {
    (x * 1_000_000.0).round() / 1_000_000.0
}

fn finite(s: &str) -> Option<f64> {
    s.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_v3(s: &str) -> R<V3> {
    let parts: Vec<f64> = s
        .split(',')
        .map(|p| {
            finite(p.trim()).ok_or_else(|| crate::Error::InvalidInput(format!("\"{s}\": expected X,Y,Z")))
        })
        .collect::<R<_>>()?;
    if parts.len() != 3 {
        return Err(crate::Error::InvalidInput(format!("\"{s}\": expected X,Y,Z")));
    }
    Ok([parts[0], parts[1], parts[2]])
}

fn read_json_v3(v: &Value) -> Option<V3> {
    let a = v.as_array()?;
    if a.len() < 3 {
        return None;
    }
    let q = [a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?];
    q.iter().all(|x| x.is_finite()).then_some(q)
}

fn percentile(vals: &mut [f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let idx = ((vals.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    *vals.select_nth_unstable_by(idx, |a, b| a.total_cmp(b)).1
}
struct CloudContext {
    ply_path: PathBuf,
    run_dir: Option<PathBuf>,
    points: Vec<DensePoint>,
    result_json: Option<Value>,
    cad_json: Option<Value>,
    frame: String,
    units: String,
    up: V3,
}

fn load_context(input: &Path) -> R<CloudContext> {
    let SceneFiles { ply_path, run_dir, result_json, cad_json } = SceneFiles::open(input)?;
    let cloud = read_ply(&ply_path)?;
    let points: Vec<DensePoint> =
        cloud.points.into_iter().filter(|p| p.xyz.iter().all(|v| v.is_finite())).collect();
    if points.is_empty() {
        return Err(crate::Error::InvalidInput(format!("{}: no finite points", ply_path.display())));
    }
    let frame = result_json.as_ref().and_then(|v| v["frame"].as_str()).unwrap_or("unknown").to_string();
    let units = if matches!(frame.as_str(), "local" | "reference") {
        "m".to_string()
    } else if let Some(u) = cad_json.as_ref().and_then(|c| c["units"].as_str()) {
        u.to_string()
    } else {
        "arbitrary".to_string()
    };
    let up = result_json
        .as_ref()
        .and_then(|v| read_json_v3(&v["scene"]["up"]))
        .or_else(|| cad_json.as_ref().and_then(|c| read_json_v3(&c["frame"]["up"])))
        .map(|u| unit(&u))
        .unwrap_or([0.0, 0.0, 1.0]);
    Ok(CloudContext { ply_path, run_dir, points, result_json, cad_json, frame, units, up })
}
pub fn run(pos: &[String], flags: &IndexMap<String, Option<String>>, priors: &Priors) -> R<Value> {
    let input = pos
        .get(1)
        .map(PathBuf::from)
        .or_else(|| flags.get("input").and_then(|v| v.as_deref()).map(PathBuf::from))
        .ok_or(
            "sight query: give <cloud.ply | auto-dir> [stats|measure|nearest|slice|crop|diff|calibrate]",
        )?;
    let sub = pos.get(2).map(|s| s.as_str()).unwrap_or("stats");
    let ctx = load_context(&input)?;
    match sub {
        "stats" | "bounds" | "info" => Ok(compute_stats(&ctx)),
        "measure" | "dist" | "clearance" => {
            let a = pos.get(3).ok_or("sight query <cloud> measure <X,Y,Z|primA> <X,Y,Z|primB>")?;
            let b = pos.get(4).ok_or("sight query <cloud> measure <X,Y,Z|primA> <X,Y,Z|primB>")?;
            query_measure(&ctx, a, b)
        }
        "nearest" | "nn" => {
            let q = parse_v3(pos.get(3).ok_or("sight query <cloud> nearest <X,Y,Z> [--k N]")?)?;
            let k = flags
                .get("k")
                .and_then(|v| v.as_deref())
                .map(|s| s.parse::<usize>().map_err(|_| format!("--k \"{s}\" is not a number")))
                .transpose()?
                .unwrap_or(5);
            Ok(query_nearest(&ctx, q, k))
        }
        "slice" | "section" => {
            let spec = pos.get(3).ok_or(
                "sight query <cloud> slice <x=V|y=V|z=V|up=H|n=nx,ny,nz,d> [--thickness M] [--svg out.svg]",
            )?;
            let thick = flags
                .get("thickness")
                .and_then(|v| v.as_deref())
                .map(|s| finite(s).ok_or_else(|| format!("--thickness \"{s}\" is not a number")))
                .transpose()?;
            let svg = flags.get("svg").and_then(|v| v.as_deref()).map(PathBuf::from);
            query_slice(&ctx, spec, thick, svg.as_deref())
        }
        "crop" | "region" => {
            let mn = flags.get("min").and_then(|v| v.as_deref()).map(parse_v3).transpose()?;
            let mx = flags.get("max").and_then(|v| v.as_deref()).map(parse_v3).transpose()?;
            let above = flags
                .get("above")
                .and_then(|v| v.as_deref())
                .map(|s| finite(s).ok_or_else(|| format!("--above \"{s}\"")))
                .transpose()?;
            let below = flags
                .get("below")
                .and_then(|v| v.as_deref())
                .map(|s| finite(s).ok_or_else(|| format!("--below \"{s}\"")))
                .transpose()?;
            let out = flags.get("out").and_then(|v| v.as_deref()).map(PathBuf::from);
            query_crop(&ctx, mn, mx, above, below, out.as_deref())
        }
        "diff" | "compare" => {
            let other = pos
                .get(3)
                .map(PathBuf::from)
                .ok_or("sight query <cloud> diff <reference.ply> [--thresholds 0.005,0.01,0.025] [--out-heatmap diff.ply]")?;
            let thresholds: Vec<f64> = match flags.get("thresholds").and_then(|v| v.as_deref()) {
                Some(s) => s
                    .split(',')
                    .map(|x| {
                        finite(x.trim())
                            .ok_or_else(|| crate::Error::InvalidInput(format!("bad threshold \"{x}\"")))
                    })
                    .collect::<R<_>>()?,
                None => vec![0.005, 0.01, 0.025, 0.05],
            };
            let max_pts = flags
                .get("max-points")
                .and_then(|v| v.as_deref())
                .map(|s| s.parse::<usize>().map_err(|_| format!("--max-points \"{s}\"")))
                .transpose()?
                .unwrap_or(120_000);
            let hm = flags.get("out-heatmap").and_then(|v| v.as_deref()).map(PathBuf::from);
            let limit = std::num::NonZeroUsize::new(max_pts).ok_or("--max-points must be positive")?;
            query_diff(&ctx, &other, &thresholds, limit, hm.as_deref())
        }
        "calibrate" | "scale" => query_calibrate(&ctx, flags, priors),
        other => Err(crate::Error::InvalidInput(format!(
            "unknown query \"{other}\": use stats, measure, nearest, slice, crop, diff, or calibrate"
        ))),
    }
}
