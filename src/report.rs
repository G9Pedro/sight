//! Build a portable interactive report with an inline scene and viewer.

mod geometry;
#[cfg(test)]
mod tests;
use crate::geom::sub;
use crate::json::{json, IndexMap, Value};
use crate::render::{render_scene, SceneFiles};
use geometry::{build_wireframes, pack_points, PackedPoints, Wireframes};
use std::path::PathBuf;
use std::time::Instant;

use crate::error::Result as R;

#[derive(Clone, Debug)]
pub struct ReportArgs {
    pub input: PathBuf,
    pub out: PathBuf,
    pub max_points: usize,
    pub title: Option<String>,
}

pub fn parse_args(pos: &[String], flags: &IndexMap<String, Option<String>>) -> R<ReportArgs> {
    let input = pos
        .get(1)
        .map(PathBuf::from)
        .or_else(|| flags.get("input").and_then(|v| v.as_deref()).map(PathBuf::from))
        .ok_or("sight report: give <cloud.ply | auto-dir> [--out report.html]")?;
    let out = match flags.get("out").and_then(|v| v.as_deref()) {
        Some(s) => PathBuf::from(s),
        None => {
            if input.is_dir() {
                input.join("report.html")
            } else {
                let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("sight");
                input.with_file_name(format!("{stem}-report.html"))
            }
        }
    };
    let max_points = match flags.get("max-points").and_then(|v| v.as_deref()) {
        Some(s) => s.parse::<usize>().map_err(|_| format!("--max-points \"{s}\" is not a count"))?,
        None => 85_000,
    }
    .clamp(1_000, 300_000);
    let title = flags.get("title").and_then(|v| v.as_deref()).map(String::from);
    Ok(ReportArgs { input, out, max_points, title })
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Split only the template. A label can itself contain a template marker.
fn viewer(title: &str, payload: &str) -> R<String> {
    let (head, rest) =
        include_str!("report/viewer.html").split_once("@@TITLE@@").ok_or("report: missing title marker")?;
    let (body, tail) = rest.split_once("@@PAYLOAD@@").ok_or("report: missing payload marker")?;
    Ok([head, title, body, payload, tail].concat())
}

pub fn run(args: &ReportArgs) -> R<Value> {
    let limit =
        std::num::NonZeroUsize::new(args.max_points).ok_or("report: --max-points must be positive")?;
    let t0 = Instant::now();
    let files = SceneFiles::open(&args.input)?;
    let scene = render_scene(&files, &args.input, args.title.as_deref())?;
    let SceneFiles { result_json, cad_json, .. } = files;

    let PackedPoints { base64: pts_b64, count: embedded_pts, bmin, span } = pack_points(&scene, limit);
    let Wireframes { cam_lines, cad_lines, dim_labels } = build_wireframes(&scene);
    let size = sub(&scene.bmax, &scene.bmin);

    let stages = result_json
        .as_ref()
        .and_then(|v| v["runtime"]["stageSeconds"].as_object())
        .map(|m| {
            m.iter()
                .filter_map(|(k, v)| {
                    Some(json!({ "stage": k, "seconds": (v.as_f64()? * 1000.0).round() / 1000.0 }))
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let cad_prims = cad_json
        .as_ref()
        .and_then(|c| c["primitives"].as_array())
        .map(|arr| {
            arr.iter()
                .take(40)
                .map(|p| {
                    let summary = match p["type"].as_str().unwrap_or("") {
                        "plane" => format!(
                            "area {:.3} | rms {:.4}",
                            p["area"].as_f64().unwrap_or(0.0),
                            p["rms"].as_f64().unwrap_or(0.0)
                        ),
                        "box" => {
                            let s = p["size"].as_array();
                            if let Some(s) = s.filter(|a| a.len() == 3) {
                                format!(
                                    "{:.3} × {:.3} × {:.3}",
                                    s[0].as_f64().unwrap_or(0.0),
                                    s[1].as_f64().unwrap_or(0.0),
                                    s[2].as_f64().unwrap_or(0.0)
                                )
                            } else {
                                "box".into()
                            }
                        }
                        "cylinder" => format!(
                            "Ø {:.3} × H {:.3}",
                            2.0 * p["radius"].as_f64().unwrap_or(0.0),
                            p["height"].as_f64().unwrap_or(0.0)
                        ),
                        "sphere" => format!("Ø {:.3}", 2.0 * p["radius"].as_f64().unwrap_or(0.0)),
                        other => other.into(),
                    };
                    json!({
                        "id": p["id"],
                        "type": p["type"],
                        "inliers": p["inliers"],
                        "summary": summary,
                    })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let cad_dims = cad_json.as_ref().and_then(|c| c["dimensions"].as_array()).cloned().unwrap_or_default();

    let warnings = result_json.as_ref().and_then(|v| v["warnings"].as_array()).cloned().unwrap_or_default();

    let wall_s = result_json.as_ref().and_then(|v| v["cost"]["wallSeconds"].as_f64());

    let payload = json!({
        "title": scene.source_label,
        "version": crate::cli::VERSION,
        "frame": scene.frame_kind,
        "units": scene.units,
        "quality": scene.quality,
        "rawPoints": scene.raw_point_count,
        "embeddedPoints": embedded_pts,
        "cameras": scene.cameras.len(),
        "meanReprojPx": scene.mean_reproj_px,
        "wallSeconds": wall_s,
        "hasNormals": scene.has_normals,
        "bmin": bmin,
        "span": span,
        "size": [size[0], size[2], size[1]],
        "focus": scene.focus,
        "radius": scene.radius,
        "groundY": scene.ground_y,
        "pointsB64": pts_b64,
        "camLines": cam_lines,
        "cadLines": cad_lines,
        "dimLabels": dim_labels,
        "stages": stages,
        "cadPrimitives": cad_prims,
        "cadDimensions": cad_dims,
        "warnings": warnings,
    });
    let payload_str = crate::json::to_string(&payload)?.replace('<', "\\u003c");
    let title_esc = html_escape(&scene.source_label);
    let html = viewer(&title_esc, &payload_str)?;
    if let Some(d) = args.out.parent() {
        if !d.as_os_str().is_empty() {
            std::fs::create_dir_all(d).map_err(|e| crate::Error::io(d, e))?;
        }
    }
    std::fs::write(&args.out, &html).map_err(|e| crate::Error::io(args.out.as_path(), e))?;

    Ok(json!({
        "ok": true,
        "out": args.out.to_string_lossy(),
        "bytes": html.len(),
        "points": scene.raw_point_count,
        "embeddedPoints": embedded_pts,
        "cameras": scene.cameras.len(),
        "cadPrimitives": cad_prims.len(),
        "cadDimensions": cad_dims.len(),
        "seconds": (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
    }))
}
