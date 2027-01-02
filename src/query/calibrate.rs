//! Apply a metric scale to a reconstruction and its camera metadata.

use super::{finite, parse_v3, r6, CloudContext, R};
use crate::auto_types::{write_ply, DensePoint};
use crate::geom::{norm, sub};
use crate::json::{json, IndexMap, Value};
use crate::priors::Priors;
use std::path::PathBuf;

pub(super) fn query_calibrate(
    ctx: &CloudContext,
    flags: &IndexMap<String, Option<String>>,
    priors: &Priors,
) -> R<Value> {
    let run_dir = ctx
        .run_dir
        .as_ref()
        .ok_or("calibrate requires a sight auto output directory containing result.json")?;
    let scale = if let Some(s) = flags.get("scale").and_then(|v| v.as_deref()) {
        finite(s).ok_or_else(|| format!("--scale \"{s}\" is not a number"))?
    } else if let (Some(a), Some(b), Some(len_s)) = (
        flags.get("from").and_then(|v| v.as_deref()),
        flags.get("to").and_then(|v| v.as_deref()),
        flags.get("length").and_then(|v| v.as_deref()),
    ) {
        let pa = parse_v3(a)?;
        let pb = parse_v3(b)?;
        let raw_d = norm(&sub(&pb, &pa));
        if raw_d < 1e-9 {
            return Err("calibrate: --from and --to are identical".into());
        }
        let target_m = priors.length(&json!(len_s))?.meters;
        target_m / raw_d
    } else {
        return Err(
            "calibrate: give --scale <factor> OR --from X,Y,Z --to X,Y,Z --length <meters|OBJECT.DIM>".into(),
        );
    };
    if !(scale.is_finite() && scale > 0.0) {
        return Err("calibrate: scale must be positive and finite".into());
    }

    // Scale points and write back PLY
    let scaled_pts: Vec<DensePoint> = ctx
        .points
        .iter()
        .map(|p| DensePoint {
            xyz: [
                (p.xyz[0] as f64 * scale) as f32,
                (p.xyz[1] as f64 * scale) as f32,
                (p.xyz[2] as f64 * scale) as f32,
            ],
            normal: p.normal,
            rgb: p.rgb,
            sigma_m: (p.sigma_m as f64 * scale) as f32,
        })
        .collect();
    if scaled_pts.iter().any(|p| p.xyz.iter().any(|v| !v.is_finite())) {
        return Err("calibrate: coordinates exceed PLY precision range".into());
    }
    let out_dir =
        flags.get("out").and_then(|v| v.as_deref()).map(PathBuf::from).unwrap_or_else(|| run_dir.clone());
    std::fs::create_dir_all(&out_dir).map_err(|e| crate::Error::io(&out_dir, e))?;
    let ply_name = ctx.ply_path.file_name().and_then(|s| s.to_str()).unwrap_or("dense.ply");
    let out_ply = out_dir.join(ply_name);
    crate::auto::export::rescale(run_dir, &out_dir, scale)?;
    write_ply(&out_ply, &scaled_pts, &[])?;

    // Scale result.json cameras and scene hints
    let mut res = ctx.result_json.clone().unwrap_or_else(|| json!({}));
    res["frame"] = json!("local");
    if let Some(cams) = res["cameras"].as_array_mut() {
        for c in cams {
            if let Some(ctr) = c["center"].as_array_mut() {
                for v in ctr.iter_mut() {
                    if let Some(x) = v.as_f64() {
                        *v = json!(x * scale);
                    }
                }
            }
        }
    }
    if let Some(sc) = res["scene"].as_object_mut() {
        if let Some(f) = sc.get_mut("focus").and_then(Value::as_array_mut) {
            for v in f.iter_mut() {
                if let Some(x) = v.as_f64() {
                    *v = json!(x * scale);
                }
            }
        }
        if let Some(r) = sc.get("radius").and_then(Value::as_f64) {
            sc.insert("radius".into(), json!(r * scale));
        }
        if let Some(gh) = sc.get("groundHeight").and_then(Value::as_f64) {
            sc.insert("groundHeight".into(), json!(gh * scale));
        }
        if let Some(tu) = sc.get_mut("toUpright").and_then(Value::as_object_mut) {
            if let Some(t) = tu.get_mut("translation").and_then(Value::as_array_mut) {
                for v in t.iter_mut() {
                    if let Some(x) = v.as_f64() {
                        *v = json!(x * scale);
                    }
                }
            }
        }
    }
    res["calibration"] = json!({
        "scaleFactor": r6(scale),
        "previousFrame": ctx.frame,
        "units": "m",
    });
    let res_path = out_dir.join("result.json");
    std::fs::write(&res_path, crate::json::to_string_pretty(&res)?)
        .map_err(|e| format!("{}: {e}", res_path.display()))?;

    Ok(json!({
        "ok": true,
        "query": "calibrate",
        "scaleFactor": r6(scale),
        "frame": "local",
        "units": "m",
        "outDir": out_dir.to_string_lossy(),
        "geometry": out_ply.to_string_lossy(),
        "result": res_path.to_string_lossy(),
        "points": scaled_pts.len(),
        "next": format!("sight cad {} --out {} --step --dxf", out_dir.display(), out_dir.display()),
    }))
}
