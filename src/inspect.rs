use crate::cli::{load as load_scene, next_step, Ctx, VERSION};
use crate::image::load as load_img;
use crate::imgsize::image_size;
use crate::json::IndexMap;
use crate::json::{json, Value};
use crate::priors::Priors;
use std::path::Path;

use crate::error::Result as R;

pub fn doctor(priors: &Priors) -> Value {
    let hints = ["Use local MP4/MOV files. Video support depends on the encoded samples."];
    let gpu = crate::gpu::GpuContext::probe_status();
    let has_gpu = gpu["available"].as_bool().unwrap_or(false);
    json!({
        "ok": true,
        "sight": {
            "version": VERSION,
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "threads": crate::scheduler::current_num_threads(),
            "executable": std::env::current_exe().ok().map(|p| p.to_string_lossy().to_string()),
            "priorsLoaded": priors.objects.len(),
        },
        "gpu": gpu,
        "tools": {},
        "capabilities": {
            "gpuAcceleration": has_gpu,
            "gpuFeatureMatching": has_gpu,
            "gpuDenseMvs": has_gpu,
            "gpuGaussianSplatting": has_gpu,
            "asiftWideBaselineRescue": true,
            "blurSpecularResilience": true,
            "planarPriorLowTextureFill": has_gpu,
            "imageReconstruction": true,
            "videoReconstruction": true,
            "videoDurationProbe": true,
            "videoUrlIngest": false,
            "metrologySolver": true,
            "scanToCad": true,
            "surfaceMesh": true,
            "streamingTiles": true,
            "zeroGpuRender3d": true,
            "spatialQuery3d": true,
            "standaloneHtmlReport": true,
            "mcpServer": true,
        },
        "hints": hints,
        "mcpConfig": {
            "command": "sight",
            "args": ["mcp"],
        }
    })
}

fn inspect_mesh_file(path: &Path) -> R<Value> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
    let mut info = json!({
        "ok": true,
        "kind": "mesh",
        "format": ext,
        "path": path.to_string_lossy(),
        "bytes": meta.len(),
    });
    if ext == "obj" {
        if let Ok(txt) = std::fs::read_to_string(path) {
            let mut verts = 0usize;
            let mut faces = 0usize;
            for l in txt.lines() {
                if l.starts_with("v ") {
                    verts += 1;
                } else if l.starts_with("f ") {
                    faces += 1;
                }
            }
            info["vertices"] = json!(verts);
            info["faces"] = json!(faces);
        }
    } else if ext == "stl" {
        if let Ok(bytes) = std::fs::read(path) {
            if bytes.len() >= 84 && !bytes.starts_with(b"solid ") {
                let tris = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]);
                info["triangles"] = json!(tris);
                info["encoding"] = json!("binary");
            } else {
                let txt = String::from_utf8_lossy(&bytes);
                let tris = txt.lines().filter(|l| l.trim_start().starts_with("facet normal")).count();
                info["triangles"] = json!(tris);
                info["encoding"] = json!("ascii");
            }
        }
    } else if ext == "glb" {
        if let Ok(bytes) = std::fs::read(path) {
            if bytes.len() >= 20 && &bytes[0..4] == b"glTF" {
                let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
                let json_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
                info["gltfVersion"] = json!(version);
                if bytes.len() >= 20 + json_len {
                    if let Ok(v) = crate::json::from_slice::<Value>(&bytes[20..20 + json_len]) {
                        info["meshes"] = json!(v["meshes"].as_array().map(|a| a.len()).unwrap_or(0));
                        info["accessors"] = json!(v["accessors"].as_array().map(|a| a.len()).unwrap_or(0));
                    }
                }
            }
        }
    }
    Ok(info)
}

fn inspect_auto_dir(dir: &Path, res: &Value) -> Value {
    let files: Vec<String> = std::fs::read_dir(dir)
        .ok()
        .map(|rd| {
            let mut names: Vec<String> =
                rd.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
            names.sort();
            names
        })
        .unwrap_or_default();
    let p = dir.display();
    let has_cad = dir.join("cad.json").is_file();
    let has_mesh = dir.join("mesh.glb").is_file();
    let has_tiles = dir.join("tiles").join("tileset.json").is_file();
    let has_report = dir.join("report.html").is_file();
    let frame = res["frame"].as_str().unwrap_or("unknown");

    let mut next_cmds =
        vec![format!("sight render {p} --views sheet --out {p}/sheet.png"), format!("sight query {p} stats")];
    if !has_cad {
        next_cmds.push(format!("sight cad {p} --out {p} --step --dxf"));
    }
    if !has_mesh {
        next_cmds.push(format!("sight mesh {p}/dense.ply --out {p}/mesh.glb"));
    }
    if !has_tiles {
        next_cmds.push(format!("sight tile --input {p}/dense.ply --out {p}/tiles"));
    }
    if !has_report {
        next_cmds.push(format!("sight report {p} --out {p}/report.html"));
    }
    if frame == "arbitrary_scale" {
        next_cmds.push(format!("sight query {p} calibrate --from X1,Y1,Z1 --to X2,Y2,Z2 --length <meters>"));
    }

    let cad_summary = std::fs::read_to_string(dir.join("cad.json"))
        .ok()
        .and_then(|t| crate::json::from_str::<Value>(&t).ok())
        .map(|c| {
            json!({
                "units": c["units"],
                "primitives": c["primitives"].as_array().map(|a| a.len()).unwrap_or(0),
                "dimensions": c["dimensions"].as_array().map(|a| a.len()).unwrap_or(0),
                "relationships": c["relationships"].as_array().map(|a| a.len()).unwrap_or(0),
                "exports": c["exports"],
            })
        });

    json!({
        "ok": true,
        "kind": "auto_run",
        "path": dir.to_string_lossy(),
        "status": res.get("status").and_then(Value::as_str).unwrap_or("ok"),
        "frame": frame,
        "cameras": res["cameras"].as_array().map(|a| a.len()).unwrap_or(0),
        "geometry": res["geometry"],
        "mesh": res["mesh"],
        "cad": cad_summary.or_else(|| res.get("cad").cloned()),
        "hasTiles": has_tiles,
        "hasReport": has_report,
        "runtime": res["runtime"],
        "scene": res["scene"],
        "warnings": res["warnings"],
        "wallSeconds": res["cost"]["wallSeconds"],
        "files": files,
        "nextCommands": next_cmds,
    })
}

fn inspect_input_dir(dir: &Path) -> Value {
    let frames_dir = if dir.join("frames").is_dir() { dir.join("frames") } else { dir.to_path_buf() };
    let mut images = vec![];
    let mut videos = vec![];
    if let Ok(rd) = std::fs::read_dir(&frames_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if !p.is_file() {
                continue;
            }
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
            if matches!(ext.as_str(), "png" | "jpg" | "jpeg") {
                images.push(p);
            } else if matches!(ext.as_str(), "mp4" | "mov" | "mkv" | "webm" | "avi") {
                videos.push(p);
            }
        }
    }
    images.sort();
    videos.sort();
    let sample_res = images.first().and_then(|p| image_size(&p.to_string_lossy()).ok());
    let has_masks = dir.join("masks").is_dir();
    let has_intrinsics = dir.join("intrinsics.json").is_file();
    let has_inputs = dir.join("inputs.json").is_file();
    let p = dir.display();
    let next = if !images.is_empty() {
        format!(
            "sight auto --input {p} --out {p}-out --quality standard --mesh --cad --tiles --render --report"
        )
    } else if !videos.is_empty() {
        format!("sight auto --video {p} --out {p}-out --mesh --cad --tiles --render --report")
    } else {
        format!("Place PNG/JPG frames in {p}/frames/ or pass --video <file>")
    };
    json!({
        "ok": true,
        "kind": "capture_directory",
        "path": dir.to_string_lossy(),
        "imageCount": images.len(),
        "videoCount": videos.len(),
        "sampleResolution": sample_res,
        "hasMasks": has_masks,
        "hasIntrinsics": has_intrinsics,
        "hasInputs": has_inputs,
        "nextCommands": [next],
    })
}

pub fn inspect_path(target: &str, ctx: &Ctx) -> R<Value> {
    let path = Path::new(target);
    if !path.exists() {
        return Err(crate::Error::InvalidInput(format!("{target}: no such file or directory")));
    }
    if path.is_dir() {
        let res_p = path.join("result.json");
        if res_p.is_file() {
            let txt = std::fs::read_to_string(&res_p).map_err(|e| crate::Error::io(res_p.as_path(), e))?;
            let res: Value = crate::json::from_str(&txt).map_err(|e| format!("{}: {e}", res_p.display()))?;
            return Ok(inspect_auto_dir(path, &res));
        }
        return Ok(inspect_input_dir(path));
    }

    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
    match ext.as_str() {
        "ply" => {
            let mut stats = crate::query::run(
                &["query".into(), target.into(), "stats".into()],
                &IndexMap::new(),
                &ctx.priors,
            )?;
            let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            stats["kind"] = json!("point_cloud");
            stats["bytes"] = json!(bytes);
            stats["nextCommands"] = json!([
                format!("sight render {target} --views sheet"),
                format!("sight cad {target} --out cad-out --step --dxf"),
                format!("sight mesh {target} --out mesh.glb"),
                format!("sight tile --input {target} --out tiles"),
                format!("sight report {target} --out report.html"),
            ]);
            Ok(stats)
        }
        "glb" | "stl" | "obj" => inspect_mesh_file(path),
        "mp4" | "mov" | "m4v" | "webm" | "mkv" => {
            let mut movie = crate::video::Movie::open(path)?;
            let metadata = match movie.telemetry() {
                Ok(t) => json!({
                    "gyroSamples":t.gyro.len(), "accelerometerSamples":t.accel.len(),
                    "gyroUnits":t.gyro.first().map(|s|s.units.as_str()),
                    "gyroOrientation":t.gyro.first().and_then(|s|s.orientation.as_deref()),
                    "djiFocalPixels":t.dji.as_ref().and_then(|d|d.focal_pixels),
                    "djiReadoutTicks":t.dji.as_ref().and_then(|d|d.readout_ticks),
                    "djiImuHz":t.dji.as_ref().and_then(|d|d.imu_rate_hz),
                    "djiAttitudePackets":t.dji.as_ref().map_or(0,|d|d.attitudes.len()),
                    "fieldCount":t.fields.len(), "unsupportedTracks":t.unsupported,
                    "timing":"packet-interpolated"
                }),
                Err(e) => json!({"error":e}),
            };
            Ok(json!({"ok":true, "kind":"video", "path":target,
                "codec":String::from_utf8_lossy(&movie.video.codec).into_owned(),
                "durationS":movie.duration, "rotation":movie.video.rotation,
                "samples":movie.video.samples.len(),
                "syncSamples":movie.video.samples.iter().filter(|s|s.sync).count(),
                "telemetry":metadata}))
        }
        "png" | "jpg" | "jpeg" => {
            let img = load_img(target)?;
            let metadata = crate::codec::read_metadata(path)?;
            let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            Ok(json!({
                "ok": true,
                "kind": "image",
                "focalMm": metadata.focal_mm,
                "focal35mm": metadata.focal_35mm,
                "focalPxHint": metadata.focal_px(img.w, img.h),
                "path": target,
                "width": img.w,
                "height": img.h,
                "aspectRatio": ((img.w as f64 / img.h.max(1) as f64) * 1000.0).round() / 1000.0,
                "meanLuma": (img.mean_luma() * 10.0).round() / 10.0,
                "bytes": bytes,
                "nextCommands": [
                    format!("sight look {target}"),
                    format!("sight init scene.json && sight view scene.json a --frame {target}"),
                ],
            }))
        }
        "json" => {
            let raw = std::fs::read_to_string(path).map_err(|e| format!("{target}: {e}"))?;
            let clean = crate::priors::strip_bom(&raw);
            let v: Value = crate::json::from_str(clean).map_err(|e| format!("{target}: {e}"))?;
            if v.get("schema").and_then(Value::as_str) == Some("sight.cad/1") {
                let mut by_type: IndexMap<String, usize> = IndexMap::new();
                if let Some(arr) = v["primitives"].as_array() {
                    for p in arr {
                        let t = p["type"].as_str().unwrap_or("unknown").to_string();
                        *by_type.entry(t).or_default() += 1;
                    }
                }
                return Ok(json!({
                    "ok": true,
                    "kind": "cad",
                    "schema": "sight.cad/1",
                    "path": target,
                    "units": v["units"],
                    "frame": v["frame"],
                    "counts": by_type,
                    "dimensions": v["dimensions"],
                    "relationshipCount": v["relationships"].as_array().map(|a| a.len()).unwrap_or(0),
                    "exports": v["exports"],
                }));
            }
            if v.get("format").and_then(Value::as_str) == Some("sight-tiles") {
                return Ok(json!({
                    "ok": true,
                    "kind": "tileset",
                    "path": target,
                    "points": v["points"],
                    "bounds": v["bounds"],
                    "encoding": v["encoding"],
                    "files": v["files"],
                    "nodes": v["nodes"]["points"].as_array().map(|a| a.len()).unwrap_or(0),
                }));
            }
            if v.get("frame").is_some() && (v.get("cameras").is_some() || v.get("status").is_some()) {
                let dir = path.parent().unwrap_or_else(|| Path::new("."));
                return Ok(inspect_auto_dir(dir, &v));
            }
            if let Ok(sc) = load_scene(target) {
                let sz = crate::cli::sizes(&sc, target).ok();
                return Ok(json!({
                    "ok": true,
                    "kind": "metrology_scene",
                    "path": target,
                    "views": sc.views.keys().collect::<Vec<_>>(),
                    "points": sc.points.len(),
                    "bars": sc.bars.len(),
                    "rects": sc.rects.len(),
                    "circles": sc.circles.len(),
                    "cylinders": sc.cylinders.len(),
                    "measures": sc.measures.iter().map(|m| m.label()).collect::<Vec<_>>(),
                    "next": next_step(ctx, &sc, target, sz.as_ref()),
                }));
            }
            Ok(json!({
                "ok": true,
                "kind": "json",
                "path": target,
                "topKeys": v.as_object().map(|m| m.keys().cloned().collect::<Vec<_>>()).unwrap_or_default(),
            }))
        }
        _ => {
            let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            Ok(json!({ "ok": true, "kind": "file", "path": target, "extension": ext, "bytes": bytes }))
        }
    }
}

mod catalog;
mod guide;
pub use catalog::command_catalog;
pub use guide::guide;
pub fn schema_json(cmd: Option<&str>) -> R<Value> {
    let all = command_catalog();
    if let Some(name) = cmd {
        if let Some(found) = all.iter().find(|c| c["name"].as_str() == Some(name)) {
            return Ok(json!({ "ok": true, "version": VERSION, "command": found }));
        }
        return Err(crate::Error::InvalidInput(format!(
            "no schema for command \"{name}\" (run `sight schema` to list all)"
        )));
    }
    Ok(json!({
        "ok": true,
        "version": VERSION,
        "exitCodes": {"0":"completed", "1":"command or requested output failed", "2":"unavailable", "3":"strict reliability check failed"},
        "globalFlags": {
            "--pretty": "Pretty-print JSON output",
            "--device auto|gpu|cpu": "Select the compute backend",
            "--ffmpeg": "Decode VP9 and AV1 video in MP4, WebM or MKV through an external FFmpeg process",
            "--strict": "Exit 3 on blocked or review results from solve, explain or auto",
            "--no-solve": "Save scene changes without running the joint solver",
            "--full": "Include full point/bar/camera breakdown in solve output",
            "--priors <file>": "Load additional physical object priors JSON (repeatable)"
        },
        "count": all.len(),
        "commands": all,
    }))
}

pub fn command_help(cmd: &str) -> Option<String> {
    if cmd == "bench" {
        return Some(crate::bench::USAGE.to_owned());
    }
    let all = command_catalog();
    let c = all.into_iter().find(|x| x["name"].as_str() == Some(cmd))?;
    let mut s = format!(
        "sight {} — {}\n\nUsage:\n  {}\n",
        cmd,
        c["summary"].as_str().unwrap_or(""),
        c["usage"].as_str().unwrap_or("")
    );
    if let Some(flags) = c.get("flags").and_then(Value::as_object) {
        s.push_str("\nFlags:\n");
        for (k, v) in flags {
            s.push_str(&format!("  {k:<18} {}\n", v.as_str().unwrap_or("")));
        }
    }
    let schema = &c["inputSchema"];
    if let Some(fields) = schema["properties"].as_object() {
        s.push_str("\nRequest JSON (use - for stdin):\n");
        for (key, field) in fields {
            let required = schema["required"]
                .as_array()
                .is_some_and(|keys| keys.iter().any(|v| v.as_str() == Some(key.as_str())));
            let kind = field["type"].as_str().unwrap_or("value");
            let label = if required { "required" } else { "optional" };
            s.push_str(&format!("  {key:<18} {kind:<8} {label}\n"));
        }
    }
    if let Some(subs) = c.get("subqueries").and_then(Value::as_object) {
        s.push_str("\nSubqueries:\n");
        for (k, v) in subs {
            s.push_str(&format!("  {k:<32} {}\n", v.as_str().unwrap_or("")));
        }
    }
    if let Some(ex) = c.get("examples").and_then(Value::as_array) {
        s.push_str("\nExamples:\n");
        for e in ex {
            if let Some(line) = e.as_str() {
                s.push_str(&format!("  {line}\n"));
            }
        }
    }
    Some(s)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

pub fn suggest_command(input: &str) -> Option<String> {
    command_catalog()
        .iter()
        .filter_map(|command| command["name"].as_str())
        .chain(std::iter::once("help"))
        .map(|k| (edit_distance(input, k), k))
        .filter(|&(d, _)| d <= 3)
        .min_by_key(|&(d, _)| d)
        .map(|(_, k)| k.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_and_fuzzy_suggestions_work() {
        let s = schema_json(None).unwrap();
        assert!(s["count"].as_u64().unwrap() >= 15);
        let q = schema_json(Some("query")).unwrap();
        assert_eq!(q["command"]["name"], "query");
        assert_eq!(suggest_command("qury").as_deref(), Some("query"));
        assert_eq!(suggest_command("rendr").as_deref(), Some("render"));
        assert_eq!(suggest_command("insepct").as_deref(), Some("inspect"));
        assert!(command_help("render").unwrap().contains("--views"));
    }

    #[test]
    fn doctor_reports_core_capabilities() {
        let priors = Priors::load(&[]).unwrap();
        let d = doctor(&priors);
        assert_eq!(d["ok"], true);
        assert_eq!(d["capabilities"]["zeroGpuRender3d"], true);
        assert_eq!(d["capabilities"]["mcpServer"], true);
        assert!(d["sight"]["priorsLoaded"].as_u64().unwrap() > 10);
    }
}
