use crate::auto_types::*;
use crate::json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

mod cloud_evidence;
mod diagnostics;
pub mod export;
mod sparse;

pub const RESULT_FILE: &str = "result.json";
const MESH_TARGET_TRIANGLES: usize = 1_000_000;

pub fn parse_args(flags: &crate::json::IndexMap<String, Option<String>>) -> crate::error::Result<AutoArgs> {
    let videos = flags.get("video").and_then(Option::as_ref).map(PathBuf::from).into_iter().collect();
    parse_inputs(flags, videos)
}

pub fn parse_inputs(
    flags: &crate::json::IndexMap<String, Option<String>>,
    videos: Vec<PathBuf>,
) -> crate::error::Result<AutoArgs> {
    if videos.iter().any(|v| v.as_os_str().is_empty()) {
        return Err("--video requires a nonempty local path".into());
    }
    let path = |k: &str| flags.get(k).and_then(|v| v.as_deref()).map(PathBuf::from);
    let out = path("out").ok_or("sight auto: give --out <dir>")?;
    let input = path("input");
    let video = videos.first().cloned();
    if input.is_none() && video.is_none() {
        return Err("sight auto: give --input <dir> (or --video <local file or directory>)".into());
    }
    let video_height = match flags.get("video-height").and_then(|v| v.as_deref()) {
        Some(s) => Some(
            s.trim_end_matches('p')
                .parse::<u32>()
                .map_err(|_| format!("--video-height \"{s}\" is not a height in pixels"))?,
        ),
        None => None,
    };
    let quality = match flags.get("quality") {
        Some(Some(s)) => crate::dense::DenseQuality::parse(s)
            .ok_or_else(|| format!("--quality \"{s}\" is not draft, standard, high or ultra"))?,
        Some(None) => return Err("--quality needs draft, standard, high or ultra".into()),
        None => Default::default(),
    };
    let max_frames = match flags.get("max-frames").and_then(|v| v.as_deref()) {
        Some(s) => Some(s.parse::<usize>().map_err(|_| format!("--max-frames \"{s}\" is not a count"))?),
        None => None,
    };
    let video_start_s = match flags.get("start").and_then(|v| v.as_deref()) {
        Some(s) => Some(crate::ingest::parse_timestamp_s(s)?),
        None => None,
    };
    let video_end_s = match flags.get("end").and_then(|v| v.as_deref()) {
        Some(s) => Some(crate::ingest::parse_timestamp_s(s)?),
        None => None,
    };
    if matches!(flags.get("control"), Some(None)) {
        return Err("--control needs a file".into());
    }
    let args = AutoArgs {
        control: path("control"),
        input,
        out,
        requests: path("requests"),
        footprints: path("footprints"),
        masks: path("masks"),
        intrinsics: path("intrinsics"),
        video,
        max_frames,
        mesh: flags.contains_key("mesh"),
        cad: flags.contains_key("cad"),
        videos,
        video_height,
        video_start_s,
        video_end_s,
        quality,
        progress: flags.contains_key("progress"),
        frame_lenses: flags.contains_key("frame-lenses"),
        sparse_only: flags.contains_key("sparse-only"),
        focal_prior: match flags.get("focal-prior") {
            Some(v) => Some(crate::ba::FocalPrior::parse(v.as_deref().unwrap_or_default())?),
            None => None,
        },
        roi: match flags.get("roi") {
            Some(None) => return Err("--roi needs a JSON file".into()),
            Some(Some(s)) if s.is_empty() => return Err("--roi needs a JSON file".into()),
            _ => path("roi"),
        },
    };
    sparse::check_args(&args)?;
    Ok(args)
}

struct Stages {
    start: Instant,
    timings: crate::json::Map<String, Value>,
    warnings: Vec<String>,
    progress: bool,
    model: Option<export::ModelDocument>,
}

impl Stages {
    fn time<T>(&mut self, name: &str, f: impl FnOnce() -> T) -> T {
        if self.progress {
            eprintln!(
                "{}",
                json!({ "event": "stage", "stage": name, "status": "start", "elapsedSeconds": (self.start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0 })
            );
        }
        let t0 = Instant::now();
        let r = f();
        let dt = t0.elapsed().as_secs_f64();
        self.timings.insert(name.into(), json!(dt));
        if self.progress {
            eprintln!(
                "{}",
                json!({ "event": "stage", "stage": name, "status": "done", "seconds": (dt * 1000.0).round() / 1000.0, "elapsedSeconds": (self.start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0 })
            );
        }
        r
    }
    fn soft<T>(&mut self, name: &str, r: crate::error::Result<T>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                self.warnings.push(format!("{name}: {e}"));
                None
            }
        }
    }
    fn cost(&self) -> AutoCost {
        let s = self.start.elapsed().as_secs_f64();
        AutoCost {
            wall_seconds: Some(s),
            tool_wall_seconds: Some(s),
            guidance_wall_seconds: Some(0.0),
            agent_turns: Some(0),
            agent_output_tokens: Some(0),
        }
    }
}

fn finite3(v: &[f64; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn unregistered_model(packet: &IngestedPacket) -> SparseModel {
    let k = packet.intrinsics.clone().unwrap_or_default();
    let poses = packet
        .frames
        .iter()
        .enumerate()
        .map(|(i, f)| CameraPose {
            frame_idx: i,
            id: f.id.clone(),
            r_w2c: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            focal: if k.focal > 0.0 { k.focal } else { 1.2 * f.width.max(f.height) as f64 },
            cx: if k.focal > 0.0 { k.cx } else { (f.width as f64 - 1.0) / 2.0 },
            cy: if k.focal > 0.0 { k.cy } else { (f.height as f64 - 1.0) / 2.0 },
            k1: k.k1,
            k2: k.k2,
            p1: k.p1,
            p2: k.p2,
            ..Default::default()
        })
        .collect();
    let mut model =
        SparseModel { poses, notes: vec!["texture SfM produced no model".into()], ..Default::default() };
    crate::ba::self_cal::hold_prior(packet, &mut model);
    model
}

fn sparse_cloud(model: &SparseModel) -> DenseCloud {
    let points = model
        .tracks
        .iter()
        .filter(|t| finite3(&t.xyz))
        .map(|t| DensePoint {
            xyz: [t.xyz[0] as f32, t.xyz[1] as f32, t.xyz[2] as f32],
            normal: [0.0; 3],
            rgb: t.rgb,
            sigma_m: (t.cov[0] + t.cov[4] + t.cov[8]).max(0.0).sqrt() as f32,
        })
        .collect();
    DenseCloud { points, faces: vec![], kind: "sparse SfM".into() }
}

fn cameras(model: &SparseModel) -> Vec<AutoCamera> {
    let mut seen = HashSet::new();
    model
        .poses
        .iter()
        .filter(|p| p.registered)
        .filter_map(|p| {
            let center = p.center();
            let q = p.qxyzw();
            if p.id.is_empty() || !finite3(&center) || !seen.insert(p.id.clone()) {
                return None;
            }
            Some(AutoCamera { id: p.id.clone(), center, qxyzw: q.iter().all(|v| v.is_finite()).then_some(q) })
        })
        .collect()
}

fn clean_dimensions(dims: Vec<AutoDimension>) -> Vec<AutoDimension> {
    let mut seen = HashSet::new();
    dims.into_iter()
        .filter(|d| !d.id.is_empty() && d.value_m.is_finite() && seen.insert(d.id.clone()))
        .map(|mut d| {
            d.error_m = d.error_m.filter(|e| e.is_finite() && *e >= 0.0);
            d
        })
        .collect()
}

fn clean_elements(els: Vec<AutoElement>) -> Vec<AutoElement> {
    let mut seen = HashSet::new();
    els.into_iter()
        .filter(|e| {
            !e.id.is_empty() && !e.kind.is_empty() && finite3(&e.center_m) && seen.insert(e.id.clone())
        })
        .collect()
}

fn write_json(path: &Path, v: &Value) -> crate::error::Result<()> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| crate::Error::io(dir, e))?;
        }
    }
    Ok(std::fs::write(path, crate::json::to_string_pretty(v)?)
        .map_err(|e| format!("{}: {e}", path.display()))?)
}

fn unavailable(st: &Stages, reason: String) -> Value {
    let mut u = AutoUnavailable::new(reason);
    u.cost = Some(st.cost());
    u.runtime = Some(
        json!({ "version": env!("CARGO_PKG_VERSION"), "stageSeconds": st.timings, "warnings": st.warnings }),
    );
    crate::json::to_value(u)
        .unwrap_or_else(|_| json!({ "status": "unavailable", "reason": "serialization failed" }))
}

pub const MESH_FILE: &str = "mesh.glb";

fn surface_mesh(cloud: &DenseCloud, path: &Path) -> crate::error::Result<AutoMesh> {
    let (mesh, kind) = if !cloud.faces.is_empty() {
        (crate::mesh::from_faces(cloud), "visual hull mesh")
    } else {
        let opt =
            crate::mesh::MeshOptions { target_triangles: Some(MESH_TARGET_TRIANGLES), ..Default::default() };
        (crate::mesh::reconstruct(&cloud.points, &opt)?.0, "surface mesh")
    };
    crate::mesh::write_glb(path, &mesh)?;
    Ok(AutoMesh {
        path: MESH_FILE.into(),
        kind: kind.into(),
        vertices: mesh.positions.len(),
        triangles: mesh.triangles.len(),
    })
}

const OUTLINE_WARNING: &str = "Too little photo overlap to solve the cameras from surface detail, so they were estimated from the object's outline first. They can be badly wrong even when silhouetteIou is high. Add overlapping photos, or check a known dimension.";

pub fn is_specimen(packet: &IngestedPacket, model: &SparseModel) -> bool {
    packet.full_optical && matches!(model.frame, FrameKind::ArbitraryScale)
}

fn load_roi(args: &AutoArgs) -> crate::error::Result<Option<crate::dense::RoiSpec>> {
    args.roi
        .clone()
        .or_else(|| args.input.as_ref().map(|r| r.join(crate::dense::ROI_FILE)).filter(|p| p.is_file()))
        .map(|p| crate::dense::RoiSpec::from_file(&p))
        .transpose()
}

fn pipeline(args: &AutoArgs, st: &mut Stages) -> crate::error::Result<Value> {
    let mut control = crate::fusion::control::Stage::load(args)?;
    let roi = if args.sparse_only { None } else { load_roi(args)? };
    let packet = st.time("ingest", || crate::ingest::ingest_packet(args))?;
    crate::ba::self_cal::prior_of(&packet)?;
    if packet.frames.is_empty() {
        return Err("no frames found in the input packet".into());
    }
    sparse::check_packet(args, &packet)?;
    let fm = st.time("features", || crate::features::extract_and_match(&packet));
    let fm = st.soft("features", fm);
    let sparse = match &fm {
        Some((feats, matches)) => {
            let r = st.time("sfm", || crate::sfm::reconstruct_sparse(&packet, feats, matches));
            st.soft("sfm", r)
        }
        None => None,
    };
    let outline_start = sparse.is_none();
    let mut model = match sparse {
        Some(mut m) => {
            let r = st.time("ba", || {
                crate::ba::bundle_adjust_with_frame_lenses(&packet, &mut m, args.frame_lenses)
            });
            st.soft("ba", r);
            m
        }
        None => unregistered_model(&packet),
    };
    let late = roi.is_none() && control.waits_for_hull(&packet, &model);
    if !late {
        let r = st.time("fusion", || control.run(&packet, &mut model));
        st.soft("fusion", r);
    }
    let mut roi_report = None;
    let mut evidence = cloud_evidence::CloudEvidence::default();
    let (hull, dense) = if let Some(spec) = &roi {
        // A requested region never falls back to the whole scene.
        if model.registered_count() >= 1 {
            let (cloud, report) = st.time("dense", || {
                crate::dense::reconstruct_dense_in_roi_with_evidence(&packet, &model, args.quality, spec)
                    .map(|(c, r)| (evidence.take(c), r))
            })?;
            roi_report = Some(report);
            (None, Some(cloud))
        } else {
            (None, None)
        }
    } else if packet.has_masks {
        let pre_feats = fm.as_ref().map(|(f, _)| f.as_slice());
        let r = st.time("hull", || {
            crate::hull::solve_silhouette_poses_and_hull_with_features(&packet, &mut model, None, pre_feats)
        });
        let mut hull = st.soft("hull", r).flatten().filter(|h| !h.cloud.points.is_empty());
        if late {
            let r = st.time("fusion", || control.run_after_hull(&packet, &mut model, hull.as_mut()));
            st.soft("fusion", r);
        }
        let dense = if model.registered_count() >= 2 {
            if let Some(h) = hull.as_ref() {
                let r = st.time("dense", || {
                    crate::dense::reconstruct_dense_with_hull_evidence(&packet, &model, h, args.quality)
                        .map(|(c, note)| (evidence.take(c), note))
                });
                st.soft("dense", r).and_then(|(c, note)| {
                    if !note.is_empty() {
                        model.notes.push(note);
                    }
                    (!c.points.is_empty()).then_some(c)
                })
            } else {
                let r = st.time("dense", || {
                    crate::dense::reconstruct_dense_with_evidence(&packet, &model, args.quality)
                        .map(|c| evidence.take(c))
                });
                st.soft("dense", r).filter(|c| !c.points.is_empty())
            }
        } else {
            None
        };
        (hull, dense)
    } else {
        let dense = if model.registered_count() >= 2 && !args.sparse_only {
            let r = st.time("dense", || {
                crate::dense::reconstruct_dense_with_evidence(&packet, &model, args.quality)
                    .map(|c| evidence.take(c))
            });
            st.soft("dense", r).filter(|c| !c.points.is_empty())
        } else {
            None
        };
        (None, dense)
    };
    if outline_start && hull.is_some() {
        st.warnings.push(OUTLINE_WARNING.into());
    }
    let mut capture_diagnostics = diagnostics::screen(
        &packet,
        &model,
        fm.as_ref().map_or(&[], |(sets, _)| sets.as_slice()),
        &mut st.warnings,
    );
    crate::ba::self_cal::publish(&model, &mut capture_diagnostics);
    let cams = cameras(&model);
    if cams.is_empty() {
        return Err(crate::Error::Geometry(format!(
            "no camera registered from {} frames",
            packet.frames.len()
        )));
    }
    let (cloud, hull_iou, source) = match (hull, dense) {
        (Some(h), Some(d)) => {
            let source = if d.kind == "visual hull" { "visual hull" } else { "stereo with visual hull" };
            (d, Some(h.silhouette_iou), source)
        }
        (Some(h), None) => (h.cloud, Some(h.silhouette_iou), "visual hull"),
        (None, Some(d)) => (d, None, "stereo"),
        (None, None) => (sparse_cloud(&model), None, "sparse SfM"),
    };
    if source == "visual hull" {
        st.warnings
            .push("No stereo points retained. The visual hull cannot resolve hidden concavities.".into());
    }
    let geometry_kind = if cloud.kind == "sparse SfM" { "sparse SfM" } else { "dense MVS" };
    let specimen = is_specimen(&packet, &model);
    let scene = crate::orient::scene_frame(&model);
    st.model =
        export::build(&packet, &model, fm.as_ref().map_or(&[], |(sets, _)| sets.as_slice()), scene.as_ref());
    let measured = if cloud.points.is_empty() || args.sparse_only {
        None
    } else {
        let r = st.time("measure", || crate::measure::measure_model(&packet, &model, &cloud));
        st.soft("measure", r)
    };
    let geometry = if cloud.points.is_empty() {
        None
    } else {
        let name = if geometry_kind == "dense MVS" { "dense.ply" } else { "sparse.ply" };
        let r = st.time("write", || write_ply(&args.out.join(name), &cloud.points, &cloud.faces));
        st.soft("geometry", r).map(|_| AutoGeometry { path: name.into(), kind: geometry_kind.into() })
    };
    evidence.write(st, &args.out, &cloud, geometry.as_ref());
    let mesh = if args.mesh && geometry.is_some() {
        let r = st.time("mesh", || surface_mesh(&cloud, &args.out.join(MESH_FILE)));
        st.soft("mesh", r)
    } else {
        None
    };
    let cad = match &geometry {
        Some(g) if args.cad => {
            let r = st.time("cad", || {
                let context =
                    crate::cad::SceneContext::new(scene.clone(), &cams).with_lens(&capture_diagnostics);
                crate::cad::run_for_auto(&cloud.points, &args.out, model.frame.as_str(), &g.path, context)
            });
            st.soft("cad", r)
        }
        _ => None,
    };
    let (elements, dimensions) = measured.unwrap_or_default();
    let elements = clean_elements(elements);
    let dimensions = if specimen { vec![] } else { clean_dimensions(dimensions) };
    let mut warnings = packet.warnings.clone();
    warnings.extend(st.warnings.iter().cloned());
    let result = AutoResult {
        frame: model.frame,
        cameras: Some(cams),
        controls: control.controls(),
        dimensions: (!dimensions.is_empty()).then_some(dimensions),
        elements: (!elements.is_empty()).then_some(elements),
        measurement_protocol: (specimen && geometry.is_some()).then(|| "specimen-envelope".to_string()),
        geometry,
        mesh,
        cost: Some(st.cost()),
        full_optical: Some(packet.full_optical),
        binary_sha256: None,
        cad,
        warnings: (!warnings.is_empty()).then_some(warnings),
        runtime: Some(json!({
            "version": env!("CARGO_PKG_VERSION"),
            "frames": packet.frames.len(),
            "registered": model.registered_count(),
            "tracks": model.tracks.len(),
            "inlierTracks": model.inlier_tracks,
            "captureDiagnostics": capture_diagnostics,
            "meanReprojPx": if model.mean_reproj_px.is_finite() && !model.tracks.is_empty() { json!(model.mean_reproj_px) } else { Value::Null },
            "geometryPoints": cloud.points.len(),
            "geometrySource": source,
            "denseQuality": args.quality.as_str(),
            "computeBackend": crate::gpu::GpuContext::global().filter(|_| roi_report.is_none()).map(|g| format!("gpu:{}", g.info.name)).unwrap_or_else(|| "cpu".into()),
            "silhouetteIouSource": hull_iou.map(|_| "visual hull before stereo fusion"),
            "silhouetteIou": hull_iou.filter(|v| v.is_finite()),
            "stageSeconds": st.timings,
            "notes": model.notes,
        })),
        scene,
    };
    let mut result = crate::json::to_value(&result)?;
    if let Some(report) = roi_report {
        result["runtime"]["roi"] = report;
    }
    evidence.describe(&mut result);
    control.attach(&args.out, &mut result)?;
    Ok(result)
}

pub fn run(args: &AutoArgs) -> crate::error::Result<Value> {
    let mut st = Stages {
        start: Instant::now(),
        timings: crate::json::Map::new(),
        warnings: vec![],
        progress: args.progress,
        model: None,
    };
    let mut out = match pipeline(args, &mut st) {
        Ok(mut v) => {
            v["cost"] = crate::json::to_value(st.cost())?;
            v
        }
        Err(reason) => {
            let _ = crate::dense::clear_evidence(&args.out);
            let mut result = unavailable(&st, reason.to_string());
            result["errorCode"] = json!(reason.code());
            result
        }
    };
    out["reliability"] = crate::reliability::Assessment::reconstruction(&out).json();
    let model = export::publish(&args.out, st.model.take(), &out["reliability"])?;
    let path = args.out.join(RESULT_FILE);
    write_json(&path, &out)?;
    let mut summary = json!({
        "ok": out.get("status").is_none(),
        "reliability": out.get("reliability"),
        "warnings": out.get("warnings"),
        "result": path.to_string_lossy(),
        "frame": out.get("frame"),
        "cameras": out.get("cameras").and_then(Value::as_array).map(|a| a.len()),
        "geometry": out.get("geometry"),
        "mesh": out.get("mesh"),
        "status": out.get("status"),
        "reason": out.get("reason"),
        "wallSeconds": out["cost"]["wallSeconds"],
    });
    if let Some(model) = model {
        summary["model"] = json!(model);
    }
    crate::fusion::control::summarize(&out, &mut summary);
    if let Some(code) = out.get("errorCode") {
        summary["errorCode"] = code.clone();
    }
    if out.get("status").is_none() {
        for (key, requested) in [("mesh", args.mesh), ("cad", args.cad)] {
            if requested {
                summary[key] = out.get(key).cloned().unwrap_or_else(||
                    json!({"ok":false, "error":format!("Requested {key} output missing. Check geometry and warnings.")})
                );
                if summary[key]["ok"] == false {
                    summary["ok"] = json!(false);
                }
            }
        }
    }
    Ok(summary)
}

pub fn write_tiles(out_dir: &Path, summary: &mut Value) {
    let Some(name) = summary["geometry"]["path"].as_str().map(String::from) else {
        summary["tiles"] = json!({ "ok": false, "error": "no geometry to tile" });
        return;
    };
    let opts = crate::tiles::TileOptions::new(out_dir.join(&name), out_dir.join("tiles"));
    let report = match crate::tiles::tile(&opts) {
        Ok(mut r) => {
            r["path"] = json!(format!("tiles/{}", crate::tiles::TILESET_FILE));
            r
        }
        Err(e) => json!({ "ok": false, "error": e }),
    };
    let path = out_dir.join(RESULT_FILE);
    if let Some(mut result) =
        std::fs::read_to_string(&path).ok().and_then(|t| crate::json::from_str::<Value>(&t).ok())
    {
        if result.get("runtime").is_some_and(Value::is_object) {
            result["runtime"]["tiles"] = report.clone();
            let _ = write_json(&path, &result);
        }
    }
    summary["tiles"] = report;
}

pub fn write_renders(out_dir: &Path, summary: &mut Value) {
    if summary["geometry"]["path"].as_str().is_none() {
        summary["renders"] = json!({ "ok": false, "error": "no geometry to render" });
        return;
    }
    let sheet_path = out_dir.join("render-sheet.png");
    let modes_path = out_dir.join("render-modes.png");
    let mut flags = crate::json::IndexMap::new();
    flags.insert("views".into(), Some("sheet".into()));
    flags.insert("out".into(), Some(sheet_path.to_string_lossy().into()));
    let sheet = crate::render::parse_args(&["render".into(), out_dir.to_string_lossy().into()], &flags)
        .and_then(|a| crate::render::run(&a));
    flags.insert("views".into(), Some("modes".into()));
    flags.insert("out".into(), Some(modes_path.to_string_lossy().into()));
    let modes = crate::render::parse_args(&["render".into(), out_dir.to_string_lossy().into()], &flags)
        .and_then(|a| crate::render::run(&a));
    summary["renders"] = json!({
        "ok": sheet.is_ok() && modes.is_ok(),
        "sheet": sheet.ok().and_then(|v| v["out"].as_str().map(String::from)),
        "modes": modes.ok().and_then(|v| v["out"].as_str().map(String::from)),
    });
}

pub fn write_report(out_dir: &Path, summary: &mut Value) {
    if summary["geometry"]["path"].as_str().is_none() {
        summary["report"] = json!({ "ok": false, "error": "no geometry for report" });
        return;
    }
    let report_path = out_dir.join("report.html");
    let mut flags = crate::json::IndexMap::new();
    flags.insert("out".into(), Some(report_path.to_string_lossy().into()));
    let res = crate::report::parse_args(&["report".into(), out_dir.to_string_lossy().into()], &flags)
        .and_then(|a| crate::report::run(&a));
    summary["report"] = match res {
        Ok(v) => v,
        Err(e) => json!({ "ok": false, "error": e }),
    };
}

pub fn write_splat(out_dir: &Path, input_dir: Option<&Path>, summary: &mut Value) {
    if summary["geometry"]["path"].as_str().is_none() {
        summary["splat"] = json!({ "ok": false, "error": "no geometry for 3DGS" });
        return;
    }
    let mut flags = crate::json::IndexMap::new();
    flags.insert("out".into(), Some(out_dir.join("splat").to_string_lossy().into()));
    if let Some(inp) = input_dir {
        flags.insert("frames".into(), Some(inp.to_string_lossy().into()));
    }
    let res = crate::splat::parse_args(&["splat".into(), out_dir.to_string_lossy().into()], &flags)
        .and_then(|a| crate::splat::run(&a));
    summary["splat"] = match res {
        Ok(v) => v,
        Err(e) => json!({ "ok": false, "error": e }),
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flags(kv: &[(&str, &str)]) -> crate::json::IndexMap<String, Option<String>> {
        kv.iter().map(|(k, v)| (k.to_string(), Some(v.to_string()))).collect()
    }

    #[test]
    fn fallback_cameras_hold_the_focal_prior() {
        let frame = crate::auto_types::FrameEntry { width: 1280, height: 720, ..Default::default() };
        let packet = IngestedPacket {
            frames: vec![frame; 2],
            focal_prior: Some(crate::ba::FocalPrior { focal_px: 3000.0, sigma_rel: 0.03 }),
            ..Default::default()
        };
        let model = unregistered_model(&packet);
        assert!(model.poses.iter().all(|p| p.focal == 3000.0));
        assert_eq!(model.calibration[0].verdict, crate::ba::Verdict::PriorDominated);
    }

    #[test]
    fn parses_contract_flags() {
        let a = parse_args(&flags(&[
            ("input", "in"),
            ("out", "o"),
            ("requests", "r.json"),
            ("masks", "m"),
            ("max-frames", "12"),
        ]))
        .unwrap();
        assert_eq!(a.input, Some(PathBuf::from("in")));
        assert_eq!(a.out, PathBuf::from("o"));
        assert_eq!(a.requests, Some(PathBuf::from("r.json")));
        assert_eq!(a.masks, Some(PathBuf::from("m")));
        assert_eq!(a.max_frames, Some(12));
        assert_eq!(a.quality, crate::dense::DenseQuality::Standard);
        for name in ["draft", "standard", "high", "ultra"] {
            let a = parse_args(&flags(&[("input", "in"), ("out", "o"), ("quality", name)])).unwrap();
            assert_eq!(a.quality.as_str(), name);
        }
        assert!(parse_args(&flags(&[("input", "in"), ("out", "o"), ("quality", "best")])).is_err());
        assert!(parse_args(&flags(&[("input", "in")])).is_err());
        assert!(parse_args(&flags(&[("out", "o")])).is_err());
    }

    #[test]
    fn video_flag_repeats_and_takes_a_height_cap() {
        let argv: Vec<String> = [
            "auto",
            "--video",
            "a.mp4",
            "--video",
            "https://example.com/v",
            "--out",
            "o",
            "--video-height",
            "720p",
            "--max-frames",
            "40",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let parsed = crate::cli::parse(&argv);
        let a = parse_inputs(&parsed.flags, parsed.videos).unwrap();
        assert_eq!(a.videos, vec![PathBuf::from("a.mp4"), PathBuf::from("https://example.com/v")]);
        assert_eq!(a.video, Some(PathBuf::from("a.mp4")));
        assert_eq!((a.video_height, a.max_frames), (Some(720), Some(40)));
        assert!(parse_args(&flags(&[("video", "a.mp4"), ("out", "o"), ("video-height", "tall")])).is_err());
    }

    #[test]
    fn cleaning_drops_bad_and_duplicate_records() {
        let d = clean_dimensions(vec![
            AutoDimension { id: "a".into(), value_m: 1.0, error_m: Some(f64::NAN) },
            AutoDimension { id: "a".into(), value_m: 2.0, error_m: None },
            AutoDimension { id: "b".into(), value_m: f64::INFINITY, error_m: None },
            AutoDimension { id: "c".into(), value_m: 3.0, error_m: Some(-1.0) },
        ]);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].error_m, None);
        assert_eq!(d[1].id, "c");
        assert_eq!(d[1].error_m, None);
    }

    #[test]
    fn unavailable_result_is_written_when_ingest_fails() {
        let dir = std::env::temp_dir().join(format!("sight-auto-{}", std::process::id()));
        let args =
            AutoArgs { input: Some(dir.join("missing-input")), out: dir.join("out"), ..Default::default() };
        let summary = run(&args).unwrap();
        let text = std::fs::read_to_string(dir.join("out").join(RESULT_FILE)).unwrap();
        let v: Value = crate::json::from_str(&text).unwrap();
        if summary["ok"] == false {
            assert_eq!(v["status"], "unavailable");
            assert!(v["reason"].as_str().map_or(false, |s| !s.is_empty()));
        }
        assert!(v["cost"]["wallSeconds"].as_f64().map_or(false, f64::is_finite));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
