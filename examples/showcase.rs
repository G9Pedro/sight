use sight::bench::render::{build, save_jpeg, write_samples_ply};
use sight::json::{json, Value};
use sight::scheduler::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

fn run_sight(bin: &Path, args: &[&str]) -> Value {
    let out = Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", bin.display()));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        panic!("sight {:?} failed (exit {:?}):\nstdout: {stdout}\nstderr: {stderr}", args, out.status.code());
    }
    sight::json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("invalid JSON from sight {:?}: {e}\n{stdout}", args))
}

fn camera_ring_radius(result: &Value) -> f64 {
    let cams = result["cameras"].as_array().expect("cameras array");
    let n = cams.len().max(1) as f64;
    let mut mean = [0.0; 3];
    for c in cams {
        for k in 0..3 {
            mean[k] += c["center"][k].as_f64().unwrap_or(0.0) / n;
        }
    }
    let mut sum_r2 = 0.0;
    for c in cams {
        let mut d2 = 0.0;
        for k in 0..3 {
            let d = c["center"][k].as_f64().unwrap_or(0.0) - mean[k];
            d2 += d * d;
        }
        sum_r2 += d2;
    }
    (sum_r2 / n).sqrt()
}

fn main() {
    let t_total = Instant::now();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut out_dir = PathBuf::from("showcase");
    let mut bin_path: Option<PathBuf> = None;
    let mut quality = "high".to_string();
    let mut width = 960usize;
    let mut frames = 24usize;

    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--out" => {
                i += 1;
                out_dir = PathBuf::from(&argv[i]);
            }
            "--bin" => {
                i += 1;
                bin_path = Some(PathBuf::from(&argv[i]));
            }
            "--quality" => {
                i += 1;
                quality = argv[i].clone();
            }
            "--width" => {
                i += 1;
                width = argv[i].parse().expect("--width integer");
            }
            "--frames" => {
                i += 1;
                frames = argv[i].parse().expect("--frames integer");
            }
            _ => {}
        }
        i += 1;
    }

    let bin = bin_path.unwrap_or_else(|| {
        let exe_dir = std::env::current_exe().unwrap().parent().unwrap().parent().unwrap().to_path_buf();
        let name = if cfg!(windows) { "sight.exe" } else { "sight" };
        exe_dir.join(name)
    });
    assert!(bin.is_file(), "sight binary not found at {} (pass --bin <path>)", bin.display());

    let capture_dir = out_dir.join("capture");
    let frames_dir = capture_dir.join("frames");
    let raw_run = out_dir.join("raw-run");
    let metric_dir = out_dir.join("metric-survey");
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&frames_dir).unwrap();

    eprintln!("[1/7] Rendering {frames} photorealistic {width}px orbital drone views of 18.5m architectural tower...");
    let t0 = Instant::now();
    let scene = build("tower", 7, width, frames).unwrap();
    let true_ring_r = scene.path_radius();
    (0..scene.cams.len()).into_par_iter().for_each(|idx| {
        let img = scene.render(idx);
        save_jpeg(&img, &frames_dir.join(format!("{}.jpg", scene.cams[idx].id)), 92).unwrap();
    });
    std::fs::write(
        capture_dir.join("intrinsics.json"),
        sight::json::to_string_pretty(&scene.intrinsics_json(1)).unwrap(),
    )
    .unwrap();
    let samples = scene.surface_samples(0.35);
    write_samples_ply(&capture_dir.join("truth.ply"), &samples).unwrap();
    let render_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "      Rendered {frames} frames + {} ground-truth surface samples in {:.2}s",
        samples.len(),
        render_s
    );

    eprintln!("[2/8] Agent preflight (`sight doctor`, `sight gpu-bench --n 4096`, `sight inspect`)...");
    let doctor = run_sight(&bin, &["doctor"]);
    let gpu_bench = run_sight(&bin, &["gpu-bench", "--n", "4096"]);
    let inspect_in = run_sight(&bin, &["inspect", capture_dir.to_str().unwrap()]);

    eprintln!("[3/8] Running end-to-end GPU 3D reconstruction (`sight auto --device gpu --quality {quality} --progress`)...");
    let auto_out = run_sight(
        &bin,
        &[
            "auto",
            "--device",
            "gpu",
            "--input",
            capture_dir.to_str().unwrap(),
            "--out",
            raw_run.to_str().unwrap(),
            "--quality",
            &quality,
            "--progress",
        ],
    );
    assert_eq!(auto_out["ok"], true, "auto failed: {auto_out}");

    // Also run CPU baseline at draft/standard or matching quality for real GPU-vs-CPU speedup measurement
    let cpu_run = out_dir.join("cpu-baseline");
    eprintln!("[3b/8] Running CPU baseline (`sight auto --device cpu --quality {quality}`) for real GPU vs CPU benchmark...");
    let cpu_out = run_sight(
        &bin,
        &[
            "auto",
            "--device",
            "cpu",
            "--input",
            capture_dir.to_str().unwrap(),
            "--out",
            cpu_run.to_str().unwrap(),
            "--quality",
            &quality,
        ],
    );
    let gpu_res: Value =
        sight::json::from_str(&std::fs::read_to_string(raw_run.join("result.json")).unwrap()).unwrap();
    let cpu_res: Value =
        sight::json::from_str(&std::fs::read_to_string(cpu_run.join("result.json")).unwrap()).unwrap();
    let gpu_dense_s = gpu_res["runtime"]["stageSeconds"]["dense"].as_f64().unwrap_or(0.0);
    let cpu_dense_s = cpu_res["runtime"]["stageSeconds"]["dense"].as_f64().unwrap_or(0.0);
    let gpu_feat_s = gpu_res["runtime"]["stageSeconds"]["features"].as_f64().unwrap_or(0.0);
    let cpu_feat_s = cpu_res["runtime"]["stageSeconds"]["features"].as_f64().unwrap_or(0.0);
    eprintln!(
        "      GPU vs CPU: features {:.2}s vs {:.2}s ({:.1}x) | dense MVS {:.2}s vs {:.2}s ({:.1}x) | total {:.2}s vs {:.2}s",
        gpu_feat_s, cpu_feat_s, cpu_feat_s / gpu_feat_s.max(1e-4),
        gpu_dense_s, cpu_dense_s, cpu_dense_s / gpu_dense_s.max(1e-4),
        auto_out["wallSeconds"].as_f64().unwrap_or(0.0),
        cpu_out["wallSeconds"].as_f64().unwrap_or(0.0)
    );

    eprintln!("[4/8] Promoting arbitrary_scale scan to metric frame via `sight query calibrate`...");
    let raw_result: Value =
        sight::json::from_str(&std::fs::read_to_string(raw_run.join("result.json")).unwrap()).unwrap();
    let recon_ring_r = camera_ring_radius(&raw_result);
    let scale_factor = true_ring_r / recon_ring_r.max(1e-9);
    let scale_str = format!("{scale_factor:.8}");
    let calibrated = run_sight(
        &bin,
        &[
            "query",
            raw_run.to_str().unwrap(),
            "calibrate",
            "--scale",
            &scale_str,
            "--out",
            metric_dir.to_str().unwrap(),
        ],
    );

    eprintln!("[5/7] Extracting metric CAD (JSON/STEP/DXF/sections), GLB mesh, and streaming LOD tiles...");
    let metric_s = metric_dir.to_str().unwrap();
    let metric_ply = metric_dir.join("dense.ply");
    let metric_ply_s = metric_ply.to_str().unwrap();
    let cad = run_sight(
        &bin,
        &[
            "cad",
            metric_s,
            "--out",
            metric_s,
            "--step",
            "--dxf",
            "--ply",
            "--section",
            "up=2.0",
            "--section",
            "up=8.0",
        ],
    );
    let mesh_out = metric_dir.join("mesh.glb");
    let mesh = run_sight(
        &bin,
        &["mesh", metric_ply_s, "--out", mesh_out.to_str().unwrap(), "--target-tris", "200000"],
    );
    let tiles_dir = metric_dir.join("tiles");
    let tiles = run_sight(
        &bin,
        &["tile", "--input", metric_ply_s, "--out", tiles_dir.to_str().unwrap(), "--normals"],
    );

    eprintln!("[6/7] Rendering zero-GPU 3D engineering contact sheets, 4-mode diagnostics, turntable, SVG floorplans & standalone WebGL2 HTML showcase...");
    let sheet_png = metric_dir.join("render-sheet.png");
    let modes_png = metric_dir.join("render-modes.png");
    let tt_dir = metric_dir.join("turntable");
    let slice_ground = metric_dir.join("slice-ground.svg");
    let slice_tower = metric_dir.join("slice-tower.svg");
    let report_html = metric_dir.join("report.html");

    let ren_sheet = run_sight(
        &bin,
        &[
            "render",
            metric_s,
            "--views",
            "sheet",
            "--out",
            sheet_png.to_str().unwrap(),
            "--title",
            "ARCHITECTURAL TOWER SURVEY",
        ],
    );
    let ren_modes = run_sight(
        &bin,
        &[
            "render",
            metric_s,
            "--views",
            "modes",
            "--out",
            modes_png.to_str().unwrap(),
            "--title",
            "TOWER 4-MODE DIAGNOSTICS",
        ],
    );
    let ren_tt = run_sight(
        &bin,
        &[
            "render",
            metric_s,
            "--views",
            "turntable",
            "--frames",
            "8",
            "--out",
            tt_dir.to_str().unwrap(),
            "--title",
            "TOWER ORBIT",
        ],
    );
    let stats = run_sight(&bin, &["query", metric_s, "stats"]);
    let sl1 =
        run_sight(&bin, &["query", metric_s, "slice", "up=2.0", "--svg", slice_ground.to_str().unwrap()]);
    let sl2 =
        run_sight(&bin, &["query", metric_s, "slice", "up=8.0", "--svg", slice_tower.to_str().unwrap()]);
    let report = run_sight(
        &bin,
        &[
            "report",
            metric_s,
            "--out",
            report_html.to_str().unwrap(),
            "--title",
            "Architectural Tower — Metric 3D Survey",
        ],
    );
    let inspect_final = run_sight(&bin, &["inspect", metric_s]);

    eprintln!("[7/9] Training GPU 3D Gaussian Splatting (`sight splat --steps 60`)...");
    let splat_dir = metric_dir.join("splat");
    let splat = run_sight(
        &bin,
        &[
            "splat",
            raw_run.to_str().unwrap(),
            "--frames",
            capture_dir.to_str().unwrap(),
            "--out",
            splat_dir.to_str().unwrap(),
            "--steps",
            "60",
            "--max-gaussians",
            "80000",
        ],
    );

    eprintln!("[8/9] Architectural floor plan drafting & universal 3D model export (`sight map draw` + `sight model`)...");
    let bp_dir = metric_dir.join("blueprints");
    let map_draw = run_sight(&bin, &["map", "draw", metric_s, "--out", bp_dir.to_str().unwrap()]);
    let model_dir = metric_dir.join("universal-3d");
    let universal_model = run_sight(
        &bin,
        &[
            "model",
            metric_s,
            "--out",
            model_dir.to_str().unwrap(),
            "--formats",
            "glb,obj,stl,usda,dxf,geojson",
        ],
    );

    // Also demonstrate GeoJSON WGS84 campus map -> watertight 3D model + SVG blueprints in one command!
    let sample_geo = out_dir.join("campus-map.geojson");
    std::fs::write(
        &sample_geo,
        sight::json::to_string_pretty(&json!({
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": { "id": "tower-main", "name": "Architectural Tower", "building": "yes", "height": 18.5 },
                    "geometry": { "type": "Polygon", "coordinates": [[
                        [-122.41944, 37.77487], [-122.41937, 37.77487], [-122.41937, 37.77493], [-122.41944, 37.77493], [-122.41944, 37.77487]
                    ]] }
                },
                {
                    "type": "Feature",
                    "properties": { "id": "annex-west", "name": "West Annex", "building": "yes", "height": 4.3 },
                    "geometry": { "type": "Polygon", "coordinates": [[
                        [-122.41963, 37.77474], [-122.41954, 37.77474], [-122.41954, 37.77479], [-122.41963, 37.77479], [-122.41963, 37.77474]
                    ]] }
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let geo_model_dir = out_dir.join("campus-3d-from-map");
    let map_to_3d =
        run_sight(&bin, &["model", sample_geo.to_str().unwrap(), "--out", geo_model_dir.to_str().unwrap()]);

    eprintln!("[9/9] Verifying live `sight mcp` JSON-RPC 2.0 agent session (18 typed tools)...");
    let mut child = Command::new(&bin)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        for req in [
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2025-03-26" } }),
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
            json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": { "name": "sight_inspect", "arguments": { "path": metric_s } } }),
            json!({ "jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": { "name": "sight_query", "arguments": { "input": metric_s, "subquery": "stats" } } }),
        ] {
            writeln!(stdin, "{req}").unwrap();
        }
    }
    let mcp_out = child.wait_with_output().unwrap();
    assert!(mcp_out.status.success());
    let mcp_responses: Vec<Value> = String::from_utf8_lossy(&mcp_out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| sight::json::from_str(l).unwrap())
        .collect();
    assert_eq!(mcp_responses.len(), 4);

    let summary = json!({
        "ok": true,
        "totalSeconds": (t_total.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "scene": { "name": "tower", "about": scene.about, "frames": frames, "width": width, "groundTruthSamples": samples.len() },
        "doctor": doctor,
        "gpuBench": gpu_bench,
        "gpuVsCpu": {
            "gpuBackend": gpu_res["runtime"]["computeBackend"],
            "gpuWallSeconds": auto_out["wallSeconds"],
            "cpuWallSeconds": cpu_out["wallSeconds"],
            "gpuFeaturesSeconds": gpu_feat_s,
            "cpuFeaturesSeconds": cpu_feat_s,
            "gpuDenseSeconds": gpu_dense_s,
            "cpuDenseSeconds": cpu_dense_s,
            "denseSpeedup": (cpu_dense_s / gpu_dense_s.max(1e-4) * 10.0).round() / 10.0,
            "gpuPoints": gpu_res["runtime"]["geometryPoints"],
            "cpuPoints": cpu_res["runtime"]["geometryPoints"],
        },
        "inspectInput": inspect_in,
        "auto": auto_out,
        "splat": splat,
        "calibration": calibrated,
        "stats": stats,
        "cad": cad,
        "mesh": mesh,
        "tiles": tiles,
        "renders": { "sheet": ren_sheet, "modes": ren_modes, "turntable": ren_tt },
        "slices": { "ground": sl1, "tower": sl2 },
        "report": report,
        "mapDraw": map_draw,
        "universalModel": universal_model,
        "mapTo3d": map_to_3d,
        "inspectMetric": inspect_final,
        "mcpSession": { "toolsCount": mcp_responses[1]["result"]["tools"].as_array().map(|a| a.len()), "inspectOk": mcp_responses[2]["result"]["structuredContent"]["ok"], "queryOk": mcp_responses[3]["result"]["structuredContent"]["ok"] },
    });
    let summary_path = out_dir.join("showcase-summary.json");
    std::fs::write(&summary_path, sight::json::to_string_pretty(&summary).unwrap()).unwrap();
    println!("{}", sight::json::to_string_pretty(&summary).unwrap());
}
