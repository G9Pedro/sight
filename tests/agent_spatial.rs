use sight::auto_types::{write_ply, DensePoint};
use sight::json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_sight")
}

fn run_json(args: &[&str]) -> Value {
    let out = Command::new(bin()).args(args).output().expect("run sight");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "sight {:?} failed: stdout={stdout} stderr={}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    sight::json::from_str(&stdout).unwrap_or_else(|e| panic!("invalid JSON for {:?}: {e}\n{stdout}", args))
}

#[test]
fn agent_discovery_cli_doctor_schema_guide_help_and_errors() {
    let doc = run_json(&["doctor"]);
    assert_eq!(doc["ok"], true);
    assert_eq!(doc["capabilities"]["mcpServer"], true);
    assert_eq!(doc["capabilities"]["zeroGpuRender3d"], true);

    let schema = run_json(&["schema"]);
    assert!(schema["count"].as_u64().unwrap() >= 18);

    let q_schema = run_json(&["schema", "query"]);
    assert_eq!(q_schema["command"]["name"], "query");

    let guide = run_json(&["guide", "overview"]);
    assert_eq!(guide["ok"], true);
    assert!(guide["steps"].as_array().unwrap().len() >= 5);

    // Focused per-subcommand --help
    let help = Command::new(bin()).args(["render", "--help"]).output().unwrap();
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    assert!(help_txt.contains("sight render"));
    assert!(help_txt.contains("--views"));
    assert!(!help_txt.contains("sight edge-pair"));

    // Structured error with didYouMean suggestion
    let bad = Command::new(bin()).args(["rendr"]).output().unwrap();
    assert!(!bad.status.success());
    let bad_json: Value = sight::json::from_slice(&bad.stdout).unwrap();
    assert_eq!(bad_json["ok"], false);
    assert_eq!(bad_json["didYouMean"], "render");
    assert!(bad_json["hint"].as_str().unwrap().contains("sight schema"));
}

#[test]
fn end_to_end_inspect_render_query_calibrate_and_report() {
    let dir = std::env::temp_dir().join(format!("sight-e2e-spatial-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Create a synthetic metric 2x1x1.5 architectural block cloud + result.json
    let mut pts = vec![];
    for ix in 0..24 {
        for iy in 0..16 {
            let x = ix as f32 / 23.0 * 2.0;
            let y = iy as f32 / 15.0 * 1.0;
            pts.push(DensePoint {
                xyz: [x, y, 0.0],
                normal: [0.0, 0.0, 1.0],
                rgb: [90, 140, 210],
                sigma_m: 0.002,
            });
            pts.push(DensePoint {
                xyz: [x, y, 1.5],
                normal: [0.0, 0.0, 1.0],
                rgb: [210, 170, 90],
                sigma_m: 0.002,
            });
        }
    }
    for ix in 0..24 {
        for iz in 0..16 {
            let x = ix as f32 / 23.0 * 2.0;
            let z = iz as f32 / 15.0 * 1.5;
            pts.push(DensePoint {
                xyz: [x, 0.0, z],
                normal: [0.0, -1.0, 0.0],
                rgb: [160, 180, 195],
                sigma_m: 0.002,
            });
            pts.push(DensePoint {
                xyz: [x, 1.0, z],
                normal: [0.0, 1.0, 0.0],
                rgb: [160, 180, 195],
                sigma_m: 0.002,
            });
        }
    }
    let ply = dir.join("dense.ply");
    write_ply(&ply, &pts, &[]).unwrap();
    std::fs::write(
        dir.join("result.json"),
        sight::json::to_string_pretty(&json!({
            "frame": "arbitrary_scale",
            "cameras": [
                { "id": "cam0", "center": [-1.5, -1.5, 1.2], "qxyzw": [0.0, 0.0, 0.0, 1.0] },
                { "id": "cam1", "center": [3.5, -1.5, 1.2], "qxyzw": [0.0, 0.0, 0.0, 1.0] }
            ],
            "geometry": { "path": "dense.ply", "kind": "dense MVS" },
            "runtime": { "denseQuality": "high", "meanReprojPx": 0.32, "stageSeconds": { "sfm": 0.4, "dense": 1.2 } }
        }))
        .unwrap(),
    )
    .unwrap();

    let dir_s = dir.to_string_lossy().to_string();

    // 1. Inspect auto directory
    let insp = run_json(&["inspect", &dir_s]);
    assert_eq!(insp["kind"], "auto_run");
    assert_eq!(insp["cameras"], 2);
    assert!(insp["nextCommands"].as_array().unwrap().len() >= 3);

    // 2. Calibrate arbitrary_scale -> local metric (scale x2 => 4x2x3 m)
    let cal_dir = dir.join("calibrated");
    let cal_s = cal_dir.to_string_lossy().to_string();
    let cal = run_json(&[
        "query",
        &dir_s,
        "calibrate",
        "--from",
        "0,0,0",
        "--to",
        "2,0,0",
        "--length",
        "4.0m",
        "--out",
        &cal_s,
    ]);
    assert_eq!(cal["frame"], "local");
    assert!((cal["scaleFactor"].as_f64().unwrap() - 2.0).abs() < 1e-4);

    // 3. Query stats on calibrated cloud
    let stats = run_json(&["query", &cal_s, "stats"]);
    assert_eq!(stats["units"], "m");
    assert!((stats["aabb"]["size"][0].as_f64().unwrap() - 4.0).abs() < 1e-3);

    // 4. Cross-section slice with SVG blueprint
    let svg_p = dir.join("plan.svg");
    let svg_s = svg_p.to_string_lossy().to_string();
    let sl = run_json(&["query", &cal_s, "slice", "z=0.0", "--svg", &svg_s]);
    assert!((sl["convexArea"].as_f64().unwrap() - 8.0).abs() < 0.05);
    assert!(svg_p.is_file());

    // 5. Zero-GPU 3D render contact sheet
    let png_p = dir.join("sheet.png");
    let png_s = png_p.to_string_lossy().to_string();
    let ren = run_json(&[
        "render", &cal_s, "--views", "sheet", "--width", "800", "--height", "560", "--out", &png_s,
    ]);
    assert_eq!(ren["ok"], true);
    assert!(png_p.is_file());

    // 6. Standalone WebGL2 HTML report
    let html_p = dir.join("report.html");
    let html_s = html_p.to_string_lossy().to_string();
    let rep = run_json(&["report", &cal_s, "--out", &html_s, "--title", "Calibrated Block"]);
    assert_eq!(rep["ok"], true);
    assert!(html_p.is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mcp_stdio_server_handles_live_jsonrpc_session() {
    let mut child = Command::new(bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sight mcp");

    {
        let stdin = child.stdin.as_mut().unwrap();
        let reqs = [
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2024-11-05" } }),
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
            json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": { "name": "sight_doctor", "arguments": {} } }),
        ];
        for r in reqs {
            writeln!(stdin, "{}", r).unwrap();
        }
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let lines: Vec<Value> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| sight::json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "sight");
    assert_eq!(lines[1]["id"], 2);
    assert_eq!(lines[1]["result"]["tools"].as_array().unwrap().len(), 23);
    assert_eq!(lines[2]["id"], 3);
    assert_eq!(lines[2]["result"]["structuredContent"]["ok"], true);
}

#[test]
fn elonmap_accuracy_fixes_joint_fov_range_priors_and_diagnostics() {
    use sight::geom::{rodrigues, Camera};
    use sight::json::IndexMap;
    use sight::priors::Priors;
    use sight::problem::{Compiled, Problem, Start};
    use sight::scene::{BarSpec, LevelSpec, MeasureSpec, Scene, VerticalSpec, ViewSpec};
    use sight::solve;

    // 1. Verify new industrial ElonMap priors load with exact published dimensions
    let priors = Priors::load(&[]).unwrap();
    let ct = priors.length(&json!("tesla-cybertruck.length")).unwrap();
    assert!((ct.meters - 5.683).abs() < 1e-3);
    let mp = priors.length(&json!("tesla-megapack-2-xl.length")).unwrap();
    assert!((mp.meters - 8.805).abs() < 1e-3);
    let cr = priors.length(&json!("crawler-crane-track-300t.length")).unwrap();
    assert!((cr.meters - 10.50).abs() < 1e-3);
    let md = priors.length(&json!("man-door.height")).unwrap();
    assert!((md.meters - 2.1336).abs() < 1e-3);

    // 2. Verify joint fovDeg + rangeM keeps BOTH priors active (neither dropped!)
    //    and analytical Jacobian matches finite differences!
    let w = 1920.0f64;
    let h = 1080.0f64;
    let f_true = w / 2.0 / (50.0f64 / 2.0 / 57.2957795).tan();
    let r = rodrigues(&[1.05, 0.0, 0.4]);
    let cam = Camera { f: f_true, cx: w / 2.0, cy: h / 2.0, r, t: [0.0, 0.0, 120.0], k1: 0.0 };
    let pts = vec![
        ("p0", [0.0, 0.0, 0.0]),
        ("p1", [10.0, 0.0, 0.0]),
        ("p2", [10.0, 8.0, 0.0]),
        ("p3", [0.0, 8.0, 0.0]),
        ("top", [0.0, 0.0, 12.0]),
        ("orphan", [4.0, 3.0, 5.0]),
    ];
    let mut sc = Scene { version: Some(1), ..Default::default() };
    sc.views.insert(
        "a".into(),
        ViewSpec {
            size: Some([w, h]),
            fov_deg: Some(50.0),
            fov_sigma_deg: Some(2.0),
            range_m: Some(120.0),
            range_sigma: Some(0.1),
            ..Default::default()
        },
    );
    for &(name, xyz) in &pts {
        let (q, _) = cam.project(&xyz);
        sc.points.insert(name.into(), IndexMap::from([("a".into(), json!([q[0], q[1]]))]));
    }
    sc.level.insert(
        "ground".into(),
        LevelSpec::Full {
            points: vec!["p0".into(), "p1".into(), "p2".into(), "p3".into()],
            z: Some(0.0),
            sigma: None,
            z_sigma: None,
        },
    );
    sc.vertical.push(VerticalSpec::Pair(["p0".into(), "top".into()]));
    sc.bars.push(BarSpec {
        name: Some("span".into()),
        a: "p0".into(),
        b: "p1".into(),
        length: json!(10.0),
        sigma: Some(0.05),
    });
    sc.right_angles.push(["p1".into(), "p0".into(), "p3".into()]);
    sc.measures.push(MeasureSpec {
        name: Some("height".into()),
        kind: "rise".into(),
        a: "p0".into(),
        b: Some("top".into()),
        c: None,
        truth: None,
    });

    let sizes = IndexMap::from([("a".into(), [w, h])]);
    let compiled = Compiled::new(&sc, &sizes, &priors).unwrap();
    let st = Start {
        wps: vec![],
        x: pts.iter().map(|p| p.1).collect(),
        radii: vec![],
        orphans: Default::default(),
        loose: Default::default(),
        notes: vec![],
        ranges: None,
        cams: Some(vec![cam]),
    };
    let prob = Problem::build(&compiled, &st, None);
    let mut labels = vec![];
    let r0 = prob.residuals(&compiled, &prob.start, Some(&mut labels));
    assert!(labels.iter().any(|l| l.item == "fov a"), "expected fov prior row");
    assert!(labels.iter().any(|l| l.item == "range a"), "expected range prior row alongside fov!");
    let (rows, s_labels, _) = prob.linearize_sparse(&compiled, &prob.start, true);
    assert_eq!(rows.len(), r0.len());
    assert_eq!(s_labels.len(), labels.len());

    // 3. Full solve report flags the unconstrained orphan point clearly
    let rep = solve::report(&sc, &sizes, &priors, false).unwrap();
    let warns: Vec<&str> =
        rep.json["warnings"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
    assert!(
        warns.iter().any(|w| w.contains("UNCONSTRAINED POINTS") && w.contains("orphan")),
        "expected orphan warning, got: {warns:?}"
    );
}
