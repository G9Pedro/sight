//! `sight auto --sparse-only` end to end on rendered views of textured panels.
use sight::auto::export::{ModelDocument, MODEL_FILE};
use sight::auto_types::AutoArgs;
use sight::geom::{cross, mv3, sub, tr3, unit, V3};
use sight::image::{save_png, Img};
use sight::json::{json, Value};
use std::path::Path;

const W: usize = 360;
const H: usize = 270;
const F: f64 = 380.0;
/// `(left, right, depth)` of each panel.
const PANELS: [(f64, f64, f64); 3] = [(-3.0, -0.2, 2.6), (-0.2, 0.25, 2.0), (0.25, 3.0, 2.4)];

fn hash(x: i64, y: i64, seed: u64) -> f64 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ seed;
    h ^= h >> 29;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 32;
    (h & 0xFFFF) as f64 / 65535.0
}

fn noise(x: f64, y: f64, seed: u64) -> f64 {
    let (i, j) = (x.floor(), y.floor());
    let smooth = |t: f64| t * t * (3.0 - 2.0 * t);
    let (u, v) = (smooth(x - i), smooth(y - j));
    let at = |a: i64, b: i64| hash(i as i64 + a, j as i64 + b, seed);
    let top = at(0, 0) + u * (at(1, 0) - at(0, 0));
    let bottom = at(0, 1) + u * (at(1, 1) - at(0, 1));
    top + v * (bottom - top)
}

fn shade(eye: &V3, ray: &V3) -> u8 {
    let mut best: Option<(f64, f64)> = None;
    for (k, &(left, right, depth)) in PANELS.iter().enumerate() {
        let t = (depth - eye[2]) / ray[2];
        let (x, y) = (eye[0] + t * ray[0], eye[1] + t * ray[1]);
        if x >= left && x < right && best.is_none_or(|b| t < b.0) {
            let n: f64 = [(9.0, 0.4), (22.0, 0.35), (50.0, 0.25)]
                .iter()
                .map(|&(f, w)| w * noise(x * f, y * f, k as u64 * 77 + f as u64))
                .sum();
            best = Some((t, (n - 0.5) * 2.6 + 0.5));
        }
    }
    (255.0 * best.map_or(0.0, |b| b.1).clamp(0.0, 1.0)) as u8
}

fn render(eye: V3) -> Img {
    let forward = unit(&sub(&[0.0, 0.0, 2.3], &eye));
    let right = unit(&cross(&[0.0, 1.0, 0.0], &forward));
    let down = cross(&forward, &right);
    let c2w =
        tr3(&[right[0], right[1], right[2], down[0], down[1], down[2], forward[0], forward[1], forward[2]]);
    let mut img = Img::new(W, H, [0; 3]);
    for y in 0..H {
        for x in 0..W {
            let ray = [(x as f64 - 179.5) / F, (y as f64 - 134.5) / F, 1.0];
            let g = shade(&eye, &mv3(&c2w, &ray));
            img.set(x as i64, y as i64, [g; 3]);
        }
    }
    img
}

fn capture(dir: &Path) {
    std::fs::create_dir_all(dir.join("frames")).unwrap();
    let mut frames = Vec::new();
    for i in 0..6 {
        let t = i as f64 / 5.0 - 0.5;
        let file = format!("frames/v{i}.png");
        let img = render([0.9 * t, 0.12 * (6.0 * t).sin(), 0.0]);
        save_png(&img, &dir.join(&file).to_string_lossy()).unwrap();
        frames.push(json!({"file": file, "timestampS": 2.0 + 0.5 * i as f64}));
    }
    std::fs::write(dir.join("inputs.json"), json!({"frames": frames}).to_string()).unwrap();
    let lens = json!({"size": [W, H], "focal": F, "principal": [179.5, 134.5], "fixed": true});
    std::fs::write(dir.join("intrinsics.json"), lens.to_string()).unwrap();
}

#[test]
fn sparse_run_exports_a_consistent_model() {
    let dir = std::env::temp_dir().join(format!("sight-model-export-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    capture(&dir.join("in"));
    let out = dir.join("out");
    let args =
        AutoArgs { input: Some(dir.join("in")), out: out.clone(), sparse_only: true, ..Default::default() };
    let summary = sight::auto::run(&args).unwrap();
    assert_eq!(summary["ok"], true, "{summary}");
    assert_eq!(summary["model"].as_str(), Some(&*out.join(MODEL_FILE).to_string_lossy()));

    let result: Value = sight::json::from_slice(&std::fs::read(out.join("result.json")).unwrap()).unwrap();
    assert_eq!(result["geometry"]["path"], "sparse.ply");
    assert!(out.join("sparse.ply").is_file() && !out.join("dense.ply").exists());
    for stage in ["dense", "measure"] {
        assert!(result["runtime"]["stageSeconds"].get(stage).is_none(), "{stage} ran");
    }

    let doc = ModelDocument::read(&out.join(MODEL_FILE)).unwrap();
    let reported = result["runtime"]["meanReprojPx"].as_f64().unwrap();
    assert!((doc.reprojection().0.unwrap() - reported).abs() < 1e-9);
    assert!((doc.reproj_px - reported).abs() < 1e-9);
    assert_eq!(doc.cameras.len(), 6);
    assert_eq!(doc.cameras[1].frame, "v1");
    assert_eq!(doc.cameras[1].at, Some(2.5));
    assert!(doc.cameras.iter().all(|c| c.cov.is_some() && c.pose_sigma_px.is_some()));
    assert!(doc.tracks.iter().flat_map(|t| &t.seen).all(|s| s.sigma_px.is_some()));
    assert_eq!(result["reliability"]["status"].as_str(), Some(doc.reliability.status.as_str()));
    assert!(doc.arc_deg.is_some_and(|a| (12.0..35.0).contains(&a)), "{:?}", doc.arc_deg);

    let full = AutoArgs {
        out: dir.join("full"),
        sparse_only: false,
        quality: sight::dense::DenseQuality::Draft,
        ..args
    };
    sight::auto::run(&full).unwrap();
    let dense: Value =
        sight::json::from_slice(&std::fs::read(full.out.join("result.json")).unwrap()).unwrap();
    assert!(dense["runtime"]["stageSeconds"].get("dense").is_some());
    assert_eq!(dense["cameras"], result["cameras"]);
    assert_eq!(dense["runtime"]["captureDiagnostics"], result["runtime"]["captureDiagnostics"]);
    assert_eq!(
        std::fs::read(full.out.join(MODEL_FILE)).unwrap(),
        std::fs::read(out.join(MODEL_FILE)).unwrap()
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
