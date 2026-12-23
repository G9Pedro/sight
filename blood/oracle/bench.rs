//! Values for blood/src/bench*_tests.blood: what the Rust release computes for the same inputs.
use sight::bench::eth3d::Eth3dScene;
use sight::bench::metrics::{self, PosedCam, SceneTruth, Sim};
use sight::bench::options::{BinSpec, Opts};
use sight::bench::real::{score_halves, Half};
use sight::bench::render::{self, write_samples_ply};
use sight::bench::report::{self, Card, Kind};
use sight::geom::{mul3, mv3, rodrigues, tr3, Rng};
use sight::json::{json, Map, Value};

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(14695981039346656037u64, |a, &v| (a ^ v as u64).wrapping_mul(1099511628211))
}

fn text(v: &Value) -> String {
    sight::json::to_string(v).unwrap()
}

/// A document with every number rounded to 1e-9: scene placement goes through `sin` and `cos`.
fn canon(v: &Value, out: &mut String) {
    match v {
        Value::Array(a) => {
            out.push('[');
            a.iter().for_each(|x| canon(x, out));
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (k, x) in m {
                out.push_str(k);
                out.push(':');
                canon(x, out);
            }
            out.push('}');
        }
        Value::String(s) => out.push_str(s),
        Value::Bool(b) => out.push_str(&b.to_string()),
        _ => out.push_str(&format!("{};", (v.as_f64().unwrap() * 1e9).round() as i64)),
    }
}

fn rounded(v: &Value) -> u64 {
    let mut s = String::new();
    canon(v, &mut s);
    fnv(s.as_bytes())
}

fn main() {
    let dir = std::env::temp_dir().join(format!("sight-oracle-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    for name in ["tower", "yard", "model", "mug", "drum"] {
        let sc = render::build(name, 7, 320, 8).unwrap();
        let samples = sc.surface_samples(4.0 * sc.sample_spacing());
        let ply = dir.join("samples.ply");
        write_samples_ply(&ply, &samples).unwrap();
        println!(
            "scene {name} truth={} intr={} frame={} mask={} samples={}:{}",
            rounded(&sc.ground_truth_json()),
            fnv(text(&sc.intrinsics_json(2)).as_bytes()),
            fnv(&sc.render(2).px),
            fnv(&sc.mask(2)),
            samples.len(),
            fnv(&std::fs::read(&ply).unwrap()),
        );
    }

    let sc = render::build("tower", 3, 320, 12).unwrap();
    let samples = sc.surface_samples(0.25);
    let st = SceneTruth::new(&sc, &samples);
    let truth = st.truth(&sc, 0.05, &[1.0, 2.0, 5.0]);
    let world = Sim { s: 0.31, r: rodrigues(&[0.3, 0.2, -1.4]), t: [4.0, 9.0, -2.0] };
    let cams: Vec<PosedCam> = sc
        .cams
        .iter()
        .enumerate()
        .map(|(i, c)| PosedCam {
            id: c.id.clone(),
            center: world.apply(&[c.center[0], c.center[1], c.center[2] + 0.01 * (i % 3) as f64]),
            r_c2w: Some(mul3(&world.r, &tr3(&c.r_w2c))),
        })
        .collect();
    let mut m = Map::new();
    let sim = metrics::score_cameras(&truth, &cams, &mut m).unwrap();
    println!("cameras {}", text(&Value::Object(m.clone())));
    let cloud: Vec<[f32; 3]> = samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let p = [s.p[0], s.p[1], s.p[2] + 0.02 * ((i % 7) as f32 - 3.0)];
            sim.apply32(&world.apply32(&p))
        })
        .collect();
    let mut m = Map::new();
    metrics::score_cloud(&truth, &cloud, &mut m);
    println!("cloud {}", text(&Value::Object(m.clone())));

    let sc = render::build("tower", 4, 320, 36).unwrap();
    let samples = sc.surface_samples(0.12);
    let b = Sim { s: 2.3, r: rodrigues(&[0.5, -0.2, 1.9]), t: [-7.0, 3.0, 11.0] };
    let half = |parity: usize, noise: f64, own: bool| {
        let mut rng = Rng::new(40 + parity as u64);
        let fix = |p: [f64; 3]| {
            if own {
                let d = [(p[0] - b.t[0]) / b.s, (p[1] - b.t[1]) / b.s, (p[2] - b.t[2]) / b.s];
                mv3(&tr3(&b.r), &d)
            } else {
                p
            }
        };
        let cams = sc.cams.iter().enumerate().filter(|(i, _)| i % 2 == parity).map(|(i, c)| (i, fix(c.center))).collect();
        let cloud = samples
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 2 == parity)
            .map(|(_, s)| {
                let p = fix([
                    s.p[0] as f64 + noise * rng.gauss(),
                    s.p[1] as f64 + noise * rng.gauss(),
                    s.p[2] as f64 + noise * rng.gauss(),
                ]);
                [p[0] as f32, p[1] as f32, p[2] as f32]
            })
            .collect();
        Half { cams, cloud }
    };
    let focal = sc.intr.f * 1920.0 / 320.0;
    let halves = score_halves(&half(0, 0.0, false), &half(1, 0.3, true), focal, &[2.0, 5.0]).unwrap();
    println!("halves {}", text(&Value::Object(halves)));

    let run = |pairs: &[(&str, Value)]| -> Map<String, Value> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    };
    let o = Opts {
        bins: vec![
            BinSpec { label: "main".into(), path: "/bin/main".into(), extra: vec![], divisor: 1 },
            BinSpec { label: "half".into(), path: "/bin/half".into(), extra: vec!["--max-frames".into(), "40".into()], divisor: 2 },
        ],
        scenes: vec![],
        eth3d: vec![],
        eth3d_divisor: 3,
        real: vec![],
        repeats: 2,
        width: 640,
        frames: None,
        seed: 7,
        thresholds: vec![1.0, 2.0],
        out: "out".into(),
        cache: "cache".into(),
        keep_runs: false,
    };
    let good = |x: f64| {
        run(&[
            ("accMedianMm", json!(4.0 + x)),
            ("accP90Mm", json!(20.0 + x)),
            ("accP95Mm", json!(31.5 + x)),
            ("within25.4mm", json!(0.95 - 0.01 * x)),
            ("within12.7mm", json!(0.8)),
            ("completeness@25.4mm", json!(0.75)),
            ("completeness@25.4mm.thin", json!(0.25)),
            ("completeness@25.4mm.shadowed", json!(0.5)),
            ("gsdMm", json!(12.5)),
            ("completeness@1px", json!(0.5 + 0.1 * x)),
            ("completeness@2px", json!(0.7)),
            ("accMeanPx", json!(1.25)),
            ("viewsRegistered", json!(12.0)),
            ("wallSeconds", json!(10.0 + x)),
            ("stage.sfm", json!(3.0 + x)),
            ("focalPx", json!(1418.9)),
        ])
    };
    let bad = run(&[("failed", json!("exit status: 1")), ("wallSeconds", json!(2.0))]);
    let cards = vec![
        Card {
            name: "tower".into(),
            kind: Kind::Synthetic,
            about: "a synthetic tower".into(),
            notes: vec!["first note".into()],
            rows: vec![("main".into(), vec![good(0.0), good(0.4)]), ("half".into(), vec![good(3.0), bad.clone()])],
        },
        Card {
            name: "walk".into(),
            kind: Kind::Real,
            about: "a real walk".into(),
            notes: vec![],
            rows: vec![(
                "main".into(),
                vec![run(&[("repeatMedianPx", json!(0.75)), ("pathResidualPermille", json!(1.5))])],
            )],
        },
    ];
    let out = dir.join("report");
    std::fs::create_dir_all(&out).unwrap();
    let o = Opts { out: out.clone(), ..o };
    report::write(&o, &cards, 12.34).unwrap();
    println!("markdown {}", text(&Value::String(std::fs::read_to_string(out.join("scorecard.md")).unwrap())));
    println!("scorecard {}", fnv(&std::fs::read(out.join("scorecard.json")).unwrap()));

    let root = dir.join("scene");
    for sub in ["dslr_calibration_undistorted", "dslr_scan_eval", "images/dslr"] {
        std::fs::create_dir_all(root.join(sub)).unwrap();
    }
    std::fs::write(
        root.join("dslr_calibration_undistorted/cameras.txt"),
        "# Camera list\n0 PINHOLE 640 480 500 501 320 240\n",
    )
    .unwrap();
    std::fs::write(
        root.join("dslr_calibration_undistorted/images.txt"),
        "# Image list\n1 1 0 0 0 0 0 0 0 dslr/a.jpg\n1 1 1\n2 1 0 0 0 -0.3 0 0 0 dslr/b.jpg\n\n",
    )
    .unwrap();
    std::fs::write(root.join("images/dslr/a.jpg"), "a").unwrap();
    std::fs::write(root.join("images/dslr/b.jpg"), "b").unwrap();
    std::fs::write(
        root.join("dslr_scan_eval/scan_alignment.mlp"),
        "<MeshLabProject><MeshGroup><MLMesh label=\"s\" filename=\"s.ply\">\n<MLMatrix44>\n1 0 0 -0.04 \n0 1 0 0.02 \n0 0 1 0.09 \n0 0 0 1 \n</MLMatrix44></MLMesh></MeshGroup></MeshLabProject>",
    )
    .unwrap();
    let mut ply = b"ply\nformat binary_little_endian 1.0\nelement vertex 3600\nproperty float x\nproperty float y\nproperty float z\nend_header\n".to_vec();
    for i in 0..60 {
        for j in 0..60 {
            for v in [-1.5 + 0.05 * i as f32, -1.5 + 0.05 * j as f32, 5.0] {
                ply.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    std::fs::write(root.join("dslr_scan_eval/s.ply"), ply).unwrap();
    let sc = Eth3dScene::load(&root).unwrap();
    let ids: Vec<&str> = sc.cams.iter().map(|c| c.id.as_str()).collect();
    println!(
        "eth3d name={} ids={ids:?} intr={:?} samples={} scan={} gsd={} files={:?} json={}",
        sc.name,
        sc.intr,
        sc.samples.len(),
        sc.scan_points,
        sc.gsd_m,
        sc.files,
        text(&sc.intrinsics_json(2))
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
