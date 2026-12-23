//! What the Rust release answers for `blood/src/auto_tests.blood` and
//! `blood/src/auto_diagnostics_tests.blood`: the capture screen's reports and the result of a run
//! whose input is missing.
use sight::auto::diagnostics::screen;
use sight::auto_types::*;

fn case(scale: f64, shift: f64, shear: f64, rotate: f64, repeated: bool, views: usize) {
    let frames = (0..views)
        .map(|i| FrameEntry { id: format!("camera-{}", 7 + i), width: 1000, height: 800, ..Default::default() })
        .collect();
    let packet = IngestedPacket { frames, ..Default::default() };
    let mut features = vec![];
    let mut model = SparseModel::default();
    for v in 0..views {
        model.poses.push(CameraPose {
            frame_idx: v,
            registered: true,
            r_w2c: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            focal: 1000. + v as f64 * 3.,
            cx: 500.,
            cy: 400.,
            ..Default::default()
        });
        features.push(FeatureSet { frame_idx: v, ..Default::default() });
    }
    for i in 0..100 {
        let x = (i % 10) as f64 * 80. - 360.;
        let y = (i / 10) as f64 * 60. - 270.;
        let mut descriptor = [0.; 128];
        descriptor[if repeated { i % 2 } else { i }] = 1.;
        let noise = if i % 17 == 0 { 40. } else if i % 2 == 0 { 0.1 } else { -0.1 };
        for set in &mut features {
            set.keypoints.push(Keypoint {
                x: (500. + x * (1. + scale) + shift + (shear - rotate) * y + noise) as f32,
                y: (400. + y * (1. + scale) + rotate * x - noise) as f32,
                response: 1.,
                scale: 1.,
                angle: 0.,
                descriptor,
            });
        }
        let obs = (0..views).map(|v| (v, i)).collect();
        model.tracks.push(Track3D { xyz: [x, y, 1000.], obs, ..Default::default() });
    }
    let mut warnings = Vec::new();
    let report = screen(&packet, &model, &features, &mut warnings);
    println!("{report}");
    println!("{}", sight::json::json!(warnings));
}

fn main() {
    case(0.03, 15., 0.025, 0., false, 1);
    case(-0.03, -15., -0.025, 0., false, 1);
    case(0., 0., 0., 0.025, false, 1);
    case(0., 0., 0., 0., true, 2);

    let dir = std::env::temp_dir().join(format!("sight-oracle-auto-{}", std::process::id()));
    let args = AutoArgs { input: Some("missing-input".into()), out: dir.join("out"), ..Default::default() };
    let summary = sight::auto::run(&args).unwrap();
    let text = std::fs::read_to_string(dir.join("out").join("result.json")).unwrap();
    let mut result: sight::json::Value = sight::json::from_str(&text).unwrap();
    result["cost"] = sight::json::json!(null);
    println!("{result}");
    for key in ["ok", "reliability", "warnings", "frame", "cameras", "geometry", "mesh", "status", "reason", "errorCode"] {
        println!("{key}={}", summary[key]);
    }
    let _ = std::fs::remove_dir_all(dir);
}
