use sight::auto_types::{CameraPose, DenseCloud, FrameEntry, IngestedPacket, SparseModel, Track3D};
use sight::dense::{reconstruct_dense, reconstruct_dense_in_roi, DenseQuality, RoiSpec};
use sight::geom::{cross, mv3, sub, tr3, unit, V3};
use sight::image::{save_png, Img};
use sight::json::{from_slice, from_value, json, Value};
use std::path::PathBuf;
use std::process::Command;

const SIZE: (usize, usize) = (320, 256);
const NEAR_VIEWS: usize = 6;
const FAR_VIEWS: usize = 60;
const MIN: V3 = [-0.5, -0.4, 2.5];
const MAX: V3 = [0.5, 0.4, 2.9];

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("sight-roi-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn height(x: f64, y: f64) -> f64 {
    2.7 + 0.2 * x.sin() - 0.1 * y
}

fn camera(i: usize, eye: V3, target: V3) -> CameraPose {
    let forward = unit(&sub(&target, &eye));
    let right = unit(&cross(&[0.0, 1.0, 0.0], &forward));
    let down = cross(&forward, &right);
    let r_w2c = std::array::from_fn(|k| [right, down, forward][k / 3][k % 3]);
    CameraPose {
        frame_idx: i,
        id: format!("v{i}"),
        r_w2c,
        t_w2c: mv3(&r_w2c, &eye).map(|v| -v),
        focal: 360.0,
        cx: (SIZE.0 - 1) as f64 * 0.5,
        cy: (SIZE.1 - 1) as f64 * 0.5,
        registered: true,
        ..CameraPose::default()
    }
}

fn render(pose: &CameraPose) -> Img {
    let (eye, inverse) = (pose.center(), tr3(&pose.r_w2c));
    let mut image = Img::new(SIZE.0, SIZE.1, [0; 3]);
    for v in 0..SIZE.1 {
        for u in 0..SIZE.0 {
            let ray =
                mv3(&inverse, &[(u as f64 - pose.cx) / pose.focal, (v as f64 - pose.cy) / pose.focal, 1.0]);
            let mut t = (2.7 - eye[2]) / ray[2];
            for _ in 0..6 {
                t = (height(eye[0] + t * ray[0], eye[1] + t * ray[1]) - eye[2]) / ray[2];
            }
            let (x, y) = (eye[0] + t * ray[0], eye[1] + t * ray[1]);
            let g = 125.0
                + 30.0 * (23.0 * x + 9.0 * y).sin()
                + 30.0 * (11.0 * x - 27.0 * y).cos()
                + 25.0 * (41.0 * x + 37.0 * y + 3.0 * (5.0 * x).sin()).sin()
                + 20.0 * (13.0 * x + 15.0 * y).cos();
            image.set(u as i64, v as i64, [g.clamp(0.0, 255.0) as u8; 3]);
        }
    }
    image
}

fn add_view(root: &Scratch, packet: &mut IngestedPacket, model: &mut SparseModel, pose: CameraPose) {
    let path = root.0.join(format!("{}.png", pose.id));
    save_png(&render(&pose), path.to_str().unwrap()).unwrap();
    packet.frames.push(FrameEntry {
        id: pose.id.clone(),
        path,
        width: SIZE.0 as u32,
        height: SIZE.1 as u32,
        ..FrameEntry::default()
    });
    packet.masks.push(None);
    model.poses.push(pose);
}

fn add_tracks(model: &mut SparseModel, cx: f64, views: std::ops::Range<usize>) {
    for i in 0..36 {
        let (x, y) = (cx - 0.45 + 0.18 * (i % 6) as f64, -0.35 + 0.14 * (i / 6) as f64);
        model.tracks.push(Track3D {
            xyz: [x, y, height(x, y)],
            obs: views.clone().map(|v| (v, i)).collect(),
            ..Track3D::default()
        });
    }
}

/// A short pass over the target, then a long flight away from it.
fn capture(root: &Scratch, far: usize) -> (IngestedPacket, SparseModel) {
    let (mut packet, mut model) = (IngestedPacket::default(), SparseModel::default());
    let target = [0.0, 0.0, 2.7];
    for i in 0..NEAR_VIEWS {
        let x = -0.6 + 0.24 * i as f64;
        let y = if i % 2 == 0 { 0.1 } else { -0.1 };
        add_view(root, &mut packet, &mut model, camera(i, [x, y, 0.0], target));
    }
    add_tracks(&mut model, 0.0, 0..NEAR_VIEWS);
    for k in 0..far {
        let x = 10.0 + 0.2 * k as f64;
        add_view(root, &mut packet, &mut model, camera(NEAR_VIEWS + k, [x, 0.0, 0.0], [x, 0.0, 2.7]));
    }
    for k in (0..far.saturating_sub(5)).step_by(5) {
        add_tracks(&mut model, 10.4 + 0.2 * k as f64, NEAR_VIEWS + k..NEAR_VIEWS + k + 6);
    }
    (packet, model)
}

fn inside(p: V3) -> bool {
    (0..3).all(|k| MIN[k] <= p[k] && p[k] <= MAX[k])
}

fn count_inside(cloud: &DenseCloud) -> usize {
    cloud.points.iter().filter(|p| inside(p.xyz.map(f64::from))).count()
}

fn solve(packet: &IngestedPacket, model: &SparseModel, spec: Value) -> (DenseCloud, Value) {
    let spec = RoiSpec::from_json(spec).unwrap();
    reconstruct_dense_in_roi(packet, model, DenseQuality::Draft, &spec).unwrap()
}

#[test]
fn a_briefly_seen_target_survives_a_long_capture() {
    let root = Scratch::new("long");
    let (packet, model) = capture(&root, FAR_VIEWS);
    let whole = reconstruct_dense(&packet, &model, DenseQuality::Draft).unwrap();
    let (cloud, report) = solve(&packet, &model, json!({ "min": MIN, "max": MAX }));
    let (before, after) = (count_inside(&whole), count_inside(&cloud));
    eprintln!("points in region: whole scene {before}, region only {after}");
    assert!(after > 2000 && after > 5 * before, "before {before}, after {after}");
    assert_eq!(after, cloud.points.len());
    assert_eq!(report["points"], json!(after));
    let used: Vec<_> = report["views"].as_array().unwrap().iter().map(|v| v["frame"].clone()).collect();
    assert_eq!(used, (0..NEAR_VIEWS).map(|i| json!(format!("v{i}"))).collect::<Vec<_>>());

    let mut errors: Vec<f64> = cloud
        .points
        .iter()
        .map(|p| {
            let [x, y, z] = p.xyz.map(f64::from);
            (z - height(x, y)).abs()
        })
        .collect();
    errors.sort_unstable_by(f64::total_cmp);
    assert!(errors[errors.len() * 9 / 10] < 0.02, "{}", errors[errors.len() * 9 / 10]);
}

#[test]
fn a_picked_region_follows_the_requested_spacing() {
    let root = Scratch::new("pick");
    let (packet, model) = capture(&root, 0);
    let px = model.poses[2].project(&[0.0, 0.0, 2.7]).unwrap();
    let pick = |gsd: f64| json!({ "seen": [{ "frame": "v2", "px": px }], "radiusPx": 70.0, "gsdPx": gsd });
    let (fine, report) = solve(&packet, &model, pick(1.0));
    let (coarse, coarse_report) = solve(&packet, &model, pick(2.0));
    assert_eq!(report["shape"], json!("cylinder"));
    let gsd = |r: &Value| r["gsd"].as_f64().unwrap();
    assert!((gsd(&coarse_report) / gsd(&report) - 2.0).abs() < 0.15);
    assert!(coarse.points.len() > 200 && fine.points.len() > 2 * coarse.points.len());
    let radius = report["radius"].as_f64().unwrap();
    let center: V3 = from_value(report["center"].clone()).unwrap();
    assert!(cloud_within(&fine, center, radius * 1.5));

    let unseen = RoiSpec::from_json(json!({ "min": [50.0, 50.0, 50.0], "max": [51.0, 51.0, 51.0] })).unwrap();
    assert!(reconstruct_dense_in_roi(&packet, &model, DenseQuality::Draft, &unseen).is_err());
}

fn cloud_within(cloud: &DenseCloud, center: V3, reach: f64) -> bool {
    cloud.points.iter().all(|p| sight::geom::norm(&sub(&p.xyz.map(f64::from), &center)) <= reach)
}

#[test]
fn auto_reads_the_region_before_ingesting() {
    let root = Scratch::new("cli");
    let input = root.0.join("in");
    std::fs::create_dir_all(&input).unwrap();
    std::fs::write(input.join("roi.json"), r#"{"min":[0,0,0],"max":[0,1,1]}"#).unwrap();
    let run = |extra: &[&str]| -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_sight"))
            .args(["auto", "--input"])
            .arg(&input)
            .arg("--out")
            .arg(root.0.join("out"))
            .args(extra)
            .output()
            .unwrap();
        from_slice(&out.stdout).unwrap()
    };
    let reason = |v: Value| v["reason"].as_str().unwrap_or_default().to_string();
    assert!(reason(run(&[])).contains("max must exceed min"));
    let other = root.0.join("other.json");
    std::fs::write(&other, r#"{"seen":[],"radiusPx":10}"#).unwrap();
    assert!(reason(run(&["--roi", other.to_str().unwrap()])).contains("at least one pick"));
}
