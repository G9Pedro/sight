//! Prints the values that `src/measure_oracle_tests.blood` asserts.
use sight::auto_types::*;
use sight::geom::{add, mv3, tr3, Rng, V3};

fn rotation() -> [f64; 9] {
    let q = [0.18, -0.11, 0.27, 1.0f64];
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    tr3(&qxyzw_to_rot_c2w(&[q[0] / n, q[1] / n, q[2] / n, q[3] / n]))
}

fn noisy(rng: &mut Rng, p: V3) -> V3 {
    let a = rng.range(-0.0004, 0.0004);
    let b = rng.range(-0.0004, 0.0004);
    let c = rng.range(-0.0004, 0.0004);
    [p[0] + a, p[1] + b, p[2] + c]
}

fn scene(rng: &mut Rng) -> Vec<V3> {
    let ring = [[0.0, 0.0], [0.4, 0.0], [0.4, 0.2], [0.0, 0.2]];
    let mut pts = vec![];
    for i in 0..4 {
        let (a, b): ([f64; 2], [f64; 2]) = (ring[i], ring[(i + 1) % 4]);
        for j in 0..=24 {
            let t = j as f64 / 24.0;
            for k in 0..=20 {
                let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0.3 * k as f64 / 20.0];
                pts.push(noisy(rng, p));
            }
        }
    }
    for i in 0..21 {
        for j in 0..21 {
            for z in [0.0, 0.3] {
                pts.push(noisy(rng, [i as f64 * 0.02, j as f64 * 0.01, z]));
            }
        }
    }
    // A post beside the box, on a rational parametrization of the circle.
    for k in 0..=30 {
        for j in 0..90 {
            let s = (j % 45) as f64 / 45.0 * 2.0 - 1.0;
            let sign = if j < 45 { 1.0 } else { -1.0 };
            let c = sign * (1.0 - s * s) / (1.0 + s * s);
            let d = sign * 2.0 * s / (1.0 + s * s);
            pts.push(noisy(rng, [0.8 + 0.07 * c, 0.1 + 0.07 * d, 0.4 * k as f64 / 30.0]));
        }
    }
    pts
}

fn main() {
    let mut rng = Rng::new(97);
    let pts = scene(&mut rng);
    let cloud = |points: &[V3]| DenseCloud {
        points: points
            .iter()
            .map(|p| DensePoint { xyz: p.map(|v| v as f32), sigma_m: 0.0003, ..Default::default() })
            .collect(),
        kind: "dense MVS".into(),
        ..Default::default()
    };
    let ids = ["longest-horizontal-span", "minimum-horizontal-width", "envelope-height", "section-35-minimum-width", "diameter"];
    let requests: Vec<MeasurementRequest> =
        ids.iter().map(|id| MeasurementRequest { id: id.to_string(), definition: String::new() }).collect();
    let pose = CameraPose {
        frame_idx: 0,
        id: String::new(),
        r_w2c: rotation(),
        t_w2c: [0.1, -0.2, 3.0],
        focal: 900.0,
        focal_y: 0.0,
        cx: 480.0,
        cy: 300.0,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
        cov_center: [1e-7, 0.0, 0.0, 0.0, 2e-7, 0.0, 0.0, 0.0, 3e-7],
        registered: true,
    };
    let dump = |name: &str, out: (Vec<AutoElement>, Vec<AutoDimension>)| {
        for e in out.0 {
            println!("{name} E {} {} {:?}", e.id, e.kind, e.center_m);
        }
        for d in out.1 {
            println!("{name} D {} {:?} {:?}", d.id, d.value_m, d.error_m.unwrap());
        }
    };
    let packet = IngestedPacket { requests: requests.clone(), ..Default::default() };
    let model = SparseModel { frame: FrameKind::Local, poses: vec![pose.clone()], ..Default::default() };
    dump("local", sight::measure::measure_model(&packet, &model, &cloud(&pts)).unwrap());

    let rot = rotation();
    let turned: Vec<V3> = pts.iter().map(|p| add(&[0.3, -0.2, 0.5], &mv3(&rot, p), 0.5)).collect();
    let cov = [1e-6, 0.0, 0.0, 0.0, 3e-6, 0.0, 0.0, 0.0, 2e-6];
    let hint = |kind: &str, value_m: f64, sigma_m: f64| ScaleHint { kind: kind.into(), value_m, sigma_m };
    let packet = IngestedPacket {
        requests,
        scale_hints: vec![
            hint("Meters per_unit", 2.0, 0.01),
            hint("scale-bar-0-500", 1.0, 0.01),
            hint("height", 0.4, 0.004),
            hint("longest-horizontal-span", 0.89, 0.01),
            hint("unknown", 1.0, 0.01),
        ],
        ..Default::default()
    };
    let mut level = pose;
    level.r_w2c = sight::geom::mul3(&[0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0], &tr3(&rot));
    let mut model = SparseModel {
        poses: vec![level],
        tracks: turned.iter().step_by(3).map(|p| Track3D { xyz: *p, cov, ..Default::default() }).collect(),
        ..Default::default()
    };
    sight::fusion::fuse_multimodal(&packet, &mut model).unwrap();
    println!("fused TRACK {:?} {:?}", model.tracks[0].xyz, model.tracks[700].xyz);
    println!("fused COV {:?}", model.tracks[0].cov);
    println!("fused POSE {:?} {:?} {:?}", model.poses[0].r_w2c, model.poses[0].t_w2c, model.poses[0].cov_center);
    for n in &model.notes {
        println!("fused NOTE {n}");
    }
    dump("fused", sight::measure::measure_model(&packet, &model, &cloud(&turned)).unwrap());

    let ring = [[7.0, -2.0], [12.0, -2.0], [13.0, 1.0], [10.0, 3.0], [7.0, 1.0]];
    let mut wall = vec![];
    for i in 0..5 {
        let (a, b): ([f64; 2], [f64; 2]) = (ring[i], ring[(i + 1) % 5]);
        for j in 0..=30 {
            let t = j as f64 / 30.0;
            for k in 0..=16 {
                let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 4.0 * k as f64 / 16.0];
                wall.push(noisy(&mut rng, p));
            }
        }
    }
    let raw = |p: &V3| sight::geom::mv3(&tr3(&rot), p).map(|v| v / 2.75);
    let lng_lat: Vec<[f64; 2]> = ring.iter().map(|p| [14.0 + p[0] * 1.45e-5, 52.0 + p[1] * 0.9e-5]).collect();
    let packet = IngestedPacket {
        location: Some(GeoLocation { lng_lat: Some([14.0, 52.0]), ..Default::default() }),
        footprints: vec![FootprintPolygon { rings: vec![lng_lat], ..Default::default() }],
        ..Default::default()
    };
    let mut level = CameraPose::default();
    level.registered = true;
    level.r_w2c = sight::geom::mul3(&[0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0], &rot);
    let mut model = SparseModel {
        poses: vec![level],
        tracks: wall.iter().map(|p| Track3D { xyz: raw(p), cov, ..Default::default() }).collect(),
        ..Default::default()
    };
    sight::fusion::fuse_multimodal(&packet, &mut model).unwrap();
    println!("foot TRACK {:?} {:?}", model.tracks[0].xyz, model.tracks[1000].xyz);
    println!("foot POSE {:?} {:?}", model.poses[0].r_w2c, model.poses[0].t_w2c);
    for n in &model.notes {
        println!("foot NOTE {n}");
    }
}
