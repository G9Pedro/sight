use sight::auto_types::*;
use sight::fusion::fuse_multimodal;
use sight::geom::{add, cross, dot, mul3, mv3, norm, rodrigues, row, sub, tr3, Camera, Rng, V2, V3};
use sight::measure::measure_model;

fn packet(ids: &[&str]) -> IngestedPacket {
    IngestedPacket {
        requests: ids
            .iter()
            .map(|id| MeasurementRequest {
                id: id.to_string(),
                definition: String::new(),
            })
            .collect(),
        ..Default::default()
    }
}

fn cloud(points: &[V3], sigma: f64) -> DenseCloud {
    DenseCloud {
        points: points
            .iter()
            .map(|p| DensePoint {
                xyz: p.map(|v| v as f32),
                sigma_m: sigma as f32,
                ..Default::default()
            })
            .collect(),
        kind: "dense MVS".into(),
        ..Default::default()
    }
}

fn walls(ring: &[V2], height: f64, along: usize, levels: usize) -> Vec<V3> {
    let mut points = Vec::new();
    for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)).take(ring.len()) {
        for j in 0..=along {
            let t = j as f64 / along as f64;
            for k in 0..=levels {
                points.push([
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    height * k as f64 / levels as f64,
                ]);
            }
        }
    }
    points
}

fn box_points() -> Vec<V3> {
    let mut pts = walls(&[[0., 0.], [0.4, 0.], [0.4, 0.2], [0., 0.2]], 0.3, 24, 20);
    for i in 0..=20 {
        for j in 0..=20 {
            for z in [0., 0.3] {
                pts.push([i as f64 * 0.02, j as f64 * 0.01, z]);
            }
        }
    }
    pts
}

fn value(dims: &[AutoDimension], id: &str) -> f64 {
    dims.iter().find(|d| d.id == id).unwrap().value_m
}
fn metric() -> SparseModel {
    SparseModel {
        frame: FrameKind::Local,
        ..Default::default()
    }
}

#[test]
fn closed_box_primitives_and_exact_horizontal_calipers() {
    let rot = rodrigues(&[0., 0., 0.427]);
    let shift = [0.3, -0.7, 1.2];
    let points: Vec<_> = box_points().iter().map(|p| add(&shift, &mv3(&rot, p), 1.)).collect();
    let packet = packet(&[
        "longest-horizontal-span",
        "minimum-horizontal-width",
        "envelope-height",
        "section-35-minimum-width",
    ]);
    let (els, dims) = measure_model(&packet, &metric(), &cloud(&points, 0.)).unwrap();
    let mut maximum: f64 = 0.;
    for (id, truth) in [
        ("longest-horizontal-span", 0.4f64.hypot(0.2)),
        ("minimum-horizontal-width", 0.2),
        ("envelope-height", 0.3),
        ("section-35-minimum-width", 0.2),
    ] {
        maximum = maximum.max((value(&dims, id) - truth).abs());
    }
    assert!(maximum < 1e-5, "box dimension {maximum}");
    let expected = [
        ("ground", [0.2, 0.1, 0.]),
        ("plane", [0.2, 0.1, 0.3]),
        ("box", [0.2, 0.1, 0.15]),
        ("wall", [0., 0.1, 0.15]),
        ("wall", [0.4, 0.1, 0.15]),
        ("wall", [0.2, 0., 0.15]),
        ("wall", [0.2, 0.2, 0.15]),
    ];
    for (kind, p) in expected {
        let center = add(&shift, &mv3(&rot, &p), 1.);
        assert!(
            els.iter()
                .any(|e| e.kind == kind && norm(&sub(&center, &e.center_m)) < 0.0005),
            "{kind} {center:?}: {els:?}"
        );
    }
    println!("box max dimension error {maximum:.10} m");
}

fn lathe(levels: usize, radius: impl Fn(f64) -> f64) -> Vec<V3> {
    let mut pts = Vec::new();
    for k in 0..=levels {
        let t = k as f64 / levels as f64;
        for j in 0..180 {
            let a = j as f64 * std::f64::consts::TAU / 180.;
            pts.push([0.31 + radius(t) * a.cos(), -0.17 + radius(t) * a.sin(), 0.2 + 0.42 * t]);
        }
    }
    pts
}

#[test]
fn cylinder_fit_recovers_offset_axis_and_diameter() {
    let pts = lathe(20, |_| 0.09);
    let p = packet(&["diameter", "rise"]);
    let (els, dims) = measure_model(&p, &metric(), &cloud(&pts, 0.)).unwrap();
    let tube = els.iter().find(|e| e.kind == "cylinder").unwrap();
    let center_error = norm(&sub(&tube.center_m, &[0.31, -0.17, 0.41]));
    let diameter_error = (value(&dims, "diameter") - 0.18).abs();
    assert!(center_error < 0.0005 && diameter_error < 0.0005);
    assert!((value(&dims, "rise") - 0.42).abs() < 0.0005);
    println!("cylinder center {center_error:.10} m, diameter {diameter_error:.10} m");
}

#[test]
fn varying_sections_use_requested_band_and_preserve_ids() {
    let radius = |t: f64| 0.04 + 0.06 * t.powi(2);
    let pts = lathe(20, radius);
    let mut p = packet(&[
        "envelope-height",
        "section-15-longest-span",
        "section-35-minimum-width",
        "section-60-minimum-width",
        "section-85-longest-span",
    ]);
    p.requests.push(MeasurementRequest {
        id: "custom".into(),
        definition: "Minimum width of the surface cut at 60% of envelope height".into(),
    });
    p.requests.push(MeasurementRequest {
        id: "ignored".into(),
        definition: "mass".into(),
    });
    let (_, dims) = measure_model(&p, &metric(), &cloud(&pts, 0.)).unwrap();
    assert_eq!(dims.len(), 6);
    let mut worst: f64 = (value(&dims, "envelope-height") - 0.42).abs();
    for (id, t) in [
        ("section-15-longest-span", 0.15),
        ("section-35-minimum-width", 0.35),
        ("section-60-minimum-width", 0.60),
        ("section-85-longest-span", 0.85),
        ("custom", 0.60),
    ] {
        worst = worst.max((value(&dims, id) - 2. * radius(t)).abs());
    }
    assert!(worst < 0.0005, "section errors {worst}");
    println!("surface of revolution max section error {worst:.10} m");
}

fn camera(center: V3, target: V3) -> CameraPose {
    let c = Camera::look_at(center, target, 400., 320., 240.);
    CameraPose {
        registered: true,
        r_w2c: c.r,
        t_w2c: c.t,
        focal: c.f,
        cx: c.cx,
        cy: c.cy,
        ..Default::default()
    }
}

#[test]
fn noisy_dimensions_report_physical_uncertainty_and_resolution_floor() {
    let sigma = 0.00018;
    let mut rng = Rng::new(1504);
    let mut covered = 0usize;
    let mut total = 0;
    let mut max_error: f64 = 0.;
    for _ in 0..16 {
        let extents = [0.4, 0.2, 0.3];
        let first: V3 = std::array::from_fn(|_| sigma * rng.gauss());
        let opposite: V3 = std::array::from_fn(|_| sigma * rng.gauss());
        let points = box_points()
            .iter()
            .map(|p| {
                std::array::from_fn(|i| {
                    p[i] + first[i] + (opposite[i] - first[i]) * p[i] / extents[i] + sigma * rng.gauss()
                })
            })
            .collect::<Vec<_>>();
        let mut model = metric();
        let mut cam = camera([1., 0.3, 0.2], [0.; 3]);
        cam.cov_center = [sigma * sigma, 0., 0., 0., sigma * sigma, 0., 0., 0., sigma * sigma];
        model.poses.push(cam);
        let mut p = packet(&["longest-horizontal-span", "minimum-horizontal-width", "envelope-height"]);
        p.gsd_floor_m = Some(0.0001);
        let (_, dims) = measure_model(&p, &model, &cloud(&points, sigma)).unwrap();
        for (d, truth) in dims.iter().zip([0.4f64.hypot(0.2), 0.2, 0.3]) {
            let error = (d.value_m - truth).abs();
            let bound = d.error_m.unwrap();
            assert!((0.0001..0.002).contains(&bound));
            covered += usize::from(error <= bound);
            max_error = max_error.max(error);
            total += 1;
        }
    }
    println!("noisy box coverage {covered}/{total}, maximum absolute error {max_error:.10} m");
    assert_eq!(total, 48);
    assert!((0.55..=0.88).contains(&(covered as f64 / total as f64)));
}

#[test]
fn missing_or_unmatched_scale_never_creates_metric_values() {
    let pts = box_points();
    let mut p = packet(&["diameter"]);
    p.gsd_floor_m = Some(0.03);
    p.location = Some(GeoLocation {
        lng_lat: Some([0., 30.]),
        ..Default::default()
    });
    p.scale_hints.push(ScaleHint {
        kind: "scale-bar".into(),
        value_m: 3.,
        sigma_m: 0.01,
    });
    let mut m = SparseModel {
        poses: vec![camera([2., 3., 2.], [0.; 3])],
        tracks: pts
            .iter()
            .map(|xyz| Track3D {
                xyz: *xyz,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let old = m.clone();
    fuse_multimodal(&p, &mut m).unwrap();
    assert_eq!(m, old);
    let (els, dims) = measure_model(&p, &m, &cloud(&pts, 0.)).unwrap();
    assert!(!els.is_empty() && dims.is_empty());
    p.scale_hints = vec![ScaleHint {
        kind: "ortho-meters-per-unit".into(),
        value_m: 3.,
        sigma_m: 0.03,
    }];
    let (_, dims) = measure_model(&p, &m, &cloud(&pts, 0.)).unwrap();
    assert!((value(&dims, "diameter") - 3. * 0.4f64.hypot(0.2)).abs() < 0.001);
}

#[test]
fn footprint_recovers_similarity_with_gravity_datum_and_pose_covariance() {
    let ring = [[7., -2.], [12., -2.], [13., 1.], [10., 3.], [7., 1.]];
    let ground = walls(&ring, 4., 30, 16);
    let scale = 2.75;
    let rot = rodrigues(&[0.21, -0.36, 0.94]);
    let shift = [4., -5., 2.];
    let raw = |p: &V3| mv3(&tr3(&rot), &sub(p, &shift)).map(|v| v / scale);
    let cov = [0.000001, 0., 0., 0., 0.000003, 0., 0., 0., 0.000002];
    let mut model = SparseModel {
        tracks: ground
            .iter()
            .map(|p| Track3D {
                xyz: raw(p),
                cov,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let center = [19., -6., 3.];
    let mut cam = camera(center, [10., 0., 0.]);
    let roll = rodrigues(&[0., 0., 0.14]);
    cam.r_w2c = mul3(&mul3(&roll, &cam.r_w2c), &rot);
    cam.t_w2c = mv3(&cam.r_w2c, &raw(&center)).map(|v| -v);
    cam.cov_center = cov;
    model.poses.push(cam);
    let before = model.clone();
    let origin = [14., 52.];
    let lat = 52f64.to_radians();
    let e2 = 0.0066943799901413165;
    let w = (1. - e2 * lat.sin().powi(2)).sqrt();
    let ring_ll = ring
        .iter()
        .map(|p| {
            [
                origin[0] + (p[0] * w / (6378137. * lat.cos())).to_degrees(),
                origin[1] + (p[1] * w.powi(3) / (6378137. * (1. - e2))).to_degrees(),
            ]
        })
        .collect();
    let packet = IngestedPacket {
        location: Some(GeoLocation {
            lng_lat: Some(origin),
            ..Default::default()
        }),
        footprints: vec![FootprintPolygon {
            rings: vec![ring_ll],
            ..Default::default()
        }],
        ..Default::default()
    };
    fuse_multimodal(&packet, &mut model).unwrap();
    assert_eq!(model.frame, FrameKind::Local);
    let max_surface = model
        .tracks
        .iter()
        .zip(&ground)
        .map(|(t, p)| norm(&sub(&t.xyz, p)))
        .fold(0., f64::max);
    let pose_error = norm(&sub(&model.poses[0].center(), &center));
    println!("footprint maximum track {max_surface:.10} m, camera {pose_error:.10} m");
    assert!(max_surface < 0.001 && pose_error < 0.001, "{:?}", model.notes);
    let expected_cov = mul3(&mul3(&rot, &cov), &tr3(&rot)).map(|v| v * scale * scale);
    for (actual, expected) in model.poses[0].cov_center.iter().zip(expected_cov) {
        assert!((actual - expected).abs() < 1e-8);
    }
    assert_eq!(model.tracks[0].cov, model.poses[0].cov_center);
    let r = &model.poses[0].r_w2c;
    assert!((dot(&cross(&row(r, 0), &row(r, 1)), &row(r, 2)) - 1.).abs() < 1e-10);
    let reproj_before = before.poses[0].project(&before.tracks[0].xyz).unwrap();
    let reproj_after = model.poses[0].project(&model.tracks[0].xyz).unwrap();
    assert!((reproj_before[0] - reproj_after[0]).hypot(reproj_before[1] - reproj_after[1]) < 1e-8);
    let fused = model.clone();
    fuse_multimodal(&packet, &mut model).unwrap();
    assert_eq!(model, fused);
}

#[test]
fn elevated_control_uses_fitted_grade_and_preserves_height() {
    let mut pts = box_points();
    let i = pts.len();
    pts.push([0.17, 0.09, 0.185]);
    let pts: Vec<_> = pts.iter().map(|p| add(p, &[0., 0., 6.], 1.)).collect();
    let mut m = SparseModel {
        poses: vec![camera([2., 0.1, 6.3], [0., 0., 6.])],
        tracks: pts
            .iter()
            .map(|p| Track3D {
                xyz: *p,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let p = IngestedPacket {
        scale_hints: vec![ScaleHint {
            kind: format!("track-elevation-{i}"),
            value_m: 0.37,
            sigma_m: 0.001,
        }],
        ..Default::default()
    };
    fuse_multimodal(&p, &mut m).unwrap();
    assert_eq!(m.frame, FrameKind::Local);
    assert!((m.tracks[i].xyz[2] - 0.37).abs() < 1e-5);
    assert!(m.notes[0].contains("fitted grade plane"));
}

#[test]
fn tilted_cylinder_diameter_is_measured_across_its_axis() {
    let r = rodrigues(&[0.76, -0.38, 0.26]);
    let pts: Vec<_> = lathe(20, |_| 0.09).iter().map(|p| mv3(&r, p)).collect();
    let (els, dims) = measure_model(&packet(&["diameter"]), &metric(), &cloud(&pts, 0.)).unwrap();
    let tube = els.iter().find(|e| e.kind == "cylinder").unwrap();
    assert!(norm(&sub(&tube.center_m, &mv3(&r, &[0.31, -0.17, 0.41]))) < 0.0005);
    assert!((value(&dims, "diameter") - 0.18).abs() < 0.0005);
}

#[test]
fn physical_factors_use_corresponding_model_distances() {
    let pts = [[2., 3., 0.], [5., 7., 12.]];
    let cam = camera([20., 10., 0.], [0., 0., 0.]);
    for (kind, length) in [
        ("ortho-distance-0-1", 5.),
        ("lidar-distance-0-1", 13.),
        ("scale-bar-0-1", 13.),
    ] {
        let mut model = SparseModel {
            poses: vec![cam.clone()],
            tracks: pts
                .iter()
                .map(|p| Track3D {
                    xyz: *p,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let p = IngestedPacket {
            requests: packet(&["envelope-height"]).requests,
            scale_hints: vec![ScaleHint {
                kind: kind.into(),
                value_m: 2. * length,
                sigma_m: 0.02 * length,
            }],
            ..Default::default()
        };
        fuse_multimodal(&p, &mut model).unwrap();
        assert_eq!(model.frame, FrameKind::Local);
        assert!((norm(&sub(&model.tracks[0].xyz, &model.tracks[1].xyz)) - 26.).abs() < 1e-10);
        let (_, dims) = measure_model(&p, &model, &cloud(&box_points(), 0.)).unwrap();
        let error = dims[0].error_m.unwrap();
        assert!((error - 0.01 * dims[0].value_m).abs() < 1e-5, "{kind}: {error}");
    }
}

#[test]
fn polygon_calipers_agree_with_exhaustive_support_lines() {
    let mut rng = Rng::new(783);
    let mut worst: f64 = 0.;
    for n in [5, 7, 12, 33, 72] {
        let mut angles: Vec<_> = (0..n).map(|_| rng.range(0., std::f64::consts::TAU)).collect();
        angles.sort_by(f64::total_cmp);
        let ring: Vec<_> = angles.iter().map(|a| [a.cos() * 0.56, a.sin() * 0.29]).collect();
        let pts: Vec<_> = ring.iter().map(|p| [p[0], p[1], 0.1]).collect();
        let (_, dims) = measure_model(
            &packet(&["longest-horizontal-span", "minimum-horizontal-width"]),
            &metric(),
            &cloud(&pts, 0.),
        )
        .unwrap();
        let span = ring
            .iter()
            .flat_map(|a| ring.iter().map(move |b| (a[0] - b[0]).hypot(a[1] - b[1])))
            .fold(0., f64::max);
        let width = ring
            .iter()
            .zip(ring.iter().cycle().skip(1))
            .map(|(a, b)| {
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                ring.iter()
                    .map(|p| ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / dx.hypot(dy))
                    .fold(0., f64::max)
            })
            .fold(f64::INFINITY, f64::min);
        worst = worst
            .max((value(&dims, "longest-horizontal-span") - span).abs())
            .max((value(&dims, "minimum-horizontal-width") - width).abs());
    }
    assert!(worst < 1e-6);
    println!("calipers max absolute error vs exhaustive search {worst:.10} m");
}

#[test]
fn intersecting_wall_families_recover_vertical_without_camera_attitudes() {
    let pts = walls(&[[0., 0.], [0.47, 0.], [0.47, 0.24], [0., 0.24]], 0.9, 20, 12);
    let r = rodrigues(&[0.42, -0.35, 0.77]);
    let mut m = SparseModel {
        tracks: pts
            .iter()
            .map(|p| Track3D {
                xyz: mv3(&r, p),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let p = IngestedPacket {
        scale_hints: vec![ScaleHint {
            kind: "meters-per-unit".into(),
            value_m: 1.3,
            sigma_m: 0.001,
        }],
        ..Default::default()
    };
    fuse_multimodal(&p, &mut m).unwrap();
    assert_eq!(m.frame, FrameKind::Local);
    let vertical = sub(&m.tracks[12].xyz, &m.tracks[0].xyz);
    let tilt = vertical[0].hypot(vertical[1]).atan2(vertical[2]).to_degrees();
    println!("wall-family gravity tilt {tilt:.10} deg");
    assert!(tilt < 0.001 && (vertical[2] - 1.17).abs() < 1e-6);
}

#[test]
fn dimensions_project_directional_pose_covariance() {
    let mut m = metric();
    let mut cam = camera([3., 2., 1.], [0.; 3]);
    cam.cov_center = [0., 0., 0., 0., 0., 0., 0., 0., 0.0001];
    m.poses.push(cam);
    let mut p = packet(&["envelope-height", "minimum-horizontal-width"]);
    p.gsd_floor_m = Some(0.00007);
    let (_, dims) = measure_model(&p, &m, &cloud(&box_points(), 0.)).unwrap();
    assert!((dims[0].error_m.unwrap() - 0.01 * 2f64.sqrt()).abs() < 1e-6);
    assert!((dims[1].error_m.unwrap() - 0.00007).abs() < 1e-9);
}

#[test]
fn ransac_finds_walls_among_unrelated_tracks() {
    let mut pts = walls(&[[0., 0.], [2., 0.], [2., 1.], [0., 1.]], 1.5, 20, 18);
    let mut rng = Rng::new(791);
    for _ in 0..230 {
        pts.push([rng.range(-1., 3.), rng.range(-1., 2.), rng.range(-0.3, 1.8)]);
    }
    let (els, _) = measure_model(&packet(&[]), &metric(), &cloud(&pts, 0.)).unwrap();
    let wall_count = els.iter().filter(|e| e.kind == "wall").count();
    assert_eq!(wall_count, 4);
    for center in [[1., 0., 0.75], [0., 0.5, 0.75], [1., 1., 0.75], [2., 0.5, 0.75]] {
        assert!(
            els.iter()
                .any(|e| e.kind == "wall" && norm(&sub(&e.center_m, &center)) < 0.025),
            "{center:?} {els:?}"
        );
    }
}
