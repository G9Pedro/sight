use super::coverage::{self, Kind};
use super::models::{apply_hold, model_for, Hold, ModelOptions, ShapeModel};
use super::shape::{Occluders, Solid, IDENTITY};
use super::synth::*;
use super::*;
use crate::geom::{cross, dot, norm, sub, Rng};
use crate::json::{json, Decode, Encode, Value};
use crate::video::Movie;
use std::path::PathBuf;

fn capture(shape: Shape, extent: f64, n: usize, look: Look, seed: u64) -> (Vec<Shot>, Capture) {
    let target = shape.bounds().0;
    let cap = Capture::new(target, extent, n, seed);
    (shots(&Scene::new(&[shape], look, seed, target), &cap), cap)
}

fn model(shape: Shape) -> Box<dyn ShapeModel> {
    model_for(&shape, &ModelOptions::default()).unwrap()
}

fn exact() -> EdgeOptions {
    EdgeOptions { pose_sigma_px: Some(0.05), ..Default::default() }
}

fn assert_close(s: &EdgeSolution, truth: &[f64], tol: f64) {
    assert_eq!(s.status, Status::Ok, "{:?}", s.reason);
    for (i, t) in truth.iter().enumerate() {
        assert!((s.values[i] - t).abs() < tol, "param {i}: {} vs {t}", s.values[i]);
    }
}

fn tank(n: usize) -> (Vec<f64>, Vec<f64>, Vec<EdgeView>) {
    let mut rng = Rng::new(5);
    let truth = Kind::Tank.jitter(&mut rng);
    let (shots, cap) = capture(Kind::Tank.shape(&truth), 10.0, n, Look::Nominal, 11);
    (truth.clone(), Kind::Tank.seed(&truth, &mut rng), views(&shots, &cap.lens, Encoding::Srgb))
}

#[test]
fn rotated_box_fits_within_5mm() {
    let mut rng = Rng::new(3);
    let truth = Kind::Box.jitter(&mut rng);
    let (shots, cap) = capture(Kind::Box.shape(&truth), 13.0, 12, Look::Nominal, 21);
    let s = coverage::fit(
        Kind::Box,
        &Kind::Box.seed(&truth, &mut rng),
        &views(&shots, &cap.lens, Encoding::Srgb),
        0.05,
    );
    assert_close(&s, &truth[..5], 0.005);
    // Yaw as displacement at the end of the long wall.
    assert!(((s.values[5] - truth[5]) * 9.0).abs() < 0.005);
    assert_eq!(s.cov[6 * 7 + 6], 0.0, "a seated base stays fixed");
}

#[test]
fn tank_fits_from_eight_views_within_5mm() {
    let (truth, seed, views) = tank(8);
    let s = coverage::fit(Kind::Tank, &seed, &views, 0.05);
    assert_close(&s, &truth, 0.005);
    assert!(s.prior_dominated.is_empty());
    assert!((s.gsd_m - 200.0 / 2700.0).abs() < 0.01);
    assert_eq!(s.arc_deg, 360.0);
}

#[test]
fn pose_fixtures_are_calibrated() {
    let cases = ["pose-1", "pose-2", "pose-8", "arc-90", "drift-60", "gamma"].map(coverage::find);
    let trials = coverage::run(&cases, &[Kind::Tank, Kind::Box], 2, 12);
    let table = coverage::table(&trials);
    println!("{table}");
    let all: Vec<_> = trials.iter().collect();
    assert!(all.iter().all(|t| t.status != Status::Failed), "{table}");
    let z = coverage::zs(&all);
    assert!(coverage::coverage(&z) >= 0.9, "{table}");
    // Coverage alone would pass arbitrarily wide sigmas.
    assert!(coverage::rms(&z) > 0.25, "{table}");
    let gamma = coverage::zs(&all.iter().copied().filter(|t| t.case == "gamma").collect::<Vec<_>>());
    assert!(coverage::coverage(&gamma) >= 0.9, "{table}");
    let boxes: Vec<_> = all.iter().copied().filter(|t| t.case == "pose-2" && t.kind == Kind::Box).collect();
    assert!(coverage::size_rms(&boxes) < 0.01, "{table}");
}

#[test]
fn unsupported_views_are_skipped_and_missing_base_is_flagged() {
    let (truth, seed, mut views) = tank(10);
    let [w, h] = views[3].image.size();
    views[3].image = Luma::new(w, h, vec![0.3; w * h], views[3].image.origin(), 1.0, &[]).unwrap();
    let opt = ModelOptions { base_edges: Some(false), ..Default::default() };
    let m = model_for(&Kind::Tank.shape(&seed), &opt).unwrap();
    let s = solve(m.as_ref(), &views, &exact()).unwrap();
    assert_close(&s, &truth[..3], 0.01);
    assert!(!s.views.contains(&"v3".to_string()) && s.views.len() == 9);
    assert_eq!(s.prior_dominated, ["height"]);
    let groups = s.groups.unwrap();
    assert!(groups.iter().any(|g| g.view == "v3" && g.used == 0 && g.rms_px.is_none()));
}

#[test]
fn split_half_scale_and_failures() {
    let (_, seed, views) = tank(10);
    let m = model(Kind::Tank.shape(&seed));
    let plain = solve(m.as_ref(), &views, &exact()).unwrap();
    let opt = EdgeOptions { split_half: true, scale_sigma_ppm: Some(5000.0), ..exact() };
    let wide = solve(m.as_ref(), &views, &opt).unwrap();
    assert_eq!(plain.cov, wide.cov);
    assert!(wide.sigma_m.v > 0.06 && wide.split_half_m.unwrap().v > 0.06);

    let few = solve(m.as_ref(), &views[..1], &exact()).unwrap();
    assert_eq!(few.status, Status::Failed);
    assert_eq!(few.values[..4], seed[..]);
    let far = model(Kind::Tank.shape(&[500.0, 0.0, 4.5, 14.0]));
    assert_eq!(solve(far.as_ref(), &views, &exact()).unwrap().status, Status::Failed);
    let dup = [views[0].clone(), views[0].clone()];
    assert!(solve(m.as_ref(), &dup, &exact()).is_err());
}

#[test]
fn sphere_and_lying_cylinder_fit() {
    let ball = Shape::Sphere { center: [1.0, 2.0, 8.0], radius: 5.0 };
    let (s, cap) = capture(ball, 8.0, 10, Look::Nominal, 4);
    let m = model(Shape::Sphere { center: [1.2, 1.85, 8.15], radius: 4.85 });
    let r = solve(m.as_ref(), &views(&s, &cap.lens, Encoding::Srgb), &exact()).unwrap();
    assert_close(&r, &[1.0, 2.0, 8.0, 5.0], 0.01);

    let pipe = Shape::Cylinder { from: [-6.0, 0.0, 6.0], to: [6.0, 3.0, 6.0], radius: 3.0, inner: None };
    // Even light: the fixture shades the underside of a lying body close to the ground.
    let (s, cap) = capture(pipe, 10.0, 12, Look::Ideal, 6);
    let seed = Shape::Cylinder { from: [-5.85, 0.15, 6.1], to: [6.15, 3.15, 6.1], radius: 3.15, inner: None };
    let m = model(seed);
    let r = solve(m.as_ref(), &views(&s, &cap.lens, Encoding::Srgb), &exact()).unwrap();
    assert_eq!(r.status, Status::Ok, "{:?}", r.reason);
    let Shape::Cylinder { from, to, radius, .. } = m.shape_at(&r.values) else { panic!() };
    assert!((radius - 3.0).abs() < 0.01);
    assert!(norm(&sub(&from, &[-6.0, 0.0, 6.0])) < 0.015 && norm(&sub(&to, &[6.0, 3.0, 6.0])) < 0.015);
}

#[test]
fn tilt_recovers_a_leaning_axis() {
    let lean = Shape::Cylinder { from: [0.0, 0.0, 0.0], to: [0.5, -0.3, 16.0], radius: 3.0, inner: None };
    let (s, cap) = capture(lean, 11.0, 12, Look::Nominal, 8);
    let (mid, half) = (lean.bounds().0, 0.5 * norm(&[0.5, -0.3, 16.0]));
    let seed = Shape::Cylinder {
        from: [mid[0], mid[1], mid[2] - half],
        to: [mid[0], mid[1], mid[2] + half],
        radius: 3.0,
        inner: None,
    };
    let opt = ModelOptions { tilt: true, seated: Some(false), ..Default::default() };
    let m = model_for(&seed, &opt).unwrap();
    let r = solve(m.as_ref(), &views(&s, &cap.lens, Encoding::Srgb), &exact()).unwrap();
    assert_ne!(r.status, Status::Failed, "{:?}", r.reason);
    let Shape::Cylinder { to, .. } = m.shape_at(&r.values) else { panic!() };
    assert!(norm(&sub(&to, &[0.5, -0.3, 16.0])) < 0.03, "{to:?}");
}

#[test]
fn distortion_and_scaled_crops_are_honored() {
    let truth = Kind::Box.truth();
    let shape = Kind::Box.shape(&truth);
    let mut cap = Capture::new(shape.bounds().0, 13.0, 10, 9);
    (cap.lens.k1, cap.lens.k2, cap.lens.p1) = (-0.3, 0.1, 0.002);
    let s = shots(&Scene::new(&[shape], Look::Ideal, 9, cap.target), &cap);
    let seed = Kind::Box.seed(&truth, &mut Rng::new(2));
    let v = views(&s, &cap.lens, Encoding::Srgb);
    assert_close(&coverage::fit(Kind::Box, &seed, &v, 0.05), &truth[..5], 0.005);

    // The same pixels described as a half-scale copy of a frame twice as large.
    let doubled: Vec<EdgeView> = v
        .iter()
        .map(|v| {
            let mut d = v.clone();
            let l = &mut d.lens;
            (l.width, l.height, l.fx, l.fy, l.cx, l.cy) =
                (2 * l.width, 2 * l.height, 2.0 * l.fx, 2.0 * l.fy, 2.0 * l.cx, 2.0 * l.cy);
            let ([w, h], o) = (v.image.size(), v.image.origin());
            d.image = Luma::new(w, h, v.image.data().to_vec(), [2.0 * o[0], 2.0 * o[1]], 0.5, &[]).unwrap();
            d
        })
        .collect();
    let r = coverage::fit(Kind::Box, &seed, &doubled, 0.1);
    assert_close(&r, &truth[..5], 0.005);
}

#[test]
fn occluders_and_masks_remove_samples() {
    let (truth, seed, mut views) = tank(10);
    let m = model(Kind::Tank.shape(&seed));
    let eye = views[0].camera.center;
    let c = m.center(&m.params().iter().map(|p| p.value).collect::<Vec<_>>());
    let wall = Shape::Sphere { center: super::math::lerp(&c, &eye, 0.5), radius: 8.0 };
    let o = views[1].image.origin();
    let [w, h] = views[1].image.size();
    let data = views[1].image.data().to_vec();
    views[1].image = Luma::new(w, h, data, o, 1.0, &[[o[0], o[1], w as f64, h as f64]]).unwrap();
    let s = solve(m.as_ref(), &views, &EdgeOptions { occluders: vec![wall], ..exact() }).unwrap();
    assert_close(&s, &truth, 0.008);
    assert_eq!(s.views.len(), 8);
    assert!(!s.groups.unwrap().iter().any(|g| g.view == "v0"));
}

#[test]
fn ray_tests_match_the_solids() {
    let cone =
        Solid::new(&Shape::Cone { from: [0.0; 3], to: [0.0, 0.0, 10.0], radii: [4.0, 2.0], inner: None });
    let t = cone.trace(&[10.0, 0.0, 5.0], &[-1.0, 0.0, 0.0], 100.0).unwrap().t;
    assert!((t - 7.0).abs() < 1e-9);
    // Straight down through the top cap, and onto the flank.
    assert!((cone.trace(&[1.0, 0.0, 20.0], &[0.0, 0.0, -1.0], 100.0).unwrap().t - 10.0).abs() < 1e-9);
    assert!((cone.trace(&[3.0, 0.0, 20.0], &[0.0, 0.0, -1.0], 100.0).unwrap().t - 15.0).abs() < 1e-9);
    assert!((cone.trace(&[0.0, 0.0, -5.0], &[0.0, 0.0, 1.0], 100.0).unwrap().t - 5.0).abs() < 1e-9);
    assert!(cone.trace(&[5.0, 0.0, 20.0], &[0.0, 0.0, -1.0], 100.0).is_none());

    let tube = Shape::Cylinder { from: [0.0; 3], to: [0.0, 0.0, 10.0], radius: 4.0, inner: Some(3.0) };
    let occ = Occluders::new(&[tube]);
    assert!(!occ.hides(&[0.0, 0.0, 20.0], &[0.0, 0.0, -20.0], 0.01));
    assert!(occ.hides(&[3.5, 0.0, 20.0], &[3.5, 0.0, -20.0], 0.01));
    let wall = Occluders::new(&[Shape::Box { center: [0.0; 3], size: [2.0; 3], quat: IDENTITY }]);
    assert!(wall.hides(&[10.0, 0.0, 0.0], &[-10.0, 0.0, 0.0], 0.01));
    assert!(!wall.hides(&[10.0, 0.0, 0.0], &[1.0, 0.0, 0.0], 0.01));
}

#[test]
fn tangents_put_the_inside_on_the_left() {
    let lens = Lens::pinhole(3840, 2160, 2700.0);
    let image = Luma::new(4, 4, vec![0.5; 16], [0.0; 2], 1.0, &[]).unwrap();
    let shapes = [
        Kind::Box.shape(&Kind::Box.truth()),
        Kind::Tank.shape(&Kind::Tank.truth()),
        Shape::Sphere { center: [0.0, 0.0, 5.0], radius: 4.0 },
    ];
    for shape in shapes {
        let opt = ModelOptions { polarity: 1, ..Default::default() };
        let m = model_for(&shape, &opt).unwrap();
        let x: Vec<f64> = m.params().iter().map(|p| p.value).collect();
        for eye in [[150.0, 40.0, 90.0], [-120.0, 130.0, 60.0], [60.0, -180.0, 3.0]] {
            let view = EdgeView {
                id: "a".into(),
                camera: Camera::look_at("a", eye, m.center(&x)),
                lens: lens.clone(),
                image: image.clone(),
            };
            let mut samples = Vec::new();
            m.layout(&x, &view).evaluate(&x, &mut samples);
            assert!(samples.iter().any(|s| s.kind == EdgeKind::Silhouette));
            for s in samples.iter().filter(|s| s.kind == EdgeKind::Silhouette) {
                let inside = cross(&s.tangent, &sub(&s.point, &eye));
                assert!(dot(&inside, &sub(&m.center(&x), &s.point)) > 0.0, "{shape:?} group {}", s.group);
            }
        }
    }
}

struct Ridge {
    params: Vec<EdgeParam>,
    kind: EdgeKind,
}

struct RidgeLayout(EdgeKind);

impl EdgeLayout for RidgeLayout {
    fn evaluate(&self, p: &[f64], out: &mut Vec<EdgeSample>) {
        for k in 0..30 {
            let z = 1.0 + 8.0 * f64::from(k) / 29.0;
            out.push(EdgeSample {
                point: [p[0], p[1], z],
                tangent: [0.0, 0.0, 1.0],
                group: 0,
                kind: self.0,
                polarity: 0,
            });
        }
    }
}

impl EdgeModel for Ridge {
    fn params(&self) -> &[EdgeParam] {
        &self.params
    }
    fn layout(&self, _: &[f64], _: &EdgeView) -> Box<dyn EdgeLayout + '_> {
        Box::new(RidgeLayout(self.kind))
    }
    fn center(&self, p: &[f64]) -> V3 {
        [p[0], p[1], 5.0]
    }
}

#[test]
fn custom_models_fit_ridges_and_markings() {
    let mut cap = Capture::new([0.0, 0.0, 5.0], 8.0, 8, 3);
    cap.elevation_deg = 12.0;
    let marker = Shape::Sphere { center: cap.target, radius: 1.0 };
    let mut v =
        views(&shots(&Scene::new(&[marker], Look::Ideal, 3, cap.target), &cap), &cap.lens, Encoding::Srgb);
    for view in &mut v {
        // A thin bright line through (0.3, -0.2).
        let proj = Projector::new(&view.camera, &view.lens);
        let (a, b) = (proj.project(&[0.3, -0.2, -5.0]).unwrap(), proj.project(&[0.3, -0.2, 15.0]).unwrap());
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let ([w, h], o) = (view.image.size(), view.image.origin());
        let data = (0..w * h)
            .map(|i| {
                let (x, y) = (o[0] + (i % w) as f64 - a[0], o[1] + (i / w) as f64 - a[1]);
                let d = (x * dy - y * dx) / dx.hypot(dy);
                (0.2 + 0.5 * (-0.5 * d * d / 1.44).exp()) as f32
            })
            .collect();
        view.image = Luma::new(w, h, data, o, 1.0, &[]).unwrap();
    }
    for kind in [EdgeKind::Ridge, EdgeKind::Marking] {
        let params = ["x", "y"].map(|n| EdgeParam::new(n, 0.0, Unit::Meters, None)).to_vec();
        let r = solve(&Ridge { params, kind }, &v, &exact()).unwrap();
        assert_close(&r, &[0.3, -0.2], 0.01);
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sight-edgefit-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_png(path: &std::path::Path, px: &[u8], w: usize, h: usize) -> String {
    std::fs::write(path, crate::codec::encode_png(px, w, h, 1).unwrap()).unwrap();
    path.to_str().unwrap().into()
}

#[test]
fn request_answers_in_the_edge_solution_shape() {
    let dir = scratch("request");
    let truth = [0.5, -0.4, 4.5, 14.0];
    let shape = Kind::Tank.shape(&truth);
    let mut cap = Capture::new([0.0, 0.0, 7.0], 10.0, 10, 12);
    cap.lens = Lens::pinhole(1280, 960, 2700.0);
    let s = shots(&Scene::new(&[shape], Look::Nominal, 12, cap.target), &cap);
    let views: Vec<Value> = s
        .iter()
        .enumerate()
        .map(|(i, shot)| {
            let r = shot.rect;
            let path = dir.join(format!("{i}.png"));
            if i % 2 == 0 {
                let image = write_png(&path, &shot.px, r.width, r.height);
                json!({"camera": shot.camera, "image": image, "origin": [r.x, r.y]})
            } else {
                let mut full = vec![90u8; 1280 * 960];
                for y in 0..r.height {
                    let at = (r.y + y) * 1280 + r.x;
                    full[at..at + r.width].copy_from_slice(&shot.px[y * r.width..(y + 1) * r.width]);
                }
                json!({"id": format!("f{i}"), "camera": shot.camera, "image": write_png(&path, &full, 1280, 960)})
            }
        })
        .collect();
    let req = json!({
        "shape": Kind::Tank.shape(&[0.7, -0.6, 4.7, 13.8]),
        "params": {"radius": {"priorSigma": 1.0}},
        "lenses": [cap.lens],
        "views": views,
        "options": {"poseSigmaPx": 0.5, "splitHalf": true},
    });
    let out = crate::kernel::dispatch("edge-cad", req.clone()).unwrap();
    let keys: Vec<&str> = out.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        [
            "status",
            "values",
            "cov",
            "sigmaM",
            "splitHalfM",
            "priorDominated",
            "views",
            "offsets",
            "groups",
            "arcDeg",
            "gsdM",
            "rmsPx",
            "support",
            "names",
            "shape",
            "crops"
        ]
    );
    assert_eq!(out["status"].as_str(), Some("ok"));
    assert_eq!(out["cov"].as_array().unwrap().len(), 25);
    let Shape::Cylinder { radius, .. } = Shape::decode(&out["shape"]).unwrap() else { panic!() };
    assert!((radius - 4.5).abs() < 0.01);
    assert!(out["crops"]["f1"]["width"].as_u64().unwrap() < 1280);

    let mut fewer = req.clone();
    fewer["maxViews"] = 6.encode();
    assert_eq!(crate::edge_cad::run(fewer).unwrap()["crops"].as_object().unwrap().len(), 6);
    let mut bad = req;
    bad["params"] = json!({"diameter": {"fixed": true}});
    assert!(crate::edge_cad::run(bad).unwrap_err().to_string().contains("radius"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn invalid_requests_are_rejected() {
    let cam = Camera::look_at("a", [100.0, 0.0, 50.0], [0.0; 3]);
    let lens = Lens::pinhole(640, 480, 800.0);
    let run = |extra: Value| {
        let mut req = json!({"shape": Kind::Tank.shape(&Kind::Tank.truth()), "lenses": [lens], "views": [{"camera": cam}]});
        for (k, v) in extra.as_object().unwrap().iter() {
            req[k.as_str()] = v.clone();
        }
        crate::edge_cad::run(req).unwrap_err().to_string()
    };
    assert!(run(json!({})).contains("needs an image"));
    assert!(run(json!({"shape": {"type": "mesh"}})).contains("unsupported shape"));
    assert!(run(json!({"shape": {"type": "sphere", "center": [0, 0, 0], "radius": -1}})).contains("positive"));
    assert!(run(json!({"options": {"searchPx": -1}})).contains("searchPx"));
    assert!(run(json!({"lenses": []})).contains("unknown lens"));
    let tilted = Shape::Box { center: [0.0; 3], size: [1.0; 3], quat: [0.3826834, 0.0, 0.0, 0.9238795] };
    assert!(model_for(&tilted, &ModelOptions::default()).is_err());

    let mut m = model(Kind::Tank.shape(&Kind::Tank.truth()));
    apply_hold(m.as_mut(), "base", &Hold { prior_sigma: Some(0.1), ..Default::default() }).unwrap();
    assert!(!m.params()[4].fixed);
}

/// 32x32 MPEG-4 frames at 5 fps, with B-frames.
const CLIP: &[u8] = include_bytes!("../../video/mpeg4/seek.mp4");

#[test]
fn video_crops_match_the_native_frame() {
    for rot in [0u16, 90, 180, 270] {
        let mut movie = Movie::from_bytes(CLIP).unwrap();
        movie.video.rotation = rot;
        let yuv = movie.decode_yuv(1).unwrap();
        let mut grey = crate::image::Img::new(yuv.width, yuv.height, [0; 3]);
        for (i, &y) in yuv.planes[0].iter().enumerate() {
            grey.set((i % yuv.width) as i64, (i / yuv.width) as i64, [y; 3]);
        }
        let shown = crate::video::display(grey, rot, None);
        let mut reader = VideoCrops::new(movie, 100.0);
        assert_eq!(reader.frame_at(100.2).unwrap(), 1);
        assert_eq!(reader.frame_at(100.3).unwrap(), 1);
        assert!(reader.frame_at(99.0).is_err() && reader.frame_at(103.0).is_err());
        let rect = CropRect { x: 5, y: 7, width: 20, height: 11 };
        let crop = reader.read(1, [shown.w, shown.h], rect, Encoding::Linear, &[]).unwrap();
        assert_eq!(crop.origin(), [5.0, 7.0]);
        let table = if yuv.full_range {
            Encoding::Linear.table(0.0, 255.0)
        } else {
            Encoding::Linear.table(16.0, 219.0)
        };
        for y in 0..11 {
            for x in 0..20 {
                assert_eq!(crop.data()[y * 20 + x], table[usize::from(shown.get(5 + x, 7 + y)[0])]);
            }
        }
        assert!(reader.read(1, [24, 16], rect, Encoding::Srgb, &[]).is_err());
    }
}

#[test]
fn crop_surrounds_the_target() {
    let lens = Lens::pinhole(3840, 2160, 2700.0);
    let proj = Projector::new(&Camera::look_at("a", [200.0, 0.0, 0.0], [0.0; 3]), &lens);
    let c = CropRect::around(&proj, &[0.0, 0.0, 0.0], 5.0, 20.0).unwrap();
    assert!((c.width as f64 - 2.0 * (67.5 + 20.0)).abs() < 4.0);
    assert!(CropRect::around(&proj, &[400.0, 0.0, 0.0], 5.0, 20.0).is_none());
    let all = CropRect::around(&proj, &[200.0, 0.0, 0.0], 5.0, 20.0).unwrap();
    assert_eq!(all.cells(), [0, 0, 3840, 2160]);
}

#[test]
fn few_views_close_the_loop_only_around_the_target() {
    let arc = |deg: &[f64]| {
        let eyes: Vec<V3> =
            deg.iter().map(|d| [100.0 * d.to_radians().cos(), 100.0 * d.to_radians().sin(), 50.0]).collect();
        super::solver::arc_of(&eyes, &[0.0; 3]).1
    };
    assert!((arc(&[0.0, 1.0]) - 1.0).abs() < 1e-9);
    assert!((arc(&[0.0, 10.0, 20.0]) - 20.0).abs() < 1e-9);
    assert!((arc(&[0.0, 60.0, 120.0, 170.0]) - 170.0).abs() < 1e-9);
    assert_eq!(arc(&[0.0, 120.0, 240.0]), 360.0);
    assert_eq!(arc(&[0.0, 90.0, 180.0, 270.0]), 360.0);
}

#[test]
fn hollow_cylinder_keeps_its_wall() {
    let (truth, seed, views) = tank(8);
    let inner = truth[2] + 0.1;
    let tube = Shape::Cylinder {
        from: [seed[0], seed[1], 0.0],
        to: [seed[0], seed[1], seed[3]],
        radius: truth[2] + 0.2,
        inner: Some(inner),
    };
    let mut m = model(tube);
    assert!(apply_hold(m.as_mut(), "radius", &Hold { min: Some(inner), ..Default::default() }).is_err());
    let s = solve(m.as_ref(), &views, &exact()).unwrap();
    assert_eq!(s.status, Status::Weak, "{:?}", s.reason);
    assert!(s.reason.unwrap().contains("radius is at its bound"));
    m.shape_at(&s.values).validate().unwrap();
}
