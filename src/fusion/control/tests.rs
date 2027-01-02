use super::math::*;
use super::*;
use crate::auto_types::{
    AutoArgs, CameraPose, DenseCloud, DensePoint, FrameEntry, FrameKind, IngestedPacket, MaskImage,
    SparseModel, Track3D, VisualHull,
};
use crate::cli::{exec_value, Ctx};
use crate::geom::{add, cross, mul3, mv3, rodrigues, sub, tr3, unit, Rng};
use crate::json::{json, Decode, Value};
use std::path::PathBuf;

const LENS: Lens = Lens {
    width: 1600.,
    height: 1200.,
    fx: 1200.,
    fy: 1200.,
    cx: 800.,
    cy: 600.,
    k: [-0.05, 0.01, 0.002],
    p: [0.001, -0.001],
};

/// A synthetic site seen by cameras on an arc, expressed in an arbitrary solve frame.
struct Site {
    truth: Similarity,
    model: CameraModel,
    rng: Rng,
    noise: f64,
}

impl Site {
    fn new(seed: u64) -> Site {
        Site::arc(seed, 300., 80.)
    }

    fn arc(seed: u64, degrees: f64, radius: f64) -> Site {
        let truth = Similarity { scale: 7.5, rot: rodrigues(&[0.4, -0.7, 1.9]), offset: [120., -40., 15.] };
        let views = (0..16)
            .map(|i| {
                let a = (degrees * i as f64 / 16.).to_radians();
                let eye = [radius * a.cos(), radius * a.sin(), 30. + 8. * (i % 3) as f64];
                let fwd = unit(&sub(&[0., 0., 5.], &eye));
                let right = unit(&cross(&fwd, &UP));
                let down = cross(&fwd, &right);
                let w2c: [f64; 9] = std::array::from_fn(|k| [right, down, fwd][k / 3][k % 3]);
                View {
                    frame: format!("f{i}"),
                    at: Some(i as f64),
                    center: truth.invert(&eye),
                    r_w2c: mul3(&w2c, &truth.rot),
                    lens: LENS,
                    pose_sigma_px: None,
                }
            })
            .collect();
        let model = CameraModel {
            capture: Some("cap".into()),
            space: Space::Arbitrary,
            views,
            reproj_px: 0.,
            up: Some(truth_dir(&truth, &UP)),
            focus: Some(truth.invert(&[0., 0., 5.])),
        };
        Site { truth, model, rng: Rng::new(seed), noise: 0.5 }
    }

    fn px(&mut self, i: usize, p: &V3) -> Option<Value> {
        let (px, _) = self.model.views[i].project(&self.truth.invert(p))?;
        let px = [px[0] + self.noise * self.rng.gauss(), px[1] + self.noise * self.rng.gauss()];
        (px[0] > 0. && px[1] > 0. && px[0] < 1599. && px[1] < 1199.)
            .then(|| json!({ "frame": format!("f{i}"), "px": px, "sigmaPx": 0.5 }))
    }

    fn seen(&mut self, p: V3) -> Value {
        Value::Array((0..16).step_by(2).filter_map(|i| self.px(i, &p)).collect())
    }

    fn spot(&mut self) -> V3 {
        [self.rng.range(-25., 25.), self.rng.range(-25., 25.), self.rng.range(0., 15.)]
    }

    fn point(&mut self, id: &str, group: &str, at: V3, sigma: f64) -> Value {
        let noisy = at.map(|x| x + sigma * self.rng.gauss());
        json!({ "id": id, "group": group, "at": noisy, "sigmaM": sigma, "seen": self.seen(at) })
    }

    fn points(&mut self, n: usize, sigma: f64) -> Vec<Value> {
        (0..n)
            .map(|i| {
                let at = self.spot();
                self.point(&format!("p{i}"), &format!("g{}", i / 2), at, sigma)
            })
            .collect()
    }

    fn bar(&mut self, id: &str, error: f64) -> Value {
        let a = self.spot();
        let b = add(&a, &[12., 5., 3.], 1.);
        let length = dist(&a, &b) + error + 0.02 * self.rng.gauss();
        json!({ "id": id, "group": id, "lengthM": length, "sigmaM": 0.02, "a": self.seen(a), "b": self.seen(b) })
    }

    fn ground(&mut self) -> Value {
        let seen: Vec<Value> = (0..8)
            .map(|_| {
                let p = [self.rng.range(-20., 20.), self.rng.range(-20., 20.), 0.];
                self.seen(p)
            })
            .collect();
        json!({ "id": "ground", "group": "ground", "origin": [0., 0., 0.], "normal": [0., 0., 1.], "sigmaM": 0.05, "seen": seen })
    }

    fn plumb(&mut self, id: &str, base: V3) -> Value {
        let top = add(&base, &UP, 15.);
        json!({ "id": id, "group": id, "sigmaRad": 0.002, "bottom": self.seen(base), "top": self.seen(top) })
    }

    fn sparse(&self, mark: &V3) -> (IngestedPacket, SparseModel) {
        let packet = IngestedPacket {
            frames: self
                .model
                .views
                .iter()
                .map(|v| FrameEntry { id: v.frame.clone(), width: 1600, height: 1200, ..Default::default() })
                .collect(),
            ..Default::default()
        };
        let model = SparseModel {
            poses: self
                .model
                .views
                .iter()
                .enumerate()
                .map(|(i, v)| CameraPose {
                    frame_idx: i,
                    id: v.frame.clone(),
                    r_w2c: v.r_w2c,
                    t_w2c: mv3(&v.r_w2c, &v.center).map(|x| -x),
                    focal: 1200.,
                    cx: 800.,
                    cy: 600.,
                    k1: -0.05,
                    k2: 0.01,
                    p1: 0.001,
                    p2: -0.001,
                    registered: true,
                    ..Default::default()
                })
                .collect(),
            tracks: vec![Track3D { xyz: self.truth.invert(mark), ..Default::default() }],
            ..Default::default()
        };
        (packet, model)
    }

    /// Control points each picked in a single frame.
    fn rays(&mut self, n: usize) -> Vec<Value> {
        (0..n)
            .map(|i| {
                let at = self.spot();
                let mut p = self.point(&format!("r{i}"), &format!("g{}", i / 2), at, 0.05);
                p["seen"] = json!([(0..16).find_map(|k| self.px((3 * i + k) % 16, &at)).unwrap()]);
                p
            })
            .collect()
    }

    fn run(&self, doc: Value) -> Result<Registration, Refusal> {
        register(&self.model, &Control::parse(&doc).unwrap())
    }

    /// Largest miss of the fitted transform over the site.
    fn error(&self, r: &Registration) -> f64 {
        [[20., 20., 0.], [-20., 15., 10.], [5., -20., 5.], [0., 0., 0.]]
            .iter()
            .map(|p| dist(&r.transform.apply(&self.truth.invert(p)), p))
            .fold(0., f64::max)
    }
}

fn truth_dir(t: &Similarity, d: &V3) -> V3 {
    mtv3(&t.rot, d)
}

fn shift(p: &mut Value, by: V3) {
    let at: V3 = Decode::decode(&p["at"]).unwrap();
    p["at"] = json!(add(&at, &by, 1.));
}

fn rejected<'a>(r: &'a Registration, id: &str) -> Option<&'a Rejection> {
    r.rejected.iter().find(|x| x.control == id)
}

#[test]
fn every_kind_of_control_registers_and_is_held_out_by_group() {
    let mut s = Site::new(1);
    let mut points = s.points(10, 0.05);
    points[0]["sigmaM"] = json!({ "h": 0.05, "v": 0.08 });
    let doc = json!({
        "points": points,
        "planes": [s.ground()],
        "scaleBars": [s.bar("bar-a", 0.), s.bar("bar-b", 0.)],
        "plumb": [s.plumb("mast", [3., 4., 0.])],
    });
    let r = s.run(doc).unwrap();
    assert_eq!(r.mode, Mode::Absolute);
    assert!(r.rejected.is_empty(), "{:?}", r.rejected);
    assert!(s.error(&r) < 0.15, "{}", s.error(&r));
    assert_eq!(r.residuals.len(), 14);
    assert!(r.residuals.iter().all(|x| x.used && x.held_out.is_some()));
    let g0 = r.groups.iter().find(|g| g.group == "g0").unwrap();
    assert_eq!(g0.items, ["p0", "p1"]);
    assert!(g0.outcome.is_ok());
    assert!(r.sigma_h > 0.005 && r.sigma_h < 0.1, "{}", r.sigma_h);
    assert!(r.scale_sigma > 0. && r.scale_sigma < 0.005);
    assert_eq!(r.covariance.as_ref().map(Vec::len), Some(49));
}

#[test]
fn sigma_and_group_are_required() {
    let mut s = Site::new(2);
    let good = s.point("a", "g", [0., 0., 0.], 0.1);
    let mut plumb = s.plumb("m", [0., 0., 0.]);
    let strip = |v: &Value, k: &str| {
        let mut v = v.clone();
        v.as_object_mut().unwrap().shift_remove(k);
        v
    };
    let err = |doc: Value| Control::parse(&doc).unwrap_err().to_string();
    assert!(err(json!({ "points": [strip(&good, "sigmaM")] })).contains("`sigmaM` is required"));
    assert!(err(json!({ "points": [strip(&good, "group")] })).contains("`group` is required"));
    let mut zero = good.clone();
    zero["sigmaM"] = json!(0.);
    assert!(err(json!({ "points": [zero] })).contains("positive"));
    let bar = s.bar("b", 0.);
    assert!(err(json!({ "scaleBars": [strip(&bar, "sigmaM")] })).contains("sigmaM"));
    let plane = s.ground();
    assert!(err(json!({ "planes": [strip(&plane, "group")] })).contains("group"));
    assert!(err(json!({ "plumb": [strip(&plumb, "sigmaRad")] })).contains("sigmaRad"));
    plumb["extra"] = json!(1);
    assert!(err(json!({ "plumb": [plumb] })).contains("unknown field"));
    assert!(err(json!({ "points": [good.clone(), good] })).contains("duplicate"));
}

#[test]
fn precise_control_outweighs_loose_control() {
    let mut s = Site::new(3);
    s.noise = 0.;
    let mut points = s.points(12, 0.01);
    for (i, p) in points.iter_mut().enumerate() {
        if i % 2 == 0 {
            shift(p, [1., 0., 0.]);
            p["sigmaM"] = json!(2.);
        }
    }
    let r = s.run(json!({ "points": points })).unwrap();
    assert!(s.error(&r) < 0.05, "{}", s.error(&r));
}

#[test]
fn outliers_and_unusable_items_are_reported() {
    let mut s = Site::new(4);
    let mut points = s.points(14, 0.05);
    shift(&mut points[3], [4., -3., 2.]);
    shift(&mut points[8], [0., 0., 0.8]);
    points.push(json!({ "id": "lost", "group": "x", "at": [0., 0., 0.], "sigmaM": 0.1,
        "seen": [{ "frame": "nowhere", "px": [10., 10.] }] }));
    let mut torn = s.point("torn", "y", [0., 0., 0.], 0.1);
    torn["seen"] = json!([{ "frame": "f0", "px": [800., 600.] }, { "frame": "f4", "px": [300., 200.] }]);
    points.push(torn);
    let mut short = s.bar("short", 0.);
    short["a"] = json!([short["a"][0].clone()]);
    let doc = json!({ "points": points, "scaleBars": [s.bar("good", 0.), s.bar("bad", 3.), short] });
    let r = s.run(doc).unwrap();
    for (id, code) in [
        ("p3", "outlier"),
        ("p8", "outlier"),
        ("bad", "outlier"),
        ("lost", "unobserved"),
        ("torn", "inconsistentPicks"),
        ("short", "noDepth"),
    ] {
        assert_eq!(rejected(&r, id).map(|x| x.code), Some(code), "{id}: {:?}", r.rejected);
    }
    assert_eq!(r.rejected.len(), 6, "{:?}", r.rejected);
    let bad = r.residuals.iter().find(|x| x.control == "bad").unwrap();
    assert!(!bad.used && (bad.score.residual_m + 3.).abs() < 0.2);
    assert!(s.error(&r) < 0.15);
}

#[test]
fn a_shifted_structure_is_rejected_as_a_group() {
    let mut s = Site::new(5);
    let mut points = vec![];
    for i in 0..36 {
        let at = s.spot();
        let mut p = s.point(&format!("p{i}"), &format!("g{}", i / 6), at, 0.2);
        if i < 6 {
            // 2.5 sigma each: unremarkable alone, plain together.
            shift(&mut p, [0.4, 0.3, 0.]);
        }
        points.push(p);
    }
    let r = s.run(json!({ "points": points })).unwrap();
    assert_eq!(r.rejected.len(), 6, "{:?}", r.rejected);
    assert!(r.rejected.iter().all(|x| x.group == "g0" && x.reason.contains("group g0")), "{:?}", r.rejected);
}

#[test]
fn optimistic_sigmas_inflate_instead_of_emptying_the_fit() {
    let mut s = Site::new(6);
    s.noise = 0.05;
    let mut points = s.points(20, 0.5);
    for p in &mut points {
        p["sigmaM"] = json!(0.1);
    }
    let r = s.run(json!({ "points": points })).unwrap();
    assert!(r.rejected.len() <= 2, "{:?}", r.rejected);
    assert!(r.inflation > 2.5 && r.review, "{}", r.inflation);
}

#[test]
fn reported_sigma_covers_the_true_error() {
    let (mut inside, mut total, mut alarms) = (0, 0, 0);
    for seed in 0..40 {
        let mut s = Site::new(100 + seed);
        let points = s.points(10, 0.3);
        let r = s.run(json!({ "points": points })).unwrap();
        alarms += usize::from(!r.rejected.is_empty());
        let truth = s.truth.apply(&r.transform.invert(&r.pivot));
        let miss = sub(&r.pivot, &truth);
        for (k, sigma) in [r.sigma_h, r.sigma_h, r.sigma_v].iter().enumerate() {
            total += 1;
            inside += usize::from(miss[k].abs() < 2. * sigma);
        }
    }
    assert!(inside >= total * 85 / 100, "{inside}/{total}");
    assert!(alarms <= 1, "{alarms} clean fits rejected control");
}

#[test]
fn plan_only_control_needs_height_from_elsewhere() {
    let mut s = Site::new(7);
    let mut points = s.points(8, 0.05);
    for p in &mut points {
        p["planOnly"] = json!(true);
        p["at"][2] = json!(-500.);
    }
    let plumb = vec![s.plumb("m1", [0., 0., 0.]), s.plumb("m2", [10., 5., 0.])];
    let refused = s.run(json!({ "points": points.clone(), "plumb": plumb.clone() })).unwrap_err();
    assert!(refused.reason.contains("height"), "{}", refused.reason);
    let ground = s.ground();
    let r = s.run(json!({ "points": points, "plumb": plumb, "planes": [ground] })).unwrap();
    assert!(s.error(&r) < 0.2, "{}", s.error(&r));
}

#[test]
fn single_view_picks_edges_and_horizon_contribute() {
    let mut s = Site::new(8);
    let mut points = s.points(8, 0.05);
    let mut lone = s.point("lone", "lone", [5., -5., 8.], 0.05);
    lone["seen"] = json!([s.px(3, &[5., -5., 8.]).unwrap()]);
    points.push(lone);
    let edge = json!({ "id": "edge", "group": "edge", "sigmaRad": 0.002,
        "bottom": [s.px(2, &[0., 0., 0.]).unwrap()], "top": [s.px(2, &[0., 0., 15.]).unwrap()] });
    // Horizon picks along the level of each camera, lowered by the dip.
    let mut horizon = vec![];
    for i in [0, 5, 9] {
        let eye = s.truth.apply(&s.model.views[i].center);
        let dip = 0.92 * (2. * eye[2] / 6_371_000f64).sqrt();
        for side in [-0.3f64, 0., 0.3] {
            let a = (-eye[1]).atan2(-eye[0]) + side;
            let far = add(&eye, &[a.cos() * dip.cos(), a.sin() * dip.cos(), -dip.sin()], 5000.);
            horizon.extend(s.px(i, &far));
        }
    }
    assert!(horizon.len() >= 3);
    let doc = json!({ "points": points, "plumb": [edge],
        "horizon": [{ "id": "sea", "group": "sea", "sigmaRad": 0.002, "seen": horizon }] });
    let r = s.run(doc).unwrap();
    assert!(r.rejected.is_empty(), "{:?}", r.rejected);
    for id in ["lone", "edge", "sea"] {
        let x = r.residuals.iter().find(|x| x.control == id).unwrap();
        assert!(x.used && x.score.normalized.abs() < 3., "{x:?}");
    }
}

#[test]
fn planes_alone_can_register() {
    let mut s = Site::new(9);
    let mut planes = vec![s.ground()];
    let walls: [(&str, V3, V3); 3] = [
        ("east", [10., 0., 5.], [1., 0., 0.]),
        ("north", [0., 12., 5.], [0., 1., 0.]),
        ("slant", [-10., -8., 5.], unit(&[1., 0.6, 0.3])),
    ];
    for (id, origin, normal) in walls {
        let [a, b] = tangents(&normal);
        let seen: Vec<Value> = (0..8)
            .map(|_| {
                let p = add(&add(&origin, &a, s.rng.range(-6., 6.)), &b, s.rng.range(-6., 6.));
                s.seen(p)
            })
            .collect();
        planes.push(json!({ "id": id, "group": id, "origin": origin, "normal": normal, "sigmaM": 0.05, "seen": seen }));
    }
    let r = s.run(json!({ "planes": planes, "settings": { "minControlPoints": 0 } })).unwrap();
    assert!(s.error(&r) < 0.3, "{}", s.error(&r));
}

#[test]
fn scale_bars_alone_give_relative_output_only_when_asked() {
    let mut s = Site::new(10);
    let bars: Vec<Value> = (0..5).map(|i| s.bar(&format!("b{i}"), if i == 2 { 4. } else { 0. })).collect();
    let plumb = vec![s.plumb("m1", [0., 0., 0.]), s.plumb("m2", [10., 5., 0.])];
    let mut doc = json!({ "scaleBars": bars, "plumb": plumb });
    assert!(s.run(doc.clone()).unwrap_err().reason.contains("control points"));
    doc["relativeOnly"] = json!(true);
    let r = s.run(doc).unwrap();
    assert_eq!(r.mode, Mode::Relative);
    assert!((r.transform.scale / 7.5 - 1.).abs() < 0.005);
    assert!(rejected(&r, "b2").is_some());
    assert!(r.assumed.contains(&"heading") && r.covariance.is_none());
    let up = r.transform.direction(&truth_dir(&s.truth, &UP));
    assert!(angle(&up, &UP) < 0.01);
    assert!(r.rotation_sigma.is_some() && r.review);
}

#[test]
fn picks_match_by_time_and_resize() {
    let mut s = Site::new(11);
    let mut points = s.points(8, 0.05);
    for p in &mut points {
        for pick in p["seen"].as_array_mut().unwrap() {
            let i: f64 = pick["frame"].as_str().unwrap()[1..].parse().unwrap();
            let half = |k: usize| (pick["px"][k].as_f64().unwrap() + 0.5) / 2. - 0.5;
            *pick = json!({ "capture": "cap", "at": i + 0.01, "size": [800, 600], "px": [half(0), half(1)], "sigmaPx": 0.25 });
        }
        p["seen"].as_array_mut().unwrap().push(json!({ "capture": "other", "at": 0., "px": [1., 1.] }));
    }
    let r = s.run(json!({ "points": points.clone() })).unwrap();
    assert!(r.rejected.is_empty() && r.ignored.is_empty());
    s.model.capture = None;
    assert!(s.run(json!({ "points": points.clone() })).unwrap_err().reason.contains("`capture`"));
    assert!(s.run(json!({ "capture": "cap", "points": points })).is_ok());
    assert!(s.error(&r) < 0.15);
}

#[test]
fn a_stray_pick_is_ignored_and_named() {
    let mut s = Site::new(12);
    let mut points = s.points(8, 0.05);
    points[0]["seen"][1]["px"][0] = json!(points[0]["seen"][1]["px"][0].as_f64().unwrap() + 40.);
    let r = s.run(json!({ "points": points })).unwrap();
    assert_eq!(r.ignored.len(), 1);
    assert_eq!(r.ignored[0].control, "p0");
}

#[test]
fn narrow_arcs_are_flagged() {
    let mut s = Site::arc(13, 6., 120.);
    let points = s.points(10, 0.05);
    let r = s.run(json!({ "points": points })).unwrap();
    assert!(r.review && r.cautions.iter().any(|c| c.contains("parallax")));
}

#[test]
fn output_keeps_the_contract_shape() {
    let mut s = Site::new(14);
    let mut points = s.points(10, 0.05);
    shift(&mut points[0], [5., 0., 0.]);
    let v = s.run(json!({ "points": points })).unwrap().json();
    let allowed =
        ["control", "kind", "residualM", "normalized", "leaveOneOutM", "leaveOneOutNormalized", "used"];
    for r in v["residuals"].as_array().unwrap() {
        assert!(r.as_object().unwrap().keys().all(|k| allowed.contains(&k.as_str())));
    }
    assert_eq!(v["rejected"][0]["control"], "p0");
    assert!(v["registration"]["scaleSigmaPpm"].as_f64().unwrap() > 0.);
    assert!(v["groups"][0]["leaveOneOutM"].is_number());
}

#[test]
fn deviates_match_known_quantiles() {
    assert!((deviate(3.841, 1) - 1.96).abs() < 1e-3);
    assert!((deviate(5.991, 2) - 1.96).abs() < 1e-2);
    assert!((deviate(7.815, 3) - 1.96).abs() < 3e-2);
    assert!((deviate(18.307, 10) - 1.96).abs() < 3e-2);
}

fn temp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sight-control-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn auto_stage_moves_the_model_into_the_site_frame() {
    let mut s = Site::new(15);
    let dir = temp("auto");
    let path = dir.join("control.json");
    std::fs::write(&path, json!({ "points": s.points(10, 0.05) }).to_string()).unwrap();
    let mark = [10., -6., 4.];
    let (packet, mut model) = s.sparse(&mark);
    let args = AutoArgs { control: Some(path), out: dir.clone(), ..Default::default() };
    let mut stage = Stage::load(&args).unwrap();
    stage.run(&packet, &mut model).unwrap();
    assert_eq!(model.frame, FrameKind::Reference);
    assert!(dist(&model.tracks[0].xyz, &mark) < 0.2);
    assert!(dist(&model.poses[3].center(), &s.truth.apply(&s.model.views[3].center)) < 0.5);
    assert!(crate::fusion::relative_scale_sigma(&model).is_some());
    assert_eq!(stage.controls().unwrap().len(), 10);
    let (mut result, mut summary) = (json!({}), json!({ "ok": true }));
    stage.attach(&dir, &mut result).unwrap();
    summarize(&result, &mut summary);
    assert!(dir.join(REGISTRATION_FILE).is_file());
    assert_eq!(summary["control"]["mode"], "absolute");

    let mut empty = SparseModel::default();
    let mut stage = Stage::load(&args).unwrap();
    assert!(stage.run(&packet, &mut empty).is_err());
    stage.attach(&dir, &mut result).unwrap();
    summarize(&result, &mut summary);
    assert_eq!(summary["ok"], false);
    assert_eq!(result["control"]["rejected"].as_array().unwrap().len(), 10);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn register_command_moves_cameras() {
    let mut s = Site::new(16);
    let dir = temp("cli");
    let cameras: Vec<Value> = s.model.views.iter().map(|v| {
        let cov: Vec<f64> = (0..36).map(|k| if k % 7 == 0 { 0.01 } else { 0. }).collect();
        json!({ "frame": v.frame, "at": v.at, "lens": "l", "center": v.center, "quat": quat_of(&tr3(&v.r_w2c)), "cov": cov })
    }).collect();
    let model = json!({ "capture": "cap", "space": "arbitrary", "reprojPx": 0., "cameras": cameras,
        "lenses": [{ "id": "l", "width": 1600, "height": 1200, "fx": 1200., "fy": 1200., "cx": 800., "cy": 600.,
            "k1": -0.05, "k2": 0.01, "k3": 0.002, "p1": 0.001, "p2": -0.001 }] });
    let (m, c) = (dir.join("model.json"), dir.join("control.json"));
    std::fs::write(&m, model.to_string()).unwrap();
    std::fs::write(&c, json!({ "points": s.points(10, 0.05) }).to_string()).unwrap();
    let argv = ["register", m.to_str().unwrap(), "--control", c.to_str().unwrap()].map(String::from).to_vec();
    let ctx = Ctx { priors: Default::default(), no_solve: false, pretty: false, full: false };
    let v = exec_value(argv, &ctx).unwrap();
    let center: V3 = Decode::decode(&v["cameras"][0]["center"]).unwrap();
    assert!(dist(&center, &[80., 0., 30.]) < 0.5);
    assert!((v["cameras"][0]["cov"][21].as_f64().unwrap() - 0.5625).abs() < 0.01);
    assert!((v["cameras"][0]["cov"][0].as_f64().unwrap() - 0.01).abs() < 1e-9);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn documented_example_parses() {
    let doc = include_str!("../../../docs/control.md");
    let example = doc.split("```json").nth(1).unwrap().split("```").next().unwrap();
    let control = Control::parse(&crate::json::from_str(example).unwrap()).unwrap();
    assert_eq!(control.items.len(), 5);
}

#[test]
fn control_seen_once_each_registers() {
    let mut s = Site::new(17);
    let mut points = s.rays(12);
    shift(&mut points[5], [6., -4., 3.]);
    let r = s.run(json!({ "points": points })).unwrap();
    assert_eq!(r.rejected.len(), 1, "{:?}", r.rejected);
    assert!(rejected(&r, "r5").is_some());
    assert!(s.error(&r) < 0.3, "{}", s.error(&r));

    // A wrong guess of up does not prevent the start.
    s.model.up = Some(truth_dir(&s.truth, &unit(&[1., 0.2, -0.3])));
    let points = s.rays(8);
    let r = s.run(json!({ "points": points })).unwrap();
    assert!(s.error(&r) < 0.3, "{}", s.error(&r));

    s.model.up = None;
    let mut points = s.rays(4);
    points.push(s.point("both", "both", [0., 5., 3.], 0.05));
    let r = s.run(json!({ "points": points })).unwrap();
    assert!(s.error(&r) < 0.5, "{}", s.error(&r));
}

#[test]
fn a_fit_that_drops_an_outlier_beats_a_wrong_fit_that_keeps_all() {
    for seed in 100..106 {
        let mut s = Site::arc(seed, 120., 80.);
        s.model.up = Some(unit(&[s.rng.gauss(), s.rng.gauss(), s.rng.gauss()]));
        let mut points = s.rays(10);
        shift(&mut points[2], [8., -5., 4.]);
        let r = s.run(json!({ "points": points })).unwrap();
        assert!(s.error(&r) < 1., "seed {seed}: {}", s.error(&r));
        assert!(rejected(&r, "r2").is_some());
    }
}

#[test]
fn plan_only_rays_register_with_a_ground_plane() {
    let mut s = Site::new(18);
    let mut points = s.rays(10);
    for p in &mut points {
        p["planOnly"] = json!(true);
    }
    let ground = s.ground();
    let r = s.run(json!({ "points": points, "planes": [ground] })).unwrap();
    assert!(s.error(&r) < 0.4, "{}", s.error(&r));
}

#[test]
fn rays_from_one_camera_cannot_fix_scale() {
    let mut s = Site::new(19);
    let mut points = s.rays(8);
    for p in &mut points {
        let at: V3 = Decode::decode(&p["at"]).unwrap();
        p["seen"] = json!([s.px(0, &at).unwrap()]);
    }
    assert!(s.run(json!({ "points": points })).is_err());
}

#[test]
fn control_waits_for_recovered_cameras_and_moves_the_hull() {
    let mut s = Site::new(20);
    let dir = temp("hull");
    let path = dir.join("control.json");
    std::fs::write(&path, json!({ "points": s.points(10, 0.05) }).to_string()).unwrap();
    let mark = [10., -6., 4.];
    let (mut packet, mut model) = s.sparse(&mark);
    let args = AutoArgs { control: Some(path), out: dir.clone(), ..Default::default() };
    let mut stage = Stage::load(&args).unwrap();
    packet.has_masks = true;
    packet.masks = vec![Some(MaskImage { width: 1, height: 1, foreground: vec![1] }); 16];
    assert!(!stage.waits_for_hull(&packet, &model));
    model.poses.iter_mut().for_each(|p| p.registered = false);
    assert!(stage.waits_for_hull(&packet, &model));
    assert!(!Stage::load(&AutoArgs::default()).unwrap().waits_for_hull(&packet, &model));

    model.poses.iter_mut().for_each(|p| p.registered = true);
    let point = DensePoint {
        xyz: s.truth.invert(&mark).map(|x| x as f32),
        normal: truth_dir(&s.truth, &UP).map(|x| x as f32),
        rgb: [0; 3],
        sigma_m: 0.1,
    };
    let cloud = DenseCloud { points: vec![point], ..Default::default() };
    let mut hull = VisualHull { cloud, silhouette_iou: 1., voxel_size_m: 0.2 };
    stage.run_after_hull(&packet, &mut model, Some(&mut hull)).unwrap();
    let moved = &hull.cloud.points[0];
    assert!(dist(&moved.xyz.map(f64::from), &model.tracks[0].xyz) < 1e-3);
    assert!(dist(&moved.xyz.map(f64::from), &mark) < 0.2);
    assert!(angle(&moved.normal.map(f64::from), &UP) < 0.01);
    assert!((moved.sigma_m - 0.75).abs() < 0.01 && (hull.voxel_size_m - 1.5).abs() < 0.02);
    std::fs::remove_dir_all(dir).unwrap();
}
