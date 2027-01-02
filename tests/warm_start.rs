//! `sight solve` started from a `model.json`.
use sight::auto::export::{self, Lens, ModelDocument, Track, MODEL_SCHEMA};
use sight::auto_types::rot_w2c_to_c2w_qxyzw;
use sight::geom::{add, dot, mul3, mv3, norm, rodrigues, sub, tr3, Camera, Rng, M3, V3};
use sight::json::{json, IndexMap, Value};
use sight::priors::Priors;
use sight::problem::{Compiled, Start};
use sight::scene::{ModelSpec, Scene};
use sight::solve::{self, model_start, Fit, StartReport};
use std::f64::consts::TAU;
use std::path::Path;
use std::process::Command;

const SIZE: [f64; 2] = [1920.0, 1080.0];
const FOCAL: f64 = 1600.0;
const CORNERS: [[f64; 2]; 4] = [[-30.0, -20.0], [30.0, -20.0], [30.0, 20.0], [-30.0, 20.0]];

struct World {
    scene: Value,
    doc: ModelDocument,
    truth: IndexMap<String, V3>,
    cams: Vec<Camera>,
}

fn priors() -> Priors {
    Priors::load(&[]).unwrap()
}

fn sizes(sc: &Scene) -> IndexMap<String, [f64; 2]> {
    sc.views.iter().map(|(k, v)| (k.clone(), v.size.unwrap())).collect()
}

/// An orbit around a 60 x 40 x 20 m block. The model is in a turned,
/// shrunken and shifted frame and states no up.
fn world(views: usize, ties: usize) -> World {
    let mut rng = Rng::new(7);
    let turn: M3 = rodrigues(&[1.9, -0.7, 0.8]);
    let to_model = |p: &V3| add(&[3.0, -2.0, 5.0], &mv3(&turn, p), 0.05);
    let mut cams = vec![];
    let mut doc = ModelDocument {
        schema: MODEL_SCHEMA.into(),
        lenses: vec![Lens {
            id: "lens-0".into(),
            width: SIZE[0] as u32,
            height: SIZE[1] as u32,
            fx: FOCAL,
            fy: FOCAL,
            cx: SIZE[0] / 2.0,
            cy: SIZE[1] / 2.0,
            ..Default::default()
        }],
        offered: views,
        ..Default::default()
    };
    let mut scene = json!({"version": 1, "clickPx": 0.7, "snap": false, "views": {}, "points": {}});
    for i in 0..views {
        let az = 0.3 + i as f64 * TAU / views as f64;
        let el = (25.0 + 5.0 * ((i * 7) % 5) as f64).to_radians();
        let eye = [130.0 * el.cos() * az.cos(), 130.0 * el.cos() * az.sin(), 10.0 + 130.0 * el.sin()];
        let cam = Camera::look_at(eye, [0.0, 0.0, 10.0], FOCAL, SIZE[0] / 2.0, SIZE[1] / 2.0);
        cams.push(cam);
        scene["views"][format!("v{i}")] = json!({"size": SIZE});
        let jitter = [rng.gauss() * 0.01, rng.gauss() * 0.01, rng.gauss() * 0.01];
        doc.cameras.push(export::Camera {
            frame: format!("v{i}"),
            at: Some(i as f64 * 0.5),
            lens: "lens-0".into(),
            center: to_model(&add(&eye, &jitter, 1.0)),
            quat: rot_w2c_to_c2w_qxyzw(&mul3(&cam.r, &tr3(&turn))),
            ..Default::default()
        });
    }
    let mut truth = IndexMap::new();
    for (i, [x, y]) in CORNERS.iter().enumerate() {
        truth.insert(format!("g{i}"), [*x, *y, 0.0]);
        truth.insert(format!("t{i}"), [*x, *y, 20.0]);
    }
    for k in 0..ties {
        truth.insert(format!("p{k}"), [rng.range(-30.0, 30.0), rng.range(-20.0, 20.0), rng.range(0.0, 25.0)]);
    }
    for (k, (name, p)) in truth.iter().enumerate() {
        let span = if k < 8 { views } else { views.min(6) };
        let mut picks = json!({});
        for j in 0..span {
            let i = (k + j) % views;
            let q = cams[i].project(p).0;
            picks[format!("v{i}")] = json!([q[0] + 0.7 * rng.gauss(), q[1] + 0.7 * rng.gauss()]);
        }
        scene["points"][name.as_str()] = picks;
        doc.tracks.push(Track { id: name.clone(), at: to_model(p), seen: vec![] });
    }
    scene["level"] = json!({"floor": ["g0", "g1", "g2", "g3"], "roof": ["t0", "t1", "t2", "t3"]});
    scene["vertical"] = json!([["g0", "t0"], ["g2", "t2"]]);
    scene["datum"] = json!("floor");
    scene["bars"] = json!([{"a": "g0", "b": "g1", "length": 60.0, "sigma": 0.03}]);
    scene["measures"] = json!([{"name": "diag", "kind": "distance", "a": "g0", "b": "t2"}]);
    World { scene, doc, truth, cams }
}

impl World {
    fn scene(&self) -> Scene {
        sight::json::from_value(self.scene.clone()).unwrap()
    }

    fn fit(&self) -> Fit {
        let sc = self.scene();
        model_start::fit_from_model(&sc, &self.doc, &sizes(&sc), &priors()).unwrap()
    }

    fn seed(&self) -> (Compiled, Start) {
        let sc = self.scene();
        let c = Compiled::new(&sc, &sizes(&sc), &priors()).unwrap();
        let s = model_start::start(&c, &self.doc, &IndexMap::new()).unwrap();
        (c, s)
    }
}

fn from_model(fit: &Fit) -> &StartReport {
    let start = fit.start.as_ref().unwrap();
    assert!(start.from_model && start.fallback.is_none(), "{start:?}");
    assert_eq!(start.starts, 1);
    start
}

fn at(fit: &Fit, name: &str) -> V3 {
    fit.at(fit.c.ref_index[name])
}

fn length(fit: &Fit, a: &str, b: &str) -> f64 {
    norm(&sub(&at(fit, a), &at(fit, b)))
}

#[test]
fn forty_eight_views_skip_multistart() {
    let w = world(48, 200);
    let fit = w.fit();
    assert_eq!(from_model(&fit).matched, 48);
    let truth = norm(&sub(&w.truth["g0"], &w.truth["t2"]));
    assert!((length(&fit, "g0", "t2") - truth).abs() < 0.05);
    assert!((at(&fit, "t1")[2] - 20.0).abs() < 0.05);
    assert!(fit.vf < 1.5, "{}", fit.vf);
}

#[test]
fn reaches_the_cold_optimum() {
    let w = world(8, 30);
    let sc = w.scene();
    let cold = solve::fit(&sc, &sizes(&sc), &priors(), false, None).unwrap();
    assert!(cold.start.is_none());
    let warm = w.fit();
    from_model(&warm);
    assert!((length(&cold, "p3", "p17") - length(&warm, "p3", "p17")).abs() < 0.02);
    assert_eq!(cold.dof, warm.dof);
}

#[test]
fn single_cues_set_up() {
    for (levels, verticals) in [(true, false), (false, true)] {
        let mut w = world(8, 20);
        if !levels {
            w.scene["level"] = json!({});
            w.scene["datum"] = json!("g0");
        }
        if !verticals {
            w.scene["vertical"] = json!([]);
        }
        let (c, s) = w.seed();
        let rise = s.x[c.ref_index["t1"]][2] - s.x[c.ref_index["g1"]][2];
        assert!((rise - 20.0).abs() < 0.2, "levels {levels}: rise {rise}");
        from_model(&w.fit());
    }
}

fn rise(w: &World) -> f64 {
    let (c, s) = w.seed();
    s.x[c.ref_index["t1"]][2] - s.x[c.ref_index["g1"]][2]
}

fn without_structure(w: &mut World) {
    w.scene["level"] = json!({});
    w.scene["vertical"] = json!([]);
    w.scene["datum"] = json!("g0");
}

#[test]
fn horizons_and_tilts_set_up() {
    for horizon in [true, false] {
        let mut w = world(8, 20);
        without_structure(&mut w);
        for (i, cam) in w.cams.iter().enumerate() {
            let (eye, f) = (cam.center(), cam.forward());
            let view = &mut w.scene["views"][format!("v{i}")];
            if horizon {
                let dip = (2.0 * eye[2] / 6.371e6).sqrt() * 0.93;
                let az = f[1].atan2(f[0]);
                let mark = |turn: f64| {
                    let d = [(az + turn).cos(), (az + turn).sin(), -dip];
                    cam.project(&add(&eye, &d, 1000.0)).0
                };
                view["horizon"] = json!([mark(-0.3), mark(0.3)]);
            } else {
                view["tiltDeg"] = json!(dot(&f, &[0.0, 0.0, -1.0]).acos().to_degrees());
                view["tiltSigmaDeg"] = json!(0.5);
            }
        }
        let up = rise(&w);
        assert!((up - 20.0).abs() < 0.3, "horizon {horizon}: rise {up}");
        from_model(&w.fit());
    }
}

#[test]
fn a_circle_is_seated_on_its_rim() {
    let mut w = world(8, 20);
    let mut rim = json!({});
    for (i, cam) in w.cams.iter().enumerate() {
        let ring: Vec<[f64; 2]> = (0..16)
            .map(|k| {
                let a = k as f64 * TAU / 16.0;
                cam.project(&[10.0 + 6.0 * a.cos(), 5.0 + 6.0 * a.sin(), 0.0]).0
            })
            .collect();
        rim[format!("v{i}")] = json!(ring);
    }
    w.scene["circles"] = json!({"ring": {"rim": rim}});
    let (c, _) = w.seed();
    let name = c.refs[c.circles[0].r].clone();
    w.scene["level"]["floor"] = json!(["g0", "g1", "g2", "g3", name]);
    let (c, s) = w.seed();
    assert!((s.radii[0] - 6.0).abs() < 0.2, "{}", s.radii[0]);
    let d = norm(&sub(&s.x[c.circles[0].r], &s.x[c.ref_index["g0"]]));
    assert!((d - 40f64.hypot(25.0)).abs() < 0.3, "{d}");
    from_model(&w.fit());
}

#[test]
fn free_distortion_starts_from_the_lens() {
    let mut w = world(6, 10);
    w.doc.lenses[0].k1 = -0.1;
    w.scene["views"]["v0"]["k1"] = json!("auto");
    w.scene["views"]["v1"]["k1"] = json!(0.02);
    let (_, s) = w.seed();
    let cams = s.cams.unwrap();
    // Brown-Conrady barrel distortion is a positive `k1` in the solver.
    let r = 0.4 * SIZE[0].hypot(SIZE[1]) / FOCAL;
    let seen = r * (1.0 - 0.1 * r * r) * FOCAL;
    let ideal = cams[0].undistort(&[SIZE[0] / 2.0 + seen, SIZE[1] / 2.0]);
    assert!((ideal[0] - SIZE[0] / 2.0 - r * FOCAL).abs() < 1.0, "{ideal:?}");
    assert_eq!((cams[1].k1, cams[2].k1), (0.02, 0.0));
}

fn control(w: &World, names: &[&str], height: bool) -> Value {
    json!(names
        .iter()
        .map(|n| {
            let p = w.truth[*n];
            let mut k = json!({"point": n, "xy": [p[0] + 500.0, p[1] - 200.0], "sigma": 0.05});
            if height {
                k["z"] = json!(p[2] + 100.0);
            }
            k
        })
        .collect::<Vec<_>>())
}

#[test]
fn control_places_the_start() {
    for height in [true, false] {
        let mut w = world(8, 20);
        w.scene["bars"] = json!([]);
        w.scene["control"] = control(&w, &["g0", "g2", "t1", "p4"], height);
        if height {
            w.scene["level"] = json!({});
            w.scene["vertical"] = json!([]);
            w.scene["datum"] = Value::Null;
        }
        let (c, s) = w.seed();
        let p = s.x[c.ref_index["t3"]];
        let t = w.truth["t3"];
        assert!((p[0] - t[0] - 500.0).hypot(p[1] - t[1] + 200.0) < 0.2, "{p:?}");
        if height {
            assert!((p[2] - t[2] - 100.0).abs() < 0.2, "{p:?}");
        }
        from_model(&w.fit());
    }
}

#[test]
fn single_view_points_keep_their_classification() {
    let mut w = world(8, 20);
    let only = |w: &World, n: &str| json!({"v0": w.scene["points"][n]["v0"].clone()});
    w.scene["points"]["stray"] = only(&w, "g1");
    w.scene["points"]["held"] = only(&w, "g3");
    w.scene["level"]["floor"] = json!(["g0", "g1", "g2", "g3", "held"]);
    let (c, s) = w.seed();
    assert!(s.orphans.contains(&c.ref_index["stray"]));
    assert_eq!(s.orphans.len(), 1);
    let (held, g3) = (s.x[c.ref_index["held"]], s.x[c.ref_index["g3"]]);
    assert!(norm(&sub(&held, &g3)) < 0.3);
    from_model(&w.fit());
}

#[test]
fn views_match_by_image_time_and_mapping() {
    let mut w = world(8, 20);
    for (i, cam) in w.doc.cameras.iter_mut().enumerate() {
        cam.frame = format!("img{i}");
        w.scene["views"][format!("v{i}")] = match i % 3 {
            0 => json!({"size": SIZE, "frame": format!("shots/img{i}.jpg")}),
            1 => json!({"size": SIZE, "t": i as f64 * 0.5}),
            _ => json!({"size": SIZE}),
        };
    }
    w.scene["model"] = json!({"path": "m.json", "frames": {"v2": "img2", "v5": "img5"}});
    assert_eq!(from_model(&w.fit()).matched, 8);
}

#[test]
fn a_missing_view_is_resected_and_smaller_lenses_scale() {
    let mut w = world(8, 20);
    w.doc.cameras.remove(3);
    let lens = &mut w.doc.lenses[0];
    (lens.width, lens.height) = (960, 540);
    (lens.fx, lens.fy) = (FOCAL / 2.0, FOCAL / 2.0);
    (lens.cx, lens.cy) = ((SIZE[0] / 2.0 + 0.5) / 2.0 - 0.5, (SIZE[1] / 2.0 + 0.5) / 2.0 - 0.5);
    assert_eq!(from_model(&w.fit()).resected, ["v3"]);
}

#[test]
fn a_wrong_model_falls_back_to_multistart() {
    let mut w = world(6, 20);
    let mut rng = Rng::new(3);
    for cam in &mut w.doc.cameras {
        let r = rodrigues(&[rng.range(-3.0, 3.0), rng.range(-3.0, 3.0), rng.range(-3.0, 3.0)]);
        cam.quat = rot_w2c_to_c2w_qxyzw(&r);
    }
    let fit = w.fit();
    let start = fit.start.as_ref().unwrap();
    assert!(!start.from_model && start.fallback.is_some() && start.starts > 1, "{start:?}");
    assert!(fit.vf < 2.0);
}

#[test]
fn a_poor_fit_from_the_model_also_runs_multistart() {
    let mut w = world(6, 20);
    w.scene["level"]["floor"] = json!(["g0", "g1", "g2", "g3", "t1"]);
    let fit = w.fit();
    let start = fit.start.as_ref().unwrap();
    assert!(start.fallback.as_ref().unwrap().starts_with("the fit from the model"), "{start:?}");
    assert!(start.starts > 1, "{start:?}");
}

#[test]
fn unusable_models_are_errors() {
    let mut w = world(6, 10);
    let sc = w.scene();
    let run = |doc: &ModelDocument| model_start::fit_from_model(&sc, doc, &sizes(&sc), &priors());
    let mut cropped = w.doc.clone();
    cropped.lenses[0].height = 1920;
    assert!(run(&cropped).err().unwrap().to_string().contains("1920x1920"));
    for cam in &mut w.doc.cameras {
        cam.frame.push('x');
    }
    assert!(run(&w.doc).err().unwrap().to_string().contains("no view matches"));
    assert!(sight::json::from_value::<ModelSpec>(json!({"path": "a", "frame": {}})).is_err());
    assert!(sight::json::from_value::<ModelSpec>(json!("")).is_err());
}

fn sight(dir: &Path, args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_sight")).current_dir(dir).args(args).output().unwrap();
    sight::json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{e}: {out:?}"))
}

#[test]
fn the_flag_is_remembered_by_the_scene() {
    let w = world(6, 15);
    let dir = std::env::temp_dir().join(format!("sight-warm-{}", std::process::id()));
    w.doc.write(&dir.join("run/model.json")).unwrap();
    std::fs::create_dir_all(dir.join("work")).unwrap();
    std::fs::write(dir.join("work/scene.json"), w.scene.to_string()).unwrap();
    let saved = || -> Value {
        sight::json::from_slice(&std::fs::read(dir.join("work/scene.json")).unwrap()).unwrap()
    };

    let out = sight(&dir, &["solve", "work/scene.json", "--model", "run"]);
    assert_eq!(out["start"]["from"], "model", "{out}");
    assert_eq!(out["start"]["multistart"], false);
    assert_eq!(out["start"]["starts"], 1);
    assert_eq!(saved()["model"], "../run/model.json");

    let again = sight(&dir, &["solve", "work/scene.json", "--dry"]);
    assert_eq!(again["start"]["starts"], 1);
    let cold = sight(&dir, &["solve", "work/scene.json", "--model", "none"]);
    assert!(cold["start"].is_null() && saved()["model"].is_null());
    let missing = sight(&dir, &["solve", "work/scene.json", "--model", "absent.json"]);
    assert_eq!(missing["ok"], false);
    let mut foreign = w.doc.clone();
    for cam in &mut foreign.cameras {
        cam.frame.push('x');
    }
    foreign.write(&dir.join("foreign.json")).unwrap();
    let refused = sight(&dir, &["solve", "work/scene.json", "--model", "foreign.json"]);
    assert_eq!(refused["ok"], false);
    assert!(saved()["model"].is_null());
    std::fs::remove_dir_all(dir).unwrap();
}
