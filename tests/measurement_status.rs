//! Each measurement carries its own verdict.
use sight::geom::{Camera, Rng, V3};
use sight::json::{from_str, json, IndexMap, Value};
use sight::priors::Priors;
use sight::scene::*;
use sight::solve;
use sight::solve::status::Status;

const NARROW: &str = include_str!("fixtures/status/narrow-arc.json");
const NARROW_LENS: &str = include_str!("fixtures/status/narrow-lens.json");
const SINGLE_VIEW: &str = include_str!("fixtures/status/single-view.json");

const SIZE: [f64; 2] = [3840.0, 2160.0];
const MAST: V3 = [0.0, 0.0, 80.0];
const CONTROL: [V3; 7] = [
    [-150., -60., 0.],
    [140., -80., 0.],
    [160., 90., 10.],
    [-130., 100., 5.],
    [-60., 20., 110.],
    [80., 40., 70.],
    [20., -120., 30.],
];

fn load(text: &str) -> Scene {
    from_str(text).unwrap()
}

fn sizes(scene: &Scene) -> IndexMap<String, [f64; 2]> {
    scene.views.iter().map(|(k, v)| (k.clone(), v.size.unwrap())).collect()
}

fn report(scene: &Scene) -> Value {
    solve::report(scene, &sizes(scene), &Priors::load(&[]).unwrap(), false).unwrap().json
}

fn control(point: &str, xy: Option<[f64; 2]>, z: Option<f64>, sigma: f64) -> ControlSpec {
    ControlSpec {
        point: point.into(),
        xy,
        datum: None,
        lng_lat: None,
        z,
        sigma,
        z_sigma: z.map(|_| sigma),
        source: None,
    }
}

fn measure(name: &str, kind: &str, a: &str, b: Option<&str>) -> MeasureSpec {
    MeasureSpec {
        name: Some(name.into()),
        kind: kind.into(),
        a: a.into(),
        b: b.map(Into::into),
        c: None,
        truth: None,
    }
}

/// A mast among surveyed points, seen from 3 km at the given azimuths.
fn site(azimuths: &[f64]) -> Scene {
    let focal = SIZE[0] / 2.0 / 6f64.to_radians().tan();
    let mut noise = Rng::new(7);
    let mut scene = Scene {
        version: Some(1),
        click_px: Some(0.5),
        snap: Some(false),
        reject: Some(false),
        ..Default::default()
    };
    let mut cams = vec![];
    for (i, az) in azimuths.iter().enumerate() {
        let az = (az - 90.0).to_radians();
        let eye = [3000.0 * az.cos(), 3000.0 * az.sin(), MAST[2]];
        cams.push(Camera::look_at(eye, MAST, focal, SIZE[0] / 2.0, SIZE[1] / 2.0));
        let view = ViewSpec {
            size: Some(SIZE),
            fov_deg: Some(12.0),
            fov_sigma_deg: Some(0.6),
            ..Default::default()
        };
        scene.views.insert(format!("v{i}"), view);
    }
    let points: Vec<(String, V3)> = CONTROL
        .iter()
        .enumerate()
        .map(|(i, &p)| (format!("c{i}"), p))
        .chain([("mast".to_string(), MAST)])
        .collect();
    for (name, p) in &points {
        let mut seen = IndexMap::new();
        for (i, cam) in cams.iter().enumerate() {
            let (q, _) = cam.project(p);
            seen.insert(format!("v{i}"), json!([q[0] + 0.5 * noise.gauss(), q[1] + 0.5 * noise.gauss()]));
        }
        scene.points.insert(name.clone(), seen);
        if name != "mast" {
            scene.control.push(control(name, Some([p[0], p[1]]), Some(p[2]), 0.5));
        }
    }
    scene.measures = vec![
        measure("depth", "y", "mast", None),
        measure("height", "z", "mast", None),
        measure("span", "distance", "c0", Some("c2")),
    ];
    scene
}

fn statuses(r: &Value) -> Vec<&str> {
    r["measures"].as_array().unwrap().iter().map(|m| m["status"].as_str().unwrap()).collect()
}

#[test]
fn free_depth_at_four_degrees_is_unobservable() {
    let r = report(&load(NARROW));
    let m = &r["measures"][0];
    assert_eq!(m["status"], "unobservable", "{m}");
    assert!((m["arcDeg"].as_f64().unwrap() - 4.0).abs() < 0.1, "{m}");
    assert!(m["statusReason"].as_str().unwrap().contains("free depth"), "{m}");
    assert_eq!(m["subInchReady"], false);
    // The formal error is small, so only the arc test catches this.
    assert!(m["errorM"].as_f64().unwrap() < 5.0, "{m}");
    // Other measurements of the same solve keep their own verdict.
    assert_eq!(statuses(&r), ["unobservable", "unobservable", "prior-dominated"]);
    assert!(r["reliability"]["cautions"].to_string().contains("unobservableMeasurement"));
    assert_eq!(r["reliability"]["blockers"], json!([]));
}

#[test]
fn a_plan_prior_holds_depth_on_a_narrow_arc() {
    let mut scene = load(NARROW);
    scene.control.push(control("mast", Some([0.0, 0.0]), None, 1.0));
    let r = report(&scene);
    assert_eq!(statuses(&r), ["prior-dominated"; 3]);
    assert_eq!(r["measures"][1]["priorDominated"], json!(["plan position: mast"]));
    assert!(!r["reliability"]["cautions"].to_string().contains("unobservableMeasurement"));
}

#[test]
fn a_token_height_does_not_hold_depth() {
    let mut scene = load(NARROW);
    scene.control.push(control("mast", None, Some(80.0), 1000.0));
    assert_eq!(statuses(&report(&scene))[0], "unobservable");
}

#[test]
fn opposite_views_give_no_arc() {
    let r = report(&site(&[0.0, 176.0]));
    let m = &r["measures"][0];
    assert_eq!(m["status"], "unobservable", "{m}");
    assert!(m["arcDeg"].as_f64().unwrap() < 5.0, "{m}");
}

#[test]
fn wide_triangulation_is_observed() {
    let r = report(&site(&[-30.0, 0.0, 30.0]));
    assert_eq!(statuses(&r), ["observed"; 3], "{}", r["measures"]);
    assert!(r["measures"][0]["priorShare"].as_f64().unwrap() < 0.5);
    let o = &r["observability"];
    assert_eq!(o["rank"], o["dim"], "{o}");
}

#[test]
fn control_that_only_places_the_frame_is_not_prior_information() {
    // Heights in one-point levels and seeded tilt, as few-view producers send.
    let mut scene = site(&[-30.0, 0.0, 30.0]);
    for k in &mut scene.control {
        let level = LevelSpec::Full {
            points: vec![k.point.clone()],
            sigma: None,
            z: k.z.take(),
            z_sigma: k.z_sigma.take(),
        };
        scene.level.insert(format!("tie:{}", k.point), level);
    }
    scene.control.push(control("c0", None, Some(0.0), 1000.0));
    for v in scene.views.values_mut() {
        v.tilt_deg = Some(90.0);
        v.tilt_sigma_deg = Some(1.0);
        v.range_m = Some(3000.0);
        v.range_sigma = Some(0.3);
    }
    let r = report(&scene);
    assert_eq!(statuses(&r), ["observed"; 3], "{}", r["measures"]);
}

#[test]
fn tight_control_dominates_its_own_position() {
    let mut scene = site(&[-30.0, 0.0, 30.0]);
    scene.control.push(control("mast", Some([0.0, 0.0]), Some(80.0), 0.005));
    let r = report(&scene);
    let m = &r["measures"][0];
    assert_eq!(m["status"], "prior-dominated", "{m}");
    assert!(m["priorShare"].as_f64().unwrap() > 0.9, "{m}");
    assert!(m["priorDominated"][0].as_str().unwrap().ends_with("mast"), "{m}");
    assert!(m["errorM"].as_f64().unwrap() < 0.025);
    assert_eq!(m["subInchReady"], false);
    assert_eq!(r["measures"][2]["status"], "observed");
}

#[test]
fn one_unsupported_point_spares_the_others() {
    let mut scene = site(&[-30.0, 0.0, 30.0]);
    let picks = scene.points.get_mut("mast").unwrap();
    picks.shift_remove("v1");
    picks.shift_remove("v2");
    let r = report(&scene);
    assert_eq!(statuses(&r), ["unobservable", "unobservable", "observed"], "{}", r["measures"]);
    let o = &r["observability"];
    assert!(o["rank"].as_f64() < o["dim"].as_f64(), "{o}");
    assert!(o["weakModes"].to_string().contains("mast"), "{o}");
}

#[test]
fn known_geometry_supports_a_single_view() {
    let r = report(&load(SINGLE_VIEW));
    assert_eq!(statuses(&r), ["observed"], "{}", r["measures"]);
}

#[test]
fn a_supported_height_survives_a_flagged_camera() {
    let scene = load(NARROW_LENS);
    let r = report(&scene);
    assert_eq!(statuses(&r), ["observed"], "{}", r["measures"]);
    assert!((r["measures"][0]["value"].as_f64().unwrap() - 6.0).abs() < 0.05);
    assert_eq!(r["measures"][0]["subInchReady"], false);
    assert_eq!(r["views"][0]["flags"], json!(["narrowLens"]));
    assert!(r["views"][0]["rangeSigmaRel"].as_f64().unwrap() < 0.2);
    assert_eq!(r["reliability"]["blockers"], json!([]));
    assert!(r["reliability"]["cautions"].to_string().contains("cameraFlagged"));

    let explained = solve::explain(&scene, &sizes(&scene), &Priors::load(&[]).unwrap(), None).unwrap();
    assert_eq!(explained["explain"][0]["status"], "observed");
}

#[test]
fn a_flagged_camera_still_blocks_without_cleared_measurements() {
    let mut scene = load(NARROW_LENS);
    scene.measures.clear();
    let r = report(&scene);
    assert!(r["reliability"]["blockers"].to_string().contains("cameraRunaway"), "{}", r["reliability"]);
}

#[test]
fn library_callers_get_the_same_verdicts() {
    let scene = load(NARROW);
    let fit = solve::fit(&scene, &sizes(&scene), &Priors::load(&[]).unwrap(), false, None).unwrap();
    let out = fit.assess(&scene.measures);
    assert_eq!(out.verdicts[0].status, Status::Unobservable);
    assert_eq!(out.verdicts[2].status, Status::PriorDominated);
    assert!(!out.verdicts[2].eligible());
}
