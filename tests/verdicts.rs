//! Warnings that the fitted geometry decides.
use sight::connect::validate_scene_correspondences;
use sight::geom::{Camera, V3};
use sight::json::{from_str, from_value, json, IndexMap, Value};
use sight::priors::Priors;
use sight::scene::*;
use sight::solve;

const SHARED_LEVEL: &str = include_str!("fixtures/verdicts/shared-level-bar.json");
const PARALLAX: &str = include_str!("fixtures/verdicts/cross-level-parallax.json");
const OPPOSITE: &str = include_str!("fixtures/verdicts/opposite-sides.json");
const LEVEL_CAMERA: &str = include_str!("fixtures/verdicts/level-camera.json");

fn load(text: &str) -> Scene {
    from_str(text).unwrap()
}

fn report(sc: &Scene) -> Value {
    let sizes: IndexMap<String, [f64; 2]> =
        sc.views.iter().map(|(k, v)| (k.clone(), v.size.unwrap())).collect();
    solve::report(sc, &sizes, &Priors::load(&[]).unwrap(), false).unwrap().json
}

fn warnings(r: &Value) -> Vec<String> {
    r["warnings"].as_array().unwrap().iter().map(|w| w.as_str().unwrap().to_string()).collect()
}

fn warns(r: &Value, text: &str) -> bool {
    warnings(r).iter().any(|w| w.contains(text))
}

fn assert_clean(r: &Value) {
    assert!(warnings(r).is_empty(), "{:?}", warnings(r));
    assert_eq!(r["reliability"]["status"], "conditional");
    assert!((r["measures"][0]["value"].as_f64().unwrap() - 6.0).abs() < 0.01);
}

fn level(points: &[&str]) -> LevelSpec {
    LevelSpec::List(points.iter().map(|p| p.to_string()).collect())
}

fn exchange(sc: &mut Scene, view: &str, a: &str, b: &str) {
    let (qa, qb) = (sc.points[a][view].clone(), sc.points[b][view].clone());
    sc.points.get_mut(a).unwrap().insert(view.into(), qb);
    sc.points.get_mut(b).unwrap().insert(view.into(), qa);
}

#[test]
fn fixtures_solve_without_false_warnings() {
    for text in [SHARED_LEVEL, PARALLAX, OPPOSITE, LEVEL_CAMERA] {
        assert_clean(&report(&load(text)));
    }
}

#[test]
fn bar_along_the_view_warns_only_without_a_declared_rise() {
    let mut sc = load(SHARED_LEVEL);
    sc.level.insert("both".into(), level(&["a"]));
    sc.level.insert("other".into(), level(&["b"]));
    assert!(warns(&report(&sc), "BAR ALONG THE VIEW"));

    let stated =
        |p: &str| LevelSpec::Full { points: vec![p.into()], sigma: None, z: Some(2.0), z_sigma: Some(0.01) };
    sc.level.insert("both".into(), stated("a"));
    sc.level.insert("other".into(), stated("b"));
    assert_clean(&report(&sc));
}

#[test]
fn a_real_swap_is_confirmed_by_refitting() {
    let mut sc = load(PARALLAX);
    assert!(!validate_scene_correspondences(&sc).ok, "the fixture should tempt the pre-fit check");
    exchange(&mut sc, "B", "ne", "tse");
    let r = report(&sc);
    assert!(
        warnings(&r)
            .iter()
            .any(|w| w.starts_with("SWAPPED TIES") && w.contains("\"ne\"") && w.contains("\"tse\"")),
        "{:?}",
        warnings(&r)
    );
}

#[test]
fn a_single_bad_pick_is_not_called_a_swap() {
    let mut sc = load(PARALLAX);
    let q = sc.point_pixel("ne", "B").unwrap();
    sc.points.get_mut("ne").unwrap().insert("B".into(), json!([q[0] + 40.0, q[1]]));
    let r = report(&sc);
    assert!(warns(&r, "\"ne\" in view \"B\""), "{:?}", warnings(&r));
    assert!(!warns(&r, "SWAPPED TIES"), "{:?}", warnings(&r));
    assert_eq!(r["residualStatistics"]["outlierTest"]["flagged"], 1);
}

#[test]
fn a_mirrored_view_keeps_its_handedness_warning() {
    let mut sc = load(PARALLAX);
    for picks in sc.points.values_mut() {
        let q: [f64; 2] = from_value(picks["C"].clone()).unwrap();
        picks.insert("C".into(), json!([1920.0 - q[0], q[1]]));
    }
    assert!(warns(&report(&sc), "HANDEDNESS FLIP"));
}

#[test]
fn untied_points_keep_their_depth_prior() {
    let mut sc = load(LEVEL_CAMERA);
    sc.level.get_mut("roof").unwrap().points_mut().retain(|p| p != "mid");
    sc.level.insert("free".into(), level(&["mid"]));
    let r = report(&sc);
    assert!(warns(&r, "level group \"free\" is tied to nothing else"));
    assert_eq!(r["reliability"]["status"], "blocked");

    sc.level.remove("free");
    assert!(warns(&report(&sc), "UNCONSTRAINED POINTS"));
}

#[test]
fn a_truly_grazing_ray_keeps_its_depth_prior() {
    let mut sc = load(LEVEL_CAMERA);
    sc.points.get_mut("mid").unwrap().insert("D".into(), json!([960.0, 540.0]));
    assert_eq!(report(&sc)["reliability"]["status"], "blocked");
}

/// Two rows of numbered points seen from three sides.
fn rows_scene() -> Scene {
    let size = [1920.0, 1080.0];
    let target = [4.0, 1.0, 1.5];
    let eyes = [[-5.0, -9.0, 3.0], [12.0, -7.0, 6.0], [13.0, 10.0, 7.0]];
    let mut sc = Scene { version: Some(1), click_px: Some(0.5), snap: Some(false), ..Default::default() };
    let mut pts: Vec<(String, V3)> = vec![];
    for i in 0..7 {
        let x = 1.3 * i as f64;
        pts.push((format!("P{}", i + 1), [x, 0.4 * (i % 2) as f64, 3.0 + 0.3 * (i % 3) as f64]));
        pts.push((format!("D{}", i + 1), [x + 0.5, 2.0 - 0.6 * (i % 3) as f64, 0.0]));
    }
    for (v, eye) in eyes.into_iter().enumerate() {
        let name = format!("v{v}");
        let cam = Camera::look_at(eye, target, 1600.0, 960.0, 540.0);
        sc.views.insert(
            name.clone(),
            ViewSpec { size: Some(size), fov_deg: Some(cam.hfov_deg(size[0])), ..Default::default() },
        );
        for (p, x) in &pts {
            sc.points.entry(p.clone()).or_default().insert(name.clone(), json!(cam.project(x).0));
        }
    }
    sc.level.insert("ground".into(), level(&["D1", "D2", "D3", "D4", "D5", "D6", "D7"]));
    sc.bars.push(BarSpec {
        name: None,
        a: "D1".into(),
        b: "D7".into(),
        length: json!(7.8),
        sigma: Some(0.01),
    });
    sc
}

#[test]
fn a_reversed_sequence_is_confirmed_by_refitting() {
    let mut sc = rows_scene();
    assert!(!warns(&report(&sc), "INVERSION"));
    for i in 1..=3 {
        exchange(&mut sc, "v1", &format!("P{i}"), &format!("P{}", 8 - i));
    }
    assert!(validate_scene_correspondences(&sc).issues.iter().any(|i| i.kind == "mirror_order_inversion"));
    let r = report(&sc);
    assert!(
        warnings(&r).iter().any(|w| w.contains("MIRROR/ORDER INVERSION") && w.contains("lowers chi-squared")),
        "{:?}",
        warnings(&r)
    );
}

/// One rectangle seen by two views, each with its tilt held and its `up` given.
fn rectangle_scene(corners: [V3; 4], orientation: &str, eyes: [V3; 2], mirror: bool) -> Scene {
    let size = [1920.0, 1080.0];
    let names = ["a", "b", "c", "d"];
    let target: V3 = std::array::from_fn(|i| corners.iter().map(|p| p[i] / 4.0).sum());
    let side = |p: V3, q: V3| (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>().sqrt();
    let mut sc = Scene { version: Some(1), click_px: Some(0.5), snap: Some(false), ..Default::default() };
    for (v, eye) in eyes.into_iter().enumerate() {
        let name = format!("v{v}");
        let cam = Camera::look_at(eye, target, 1600.0, 960.0, 540.0);
        sc.views.insert(
            name.clone(),
            ViewSpec {
                size: Some(size),
                fov_deg: Some(cam.hfov_deg(size[0])),
                tilt_deg: Some(cam.tilt_from_nadir_deg()),
                tilt_sigma_deg: Some(2.0),
                up: Some([[960.0, 640.0], [960.0, 440.0]]),
                ..Default::default()
            },
        );
        for (p, x) in names.iter().zip(&corners) {
            let mut q = cam.project(x).0;
            if mirror && v == 1 {
                q[0] = size[0] - q[0];
            }
            sc.points.entry(p.to_string()).or_default().insert(name.clone(), json!(q));
        }
    }
    sc.rects.push(RectSpec {
        name: Some("panel".into()),
        points: names.map(String::from),
        width: json!(side(corners[0], corners[1])),
        height: json!(side(corners[0], corners[3])),
        orientation: Some(orientation.into()),
        sigma: Some(0.01),
    });
    sc
}

#[test]
fn declared_orientation_does_not_fix_the_sides_of_a_wall() {
    let wall = [[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [8.0, 0.0, 5.0], [0.0, 0.0, 5.0]];
    let sc = rectangle_scene(wall, "vertical", [[-3.0, -12.0, 5.0], [10.0, -11.0, 6.0]], true);
    assert!(validate_scene_correspondences(&sc).issues.iter().any(|i| i.kind == "handedness_flip"));
    let r = report(&sc);
    assert!(warns(&r, "HANDEDNESS FLIP"), "{:?}", warnings(&r));
}

#[test]
fn held_tilts_fix_the_sides_of_a_level_plane() {
    let floor = [[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [8.0, 6.0, 0.0], [0.0, 6.0, 0.0]];
    let mut sc = rectangle_scene(floor, "horizontal", [[-4.0, -9.0, 8.0], [11.0, -8.0, -9.0]], false);
    assert!(validate_scene_correspondences(&sc).issues.iter().any(|i| i.kind == "handedness_flip"));
    let r = report(&sc);
    assert!(!warns(&r, "HANDEDNESS FLIP"), "{:?}", warnings(&r));

    for view in sc.views.values_mut() {
        view.tilt_sigma_deg = Some(60.0);
    }
    let r = report(&sc);
    assert!(warns(&r, "HANDEDNESS FLIP"), "{:?}", warnings(&r));
}
