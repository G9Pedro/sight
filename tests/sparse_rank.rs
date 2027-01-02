//! Rank verification and covariance for survey scenes past the former
//! dense limits of 260 reduced and 400 total parameters.
use sight::geom::{norm, sub, Camera, Rng, V3};
use sight::json::{json, IndexMap, Value};
use sight::linalg::{SchurCov, SchurSystem};
use sight::priors::Priors;
use sight::scene::*;
use sight::solve;

const SIZE: [f64; 2] = [3840.0, 2160.0];
const NOISE: f64 = 0.5;
const VIEWS: usize = 6;

type Sizes = IndexMap<String, [f64; 2]>;

fn bar(a: &str, b: &str, length: f64, sigma: f64) -> BarSpec {
    BarSpec { name: None, a: a.into(), b: b.into(), length: json!(length), sigma: Some(sigma) }
}

/// A 60 × 40 × 20 m box seen from an orbit. Every tie belongs to one of six
/// level decks, so every tie is coupled into the reduced system.
fn coupled_scene(ties: usize) -> (Scene, Sizes) {
    let mut place = Rng::new(12345);
    let mut noise = Rng::new(1);
    let focal = SIZE[0] / 2.0 / 30f64.to_radians().tan();
    let mut scene =
        Scene { version: Some(1), click_px: Some(NOISE), snap: Some(false), ..Default::default() };
    let mut sizes = IndexMap::new();
    let mut cams = vec![];
    for i in 0..VIEWS {
        let az = 0.3 + i as f64 * std::f64::consts::TAU / VIEWS as f64;
        let el = (25.0 + 5.0 * ((i * 7) % 5) as f64).to_radians();
        let eye = [130.0 * el.cos() * az.cos(), 130.0 * el.cos() * az.sin(), 10.0 + 130.0 * el.sin()];
        cams.push(Camera::look_at(eye, [0.0, 0.0, 10.0], focal, SIZE[0] / 2.0, SIZE[1] / 2.0));
        let view = ViewSpec {
            size: Some(SIZE),
            fov_deg: Some(60.0),
            fov_sigma_deg: Some(3.0),
            ..Default::default()
        };
        scene.views.insert(format!("v{i}"), view);
        sizes.insert(format!("v{i}"), SIZE);
    }
    let mut points: Vec<(String, V3)> = vec![];
    let (mut floor, mut roof) = (vec![], vec![]);
    for (i, (x, y)) in [(-30., -20.), (30., -20.), (30., 20.), (-30., 20.)].into_iter().enumerate() {
        let (g, t) = (format!("g{i}"), format!("t{i}"));
        points.push((g.clone(), [x, y, 0.0]));
        points.push((t.clone(), [x, y, 20.0]));
        scene.vertical.push(VerticalSpec::Pair([g.clone(), t.clone()]));
        floor.push(g);
        roof.push(t);
    }
    scene.level.insert("floor".into(), LevelSpec::List(floor));
    scene.level.insert("roof".into(), LevelSpec::List(roof));
    scene.datum = Some("floor".into());
    let mut decks = vec![vec![]; 6];
    for k in 0..ties {
        let name = format!("p{k}");
        decks[k % 6].push(name.clone());
        points.push((name, [place.range(-30., 30.), place.range(-20., 20.), 2.0 + 3.0 * (k % 6) as f64]));
    }
    for (d, members) in decks.into_iter().enumerate() {
        scene.level.insert(format!("deck{d}"), LevelSpec::List(members));
    }
    for (name, x) in &points {
        let mut seen = IndexMap::new();
        for (i, cam) in cams.iter().enumerate() {
            let (q, _) = cam.project(x);
            seen.insert(format!("v{i}"), json!([q[0] + NOISE * noise.gauss(), q[1] + NOISE * noise.gauss()]));
        }
        scene.points.insert(name.clone(), seen);
    }
    scene.bars.push(bar("g0", "g1", 60.0, 0.03));
    scene.bars.push(bar("g1", "g2", 40.0, 0.02));
    for i in 0..6 {
        let (a, b) = (&points[8 + i * ties / 6], &points[8 + (i * ties / 6 + ties / 3 + 1) % ties]);
        scene.measures.push(MeasureSpec {
            name: Some(format!("m{i}")),
            kind: "distance".into(),
            a: a.0.clone(),
            b: Some(b.0.clone()),
            c: None,
            truth: Some(norm(&sub(&a.1, &b.1))),
        });
    }
    (scene, sizes)
}

fn blockers(report: &Value) -> String {
    report["reliability"]["blockers"].to_string()
}

fn assert_verified(report: &Value, dim: usize) {
    let d = &report["diagnostics"];
    assert_eq!(d["dim"].as_f64(), Some(dim as f64), "{d}");
    assert_eq!(d["rank"].as_f64(), Some(dim as f64), "{d}");
    assert_eq!(d["ridge"].as_f64(), Some(0.0), "{d}");
    assert!(!blockers(report).contains("unverifiedRank"), "{}", report["reliability"]);
}

#[test]
fn thousand_coupled_ties_solve_as_verified() {
    let (scene, sizes) = coupled_scene(1000);
    let report = solve::report(&scene, &sizes, &Priors::load(&[]).unwrap(), false).unwrap();
    assert_verified(&report.json, 7 * VIEWS + 3 * 1008);
    for m in report.json["measures"].as_array().unwrap() {
        let (value, truth, sigma) =
            (m["value"].as_f64().unwrap(), m["truth"].as_f64().unwrap(), m["errorM"].as_f64().unwrap());
        assert!(sigma > 0.0 && sigma < 0.2, "{m}");
        assert!((value - truth).abs() < 5.0 * sigma + 1e-3, "{m}");
    }
}

#[test]
fn underconstrained_large_scene_stays_unverified() {
    let (mut scene, sizes) = coupled_scene(150);
    let priors = Priors::load(&[]).unwrap();
    let sound = solve::report(&scene, &sizes, &priors, false).unwrap();
    assert_verified(&sound.json, 7 * VIEWS + 3 * 158);

    // An unseen point held only by its distances to two corners can still
    // swing about the line through them: exactly one free direction.
    scene.bars.push(bar("g0", "unseen", 40.0, 0.05));
    scene.bars.push(bar("g1", "unseen", 40.0, 0.05));
    let weak = solve::report(&scene, &sizes, &priors, false).unwrap().json;
    let d = &weak["diagnostics"];
    let dim = (7 * VIEWS + 3 * 159) as f64;
    assert_eq!(d["dim"].as_f64(), Some(dim), "{d}");
    assert_eq!(d["rank"].as_f64(), Some(dim - 1.0), "{d}");
    assert!(d["weakModes"].to_string().contains("unseen"), "{d}");
    assert!(blockers(&weak).contains("unverifiedRank"), "{}", weak["reliability"]);
}

#[test]
fn sparse_covariance_matches_dense_on_a_fitted_scene() {
    let (scene, sizes) = coupled_scene(40);
    let fit = solve::fit(&scene, &sizes, &Priors::load(&[]).unwrap(), false, None).unwrap();
    let sparse = fit.scov.as_ref().unwrap();
    assert!(sparse.sparse.is_some());
    let dense = SchurCov::build(&SchurSystem::assemble(fit.prob.partition.clone(), &fit.rows), true).unwrap();
    assert!(dense.sparse.is_none());
    let (a, b) = (sparse.rank_diag.as_ref().unwrap(), dense.rank_diag.as_ref().unwrap());
    assert_eq!((a.rank, a.dim), (b.rank, b.dim));
    assert!((a.cond_norm / b.cond_norm - 1.0).abs() < 1e-3);
    for m in &scene.measures {
        let g = fit.measurement_gradient(m).unwrap();
        assert!((sparse.quad_form(&g) / dense.quad_form(&g) - 1.0).abs() < 1e-6);
    }
}

#[test]
fn planning_scores_new_views_on_large_scenes() {
    let (mut scene, sizes) = coupled_scene(150);
    scene.measures.truncate(1);
    let priors = Priors::load(&[]).unwrap();
    let out = solve::next(&scene, &sizes, &priors, None, "scene.json", 20).unwrap();
    assert!(out["next"].to_string().contains("add a frame"), "{out}");
}
