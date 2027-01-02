//! Systematic error found after the fit widens the reported uncertainty.
use sight::geom::{norm, sub, Camera, Rng, V2, V3};
use sight::json::{json, IndexMap, Value};
use sight::priors::Priors;
use sight::scene::*;
use sight::solve::{self, Fit};
use std::f64::consts::TAU;

const SIZE: [f64; 2] = [3840.0, 2160.0];
const NOISE_PX: f64 = 0.7;

struct Rig {
    scene: Scene,
    sizes: IndexMap<String, [f64; 2]>,
    warm: State,
    cameras: Vec<Camera>,
}

/// Six 4K views around a 60 x 40 x 20 m site, as in bench/systematic_replay.py.
fn rig(ties: usize, k1: f64, seed: u64, shift: impl Fn(usize, V2) -> V2) -> Rig {
    let mut geometry = Rng::new(12345);
    let mut noise = Rng::new(seed);
    let focal = SIZE[0] / 2.0 / 30f64.to_radians().tan();
    let mut scene =
        Scene { version: Some(1), click_px: Some(NOISE_PX), snap: Some(false), ..Default::default() };
    let (mut sizes, mut warm, mut cameras) = (IndexMap::new(), State::default(), vec![]);
    for i in 0..6 {
        let az = 0.3 + i as f64 * TAU / 6.0;
        let el = (25.0 + 5.0 * ((i * 7) % 5) as f64).to_radians();
        let eye = [130.0 * el.cos() * az.cos(), 130.0 * el.cos() * az.sin(), 10.0 + 130.0 * el.sin()];
        let camera = Camera::look_at(eye, [0.0, 0.0, 10.0], focal, SIZE[0] / 2.0, SIZE[1] / 2.0);
        let name = format!("v{i}");
        warm.cameras.insert(name.clone(), camera);
        cameras.push(Camera { k1, ..camera });
        let spec = ViewSpec {
            size: Some(SIZE),
            fov_deg: Some(60.0),
            fov_sigma_deg: Some(3.0),
            ..Default::default()
        };
        scene.views.insert(name.clone(), spec);
        sizes.insert(name, SIZE);
    }
    let mut points: Vec<(String, V3)> = vec![];
    for (i, (x, y)) in [(-30.0, -20.0), (30.0, -20.0), (30.0, 20.0), (-30.0, 20.0)].into_iter().enumerate() {
        points.push((format!("g{i}"), [x, y, 0.0]));
        points.push((format!("t{i}"), [x, y, 20.0]));
        scene.vertical.push(VerticalSpec::Pair([format!("g{i}"), format!("t{i}")]));
    }
    for k in 0..ties {
        let z = geometry.range(0.0, 25.0);
        points.push((format!("p{k}"), [geometry.range(-30.0, 30.0), geometry.range(-20.0, 20.0), z]));
    }
    for (level, prefix) in [("floor", "g"), ("roof", "t")] {
        scene.level.insert(level.into(), LevelSpec::List((0..4).map(|i| format!("{prefix}{i}")).collect()));
    }
    scene.datum = Some("floor".into());
    for (k, (name, p)) in points.iter().enumerate() {
        warm.positions.insert(name.clone(), *p);
        let mut picks = IndexMap::new();
        for j in 0..6 {
            let i = (k + j) % 6;
            let (q, _) = cameras[i].project(p);
            let d = shift(i, [q[0] - SIZE[0] / 2.0, q[1] - SIZE[1] / 2.0]);
            let q = [q[0] + d[0] + NOISE_PX * noise.gauss(), q[1] + d[1] + NOISE_PX * noise.gauss()];
            picks.insert(format!("v{i}"), json!([q[0], q[1]]));
        }
        scene.points.insert(name.clone(), picks);
    }
    for (a, b, l) in [("g0", "g1", 60.0), ("g1", "g2", 40.0)] {
        let sigma = 0.0005 * l;
        let length = json!(l + sigma * noise.gauss());
        scene.bars.push(BarSpec { name: None, a: a.into(), b: b.into(), length, sigma: Some(sigma) });
    }
    let count = (ties / 2).min(8);
    let mut pairs = vec![(0, 5), (2, 7)];
    pairs.extend((0..count).map(|i| (8 + i * ties / count, 8 + (i * ties / count + ties / 2) % ties)));
    for (a, b) in pairs {
        scene.measures.push(MeasureSpec {
            name: Some(format!("m{a}_{b}")),
            kind: "distance".into(),
            a: points[a].0.clone(),
            b: Some(points[b].0.clone()),
            c: None,
            truth: Some(norm(&sub(&points[a].1, &points[b].1))),
        });
    }
    Rig { scene, sizes, warm, cameras }
}

fn still(_: usize, _: V2) -> V2 {
    [0.0, 0.0]
}

fn priors() -> Priors {
    Priors::load(&[]).unwrap()
}

fn fit(r: &Rig) -> Fit {
    solve::fit(&r.scene, &r.sizes, &priors(), false, Some(&r.warm)).unwrap()
}

/// Standardized errors under the noise model alone and with systematic error.
fn scores(r: &Rig, fit: &Fit) -> Vec<(f64, f64)> {
    r.scene
        .measures
        .iter()
        .map(|m| {
            let (f, _, _) = fit.measure_fn(m).unwrap();
            let g = fit.measurement_gradient(m).unwrap();
            let miss = f(&fit.p) - m.truth.unwrap();
            let nominal = fit.vf * fit.scov.as_ref().unwrap().quad_form(&g);
            (miss / nominal.sqrt(), miss / fit.variance(&g).unwrap().sqrt())
        })
        .collect()
}

fn coverage(z: impl Iterator<Item = f64>) -> f64 {
    let z: Vec<f64> = z.collect();
    z.iter().filter(|v| v.abs() <= 2.0).count() as f64 / z.len() as f64
}

fn rms(z: impl Iterator<Item = f64>) -> f64 {
    let z: Vec<f64> = z.collect();
    (z.iter().map(|v| v * v).sum::<f64>() / z.len() as f64).sqrt()
}

#[test]
fn undeclared_distortion_is_covered() {
    for (ties, trials) in [(10, 30), (40, 12)] {
        let mut z = vec![];
        let mut found = 0;
        for t in 0..trials {
            let r = rig(ties, 0.02, 100 + t, still);
            let fit = fit(&r);
            z.extend(scores(&r, &fit));
            let radial = fit.systematic.patterns.iter().find(|p| p.name == "radial distortion");
            if let Some(p) = radial.filter(|p| p.significant) {
                assert!((0.005..0.05).contains(&p.corner), "recovered k1 {}", p.corner);
                found += 1;
            }
        }
        let (before, after) = (coverage(z.iter().map(|v| v.0)), coverage(z.iter().map(|v| v.1)));
        let spread = rms(z.iter().map(|v| v.1));
        println!("{ties} ties, k1 0.02: 2-sigma coverage {before:.2} -> {after:.2}, rmsZ {spread:.2}");
        assert!(before < 0.8, "the fixture no longer exposes the bias: {before:.2}");
        assert!(after >= 0.9, "2-sigma coverage {after:.2}");
        assert!((0.6..1.5).contains(&spread), "rmsZ {spread:.2}");
        assert!(found * 4 >= trials * 3, "distortion flagged in {found} of {trials} trials");
    }
}

#[test]
fn clean_picks_keep_their_uncertainty() {
    let (mut z, mut alarms) = (vec![], 0);
    for t in 0..12 {
        let r = rig(30, 0.0, 500 + t, still);
        let fit = fit(&r);
        z.extend(scores(&r, &fit));
        let cv = fit.systematic.cross_validation.as_ref().expect("cross-validation runs");
        assert_eq!(cv.segments, 6);
        alarms += (cv.significant || fit.systematic.patterns.iter().any(|p| p.significant)) as usize;
    }
    let (before, after) = (rms(z.iter().map(|v| v.0)), rms(z.iter().map(|v| v.1)));
    assert!(after <= before && after > 0.85 * before, "rmsZ {before:.2} -> {after:.2}");
    assert!(alarms <= 1, "{alarms} false alarms");
}

#[test]
fn disagreeing_segments_widen_every_error() {
    // Each view gets its own stretch and shear, which no shared lens pattern explains.
    let warps = [(1.0, 0.4), (-0.8, 0.9), (0.3, -1.2), (1.1, -0.2), (-1.0, -0.7), (-0.2, 1.0)];
    let warp = |i: usize, [x, y]: V2| -> V2 {
        let (a, b) = warps[i];
        [0.004 * (a * x + b * y), 0.004 * (b * x - a * y)]
    };
    let r = rig(40, 0.0, 7, warp);
    let fit = fit(&r);
    let cv = fit.systematic.cross_validation.as_ref().expect("cross-validation runs");
    assert!(cv.significant && cv.ratio > 1.5, "{cv:?}");
    for (before, after) in scores(&r, &fit) {
        assert!(after.abs() < before.abs());
    }
}

#[test]
fn isolated_blunders_are_not_systematic() {
    let mut r = rig(60, 0.0, 11, still);
    r.scene.robust = Some("none".into());
    for k in [3, 20, 41] {
        let picks = r.scene.points.get_mut(&format!("p{k}")).unwrap();
        let q = picks.get_mut("v2").unwrap();
        *q = json!([q[0].as_f64().unwrap() + 40.0, q[1].as_f64().unwrap() - 25.0]);
    }
    let fit = fit(&r);
    assert!(fit.systematic.patterns.iter().all(|p| !p.significant), "{:?}", fit.systematic.patterns);
    assert!(!fit.systematic.cross_validation.as_ref().unwrap().significant);
}

#[test]
fn rim_picks_take_part() {
    let mut r = rig(30, 0.02, 100, still);
    let mut noise = Rng::new(3);
    let mut rim = IndexMap::new();
    for (i, camera) in r.cameras.iter().enumerate() {
        let picks: Vec<V2> = (0..16)
            .map(|k| {
                let a = k as f64 * TAU / 16.0;
                let (q, _) = camera.project(&[12.0 + 6.0 * a.cos(), 8.0 + 6.0 * a.sin(), 5.0]);
                [q[0] + NOISE_PX * noise.gauss(), q[1] + NOISE_PX * noise.gauss()]
            })
            .collect();
        rim.insert(format!("v{i}"), picks);
    }
    r.scene.circles.insert("tank".into(), CircleSpec { rim, diameter: None, sigma: None, orientation: None });
    r.warm.positions.insert("tank.center".into(), [12.0, 8.0, 5.0]);
    r.warm.radii.insert("tank".into(), 6.0);
    let fit = fit(&r);
    let p = fit.systematic.patterns.iter().find(|p| p.name == "radial distortion").unwrap();
    assert!(p.significant && (0.01..0.03).contains(&p.corner), "{p:?}");
    assert_eq!(fit.systematic.cross_validation.as_ref().unwrap().segments, 6);
}

#[test]
fn reports_and_plans_share_the_widened_error() {
    let mut r = rig(40, 0.02, 100, still);
    r.scene.measures.drain(..2);
    r.scene.points.get_mut("p0").unwrap().shift_remove("v1");
    let report = solve::report(&r.scene, &r.sizes, &priors(), false).unwrap();
    let out = &report.json;
    let found = &out["fit"]["systematic"];
    assert_eq!(found["patterns"][0]["pattern"], json!("radial distortion"));
    assert_eq!(found["crossValidation"]["segments"], json!(6));
    let warnings: Vec<&str> = out["warnings"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    assert!(warnings.iter().any(|w| w.starts_with("SYSTEMATIC ERROR")), "{warnings:?}");
    let error = out["measures"][0]["errorM"].as_f64().unwrap();
    assert!(out["measures"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["limitedBy"].as_str().unwrap().starts_with("systematic")));

    let explained = solve::explain(&r.scene, &r.sizes, &priors(), None).unwrap();
    let entry = &explained["explain"][0];
    assert_eq!(entry["errorM"].as_f64().unwrap(), error);
    assert!(entry["byClass"].as_array().unwrap().iter().any(|c| c[0] == json!("systematic")));
    let total: f64 = entry["byClass"].as_array().unwrap().iter().map(|c| c[1].as_f64().unwrap()).sum();
    assert!((total - 1.0).abs() < 0.03, "shares sum to {total}");

    r.scene.state = Some(report.state);
    let plan = solve::next(&r.scene, &r.sizes, &priors(), None, "scene.json", 3).unwrap();
    for action in plan["next"].as_array().unwrap() {
        let now = action["errorM"][0][1].as_f64().unwrap();
        assert!((now - error).abs() < 0.002, "plan starts at {now}, report says {error}");
    }
}

#[test]
fn exploratory_fits_skip_the_analysis() {
    let r = rig(20, 0.02, 100, still);
    let fit = solve::fit(&r.scene, &r.sizes, &priors(), true, Some(&r.warm)).unwrap();
    assert!(fit.systematic.is_empty() && fit.systematic.cross_validation.is_none());
}
