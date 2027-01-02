use sight::connect::{
    apply_homography, match_images_wide, predict_correspondences, validate_scene_correspondences,
};
use sight::geom::{dist2, mv3, norm, rodrigues, sub, Camera, Rng, V2, V3};
use sight::image::{save_png, Img};
use sight::json::json;
use sight::json::IndexMap;
use sight::look::{look, look_plate, ortho, overlay, rectify};
use sight::priors::Priors;
use sight::problem::{Compiled, Problem};
use sight::scene::holdout::{CheckSpec, Tier};
use sight::scene::*;
use sight::snap::{snap_edge_intersect, snap_point, snap_rim};
use sight::solve;
use std::f64::consts::{PI, TAU};

fn make_pick_map(obs: &[(&str, V2)], sigma: Option<f64>) -> IndexMap<String, sight::json::Value> {
    let mut m = IndexMap::new();
    for (v, q) in obs {
        m.insert((*v).to_string(), json!([q[0], q[1]]));
    }
    if let Some(s) = sigma {
        m.insert("sigmaPx".into(), json!(s));
    }
    m
}

fn synthetic_cameras() -> Vec<(&'static str, Camera, [f64; 2])> {
    let sz = [1920.0, 1080.0];
    let f = |fov_deg: f64| sz[0] / 2.0 / (fov_deg / 2.0 * PI / 180.0).tan();
    let target = [3.5, 2.0, 1.5];
    vec![
        ("ground_a", Camera::look_at([-5.0, -7.5, 2.2], target, f(52.0), sz[0] / 2.0, sz[1] / 2.0), sz),
        ("video_b", Camera::look_at([11.5, -5.5, 5.8], target, f(46.0), sz[0] / 2.0, sz[1] / 2.0), sz),
        ("oblique_c", Camera::look_at([12.5, 9.5, 7.2], target, f(58.0), sz[0] / 2.0, sz[1] / 2.0), sz),
        ("aerial_d", Camera::look_at([1.0, -2.5, 16.5], target, f(64.0), sz[0] / 2.0, sz[1] / 2.0), sz),
    ]
}

#[test]
fn analytical_jacobian_matches_central_finite_differences_across_all_constraints() {
    let cams = synthetic_cameras();
    let pts3: Vec<(&str, V3)> = vec![
        ("c0", [0.0, 0.0, 0.0]),
        ("c1", [6.058, 0.0, 0.0]),
        ("c2", [6.058, 2.438, 0.0]),
        ("c3", [0.0, 2.438, 0.0]),
        ("c4", [0.0, 0.0, 2.591]),
        ("c5", [6.058, 0.0, 2.591]),
        ("w0", [1.0, 4.5, 0.0]),
        ("w1", [5.0, 4.5, 0.0]),
        ("w2", [3.0, 4.5, 2.8]),
        ("s0", [1.0, 1.0, 3.0]),
        ("s1", [4.0, 1.0, 3.5]),
        ("s2", [4.0, 4.0, 4.2]),
        ("s3", [1.0, 4.0, 3.7]),
        ("ind0", [2.5, 1.5, 1.2]),
        ("ind1", [4.8, 3.1, 2.1]),
    ];
    let mut sc =
        Scene { version: Some(1), click_px: Some(0.5), robust: Some("none".into()), ..Default::default() };
    let mut szs = IndexMap::new();
    for (idx, (vn, cam, sz)) in cams.iter().take(3).enumerate() {
        let mut vs = ViewSpec {
            size: Some(*sz),
            fov_deg: Some(cam.hfov_deg(sz[0])),
            fov_sigma_deg: Some(2.0),
            tilt_deg: (idx == 0).then(|| cam.tilt_from_nadir_deg()),
            tilt_sigma_deg: (idx == 0).then_some(1.5),
            k1: if idx == 0 { Some(json!("auto")) } else { None },
            lens: (idx == 2).then(|| "ground_a".into()),
            ..Default::default()
        };
        if idx == 0 {
            vs.horizon = Some(vec![[200.0, 460.0], [1600.0, 462.0]]);
        }
        sc.views.insert((*vn).to_string(), vs);
        szs.insert((*vn).to_string(), *sz);
    }
    for (nm, p3) in &pts3 {
        let mut obs = vec![];
        for (vn, cam, _) in cams.iter().take(3) {
            let (q, _) = cam.project(p3);
            obs.push((*vn, q));
        }
        sc.points.insert((*nm).to_string(), make_pick_map(&obs, Some(0.5)));
    }
    let mut level_rim = vec![];
    for k in 0..10 {
        let t = k as f64 / 10.0 * TAU;
        let p3 = [3.0 + 1.1 * t.cos(), 6.0 + 1.1 * t.sin(), 0.5];
        level_rim.push(cams[0].1.project(&p3).0);
    }
    let mut rim_map = IndexMap::new();
    rim_map.insert("ground_a".into(), level_rim);
    sc.circles.insert(
        "tank".into(),
        CircleSpec { rim: rim_map, diameter: Some(json!(2.2)), sigma: Some(0.02), orientation: None },
    );
    let mut vert_rim = vec![];
    for k in 0..10 {
        let t = k as f64 / 10.0 * TAU;
        let p3 = [7.0 + 0.4 * t.cos(), 1.0, 0.5 + 0.4 * t.sin()];
        vert_rim.push(cams[0].1.project(&p3).0);
    }
    let mut vrim_map = IndexMap::new();
    vrim_map.insert("ground_a".into(), vert_rim);
    sc.circles.insert(
        "wheel".into(),
        CircleSpec {
            rim: vrim_map,
            diameter: Some(json!(0.8)),
            sigma: Some(0.01),
            orientation: Some("vertical".into()),
        },
    );
    sc.level.insert(
        "ground".into(),
        LevelSpec::Full {
            points: vec!["c0".into(), "c1".into(), "c2".into(), "c3".into()],
            sigma: Some(0.02),
            z: Some(0.0),
            z_sigma: Some(0.05),
        },
    );
    sc.vertical.push(VerticalSpec::Pair(["c0".into(), "c4".into()]));
    sc.bars.push(BarSpec {
        name: Some("len".into()),
        a: "c0".into(),
        b: "c1".into(),
        length: json!("container-20.length"),
        sigma: Some(0.01),
    });
    sc.rects.push(RectSpec {
        name: Some("box_base".into()),
        points: ["c0".into(), "c1".into(), "c2".into(), "c3".into()],
        width: json!(6.058),
        height: json!(2.438),
        orientation: Some("horizontal".into()),
        sigma: Some(0.01),
    });
    sc.rects.push(RectSpec {
        name: Some("box_front".into()),
        points: ["c0".into(), "c1".into(), "c5".into(), "c4".into()],
        width: json!(6.058),
        height: json!(2.591),
        orientation: Some("vertical".into()),
        sigma: Some(0.01),
    });
    sc.coplanar.push(CoplanarSpec {
        name: Some("roof".into()),
        points: vec!["s0".into(), "s1".into(), "s2".into(), "s3".into()],
        sigma: Some(0.02),
    });
    sc.right_angles.push(["c1".into(), "c0".into(), "c3".into()]);
    sc.right_angles_3d.push(["c1".into(), "c0".into(), "c4".into()]);
    sc.planes.push(PlaneSpec {
        name: Some("wall".into()),
        through: "w0".into(),
        along: ["w0".into(), "w1".into()],
        points: vec!["w2".into()],
        sigma: Some(0.02),
    });
    sc.parallel.push(PairSpec {
        name: Some("par".into()),
        a: ["c0".into(), "c1".into()],
        b: ["c3".into(), "c2".into()],
        sigma: Some(1.0),
    });
    sc.equal.push(PairSpec {
        name: Some("eq".into()),
        a: ["c0".into(), "c4".into()],
        b: ["c1".into(), "c5".into()],
        sigma: Some(0.02),
    });
    sc.datums.insert("map".into(), 0.5);
    sc.control.push(ControlSpec {
        point: "c0".into(),
        xy: Some([0.0, 0.0]),
        datum: Some("map".into()),
        lng_lat: None,
        z: Some(0.0),
        sigma: 0.2,
        z_sigma: Some(0.2),
        source: None,
    });

    let priors = Priors::load(&[]).unwrap();
    let c = Compiled::new(&sc, &szs, &priors).unwrap();
    let mut x_init = vec![[0.0; 3]; c.n()];
    for (nm, p3) in &pts3 {
        x_init[c.ref_index[*nm]] = *p3;
    }
    x_init[c.ref_index["tank.center"]] = [3.0, 6.0, 0.5];
    x_init[c.ref_index["wheel.center"]] = [7.0, 1.0, 0.5];
    let st = sight::problem::Start {
        wps: vec![],
        x: x_init,
        radii: vec![1.1, 0.4],
        orphans: Default::default(),
        loose: Default::default(),
        notes: vec![],
        ranges: None,
        cams: Some(cams.iter().take(3).map(|x| x.1).collect()),
    };
    let prob = Problem::build(&c, &st, None);
    let mut p = prob.start.clone();
    let mut rng = Rng::new(2026);
    for (i, v) in p.iter_mut().enumerate() {
        if i < prob.xo && i % 7 < 3 {
            *v += 0.03 * rng.gauss();
        } else {
            *v += 0.005 * rng.gauss();
        }
    }
    let (rows, labels, _) = prob.linearize_sparse(&c, &p, true);
    let r_ref = prob.residuals(&c, &p, None);
    assert_eq!(rows.len(), r_ref.len());
    for (i, (row, &rv)) in rows.iter().zip(&r_ref).enumerate() {
        assert!((row.res - rv).abs() < 1e-8, "row {i} ({:?}): res {} vs {}", labels[i], row.res, rv);
    }
    let mut max_err = 0.0f64;
    let mut worst_info = String::new();
    for k in 0..prob.p {
        let h = 1e-6 * p[k].abs().max(1.0);
        let mut qa = p.clone();
        let mut qb = p.clone();
        qa[k] += h;
        qb[k] -= h;
        let ra = prob.residuals(&c, &qa, None);
        let rb = prob.residuals(&c, &qb, None);
        for i in 0..rows.len() {
            let num_d = (ra[i] - rb[i]) / (2.0 * h);
            let ana_d: f64 = rows[i].entries.iter().filter(|(col, _)| *col == k).map(|(_, v)| *v).sum();
            let diff = (num_d - ana_d).abs();
            let scale = num_d.abs().max(ana_d.abs()).max(1.0);
            let rel = diff / scale;
            if rel > max_err {
                max_err = rel;
                worst_info = format!(
                    "row {i} ({:?} {}) col {k} ({}): ana={ana_d:.8} num={num_d:.8}",
                    labels[i].class,
                    labels[i].item,
                    prob.param_label(&c, k)
                );
            }
        }
    }
    println!(
        "analytical Jacobian max relative diff vs central FD across {}x{}: {max_err:.3e} ({worst_info})",
        rows.len(),
        prob.p
    );
    assert!(max_err < 1e-5, "Jacobian mismatch: {max_err:.3e} at {worst_info}");
}

#[test]
fn sub_inch_cross_media_known_object_calibration_and_calibrated_error_m() {
    let priors = Priors::load(&[]).unwrap();
    let cams = synthetic_cameras();
    let pts3: Vec<(&str, V3)> = vec![
        ("k0", [0.0, 0.0, 0.0]),
        ("k1", [6.058, 0.0, 0.0]),
        ("k2", [6.058, 2.438, 0.0]),
        ("k3", [0.0, 2.438, 0.0]),
        ("k4", [0.0, 0.0, 2.591]),
        ("k5", [6.058, 0.0, 2.591]),
        ("b0", [1.2, 5.2, 0.0]),
        ("b1", [9.650, 5.2, 0.0]),
        ("b2", [9.650, 5.2, 4.320]),
        ("b3", [1.2, 5.2, 4.320]),
        ("t0", [4.2, -2.1, 0.0]),
        ("t1", [4.2, -2.1, 3.150]),
        ("tie1", [3.0, 3.6, 1.4]),
        ("tie2", [7.8, 1.2, 1.8]),
        ("tie3", [2.1, -1.5, 2.2]),
        ("tie4", [8.5, 3.8, 0.9]),
    ];
    let truths: Vec<(&str, &str, &str, f64)> = vec![
        ("building_span", "b0", "b1", 8.450),
        ("building_rise", "b1", "b2", 4.320),
        ("truss_diag", "b0", "b2", 8.450f64.hypot(4.320)),
        ("mast_height", "t0", "t1", 3.150),
    ];
    let pixel_sigma = 0.35;
    let trials = 24usize;
    let mut rng = Rng::new(777);
    let mut abs_errs = vec![];
    let mut z_scores = vec![];
    let mut cov_1s = 0usize;
    let mut cov_2s = 0usize;

    for _trial in 0..trials {
        let mut sc = Scene {
            version: Some(1),
            click_px: Some(pixel_sigma),
            snap: Some(false),
            robust: Some("huber".into()),
            ..Default::default()
        };
        let mut szs = IndexMap::new();
        for (vn, cam, sz) in &cams {
            sc.views.insert(
                (*vn).to_string(),
                ViewSpec {
                    size: Some(*sz),
                    fov_deg: Some(cam.hfov_deg(sz[0])),
                    fov_sigma_deg: Some(1.2),
                    ..Default::default()
                },
            );
            szs.insert((*vn).to_string(), *sz);
        }
        for (nm, p3) in &pts3 {
            let mut obs = vec![];
            for (vi, (vn, cam, _)) in cams.iter().enumerate() {
                if nm.starts_with('k') && vi >= 2 {
                    continue;
                }
                if nm.starts_with('b') && vi == 0 {
                    continue;
                }
                let (q, _) = cam.project(p3);
                obs.push((*vn, [q[0] + pixel_sigma * rng.gauss(), q[1] + pixel_sigma * rng.gauss()]));
            }
            sc.points.insert((*nm).to_string(), make_pick_map(&obs, Some(pixel_sigma)));
        }
        let scale_len = 6.058 + 0.004 * rng.gauss();
        let scale_wid = 2.438 + 0.004 * rng.gauss();
        let scale_hgt = 2.591 + 0.004 * rng.gauss();
        sc.rects.push(RectSpec {
            name: Some("container_base".into()),
            points: ["k0".into(), "k1".into(), "k2".into(), "k3".into()],
            width: json!(scale_len),
            height: json!(scale_wid),
            orientation: Some("horizontal".into()),
            sigma: Some(0.005),
        });
        sc.rects.push(RectSpec {
            name: Some("container_side".into()),
            points: ["k0".into(), "k1".into(), "k5".into(), "k4".into()],
            width: json!(scale_len),
            height: json!(scale_hgt),
            orientation: Some("vertical".into()),
            sigma: Some(0.005),
        });
        sc.level.insert(
            "ground".into(),
            LevelSpec::List(vec![
                "k0".into(),
                "k1".into(),
                "k2".into(),
                "k3".into(),
                "b0".into(),
                "b1".into(),
                "t0".into(),
            ]),
        );
        sc.vertical.push(VerticalSpec::Pair(["b1".into(), "b2".into()]));
        sc.vertical.push(VerticalSpec::Pair(["t0".into(), "t1".into()]));
        for &(mname, a, b, truth) in &truths {
            let kind = if mname.contains("rise") || mname.contains("height") { "rise" } else { "distance" };
            sc.measures.push(MeasureSpec {
                name: Some(mname.into()),
                kind: kind.into(),
                a: a.into(),
                b: Some(b.into()),
                c: None,
                truth: Some(truth),
            });
        }
        let rep = solve::report(&sc, &szs, &priors, false).unwrap();
        let ms = rep.json["measures"].as_array().unwrap();
        for (idx, &(_, _, _, truth)) in truths.iter().enumerate() {
            let val = ms[idx]["value"].as_f64().unwrap();
            let err = ms[idx]["errorM"].as_f64().unwrap();
            let miss = (val - truth).abs();
            let z = miss / err.max(1e-6);
            abs_errs.push(miss);
            z_scores.push(z);
            if z <= 1.0 {
                cov_1s += 1;
            }
            if z <= 2.0 {
                cov_2s += 1;
            }
        }
    }
    abs_errs.sort_by(|a, b| a.total_cmp(b));
    let n = abs_errs.len();
    let med_mm = abs_errs[n / 2] * 1000.0;
    let p90_mm = abs_errs[n * 9 / 10] * 1000.0;
    let max_mm = abs_errs[n - 1] * 1000.0;
    let rms_z = (z_scores.iter().map(|z| z * z).sum::<f64>() / n as f64).sqrt();
    let c1 = cov_1s as f64 / n as f64;
    let c2 = cov_2s as f64 / n as f64;
    println!("cross-media sub-inch benchmark (n={n}): median={med_mm:.2} mm, p90={p90_mm:.2} mm, max={max_mm:.2} mm, rmsZ={rms_z:.2}, 1s={:.1}%, 2s={:.1}%", c1 * 100.0, c2 * 100.0);
    assert!(med_mm < 10.0, "median {med_mm:.2} mm >= 10 mm");
    assert!(p90_mm < 20.0, "p90 {p90_mm:.2} mm >= 20 mm");
    assert!((0.45..=0.92).contains(&c1), "1-sigma coverage {c1:.2}");
    assert!(c2 >= 0.85, "2-sigma coverage {c2:.2}");
    assert!((0.55..=1.55).contains(&rms_z), "rmsZ {rms_z:.2}");
}

#[test]
fn sparse_schur_large_bundle_handles_outliers_and_sub_inch_recovery() {
    let priors = Priors::load(&[]).unwrap();
    let sz = [1920.0, 1080.0];
    let f = sz[0] / 2.0 / (54.0f64 / 2.0 * PI / 180.0).tan();
    let mut cams = vec![];
    let n_views = 8usize;
    for i in 0..n_views {
        let az = i as f64 * TAU / n_views as f64 + 0.2;
        let elev = if i % 2 == 0 { 22.0f64 } else { 42.0f64 }.to_radians();
        let rad = 14.0;
        let eye =
            [3.0 + rad * elev.cos() * az.cos(), 2.0 + rad * elev.cos() * az.sin(), 1.5 + rad * elev.sin()];
        cams.push((format!("v{i}"), Camera::look_at(eye, [3.0, 2.0, 1.5], f, sz[0] / 2.0, sz[1] / 2.0)));
    }
    let mut rng = Rng::new(404);
    let mut sc = Scene {
        version: Some(1),
        click_px: Some(0.4),
        snap: Some(false),
        robust: Some("auto".into()),
        ..Default::default()
    };
    let mut szs = IndexMap::new();
    for (vn, cam) in &cams {
        sc.views.insert(
            vn.clone(),
            ViewSpec {
                size: Some(sz),
                fov_deg: Some(cam.hfov_deg(sz[0])),
                fov_sigma_deg: Some(1.5),
                ..Default::default()
            },
        );
        szs.insert(vn.clone(), sz);
    }
    let anchors: Vec<(&str, V3)> = vec![
        ("a0", [0.0, 0.0, 0.0]),
        ("a1", [3.693, 0.0, 0.0]),
        ("a2", [3.693, 2.029, 0.0]),
        ("a3", [0.0, 2.029, 0.0]),
        ("m0", [1.0, 4.5, 0.0]),
        ("m1", [6.250, 4.5, 2.400]),
    ];
    let mut all_pts: Vec<(String, V3)> = anchors.iter().map(|(n, p)| ((*n).to_string(), *p)).collect();
    for k in 0..120 {
        all_pts.push((format!("tie{k}"), [rng.range(-1.5, 7.5), rng.range(-1.5, 5.5), rng.range(0.0, 3.8)]));
    }
    let mut obs_idx = 0usize;
    for (nm, p3) in &all_pts {
        let mut obs = vec![];
        for (vi, (vn, cam)) in cams.iter().enumerate() {
            if nm.starts_with("tie") && (vi + nm.len()) % 3 == 0 {
                continue;
            }
            let (mut q, z) = cam.project(p3);
            if z <= 0.0 {
                continue;
            }
            q[0] += 0.4 * rng.gauss();
            q[1] += 0.4 * rng.gauss();
            if nm.starts_with("tie") && obs_idx % 47 == 5 {
                q[0] += 42.0;
                q[1] -= 31.0;
            }
            obs_idx += 1;
            obs.push((vn.as_str(), q));
        }
        sc.points.insert(nm.clone(), make_pick_map(&obs, Some(0.4)));
    }
    sc.rects.push(RectSpec {
        name: Some("pickup_footprint".into()),
        points: ["a0".into(), "a1".into(), "a2".into(), "a3".into()],
        width: json!("pickup-f150-supercrew-55.wheelbase"),
        height: json!("pickup-f150-supercrew-55.width"),
        orientation: Some("horizontal".into()),
        sigma: Some(0.008),
    });
    sc.level.insert(
        "ground".into(),
        LevelSpec::List(vec!["a0".into(), "a1".into(), "a2".into(), "a3".into(), "m0".into()]),
    );
    let truth_d = norm(&sub(&[6.250, 4.5, 2.400], &[1.0, 4.5, 0.0]));
    sc.measures.push(MeasureSpec {
        name: Some("span".into()),
        kind: "distance".into(),
        a: "m0".into(),
        b: Some("m1".into()),
        c: None,
        truth: Some(truth_d),
    });

    let t0 = std::time::Instant::now();
    let rep = solve::report(&sc, &szs, &priors, false).unwrap();
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let val = rep.json["measures"][0]["value"].as_f64().unwrap();
    let err = rep.json["measures"][0]["errorM"].as_f64().unwrap();
    let miss_mm = (val - truth_d).abs() * 1000.0;
    println!("large sparse Schur bundle (8 views, 126 pts, gross outliers): wall={wall_ms:.1} ms, miss={miss_mm:.2} mm, errorM={:.2} mm", err * 1000.0);
    assert!(miss_mm < 15.0, "miss {miss_mm:.2} mm");
    assert!(err < 0.025, "errorM {err:.4} m");
    let checks = all_pts[6..26]
        .chunks(2)
        .map(|pair| CheckSpec {
            what: format!("{} to {}", pair[0].0, pair[1].0),
            kind: "distance".into(),
            a: pair[0].0.clone(),
            b: Some(pair[1].0.clone()),
            expected_m: norm(&sub(&pair[0].1, &pair[1].1)),
            reference_sigma_m: 0.003,
            lineage: vec!["survey:truth".into()],
            cluster: pair[0].0.clone(),
            tier: Tier::A,
            holdout_id: None,
            evidence: vec![],
        })
        .collect();
    sc.holdout = Some(HoldoutSpec { lineage: vec!["capture:synthetic".into()], checks });
    let exp = solve::explain(&sc, &szs, &priors, None).unwrap();
    assert_eq!(exp["explain"][0]["subInchReady"], json!(true), "{}", exp["holdout"]);
}

#[test]
fn mirror_order_validator_catches_p1_p9_vs_d9_d1_and_swaps() {
    let cams = synthetic_cameras();
    let mut sc_ok = Scene::default();
    sc_ok.views.insert("a".into(), ViewSpec { size: Some(cams[0].2), ..Default::default() });
    sc_ok.views.insert("b".into(), ViewSpec { size: Some(cams[1].2), ..Default::default() });
    let mut p_line = vec![];
    let mut d_line = vec![];
    for i in 1..=9 {
        let x = (i - 1) as f64 * 1.1;
        p_line.push((format!("P{i}"), [x, 0.0, 3.0]));
        d_line.push((format!("D{i}"), [x, 0.0, 0.0]));
    }
    for (nm, p3) in p_line.iter().chain(&d_line) {
        let qa = cams[0].1.project(p3).0;
        let qb = cams[1].1.project(p3).0;
        sc_ok.points.insert(nm.clone(), make_pick_map(&[("a", qa), ("b", qb)], None));
    }
    let val_ok = validate_scene_correspondences(&sc_ok);
    assert!(val_ok.ok, "valid scene flagged false error: {:?}", val_ok.issues);

    let mut sc_inv = sc_ok.clone();
    for i in 0..9 {
        let rev_p3 = d_line[8 - i].1;
        let qb_wrong = cams[1].1.project(&rev_p3).0;
        sc_inv.points.get_mut(&d_line[i].0).unwrap().insert("b".into(), json!([qb_wrong[0], qb_wrong[1]]));
    }
    let val_inv = validate_scene_correspondences(&sc_inv);
    assert!(!val_inv.ok, "failed to catch P1..P9 vs D9..D1 inversion!");
    assert!(val_inv.issues.iter().any(|i| i.kind == "mirror_order_inversion"), "{:?}", val_inv.issues);

    let mut sc_swap = sc_ok.clone();
    let qb2 = sc_swap.point_pixel("P2", "b").unwrap();
    let qb7 = sc_swap.point_pixel("P7", "b").unwrap();
    sc_swap.points.get_mut("P2").unwrap().insert("b".into(), json!([qb7[0], qb7[1]]));
    sc_swap.points.get_mut("P7").unwrap().insert("b".into(), json!([qb2[0], qb2[1]]));
    let val_swap = validate_scene_correspondences(&sc_swap);
    assert!(!val_swap.ok, "failed to catch swapped ties P2/P7!");
    assert!(
        val_swap.issues.iter().any(|i| i.kind == "swapped_tie_pair" || i.kind == "epipolar_outlier"),
        "{:?}",
        val_swap.issues
    );
}

fn textured_facade(w: usize, h: usize) -> Img {
    let mut img = Img::new(w, h, [118, 122, 128]);
    let mut rng = Rng::new(31415);
    for _ in 0..260 {
        let x0 = rng.range(16.0, (w - 36) as f64) as i64;
        let y0 = rng.range(16.0, (h - 36) as f64) as i64;
        let bw = rng.range(8.0, 48.0) as i64;
        let bh = rng.range(8.0, 48.0) as i64;
        let c = [rng.range(20.0, 240.0) as u8, rng.range(20.0, 240.0) as u8, rng.range(20.0, 240.0) as u8];
        for y in y0..y0 + bh {
            for x in x0..x0 + bw {
                img.set(x, y, c);
            }
        }
    }
    for _ in 0..90 {
        let cx = rng.range(30.0, (w - 30) as f64);
        let cy = rng.range(30.0, (h - 30) as f64);
        let rad = rng.range(5.0, 18.0);
        let c = [rng.range(15.0, 245.0) as u8, rng.range(15.0, 245.0) as u8, rng.range(15.0, 245.0) as u8];
        let r_i = rad.ceil() as i64;
        for dy in -r_i..=r_i {
            for dx in -r_i..=r_i {
                if (dx * dx + dy * dy) as f64 <= rad * rad {
                    img.set(cx as i64 + dx, cy as i64 + dy, c);
                }
            }
        }
    }
    img
}

#[test]
fn wide_baseline_affine_connect_stitches_extreme_viewpoint_warp() {
    let img_a = textured_facade(640, 480);
    let cam_a = Camera::look_at([0.0, 0.0, 10.0], [0.0, 0.0, 0.0], 700.0, 320.0, 240.0);
    let cam_b = Camera::look_at([7.2, -4.5, 6.2], [0.0, 0.0, 0.0], 620.0, 320.0, 240.0);
    let r_roll = rodrigues(&[0.0, 0.0, 0.28]);
    let cam_b = Camera { r: sight::geom::mul3(&r_roll, &cam_b.r), t: mv3(&r_roll, &cam_b.t), ..cam_b };
    let mut img_b = Img::new(640, 480, [30, 30, 30]);
    for y in 0..480 {
        for x in 0..640 {
            let ray = cam_b.ray(&[x as f64, y as f64]);
            let o = cam_b.center();
            if ray[2].abs() > 1e-6 {
                let t = -o[2] / ray[2];
                if t > 0.0 {
                    let p3 = [o[0] + t * ray[0], o[1] + t * ray[1], 0.0];
                    let (qa, za) = cam_a.project(&p3);
                    if za > 0.0 && qa[0] >= 1.0 && qa[1] >= 1.0 && qa[0] < 638.0 && qa[1] < 478.0 {
                        img_b.set(x as i64, y as i64, img_a.sample_bicubic(qa[0], qa[1]));
                    }
                }
            }
        }
    }
    let res = match_images_wide(&img_a, &img_b, true, 24);
    assert!(
        res.ties.len() >= 10,
        "expected >= 10 wide-baseline ties, got {} (model={})",
        res.ties.len(),
        res.model
    );
    let mut true_errs = vec![];
    for &(qa, qb, _) in &res.ties {
        let ra = cam_a.ray(&qa);
        let oa = cam_a.center();
        let t = -oa[2] / ra[2];
        let p3 = [oa[0] + t * ra[0], oa[1] + t * ra[1], 0.0];
        let (qb_true, _) = cam_b.project(&p3);
        true_errs.push(dist2(&qb, &qb_true));
    }
    true_errs.sort_by(|a, b| a.total_cmp(b));
    let med = true_errs[true_errs.len() / 2];
    println!(
        "wide-baseline 55-deg affine stitch: ties={}, model={}, median_gt_err={med:.3} px",
        res.ties.len(),
        res.model
    );
    assert!(med < 1.8, "wide-baseline median error {med:.3} px");
    if let Some(h) = res.h {
        let test_pt = [320.0, 240.0];
        let mapped = apply_homography(&h, &test_pt).unwrap();
        let (gt, _) = cam_b.project(&[0.0, 0.0, 0.0]);
        assert!(dist2(&mapped, &gt) < 3.0, "homography transfer err {:.2} px", dist2(&mapped, &gt));
    }
}

#[test]
fn snap_sub_tenth_px_on_saddles_edge_intersections_and_rims() {
    let mut rng = Rng::new(909);
    let mut saddle_errs = vec![];
    for _ in 0..36 {
        let apex = [32.0 + rng.range(-2.0, 2.0), 32.0 + rng.range(-2.0, 2.0)];
        let a1 = rng.range(0.0, PI);
        let a2 = a1 + rng.range(50.0f64.to_radians(), 130.0f64.to_radians());
        let mut img = Img::new(64, 64, [0, 0, 0]);
        let ss = 8;
        for y in 0..64 {
            for x in 0..64 {
                let mut acc = 0.0;
                for sy in 0..ss {
                    for sx in 0..ss {
                        let px = x as f64 - 0.5 + (sx as f64 + 0.5) / ss as f64;
                        let py = y as f64 - 0.5 + (sy as f64 + 0.5) / ss as f64;
                        let s1 = a1.cos() * (px - apex[0]) + a1.sin() * (py - apex[1]);
                        let s2 = a2.cos() * (px - apex[0]) + a2.sin() * (py - apex[1]);
                        acc += if s1 * s2 > 0.0 { 205.0 } else { 45.0 };
                    }
                }
                let v = (acc / (ss * ss) as f64 + 2.5 * rng.gauss()).round().clamp(0.0, 255.0) as u8;
                img.set(x as i64, y as i64, [v, v, v]);
            }
        }
        let pick = [apex[0] + rng.range(-2.5, 2.5), apex[1] + rng.range(-2.5, 2.5)];
        let sn = snap_point(&img, pick, 6.0);
        if sn.corner {
            saddle_errs.push(dist2(&sn.to, &apex));
        }
    }
    saddle_errs.sort_by(|a, b| a.total_cmp(b));
    let med_sad = saddle_errs[saddle_errs.len() / 2];
    println!("snap saddle (n={}): median={med_sad:.4} px", saddle_errs.len());
    assert!(saddle_errs.len() >= 34 && med_sad < 0.08, "saddle med {med_sad:.4}");

    let mut edge_errs = vec![];
    for _ in 0..36 {
        let apex = [40.0 + rng.range(-2.0, 2.0), 40.0 + rng.range(-2.0, 2.0)];
        let a1 = rng.range(0.0, TAU);
        let open = rng.range(60.0f64.to_radians(), 120.0f64.to_radians());
        let mut img = Img::new(80, 80, [0, 0, 0]);
        let ss = 8;
        for y in 0..80 {
            for x in 0..80 {
                let mut inside = 0;
                for sy in 0..ss {
                    for sx in 0..ss {
                        let px = x as f64 - 0.5 + (sx as f64 + 0.5) / ss as f64;
                        let py = y as f64 - 0.5 + (sy as f64 + 0.5) / ss as f64;
                        let r = (px - apex[0]).hypot(py - apex[1]);
                        if r < 3.5 {
                            inside += 1;
                        } else {
                            let ang = ((py - apex[1]).atan2(px - apex[0]) - a1).rem_euclid(TAU);
                            if ang < open {
                                inside += 1;
                            }
                        }
                    }
                }
                let f = inside as f64 / (ss * ss) as f64;
                let v = (50.0 + 160.0 * f + 2.0 * rng.gauss()).round().clamp(0.0, 255.0) as u8;
                img.set(x as i64, y as i64, [v, v, v]);
            }
        }
        let pick = [apex[0] + rng.range(-2.0, 2.0), apex[1] + rng.range(-2.0, 2.0)];
        let sn = snap_edge_intersect(&img, pick, 10.0);
        if sn.corner {
            edge_errs.push(dist2(&sn.to, &apex));
        }
    }
    edge_errs.sort_by(|a, b| a.total_cmp(b));
    let med_edge = edge_errs[edge_errs.len() / 2];
    println!("snap chamfered edge-intersect (n={}): median={med_edge:.4} px", edge_errs.len());
    assert!(edge_errs.len() >= 33 && med_edge < 0.09, "edge med {med_edge:.4}");

    let mut rim_errs = vec![];
    for _ in 0..16 {
        let cx = 80.0 + rng.range(-4.0, 4.0);
        let cy = 80.0 + rng.range(-4.0, 4.0);
        let a = rng.range(36.0, 52.0);
        let b = rng.range(18.0, 32.0);
        let rot = rng.range(0.0, PI);
        let (sr, cr) = rot.sin_cos();
        let mut img = Img::new(160, 160, [0, 0, 0]);
        let ss = 6;
        for y in 0..160 {
            for x in 0..160 {
                let mut inside = 0;
                for sy in 0..ss {
                    for sx in 0..ss {
                        let px = x as f64 - 0.5 + (sx as f64 + 0.5) / ss as f64 - cx;
                        let py = y as f64 - 0.5 + (sy as f64 + 0.5) / ss as f64 - cy;
                        let u = (px * cr + py * sr) / a;
                        let v = (-px * sr + py * cr) / b;
                        if u * u + v * v <= 1.0 {
                            inside += 1;
                        }
                    }
                }
                let f = inside as f64 / (ss * ss) as f64;
                let v = (45.0 + 170.0 * f + 2.0 * rng.gauss()).round().clamp(0.0, 255.0) as u8;
                img.set(x as i64, y as i64, [v, v, v]);
            }
        }
        let mut rough = vec![];
        for k in 0..16 {
            let t = k as f64 / 16.0 * TAU;
            let ex = a * t.cos();
            let ey = b * t.sin();
            let px = cx + ex * cr - ey * sr + rng.range(-2.2, 2.2);
            let py = cy + ex * sr + ey * cr + rng.range(-2.2, 2.2);
            rough.push([px, py]);
        }
        let res = snap_rim(&img, &rough, 6.0).unwrap();
        let e_c = dist2(&res.ellipse.center, &[cx, cy]);
        let e_a = (res.ellipse.a - a).abs();
        let e_b = (res.ellipse.b - b).abs();
        rim_errs.push(e_c.max(e_a).max(e_b));
    }
    rim_errs.sort_by(|a, b| a.total_cmp(b));
    let med_rim = rim_errs[rim_errs.len() / 2];
    println!("snap ellipse rim (n={}): median_axis_center_err={med_rim:.4} px", rim_errs.len());
    assert!(med_rim < 0.15, "rim med {med_rim:.4}");
}

#[test]
fn visual_suite_look_overlay_rectify_ortho_predict_and_priors() {
    let priors = Priors::load(&[]).unwrap();
    assert!(priors.objects.len() >= 70, "expected >= 70 priors, got {}", priors.objects.len());
    assert!((priors.length(&json!("36in")).unwrap().meters - 0.9144).abs() < 1e-6);
    assert!((priors.length(&json!("1200mm")).unwrap().meters - 1.2).abs() < 1e-6);
    assert!(
        (priors.length(&json!("pickup-f150-supercrew-55.wheelbase")).unwrap().meters - 3.693).abs() < 1e-6
    );

    let dir = std::env::temp_dir().join(format!("sight-viz-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cam_a = Camera::look_at([-2.0, -5.0, 2.2], [2.0, 0.5, 1.2], 650.0, 320.0, 240.0);
    let cam_b = Camera::look_at([5.5, -4.5, 2.8], [2.0, 0.5, 1.2], 650.0, 320.0, 240.0);
    let render = |cam: &Camera| -> Img {
        let mut im = Img::new(640, 480, [40, 50, 65]);
        for y in 0..480 {
            for x in 0..640 {
                let o = cam.center();
                let d = cam.ray(&[x as f64, y as f64]);
                if d[1].abs() > 1e-6 {
                    let ty = (0.0 - o[1]) / d[1];
                    if ty > 0.0 {
                        let p = [o[0] + ty * d[0], 0.0, o[2] + ty * d[2]];
                        if p[0] >= 0.0 && p[0] <= 4.0 && p[2] >= 0.0 && p[2] <= 2.5 {
                            let chk =
                                ((p[0] * 4.0).floor() as i64 + (p[2] * 4.0).floor() as i64).rem_euclid(2);
                            let c = if chk == 0 { [220, 215, 200] } else { [55, 65, 80] };
                            im.set(x as i64, y as i64, c);
                            continue;
                        }
                    }
                }
                if d[2] < -1e-6 {
                    let tz = (0.0 - o[2]) / d[2];
                    if tz > 0.0 && tz < 30.0 {
                        let p = [o[0] + tz * d[0], o[1] + tz * d[1], 0.0];
                        let chk = ((p[0] * 2.0).floor() as i64 + (p[1] * 2.0).floor() as i64).rem_euclid(2);
                        let c = if chk == 0 { [140, 145, 140] } else { [105, 110, 108] };
                        im.set(x as i64, y as i64, c);
                    }
                }
            }
        }
        im
    };
    let fa = dir.join("a.png");
    let fb = dir.join("b.png");
    save_png(&render(&cam_a), &fa.to_string_lossy()).unwrap();
    save_png(&render(&cam_b), &fb.to_string_lossy()).unwrap();
    let scene_path = dir.join("scene.json").to_string_lossy().into_owned();
    let mut sc = Scene { version: Some(1), click_px: Some(0.5), snap: Some(false), ..Default::default() };
    sc.views.insert(
        "a".into(),
        ViewSpec {
            frame: Some("a.png".into()),
            size: Some([640.0, 480.0]),
            fov_deg: Some(cam_a.hfov_deg(640.0)),
            fov_sigma_deg: Some(1.0),
            ..Default::default()
        },
    );
    sc.views.insert(
        "b".into(),
        ViewSpec {
            frame: Some("b.png".into()),
            size: Some([640.0, 480.0]),
            fov_deg: Some(cam_b.hfov_deg(640.0)),
            fov_sigma_deg: Some(1.0),
            ..Default::default()
        },
    );
    let pts: Vec<(&str, V3)> = vec![
        ("p0", [0.0, 0.0, 0.0]),
        ("p1", [4.0, 0.0, 0.0]),
        ("p2", [4.0, 0.0, 2.5]),
        ("p3", [0.0, 0.0, 2.5]),
        ("g0", [0.0, -2.0, 0.0]),
        ("g1", [4.0, -2.0, 0.0]),
        ("mid", [2.0, 0.0, 1.25]),
    ];
    for (nm, p3) in &pts {
        let qa = cam_a.project(p3).0;
        let qb = cam_b.project(p3).0;
        let obs: Vec<(&str, V2)> = if *nm == "mid" { vec![("a", qa)] } else { vec![("a", qa), ("b", qb)] };
        sc.points.insert((*nm).to_string(), make_pick_map(&obs, Some(0.5)));
    }
    sc.rects.push(RectSpec {
        name: Some("facade".into()),
        points: ["p0".into(), "p1".into(), "p2".into(), "p3".into()],
        width: json!(4.0),
        height: json!(2.5),
        orientation: Some("vertical".into()),
        sigma: Some(0.005),
    });
    sc.level
        .insert("ground".into(), LevelSpec::List(vec!["p0".into(), "p1".into(), "g0".into(), "g1".into()]));
    sc.planes.push(PlaneSpec {
        name: Some("wall".into()),
        through: "p0".into(),
        along: ["p0".into(), "p1".into()],
        points: vec!["p2".into(), "p3".into(), "mid".into()],
        sigma: Some(0.01),
    });
    sc.measures.push(MeasureSpec {
        name: Some("diag".into()),
        kind: "distance".into(),
        a: "p0".into(),
        b: Some("p2".into()),
        c: None,
        truth: Some(4.0f64.hypot(2.5)),
    });

    let szs: IndexMap<String, [f64; 2]> =
        [("a".into(), [640.0, 480.0]), ("b".into(), [640.0, 480.0])].into_iter().collect();
    let rep = solve::report(&sc, &szs, &priors, false).unwrap();
    sc.state = Some(rep.state);

    let lk = look(&sc, &scene_path, "a", None, None, None).unwrap();
    assert!(std::path::Path::new(lk["image"].as_str().unwrap()).exists());
    let pl = look_plate(
        &sc,
        &scene_path,
        "a",
        &[("p0".into(), cam_a.project(&[0.0, 0.0, 0.0]).0), ("p2".into(), cam_a.project(&[4.0, 0.0, 2.5]).0)],
        24.0,
        None,
    )
    .unwrap();
    assert!(std::path::Path::new(pl["image"].as_str().unwrap()).exists());
    let ov = overlay(&sc, &scene_path, "a", &priors, None, Some(10.0)).unwrap();
    assert!(std::path::Path::new(ov["image"].as_str().unwrap()).exists());
    assert!(ov["rmsPx"].as_f64().unwrap() < 0.5);
    let rc = rectify(&sc, &scene_path, "a", "facade", &priors, Some(120.0), Some(0.3), "both", None).unwrap();
    assert!(std::path::Path::new(rc["image"].as_str().unwrap()).exists());
    let or = ortho(&sc, &scene_path, "a", &priors, None, None, Some(80.0), Some(0.5), "both", None).unwrap();
    assert!(std::path::Path::new(or["image"].as_str().unwrap()).exists());

    let preds = predict_correspondences(&sc, &scene_path, Some("b")).unwrap();
    let mid_p = preds.iter().find(|p| p.point == "mid").unwrap();
    let gt_mid = cam_b.project(&[2.0, 0.0, 1.25]).0;
    let perr = dist2(&mid_p.at, &gt_mid);
    println!("predict epipolar+ZNCC transfer error: {perr:.3} px (zncc={:?})", mid_p.zncc);
    assert!(perr < 1.0, "predict error {perr:.3} px");
    let _ = std::fs::remove_dir_all(&dir);
}
