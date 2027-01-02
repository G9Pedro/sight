use sight::geom::{dist2, norm, sub, Camera, Rng, RAD, V2, V3};
use sight::json::json;
use sight::json::IndexMap;
use sight::priors::Priors;
use sight::problem::{Compiled, Problem};
use sight::scene::*;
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

fn focal_from_fov(w: f64, fov_deg: f64) -> f64 {
    w / 2.0 / (fov_deg / 2.0 * PI / 180.0).tan()
}

fn cylinder_true_limbs(cam: &Camera, cx: f64, cy: f64, rad: f64, z_lo: f64, z_hi: f64) -> [[V2; 2]; 2] {
    let eye = cam.center();
    let dx = cx - eye[0];
    let dy = cy - eye[1];
    let d = dx.hypot(dy);
    let ux = dx / d;
    let uy = dy / d;
    let vx = -uy;
    let vy = ux;
    let s = rad / d;
    let c = (1.0 - s * s).sqrt();
    let edge_for = |sgn: f64| -> [V2; 2] {
        let nx = s * ux + sgn * c * vx;
        let ny = s * uy + sgn * c * vy;
        let p0 = [cx - rad * nx, cy - rad * ny, z_lo];
        let p1 = [cx - rad * nx, cy - rad * ny, z_hi];
        [cam.project(&p0).0, cam.project(&p1).0]
    };
    let e_neg = edge_for(-1.0);
    let e_pos = edge_for(1.0);
    let mx_neg = 0.5 * (e_neg[0][0] + e_neg[1][0]);
    let mx_pos = 0.5 * (e_pos[0][0] + e_pos[1][0]);
    if mx_neg <= mx_pos {
        [e_neg, e_pos]
    } else {
        [e_pos, e_neg]
    }
}

#[test]
fn occluded_3d_point_solved_with_calibrated_error_and_backprojections() {
    let priors = Priors::load(&[]).unwrap();
    let sz = [1920.0, 1080.0];
    let f_a = focal_from_fov(sz[0], 50.0);
    let f_b = focal_from_fov(sz[0], 48.0);
    let target = [4.0, 3.0, 3.0];
    let cam_a = Camera::look_at([-10.0, -12.0, 6.0], target, f_a, sz[0] / 2.0, sz[1] / 2.0);
    let cam_b = Camera::look_at([16.0, -9.0, 7.5], target, f_b, sz[0] / 2.0, sz[1] / 2.0);
    let cams = [("va", cam_a), ("vb", cam_b)];

    let b_true: V3 = [5.2, 4.5, 0.0];
    let t_true: V3 = [5.2, 4.5, 8.75];
    let picked_pts: Vec<(&str, V3)> = vec![
        ("g0", [0.0, 0.0, 0.0]),
        ("g1", [8.0, 0.0, 0.0]),
        ("g2", [8.0, 6.0, 0.0]),
        ("g3", [0.0, 6.0, 0.0]),
        ("w0", [1.0, 4.5, 0.0]),
        ("w1", [7.5, 4.5, 0.0]),
        ("w2", [2.5, 4.5, 4.2]),
        ("T", t_true),
    ];

    let mut sc = Scene {
        version: Some(1),
        click_px: Some(0.25),
        robust: Some("none".into()),
        origin: Some("g0".into()),
        datum: Some("ground".into()),
        x_axis: Some("g1".into()),
        ..Default::default()
    };
    let mut szs = IndexMap::new();
    for (vn, cam) in &cams {
        sc.views.insert(
            (*vn).to_string(),
            ViewSpec {
                size: Some(sz),
                fov_deg: Some(cam.hfov_deg(sz[0])),
                fov_sigma_deg: Some(0.2),
                ..Default::default()
            },
        );
        szs.insert((*vn).to_string(), sz);
    }
    let mut rng = Rng::new(1001);
    for (nm, p3) in &picked_pts {
        let mut obs = vec![];
        for (vn, cam) in &cams {
            let (q, _) = cam.project(p3);
            obs.push((*vn, [q[0] + 0.08 * rng.gauss(), q[1] + 0.08 * rng.gauss()]));
        }
        sc.points.insert((*nm).to_string(), make_pick_map(&obs, Some(0.25)));
    }
    sc.points.insert("B".into(), IndexMap::new());
    sc.level.insert(
        "ground".into(),
        LevelSpec::Full {
            points: vec![
                "g0".into(),
                "g1".into(),
                "g2".into(),
                "g3".into(),
                "w0".into(),
                "w1".into(),
                "B".into(),
            ],
            sigma: Some(0.005),
            z: Some(0.0),
            z_sigma: Some(0.01),
        },
    );
    sc.vertical.push(VerticalSpec::Full { points: ["B".into(), "T".into()], sigma: Some(0.005) });
    sc.planes.push(PlaneSpec {
        name: Some("wall".into()),
        through: "w0".into(),
        along: ["w0".into(), "w1".into()],
        points: vec!["w2".into(), "B".into(), "T".into()],
        sigma: Some(0.01),
    });
    sc.rects.push(RectSpec {
        name: Some("pad".into()),
        points: ["g0".into(), "g1".into(), "g2".into(), "g3".into()],
        width: json!(8.0),
        height: json!(6.0),
        orientation: Some("horizontal".into()),
        sigma: Some(0.004),
    });
    sc.measures.push(MeasureSpec {
        name: Some("tower_rise".into()),
        kind: "rise".into(),
        a: "B".into(),
        b: Some("T".into()),
        c: None,
        truth: Some(8.75),
    });

    let rep = solve::report(&sc, &szs, &priors, true).unwrap();
    let b_solved = rep.state.positions["B"];
    let pos_err_mm = norm(&sub(&b_solved, &b_true)) * 1000.0;
    let rise_val = rep.json["measures"][0]["value"].as_f64().unwrap();
    let rise_err = rep.json["measures"][0]["errorM"].as_f64().unwrap();
    let rise_miss_mm = (rise_val - 8.75).abs() * 1000.0;

    let bp = &rep.json["backprojections"]["B"];
    let bp_va = [bp["va"][0].as_f64().unwrap(), bp["va"][1].as_f64().unwrap()];
    let bp_vb = [bp["vb"][0].as_f64().unwrap(), bp["vb"][1].as_f64().unwrap()];
    let gt_va = cam_a.project(&b_true).0;
    let gt_vb = cam_b.project(&b_true).0;
    let err_px_a = dist2(&bp_va, &gt_va);
    let err_px_b = dist2(&bp_vb, &gt_vb);

    assert!(rep.json["occluded"]["B"]["xyz"].is_array());
    assert_eq!(rep.json["points"]["B"]["occluded"], json!(true));
    assert!(rep.json["points"]["B"]["backprojections"]["va"].is_array());
    println!(
        "Test 1 occluded point: 3D err={pos_err_mm:.2} mm, rise={rise_val:.4} +- {rise_err:.4} m (miss={rise_miss_mm:.2} mm), bp err=({err_px_a:.3}, {err_px_b:.3}) px"
    );
    assert!(pos_err_mm < 5.0, "occluded 3D pos err {pos_err_mm:.2} mm >= 5 mm");
    assert!(rise_err.is_finite() && rise_err > 1e-4 && rise_err < 0.05, "rise errorM {rise_err}");
    assert!(rise_miss_mm < 5.0, "rise miss {rise_miss_mm:.2} mm");
    assert!(err_px_a < 0.5 && err_px_b < 0.5, "backprojection err ({err_px_a:.3}, {err_px_b:.3}) px");

    let mut sc_implicit = sc.clone();
    sc_implicit.points.shift_remove("B");
    let rep2 = solve::report(&sc_implicit, &szs, &priors, false).unwrap();
    let b2_err_mm = norm(&sub(&rep2.state.positions["B"], &b_true)) * 1000.0;
    assert!(b2_err_mm < 5.0, "implicit unpicked point err {b2_err_mm:.2} mm");
    assert!(rep2.json["backprojections"]["B"]["va"].is_array());
}

#[test]
fn shared_sun_shadow_ray_family_oblique_crosscheck_and_nadir_height_solve() {
    let priors = Priors::load(&[]).unwrap();
    let sz = [1920.0, 1080.0];

    let sun_az_true = 132.0f64;
    let sun_el_true = 34.0f64;
    let tan_el = (sun_el_true / RAD).tan();
    let (sa, ca) = (sun_az_true / RAD).sin_cos();
    let shadow_tip = |top: V3, z_ground: f64| -> V3 {
        let l = (top[2] - z_ground) / tan_el;
        [top[0] - l * ca, top[1] - l * sa, z_ground]
    };

    {
        let f = focal_from_fov(sz[0], 48.0);
        let cam = Camera::look_at([-25.0, -35.0, 18.0], [8.0, 4.0, 8.0], f, sz[0] / 2.0, sz[1] / 2.0);
        let b1 = [0.0, 0.0, 0.0];
        let t1 = [0.0, 0.0, 18.0];
        let s1 = shadow_tip(t1, 0.0);
        let b2 = [14.0, 5.0, 0.0];
        let t2 = [14.0, 5.0, 27.5];
        let s2 = shadow_tip(t2, 0.0);
        let pts: Vec<(&str, V3)> = vec![
            ("g0", [0.0, 0.0, 0.0]),
            ("g1", [14.0, 0.0, 0.0]),
            ("g2", [14.0, 10.0, 0.0]),
            ("g3", [0.0, 10.0, 0.0]),
            ("t1", t1),
            ("s1", s1),
            ("b2", b2),
            ("t2", t2),
            ("s2", s2),
        ];
        let mut sc = Scene {
            version: Some(1),
            click_px: Some(0.2),
            robust: Some("none".into()),
            origin: Some("g0".into()),
            datum: Some("ground".into()),
            x_axis: Some("g1".into()),
            ..Default::default()
        };
        sc.views.insert(
            "oblique".into(),
            ViewSpec {
                size: Some(sz),
                fov_deg: Some(cam.hfov_deg(sz[0])),
                fov_sigma_deg: Some(0.1),
                ..Default::default()
            },
        );
        let szs = IndexMap::from([("oblique".into(), sz)]);
        for (nm, p3) in &pts {
            sc.points.insert((*nm).to_string(), make_pick_map(&[("oblique", cam.project(p3).0)], Some(0.2)));
        }
        sc.level.insert(
            "ground".into(),
            LevelSpec::List(vec![
                "g0".into(),
                "g1".into(),
                "g2".into(),
                "g3".into(),
                "s1".into(),
                "b2".into(),
                "s2".into(),
            ]),
        );
        sc.rects.push(RectSpec {
            name: Some("pad".into()),
            points: ["g0".into(), "g1".into(), "g2".into(), "g3".into()],
            width: json!(14.0),
            height: json!(10.0),
            orientation: Some("horizontal".into()),
            sigma: Some(0.005),
        });
        sc.vertical.push(VerticalSpec::Full { points: ["g0".into(), "t1".into()], sigma: Some(0.005) });
        sc.vertical.push(VerticalSpec::Full { points: ["b2".into(), "t2".into()], sigma: Some(0.005) });
        sc.bars.push(BarSpec {
            name: Some("rocket1".into()),
            a: "g0".into(),
            b: "t1".into(),
            length: json!(18.0),
            sigma: Some(0.01),
        });
        sc.shadows.push(ShadowSpec {
            top: "t1".into(),
            tip: "s1".into(),
            view: "oblique".into(),
            sigma_deg: Some(0.05),
            group: None,
        });
        sc.shadows.push(ShadowSpec {
            top: "t2".into(),
            tip: "s2".into(),
            view: "oblique".into(),
            sigma_deg: Some(0.05),
            group: None,
        });
        sc.measures.push(MeasureSpec {
            name: Some("rocket2_h".into()),
            kind: "rise".into(),
            a: "b2".into(),
            b: Some("t2".into()),
            c: None,
            truth: Some(27.5),
        });

        let rep = solve::report(&sc, &szs, &priors, false).unwrap();
        let sun = &rep.json["sun"]["oblique"];
        let el_solved = sun["elevationDeg"].as_f64().unwrap();
        let az_solved = sun["azimuthDeg"].as_f64().unwrap();
        let el_err = sun["elevationErrorDeg"].as_f64().unwrap();
        let az_err = sun["azimuthErrorDeg"].as_f64().unwrap();
        let h2 = rep.json["measures"][0]["value"].as_f64().unwrap();
        let h2_err = rep.json["measures"][0]["errorM"].as_f64().unwrap();
        let el_miss = (el_solved - sun_el_true).abs();
        let az_miss = (az_solved - sun_az_true).abs();
        println!(
            "Test 2a oblique shadows: el={el_solved:.4} +- {el_err:.4} deg (miss={el_miss:.4} deg), az={az_solved:.4} +- {az_err:.4} deg (miss={az_miss:.4} deg), h2={h2:.4} +- {h2_err:.4} m"
        );
        assert!(el_miss < 0.05, "sun elevation miss {el_miss:.4} deg >= 0.05 deg");
        assert!(az_miss < 0.05, "sun azimuth miss {az_miss:.4} deg >= 0.05 deg");
        assert!(el_err.is_finite() && az_err.is_finite());
        assert!((h2 - 27.5).abs() < 0.05, "coupled rocket2 height {h2:.4} vs 27.5");
        let _ = b1;
    }

    {
        let f = focal_from_fov(sz[0], 42.0);
        let cam = Camera::look_at([15.0, 5.0, 320.0], [15.0, 5.0, 0.0], f, sz[0] / 2.0, sz[1] / 2.0);
        let h1_true = 24.0;
        let h2_true = 39.6;
        let b1 = [0.0, 0.0, 0.0];
        let t1 = [0.0, 0.0, h1_true];
        let s1 = shadow_tip(t1, 0.0);
        let b2 = [35.0, 12.0, 0.0];
        let t2 = [35.0, 12.0, h2_true];
        let s2 = shadow_tip(t2, 0.0);

        let mut sc = Scene {
            version: Some(1),
            click_px: Some(0.25),
            robust: Some("none".into()),
            origin: Some("b1".into()),
            datum: Some("ground".into()),
            ..Default::default()
        };
        sc.views.insert(
            "nadir".into(),
            ViewSpec {
                size: Some(sz),
                fov_deg: Some(cam.hfov_deg(sz[0])),
                fov_sigma_deg: Some(0.2),
                tilt_deg: Some(0.0),
                tilt_sigma_deg: Some(0.1),
                ..Default::default()
            },
        );
        let szs = IndexMap::from([("nadir".into(), sz)]);
        let mut rng = Rng::new(2025);
        for (nm, p3) in [("b1", b1), ("s1", s1), ("b2", b2), ("s2", s2)] {
            let q = cam.project(&p3).0;
            sc.points.insert(
                nm.into(),
                make_pick_map(&[("nadir", [q[0] + 0.1 * rng.gauss(), q[1] + 0.1 * rng.gauss()])], Some(0.25)),
            );
        }
        sc.level.insert(
            "ground".into(),
            LevelSpec::Full {
                points: vec!["b1".into(), "s1".into(), "b2".into(), "s2".into()],
                sigma: Some(0.01),
                z: Some(0.0),
                z_sigma: Some(0.01),
            },
        );
        sc.vertical.push(VerticalSpec::Full { points: ["b1".into(), "t1".into()], sigma: Some(0.01) });
        sc.vertical.push(VerticalSpec::Full { points: ["b2".into(), "t2".into()], sigma: Some(0.01) });
        sc.bars.push(BarSpec {
            name: Some("bldg1_h".into()),
            a: "b1".into(),
            b: "t1".into(),
            length: json!(h1_true),
            sigma: Some(0.02),
        });
        sc.shadows.push(ShadowSpec {
            top: "t1".into(),
            tip: "s1".into(),
            view: "nadir".into(),
            sigma_deg: Some(0.05),
            group: Some("noon".into()),
        });
        sc.shadows.push(ShadowSpec {
            top: "t2".into(),
            tip: "s2".into(),
            view: "nadir".into(),
            sigma_deg: Some(0.05),
            group: Some("noon".into()),
        });
        sc.measures.push(MeasureSpec {
            name: Some("bldg2_h".into()),
            kind: "rise".into(),
            a: "b2".into(),
            b: Some("t2".into()),
            c: None,
            truth: Some(h2_true),
        });

        let rep = solve::report(&sc, &szs, &priors, false).unwrap();
        let h2_val = rep.json["measures"][0]["value"].as_f64().unwrap();
        let h2_err = rep.json["measures"][0]["errorM"].as_f64().unwrap();
        let rel_pct = (h2_val - h2_true).abs() / h2_true * 100.0;
        println!("Test 2b nadir shadow height solve: h2={h2_val:.3} +- {h2_err:.3} m (truth={h2_true:.3} m, rel={rel_pct:.3}%)");
        assert!(rel_pct < 1.0, "nadir height error {rel_pct:.3}% >= 1%");
        assert!(h2_err.is_finite() && h2_err > 0.0);
        assert!(rep.json["sun"]["noon"]["elevationDeg"].is_number());
    }

    {
        let f = focal_from_fov(sz[0], 50.0);
        let cam1 = Camera::look_at([-22.0, -28.0, 16.0], [6.0, 4.0, 6.0], f, sz[0] / 2.0, sz[1] / 2.0);
        let cam2 = Camera::look_at([30.0, -24.0, 18.0], [6.0, 4.0, 6.0], f, sz[0] / 2.0, sz[1] / 2.0);
        let t1 = [0.0, 0.0, 12.0];
        let s1 = shadow_tip(t1, 0.0);
        let b2 = [12.0, 5.0, 0.0];
        let t2 = [12.0, 5.0, 18.0];
        let s2 = shadow_tip(t2, 0.0);
        let mut sc = Scene {
            version: Some(1),
            click_px: Some(0.25),
            robust: Some("none".into()),
            origin: Some("g0".into()),
            datum: Some("ground".into()),
            x_axis: Some("g1".into()),
            ..Default::default()
        };
        let utc = "2026-06-15T16:30:00Z".to_string();
        for (vn, cam) in [("v1", cam1), ("v2", cam2)] {
            sc.views.insert(
                vn.into(),
                ViewSpec {
                    size: Some(sz),
                    utc: Some(utc.clone()),
                    fov_deg: Some(cam.hfov_deg(sz[0])),
                    fov_sigma_deg: Some(0.2),
                    ..Default::default()
                },
            );
        }
        let szs = IndexMap::from([("v1".into(), sz), ("v2".into(), sz)]);
        for (nm, p3) in [
            ("g0", [0.0, 0.0, 0.0]),
            ("g1", [12.0, 0.0, 0.0]),
            ("g2", [12.0, 8.0, 0.0]),
            ("g3", [0.0, 8.0, 0.0]),
            ("t1", t1),
            ("s1", s1),
            ("b2", b2),
            ("s2", s2),
        ] {
            sc.points.insert(
                nm.into(),
                make_pick_map(&[("v1", cam1.project(&p3).0), ("v2", cam2.project(&p3).0)], Some(0.25)),
            );
        }
        sc.level.insert(
            "ground".into(),
            LevelSpec::List(vec![
                "g0".into(),
                "g1".into(),
                "g2".into(),
                "g3".into(),
                "s1".into(),
                "b2".into(),
                "s2".into(),
            ]),
        );
        sc.rects.push(RectSpec {
            name: Some("pad".into()),
            points: ["g0".into(), "g1".into(), "g2".into(), "g3".into()],
            width: json!(12.0),
            height: json!(8.0),
            orientation: Some("horizontal".into()),
            sigma: Some(0.005),
        });
        sc.vertical.push(VerticalSpec::Full { points: ["g0".into(), "t1".into()], sigma: Some(0.005) });
        sc.vertical.push(VerticalSpec::Full { points: ["b2".into(), "t2".into()], sigma: Some(0.005) });
        sc.shadows.push(ShadowSpec {
            top: "t1".into(),
            tip: "s1".into(),
            view: "v1".into(),
            sigma_deg: Some(0.05),
            group: None,
        });
        sc.shadows.push(ShadowSpec {
            top: "t2".into(),
            tip: "s2".into(),
            view: "v2".into(),
            sigma_deg: Some(0.05),
            group: None,
        });
        sc.measures.push(MeasureSpec {
            name: Some("t2_h".into()),
            kind: "rise".into(),
            a: "b2".into(),
            b: Some("t2".into()),
            c: None,
            truth: Some(18.0),
        });

        let rep = solve::report(&sc, &szs, &priors, false).unwrap();
        let sun_obj = rep.json["sun"].as_object().unwrap();
        assert_eq!(sun_obj.len(), 1);
        assert!(sun_obj.contains_key(&utc));
        let h2_val = rep.json["measures"][0]["value"].as_f64().unwrap();
        let el_val = sun_obj[&utc]["elevationDeg"].as_f64().unwrap();
        println!("Test 2c shared-UTC multi-view shadows: group={utc}, el={el_val:.4} deg, unpicked t2 height={h2_val:.4} m");
        assert!((el_val - sun_el_true).abs() < 0.05);
        assert!((h2_val - 18.0).abs() < 0.05);
    }
}

#[test]
fn planar_curve_arch_rib_recovers_span_apex_and_radius() {
    let priors = Priors::load(&[]).unwrap();
    let sz = [1920.0, 1080.0];
    let f = focal_from_fov(sz[0], 50.0);
    let cam_a = Camera::look_at([-14.0, -18.0, 6.0], [8.0, 4.0, 3.0], f, sz[0] / 2.0, sz[1] / 2.0);
    let cam_b = Camera::look_at([22.0, -14.0, 8.0], [8.0, 4.0, 3.0], f, sz[0] / 2.0, sz[1] / 2.0);
    let cams = [("a", cam_a), ("b", cam_b)];

    let phi = 25.0f64.to_radians();
    let (sp, cp) = phi.sin_cos();
    let anchor_xy = [8.0, 5.0];
    let span_true = 16.0;
    let apex_true = 4.8;
    let half = span_true / 2.0;

    let mut sc = Scene {
        version: Some(1),
        click_px: Some(0.35),
        robust: Some("none".into()),
        origin: Some("g0".into()),
        datum: Some("ground".into()),
        x_axis: Some("g1".into()),
        ..Default::default()
    };
    let mut szs = IndexMap::new();
    for (vn, cam) in &cams {
        sc.views.insert(
            (*vn).to_string(),
            ViewSpec {
                size: Some(sz),
                fov_deg: Some(cam.hfov_deg(sz[0])),
                fov_sigma_deg: Some(0.3),
                ..Default::default()
            },
        );
        szs.insert((*vn).to_string(), sz);
    }
    let mut rng = Rng::new(3003);
    let ground_pts = [
        ("g0", [0.0, 0.0, 0.0]),
        ("g1", [12.0, 0.0, 0.0]),
        ("g2", [12.0, 8.0, 0.0]),
        ("g3", [0.0, 8.0, 0.0]),
    ];
    for (nm, p3) in &ground_pts {
        let obs: Vec<(&str, V2)> = cams
            .iter()
            .map(|(vn, cam)| {
                let q = cam.project(p3).0;
                (*vn, [q[0] + 0.15 * rng.gauss(), q[1] + 0.15 * rng.gauss()])
            })
            .collect();
        sc.points.insert((*nm).to_string(), make_pick_map(&obs, Some(0.35)));
    }
    let mut rib_names = vec![];
    for k in 0..7 {
        let u = -half + (k as f64) * (span_true / 6.0);
        let z = apex_true * (1.0 - (u / half).powi(2));
        let p3 = [anchor_xy[0] + u * cp, anchor_xy[1] + u * sp, z];
        let nm = format!("rib{k}");
        let obs: Vec<(&str, V2)> = cams
            .iter()
            .map(|(vn, cam)| {
                let q = cam.project(&p3).0;
                (*vn, [q[0] + 0.35 * rng.gauss(), q[1] + 0.35 * rng.gauss()])
            })
            .collect();
        sc.points.insert(nm.clone(), make_pick_map(&obs, Some(0.35)));
        rib_names.push(nm);
    }
    sc.level.insert(
        "ground".into(),
        LevelSpec::List(vec![
            "g0".into(),
            "g1".into(),
            "g2".into(),
            "g3".into(),
            "rib0".into(),
            "rib6".into(),
        ]),
    );
    sc.rects.push(RectSpec {
        name: Some("base_rect".into()),
        points: ["g0".into(), "g1".into(), "g2".into(), "g3".into()],
        width: json!(12.0),
        height: json!(8.0),
        orientation: Some("horizontal".into()),
        sigma: Some(0.005),
    });
    sc.curves.push(CurveSpec {
        name: Some("arch_parabola".into()),
        kind: "parabola".into(),
        points: rib_names,
        plane: None,
        sigma: Some(0.015),
    });

    let rep = solve::report(&sc, &szs, &priors, false).unwrap();
    let cv = &rep.json["curves"][0];
    let span_m = cv["spanM"].as_f64().unwrap();
    let sag_m = cv["sagM"].as_f64().unwrap();
    let apex_z = cv["apexZ"].as_f64().unwrap();
    let rad_m = cv["radiusM"].as_f64().unwrap();
    let rms_m = cv["rmsM"].as_f64().unwrap();
    let span_miss_cm = (span_m - span_true).abs() * 100.0;
    let apex_miss_cm = (apex_z - apex_true).abs() * 100.0;
    println!(
        "Test 3a parabola arch: span={span_m:.4} m (miss={span_miss_cm:.2} cm), apexZ={apex_z:.4} m (miss={apex_miss_cm:.2} cm), sag={sag_m:.4} m, R={rad_m:.3} m, rms={rms_m:.4} m"
    );
    assert_eq!(cv["kind"], json!("parabola"));
    assert!(span_miss_cm < 1.0, "parabola span miss {span_miss_cm:.2} cm >= 1 cm");
    assert!(apex_miss_cm < 1.0, "parabola apexZ miss {apex_miss_cm:.2} cm >= 1 cm");
    assert!((sag_m - apex_true).abs() < 0.015);
    assert!(rms_m < 0.02);

    let r_true = 10.0;
    let z0_true = -4.0;
    let mut sc_circ = sc.clone();
    sc_circ.curves.clear();
    let mut circ_names = vec![];
    for k in 0..7 {
        let u = -6.0 + (k as f64) * 2.0;
        let z = z0_true + (r_true * r_true - u * u).sqrt();
        let p3 = [anchor_xy[0] + u * cp, anchor_xy[1] + u * sp, z];
        let nm = format!("carc{k}");
        let obs: Vec<(&str, V2)> = cams
            .iter()
            .map(|(vn, cam)| {
                let q = cam.project(&p3).0;
                (*vn, [q[0] + 0.30 * rng.gauss(), q[1] + 0.30 * rng.gauss()])
            })
            .collect();
        sc_circ.points.insert(nm.clone(), make_pick_map(&obs, Some(0.35)));
        circ_names.push(nm);
    }
    sc_circ.curves.push(CurveSpec {
        name: Some("arch_circle".into()),
        kind: "circle".into(),
        points: circ_names,
        plane: None,
        sigma: Some(0.015),
    });
    let rep_c = solve::report(&sc_circ, &szs, &priors, false).unwrap();
    let cc = &rep_c.json["curves"][0];
    let c_span = cc["spanM"].as_f64().unwrap();
    let c_apex = cc["apexZ"].as_f64().unwrap();
    let c_rad = cc["radiusM"].as_f64().unwrap();
    println!(
        "Test 3b circular arch: span={c_span:.4} m, apexZ={c_apex:.4} m (truth=6.000 m), R={c_rad:.3} m (truth=10.000 m)"
    );
    assert_eq!(cc["kind"], json!("circle"));
    assert!((c_span - 12.0).abs() < 0.01, "circle span {c_span:.4}");
    assert!((c_apex - 6.0).abs() < 0.01, "circle apex {c_apex:.4}");
    assert!((c_rad - r_true).abs() < 0.08, "circle radius {c_rad:.4}");

    let cat_a = 10.0;
    let cat_apex = 5.5;
    let mut sc_cat = sc.clone();
    sc_cat.curves.clear();
    let mut cat_names = vec![];
    for k in 0..7 {
        let u = -6.0 + (k as f64) * 2.0;
        let z = cat_apex - cat_a * ((u / cat_a).cosh() - 1.0);
        let p3 = [anchor_xy[0] + u * cp, anchor_xy[1] + u * sp, z];
        let nm = format!("karc{k}");
        let obs: Vec<(&str, V2)> = cams
            .iter()
            .map(|(vn, cam)| {
                let q = cam.project(&p3).0;
                (*vn, [q[0] + 0.25 * rng.gauss(), q[1] + 0.25 * rng.gauss()])
            })
            .collect();
        sc_cat.points.insert(nm.clone(), make_pick_map(&obs, Some(0.35)));
        cat_names.push(nm);
    }
    sc_cat.curves.push(CurveSpec {
        name: Some("arch_catenary".into()),
        kind: "catenary".into(),
        points: cat_names,
        plane: None,
        sigma: Some(0.015),
    });
    let rep_k = solve::report(&sc_cat, &szs, &priors, false).unwrap();
    let ck = &rep_k.json["curves"][0];
    let k_span = ck["spanM"].as_f64().unwrap();
    let k_apex = ck["apexZ"].as_f64().unwrap();
    let k_rad = ck["radiusM"].as_f64().unwrap();
    println!(
        "Test 3c catenary arch: span={k_span:.4} m, apexZ={k_apex:.4} m (truth={cat_apex:.3} m), R={k_rad:.3} m (truth={cat_a:.3} m)"
    );
    assert_eq!(ck["kind"], json!("catenary"));
    assert!((k_span - 12.0).abs() < 0.01, "catenary span {k_span:.4}");
    assert!((k_apex - cat_apex).abs() < 0.01, "catenary apex {k_apex:.4}");
    assert!((k_rad - cat_a).abs() < 0.25, "catenary radius {k_rad:.4}");
}

#[test]
fn periodic_11_bay_lattice_recovers_pitch_and_error() {
    let priors = Priors::load(&[]).unwrap();
    let sz = [1920.0, 1080.0];
    let f = focal_from_fov(sz[0], 52.0);
    let cam_a = Camera::look_at([-10.0, -24.0, 9.0], [15.0, 4.0, 2.0], f, sz[0] / 2.0, sz[1] / 2.0);
    let cam_b = Camera::look_at([42.0, -22.0, 11.0], [15.0, 4.0, 2.0], f, sz[0] / 2.0, sz[1] / 2.0);
    let cams = [("a", cam_a), ("b", cam_b)];

    let pitch_true = 2.750;
    let mut sc = Scene {
        version: Some(1),
        click_px: Some(0.4),
        robust: Some("none".into()),
        origin: Some("g0".into()),
        datum: Some("ground".into()),
        x_axis: Some("g1".into()),
        ..Default::default()
    };
    let mut szs = IndexMap::new();
    for (vn, cam) in &cams {
        sc.views.insert(
            (*vn).to_string(),
            ViewSpec {
                size: Some(sz),
                fov_deg: Some(cam.hfov_deg(sz[0])),
                fov_sigma_deg: Some(0.3),
                ..Default::default()
            },
        );
        szs.insert((*vn).to_string(), sz);
    }
    let mut rng = Rng::new(4004);
    let ground_pts = [
        ("g0", [0.0, 0.0, 0.0]),
        ("g1", [12.0, 0.0, 0.0]),
        ("g2", [12.0, 6.0, 0.0]),
        ("g3", [0.0, 6.0, 0.0]),
    ];
    for (nm, p3) in &ground_pts {
        let obs: Vec<(&str, V2)> = cams
            .iter()
            .map(|(vn, cam)| {
                let q = cam.project(p3).0;
                (*vn, [q[0] + 0.15 * rng.gauss(), q[1] + 0.15 * rng.gauss()])
            })
            .collect();
        sc.points.insert((*nm).to_string(), make_pick_map(&obs, Some(0.4)));
    }
    let mut col_names = vec![];
    for k in 0..12 {
        let p3 = [1.0 + k as f64 * pitch_true, 8.0, 3.5];
        let nm = format!("col{k}");
        let obs: Vec<(&str, V2)> = cams
            .iter()
            .map(|(vn, cam)| {
                let q = cam.project(&p3).0;
                (*vn, [q[0] + 0.4 * rng.gauss(), q[1] + 0.4 * rng.gauss()])
            })
            .collect();
        sc.points.insert(nm.clone(), make_pick_map(&obs, Some(0.4)));
        col_names.push(nm);
    }
    sc.level
        .insert("ground".into(), LevelSpec::List(vec!["g0".into(), "g1".into(), "g2".into(), "g3".into()]));
    sc.rects.push(RectSpec {
        name: Some("scale_pad".into()),
        points: ["g0".into(), "g1".into(), "g2".into(), "g3".into()],
        width: json!(12.0),
        height: json!(6.0),
        orientation: Some("horizontal".into()),
        sigma: Some(0.005),
    });
    sc.bays.push(BaySpec {
        name: Some("rack_11bay".into()),
        points: col_names,
        indices: None,
        pitch: None,
        sigma: Some(0.02),
    });

    let rep = solve::report(&sc, &szs, &priors, false).unwrap();
    let bay = &rep.json["bays"][0];
    let pitch_m = bay["pitchM"].as_f64().unwrap();
    let pitch_err = bay["pitchErrorM"].as_f64().unwrap();
    let total_span = bay["totalSpanM"].as_f64().unwrap();
    let rms_m = bay["rmsM"].as_f64().unwrap();
    let miss_mm = (pitch_m - pitch_true).abs() * 1000.0;
    println!(
        "Test 4 11-bay lattice: pitch={pitch_m:.4} +- {pitch_err:.4} m (miss={miss_mm:.2} mm), totalSpan={total_span:.3} m, rms={rms_m:.4} m"
    );
    assert_eq!(bay["count"], json!(12));
    assert!(miss_mm < 5.0, "bay pitch miss {miss_mm:.2} mm >= 5 mm");
    assert!(pitch_err.is_finite() && pitch_err > 1e-5 && pitch_err < 0.015, "pitchErrorM {pitch_err}");
    assert!((total_span - 11.0 * pitch_true).abs() < 0.06);
}

#[test]
fn vertical_cylinder_limbs_recover_diameter_and_range() {
    let priors = Priors::load(&[]).unwrap();
    let sz = [1920.0, 1080.0];
    let f = focal_from_fov(sz[0], 48.0);
    let cyl_cx = 10.0;
    let cyl_cy = 12.0;
    let diam_true = 9.00;
    let rad_true = diam_true / 2.0;

    let cam_a = Camera::look_at([-18.0, -24.0, 18.0], [cyl_cx, cyl_cy, 12.0], f, sz[0] / 2.0, sz[1] / 2.0);
    let cam_b = Camera::look_at([38.0, -20.0, 20.0], [cyl_cx, cyl_cy, 12.0], f, sz[0] / 2.0, sz[1] / 2.0);
    let true_range_a = (cyl_cx - cam_a.center()[0]).hypot(cyl_cy - cam_a.center()[1]);

    let limb_a_exact = cylinder_true_limbs(&cam_a, cyl_cx, cyl_cy, rad_true, 2.0, 28.0);
    let exact_res = sight::problem::eval_cylinder_limb(
        &cam_a,
        cyl_cx,
        cyl_cy,
        rad_true,
        &sight::problem::CylLimb { v: 0, left: limb_a_exact[0], right: limb_a_exact[1] },
        false,
        1.0,
    );
    assert!(exact_res.iter().all(|e| e.abs() < 1e-10), "exact limb residual {:?}", exact_res);

    let ref_pts = [
        ("g0", [0.0, 0.0, 0.0]),
        ("g1", [18.0, 0.0, 0.0]),
        ("g2", [18.0, 14.0, 0.0]),
        ("g3", [0.0, 14.0, 0.0]),
        ("m0", [0.0, 0.0, 14.0]),
        ("m1", [18.0, 0.0, 14.0]),
        ("hull_base", [cyl_cx, cyl_cy, 0.0]),
    ];

    {
        let mut sc = Scene {
            version: Some(1),
            click_px: Some(0.3),
            robust: Some("none".into()),
            origin: Some("g0".into()),
            datum: Some("ground".into()),
            x_axis: Some("g1".into()),
            ..Default::default()
        };
        let cams = [("a", cam_a), ("b", cam_b)];
        let mut szs = IndexMap::new();
        for (vn, cam) in &cams {
            sc.views.insert(
                (*vn).to_string(),
                ViewSpec {
                    size: Some(sz),
                    fov_deg: Some(cam.hfov_deg(sz[0])),
                    fov_sigma_deg: Some(0.2),
                    ..Default::default()
                },
            );
            szs.insert((*vn).to_string(), sz);
        }
        let mut rng = Rng::new(5005);
        for (nm, p3) in &ref_pts {
            let obs: Vec<(&str, V2)> = cams
                .iter()
                .map(|(vn, cam)| {
                    let q = cam.project(p3).0;
                    (*vn, [q[0] + 0.15 * rng.gauss(), q[1] + 0.15 * rng.gauss()])
                })
                .collect();
            sc.points.insert((*nm).to_string(), make_pick_map(&obs, Some(0.3)));
        }
        sc.level.insert(
            "ground".into(),
            LevelSpec::List(vec!["g0".into(), "g1".into(), "g2".into(), "g3".into(), "hull_base".into()]),
        );
        sc.rects.push(RectSpec {
            name: Some("pad".into()),
            points: ["g0".into(), "g1".into(), "g2".into(), "g3".into()],
            width: json!(18.0),
            height: json!(14.0),
            orientation: Some("horizontal".into()),
            sigma: Some(0.005),
        });
        sc.rects.push(RectSpec {
            name: Some("front_frame".into()),
            points: ["g0".into(), "g1".into(), "m1".into(), "m0".into()],
            width: json!(18.0),
            height: json!(14.0),
            orientation: Some("vertical".into()),
            sigma: Some(0.005),
        });
        let mut limbs = IndexMap::new();
        for (vn, cam) in &cams {
            let mut e = cylinder_true_limbs(cam, cyl_cx, cyl_cy, rad_true, 2.0, 28.0);
            for side in &mut e {
                for pt in side {
                    pt[0] += 0.15 * rng.gauss();
                    pt[1] += 0.15 * rng.gauss();
                }
            }
            limbs.insert((*vn).to_string(), e);
        }
        sc.cylinders.insert(
            "booster".into(),
            CylinderSpec { limbs, diameter: None, sigma: None, axis_point: None, ..Default::default() },
        );
        sc.measures.push(MeasureSpec {
            name: Some("hull_diam".into()),
            kind: "diameter".into(),
            a: "booster".into(),
            b: None,
            c: None,
            truth: Some(diam_true),
        });

        let rep = solve::report(&sc, &szs, &priors, false).unwrap();
        let d_val = rep.json["measures"][0]["value"].as_f64().unwrap();
        let d_err = rep.json["measures"][0]["errorM"].as_f64().unwrap();
        let rel_pct = (d_val - diam_true).abs() / diam_true * 100.0;
        let cyl = &rep.json["cylinders"][0];
        let range_a = cyl["rangeM"]["a"].as_f64().unwrap();
        let range_pct = (range_a - true_range_a).abs() / true_range_a * 100.0;
        let rms_px = cyl["rmsPx"].as_f64().unwrap();
        println!(
            "Test 5a cylinder diameter recovery: D={d_val:.4} +- {d_err:.4} m (rel={rel_pct:.3}%), range_a={range_a:.3} m (truth={true_range_a:.3} m, rel={range_pct:.3}%), rmsPx={rms_px:.3}"
        );
        assert!(rel_pct < 0.5, "diameter rel err {rel_pct:.3}% >= 0.5%");
        assert!(range_pct < 0.5, "range rel err {range_pct:.3}% >= 0.5%");
        assert!(d_err.is_finite() && d_err > 0.0);
    }

    {
        let mut sc = Scene {
            version: Some(1),
            click_px: Some(0.3),
            robust: Some("none".into()),
            origin: Some("g0".into()),
            datum: Some("ground".into()),
            x_axis: Some("g1".into()),
            ..Default::default()
        };
        let cams = [("a", cam_a), ("b", cam_b)];
        let mut szs = IndexMap::new();
        for (vn, cam) in &cams {
            sc.views.insert(
                (*vn).to_string(),
                ViewSpec {
                    size: Some(sz),
                    fov_deg: Some(cam.hfov_deg(sz[0])),
                    fov_sigma_deg: Some(0.15),
                    ..Default::default()
                },
            );
            szs.insert((*vn).to_string(), sz);
        }
        for (nm, p3) in &ref_pts {
            let obs: Vec<(&str, V2)> = cams.iter().map(|(vn, cam)| (*vn, cam.project(p3).0)).collect();
            sc.points.insert((*nm).to_string(), make_pick_map(&obs, Some(0.3)));
        }
        sc.level.insert(
            "ground".into(),
            LevelSpec::List(vec!["g0".into(), "g1".into(), "g2".into(), "g3".into(), "hull_base".into()]),
        );
        sc.vertical.push(VerticalSpec::Pair(["g0".into(), "m0".into()]));
        sc.vertical.push(VerticalSpec::Pair(["g1".into(), "m1".into()]));
        let mut limbs = IndexMap::new();
        for (vn, cam) in &cams {
            limbs.insert((*vn).to_string(), cylinder_true_limbs(cam, cyl_cx, cyl_cy, rad_true, 2.0, 28.0));
        }
        sc.cylinders.insert(
            "booster".into(),
            CylinderSpec {
                limbs,
                diameter: Some(json!(diam_true)),
                sigma: Some(0.01),
                axis_point: Some("hull_base".into()),
                ..Default::default()
            },
        );
        sc.measures.push(MeasureSpec {
            name: Some("pad_width".into()),
            kind: "distance".into(),
            a: "g0".into(),
            b: Some("g1".into()),
            c: None,
            truth: Some(18.0),
        });

        let rep = solve::report(&sc, &szs, &priors, false).unwrap();
        let w_val = rep.json["measures"][0]["value"].as_f64().unwrap();
        let w_pct = (w_val - 18.0).abs() / 18.0 * 100.0;
        let range_a = rep.json["cylinders"][0]["rangeM"]["a"].as_f64().unwrap();
        let range_pct = (range_a - true_range_a).abs() / true_range_a * 100.0;
        println!(
            "Test 5b cylinder-only scale & range lock: pad_width={w_val:.4} m (rel={w_pct:.3}%), range_a={range_a:.3} m (truth={true_range_a:.3} m, rel={range_pct:.3}%)"
        );
        assert!(w_pct < 0.5, "pad width rel err {w_pct:.3}% >= 0.5%");
        assert!(range_pct < 0.5, "cylinder range rel err {range_pct:.3}% >= 0.5%");
    }

    {
        let mut sc = Scene {
            version: Some(1),
            click_px: Some(0.3),
            robust: Some("none".into()),
            origin: Some("g0".into()),
            datum: Some("ground".into()),
            x_axis: Some("g1".into()),
            ..Default::default()
        };
        sc.views.insert(
            "single".into(),
            ViewSpec {
                size: Some(sz),
                fov_deg: Some(cam_a.hfov_deg(sz[0])),
                fov_sigma_deg: Some(0.1),
                tilt_deg: Some(cam_a.tilt_from_nadir_deg()),
                tilt_sigma_deg: Some(0.1),
                ..Default::default()
            },
        );
        let szs = IndexMap::from([("single".into(), sz)]);
        for (nm, p3) in
            [("g0", [0.0, 0.0, 0.0]), ("g1", [18.0, 0.0, 0.0]), ("hull_base", [cyl_cx, cyl_cy, 0.0])]
        {
            sc.points.insert(nm.into(), make_pick_map(&[("single", cam_a.project(&p3).0)], Some(0.3)));
        }
        sc.level.insert("ground".into(), LevelSpec::List(vec!["g0".into(), "g1".into(), "hull_base".into()]));
        let limbs = IndexMap::from([(
            "single".into(),
            cylinder_true_limbs(&cam_a, cyl_cx, cyl_cy, rad_true, 2.0, 28.0),
        )]);
        sc.cylinders.insert(
            "booster".into(),
            CylinderSpec {
                limbs,
                diameter: Some(json!(diam_true)),
                sigma: Some(0.01),
                axis_point: Some("hull_base".into()),
                ..Default::default()
            },
        );
        sc.measures.push(MeasureSpec {
            name: Some("span".into()),
            kind: "distance".into(),
            a: "g0".into(),
            b: Some("g1".into()),
            c: None,
            truth: Some(18.0),
        });

        let rep = solve::report(&sc, &szs, &priors, false).unwrap();
        let span_val = rep.json["measures"][0]["value"].as_f64().unwrap();
        let range_val = rep.json["cylinders"][0]["rangeM"]["single"].as_f64().unwrap();
        let span_pct = (span_val - 18.0).abs() / 18.0 * 100.0;
        let range_pct = (range_val - true_range_a).abs() / true_range_a * 100.0;
        println!("Test 5c single-view cylinder range/scale lock: span={span_val:.4} m (rel={span_pct:.3}%), range={range_val:.3} m (rel={range_pct:.3}%)");
        assert!(span_pct < 0.5, "single-view span rel err {span_pct:.3}% >= 0.5%");
        assert!(range_pct < 0.5, "single-view range rel err {range_pct:.3}% >= 0.5%");
    }
}

#[test]
fn floating_circle_warning_names_center_ref_and_clears_when_leveled() {
    let priors = Priors::load(&[]).unwrap();
    let sz = [1920.0, 1080.0];
    let f = focal_from_fov(sz[0], 50.0);
    let cam = Camera::look_at([-10.0, -14.0, 8.0], [3.0, 3.0, 0.5], f, sz[0] / 2.0, sz[1] / 2.0);

    let mut sc =
        Scene { version: Some(1), click_px: Some(0.4), robust: Some("none".into()), ..Default::default() };
    sc.views.insert(
        "a".into(),
        ViewSpec {
            size: Some(sz),
            fov_deg: Some(cam.hfov_deg(sz[0])),
            fov_sigma_deg: Some(0.5),
            ..Default::default()
        },
    );
    let szs = IndexMap::from([("a".into(), sz)]);
    for (nm, p3) in
        [("g0", [0.0, 0.0, 0.0]), ("g1", [6.0, 0.0, 0.0]), ("g2", [6.0, 4.0, 0.0]), ("g3", [0.0, 4.0, 0.0])]
    {
        sc.points.insert(nm.into(), make_pick_map(&[("a", cam.project(&p3).0)], Some(0.4)));
    }
    let mut rim = vec![];
    for k in 0..12 {
        let t = k as f64 / 12.0 * TAU;
        let p3 = [3.0 + 1.5 * t.cos(), 7.0 + 1.5 * t.sin(), 0.0];
        rim.push(cam.project(&p3).0);
    }
    sc.circles.insert(
        "tank".into(),
        CircleSpec {
            rim: IndexMap::from([("a".into(), rim)]),
            diameter: Some(json!(3.0)),
            sigma: Some(0.02),
            orientation: None,
        },
    );
    sc.level
        .insert("ground".into(), LevelSpec::List(vec!["g0".into(), "g1".into(), "g2".into(), "g3".into()]));
    sc.rects.push(RectSpec {
        name: Some("pad".into()),
        points: ["g0".into(), "g1".into(), "g2".into(), "g3".into()],
        width: json!(6.0),
        height: json!(4.0),
        orientation: Some("horizontal".into()),
        sigma: Some(0.01),
    });

    let rep_float = solve::report(&sc, &szs, &priors, false).unwrap();
    let warns_float: Vec<String> = rep_float.json["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    assert!(
        warns_float.iter().any(|w| w.contains("tank.center") && w.contains("level group")),
        "expected floating-circle warning naming tank.center, got: {:?}",
        warns_float
    );

    sc.level.get_mut("ground").unwrap().points_mut().push("tank.center".into());
    let rep_tied = solve::report(&sc, &szs, &priors, false).unwrap();
    let warns_tied: Vec<String> = rep_tied.json["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    assert!(
        !warns_tied.iter().any(|w| w.contains("circle \"tank\" is tied to nothing")),
        "floating-circle warning should clear after adding tank.center to level, got: {:?}",
        warns_tied
    );
    println!("Test 6 floating circle warning: verified explicit tank.center hint and clean clearance");
}

#[test]
fn new_constraints_jacobian_matches_central_finite_differences() {
    let priors = Priors::load(&[]).unwrap();
    let sz = [1920.0, 1080.0];
    let f = focal_from_fov(sz[0], 52.0);
    let cam_a = Camera::look_at([-14.0, -18.0, 9.0], [5.0, 4.0, 3.0], f, sz[0] / 2.0, sz[1] / 2.0);
    let cam_b = Camera::look_at([22.0, -15.0, 11.0], [5.0, 4.0, 3.0], f, sz[0] / 2.0, sz[1] / 2.0);
    let cams = [("a", cam_a), ("b", cam_b)];

    let mut pts3: Vec<(String, V3)> = vec![
        ("g0".into(), [0.0, 0.0, 0.0]),
        ("g1".into(), [8.0, 0.0, 0.0]),
        ("g2".into(), [8.0, 6.0, 0.0]),
        ("g3".into(), [0.0, 6.0, 0.0]),
        ("top1".into(), [2.0, 2.0, 6.0]),
        ("tip1".into(), [6.0, 5.0, 0.0]),
        ("top2".into(), [4.0, 1.0, 4.5]),
        ("tip2".into(), [7.0, 3.25, 0.0]),
        ("ax0".into(), [10.0, 8.0, 0.0]),
    ];
    let mut par_names = vec![];
    let mut cir_names = vec![];
    let mut cat_names = vec![];
    let mut bay_names = vec![];
    for k in 0..5 {
        let u = -4.0 + k as f64 * 2.0;
        let pn = format!("par{k}");
        pts3.push((pn.clone(), [4.0 + u, 5.0, 3.5 - 0.15 * u * u]));
        par_names.push(pn);
        let cn = format!("cir{k}");
        pts3.push((cn.clone(), [4.0 + u, 7.0, -2.0 + (36.0 - u * u).sqrt()]));
        cir_names.push(cn);
        let kn = format!("cat{k}");
        pts3.push((kn.clone(), [4.0 + u, 9.0, 5.0 - 6.0 * ((u / 6.0).cosh() - 1.0)]));
        cat_names.push(kn);
        let bn = format!("bay{k}");
        pts3.push((bn.clone(), [1.0 + k as f64 * 2.2, 3.0, 2.0 + 0.1 * k as f64]));
        bay_names.push(bn);
    }

    let mut sc =
        Scene { version: Some(1), click_px: Some(0.5), robust: Some("none".into()), ..Default::default() };
    let mut szs = IndexMap::new();
    for (vn, cam) in &cams {
        sc.views.insert(
            (*vn).to_string(),
            ViewSpec {
                size: Some(sz),
                fov_deg: Some(cam.hfov_deg(sz[0])),
                fov_sigma_deg: Some(1.0),
                k1: Some(json!("auto")),
                ..Default::default()
            },
        );
        szs.insert((*vn).to_string(), sz);
    }
    for (nm, p3) in &pts3 {
        let obs: Vec<(&str, V2)> = cams.iter().map(|(vn, cam)| (*vn, cam.project(p3).0)).collect();
        sc.points.insert(nm.clone(), make_pick_map(&obs, Some(0.5)));
    }
    sc.level.insert(
        "ground".into(),
        LevelSpec::List(vec!["g0".into(), "g1".into(), "g2".into(), "g3".into(), "occ0".into()]),
    );
    sc.vertical.push(VerticalSpec::Pair(["occ0".into(), "top1".into()]));
    sc.bars.push(BarSpec {
        name: Some("scale".into()),
        a: "g0".into(),
        b: "g1".into(),
        length: json!(8.0),
        sigma: Some(0.01),
    });
    sc.shadows.push(ShadowSpec {
        top: "top1".into(),
        tip: "tip1".into(),
        view: "a".into(),
        sigma_deg: Some(0.5),
        group: Some("g1".into()),
    });
    sc.shadows.push(ShadowSpec {
        top: "top2".into(),
        tip: "tip2".into(),
        view: "b".into(),
        sigma_deg: Some(0.5),
        group: Some("g1".into()),
    });
    sc.curves.push(CurveSpec {
        name: Some("par".into()),
        kind: "parabola".into(),
        points: par_names,
        plane: None,
        sigma: Some(0.03),
    });
    sc.curves.push(CurveSpec {
        name: Some("cir".into()),
        kind: "circle".into(),
        points: cir_names,
        plane: Some(["g0".into(), "g0".into(), "g1".into()]),
        sigma: Some(0.03),
    });
    sc.curves.push(CurveSpec {
        name: Some("cat".into()),
        kind: "catenary".into(),
        points: cat_names,
        plane: None,
        sigma: Some(0.03),
    });
    sc.bays.push(BaySpec {
        name: Some("rack".into()),
        points: bay_names,
        indices: Some(vec![0.0, 1.0, 2.5, 4.0, 5.0]),
        pitch: Some(json!(2.2)),
        sigma: Some(0.03),
    });
    let mut limbs_free = IndexMap::new();
    let mut limbs_tied = IndexMap::new();
    for (vn, cam) in &cams {
        limbs_free.insert((*vn).to_string(), cylinder_true_limbs(cam, 12.0, 2.0, 2.5, 0.5, 10.0));
        limbs_tied.insert((*vn).to_string(), cylinder_true_limbs(cam, 10.0, 8.0, 1.8, 0.5, 10.0));
    }
    sc.cylinders.insert(
        "cyl_free".into(),
        CylinderSpec {
            limbs: limbs_free,
            diameter: Some(json!(5.0)),
            sigma: Some(0.02),
            axis_point: None,
            ..Default::default()
        },
    );
    sc.cylinders.insert(
        "cyl_tied".into(),
        CylinderSpec {
            limbs: limbs_tied,
            diameter: Some(json!(3.6)),
            sigma: Some(0.02),
            axis_point: Some("ax0".into()),
            ..Default::default()
        },
    );

    let xy = sc.point_pixel("g0", "a").unwrap();
    sc.points["g0"]["a"] = json!({ "xy": xy, "normal": [0.6, 0.8], "sigmaNormalPx": 0.04 });
    let c = Compiled::new(&sc, &szs, &priors).unwrap();
    let edge = c.obs.iter().find(|o| o.r == c.ref_index["g0"] && o.v == 0).unwrap();
    let other = c.obs.iter().find(|o| o.r == c.ref_index["g0"] && o.v == 1).unwrap();
    assert!((edge.whiten([0.6, 0.8])[0] - 25.0).abs() < 1e-10);
    assert!((edge.whiten([-0.8, 0.6])[1] - 2.0).abs() < 1e-10);
    assert_eq!(other.whiten([1.0, 1.0]), [2.0, 2.0]);
    let mut x_init = vec![[0.0; 3]; c.n()];
    for (nm, p3) in &pts3 {
        x_init[c.ref_index[nm]] = *p3;
    }
    x_init[c.ref_index["occ0"]] = [2.0, 2.0, 0.0];
    let st = sight::problem::Start {
        wps: vec![],
        x: x_init,
        radii: vec![],
        orphans: Default::default(),
        loose: Default::default(),
        notes: vec![],
        ranges: None,
        cams: Some(vec![cam_a, cam_b]),
    };
    let prob = Problem::build(&c, &st, None);
    let mut p = prob.start.clone();
    let mut rng = Rng::new(9009);
    for (i, v) in p.iter_mut().enumerate() {
        if i < prob.xo && i % 7 < 3 {
            *v += 0.02 * rng.gauss();
        } else {
            *v += 0.008 * rng.gauss();
        }
    }
    let (rows, labels, _) = prob.linearize_sparse(&c, &p, true);
    let r_ref = prob.residuals(&c, &p, None);
    assert_eq!(rows.len(), r_ref.len());
    for (i, (row, &rv)) in rows.iter().zip(&r_ref).enumerate() {
        assert!(
            (row.res - rv).abs() < 1e-8,
            "row {i} ({:?} {}): {} vs {}",
            labels[i].class,
            labels[i].item,
            row.res,
            rv
        );
    }
    let mut max_err = 0.0f64;
    let mut worst = String::new();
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
                worst = format!(
                    "row {i} ({:?} {}) col {k} ({}): ana={ana_d:.8} num={num_d:.8}",
                    labels[i].class,
                    labels[i].item,
                    prob.param_label(&c, k)
                );
            }
        }
    }
    println!(
        "New constraint graph Jacobian max rel diff across {}x{}: {max_err:.3e} ({worst})",
        rows.len(),
        prob.p
    );
    assert!(max_err < 1e-5, "Jacobian mismatch: {max_err:.3e} at {worst}");
}
