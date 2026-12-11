use sight::edge_pair::{
    edge_pair_from_bar, fit_edge_pair, measure_cylinder_limbs, solve_vertical_cylinder_from_camera,
    solve_vertical_cylinder_from_edge_pair, solve_vertical_cylinder_limbs,
    solve_vertical_cylinder_limbs_from_camera, CylinderConstraint, EdgePairQuery, EdgePolarity,
};
use sight::geom::{Camera, Rng, V3};
use sight::image::Img;
use sight::snap::{snap_edge_pair, snap_with_mode, SnapMode};

fn render_rotated_twin_rails(
    w: usize,
    h: usize,
    center: [f64; 2],
    angle_deg: f64,
    gauge_px: f64,
    rail_width_px: f64,
    length_px: f64,
    noise_sigma: f64,
    seed: u64,
) -> Img {
    let mut rng = Rng::new(seed);
    let ang = angle_deg.to_radians();
    let t = [ang.cos(), ang.sin()];
    let n = [-t[1], t[0]];
    let half_sep = 0.5 * gauge_px;
    let half_rw = 0.5 * rail_width_px;
    let half_len = 0.5 * length_px;
    let ss = 8usize;
    let mut img = Img::new(w, h, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            let mut hits = 0usize;
            for sy in 0..ss {
                for sx in 0..ss {
                    let px = x as f64 - 0.5 + (sx as f64 + 0.5) / ss as f64;
                    let py = y as f64 - 0.5 + (sy as f64 + 0.5) / ss as f64;
                    let dx = px - center[0];
                    let dy = py - center[1];
                    let u = dx * t[0] + dy * t[1];
                    let v = dx * n[0] + dy * n[1];
                    if u.abs() <= half_len
                        && ((v + half_sep).abs() <= half_rw || (v - half_sep).abs() <= half_rw)
                    {
                        hits += 1;
                    }
                }
            }
            let frac = hits as f64 / (ss * ss) as f64;
            let val = (52.0 + 165.0 * frac + noise_sigma * rng.gauss()).round().clamp(0.0, 255.0) as u8;
            img.set(x as i64, y as i64, [val, val, val]);
        }
    }
    img
}

fn render_rotated_bar(
    w: usize,
    h: usize,
    center: [f64; 2],
    angle_deg: f64,
    width_px: f64,
    length_px: f64,
    noise_sigma: f64,
    seed: u64,
) -> Img {
    let mut rng = Rng::new(seed);
    let ang = angle_deg.to_radians();
    let t = [ang.cos(), ang.sin()];
    let n = [-t[1], t[0]];
    let half_w = 0.5 * width_px;
    let half_len = 0.5 * length_px;
    let ss = 8usize;
    let mut img = Img::new(w, h, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            let mut hits = 0usize;
            for sy in 0..ss {
                for sx in 0..ss {
                    let px = x as f64 - 0.5 + (sx as f64 + 0.5) / ss as f64;
                    let py = y as f64 - 0.5 + (sy as f64 + 0.5) / ss as f64;
                    let dx = px - center[0];
                    let dy = py - center[1];
                    let u = dx * t[0] + dy * t[1];
                    let v = dx * n[0] + dy * n[1];
                    if u.abs() <= half_len && v.abs() <= half_w {
                        hits += 1;
                    }
                }
            }
            let frac = hits as f64 / (ss * ss) as f64;
            let val = (42.0 + 175.0 * frac + noise_sigma * rng.gauss()).round().clamp(0.0, 255.0) as u8;
            img.set(x as i64, y as i64, [val, val, val]);
        }
    }
    img
}

fn render_vertical_cylinder(
    w: usize,
    h: usize,
    cam: &Camera,
    axis_xy: [f64; 2],
    radius_m: f64,
    z_min: f64,
    z_max: f64,
    noise_sigma: f64,
    seed: u64,
) -> Img {
    let mut rng = Rng::new(seed);
    let eye = cam.center();
    let ox = eye[0] - axis_xy[0];
    let oy = eye[1] - axis_xy[1];
    let c_term = ox * ox + oy * oy - radius_m * radius_m;
    let eval_pt = |px: f64, py: f64| -> (bool, f64) {
        let d = cam.ray(&[px, py]);
        let a = d[0] * d[0] + d[1] * d[1];
        let b = 2.0 * (ox * d[0] + oy * d[1]);
        let disc = b * b - 4.0 * a * c_term;
        if disc >= 0.0 && a > 1e-12 {
            let t = (-b - disc.sqrt()) / (2.0 * a);
            if t > 0.0 {
                let z = eye[2] + t * d[2];
                if z >= z_min && z <= z_max {
                    let hx = eye[0] + t * d[0] - axis_xy[0];
                    let hy = eye[1] + t * d[1] - axis_xy[1];
                    let nx = hx / radius_m;
                    let ny = hy / radius_m;
                    let ndotl = (nx * 0.35 - ny * 0.936).clamp(0.0, 1.0);
                    return (true, 188.0 + 24.0 * ndotl);
                }
            }
        }
        (false, 48.0)
    };
    let mut img = Img::new(w, h, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            let mut hit_cnt = 0usize;
            for cy in [-0.55, 0.55] {
                for cx in [-0.55, 0.55] {
                    if eval_pt(x as f64 + cx, y as f64 + cy).0 {
                        hit_cnt += 1;
                    }
                }
            }
            let mean = if hit_cnt == 0 {
                48.0
            } else if hit_cnt == 4 {
                eval_pt(x as f64, y as f64).1
            } else {
                let ss_x = 128usize;
                let ss_y = 4usize;
                let mut acc = 0.0;
                for sy in 0..ss_y {
                    let py = y as f64 - 0.5 + (sy as f64 + 0.5) / ss_y as f64;
                    for sx in 0..ss_x {
                        let px = x as f64 - 0.5 + (sx as f64 + 0.5) / ss_x as f64;
                        acc += eval_pt(px, py).1;
                    }
                }
                acc / (ss_x * ss_y) as f64
            };
            let val = (mean + noise_sigma * rng.gauss()).round().clamp(0.0, 255.0) as u8;
            img.set(x as i64, y as i64, [val, val, val]);
        }
    }
    img
}

fn project_cylinder_limbs(cam: &Camera, axis_xy: [f64; 2], radius_m: f64, z: f64) -> ([f64; 2], [f64; 2]) {
    let eye = cam.center();
    let dx = axis_xy[0] - eye[0];
    let dy = axis_xy[1] - eye[1];
    let dist = dx.hypot(dy);
    let er = [dx / dist, dy / dist];
    let eh = [er[1], -er[0]];
    let sin_th = radius_m / dist;
    let cos_th = (1.0 - sin_th * sin_th).sqrt();
    let pl: V3 = [
        axis_xy[0] - radius_m * sin_th * er[0] - radius_m * cos_th * eh[0],
        axis_xy[1] - radius_m * sin_th * er[1] - radius_m * cos_th * eh[1],
        z,
    ];
    let pr: V3 = [
        axis_xy[0] - radius_m * sin_th * er[0] + radius_m * cos_th * eh[0],
        axis_xy[1] - radius_m * sin_th * er[1] + radius_m * cos_th * eh[1],
        z,
    ];
    let (ql, _) = cam.project(&pl);
    let (qr, _) = cam.project(&pr);
    if ql[0] <= qr[0] { (ql, qr) } else { (qr, ql) }
}

#[test]
fn rotated_twin_rail_sub_003_px_and_calibrated_sigma() {
    let true_sep = 14.84;
    let angle_deg = 23.7;
    let length_px = 220.0;
    let center = [180.0, 140.0];
    let img = render_rotated_twin_rails(360, 280, center, angle_deg, true_sep, 2.4, length_px, 6.0, 42);
    let ang = angle_deg.to_radians();
    let t = [ang.cos(), ang.sin()];
    let n = [-t[1], t[0]];
    let p0_rough = [
        center[0] - (0.5 * true_sep + 1.35) * n[0] + 0.4 * t[0],
        center[1] - (0.5 * true_sep + 1.35) * n[1] + 0.4 * t[1],
    ];
    let p1_rough = [
        center[0] + (0.5 * true_sep - 1.15) * n[0] - 0.3 * t[0],
        center[1] + (0.5 * true_sep - 1.15) * n[1] - 0.3 * t[1],
    ];
    let fit = edge_pair_from_bar(&img, p0_rough, p1_rough, 200.0, 4.5, EdgePolarity::Same).unwrap();
    let err = (fit.separation_px - true_sep).abs();
    println!(
        "twin_rail: true={true_sep:.4} fit={:.4} err={err:.4} px sigma={:.4} px z={:.2} rms={:.4} px pol={:?}",
        fit.separation_px,
        fit.sigma_px,
        err / fit.sigma_px,
        fit.rms_px,
        fit.polarity
    );
    assert_eq!(fit.polarity, EdgePolarity::Same);
    assert!(err < 0.03, "twin rail error {err:.4} px >= 0.03 px");
    assert!(fit.sigma_px < 0.05, "twin rail sigma {:.4} px >= 0.05 px", fit.sigma_px);
    assert!(err <= 3.0 * fit.sigma_px, "uncalibrated sigma: err={err:.4} > 3*sigma={:.4}", 3.0 * fit.sigma_px);

    let q_auto = EdgePairQuery::from_centerline(
        [center[0] - 95.0 * t[0], center[1] - 95.0 * t[1]],
        [center[0] + 95.0 * t[0], center[1] + 95.0 * t[1]],
        0.5 * true_sep,
        4.5,
        180,
        EdgePolarity::Auto,
    );
    let fit_auto = fit_edge_pair(&img, &q_auto).unwrap();
    let err_auto = (fit_auto.separation_px - true_sep).abs();
    assert!(err_auto < 0.03, "twin rail auto error {err_auto:.4} px >= 0.03 px");
}

#[test]
fn opposite_polarity_bright_bar_sub_003_px() {
    let true_w = 18.6;
    let angle_deg = -37.0;
    let center = [170.0, 160.0];
    let img = render_rotated_bar(340, 320, center, angle_deg, true_w, 210.0, 5.0, 108);
    let ang = angle_deg.to_radians();
    let t = [ang.cos(), ang.sin()];
    let n = [-t[1], t[0]];
    let p0 = [
        center[0] - (0.5 * true_w - 1.4) * n[0],
        center[1] - (0.5 * true_w - 1.4) * n[1],
    ];
    let p1 = [
        center[0] + (0.5 * true_w + 1.2) * n[0],
        center[1] + (0.5 * true_w + 1.2) * n[1],
    ];
    let fit = edge_pair_from_bar(&img, p0, p1, 180.0, 5.0, EdgePolarity::Auto).unwrap();
    let err = (fit.separation_px - true_w).abs();
    println!(
        "bright_bar: true={true_w:.4} fit={:.4} err={err:.4} px sigma={:.4} px z={:.2} rms={:.4} px pol={:?}",
        fit.separation_px,
        fit.sigma_px,
        err / fit.sigma_px,
        fit.rms_px,
        fit.polarity
    );
    assert_eq!(fit.polarity, EdgePolarity::Opposite);
    assert!(err < 0.03, "bright bar error {err:.4} px >= 0.03 px");
    assert!(fit.sigma_px < 0.05, "bright bar sigma {:.4} px >= 0.05 px", fit.sigma_px);
    assert!(err <= 3.0 * fit.sigma_px, "bright bar err={err:.4} > 3*sigma={:.4}", 3.0 * fit.sigma_px);
}

#[test]
fn cylinder_telephoto_4900m_rocket_hull_diameter() {
    let range_m = 4900.0;
    let true_diam_m = 9.00;
    let f_px = 12000.0;
    let (w, h) = (240usize, 320usize);
    let (cx, cy) = (120.0, 160.0);
    let cam = Camera::look_at([0.0, 0.0, 35.0], [0.0, range_m, 35.0], f_px, cx, cy);
    let img = render_vertical_cylinder(w, h, &cam, [0.0, range_m], 0.5 * true_diam_m, 0.0, 70.0, 4.0, 701);
    let (tl, tr) = project_cylinder_limbs(&cam, [0.0, range_m], 0.5 * true_diam_m, 64.0);
    let (bl, br) = project_cylinder_limbs(&cam, [0.0, range_m], 0.5 * true_diam_m, 6.0);
    let ml_rough = [0.5 * (tl[0] + bl[0]) - 1.3, 0.5 * (tl[1] + bl[1])];
    let mr_rough = [0.5 * (tr[0] + br[0]) + 1.1, 0.5 * (tr[1] + br[1])];
    let along = (bl[1] - tl[1]).abs() * 0.9;
    let ep = edge_pair_from_bar(&img, ml_rough, mr_rough, along, 4.5, EdgePolarity::Opposite).unwrap();
    let sol = solve_vertical_cylinder_from_edge_pair(
        &ep,
        f_px,
        Some([cx, cy]),
        CylinderConstraint::KnownRange { range_m, range_sigma_m: 0.0 },
    )
    .unwrap();
    let sol_cam = solve_vertical_cylinder_from_camera(&ep, &cam, [0.0, range_m, 35.0]).unwrap();
    let err = (sol.diameter_m - true_diam_m).abs();
    let err_cam = (sol_cam.diameter_m - true_diam_m).abs();
    println!(
        "telephoto_4900m: true={true_diam_m:.3}m fit={:.4}m err={err:.4}m ({:.3}%) sigma={:.4}m sep={:.4}px",
        sol.diameter_m,
        100.0 * err / true_diam_m,
        sol.diameter_sigma_m,
        sol.separation_px
    );
    assert!(err < 0.05, "telephoto diameter err {err:.4} m >= 0.05 m");
    assert!(err_cam < 0.05, "telephoto camera diameter err {err_cam:.4} m >= 0.05 m");
    assert!(err <= 3.0 * sol.diameter_sigma_m, "uncalibrated telephoto sigma: err={err:.4} > 3*{:.4}", sol.diameter_sigma_m);
}

#[test]
fn cylinder_close_wide_angle_30m_tank_exact_sin_theta() {
    let range_m = 30.0;
    let true_diam_m = 9.00;
    let f_px = 600.0;
    let (w, h) = (640usize, 480usize);
    let (cx, cy) = (320.0, 240.0);
    let cam = Camera::look_at([0.0, 0.0, 7.5], [0.0, range_m, 7.5], f_px, cx, cy);
    let img = render_vertical_cylinder(w, h, &cam, [0.0, range_m], 0.5 * true_diam_m, 0.0, 15.0, 4.0, 808);
    let (tl, tr) = project_cylinder_limbs(&cam, [0.0, range_m], 0.5 * true_diam_m, 13.5);
    let (bl, br) = project_cylinder_limbs(&cam, [0.0, range_m], 0.5 * true_diam_m, 1.5);
    let obs = measure_cylinder_limbs(
        &img,
        [tl[0] - 1.4, tl[1]],
        [tr[0] + 1.2, tr[1]],
        [bl[0] + 1.1, bl[1]],
        [br[0] - 1.5, br[1]],
        5.0,
    )
    .unwrap();
    let sol = solve_vertical_cylinder_limbs(
        &obs,
        f_px,
        Some([cx, cy]),
        CylinderConstraint::KnownRange { range_m, range_sigma_m: 0.0 },
    )
    .unwrap();
    let naive_tan_diam = 2.0 * range_m * (obs.mid_width_px / (2.0 * f_px));
    let err = (sol.diameter_m - true_diam_m).abs();
    let naive_err = (naive_tan_diam - true_diam_m).abs();
    println!(
        "wide_30m_tank: true={true_diam_m:.3}m exact={:.4}m err={err:.4}m sigma={:.4}m naive_tan={naive_tan_diam:.4}m (naive_err={naive_err:.4}m) dL={:.4} dR={:.4} midW={:.4} trueW={:.4}",
        sol.diameter_m,
        sol.diameter_sigma_m,
        obs.left_edge[0][0] - tl[0],
        obs.right_edge[0][0] - tr[0],
        obs.mid_width_px,
        tr[0] - tl[0]
    );
    assert!(naive_err > 0.09, "test geometry should exhibit strong sin vs tan difference");
    assert!(err < 0.02, "wide-angle tank diameter err {err:.4} m >= 0.02 m");
    assert!(err <= 3.0 * sol.diameter_sigma_m, "uncalibrated wide tank sigma: err={err:.4} > 3*{:.4}", sol.diameter_sigma_m);

    let cam_off = Camera::look_at([0.0, 0.0, 7.5], [0.0, range_m, 7.5], f_px, cx, cy);
    let ax_off = [5.5, (range_m * range_m - 5.5 * 5.5).sqrt()];
    let img_off = render_vertical_cylinder(w, h, &cam_off, ax_off, 0.5 * true_diam_m, 0.0, 15.0, 3.0, 809);
    let (tl2, tr2) = project_cylinder_limbs(&cam_off, ax_off, 0.5 * true_diam_m, 13.5);
    let (bl2, br2) = project_cylinder_limbs(&cam_off, ax_off, 0.5 * true_diam_m, 1.5);
    let obs2 = measure_cylinder_limbs(&img_off, tl2, tr2, bl2, br2, 4.5).unwrap();
    let sol2 = solve_vertical_cylinder_limbs(
        &obs2,
        f_px,
        Some([cx, cy]),
        CylinderConstraint::KnownRange { range_m, range_sigma_m: 0.0 },
    )
    .unwrap();
    let sol2_cam = solve_vertical_cylinder_limbs_from_camera(&obs2, &cam_off, [ax_off[0], ax_off[1], 7.5]).unwrap();
    assert!((sol2.diameter_m - true_diam_m).abs() < 0.02, "off-axis tank err {:.4} m", (sol2.diameter_m - true_diam_m).abs());
    assert!((sol2_cam.diameter_m - true_diam_m).abs() < 0.02, "off-axis cam tank err {:.4} m", (sol2_cam.diameter_m - true_diam_m).abs());
}

#[test]
fn cylinder_known_diameter_range_and_tilted_camera_taper() {
    let true_range_m = 40.0;
    let true_diam_m = 9.00;
    let true_tilt_deg: f64 = 18.0;
    let f_px = 800.0;
    let (w, h) = (640usize, 640usize);
    let (cx, cy) = (320.0, 320.0);
    let eye_z = 2.0;
    let look_z = eye_z + true_range_m * true_tilt_deg.to_radians().tan();
    let cam = Camera::look_at([0.0, 0.0, eye_z], [0.0, true_range_m, look_z], f_px, cx, cy);
    let img = render_vertical_cylinder(w, h, &cam, [0.0, true_range_m], 0.5 * true_diam_m, 0.0, 34.0, 4.0, 912);
    let (tl, tr) = project_cylinder_limbs(&cam, [0.0, true_range_m], 0.5 * true_diam_m, 29.0);
    let (bl, br) = project_cylinder_limbs(&cam, [0.0, true_range_m], 0.5 * true_diam_m, 3.0);
    let obs = measure_cylinder_limbs(
        &img,
        [tl[0] + 1.2, tl[1]],
        [tr[0] - 1.3, tr[1]],
        [bl[0] - 1.1, bl[1]],
        [br[0] + 1.4, br[1]],
        5.0,
    )
    .unwrap();
    let sol = solve_vertical_cylinder_limbs(
        &obs,
        f_px,
        Some([cx, cy]),
        CylinderConstraint::KnownDiameter { diameter_m: true_diam_m, diameter_sigma_m: 0.0 },
    )
    .unwrap();
    let range_err = (sol.range_m - true_range_m).abs();
    let tilt_err = (sol.tilt_deg - true_tilt_deg).abs();
    println!(
        "tilted_cylinder: range={:.4}m (err={range_err:.4}m sigma={:.4}m) tilt={:.3}deg (err={tilt_err:.3}deg sigma={:.3}deg) topW={:.2}px botW={:.2}px taper={:.5}",
        sol.range_m, sol.range_sigma_m, sol.tilt_deg, sol.tilt_sigma_deg, obs.top_width_px, obs.bot_width_px, obs.taper_px_per_px
    );
    assert!(obs.bot_width_px > obs.top_width_px + 20.0, "expected strong upward perspective taper");
    assert!(obs.taper_px_per_px > 0.0);
    assert!(range_err < 0.12, "range error {range_err:.4} m >= 0.12 m");
    assert!(tilt_err < 0.25, "tilt error {tilt_err:.4} deg >= 0.25 deg");
    assert!(range_err <= 3.0 * sol.range_sigma_m, "uncalibrated range sigma: err={range_err:.4} > 3*{:.4}", sol.range_sigma_m);
    assert!(tilt_err <= 3.0 * sol.tilt_sigma_deg, "uncalibrated tilt sigma: err={tilt_err:.4} > 3*{:.4}", sol.tilt_sigma_deg);
}

#[test]
fn snap_mode_parse_and_helpers() {
    assert_eq!(SnapMode::parse("off").unwrap(), SnapMode::Off);
    assert_eq!(SnapMode::parse("corner").unwrap(), SnapMode::Corner);
    assert_eq!(SnapMode::parse("auto").unwrap(), SnapMode::Corner);
    assert_eq!(SnapMode::parse("edge").unwrap(), SnapMode::Edge);
    assert_eq!(SnapMode::parse("rim").unwrap(), SnapMode::Rim);
    assert_eq!(SnapMode::parse("edge-pair").unwrap(), SnapMode::EdgePair);
    assert!(SnapMode::parse("bogus").is_err());

    let img = render_rotated_bar(240, 240, [120.0, 120.0], 12.0, 16.4, 140.0, 3.0, 55);
    let off = snap_with_mode(&img, [100.25, 110.75], 6.0, SnapMode::Off);
    assert_eq!(off.to, [100.25, 110.75]);
    assert_eq!(off.kind, "off");
    assert!(!off.corner);
    assert!(off.warning.is_none());

    let ang = 12.0f64.to_radians();
    let n = [-ang.sin(), ang.cos()];
    let p0 = [120.0 - 8.2 * n[0], 120.0 - 8.2 * n[1]];
    let p1 = [120.0 + 8.2 * n[0], 120.0 + 8.2 * n[1]];
    let ep = snap_edge_pair(&img, p0, p1, 110.0, 4.0, EdgePolarity::Opposite).unwrap();
    assert!((ep.separation_px - 16.4).abs() < 0.03);
}
