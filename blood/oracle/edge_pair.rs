//! Prints what `src/edge_pair_tests.blood` asserts.
use sight::edge_pair::*;
use sight::geom::{Camera, Rng, V3};
use sight::image::Img;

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
    if ql[0] <= qr[0] {
        (ql, qr)
    } else {
        (qr, ql)
    }
}


fn hash(img: &Img) -> u64 {
    img.px.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}
fn line(name: &str, value: String) {
    println!("{name}\t{value}");
}
fn show<T: sight::json::Encode>(name: &str, r: sight::error::Result<T>) {
    match r {
        Ok(v) => line(name, sight::json::to_string(&v).unwrap()),
        Err(e) => line(name, format!("error: {e}")),
    }
}

fn main() {
    // low contrast
    {
        let mut rng = Rng::new(701);
        let width = rng.range(18.0, 22.0);
        let center = rng.range(31.5, 32.5);
        let mut img = Img::new(64, 1040, [0; 3]);
        for y in 0..1040 {
            for x in 0..64 {
                let coverage = (0.5 + width * 0.5 - (x as f64 - center).abs()).clamp(0.0, 1.0);
                let v = (80.0 + coverage * 20.0 + 16.0 * rng.gauss()).round().clamp(0.0, 255.0) as u8;
                img.set(x, y, [v; 3]);
            }
        }
        line("low_hash", hash(&img).to_string());
        let a = [22.0, 520.0];
        let b = [42.0, 520.0];
        let sparse = EdgePairQuery::from_bar(a, b, 1024.0, 5.0, 256, EdgePolarity::Opposite);
        show("low_sparse", fit_edge_pair(&img, &sparse));
        show("low_full", edge_pair_from_bar(&img, a, b, 1024.0, 5.0, EdgePolarity::Opposite));
    }
    // noise
    {
        let mut rng = Rng::new(1);
        let mut noise = Img::new(240, 240, [0; 3]);
        let mut single = noise.clone();
        let mut bar = noise.clone();
        for y in 0..240 {
            for x in 0..240 {
                let e = 16.0 * rng.gauss();
                let paint = |img: &mut Img, level: f64| {
                    let v = (level + e).round().clamp(0.0, 255.0) as u8;
                    img.set(x, y, [v; 3]);
                };
                paint(&mut noise, 128.0);
                paint(&mut single, if x >= 110 { 200.0 } else { 50.0 });
                paint(&mut bar, if (110..130).contains(&x) { 200.0 } else { 50.0 });
            }
        }
        line("noise_hash", hash(&noise).to_string());
        let fit = |img, pol| edge_pair_from_bar(img, [110.0, 120.0], [130.0, 120.0], 160.0, 5.0, pol);
        show("noise_fit", fit(&noise, EdgePolarity::Auto));
        show("single_fit", fit(&single, EdgePolarity::Auto));
        show("bar_same", fit(&bar, EdgePolarity::Same));
        show("bar_auto", fit(&bar, EdgePolarity::Auto));
        show(
            "single_limbs",
            measure_cylinder_limbs(&single, [110.0, 40.0], [130.0, 40.0], [110.0, 200.0], [130.0, 200.0], 5.0),
        );
        show("limbs_search", measure_cylinder_limbs(&bar, [110.0, 40.0], [130.0, 40.0], [110.0, 200.0], [130.0, 200.0], 0.5));
        show("limbs_short", measure_cylinder_limbs(&bar, [110.0, 40.0], [130.0, 40.0], [110.0, 45.0], [130.0, 45.0], 5.0));
        show("limbs_outside", measure_cylinder_limbs(&bar, [1.0, 1.0], [3.0, 1.0], [1.0, 20.0], [3.0, 20.0], 5.0));
        show("limbs_flat", measure_cylinder_limbs(&Img::new(240, 240, [9; 3]), [110.0, 40.0], [130.0, 40.0], [110.0, 200.0], [130.0, 200.0], 5.0));
        show("bar_limbs", measure_cylinder_limbs(&bar, [130.0, 40.0], [110.0, 40.0], [130.0, 200.0], [110.0, 200.0], 5.0));
        show("short", edge_pair_from_bar(&bar, [110.0, 120.0], [130.0, 120.0], 3.0, 5.0, EdgePolarity::Auto));
        show("close", edge_pair_from_bar(&bar, [110.0, 120.0], [111.0, 120.0], 100.0, 5.0, EdgePolarity::Auto));
        show("search_small", edge_pair_from_bar(&bar, [110.0, 120.0], [130.0, 120.0], 100.0, 0.5, EdgePolarity::Auto));
        show("search_nan", edge_pair_from_bar(&bar, [110.0, 120.0], [130.0, 120.0], 100.0, f64::NAN, EdgePolarity::Auto));
        show("outside", edge_pair_from_bar(&bar, [1.0, 1.0], [5.0, 1.0], 100.0, 2.0, EdgePolarity::Auto));
        show("oversize_radius", fit_edge_pair(&bar, &EdgePairQuery::from_bar([20.0, 32.0], [40.0, 32.0], 32.0, f64::MAX, 64, EdgePolarity::Auto)));
        show("oversize_samples", fit_edge_pair(&bar, &EdgePairQuery::from_bar([20.0, 32.0], [40.0, 32.0], 32.0, 3.0, usize::MAX, EdgePolarity::Auto)));
        for (name, text) in [("parse_a", " Cylinder "), ("parse_b", "STRIPE"), ("parse_c", "Auto"), ("parse_d", " x Y ")] {
            match EdgePolarity::parse(text) {
                Ok(p) => line(name, p.as_str().to_string()),
                Err(e) => line(name, format!("error: {e}")),
            }
        }
    }
    // unrelated
    {
        let mut img = Img::new(240, 240, [50; 3]);
        for y in 0..240 {
            for x in 0..240 {
                if (y < 110 && x >= 110) || (y > 130 && x < 130) {
                    img.set(x, y, [200; 3]);
                }
            }
        }
        show("unrelated", edge_pair_from_bar(&img, [110.0, 120.0], [130.0, 120.0], 160.0, 5.0, EdgePolarity::Auto));
    }
    // twin rails
    {
        let true_sep = 14.84;
        let angle_deg = 23.7f64;
        let center = [180.0, 140.0];
        let img = render_rotated_twin_rails(360, 280, center, angle_deg, true_sep, 2.4, 220.0, 6.0, 42);
        line("rail_hash", hash(&img).to_string());
        let ang = angle_deg.to_radians();
        let t = [ang.cos(), ang.sin()];
        let n = [-t[1], t[0]];
        let p0 = [
            center[0] - (0.5 * true_sep + 1.35) * n[0] + 0.4 * t[0],
            center[1] - (0.5 * true_sep + 1.35) * n[1] + 0.4 * t[1],
        ];
        let p1 = [
            center[0] + (0.5 * true_sep - 1.15) * n[0] - 0.3 * t[0],
            center[1] + (0.5 * true_sep - 1.15) * n[1] - 0.3 * t[1],
        ];
        show("rail_fit", edge_pair_from_bar(&img, p0, p1, 200.0, 4.5, EdgePolarity::Same));
        let q = EdgePairQuery::from_centerline(
            [center[0] - 95.0 * t[0], center[1] - 95.0 * t[1]],
            [center[0] + 95.0 * t[0], center[1] + 95.0 * t[1]],
            0.5 * true_sep,
            4.5,
            180,
            EdgePolarity::Auto,
        );
        show("rail_auto", fit_edge_pair(&img, &q));
    }
    // bright bar
    {
        let true_w = 18.6;
        let angle_deg = -37.0f64;
        let center = [170.0, 160.0];
        let img = render_rotated_bar(340, 320, center, angle_deg, true_w, 210.0, 5.0, 108);
        line("bright_hash", hash(&img).to_string());
        let ang = angle_deg.to_radians();
        let n = [-ang.sin(), ang.cos()];
        let p0 = [center[0] - (0.5 * true_w - 1.4) * n[0], center[1] - (0.5 * true_w - 1.4) * n[1]];
        let p1 = [center[0] + (0.5 * true_w + 1.2) * n[0], center[1] + (0.5 * true_w + 1.2) * n[1]];
        show("bright_fit", edge_pair_from_bar(&img, p0, p1, 180.0, 5.0, EdgePolarity::Auto));
    }
    // telephoto
    {
        let (range_m, true_diam_m, f_px) = (4900.0, 9.00, 12000.0);
        let cam = Camera::look_at([0.0, 0.0, 35.0], [0.0, range_m, 35.0], f_px, 120.0, 160.0);
        let img = render_vertical_cylinder(240, 320, &cam, [0.0, range_m], 0.5 * true_diam_m, 0.0, 70.0, 4.0, 701);
        line("tele_hash", hash(&img).to_string());
        let (tl, tr) = project_cylinder_limbs(&cam, [0.0, range_m], 0.5 * true_diam_m, 64.0);
        let (bl, br) = project_cylinder_limbs(&cam, [0.0, range_m], 0.5 * true_diam_m, 6.0);
        let ml = [0.5 * (tl[0] + bl[0]) - 1.3, 0.5 * (tl[1] + bl[1])];
        let mr = [0.5 * (tr[0] + br[0]) + 1.1, 0.5 * (tr[1] + br[1])];
        let along = (bl[1] - tl[1]).abs() * 0.9;
        let ep = edge_pair_from_bar(&img, ml, mr, along, 4.5, EdgePolarity::Opposite).unwrap();
        show("tele_fit", Ok(ep));
        let known = CylinderConstraint::KnownRange { range_m, range_sigma_m: 0.0 };
        show("tele_sol", solve_vertical_cylinder_from_edge_pair(&ep, f_px, Some([120.0, 160.0]), known));
        show("tele_mid", solve_vertical_cylinder_from_edge_pair(&ep, f_px, None, known));
        show("tele_cam", solve_vertical_cylinder_from_camera(&ep, &cam, [0.0, range_m, 35.0]));
        show("err_f", solve_vertical_cylinder_from_edge_pair(&ep, 1.0, None, known));
        show("err_range", solve_vertical_cylinder_from_edge_pair(&ep, f_px, None, CylinderConstraint::KnownRange { range_m: 0.0, range_sigma_m: 0.0 }));
        show("err_diam", solve_vertical_cylinder_from_edge_pair(&ep, f_px, None, CylinderConstraint::KnownDiameter { diameter_m: -1.0, diameter_sigma_m: 0.0 }));
        show("err_axis", solve_vertical_cylinder_from_camera(&ep, &cam, [0.0, 0.0, 3.0]));
        let mut flat = ep;
        flat.edge_b = flat.edge_a;
        show("err_pair", solve_vertical_cylinder_from_edge_pair(&flat, f_px, None, known));
        show("err_rays", solve_vertical_cylinder_from_camera(&flat, &cam, [0.0, range_m, 35.0]));
    }
    // wide tank
    {
        let (range_m, true_diam_m, f_px) = (30.0f64, 9.00, 600.0);
        let cam = Camera::look_at([0.0, 0.0, 7.5], [0.0, range_m, 7.5], f_px, 320.0, 240.0);
        let img = render_vertical_cylinder(640, 480, &cam, [0.0, range_m], 0.5 * true_diam_m, 0.0, 15.0, 4.0, 808);
        line("tank_hash", hash(&img).to_string());
        let (tl, tr) = project_cylinder_limbs(&cam, [0.0, range_m], 0.5 * true_diam_m, 13.5);
        let (bl, br) = project_cylinder_limbs(&cam, [0.0, range_m], 0.5 * true_diam_m, 1.5);
        let obs = measure_cylinder_limbs(&img, [tl[0] - 1.4, tl[1]], [tr[0] + 1.2, tr[1]], [bl[0] + 1.1, bl[1]], [br[0] - 1.5, br[1]], 5.0).unwrap();
        show("tank_obs", Ok(obs));
        let known = CylinderConstraint::KnownRange { range_m, range_sigma_m: 0.0 };
        show("tank_sol", solve_vertical_cylinder_limbs(&obs, f_px, Some([320.0, 240.0]), known));
        let ax = [5.5, (range_m * range_m - 5.5 * 5.5).sqrt()];
        let img2 = render_vertical_cylinder(640, 480, &cam, ax, 0.5 * true_diam_m, 0.0, 15.0, 3.0, 809);
        line("off_hash", hash(&img2).to_string());
        let (tl2, tr2) = project_cylinder_limbs(&cam, ax, 0.5 * true_diam_m, 13.5);
        let (bl2, br2) = project_cylinder_limbs(&cam, ax, 0.5 * true_diam_m, 1.5);
        let obs2 = measure_cylinder_limbs(&img2, tl2, tr2, bl2, br2, 4.5).unwrap();
        show("off_obs", Ok(obs2));
        show("off_sol", solve_vertical_cylinder_limbs(&obs2, f_px, Some([320.0, 240.0]), known));
        show("off_cam", solve_vertical_cylinder_limbs_from_camera(&obs2, &cam, [ax[0], ax[1], 7.5]));
    }
    // tilted
    {
        let (range_m, diam, f_px, tilt) = (40.0f64, 9.00, 800.0, 18.0f64);
        let look_z = 2.0 + range_m * tilt.to_radians().tan();
        let cam = Camera::look_at([0.0, 0.0, 2.0], [0.0, range_m, look_z], f_px, 320.0, 320.0);
        let img = render_vertical_cylinder(640, 640, &cam, [0.0, range_m], 0.5 * diam, 0.0, 34.0, 4.0, 912);
        line("tilt_hash", hash(&img).to_string());
        let (tl, tr) = project_cylinder_limbs(&cam, [0.0, range_m], 0.5 * diam, 29.0);
        let (bl, br) = project_cylinder_limbs(&cam, [0.0, range_m], 0.5 * diam, 3.0);
        let obs = measure_cylinder_limbs(&img, [tl[0] + 1.2, tl[1]], [tr[0] - 1.3, tr[1]], [bl[0] - 1.1, bl[1]], [br[0] + 1.4, br[1]], 5.0).unwrap();
        show("tilt_obs", Ok(obs));
        let known = CylinderConstraint::KnownDiameter { diameter_m: diam, diameter_sigma_m: 0.02 };
        show("tilt_sol", solve_vertical_cylinder_limbs(&obs, f_px, Some([320.0, 320.0]), known));
        let mut bad = obs;
        bad.right_edge = bad.left_edge;
        show("err_limbs", solve_vertical_cylinder_limbs(&bad, f_px, None, known));
    }
    // decoding
    let good = r#"{"separationPx":1,"sigmaPx":2,"angleRad":0,"normal":[0,1],"edgeA":[[0,0],[1,0]],"edgeB":[[0,1],[1,1]],"midpoint":[0,0],"contrastA":1,"contrastB":1,"inliersA":3,"inliersB":4,"rmsPx":0,"polarity":"same"}"#;
    for (name, from, to) in [
        ("dec_ok", "", ""),
        ("dec_extra", "{", "{\"zz\":1,"),
        ("dec_missing", "\"sigmaPx\":2,", ""),
        ("dec_type", "\"sigmaPx\":2", "\"sigmaPx\":\"2\""),
        ("dec_count", "\"inliersA\":3", "\"inliersA\":-3"),
        ("dec_len", "\"normal\":[0,1]", "\"normal\":[0]"),
        ("dec_pol", "\"same\"", "\"both\""),
    ] {
        let text = if from.is_empty() { good.to_string() } else { good.replacen(from, to, 1) };
        match sight::json::from_str::<EdgePairFit>(&text) {
            Ok(v) => line(name, sight::json::to_string(&v).unwrap()),
            Err(e) => line(name, format!("error: {e}")),
        }
    }
}
