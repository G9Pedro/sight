use sight::image::Img;
use sight::snap::snap_point;
use std::f64::consts::{PI, TAU};

pub struct Lcg(u64);
impl Lcg {
    fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f64 {
        (-2.0 * self.u().max(1e-12).ln()).sqrt() * (TAU * self.u()).cos()
    }
}

pub struct Case {
    pub img: Img,
    pub apex: [f64; 2],
    pub pick: [f64; 2],
}

pub fn corner(r: &mut Lcg, size: usize, noise: f64) -> Case {
    let apex = [size as f64 / 2.0 + r.u() * 4.0 - 2.0, size as f64 / 2.0 + r.u() * 4.0 - 2.0];
    let t1 = r.u() * TAU;
    let open = (50.0 + r.u() * 90.0) * PI / 180.0;
    let (lo, hi) = (40.0 + r.u() * 60.0, 150.0 + r.u() * 80.0);
    let (lo, hi) = if r.u() < 0.5 { (lo, hi) } else { (hi, lo) };
    let ss = 8;
    let mut img = Img::new(size, size, [0, 0, 0]);
    for y in 0..size {
        for x in 0..size {
            let mut inside = 0;
            for sy in 0..ss {
                for sx in 0..ss {
                    let px = x as f64 - 0.5 + (sx as f64 + 0.5) / ss as f64;
                    let py = y as f64 - 0.5 + (sy as f64 + 0.5) / ss as f64;
                    let a = ((py - apex[1]).atan2(px - apex[0]) - t1).rem_euclid(TAU);
                    if a < open {
                        inside += 1;
                    }
                }
            }
            let f = inside as f64 / (ss * ss) as f64;
            let v = (lo + (hi - lo) * f + noise * r.n()).round().clamp(0.0, 255.0) as u8;
            img.set(x as i64, y as i64, [v, v, v]);
        }
    }
    let pick = [apex[0] + r.u() * 5.0 - 2.5, apex[1] + r.u() * 5.0 - 2.5];
    Case { img, apex, pick }
}

#[test]
fn snaps_synthetic_corners_to_a_tenth_of_a_pixel() {
    let mut r = Lcg(7);
    let n = 300;
    let dump = std::env::var("SNAP_DUMP").ok();
    let mut errs = vec![];
    let mut missed = 0;
    let mut truth = vec![];
    let cases: Vec<Case> = (0..n).map(|_| corner(&mut r, 64, 3.0)).collect();
    let t0 = std::time::Instant::now();
    let snaps: Vec<_> = cases.iter().map(|c| snap_point(&c.img, c.pick, 6.0)).collect();
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
    let mut zs = vec![];
    for (i, (c, s)) in cases.iter().zip(&snaps).enumerate() {
        if s.corner {
            let e = ((s.to[0] - c.apex[0]).powi(2) + (s.to[1] - c.apex[1]).powi(2)).sqrt();
            errs.push(e);
            zs.push(e / s.sigma_px / std::f64::consts::SQRT_2);
        } else {
            missed += 1;
        }
        if let Some(d) = &dump {
            std::fs::create_dir_all(d).unwrap();
            let mut ppm = format!("P6\n{} {}\n255\n", c.img.w, c.img.h).into_bytes();
            ppm.extend_from_slice(&c.img.px);
            std::fs::write(format!("{d}/c{i}.ppm"), ppm).unwrap();
            truth.push(format!(
                "{{\"i\":{i},\"apex\":[{},{}],\"pick\":[{},{}]}}",
                c.apex[0], c.apex[1], c.pick[0], c.pick[1]
            ));
        }
    }
    if let Some(d) = &dump {
        std::fs::write(format!("{d}/truth.json"), format!("[{}]", truth.join(","))).unwrap();
    }
    errs.sort_by(|a, b| a.total_cmp(b));
    let med = errs[errs.len() / 2];
    let p90 = errs[errs.len() * 9 / 10];
    let rms_z = (zs.iter().map(|z| z * z).sum::<f64>() / zs.len() as f64).sqrt();
    println!("snap: n {n} missed {missed} median {med:.4} px p90 {p90:.4} px max {:.3} px, {ms:.3} ms per snap, sigmaPx rmsZ {rms_z:.2}", errs.last().unwrap());
    assert!(missed <= n / 50, "missed {missed}");
    assert!(med < 0.1, "median {med}");
}

#[test]
fn solves_snap_picks_to_corners_unless_told_not_to() {
    let mut r = Lcg(7);
    let c = corner(&mut r, 64, 1.0);
    let dir = std::env::temp_dir().join(format!("sight-auto-snap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let frame = dir.join("a.png");
    sight::image::save_png(&c.img, &frame.to_string_lossy()).unwrap();
    let mut sc = sight::scene::Scene::default();
    sc.views.insert(
        "a".into(),
        sight::scene::ViewSpec { frame: Some(frame.to_string_lossy().into_owned()), ..Default::default() },
    );
    let pick = sight::json::json!([c.pick[0], c.pick[1]]);
    sc.points.insert("p".into(), [("a".to_string(), pick.clone())].into_iter().collect());
    sc.points.insert(
        "q".into(),
        [("a".to_string(), pick.clone()), ("snap".to_string(), sight::json::json!(false))]
            .into_iter()
            .collect(),
    );
    let scene_path = dir.join("scene.json").to_string_lossy().into_owned();
    let (solved, summary) = sight::snap::auto(&sc, &scene_path);
    let p = solved.point_pixel("p", "a").unwrap();
    assert!((p[0] - c.apex[0]).hypot(p[1] - c.apex[1]) < 0.3, "{p:?} vs {:?}", c.apex);
    assert_eq!(solved.point_pixel("q", "a").unwrap(), c.pick);
    assert_eq!(sc.point_pixel("p", "a").unwrap(), c.pick);
    assert_eq!(summary.unwrap()["picks"], 1);
    sc.snap = Some(false);
    assert!(sight::snap::auto(&sc, &scene_path).1.is_none());
    std::fs::remove_dir_all(&dir).ok();
}
