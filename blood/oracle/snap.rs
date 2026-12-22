//! Prints what `src/snap_tests.blood` asserts.
use sight::image::Img;
use sight::snap::{snap_edge_pair, snap_rim, snap_with_mode, SnapMode, Snapped};
use std::f64::consts::{PI, TAU};

struct Lcg(u64);
impl Lcg {
    fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f64 {
        (-2.0 * self.u().max(1e-12).ln()).sqrt() * (TAU * self.u()).cos()
    }
}

/// A shape supersampled 8x: `lo` outside, `hi` inside, plus noise.
fn paint(r: &mut Lcg, size: usize, lo: f64, hi: f64, noise: f64, inside: impl Fn(f64, f64) -> bool) -> Img {
    let ss = 8;
    let mut img = Img::new(size, size, [0, 0, 0]);
    for y in 0..size {
        for x in 0..size {
            let mut hits = 0;
            for sy in 0..ss {
                for sx in 0..ss {
                    let px = x as f64 - 0.5 + (sx as f64 + 0.5) / ss as f64;
                    let py = y as f64 - 0.5 + (sy as f64 + 0.5) / ss as f64;
                    if inside(px, py) {
                        hits += 1;
                    }
                }
            }
            let f = hits as f64 / (ss * ss) as f64;
            let v = (lo + (hi - lo) * f + noise * r.n()).round().clamp(0.0, 255.0) as u8;
            img.set(x as i64, y as i64, [v, v, v]);
        }
    }
    img
}

fn corner(r: &mut Lcg, size: usize, noise: f64) -> (Img, [f64; 2], [f64; 2]) {
    let apex = [size as f64 / 2.0 + r.u() * 4.0 - 2.0, size as f64 / 2.0 + r.u() * 4.0 - 2.0];
    let t1 = r.u() * TAU;
    let open = (50.0 + r.u() * 90.0) * PI / 180.0;
    let (lo, hi) = (40.0 + r.u() * 60.0, 150.0 + r.u() * 80.0);
    let (lo, hi) = if r.u() < 0.5 { (lo, hi) } else { (hi, lo) };
    let img = paint(r, size, lo, hi, noise, |px, py| {
        ((py - apex[1]).atan2(px - apex[0]) - t1).rem_euclid(TAU) < open
    });
    let pick = [apex[0] + r.u() * 5.0 - 2.5, apex[1] + r.u() * 5.0 - 2.5];
    (img, apex, pick)
}

fn xy(p: [f64; 2]) -> String {
    format!("{:.4},{:.4}", p[0], p[1])
}

fn line(s: &Snapped) -> String {
    let alts: Vec<String> = s.alternatives.iter().map(|(p, v)| format!("{} {:.3}", xy(*p), v)).collect();
    format!(
        "{} {} {:.4} {:.4} {} {} {} [{}] {}",
        xy(s.from),
        xy(s.to),
        s.moved,
        s.sharpness,
        if s.sigma_px > 100.0 { "large".to_string() } else { format!("{:.4}", s.sigma_px) },
        s.corner,
        s.kind,
        alts.join(";"),
        s.warning.as_deref().unwrap_or("-")
    )
}

fn main() {
    let mut r = Lcg(7);
    for i in 0..40 {
        let (img, _, pick) = corner(&mut r, 64, if i % 2 == 0 { 3.0 } else { 12.0 });
        for mode in [SnapMode::Corner, SnapMode::Edge] {
            println!("C {i} {}", line(&snap_with_mode(&img, pick, 6.0, mode)));
        }
    }
    // A checkerboard crossing, a flat field, and picks on the border.
    let cross = paint(&mut r, 64, 40.0, 200.0, 2.0, |x, y| (x - 31.3) * (y - 32.7) > 0.0);
    let flat = paint(&mut r, 64, 90.0, 90.0, 0.0, |_, _| false);
    for (img, p) in [(&cross, [33.0, 31.0]), (&flat, [30.0, 30.0]), (&cross, [1.0, 1.0]), (&cross, [63.0, 40.0])] {
        for mode in [SnapMode::Corner, SnapMode::Edge, SnapMode::Off] {
            println!("X {}", line(&snap_with_mode(img, p, 6.0, mode)));
        }
    }
    let disc = paint(&mut r, 160, 50.0, 190.0, 3.0, |x, y| {
        let (dx, dy) = (x - 81.2, y - 77.6);
        let u = 0.8 * dx + 0.6 * dy;
        let v = -0.6 * dx + 0.8 * dy;
        (u / 52.0) * (u / 52.0) + (v / 31.0) * (v / 31.0) <= 1.0
    });
    let pts: Vec<[f64; 2]> = (0..10)
        .map(|k| {
            let t = k as f64 / 10.0 * TAU;
            let (u, v) = (52.0 * t.cos(), 31.0 * t.sin());
            let jx = r.u() * 3.0 - 1.5;
            let jy = r.u() * 3.0 - 1.5;
            [81.2 + 0.8 * u - 0.6 * v + jx, 77.6 + 0.6 * u + 0.8 * v + jy]
        })
        .collect();
    match snap_rim(&disc, &pts, 6.0) {
        Ok(s) => {
            println!(
                "R {} a {:.4} b {:.4} major {} rms {:.4} arc {:.3} moved {:.4} polarity {}",
                xy(s.ellipse.center),
                s.ellipse.a,
                s.ellipse.b,
                xy(s.ellipse.major),
                s.rms_px,
                s.arc_deg,
                s.moved_median_px,
                s.polarity
            );
            for p in &s.to {
                println!("R {}", xy(*p));
            }
        }
        Err(e) => println!("R error: {e}"),
    }
    match snap_rim(&disc, &pts[..4], 6.0) {
        Ok(_) => println!("R four ok"),
        Err(e) => println!("R error: {e}"),
    }
    match snap_rim(&flat, &pts, 6.0) {
        Ok(_) => println!("R flat ok"),
        Err(e) => println!("R error: {e}"),
    }
    // The bar of tests/edge_pair_cylinder.rs.
    let mut rng = sight::geom::Rng::new(55);
    let ang = 12.0f64.to_radians();
    let t = [ang.cos(), ang.sin()];
    let n = [-t[1], t[0]];
    let mut bar = Img::new(240, 240, [0, 0, 0]);
    for y in 0..240 {
        for x in 0..240 {
            let mut hits = 0;
            for sy in 0..8 {
                for sx in 0..8 {
                    let dx = x as f64 - 0.5 + (sx as f64 + 0.5) / 8.0 - 120.0;
                    let dy = y as f64 - 0.5 + (sy as f64 + 0.5) / 8.0 - 120.0;
                    if (dx * t[0] + dy * t[1]).abs() <= 70.0 && (dx * n[0] + dy * n[1]).abs() <= 8.2 {
                        hits += 1;
                    }
                }
            }
            let val = (42.0 + 175.0 * (hits as f64 / 64.0) + 3.0 * rng.gauss()).round().clamp(0.0, 255.0) as u8;
            bar.set(x, y, [val, val, val]);
        }
    }
    let p0 = [120.0 - 8.2 * n[0], 120.0 - 8.2 * n[1]];
    let p1 = [120.0 + 8.2 * n[0], 120.0 + 8.2 * n[1]];
    let ep = snap_edge_pair(&bar, p0, p1, 110.0, 4.0, sight::edge_pair::EdgePolarity::Opposite).unwrap();
    println!("B {:.5}", ep.separation_px);
    for mode in [SnapMode::Corner, SnapMode::Edge, SnapMode::Rim, SnapMode::EdgePair] {
        println!("B {}", line(&snap_with_mode(&bar, p0, 6.0, mode)));
    }
}
