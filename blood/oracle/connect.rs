//! Prints what `src/connect_tests.blood` asserts, and the scenes it reads.
use sight::connect::*;
use sight::image::{save_png, Img};
use sight::scene::Scene;

const DIR: &str = "/tmp/sight_connect_tests";

struct Lcg(u64);
impl Lcg {
    fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.u()
    }
}

fn facade(w: usize, h: usize) -> Img {
    let mut img = Img::new(w, h, [118, 122, 128]);
    let mut r = Lcg(31415);
    for _ in 0..260 {
        let x0 = r.range(16.0, (w - 36) as f64) as i64;
        let y0 = r.range(16.0, (h - 36) as f64) as i64;
        let bw = r.range(6.0, 40.0) as i64;
        let bh = r.range(6.0, 40.0) as i64;
        let c = [r.range(20.0, 240.0) as u8, r.range(20.0, 240.0) as u8, r.range(20.0, 240.0) as u8];
        for y in y0..y0 + bh {
            for x in x0..x0 + bw {
                img.set(x, y, c);
            }
        }
    }
    img
}

const HINV: [f64; 9] = [1.15, 0.12, -40.0, -0.08, 1.1, -10.0, 0.0002, 0.0001, 1.0];

fn warped(a: &Img) -> Img {
    let mut b = Img::new(a.w, a.h, [30, 30, 30]);
    for y in 0..a.h {
        for x in 0..a.w {
            let q = apply_homography(&HINV, &[x as f64, y as f64]).unwrap();
            let (sx, sy) = (q[0].round(), q[1].round());
            if sx >= 0.0 && sy >= 0.0 && sx < a.w as f64 && sy < a.h as f64 {
                let i = 3 * (sy as usize * a.w + sx as usize);
                b.set(x as i64, y as i64, [a.px[i], a.px[i + 1], a.px[i + 2]]);
            }
        }
    }
    b
}

/// A pinhole `depth` away, turned about the vertical by the angle with cosine `c` and sine `s`.
fn project(p: [f64; 3], c: f64, s: f64, shift: f64) -> [f64; 2] {
    let x = c * p[0] - s * p[1] + shift;
    let y = s * p[0] + c * p[1] + 12.0;
    let z = p[2] - 1.5;
    [960.0 + 1400.0 * x / y, 540.0 - 1400.0 * z / y]
}

type Picks = Vec<(String, Vec<(&'static str, [f64; 2])>)>;

fn scene_text(picks: &Picks, extra: &str) -> String {
    let points: Vec<String> = picks
        .iter()
        .map(|(name, obs)| {
            let views: Vec<String> = obs
                .iter()
                .map(|(v, q)| format!("\"{v}\":[{:.3},{:.3}]", q[0], q[1]))
                .collect();
            format!("\"{name}\":{{{}}}", views.join(","))
        })
        .collect();
    format!(
        "{{\"version\":1,\"views\":{{\"a\":{{\"frame\":\"a.png\",\"size\":[1920.0,1080.0]}},\"b\":{{\"frame\":\"b.png\",\"size\":[1920.0,1080.0]}}}},\"points\":{{{}}}{extra}}}",
        points.join(",")
    )
}

fn lines_picks() -> Picks {
    let mut picks = Picks::new();
    for (pre, z) in [("P", 3.0), ("D", 0.0)] {
        for i in 1..=9 {
            let p = [(i - 1) as f64 * 1.1 - 4.4, 0.0, z];
            picks.push((format!("{pre}{i}"), vec![("a", project(p, 1.0, 0.0, 0.0)), ("b", project(p, 0.8, 0.6, 1.0))]));
        }
    }
    picks
}

fn face_picks() -> Picks {
    let mut r = Lcg(7);
    let mut picks = Picks::new();
    for (i, p) in [[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 3.0], [-2.0, 0.0, 3.0], [0.0, 0.0, 1.2], [1.0, 0.0, 2.1]]
        .iter()
        .enumerate()
    {
        let name = ["sw", "se", "ne", "nw", "mid", "knob"][i];
        picks.push((name.into(), vec![("a", project(*p, 1.0, 0.0, 0.0)), ("b", project(*p, 0.96, 0.28, 0.5))]));
    }
    for i in 0..14 {
        let p = [r.range(-4.0, 4.0), r.range(-2.0, 3.0), r.range(0.0, 3.5)];
        picks.push((format!("tie_{}", (b'a' + i) as char), vec![("a", project(p, 1.0, 0.0, 0.0)), ("b", project(p, 0.96, 0.28, 0.5))]));
    }
    picks
}

fn swap_b(picks: &mut Picks, i: usize, j: usize) {
    let qi = picks[i].1[1].1;
    picks[i].1[1].1 = picks[j].1[1].1;
    picks[j].1[1].1 = qi;
}

const GROUPS: &str = ",\"rects\":[{\"points\":[\"sw\",\"se\",\"ne\",\"nw\"],\"width\":4.0,\"height\":3.0}],\"level\":{\"ground\":[\"sw\",\"se\",\"mid\"]},\"planes\":[{\"name\":\"front\",\"through\":\"sw\",\"along\":[\"se\",\"ne\"],\"points\":[\"ne\",\"nw\",\"mid\",\"knob\"]}],\"coplanar\":[{\"points\":[\"sw\",\"se\",\"ne\",\"nw\",\"mid\"]}]";

fn validation_scenes() -> Vec<(&'static str, String)> {
    let mut out = vec![("line", scene_text(&lines_picks(), ""))];
    let mut p = lines_picks();
    for i in 0..4 {
        swap_b(&mut p, 9 + i, 17 - i);
    }
    out.push(("mirror", scene_text(&p, "")));
    let mut p = lines_picks();
    swap_b(&mut p, 1, 6);
    out.push(("swapline", scene_text(&p, "")));
    out.push(("face", scene_text(&face_picks(), GROUPS)));
    let mut p = face_picks();
    for (_, obs) in p.iter_mut().take(6) {
        obs[1].1[0] = 1920.0 - obs[1].1[0];
    }
    out.push(("flipped", scene_text(&p, GROUPS)));
    let mut p = face_picks();
    swap_b(&mut p, 0, 2);
    out.push(("swapped", scene_text(&p, GROUPS)));
    let mut p = face_picks();
    p[9].1[1].1[0] += 90.0;
    p[9].1[1].1[1] += 70.0;
    out.push(("outlier", scene_text(&p, GROUPS)));
    out
}

fn nums(v: &[f64]) -> String {
    v.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join(",")
}

/// Positions to the bit, then sums of what may round its last digit differently.
fn features(tag: &str, k: &[sight::auto_types::Keypoint]) {
    let mut h = 14695981039346656037u64;
    let (mut angles, mut scales, mut responses) = (0.0f64, 0.0f64, 0.0f64);
    for p in k {
        for w in [p.x.to_bits(), p.y.to_bits()] {
            h = (h ^ w as u64).wrapping_mul(1099511628211);
        }
        angles += p.angle as f64;
        scales += p.scale as f64;
        responses += p.response as f64;
    }
    println!("F {tag} {} {h} {angles:.1} {scales:.1} {responses:.4}", k.len());
}

fn parse(text: &str) -> Scene {
    sight::json::from_str(text).unwrap()
}

fn main() {
    std::fs::create_dir_all(DIR).unwrap();
    // Robust homographies over contaminated correspondences.
    let h = [0.9, -0.2, 40.0, 0.25, 1.05, -12.0, 0.00012, -0.00008, 1.0];
    for (k, (n, outliers, noise)) in [(4, 0, 0.0), (12, 2, 0.3), (60, 20, 0.8), (200, 120, 0.5), (30, 25, 0.5), (3, 0, 0.0)].iter().enumerate() {
        let mut r = Lcg(1000 + k as u64);
        let mut p1 = vec![];
        let mut p2 = vec![];
        for i in 0..*n {
            let a = [r.range(0.0, 1280.0), r.range(0.0, 720.0)];
            let mut b = apply_homography(&h, &a).unwrap();
            b[0] += r.range(-noise - 1e-9, noise + 1e-9);
            b[1] += r.range(-noise - 1e-9, noise + 1e-9);
            if i < *outliers {
                b = [r.range(0.0, 1280.0), r.range(0.0, 720.0)];
            }
            p1.push(a);
            p2.push(b);
        }
        match ransac_homography(&p1, &p2, 2.5, 0x51a4, 2500) {
            Some(f) => println!("H {k} {} {:.6} {}", f.count, f.median_px, nums(&f.h)),
            None => println!("H {k} none"),
        }
    }
    let line: Vec<[f64; 2]> = (0..8).map(|i| [i as f64 * 10.0, i as f64 * 5.0]).collect();
    println!("H line {}", ransac_homography(&line, &line, 2.0, 1, 200).is_some());

    for (tag, text) in validation_scenes() {
        println!("SCENE {tag} {text}");
        println!("V {tag} {}", sight::json::to_string(&validate_scene_correspondences(&parse(&text)).to_json()).unwrap());
    }

    let a = facade(480, 360);
    let b = warped(&a);
    save_png(&a, &format!("{DIR}/a.png")).unwrap();
    save_png(&b, &format!("{DIR}/b.png")).unwrap();
    for (tag, img, wide) in [("a", &a, false), ("b", &b, true)] {
        let t = std::time::Instant::now();
        let k = extract_affine_features(img, wide, 800);
        eprintln!("features {tag} {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
        features(tag, &k);
    }
    let big = facade(1800, 700);
    let k = extract_affine_features(&big, false, 600);
    features("big", &k);
    for wide in [false, true] {
        let t = std::time::Instant::now();
        let m = match_images_wide(&a, &b, wide, 16);
        eprintln!("match wide={wide} {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
        let ties: Vec<String> = m.ties.iter().map(|t| format!("{:.3},{:.3},{:.3},{:.3},{:.4}", t.0[0], t.0[1], t.1[0], t.1[1], t.2)).collect();
        println!("M {wide} {} {:.4} {} {}", m.model, m.median_err_px, m.ties.len(), ties.join(" "));
    }

    let path = format!("{DIR}/scene.json");
    let empty = scene_text(&Picks::new(), "");
    let mut sc = parse(&empty);
    let out = connect_scene(&mut sc, &path, None, false, 12, "tie", true).unwrap();
    println!("C {}", sight::json::to_string(&out).unwrap());
    println!("CP {}", sight::json::to_string(&sc.points).unwrap());
    let again = connect_scene(&mut sc, &path, Some(("b".into(), "a".into())), true, 4, "tie", true).unwrap();
    println!("C2 {}", sight::json::to_string(&again).unwrap());
    let e = connect_scene(&mut sc, &path, Some(("a".into(), "z".into())), false, 4, "tie", false).unwrap_err();
    println!("E {e}");

    // Picks of the first view only, for the second to be predicted.
    let mut picks = Picks::new();
    for (i, q) in [[60.0, 60.0], [400.0, 70.0], [390.0, 300.0], [80.0, 290.0], [240.0, 180.0], [200.0, 120.0], [300.0, 240.0], [150.0, 250.0], [330.0, 130.0], [110.0, 160.0]]
        .iter()
        .enumerate()
    {
        let mut obs = vec![("a", *q)];
        if i < 7 {
            obs.push(("b", apply_homography(&sight::connect::inv3_m3(&HINV).unwrap(), q).unwrap()));
        }
        picks.push((format!("p{i}"), obs));
    }
    let text = scene_text(&picks, "");
    println!("SCENE predict {text}");
    let sc = parse(&text);
    for p in predict_correspondences(&sc, &path, None).unwrap() {
        println!(
            "P {} {} {:.4},{:.4} {:.4},{:.4} {} {} {:?} {}",
            p.point, p.view, p.at[0], p.at[1], p.initial[0], p.initial[1], p.method,
            p.zncc.map_or("-".to_string(), |z| format!("{z:.6}")), p.sigma_px, p.confident
        );
    }
    println!("E {}", predict_correspondences(&sc, &path, Some("z")).err().unwrap());
    println!("E {}", predict_correspondences(&Scene::default(), &path, None).err().unwrap());
}
