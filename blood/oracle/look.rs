//! Prints what `src/look_solved_tests.blood` asserts: a two-view facade, solved, drawn over,
//! rectified and snapped.
use sight::cli::Ctx;
use sight::geom::Camera;
use sight::image::{save_png, Img};
use sight::json::{json, IndexMap, Value};
use sight::look::{ortho, overlay, rectify};
use sight::priors::Priors;
use sight::scene::{LevelSpec, MeasureSpec, PlaneSpec, RectSpec, Scene, ViewSpec};
use sight::solve;

const DIR: &str = "/tmp/sight_look_viz";

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &c in b {
        h = (h ^ c as u64).wrapping_mul(1099511628211);
    }
    h
}

fn render(cam: &Camera) -> Img {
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
                        let chk = ((p[0] * 4.0).floor() as i64 + (p[2] * 4.0).floor() as i64).rem_euclid(2);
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
}

fn scene() -> Scene {
    let cam_a = Camera::look_at([-2.0, -5.0, 2.2], [2.0, 0.5, 1.2], 650.0, 320.0, 240.0);
    let cam_b = Camera::look_at([5.5, -4.5, 2.8], [2.0, 0.5, 1.2], 650.0, 320.0, 240.0);
    save_png(&render(&cam_a), &format!("{DIR}/a.png")).unwrap();
    save_png(&render(&cam_b), &format!("{DIR}/b.png")).unwrap();
    let mut sc = Scene { version: Some(1), click_px: Some(0.5), snap: Some(false), ..Default::default() };
    for (name, cam) in [("a", &cam_a), ("b", &cam_b)] {
        sc.views.insert(
            name.into(),
            ViewSpec {
                frame: Some(format!("{name}.png")),
                size: Some([640.0, 480.0]),
                fov_deg: Some(cam.hfov_deg(640.0)),
                fov_sigma_deg: Some(1.0),
                ..Default::default()
            },
        );
    }
    let pts: Vec<(&str, [f64; 3])> = vec![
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
        let mut m: IndexMap<String, Value> = IndexMap::new();
        m.insert("a".into(), json!([qa[0], qa[1]]));
        if *nm != "mid" {
            m.insert("b".into(), json!([qb[0], qb[1]]));
        }
        sc.points.insert((*nm).to_string(), m);
    }
    sc.rects.push(RectSpec {
        name: Some("facade".into()),
        points: ["p0".into(), "p1".into(), "p2".into(), "p3".into()],
        width: json!(4.0),
        height: json!(2.5),
        orientation: Some("vertical".into()),
        sigma: Some(0.005),
    });
    sc.level.insert("ground".into(), LevelSpec::List(vec!["p0".into(), "p1".into(), "g0".into(), "g1".into()]));
    sc.planes.push(PlaneSpec {
        name: Some("wall".into()),
        through: "p0".into(),
        along: ["p0".into(), "p1".into()],
        points: vec!["p2".into(), "p3".into(), "mid".into()],
        sigma: Some(0.01),
    });
    for (name, kind, a, b) in [("diag", "distance", "p0", "p2"), ("deep", "distance", "p0", "g0")] {
        sc.measures.push(MeasureSpec {
            name: Some(name.into()),
            kind: kind.into(),
            a: a.into(),
            b: Some(b.into()),
            c: None,
            truth: None,
        });
    }
    sc.measures.push(MeasureSpec {
        name: None,
        kind: "angle3d".into(),
        a: "p1".into(),
        b: Some("p0".into()),
        c: Some("p3".into()),
        truth: None,
    });
    sc
}

fn show(tag: &str, res: sight::error::Result<Value>) {
    match res {
        Ok(v) => {
            let path = v["image"].as_str().or_else(|| v["picture"].as_str()).map(str::to_string);
            let hash = path.map(|p| fnv(&std::fs::read(p).unwrap())).unwrap_or(0);
            println!("{tag} {hash} {v}");
        }
        Err(e) => println!("{tag} ERR {e}"),
    }
}

fn main() {
    std::fs::create_dir_all(DIR).unwrap();
    let priors = Priors::load(&[]).unwrap();
    let path = format!("{DIR}/scene.json");
    let mut sc = scene();
    println!("SCENE {}", sight::json::to_string(&sc).unwrap());
    let sizes: IndexMap<String, [f64; 2]> =
        [("a".into(), [640.0, 480.0]), ("b".into(), [640.0, 480.0])].into_iter().collect();
    let rep = solve::report(&sc, &sizes, &priors, false).unwrap();
    sc.state = Some(rep.state);
    let svg = format!("{DIR}/o.svg");
    let small = format!("{DIR}/o.png");
    show("overlay", overlay(&sc, &path, "a", &priors, None, None));
    show("overlay-vec", overlay(&sc, &path, "b", &priors, Some(&small), Some(300.0)));
    show("overlay-svg", overlay(&sc, &path, "a", &priors, Some(&svg), Some(10.0)));
    println!("svg {}", fnv(&std::fs::read(&svg).unwrap()));
    show("overlay-none", overlay(&sc, &path, "z", &priors, None, None));
    for spec in ["facade", "Ground", "wall", "p0,p1,p3", "p0, p1 ,mid", "nope", "p0,p1,q", "p0,p1,mid,"] {
        show(&format!("rectify {spec}"), rectify(&sc, &path, "a", spec, &priors, None, None, "m", None));
    }
    for units in ["m", "in", "both"] {
        show(&format!("rectify-{units}"), rectify(&sc, &path, "a", "facade", &priors, Some(117.3), Some(0.31), units, None));
    }
    show("rectify-fine", rectify(&sc, &path, "b", "facade", &priors, Some(900.0), None, "both", None));
    show("ortho", ortho(&sc, &path, "a", &priors, None, None, Some(77.7), Some(0.47), "both", None));
    show("ortho-z", ortho(&sc, &path, "a", &priors, Some(1.25), None, None, None, "m", None));
    show("ortho-level", ortho(&sc, &path, "b", &priors, None, Some("facade"), Some(10.0), Some(3.0), "in", None));

    std::fs::write(&path, sight::json::to_string(&sc_unsolved()).unwrap()).unwrap();
    let ctx = Ctx { priors: Priors::load(&[]).unwrap(), no_solve: false, pretty: false, full: false };
    let near = |name: &str, view: &str| {
        let sc = sc_unsolved();
        let q = sc.point_pixel(name, view).unwrap();
        format!("{},{}", q[0] + 1.3, q[1] - 0.8)
    };
    let (n2, n3) = (near("p2", "a"), near("p3", "a"));
    let frame = format!("{DIR}/a.png");
    let cases: Vec<Vec<String>> = vec![
        vec!["snap".into()],
        vec!["snap".into(), path.clone(), "a".into(), n2.clone(), n3.clone(), "mid".into()],
        vec!["snap".into(), path.clone(), "a".into(), "--mode".into(), "off".into()],
        vec!["snap".into(), path.clone(), "p2".into(), "p3@a".into(), "--r".into(), "9".into(), "--mode".into(), "corner".into()],
        vec!["snap".into(), frame.clone(), n2.clone()],
        vec!["snap".into(), frame.clone(), n2.clone(), "--apply".into()],
        vec!["snap".into(), path.clone(), "a".into(), "nope".into()],
        vec!["snap".into(), path.clone(), "a".into(), n2.clone(), "--r".into(), "x".into()],
        vec!["snap".into(), path.clone(), "a".into(), n2.clone(), "--r".into(), "90".into()],
        vec!["snap".into(), path.clone(), "a".into(), n2.clone(), "--mode".into(), "zig".into()],
        vec!["snap".into(), path.clone(), "a".into(), n2.clone(), "--circle".into(), "c".into()],
        vec!["snap".into(), path.clone(), "a".into(), "12".into(), "--mode".into(), "rim".into()],
        vec!["snap".into(), path.clone(), "a".into(), n2.clone(), "--mode".into(), "edge-pair".into()],
        vec!["snap".into(), path.clone(), "a".into(), n2.clone(), "--apply".into()],
        vec!["snap".into(), path.clone(), "a".into(), n2.clone(), n3.clone(), "--apply=p2, p3".into()],
        vec!["snap".into(), path.clone(), "a".into(), "p2".into(), "--apply".into()],
    ];
    for (i, args) in cases.iter().enumerate() {
        let a = sight::cli::parse(args);
        show(&format!("snap{i}"), sight::snap::run(&a, &ctx));
    }
    let written: Value = sight::json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    println!("saved {}", written["points"]);

    let disc = format!("{DIR}/disc.png");
    let bar = format!("{DIR}/bar.png");
    save_png(&covered(|x, y| ((x - 100.3) / 60.0).powi(2) + ((y - 90.7) / 35.0).powi(2) <= 1.0), &disc).unwrap();
    save_png(&covered(|x, y| x + 0.2 * y >= 90.3 && x + 0.2 * y <= 120.7), &bar).unwrap();
    // Picks a pixel or two off the rim, at the eight compass points.
    let rim: [[f64; 2]; 8] = [
        [161.5, 90.0],
        [143.0, 116.5],
        [101.0, 126.9],
        [57.0, 114.0],
        [39.0, 91.5],
        [58.5, 65.0],
        [99.5, 54.6],
        [141.5, 66.8],
    ];
    let mut circ = sight::scene::CircleSpec { rim: Default::default(), diameter: None, sigma: None, orientation: None };
    circ.rim.insert("d".into(), rim.to_vec());
    let mut sc = Scene { version: Some(1), ..Default::default() };
    sc.views.insert("d".into(), ViewSpec { frame: Some("disc.png".into()), size: Some([200.0, 200.0]), ..Default::default() });
    sc.circles.insert("c".into(), circ);
    let cpath = format!("{DIR}/c.json");
    let text = sight::json::to_string(&sc).unwrap();
    println!("CIRCLE {text}");
    std::fs::write(&cpath, &text).unwrap();
    let mut rim_args: Vec<String> = vec!["snap".into(), disc.clone()];
    rim_args.extend(rim.iter().map(|p| format!("{},{}", p[0], p[1])));
    rim_args.extend(["--mode".to_string(), "rim".to_string()]);
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let more: Vec<Vec<String>> = vec![
        rim_args,
        s(&["snap", &cpath, "d", "--circle", "c"]),
        s(&["snap", &cpath, "d", "--circle", "c", "--apply"]),
        s(&["snap", &cpath, "e", "--circle", "c"]),
        s(&["snap", &bar, "71,100", "100,101", "--mode", "edge-pair"]),
        s(&["snap", &bar, "71,100", "100,101", "--mode", "edge-pair", "--along", "40", "--polarity", "opposite"]),
        s(&["snap", &bar, "71,100", "100,101", "--mode", "edge-pair", "--polarity", "rising"]),
        s(&["snap", &bar, "71,100", "100,101", "--mode", "edge-pair", "--along", "z"]),
        s(&["snap", &bar, "3,3", "--mode", "edge"]),
    ];
    for (i, args) in more.iter().enumerate() {
        let a = sight::cli::parse(args);
        show(&format!("more{i}"), sight::snap::run(&a, &ctx));
    }
    println!("circle saved {}", fnv(&std::fs::read(&cpath).unwrap()));
}

/// A light shape on a dark ground, supersampled 4x.
fn covered(inside: impl Fn(f64, f64) -> bool) -> Img {
    let mut img = Img::new(200, 200, [0, 0, 0]);
    for y in 0..200 {
        for x in 0..200 {
            let mut hits = 0u32;
            for sy in 0..4 {
                for sx in 0..4 {
                    let px = x as f64 - 0.5 + (sx as f64 + 0.5) / 4.0;
                    let py = y as f64 - 0.5 + (sy as f64 + 0.5) / 4.0;
                    if inside(px, py) {
                        hits += 1;
                    }
                }
            }
            let v = (40 + hits * 10) as u8;
            img.set(x as i64, y as i64, [v, v, v]);
        }
    }
    img
}

fn sc_unsolved() -> Scene {
    scene()
}
