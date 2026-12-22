//! Prints what `src/blueprint_tests.blood` and `src/look_tests.blood` assert.
use sight::blueprint::{render_svg, BlueprintOpts, BlueprintTheme};
use sight::geom::Camera;
use sight::image::{save_png, Img};
use sight::json::json;
use sight::json::IndexMap;
use sight::look::{look, look_plate};
use sight::scene::{
    BarSpec, CircleSpec, LevelSpec, MeasureSpec, MeasureState, Scene, ShadowSpec, State, VerticalSpec,
    ViewSpec,
};
use std::f64::consts::TAU;

fn fnv(b: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &c in b {
        h = (h ^ c as u64).wrapping_mul(1099511628211);
    }
    h
}

fn synthetic_solved_scene(frame_path: Option<String>) -> (Scene, sight::json::Value) {
    let (w, h) = (1280.0, 720.0);
    let cam = Camera::look_at([0.0, -18.0, 4.5], [0.0, 0.0, 1.0], 1100.0, w * 0.5, h * 0.5);

    let p_a = [-3.0, 0.0, 0.0];
    let p_b = [3.0, 0.0, 0.0];
    let p_c = [3.0, 4.0, 0.0];
    let p_top = [-3.0, 0.0, 3.0];
    let p_tip = [-0.5, 1.5, 0.0];
    let p_occ = [0.0, 2.5, 2.2];
    let c_ctr = [0.0, 0.0, 0.0];
    let c_rad = 2.0;

    let qa = cam.project(&p_a).0;
    let qb = cam.project(&p_b).0;
    let qc = cam.project(&p_c).0;
    let qtop = cam.project(&p_top).0;
    let qtip = cam.project(&p_tip).0;

    let mut views = IndexMap::new();
    views.insert(
        "v<&1>".to_string(),
        ViewSpec { frame: frame_path, size: Some([w, h]), ..Default::default() },
    );

    let mut points: IndexMap<String, IndexMap<String, sight::json::Value>> = IndexMap::new();
    let mut add_pt = |name: &str, q: [f64; 2]| {
        let mut m = IndexMap::new();
        m.insert("v<&1>".to_string(), json!([q[0], q[1]]));
        points.insert(name.to_string(), m);
    };
    add_pt("A<base>&\"0\"", [qa[0] + 1.8, qa[1] - 0.9]);
    add_pt("B", qb);
    add_pt("C", qc);
    add_pt("mast_top", qtop);
    add_pt("shadow_tip", qtip);

    let mut rim_pts = vec![];
    for k in 0..12 {
        let t = k as f64 / 12.0 * TAU;
        let p3 = [c_ctr[0] + c_rad * t.cos(), c_ctr[1] + c_rad * t.sin(), c_ctr[2]];
        rim_pts.push(cam.project(&p3).0);
    }
    let mut circles = IndexMap::new();
    let mut rim_map = IndexMap::new();
    rim_map.insert("v<&1>".to_string(), rim_pts);
    circles.insert(
        "pad_ring".to_string(),
        CircleSpec {
            rim: rim_map,
            diameter: Some(json!("rocket-hull-3-7m.diameter")),
            sigma: Some(0.02),
            orientation: None,
        },
    );

    let mut level = IndexMap::new();
    level.insert("ground".to_string(), LevelSpec::List(vec!["A<base>&\"0\"".into(), "B".into(), "C".into()]));

    let mut st = State { solves: 1, ..Default::default() };
    st.cameras.insert("v<&1>".to_string(), cam);
    st.positions.insert("A<base>&\"0\"".to_string(), p_a);
    st.positions.insert("B".to_string(), p_b);
    st.positions.insert("C".to_string(), p_c);
    st.positions.insert("mast_top".to_string(), p_top);
    st.positions.insert("shadow_tip".to_string(), p_tip);
    st.positions.insert("occluded_hook".to_string(), p_occ);
    st.positions.insert("pad_ring.center".to_string(), c_ctr);
    st.radii.insert("pad_ring".to_string(), c_rad);
    st.measures
        .insert("span <A&B>".to_string(), MeasureState { value: 6.0, error_m: 0.015, history: vec![] });
    st.measures.insert("corner_ang".to_string(), MeasureState { value: 90.0, error_m: 0.4, history: vec![] });

    let sc = Scene {
        version: Some(1),
        site: Some("pad <alpha> & \"west\"".into()),
        views,
        points,
        circles,
        level,
        vertical: vec![VerticalSpec::Pair(["A<base>&\"0\"".into(), "mast_top".into()])],
        bars: vec![BarSpec {
            name: Some("rail".into()),
            a: "A<base>&\"0\"".into(),
            b: "B".into(),
            length: json!("rail-standard.gauge"),
            sigma: Some(0.005),
        }],
        shadows: vec![ShadowSpec {
            top: "mast_top".into(),
            tip: "shadow_tip".into(),
            view: "v<&1>".into(),
            sigma_deg: Some(0.5),
            group: None,
        }],
        measures: vec![
            MeasureSpec {
                name: Some("span <A&B>".into()),
                kind: "distance".into(),
                a: "A<base>&\"0\"".into(),
                b: Some("B".into()),
                c: None,
                truth: None,
            },
            MeasureSpec {
                name: Some("corner_ang".into()),
                kind: "angle".into(),
                a: "A<base>&\"0\"".into(),
                b: Some("B".into()),
                c: Some("C".into()),
                truth: None,
            },
        ],
        state: Some(st),
        ..Default::default()
    };

    let q_bp = cam.project(&[1.2, 1.5, 1.8]).0;
    let q_bp_ground = cam.project(&[1.2, 1.5, 0.0]).0;
    let solved = json!({
        "sun": { "elevationDeg": 42.5, "azimuthDeg": 210.0 },
        "circles": [{ "name": "pad_ring", "diameterM": 4.0, "errorM": 0.012 }],
        "measures": [
            { "name": "span <A&B>", "value": 6.0, "errorM": 0.015, "unit": "m" },
            { "name": "corner_ang", "value": 90.0, "errorDeg": 0.4, "unit": "deg" }
        ],
        "backprojections": {
            "v<&1>": {
                "hidden_bolt": { "at": [q_bp[0], q_bp[1]], "ground": [q_bp_ground[0], q_bp_ground[1]] }
            }
        }
    });

    (sc, solved)
}

fn measure(kind: &str, a: &str, b: Option<&str>, c: Option<&str>) -> MeasureSpec {
    MeasureSpec {
        name: None,
        kind: kind.into(),
        a: a.into(),
        b: b.map(Into::into),
        c: c.map(Into::into),
        truth: None,
    }
}

/// The frame both suites draw over: a gradient, so a crop shows where it was taken.
fn gradient(w: usize, h: usize) -> Img {
    let mut img = Img::new(w, h, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            img.set(x as i64, y as i64, [(x / 8) as u8, (y / 6) as u8, ((x + y) / 12) as u8]);
        }
    }
    img
}

fn main() {
    let dir = std::path::Path::new("/tmp/sight_blueprint_tests");
    std::fs::create_dir_all(dir).unwrap();
    save_png(&gradient(1280, 720), "/tmp/sight_blueprint_tests/frame.png").unwrap();
    let scene_path = "/tmp/sight_blueprint_tests/scene.json";
    let a_name = "A<base>&\"0\"";

    let (full, solved) = synthetic_solved_scene(Some("frame.png".into()));

    // No solution: rims fit their own ellipses and picks carry no residual.
    let mut bare = full.clone();
    bare.state = None;
    bare.site = None;

    // Every measure kind, from the state alone, with a vertical circle and no frame file.
    let mut kinds = full.clone();
    kinds.views.get_mut("v<&1>").unwrap().frame = Some("missing \"frame\".png".into());
    kinds.circles.get_mut("pad_ring").unwrap().orientation = Some("Vertical".into());
    kinds.measures = vec![
        measure("x", "C", None, None),
        measure("y", "C", None, None),
        measure("z", "mast_top", None, None),
        measure("height", "mast_top", None, None),
        measure("height", a_name, Some("mast_top"), None),
        measure("rise", a_name, Some("mast_top"), None),
        measure("length", a_name, Some("C"), None),
        measure("plan", a_name, Some("C"), None),
        measure("diameter", "pad_ring", None, None),
        measure("angle3d", a_name, Some("B"), Some("mast_top")),
        measure("angle", "C", Some("B"), Some(a_name)),
        measure("area", "B", Some("C"), None),
    ];
    kinds.datum = Some("B".into());
    kinds.level.clear();

    for (tag, sc) in [("full", &full), ("bare", &bare), ("kinds", &kinds)] {
        println!("SCENE {tag} {}", sight::json::to_string(sc).unwrap());
    }
    println!("SOLVED {}", sight::json::to_string(&solved).unwrap());

    let base = BlueprintOpts::default();
    let light = BlueprintOpts { theme: BlueprintTheme::Light, embed_image: true, vec_scale: 12.0, ..base.clone() };
    let coarse = BlueprintOpts { grid_step_px: Some(130.0), vec_scale: 3.5, ..base.clone() };
    for (tag, sc) in [("full", &full), ("bare", &bare), ("kinds", &kinds)] {
        for (name, opts) in [("base", &base), ("light", &light), ("coarse", &coarse)] {
            for (with, v) in [("solved", Some(&solved)), ("plain", None)] {
                let svg = render_svg(sc, scene_path, Some("v<&1>"), v, opts).unwrap();
                println!("SVG {tag} {name} {with} {} {}", svg.len(), fnv(svg.as_bytes()));
                if let Ok(dump) = std::env::var("DUMP") {
                    std::fs::write(format!("{dump}/{tag}-{name}-{with}.svg"), svg).unwrap();
                }
            }
        }
    }
    for (tag, sc, view) in [("noview", &full, Some("nope")), ("empty", &Scene::default(), None)] {
        println!("ERR {tag} {}", render_svg(sc, scene_path, view, None, &base).unwrap_err());
    }
    let mut nosize = bare.clone();
    nosize.views.get_mut("v<&1>").unwrap().size = None;
    nosize.views.get_mut("v<&1>").unwrap().frame = None;
    println!("ERR nosize {}", render_svg(&nosize, scene_path, None, None, &base).unwrap_err());

    let out = "/tmp/sight_blueprint_tests/look.png";
    for (tag, sc) in [("full", &full), ("bare", &bare), ("kinds", &kinds)] {
        let mut sc = sc.clone();
        sc.views.get_mut("v<&1>").unwrap().frame = Some("frame.png".into());
        for (name, at, radius) in [
            ("whole", None, None),
            ("zoom", Some([400.0, 500.0]), None),
            ("edge", Some([3.0, 7.0]), Some(41.0)),
            ("tiny", Some([640.5, 360.25]), Some(6.0)),
        ] {
            let res = look(&sc, scene_path, "v<&1>", at, radius, Some(out)).unwrap();
            println!("LOOK {tag} {name} {} {}", fnv(&std::fs::read(out).unwrap()), sight::json::to_string(&res).unwrap());
        }
        let targets = vec![
            ("one".to_string(), [400.0, 500.0]),
            ("two".to_string(), [1275.0, 4.0]),
            ("a long target name that will not fit".to_string(), [640.0, 360.0]),
        ];
        let res = look_plate(&sc, scene_path, "v<&1>", &targets, 55.0, Some(out)).unwrap();
        println!("PLATE {tag} {} {}", fnv(&std::fs::read(out).unwrap()), sight::json::to_string(&res).unwrap());
    }
}
