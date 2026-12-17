use sight::blueprint::{render_svg, write_svg, xml_escape, BlueprintOpts, BlueprintTheme};
use sight::cli::parse;
use sight::geom::Camera;
use sight::image::{load, save_png, Img};
use sight::json::json;
use sight::json::IndexMap;
use sight::look::{look, write_svg_if_requested};
use sight::priors::{strip_bom, Priors};
use sight::scene::{
    BarSpec, CircleSpec, LevelSpec, MeasureSpec, MeasureState, Scene, ShadowSpec, State, VerticalSpec,
    ViewSpec,
};
use std::f64::consts::TAU;

fn make_temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("sight-f3-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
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

fn slice_group<'a>(svg: &'a str, id: &str) -> &'a str {
    let start_pat = format!("<g id=\"{id}\"");
    let s = svg.find(&start_pat).unwrap_or_else(|| panic!("missing group {id}"));
    let rest = &svg[s..];
    let e = rest.find("</g>").unwrap_or_else(|| panic!("unclosed group {id}"));
    &rest[..e + 4]
}

#[test]
fn svg_blueprint_renders_all_layers_deterministically_with_xml_escaping() {
    let dir = make_temp_dir("svg-full");
    let frame = dir.join("frame.png");
    save_png(&Img::new(1280, 720, [24, 32, 44]), &frame.to_string_lossy()).unwrap();
    let scene_path = dir.join("scene.json").to_string_lossy().into_owned();
    let (sc, solved) = synthetic_solved_scene(Some("frame.png".into()));

    let opts = BlueprintOpts {
        vec_scale: 12.0,
        grid_step_px: None,
        embed_image: false,
        theme: BlueprintTheme::Dark,
    };
    let svg1 = render_svg(&sc, &scene_path, Some("v<&1>"), Some(&solved), &opts).unwrap();
    let svg2 = render_svg(&sc, &scene_path, Some("v<&1>"), Some(&solved), &opts).unwrap();
    assert_eq!(svg1, svg2);

    assert!(svg1.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
    assert!(svg1.trim_end().ends_with("</svg>"));

    for id in ["backdrop", "grid", "horizon", "circles", "shadows", "measures", "occluded", "picks", "hud"] {
        let g = slice_group(&svg1, id);
        assert!(g.starts_with(&format!("<g id=\"{id}\"")));
    }

    let circles_g = slice_group(&svg1, "circles");
    assert!(circles_g.contains("<path data-circle=\"pad_ring\" d=\"M "));
    assert!(circles_g.contains(" Z\""));
    assert!(circles_g.contains("pad_ring \u{00d8}4.000 \u{00b1} 0.012m"));

    let measures_g = slice_group(&svg1, "measures");
    assert!(measures_g.contains("6.000 \u{00b1} 0.015m"));
    assert!(measures_g.contains("90.0\u{00b0} \u{00b1} 0.4\u{00b0}"));
    assert!(measures_g.contains(" A "));
    assert!(measures_g.contains("span &lt;A&amp;B&gt;"));

    let shadows_g = slice_group(&svg1, "shadows");
    assert!(shadows_g.contains("SUN EL 42.5\u{00b0}"));
    assert!(shadows_g.contains("stroke-dasharray=\"7,4\""));

    let occluded_g = slice_group(&svg1, "occluded");
    assert!(occluded_g.contains("occluded_hook"));
    assert!(occluded_g.contains("hidden_bolt"));
    assert!(occluded_g.contains("stroke-dasharray=\"4,3\""));

    let picks_g = slice_group(&svg1, "picks");
    assert!(picks_g.contains("A&lt;base&gt;&amp;&quot;0&quot;"));
    assert!(picks_g.contains("marker-end=\"url(#arr-"));
    assert!(!picks_g.contains("A<base>&\"0\""));

    let hud_g = slice_group(&svg1, "hud");
    assert!(hud_g.contains("1280 x 720 px"));
    assert!(hud_g.contains("v&lt;&amp;1&gt;"));
    assert!(hud_g.contains("rail-standard.gauge"));
    assert!(hud_g.contains("pad &lt;alpha&gt; &amp; &quot;west&quot;"));

    let horizon_g = slice_group(&svg1, "horizon");
    assert!(horizon_g.contains("HORIZON | TILT"));

    let light_opts = BlueprintOpts { theme: BlueprintTheme::Light, embed_image: true, ..opts.clone() };
    let out_svg = dir.join("out").join("sheet.svg").to_string_lossy().into_owned();
    let meta = write_svg(&sc, &scene_path, Some("v<&1>"), &out_svg, Some(&solved), &light_opts).unwrap();
    assert_eq!(meta["ok"], json!(true));
    assert_eq!(meta["theme"], json!("light"));
    let written = std::fs::read_to_string(&out_svg).unwrap();
    assert!(written.contains("data:image/png;base64,"));
    assert!(written.contains("#fafbfc"));
    assert_ne!(written, svg1);

    let hook_svg = dir.join("hook.svg").to_string_lossy().into_owned();
    let args = parse(&[
        "look".into(),
        scene_path.clone(),
        "v<&1>".into(),
        "--svg".into(),
        hook_svg.clone(),
        "--theme".into(),
        "light".into(),
    ]);
    let hook_res = write_svg_if_requested(&sc, &scene_path, "v<&1>", Some(&solved), &args).unwrap().unwrap();
    assert_eq!(hook_res["ok"], json!(true));
    assert_eq!(hook_res["theme"], json!("light"));
    assert!(std::path::Path::new(&hook_svg).exists());

    assert_eq!(xml_escape("a<b>c&d\"e'f"), "a&lt;b&gt;c&amp;d&quot;e&apos;f");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn strip_bom_and_bom_prefixed_priors_load_cleanly() {
    assert_eq!(strip_bom("\u{feff}{\"ok\":true}"), "{\"ok\":true}");
    assert_eq!(strip_bom("{\"ok\":true}"), "{\"ok\":true}");

    let bom_json = "\u{feff}{\"objects\":{\"custom-jig\":{\"category\":\"industrial\",\"name\":\"Calibration jig\",\"length\":1.750,\"sigma\":0.004,\"basis\":\"standard\"}}}";
    let parsed = Priors::from_json(bom_json).unwrap();
    let known = parsed.length(&json!("custom-jig.length")).unwrap();
    assert!((known.meters - 1.750).abs() < 1e-9);
    assert_eq!(known.sigma, Some(0.004));

    let dir = make_temp_dir("bom-priors");
    let pfile = dir.join("custom_bom.json");
    let mut bytes = vec![0xEF, 0xBB, 0xBF];
    bytes.extend_from_slice(
        br#"{"objects":{"test-beam-bom":{"length":4.25,"sigma":0.01,"basis":"standard"}}}"#,
    );
    std::fs::write(&pfile, bytes).unwrap();

    let loaded = Priors::load(&[pfile.to_string_lossy().into_owned()]).unwrap();
    let k = loaded.length(&json!("test-beam-bom.length")).unwrap();
    assert!((k.meters - 4.25).abs() < 1e-9);
    assert_eq!(k.sigma, Some(0.01));
    assert!(loaded.objects.contains_key("rail-standard"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn published_industrial_rail_aerospace_priors_resolve_accurately() {
    let priors = Priors::load(&[]).unwrap();

    let cases: &[(&str, &str, f64, f64, &str)] = &[
        ("rail-standard", "width", 1.435, 0.005, "standard"),
        ("rail-standard", "gauge", 1.435, 0.005, "standard"),
        ("rail-standard", "railhead_width", 0.073, 0.005, "standard"),
        ("rail-crosstie-us", "length", 2.591, 0.02, "standard"),
        ("rail-crosstie-us", "width", 0.229, 0.02, "standard"),
        ("rail-crosstie-us", "height", 0.178, 0.02, "standard"),
        ("rail-crosstie-us", "spacing", 0.495, 0.02, "standard"),
        ("rocket-hull-9m", "diameter", 9.00, 0.03, "manufacturer"),
        ("rocket-hull-3-7m", "diameter", 3.66, 0.02, "manufacturer"),
        ("tower-crane-mast-2m", "width", 2.00, 0.05, "typical"),
        ("tower-crane-mast-2m", "height", 3.00, 0.05, "typical"),
        ("jersey-barrier-32in", "height", 0.813, 0.02, "standard"),
        ("jersey-barrier-32in", "width", 0.610, 0.02, "standard"),
        ("jersey-barrier-32in", "length", 3.048, 0.02, "standard"),
        ("parking-stall-9x18", "width", 2.743, 0.12, "typical"),
        ("parking-stall-9x18", "length", 5.486, 0.12, "typical"),
    ];

    for &(id, dim, expected_m, expected_sigma, expected_basis) in cases {
        let obj = priors.objects.get(id).unwrap_or_else(|| panic!("missing prior {id}"));
        assert_eq!(obj.basis.as_deref(), Some(expected_basis), "basis mismatch for {id}");
        let k =
            priors.length(&json!(format!("{id}.{dim}"))).unwrap_or_else(|e| panic!("failed {id}.{dim}: {e}"));
        assert!((k.meters - expected_m).abs() < 1e-9, "meters mismatch for {id}.{dim}: {}", k.meters);
        assert!(
            (k.sigma.unwrap() - expected_sigma).abs() < 1e-9,
            "sigma mismatch for {id}.{dim}: {:?}",
            k.sigma
        );
    }
}

#[test]
fn look_png_draws_fitted_360_degree_circle_rim_ellipse() {
    let dir = make_temp_dir("look-circle");
    let frame = dir.join("a.png");
    let (w, h) = (640usize, 480usize);
    save_png(&Img::new(w, h, [20, 22, 26]), &frame.to_string_lossy()).unwrap();

    let cam = Camera::look_at([0.0, -10.0, 6.0], [0.0, 0.0, 0.0], 700.0, w as f64 * 0.5, h as f64 * 0.5);
    let ctr = [0.0, 0.0, 0.0];
    let rad = 2.0;

    let mut rim_pts = vec![];
    for k in 0..12 {
        let t = k as f64 / 12.0 * TAU;
        rim_pts.push(cam.project(&[ctr[0] + rad * t.cos(), ctr[1] + rad * t.sin(), ctr[2]]).0);
    }

    let mut views = IndexMap::new();
    views.insert(
        "a".to_string(),
        ViewSpec { frame: Some("a.png".into()), size: Some([w as f64, h as f64]), ..Default::default() },
    );

    let mut circles = IndexMap::new();
    let mut rim_map = IndexMap::new();
    rim_map.insert("a".to_string(), rim_pts);
    circles.insert(
        "ring".to_string(),
        CircleSpec { rim: rim_map, diameter: Some(json!(4.0)), sigma: Some(0.01), orientation: None },
    );

    let mut st = State { solves: 1, ..Default::default() };
    st.cameras.insert("a".to_string(), cam);
    st.positions.insert("ring.center".to_string(), ctr);
    st.radii.insert("ring".to_string(), rad);

    let sc = Scene { views, circles, state: Some(st), ..Default::default() };
    let scene_path = dir.join("scene.json").to_string_lossy().into_owned();
    let out_png = dir.join("look-a.png").to_string_lossy().into_owned();
    let res = look(&sc, &scene_path, "a", None, None, Some(&out_png)).unwrap();
    assert_eq!(res["ok"], json!(true));
    let marks = res["marks"].as_array().unwrap();
    assert!(marks.iter().any(|m| m["kind"] == "circle" && m["name"] == "ring"));

    let rendered = load(&out_png).unwrap();
    assert_eq!(rendered.w, w);
    assert_eq!(rendered.h, h);

    let mut teal_hits = 0usize;
    let samples = 36usize;
    for k in 0..samples {
        let t = k as f64 / samples as f64 * TAU;
        let q = cam.project(&[ctr[0] + rad * t.cos(), ctr[1] + rad * t.sin(), ctr[2]]).0;
        let cx = q[0].round() as isize;
        let cy = q[1].round() as isize;
        let mut found = false;
        for dy in -2..=2 {
            for dx in -2..=2 {
                let (px, py) = (cx + dx, cy + dy);
                if px >= 0 && py >= 0 && (px as usize) < rendered.w && (py as usize) < rendered.h {
                    let c = rendered.get(px as usize, py as usize);
                    if c[1] > 170 && c[2] > 160 && c[0] < 130 {
                        found = true;
                    }
                }
            }
        }
        if found {
            teal_hits += 1;
        }
    }
    assert!(teal_hits >= 32, "expected teal circle rim pixels around 360 deg, got {teal_hits}/{samples}");

    let _ = std::fs::remove_dir_all(&dir);
}
