//! Single-observation edge and silhouette factors, and one-sided bounds.
use sight::geom::{add, cross, dot, norm, sub, unit, Camera, Rng, V2, V3};
use sight::json::{json, IndexMap, Value};
use sight::priors::Priors;
use sight::problem::{Class, Compiled, Problem, Start};
use sight::scene::Scene;
use sight::solve::{self, Fit};

const W: f64 = 1920.0;
const H: f64 = 1080.0;
const F: f64 = 1600.0;

const POINTS: [(&str, V3); 11] = [
    ("a", [0.0, 0.0, 0.0]),
    ("b", [20.0, 0.0, 0.0]),
    ("c", [20.0, 12.0, 0.0]),
    ("d", [0.0, 12.0, 0.0]),
    ("ta", [0.0, 0.0, 6.0]),
    ("tb", [20.0, 0.0, 6.0]),
    ("tc", [20.0, 12.0, 6.0]),
    ("td", [0.0, 12.0, 6.0]),
    ("cap", [10.0, 6.0, 6.0]),
    ("p0", [5.0, 4.0, 2.0]),
    ("p1", [15.0, 8.0, 4.0]),
];

fn truth(name: &str) -> V3 {
    POINTS.iter().find(|p| p.0 == name).unwrap().1
}

fn cameras() -> Vec<(&'static str, Camera)> {
    let target = [10.0, 6.0, 3.0];
    vec![
        ("A", Camera::look_at([-12.0, -30.0, 16.0], target, F, W / 2.0, H / 2.0)),
        ("B", Camera::look_at([42.0, -14.0, 20.0], target, F, W / 2.0, H / 2.0)),
        ("C", Camera::look_at([14.0, 44.0, 14.0], target, F, W / 2.0, H / 2.0)),
    ]
}

fn sizes() -> IndexMap<String, [f64; 2]> {
    cameras().iter().map(|(n, _)| (n.to_string(), [W, H])).collect()
}

fn scene_json(noise: f64) -> Value {
    let mut rng = Rng::new(7);
    let mut views = json!({});
    let mut points = json!({});
    for (v, cam) in cameras() {
        views[v] = json!({ "size": [W, H] });
        for (n, x) in POINTS {
            let q = cam.project(&x).0;
            if points.get(n).is_none() {
                points[n] = json!({});
            }
            points[n][v] = json!([q[0] + noise * rng.gauss(), q[1] + noise * rng.gauss()]);
        }
    }
    json!({
        "clickPx": 0.5,
        "views": views,
        "points": points,
        "level": { "ground": ["a", "b", "c", "d"], "roof": ["ta", "tb", "tc", "td", "cap"] },
        "vertical": [["a", "ta"], ["b", "tb"], ["c", "tc"], ["d", "td"]],
        "bars": [{ "a": "a", "b": "b", "length": 20.0, "sigma": 0.01 }],
        "origin": "a",
        "xAxis": "b",
    })
}

fn decode(v: &Value) -> Scene {
    sight::json::from_value(v.clone()).unwrap()
}

fn priors() -> Priors {
    Priors::load(&[]).unwrap()
}

fn fit(v: &Value) -> Fit {
    solve::fit(&decode(v), &sizes(), &priors(), false, None).unwrap()
}

fn report(v: &Value) -> Value {
    solve::report(&decode(v), &sizes(), &priors(), false).unwrap().json
}

fn refusal(v: &Value) -> String {
    match Compiled::new(&decode(v), &sizes(), &priors()) {
        Ok(_) => panic!("expected a refusal"),
        Err(e) => e.to_string(),
    }
}

fn at(f: &Fit, name: &str) -> V3 {
    f.at(f.c.ref_index[name])
}

fn length(f: &Fit, a: &str, b: &str) -> f64 {
    norm(&sub(&at(f, a), &at(f, b)))
}

fn diameter(f: &Fit) -> f64 {
    2.0 * f.p[f.prob.cyl_rad_idx[0]]
}

/// True silhouette of a cylinder from `p` to `q`, with the image direction into the body.
fn silhouette(cam: &Camera, p: V3, q: V3, r: f64, side: f64) -> (Vec<V2>, V2) {
    let axis = unit(&sub(&q, &p));
    let e = sub(&p, &cam.center());
    let perp = add(&e, &axis, -dot(&e, &axis));
    let d = norm(&perp);
    let u = unit(&perp);
    let v = cross(&axis, &u);
    let s = r / d;
    let out = add(&u.map(|x| -x * s), &v, -side * (1.0 - s * s).sqrt());
    let foot = add(&p, &out, r);
    let len = norm(&sub(&q, &p));
    let px: Vec<V2> = [0.1, 0.5, 0.9].iter().map(|t| cam.project(&add(&foot, &axis, t * len)).0).collect();
    let mid = cam.project(&add(&p, &axis, 0.5 * len)).0;
    (px.clone(), [mid[0] - px[1][0], mid[1] - px[1][1]])
}

fn tank(view: usize, side: f64) -> (Vec<V2>, V2) {
    silhouette(&cameras()[view].1, [10.0, 6.0, 0.0], [10.0, 6.0, 6.0], 2.0, side)
}

fn along(cam: &Camera, a: &str, b: &str) -> Vec<V2> {
    let (a, b) = (truth(a), truth(b));
    [0.2, 0.5, 0.8].iter().map(|t| cam.project(&add(&a, &sub(&b, &a), *t)).0).collect()
}

fn edge(a: &str, b: &str) -> Value {
    let mut seen = json!({});
    for (v, cam) in cameras() {
        seen[v] = json!({ "px": along(&cam, a, b), "sigmaPx": 0.5 });
    }
    json!({ "a": a, "b": b, "seen": seen })
}

#[test]
fn one_silhouette_fixes_an_anchored_cylinder() {
    for side in [-1.0, 1.0] {
        let (px, inside) = tank(0, side);
        let mut s = scene_json(0.0);
        s["cylinders"] = json!({ "tank": { "axisPoint": "cap", "silhouettes": { "A": [{ "px": px }] } } });
        let out = report(&s);
        let cy = &out["cylinders"][0];
        assert!((cy["diameterM"].as_f64().unwrap() - 4.0).abs() < 0.005, "{cy:?}");
        assert!(cy["errorM"].as_f64().unwrap() > 0.0);
        assert!(cy["rmsPx"].as_f64().unwrap() < 0.01);
        assert_eq!(cy["silhouettes"].as_u64(), Some(1));

        // A single pixel is one row and is enough.
        s["cylinders"]["tank"]["silhouettes"]["A"] = json!([{ "px": px[1], "inside": inside }]);
        let f = fit(&s);
        assert_eq!(f.labels.iter().filter(|l| l.class == Class::Cylinder).count(), 1);
        assert!((diameter(&f) - 4.0).abs() < 0.005);

        // One limb of a pair means the same thing.
        s["cylinders"] = json!({ "tank": { "axisPoint": "cap", "limbs": { "A": [[px[0], px[2]]] } } });
        assert!((diameter(&fit(&s)) - 4.0).abs() < 0.005);
    }
}

#[test]
fn a_known_diameter_on_one_silhouette_gives_scale() {
    let (px, _) = tank(1, 1.0);
    let mut s = scene_json(0.0);
    s["bars"] = json!([]);
    s["cylinders"] = json!({ "tank": {
        "axisPoint": "cap", "diameter": 4.0, "sigma": 0.01, "silhouettes": { "B": [{ "px": px }] }
    } });
    assert!((length(&fit(&s), "a", "b") - 20.0).abs() < 0.02);
}

#[test]
fn silhouettes_from_several_views_place_a_free_cylinder() {
    let mut s = scene_json(0.0);
    let mut seen = json!({});
    for (i, (v, _)) in cameras().iter().enumerate() {
        let (px, inside) = tank(i, if i == 1 { -1.0 } else { 1.0 });
        seen[*v] = json!([{ "px": px, "inside": inside }]);
    }
    s["cylinders"] = json!({ "tank": { "silhouettes": seen } });
    let f = fit(&s);
    assert!((diameter(&f) - 4.0).abs() < 0.01, "{}", diameter(&f));
    let [x, y] = f.prob.cyl_center_xy(&f.c, &f.p, 0);
    assert!((x - 10.0).hypot(y - 6.0) < 0.01);

    // A limb pair in one view and a lone silhouette in another.
    let (l, _) = tank(0, 1.0);
    let (r, _) = tank(0, -1.0);
    let (px, _) = tank(1, 1.0);
    s["cylinders"] = json!({ "tank": {
        "limbs": { "A": [[l[0], l[2]], [r[0], r[2]]] }, "silhouettes": { "B": [{ "px": px }] }
    } });
    assert!((diameter(&fit(&s)) - 4.0).abs() < 0.01);
}

#[test]
fn underdetermined_free_cylinders_are_refused() {
    let (px, inside) = tank(0, 1.0);
    let mut s = scene_json(0.0);
    s["cylinders"] = json!({ "tank": { "silhouettes": { "A": [{ "px": px }] } } });
    assert!(refusal(&s).contains("inside"));
    s["cylinders"]["tank"]["silhouettes"]["A"][0]["inside"] = json!(inside);
    assert!(refusal(&s).contains("too few silhouettes"));
    s["cylinders"]["tank"]["axisPoint"] = json!("cap");
    s["cylinders"]["tank"]["axisEnds"] = json!(["p0", "p1"]);
    assert!(refusal(&s).contains("axisEnds"));
}

#[test]
fn a_tilted_cylinder_solves_from_one_silhouette() {
    let cam = cameras()[0].1;
    let (px, _) = silhouette(&cam, truth("p0"), truth("p1"), 1.2, -1.0);
    let mut s = scene_json(0.0);
    s["cylinders"] = json!({ "pipe": { "axisEnds": ["p0", "p1"], "silhouettes": { "A": [{ "px": px }] } } });
    let out = report(&s);
    let cy = &out["cylinders"][0];
    assert!((cy["diameterM"].as_f64().unwrap() - 2.4).abs() < 0.005, "{cy:?}");
    assert!((cy["axis"][1][2].as_f64().unwrap() - 4.0).abs() < 0.005);

    let (other, _) = silhouette(&cam, truth("p0"), truth("p1"), 1.2, 1.0);
    s["cylinders"] = json!({ "pipe": {
        "axisEnds": ["p0", "p1"], "limbs": { "A": [[px[0], px[2]], [other[0], other[2]]] }
    } });
    assert!((diameter(&fit(&s)) - 2.4).abs() < 0.005);
}

#[test]
fn a_corner_seen_only_through_edges_is_recovered() {
    let mut s = scene_json(0.0);
    s["points"].as_object_mut().unwrap().shift_remove("tc");
    s["level"] = json!({ "ground": ["a", "b", "c", "d"] });
    s["vertical"] = json!([]);
    s["edges"] = json!([edge("tb", "tc"), edge("tc", "td"), edge("c", "tc")]);
    let f = fit(&s);
    assert!(norm(&sub(&at(&f, "tc"), &truth("tc"))) < 0.01, "{:?}", at(&f, "tc"));
    let out = report(&s);
    assert_eq!(out["edges"][0]["samples"].as_u64(), Some(9));
    assert!(out["edges"][0]["rmsPx"].as_f64().unwrap() < 0.01);
}

#[test]
fn edges_in_other_views_give_a_single_pick_its_depth() {
    let mut s = scene_json(0.0);
    s["points"]["p1"].as_object_mut().unwrap().retain(|k, _| k == "A");
    s["edges"] = json!([edge("p0", "p1"), edge("tb", "p1")]);
    let f = fit(&s);
    assert!(f.prob.orphans.is_empty());
    assert!(norm(&sub(&at(&f, "p1"), &truth("p1"))) < 0.01, "{:?}", at(&f, "p1"));
}

#[test]
fn single_pixels_on_an_edge_give_a_single_pick_its_depth() {
    let lone = |a: &str, b: &str| {
        let mut e = edge(a, b);
        for (v, _) in cameras() {
            e["seen"][v]["px"] = e["seen"][v]["px"][1].clone();
        }
        e
    };
    let mut s = scene_json(0.0);
    s["points"]["p1"].as_object_mut().unwrap().retain(|k, _| k == "A");
    s["edges"] = json!([lone("p0", "p1")]);
    let f = fit(&s);
    assert!(f.prob.orphans.is_empty());
    assert!(norm(&sub(&at(&f, "p1"), &truth("p1"))) < 0.01, "{:?}", at(&f, "p1"));

    // Two single picks joined only to each other leave both depths open.
    s["points"]["p0"].as_object_mut().unwrap().retain(|k, _| k == "A");
    assert_eq!(fit(&s).prob.orphans.len(), 2);
}

fn bounded(noise: f64, bound: Value) -> Value {
    let mut s = scene_json(noise);
    s["bounds"] = json!([bound]);
    s
}

#[test]
fn a_lower_bound_is_honored() {
    let s = bounded(0.5, json!({ "a": "a", "b": "d", "minM": 12.1, "sigmaM": 0.002, "source": "permit" }));
    let out = report(&s);
    let b = &out["bounds"][0];
    assert_eq!(b["status"].as_str(), Some("held"), "{b:?}");
    assert_eq!(b["source"].as_str(), Some("permit"));
    assert!((b["valueM"].as_f64().unwrap() - 12.1).abs() < 0.006, "{b:?}");
    assert_eq!(out["reliability"]["status"].as_str(), Some("conditional"), "{:?}", out["reliability"]);
}

#[test]
fn every_bound_kind_holds_from_either_side() {
    let cases = [
        (json!({ "kind": "rise", "a": "a", "b": "ta", "minM": 6.08 }), 6.08),
        (json!({ "kind": "height", "a": "ta", "maxM": 5.92 }), 5.92),
        (json!({ "kind": "z", "a": "p1", "minM": 4.05 }), 4.05),
        (json!({ "kind": "plan", "a": "a", "b": "tc", "maxM": 23.25 }), 23.25),
        (json!({ "kind": "length", "a": "p0", "b": "p1", "minM": 11.0, "maxM": 12.0 }), 11.0),
    ];
    for (mut bound, want) in cases {
        bound["sigmaM"] = json!(0.005);
        let f = fit(&bounded(0.3, bound.clone()));
        let got = f.prob.bounded_value(&f.c, &f.p, f.c.factors.bounds[0].quantity);
        assert!((got - want).abs() < 0.015, "{bound:?}: {got}");
    }
    let (px, _) = tank(0, 1.0);
    let mut s = bounded(0.3, json!({ "kind": "diameter", "a": "tank", "minM": 4.05, "sigmaM": 0.005 }));
    s["cylinders"] = json!({ "tank": { "axisPoint": "cap", "silhouettes": { "A": [{ "px": px }] } } });
    assert!((diameter(&fit(&s)) - 4.05).abs() < 0.015);
}

#[test]
fn a_bound_the_evidence_satisfies_changes_nothing() {
    let free = fit(&scene_json(0.5));
    let held = fit(&bounded(0.5, json!({ "a": "a", "b": "d", "minM": 5.0, "maxM": 30.0, "sigmaM": 0.1 })));
    assert_eq!(free.dof, held.dof);
    assert_eq!(free.rows.len(), held.rows.len());
    assert!((length(&free, "a", "d") - length(&held, "a", "d")).abs() < 1e-4);
}

#[test]
fn a_contradicted_bound_is_flagged() {
    let out = report(&bounded(0.3, json!({ "a": "a", "b": "d", "minM": 14.0, "sigmaM": 0.1 })));
    assert_eq!(out["bounds"][0]["status"].as_str(), Some("conflict"));
    let blockers = out["reliability"]["blockers"].as_array().unwrap();
    assert!(blockers.iter().any(|b| b.as_str() == Some("boundConflict")));
}

#[test]
fn malformed_bounds_are_refused() {
    let case = |b: Value| refusal(&bounded(0.0, b));
    assert!(case(json!({ "a": "a", "b": "d", "sigmaM": 0.1 })).contains("minM"));
    assert!(case(json!({ "a": "a", "b": "d", "minM": 5.0, "maxM": 4.0, "sigmaM": 0.1 })).contains("exceeds"));
    assert!(case(json!({ "a": "a", "b": "d", "minM": 5.0, "sigmaM": 0.0 })).contains("sigmaM"));
    assert!(case(json!({ "a": "a", "minM": 5.0, "sigmaM": 0.1 })).contains("needs b"));
    assert!(case(json!({ "a": "a", "b": "nope", "minM": 5.0, "sigmaM": 0.1 })).contains("nope"));
    assert!(case(json!({ "kind": "angle", "a": "a", "b": "d", "minM": 5.0, "sigmaM": 0.1 })).contains("kind"));
    let missing = bounded(0.0, json!({ "a": "a", "b": "d", "minM": 5.0 }));
    assert!(sight::json::from_value::<Scene>(missing).is_err());
}

#[test]
fn new_rows_match_their_derivatives() {
    let mut s = scene_json(0.0);
    s["views"]["A"]["k1"] = json!("auto");
    let (px, inside) = tank(0, 1.0);
    let (px1, in1) = tank(1, -1.0);
    let (px2, in2) = tank(2, 1.0);
    let (tilted, _) = silhouette(&cameras()[0].1, truth("p0"), truth("p1"), 1.2, 1.0);
    s["cylinders"] = json!({
        "tank": { "axisPoint": "cap", "silhouettes": { "A": [{ "px": px }] } },
        "free": { "silhouettes": {
            "A": [{ "px": px, "inside": inside }],
            "B": [{ "px": px1, "inside": in1 }],
            "C": [{ "px": px2, "inside": in2 }],
        } },
        "pipe": { "axisEnds": ["p0", "p1"], "silhouettes": { "A": [{ "px": tilted }] } },
    });
    s["edges"] = json!([edge("ta", "tb")]);
    s["bounds"] = json!([
        { "a": "a", "b": "tc", "minM": 30.0, "sigmaM": 0.5 },
        { "kind": "plan", "a": "a", "b": "c", "maxM": 10.0, "sigmaM": 0.5 },
        { "kind": "rise", "a": "p0", "b": "p1", "minM": 3.0, "sigmaM": 0.5 },
        { "kind": "z", "a": "p1", "maxM": 3.0, "sigmaM": 0.5 },
        { "kind": "diameter", "a": "tank", "minM": 5.0, "sigmaM": 0.5 },
    ]);
    let c = Compiled::new(&decode(&s), &sizes(), &priors()).unwrap();
    let start = Start {
        wps: vec![],
        x: c.refs.iter().map(|n| truth(n)).collect(),
        radii: vec![],
        orphans: Default::default(),
        loose: Default::default(),
        notes: vec![],
        ranges: None,
        cams: Some(cameras().iter().map(|(_, c)| *c).collect()),
    };
    let prob = Problem::build(&c, &start, None);
    let mut rng = Rng::new(3);
    let mut p: Vec<f64> = prob.start.iter().map(|x| x + 0.01 * rng.gauss()).collect();
    p[prob.kidx[0].unwrap()] = 0.03;
    let (rows, labels, data_rows) = prob.linearize_sparse(&c, &p, true);
    let mut plain = vec![];
    let res = prob.residuals(&c, &p, Some(&mut plain));
    assert_eq!(rows.len(), res.len());
    assert_eq!(labels[data_rows].class, Class::Gauge);
    let mine: Vec<usize> = (0..rows.len())
        .filter(|&i| matches!(labels[i].class, Class::Edge | Class::Cylinder | Class::Bound))
        .collect();
    assert_eq!(mine.len(), 9 + 15 + 5);
    for &i in &mine {
        assert_eq!(labels[i].item, plain[i].item);
        assert!((rows[i].res - res[i]).abs() < 1e-9);
    }
    for k in 0..prob.p {
        let h = 3e-6 * p[k].abs().max(1.0);
        let (mut hi, mut lo) = (p.clone(), p.clone());
        hi[k] += h;
        lo[k] -= h;
        let (hi, lo) = (prob.residuals(&c, &hi, None), prob.residuals(&c, &lo, None));
        for &i in &mine {
            let want = (hi[i] - lo[i]) / (2.0 * h);
            let got: f64 = rows[i].entries.iter().filter(|e| e.0 == k).map(|e| e.1).sum();
            assert!(
                (want - got).abs() < 1e-3 * want.abs().max(1.0),
                "{} col {k}: {got} vs {want}",
                labels[i].item
            );
        }
    }
}
