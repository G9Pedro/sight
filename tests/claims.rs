//! `subInchReady` needs independent held-out evidence as well as a small sigma.
use sight::geom::{norm, sub, Camera, Rng, V3};
use sight::json::{json, IndexMap, Value};
use sight::priors::Priors;
use sight::scene::holdout::{CheckSpec, HoldoutSpec, Tier};
use sight::scene::*;
use sight::solve;

const SIZE: [f64; 2] = [1920.0, 1440.0];

struct Rig {
    scene: Scene,
    sizes: IndexMap<String, [f64; 2]>,
    truth: IndexMap<String, V3>,
}

fn measure(name: &str, kind: &str, a: &str, b: Option<&str>) -> MeasureSpec {
    MeasureSpec {
        name: Some(name.into()),
        kind: kind.into(),
        a: a.into(),
        b: b.map(Into::into),
        c: None,
        truth: None,
    }
}

/// A surveyed base rectangle and eight separate posts, seen from six sides.
fn rig() -> Rig {
    let target = [2.0, 1.5, 0.8];
    let f = 1600.0;
    let cams: Vec<(String, Camera)> = (0..6)
        .map(|i| {
            let az = 0.3 + i as f64 * std::f64::consts::TAU / 6.0;
            let eye = [target[0] + 7.0 * az.cos(), target[1] + 7.0 * az.sin(), 3.0 + (i % 2) as f64 * 2.5];
            (format!("v{i}"), Camera::look_at(eye, target, f, SIZE[0] / 2.0, SIZE[1] / 2.0))
        })
        .collect();
    let mut scene = Scene { click_px: Some(0.3), robust: Some("none".into()), ..Default::default() };
    let mut sizes = IndexMap::new();
    for (name, cam) in &cams {
        let view = ViewSpec {
            size: Some(SIZE),
            fov_deg: Some(cam.hfov_deg(SIZE[0])),
            fov_sigma_deg: Some(0.5),
            ..Default::default()
        };
        scene.views.insert(name.clone(), view);
        sizes.insert(name.clone(), SIZE);
    }
    let mut truth = IndexMap::new();
    for (i, p) in [[0., 0., 0.], [4., 0., 0.], [4., 3., 0.], [0., 3., 0.]].into_iter().enumerate() {
        truth.insert(format!("k{i}"), p);
    }
    let mut rng = Rng::new(11);
    for i in 0..8 {
        let (x, y) = (0.5 + (i % 4) as f64, 0.8 + (i / 4) as f64 * 1.4);
        truth.insert(format!("a{i}"), [x, y, rng.range(0.2, 0.5)]);
        truth.insert(
            format!("b{i}"),
            [x + rng.range(0.2, 0.6), y + rng.range(-0.5, 0.5), rng.range(1.4, 1.8)],
        );
    }
    for i in 0..5 {
        truth.insert(format!("r{i}"), [0.4 + 0.8 * i as f64, 1.5, 1.0]);
    }
    for (name, p) in &truth {
        let picks = cams
            .iter()
            .map(|(view, cam)| {
                let q = cam.project(p).0;
                (view.clone(), json!([q[0] + 0.3 * rng.gauss(), q[1] + 0.3 * rng.gauss()]))
            })
            .collect();
        scene.points.insert(name.clone(), picks);
    }
    scene.rects.push(RectSpec {
        name: Some("base".into()),
        points: ["k0", "k1", "k2", "k3"].map(Into::into),
        width: json!(4.0),
        height: json!(3.0),
        orientation: Some("horizontal".into()),
        sigma: Some(0.001),
    });
    scene.measures.push(measure("post", "distance", "a7", Some("b7")));
    Rig { scene, sizes, truth }
}

impl Rig {
    fn check(&self, i: usize) -> CheckSpec {
        let (a, b) = (format!("a{i}"), format!("b{i}"));
        CheckSpec {
            what: format!("post {i}"),
            kind: "distance".into(),
            expected_m: norm(&sub(&self.truth[&a], &self.truth[&b])),
            a,
            b: Some(b),
            reference_sigma_m: 0.003,
            lineage: vec!["survey:total-station".into()],
            cluster: format!("post-{i}"),
            tier: Tier::A,
            holdout_id: None,
            evidence: vec![],
        }
    }

    fn bar(&self, a: &str, b: &str) -> BarSpec {
        let length = json!(norm(&sub(&self.truth[a], &self.truth[b])));
        BarSpec { name: None, a: a.into(), b: b.into(), length, sigma: Some(0.003) }
    }

    fn equal(&self, a: (&str, &str), b: (&str, &str)) -> PairSpec {
        let edge = |(p, q): (&str, &str)| [p.to_string(), q.to_string()];
        PairSpec { name: None, a: edge(a), b: edge(b), sigma: Some(0.5) }
    }

    fn with(&self, checks: Vec<CheckSpec>) -> Scene {
        let mut scene = self.scene.clone();
        scene.holdout = Some(HoldoutSpec { lineage: vec!["capture:orbit".into()], checks });
        scene
    }

    fn checks(&self, n: usize) -> Vec<CheckSpec> {
        (0..n).map(|i| self.check(i)).collect()
    }

    fn solve(&self, scene: &Scene) -> sight::error::Result<Value> {
        solve::report(scene, &self.sizes, &Priors::load(&[]).unwrap(), false).map(|r| r.json)
    }

    fn withheld(&self, scene: &Scene, why: &str) -> Value {
        let out = self.solve(scene).unwrap();
        let m = &out["measures"][0];
        assert!(m["errorM"].as_f64().unwrap() < 0.01, "{out}");
        assert_eq!(m["subInchReady"], false, "{out}");
        assert!(m["subInch"]["withheld"].as_str().unwrap().contains(why), "{m}");
        out
    }
}

#[test]
fn five_independent_checks_are_needed() {
    let rig = rig();
    rig.withheld(&rig.scene, "0 independent held-out checks");
    rig.withheld(&rig.with(rig.checks(4)), "4 independent held-out checks");

    let scene = rig.with(rig.checks(5));
    let out = rig.solve(&scene).unwrap();
    assert_eq!(out["measures"][0]["subInchReady"], true, "{out}");
    assert_eq!(out["measures"][0]["subInch"]["verdict"], "provisional");
    assert_eq!(out["holdout"]["groups"][0]["n"], 5);
    // Checks never move the fit.
    assert_eq!(out["measures"][0]["errorM"], rig.solve(&rig.scene).unwrap()["measures"][0]["errorM"]);

    let explained = solve::explain(&scene, &rig.sizes, &Priors::load(&[]).unwrap(), None).unwrap();
    assert_eq!(explained["explain"][0]["subInch"], out["measures"][0]["subInch"]);
    assert_eq!(explained["holdout"], out["holdout"]);

    let saved: Scene = sight::json::from_value(sight::json::to_value(&scene).unwrap()).unwrap();
    assert_eq!(saved.holdout.unwrap().checks.len(), 5);
}

#[test]
fn correlated_or_repeated_checks_do_not_add_up() {
    let rig = rig();
    let mut checks = rig.checks(5);
    checks[4].cluster = "POST-0".into();
    rig.withheld(&rig.with(checks), "4 independent");

    let mut checks = rig.checks(5);
    checks[4].a = "a0".into();
    checks[4].expected_m = norm(&sub(&rig.truth["a0"], &rig.truth["b4"]));
    rig.withheld(&rig.with(checks), "4 independent");

    let mut checks = rig.checks(5);
    let mut again = rig.check(0);
    (again.a, again.b) = ("b0".into(), Some("a0".into()));
    checks.push(again);
    rig.withheld(&rig.with(checks), "repeats another check");
}

#[test]
fn evidence_used_by_the_fit_is_void() {
    let rig = rig();
    let mut checks = rig.checks(5);
    checks[2].lineage = vec!["capture:orbit/frame-3".into()];
    rig.withheld(&rig.with(checks), "shares lineage");

    let mut checks = rig.checks(5);
    checks[0] = CheckSpec { a: "k0".into(), b: Some("k1".into()), expected_m: 4.0, ..rig.check(0) };
    rig.withheld(&rig.with(checks), "already fix");

    // An equal-length pair carries a bar over to another edge.
    let mut scene = rig.with(rig.checks(5));
    scene.bars = vec![rig.bar("a6", "b6")];
    scene.equal = vec![rig.equal(("a6", "b6"), ("a0", "b0"))];
    rig.withheld(&scene, "already fix");
}

#[test]
fn ties_follow_the_constraint_graph() {
    let rig = rig();
    // Two bars leave the third side free to swing.
    let mut scene = rig.with(rig.checks(5));
    scene.bars = vec![rig.bar("a0", "a6"), rig.bar("a6", "b0")];
    let out = rig.solve(&scene).unwrap();
    assert!(out["holdout"]["checks"][0]["void"].is_null(), "{}", out["holdout"]);

    // A stated pitch fixes every spacing in a bay; a free pitch couples them.
    let along = |i: usize, j: usize| CheckSpec {
        a: format!("r{i}"),
        b: Some(format!("r{j}")),
        expected_m: 0.8 * (j - i) as f64,
        ..rig.check(i)
    };
    let mut checks = rig.checks(5);
    checks[0] = along(0, 1);
    checks[2] = along(2, 4);
    let mut scene = rig.with(checks);
    scene.bays = vec![BaySpec {
        name: None,
        points: (0..5).map(|i| format!("r{i}")).collect(),
        indices: None,
        pitch: None,
        sigma: Some(0.003),
    }];
    rig.withheld(&scene, "4 independent");
    scene.bays[0].pitch = Some(json!(0.8));
    rig.withheld(&scene, "already fix");

    // Lengths held equal to each other count once.
    let mut scene = rig.with(rig.checks(5));
    scene.equal = vec![rig.equal(("a0", "b0"), ("a1", "b1"))];
    rig.withheld(&scene, "4 independent");

    // A shared level leaves horizontal spacing independent.
    let mut scene = rig.with(rig.checks(5));
    scene.level.insert(
        "feet".into(),
        LevelSpec::Full {
            points: (0..5).map(|i| format!("a{i}")).collect(),
            sigma: Some(0.5),
            z: None,
            z_sigma: None,
        },
    );
    let out = rig.solve(&scene).unwrap();
    assert_eq!(out["holdout"]["groups"][0]["n"], 5, "{}", out["holdout"]);

    // Heights above one datum stay independent until a level joins them.
    let heights = (0..5)
        .map(|i| CheckSpec {
            kind: "z".into(),
            a: format!("b{i}"),
            b: None,
            expected_m: rig.truth[&format!("b{i}")][2],
            ..rig.check(i)
        })
        .collect();
    let mut scene = rig.with(heights);
    scene.datum = Some("k0".into());
    let out = rig.solve(&scene).unwrap();
    assert_eq!(out["holdout"]["groups"][1]["quantity"], "height", "{}", out["holdout"]);
    assert_eq!(out["holdout"]["groups"][1]["n"], 5, "{}", out["holdout"]);
    scene.level.insert(
        "tops".into(),
        LevelSpec::Full { points: vec!["b0".into(), "b1".into()], sigma: Some(0.5), z: None, z_sigma: None },
    );
    let out = rig.solve(&scene).unwrap();
    assert_eq!(out["holdout"]["groups"][1]["n"], 4, "{}", out["holdout"]);
}

#[test]
fn failing_weak_or_unrelated_checks_withhold_the_claim() {
    let rig = rig();
    let mut checks = rig.checks(6);
    for c in &mut checks {
        c.expected_m += 0.02;
    }
    let out = rig.withheld(&rig.with(checks), "exceed the claimed sigma");
    assert_eq!(out["holdout"]["groups"][0]["verdict"], "rejected");
    assert!(out["holdout"]["groups"][0]["inflate"].as_f64().unwrap() > 1.0);

    let mut checks = rig.checks(5);
    checks[1].reference_sigma_m = 0.02;
    rig.withheld(&rig.with(checks), "reference sigma");

    let mut checks = rig.checks(5);
    checks[1].tier = Tier::C;
    rig.withheld(&rig.with(checks), "tier C");

    let mut scene = rig.with(rig.checks(5));
    scene.measures[0] = measure("post", "rise", "a7", Some("b7"));
    rig.withheld(&scene, "rise checks: 0 independent");

    let mut scene = rig.with(rig.checks(5));
    scene.measures[0] = measure("long", "distance", "a0", Some("b3"));
    rig.withheld(&scene, "under half");
}

#[test]
fn absolute_checks_need_a_fixed_frame_and_free_points() {
    let rig = rig();
    let place = |name: &str, kind: &str, axis: usize| CheckSpec {
        what: format!("{kind} {name}"),
        kind: kind.into(),
        a: name.into(),
        b: None,
        expected_m: rig.truth[name][axis],
        cluster: name.into(),
        ..rig.check(0)
    };
    let mut scene = rig.with((0..5).map(|i| place(&format!("b{i}"), "x", 0)).collect());
    scene.measures[0] = measure("east", "x", "b7", None);
    rig.withheld(&scene, "control points");

    scene.control = ["k0", "k1", "k2", "k3"]
        .map(|k| {
            let p = rig.truth[k];
            sight::json::from_value(json!({"point":k,"xy":[p[0],p[1]],"z":p[2],"sigma":0.002})).unwrap()
        })
        .to_vec();
    let out = rig.solve(&scene).unwrap();
    assert_eq!(out["measures"][0]["subInchReady"], true, "{out}");

    // A length from a control point to a free point is still evidence.
    let mut from_control = scene.clone();
    let mut checks = rig.checks(5);
    checks[0] = CheckSpec {
        a: "k0".into(),
        expected_m: norm(&sub(&rig.truth["k0"], &rig.truth["b0"])),
        ..rig.check(0)
    };
    from_control.holdout.as_mut().unwrap().checks = checks;
    let out = rig.solve(&from_control).unwrap();
    assert_eq!(out["holdout"]["groups"][0]["n"], 5, "{}", out["holdout"]);

    scene.holdout.as_mut().unwrap().checks[0] = place("k1", "x", 0);
    rig.withheld(&scene, "already fix");
}

#[test]
fn malformed_checks_are_refused() {
    let rig = rig();
    let bad: [fn(&mut CheckSpec); 5] = [
        |c| c.reference_sigma_m = 0.0,
        |c| c.lineage.clear(),
        |c| c.cluster = " ".into(),
        |c| c.a = "nowhere".into(),
        |c| c.expected_m = -1.0,
    ];
    for spoil in bad {
        let mut checks = rig.checks(5);
        spoil(&mut checks[0]);
        assert!(rig.solve(&rig.with(checks)).is_err());
    }
    let mut scene = rig.with(rig.checks(5));
    scene.holdout.as_mut().unwrap().lineage.clear();
    assert!(rig.solve(&scene).is_err());
    let mut wire = sight::json::to_value(&rig.with(rig.checks(1))).unwrap();
    wire["holdout"]["checks"][0]["sigmaM"] = json!(0.001);
    assert!(sight::json::from_value::<Scene>(wire).is_err());
}
