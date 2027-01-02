use sight::auto_types::{rot_w2c_to_c2w_qxyzw, write_ply, AutoCamera, DensePoint};
use sight::cad::{fit_cloud, run, run_for_auto, to_json, CadArgs, CadFit, CadOptions, Reason, SceneContext};
use sight::geom::{add, cross, dot, mv3, norm, rodrigues, sub, unit, Rng, M3, V3};
use sight::json::{self, Value};
use sight::orient::{self, SceneFrame, View};
use std::path::PathBuf;

struct Cloud {
    points: Vec<DensePoint>,
    rng: Rng,
    rot: M3,
}

impl Cloud {
    fn new() -> Self {
        Cloud { points: vec![], rng: Rng::new(3), rot: rodrigues(&[0.9, -0.4, 0.3]) }
    }
    fn turn(&self, d: V3) -> V3 {
        mv3(&self.rot, &d)
    }
    fn up(&self) -> V3 {
        self.turn([0., 0., 1.])
    }
    /// A rectangle with its normal along `a x b`.
    fn face(&mut self, o: V3, a: V3, b: V3) {
        let n = unit(&cross(&a, &b));
        let (na, nb) = ((norm(&a) / 0.04) as usize, (norm(&b) / 0.04) as usize);
        for i in 0..na {
            for j in 0..nb {
                let s = (i as f64 + self.rng.next_f64()) / na as f64;
                let t = (j as f64 + self.rng.next_f64()) / nb as f64;
                let p = add(&add(&add(&o, &a, s), &b, t), &n, 0.002 * self.rng.gauss());
                let (p, n) = (self.turn(p), self.turn(n));
                self.points.push(DensePoint {
                    xyz: p.map(|x| x as f32),
                    normal: n.map(|x| x as f32),
                    rgb: [150; 3],
                    sigma_m: 0.,
                });
            }
        }
    }
    fn fit(&self, opts: CadOptions) -> CadFit {
        fit_cloud(&self.points, &CadOptions { voxel: Some(0.05), ..opts }).unwrap()
    }
    fn view(&self, from: V3, at: V3) -> View {
        let (c, t) = (self.turn(from), self.turn(at));
        let fwd = unit(&sub(&t, &c));
        let right = unit(&cross(&fwd, &self.up()));
        let down = cross(&fwd, &right);
        View { r_w2c: [right, down, fwd].concat().try_into().unwrap(), center: c }
    }
    fn orbit(&self) -> Vec<View> {
        (0..24)
            .map(|i| {
                let a = (i as f64 * 5.).to_radians();
                self.view([12. * a.cos(), 12. * a.sin(), 6.], [0., 0., 2.])
            })
            .collect()
    }
    /// A straight pass looking 35 degrees down.
    fn pass(&self) -> Vec<View> {
        (0..12)
            .map(|i| {
                let x = i as f64 * 0.5;
                self.view([x, -10., 7.], [x, 0., 0.])
            })
            .collect()
    }
}

/// Two tall walls and a smaller roof, so the largest plane is vertical.
fn corner() -> Cloud {
    let mut c = Cloud::new();
    c.face([0., 0., 0.], [3., 0., 0.], [0., 0., 5.]);
    c.face([0., 0., 0.], [0., 0., 5.], [0., 2.5, 0.]);
    c.face([0., 0., 5.], [2., 0., 0.], [0., 2., 0.]);
    c
}

fn context(views: &[View]) -> SceneContext {
    SceneContext { scene: orient::estimate(views, &[]), views: views.to_vec(), half_view: None }
}

fn with(scene: SceneContext) -> CadOptions {
    CadOptions { scene: Some(scene), ..Default::default() }
}

fn angle(a: &V3, b: &V3) -> f64 {
    norm(&cross(a, b)).atan2(dot(a, b)).to_degrees()
}

fn count(f: &CadFit, kind: &str, code: Reason) -> usize {
    f.model.rejected_by_reason.get(kind).and_then(|m| m.get(code.code())).copied().unwrap_or(0)
}

#[test]
fn confident_rig_up_outranks_the_largest_plane() {
    let c = corner();
    let bare = c.fit(CadOptions::default());
    assert!(angle(&bare.model.frame.up, &c.up()) > 80.);
    assert_eq!(bare.model.frame.up_method, "largest-plane");

    let ctx = context(&c.orbit());
    let rig = ctx.scene.clone().unwrap();
    assert!(!rig.low_confidence);
    let f = c.fit(CadOptions { sections: vec!["up=1".into()], ..with(ctx) });
    assert!(angle(&f.model.frame.up, &rig.up) < 1e-6);
    assert_eq!(f.model.frame.up_method, orient::UP_RIGHT_NULL);
    assert_eq!(f.model.frame.up_confidence, Some(rig.up_confidence));
    // Sections measure from the level roof.
    let cut = &f.model.sections[0];
    assert!(angle(&cut.normal, &c.up()) < 0.1);
    assert!((dot(&cut.point, &c.up()) - 6.).abs() < 0.02);
}

#[test]
fn weak_prior_is_settled_by_walls_and_roofs() {
    let mut walls = Cloud::new();
    walls.face([0., 0., 0.], [3., 0., 0.], [0., 0., 5.]);
    walls.face([0., 0., 0.], [0., 0., 5.], [0., 2.5, 0.]);
    let mut ground = Cloud::new();
    ground.face([0., 0., 0.], [4., 0., 0.], [0., 4., 0.]);
    for c in [corner(), walls, ground] {
        let ctx = context(&c.pass());
        let prior = ctx.scene.clone().unwrap();
        assert!(prior.low_confidence && angle(&prior.up, &c.up()) > 30.);
        let f = c.fit(with(ctx));
        assert_eq!(f.model.frame.up_method, "joint-structure", "{}", f.model.frame.up_source);
        assert!(angle(&f.model.frame.up, &c.up()) < 0.5, "{}", angle(&f.model.frame.up, &c.up()));
        assert!(f.model.frame.up_confidence.unwrap() > 0.5);
    }
}

#[test]
fn one_wall_or_none_leaves_up_uncertain() {
    let mut c = Cloud::new();
    c.face([0., 0., 0.], [3., 0., 0.], [0., 0., 3.]);
    let f = c.fit(with(context(&c.pass())));
    assert!(f.model.frame.up_confidence.unwrap() < 0.5);

    let ctx = context(&c.pass());
    let prior = ctx.scene.clone().unwrap();
    let f = c.fit(CadOptions { min_inliers: Some(100_000), ..with(ctx) });
    assert!(f.model.primitives.is_empty());
    assert!(angle(&f.model.frame.up, &prior.up) < 1e-6);
    assert_eq!(f.model.frame.up_method, orient::UP_CAMERA);
}

#[test]
fn given_up_wins_and_must_be_a_direction() {
    let c = corner();
    let f = c.fit(CadOptions { up: Some([0., 0., -4.]), ..with(context(&c.orbit())) });
    assert_eq!(f.model.frame.up, [0., 0., -1.]);
    assert_eq!(f.model.frame.up_method, "given");
    for bad in [[0.; 3], [f64::NAN, 0., 1.]] {
        assert!(fit_cloud(&c.points, &CadOptions { up: Some(bad), ..Default::default() }).is_err());
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sight-cad-frame-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn read(path: PathBuf) -> Value {
    json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn every_entry_point_reads_the_capture() {
    let c = corner();
    let views = c.orbit();
    let scene: SceneFrame = orient::estimate(&views, &[]).unwrap();
    let cams: Vec<AutoCamera> = views
        .iter()
        .enumerate()
        .map(|(i, v)| AutoCamera {
            id: i.to_string(),
            center: v.center,
            qxyzw: Some(rot_w2c_to_c2w_qxyzw(&v.r_w2c)),
        })
        .collect();
    let root = scratch("entry");
    let (auto, elsewhere) = (root.join("auto"), root.join("elsewhere"));
    std::fs::create_dir_all(&auto).unwrap();
    std::fs::create_dir_all(&elsewhere).unwrap();
    for p in [auto.join("dense.ply"), auto.join("crop.ply"), elsewhere.join("crop.ply")] {
        write_ply(&p, &c.points, &[]).unwrap();
    }
    let result = json::json!({"frame": "arbitrary_scale", "geometry": {"path": "dense.ply"}, "cameras": cams, "scene": scene});
    std::fs::write(auto.join("result.json"), result.to_string()).unwrap();
    let up_of = |v: &Value| -> V3 { json::from_value(v["frame"]["up"].clone()).unwrap() };

    let summary = run_for_auto(
        &c.points,
        &auto,
        "arbitrary_scale",
        "dense.ply",
        SceneContext::new(Some(scene.clone()), &cams),
    )
    .unwrap();
    assert!(summary["rejectedByReason"].is_object());
    assert!(angle(&up_of(&read(auto.join("cad.json"))), &scene.up) < 1e-4);

    let args = |input: PathBuf, scene: Option<PathBuf>| CadArgs {
        input,
        scene,
        out: root.join("out"),
        voxel: Some(0.05),
        ..Default::default()
    };
    for a in [
        args(auto.clone(), None),
        args(auto.join("crop.ply"), None),
        args(elsewhere.join("crop.ply"), Some(auto.clone())),
        args(elsewhere.join("crop.ply"), Some(auto.join("result.json"))),
    ] {
        let s = run(&a).unwrap();
        assert!(angle(&up_of(&s), &scene.up) < 1e-4, "{a:?}");
        assert!(s["rejectedByReason"].is_object() && s["searchStop"]["reason"].as_str().is_some());
    }
    // Cameras alone are enough.
    let only = root.join("cams.json");
    std::fs::write(&only, json::json!({"frame": "arbitrary_scale", "cameras": cams}).to_string()).unwrap();
    let s = run(&args(elsewhere.join("crop.ply"), Some(only))).unwrap();
    assert!(angle(&up_of(&s), &scene.up) < 1e-4);

    let empty = root.join("empty.json");
    std::fs::write(&empty, r#"{"frame": "local"}"#).unwrap();
    for bad in [empty, root.join("missing")] {
        assert!(run(&args(elsewhere.join("crop.ply"), Some(bad))).is_err());
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn dropped_candidates_are_counted_by_reason() {
    let mut c = Cloud::new();
    c.face([0., 0., 0.], [4., 0., 0.], [0., 4., 0.]);
    for z in 1..4 {
        c.face([0., 0., z as f64], [1.6, 0., 0.], [0., 1.6, 0.]);
    }
    let f = c.fit(CadOptions { min_inliers: Some(1500), ..Default::default() });
    assert_eq!(f.model.primitives.len(), 1);
    assert!(count(&f, "plane", Reason::UndersizedPatch) >= 1, "{:?}", f.model.rejected_by_reason);
    assert_eq!(count(&f, "box", Reason::TooFewFaces), 1);
    let v = to_json(&f.model).unwrap();
    assert_eq!(v["searchStop"]["reason"], "stalled");
    assert!(v["searchStop"]["remainingPoints"].as_u64().unwrap() > 500);
    let total: u64 = v["rejectedByReason"]
        .as_object()
        .unwrap()
        .values()
        .flat_map(|m| m.as_object().unwrap().values())
        .map(|n| n.as_u64().unwrap())
        .sum();
    assert_eq!(v["rejectedCount"].as_u64(), Some(total));
    assert!(v["rejected"].as_array().unwrap().iter().all(|r| r["code"].as_str().is_some()));

    let mut one = Cloud::new();
    one.face([0., 0., 0.], [3., 0., 0.], [0., 0., 3.]);
    assert_eq!(to_json(&one.fit(CadOptions::default()).model).unwrap()["searchStop"]["reason"], "exhausted");
}

#[test]
fn faces_that_form_no_box_say_why() {
    let walls = |turn_deg: f64| {
        let mut c = Cloud::new();
        let (s, k) = turn_deg.to_radians().sin_cos();
        c.face([0., 0., 0.], [3., 0., 0.], [0., 0., 3.]);
        c.face([0., 0., 0.], [0., 0., 3.], [3. * s, 3. * k, 0.]);
        c.face([8., 8., 0.], [2., 0., 0.], [0., 2., 0.]);
        c
    };
    let mut roofless = Cloud::new();
    roofless.face([0., 0., 0.], [3., 0., 0.], [0., 0., 3.]);
    roofless.face([0., 0., 0.], [0., 0., 3.], [0., 3., 0.]);
    roofless.face([3., 0., 0.], [0., 3., 0.], [0., 0., 3.]);
    let f = roofless.fit(CadOptions::default());
    assert_eq!(count(&f, "box", Reason::MissingThirdFace), 2, "{:?}", f.model.rejected);

    let f = walls(0.).fit(CadOptions::default());
    assert_eq!(count(&f, "box", Reason::CornerGap), 1, "{:?}", f.model.rejected);
    let f = walls(12.).fit(CadOptions::default());
    assert_eq!(count(&f, "box", Reason::OffSquare), 1, "{:?}", f.model.rejected);

    let mut inside = Cloud::new();
    inside.face([0., 0., 0.], [0., 0., 3.], [3., 0., 0.]);
    inside.face([0., 0., 0.], [0., 3., 0.], [0., 0., 3.]);
    inside.face([0., 0., 0.], [3., 0., 0.], [0., 3., 0.]);
    let f = inside.fit(CadOptions::default());
    assert_eq!(count(&f, "box", Reason::ConcaveCorner), 3, "{:?}", f.model.rejected);

    let mut apart = Cloud::new();
    for z in 0..3 {
        apart.face([0., 0., z as f64], [3., 0., 0.], [0., 3., 0.]);
    }
    let f = apart.fit(CadOptions::default());
    assert_eq!(count(&f, "box", Reason::NoMeetingFaces), 1, "{:?}", f.model.rejected);
}

#[test]
fn captured_ground_applies_only_near_the_captured_up() {
    let mut c = Cloud::new();
    c.rot = rodrigues(&[0., 0., 0.]);
    c.face([0., 0., 0.], [3., 0., 0.], [0., 0., 10.]);
    let mut ctx = context(&c.orbit());
    let scene = ctx.scene.as_mut().unwrap();
    scene.up = [0., 0., 1.];
    scene.focus = [0., 0., 5.];
    scene.ground_height = Some(2.);
    scene.ground_confidence = Some(0.9);
    let cut_z = |up: V3| {
        let opts = CadOptions { up: Some(up), sections: vec!["up=0".into()], ..with(ctx.clone()) };
        c.fit(opts).model.sections[0].point[2]
    };
    assert!((cut_z([0., 0., 1.]) - 2.).abs() < 1e-6);
    let (s, k) = 5f64.to_radians().sin_cos();
    // The tilted cut passes through the ground point beneath the focus.
    assert!((cut_z([s, 0., k]) - (2. - 1.5 * s / k)).abs() < 0.05);
    // A reversed up measures from the other end of the cloud.
    assert!(cut_z([0., 0., -1.]) > 9.5);
}
