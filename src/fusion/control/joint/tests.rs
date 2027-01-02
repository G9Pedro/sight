use super::super::math::*;
use super::super::{Lens, Space};
use super::*;
use crate::cli::{exec_value, Ctx};
use crate::geom::{cross, mul3, rodrigues, sub, tr3, unit, Rng, V2};
use crate::json::{json, Value};

const LENS: Lens = Lens {
    width: 1200.,
    height: 900.,
    fx: 1000.,
    fy: 1000.,
    cx: 599.5,
    cy: 449.5,
    k: [-0.08, 0., 0.],
    p: [0.; 2],
};
const CAMS: usize = 24;
const NOISE: f64 = 0.5;

/// A straight flight past rough ground.
struct Flight {
    truth: Similarity,
    views: Vec<View>,
    rng: Rng,
    points: Vec<V3>,
}

impl Flight {
    fn new(seed: u64) -> Flight {
        let mut rng = Rng::new(seed);
        let views = (0..CAMS)
            .map(|i| {
                let x = 10. * i as f64 - 115.;
                let eye = [x, 6. * (i as f64 * 0.7).sin(), 60. + 5. * (i as f64 * 1.3).cos()];
                let target = [x + 12. * (i as f64 * 1.1).sin(), 10. * (i as f64 * 0.9).cos(), 0.];
                let fwd = unit(&sub(&target, &eye));
                let right = unit(&cross(&fwd, &[0., 1., 0.]));
                let down = cross(&fwd, &right);
                View {
                    frame: format!("f{i}"),
                    at: Some(i as f64),
                    center: eye,
                    r_w2c: std::array::from_fn(|k| [right, down, fwd][k / 3][k % 3]),
                    lens: LENS,
                    pose_sigma_px: None,
                }
            })
            .collect();
        let points =
            (0..500).map(|_| [rng.range(-140., 140.), rng.range(-30., 30.), rng.range(0., 8.)]).collect();
        let truth = Similarity { scale: 4., rot: rodrigues(&[0.3, -0.5, 1.2]), offset: [50., -20., 5.] };
        Flight { truth, views, rng, points }
    }

    fn seen(&mut self, p: &V3) -> Vec<(usize, V2)> {
        let mut out = vec![];
        for (i, v) in self.views.iter().enumerate() {
            if (p[0] - v.center[0]).abs() > 60. {
                continue;
            }
            let Some((px, _)) = v.project(p) else { continue };
            if px[0] > 0. && px[1] > 0. && px[0] < 1199. && px[1] < 899. {
                out.push((i, [px[0] + NOISE * self.rng.gauss(), px[1] + NOISE * self.rng.gauss()]));
            }
        }
        out
    }

    fn picks(&mut self, p: V3) -> Vec<Value> {
        self.seen(&p)
            .into_iter()
            .map(|(i, px)| json!({ "frame": format!("f{i}"), "px": px, "sigmaPx": NOISE }))
            .collect()
    }

    /// The solve in an arbitrary frame, settled freely under `lens`.
    fn model(&mut self, lens: Lens) -> (TiedModel, Vec<V3>) {
        let t = self.truth;
        let mut ties = vec![];
        let mut truth = vec![];
        for p in self.points.clone() {
            let seen = self.seen(&p);
            if seen.len() >= 3 {
                let seen = seen.into_iter().map(|(c, px)| (c, px, Some(NOISE))).collect();
                ties.push(Tie { id: format!("t{}", ties.len()), at: t.invert(&p), seen });
                truth.push(p);
            }
        }
        let views = self
            .views
            .iter()
            .map(|v| View { center: t.invert(&v.center), r_w2c: mul3(&v.r_w2c, &t.rot), lens, ..v.clone() })
            .collect();
        let cameras = CameraModel {
            capture: None,
            space: Space::Arbitrary,
            views,
            reproj_px: 0.7,
            up: None,
            focus: None,
        };
        let mut m = TiedModel {
            cameras,
            lenses: vec![("l".into(), lens)],
            lens_of: vec![0; CAMS],
            verdicts: vec![None],
            ties,
        };
        let o = JointOptions { lens: Some([false; 7]), ..Default::default() };
        let mut b = build::scene(&m, &Similarity::IDENTITY, &o);
        b.graph.gauge = Some(Gauge::all([0.; 3]));
        b.graph.solve(&Settings::default()).unwrap();
        let s = &b.graph.state;
        for (v, c) in m.cameras.views.iter_mut().zip(&s.cameras) {
            v.center = c.center;
            v.r_w2c = c.r_w2c;
        }
        for (tie, x) in m.ties.iter_mut().zip(&s.points) {
            tie.at = *x;
        }
        (m, truth)
    }

    fn control(&mut self, n: usize, sigma: f64) -> Vec<Value> {
        (0..n)
            .map(|i| {
                let at = [
                    -110. + 220. * i as f64 / (n - 1) as f64,
                    if i % 2 == 0 { -12. } else { 12. },
                    (i % 3) as f64 * 3.,
                ];
                let noisy = at.map(|x| x + sigma * self.rng.gauss());
                json!({ "id": format!("p{i}"), "group": format!("p{i}"), "sources": ["survey"], "at": noisy,
                    "sigmaM": sigma, "seen": self.picks(at) })
            })
            .collect()
    }

    fn bar(&mut self, id: &str, x: f64) -> Value {
        let (a, b) = ([x, -10., 1.], [x + 20., 10., 4.]);
        json!({ "id": id, "group": id, "lengthM": dist(&a, &b), "sigmaM": 0.01, "a": self.picks(a), "b": self.picks(b) })
    }
}

fn run(m: &TiedModel, doc: Value) -> Joint {
    let o = JointOptions::parse(&doc).unwrap();
    register_joint(m, &Control::parse(&doc).unwrap(), &o).unwrap()
}

fn errors(m: &TiedModel, j: &Joint, truth: &[V3]) -> (f64, f64) {
    let rigid = rms(m.ties.iter().zip(truth).map(|(t, x)| dist(&j.rigid.transform.apply(&t.at), x)));
    let joint = rms(j.ties.iter().zip(truth).map(|(t, x)| dist(&t.unwrap(), x)));
    (rigid, joint)
}

#[test]
fn surveyed_control_straightens_a_bent_strip() {
    let mut f = Flight::new(1);
    let (m, truth) = f.model(Lens { k: [-0.05, 0., 0.], ..LENS });
    let j = run(&m, json!({ "points": f.control(8, 0.01) }));
    let (rigid, joint) = errors(&m, &j, &truth);
    assert!(joint < 0.5 * rigid, "{rigid} -> {joint}");
    let (before, after) = j.summary.held_out.unwrap();
    assert!(after < before, "{before} -> {after}");
    assert!((j.cameras.views[0].lens.k[0] + 0.08).abs() < 0.01);
    assert!(j.registration.rejected.is_empty(), "{:?}", j.registration.rejected);
    assert!(j.camera_cov.iter().all(|c| c.as_ref().is_some_and(|c| c[21] > 0.)));
    assert!(j.registration.covariance.is_some());
}

#[test]
fn coarse_control_does_no_harm() {
    let mut f = Flight::new(2);
    let (m, truth) = f.model(LENS);
    let j = run(&m, json!({ "points": f.control(8, 0.5) }));
    let (rigid, joint) = errors(&m, &j, &truth);
    assert!(joint < 1.1 * rigid + 0.02, "{rigid} -> {joint}");
    assert!(j.registration.sigma_h > 0.05 && j.registration.sigma_h < 1., "{}", j.registration.sigma_h);
}

#[test]
fn outliers_stay_out_and_mixed_evidence_is_used() {
    let mut f = Flight::new(3);
    let (m, _) = f.model(LENS);
    let mut points = f.control(8, 0.02);
    let z = points[3]["at"][2].as_f64().unwrap();
    points[3]["at"] = json!([points[3]["at"][0].as_f64().unwrap() + 3., points[3]["at"][1].clone(), z]);
    let lone = f.picks([5., 3., 2.])[2].clone();
    points.push(json!({ "id": "lone", "group": "lone", "at": [5., 3., 2.], "sigmaM": 0.05, "seen": [lone] }));
    points
        .push(json!({ "id": "flat", "group": "flat", "at": [-50., 5., 0.], "sigmaM": 0.05, "planOnly": true,
        "seen": f.picks([-50., 5., 3.]) }));
    let ground: Vec<Vec<Value>> = [[-60., 0., 0.], [0., -8., 0.], [60., 8., 0.]].map(|p| f.picks(p)).into();
    let (lo, hi) = (f.picks([30., 0., 0.]), f.picks([30., 0., 12.]));
    let shared: Vec<(&Value, &Value)> =
        lo.iter().filter_map(|a| Some((a, hi.iter().find(|b| b["frame"] == a["frame"])?))).collect();
    let (a, b) = shared[shared.len() / 2];
    let j = run(
        &m,
        json!({
            "points": points,
            "planes": [{ "id": "ground", "group": "ground", "origin": [0., 0., 0.], "normal": [0., 0., 1.], "sigmaM": 0.05, "seen": ground }],
            "scaleBars": [f.bar("bar", -80.)],
            "plumb": [
                { "id": "mast", "group": "mast", "sigmaRad": 0.005, "bottom": lo, "top": hi },
                { "id": "edge", "group": "edge", "sigmaRad": 0.01, "bottom": [a], "top": [b] },
            ],
            "joint": { "sharedSigmaM": { "survey": { "h": 0.01, "v": 0.02 } } },
        }),
    );
    let r = &j.registration;
    assert_eq!(r.rejected.iter().map(|r| r.control.as_str()).collect::<Vec<_>>(), ["p3"], "{:?}", r.rejected);
    for id in ["lone", "flat", "ground", "bar", "mast", "edge"] {
        let x = r.residuals.iter().find(|x| x.control == id).unwrap();
        assert!(x.used && x.score.normalized.abs() < 4., "{x:?}");
    }
    assert_eq!(j.summary.shared.len(), 1);
}

#[test]
fn scale_bars_alone_hold_the_assumed_placement() {
    let mut f = Flight::new(4);
    let (m, _) = f.model(LENS);
    let bars = vec![f.bar("a", -80.), f.bar("b", 0.), f.bar("c", 60.)];
    let j = run(&m, json!({ "relativeOnly": true, "scaleBars": bars }));
    let r = &j.registration;
    assert_eq!(r.mode, Mode::Relative);
    assert!((r.transform.scale / f.truth.scale - 1.).abs() < 0.01);
    assert!(r.covariance.is_none() && !r.assumed.is_empty());
    assert!(r.scale_sigma > 0. && r.scale_sigma < 0.01, "{}", r.scale_sigma);
    let moved = rms(m
        .cameras
        .views
        .iter()
        .zip(&j.cameras.views)
        .map(|(a, b)| dist(&j.rigid.transform.apply(&a.center), &b.center)));
    assert!(moved < 0.5, "{moved}");
}

#[test]
fn command_writes_adjusted_cameras_and_tracks() {
    let mut f = Flight::new(5);
    let (m, _) = f.model(LENS);
    let dir = std::env::temp_dir().join(format!("sight-joint-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cameras: Vec<Value> = m
        .cameras
        .views
        .iter()
        .map(|v| json!({ "frame": v.frame, "at": v.at, "lens": "l", "center": v.center, "quat": quat_of(&tr3(&v.r_w2c)), "poseSigmaPx": 0.5 }))
        .collect();
    let tracks: Vec<Value> = m
        .ties
        .iter()
        .map(|t| json!({ "id": t.id, "at": t.at, "seen": t.seen.iter().map(|s| json!({ "frame": format!("f{}", s.0), "px": s.1 })).collect::<Vec<_>>() }))
        .collect();
    let model = json!({ "space": "arbitrary", "reprojPx": 0.7, "cameras": cameras, "tracks": "tracks.json",
        "calibration": [{ "lens": "l", "model": "f+k1", "verdict": "observed" }],
        "lenses": [{ "id": "l", "width": 1200, "height": 900, "fx": 1000., "fy": 1000., "cx": 599.5, "cy": 449.5, "k1": -0.08 }] });
    let file = |n: &str| dir.join(n).to_str().unwrap().to_string();
    std::fs::write(file("model.json"), model.to_string()).unwrap();
    std::fs::write(file("tracks.json"), Value::Array(tracks).to_string()).unwrap();
    std::fs::write(
        file("control.json"),
        json!({ "points": f.control(6, 0.02), "joint": { "holdout": false } }).to_string(),
    )
    .unwrap();
    let ctx = Ctx { priors: Default::default(), no_solve: false, pretty: false, full: false };
    let argv = vec![
        "register".into(),
        "--joint".into(),
        file("model.json"),
        "--control".into(),
        file("control.json"),
        "--tracks".into(),
        file("out.json"),
    ];
    let v = exec_value(argv, &ctx).unwrap();
    assert_eq!(v["refined"], json!(true), "{v}");
    assert_eq!(v["joint"]["lenses"][0]["model"].as_str(), Some("f+k1"));
    assert!(v["cameras"][0].get("poseSigmaPx").is_none());
    assert_eq!(v["cameras"][0]["cov"].as_array().unwrap().len(), 36);
    assert!(v["joint"]["rigid"]["ok"].is_null());
    let out = super::super::input::read_json(&dir.join("out.json")).unwrap();
    assert_eq!(out.as_array().unwrap().len(), m.ties.len());
    std::fs::remove_dir_all(dir).unwrap();

    let mut bad = model.clone();
    bad["tracks"] = json!("../tracks.json");
    assert!(TiedModel::parse(&bad, None).is_err());
    assert!(JointOptions::parse(&json!({ "joint": { "lens": "zoom" } })).is_err());
}

#[test]
fn calibration_models_may_carry_notes() {
    let read = |m: &str| super::build::calibrated(m).map(|t| crate::graph::terms_name(&t));
    assert_eq!(read("f(prior)").as_deref(), Some("f"));
    assert_eq!(read("f+k1+per-frame").as_deref(), Some("f+k1"));
    assert_eq!(read("fixed(unobservable)").as_deref(), Some("fixed"));
    assert_eq!(read("fisheye"), None);
}

#[test]
fn shared_offsets_add_up_and_reach_single_rays() {
    let mut f = Flight::new(5);
    let (m, truth) = f.model(LENS);
    let mut points = f.control(8, 0.02);
    points.iter_mut().for_each(|p| p["sources"] = json!([]));
    for (i, at) in [[-90., 0., 2.], [-30., -6., 4.], [40., 6., 1.], [90., 0., 3.]].into_iter().enumerate() {
        let mut seen = f.picks(at);
        if i % 2 == 0 {
            seen = vec![seen[seen.len() / 2].clone()];
        }
        // The order of the sources must not matter.
        let sources = if i < 2 { ["map", "tile"] } else { ["tile", "map"] };
        points.push(json!({ "id": format!("m{i}"), "group": format!("m{i}"), "sources": sources,
            "at": [at[0] + 0.6, at[1] + 0.4, at[2]], "sigmaM": 0.03, "seen": seen }));
    }
    let j = run(&m, json!({ "points": points, "joint": { "sharedSigmaM": { "map": 1.0, "tile": 1.0 } } }));
    let r = &j.registration;
    assert!(r.rejected.is_empty(), "{:?}", r.rejected);
    let sum: [f64; 2] = std::array::from_fn(|k| j.summary.shared.iter().map(|s| s.1[k]).sum());
    assert!((sum[0] - 0.6).abs() < 0.1 && (sum[1] - 0.4).abs() < 0.1, "{sum:?}");
    assert!(j.summary.shared.iter().all(|s| s.1[0] > 0.2), "{:?}", j.summary.shared);
    for x in r.residuals.iter().filter(|x| x.control.starts_with('m')) {
        assert!(x.used && x.score.residual_m < 0.15, "{x:?}");
        assert!(x.held_out.is_some_and(|h| h.residual_m < 0.2), "{x:?}");
    }
    assert!(errors(&m, &j, &truth).1 < 0.1);
}
