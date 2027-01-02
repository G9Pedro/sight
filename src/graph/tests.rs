use super::assemble::System;
use super::layout::Layout;
use super::linearize::{differentiate, project};
use super::*;
use crate::fusion::control::Lens;
use crate::geom::{add, norm, sub, Camera, Rng, V3};

fn lens() -> Lens {
    Lens {
        width: 1000.,
        height: 800.,
        fx: 900.,
        fy: 905.,
        cx: 500.,
        cy: 400.,
        k: [-0.05, 0.01, 0.],
        p: [0.001, -0.001],
    }
}

/// Ten cameras on an arc around 300 points.
fn scene(noise: f64, free: [bool; LENS_TERMS]) -> (Graph, Vec<V3>) {
    let mut rng = Rng::new(7);
    let mut s = State::default();
    s.groups.push(LensGroup::new(&lens(), free));
    let l = s.add_lens(lens(), 0);
    for i in 0..10 {
        let a = i as f64 * 0.15;
        let eye = [20. * a.cos(), 20. * a.sin(), 6. + (i % 3) as f64 * 2.];
        let c = Camera::look_at(eye, [0., 0., 1.], 900., 500., 400.);
        s.cameras.push(Pose { center: eye, r_w2c: c.r, lens: l, fixed: false });
    }
    let truth: Vec<V3> =
        (0..300).map(|_| [rng.range(-5., 5.), rng.range(-5., 5.), rng.range(-1., 3.)]).collect();
    s.points = truth.clone();
    let mut g = Graph::new(s);
    let class = g.add_class(Class { estimated: true, ..Class::new("tracks", "tracks", Loss::Huber(3.)) });
    for (p, x) in truth.iter().enumerate() {
        let seen: Vec<Seen> = (0..10)
            .filter_map(|c| {
                let px = g.state.project(c, x)?;
                Some(Seen {
                    camera: c as u32,
                    px: [px[0] + noise * rng.gauss(), px[1] + noise * rng.gauss()],
                    sigma_px: 0.5,
                })
            })
            .collect();
        g.add_track(p, class, &seen);
    }
    (g, truth)
}

fn control(g: &mut Graph, truth: &[V3], n: usize) {
    for i in 0..n {
        let p = i * 7;
        g.add_factor(Factor::new(
            &format!("c{i}"),
            "survey",
            &format!("g{i}"),
            vec![0.01; 3],
            position(p, truth[p], 3, None),
        ));
    }
}

fn shake(g: &mut Graph) {
    let mut rng = Rng::new(3);
    for c in 0..g.state.cameras.len() {
        let d: Vec<f64> = (0..6).map(|k| rng.gauss() * if k < 3 { 0.003 } else { 0.05 }).collect();
        g.state.move_camera(c, &d);
    }
    for p in &mut g.state.points {
        *p = add(p, &[rng.gauss(), rng.gauss(), rng.gauss()], 0.03);
    }
}

#[test]
fn analytic_derivatives_match_differences() {
    let (g, _) = scene(0.5, [true; LENS_TERMS]);
    let l = Layout::new(&g);
    let t = g.tracks()[11];
    let o = g.seen(&t)[2];
    let c = o.camera as usize;
    let p = project(&g, &l, &g.state, t.class, &g.state.points[t.point], &o, false).unwrap();
    let mut s = g.state.clone();
    let f = |s: &State| s.project(c, &s.points[t.point]).map(|px| vec![px[0] / 0.5, px[1] / 0.5]);
    let parts =
        differentiate(&l, &mut s, &[Node::Camera(c), Node::Lens(0), Node::Point(t.point)], 2, &f).unwrap();
    for i in 0..2 {
        let mine: [&[f64]; 3] = [&p.pose[i], &p.lens[i], &p.point[i]];
        for (part, m) in parts.iter().zip(mine) {
            for (a, b) in part.row(i).iter().zip(m) {
                assert!((a - b).abs() < 1e-4 * (1. + a.abs()), "{:?}: {a} vs {b}", part.node);
            }
        }
    }
}

#[test]
fn recovers_a_shaken_scene_with_control() {
    let (mut g, truth) = scene(0., parse_terms("f+k1").unwrap());
    control(&mut g, &truth, 8);
    let d = norm(&sub(&truth[1], &truth[2]));
    g.add_factor(Factor::new("bar", "tape", "bar", vec![0.005], distance(1, 2, d)));
    shake(&mut g);
    g.state.groups[0].offset[0] = 0.02;
    g.state.refresh_group(0);
    let out = g.solve(&Settings::default()).unwrap();
    assert!(out.converged && out.cost < 1e-6, "{out:?}");
    assert!(g.state.groups[0].offset[0].abs() < 1e-6);
    assert!(norm(&sub(&g.state.points[100], &truth[100])) < 1e-5);
}

#[test]
fn predicted_decrease_matches_a_small_step() {
    let (mut g, truth) = scene(0.5, [false; LENS_TERMS]);
    control(&mut g, &truth, 6);
    g.solve(&Settings::default()).unwrap();
    g.state.points[3][0] += 1e-3;
    let l = Layout::new(&g);
    let sys = System::new(&g, &l, &g.state, true).unwrap();
    let r = sys.reduce(&l, 0.1).unwrap();
    let dx = r.solve(0.1).unwrap();
    let dp = r.recover(&l, &sys, &dx);
    let predicted = sys.predicted(&l, &dx, &dp);
    let mut next = g.state.clone();
    for (c, &b) in l.camera.iter().enumerate() {
        let at = l.blocks[b].start;
        next.move_camera(c, &dx[at..at + 6]);
    }
    for (m, d) in l.landmarks.iter().zip(&dp) {
        next.points[m.point] = add(&next.points[m.point], d, 1.);
    }
    let actual = sys.cost - optimize::cost(&g, &l, &next).unwrap();
    assert!((actual - predicted).abs() < 0.02 * predicted, "{actual} vs {predicted}");
}

#[test]
fn eliminated_and_kept_points_have_the_same_covariance() {
    let (mut g, truth) = scene(0.5, parse_terms("f").unwrap());
    control(&mut g, &truth, 6);
    g.solve(&Settings::default()).unwrap();
    let a = g.covariance().unwrap();
    // A negligible tie keeps the point in the direct system.
    g.add_factor(Factor::new("tie", "t", "t", vec![1e6], distance(50, 51, 1.)));
    let b = g.covariance().unwrap();
    let (ca, cb) = (a.point(50), b.point(50));
    for i in 0..9 {
        assert!((ca[i] - cb[i]).abs() < 1e-5 * ca[0], "{ca:?} {cb:?}");
    }
    let f = |s: &State| Some(vec![norm(&sub(&s.points[50], &s.points[60]))]);
    let nodes = [Node::Point(50), Node::Point(60)];
    let va = a.variance(&a.gradients(&nodes, 1, &f).unwrap()[0]);
    let vb = b.variance(&b.gradients(&nodes, 1, &f).unwrap()[0]);
    assert!((va - vb).abs() < 1e-4 * va);
    let many: Vec<Gradient> = (0..3).chain(0..1).map(|k| a.coordinate(Node::Point(50), k)).collect();
    assert!((a.gram(&many)[0] - ca[0]).abs() < 1e-8 * ca[0]);
    assert_eq!(a.weak_directions(10., 1.), Some(0));
}

#[test]
fn gauge_holds_a_free_scene_in_place() {
    let (mut g, _) = scene(0.5, [false; LENS_TERMS]);
    g.gauge = Some(Gauge::all([0.; 3]));
    shake(&mut g);
    let before: Vec<V3> = g.state.cameras.iter().map(|c| c.center).collect();
    assert!(g.solve(&Settings::default()).unwrap().converged);
    let mid = |p: &[V3]| p.iter().fold([0.; 3], |a, x| add(&a, x, 0.1));
    let after: Vec<V3> = g.state.cameras.iter().map(|c| c.center).collect();
    assert!(norm(&sub(&mid(&before), &mid(&after))) < 1e-3);
    let cov = g.covariance().unwrap();
    let c = cov.camera(4).unwrap();
    assert!(c[21] > 0. && c[21] < 1.);
    assert_eq!(cov.weak_directions(10., 1.), Some(0));
}

#[test]
fn calibration_finds_the_noise() {
    let (mut g, truth) = scene(1.0, [false; LENS_TERMS]);
    g.classes[0].loss = Loss::Squared;
    control(&mut g, &truth, 6);
    g.solve(&Settings::default()).unwrap();
    let k = g.calibrate()[0];
    assert!((k - 2.).abs() < 0.15, "{k}");
    let cov = g.covariance().unwrap();
    assert!(g.cluster_inflation(&cov) < 2.);
}

#[test]
fn edges_silhouettes_and_bounds() {
    let (mut g, _) = scene(0., [false; LENS_TERMS]);
    g.state.cameras.iter_mut().for_each(|c| c.fixed = true);
    let (a, b) = (g.state.add_point([0., 0., -2.]), g.state.add_point([0., 0., 4.]));
    let r = g.state.add_var("radius", vec![1.5], 1.);
    let mut picks = vec![];
    for c in 0..10 {
        let o = g.state.cameras[c].center;
        let to = sub(&[0., 0., 1.], &o);
        let side = crate::geom::unit(&crate::geom::cross(&to, &[0., 0., 1.]));
        let flat = to[0].hypot(to[1]);
        let alpha = (1.5f64 / flat).asin();
        let toward = unit2(to);
        for sign in [-1., 1.] {
            let reach = (flat * flat - 2.25).sqrt();
            let dir = add(&toward.map(|v| v * alpha.cos()), &side, sign * alpha.sin());
            let x = add(&[o[0], o[1], 1.], &dir, reach);
            picks.push((c, g.state.project(c, &x).unwrap()));
        }
    }
    for (c, px) in picks {
        g.add_factor(Factor::new("limb", "edges", "cyl", vec![0.5], silhouette(c, a, b, r, px)));
    }
    for p in [a, b] {
        let at = g.state.points[p];
        g.add_factor(Factor::new("z", "z", "z", vec![0.01], on_plane(p, at, [0., 0., 1.], None)));
        g.state.points[p][0] += 0.2;
    }
    g.state.vars[r].value[0] = 1.2;
    g.solve(&Settings::default()).unwrap();
    assert!((g.state.vars[r].value[0] - 1.5).abs() < 0.02, "{:?}", g.state.vars[r].value);

    let m = bounded(distance(a, b, 0.), Some(10.), None);
    let mut out = [0.];
    assert!(m.residual(&g.state, &mut out) && (out[0] + 4.).abs() < 0.01);
    let mid = g.state.project(0, &[0., 0., 1.]).unwrap();
    assert!(edge(0, a, b, mid).residual(&g.state, &mut out) && out[0].abs() < 1.);
}

fn unit2(v: V3) -> V3 {
    crate::geom::unit(&[v[0], v[1], 0.])
}

#[test]
fn rejects_factors_without_provenance() {
    let (mut g, truth) = scene(0., [false; LENS_TERMS]);
    g.add_factor(Factor::new("x", "", "g", vec![1.; 3], position(0, truth[0], 3, None)));
    assert!(g.solve(&Settings::default()).is_err());
}

#[test]
fn loose_control_moves_a_stiff_scene_at_once() {
    let (mut g, truth) = scene(0., [false; LENS_TERMS]);
    g.classes[0].scale = 0.01;
    control(&mut g, &truth, 6);
    g.factors.iter_mut().for_each(|f| f.sigma = vec![50.; 3]);
    Gauge::apply(&mut g.state, &[0.; 3], &[3., -2., 1., 0.02, 0.01, -0.03, 0.01]);
    let out = g.solve(&Settings { max_iterations: 6, ..Settings::default() }).unwrap();
    assert!(out.cost < 1e-3 * out.initial, "{out:?}");
}

#[test]
fn placing_the_scene_respects_held_directions() {
    let (mut g, truth) = scene(0., [false; LENS_TERMS]);
    for i in 0..6 {
        let m = position(i * 7, truth[i * 7], 2, None);
        g.add_factor(Factor::new("c", "map", "g", vec![0.01; 2], m));
    }
    g.gauge = Some(Gauge::axes([0.; 3], &[false, false, true, false, false, false, false]));
    Gauge::apply(&mut g.state, &[0.; 3], &[3., -2., 1., 0., 0., 0.05, 0.02]);
    g.solve(&Settings { max_iterations: 6, ..Settings::default() }).unwrap();
    let d = sub(&g.state.points[100], &truth[100]);
    assert!(d[0].hypot(d[1]) < 1e-4 && (d[2] - 1.).abs() < 1e-3, "{d:?}");
}
