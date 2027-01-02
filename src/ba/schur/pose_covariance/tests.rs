use super::*;
use crate::auto_types::camera_center_from_w2c;
use crate::auto_types::evidence::transform_covariance;
use crate::ba::{project_px_lens, solve, BaLens, BaObs, BaOptions};
use crate::geom::{add, cross, mul3, mv3, rodrigues, sub, tr3, Camera, M3, V3};
use crate::linalg::{solve_small, sym_eig};

const NOISE: f64 = 0.4;

fn scene(cameras: usize, points: usize) -> BaProblem {
    sized_scene(cameras, points, 1.0)
}

fn sized_scene(cameras: usize, points: usize, size: f64) -> BaProblem {
    let mut rng = geom::Rng::new(7);
    let mut p = BaProblem::default();
    p.lenses.push(BaLens::fixed([800., 399.5, 299.5, 0., 0., 0., 0.]));
    for i in 0..cameras {
        let a = -0.7 + 1.4 * i as f64 / (cameras - 1) as f64;
        let eye = [5. * a.sin(), -5. * a.cos(), 1. + 0.4 * (i % 3) as f64].map(|v| size * v);
        let c = Camera::look_at(eye, [0.2 * size, 0.1 * size, 0.], 800., 399.5, 299.5);
        p.cameras.push(BaCamera { r: c.r, t: c.t, lens: 0, fixed: false, fixed_t: [false; 3] });
    }
    for point in 0..points {
        let x = [rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), rng.range(-1., 1.)].map(|v| size * v);
        p.points.push(x);
        for (cam, c) in p.cameras.iter().enumerate() {
            let px = project_px_lens(&c.r, &c.t, &p.lenses[0], &x).unwrap();
            p.obs.push(BaObs { cam, point, px });
        }
    }
    p
}

fn solved(truth: &BaProblem, seed: u64, bias: impl Fn(&V3, usize) -> [f64; 2]) -> BaProblem {
    let mut rng = geom::Rng::new(seed);
    let mut p = truth.clone();
    for o in &mut p.obs {
        let b = bias(&truth.points[o.point], o.cam);
        o.px = [o.px[0] + b[0] + NOISE * rng.gauss(), o.px[1] + b[1] + NOISE * rng.gauss()];
    }
    solve(&mut p, &BaOptions { max_iters: 20, huber_px: 100., rel_tol: 1e-12 });
    p
}

fn quiet(_: &V3, _: usize) -> [f64; 2] {
    [0.; 2]
}

/// Rotation vector of a small rotation.
fn log(m: &M3) -> V3 {
    [0.5 * (m[7] - m[5]), 0.5 * (m[2] - m[6]), 0.5 * (m[3] - m[1])]
}

/// `[δ, dc]` taking `truth` to the estimate.
fn pose_error(r: &M3, center: &V3, truth: &BaCamera) -> [f64; 6] {
    let d = log(&mul3(&tr3(r), &truth.r));
    let c = sub(center, &camera_center_from_w2c(&truth.r, &truth.t));
    [d[0], d[1], d[2], c[0], c[1], c[2]]
}

fn mahalanobis(cov: &PoseCovariance, e: &[f64; 6]) -> f64 {
    let m: Vec<Vec<f64>> = cov.chunks(6).map(<[f64]>::to_vec).collect();
    dot(&solve_small(&m, e).unwrap(), e)
}

fn assert_definite(cov: &PoseCovariance) {
    let s: Vec<f64> = (0..6).map(|i| cov[7 * i].sqrt()).collect();
    let corr: Vec<Vec<f64>> =
        (0..6).map(|i| (0..6).map(|j| cov[6 * i + j] / (s[i] * s[j])).collect()).collect();
    assert!(sym_eig(&corr).0[0] > 0.0);
}

#[test]
fn held_datum_matches_monte_carlo_and_center_covariance() {
    let mut truth = scene(6, 60);
    truth.cameras[0].fixed = true;
    truth.cameras[5].fixed = true;
    let (mut chi, mut shift, mut predicted, mut n) = (0.0, 0.0, 0.0, 0.0);
    for seed in 0..40 {
        let p = solved(&truth, 100 + seed, quiet);
        // Refitting the points through the true cameras removes their own noise.
        let mut held = p.clone();
        held.cameras = truth.cameras.iter().map(|c| BaCamera { fixed: true, ..c.clone() }).collect();
        solve(&mut held, &BaOptions { max_iters: 20, huber_px: 100., rel_tol: 1e-12 });
        let u = pose_uncertainty(&p, 100., None);
        assert!(u[0].is_none() && u[5].is_none());
        if seed == 0 {
            let old = super::super::covariances(&p, 100.).unwrap();
            let cov = u[2].unwrap().cov;
            for k in 0..9 {
                let (got, want) = (cov[6 * (3 + k / 3) + 3 + k % 3], old.centers[2][k]);
                assert!((got - want).abs() < 1e-6 * old.centers[2][0].abs().max(1e-12) + 1e-14);
            }
        }
        for (cam, u) in u.iter().enumerate() {
            let Some(u) = u else { continue };
            let c = &p.cameras[cam];
            chi += mahalanobis(
                &u.cov,
                &pose_error(&c.r, &camera_center_from_w2c(&c.r, &c.t), &truth.cameras[cam]),
            );
            let mut sq = 0.0;
            for (i, x) in p.points.iter().enumerate() {
                let a = project_px_lens(&c.r, &c.t, &p.lenses[0], x).unwrap();
                let t = &truth.cameras[cam];
                let b = project_px_lens(&t.r, &t.t, &p.lenses[0], &held.points[i]).unwrap();
                sq += 0.5 * ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2));
            }
            shift += sq / p.points.len() as f64;
            predicted += u.shift_px.powi(2);
            n += 1.0;
        }
    }
    assert!((chi / n / 6.0 - 1.0).abs() < 0.25, "normalized chi2 {}", chi / n / 6.0);
    assert!((shift / predicted - 1.0).abs() < 0.3, "shift ratio {}", shift / predicted);
}

/// Linearized similarity `x' = x + t + w × (x - o) + s (x - o)` from `a` to `b`.
fn align(a: &[V3], b: &[V3]) -> (V3, [f64; 7]) {
    let o = a.iter().fold([0.; 3], |m, x| add(&m, x, 1. / a.len() as f64));
    let axes = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let mut g = vec![vec![0.; 7]; 7];
    let mut rhs = vec![0.; 7];
    for (x, y) in a.iter().zip(b) {
        let r = sub(x, &o);
        let modes =
            [axes[0], axes[1], axes[2], cross(&axes[0], &r), cross(&axes[1], &r), cross(&axes[2], &r), r];
        for i in 0..7 {
            rhs[i] += geom::dot(&modes[i], &sub(y, x));
            for j in 0..7 {
                g[i][j] += geom::dot(&modes[i], &modes[j]);
            }
        }
    }
    (o, solve_small(&g, &rhs).unwrap().try_into().unwrap())
}

#[test]
fn free_datum_matches_monte_carlo() {
    // A radius far from 1 exposes unit errors in the datum.
    let chi = free_datum_chi(&sized_scene(6, 60, 8.0));
    assert!((chi - 1.0).abs() < 0.25, "normalized chi2 {chi}");
}

#[test]
fn free_datum_holds_with_partial_views_and_a_free_focal() {
    let mut truth = sized_scene(8, 90, 0.2);
    truth.obs.retain(|o| (o.point * 8 / 90).abs_diff(o.cam) <= 2);
    truth.lenses[0].free[0] = true;
    let chi = free_datum_chi(&truth);
    assert!((chi - 1.0).abs() < 0.3, "normalized chi2 {chi}");
}

fn free_datum_chi(truth: &BaProblem) -> f64 {
    let (mut chi, mut n) = (0.0, 0.0);
    for seed in 0..40 {
        let mut start = truth.clone();
        fix_gauge(&mut start, 0);
        let p = solved(&start, 300 + seed, quiet);
        let (o, [tx, ty, tz, wx, wy, wz, s]) = align(&p.points, &truth.points);
        for (cam, u) in pose_uncertainty(&p, 100., None).into_iter().enumerate() {
            let u = u.unwrap();
            let c = &p.cameras[cam];
            let center = camera_center_from_w2c(&c.r, &c.t);
            let r = sub(&center, &o);
            let moved = add(&add(&add(&center, &[tx, ty, tz], 1.), &cross(&[wx, wy, wz], &r), 1.), &r, s);
            let rot = mul3(&c.r, &tr3(&rodrigues(&[wx, wy, wz])));
            chi += mahalanobis(&u.cov, &pose_error(&rot, &moved, &truth.cameras[cam]));
            n += 1.0;
        }
    }
    chi / n / 6.0
}

#[test]
fn uncertainty_ignores_gauge_and_world_frame() {
    let truth = scene(6, 80);
    let mut a = truth.clone();
    fix_gauge(&mut a, 0);
    let a = solved(&a, 5, quiet);
    let mut b = a.clone();
    for c in &mut b.cameras {
        c.fixed = false;
        c.fixed_t = [false; 3];
    }
    fix_gauge(&mut b, 4);
    let (ua, ub) = (pose_uncertainty(&a, 100., None), pose_uncertainty(&b, 100., None));

    let (rot, scale) = (rodrigues(&[0.3, -0.8, 0.5]), 7.0);
    let mut moved = a.clone();
    let carry = |x: &V3| add(&[10., -4., 3.], &mv3(&rot, x), scale);
    moved.points = a.points.iter().map(carry).collect();
    for c in &mut moved.cameras {
        let center = carry(&camera_center_from_w2c(&c.r, &c.t));
        c.r = mul3(&c.r, &tr3(&rot));
        c.t = mv3(&c.r, &center).map(|v| -v);
    }
    let um = pose_uncertainty(&moved, 100., None);
    for i in 0..6 {
        let (x, y, z) = (ua[i].unwrap(), ub[i].unwrap(), um[i].unwrap());
        assert_definite(&x.cov);
        assert!((x.shift_px / y.shift_px - 1.).abs() < 1e-6);
        assert!((x.shift_px / z.shift_px - 1.).abs() < 1e-6);
        let carried = transform_covariance(&x.cov, &rot, scale);
        for k in 0..6 {
            assert!((x.cov[7 * k] / y.cov[7 * k] - 1.).abs() < 1e-6);
            assert!(
                (carried[7 * k] / z.cov[7 * k] - 1.).abs() < 1e-5,
                "camera {i} axis {k}: {}",
                carried[7 * k] / z.cov[7 * k]
            );
        }
    }
}

#[test]
fn shared_errors_widen_uncertainty() {
    let mut truth = scene(8, 600);
    fix_gauge(&mut truth, 0);
    let mean = |p: &BaProblem| {
        let u = pose_uncertainty(p, 100., None);
        u.iter().flatten().map(|u| u.shift_px).sum::<f64>() / u.len() as f64
    };
    let clean = solved(&truth, 9, quiet);
    // Each camera sees a smooth warp, the signature of unmodelled optics.
    let warped = solved(&truth, 9, |x, cam| {
        let phase = cam as f64 * 1.7;
        [0.5 * (2. * x[0] + phase).sin(), 0.5 * (2. * x[2] - phase).cos()]
    });
    let rms = |p: &BaProblem| {
        let e = super::super::obs_errors(p);
        (e.iter().map(|v| v * v).sum::<f64>() / e.len() as f64).sqrt()
    };
    let formal_growth = rms(&warped) / rms(&clean);
    let growth = mean(&warped) / mean(&clean);
    assert!(growth > 1.5 * formal_growth, "{growth} vs {formal_growth}");
}

#[test]
fn unsupported_and_degenerate_solves_have_no_covariance() {
    let mut truth = scene(5, 60);
    fix_gauge(&mut truth, 0);
    let mut p = solved(&truth, 3, quiet);
    let mut kept = 0;
    p.obs.retain(|o| {
        kept += usize::from(o.cam == 4);
        o.cam != 4 || kept <= 2
    });
    let u = pose_uncertainty(&p, 100., None);
    assert!(u[4].is_none());
    assert!(u[..4].iter().all(Option::is_some));

    assert!(pose_uncertainty(&BaProblem::default(), 1., None).is_empty());
    // A second group of cameras that shares no track leaves the system singular.
    let mut split = solved(&truth, 3, quiet);
    split.obs.retain(|o| (o.cam < 2) == (o.point < 30));
    assert!(pose_uncertainty(&split, 100., None).iter().all(Option::is_none));
}

#[test]
fn free_lenses_widen_uncertainty() {
    let mut truth = sized_scene(6, 120, 8.0);
    fix_gauge(&mut truth, 0);
    let mut p = solved(&truth, 11, quiet);
    let fixed = pose_uncertainty(&p, 100., None)[3].unwrap();
    p.lenses[0].free[0] = true;
    p.lenses[0].free[3] = true;
    let free = pose_uncertainty(&p, 100., None)[3].unwrap();
    assert_definite(&free.cov);
    assert!(free.shift_px > fixed.shift_px);
    assert!((0..6).all(|k| free.cov[7 * k] > 0.99 * fixed.cov[7 * k]));
}
