//! Prints the digests that `src/geom_tests.blood` asserts.
use sight::geom::*;

fn main() {
    let mut rng = Rng::new(42);
    let mut h = 14695981039346656037u64;
    let mut eat = |x: f64| h = (h ^ x.to_bits()).wrapping_mul(1099511628211);
    let c = Camera {
        r: [0.36, 0.48, -0.8, -0.8, 0.6, 0.0, 0.48, 0.64, 0.6],
        t: [0.1, -0.2, 6.0],
        f: 900.0,
        cx: 480.0,
        cy: 300.0,
        k1: 0.0,
    };
    for _ in 0..500 {
        let x = [rng.range(-2.0, 2.0), rng.range(-2.0, 2.0), rng.range(-2.0, 2.0)];
        let (p, z) = c.project(&x);
        let q = Camera { k1: 0.03, ..c }.undistort(&p);
        [p[0], p[1], z, q[0], q[1]].into_iter().for_each(&mut eat);
        c.ray(&p).into_iter().for_each(&mut eat);
        unit(&cross(&x, &mv3(&mul3(&c.r, &tr3(&c.r)), &x))).into_iter().for_each(&mut eat);
    }
    let start = [0.0, 0.0, 0.0];
    let res = |p: &[f64]| -> Vec<f64> {
        (0..9).map(|i| { let t = i as f64; p[0] + p[1] * t + p[2] * t * t - 1.0 / (1.0 + t) }).collect()
    };
    let (x, cost) = lm_small(&start, &res, 40);
    x.into_iter().chain([cost]).for_each(&mut eat);
    let bowl = |p: &[f64]| {
        (p[0] - 1.0) * (p[0] - 1.0) + (p[1] + p[0] * p[2]) * (p[1] + p[0] * p[2]) + p[2] * p[2]
    };
    let (x, cost) = nelder_mead(&bowl, &start, &[0.5, 0.0, 0.3], 200, 1e-14);
    x.into_iter().chain([cost]).for_each(&mut eat);
    println!("GEOM {h}");
}
