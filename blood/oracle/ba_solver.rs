//! Prints the values that `src/ba/solver_oracle_tests.blood` asserts.
use sight::auto_types::camera_center_from_w2c;
use sight::ba::{self, BaCamera, BaObs, BaOptions, BaProblem, BaSummary, RobustLoss};
use sight::geom::{cross, mul3, mv3, rodrigues, sub, unit, Rng};

struct Fnv(u64);
impl Fnv {
    fn word(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(1099511628211);
    }
    fn all(&mut self, v: &[f64]) {
        v.iter().for_each(|x| self.word(x.to_bits()));
    }
}

fn look_at(eye: [f64; 3], target: [f64; 3]) -> ([f64; 9], [f64; 3]) {
    let fwd = unit(&sub(&target, &eye));
    let right = unit(&cross(&fwd, &[0.0, 0.0, 1.0]));
    let down = cross(&fwd, &right);
    let r = [right[0], right[1], right[2], down[0], down[1], down[2], fwd[0], fwd[1], fwd[2]];
    let t = mv3(&r, &eye).map(|v| -v);
    (r, t)
}

fn digest(p: &BaProblem) -> u64 {
    let mut h = Fnv(14695981039346656037);
    for c in &p.cameras {
        h.all(&c.r);
        h.all(&c.t);
    }
    for l in &p.lenses {
        h.all(&l.p);
        h.all(&[l.aspect]);
    }
    for x in &p.points {
        h.all(x);
    }
    for o in &p.obs {
        h.word(o.cam as u64);
        h.word(o.point as u64);
        h.all(&o.px);
    }
    h.0
}

fn problem() -> BaProblem {
    let mut rng = Rng::new(801);
    let (w, h) = (640.0, 480.0);
    let true_fx = 535.4;
    let true_fy = 539.8;
    let true_aspect = true_fy / true_fx;
    let true_p = [true_fx, 316.2, 244.7, 0.18, -0.35, -0.004, 0.003];
    let mut cams = Vec::new();
    for i in 0..16 {
        let a = i as f64 * 0.22 - 1.5;
        let elev = 0.6 + 0.55 * (i as f64 * 0.9).sin();
        let rad = 3.8 + 0.4 * (i as f64 * 0.6).cos();
        let (r0, t) = look_at([rad * a.cos(), rad * a.sin(), elev], [0.05 * (i % 3) as f64, -0.05, 0.0]);
        let roll = rodrigues(&[0.0, 0.0, 0.25 * (i as f64 * 1.1).sin()]);
        let r = mul3(&roll, &r0);
        let c = camera_center_from_w2c(&r0, &t);
        cams.push((r, mv3(&r, &c).map(|v| -v)));
    }
    let points: Vec<[f64; 3]> =
        (0..650).map(|_| [rng.range(-1.8, 1.8), rng.range(-1.8, 1.8), rng.range(-1.4, 1.4)]).collect();
    let mut prob = BaProblem::default();
    prob.lenses.push(ba::self_calibration_lens_with_diversity(
        [600.0, 319.5, 239.5, 0.0, 0.0, 0.0, 0.0],
        w,
        h,
        cams.len(),
        1.5,
    ));
    for (ci, (r, t)) in cams.iter().enumerate() {
        let (rn, tn) = if ci == 0 {
            (*r, *t)
        } else {
            (
                mul3(
                    &rodrigues(&[
                        rng.range(-0.015, 0.015),
                        rng.range(-0.015, 0.015),
                        rng.range(-0.015, 0.015),
                    ]),
                    r,
                ),
                [t[0] + rng.range(-0.04, 0.04), t[1] + rng.range(-0.04, 0.04), t[2] + rng.range(-0.04, 0.04)],
            )
        };
        prob.cameras.push(BaCamera { r: rn, t: tn, lens: 0, fixed: false, fixed_t: [false; 3] });
    }
    for x in &points {
        let mut obs = Vec::new();
        for (ci, (r, t)) in cams.iter().enumerate() {
            if let Some(q) = ba::project_px_aspect(r, t, &true_p, true_aspect, x) {
                if q[0] >= 5.0 && q[1] >= 5.0 && q[0] < w - 5.0 && q[1] < h - 5.0 {
                    let is_out = rng.next_f64() < 0.04;
                    let noise = if is_out { 14.0 } else { 0.12 };
                    obs.push(BaObs {
                        cam: ci,
                        point: prob.points.len(),
                        px: [q[0] + noise * rng.gauss(), q[1] + noise * rng.gauss()],
                    });
                }
            }
        }
        if obs.len() >= 3 {
            prob.obs.extend(obs);
            prob.points.push([
                x[0] + rng.range(-0.04, 0.04),
                x[1] + rng.range(-0.04, 0.04),
                x[2] + rng.range(-0.04, 0.04),
            ]);
        }
    }
    ba::fix_gauge(&mut prob, 0);
    prob
}

fn show(tag: &str, p: &BaProblem, s: &BaSummary) {
    let l = &p.lenses[0];
    println!(
        "{tag} it={} rms {:?} -> {:?} cost {:?} -> {:?} lens {:?} aspect {:?}",
        s.iterations, s.initial_rms_px, s.final_rms_px, s.initial_cost, s.final_cost, l.p, l.aspect
    );
}

fn main() {
    let prob = problem();
    println!("problem {} obs {} points {}", digest(&prob), prob.obs.len(), prob.points.len());
    println!("free {:?} sigma {:?} aspect_free {}", prob.lenses[0].free, prob.lenses[0].sigma, prob.lenses[0].aspect_free);
    for n in [1, 2, 4, 8, 16, 50] {
        let mut p = prob.clone();
        let s = ba::solve_robust(
            &mut p,
            &BaOptions { max_iters: n, huber_px: 1.5, rel_tol: 1e-9 },
            RobustLoss::Cauchy(1.5),
        );
        show(&format!("first{n}"), &p, &s);
    }
    let mut p = prob.clone();
    ba::solve_robust(&mut p, &BaOptions { max_iters: 50, huber_px: 1.5, rel_tol: 1e-9 }, RobustLoss::Cauchy(1.5));
    let errs = ba::obs_errors(&p);
    let keep: Vec<bool> = errs.iter().map(|&e| e < 2.0).collect();
    p.obs = p.obs.iter().zip(keep).filter_map(|(o, k)| k.then_some(*o)).collect();
    println!("kept {}", p.obs.len());
    let fin = ba::solve_robust(
        &mut p,
        &BaOptions { max_iters: 50, huber_px: 0.8, rel_tol: 1e-10 },
        RobustLoss::Huber(0.8),
    );
    show("final", &p, &fin);
    let c = ba::covariances(&p, 0.8).unwrap();
    println!("sigma2 {:?} center3 {:?} point7 {:?}", c.sigma2, c.centers[3], c.points[7]);
}
