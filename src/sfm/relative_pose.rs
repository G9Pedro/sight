//! Relative pose of a calibrated pair, refined on its five degrees of freedom.
//!
//! Through a narrow field of view, or over nearly flat structure, the linear
//! eight-point fit is ill-conditioned, and two poses explain a pair almost
//! equally well. One reverses the depth of the other by mirroring both the
//! lateral motion and the tilt. A reconstruction grown from the wrong pose
//! stays in that basin, so both are refined here and compared on their
//! geometric error.
use super::two_view::midpoint_depths;
use super::{any_perpendicular, kabsch, log_so3, M3, V2, V3};
use crate::geom::{cross, dot, mul3, mv3, norm, rodrigues, tr3, unit};
use crate::linalg::solve_small;

const MAX_POINTS: usize = 500;
/// Robust scale of the final fit, in pixels.
const ROBUST_PX: f64 = 1.0;
/// Residuals beyond this many robust scales count equally.
const CAP: f64 = 4.0;
/// Tilt that separates the two initial guesses, in radians.
const START_TILT: f64 = 0.05;

/// One refined relative pose. `cost` is the mean capped Sampson cost in px².
#[derive(Clone, Copy, Debug)]
pub(super) struct Relative {
    pub r: M3,
    pub t: V3,
    pub cost: f64,
}

fn essential(r: &M3, t: &V3) -> M3 {
    mul3(&[0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0], r)
}

/// Signed Sampson distance, so that finite differences stay valid at zero.
fn sampson(e: &M3, a: &V2, b: &V2) -> f64 {
    let fa = mv3(e, &[a[0], a[1], 1.0]);
    let gx = e[0] * b[0] + e[3] * b[1] + e[6];
    let gy = e[1] * b[0] + e[4] * b[1] + e[7];
    let den = (fa[0] * fa[0] + fa[1] * fa[1] + gx * gx + gy * gy).sqrt();
    if den <= 1e-300 {
        return f64::INFINITY;
    }
    (b[0] * fa[0] + b[1] * fa[1] + fa[2]) / den
}

struct Pair {
    a: Vec<V2>,
    b: Vec<V2>,
    f: f64,
}

fn cost(errs: &[f64], scale: f64) -> f64 {
    let sum: f64 = errs
        .iter()
        .map(|e| {
            let e = e.abs().min(CAP * scale);
            if e <= scale {
                e * e
            } else {
                2.0 * scale * e - scale * scale
            }
        })
        .sum();
    sum / errs.len().max(1) as f64
}

/// Apply a step of three rotation and two tangent translation coordinates.
fn moved(r: &M3, t: &V3, u: &V3, v: &V3, d: &[f64]) -> (M3, V3) {
    let next = std::array::from_fn(|k| t[k] + d[3] * u[k] + d[4] * v[k]);
    (mul3(&rodrigues(&[d[0], d[1], d[2]]), r), unit(&next))
}

impl Pair {
    fn new(a: &[V2], b: &[V2], f: f64) -> Self {
        let n = a.len().min(b.len());
        let m = n.min(MAX_POINTS);
        let pick = |p: &[V2]| (0..m).map(|i| p[i * n / m]).collect();
        Self { a: pick(a), b: pick(b), f }
    }

    fn errors(&self, r: &M3, t: &V3, out: &mut [f64]) {
        let e = essential(r, t);
        for ((a, b), o) in self.a.iter().zip(&self.b).zip(out) {
            *o = (sampson(&e, a, b) * self.f).clamp(-1e3, 1e3);
        }
    }

    fn cost(&self, r: &M3, t: &V3) -> f64 {
        let mut errs = vec![0.0; self.a.len()];
        self.errors(r, t, &mut errs);
        cost(&errs, ROBUST_PX)
    }

    /// Levenberg–Marquardt on the robust Sampson cost.
    fn descend(&self, mut r: M3, mut t: V3, scale: f64, iters: usize) -> (M3, V3) {
        let n = self.a.len();
        let mut errs = vec![0.0; n];
        let mut next = vec![0.0; n];
        let mut jac = vec![0.0; 5 * n];
        self.errors(&r, &t, &mut errs);
        let mut now = cost(&errs, scale);
        let mut lambda = 1e-3;
        for _ in 0..iters {
            let u = any_perpendicular(&t);
            let v = cross(&t, &u);
            let h = 1e-6;
            for (k, col) in jac.chunks_exact_mut(n).enumerate() {
                let mut d = [0.0; 5];
                d[k] = h;
                let (r2, t2) = moved(&r, &t, &u, &v, &d);
                self.errors(&r2, &t2, col);
                for (c, e) in col.iter_mut().zip(&errs) {
                    *c = (*c - e) / h;
                }
            }
            let mut a = [[0.0; 5]; 5];
            let mut g = [0.0; 5];
            for (i, &e) in errs.iter().enumerate() {
                if e.abs() >= CAP * scale {
                    continue;
                }
                let w = (scale / e.abs().max(1e-12)).min(1.0);
                let j: [f64; 5] = std::array::from_fn(|k| jac[k * n + i]);
                for p in 0..5 {
                    g[p] -= w * j[p] * e;
                    for q in 0..5 {
                        a[p][q] += w * j[p] * j[q];
                    }
                }
            }
            let mut improved = false;
            for _ in 0..8 {
                let mut damped: Vec<Vec<f64>> = a.iter().map(|row| row.to_vec()).collect();
                for (p, row) in damped.iter_mut().enumerate() {
                    row[p] += lambda * a[p][p].max(1e-6);
                }
                if let Some(d) = solve_small(&damped, &g) {
                    let (r2, t2) = moved(&r, &t, &u, &v, &d);
                    self.errors(&r2, &t2, &mut next);
                    let c2 = cost(&next, scale);
                    if c2 < now {
                        improved = now - c2 > 1e-6 * now;
                        (r, t, now) = (r2, t2, c2);
                        std::mem::swap(&mut errs, &mut next);
                        lambda = (lambda * 0.3).max(1e-9);
                        break;
                    }
                }
                lambda *= 10.0;
            }
            if !improved {
                break;
            }
        }
        (r, t)
    }

    /// Refine from a coarse to a fine robust scale, so that rough guesses converge.
    fn refine(&self, r: M3, t: V3) -> Relative {
        let (mut r, mut t) = (r, unit(&t));
        for (scale, iters) in [(16.0, 10), (4.0, 15), (ROBUST_PX, 40)] {
            (r, t) = self.descend(r, t, scale, iters);
        }
        Relative { r, t: self.oriented(&r, t), cost: self.cost(&r, &t) }
    }

    fn in_front(&self, r: &M3, t: &V3) -> usize {
        self.a
            .iter()
            .zip(&self.b)
            .filter(|(a, b)| {
                let (l1, l2, _) = midpoint_depths(r, t, a, b);
                l1 > 0.0 && l2 > 0.0
            })
            .count()
    }

    /// The sign of `t` that puts more points in front of both cameras.
    fn oriented(&self, r: &M3, t: V3) -> V3 {
        let back = t.map(|x| -x);
        if self.in_front(r, &back) > self.in_front(r, &t) {
            back
        } else {
            t
        }
    }

    /// The rotation that best explains the flow alone.
    fn flow_rotation(&self) -> M3 {
        let bearings = |p: &[V2]| p.iter().map(|q| unit(&[q[0], q[1], 1.0])).collect::<Vec<_>>();
        kabsch(&bearings(&self.a), &bearings(&self.b)).0
    }

    /// Principal direction of the flow that rotation leaves unexplained.
    fn parallax_direction(&self, flow: &M3) -> V3 {
        let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
        for (p, q) in self.a.iter().zip(&self.b) {
            let m = mv3(flow, &[p[0], p[1], 1.0]);
            let (dx, dy) = (q[0] - m[0] / m[2], q[1] - m[1] / m[2]);
            xx += dx * dx;
            xy += dx * dy;
            yy += dy * dy;
        }
        let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
        [angle.cos(), angle.sin(), 0.0]
    }
}

/// The pose that explains the same flow with depth reversed: the tilt about
/// the flow rotation and the lateral motion are both mirrored.
fn reversed(pose: &Relative, flow: &M3) -> (M3, V3) {
    let w = log_so3(&mul3(&pose.r, &tr3(flow)));
    (mul3(&rodrigues(&[-w[0], -w[1], w[2]]), flow), [-pose.t[0], -pose.t[1], pose.t[2]])
}

/// Whether two translations point in clearly different directions.
fn distinct(a: &V3, b: &V3) -> bool {
    dot(a, b) < 0.5
}

/// Refined relative poses of a pair, best first: the lowest-cost pose and,
/// when one exists, its depth-reversed rival. `seed` is a linear estimate.
pub(super) fn relative_poses(a: &[V2], b: &[V2], f: f64, seed: Option<(M3, V3)>) -> Vec<Relative> {
    let pair = Pair::new(a, b, f);
    if pair.a.len() < 8 {
        return Vec::new();
    }
    let flow = pair.flow_rotation();
    let dir = pair.parallax_direction(&flow);
    let mut starts: Vec<(M3, V3)> = seed.into_iter().collect();
    for s in [1.0, -1.0] {
        let t = dir.map(|x| s * x);
        // An orbiting camera turns against the lateral shift of the scene.
        let tilt = rodrigues(&cross(&[0.0, 0.0, 1.0], &t).map(|x| -START_TILT * x));
        starts.push((mul3(&tilt, &flow), t));
    }
    let mut fits: Vec<Relative> = starts.into_iter().map(|(r, t)| pair.refine(r, t)).collect();
    fits.retain(|p| p.cost.is_finite() && norm(&p.t) > 0.5);
    fits.sort_by(|x, y| x.cost.total_cmp(&y.cost));
    let Some(&first) = fits.first() else { return fits };
    let (r, t) = reversed(&first, &flow);
    let mirror = pair.refine(r, t);
    if mirror.cost.is_finite() {
        fits.push(mirror);
        fits.sort_by(|x, y| x.cost.total_cmp(&y.cost));
    }
    let best = fits[0];
    let rival = fits.iter().copied().find(|p| distinct(&p.t, &best.t));
    std::iter::once(best).chain(rival).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Rng;

    /// A telephoto orbit about a shallow scene.
    fn orbit_pair(f: f64, angle: f64) -> (Vec<V2>, Vec<V2>, M3, V3) {
        let mut rng = Rng::new(3);
        let r = rodrigues(&[0.01, angle, 0.0]);
        let dist = 20.0;
        let c = mv3(&r, &[0.0, 0.0, dist]);
        let t = [-c[0], -c[1], dist - c[2]];
        let half = 900.0 / f * dist;
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for _ in 0..300 {
            let x = [rng.range(-half, half), rng.range(-0.5, 0.5) * half, dist + rng.range(-0.5, 0.5) * half];
            let y = mv3(&r, &x);
            let y = [y[0] + t[0], y[1] + t[1], y[2] + t[2]];
            let mut px = |p: &V3| [p[0] / p[2] + 0.3 * rng.gauss() / f, p[1] / p[2] + 0.3 * rng.gauss() / f];
            a.push(px(&x));
            b.push(px(&y));
        }
        (a, b, r, unit(&t))
    }

    #[test]
    fn refinement_escapes_a_depth_reversed_seed() {
        let (a, b, r, t) = orbit_pair(5000.0, 0.12);
        let pair = Pair::new(&a, &b, 5000.0);
        let wrong = reversed(&Relative { r, t, cost: 0.0 }, &pair.flow_rotation());
        assert!(dot(&wrong.1, &t) < -0.5);
        for seed in [None, Some(wrong), Some((r, t))] {
            let fits = relative_poses(&a, &b, 5000.0, seed);
            assert!(dot(&fits[0].t, &t) > 0.99, "{fits:?}");
            assert!(norm(&log_so3(&mul3(&fits[0].r, &tr3(&r)))) < 0.005);
            assert!(fits[0].cost < 0.2);
        }
    }

    #[test]
    fn too_few_points_give_no_pose() {
        assert!(relative_poses(&[[0.0; 2]; 4], &[[0.1; 2]; 4], 1000.0, None).is_empty());
    }
}
