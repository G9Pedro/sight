//! Estimate orbit center, radius and elevation dependence from camera centers.

use super::percentile;
use crate::geom::{add, dot, norm, sub, unit, V3};
use crate::linalg::solve_small;

/// A camera path can follow a sphere, a sloped radius profile, or neither.
pub(super) struct Orbit {
    pub(super) center: V3,
    pub(super) slope: f64,
    pub(super) intercept: f64,
    pub(super) sigma: f64,
    pub(super) median: f64,
    pub(super) constraint: OrbitConstraint,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OrbitConstraint {
    Unconstrained,
    RadiusProfile,
    Sphere,
}

pub(super) fn fit_camera_sphere(centers: &[V3], up: &V3) -> Orbit {
    let n = centers.len();
    if n < 6 {
        let mean = centers.iter().fold([0.0; 3], |a, c| add(&a, c, 1.0 / n.max(1) as f64));
        return Orbit {
            center: mean,
            slope: 0.0,
            intercept: 1.0,
            sigma: 0.01,
            median: 1.0,
            constraint: OrbitConstraint::Unconstrained,
        };
    }
    let mut weights = vec![1.0_f64; n];
    let mut s_dome = centers.iter().fold([0.0; 3], |a, c| add(&a, c, 1.0 / n as f64));
    for _ in 0..4 {
        let mut ata = vec![vec![0.0_f64; 4]; 4];
        let mut atb = vec![0.0_f64; 4];
        for (i, c) in centers.iter().enumerate() {
            let w = weights[i];
            let row = [2.0 * c[0], 2.0 * c[1], 2.0 * c[2], 1.0];
            let rhs = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
            for a in 0..4 {
                atb[a] += w * row[a] * rhs;
                for b in 0..4 {
                    ata[a][b] += w * row[a] * row[b];
                }
            }
        }
        for (a, row) in ata.iter_mut().enumerate() {
            row[a] += 1e-10;
        }
        let Some(sol) = solve_small(&ata, &atb) else {
            break;
        };
        if !sol.iter().all(|v| v.is_finite()) {
            break;
        }
        let cand = [sol[0], sol[1], sol[2]];
        let r2 = sol[3] + dot(&cand, &cand);
        if r2.is_nan() || r2 <= 1e-12 {
            break;
        }
        let r_est = r2.sqrt();
        s_dome = cand;
        let mut errs: Vec<f64> = centers.iter().map(|c| (norm(&sub(c, &s_dome)) - r_est).abs()).collect();
        let med_e = percentile(&mut errs, 0.5).max(1e-4 * r_est);
        let h = 2.0 * med_e;
        for (i, c) in centers.iter().enumerate() {
            let e = (norm(&sub(c, &s_dome)) - r_est).abs();
            weights[i] = if e <= h { 1.0 } else { h / e };
        }
    }
    let ds: Vec<f64> = centers.iter().map(|c| norm(&sub(c, &s_dome))).collect();
    let els: Vec<f64> =
        centers.iter().map(|c| dot(&unit(&sub(c, &s_dome)), up).clamp(-1.0, 1.0).asin()).collect();
    let (sl, int, std) = linear_fit_radius(&els, &ds);
    let mut dc = ds.clone();
    let mr = percentile(&mut dc, 0.5).max(1e-6);
    let pure_res: Vec<f64> = ds.iter().map(|&d| (d - mr).abs()).collect();
    let mut pr_sorted = pure_res;
    let pure_mad = 1.4826 * percentile(&mut pr_sorted, 0.5);
    let mut el_sorted = els.clone();
    let el_span = percentile(&mut el_sorted, 0.92) - percentile(&mut el_sorted, 0.08);
    let use_rp = std / mr < 0.05;
    let is_pure_sphere = use_rp && pure_mad / mr < 0.015 && el_span >= 10.0_f64.to_radians();
    Orbit {
        center: s_dome,
        slope: sl,
        intercept: int,
        sigma: std.max(0.004 * mr),
        median: mr,
        constraint: if is_pure_sphere {
            OrbitConstraint::Sphere
        } else if use_rp {
            OrbitConstraint::RadiusProfile
        } else {
            OrbitConstraint::Unconstrained
        },
    }
}

fn linear_fit_radius(els: &[f64], dists: &[f64]) -> (f64, f64, f64) {
    let n = els.len() as f64;
    if n < 3.0 {
        return (0.0, dists.first().copied().unwrap_or(1.0), 1.0);
    }
    let mx = els.iter().sum::<f64>() / n;
    let my = dists.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&x, &y) in els.iter().zip(dists) {
        sxx += (x - mx) * (x - mx);
        sxy += (x - mx) * (y - my);
    }
    let slope = if sxx > 1e-9 { sxy / sxx } else { 0.0 };
    let intercept = my - slope * mx;
    let var = dists.iter().map(|&y| (y - my) * (y - my)).sum::<f64>() / n;
    (slope, intercept, var.sqrt())
}

#[cfg(test)]
mod tests {
    use super::{fit_camera_sphere, OrbitConstraint};

    #[test]
    fn sparse_poses_do_not_activate_orbit_prior() {
        let orbit = fit_camera_sphere(&[[1., 0., 0.], [3., 0., 0.]], &[0., 1., 0.]);
        assert_eq!(orbit.center, [2., 0., 0.]);
        assert!(matches!(orbit.constraint, OrbitConstraint::Unconstrained));
    }

    #[test]
    fn spherical_capture_recovers_unit_radius() {
        let poses = [[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 1.], [0., 0., -1.]];
        let orbit = fit_camera_sphere(&poses, &[0., 1., 0.]);
        assert!(matches!(orbit.constraint, OrbitConstraint::Sphere));
        assert!((orbit.median - 1.).abs() < 1e-10);
    }
}
