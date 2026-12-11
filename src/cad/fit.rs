use super::cloud::pca;
use crate::geom::{add, cross, dot, norm, sub, unit, V3};
use crate::linalg::solve_small;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Plane { n: V3, d: f64 },
    Sphere { c: V3, r: f64 },
    Cylinder { c: V3, a: V3, r: f64 },
}

impl Shape {
    pub fn kind(&self) -> usize {
        match self {
            Shape::Plane { .. } => 0,
            Shape::Cylinder { .. } => 1,
            Shape::Sphere { .. } => 2,
        }
    }

    /// Signed distance from the surface and the surface normal direction at the closest point.
    pub fn at(&self, p: &V3) -> (f64, V3) {
        match self {
            Shape::Plane { n, d } => (dot(n, p) - d, *n),
            Shape::Sphere { c, r } => {
                let v = sub(p, c);
                let l = norm(&v);
                (l - r, if l > 1e-300 { [v[0] / l, v[1] / l, v[2] / l] } else { [0., 0., 1.] })
            }
            Shape::Cylinder { c, a, r } => {
                let q = sub(p, c);
                let v = add(&q, a, -dot(&q, a));
                let l = norm(&v);
                (l - r, if l > 1e-300 { [v[0] / l, v[1] / l, v[2] / l] } else { [0., 0., 1.] })
            }
        }
    }

    pub fn fits(&self, p: &V3, n: &V3, tol: f64, cos_min: f64) -> bool {
        let (d, s) = self.at(p);
        d.abs() <= tol && dot(&s, n).abs() >= cos_min
    }
}

/// Unit basis vectors perpendicular to `a`.
pub fn frame(a: &V3) -> (V3, V3) {
    let seed = if a[0].abs() < 0.7 { [1., 0., 0.] } else { [0., 1., 0.] };
    let e1 = unit(&add(&seed, a, -dot(&seed, a)));
    (e1, cross(a, &e1))
}

fn closest_between(p1: &V3, n1: &V3, p2: &V3, n2: &V3) -> Option<(V3, V3)> {
    let w = sub(p1, p2);
    let b = dot(n1, n2);
    let denom = 1. - b * b;
    if denom < 0.03 {
        return None;
    }
    let (d, e) = (dot(n1, &w), dot(n2, &w));
    let t = (b * e - d) / denom;
    let s = (e - b * d) / denom;
    Some((add(p1, n1, t), add(p2, n2, s)))
}

pub fn plane_from(p: [&V3; 3], n: [&V3; 3], cos_min: f64) -> Option<Shape> {
    let (e1, e2) = (sub(p[1], p[0]), sub(p[2], p[0]));
    let c = cross(&e1, &e2);
    if norm(&c) < 0.15 * norm(&e1) * norm(&e2) || norm(&c) < 1e-300 {
        return None;
    }
    let normal = unit(&c);
    if n.iter().any(|v| dot(v, &normal).abs() < cos_min) {
        return None;
    }
    Some(Shape::Plane { n: normal, d: dot(&normal, p[0]) })
}

pub fn sphere_from(p: [&V3; 3], n: [&V3; 3], tol: f64, cos_min: f64, r_range: (f64, f64)) -> Option<Shape> {
    let (a, b) = closest_between(p[0], n[0], p[1], n[1])?;
    let c = [(a[0] + b[0]) / 2., (a[1] + b[1]) / 2., (a[2] + b[2]) / 2.];
    let (r0, r1) = (norm(&sub(p[0], &c)), norm(&sub(p[1], &c)));
    let r = (r0 + r1) / 2.;
    if !(r >= r_range.0 && r <= r_range.1) || (r0 - r1).abs() > 2. * tol || norm(&sub(&a, &b)) > tol.max(0.1 * r) {
        return None;
    }
    let s = Shape::Sphere { c, r };
    s.fits(p[2], n[2], tol, cos_min).then_some(s)
}

pub fn cylinder_from(p: [&V3; 3], n: [&V3; 3], tol: f64, cos_min: f64, r_range: (f64, f64)) -> Option<Shape> {
    let axis = cross(n[0], n[1]);
    if norm(&axis) < 0.2 {
        return None;
    }
    let a = unit(&axis);
    let flat = |v: &V3| add(v, &a, -dot(v, &a));
    let (q0, q1) = (flat(p[0]), flat(p[1]));
    let (m0, m1) = (unit(&flat(n[0])), unit(&flat(n[1])));
    let (x0, x1) = closest_between(&q0, &m0, &q1, &m1)?;
    let c = [(x0[0] + x1[0]) / 2., (x0[1] + x1[1]) / 2., (x0[2] + x1[2]) / 2.];
    let (r0, r1) = (norm(&sub(&q0, &c)), norm(&sub(&q1, &c)));
    let r = (r0 + r1) / 2.;
    if !(r >= r_range.0 && r <= r_range.1) || (r0 - r1).abs() > 2. * tol {
        return None;
    }
    let s = Shape::Cylinder { c, a, r };
    s.fits(p[2], n[2], tol, cos_min).then_some(s)
}

/// Least-squares fit with the formal 1-sigma of each parameter (independent residuals assumed;
/// the caller widens these by the measured residual correlation).
#[derive(Clone, Copy, Debug)]
pub struct Fit {
    pub shape: Shape,
    pub rms: f64,
    /// Plane: centroid. Sphere: centre. Cylinder: axis point at the centroid of the inliers.
    pub center: V3,
    /// Plane: in-plane principal axes (major, minor). Cylinder: axis and a perpendicular.
    pub axes: [V3; 2],
    /// Plane: offset along the normal. Sphere and cylinder: radius.
    pub sigma_size: f64,
    /// Plane: normal. Cylinder: axis direction. Radians.
    pub sigma_angle: f64,
    /// Sphere: centre. Cylinder: axis position at `center`, across the axis.
    pub sigma_position: f64,
    /// Plane: in-plane standard deviations of the inliers along `axes`.
    pub spread: [f64; 2],
}

pub fn fit_plane(points: &[V3]) -> Option<Fit> {
    if points.len() < 4 {
        return None;
    }
    let (c, axes, vals, n) = pca(points.iter().copied());
    if !(vals[1] > 0.) {
        return None;
    }
    let s2 = vals[0].max(0.) / (n as f64 - 3.).max(1.);
    Some(Fit {
        shape: Shape::Plane { n: axes[0], d: dot(&axes[0], &c) },
        rms: (vals[0].max(0.) / n as f64).sqrt(),
        center: c,
        axes: [axes[2], axes[1]],
        sigma_size: (s2 / n as f64).sqrt(),
        sigma_angle: (s2 / vals[2] + s2 / vals[1]).sqrt(),
        sigma_position: 0.,
        spread: [(vals[2] / n as f64).sqrt(), (vals[1] / n as f64).sqrt()],
    })
}

fn invert(m: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = m.len();
    let mut cols = vec![];
    for j in 0..n {
        let mut e = vec![0.; n];
        e[j] = 1.;
        cols.push(solve_small(m, &e)?);
    }
    Some((0..n).map(|i| (0..n).map(|j| cols[j][i]).collect()).collect())
}

pub fn fit_sphere(points: &[V3], start: Option<(V3, f64)>) -> Option<Fit> {
    let n = points.len();
    if n < 8 {
        return None;
    }
    let (mut c, mut r) = match start {
        Some(s) => s,
        None => {
            let (mean, _, _, _) = pca(points.iter().copied());
            let mut m = vec![vec![0.; 4]; 4];
            let mut b = vec![0.; 4];
            for p in points {
                let q = sub(p, &mean);
                let row = [2. * q[0], 2. * q[1], 2. * q[2], 1.];
                let rhs = dot(&q, &q);
                for i in 0..4 {
                    b[i] += row[i] * rhs;
                    for j in 0..4 {
                        m[i][j] += row[i] * row[j];
                    }
                }
            }
            let x = solve_small(&m, &b)?;
            let centre = [x[0], x[1], x[2]];
            let r2 = x[3] + dot(&centre, &centre);
            if !(r2 > 0.) {
                return None;
            }
            (add(&mean, &centre, 1.), r2.sqrt())
        }
    };
    let mut normal = vec![vec![0.; 4]; 4];
    let mut sse = 0.;
    for it in 0..12 {
        let mut m = vec![vec![0.; 4]; 4];
        let mut g = vec![0.; 4];
        sse = 0.;
        for p in points {
            let v = sub(p, &c);
            let l = norm(&v).max(1e-300);
            let res = l - r;
            let row = [-v[0] / l, -v[1] / l, -v[2] / l, -1.];
            sse += res * res;
            for i in 0..4 {
                g[i] -= row[i] * res;
                for j in 0..4 {
                    m[i][j] += row[i] * row[j];
                }
            }
        }
        normal = m;
        if it == 11 {
            break;
        }
        let step = solve_small(&normal, &g)?;
        c = [c[0] + step[0], c[1] + step[1], c[2] + step[2]];
        r += step[3];
        if !(r > 0.) || !r.is_finite() {
            return None;
        }
        if step.iter().map(|v| v * v).sum::<f64>().sqrt() < 1e-12 * r {
            // one more pass refreshes the normal matrix and residual at the solution
            continue;
        }
    }
    let cov = invert(&normal)?;
    let s2 = sse / (n as f64 - 4.).max(1.);
    Some(Fit {
        shape: Shape::Sphere { c, r },
        rms: (sse / n as f64).sqrt(),
        center: c,
        axes: [[1., 0., 0.], [0., 1., 0.]],
        sigma_size: (s2 * cov[3][3]).max(0.).sqrt(),
        sigma_angle: 0.,
        sigma_position: (s2 * (cov[0][0] + cov[1][1] + cov[2][2])).max(0.).sqrt(),
        spread: [0.; 2],
    })
}

pub fn fit_cylinder(points: &[V3], start: (V3, V3, f64)) -> Option<Fit> {
    let n = points.len();
    if n < 10 {
        return None;
    }
    let (mut c, mut a, mut r) = start;
    a = unit(&a);
    let mut normal = vec![vec![0.; 5]; 5];
    let mut sse = 0.;
    let mut e = frame(&a);
    for it in 0..16 {
        let mean_s = points.iter().map(|p| dot(&sub(p, &c), &a)).sum::<f64>() / n as f64;
        c = add(&c, &a, mean_s);
        e = frame(&a);
        let mut m = vec![vec![0.; 5]; 5];
        let mut g = vec![0.; 5];
        sse = 0.;
        for p in points {
            let q = sub(p, &c);
            let s = dot(&q, &a);
            let v = add(&q, &a, -s);
            let l = norm(&v).max(1e-300);
            let u = [v[0] / l, v[1] / l, v[2] / l];
            let res = l - r;
            let (u1, u2) = (dot(&u, &e.0), dot(&u, &e.1));
            let row = [-u1, -u2, -s * u1, -s * u2, -1.];
            sse += res * res;
            for i in 0..5 {
                g[i] -= row[i] * res;
                for j in 0..5 {
                    m[i][j] += row[i] * row[j];
                }
            }
        }
        normal = m;
        if it == 15 {
            break;
        }
        let step = solve_small(&normal, &g)?;
        let size = step.iter().map(|v| v * v).sum::<f64>().sqrt();
        if size < 1e-11 * r {
            break;
        }
        c = add(&add(&c, &e.0, step[0]), &e.1, step[1]);
        a = unit(&add(&add(&a, &e.0, step[2]), &e.1, step[3]));
        r += step[4];
        if !(r > 0.) || !r.is_finite() {
            return None;
        }
    }
    let cov = invert(&normal)?;
    let s2 = sse / (n as f64 - 5.).max(1.);
    Some(Fit {
        shape: Shape::Cylinder { c, a, r },
        rms: (sse / n as f64).sqrt(),
        center: c,
        axes: [a, e.0],
        sigma_size: (s2 * cov[4][4]).max(0.).sqrt(),
        sigma_angle: (s2 * (cov[2][2] + cov[3][3])).max(0.).sqrt(),
        sigma_position: (s2 * (cov[0][0] + cov[1][1])).max(0.).sqrt(),
        spread: [0.; 2],
    })
}

pub fn refit(shape: &Shape, points: &[V3]) -> Option<Fit> {
    match shape {
        Shape::Plane { .. } => fit_plane(points),
        Shape::Sphere { c, r } => fit_sphere(points, Some((*c, *r))),
        Shape::Cylinder { c, a, r } => fit_cylinder(points, (*c, *a, *r)),
    }
}
