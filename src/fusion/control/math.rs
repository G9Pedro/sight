//! Small dense helpers and the similarity transform every stage shares.
use crate::auto_types::{qxyzw_to_rot_c2w, rot_w2c_to_c2w_qxyzw};
use crate::geom::{add, cross, dot, mul3, mv3, norm, rodrigues, sub, tr3, unit, M3, V3};
use crate::linalg::{chol_solve_lower, cholesky_lower_inplace, mat_sym_eig, Mat};

pub(super) const I3: M3 = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
pub(super) const UP: V3 = [0., 0., 1.];
/// Perturbation of a transform about a pivot: [tx, ty, tz, rx, ry, rz, log scale].
pub(super) const DOF: usize = 7;
pub(super) type Row = [f64; DOF];
pub(super) type M7 = [f64; DOF * DOF];

/// site = scale * rot * p + offset
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Similarity {
    pub scale: f64,
    pub rot: M3,
    pub offset: V3,
}

impl Similarity {
    pub const IDENTITY: Similarity = Similarity { scale: 1., rot: I3, offset: [0.; 3] };

    pub fn apply(&self, p: &V3) -> V3 {
        add(&self.offset, &mv3(&self.rot, p), self.scale)
    }
    pub fn invert(&self, p: &V3) -> V3 {
        scale(&mtv3(&self.rot, &sub(p, &self.offset)), 1. / self.scale)
    }
    pub fn quat(&self) -> [f64; 4] {
        quat_of(&self.rot)
    }
    /// A 3x3 covariance carried through the transform.
    pub fn covariance(&self, c: &M3) -> M3 {
        rotate_cov(&self.rot, c).map(|x| x * self.scale * self.scale)
    }
    pub(super) fn direction(&self, d: &V3) -> V3 {
        mv3(&self.rot, d)
    }
    /// A site point x moves to pivot + exp(d6) * exp(d3..d5) * (x - pivot) + d0..d2.
    pub(super) fn perturbed(&self, pivot: &V3, d: &Row) -> Similarity {
        let k = d[6].exp();
        let dr = rodrigues(&[d[3], d[4], d[5]]);
        let moved = add(pivot, &mv3(&dr, &sub(&self.offset, pivot)), k);
        Similarity {
            scale: self.scale * k,
            rot: orthonormal(&mul3(&dr, &self.rot)),
            offset: add(&moved, &[d[0], d[1], d[2]], 1.),
        }
    }
}

/// d(axis . x)/d(perturbation) for site point `x`.
pub(super) fn point_row(axis: &V3, x: &V3, pivot: &V3) -> Row {
    let arm = sub(x, pivot);
    let r = cross(&arm, axis);
    [axis[0], axis[1], axis[2], r[0], r[1], r[2], dot(&arm, axis)]
}

/// d(axis . d)/d(perturbation) for site direction `d`.
pub(super) fn direction_row(axis: &V3, d: &V3) -> Row {
    let r = cross(d, axis);
    [0., 0., 0., r[0], r[1], r[2], 0.]
}

pub(super) fn axpy(a: &mut Row, b: &Row, k: f64) {
    for i in 0..DOF {
        a[i] += k * b[i];
    }
}

pub(super) fn scale(a: &V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}
pub(super) fn dist(a: &V3, b: &V3) -> f64 {
    norm(&sub(a, b))
}
pub(super) fn mtv3(m: &M3, v: &V3) -> V3 {
    std::array::from_fn(|j| m[j] * v[0] + m[3 + j] * v[1] + m[6 + j] * v[2])
}
pub(super) fn finite3(v: &V3) -> bool {
    v.iter().all(|x| x.is_finite())
}
pub(super) fn direction(v: &V3) -> Option<V3> {
    let n = norm(v);
    (n > 1e-12 && n.is_finite()).then(|| scale(v, 1. / n))
}
pub(super) fn angle(a: &V3, b: &V3) -> f64 {
    norm(&cross(a, b)).atan2(dot(a, b))
}

pub(super) fn quat_of(rot: &M3) -> [f64; 4] {
    rot_w2c_to_c2w_qxyzw(&tr3(rot))
}
pub(super) fn rot_of(q: &[f64; 4]) -> M3 {
    qxyzw_to_rot_c2w(q)
}
pub(super) fn orthonormal(rot: &M3) -> M3 {
    rot_of(&quat_of(rot))
}

pub(super) fn rotate_cov(r: &M3, c: &M3) -> M3 {
    mul3(&mul3(r, c), &tr3(r))
}
pub(super) fn add3(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| a[i] + b[i])
}
pub(super) fn diag3(v: V3) -> M3 {
    [v[0], 0., 0., 0., v[1], 0., 0., 0., v[2]]
}
pub(super) fn var_along(c: &M3, d: &V3) -> f64 {
    dot(d, &mv3(c, d)).max(0.)
}
pub(super) fn add_outer(m: &mut M3, v: &V3, k: f64) {
    for i in 0..3 {
        for j in 0..3 {
            m[3 * i + j] += k * v[i] * v[j];
        }
    }
}
/// A C A^T for the given axes.
pub(super) fn sandwich(axes: &[V3], c: &M3) -> Vec<f64> {
    let n = axes.len();
    let mut out = vec![0.; n * n];
    for i in 0..n {
        let ci = mv3(c, &axes[i]);
        for j in 0..n {
            out[i * n + j] = dot(&axes[j], &ci);
        }
    }
    out
}

pub(super) fn tangents(d: &V3) -> [V3; 2] {
    let helper = if d[0].abs() < 0.8 { [1., 0., 0.] } else { [0., 1., 0.] };
    let a = unit(&cross(d, &helper));
    [a, cross(d, &a)]
}

/// Shortest rotation taking unit vector `from` onto unit vector `to`.
pub(super) fn rotation_between(from: &V3, to: &V3) -> M3 {
    let axis = cross(from, to);
    let s = norm(&axis);
    let c = dot(from, to);
    if s < 1e-12 {
        return if c > 0. { I3 } else { rodrigues(&scale(&tangents(from)[0], std::f64::consts::PI)) };
    }
    rodrigues(&scale(&axis, s.atan2(c) / s))
}

pub(super) fn yaw(rad: f64) -> M3 {
    rodrigues(&[0., 0., rad])
}

pub(super) fn eig(a: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    mat_sym_eig(&Mat { n, a: a.to_vec() })
}
pub(super) fn eig3(a: &M3) -> ([f64; 3], [V3; 3]) {
    let (v, e) = eig(a, 3);
    (std::array::from_fn(|i| v[i]), std::array::from_fn(|i| [e[i][0], e[i][1], e[i][2]]))
}

pub(super) fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = a.to_vec();
    cholesky_lower_inplace(n, &mut l).then_some(l)
}
pub(super) fn forward(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
}
pub(super) fn solve3(a: &M3, b: &V3) -> Option<V3> {
    let x = chol_solve_lower(3, &cholesky(a, 3)?, b);
    Some([x[0], x[1], x[2]])
}
pub(super) fn inv3(a: &M3) -> Option<M3> {
    let l = cholesky(a, 3)?;
    let mut out = [0.; 9];
    for j in 0..3 {
        let mut e = [0.; 3];
        e[j] = 1.;
        let x = chol_solve_lower(3, &l, &e);
        for i in 0..3 {
            out[3 * i + j] = x[i];
        }
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

pub(super) fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}
pub(super) fn mean(p: &[V3]) -> V3 {
    let k = 1. / p.len().max(1) as f64;
    p.iter().fold([0.; 3], |a, x| add(&a, x, k))
}
pub(super) fn median3(p: &[V3]) -> V3 {
    std::array::from_fn(|k| median(p.iter().map(|x| x[k]).collect()))
}
pub(super) fn rms(v: impl IntoIterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0., 0usize);
    for x in v {
        s += x * x;
        n += 1;
    }
    if n == 0 {
        0.
    } else {
        (s / n as f64).sqrt()
    }
}

/// Up to `max` entries spread evenly, ends included.
pub(super) fn spread<T: Clone>(list: &[T], max: usize) -> Vec<T> {
    if list.len() <= max || max < 2 {
        return list.to_vec();
    }
    (0..max).map(|i| list[i * (list.len() - 1) / (max - 1)].clone()).collect()
}

/// Largest angle between any two unit directions.
pub(super) fn widest(dirs: &[V3]) -> f64 {
    let mut least = 1f64;
    for (i, a) in dirs.iter().enumerate() {
        for b in &dirs[i + 1..] {
            least = least.min(dot(a, b));
        }
    }
    least.clamp(-1., 1.).acos()
}

/// Normal deviate that is exceeded as rarely as `chi2` on `dof` degrees of freedom exceeds its
/// value, so one- and many-dimensional misses compare on one scale.
pub(super) fn deviate(chi2: f64, dof: usize) -> f64 {
    let chi2 = chi2.max(0.);
    match dof {
        0 => 0.,
        1 => chi2.sqrt().min(37.),
        2 => deviate_of_tail((-0.5 * chi2).exp()),
        _ => {
            // Wilson-Hilferty cube-root transform, then from a one-sided to a two-sided deviate.
            let k = dof as f64;
            let h = 2. / (9. * k);
            let z = ((chi2 / k).cbrt() - (1. - h)) / h.sqrt();
            deviate_of_tail(upper_tail(z))
        }
    }
}

/// P(Z > z) for a standard normal.
fn upper_tail(z: f64) -> f64 {
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1. / (1. + 0.5 * x);
    // Chebyshev fit with fractional error below 1.2e-7 everywhere.
    const C: [f64; 9] = [
        0.17087277,
        -0.82215223,
        1.48851587,
        -1.13520398,
        0.27886807,
        -0.18628806,
        0.09678418,
        0.37409196,
        1.00002368,
    ];
    let poly = C.iter().fold(0., |a, c| c + t * a);
    let tail = 0.5 * t * (-x * x - 1.26551223 + t * poly).exp();
    if z >= 0. {
        tail
    } else {
        1. - tail
    }
}

/// P(|Z| > z) for a standard normal.
pub(super) fn tail_of_deviate(z: f64) -> f64 {
    2. * upper_tail(z.max(0.))
}

/// z with P(|Z| > z) = p.
pub(super) fn deviate_of_tail(p: f64) -> f64 {
    if p >= 1. {
        return 0.;
    }
    if p <= 1e-300 {
        return 37.;
    }
    let t = (-2. * p.ln()).sqrt();
    let mut z = t
        - (2.515517 + 0.802853 * t + 0.010328 * t * t)
            / (1. + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t);
    z = z.max(1e-6);
    for _ in 0..3 {
        let q = tail_of_deviate(z);
        let density = (-0.5 * z * z).exp() * (2. / std::f64::consts::PI).sqrt();
        z = (z + (q / p).ln() * q / density).max(0.);
    }
    z
}

/// Median of chi2 on `dof` degrees of freedom.
pub(super) fn median_chi2(dof: usize) -> f64 {
    match dof {
        0 => 1.,
        1 => 0.454_936,
        2 => 1.386_294,
        _ => {
            let k = dof as f64;
            k * (1. - 2. / (9. * k)).powi(3)
        }
    }
}
