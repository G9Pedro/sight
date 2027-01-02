//! Small dense helpers over `crate::linalg`.
use crate::geom::{add, cross, dot, norm, sub, unit, V3};
use crate::linalg::{chol_solve, cholesky, pinv_sym, Mat};

pub(super) fn median(values: &mut [f64]) -> f64 {
    let n = values.len();
    if n == 0 {
        return f64::NAN;
    }
    let (lower, mid, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        *mid
    } else {
        0.5 * (*mid + lower.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    }
}

/// Robust sigma from the median absolute deviation about `center`.
pub(super) fn mad_sigma(values: &[f64], center: f64) -> f64 {
    let mut d: Vec<f64> = values.iter().map(|v| (v - center).abs()).collect();
    1.4826 * median(&mut d)
}

pub(super) fn pinv(m: &Mat, rcond: f64) -> Mat {
    pinv_sym(m, rcond).0
}

pub(super) fn mat3(a: &[f64; 9]) -> Mat {
    Mat { n: 3, a: a.to_vec() }
}

/// Reciprocal square roots of the diagonal, or `None` when one is not positive.
fn equilibration(m: &Mat) -> Option<Vec<f64>> {
    (0..m.n)
        .map(|i| {
            let d = m.at(i, i);
            (d > 0.0).then(|| 1.0 / d.sqrt())
        })
        .collect()
}

pub(super) fn scale_sym(m: &Mat, d: &[f64]) -> Mat {
    let n = m.n;
    Mat { n, a: m.a.iter().enumerate().map(|(k, v)| v * d[k / n] * d[k % n]).collect() }
}

/// Solves a positive definite system after diagonal equilibration.
pub(super) fn spd_solve(m: &Mat, b: &[f64]) -> Option<Vec<f64>> {
    let d = equilibration(m)?;
    let l = cholesky(&scale_sym(m, &d))?;
    let r: Vec<f64> = b.iter().zip(&d).map(|(b, d)| b * d).collect();
    Some(chol_solve(&l, &r).iter().zip(&d).map(|(x, d)| x * d).collect())
}

pub(super) fn spd_inverse(m: &Mat) -> Option<Mat> {
    let d = equilibration(m)?;
    let l = cholesky(&scale_sym(m, &d))?;
    let n = m.n;
    let mut out = Mat::zeros(n);
    let mut e = vec![0.0; n];
    for c in 0..n {
        e[c] = 1.0;
        for (r, x) in chol_solve(&l, &e).into_iter().enumerate() {
            out.set(r, c, x * d[r] * d[c]);
        }
        e[c] = 0.0;
    }
    Some(out)
}

/// Symmetric 2x2 matrix `[xx, xy, yy]`.
#[derive(Clone, Copy, Default)]
pub(super) struct Sym2(pub [f64; 3]);

impl Sym2 {
    pub(super) fn inverse(self, ridge: f64) -> Sym2 {
        let [a, c, d] = self.0;
        let (a, d) = (a + ridge, d + ridge);
        let det = a * d - c * c;
        Sym2([d / det, -c / det, a / det])
    }

    pub(super) fn apply(self, v: [f64; 2]) -> [f64; 2] {
        let [a, c, d] = self.0;
        [a * v[0] + c * v[1], c * v[0] + d * v[1]]
    }
}

pub(super) fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

pub(super) fn scale(a: &V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

pub(super) fn dist(a: &V3, b: &V3) -> f64 {
    norm(&sub(a, b))
}

pub(super) fn lerp(a: &V3, b: &V3, t: f64) -> V3 {
    add(a, &sub(b, a), t)
}

/// Right-handed frame. For an upright `w`, `u` and `v` are east and north.
#[derive(Clone, Copy, Debug)]
pub(super) struct Frame {
    pub origin: V3,
    pub u: V3,
    pub v: V3,
    pub w: V3,
}

impl Frame {
    pub(super) fn along(origin: V3, axis: &V3) -> Frame {
        let w = unit(axis);
        let reference = if w[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        Frame::with_reference(origin, w, &reference)
    }

    pub(super) fn with_reference(origin: V3, w: V3, reference: &V3) -> Frame {
        let u = unit(&add(reference, &w, -dot(reference, &w)));
        Frame { origin, u, v: cross(&w, &u), w }
    }

    pub(super) fn dir(&self, d: V3) -> V3 {
        add(&add(&scale(&self.u, d[0]), &self.v, d[1]), &self.w, d[2])
    }

    pub(super) fn world(&self, p: V3) -> V3 {
        add(&self.origin, &self.dir(p), 1.0)
    }

    pub(super) fn local_dir(&self, d: &V3) -> V3 {
        [dot(d, &self.u), dot(d, &self.v), dot(d, &self.w)]
    }

    pub(super) fn local(&self, p: &V3) -> V3 {
        self.local_dir(&sub(p, &self.origin))
    }
}
