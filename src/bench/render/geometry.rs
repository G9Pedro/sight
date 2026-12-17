//! Camera projection and analytic primitive intersections.
use super::{GtCam, Intr, Shape};
use crate::geom::{cross, mv3, sub, tr3, unit, V3};

impl Intr {
    pub fn undistort(&self, xd: f64, yd: f64) -> [f64; 2] {
        let (mut x, mut y) = (xd, yd);
        for _ in 0..8 {
            let r2 = x * x + y * y;
            let k = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
            x = xd / k;
            y = yd / k;
        }
        [x, y]
    }
    pub fn ray(&self, cam: &GtCam, px: f64, py: f64) -> V3 {
        let [x, y] = self.undistort((px - self.cx) / self.f, (py - self.cy) / self.f);
        unit(&mv3(&tr3(&cam.r_w2c), &[x, y, 1.0]))
    }
    pub fn project(&self, cam: &GtCam, p: &V3) -> Option<([f64; 2], f64)> {
        let c = mv3(&cam.r_w2c, &sub(p, &cam.center));
        if c[2] <= 1e-9 {
            return None;
        }
        let (x, y) = (c[0] / c[2], c[1] / c[2]);
        let r2 = x * x + y * y;
        let k = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
        Some(([self.cx + self.f * x * k, self.cy + self.f * y * k], c[2]))
    }
}

pub fn look_at(id: String, center: V3, target: V3, roll_deg: f64) -> GtCam {
    let fwd = unit(&sub(&target, &center));
    let right = unit(&cross(&fwd, &[0.0, 0.0, 1.0]));
    let down = cross(&fwd, &right);
    let (s, c) = (roll_deg.to_radians().sin(), roll_deg.to_radians().cos());
    let r2: V3 = std::array::from_fn(|k| c * right[k] + s * down[k]);
    let d2: V3 = std::array::from_fn(|k| -s * right[k] + c * down[k]);
    let r_w2c = std::array::from_fn(|k| [r2, d2, fwd][k / 3][k % 3]);
    GtCam { id, center, r_w2c, target }
}

impl Shape {
    pub fn boxed(c: V3, half: V3, yaw_deg: f64) -> Shape {
        Shape::Box { c, half, cos: yaw_deg.to_radians().cos(), sin: yaw_deg.to_radians().sin() }
    }

    pub fn sdf(&self, p: &V3) -> f64 {
        match *self {
            Shape::Ground => p[2],
            Shape::Box { c, half, cos, sin } => {
                let d = sub(p, &c);
                let l = [cos * d[0] + sin * d[1], -sin * d[0] + cos * d[1], d[2]];
                let q = [l[0].abs() - half[0], l[1].abs() - half[1], l[2].abs() - half[2]];
                let out = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2) + q[2].max(0.0).powi(2)).sqrt();
                if out > 0.0 {
                    out
                } else {
                    q[0].max(q[1]).max(q[2])
                }
            }
            Shape::Cyl { base, r, h } => {
                let d = sub(p, &base);
                let (a, b) = (d[0].hypot(d[1]) - r, (d[2] - 0.5 * h).abs() - 0.5 * h);
                let out = a.max(0.0).hypot(b.max(0.0));
                if out > 0.0 {
                    out
                } else {
                    a.max(b)
                }
            }
        }
    }

    pub(super) fn hit(&self, o: &V3, d: &V3, tmax: f64) -> Option<(f64, V3, V3, [f64; 2])> {
        match *self {
            Shape::Ground => {
                if d[2] >= -1e-12 {
                    return None;
                }
                let t = -o[2] / d[2];
                if !(t > 1e-9 && t < tmax) {
                    return None;
                }
                let p = [o[0] + t * d[0], o[1] + t * d[1], 0.0];
                Some((t, [0.0, 0.0, 1.0], p, [p[0], p[1]]))
            }
            Shape::Box { c, half, cos, sin } => {
                let e = sub(o, &c);
                let lo = [cos * e[0] + sin * e[1], -sin * e[0] + cos * e[1], e[2]];
                let ld = [cos * d[0] + sin * d[1], -sin * d[0] + cos * d[1], d[2]];
                let (mut tn, mut tf, mut ax) = (f64::NEG_INFINITY, f64::INFINITY, 0);
                for k in 0..3 {
                    if ld[k].abs() < 1e-15 {
                        if lo[k].abs() > half[k] {
                            return None;
                        }
                        continue;
                    }
                    let (a, b) = ((-half[k] - lo[k]) / ld[k], (half[k] - lo[k]) / ld[k]);
                    let (a, b) = if a < b { (a, b) } else { (b, a) };
                    if a > tn {
                        tn = a;
                        ax = k;
                    }
                    tf = tf.min(b);
                }
                if tn > tf || !(tn > 1e-9 && tn < tmax) {
                    return None;
                }
                let l: V3 = std::array::from_fn(|k| lo[k] + tn * ld[k]);
                let mut ln = [0.0; 3];
                ln[ax] = -ld[ax].signum();
                let n = [cos * ln[0] - sin * ln[1], sin * ln[0] + cos * ln[1], ln[2]];
                let uv = match ax {
                    0 => [l[1], l[2] + half[2]],
                    1 => [l[0], l[2] + half[2]],
                    _ => [l[0], l[1]],
                };
                Some((tn, n, l, uv))
            }
            Shape::Cyl { base, r, h } => {
                let e = sub(o, &base);
                let mut best: Option<(f64, V3, V3, [f64; 2])> = None;
                let a = d[0] * d[0] + d[1] * d[1];
                if a > 1e-18 {
                    let b = e[0] * d[0] + e[1] * d[1];
                    let disc = b * b - a * (e[0] * e[0] + e[1] * e[1] - r * r);
                    if disc > 0.0 {
                        let t = (-b - disc.sqrt()) / a;
                        let z = e[2] + t * d[2];
                        if t > 1e-9 && t < tmax && (0.0..=h).contains(&z) {
                            let l = [e[0] + t * d[0], e[1] + t * d[1], z];
                            best = Some((t, [l[0] / r, l[1] / r, 0.0], l, [l[1].atan2(l[0]) * r, z]));
                        }
                    }
                }
                if d[2] < -1e-12 && e[2] > h {
                    let t = (h - e[2]) / d[2];
                    let l = [e[0] + t * d[0], e[1] + t * d[1], h];
                    if t > 1e-9
                        && t < tmax
                        && l[0] * l[0] + l[1] * l[1] <= r * r
                        && best.as_ref().is_none_or(|b| t < b.0)
                    {
                        best = Some((t, [0.0, 0.0, 1.0], l, [l[0], l[1]]));
                    }
                }
                best
            }
        }
    }
}
