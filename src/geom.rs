#[path = "geom/frames.rs"]
mod frames;
pub use frames::{CameraPoint, Degrees, NormalizedRay, Pixel, Radians, WorldPoint, WorldToCamera};
#[path = "geom/geodesy.rs"]
pub mod geodesy;
#[path = "geom/projection.rs"]
mod projection;
pub use projection::{CameraJacobian, ProjectedPoint, WorldJacobian};

use crate::linalg::{solve_small, sym_eig};

pub type V2 = [f64; 2];
pub type V3 = [f64; 3];
pub type M3 = [f64; 9];

pub const RAD: f64 = 180.0 / std::f64::consts::PI;

pub fn mul3(a: &M3, b: &M3) -> M3 {
    let mut o = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            o[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
        }
    }
    o
}
pub fn tr3(m: &M3) -> M3 {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}
pub fn mv3(m: &M3, v: &V3) -> V3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}
pub fn row(m: &M3, i: usize) -> V3 {
    [m[3 * i], m[3 * i + 1], m[3 * i + 2]]
}
pub fn sub(a: &V3, b: &V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn add(a: &V3, b: &V3, k: f64) -> V3 {
    [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]]
}
pub fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: &V3, b: &V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn norm(a: &V3) -> f64 {
    dot(a, a).sqrt()
}
pub fn unit(a: &V3) -> V3 {
    let n = norm(a).max(1e-300);
    [a[0] / n, a[1] / n, a[2] / n]
}
pub fn dist2(a: &V2, b: &V2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

pub fn rodrigues(w: &V3) -> M3 {
    let th = norm(w);
    if th < 1e-12 {
        return [1.0, -w[2], w[1], w[2], 1.0, -w[0], -w[1], w[0], 1.0];
    }
    let (x, y, z) = (w[0] / th, w[1] / th, w[2] / th);
    let (s, c) = th.sin_cos();
    let cc = 1.0 - c;
    [
        c + x * x * cc,
        x * y * cc - z * s,
        x * z * cc + y * s,
        y * x * cc + z * s,
        c + y * y * cc,
        y * z * cc - x * s,
        z * x * cc - y * s,
        z * y * cc + x * s,
        c + z * z * cc,
    ]
}

pub fn so3_left_jac(w: &V3) -> M3 {
    let th2 = dot(w, w);
    let (a, b) = if th2 < 1e-10 {
        (0.5 - th2 / 24.0 + th2 * th2 / 720.0, 1.0 / 6.0 - th2 / 120.0 + th2 * th2 / 5040.0)
    } else {
        let th = th2.sqrt();
        ((1.0 - th.cos()) / th2, (th - th.sin()) / (th2 * th))
    };
    let (wx, wy, wz) = (w[0], w[1], w[2]);
    let w2_00 = -(wy * wy + wz * wz);
    let w2_11 = -(wx * wx + wz * wz);
    let w2_22 = -(wx * wx + wy * wy);
    let w2_01 = wx * wy;
    let w2_02 = wx * wz;
    let w2_12 = wy * wz;
    [
        1.0 + b * w2_00,
        -a * wz + b * w2_01,
        a * wy + b * w2_02,
        a * wz + b * w2_01,
        1.0 + b * w2_11,
        -a * wx + b * w2_12,
        -a * wy + b * w2_02,
        a * wx + b * w2_12,
        1.0 + b * w2_22,
    ]
}

pub fn rz(deg: f64) -> M3 {
    let (s, c) = Radians::from(Degrees(deg)).0.sin_cos();
    [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]
}
pub fn rtilt(deg: f64) -> M3 {
    let (s, c) = Radians::from(Degrees(deg)).0.sin_cos();
    [1.0, 0.0, 0.0, 0.0, -c, -s, 0.0, s, -c]
}
pub fn rot_of(roll: f64, tilt: f64, az: f64) -> M3 {
    mul3(&mul3(&rz(roll), &rtilt(tilt)), &rz(az))
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub f: f64,
    pub cx: f64,
    pub cy: f64,
    pub r: M3,
    pub t: V3,
    pub k1: f64,
}
crate::json::record!(both Camera {
    f: "f" field always,
    cx: "cx" field always,
    cy: "cy" field always,
    r: "r" field always,
    t: "t" field always,
    k1: "k1" optional always,
});

impl Camera {
    pub fn extrinsics(&self) -> WorldToCamera<'_> {
        WorldToCamera { rotation: &self.r, translation: &self.t }
    }

    /// Use at input boundaries. Optimizers also need signed depth for their penalties.
    pub fn project_visible(&self, point: WorldPoint) -> Option<Pixel> {
        let (ideal, depth) = self.project_ideal(&point.0);
        if depth <= 1e-9 || !depth.is_finite() {
            return None;
        }
        let pixel = self.distort(&ideal);
        pixel.iter().all(|v| v.is_finite()).then_some(Pixel(pixel))
    }

    pub fn project_ideal(&self, x: &V3) -> (V2, f64) {
        let CameraPoint([right, down, depth]) = self.extrinsics().transform(WorldPoint(*x));
        ([self.cx + self.f * right / depth, self.cy + self.f * down / depth], depth)
    }
    pub fn project(&self, x: &V3) -> (V2, f64) {
        let (p, z) = self.project_ideal(x);
        (self.distort(&p), z)
    }
    pub fn half_diag(&self) -> f64 {
        self.cx.hypot(self.cy).max(1.0)
    }
    // Invert the radial map once for both scalar and derivative paths.
    fn distorted_radius(&self, ri: f64) -> f64 {
        let mut r = ri;
        for _ in 0..10 {
            let f = r * (1.0 + self.k1 * r * r) - ri;
            let df = 1.0 + 3.0 * self.k1 * r * r;
            if df.abs() < 1e-6 {
                break;
            }
            let nr = (r - f / df).max(0.0);
            if (nr - r).abs() < 1e-14 {
                r = nr;
                break;
            }
            r = nr;
        }
        r
    }

    pub fn distort(&self, q: &V2) -> V2 {
        if self.k1 == 0.0 {
            return *q;
        }
        let hd = self.half_diag();
        let (dx, dy) = (q[0] - self.cx, q[1] - self.cy);
        let ri = dx.hypot(dy) / hd;
        if ri.is_nan() || ri <= 1e-12 {
            return *q;
        }
        let r = self.distorted_radius(ri);
        let k = r / ri;
        [self.cx + dx * k, self.cy + dy * k]
    }
    pub fn distort_with_jac(&self, q: &V2) -> (V2, [[f64; 2]; 2], V2) {
        let hd = self.half_diag();
        let (dx, dy) = (q[0] - self.cx, q[1] - self.cy);
        let ri = dx.hypot(dy) / hd;
        if ri.is_nan() || ri <= 1e-12 {
            return (*q, [[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0]);
        }
        if self.k1 == 0.0 {
            let r2 = ri * ri;
            return (*q, [[1.0, 0.0], [0.0, 1.0]], [-dx * r2, -dy * r2]);
        }
        let r = self.distorted_radius(ri);
        let k = r / ri;
        let g = 1.0 / (1.0 + 3.0 * self.k1 * r * r).max(1e-6);
        let inv_r = 1.0 / (ri * hd);
        let (nx, ny) = (dx * inv_r, dy * inv_r);
        let gk = g - k;
        let j = [[k + gk * nx * nx, gk * nx * ny], [gk * nx * ny, k + gk * ny * ny]];
        let dk = [-dx * k * r * r * g, -dy * k * r * r * g];
        ([self.cx + dx * k, self.cy + dy * k], j, dk)
    }
    pub fn horizon_line_ideal(&self, dip_rad: f64) -> Option<[f64; 3]> {
        let a = self.r[2] / self.f;
        let b = self.r[5] / self.f;
        let c = self.r[8] - a * self.cx - b * self.cy + dip_rad.sin();
        let n = a.hypot(b);
        if n < 1e-12 {
            return None;
        }
        Some([a / n, b / n, c / n])
    }
    pub fn undistort(&self, p: &V2) -> V2 {
        if self.k1 == 0.0 {
            return *p;
        }
        let hd = self.half_diag();
        let (dx, dy) = (p[0] - self.cx, p[1] - self.cy);
        let r2 = (dx * dx + dy * dy) / (hd * hd);
        let k = 1.0 + self.k1 * r2;
        [self.cx + dx * k, self.cy + dy * k]
    }
    pub fn center(&self) -> V3 {
        let c = mv3(&tr3(&self.r), &self.t);
        [-c[0], -c[1], -c[2]]
    }
    pub fn ray(&self, p: &V2) -> V3 {
        let q = self.undistort(p);
        unit(&mv3(&tr3(&self.r), &[(q[0] - self.cx) / self.f, (q[1] - self.cy) / self.f, 1.0]))
    }
    pub fn forward(&self) -> V3 {
        row(&self.r, 2)
    }
    pub fn tilt_from_nadir_deg(&self) -> f64 {
        (-self.forward()[2]).clamp(-1.0, 1.0).acos() * RAD
    }
    pub fn look_azimuth_deg(&self) -> f64 {
        let f = self.forward();
        (f[1].atan2(f[0]) * RAD + 360.0) % 360.0
    }
    pub fn hfov_deg(&self, w: f64) -> f64 {
        2.0 * (w / 2.0 / self.f).atan() * RAD
    }
    pub fn look_at(eye: V3, target: V3, f: f64, cx: f64, cy: f64) -> Camera {
        let fwd = unit(&sub(&target, &eye));
        let up_ref = if fwd[2].abs() > 0.999 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
        let right = unit(&cross(&fwd, &up_ref));
        let down = cross(&fwd, &right);
        let r = [right[0], right[1], right[2], down[0], down[1], down[2], fwd[0], fwd[1], fwd[2]];
        let t = mv3(&r, &eye);
        Camera { f, cx, cy, r, t: [-t[0], -t[1], -t[2]], k1: 0.0 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ellipse {
    pub center: V2,
    pub a: f64,
    pub b: f64,
    pub major: V2,
    pub rms_px: f64,
}

pub fn fit_ellipse(points: &[V2]) -> Option<Ellipse> {
    if points.len() < 5 {
        return None;
    }
    let mut el = conic_ellipse(points).or_else(|| moment_ellipse(points))?;
    let n = points.len() as f64;
    let minor = [-el.major[1], el.major[0]];
    let mut ss = 0.0;
    for p in points {
        let dx = p[0] - el.center[0];
        let dy = p[1] - el.center[1];
        let u = (dx * el.major[0] + dy * el.major[1]) / el.a;
        let v = (dx * minor[0] + dy * minor[1]) / el.b;
        let r = u.hypot(v).max(1e-12);
        ss += ((r - 1.0) * ((u / r) * el.a).hypot((v / r) * el.b)).powi(2);
    }
    el.rms_px = (ss / n).sqrt();
    Some(el)
}

fn moment_ellipse(points: &[V2]) -> Option<Ellipse> {
    let n = points.len() as f64;
    let mx = points.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = points.iter().map(|p| p[1]).sum::<f64>() / n;
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for p in points {
        let (x, y) = (p[0] - mx, p[1] - my);
        sxx += x * x / n;
        sxy += x * y / n;
        syy += y * y / n;
    }
    let (vals, vecs) = sym_eig(&[vec![sxx, sxy], vec![sxy, syy]]);
    let (i, j) = if vals[0] >= vals[1] { (0, 1) } else { (1, 0) };
    if vals[j].is_nan() || vals[j] <= 0.0 {
        return None;
    }
    let mn = vecs[i][0].hypot(vecs[i][1]);
    Some(Ellipse {
        center: [mx, my],
        a: (2.0 * vals[i]).sqrt(),
        b: (2.0 * vals[j]).sqrt(),
        major: [vecs[i][0] / mn, vecs[i][1] / mn],
        rms_px: 0.0,
    })
}

fn conic_ellipse(points: &[V2]) -> Option<Ellipse> {
    let n = points.len() as f64;
    let mx = points.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = points.iter().map(|p| p[1]).sum::<f64>() / n;
    let sc =
        (points.iter().map(|p| (p[0] - mx).powi(2) + (p[1] - my).powi(2)).sum::<f64>() / n).sqrt().max(1e-9);
    let mut nm = vec![vec![0.0; 5]; 5];
    let mut rhs = vec![0.0; 5];
    for p in points {
        let x = (p[0] - mx) / sc;
        let y = (p[1] - my) / sc;
        let r = [x * x, x * y, y * y, x, y];
        for i in 0..5 {
            rhs[i] += r[i];
            for j in 0..5 {
                nm[i][j] += r[i] * r[j];
            }
        }
    }
    let q = solve_small(&nm, &rhs)?;
    let (a, b, c, d, e) = (q[0], q[1], q[2], q[3], q[4]);
    let det = 4.0 * a * c - b * b;
    if det.is_nan() || det <= 0.0 {
        return None;
    }
    let x0 = (b * e - 2.0 * c * d) / det;
    let y0 = (b * d - 2.0 * a * e) / det;
    let k = 1.0 + a * x0 * x0 + b * x0 * y0 + c * y0 * y0;
    let (vals, vecs) = sym_eig(&[vec![a / k, b / (2.0 * k)], vec![b / (2.0 * k), c / k]]);
    let (l0, l1) = (vals[0], vals[1]);
    if !(l0 > 0.0 && l1 > 0.0) {
        return None;
    }
    let mj = [vecs[0][0], vecs[0][1]];
    let mn = mj[0].hypot(mj[1]);
    Some(Ellipse {
        center: [mx + x0 * sc, my + y0 * sc],
        a: sc / l0.sqrt(),
        b: sc / l1.sqrt(),
        major: [mj[0] / mn, mj[1] / mn],
        rms_px: 0.0,
    })
}

pub fn arc_covered(e: &Ellipse, pts: &[V2]) -> f64 {
    let minor = [-e.major[1], e.major[0]];
    let mut angles: Vec<f64> = pts
        .iter()
        .map(|p| {
            let d = [p[0] - e.center[0], p[1] - e.center[1]];
            ((d[0] * minor[0] + d[1] * minor[1]) / e.b).atan2((d[0] * e.major[0] + d[1] * e.major[1]) / e.a)
                * RAD
        })
        .collect();
    if angles.len() < 2 || angles.iter().any(|a| !a.is_finite()) {
        return 0.0;
    }
    angles.sort_by(f64::total_cmp);
    let mut gap: f64 = 0.0;
    for i in 0..angles.len() {
        let g = if i == angles.len() - 1 { angles[0] + 360.0 - angles[i] } else { angles[i + 1] - angles[i] };
        gap = gap.max(g);
    }
    360.0 - gap
}

pub fn arc_widening(arc_deg: f64) -> f64 {
    if arc_deg.is_nan() || arc_deg >= 180.0 {
        return 1.0;
    }
    (1.0 / (1.0 - (arc_deg.max(1.0) / 2.0 / RAD).cos()).sqrt()).min(6.0)
}

pub fn nelder_mead(
    f: &dyn Fn(&[f64]) -> f64,
    start: &[f64],
    steps: &[f64],
    iters: usize,
    tol: f64,
) -> (Vec<f64>, f64) {
    let n = start.len();
    let mut simplex: Vec<(Vec<f64>, f64)> = vec![(start.to_vec(), f(start))];
    for i in 0..n {
        let mut x = start.to_vec();
        x[i] += if steps[i] == 0.0 { 0.0 } else { steps[i] };
        let c = f(&x);
        simplex.push((x, c));
    }
    for _ in 0..iters {
        simplex.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        if (simplex[n].1 - simplex[0].1).abs() < tol {
            break;
        }
        let mut cen = vec![0.0; n];
        for s in &simplex[..n] {
            for (j, coordinate) in cen[..n].iter_mut().enumerate() {
                *coordinate += s.0[j] / n as f64;
            }
        }
        let refl: Vec<f64> = (0..n).map(|j| cen[j] + (cen[j] - simplex[n].0[j])).collect();
        let cr = f(&refl);
        if cr < simplex[0].1 {
            let exp: Vec<f64> = (0..n).map(|j| cen[j] + 2.0 * (cen[j] - simplex[n].0[j])).collect();
            let ce = f(&exp);
            simplex[n] = if ce < cr { (exp, ce) } else { (refl, cr) };
        } else if cr < simplex[n - 1].1 {
            simplex[n] = (refl, cr);
        } else {
            let con: Vec<f64> = (0..n).map(|j| cen[j] + 0.5 * (simplex[n].0[j] - cen[j])).collect();
            let cc = f(&con);
            if cc < cr.min(simplex[n].1) {
                simplex[n] = (con, cc);
            } else {
                let best = simplex[0].0.clone();
                for s in simplex.iter_mut().skip(1) {
                    let x: Vec<f64> = (0..n).map(|j| best[j] + 0.5 * (s.0[j] - best[j])).collect();
                    let c = f(&x);
                    *s = (x, c);
                }
            }
        }
    }
    simplex.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    (simplex[0].0.clone(), simplex[0].1)
}

pub fn lm_small(start: &[f64], res: &dyn Fn(&[f64]) -> Vec<f64>, iters: usize) -> (Vec<f64>, f64) {
    let mut p = start.to_vec();
    let mut r = res(&p);
    let mut cost: f64 = r.iter().map(|x| x * x).sum();
    if !cost.is_finite() {
        return (p, f64::INFINITY);
    }
    let mut lambda = 1e-3;
    let n = p.len();
    for _ in 0..iters {
        let mut jac = vec![vec![0.0; r.len()]; n];
        for k in 0..n {
            let step = 1e-7 * p[k].abs().max(1.0);
            let mut q = p.clone();
            q[k] += step;
            let rq = res(&q);
            for i in 0..r.len() {
                jac[k][i] = (rq[i] - r[i]) / step;
            }
        }
        let jtj: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| jac[i].iter().zip(&jac[j]).map(|(a, b)| a * b).sum()).collect())
            .collect();
        let jtr: Vec<f64> = (0..n).map(|i| -jac[i].iter().zip(&r).map(|(a, b)| a * b).sum::<f64>()).collect();
        let mut improved = false;
        for _ in 0..12 {
            let a: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| if i == j { jtj[i][j] + lambda * jtj[i][j].max(1e-12) } else { jtj[i][j] })
                        .collect()
                })
                .collect();
            if let Some(d) = solve_small(&a, &jtr) {
                let q: Vec<f64> = p.iter().zip(&d).map(|(a, b)| a + b).collect();
                let rq = res(&q);
                let c: f64 = rq.iter().map(|x| x * x).sum();
                if c.is_finite() && c < cost {
                    let gain = (cost - c) / cost.max(1e-300);
                    p = q;
                    r = rq;
                    cost = c;
                    lambda = (lambda / 10.0).max(1e-12);
                    improved = gain > 1e-12;
                    break;
                }
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    (p, cost)
}

pub fn refine_camera(cam: &Camera, world: &[V3], image: &[V2], fix_focal: bool) -> Camera {
    let base = *cam;
    let make = |x: &[f64]| -> Camera {
        let r = mul3(&rodrigues(&[x[0], x[1], x[2]]), &base.r);
        let f = if fix_focal { base.f } else { base.f * x[6].exp() };
        Camera {
            f,
            cx: base.cx,
            cy: base.cy,
            r,
            t: [base.t[0] + x[3], base.t[1] + x[4], base.t[2] + x[5]],
            k1: base.k1,
        }
    };
    let n = if fix_focal { 6 } else { 7 };
    let res = |x: &[f64]| -> Vec<f64> {
        let c = make(x);
        let mut out = Vec::with_capacity(world.len() * 2);
        for (w, q) in world.iter().zip(image) {
            let (p, z) = c.project(w);
            if z <= 0.0 {
                out.push(1e6);
                out.push(1e6);
            } else {
                out.push(p[0] - q[0]);
                out.push(p[1] - q[1]);
            }
        }
        out
    };
    let (x, _) = lm_small(&vec![0.0; n], &res, 100);
    make(&x)
}

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    }
    pub fn gauss(&mut self) -> f64 {
        let u = self.next_f64().max(1e-300);
        let v = self.next_f64();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
    pub fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next_f64()
    }
}

#[test]
fn missing_or_invalid_rim_cannot_claim_full_coverage() {
    let e = Ellipse { center: [0.; 2], a: 2., b: 1., major: [1., 0.], rms_px: 0. };
    assert_eq!(arc_covered(&e, &[]), 0.);
    assert_eq!(arc_covered(&e, &[[0., 1.], [f64::NAN, 0.]]), 0.);
    assert_eq!(arc_covered(&e, &[[2., 0.], [0., 1.], [-2., 0.]]), 180.);
}
