use crate::geom::{cross, dot, mv3, norm, sub, tr3, unit, M3, V3};
use crate::image::Img;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;

pub const RENDER_VERSION: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Textured,
    LowTexture,
    Thin,
    Shadowed,
    Repeated,
}

impl Region {
    pub const ALL: [Region; 5] = [Region::Textured, Region::LowTexture, Region::Thin, Region::Shadowed, Region::Repeated];
    pub fn key(self) -> &'static str {
        match self {
            Region::Textured => "textured",
            Region::LowTexture => "lowTexture",
            Region::Thin => "thin",
            Region::Shadowed => "shadowed",
            Region::Repeated => "repeated",
        }
    }
    fn rgb(self) -> [u8; 3] {
        match self {
            Region::Textured => [200, 200, 200],
            Region::LowTexture => [60, 200, 60],
            Region::Thin => [230, 60, 60],
            Region::Shadowed => [60, 60, 160],
            Region::Repeated => [230, 200, 40],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Material {
    Paving,
    Lawn,
    Stucco,
    Blocks,
    Tiles,
    Wood,
    Metal,
    Roof,
}

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    Ground,
    Box { c: V3, half: V3, cos: f64, sin: f64 },
    Cyl { base: V3, r: f64, h: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct Prim {
    pub shape: Shape,
    pub mat: Material,
    pub thin: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Intr {
    pub w: usize,
    pub h: usize,
    pub f: f64,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
}

#[derive(Clone, Debug)]
pub struct GtCam {
    pub id: String,
    pub center: V3,
    pub r_w2c: M3,
    pub target: V3,
}

#[derive(Clone, Copy, Debug)]
pub struct GtSample {
    pub p: [f32; 3],
    pub n: [f32; 3],
    pub region: Region,
}

pub struct Hit {
    pub t: f64,
    pub p: V3,
    pub n: V3,
    pub prim: usize,
    local: V3,
    uv: [f64; 2],
}

pub struct Scene {
    pub name: String,
    pub seed: u64,
    pub prims: Vec<Prim>,
    pub sun: V3,
    pub lawn: [f64; 4],
    pub intr: Intr,
    pub cams: Vec<GtCam>,
    pub roi: [f64; 3],
    pub tex_scale: f64,
    pub about: String,
    pub masked: bool,
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn hash(ix: i64, iy: i64, iz: i64, seed: u64) -> f64 {
    let h = (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (iy as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ (iz as u64).wrapping_mul(0x1656_67B1_9E37_79F9) ^ seed;
    (mix(h) >> 11) as f64 / (1u64 << 53) as f64
}

struct Rand(u64);
impl Rand {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (mix(self.0) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
}

fn vnoise(p: V3, seed: u64) -> f64 {
    let f = [p[0].floor(), p[1].floor(), p[2].floor()];
    let (ix, iy, iz) = (f[0] as i64, f[1] as i64, f[2] as i64);
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (ux, uy, uz) = (s(p[0] - f[0]), s(p[1] - f[1]), s(p[2] - f[2]));
    let h = |dx: i64, dy: i64, dz: i64| hash(ix + dx, iy + dy, iz + dz, seed);
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x00 = lerp(h(0, 0, 0), h(1, 0, 0), ux);
    let x10 = lerp(h(0, 1, 0), h(1, 1, 0), ux);
    let x01 = lerp(h(0, 0, 1), h(1, 0, 1), ux);
    let x11 = lerp(h(0, 1, 1), h(1, 1, 1), ux);
    2.0 * lerp(lerp(x00, x10, uy), lerp(x01, x11, uy), uz) - 1.0
}

fn fade(size: f64, fp: f64) -> f64 {
    ((size / fp - 1.0) / 1.5).clamp(0.0, 1.0)
}

fn fbm(p: V3, wavelength: f64, octaves: usize, fp: f64, seed: u64) -> f64 {
    let (mut sum, mut total, mut amp, mut wl) = (0.0, 0.0, 1.0, wavelength);
    for o in 0..octaves {
        let k = fade(wl, fp);
        if k > 0.0 {
            sum += amp * k * vnoise([p[0] / wl, p[1] / wl, p[2] / wl], seed.wrapping_add(o as u64 * 7919));
        }
        total += amp;
        amp *= 0.6;
        wl *= 0.5;
    }
    sum / total
}

fn fract(x: f64) -> f64 {
    x - x.floor()
}

fn albedo(mat: Material, q: V3, uv: [f64; 2], fp: f64, seed: u64) -> [f64; 3] {
    let [u, v] = uv;
    let gray = |g: f64, tint: [f64; 3]| [g * tint[0], g * tint[1], g * tint[2]];
    match mat {
        Material::Paving => {
            let mut g = 0.50 + 0.34 * fbm(q, 3.0, 6, fp, seed);
            let (cu, cv) = ((u / 1.6).floor(), (v / 1.6).floor());
            g += (hash(cu as i64, cv as i64, 11, seed) - 0.5) * 0.12 * fade(1.6, fp);
            let edge = (fract(u / 1.6).min(1.0 - fract(u / 1.6))).min(fract(v / 1.6).min(1.0 - fract(v / 1.6))) * 1.6;
            if edge < 0.02 {
                g -= 0.2 * fade(0.06, fp);
            }
            let (su, sv) = ((u / 0.5).floor(), (v / 0.5).floor());
            let (si, sj) = (su as i64, sv as i64);
            if hash(si, sj, 21, seed) < 0.6 {
                let cx = (su + 0.25 + 0.5 * hash(si, sj, 22, seed)) * 0.5;
                let cy = (sv + 0.25 + 0.5 * hash(si, sj, 23, seed)) * 0.5;
                let r = 0.04 + 0.07 * hash(si, sj, 24, seed);
                let d = ((u - cx).powi(2) + (v - cy).powi(2)).sqrt();
                if d < r {
                    g += (hash(si, sj, 25, seed) - 0.5) * 0.7 * (1.0 - (d / r).powi(4)) * fade(3.0 * r, fp);
                }
            }
            let warm = 0.04 * fbm(q, 5.0, 2, fp, seed ^ 0x51);
            let g = g.clamp(0.05, 0.95);
            [g * (1.0 + warm), g * 0.97, g * (0.92 - warm)]
        }
        Material::Lawn => {
            let k = 1.0 + 0.035 * fbm(q, 4.0, 3, fp, seed ^ 0x77) + 0.02 * fbm(q, 0.3, 2, fp, seed ^ 0x78);
            [0.24 * k, 0.40 * k, 0.17 * k]
        }
        Material::Stucco => {
            let k = 1.0 + 0.26 * fbm(q, 2.0, 6, fp, seed ^ 0x31) + 0.08 * fbm([u / 0.3, v / 3.0, 0.0], 1.0, 2, fp, seed ^ 0x32);
            let (fu, fv) = (fract(u / 2.0) * 2.0, fract(v / 3.0) * 3.0);
            let wf = fade(0.8, fp);
            if wf > 0.0 && (0.6..1.4).contains(&fu) && (1.0..2.4).contains(&fv) {
                let frame = fu < 0.66 || fu > 1.34 || fv < 1.06 || fv > 2.34 || (fu - 1.0).abs() < 0.03;
                let c = if frame { [0.88, 0.88, 0.85] } else { gray(1.0 + 0.5 * (fv - 1.0) / 1.4, [0.15, 0.20, 0.28]) };
                let b = [0.78 * k, 0.70 * k, 0.58 * k];
                return [b[0] + (c[0] - b[0]) * wf, b[1] + (c[1] - b[1]) * wf, b[2] + (c[2] - b[2]) * wf];
            }
            [0.78 * k, 0.70 * k, 0.58 * k]
        }
        Material::Blocks => {
            let (bw, bh) = (0.7, 0.35);
            let row = (v / bh).floor();
            let uu = u + if (row as i64).rem_euclid(2) == 1 { 0.5 * bw } else { 0.0 };
            let col = (uu / bw).floor();
            let mut k = 1.0 + (hash(col as i64, row as i64, 31, seed) - 0.5) * 0.36 * fade(bh, fp) + 0.2 * fbm(q, 0.5, 4, fp, seed ^ 0x41);
            let edge = (fract(uu / bw).min(1.0 - fract(uu / bw)) * bw).min(fract(v / bh).min(1.0 - fract(v / bh)) * bh);
            if edge < 0.0125 {
                k -= 0.4 * fade(0.05, fp);
            }
            [0.62 * k, 0.40 * k, 0.30 * k]
        }
        Material::Tiles => {
            let (fu, fv) = (fract(u / 0.9), fract(v / 0.9));
            let k = fade(0.45, fp);
            let c = if (fu - 0.5).abs() + (fv - 0.5).abs() < 0.2 {
                [0.75, 0.30, 0.20]
            } else if (fu < 0.5) != (fv < 0.5) {
                [0.80, 0.80, 0.75]
            } else {
                [0.25, 0.35, 0.55]
            };
            let m = [0.56, 0.52, 0.55];
            [m[0] + (c[0] - m[0]) * k, m[1] + (c[1] - m[1]) * k, m[2] + (c[2] - m[2]) * k]
        }
        Material::Wood => {
            let plank = (u / 0.18).floor();
            let mut k = 1.0 + (hash(plank as i64, 0, 41, seed) - 0.5) * 0.4 * fade(0.18, fp) + 0.22 * fbm([u / 0.05, v / 1.2, q[2]], 1.0, 3, fp / 0.05, seed ^ 0x61) * fade(0.1, fp) + 0.2 * fbm(q, 0.6, 4, fp, seed ^ 0x62);
            if fract(u / 0.18) * 0.18 < 0.012 {
                k -= 0.35 * fade(0.04, fp);
            }
            [0.60 * k, 0.45 * k, 0.27 * k]
        }
        Material::Metal => gray(1.0 + 0.2 * fbm(q, 0.5, 3, fp, seed ^ 0x71), [0.22, 0.23, 0.25]),
        Material::Roof => {
            let k = 1.0 + 0.3 * (fract(v / 0.4) - 0.5) * fade(0.4, fp) + 0.25 * fbm(q, 1.0, 5, fp, seed ^ 0x81);
            [0.50 * k, 0.22 * k, 0.18 * k]
        }
    }
}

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
                if out > 0.0 { out } else { q[0].max(q[1]).max(q[2]) }
            }
            Shape::Cyl { base, r, h } => {
                let d = sub(p, &base);
                let (a, b) = (d[0].hypot(d[1]) - r, (d[2] - 0.5 * h).abs() - 0.5 * h);
                let out = a.max(0.0).hypot(b.max(0.0));
                if out > 0.0 { out } else { a.max(b) }
            }
        }
    }

    fn hit(&self, o: &V3, d: &V3, tmax: f64) -> Option<(f64, V3, V3, [f64; 2])> {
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
                    if t > 1e-9 && t < tmax && l[0] * l[0] + l[1] * l[1] <= r * r && best.as_ref().map_or(true, |b| t < b.0) {
                        best = Some((t, [0.0, 0.0, 1.0], l, [l[0], l[1]]));
                    }
                }
                best
            }
        }
    }
}

impl Scene {
    pub fn cast(&self, o: &V3, d: &V3) -> Option<Hit> {
        let mut best: Option<(f64, V3, V3, [f64; 2], usize)> = None;
        let mut tmax = f64::INFINITY;
        for (i, pr) in self.prims.iter().enumerate() {
            if let Some((t, n, l, uv)) = pr.shape.hit(o, d, tmax) {
                tmax = t;
                best = Some((t, n, l, uv, i));
            }
        }
        best.map(|(t, n, local, uv, prim)| Hit { t, p: [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]], n, prim, local, uv })
    }

    pub fn occluded(&self, o: &V3, d: &V3, tmax: f64) -> bool {
        self.prims.iter().any(|pr| pr.shape.hit(o, d, tmax).is_some())
    }

    pub fn distance(&self, p: &V3) -> f64 {
        self.prims.iter().map(|pr| pr.shape.sdf(p).abs()).fold(f64::INFINITY, f64::min)
    }

    fn in_lawn(&self, p: &V3) -> bool {
        p[0] >= self.lawn[0] && p[0] <= self.lawn[2] && p[1] >= self.lawn[1] && p[1] <= self.lawn[3]
    }

    fn material(&self, prim: usize, p: &V3) -> Material {
        match self.prims[prim].shape {
            Shape::Ground if self.in_lawn(p) => Material::Lawn,
            _ => self.prims[prim].mat,
        }
    }

    fn sunlit(&self, p: &V3, n: &V3) -> f64 {
        let ndl = dot(n, &self.sun);
        if ndl <= 0.0 {
            return 0.0;
        }
        let e = 1e-4 * self.tex_scale;
        let o = [p[0] + e * n[0], p[1] + e * n[1], p[2] + e * n[2]];
        if self.occluded(&o, &self.sun, f64::INFINITY) { 0.0 } else { ndl }
    }

    fn region(&self, prim: usize, p: &V3, n: &V3) -> Region {
        if self.prims[prim].thin {
            Region::Thin
        } else if self.material(prim, p) == Material::Lawn {
            Region::LowTexture
        } else if self.prims[prim].mat == Material::Tiles {
            Region::Repeated
        } else if self.sunlit(p, n) <= 0.02 {
            Region::Shadowed
        } else {
            Region::Textured
        }
    }

    fn shade(&self, hit: &Hit) -> [f64; 3] {
        let k = 1.0 / self.tex_scale;
        let fp = k * hit.t / self.intr.f;
        let off = hit.prim as f64 * 13.37;
        let q = [k * hit.local[0] + off, k * hit.local[1] - off, k * hit.local[2] + 0.5 * off];
        let a = albedo(self.material(hit.prim, &hit.p), q, [k * hit.uv[0] + off, k * hit.uv[1]], fp, self.seed);
        let light = 0.36 + 0.06 * hit.n[2] + 0.70 * self.sunlit(&hit.p, &hit.n);
        [a[0] * light, a[1] * light, a[2] * light]
    }

    pub fn depth_at(&self, cam: usize, px: f64, py: f64) -> Option<f64> {
        let c = &self.cams[cam];
        let d = self.intr.ray(c, px, py);
        self.cast(&c.center, &d).map(|h| h.t * dot(&d, &[c.r_w2c[6], c.r_w2c[7], c.r_w2c[8]]))
    }

    pub fn view_distance(&self) -> f64 {
        self.cams.iter().map(|c| norm(&sub(&c.target, &c.center))).sum::<f64>() / self.cams.len().max(1) as f64
    }

    pub fn gsd(&self) -> f64 {
        self.view_distance() / self.intr.f
    }

    pub fn sample_spacing(&self) -> f64 {
        0.05 * self.tex_scale
    }

    fn scaled(mut self, k: f64) -> Scene {
        let v = |p: V3| [k * p[0], k * p[1], k * p[2]];
        for pr in &mut self.prims {
            pr.shape = match pr.shape {
                Shape::Ground => Shape::Ground,
                Shape::Box { c, half, cos, sin } => Shape::Box { c: v(c), half: v(half), cos, sin },
                Shape::Cyl { base, r, h } => Shape::Cyl { base: v(base), r: k * r, h: k * h },
            };
        }
        for c in &mut self.cams {
            c.center = v(c.center);
            c.target = v(c.target);
        }
        self.lawn = self.lawn.map(|x| k * x);
        self.roi = self.roi.map(|x| k * x);
        self.tex_scale *= k;
        self
    }

    pub fn path_radius(&self) -> f64 {
        let n = self.cams.len().max(1) as f64;
        let m: V3 = std::array::from_fn(|k| self.cams.iter().map(|c| c.center[k]).sum::<f64>() / n);
        (self.cams.iter().map(|c| dot(&sub(&c.center, &m), &sub(&c.center, &m))).sum::<f64>() / n).sqrt()
    }

    pub fn render(&self, cam: usize) -> Img {
        const TAPS: [[f64; 2]; 4] = [[-0.125, -0.375], [0.375, -0.125], [-0.375, 0.125], [0.125, 0.375]];
        let (w, h) = (self.intr.w, self.intr.h);
        let c = &self.cams[cam];
        let mut px = vec![0u8; w * h * 3];
        px.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let mut acc = [0.0; 3];
                for tap in TAPS {
                    let d = self.intr.ray(c, x as f64 + tap[0], y as f64 + tap[1]);
                    let col = match self.cast(&c.center, &d) {
                        Some(hit) => self.shade(&hit),
                        None if self.masked => [0.1; 3],
                        None => {
                            let k = d[2].clamp(0.0, 1.0);
                            [0.70 - 0.25 * k, 0.80 - 0.2 * k, 0.95]
                        }
                    };
                    for k in 0..3 {
                        acc[k] += 0.25 * col[k];
                    }
                }
                for k in 0..3 {
                    let (a, b) = (hash(x as i64, y as i64, (cam * 8 + k) as i64, self.seed ^ 0xA5A5), hash(x as i64, y as i64, (cam * 8 + k + 4) as i64, self.seed ^ 0x5A5A));
                    let g = (-2.0 * a.max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * b).cos();
                    row[x * 3 + k] = (acc[k] * 255.0 + 1.3 * g).round().clamp(0.0, 255.0) as u8;
                }
            }
        });
        Img { w, h, px }
    }

    pub fn mask(&self, cam: usize) -> Vec<u8> {
        let (w, h) = (self.intr.w, self.intr.h);
        let c = &self.cams[cam];
        let mut px = vec![0u8; w * h];
        px.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                if self.cast(&c.center, &self.intr.ray(c, x as f64, y as f64)).is_some() {
                    *v = 255;
                }
            }
        });
        px
    }

    pub fn intrinsics_json(&self, divisor: usize) -> Value {
        let (i, d) = (&self.intr, divisor as f64);
        let centre = |c: f64| (c + 0.5) / d - 0.5;
        json!({ "focal": i.f / d, "principal": [centre(i.cx), centre(i.cy)], "size": [i.w / divisor, i.h / divisor] })
    }

    fn views_seeing(&self, p: &V3, n: &V3) -> usize {
        let (w, h) = (self.intr.w as f64, self.intr.h as f64);
        self.cams
            .iter()
            .filter(|c| {
                let v = sub(p, &c.center);
                let dist = norm(&v);
                if dot(n, &v) > -0.17 * dist {
                    return false;
                }
                let Some((uv, _)) = self.intr.project(c, p) else { return false };
                if uv[0] < 2.0 || uv[1] < 2.0 || uv[0] > w - 3.0 || uv[1] > h - 3.0 {
                    return false;
                }
                !self.occluded(&c.center, &[v[0] / dist, v[1] / dist, v[2] / dist], dist - 2e-3 * self.tex_scale)
            })
            .count()
    }

    pub fn surface_samples(&self, spacing: f64) -> Vec<GtSample> {
        let mut raw: Vec<(V3, V3, usize)> = vec![];
        let jit = |i: i64, j: i64, k: i64| (hash(i, j, k, self.seed ^ 0xC0FFEE) - 0.5) * 0.8;
        let [rx, ry, rr] = self.roi;
        for (pi, pr) in self.prims.iter().enumerate() {
            let s = if pr.thin { 0.4 * spacing } else { spacing };
            match pr.shape {
                Shape::Ground => {
                    let n = (2.0 * rr / s).ceil() as i64;
                    for i in 0..n {
                        for j in 0..n {
                            let p = [rx - rr + (i as f64 + 0.5 + jit(i, j, 0)) * s, ry - rr + (j as f64 + 0.5 + jit(i, j, 1)) * s, 0.0];
                            raw.push((p, [0.0, 0.0, 1.0], pi));
                        }
                    }
                }
                Shape::Box { c, half, cos, sin } => {
                    for (ax, sign) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0)] {
                        let (a, b) = ((ax + 1) % 3, (ax + 2) % 3);
                        let (na, nb) = (((2.0 * half[a] / s).ceil() as i64).max(1), ((2.0 * half[b] / s).ceil() as i64).max(1));
                        for i in 0..na {
                            for j in 0..nb {
                                let mut l = [0.0; 3];
                                l[ax] = sign * half[ax];
                                l[a] = -half[a] + (i as f64 + 0.5 + jit(i, j, pi as i64 * 8 + ax as i64)) * 2.0 * half[a] / na as f64;
                                l[b] = -half[b] + (j as f64 + 0.5 + jit(j, i, pi as i64 * 8 + 4 + ax as i64)) * 2.0 * half[b] / nb as f64;
                                let mut ln = [0.0; 3];
                                ln[ax] = sign;
                                let rot = |v: V3| [cos * v[0] - sin * v[1], sin * v[0] + cos * v[1], v[2]];
                                let w = rot(l);
                                raw.push(([c[0] + w[0], c[1] + w[1], c[2] + w[2]], rot(ln), pi));
                            }
                        }
                    }
                }
                Shape::Cyl { base, r, h } => {
                    let (na, nz) = (((std::f64::consts::TAU * r / s).ceil() as i64).max(6), ((h / s).ceil() as i64).max(1));
                    for i in 0..na {
                        for j in 0..nz {
                            let a = (i as f64 + 0.5 + jit(i, j, pi as i64 * 8)) / na as f64 * std::f64::consts::TAU;
                            let z = (j as f64 + 0.5) * h / nz as f64;
                            raw.push(([base[0] + r * a.cos(), base[1] + r * a.sin(), base[2] + z], [a.cos(), a.sin(), 0.0], pi));
                        }
                    }
                }
            }
        }
        raw.into_par_iter()
            .filter_map(|(p, n, pi)| {
                if (p[0] - rx).hypot(p[1] - ry) > rr {
                    return None;
                }
                let buried = self.prims.iter().enumerate().any(|(j, o)| j != pi && o.shape.sdf(&p) <= 1e-6 * self.tex_scale);
                if buried || self.views_seeing(&p, &n) < self.cams.len().min(3) {
                    return None;
                }
                Some(GtSample { p: [p[0] as f32, p[1] as f32, p[2] as f32], n: [n[0] as f32, n[1] as f32, n[2] as f32], region: self.region(pi, &p, &n) })
            })
            .collect()
    }

    pub fn ground_truth_json(&self) -> Value {
        let prims: Vec<Value> = self
            .prims
            .iter()
            .map(|p| {
                let shape = match p.shape {
                    Shape::Ground => json!({ "kind": "plane", "z": 0.0 }),
                    Shape::Box { c, half, cos, sin } => json!({ "kind": "box", "center": c, "halfExtents": half, "yawDeg": sin.atan2(cos).to_degrees() }),
                    Shape::Cyl { base, r, h } => json!({ "kind": "cylinder", "base": base, "radius": r, "height": h }),
                };
                json!({ "shape": shape, "material": format!("{:?}", p.mat), "thin": p.thin })
            })
            .collect();
        let cams: Vec<Value> = self
            .cams
            .iter()
            .map(|c| json!({ "id": c.id, "center": c.center, "rW2c": c.r_w2c, "qxyzw": crate::auto_types::rot_w2c_to_c2w_qxyzw(&c.r_w2c), "target": c.target }))
            .collect();
        let i = &self.intr;
        json!({
            "scene": self.name,
            "about": self.about,
            "seed": self.seed,
            "renderVersion": RENDER_VERSION,
            "units": "metres, z up; camera axes x right, y down, z forward; pixel centres at whole numbers",
            "intrinsics": { "width": i.w, "height": i.h, "focal": i.f, "cx": i.cx, "cy": i.cy, "k1": i.k1, "k2": i.k2, "p1": 0.0, "p2": 0.0 },
            "distortion": "xd = x (1 + k1 r^2 + k2 r^4) on normalized coordinates",
            "cameras": cams,
            "surface": { "primitives": prims, "lawn": self.lawn, "samples": "gt_surface.ply" },
            "sunDirection": self.sun,
            "regionOfInterest": { "center": [self.roi[0], self.roi[1]], "radius": self.roi[2] },
            "viewDistanceM": self.view_distance(),
            "gsdM": self.gsd(),
            "pathRadiusM": self.path_radius(),
        })
    }
}

fn sun_dir(az_deg: f64, el_deg: f64) -> V3 {
    let (a, e) = (az_deg.to_radians(), el_deg.to_radians());
    [e.cos() * a.cos(), e.cos() * a.sin(), e.sin()]
}

fn solid(shape: Shape, mat: Material) -> Prim {
    Prim { shape, mat, thin: false }
}

fn pole(x: f64, y: f64, z: f64, r: f64, h: f64) -> Prim {
    Prim { shape: Shape::Cyl { base: [x, y, z], r, h }, mat: Material::Metal, thin: true }
}

fn crates(prims: &mut Vec<Prim>, rng: &mut Rand, count: usize, area: [f64; 4], keep_out: impl Fn(f64, f64) -> bool) {
    let mut placed = 0;
    for _ in 0..4000 {
        if placed == count {
            break;
        }
        let (x, y) = (rng.range(area[0], area[2]), rng.range(area[1], area[3]));
        let half = [rng.range(0.5, 1.3), rng.range(0.5, 1.3), rng.range(0.45, 1.2)];
        let yaw = rng.range(0.0, 90.0);
        let reach = half[0].hypot(half[1]) + 0.8;
        if keep_out(x, y) || prims.iter().skip(1).any(|p| p.shape.sdf(&[x, y, 0.5]) < reach) {
            continue;
        }
        prims.push(solid(Shape::boxed([x, y, half[2]], half, yaw), Material::Wood));
        placed += 1;
    }
}

pub const SCENES: [&str; 5] = ["tower", "yard", "model", "mug", "drum"];

pub fn default_frames(name: &str) -> usize {
    match name {
        "tower" => 60,
        "mug" | "drum" => 84,
        _ => 48,
    }
}

pub fn build(name: &str, seed: u64, width: usize, frames: usize) -> Result<Scene, String> {
    if width < 160 || frames < 4 {
        return Err("bench scene: need a width of at least 160 px and at least 4 frames".into());
    }
    let height = width * 9 / 16;
    let s = width as f64 / 1920.0;
    let masked = matches!(name, "mug" | "drum");
    let mut intr = Intr { w: width, h: height, f: 1500.0 * s, cx: (width as f64 - 1.0) / 2.0 + 7.0 * s, cy: (height as f64 - 1.0) / 2.0 - 5.0 * s, k1: -0.05, k2: 0.012 };
    let mut rng = Rand(mix(seed ^ 0xD1B5_4A32_D192_ED03));
    let mut prims = vec![solid(Shape::Ground, Material::Paving)];
    let id = |i: usize| format!("f_{:04}", i + 1);
    let mut cams = vec![];
    let (lawn, sun, roi, about);
    let mut scale = 1.0;
    match name {
        "tower" => {
            lawn = [7.0, -24.0, 25.0, -6.0];
            sun = sun_dir(215.0, 42.0);
            roi = [0.0, 0.0, 27.0];
            about = "an 18.5 m tower with outbuildings, walls and crates on a 54 m site, orbited by a drone 26 m up at 42 m radius";
            prims.push(solid(Shape::boxed([0.0, 0.0, 9.0], [3.0, 3.0, 9.0], 12.0), Material::Stucco));
            prims.push(solid(Shape::boxed([0.0, 0.0, 18.25], [3.4, 3.4, 0.25], 12.0), Material::Roof));
            prims.push(pole(0.8, 0.5, 18.5, 0.05, 4.0));
            prims.push(solid(Shape::boxed([-13.0, -15.0, 2.0], [4.0, 2.5, 2.0], -25.0), Material::Blocks));
            prims.push(solid(Shape::boxed([-13.0, -15.0, 4.15], [4.3, 2.8, 0.15], -25.0), Material::Roof));
            prims.push(solid(Shape::boxed([-9.0, 16.0, 1.0], [6.0, 0.2, 1.0], 30.0), Material::Blocks));
            prims.push(solid(Shape::boxed([-21.0, 1.0, 1.5], [0.2, 7.0, 1.5], 8.0), Material::Tiles));
            for i in 0..9 {
                prims.push(pole(6.0, -24.0 + 2.25 * i as f64, 0.0, 0.05, 1.4));
            }
            prims.push(Prim { shape: Shape::boxed([6.09, -15.0, 1.3], [0.035, 9.0, 0.035], 0.0), mat: Material::Metal, thin: true });
            prims.push(pole(16.0, 9.0, 0.0, 0.08, 7.0));
            prims.push(pole(-4.0, -12.0, 0.0, 0.08, 7.0));
            crates(&mut prims, &mut rng, 8, [-22.0, -22.0, 22.0, 22.0], |x, y| x.hypot(y) < 7.5);
            let (phase, ph2) = (rng.range(0.0, 6.28), rng.range(0.0, 6.28));
            for i in 0..frames {
                let a = (10.0 + 360.0 * i as f64 / frames as f64).to_radians();
                let r = 42.0 * (1.0 + 0.015 * (3.0 * a + phase).sin());
                let z = 26.0 + 0.5 * (2.0 * a + ph2).sin();
                let target = [0.5 * (a * 2.0 + ph2).cos(), 0.5 * (a * 3.0 + phase).sin(), 7.0 + 0.4 * (a * 2.0 + phase).sin()];
                cams.push(look_at(id(i), [r * a.cos(), r * a.sin(), z], target, 1.2 * (a * 4.0 + phase).sin()));
            }
        }
        "yard" => {
            lawn = [-20.0, -12.0, -2.0, -3.0];
            sun = sun_dir(250.0, 38.0);
            roi = [0.0, -3.0, 24.0];
            about = "a 48 m yard with three buildings up to 9.3 m tall, filmed by a drone in two offset passes 11 to 21 m up (not an orbit)";
            prims.push(solid(Shape::boxed([-12.0, 7.0, 2.5], [4.0, 3.0, 2.5], 5.0), Material::Blocks));
            prims.push(solid(Shape::boxed([-12.0, 7.0, 5.15], [4.3, 3.3, 0.15], 5.0), Material::Roof));
            prims.push(solid(Shape::boxed([0.0, 8.0, 4.5], [3.0, 3.0, 4.5], -8.0), Material::Stucco));
            prims.push(solid(Shape::boxed([0.0, 8.0, 9.15], [3.3, 3.3, 0.15], -8.0), Material::Roof));
            prims.push(solid(Shape::boxed([12.0, 7.0, 2.0], [5.0, 2.5, 2.0], 3.0), Material::Stucco));
            prims.push(solid(Shape::boxed([12.0, 7.0, 4.15], [5.3, 2.8, 0.15], 3.0), Material::Roof));
            prims.push(solid(Shape::boxed([20.0, -4.0, 1.25], [0.2, 5.0, 1.25], -15.0), Material::Tiles));
            for i in 0..9 {
                prims.push(pole(-20.0 + 2.25 * i as f64, -12.3, 0.0, 0.05, 1.4));
            }
            prims.push(Prim { shape: Shape::boxed([-11.0, -12.39, 1.3], [9.0, 0.035, 0.035], 0.0), mat: Material::Metal, thin: true });
            prims.push(pole(4.0, -6.0, 0.0, 0.08, 6.0));
            prims.push(pole(-8.0, 0.5, 0.0, 0.08, 6.0));
            crates(&mut prims, &mut rng, 7, [-19.0, -15.0, 17.0, 2.0], |_, _| false);
            let n1 = frames / 2;
            let (phase, ph2) = (rng.range(0.0, 6.28), rng.range(0.0, 6.28));
            for i in 0..frames {
                let (first, t) = if i < n1 { (true, i as f64 / (n1 - 1).max(1) as f64) } else { (false, (i - n1) as f64 / (frames - n1 - 1).max(1) as f64) };
                let c = if first {
                    [-27.0 + 54.0 * t, -31.0 + 2.5 * (std::f64::consts::TAU * t + phase).sin(), 11.0 + 2.0 * t]
                } else {
                    [27.0 - 54.0 * t, -23.0 + 2.0 * (std::f64::consts::TAU * t + ph2).sin(), 21.0 - 1.5 * t]
                };
                cams.push(look_at(id(i), c, [0.45 * c[0], 3.0, 2.0], 1.0 * (9.0 * t + phase).sin()));
            }
        }
        "model" => {
            scale = 0.05;
            lawn = [6.0, -20.0, 20.0, -6.0];
            sun = sun_dir(120.0, 50.0);
            roi = [0.0, 0.0, 22.0];
            about = "a 0.67 m object (0.85 m with its rod) on a 2.2 m floor patch, orbited at arm's length: 1.2 m up at 1.8 m radius";
            prims.push(solid(Shape::boxed([0.0, 0.0, 3.0], [4.0, 4.0, 3.0], 20.0), Material::Blocks));
            prims.push(solid(Shape::boxed([0.0, 0.0, 9.5], [2.5, 2.5, 3.5], 40.0), Material::Stucco));
            prims.push(solid(Shape::boxed([0.0, 0.0, 13.2], [3.0, 3.0, 0.2], 40.0), Material::Roof));
            prims.push(pole(0.5, -0.3, 13.4, 0.07, 3.5));
            prims.push(solid(Shape::boxed([-15.0, 3.0, 1.2], [0.2, 5.0, 1.2], 10.0), Material::Tiles));
            for i in 0..7 {
                prims.push(pole(5.0, -20.0 + 2.25 * i as f64, 0.0, 0.07, 2.0));
            }
            prims.push(Prim { shape: Shape::boxed([5.12, -13.25, 1.9], [0.05, 6.9, 0.05], 0.0), mat: Material::Metal, thin: true });
            prims.push(pole(12.0, 10.0, 0.0, 0.1, 6.0));
            crates(&mut prims, &mut rng, 7, [-18.0, -18.0, 18.0, 18.0], |x, y| x.hypot(y) < 8.0);
            let (phase, ph2) = (rng.range(0.0, 6.28), rng.range(0.0, 6.28));
            for i in 0..frames {
                let a = (25.0 + 360.0 * i as f64 / frames as f64).to_radians();
                let r = 36.0 * (1.0 + 0.03 * (2.0 * a + phase).sin());
                let z = 24.0 + 1.5 * (3.0 * a + ph2).sin();
                let target = [0.4 * (a * 2.0 + ph2).cos(), 0.4 * (a * 3.0 + phase).sin(), 6.0 + 0.4 * (a * 2.0 + phase).sin()];
                cams.push(look_at(id(i), [r * a.cos(), r * a.sin(), z], target, 1.5 * (a * 4.0 + phase).sin()));
            }
        }
        "mug" | "drum" => {
            scale = 0.02;
            lawn = [0.0; 4];
            sun = sun_dir(60.0, 55.0);
            roi = [0.0, 0.0, 8.0];
            intr = Intr { f: 2200.0 * s, k1: 0.0, k2: 0.0, ..intr };
            prims.clear();
            if name == "mug" {
                about = "a 0.18 m mug with a handle on a square base, masked on a turntable, photographed in three rings";
                prims.push(solid(Shape::boxed([0.0, 0.0, 0.4], [3.6, 3.6, 0.4], 20.0), Material::Blocks));
                prims.push(solid(Shape::Cyl { base: [0.0, 0.0, 0.8], r: 2.8, h: 7.6 }, Material::Stucco));
                prims.push(solid(Shape::boxed([3.9, 0.0, 5.0], [1.3, 0.45, 2.2], 0.0), Material::Wood));
                prims.push(solid(Shape::boxed([0.6, -0.4, 8.7], [1.4, 0.9, 0.3], 35.0), Material::Wood));
            } else {
                about = "a 0.18 m round drum, masked on a turntable and photographed in three rings; its outline is the same from every side";
                prims.push(solid(Shape::Cyl { base: [0.0, 0.0, 0.0], r: 3.6, h: 1.6 }, Material::Blocks));
                prims.push(solid(Shape::Cyl { base: [0.0, 0.0, 1.6], r: 2.8, h: 6.4 }, Material::Stucco));
                prims.push(solid(Shape::Cyl { base: [0.0, 0.0, 8.0], r: 3.4, h: 1.0 }, Material::Wood));
            }
            let (phase, ph2) = (rng.range(0.0, 6.28), rng.range(0.0, 6.28));
            for i in 0..frames {
                let ring = 3 * i / frames;
                let (first, next) = ((ring * frames).div_ceil(3), ((ring + 1) * frames).div_ceil(3));
                let a = std::f64::consts::TAU * (i - first) as f64 / (next - first) as f64 + [0.0, 0.05, 0.11][ring] + phase;
                let el = [12.0f64, 32.0, 52.0][ring].to_radians();
                let r = 29.0 * (1.0 + 0.004 * (2.0 * a + ph2).sin());
                cams.push(look_at(id(i), [r * el.cos() * a.cos(), r * el.cos() * a.sin(), 4.5 + r * el.sin()], [0.0, 0.0, 4.5], 0.4 * (3.0 * a + ph2).sin()));
            }
        }
        _ => return Err(format!("bench scene \"{name}\": known scenes are {}", SCENES.join(", "))),
    }
    let scene = Scene { name: name.into(), seed, prims, sun, lawn, intr, cams, roi, tex_scale: 1.0, about: about.into(), masked };
    Ok(if scale == 1.0 { scene } else { scene.scaled(scale) })
}

pub fn save_jpeg(img: &Img, path: &Path, quality: u8) -> Result<(), String> {
    let mut enc = jpeg_encoder::Encoder::new_file(path, quality).map_err(|e| format!("{}: {e}", path.display()))?;
    enc.set_sampling_factor(jpeg_encoder::SamplingFactor::F_2_2);
    enc.encode(&img.px, img.w as u16, img.h as u16, jpeg_encoder::ColorType::Rgb).map_err(|e| format!("{}: {e}", path.display()))
}

fn save_mask(px: &[u8], w: usize, h: usize, path: &Path) -> Result<(), String> {
    let fail = |e: String| format!("{}: {e}", path.display());
    let file = std::fs::File::create(path).map_err(|e| fail(e.to_string()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().and_then(|mut out| out.write_image_data(px)).map_err(|e| fail(e.to_string()))
}

pub fn write_masks(scene: &Scene, dir: &Path, divisor: usize) -> Result<(), String> {
    let (w, h) = (scene.intr.w / divisor, scene.intr.h / divisor);
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    (0..scene.cams.len()).into_par_iter().try_for_each(|i| {
        let full = scene.mask(i);
        let mut px = vec![0u8; w * h];
        for (k, v) in px.iter_mut().enumerate() {
            let (x, y) = (k % w * divisor, k / w * divisor);
            let covered = (0..divisor * divisor).filter(|t| full[(y + t / divisor) * scene.intr.w + x + t % divisor] != 0).count();
            *v = if 2 * covered >= divisor * divisor { 255 } else { 0 };
        }
        save_mask(&px, w, h, &dir.join(format!("{}.png", scene.cams[i].id)))
    })
}

pub fn shrink(img: &Img, n: usize) -> Img {
    let (w, h) = (img.w / n, img.h / n);
    let mut px = vec![0u8; w * h * 3];
    px.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = [0u32; 3];
            for dy in 0..n {
                for dx in 0..n {
                    let i = ((y * n + dy) * img.w + x * n + dx) * 3;
                    for k in 0..3 {
                        acc[k] += img.px[i + k] as u32;
                    }
                }
            }
            for k in 0..3 {
                row[x * 3 + k] = ((acc[k] + (n * n / 2) as u32) / (n * n) as u32) as u8;
            }
        }
    });
    Img { w, h, px }
}

pub fn write_samples_ply(path: &Path, samples: &[GtSample]) -> Result<(), String> {
    let mut buf = format!("ply\nformat binary_little_endian 1.0\ncomment colour is the region: grey textured, green low texture, red thin, blue shadowed, yellow repeated\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n", samples.len()).into_bytes();
    for s in samples {
        for v in s.p.iter().chain(s.n.iter()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&s.region.rgb());
    }
    std::fs::write(path, buf).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn read_samples_ply(path: &Path) -> Option<Vec<GtSample>> {
    let data = std::fs::read(path).ok()?;
    let marker = b"end_header\n";
    let end = data.windows(marker.len()).take(4096).position(|w| w == marker)?;
    let header = String::from_utf8_lossy(&data[..end]);
    let n: usize = header.lines().find_map(|l| l.strip_prefix("element vertex "))?.trim().parse().ok()?;
    let body = &data[end + marker.len()..];
    if body.len() != n * 27 {
        return None;
    }
    let f = |c: &[u8], k: usize| f32::from_le_bytes([c[4 * k], c[4 * k + 1], c[4 * k + 2], c[4 * k + 3]]);
    body.par_chunks(27)
        .map(|c| {
            let region = Region::ALL.into_iter().find(|r| r.rgb() == [c[24], c[25], c[26]])?;
            Some(GtSample { p: [f(c, 0), f(c, 1), f(c, 2)], n: [f(c, 3), f(c, 4), f(c, 5)], region })
        })
        .collect()
}

pub fn ensure_rendered(scene: &Scene, dir: &Path, samples: &[GtSample]) -> Result<std::path::PathBuf, String> {
    let frames = dir.join("frames");
    let done = dir.join("done");
    if done.is_file() {
        return Ok(frames);
    }
    std::fs::create_dir_all(&frames).map_err(|e| format!("{}: {e}", frames.display()))?;
    (0..scene.cams.len())
        .into_par_iter()
        .map(|i| save_jpeg(&scene.render(i), &frames.join(format!("{}.jpg", scene.cams[i].id)), 90))
        .collect::<Result<Vec<()>, String>>()?;
    std::fs::write(dir.join("gt.json"), serde_json::to_string_pretty(&scene.ground_truth_json()).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", dir.display()))?;
    write_samples_ply(&dir.join("gt_surface.ply"), samples)?;
    std::fs::write(&done, b"ok").map_err(|e| format!("{}: {e}", done.display()))?;
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple() -> Scene {
        let intr = Intr { w: 320, h: 240, f: 300.0, cx: 159.5, cy: 119.5, k1: -0.08, k2: 0.02 };
        let prims = vec![solid(Shape::Ground, Material::Paving), solid(Shape::boxed([0.0, 0.0, 1.0], [1.0, 1.5, 1.0], 0.0), Material::Wood), pole(3.0, 0.0, 0.0, 0.25, 4.0)];
        let cams = vec![look_at("nadir".into(), [0.0, 0.0, 10.0], [0.0, 1e-9, 0.0], 0.0), look_at("oblique".into(), [9.0, -7.0, 6.0], [0.0, 0.0, 1.0], 3.0)];
        Scene { name: "simple".into(), seed: 1, prims, sun: sun_dir(200.0, 45.0), lawn: [50.0, 50.0, 60.0, 60.0], intr, cams, roi: [0.0, 0.0, 8.0], tex_scale: 1.0, about: String::new(), masked: false }
    }

    #[test]
    fn renderer_reproduces_known_depths() {
        let sc = simple();
        assert!((sc.depth_at(0, 159.5, 119.5).unwrap() - 8.0).abs() < 1e-9);
        for (p, want) in [([0.5, -1.0, 2.0], 8.0), ([-2.5, 2.0, 0.0], 10.0), ([3.1, 0.1, 4.0], 6.0), ([0.99, 1.49, 2.0], 8.0), ([1.5, 2.1, 0.0], 10.0)] {
            let (uv, z) = sc.intr.project(&sc.cams[0], &p).unwrap();
            assert!((z - want).abs() < 1e-9);
            let got = sc.depth_at(0, uv[0], uv[1]).unwrap();
            assert!((got - want).abs() < 1e-6, "depth {got} at {p:?}, want {want}");
        }
        let mut seen = 0;
        for s in sc.surface_samples(0.2) {
            let p = [s.p[0] as f64, s.p[1] as f64, s.p[2] as f64];
            let v = sub(&p, &sc.cams[1].center);
            let n = [s.n[0] as f64, s.n[1] as f64, s.n[2] as f64];
            if dot(&n, &v) > -0.3 * norm(&v) || sc.occluded(&sc.cams[1].center, &unit(&v), norm(&v) - 1e-3) {
                continue;
            }
            let Some((uv, z)) = sc.intr.project(&sc.cams[1], &p) else { continue };
            if uv[0] < 0.0 || uv[1] < 0.0 || uv[0] > 319.0 || uv[1] > 239.0 {
                continue;
            }
            let got = sc.depth_at(1, uv[0], uv[1]).unwrap();
            assert!((got - z).abs() < 2e-4 * z, "depth {got} vs {z} at {p:?}");
            seen += 1;
        }
        assert!(seen > 200, "only {seen} samples checked");
    }

    #[test]
    fn distance_and_samples_agree_with_the_analytic_surface() {
        let sc = simple();
        assert!((sc.distance(&[0.0, 0.0, 2.5]) - 0.5).abs() < 1e-12);
        assert!((sc.distance(&[0.0, 0.0, 1.8]) - 0.2).abs() < 1e-12);
        assert!((sc.distance(&[2.0, 0.0, 0.3]) - 0.3).abs() < 1e-12);
        assert!((sc.distance(&[3.5, 0.0, 2.0]) - 0.25).abs() < 1e-12);
        let samples = sc.surface_samples(0.2);
        assert!(samples.len() > 500);
        let file = std::env::temp_dir().join(format!("sight-bench-samples-{}.ply", std::process::id()));
        write_samples_ply(&file, &samples).unwrap();
        let back = read_samples_ply(&file).unwrap();
        let _ = std::fs::remove_file(&file);
        assert_eq!(back.len(), samples.len());
        assert!(back.iter().zip(&samples).all(|(a, b)| a.p == b.p && a.n == b.n && a.region == b.region));
        for s in &samples {
            assert!(sc.distance(&[s.p[0] as f64, s.p[1] as f64, s.p[2] as f64]) < 1e-5);
        }
        assert!(samples.iter().any(|s| s.region == Region::Thin));
        assert!(samples.iter().any(|s| s.region == Region::Shadowed));
    }

    #[test]
    fn turntable_masks_cover_the_object_and_stay_inside_the_frame() {
        for name in ["mug", "drum"] {
            let s = build(name, 7, 320, 12).unwrap();
            for cam in 0..s.cams.len() {
                let m = s.mask(cam);
                let share = m.iter().filter(|v| **v != 0).count() as f64 / m.len() as f64;
                assert!((0.1..0.6).contains(&share), "{name} {cam}: {share}");
                let (w, h) = (s.intr.w, s.intr.h);
                assert!((0..w).all(|x| m[x] == 0 && m[(h - 1) * w + x] == 0) && (0..h).all(|y| m[y * w] == 0 && m[y * w + w - 1] == 0), "{name} {cam} touches the border");
            }
            assert!(s.surface_samples(4.0 * s.sample_spacing()).len() > 100);
        }
    }

    #[test]
    fn frames_are_deterministic_and_textured() {
        let sc = build("tower", 7, 320, 8).unwrap();
        let (a, b) = (sc.render(2), sc.render(2));
        assert_eq!(a.px, b.px);
        assert_ne!(a.px, sc.render(3).px);
        assert_ne!(a.px, build("tower", 8, 320, 8).unwrap().render(2).px);
        let mean = a.px.iter().map(|&v| v as f64).sum::<f64>() / a.px.len() as f64;
        let var = a.px.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / a.px.len() as f64;
        assert!(mean > 40.0 && mean < 215.0 && var.sqrt() > 12.0, "mean {mean} sd {}", var.sqrt());
        let small = shrink(&a, 2);
        assert_eq!((small.w, small.h), (160, 90));
        let m = build("model", 7, 320, 8).unwrap();
        assert!(m.view_distance() > 1.5 && m.view_distance() < 2.5, "{}", m.view_distance());
        assert!(sc.view_distance() > 40.0 && sc.gsd() / m.gsd() > 15.0);
        let hit = m.cast(&m.cams[0].center, &m.intr.ray(&m.cams[0], 160.0, 90.0)).unwrap();
        assert!(m.distance(&hit.p) < 1e-9 && hit.p[2] < 1.0);
    }
}
