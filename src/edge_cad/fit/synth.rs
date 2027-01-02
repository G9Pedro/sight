//! Ray-cast fixtures after the edge-fitting study: Lambertian solids on
//! textured ground, blurred in linear light and encoded as 8-bit sRGB.
use super::camera::{axes_of, quat_from_axes};
use super::shape::Solid;
use super::*;
use crate::geom::{add, dot, mul3, norm, rodrigues, sub, unit, Rng};
use crate::scheduler::ParallelSlice;
use std::f64::consts::TAU;

#[derive(Clone, Copy, PartialEq)]
pub enum Look {
    Ideal,
    Nominal,
    Harsh,
}

struct Light {
    wall: f64,
    roof: f64,
    ground: f64,
    ambient: f64,
    diffuse: f64,
    tex: f64,
    tex_ground: f64,
    shadow: f64,
    clutter: usize,
    noise: f64,
}

fn light(look: Look) -> Light {
    let [wall, roof, ground, ambient, diffuse, tex, tex_ground, shadow, clutter, noise] = match look {
        Look::Ideal => [0.75, 0.6, 0.25, 0.8, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0],
        Look::Nominal => [0.8, 0.65, 0.35, 0.5, 0.55, 0.06, 0.25, 0.0, 0.0, 2.0],
        Look::Harsh => [0.75, 0.6, 0.42, 0.35, 0.75, 0.12, 0.4, 0.8, 6.0, 2.0],
    };
    Light { wall, roof, ground, ambient, diffuse, tex, tex_ground, shadow, clutter: clutter as usize, noise }
}

fn lattice(i: i64, j: i64, s: u64) -> f64 {
    let mut h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ s.wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 29;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 32;
    (h & 0xffff) as f64 / 32767.5 - 1.0
}

fn value_noise(x: f64, y: f64, s: u64) -> f64 {
    let (fx, fy) = (x.floor(), y.floor());
    let (i, j) = (fx as i64, fy as i64);
    let ease = |t: f64| t * t * (3.0 - 2.0 * t);
    let (a, b) = (ease(x - fx), ease(y - fy));
    let row = |j| lattice(i, j, s) * (1.0 - a) + lattice(i + 1, j, s) * a;
    row(j) * (1.0 - b) + row(j + 1) * b
}

fn fbm(x: f64, y: f64, s: u64) -> f64 {
    0.55 * value_noise(x / 6.0, y / 6.0, 3 * s)
        + 0.35 * value_noise(x / 1.7, y / 1.7, 3 * s + 1)
        + 0.25 * value_noise(x / 0.45, y / 0.45, 3 * s + 2)
}

struct Body {
    solid: Solid,
    wall: f64,
    roof: f64,
    tex: f64,
}

pub struct Scene {
    light: Light,
    bodies: Vec<Body>,
    sun: V3,
    seed: u64,
    pub ground: bool,
}

/// Local normal and texture coordinates at a hit.
fn surface(s: &Solid, p: V3, face: usize) -> (V3, V2) {
    use super::shape::Body as B;
    match s.body {
        B::Box { .. } => {
            let k = face / 2;
            let mut n = [0.0; 3];
            n[k] = if face % 2 == 0 { -1.0 } else { 1.0 };
            (n, [p[(k + 1) % 3], p[(k + 2) % 3]])
        }
        B::Sphere { .. } => (unit(&p), [p[0], p[1] + p[2]]),
        B::Frustum { r, .. } => match face {
            0 => ([0.0, 0.0, -1.0], [p[0], p[1]]),
            1 => ([0.0, 0.0, 1.0], [p[0], p[1]]),
            _ => (unit(&[p[0], p[1], 0.0]), [p[1].atan2(p[0]) * r[0], p[2]]),
        },
    }
}

impl Scene {
    pub fn new(shapes: &[Shape], look: Look, seed: u64, target: V3) -> Scene {
        let light = light(look);
        let mut rng = Rng::new(seed + 101);
        let az = rng.range(0.0, TAU);
        let mut bodies: Vec<Body> = shapes
            .iter()
            .map(|s| Body { solid: Solid::new(s), wall: light.wall, roof: light.roof, tex: light.tex })
            .collect();
        let (r, h) = match shapes[0] {
            Shape::Box { size, .. } => (0.5 * size[0].max(size[1]), size[2]),
            Shape::Cylinder { from, to, radius, .. } => (radius, norm(&sub(&to, &from))),
            _ => (5.0, 10.0),
        };
        let k = (r / 4.5).min(h / 10.0 + 0.5);
        for i in 0..light.clutter {
            let a = rng.range(0.0, TAU);
            let d = r + rng.range(4.5, 13.5) * k;
            let size =
                [2.0 * rng.range(1.0, 3.0) * k, 2.0 * rng.range(1.0, 3.0) * k, rng.range(2.0, 6.0) * k];
            let center = [target[0] + d * a.cos(), target[1] + d * a.sin(), 0.5 * size[2]];
            let alb = 0.25 + 0.06 * (i % 8) as f64;
            let solid = Solid::new(&Shape::Box { center, size, quat: super::shape::IDENTITY });
            bodies.push(Body { solid, wall: alb, roof: alb, tex: light.tex_ground });
        }
        Scene { light, bodies, sun: unit(&[az.cos(), az.sin(), 1.2]), seed: seed % 100_000, ground: true }
    }

    fn nearest(&self, o: &V3, d: &V3, skip: usize) -> Option<(usize, super::shape::Entry)> {
        let mut best: Option<(usize, super::shape::Entry)> = None;
        for (i, b) in self.bodies.iter().enumerate() {
            if i == skip {
                continue;
            }
            let limit = best.map_or(f64::INFINITY, |(_, e)| e.t);
            if let Some(e) = b.solid.trace(o, d, limit) {
                best = Some((i, e));
            }
        }
        best
    }

    /// Surface id and radiance along a ray.
    fn shade(&self, o: &V3, d: &V3) -> (usize, f64) {
        let l = &self.light;
        let lit = |p: V3, skip: usize| {
            if l.shadow > 0.0 && self.nearest(&p, &self.sun, skip).is_some() {
                (1, 1.0 - l.shadow)
            } else {
                (0, 1.0)
            }
        };
        if let Some((i, e)) = self.nearest(o, d, usize::MAX) {
            let b = &self.bodies[i];
            let p = add(o, d, e.t);
            let (n, uv) = surface(&b.solid, b.solid.frame.local(&p), e.face);
            let n = b.solid.frame.dir(n);
            let ndl = dot(&n, &self.sun).max(0.0);
            let (bit, f) = if ndl > 0.0 { lit(add(&p, &n, 1e-4), i) } else { (0, 1.0) };
            let mut alb = if n[2] > 0.7 { b.roof } else { b.wall };
            if b.tex > 0.0 {
                alb *= 1.0 + b.tex * fbm(uv[0], uv[1], self.seed + (16 * i + e.face) as u64);
            }
            return (16 + 16 * i + 2 * e.face + bit, alb * (l.ambient + l.diffuse * ndl * f));
        }
        if !self.ground || d[2] >= 0.0 {
            return (0, 0.8);
        }
        let p = add(o, d, -o[2] / d[2]);
        let (bit, f) = lit([p[0], p[1], 1e-4], usize::MAX);
        let mut alb = l.ground;
        if l.tex_ground > 0.0 {
            alb *= 1.0 + l.tex_ground * fbm(p[0], p[1], self.seed + 9999);
        }
        (1 + bit, alb * (l.ambient + l.diffuse * self.sun[2] * f))
    }

    /// Linear radiance of a `w` x `h` window, supersampled where surfaces meet.
    fn render(&self, proj: &Projector, x0: f64, y0: f64, w: usize, h: usize) -> Vec<f32> {
        let ray = |x: f64, y: f64| self.shade(&proj.center, &proj.ray([x0 + x, y0 + y]));
        let mut ids = vec![0; w * h];
        let mut img = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let (id, v) = ray(x as f64, y as f64);
                ids[y * w + x] = id;
                img[y * w + x] = v as f32;
            }
        }
        const N: usize = 8;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let edge = [i - w - 1, i - w, i - w + 1, i - 1, i + 1, i + w - 1, i + w, i + w + 1]
                    .iter()
                    .any(|&j| ids[j] != ids[i]);
                if edge {
                    let mut sum = 0.0;
                    for a in 0..N {
                        for b in 0..N {
                            let o = |k: usize| (k as f64 + 0.5) / N as f64 - 0.5;
                            sum += ray(x as f64 + o(a), y as f64 + o(b)).1;
                        }
                    }
                    img[i] = (sum / (N * N) as f64) as f32;
                }
            }
        }
        img
    }
}

fn blur(img: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as i64;
    let mut k: Vec<f32> = (-r..=r).map(|i| (-0.5 * (i * i) as f64 / (sigma * sigma)).exp() as f32).collect();
    let total: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= total);
    let pass = |src: &[f32], horizontal: bool| {
        let mut out = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for (t, wt) in k.iter().enumerate() {
                    let o = t as i64 - r;
                    let (sx, sy) = if horizontal {
                        ((x as i64 + o).clamp(0, w as i64 - 1) as usize, y)
                    } else {
                        (x, (y as i64 + o).clamp(0, h as i64 - 1) as usize)
                    };
                    acc += wt * src[sy * w + sx];
                }
                out[y * w + x] = acc;
            }
        }
        out
    };
    pass(&pass(img, true), false)
}

#[derive(Clone)]
pub struct Capture {
    pub target: V3,
    pub extent: f64,
    pub views: usize,
    pub range: f64,
    pub arc_deg: f64,
    pub elevation_deg: f64,
    pub lens: Lens,
    pub blur: f64,
    pub sharpen: f64,
    pub seed: u64,
}

impl Capture {
    pub fn new(target: V3, extent: f64, views: usize, seed: u64) -> Capture {
        Capture {
            target,
            extent,
            views,
            range: 200.0,
            arc_deg: 360.0,
            elevation_deg: 30.0,
            lens: Lens::pinhole(3840, 2160, 2700.0),
            blur: 1.0,
            sharpen: 0.0,
            seed,
        }
    }
}

/// One rendered crop as 8-bit sRGB.
pub struct Shot {
    pub camera: Camera,
    pub rect: CropRect,
    pub px: Vec<u8>,
}

pub fn shots(scene: &Scene, cap: &Capture) -> Vec<Shot> {
    let mut rng = Rng::new(cap.seed);
    let f = cap.lens.fx;
    let side = (2.0 * (cap.extent * f / cap.range + 45.0)).ceil() as usize;
    let (w, h) = (side.min(cap.lens.width), side.min(cap.lens.height));
    let room = (cap.lens.width.min(cap.lens.height) - w.min(h)) as f64 / 2.0 * cap.range / f * 0.7;
    let aim = room.min(15.0 * cap.range / 200.0);
    let a0 = rng.range(0.0, TAU);
    let full = cap.arc_deg >= 360.0;
    let step = cap.arc_deg.to_radians() / if full { cap.views } else { cap.views - 1 } as f64;
    let t = cap.target;
    let plan: Vec<(Camera, CropRect)> = (0..cap.views)
        .map(|i| {
            let az = a0 + i as f64 * step + rng.range(-0.2, 0.2) * step;
            let el = (cap.elevation_deg + 6.0 * (az * 2.0 + a0).sin() + rng.range(-3.0, 3.0)).to_radians();
            let r = cap.range * rng.range(0.95, 1.05);
            let eye = [t[0] + r * el.cos() * az.cos(), t[1] + r * el.cos() * az.sin(), t[2] + r * el.sin()];
            let mut cam = Camera::look_at(
                &format!("v{i}"),
                eye,
                [t[0] + rng.range(-aim, aim), t[1] + rng.range(-aim, aim), t[2]],
            );
            cam.at = i as f64 * 0.5;
            let p = Projector::new(&cam, &cap.lens).project(&t).unwrap();
            let place =
                |c: f64, n: usize, max: usize| ((c - n as f64 / 2.0).round().max(0.0) as usize).min(max - n);
            let rect = CropRect {
                x: place(p[0] + rng.range(-4.0, 4.0), w, cap.lens.width),
                y: place(p[1] + rng.range(-4.0, 4.0), h, cap.lens.height),
                width: w,
                height: h,
            };
            (cam, rect)
        })
        .collect();
    let lut: Vec<f32> = (0..=4096)
        .map(|i| {
            let v = i as f64 / 4096.0;
            (255.0 * if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }) as f32
        })
        .collect();
    plan.par_iter()
        .enumerate()
        .map(|(i, (cam, rect))| {
            const M: usize = 6;
            let (bw, bh) = (w + 2 * M, h + 2 * M);
            let proj = Projector::new(cam, &cap.lens);
            let lin = scene.render(&proj, rect.x as f64 - M as f64, rect.y as f64 - M as f64, bw, bh);
            let mut rng = Rng::new(cap.seed * 1000 + i as u64 + 7);
            let mut img: Vec<f32> = blur(&lin, bw, bh, cap.blur)
                .into_iter()
                .map(|v| {
                    let q = v.clamp(0.0, 1.0) * 4096.0;
                    let j = (q as usize).min(4095);
                    lut[j] + (lut[j + 1] - lut[j]) * (q - j as f32) + (scene.light.noise * rng.gauss()) as f32
                })
                .collect();
            if cap.sharpen > 0.0 {
                let soft = blur(&img, bw, bh, 1.5);
                for (v, s) in img.iter_mut().zip(soft) {
                    *v += cap.sharpen as f32 * (*v - s);
                }
            }
            let mut px = Vec::with_capacity(w * h);
            for y in 0..h {
                px.extend(
                    img[(y + M) * bw + M..(y + M) * bw + M + w]
                        .iter()
                        .map(|v| v.round().clamp(0.0, 255.0) as u8),
                );
            }
            Shot { camera: cam.clone(), rect: *rect, px }
        })
        .collect()
}

pub fn views(shots: &[Shot], lens: &Lens, encoding: Encoding) -> Vec<EdgeView> {
    shots
        .iter()
        .map(|s| {
            let r = s.rect;
            let image =
                Luma::from_gray(&s.px, r.width, r.height, [r.x as f64, r.y as f64], 1.0, encoding, &[])
                    .unwrap();
            EdgeView { id: s.camera.frame.clone(), camera: s.camera.clone(), lens: lens.clone(), image }
        })
        .collect()
}

/// Adds a rotation error of `sigma_px` per axis plus small roll.
pub fn perturb(views: &[EdgeView], sigma_px: f64, drift: bool, rng: &mut Rng) -> Vec<EdgeView> {
    let freq: V3 = std::array::from_fn(|_| rng.range(0.5, 1.5));
    let phase: V3 = std::array::from_fn(|_| rng.range(0.0, TAU));
    let n = views.len();
    views
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let f = v.lens.focal();
            let t = i as f64 / (n - 1).max(1) as f64;
            let mut e: V3 = std::array::from_fn(|k| {
                if drift {
                    sigma_px * std::f64::consts::SQRT_2 * (TAU * t * freq[k] + phase[k]).sin() / f
                } else {
                    sigma_px * rng.gauss() / f
                }
            });
            e[2] *= 3.0;
            let [a, b, c] = axes_of(&v.camera.quat);
            // The error turns world points in camera space: R_wc' = R(e) R_wc.
            let r = mul3(&rodrigues(&e), &[a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
            let mut out = v.clone();
            out.camera.quat = quat_from_axes(&[[r[0], r[1], r[2]], [r[3], r[4], r[5]], [r[6], r[7], r[8]]]);
            out
        })
        .collect()
}
