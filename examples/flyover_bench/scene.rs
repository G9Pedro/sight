//! Ray-traced industrial site: ground, boxes and tanks with procedural texture.
use sight::ba::{project_px_aspect, undistort_aspect};
use sight::geom::{add, dot, mv3, norm, sub, tr3, unit, Camera, Rng, M3, V2, V3};
use sight::image::Img;
use sight::scheduler::prelude::*;

#[derive(Clone, Copy)]
pub struct Cam {
    pub r: M3,
    pub t: V3,
    pub f: f64,
    pub w: usize,
    pub h: usize,
    pub k1: f64,
}
impl Cam {
    fn look(eye: V3, target: V3, f: f64, w: usize, h: usize) -> Cam {
        let c = Camera::look_at(eye, target, f, 0., 0.);
        Cam { r: c.r, t: c.t, f, w, h, k1: 0. }
    }
    pub fn c(&self) -> V3 {
        mv3(&tr3(&self.r), &self.t).map(|v| -v)
    }
    fn lens(&self) -> [f64; 7] {
        [self.f, (self.w as f64 - 1.) / 2., (self.h as f64 - 1.) / 2., self.k1, 0., 0., 0.]
    }
    fn ray(&self, u: f64, v: f64) -> V3 {
        let q = undistort_aspect(&self.lens(), 1., [u, v]);
        unit(&mv3(&tr3(&self.r), &[q[0], q[1], 1.]))
    }
    pub fn proj(&self, x: &V3) -> Option<V2> {
        // Outside the calibrated field the radial polynomial folds back into the frame.
        let c = add(&mv3(&self.r, x), &self.t, 1.);
        if c[2] <= 0. || (c[0] / c[2]).hypot(c[1] / c[2]) > 1.2 {
            return None;
        }
        project_px_aspect(&self.r, &self.t, &self.lens(), 1., x)
    }
}

fn hash(x: i32, y: i32, s: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6b343)
        ^ (y as u32).wrapping_mul(0xd8163841)
        ^ s.wrapping_mul(0xcb1ab31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a2d39);
    h ^ (h >> 15)
}
fn hf(x: i32, y: i32, s: u32) -> f64 {
    hash(x, y, s) as f64 / u32::MAX as f64
}
fn vnoise(x: f64, y: f64, s: u32) -> f64 {
    let (xi, yi) = (x.floor(), y.floor());
    let (fx, fy) = (x - xi, y - yi);
    let (fx, fy) = (fx * fx * (3. - 2. * fx), fy * fy * (3. - 2. * fy));
    let (i, j) = (xi as i32, yi as i32);
    let a = hf(i, j, s) * (1. - fx) + hf(i + 1, j, s) * fx;
    let b = hf(i, j + 1, s) * (1. - fx) + hf(i + 1, j + 1, s) * fx;
    a * (1. - fy) + b * fy - 0.5
}

/// Multi-octave noise plus scattered rectangles. `fp` is the sample footprint in meters;
/// octaves below it fade symmetrically so features do not move.
fn texture(x: f64, y: f64, s: u32, fp: f64) -> f64 {
    let mut v = 0.5;
    let mut cell = 24.0;
    let mut amp = 0.22;
    for o in 0..9 {
        let fade = ((cell / fp - 1.0) / 2.0).clamp(0., 1.);
        if fade <= 0. {
            break;
        }
        let (u, w) = (x / cell + 17.3 * o as f64, y / cell + 5.1 * o as f64);
        v += amp * fade * vnoise(u, w, s * 31 + o);
        if o >= 2 && o % 2 == 0 {
            let (i, j) = (u.floor() as i32, w.floor() as i32);
            let k = s * 97 + o;
            if hf(i, j, k) < 0.45 {
                let cx = 0.35 + 0.3 * hf(i, j, k + 1);
                let cy = 0.35 + 0.3 * hf(i, j, k + 2);
                let rx = 0.12 + 0.2 * hf(i, j, k + 3);
                let ry = 0.12 + 0.2 * hf(i, j, k + 4);
                let d = ((u - i as f64 - cx).abs() - rx).max((w - j as f64 - cy).abs() - ry) * cell;
                let cov = (0.5 - d / fp.max(1e-6)).clamp(0., 1.);
                v += cov * fade * (hf(i, j, k + 5) - 0.5) * 0.45;
            }
        }
        cell *= 0.5;
        amp *= 0.88;
    }
    v.clamp(0.03, 0.97)
}

pub struct Scene {
    boxes: Vec<(V3, V3)>,
    /// Vertical tanks: x, y, radius, height.
    tanks: Vec<[f64; 4]>,
    contrast: f64,
}
pub struct Hit {
    pub x: V3,
    n: V3,
    id: u32,
    pub t: f64,
}
impl Scene {
    pub fn site(len: f64, seed: u64) -> Scene {
        let mut r = Rng::new(seed);
        let mut boxes = vec![];
        let mut x = -120.;
        while x < len + 120. {
            for row in 0..3 {
                let y = -40. + row as f64 * 45. + r.range(-8., 8.);
                let (bx, by, bz) = (r.range(10., 26.), r.range(10., 24.), r.range(5., 22.));
                boxes.push(([x, y, 0.], [x + bx, y + by, bz]));
            }
            x += r.range(32., 48.);
        }
        Scene { boxes, tanks: vec![], contrast: 1. }
    }
    /// Harder variant: every other box becomes a tank, contrast drops to 0.6.
    pub fn hard(mut self) -> Scene {
        let mut keep = vec![];
        for (i, b) in self.boxes.drain(..).enumerate() {
            if i % 2 == 0 {
                let r = 0.5 * (b.1[0] - b.0[0]).min(b.1[1] - b.0[1]);
                self.tanks.push([(b.0[0] + b.1[0]) / 2., (b.0[1] + b.1[1]) / 2., r, b.1[2] * 1.3]);
            } else {
                keep.push(b);
            }
        }
        self.boxes = keep;
        self.contrast = 0.6;
        self
    }
    fn hit(&self, o: &V3, d: &V3) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut tmax = 1e9;
        if d[2] < -1e-6 {
            tmax = -o[2] / d[2];
            best = Some(Hit { x: add(o, d, tmax), n: [0., 0., 1.], id: 0, t: tmax });
        }
        for (bi, (lo, hi)) in self.boxes.iter().enumerate() {
            let (mut t0, mut t1, mut ax) = (0f64, tmax, 0usize);
            for k in 0..3 {
                let inv = 1. / d[k];
                let (mut a, mut b) = ((lo[k] - o[k]) * inv, (hi[k] - o[k]) * inv);
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                if a > t0 {
                    t0 = a;
                    ax = k;
                }
                t1 = t1.min(b);
            }
            if t0 < t1 && t0 > 0. {
                tmax = t0;
                let mut n = [0.; 3];
                n[ax] = -d[ax].signum();
                best = Some(Hit {
                    x: add(o, d, t0),
                    n,
                    id: 1 + bi as u32 * 6 + ax as u32 * 2 + (d[ax] > 0.) as u32,
                    t: t0,
                });
            }
        }
        for (ti, &[cx, cy, r, ht]) in self.tanks.iter().enumerate() {
            let (ox, oy) = (o[0] - cx, o[1] - cy);
            let a = d[0] * d[0] + d[1] * d[1];
            let b = ox * d[0] + oy * d[1];
            let disc = b * b - a * (ox * ox + oy * oy - r * r);
            if disc > 0. {
                let t = (-b - disc.sqrt()) / a;
                let x = add(o, d, t);
                if t > 0. && t < tmax && x[2] > 0. && x[2] < ht {
                    tmax = t;
                    best = Some(Hit {
                        x,
                        n: [(x[0] - cx) / r, (x[1] - cy) / r, 0.],
                        id: 100000 + ti as u32 * 2,
                        t,
                    });
                }
            }
            let t = (ht - o[2]) / d[2];
            let x = add(o, d, t);
            if t > 0. && t < tmax && (x[0] - cx).hypot(x[1] - cy) < r {
                tmax = t;
                best = Some(Hit { x, n: [0., 0., 1.], id: 100001 + ti as u32 * 2, t });
            }
        }
        best
    }
    pub fn at(&self, c: &Cam, p: V2) -> Option<Hit> {
        self.hit(&c.c(), &c.ray(p[0], p[1]))
    }
    /// Whether nothing stands between the camera and the surface point `x`.
    /// Comparing surface ids alone would see through a tank, whose wall has
    /// one id all around.
    pub fn sees(&self, c: &Cam, x: &V3) -> bool {
        const SLACK_M: f64 = 1e-3;
        let o = c.c();
        let to = sub(x, &o);
        self.hit(&o, &unit(&to)).is_none_or(|h| h.t > norm(&to) - SLACK_M)
    }
    pub fn render(&self, c: &Cam, noise: f64, seed: u64) -> Img {
        let o = c.c();
        let gain = if self.contrast < 1. { 0.94 + 0.12 * hf(seed as i32, 1, 77) } else { 1. };
        let rows: Vec<Vec<u8>> = (0..c.h)
            .into_par_iter()
            .map(|y| {
                let mut rng = Rng::new(seed * 100003 + y as u64);
                (0..c.w)
                    .map(|x| {
                        let mut acc = 0.;
                        for (sx, sy) in [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)] {
                            let d = c.ray(x as f64 + sx, y as f64 + sy);
                            acc += match self.hit(&o, &d) {
                                Some(h) => {
                                    let cosn = dot(&h.n, &d).abs().max(0.15);
                                    let fp = h.t / c.f / cosn.sqrt() * 0.7;
                                    let (u, v) = if h.id >= 100000 && h.n[2] == 0. {
                                        let k = self.tanks[((h.id - 100000) / 2) as usize];
                                        (h.n[1].atan2(h.n[0]) * k[2], h.x[2])
                                    } else if h.n[2] != 0. {
                                        (h.x[0], h.x[1])
                                    } else if h.n[0] != 0. {
                                        (h.x[1], h.x[2])
                                    } else {
                                        (h.x[0], h.x[2])
                                    };
                                    let shade = if h.id == 0 {
                                        0.85
                                    } else if h.n[2] != 0. {
                                        1.1
                                    } else {
                                        0.95 - 0.25 * h.n[0].abs()
                                    };
                                    (0.5 + self.contrast * (texture(u, v, h.id, fp) - 0.5)) * shade
                                }
                                None => 0.8,
                            };
                        }
                        ((acc / 4. * gain + noise * rng.gauss()).clamp(0., 1.) * 255.).round() as u8
                    })
                    .collect()
            })
            .collect();
        Img { w: c.w, h: c.h, px: rows.concat().into_iter().flat_map(|v| [v; 3]).collect() }
    }
}

/// Oblique side-looking flyover along +x with gentle yaw and height variation.
pub fn flyover(n: usize, step: f64, w: usize, h: usize, yaw_deg: f64) -> Vec<Cam> {
    (0..n)
        .map(|i| {
            let s = i as f64 * step;
            let ph = i as f64 / n.max(1) as f64 * std::f64::consts::TAU;
            let eye = [s, -90. + 6. * (ph * 1.3).sin(), 75. + 5. * ph.sin()];
            let yaw = (yaw_deg * ph.sin()).to_radians();
            let tgt = [s + 100. * yaw.sin(), eye[1] + 100. * yaw.cos(), 0.];
            Cam::look(eye, tgt, 0.72 * w as f64, w, h)
        })
        .collect()
}
