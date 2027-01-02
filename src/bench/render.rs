//! Synthetic scene types, rendering and visibility-aware surface sampling.
mod cache;
mod geometry;
mod material;
mod scenes;
mod strip;
mod tanks;
use crate::geom::{dot, norm, sub, M3, V3};
use crate::image::Img;
use crate::json::{json, Value};
use crate::scheduler::prelude::*;
pub use cache::{ensure_rendered, read_samples_ply, save_jpeg, shrink, write_masks, write_samples_ply};
pub use geometry::look_at;
use material::{albedo, hash};
pub use scenes::{build, default_frames, known_scenes, SCENES};
pub use strip::STRIP;
pub use tanks::TANKS;

pub const RENDER_VERSION: u32 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Textured,
    LowTexture,
    Thin,
    Shadowed,
    Repeated,
}

impl Region {
    pub const ALL: [Region; 5] =
        [Region::Textured, Region::LowTexture, Region::Thin, Region::Shadowed, Region::Repeated];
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
        best.map(|(t, n, local, uv, prim)| Hit {
            t,
            p: [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]],
            n,
            prim,
            local,
            uv,
        })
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
        if self.occluded(&o, &self.sun, f64::INFINITY) {
            0.0
        } else {
            ndl
        }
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
        let a =
            albedo(self.material(hit.prim, &hit.p), q, [k * hit.uv[0] + off, k * hit.uv[1]], fp, self.seed);
        let light = 0.36 + 0.06 * hit.n[2] + 0.70 * self.sunlit(&hit.p, &hit.n);
        [a[0] * light, a[1] * light, a[2] * light]
    }

    pub fn depth_at(&self, cam: usize, px: f64, py: f64) -> Option<f64> {
        let c = &self.cams[cam];
        let d = self.intr.ray(c, px, py);
        self.cast(&c.center, &d).map(|h| h.t * dot(&d, &[c.r_w2c[6], c.r_w2c[7], c.r_w2c[8]]))
    }

    pub fn view_distance(&self) -> f64 {
        self.cams.iter().map(|c| norm(&sub(&c.target, &c.center))).sum::<f64>()
            / self.cams.len().max(1) as f64
    }

    pub fn gsd(&self) -> f64 {
        self.view_distance() / self.intr.f
    }

    pub fn sample_spacing(&self) -> f64 {
        if self.name == STRIP {
            return strip::SPACING;
        }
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
                    let (a, b) = (
                        hash(x as i64, y as i64, (cam * 8 + k) as i64, self.seed ^ 0xA5A5),
                        hash(x as i64, y as i64, (cam * 8 + k + 4) as i64, self.seed ^ 0x5A5A),
                    );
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

    pub fn views_seeing(&self, p: &V3, n: &V3) -> usize {
        let (w, h) = (self.intr.w as f64, self.intr.h as f64);
        self.cams
            .iter()
            .filter(|c| {
                let v = sub(p, &c.center);
                let dist = norm(&v);
                if dot(n, &v) > -0.17 * dist || (self.name == STRIP && dist > strip::REACH) {
                    return false;
                }
                let Some((uv, _)) = self.intr.project(c, p) else { return false };
                if uv[0] < 2.0 || uv[1] < 2.0 || uv[0] > w - 3.0 || uv[1] > h - 3.0 {
                    return false;
                }
                !self.occluded(
                    &c.center,
                    &[v[0] / dist, v[1] / dist, v[2] / dist],
                    dist - 2e-3 * self.tex_scale,
                )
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
                            let p = [
                                rx - rr + (i as f64 + 0.5 + jit(i, j, 0)) * s,
                                ry - rr + (j as f64 + 0.5 + jit(i, j, 1)) * s,
                                0.0,
                            ];
                            raw.push((p, [0.0, 0.0, 1.0], pi));
                        }
                    }
                }
                Shape::Box { c, half, cos, sin } => {
                    for (ax, sign) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0)] {
                        let (a, b) = ((ax + 1) % 3, (ax + 2) % 3);
                        let (na, nb) = (
                            ((2.0 * half[a] / s).ceil() as i64).max(1),
                            ((2.0 * half[b] / s).ceil() as i64).max(1),
                        );
                        for i in 0..na {
                            for j in 0..nb {
                                let mut l = [0.0; 3];
                                l[ax] = sign * half[ax];
                                l[a] = -half[a]
                                    + (i as f64 + 0.5 + jit(i, j, pi as i64 * 8 + ax as i64)) * 2.0 * half[a]
                                        / na as f64;
                                l[b] = -half[b]
                                    + (j as f64 + 0.5 + jit(j, i, pi as i64 * 8 + 4 + ax as i64))
                                        * 2.0
                                        * half[b]
                                        / nb as f64;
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
                    let (na, nz) = (
                        ((std::f64::consts::TAU * r / s).ceil() as i64).max(6),
                        ((h / s).ceil() as i64).max(1),
                    );
                    for i in 0..na {
                        for j in 0..nz {
                            let a = (i as f64 + 0.5 + jit(i, j, pi as i64 * 8)) / na as f64
                                * std::f64::consts::TAU;
                            let z = (j as f64 + 0.5) * h / nz as f64;
                            raw.push((
                                [base[0] + r * a.cos(), base[1] + r * a.sin(), base[2] + z],
                                [a.cos(), a.sin(), 0.0],
                                pi,
                            ));
                        }
                    }
                }
            }
        }
        raw.into_par_iter()
            .filter_map(|(p, n, pi)| {
                if (p[0] - rx).hypot(p[1] - ry) > rr || (self.name == STRIP && !strip::covers(&p)) {
                    return None;
                }
                let buried = self
                    .prims
                    .iter()
                    .enumerate()
                    .any(|(j, o)| j != pi && o.shape.sdf(&p) <= 1e-6 * self.tex_scale);
                if buried || self.views_seeing(&p, &n) < self.cams.len().min(3) {
                    return None;
                }
                Some(GtSample {
                    p: [p[0] as f32, p[1] as f32, p[2] as f32],
                    n: [n[0] as f32, n[1] as f32, n[2] as f32],
                    region: self.region(pi, &p, &n),
                })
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

#[cfg(test)]
mod tests {
    use super::scenes::{pole, solid, sun_dir};
    use super::*;
    use crate::geom::unit;

    fn simple() -> Scene {
        let intr = Intr { w: 320, h: 240, f: 300.0, cx: 159.5, cy: 119.5, k1: -0.08, k2: 0.02 };
        let prims = vec![
            solid(Shape::Ground, Material::Paving),
            solid(Shape::boxed([0.0, 0.0, 1.0], [1.0, 1.5, 1.0], 0.0), Material::Wood),
            pole(3.0, 0.0, 0.0, 0.25, 4.0),
        ];
        let cams = vec![
            look_at("nadir".into(), [0.0, 0.0, 10.0], [0.0, 1e-9, 0.0], 0.0),
            look_at("oblique".into(), [9.0, -7.0, 6.0], [0.0, 0.0, 1.0], 3.0),
        ];
        Scene {
            name: "simple".into(),
            seed: 1,
            prims,
            sun: sun_dir(200.0, 45.0),
            lawn: [50.0, 50.0, 60.0, 60.0],
            intr,
            cams,
            roi: [0.0, 0.0, 8.0],
            tex_scale: 1.0,
            about: String::new(),
            masked: false,
        }
    }

    #[test]
    fn renderer_reproduces_known_depths() {
        let sc = simple();
        assert!((sc.depth_at(0, 159.5, 119.5).unwrap() - 8.0).abs() < 1e-9);
        for (p, want) in [
            ([0.5, -1.0, 2.0], 8.0),
            ([-2.5, 2.0, 0.0], 10.0),
            ([3.1, 0.1, 4.0], 6.0),
            ([0.99, 1.49, 2.0], 8.0),
            ([1.5, 2.1, 0.0], 10.0),
        ] {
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
                assert!(
                    (0..w).all(|x| m[x] == 0 && m[(h - 1) * w + x] == 0)
                        && (0..h).all(|y| m[y * w] == 0 && m[y * w + w - 1] == 0),
                    "{name} {cam} touches the border"
                );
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
