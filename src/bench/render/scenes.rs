//! Seeded reference geometry, illumination and camera paths.
use super::material::mix;
use super::tanks;
use super::{look_at, Intr, Material, Prim, Scene, Shape};
use crate::geom::V3;

// Part of the seeded benchmark. Changing this bound changes every reference camera.
#[expect(clippy::approx_constant, reason = "preserve the historical scene distribution")]
const PHASE_LIMIT: f64 = 6.28;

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

pub(super) fn sun_dir(az_deg: f64, el_deg: f64) -> V3 {
    let (a, e) = (az_deg.to_radians(), el_deg.to_radians());
    [e.cos() * a.cos(), e.cos() * a.sin(), e.sin()]
}

pub(super) fn solid(shape: Shape, mat: Material) -> Prim {
    Prim { shape, mat, thin: false }
}

pub(super) fn pole(x: f64, y: f64, z: f64, r: f64, h: f64) -> Prim {
    Prim { shape: Shape::Cyl { base: [x, y, z], r, h }, mat: Material::Metal, thin: true }
}

fn crates(
    prims: &mut Vec<Prim>,
    rng: &mut Rand,
    count: usize,
    area: [f64; 4],
    keep_out: impl Fn(f64, f64) -> bool,
) {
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
/// Scenes that run only when named.
pub const OPT_IN_SCENES: [&str; 2] = [super::STRIP, tanks::TANKS];

pub fn known_scenes() -> Vec<&'static str> {
    SCENES.iter().chain(&OPT_IN_SCENES).copied().collect()
}

pub fn default_frames(name: &str) -> usize {
    match name {
        "tower" => 60,
        super::STRIP => super::strip::STRIP_FRAMES,
        tanks::TANKS => 30,
        "mug" | "drum" => 84,
        _ => 48,
    }
}

pub fn build(name: &str, seed: u64, width: usize, frames: usize) -> crate::error::Result<Scene> {
    if width < 160 || frames < 4 {
        return Err("bench scene: need a width of at least 160 px and at least 4 frames".into());
    }
    let height = width * 9 / 16;
    let s = width as f64 / 1920.0;
    let masked = matches!(name, "mug" | "drum");
    let mut intr = Intr {
        w: width,
        h: height,
        f: 1500.0 * s,
        cx: (width as f64 - 1.0) / 2.0 + 7.0 * s,
        cy: (height as f64 - 1.0) / 2.0 - 5.0 * s,
        k1: -0.05,
        k2: 0.012,
    };
    let mut rng = Rand(mix(seed ^ 0xD1B5_4A32_D192_ED03));
    let mut prims = vec![solid(Shape::Ground, Material::Paving)];
    let id = |i: usize| format!("f_{:04}", i + 1);
    let mut cams = vec![];
    let (lawn, sun, roi, about);
    let mut scale = 1.0;
    match name {
        super::STRIP => return Ok(super::strip::build(seed, intr, frames)),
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
            prims.push(Prim {
                shape: Shape::boxed([6.09, -15.0, 1.3], [0.035, 9.0, 0.035], 0.0),
                mat: Material::Metal,
                thin: true,
            });
            prims.push(pole(16.0, 9.0, 0.0, 0.08, 7.0));
            prims.push(pole(-4.0, -12.0, 0.0, 0.08, 7.0));
            crates(&mut prims, &mut rng, 8, [-22.0, -22.0, 22.0, 22.0], |x, y| x.hypot(y) < 7.5);
            let (phase, ph2) = (rng.range(0.0, PHASE_LIMIT), rng.range(0.0, PHASE_LIMIT));
            for i in 0..frames {
                let a = (10.0 + 360.0 * i as f64 / frames as f64).to_radians();
                let r = 42.0 * (1.0 + 0.015 * (3.0 * a + phase).sin());
                let z = 26.0 + 0.5 * (2.0 * a + ph2).sin();
                let target = [
                    0.5 * (a * 2.0 + ph2).cos(),
                    0.5 * (a * 3.0 + phase).sin(),
                    7.0 + 0.4 * (a * 2.0 + phase).sin(),
                ];
                cams.push(look_at(
                    id(i),
                    [r * a.cos(), r * a.sin(), z],
                    target,
                    1.2 * (a * 4.0 + phase).sin(),
                ));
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
            prims.push(Prim {
                shape: Shape::boxed([-11.0, -12.39, 1.3], [9.0, 0.035, 0.035], 0.0),
                mat: Material::Metal,
                thin: true,
            });
            prims.push(pole(4.0, -6.0, 0.0, 0.08, 6.0));
            prims.push(pole(-8.0, 0.5, 0.0, 0.08, 6.0));
            crates(&mut prims, &mut rng, 7, [-19.0, -15.0, 17.0, 2.0], |_, _| false);
            let n1 = frames / 2;
            let (phase, ph2) = (rng.range(0.0, PHASE_LIMIT), rng.range(0.0, PHASE_LIMIT));
            for i in 0..frames {
                let (first, t) = if i < n1 {
                    (true, i as f64 / (n1 - 1).max(1) as f64)
                } else {
                    (false, (i - n1) as f64 / (frames - n1 - 1).max(1) as f64)
                };
                let c = if first {
                    [
                        -27.0 + 54.0 * t,
                        -31.0 + 2.5 * (std::f64::consts::TAU * t + phase).sin(),
                        11.0 + 2.0 * t,
                    ]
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
            prims.push(Prim {
                shape: Shape::boxed([5.12, -13.25, 1.9], [0.05, 6.9, 0.05], 0.0),
                mat: Material::Metal,
                thin: true,
            });
            prims.push(pole(12.0, 10.0, 0.0, 0.1, 6.0));
            crates(&mut prims, &mut rng, 7, [-18.0, -18.0, 18.0, 18.0], |x, y| x.hypot(y) < 8.0);
            let (phase, ph2) = (rng.range(0.0, PHASE_LIMIT), rng.range(0.0, PHASE_LIMIT));
            for i in 0..frames {
                let a = (25.0 + 360.0 * i as f64 / frames as f64).to_radians();
                let r = 36.0 * (1.0 + 0.03 * (2.0 * a + phase).sin());
                let z = 24.0 + 1.5 * (3.0 * a + ph2).sin();
                let target = [
                    0.4 * (a * 2.0 + ph2).cos(),
                    0.4 * (a * 3.0 + phase).sin(),
                    6.0 + 0.4 * (a * 2.0 + phase).sin(),
                ];
                cams.push(look_at(
                    id(i),
                    [r * a.cos(), r * a.sin(), z],
                    target,
                    1.5 * (a * 4.0 + phase).sin(),
                ));
            }
        }
        tanks::TANKS => {
            let t = tanks::layout(frames, |a, b| rng.range(a, b));
            (prims, cams, sun, roi, about, lawn) = (t.prims, t.cams, t.sun, t.roi, t.about, [0.0; 4]);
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
            let (phase, ph2) = (rng.range(0.0, PHASE_LIMIT), rng.range(0.0, PHASE_LIMIT));
            for i in 0..frames {
                let ring = 3 * i / frames;
                let (first, next) = ((ring * frames).div_ceil(3), ((ring + 1) * frames).div_ceil(3));
                let a = std::f64::consts::TAU * (i - first) as f64 / (next - first) as f64
                    + [0.0, 0.05, 0.11][ring]
                    + phase;
                let el = [12.0f64, 32.0, 52.0][ring].to_radians();
                let r = 29.0 * (1.0 + 0.004 * (2.0 * a + ph2).sin());
                cams.push(look_at(
                    id(i),
                    [r * el.cos() * a.cos(), r * el.cos() * a.sin(), 4.5 + r * el.sin()],
                    [0.0, 0.0, 4.5],
                    0.4 * (3.0 * a + ph2).sin(),
                ));
            }
        }
        _ => {
            return Err(crate::Error::InvalidInput(format!(
                "bench scene \"{name}\": known scenes are {}",
                known_scenes().join(", ")
            )))
        }
    }
    let scene = Scene {
        name: name.into(),
        seed,
        prims,
        sun,
        lawn,
        intr,
        cams,
        roi,
        tex_scale: 1.0,
        about: about.into(),
        masked,
    };
    Ok(if scale == 1.0 { scene } else { scene.scaled(scale) })
}
