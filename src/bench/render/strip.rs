//! A long open corridor flown once, where small errors accumulate from end to end.
use super::material::mix;
use super::scenes::{solid, sun_dir};
use super::{look_at, Intr, Material, Prim, Scene, Shape};
use std::f64::consts::TAU;

pub const STRIP: &str = "strip";
pub const STRIP_FRAMES: usize = 100;
/// Half the length of the flight, in metres.
pub const STRIP_HALF: f64 = 400.0;
pub(super) const SPACING: f64 = 1.5;
/// Farthest range at which a surface counts as seen.
pub(super) const REACH: f64 = 220.0;

/// Whether a point lies in the corridor the flight covers.
pub(super) fn covers(p: &[f64; 3]) -> bool {
    (-40.0..80.0).contains(&p[1])
}

struct Rand(u64);
impl Rand {
    fn range(&mut self, a: f64, b: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        a + (b - a) * ((mix(self.0) >> 11) as f64 / (1u64 << 53) as f64)
    }
}

fn buildings(rng: &mut Rand, prims: &mut Vec<Prim>) {
    let walls = [Material::Blocks, Material::Stucco, Material::Wood];
    let mut x = -STRIP_HALF - 80.0;
    let mut i = 0;
    while x < STRIP_HALF + 80.0 {
        for row in [-15.0, 20.0, 55.0] {
            let half = [rng.range(5.0, 11.0), rng.range(5.0, 9.0), rng.range(2.5, 8.0)];
            let c = [x + rng.range(-4.0, 4.0), row + rng.range(-6.0, 6.0), half[2]];
            let yaw = rng.range(-25.0, 25.0);
            prims.push(solid(Shape::boxed(c, half, yaw), walls[i % walls.len()]));
            let lid = [half[0] + 0.4, half[1] + 0.4, 0.3];
            prims.push(solid(Shape::boxed([c[0], c[1], 2.0 * half[2] + 0.3], lid, yaw), Material::Roof));
            i += 1;
        }
        let half = [rng.range(1.5, 3.0), rng.range(1.0, 2.0), rng.range(1.0, 2.0)];
        let c = [x + 16.0, rng.range(-35.0, 40.0), half[2]];
        prims.push(solid(Shape::boxed(c, half, rng.range(0.0, 90.0)), Material::Wood));
        x += rng.range(30.0, 36.0);
    }
}

pub(super) fn build(seed: u64, intr: Intr, frames: usize) -> Scene {
    let mut rng = Rand(mix(seed ^ 0x57A1_9C3D_0E21_44B7));
    let mut prims = vec![solid(Shape::Ground, Material::Paving)];
    buildings(&mut rng, &mut prims);
    let a = rng.range(0.0, TAU);
    let cams = (0..frames)
        .map(|i| {
            let t = i as f64 / (frames - 1) as f64;
            let s = 2.0 * STRIP_HALF * t;
            let ph = a + s / 200.0 * TAU;
            let height = 60.0 + 10.0 * (ph * 0.7).sin();
            let center = [s - STRIP_HALF, -60.0 + 12.0 * (ph * 0.5).sin(), height];
            let yaw = 0.45 * ph.sin();
            let reach = height / (40.0 + 6.0 * (ph * 1.3).cos()).to_radians().tan();
            let target = [center[0] + reach * yaw.sin(), center[1] + reach * yaw.cos(), 0.0];
            look_at(format!("f_{:04}", i + 1), center, target, 2.0 * (ph * 1.7).sin())
        })
        .collect();
    Scene {
        name: STRIP.into(),
        seed,
        prims,
        sun: sun_dir(250.0, 45.0),
        lawn: [0.0; 4],
        intr,
        cams,
        roi: [0.0, 0.0, STRIP_HALF],
        tex_scale: 1.0,
        about: "an 800 m strip of buildings, flown once by a drone 60 m up looking obliquely across it"
            .into(),
        masked: false,
    }
}
