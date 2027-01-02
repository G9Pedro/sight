//! A tank farm seen over a 60 degree arc, so every solid has a hidden side.
use super::scenes::{solid, sun_dir};
use super::{look_at, GtCam, Material, Prim, Shape};
use crate::geom::V3;
use Material::{Blocks, Stucco, Wood};

pub const TANKS: &str = "tanks";
const ARC_DEG: f64 = 60.0;

pub(super) struct Layout {
    pub prims: Vec<Prim>,
    pub cams: Vec<GtCam>,
    pub sun: V3,
    pub roi: [f64; 3],
    pub about: &'static str,
}

fn tank(x: f64, y: f64, r: f64, h: f64, mat: Material) -> Prim {
    solid(Shape::Cyl { base: [x, y, 0.0], r, h }, mat)
}

fn block(x: f64, y: f64, size: V3, yaw: f64, mat: Material) -> Prim {
    solid(Shape::boxed([x, y, size[2] / 2.0], size.map(|s| s / 2.0), yaw), mat)
}

/// `jitter` draws from the scene's seeded generator, so another seed moves the path slightly.
pub(super) fn layout(frames: usize, mut jitter: impl FnMut(f64, f64) -> f64) -> Layout {
    let prims = vec![
        solid(Shape::Ground, Material::Paving),
        // Front row: low solids that leave the back row in view.
        block(-15.0, -9.0, [8.0, 5.0, 4.5], -25.0, Wood),
        tank(-5.0, -10.0, 3.0, 5.5, Blocks),
        block(4.5, -10.0, [5.5, 4.0, 5.0], 30.0, Stucco),
        tank(14.0, -8.0, 4.0, 6.0, Blocks),
        // Back row.
        tank(-17.0, 3.0, 2.2, 13.0, Stucco),
        tank(-9.5, 7.0, 1.8, 20.0, Blocks),
        block(-1.0, 10.0, [9.0, 8.0, 18.0], 20.0, Blocks),
        tank(11.0, 8.0, 3.6, 13.0, Stucco),
        block(20.0, 4.0, [5.0, 5.0, 9.0], -30.0, Stucco),
        tank(6.0, -1.5, 1.5, 10.0, Wood),
    ];
    let phase = jitter(0.0, std::f64::consts::TAU);
    let centre = -90.0 + jitter(-4.0, 4.0);
    let cams = (0..frames)
        .map(|i| {
            let t = i as f64 / (frames - 1).max(1) as f64;
            let a = (centre - ARC_DEG / 2.0 + ARC_DEG * t).to_radians();
            let r = 62.0 * (1.0 + 0.01 * (5.0 * a + phase).sin());
            let z = 27.0 + 0.8 * (6.0 * a + phase).sin();
            look_at(format!("f_{:04}", i + 1), [r * a.cos(), r * a.sin(), z], [0.0, 0.0, 7.0], 0.0)
        })
        .collect();
    Layout {
        prims,
        cams,
        sun: sun_dir(235.0, 45.0),
        roi: [0.0, 0.0, 26.0],
        about: "six tanks (radius 1.5 to 4 m) and four buildings on a 52 m site, filmed by a drone 27 m up over a 60 degree arc at 62 m radius; scored on the solids `sight cad` recovers",
    }
}
