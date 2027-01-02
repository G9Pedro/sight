//! Multi-view stereo entry points, shared camera geometry and matching configuration.

mod evidence;
mod fusion;
mod gpu;
mod hull;
mod matching;
mod neighbours;
mod pipeline;
mod pyramid;
mod roi;
mod sidecar;
mod sigma;
mod specimen;
mod surfels;

pub use pipeline::{reconstruct_dense, reconstruct_dense_with_hull};
pub use pipeline::{reconstruct_dense_with_evidence, reconstruct_dense_with_hull_evidence};
pub use roi::{
    reconstruct_dense_in_roi, reconstruct_dense_in_roi_with_evidence, PickFrame, RoiPick, RoiShape,
    RoiSpacing, RoiSpec, ROI_FILE,
};
pub use sidecar::{
    clear_evidence, read_evidence, write_evidence, EvidenceCloud, PointEvidence, WrittenEvidence, SIGMA_FILE,
    SUPPORT_FILE,
};

use crate::auto_types::CameraPose;
use crate::geom::{mv3, tr3, V3};
use crate::image::Img;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

const LEVELS: usize = 3;
const MAX_SOURCES: usize = 8;
const MAX_COST: f32 = 2.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseQuality {
    Draft,
    #[default]
    Standard,
    High,
    Ultra,
}

impl DenseQuality {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "draft" => Some(Self::Draft),
            "standard" => Some(Self::Standard),
            "high" => Some(Self::High),
            "ultra" => Some(Self::Ultra),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Standard => "standard",
            Self::High => "high",
            Self::Ultra => "ultra",
        }
    }

    fn widths(self) -> [usize; LEVELS] {
        match self {
            Self::Draft => [120, 240, 480],
            Self::Standard => [160, 320, 640],
            Self::High => [240, 480, 960],
            Self::Ultra => [320, 640, 1280],
        }
    }

    fn specimen_widths(self) -> [usize; LEVELS] {
        match self {
            Self::Draft => [96, 192, 384],
            Self::Standard => [128, 240, 560],
            Self::High => [192, 384, 840],
            Self::Ultra => [256, 512, 1120],
        }
    }

    fn max_views(self) -> usize {
        match self {
            Self::Draft => 16,
            Self::Standard => 24,
            Self::High => 48,
            Self::Ultra => 72,
        }
    }
}

#[inline(always)]
fn fast_exp_neg(x: f32) -> f32 {
    1.0 / (1.0 + x + 0.5 * x * x)
}

#[derive(Clone, Copy)]
struct MvsConfig {
    min_variance: f32,
    max_plane_cost: f32,
    max_evidence_cost: f32,
    max_depth_error: f32,
    max_back_proj_px: f32,
    min_normal_cos: f64,
    min_support: usize,
    strict_2view_cost: f32,
    fine_sources: usize,
    init_steps_l0: usize,
    filter_cost_cap: f32,
    max_sem_mult: f64,
    max_spread_mult: f64,
    specimen: bool,
}

impl MvsConfig {
    const STANDARD: Self = Self {
        min_variance: 0.00014,
        max_plane_cost: 0.33,
        max_evidence_cost: 0.41,
        max_depth_error: 0.0058,
        max_back_proj_px: 0.76,
        min_normal_cos: 0.68,
        min_support: 3,
        strict_2view_cost: -1.0,
        fine_sources: 3,
        init_steps_l0: 5,
        filter_cost_cap: 0.41,
        max_sem_mult: 1.15,
        max_spread_mult: 2.5,
        specimen: false,
    };

    const SPECIMEN: Self = Self {
        min_variance: 0.000014,
        max_plane_cost: 0.40,
        max_evidence_cost: 0.48,
        max_depth_error: 0.011,
        max_back_proj_px: 1.50,
        min_normal_cos: 0.60,
        min_support: 3,
        strict_2view_cost: 0.30,
        fine_sources: 3,
        init_steps_l0: 9,
        filter_cost_cap: 0.48,
        max_sem_mult: 2.5,
        max_spread_mult: 8.5,
        specimen: true,
    };
}

struct HullBounds {
    inv_min: Vec<f32>,
    inv_max: Vec<f32>,
    front_normal: Vec<F3>,
    /// True when the near bound is a surface estimate. Otherwise the bounds
    /// only enclose a volume and the search starts from the view's seed depth.
    on_surface: bool,
}

type F3 = [f32; 3];

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Texel {
    // Keep the four channels interpolated together in adjacent lanes.
    y: f32,
    gx: f32,
    gy: f32,
    c1: f32,
    c2: f32,
}

struct Level {
    width: usize,
    height: usize,
    focal: f32,
    cx: f32,
    cy: f32,
    tex: Vec<Texel>,
    valid: Vec<u8>,
    bilinear: Vec<u8>,
    edge_dist: Vec<u8>,
    unmasked_full: bool,
    // True only when every stored chroma component is exactly zero.
    achromatic: bool,
}

struct ProjCam {
    r: [f32; 9],
    t: [f32; 3],
    center: [f32; 3],
    focal: f32,
    cx: f32,
    cy: f32,
    w: i32,
    h: i32,
}

struct View<'a> {
    pose: &'a CameraPose,
    img: std::sync::Arc<Img>,
    levels: [Level; LEVELS],
    center: V3,
    inverse: [f64; 9],
    fine_cam: ProjCam,
}

impl<'a> View<'a> {
    fn new(pose: &'a CameraPose, img: std::sync::Arc<Img>, levels: [Level; LEVELS]) -> Self {
        let center = pose.center();
        let fine = &levels[LEVELS - 1];
        let fine_cam = ProjCam {
            r: pose.r_w2c.map(|v| v as f32),
            t: pose.t_w2c.map(|v| v as f32),
            center: center.map(|v| v as f32),
            focal: fine.focal,
            cx: fine.cx,
            cy: fine.cy,
            w: fine.width as i32,
            h: fine.height as i32,
        };
        Self { pose, img, levels, center, inverse: tr3(&pose.r_w2c), fine_cam }
    }
}

impl ProjCam {
    #[inline(always)]
    fn project_fine(&self, p: [f32; 3]) -> Option<(i32, i32, f32)> {
        let cz = self.r[6] * p[0] + self.r[7] * p[1] + self.r[8] * p[2] + self.t[2];
        if cz <= 1e-4 {
            return None;
        }
        let cx = self.r[0] * p[0] + self.r[1] * p[1] + self.r[2] * p[2] + self.t[0];
        let cy = self.r[3] * p[0] + self.r[4] * p[1] + self.r[5] * p[2] + self.t[1];
        let sc = self.focal / cz;
        let ux = (self.cx + sc * cx).round() as i32;
        let vy = (self.cy + sc * cy).round() as i32;
        if ux < 1 || vy < 1 || ux + 1 >= self.w || vy + 1 >= self.h {
            return None;
        }
        Some((ux, vy, cz))
    }
}

struct Source {
    index: usize,
    rotation: [f32; 9],
    inverse: [f32; 9],
    translation: F3,
}

impl Source {
    #[inline(always)]
    fn to_source_with_rot(&self, ray: F3, inverse_depth: f32) -> (F3, F3) {
        let rotated = rotate(&self.rotation, ray);
        let q = [
            rotated[0] + self.translation[0] * inverse_depth,
            rotated[1] + self.translation[1] * inverse_depth,
            rotated[2] + self.translation[2] * inverse_depth,
        ];
        (rotated, q)
    }

    #[inline(always)]
    fn to_source(&self, ray: F3, inverse_depth: f32) -> F3 {
        self.to_source_with_rot(ray, inverse_depth).1
    }
}

#[derive(Clone, Copy)]
struct Plane {
    inverse_depth: f32,
    normal: F3,
    cost: f32,
}

impl Plane {
    const INVALID: Self = Self { inverse_depth: 0.0, normal: [0.0, 0.0, 1.0], cost: MAX_COST };

    #[inline(always)]
    fn at(self, from: F3, to: F3) -> f32 {
        let denom = dot32(self.normal, from);
        if denom < 0.15 {
            return 0.0;
        }
        self.inverse_depth * dot32(self.normal, to) / denom
    }
}

#[inline(always)]
fn dot32(a: F3, b: F3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn unit32(v: F3) -> F3 {
    let n = dot32(v, v).sqrt().max(1e-12);
    [v[0] / n, v[1] / n, v[2] / n]
}

#[inline(always)]
fn normal_cos(a: F3, b: F3) -> f32 {
    dot32(a, b) / (dot32(a, a) * dot32(b, b)).sqrt().max(1e-12)
}

#[inline(always)]
fn rotate(m: &[f32; 9], v: F3) -> F3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut v = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                v |= u64::from(b) << (i * 8);
            }
            self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
        }
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

fn world_point(view: &View<'_>, ray: F3, depth: f64) -> V3 {
    let delta = mv3(&view.inverse, &ray.map(|r| f64::from(r) * depth));
    std::array::from_fn(|k| view.center[k] + delta[k])
}
