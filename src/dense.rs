use crate::auto_types::{
    CameraPose, DenseCloud, DensePoint, IngestedPacket, MaskImage, SparseModel, VisualHull,
};
use crate::geom::{dot, mul3, mv3, norm, row, sub, tr3, unit, Rng, V3};
use crate::image::{load, Img};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::hash::{BuildHasherDefault, Hasher};

const LEVELS: usize = 3;
const MAX_SOURCES: usize = 8;
const MAX_SPECIMEN_VIEWS: usize = 84;
const MAX_COST: f32 = 2.0;
const INV_SQRT3: f32 = 0.57735027;
const INV_SQRT2: f32 = 0.70710678;
const INV_SQRT6: f32 = 0.40824829;

#[derive(Default)]
struct FxHasher(u64);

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
}

const PATCH: [(i32, i32); 13] = [
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
];

type F3 = [f32; 3];

#[derive(Clone, Copy, Default)]
struct Texel {
    y: f32,
    c1: f32,
    c2: f32,
    gx: f32,
    gy: f32,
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
}

fn image_bounds(img: &Img, mask: Option<&MaskImage>, pose: &CameraPose) -> Option<[f64; 4]> {
    let Some(mask) = mask else {
        return Some([0.0, 0.0, (img.w - 1) as f64, (img.h - 1) as f64]);
    };
    let (mut left, mut top, mut right, mut bottom) = (img.w, img.h, 0, 0);
    for (y, line) in mask
        .foreground
        .chunks_exact(mask.width as usize)
        .enumerate()
    {
        if let Some(x) = line.iter().position(|&m| m != 0) {
            left = left.min(x);
            top = top.min(y);
            right = right.max(line.iter().rposition(|&m| m != 0).unwrap());
            bottom = y;
        }
    }
    if left > right || top > bottom {
        return None;
    }
    let lens = [
        pose.focal, pose.cx, pose.cy, pose.k1, pose.k2, pose.p1, pose.p2,
    ];
    let aspect = if pose.focal > 0.0 { pose.fy() / pose.focal } else { 1.0 };
    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for i in 0..=32 {
        let x = left as f64 + (right - left) as f64 * i as f64 / 32.0;
        let y = top as f64 + (bottom - top) as f64 * i as f64 / 32.0;
        for p in [
            [x, top as f64],
            [x, bottom as f64],
            [left as f64, y],
            [right as f64, y],
        ] {
            let [u, v] = crate::ba::undistort_aspect(&lens, aspect, p);
            let u = u * pose.focal + pose.cx;
            let v = v * pose.focal + pose.cy;
            bounds[0] = bounds[0].min(u);
            bounds[1] = bounds[1].min(v);
            bounds[2] = bounds[2].max(u);
            bounds[3] = bounds[3].max(v);
        }
    }
    let margin = 2.0 + 0.01 * (bounds[2] - bounds[0]).max(bounds[3] - bounds[1]);
    Some([
        (bounds[0] - margin).floor(),
        (bounds[1] - margin).floor(),
        (bounds[2] + margin).ceil(),
        (bounds[3] + margin).ceil(),
    ])
}

#[inline]
fn sample_img_rgb(img: &Img, x: f64, y: f64) -> [f32; 3] {
    let x = x.clamp(0.0, (img.w - 1) as f64);
    let y = y.clamp(0.0, (img.h - 1) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(img.w - 1);
    let y1 = (y0 + 1).min(img.h - 1);
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let i00 = (y0 * img.w + x0) * 3;
    let i10 = (y0 * img.w + x1) * 3;
    let i01 = (y1 * img.w + x0) * 3;
    let i11 = (y1 * img.w + x1) * 3;
    let px = &img.px;
    let inv255 = 1.0_f32 / 255.0_f32;
    [
        (w00 * px[i00] as f32
            + w10 * px[i10] as f32
            + w01 * px[i01] as f32
            + w11 * px[i11] as f32)
            * inv255,
        (w00 * px[i00 + 1] as f32
            + w10 * px[i10 + 1] as f32
            + w01 * px[i01 + 1] as f32
            + w11 * px[i11 + 1] as f32)
            * inv255,
        (w00 * px[i00 + 2] as f32
            + w10 * px[i10 + 2] as f32
            + w01 * px[i01 + 2] as f32
            + w11 * px[i11 + 2] as f32)
            * inv255,
    ]
}

#[inline(always)]
fn rgb_to_ortho(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    (
        (r + g + b) * INV_SQRT3,
        (r - b) * INV_SQRT2,
        (r - 2.0 * g + b) * INV_SQRT6,
    )
}

impl Level {
    fn new(
        img: &Img,
        mask: Option<&MaskImage>,
        pose: &CameraPose,
        [left, top, right, bottom]: [f64; 4],
        limit: usize,
        allow_coarse_fg_preserve: bool,
    ) -> Self {
        let shrink = ((right - left).max(bottom - top) / (limit - 1) as f64).max(1.0);
        let width = ((right - left) / shrink).floor() as usize + 1;
        let height = ((bottom - top) / shrink).floor() as usize + 1;
        let n = width * height;
        let mut tex = vec![Texel::default(); n];
        let mut valid = vec![0u8; n];
        let use_aa = shrink > 1.05;
        let blur = (shrink - 1.0) * 0.35;
        let fy = pose.fy();
        let taps: [(f64, f64, f32); 9] = [
            (-blur, -blur, 1.0),
            (0.0, -blur, 2.0),
            (blur, -blur, 1.0),
            (-blur, 0.0, 2.0),
            (0.0, 0.0, 4.0),
            (blur, 0.0, 2.0),
            (-blur, blur, 1.0),
            (0.0, blur, 2.0),
            (blur, blur, 1.0),
        ];
        for y in 0..height {
            let v = (top + y as f64 * shrink - pose.cy) / pose.focal;
            for x in 0..width {
                let u = (left + x as f64 * shrink - pose.cx) / pose.focal;
                let [a, b] = pose.distort_normalized(u, v);
                let px = pose.cx + pose.focal * a;
                let py = pose.cy + fy * b;
                if px < 0.0 || py < 0.0 || px >= img.w as f64 || py >= img.h as f64 {
                    continue;
                }
                let center_fg =
                    mask.is_none_or(|m| m.is_foreground(px.round() as i64, py.round() as i64));
                let idx = y * width + x;
                if !use_aa {
                    if !center_fg {
                        continue;
                    }
                    let rgb = sample_img_rgb(img, px, py);
                    let (oy, c1, c2) = rgb_to_ortho(rgb[0], rgb[1], rgb[2]);
                    tex[idx] = Texel {
                        y: oy,
                        c1,
                        c2,
                        gx: 0.0,
                        gy: 0.0,
                    };
                    valid[idx] = 1;
                } else if center_fg || (allow_coarse_fg_preserve && shrink > 1.5 && mask.is_some())
                {
                    let mut acc = [0.0_f32; 3];
                    let mut w_sum = 0.0_f32;
                    let mut fg_hits = 0usize;
                    for &(dx, dy, wt) in &taps {
                        let sx = px + dx;
                        let sy = py + dy;
                        if sx < 0.0 || sy < 0.0 || sx >= img.w as f64 || sy >= img.h as f64 {
                            continue;
                        }
                        if mask
                            .is_some_and(|m| !m.is_foreground(sx.round() as i64, sy.round() as i64))
                        {
                            continue;
                        }
                        let rgb = sample_img_rgb(img, sx, sy);
                        acc[0] += wt * rgb[0];
                        acc[1] += wt * rgb[1];
                        acc[2] += wt * rgb[2];
                        w_sum += wt;
                        fg_hits += 1;
                    }
                    if w_sum > 0.0 && (center_fg || fg_hits >= 3) {
                        let inv_w = 1.0 / w_sum;
                        let (oy, c1, c2) =
                            rgb_to_ortho(acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w);
                        tex[idx] = Texel {
                            y: oy,
                            c1,
                            c2,
                            gx: 0.0,
                            gy: 0.0,
                        };
                        valid[idx] = 1;
                    }
                }
            }
        }
        let g_scale = 0.125 * INV_SQRT3;
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let i = row + x;
                if valid[i] == 0 {
                    continue;
                }
                let inner = x > 0
                    && y > 0
                    && x + 1 < width
                    && y + 1 < height
                    && valid[i - width - 1] != 0
                    && valid[i - width] != 0
                    && valid[i - width + 1] != 0
                    && valid[i - 1] != 0
                    && valid[i + 1] != 0
                    && valid[i + width - 1] != 0
                    && valid[i + width] != 0
                    && valid[i + width + 1] != 0;
                if inner {
                    let nw = tex[i - width - 1].y;
                    let nn = tex[i - width].y;
                    let ne = tex[i - width + 1].y;
                    let ww = tex[i - 1].y;
                    let ee = tex[i + 1].y;
                    let sw = tex[i + width - 1].y;
                    let ss = tex[i + width].y;
                    let se = tex[i + width + 1].y;
                    tex[i].gx = ((ne + 2.0 * ee + se) - (nw + 2.0 * ww + sw)) * g_scale;
                    tex[i].gy = ((sw + 2.0 * ss + se) - (nw + 2.0 * nn + ne)) * g_scale;
                } else {
                    let yc = tex[i].y;
                    let has_l = x > 0 && valid[i - 1] != 0;
                    let has_r = x + 1 < width && valid[i + 1] != 0;
                    tex[i].gx = INV_SQRT3
                        * match (has_l, has_r) {
                            (true, true) => 0.5 * (tex[i + 1].y - tex[i - 1].y),
                            (true, false) => yc - tex[i - 1].y,
                            (false, true) => tex[i + 1].y - yc,
                            (false, false) => 0.0,
                        };
                    let has_u = y > 0 && valid[i - width] != 0;
                    let has_d = y + 1 < height && valid[i + width] != 0;
                    tex[i].gy = INV_SQRT3
                        * match (has_u, has_d) {
                            (true, true) => 0.5 * (tex[i + width].y - tex[i - width].y),
                            (true, false) => yc - tex[i - width].y,
                            (false, true) => tex[i + width].y - yc,
                            (false, false) => 0.0,
                        };
                }
            }
        }
        let mut bilinear = vec![0u8; n];
        let mut all_bi = width > 1 && height > 1;
        if width > 1 && height > 1 {
            for y in 0..height - 1 {
                let row = y * width;
                for x in 0..width - 1 {
                    let i = row + x;
                    let c = valid[i] + valid[i + 1] + valid[i + width] + valid[i + width + 1];
                    bilinear[i] = if c == 4 {
                        2
                    } else if c >= 2 {
                        all_bi = false;
                        1
                    } else {
                        all_bi = false;
                        0
                    };
                }
            }
        }
        let mut edge_dist = vec![0u8; n];
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let i = row + x;
                if valid[i] == 0 {
                    continue;
                }
                if x == 0 || y == 0 || x + 1 == width || y + 1 == height {
                    edge_dist[i] = 1;
                } else {
                    let d = edge_dist[i - 1].min(edge_dist[i - width]);
                    edge_dist[i] = d.saturating_add(1);
                }
            }
        }
        for y in (0..height).rev() {
            let row = y * width;
            for x in (0..width).rev() {
                let i = row + x;
                if edge_dist[i] == 0 {
                    continue;
                }
                if x + 1 < width && y + 1 < height {
                    let d = edge_dist[i + 1]
                        .min(edge_dist[i + width])
                        .saturating_add(1);
                    if d < edge_dist[i] {
                        edge_dist[i] = d;
                    }
                }
            }
        }
        Self {
            width,
            height,
            focal: (pose.focal / shrink) as f32,
            cx: ((pose.cx - left) / shrink) as f32,
            cy: ((pose.cy - top) / shrink) as f32,
            tex,
            valid,
            bilinear,
            edge_dist,
            unmasked_full: mask.is_none() && all_bi,
        }
    }

    #[inline(always)]
    fn ray(&self, x: f32, y: f32) -> F3 {
        [(x - self.cx) / self.focal, (y - self.cy) / self.focal, 1.0]
    }

    #[inline(always)]
    fn ray_at(&self, i: usize) -> F3 {
        self.ray((i % self.width) as f32, (i / self.width) as f32)
    }

    #[inline(always)]
    fn pixel(&self, ray: F3) -> [f32; 2] {
        let scale = self.focal / ray[2];
        [self.cx + scale * ray[0], self.cy + scale * ray[1]]
    }

    #[inline(always)]
    fn index(&self, u: f32, v: f32) -> Option<usize> {
        if u >= 0.0 && v >= 0.0 && u < self.width as f32 && v < self.height as f32 {
            Some(v as usize * self.width + u as usize)
        } else {
            None
        }
    }

    #[inline(always)]
    fn can_sample(&self, u: f32, v: f32) -> bool {
        if u < 0.0 || v < 0.0 {
            return false;
        }
        let x0 = u as usize;
        let y0 = v as usize;
        if x0 + 1 >= self.width || y0 + 1 >= self.height {
            return false;
        }
        self.bilinear[y0 * self.width + x0] != 0
    }

    #[inline(always)]
    fn sample_texel_fast(&self, u: f32, v: f32) -> Texel {
        let x0 = u as usize;
        let y0 = v as usize;
        let fx = u - x0 as f32;
        let fy = v - y0 as f32;
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        let i = y0 * self.width + x0;
        let j = i + self.width;
        let t00 = self.tex[i];
        let t10 = self.tex[i + 1];
        let t01 = self.tex[j];
        let t11 = self.tex[j + 1];
        Texel {
            y: w00 * t00.y + w10 * t10.y + w01 * t01.y + w11 * t11.y,
            c1: w00 * t00.c1 + w10 * t10.c1 + w01 * t01.c1 + w11 * t11.c1,
            c2: w00 * t00.c2 + w10 * t10.c2 + w01 * t01.c2 + w11 * t11.c2,
            gx: w00 * t00.gx + w10 * t10.gx + w01 * t01.gx + w11 * t11.gx,
            gy: w00 * t00.gy + w10 * t10.gy + w01 * t01.gy + w11 * t11.gy,
        }
    }

    #[inline(always)]
    fn sample_texel(&self, u: f32, v: f32) -> Option<Texel> {
        if u < 0.0 || v < 0.0 {
            return None;
        }
        let x0 = u as usize;
        let y0 = v as usize;
        if x0 + 1 >= self.width || y0 + 1 >= self.height {
            return None;
        }
        let i = y0 * self.width + x0;
        let mode = self.bilinear[i];
        if mode == 0 {
            return None;
        }
        if mode == 2 {
            return Some(self.sample_texel_fast(u, v));
        }
        let fx = u - x0 as f32;
        let fy = v - y0 as f32;
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        let j = i + self.width;
        let mut out = Texel::default();
        let mut ws = 0.0_f32;
        for (idx, w) in [(i, w00), (i + 1, w10), (j, w01), (j + 1, w11)] {
            if self.valid[idx] != 0 {
                let t = self.tex[idx];
                out.y += w * t.y;
                out.c1 += w * t.c1;
                out.c2 += w * t.c2;
                out.gx += w * t.gx;
                out.gy += w * t.gy;
                ws += w;
            }
        }
        if ws < 0.45 {
            return None;
        }
        let inv = 1.0 / ws;
        Some(Texel {
            y: out.y * inv,
            c1: out.c1 * inv,
            c2: out.c2 * inv,
            gx: out.gx * inv,
            gy: out.gy * inv,
        })
    }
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
    img: Img,
    levels: [Level; LEVELS],
    center: V3,
    inverse: [f64; 9],
    fine_cam: ProjCam,
}

impl<'a> View<'a> {
    fn new(pose: &'a CameraPose, img: Img, levels: [Level; LEVELS]) -> Self {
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
        Self {
            pose,
            img,
            levels,
            center,
            inverse: tr3(&pose.r_w2c),
            fine_cam,
        }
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
    const INVALID: Self = Self {
        inverse_depth: 0.0,
        normal: [0.0, 0.0, 1.0],
        cost: MAX_COST,
    };

    #[inline(always)]
    fn at(self, from: F3, to: F3) -> f32 {
        let denom = dot32(self.normal, from);
        if denom < 0.15 {
            return 0.0;
        }
        self.inverse_depth * dot32(self.normal, to) / denom
    }
}

#[derive(Clone, Copy, Default)]
struct Sample {
    dx: f32,
    dy: f32,
    y: f32,
    c1: f32,
    c2: f32,
    gx: f32,
    gy: f32,
    sr: f32,
    weight: f32,
}

struct PatchData {
    samples: [Sample; PATCH.len()],
    count: usize,
    max_r: f32,
    w_sum: f32,
    ay: f32,
    ac1: f32,
    ac2: f32,
    va: f32,
    gaa: f32,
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

fn build_patch(level: &Level, x: usize, y: usize, prefer_dilation: i32) -> PatchData {
    let mut samples = [Sample::default(); PATCH.len()];
    let mut count = 0;
    let center_idx = y * level.width + x;
    let c = level.tex[center_idx];
    let dilation = if prefer_dilation >= 2 && level.edge_dist[center_idx] >= 4 {
        2
    } else {
        1
    };
    let mut w_sum = 0.0_f32;
    let (mut ay, mut ac1, mut ac2, mut aa, mut gaa) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for (dx, dy) in PATCH {
        let u = x as i32 + dx * dilation;
        let v = y as i32 + dy * dilation;
        if u < 0 || v < 0 || u as usize >= level.width || v as usize >= level.height {
            continue;
        }
        let i = v as usize * level.width + u as usize;
        if level.valid[i] == 0 {
            continue;
        }
        let t = level.tex[i];
        let dy_o = t.y - c.y;
        let dc1 = t.c1 - c.c1;
        let dc2 = t.c2 - c.c2;
        let cd2 = dy_o * dy_o + dc1 * dc1 + dc2 * dc2;
        let sr = (dy_o * 11.55).clamp(-1.0, 1.0);
        let sw = 1.0 / (1.0 + (dx * dx + dy * dy) as f32 * 0.14 + cd2 * 12.0);
        w_sum += sw;
        ay += sw * t.y;
        ac1 += sw * t.c1;
        ac2 += sw * t.c2;
        aa += sw * (t.y * t.y + t.c1 * t.c1 + t.c2 * t.c2);
        gaa += sw * (t.gx * t.gx + t.gy * t.gy);
        samples[count] = Sample {
            dx: (dx * dilation) as f32,
            dy: (dy * dilation) as f32,
            y: t.y,
            c1: t.c1,
            c2: t.c2,
            gx: t.gx,
            gy: t.gy,
            sr,
            weight: sw,
        };
        count += 1;
    }
    let va = if w_sum > 0.0 {
        aa - (ay * ay + ac1 * ac1 + ac2 * ac2) / w_sum
    } else {
        0.0
    };
    PatchData {
        samples,
        count,
        max_r: (2 * dilation) as f32,
        w_sum,
        ay,
        ac1,
        ac2,
        va,
        gaa,
    }
}

#[inline(always)]
fn view_geom_weight(rotated_ray: F3, q: F3, n_src: F3) -> f32 {
    let r2 = dot32(rotated_ray, rotated_ray);
    let q2 = dot32(q, q);
    let rq_inv = 1.0 / (r2 * q2).sqrt().max(1e-12);
    let cos_par = (dot32(rotated_ray, q) * rq_inv).clamp(-1.0, 1.0);
    if cos_par <= 0.0 {
        return 0.0;
    }
    let n2 = dot32(n_src, n_src);
    let cos_inc = dot32(n_src, q) / (n2 * q2).sqrt().max(1e-12);
    if cos_inc <= 0.12 {
        return 0.0;
    }
    let sin_par = (1.0 - cos_par * cos_par).max(0.0).sqrt();
    let w_lo = 0.16 + 0.84 * (sin_par / 0.16).clamp(0.0, 1.0);
    let w_hi = ((0.88 - sin_par) / 0.30).clamp(0.15, 1.0);
    let w_fore = ((cos_inc - 0.12) / 0.38).clamp(0.25, 1.0);
    w_lo * w_hi * w_fore
}

#[inline]
fn photo_cost(
    image: &Level,
    ref_focal: f32,
    source: &Source,
    center: F3,
    plane: Plane,
    plane_scale: f32,
    pd: &PatchData,
    min_variance: f32,
) -> f32 {
    if center[2] <= 0.0 {
        return MAX_COST;
    }
    let inv_z = 1.0 / center[2];
    let sc0 = image.focal * inv_z;
    let u0 = image.cx + sc0 * center[0];
    let v0 = image.cy + sc0 * center[1];
    let scale_x = plane.normal[0] * plane_scale;
    let scale_y = plane.normal[1] * plane_scale;
    let dx0 = source.rotation[0] + source.translation[0] * scale_x;
    let dx1 = source.rotation[3] + source.translation[1] * scale_x;
    let dx2 = source.rotation[6] + source.translation[2] * scale_x;
    let dy0 = source.rotation[1] + source.translation[0] * scale_y;
    let dy1 = source.rotation[4] + source.translation[1] * scale_y;
    let dy2 = source.rotation[7] + source.translation[2] * scale_y;
    let jf = (sc0 * inv_z) / ref_focal;
    let j00 = jf * (dx0 * center[2] - center[0] * dx2);
    let j10 = jf * (dx1 * center[2] - center[1] * dx2);
    let j01 = jf * (dy0 * center[2] - center[0] * dy2);
    let j11 = jf * (dy1 * center[2] - center[1] * dy2);
    let det_j = (j00 * j11 - j01 * j10).abs();
    if !(0.06..=16.0).contains(&det_j) {
        return MAX_COST;
    }
    let du_max = pd.max_r * (j00.abs() + j01.abs());
    let dv_max = pd.max_r * (j10.abs() + j11.abs());
    let fast_box = u0 - du_max >= 0.0
        && v0 - dv_max >= 0.0
        && u0 + du_max < (image.width - 1) as f32
        && v0 + dv_max < (image.height - 1) as f32;
    let can_fast = fast_box
        && (image.unmasked_full || {
            let l1_reach = pd.max_r * (j00.abs() + j10.abs()).max(j01.abs() + j11.abs());
            let need = l1_reach.ceil() as usize + 2;
            let ci = (v0 as usize) * image.width + (u0 as usize);
            usize::from(image.edge_dist[ci]) >= need
        });
    let patch = &pd.samples[..pd.count];
    if can_fast {
        let t0 = image.sample_texel_fast(u0, v0);
        let s0 = patch[0];
        let w0 = s0.weight;
        let mut by = w0 * t0.y;
        let mut bc1 = w0 * t0.c1;
        let mut bc2 = w0 * t0.c2;
        let mut bb = w0 * (t0.y * t0.y + t0.c1 * t0.c1 + t0.c2 * t0.c2);
        let mut ab = w0 * (s0.y * t0.y + s0.c1 * t0.c1 + s0.c2 * t0.c2);
        let gsx0 = j00 * t0.gx + j10 * t0.gy;
        let gsy0 = j01 * t0.gx + j11 * t0.gy;
        let mut gbb = w0 * (gsx0 * gsx0 + gsy0 * gsy0);
        let mut gab = w0 * (s0.gx * gsx0 + s0.gy * gsy0);
        let mut census_acc = 0.0_f32;
        for sample in &patch[1..] {
            let u = u0 + j00 * sample.dx + j01 * sample.dy;
            let v = v0 + j10 * sample.dx + j11 * sample.dy;
            let t = image.sample_texel_fast(u, v);
            let sw = sample.weight;
            by += sw * t.y;
            bc1 += sw * t.c1;
            bc2 += sw * t.c2;
            bb += sw * (t.y * t.y + t.c1 * t.c1 + t.c2 * t.c2);
            ab += sw * (sample.y * t.y + sample.c1 * t.c1 + sample.c2 * t.c2);
            let gsx = j00 * t.gx + j10 * t.gy;
            let gsy = j01 * t.gx + j11 * t.gy;
            gbb += sw * (gsx * gsx + gsy * gsy);
            gab += sw * (sample.gx * gsx + sample.gy * gsy);
            let ss = ((t.y - t0.y) * 11.55).clamp(-1.0, 1.0);
            let dc = sample.sr - ss;
            census_acc += sw * dc * dc;
        }
        let inv_w = 1.0 / pd.w_sum;
        let vb = bb - (by * by + bc1 * bc1 + bc2 * bc2) * inv_w;
        if vb < 3.0 * min_variance * pd.w_sum {
            return MAX_COST;
        }
        let zncc = ((ab - (pd.ay * by + pd.ac1 * bc1 + pd.ac2 * bc2) * inv_w)
            / (pd.va * vb).sqrt())
        .clamp(-1.0, 1.0);
        let zncc_cost = 1.0 - zncc;
        let grad_denom = (pd.gaa * gbb).sqrt();
        let grad_raw = if grad_denom > 1e-8 {
            1.0 - (gab / grad_denom).clamp(-1.0, 1.0)
        } else {
            zncc_cost
        };
        let g_conf = grad_denom / (grad_denom + 0.0003 * pd.w_sum);
        let grad_cost = g_conf * grad_raw + (1.0 - g_conf) * zncc_cost;
        let census_cost = (0.5 * census_acc * inv_w).clamp(0.0, 2.0);
        return 0.66 * zncc_cost + 0.22 * grad_cost + 0.12 * census_cost;
    }
    let Some(t0) = image.sample_texel(u0, v0) else {
        return MAX_COST;
    };
    let s0 = patch[0];
    let mut w = s0.weight;
    let mut ay = w * s0.y;
    let mut ac1 = w * s0.c1;
    let mut ac2 = w * s0.c2;
    let mut by = w * t0.y;
    let mut bc1 = w * t0.c1;
    let mut bc2 = w * t0.c2;
    let mut aa = w * (s0.y * s0.y + s0.c1 * s0.c1 + s0.c2 * s0.c2);
    let mut bb = w * (t0.y * t0.y + t0.c1 * t0.c1 + t0.c2 * t0.c2);
    let mut ab = w * (s0.y * t0.y + s0.c1 * t0.c1 + s0.c2 * t0.c2);
    let gsx0 = j00 * t0.gx + j10 * t0.gy;
    let gsy0 = j01 * t0.gx + j11 * t0.gy;
    let mut gaa = w * (s0.gx * s0.gx + s0.gy * s0.gy);
    let mut gbb = w * (gsx0 * gsx0 + gsy0 * gsy0);
    let mut gab = w * (s0.gx * gsx0 + s0.gy * gsy0);
    let mut census_acc = 0.0_f32;
    let mut support = 1usize;
    for sample in &patch[1..] {
        let u = u0 + j00 * sample.dx + j01 * sample.dy;
        let v = v0 + j10 * sample.dx + j11 * sample.dy;
        let Some(t) = image.sample_texel(u, v) else {
            continue;
        };
        let sw = sample.weight;
        w += sw;
        ay += sw * sample.y;
        ac1 += sw * sample.c1;
        ac2 += sw * sample.c2;
        by += sw * t.y;
        bc1 += sw * t.c1;
        bc2 += sw * t.c2;
        aa += sw * (sample.y * sample.y + sample.c1 * sample.c1 + sample.c2 * sample.c2);
        bb += sw * (t.y * t.y + t.c1 * t.c1 + t.c2 * t.c2);
        ab += sw * (sample.y * t.y + sample.c1 * t.c1 + sample.c2 * t.c2);
        let gsx = j00 * t.gx + j10 * t.gy;
        let gsy = j01 * t.gx + j11 * t.gy;
        gaa += sw * (sample.gx * sample.gx + sample.gy * sample.gy);
        gbb += sw * (gsx * gsx + gsy * gsy);
        gab += sw * (sample.gx * gsx + sample.gy * gsy);
        let ss = ((t.y - t0.y) * 11.55).clamp(-1.0, 1.0);
        let dc = sample.sr - ss;
        census_acc += sw * dc * dc;
        support += 1;
    }
    let min_sup = if patch.len() < 10 { 5 } else { 7 };
    if support < min_sup || support * 3 < patch.len() * 2 {
        return MAX_COST;
    }
    let inv_w = 1.0 / w;
    let va = aa - (ay * ay + ac1 * ac1 + ac2 * ac2) * inv_w;
    let vb = bb - (by * by + bc1 * bc1 + bc2 * bc2) * inv_w;
    if va.min(vb) < 3.0 * min_variance * w {
        return MAX_COST;
    }
    let zncc =
        ((ab - (ay * by + ac1 * bc1 + ac2 * bc2) * inv_w) / (va * vb).sqrt()).clamp(-1.0, 1.0);
    let zncc_cost = 1.0 - zncc;
    let grad_denom = (gaa * gbb).sqrt();
    let grad_raw = if grad_denom > 1e-8 {
        1.0 - (gab / grad_denom).clamp(-1.0, 1.0)
    } else {
        zncc_cost
    };
    let g_conf = grad_denom / (grad_denom + 0.0003 * w);
    let grad_cost = g_conf * grad_raw + (1.0 - g_conf) * zncc_cost;
    let census_cost = (0.5 * census_acc * inv_w).clamp(0.0, 2.0);
    0.66 * zncc_cost
        + 0.22 * grad_cost
        + 0.12 * census_cost
        + 0.14 * (1.0 - support as f32 / patch.len() as f32)
}

struct Evidence {
    inverse_depth: f32,
    source_ray: F3,
    normal: F3,
    cost: f32,
    depth_error: f32,
}

#[inline]
fn evidence(
    level: &Level,
    map: &[Plane],
    q: F3,
    inverse_depth: f32,
    max_cost: f32,
) -> Option<Evidence> {
    if q[2] <= 0.0 {
        return None;
    }
    let [u, v] = level.pixel(q);
    let at = level.index(u.round(), v.round())?;
    let observed = map[at];
    if observed.cost > max_cost {
        return None;
    }
    let source_ray = level.ray(u, v);
    let depth = observed.at(level.ray_at(at), source_ray);
    if depth <= 0.0 {
        return None;
    }
    Some(Evidence {
        inverse_depth: depth,
        source_ray,
        normal: observed.normal,
        cost: observed.cost,
        depth_error: ((inverse_depth / q[2]) / depth - 1.0).abs(),
    })
}

fn evidence_subpixel(
    level: &Level,
    map: &[Plane],
    q: F3,
    inverse_depth: f32,
    max_cost: f32,
    max_depth_error: f32,
) -> Option<(Evidence, usize)> {
    if q[2] <= 0.0 {
        return None;
    }
    let [u, v] = level.pixel(q);
    if u < 0.0 || v < 0.0 || u > (level.width - 1) as f32 || v > (level.height - 1) as f32 {
        return None;
    }
    let x0 = u.floor() as usize;
    let y0 = v.floor() as usize;
    let x1 = (x0 + 1).min(level.width - 1);
    let y1 = (y0 + 1).min(level.height - 1);
    let fx = u - x0 as f32;
    let fy = v - y0 as f32;
    let source_ray = level.ray(u, v);
    let expected = inverse_depth / q[2];
    let corners = [
        (y0 * level.width + x0, (1.0 - fx) * (1.0 - fy)),
        (y0 * level.width + x1, fx * (1.0 - fy)),
        (y1 * level.width + x0, (1.0 - fx) * fy),
        (y1 * level.width + x1, fx * fy),
    ];
    let mut w_sum = 0.0_f32;
    let mut d_sum = 0.0_f32;
    let mut c_sum = 0.0_f32;
    let mut n_sum = [0.0_f32; 3];
    for (idx, bw) in corners {
        if bw <= 1e-4 {
            continue;
        }
        let obs = map[idx];
        if obs.cost > max_cost {
            continue;
        }
        let d = obs.at(level.ray_at(idx), source_ray);
        if d <= 0.0 {
            continue;
        }
        let err = (expected / d - 1.0).abs();
        if err >= max_depth_error {
            continue;
        }
        let n_u = unit32(obs.normal);
        let wt = bw / (obs.cost + 0.05);
        w_sum += wt;
        d_sum += wt * d;
        c_sum += wt * obs.cost;
        n_sum[0] += wt * n_u[0];
        n_sum[1] += wt * n_u[1];
        n_sum[2] += wt * n_u[2];
    }
    if w_sum <= 0.0 {
        return None;
    }
    let depth = d_sum / w_sum;
    let n_u = unit32(n_sum);
    let normal = if n_u[2] > 0.15 {
        [
            (n_u[0] / n_u[2]).clamp(-2.5, 2.5),
            (n_u[1] / n_u[2]).clamp(-2.5, 2.5),
            1.0,
        ]
    } else {
        [0.0, 0.0, 1.0]
    };
    let nearest = (v.round() as usize).min(level.height - 1) * level.width
        + (u.round() as usize).min(level.width - 1);
    Some((
        Evidence {
            inverse_depth: depth,
            source_ray,
            normal,
            cost: c_sum / w_sum,
            depth_error: (expected / depth - 1.0).abs(),
        },
        nearest,
    ))
}

#[inline]
fn back_projection(reference: &Level, source: &Source, observed: &Evidence, x: f32, y: f32) -> f32 {
    let shifted = [
        observed.source_ray[0] - source.translation[0] * observed.inverse_depth,
        observed.source_ray[1] - source.translation[1] * observed.inverse_depth,
        observed.source_ray[2] - source.translation[2] * observed.inverse_depth,
    ];
    let back = rotate(&source.inverse, shifted);
    if back[2] <= 0.0 {
        return f32::INFINITY;
    }
    let [bx, by] = reference.pixel(back);
    (bx - x).hypot(by - y)
}

struct Matcher<'a, 'b> {
    views: &'a [View<'b>],
    sources: &'a [Source],
    reference: &'a Level,
    level: usize,
    prior: Option<(&'a [Vec<Plane>], usize)>,
    gc_weight: f32,
    config: MvsConfig,
}

struct Pixel<'a> {
    x: usize,
    y: usize,
    ray: F3,
    patch: &'a PatchData,
    sources: &'a [usize],
}

impl Matcher<'_, '_> {
    fn select(&self, ray: F3, seed: Plane) -> ([usize; MAX_SOURCES], usize) {
        let mut ranked = [(f32::INFINITY, 0usize); MAX_SOURCES];
        let count = self.sources.len();
        for (i, source) in self.sources.iter().enumerate() {
            let (rot_ray, q) = source.to_source_with_rot(ray, seed.inverse_depth);
            let image = &self.views[source.index].levels[self.level];
            let [u, v] = image.pixel(q);
            let valid = q[2] > 0.0 && image.can_sample(u, v);
            let mut cost = if valid { 0.45 } else { 1.5 };
            if valid {
                let n_src = rotate(&source.rotation, seed.normal);
                let gw = view_geom_weight(rot_ray, q, n_src);
                if gw <= 0.0 {
                    cost = 1.25;
                } else {
                    cost = 0.55 - 0.35 * gw;
                    if let Some((prior, p_level)) = self.prior {
                        let p_img = &self.views[source.index].levels[p_level];
                        if let Some(found) = evidence(
                            p_img,
                            &prior[source.index],
                            q,
                            seed.inverse_depth,
                            self.config.max_evidence_cost,
                        ) {
                            cost = (found.depth_error * 9.0).min(0.65)
                                + 0.22 * found.cost
                                + 0.18 * (1.0 - gw);
                        }
                    }
                }
            }
            ranked[i] = (cost, i);
        }
        ranked[..count].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let used = if self.level == 0 {
            count.min(4)
        } else {
            count.min(self.config.fine_sources)
        };
        (ranked.map(|(_, i)| i), used)
    }

    fn score(&self, plane: Plane, pixel: &Pixel<'_>) -> f32 {
        let denominator = dot32(plane.normal, pixel.ray);
        if denominator < 0.15 {
            return MAX_COST;
        }
        let plane_scale = plane.inverse_depth / denominator;
        let mut best = [(MAX_COST, 0.0_f32); 3];
        for &i in pixel.sources {
            let source = &self.sources[i];
            let image = &self.views[source.index].levels[self.level];
            let (rot_ray, q) = source.to_source_with_rot(pixel.ray, plane.inverse_depth);
            if q[2] <= 0.0 {
                continue;
            }
            let n_src = rotate(&source.rotation, plane.normal);
            let gw = view_geom_weight(rot_ray, q, n_src);
            if gw <= 0.0 {
                continue;
            }
            let mut cost = photo_cost(
                image,
                self.reference.focal,
                source,
                q,
                plane,
                plane_scale,
                pixel.patch,
                self.config.min_variance,
            );
            if cost >= MAX_COST {
                continue;
            }
            if let Some((prior, p_level)) = self.prior {
                let p_img = &self.views[source.index].levels[p_level];
                let gc = if let Some(found) = evidence(
                    p_img,
                    &prior[source.index],
                    q,
                    plane.inverse_depth,
                    self.config.max_evidence_cost,
                ) {
                    let angle = normal_cos(n_src, found.normal);
                    let back = back_projection(
                        self.reference,
                        source,
                        &found,
                        pixel.x as f32,
                        pixel.y as f32,
                    );
                    0.13 * (found.depth_error / 0.014).min(1.0)
                        + 0.07 * (back / 1.8).min(1.0)
                        + 0.05 * (1.0 - angle.clamp(0.0, 1.0))
                } else {
                    0.09
                };
                cost += self.gc_weight * gc;
            }
            if cost < best[2].0 {
                best[2] = (cost, gw);
                if best[2].0 < best[1].0 {
                    best.swap(1, 2);
                }
                if best[1].0 < best[0].0 {
                    best.swap(0, 1);
                }
            }
        }
        if best[0].0 >= MAX_COST {
            return MAX_COST;
        }
        if best[2].0 < MAX_COST {
            let w0 = 0.50 * best[0].1;
            let w1 = 0.33 * best[1].1;
            let w2 = 0.17 * best[2].1;
            (w0 * best[0].0 + w1 * best[1].0 + w2 * best[2].0) / (w0 + w1 + w2)
        } else if best[1].0 < MAX_COST {
            let w0 = 0.62 * best[0].1;
            let w1 = 0.38 * best[1].1;
            (w0 * best[0].0 + w1 * best[1].0) / (w0 + w1) + 0.012
        } else {
            best[0].0 + if self.sources.len() > 1 { 0.10 } else { 0.0 }
        }
    }
}

fn transferred(coarse: &Level, previous: &[Plane], ray: F3) -> [Plane; 4] {
    let [u, v] = coarse.pixel(ray);
    [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(dx, dy)| {
        let Some(i) = coarse.index(u.floor() + dx, v.floor() + dy) else {
            return Plane::INVALID;
        };
        let p = previous[i];
        Plane {
            inverse_depth: p.at(coarse.ray_at(i), ray),
            ..p
        }
    })
}

fn refine_depth_parabola(
    matcher: &Matcher<'_, '_>,
    pixel: &Pixel<'_>,
    range: [f32; 2],
    best: &mut Plane,
    h: f32,
) {
    let d0 = best.inverse_depth;
    let c0 = best.cost;
    let n = best.normal;
    let d_lo = (d0 - h).max(range[0]);
    let d_hi = (d0 + h).min(range[1]);
    let c_lo = if d_lo < d0 - 1e-9 {
        matcher.score(
            Plane {
                inverse_depth: d_lo,
                normal: n,
                cost: MAX_COST,
            },
            pixel,
        )
    } else {
        MAX_COST
    };
    let c_hi = if d_hi > d0 + 1e-9 {
        matcher.score(
            Plane {
                inverse_depth: d_hi,
                normal: n,
                cost: MAX_COST,
            },
            pixel,
        )
    } else {
        MAX_COST
    };
    if c_lo < best.cost {
        best.inverse_depth = d_lo;
        best.cost = c_lo;
    }
    if c_hi < best.cost {
        best.inverse_depth = d_hi;
        best.cost = c_hi;
    }
    if c_lo < MAX_COST && c_hi < MAX_COST && c0 < MAX_COST {
        let denom = c_lo - 2.0 * c0 + c_hi;
        if denom > 1e-5 {
            let shift = (0.5 * (c_lo - c_hi) / denom).clamp(-0.9, 0.9) * h;
            let d_opt = (d0 + shift).clamp(range[0], range[1]);
            if (d_opt - best.inverse_depth).abs() > h * 0.08 {
                let c_opt = matcher.score(
                    Plane {
                        inverse_depth: d_opt,
                        normal: n,
                        cost: MAX_COST,
                    },
                    pixel,
                );
                if c_opt < best.cost {
                    best.inverse_depth = d_opt;
                    best.cost = c_opt;
                }
            }
        }
    }
}

fn solve_level(
    views: &[View<'_>],
    index: usize,
    sources: &[Source],
    level: usize,
    (global_range, global_seed): ([f32; 2], f32),
    previous: Option<&[Vec<Plane>]>,
    bounds: Option<&HullBounds>,
    config: MvsConfig,
) -> Vec<Plane> {
    let image = &views[index].levels[level];
    let matcher = Matcher {
        views,
        sources,
        reference: image,
        level,
        prior: previous
            .filter(|_| level + 1 == LEVELS)
            .map(|p| (p, level - 1)),
        gc_weight: 0.9,
        config,
    };
    let mut rng = Rng::new((index * LEVELS + level + 1) as u64);
    let mut planes = vec![Plane::INVALID; image.valid.len()];
    let mut selected = vec![([0; MAX_SOURCES], 0); image.valid.len()];
    let baseline = sources
        .iter()
        .map(|s| dot32(s.translation, s.translation).sqrt())
        .sum::<f32>()
        / sources.len() as f32;
    let disparity_step = 1.0 / (image.focal * baseline).max(1e-6);
    let sweeps = [4, 2, 1][level];
    let prefer_dilation = if level > 0 && image.width.max(image.height) >= 220 {
        2
    } else {
        1
    };
    for sweep in 0..=sweeps {
        let reverse = sweep % 2 == 0;
        for yi in 0..image.height {
            let y = if reverse { image.height - 1 - yi } else { yi };
            for xi in 0..image.width {
                let x = if reverse { image.width - 1 - xi } else { xi };
                let i = y * image.width + x;
                if image.valid[i] == 0 {
                    continue;
                }
                let (range, seed, front_seed) = if let Some(b) = bounds {
                    let lo = b.inv_min[i];
                    let hi = b.inv_max[i];
                    if !(lo > 0.0 && hi >= lo) {
                        continue;
                    }
                    ([lo, hi], 0.5 * (lo + hi), Some((hi, b.front_normal[i])))
                } else {
                    (global_range, global_seed, None)
                };
                let span = (range[1] - range[0]).max(disparity_step * 0.25);
                let pd = build_patch(image, x, y, prefer_dilation);
                let min_cnt = if image.edge_dist[i] <= 2 { 5 } else { 7 };
                if pd.count < min_cnt || pd.va < 2.2 * config.min_variance * pd.w_sum {
                    continue;
                }
                let ray = image.ray(x as f32, y as f32);
                let mut candidates = [Plane::INVALID; 4];
                if sweep == 0 {
                    if let Some(previous) = previous {
                        candidates =
                            transferred(&views[index].levels[level - 1], &previous[index], ray);
                        candidates.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
                    }
                    let select_seed = if candidates[0].inverse_depth > 0.0 {
                        candidates[0]
                    } else if let Some((hi, n)) = front_seed {
                        Plane {
                            inverse_depth: hi,
                            normal: n,
                            cost: MAX_COST,
                        }
                    } else {
                        Plane {
                            inverse_depth: seed,
                            ..Plane::INVALID
                        }
                    };
                    selected[i] = matcher.select(ray, select_seed);
                }
                let (selected_sources, count_sources) = &selected[i];
                let pixel = Pixel {
                    x,
                    y,
                    ray,
                    patch: &pd,
                    sources: &selected_sources[..*count_sources],
                };
                let mut best = planes[i];
                let mut try_plane = |depth: f32, normal: F3| {
                    if depth >= range[0] && depth <= range[1] {
                        let mut p = Plane {
                            inverse_depth: depth,
                            normal,
                            cost: MAX_COST,
                        };
                        p.cost = matcher.score(p, &pixel);
                        if p.cost < best.cost {
                            best = p;
                        }
                    }
                    best
                };
                if sweep == 0 {
                    let mut current = Plane::INVALID;
                    let mut last = Plane::INVALID;
                    for p in candidates.into_iter().take(if level == 1 { 4 } else { 2 }) {
                        if p.inverse_depth > 0.0
                            && ((p.inverse_depth - last.inverse_depth).abs()
                                > disparity_step * 0.15
                                || normal_cos(p.normal, last.normal) < 0.985)
                        {
                            current = try_plane(p.inverse_depth, p.normal);
                            last = p;
                            if level == 2 && current.cost < 0.12 {
                                break;
                            }
                        }
                    }
                    if current.cost > 0.34 || level == 0 {
                        if let Some((hi, n)) = front_seed {
                            try_plane(hi, n);
                        }
                        try_plane(seed, Plane::INVALID.normal);
                        let steps = if level == 0 { config.init_steps_l0 } else { 2 };
                        for step in 0..steps {
                            let t = (step as f32 + rng.next_f64() as f32) / steps as f32;
                            try_plane(
                                range[0] + (range[1] - range[0]) * t,
                                Plane::INVALID.normal,
                            );
                        }
                    }
                } else {
                    let delta = if reverse { 1.0_f32 } else { -1.0_f32 };
                    let mut current = planes[i];
                    for (u, v) in [(x as f32 + delta, y as f32), (x as f32, y as f32 + delta)] {
                        if let Some(j) = image.index(u, v) {
                            let p = planes[j];
                            if p.inverse_depth <= 0.0 {
                                continue;
                            }
                            let depth = p.at(image.ray(u, v), ray);
                            if (depth - current.inverse_depth).abs() > disparity_step * 0.08
                                || normal_cos(p.normal, current.normal) < 0.99
                            {
                                current = try_plane(depth, p.normal);
                            }
                        }
                    }
                    if current.cost > 0.14 {
                        let far = delta * 4.0;
                        let (fu, fv) = if sweep % 2 == 1 {
                            (x as f32 + far, y as f32)
                        } else {
                            (x as f32, y as f32 + far)
                        };
                        if let Some(j) = image.index(fu, fv) {
                            let p = planes[j];
                            if p.inverse_depth > 0.0 {
                                let depth = p.at(image.ray(fu, fv), ray);
                                if (depth - current.inverse_depth).abs() > disparity_step * 0.10
                                    || normal_cos(p.normal, current.normal) < 0.985
                                {
                                    try_plane(depth, p.normal);
                                }
                            }
                        }
                    }
                    if best.inverse_depth > 0.0 {
                        let radius = if level == 0 {
                            span * 0.38_f32.powi(sweep) + 0.5 * disparity_step
                        } else if level == 1 {
                            disparity_step * 0.65_f32.powi(sweep - 1)
                        } else {
                            disparity_step * 0.55
                        };
                        refine_depth_parabola(&matcher, &pixel, range, &mut best, radius);
                        if level < 2 || best.cost >= 0.07 {
                            let slope = match level {
                                0 => 0.48 * 0.72_f32.powi(sweep - 1),
                                1 => 0.22 * 0.68_f32.powi(sweep - 1),
                                _ => 0.12,
                            };
                            let perturb = |rng: &mut Rng| rng.range(-1.0, 1.0) as f32;
                            let tilted = [
                                (best.normal[0] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                                (best.normal[1] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                                1.0,
                            ];
                            let d_t = if level == 0 {
                                (best.inverse_depth + radius * 0.35 * perturb(&mut rng))
                                    .clamp(range[0], range[1])
                            } else {
                                best.inverse_depth
                            };
                            let c_t = matcher.score(
                                Plane {
                                    inverse_depth: d_t,
                                    normal: tilted,
                                    cost: MAX_COST,
                                },
                                &pixel,
                            );
                            if c_t < best.cost {
                                best.inverse_depth = d_t;
                                best.normal = tilted;
                                best.cost = c_t;
                            }
                        }
                    }
                }
                planes[i] = best;
            }
        }
    }
    planes
}

fn refine_gc_level(
    views: &[View<'_>],
    index: usize,
    sources: &[Source],
    level: usize,
    global_range: [f32; 2],
    pass1_maps: &[Vec<Plane>],
    bounds: Option<&HullBounds>,
    config: MvsConfig,
) -> Vec<Plane> {
    let image = &views[index].levels[level];
    let matcher = Matcher {
        views,
        sources,
        reference: image,
        level,
        prior: Some((pass1_maps, level)),
        gc_weight: 1.0,
        config,
    };
    let mut rng = Rng::new(((index + 17) * 97 + level) as u64);
    let mut planes = pass1_maps[index].clone();
    let baseline = sources
        .iter()
        .map(|s| dot32(s.translation, s.translation).sqrt())
        .sum::<f32>()
        / sources.len() as f32;
    let disparity_step = 1.0 / (image.focal * baseline).max(1e-6);
    let prefer_dilation = if image.width.max(image.height) >= 220 {
        2
    } else {
        1
    };
    for y in (0..image.height).rev() {
        for x in (0..image.width).rev() {
            let i = y * image.width + x;
            if image.valid[i] == 0 {
                continue;
            }
            let range = if let Some(b) = bounds {
                let lo = b.inv_min[i];
                let hi = b.inv_max[i];
                if !(lo > 0.0 && hi >= lo) {
                    continue;
                }
                [lo, hi]
            } else {
                global_range
            };
            let prev = pass1_maps[index][i];
            if prev.inverse_depth <= 0.0 || prev.cost > config.filter_cost_cap + 0.04 {
                continue;
            }
            let pd = build_patch(image, x, y, prefer_dilation);
            let min_cnt = if image.edge_dist[i] <= 2 { 5 } else { 7 };
            if pd.count < min_cnt || pd.va < 2.2 * config.min_variance * pd.w_sum {
                continue;
            }
            let ray = image.ray(x as f32, y as f32);
            let (sel_sources, sel_count) = matcher.select(ray, prev);
            let pixel = Pixel {
                x,
                y,
                ray,
                patch: &pd,
                sources: &sel_sources[..sel_count],
            };
            let mut best = Plane {
                inverse_depth: prev.inverse_depth,
                normal: prev.normal,
                cost: matcher.score(prev, &pixel),
            };
            for (u, v) in [(x as f32 + 1.0, y as f32), (x as f32, y as f32 + 1.0)] {
                if let Some(j) = image.index(u, v) {
                    let p = planes[j];
                    if p.inverse_depth <= 0.0 {
                        continue;
                    }
                    let d = p.at(image.ray(u, v), ray);
                    if d >= range[0]
                        && d <= range[1]
                        && ((d - best.inverse_depth).abs() > disparity_step * 0.07
                            || normal_cos(p.normal, best.normal) < 0.992)
                    {
                        let cand = Plane {
                            inverse_depth: d,
                            normal: p.normal,
                            cost: MAX_COST,
                        };
                        let c = matcher.score(cand, &pixel);
                        if c < best.cost {
                            best = Plane { cost: c, ..cand };
                        }
                    }
                }
            }
            if best.cost < MAX_COST {
                refine_depth_parabola(&matcher, &pixel, range, &mut best, disparity_step * 0.22);
                let ang = (rng.next_f64() * PI) as f32;
                let slope = 0.065_f32;
                let (sa, ca) = (ang.sin(), ang.cos());
                let n0 = best.normal;
                let n_plus = [
                    (n0[0] + slope * ca).clamp(-2.5, 2.5),
                    (n0[1] + slope * sa).clamp(-2.5, 2.5),
                    1.0,
                ];
                let c_plus = matcher.score(
                    Plane {
                        inverse_depth: best.inverse_depth,
                        normal: n_plus,
                        cost: MAX_COST,
                    },
                    &pixel,
                );
                if c_plus < best.cost {
                    best.normal = n_plus;
                    best.cost = c_plus;
                } else if best.cost >= 0.10 {
                    let n_minus = [
                        (n0[0] - slope * ca).clamp(-2.5, 2.5),
                        (n0[1] - slope * sa).clamp(-2.5, 2.5),
                        1.0,
                    ];
                    let c_minus = matcher.score(
                        Plane {
                            inverse_depth: best.inverse_depth,
                            normal: n_minus,
                            cost: MAX_COST,
                        },
                        &pixel,
                    );
                    if c_minus < best.cost {
                        best.normal = n_minus;
                        best.cost = c_minus;
                    } else if c_plus < MAX_COST && c_minus < MAX_COST {
                        let denom = c_minus - 2.0 * best.cost + c_plus;
                        if denom > 1e-4 {
                            let shift =
                                (0.5 * (c_minus - c_plus) / denom).clamp(-0.85, 0.85) * slope;
                            let n_opt = [
                                (n0[0] + shift * ca).clamp(-2.5, 2.5),
                                (n0[1] + shift * sa).clamp(-2.5, 2.5),
                                1.0,
                            ];
                            let c_opt = matcher.score(
                                Plane {
                                    inverse_depth: best.inverse_depth,
                                    normal: n_opt,
                                    cost: MAX_COST,
                                },
                                &pixel,
                            );
                            if c_opt < best.cost {
                                best.normal = n_opt;
                                best.cost = c_opt;
                            }
                        }
                    }
                }
            }
            planes[i] = best;
        }
    }
    planes
}

fn foreground_depth(view: &View<'_>, views: &[View<'_>]) -> Option<f64> {
    let sight = |v: &View<'_>| {
        let level = &v.levels[0];
        let ray = level.ray(
            (level.width - 1) as f32 * 0.5,
            (level.height - 1) as f32 * 0.5,
        );
        mv3(&v.inverse, &ray.map(f64::from))
    };
    let a = sight(view);
    let aa = dot(&a, &a);
    let mut depths = Vec::new();
    for other in views {
        let b = sight(other);
        let bb = dot(&b, &b);
        let ab = dot(&a, &b);
        let determinant = aa * bb - ab * ab;
        if determinant < 0.015 * aa * bb {
            continue;
        }
        let delta = sub(&other.center, &view.center);
        let ad = dot(&a, &delta);
        let bd = dot(&b, &delta);
        let depth = (ad * bb - bd * ab) / determinant;
        let other_depth = (ad * ab - bd * aa) / determinant;
        if depth > 0.0 && other_depth > 0.0 {
            let gap = std::array::from_fn(|k| depth * a[k] - other_depth * b[k] - delta[k]);
            if norm(&gap) < 0.2 * depth.min(other_depth) {
                depths.push(depth);
            }
        }
    }
    depths.sort_unstable_by(f64::total_cmp);
    depths.get(depths.len() / 2).copied()
}

fn depth_range(
    view: &View<'_>,
    views: &[View<'_>],
    model: &SparseModel,
    masked: bool,
) -> Option<([f32; 2], f32)> {
    let pose = view.pose;
    let mut seen = Vec::new();
    let mut visible = Vec::new();
    let level = &view.levels[0];
    for t in &model.tracks {
        let c = pose.to_camera(&t.xyz);
        if !(c[2] > 1e-8 && c[2].is_finite()) {
            continue;
        }
        let [u, v] = level.pixel(c.map(|v| v as f32));
        if !level
            .index(u.round(), v.round())
            .is_some_and(|i| level.valid[i] != 0)
        {
            continue;
        }
        if t.obs.iter().any(|&(i, _)| i == pose.frame_idx) {
            seen.push(c[2]);
        } else {
            visible.push(c[2]);
        }
    }
    if seen.len() < 6 {
        seen.extend(visible);
    }
    seen.sort_unstable_by(f64::total_cmp);
    if !seen.is_empty() {
        let last = seen.len() - 1;
        return Some((
            [
                (1.0 / (1.35 * seen[last * 98 / 100])) as f32,
                (1.0 / (0.7 * seen[last * 2 / 100])) as f32,
            ],
            (1.0 / seen[seen.len() / 2]) as f32,
        ));
    }
    if masked {
        if let Some(depth) = foreground_depth(view, views) {
            let radius = (0.85 * level.width.max(level.height) as f64 / f64::from(level.focal))
                .clamp(0.20, 0.69);
            return Some((
                [
                    (1.0 / (depth * (1.0 + radius))) as f32,
                    (1.0 / (depth * (1.0 - radius))) as f32,
                ],
                (1.0 / depth) as f32,
            ));
        }
    }
    let baseline = views
        .iter()
        .map(|v| norm(&sub(&v.center, &view.center)))
        .filter(|b| *b > 1e-8)
        .min_by(f64::total_cmp)?;
    Some((
        [(0.008 / baseline) as f32, (0.85 / baseline) as f32],
        (0.16 / baseline) as f32,
    ))
}

fn frustum_overlap(view: &View<'_>, other: &View<'_>, z: f64) -> (f64, f64) {
    let level = &view.levels[0];
    let destination = &other.levels[0];
    let mut valid = 0;
    let mut common = 0;
    let mut angles = 0.0;
    for y in 0..7 {
        for x in 0..7 {
            let u = (level.width - 1) * (2 * x + 1) / 14;
            let v = (level.height - 1) * (2 * y + 1) / 14;
            if level.valid[v * level.width + u] == 0 {
                continue;
            }
            valid += 1;
            let target = world_point(view, level.ray(u as f32, v as f32), z);
            let in_camera = other.pose.to_camera(&target);
            if in_camera[2] <= 0.0 {
                continue;
            }
            let [u, v] = destination.pixel(in_camera.map(|p| p as f32));
            if destination
                .index(u.round(), v.round())
                .is_some_and(|i| destination.valid[i] != 0)
            {
                let a = unit(&sub(&target, &view.center));
                let b = unit(&sub(&target, &other.center));
                common += 1;
                angles += dot(&a, &b).clamp(-1.0, 1.0).acos();
            }
        }
    }
    if common > 0 {
        (common as f64 / valid as f64, angles / common as f64)
    } else {
        (0.0, 0.0)
    }
}

fn make_source(views: &[View<'_>], index: usize, j: usize) -> Source {
    let view = &views[index];
    let other = views[j].pose;
    let delta = sub(&view.center, &views[j].center);
    let rotation = mul3(&other.r_w2c, &view.inverse);
    Source {
        index: j,
        rotation: rotation.map(|v| v as f32),
        inverse: tr3(&rotation).map(|v| v as f32),
        translation: mv3(&other.r_w2c, &delta).map(|v| v as f32),
    }
}

fn neighbours(
    views: &[View<'_>],
    index: usize,
    inverse_depth: f32,
    shared: &[Vec<usize>],
) -> Vec<Source> {
    let view = &views[index];
    let z = 1.0 / inverse_depth as f64;
    let forward = row(&view.pose.r_w2c, 2);
    let target = std::array::from_fn(|k| view.center[k] + z * forward[k]);
    let mut candidates = Vec::new();
    for (j, other) in views.iter().enumerate() {
        let delta = sub(&view.center, &other.center);
        let baseline = norm(&delta);
        if index == j || baseline < z * 0.0005 {
            continue;
        }
        let (overlap, mut angle) = frustum_overlap(view, other, z);
        let tracks = shared[index][j];
        if overlap == 0.0 {
            if tracks == 0 {
                continue;
            }
            angle = dot(&forward, &unit(&sub(&target, &other.center)))
                .clamp(-1.0, 1.0)
                .acos();
        }
        let degrees = angle.to_degrees();
        let below = (5.0 - degrees).max(0.0);
        let above = (degrees - 40.0).max(0.0);
        let angle_weight =
            1.0 / (1.0 + 0.05 * (degrees - 13.0).abs() + 0.24 * below + 0.18 * above);
        let merit = angle_weight * (0.08 + overlap).sqrt() * (1.0 + 0.22 * (tracks as f64).ln_1p());
        let rel = mv3(&view.pose.r_w2c, &sub(&other.center, &view.center));
        let az = rel[1].atan2(rel[0]);
        candidates.push((merit, az, j));
    }
    let mut picked: Vec<(f64, usize)> = Vec::new();
    while picked.len() < MAX_SOURCES && !candidates.is_empty() {
        let best_idx = candidates
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                let score = |c: &(f64, f64, usize)| {
                    if picked.is_empty() {
                        return c.0;
                    }
                    let min_sep = picked
                        .iter()
                        .map(|p| {
                            let d = (c.1 - p.0).abs();
                            d.min(2.0 * PI - d)
                        })
                        .fold(PI, f64::min);
                    c.0 * (0.76 + 0.24 * (min_sep / (PI / 3.0)).min(1.0))
                };
                score(a).total_cmp(&score(b)).then(b.2.cmp(&a.2))
            })
            .map(|(idx, _)| idx)
            .unwrap();
        let (_, az, j) = candidates.swap_remove(best_idx);
        picked.push((az, j));
    }
    picked
        .into_iter()
        .map(|(_, j)| make_source(views, index, j))
        .collect()
}

fn specimen_neighbours(views: &[View<'_>], index: usize, hull_center: V3) -> Vec<Source> {
    let view = &views[index];
    let v_dir = unit(&sub(&view.center, &hull_center));
    let z = view.pose.to_camera(&hull_center)[2].max(1e-4);
    let mut candidates = Vec::new();
    for (j, other) in views.iter().enumerate() {
        if index == j {
            continue;
        }
        let delta = sub(&view.center, &other.center);
        let baseline = norm(&delta);
        if baseline < z * 0.02 {
            continue;
        }
        let o_dir = unit(&sub(&other.center, &hull_center));
        let deg = dot(&v_dir, &o_dir).clamp(-1.0, 1.0).acos().to_degrees();
        if !(4.0..=42.0).contains(&deg) {
            continue;
        }
        let (overlap, _) = frustum_overlap(view, other, z);
        if overlap < 0.15 {
            continue;
        }
        let below = (7.0 - deg).max(0.0);
        let above = (deg - 28.0).max(0.0);
        let angle_w = 1.0 / (1.0 + 0.05 * (deg - 14.0).abs() + 0.24 * below + 0.14 * above);
        let merit = angle_w * (0.1 + overlap).sqrt();
        let rel = mv3(&view.pose.r_w2c, &sub(&other.center, &view.center));
        let az = rel[1].atan2(rel[0]);
        candidates.push((merit, az, j));
    }
    let mut picked: Vec<(f64, usize)> = Vec::new();
    while picked.len() < MAX_SOURCES && !candidates.is_empty() {
        let best_idx = candidates
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                let score = |c: &(f64, f64, usize)| {
                    if picked.is_empty() {
                        return c.0;
                    }
                    let min_sep = picked
                        .iter()
                        .map(|p| {
                            let d = (c.1 - p.0).abs();
                            d.min(2.0 * PI - d)
                        })
                        .fold(PI, f64::min);
                    c.0 * (0.55 + 0.45 * (min_sep / (PI / 3.0)).min(1.0))
                };
                score(a).total_cmp(&score(b)).then(b.2.cmp(&a.2))
            })
            .map(|(idx, _)| idx)
            .unwrap();
        let (_, az, j) = candidates.swap_remove(best_idx);
        picked.push((az, j));
    }
    picked
        .into_iter()
        .map(|(_, j)| make_source(views, index, j))
        .collect()
}

fn fusion_peers(views: &[View<'_>], index: usize, hull_center: Option<V3>) -> Vec<Source> {
    let view = &views[index];
    if let Some(hc) = hull_center {
        let v_dir = unit(&sub(&view.center, &hc));
        let mut ranked: Vec<(f64, usize)> = views
            .iter()
            .enumerate()
            .filter_map(|(j, other)| {
                if j == index {
                    return None;
                }
                let o_dir = unit(&sub(&other.center, &hc));
                let deg = dot(&v_dir, &o_dir).clamp(-1.0, 1.0).acos().to_degrees();
                if !(3.0..=56.0).contains(&deg) {
                    return None;
                }
                Some((deg, j))
            })
            .collect();
        ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        ranked
            .into_iter()
            .take(28)
            .map(|(_, j)| make_source(views, index, j))
            .collect()
    } else {
        let v_fwd = row(&view.pose.r_w2c, 2);
        (0..views.len())
            .filter(|&j| {
                j != index
                    && dot(&v_fwd, &row(&views[j].pose.r_w2c, 2)) > 0.25
                    && norm(&sub(&view.center, &views[j].center)) > 1e-7
            })
            .map(|j| make_source(views, index, j))
            .collect()
    }
}

fn shared_tracks(views: &[View<'_>], model: &SparseModel) -> Vec<Vec<usize>> {
    let by_frame: HashMap<_, _> = views
        .iter()
        .enumerate()
        .map(|(i, v)| (v.pose.frame_idx, i))
        .collect();
    let mut counts = vec![vec![0; views.len()]; views.len()];
    for track in &model.tracks {
        let members = track.obs.iter().fold(0u32, |bits, (frame, _)| {
            bits | by_frame.get(frame).map_or(0, |&i| 1 << i)
        });
        let mut remaining = members;
        while remaining != 0 {
            let i = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let mut others = remaining;
            while others != 0 {
                let j = others.trailing_zeros() as usize;
                others &= others - 1;
                counts[i][j] += 1;
                counts[j][i] += 1;
            }
        }
    }
    counts
}

fn filter_depth_map(image: &Level, map: &[Plane], config: MvsConfig) -> Vec<Plane> {
    let cost_cap = config.filter_cost_cap;
    let w = image.width;
    let h = image.height;
    let mut cur = vec![Plane::INVALID; map.len()];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let p = map[i];
            if p.cost > cost_cap || p.inverse_depth <= 0.0 {
                continue;
            }
            let ray = image.ray(x as f32, y as f32);
            let mut local = [0.0_f32; 9];
            let mut l_cnt = 0usize;
            let mut agree = 0usize;
            for v in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                let r_off = v * w;
                for u in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = r_off + u;
                    let q = map[j];
                    if q.cost <= cost_cap && q.inverse_depth > 0.0 {
                        let d = q.at(image.ray(u as f32, v as f32), ray);
                        if d > 0.0 {
                            local[l_cnt] = d;
                            l_cnt += 1;
                            if (d - p.inverse_depth).abs() <= 0.024 * p.inverse_depth
                                && normal_cos(p.normal, q.normal) >= 0.65
                            {
                                agree += 1;
                            }
                        }
                    }
                }
            }
            let min_agree = if image.edge_dist[i] <= 1 { 2 } else { 3 };
            if agree < min_agree {
                continue;
            }
            let (_, med, _) = local[..l_cnt].select_nth_unstable_by(l_cnt / 2, f32::total_cmp);
            let med = *med;
            if (p.inverse_depth - med).abs() > 0.028 * med && agree < 4 {
                continue;
            }
            cur[i] = p;
        }
    }
    let filter_passes = if config.specimen { 2 } else { 3 };
    for _ in 0..filter_passes {
        let mut next = vec![Plane::INVALID; map.len()];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let i = row + x;
                let p = cur[i];
                if p.cost > cost_cap || p.inverse_depth <= 0.0 {
                    continue;
                }
                let ray = image.ray(x as f32, y as f32);
                let ci = image.tex[i];
                let ni = unit32(p.normal);
                let mut w_sum = 0.0_f32;
                let mut d_sum = 0.0_f32;
                let mut n_sum = [0.0_f32; 3];
                let mut c_sum = 0.0_f32;
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                for v in y0..=y1 {
                    let r_off = v * w;
                    let dy = (v as i32 - y as i32) as f32;
                    for u in x0..=x1 {
                        let j = r_off + u;
                        let q = cur[j];
                        if q.cost > cost_cap || q.inverse_depth <= 0.0 {
                            continue;
                        }
                        let d_ji = q.at(image.ray(u as f32, v as f32), ray);
                        if d_ji <= 0.0 {
                            continue;
                        }
                        let rd = (d_ji - p.inverse_depth) / p.inverse_depth;
                        if rd.abs() > 0.014 {
                            continue;
                        }
                        let nq = unit32(q.normal);
                        let nd = dot32(ni, nq);
                        if nd < 0.78 {
                            continue;
                        }
                        let cj = image.tex[j];
                        let cd2 = (ci.y - cj.y).powi(2)
                            + (ci.c1 - cj.c1).powi(2)
                            + (ci.c2 - cj.c2).powi(2);
                        let dx = (u as i32 - x as i32) as f32;
                        let s2 = dx * dx + dy * dy;
                        let nd2 = nd * nd;
                        let arg = s2 * 0.25 + cd2 * 55.0 + (rd / 0.0052).powi(2);
                        let wt = fast_exp_neg(arg) * (nd2 * nd2) / (q.cost + 0.06).powi(2);
                        w_sum += wt;
                        d_sum += wt * d_ji;
                        n_sum[0] += wt * nq[0];
                        n_sum[1] += wt * nq[1];
                        n_sum[2] += wt * nq[2];
                        c_sum += wt * q.cost;
                    }
                }
                if w_sum > 0.0 {
                    let inv_w = 1.0 / w_sum;
                    let d_new = d_sum * inv_w;
                    let na = unit32(n_sum);
                    let n_new = if na[2] > 0.15 {
                        [
                            (na[0] / na[2]).clamp(-2.5, 2.5),
                            (na[1] / na[2]).clamp(-2.5, 2.5),
                            1.0,
                        ]
                    } else {
                        p.normal
                    };
                    next[i] = Plane {
                        inverse_depth: d_new,
                        normal: n_new,
                        cost: p.cost.min(c_sum * inv_w + 0.015),
                    };
                } else {
                    next[i] = p;
                }
            }
        }
        cur = next;
    }
    cur
}

fn center_variance(pose: &CameraPose, direction: &V3) -> f64 {
    dot(direction, &mv3(&pose.cov_center, direction)).max(0.0)
}

fn world_point(view: &View<'_>, ray: F3, depth: f64) -> V3 {
    let delta = mv3(&view.inverse, &ray.map(|r| f64::from(r) * depth));
    std::array::from_fn(|k| view.center[k] + delta[k])
}

fn foreground_visible(xyz: &V3, masks: &[(&CameraPose, &MaskImage)]) -> bool {
    masks.iter().all(|(pose, mask)| {
        pose.project(xyz).is_none_or(|[u, v]| {
            let x = u.round() as i64;
            let y = v.round() as i64;
            x < 0
                || y < 0
                || x >= i64::from(mask.width)
                || y >= i64::from(mask.height)
                || mask.is_foreground(x, y)
        })
    })
}

struct DilatedMask {
    r: [f32; 9],
    t: [f32; 3],
    focal: f32,
    cx: f32,
    cy: f32,
    k1: f32,
    k2: f32,
    p1: f32,
    p2: f32,
    full_w: i32,
    full_h: i32,
    off_x: i32,
    off_y: i32,
    bw: usize,
    bh: usize,
    fg: Vec<u8>,
}

impl DilatedMask {
    fn new(pose: &CameraPose, mask: &MaskImage, radius: usize) -> Self {
        let w = mask.width as usize;
        let h = mask.height as usize;
        let (mut left, mut top, mut right, mut bottom) = (w, h, 0usize, 0usize);
        for (y, line) in mask.foreground.chunks_exact(w).enumerate() {
            if let Some(x) = line.iter().position(|&m| m != 0) {
                left = left.min(x);
                top = top.min(y);
                right = right.max(line.iter().rposition(|&m| m != 0).unwrap());
                bottom = y;
            }
        }
        let (off_x, off_y, bw, bh, fg) = if left <= right && top <= bottom {
            let x0 = left.saturating_sub(radius);
            let y0 = top.saturating_sub(radius);
            let x1 = (right + radius).min(w - 1);
            let y1 = (bottom + radius).min(h - 1);
            let bw = x1 - x0 + 1;
            let bh = y1 - y0 + 1;
            let mut horiz = vec![0u8; bw * bh];
            for y in y0..=y1 {
                let src_row = y * w;
                let dst_row = (y - y0) * bw;
                for x in x0..=x1 {
                    if mask.foreground[src_row + x] != 0 {
                        let lx = x - x0;
                        let lo = lx.saturating_sub(radius);
                        let hi = (lx + radius).min(bw - 1);
                        horiz[dst_row + lo..=dst_row + hi].fill(1);
                    }
                }
            }
            let mut fg = vec![0u8; bw * bh];
            for by in 0..bh {
                let lo = by.saturating_sub(radius);
                let hi = (by + radius).min(bh - 1);
                let dst = &mut fg[by * bw..by * bw + bw];
                for yy in lo..=hi {
                    let src = &horiz[yy * bw..yy * bw + bw];
                    for bx in 0..bw {
                        dst[bx] |= src[bx];
                    }
                }
            }
            (x0 as i32, y0 as i32, bw, bh, fg)
        } else {
            (0, 0, 0, 0, Vec::new())
        };
        Self {
            r: pose.r_w2c.map(|v| v as f32),
            t: pose.t_w2c.map(|v| v as f32),
            focal: pose.focal as f32,
            cx: pose.cx as f32,
            cy: pose.cy as f32,
            k1: pose.k1 as f32,
            k2: pose.k2 as f32,
            p1: pose.p1 as f32,
            p2: pose.p2 as f32,
            full_w: mask.width as i32,
            full_h: mask.height as i32,
            off_x,
            off_y,
            bw,
            bh,
            fg,
        }
    }

    #[inline(always)]
    fn project(&self, p: [f32; 3]) -> Option<[f32; 2]> {
        let cz = self.r[6] * p[0] + self.r[7] * p[1] + self.r[8] * p[2] + self.t[2];
        if !(cz > 1e-6) {
            return None;
        }
        let cx = self.r[0] * p[0] + self.r[1] * p[1] + self.r[2] * p[2] + self.t[0];
        let cy = self.r[3] * p[0] + self.r[4] * p[1] + self.r[5] * p[2] + self.t[1];
        let x = cx / cz;
        let y = cy / cz;
        let r2 = x * x + y * y;
        let rad = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
        let xd = x * rad + 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x);
        let yd = y * rad + self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y;
        Some([self.cx + self.focal * xd, self.cy + self.focal * yd])
    }

    #[inline(always)]
    fn contains(&self, x: i32, y: i32) -> bool {
        let bx = x - self.off_x;
        let by = y - self.off_y;
        if bx < 0 || by < 0 || (bx as usize) >= self.bw || (by as usize) >= self.bh {
            return false;
        }
        self.fg[by as usize * self.bw + bx as usize] != 0
    }
}

fn dilated_silhouette_fast_check(xyz: [f32; 3], masks: &[DilatedMask]) -> bool {
    let stride = (masks.len() / 12).max(1);
    let mut fails = 0usize;
    for m in masks.iter().step_by(stride) {
        if let Some([u, v]) = m.project(xyz) {
            let x = u.round() as i32;
            let y = v.round() as i32;
            if x >= 0 && y >= 0 && x < m.full_w && y < m.full_h && !m.contains(x, y) {
                fails += 1;
                if fails > 1 {
                    return false;
                }
            }
        }
    }
    true
}

fn dilated_silhouette_ok(xyz: [f32; 3], masks: &[DilatedMask]) -> bool {
    let total = masks.len();
    let max_fail = (total * 4) / 100;
    let mut in_frame = 0usize;
    let mut fails = 0usize;
    for m in masks {
        if let Some([u, v]) = m.project(xyz) {
            let x = u.round() as i32;
            let y = v.round() as i32;
            if x >= 0 && y >= 0 && x < m.full_w && y < m.full_h {
                in_frame += 1;
                if !m.contains(x, y) {
                    fails += 1;
                    if fails > max_fail {
                        return false;
                    }
                }
            }
        }
    }
    in_frame > 0 && (in_frame - fails) * 100 >= in_frame * 96
}

fn hull_enclosure_ok(
    xyz: [f32; 3],
    views: &[View<'_>],
    bounds: &[[HullBounds; LEVELS]],
    level: usize,
    hull_tol: f32,
) -> bool {
    let stride = (views.len() / 24).max(1);
    let mut checked = 0usize;
    let mut fails = 0usize;
    let total = views.len().div_ceil(stride);
    let max_fail = ((total * 6) / 100).max(1);
    for vi in (0..views.len()).step_by(stride) {
        let fc = &views[vi].fine_cam;
        let cz = fc.r[6] * xyz[0] + fc.r[7] * xyz[1] + fc.r[8] * xyz[2] + fc.t[2];
        if cz <= 1e-4 {
            continue;
        }
        let cx = fc.r[0] * xyz[0] + fc.r[1] * xyz[1] + fc.r[2] * xyz[2] + fc.t[0];
        let cy = fc.r[3] * xyz[0] + fc.r[4] * xyz[1] + fc.r[5] * xyz[2] + fc.t[1];
        let sc = fc.focal / cz;
        let ux = (fc.cx + sc * cx).round() as i32;
        let vy = (fc.cy + sc * cy).round() as i32;
        if ux < 0 || vy < 0 || ux >= fc.w || vy >= fc.h {
            continue;
        }
        checked += 1;
        let w = fc.w as usize;
        let b = &bounds[vi][level];
        let idx = vy as usize * w + ux as usize;
        let mut ok = false;
        let inv_min = b.inv_min[idx];
        let inv_max = b.inv_max[idx];
        if inv_min > 0.0 && inv_max >= inv_min {
            let z_front = 1.0 / inv_max;
            let z_back = 1.0 / inv_min;
            ok = cz >= z_front - hull_tol && cz <= z_back + hull_tol;
        } else {
            let y0 = (vy - 1).max(0) as usize;
            let y1 = (vy + 1).min(fc.h - 1) as usize;
            let x0 = (ux - 1).max(0) as usize;
            let x1 = (ux + 1).min(fc.w - 1) as usize;
            'nbr: for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let j = ny * w + nx;
                    let a = b.inv_min[j];
                    let bb = b.inv_max[j];
                    if a > 0.0 && bb >= a {
                        let z_front = 1.0 / bb;
                        let z_back = 1.0 / a;
                        if cz >= z_front - hull_tol && cz <= z_back + hull_tol {
                            ok = true;
                            break 'nbr;
                        }
                    }
                }
            }
        }
        if !ok {
            fails += 1;
            if fails > max_fail {
                return false;
            }
        }
    }
    checked > 0 && (checked - fails) * 100 >= checked * 94
}

struct FusedTrack {
    point: DensePoint,
    pitch: f64,
    conf: f64,
    support: u32,
}

#[derive(Clone, Copy, Default)]
struct DepthVote {
    z: f32,
    owner: u32,
}

fn retain_depth_votes(maps: &mut [Vec<DepthVote>], keep: &[bool]) {
    maps.par_iter_mut().for_each(|map| {
        for vote in map {
            if vote.z > 0.0 && !keep[vote.owner as usize] {
                vote.z = 0.0;
            }
        }
    });
}

#[test]
fn rejected_tracks_lose_seed_and_peer_carving_votes() {
    let a = DepthVote { z: 2.0, owner: 0 };
    let b = DepthVote { z: 3.0, owner: 1 };
    let c = DepthVote { z: 4.0, owner: 2 };
    let mut maps = vec![vec![a, b], vec![c, a], vec![b, c, a]];
    retain_depth_votes(&mut maps, &[false, true, true]);
    assert_eq!(maps[0][0].z, 0.0);
    assert_eq!(maps[1][1].z, 0.0);
    assert_eq!(maps[2][2].z, 0.0);
    assert_eq!(maps[2][1].z, 4.0);
    retain_depth_votes(&mut maps, &[false, true, false]);
    assert_eq!(maps[1][0].z, 0.0);
    assert_eq!(maps[2][1].z, 0.0);
    assert_eq!(maps[0][1].z, 3.0);
    assert_eq!(maps[2][0].z, 3.0);
}

fn stereo_fuse(
    views: &[View<'_>],
    peers: &[Vec<Source>],
    maps: &[Vec<Plane>],
    level: usize,
    masks: &[(&CameraPose, &MaskImage)],
    specimen_pre_masks: Option<&[DilatedMask]>,
    config: MvsConfig,
) -> (Vec<FusedTrack>, Vec<Vec<DepthVote>>) {
    let mut view_order: Vec<(f64, usize)> = (0..views.len())
        .map(|vi| {
            let img = &views[vi].levels[level];
            let mut ds = Vec::new();
            let stride = (maps[vi].len() / 2048).max(1);
            for p in maps[vi].iter().step_by(stride) {
                if p.cost <= config.max_plane_cost && p.inverse_depth > 0.0 {
                    ds.push(1.0 / (f64::from(p.inverse_depth) * f64::from(img.focal)));
                }
            }
            ds.sort_unstable_by(f64::total_cmp);
            let med = ds.get(ds.len() / 2).copied().unwrap_or(f64::INFINITY);
            (med, vi)
        })
        .collect();
    view_order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut visited: Vec<Vec<u8>> = views
        .iter()
        .map(|v| vec![0u8; v.levels[level].valid.len()])
        .collect();
    let mut verified_depths: Vec<Vec<DepthVote>> = views
        .iter()
        .map(|v| vec![DepthVote::default(); v.levels[level].valid.len()])
        .collect();
    let mut tracks = Vec::new();
    let mut obs: Vec<(usize, usize, V3, V3, f64, f64)> = Vec::with_capacity(32);
    for (_, vi) in view_order {
        let view = &views[vi];
        let image = &view.levels[level];
        let view_peers = &peers[vi];
        if view_peers.is_empty() {
            continue;
        }
        let required = if config.specimen {
            config.min_support.min(view_peers.len())
        } else if view_peers.len() >= 4 {
            3
        } else {
            2.min(view_peers.len())
        };
        let n_px = maps[vi].len();
        for i in 0..n_px {
            if visited[vi][i] != 0 {
                continue;
            }
            let plane = maps[vi][i];
            if plane.cost > config.max_plane_cost || plane.inverse_depth <= 0.0 {
                continue;
            }
            let (x, y) = ((i % image.width) as f32, (i / image.width) as f32);
            let ray = image.ray(x, y);
            let depth = 1.0 / f64::from(plane.inverse_depth);
            let world = world_point(view, ray, depth);
            let ref_normal = mv3(&view.inverse, &unit(&plane.normal.map(f64::from)));
            let dir0 = unit(&sub(&world, &view.center));
            let ref_var = center_variance(view.pose, &dir0);
            let pitch0 = depth / f64::from(image.focal);
            obs.clear();
            let mut w_sum = 0.0_f64;
            let mut cost_sum = f64::from(plane.cost);
            for source in view_peers {
                let other = &views[source.index];
                let q = source.to_source(ray, plane.inverse_depth);
                let Some((found, other_px)) = evidence_subpixel(
                    &other.levels[level],
                    &maps[source.index],
                    q,
                    plane.inverse_depth,
                    config.max_evidence_cost,
                    config.max_depth_error,
                ) else {
                    continue;
                };
                if back_projection(image, source, &found, x, y) >= config.max_back_proj_px {
                    continue;
                }
                let other_normal = mv3(&other.inverse, &unit(&found.normal.map(f64::from)));
                if dot(&ref_normal, &other_normal) <= config.min_normal_cos {
                    continue;
                }
                let other_depth = 1.0 / f64::from(found.inverse_depth);
                let other_point = world_point(other, found.source_ray, other_depth);
                let other_pitch = other_depth / f64::from(other.levels[level].focal);
                let cosine = dot(&dir0, &unit(&sub(&world, &other.center))).clamp(-1.0, 1.0);
                let sine_sq = (1.0 - cosine * cosine).max(1e-5);
                let variance = (other_pitch * (0.12 + f64::from(plane.cost + found.cost))).powi(2)
                    / sine_sq
                    + ref_var
                    + center_variance(other.pose, &dir0);
                let weight = 1.0 / variance.max(1e-18);
                w_sum += weight;
                cost_sum += f64::from(found.cost);
                obs.push((
                    source.index,
                    other_px,
                    other_point,
                    other_normal,
                    other_pitch,
                    weight,
                ));
            }
            let support = obs.len();
            let enough = if config.specimen {
                support >= required || (support >= 2 && plane.cost <= config.strict_2view_cost)
            } else {
                support >= required
            };
            if !enough || !(w_sum > 0.0) {
                continue;
            }
            let ref_weight = w_sum / support as f64;
            let total_w0 = w_sum + ref_weight;
            let mut mean_p = [
                ref_weight * world[0],
                ref_weight * world[1],
                ref_weight * world[2],
            ];
            let mut mean_n = [
                ref_weight * ref_normal[0],
                ref_weight * ref_normal[1],
                ref_weight * ref_normal[2],
            ];
            for &(_, _, pt, nm, _, wt) in &obs {
                for k in 0..3 {
                    mean_p[k] += wt * pt[k];
                    mean_n[k] += wt * nm[k];
                }
            }
            let p1 = mean_p.map(|v| v / total_w0);
            let (p_final, n_final, spread, total_w) = if support >= 3 {
                let h_scale2 = (1.35 * pitch0).powi(2).max(1e-18);
                let d0 = sub(&world, &p1);
                let hw0 = ref_weight / (1.0 + dot(&d0, &d0) / h_scale2);
                let mut fp = [hw0 * world[0], hw0 * world[1], hw0 * world[2]];
                let mut fnrm = [hw0 * ref_normal[0], hw0 * ref_normal[1], hw0 * ref_normal[2]];
                let mut fw_sum = hw0;
                let mut var_acc = hw0 * dot(&d0, &d0);
                for &(_, _, pt, nm, _, wt) in &obs {
                    let dk = sub(&pt, &p1);
                    let r2 = dot(&dk, &dk);
                    let hwk = wt / (1.0 + r2 / h_scale2);
                    for k in 0..3 {
                        fp[k] += hwk * pt[k];
                        fnrm[k] += hwk * nm[k];
                    }
                    fw_sum += hwk;
                    var_acc += hwk * r2;
                }
                let pf = fp.map(|v| v / fw_sum);
                let dp = sub(&pf, &p1);
                let sp = (var_acc / fw_sum - dot(&dp, &dp)).max(0.0);
                (pf, unit(&fnrm), sp, fw_sum)
            } else {
                let d0 = sub(&world, &p1);
                let mut var_acc = ref_weight * dot(&d0, &d0);
                for &(_, _, pt, _, _, wt) in &obs {
                    let dk = sub(&pt, &p1);
                    var_acc += wt * dot(&dk, &dk);
                }
                (p1, unit(&mean_n), (var_acc / total_w0).max(0.0), total_w0)
            };
            let n_obs = (support + 1) as f64;
            if spread > (config.max_spread_mult * pitch0).powi(2)
                || spread / n_obs > (config.max_sem_mult * pitch0).powi(2)
            {
                continue;
            }
            if !config.specimen && !foreground_visible(&p_final, masks) {
                continue;
            }
            let xyz_f32 = p_final.map(|v| v as f32);
            if let Some(dm) = specimen_pre_masks {
                if !dilated_silhouette_fast_check(xyz_f32, dm) {
                    continue;
                }
            }
            let Some([u, v]) = view.pose.project(&p_final) else {
                continue;
            };
            let cov = (support as f64) / total_w.max(1e-18);
            let sigma_m = (spread + cov + (0.25 * pitch0).powi(2)).sqrt() as f32;
            let fc0 = &view.fine_cam;
            let z0 = fc0.r[6] * xyz_f32[0]
                + fc0.r[7] * xyz_f32[1]
                + fc0.r[8] * xyz_f32[2]
                + fc0.t[2];
            visited[vi][i] = 1;
            let owner = tracks.len() as u32;
            if z0 > 0.0 && z0.is_finite() {
                verified_depths[vi][i] = DepthVote { z: z0, owner };
            }
            let mut min_pitch = pitch0;
            for &(vk, px_k, _, _, pitch_k, _) in &obs {
                if pitch_k < min_pitch {
                    min_pitch = pitch_k;
                }
                let fck = &views[vk].fine_cam;
                let zk = fck.r[6] * xyz_f32[0]
                    + fck.r[7] * xyz_f32[1]
                    + fck.r[8] * xyz_f32[2]
                    + fck.t[2];
                if zk > 0.0 && zk.is_finite() && verified_depths[vk][px_k].z == 0.0 {
                    verified_depths[vk][px_k] = DepthVote { z: zk, owner };
                }
                if pitch_k >= 0.72 * pitch0 {
                    visited[vk][px_k] = 1;
                }
            }
            let mean_cost = cost_sum / n_obs;
            let conf = n_obs.powf(1.6)
                / ((min_pitch * (0.14 + mean_cost)).powi(2)).max(1e-18);
            tracks.push(FusedTrack {
                point: DensePoint {
                    xyz: xyz_f32,
                    normal: n_final.map(|v| -v as f32),
                    rgb: view.img.sample(u, v),
                    sigma_m,
                },
                pitch: min_pitch,
                conf,
                support: (support + 1) as u32,
            });
        }
    }
    (tracks, verified_depths)
}

#[derive(Clone, Copy)]
struct ConsolPt {
    xyz: [f32; 3],
    normal: [f32; 3],
    conf: f32,
}

struct FlatGrid {
    map: FastMap<[i64; 3], (u32, u32)>,
    indices: Vec<u32>,
    step: f64,
}

impl FlatGrid {
    fn build(pts: &[ConsolPt], subset: &[usize], step: f64) -> Self {
        let mut pairs: Vec<([i64; 3], u32)> = Vec::with_capacity(subset.len());
        let inv = 1.0 / step;
        for &idx in subset {
            let p = pts[idx].xyz;
            let key = [
                (f64::from(p[0]) * inv).floor() as i64,
                (f64::from(p[1]) * inv).floor() as i64,
                (f64::from(p[2]) * inv).floor() as i64,
            ];
            pairs.push((key, idx as u32));
        }
        pairs.sort_unstable_by_key(|&(k, _)| k);
        let mut map = FastMap::default();
        let mut indices = Vec::with_capacity(pairs.len());
        let mut s = 0usize;
        while s < pairs.len() {
            let k = pairs[s].0;
            let mut e = s + 1;
            while e < pairs.len() && pairs[e].0 == k {
                e += 1;
            }
            let start = indices.len() as u32;
            for item in &pairs[s..e] {
                indices.push(item.1);
            }
            map.insert(k, (start, indices.len() as u32));
            s = e;
        }
        Self { map, indices, step }
    }

    #[inline(always)]
    fn cell(&self, key: [i64; 3]) -> &[u32] {
        match self.map.get(&key) {
            Some(&(s, e)) => &self.indices[s as usize..e as usize],
            None => &[],
        }
    }
}

struct SurfelAcc {
    xyz: [f64; 3],
    normal: [f64; 3],
    rgb: [f64; 3],
    ref_normal: [f32; 3],
    best_normal: [f32; 3],
    best_sigma: f32,
    w_sum: f64,
    sigma_w_sum: f64,
}

fn run_pn_pass(
    pts: &[ConsolPt],
    pitches: &[f64],
    uniform: bool,
    p90: f64,
    radius_mult: f64,
    normal_gate_mult: f64,
    min_cn: f32,
    self_scale: f32,
) -> Vec<ConsolPt> {
    if uniform {
        let max_h = (p90 * radius_mult * 1.12).max(1e-9);
        let all_idx: Vec<usize> = (0..pts.len()).collect();
        let grid = FlatGrid::build(pts, &all_idx, max_h);
        let inv_step = 1.0 / grid.step;
        let inv_step_f = inv_step as f32;
        pts.par_iter()
            .enumerate()
            .map(|(i, &pi)| {
                let h_rad = (pitches[i] * radius_mult).max(1e-9) as f32;
                let h_rad2 = h_rad * h_rad;
                let r_ratio2 = (h_rad * inv_step_f) * (h_rad * inv_step_f);
                let normal_gate = (pitches[i] * normal_gate_mult).max(1e-9) as f32;
                let inv_2st2 = 1.0 / (2.0 * (0.48 * h_rad) * (0.48 * h_rad));
                let inv_2sn2 = 1.0 / (2.0 * (0.50 * normal_gate) * (0.50 * normal_gate));
                let ux = f64::from(pi.xyz[0]) * inv_step;
                let uy = f64::from(pi.xyz[1]) * inv_step;
                let uz = f64::from(pi.xyz[2]) * inv_step;
                let kx = ux.floor() as i64;
                let ky = uy.floor() as i64;
                let kz = uz.floor() as i64;
                let fx = (ux - kx as f64) as f32;
                let fy = (uy - ky as f64) as f32;
                let fz = (uz - kz as f64) as f32;
                let mut w_sum = 0.0_f32;
                let mut delta_sum = 0.0_f32;
                let mut n_sum = [0.0_f32; 3];
                let mut cnt = 0usize;
                for dz in -1..=1_i64 {
                    let ez = if dz < 0 {
                        fz
                    } else if dz > 0 {
                        1.0 - fz
                    } else {
                        0.0
                    };
                    let ez2 = ez * ez;
                    if ez2 > r_ratio2 {
                        continue;
                    }
                    for dy in -1..=1_i64 {
                        let ey = if dy < 0 {
                            fy
                        } else if dy > 0 {
                            1.0 - fy
                        } else {
                            0.0
                        };
                        let eyz2 = ez2 + ey * ey;
                        if eyz2 > r_ratio2 {
                            continue;
                        }
                        for dx in -1..=1_i64 {
                            let ex = if dx < 0 {
                                fx
                            } else if dx > 0 {
                                1.0 - fx
                            } else {
                                0.0
                            };
                            if eyz2 + ex * ex > r_ratio2 {
                                continue;
                            }
                            for &j_u32 in grid.cell([kx + dx, ky + dy, kz + dz]) {
                                let j = j_u32 as usize;
                                let pj = pts[j];
                                let cn = dot32(pi.normal, pj.normal);
                                if cn < min_cn {
                                    continue;
                                }
                                let dv = [
                                    pj.xyz[0] - pi.xyz[0],
                                    pj.xyz[1] - pi.xyz[1],
                                    pj.xyz[2] - pi.xyz[2],
                                ];
                                let d2 = dot32(dv, dv);
                                if d2 > h_rad2 {
                                    continue;
                                }
                                let n_avg = [
                                    pi.normal[0] + pj.normal[0],
                                    pi.normal[1] + pj.normal[1],
                                    pi.normal[2] + pj.normal[2],
                                ];
                                let delta = dot32(dv, n_avg) / (1.0 + cn);
                                if delta.abs() > normal_gate {
                                    continue;
                                }
                                let t2 = (d2 - delta * delta).max(0.0);
                                let cn2 = cn * cn;
                                let wa = cn2 * cn2 * cn2;
                                let wt =
                                    fast_exp_neg(t2 * inv_2st2 + delta * delta * inv_2sn2) * wa;
                                let wj = wt * pj.conf * if j == i { self_scale } else { 1.0 };
                                w_sum += wj;
                                delta_sum += wj * delta;
                                n_sum[0] += wj * pj.normal[0];
                                n_sum[1] += wj * pj.normal[1];
                                n_sum[2] += wj * pj.normal[2];
                                cnt += 1;
                            }
                        }
                    }
                }
                if cnt < 3 || !(w_sum > 0.0) {
                    return pi;
                }
                let shift = (delta_sum / w_sum).clamp(-normal_gate * 0.72, normal_gate * 0.72);
                let xyz_new = [
                    pi.xyz[0] + shift * pi.normal[0],
                    pi.xyz[1] + shift * pi.normal[1],
                    pi.xyz[2] + shift * pi.normal[2],
                ];
                let nl = dot32(n_sum, n_sum).sqrt();
                let n_new = if nl > 1e-12 {
                    [n_sum[0] / nl, n_sum[1] / nl, n_sum[2] / nl]
                } else {
                    pi.normal
                };
                ConsolPt {
                    xyz: xyz_new,
                    normal: n_new,
                    conf: pi.conf,
                }
            })
            .collect()
    } else {
        let mut by_oct: FastMap<i32, Vec<usize>> = FastMap::default();
        let mut octs = Vec::with_capacity(pts.len());
        for (idx, &pitch) in pitches.iter().enumerate() {
            let h_val = (pitch * radius_mult).max(1e-9);
            let oct = h_val.log2().floor() as i32;
            octs.push(oct);
            by_oct.entry(oct).or_default().push(idx);
        }
        let oct_grids: FastMap<i32, FlatGrid> = by_oct
            .into_iter()
            .map(|(oct, subset)| (oct, FlatGrid::build(pts, &subset, 2.0_f64.powi(oct + 1))))
            .collect();
        pts.par_iter()
            .enumerate()
            .map(|(i, &pi)| {
                let h_rad = (pitches[i] * radius_mult).max(1e-9) as f32;
                let h_rad2 = h_rad * h_rad;
                let normal_gate = (pitches[i] * normal_gate_mult).max(1e-9) as f32;
                let inv_2st2 = 1.0 / (2.0 * (0.48 * h_rad) * (0.48 * h_rad));
                let inv_2sn2 = 1.0 / (2.0 * (0.50 * normal_gate) * (0.50 * normal_gate));
                let oct_i = octs[i];
                let mut w_sum = 0.0_f32;
                let mut delta_sum = 0.0_f32;
                let mut n_sum = [0.0_f32; 3];
                let mut cnt = 0usize;
                for d_oct in -1..=1 {
                    let Some(grid) = oct_grids.get(&(oct_i + d_oct)) else {
                        continue;
                    };
                    let inv_step = 1.0 / grid.step;
                    let r_cells = if d_oct < 0 { 2 } else { 1 };
                    let key = [
                        (f64::from(pi.xyz[0]) * inv_step).floor() as i64,
                        (f64::from(pi.xyz[1]) * inv_step).floor() as i64,
                        (f64::from(pi.xyz[2]) * inv_step).floor() as i64,
                    ];
                    for dz in -r_cells..=r_cells {
                        for dy in -r_cells..=r_cells {
                            for dx in -r_cells..=r_cells {
                                for &j_u32 in grid.cell([key[0] + dx, key[1] + dy, key[2] + dz]) {
                                    let j = j_u32 as usize;
                                    let pj = pts[j];
                                    let cn = dot32(pi.normal, pj.normal);
                                    if cn < min_cn {
                                        continue;
                                    }
                                    let dv = [
                                        pj.xyz[0] - pi.xyz[0],
                                        pj.xyz[1] - pi.xyz[1],
                                        pj.xyz[2] - pi.xyz[2],
                                    ];
                                    let d2 = dot32(dv, dv);
                                    if d2 > h_rad2 {
                                        continue;
                                    }
                                    let n_avg = [
                                        pi.normal[0] + pj.normal[0],
                                        pi.normal[1] + pj.normal[1],
                                        pi.normal[2] + pj.normal[2],
                                    ];
                                    let delta = dot32(dv, n_avg) / (1.0 + cn);
                                    if delta.abs() > normal_gate {
                                        continue;
                                    }
                                    let t2 = (d2 - delta * delta).max(0.0);
                                    let cn2 = cn * cn;
                                    let wa = cn2 * cn2 * cn2;
                                    let wt =
                                        fast_exp_neg(t2 * inv_2st2 + delta * delta * inv_2sn2) * wa;
                                    let wj = wt * pj.conf * if j == i { self_scale } else { 1.0 };
                                    w_sum += wj;
                                    delta_sum += wj * delta;
                                    n_sum[0] += wj * pj.normal[0];
                                    n_sum[1] += wj * pj.normal[1];
                                    n_sum[2] += wj * pj.normal[2];
                                    cnt += 1;
                                }
                            }
                        }
                    }
                }
                if cnt < 3 || !(w_sum > 0.0) {
                    return pi;
                }
                let shift = (delta_sum / w_sum).clamp(-normal_gate * 0.72, normal_gate * 0.72);
                let xyz_new = [
                    pi.xyz[0] + shift * pi.normal[0],
                    pi.xyz[1] + shift * pi.normal[1],
                    pi.xyz[2] + shift * pi.normal[2],
                ];
                let nl = dot32(n_sum, n_sum).sqrt();
                let n_new = if nl > 1e-12 {
                    [n_sum[0] / nl, n_sum[1] / nl, n_sum[2] / nl]
                } else {
                    pi.normal
                };
                ConsolPt {
                    xyz: xyz_new,
                    normal: n_new,
                    conf: pi.conf,
                }
            })
            .collect()
    }
}

fn consolidate_surfels_adaptive(
    mut tracks: Vec<FusedTrack>,
    coarse_radius: f64,
    coarse_gate: f64,
    dedup_mult: f64,
    plane_prune_mult: f32,
    strict_masks: &[(&CameraPose, &MaskImage)],
    dilated_masks: Option<&[DilatedMask]>,
) -> Vec<DensePoint> {
    if tracks.len() < 32 {
        return tracks.into_iter().map(|t| t.point).collect();
    }
    let orig_xyz: Vec<[f32; 3]> = tracks.iter().map(|t| t.point.xyz).collect();
    let pitches: Vec<f64> = tracks.iter().map(|t| t.pitch).collect();
    let mut ps = pitches.clone();
    ps.sort_unstable_by(f64::total_cmp);
    let p10 = ps[ps.len() / 10].max(1e-9);
    let p50 = ps[ps.len() / 2].max(p10);
    let p90 = ps[ps.len() * 9 / 10].max(p10);
    let uniform = p90 / p10 < 3.2;
    let mut conf_med: Vec<f64> = tracks.iter().map(|t| t.conf).collect();
    conf_med.sort_unstable_by(f64::total_cmp);
    let c_scale = conf_med[conf_med.len() / 2].max(1e-18);
    let mut cpts: Vec<ConsolPt> = tracks
        .iter()
        .map(|t| ConsolPt {
            xyz: t.point.xyz,
            normal: t.point.normal,
            conf: (t.conf / c_scale).clamp(0.05, 50.0) as f32,
        })
        .collect();
    cpts = run_pn_pass(
        &cpts,
        &pitches,
        uniform,
        p90,
        coarse_radius,
        coarse_gate,
        0.76,
        0.14,
    );
    cpts = run_pn_pass(
        &cpts,
        &pitches,
        uniform,
        p90,
        coarse_radius * 0.88,
        coarse_gate * 0.84,
        0.79,
        0.14,
    );
    cpts = run_pn_pass(
        &cpts,
        &pitches,
        uniform,
        p90,
        coarse_radius * 0.75,
        coarse_gate * 0.68,
        0.81,
        0.16,
    );
    cpts = run_pn_pass(&cpts, &pitches, uniform, p90, 2.3, 1.7, 0.83, 0.18);
    cpts = run_pn_pass(&cpts, &pitches, uniform, p90, 2.0, 1.4, 0.85, 0.20);
    for (t, cp) in tracks.iter_mut().zip(&cpts) {
        t.point.xyz = cp.xyz;
        t.point.normal = cp.normal;
    }
    if !strict_masks.is_empty() || dilated_masks.is_some() {
        tracks.par_iter_mut().enumerate().for_each(|(i, t)| {
            let d = [
                t.point.xyz[0] - orig_xyz[i][0],
                t.point.xyz[1] - orig_xyz[i][1],
                t.point.xyz[2] - orig_xyz[i][2],
            ];
            if dot32(d, d) <= (0.25 * t.pitch as f32).powi(2) {
                return;
            }
            let ok = if !strict_masks.is_empty() {
                foreground_visible(&t.point.xyz.map(f64::from), strict_masks)
            } else if let Some(dm) = dilated_masks {
                dilated_silhouette_ok(t.point.xyz, dm)
            } else {
                true
            };
            if !ok {
                t.point.xyz = orig_xyz[i];
            }
        });
    }
    let mut merged: FastMap<(i32, [i64; 3]), Vec<(SurfelAcc, f64)>> = FastMap::default();
    merged.reserve(tracks.len());
    let uniform_dedup = (p50 * dedup_mult).max(1e-9);
    for t in tracks {
        let p = t.point;
        let (oct, step) = if uniform {
            (0i32, uniform_dedup)
        } else {
            let cell = (t.pitch * dedup_mult).max(1e-9);
            let o = cell.log2().floor() as i32;
            (o, 2.0_f64.powi(o))
        };
        let key = p.xyz.map(|v| (f64::from(v) / step).floor() as i64);
        let w = t.conf;
        let sw = 1.0 / (f64::from(p.sigma_m) * f64::from(p.sigma_m)).max(1e-14);
        let bucket = merged.entry((oct, key)).or_default();
        let slot = bucket
            .iter_mut()
            .find(|(acc, _)| dot32(acc.ref_normal, p.normal) > 0.70);
        let (entry, min_pitch) = if let Some(e) = slot {
            e
        } else {
            bucket.push((
                SurfelAcc {
                    xyz: [0.0; 3],
                    normal: [0.0; 3],
                    rgb: [0.0; 3],
                    ref_normal: p.normal,
                    best_normal: p.normal,
                    best_sigma: f32::INFINITY,
                    w_sum: 0.0,
                    sigma_w_sum: 0.0,
                },
                t.pitch,
            ));
            bucket.last_mut().unwrap()
        };
        if t.pitch < *min_pitch {
            *min_pitch = t.pitch;
        }
        for k in 0..3 {
            entry.xyz[k] += w * f64::from(p.xyz[k]);
            entry.normal[k] += w * f64::from(p.normal[k]);
            entry.rgb[k] += w * f64::from(p.rgb[k]);
        }
        if p.sigma_m < entry.best_sigma {
            entry.best_sigma = p.sigma_m;
            entry.best_normal = p.normal;
        }
        entry.w_sum += w;
        entry.sigma_w_sum += sw;
    }
    let mut out_pts: Vec<DensePoint> = Vec::with_capacity(merged.len());
    let mut out_pitches: Vec<f64> = Vec::with_capacity(merged.len());
    for bucket in merged.into_values() {
        for (acc, pitch) in bucket {
            let inv_w = 1.0 / acc.w_sum;
            let xyz = acc.xyz.map(|v| (v * inv_w) as f32);
            if !strict_masks.is_empty() && !foreground_visible(&xyz.map(f64::from), strict_masks) {
                continue;
            }
            let normal = if norm(&acc.normal) > 0.3 * acc.w_sum {
                unit(&acc.normal).map(|v| v as f32)
            } else {
                acc.best_normal
            };
            let rgb = acc.rgb.map(|v| (v * inv_w).round().clamp(0.0, 255.0) as u8);
            let sigma_m = (1.0 / acc.sigma_w_sum.max(1e-14)).sqrt() as f32;
            out_pts.push(DensePoint {
                xyz,
                normal,
                rgb,
                sigma_m,
            });
            out_pitches.push(pitch);
        }
    }
    if out_pts.len() > 2000 {
        let prune_cpts: Vec<ConsolPt> = out_pts
            .iter()
            .map(|p| ConsolPt {
                xyz: p.xyz,
                normal: p.normal,
                conf: 1.0,
            })
            .collect();
        if uniform {
            let step_iso = (p90 * 3.1).max(1e-9);
            let all_idx: Vec<usize> = (0..prune_cpts.len()).collect();
            let grid = FlatGrid::build(&prune_cpts, &all_idx, step_iso);
            let inv_step = 1.0 / grid.step;
            return out_pts
                .par_iter()
                .enumerate()
                .filter_map(|(i, &p)| {
                    let r = (out_pitches[i] * 3.0).max(1e-9) as f32;
                    let r2 = r * r;
                    let p_tol = out_pitches[i] as f32 * plane_prune_mult;
                    let key = [
                        (f64::from(p.xyz[0]) * inv_step).floor() as i64,
                        (f64::from(p.xyz[1]) * inv_step).floor() as i64,
                        (f64::from(p.xyz[2]) * inv_step).floor() as i64,
                    ];
                    let mut total_n = 0usize;
                    let mut plane_n = 0usize;
                    for dz in -1..=1 {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                for &j_u32 in grid.cell([key[0] + dx, key[1] + dy, key[2] + dz]) {
                                    let j = j_u32 as usize;
                                    if j == i {
                                        continue;
                                    }
                                    let pj = prune_cpts[j];
                                    let dv = [
                                        pj.xyz[0] - p.xyz[0],
                                        pj.xyz[1] - p.xyz[1],
                                        pj.xyz[2] - p.xyz[2],
                                    ];
                                    if dot32(dv, dv) <= r2 {
                                        total_n += 1;
                                        let cn = dot32(p.normal, pj.normal);
                                        if cn >= 0.72 {
                                            let n_avg = [
                                                p.normal[0] + pj.normal[0],
                                                p.normal[1] + pj.normal[1],
                                                p.normal[2] + pj.normal[2],
                                            ];
                                            let delta = (dot32(dv, n_avg) / (1.0 + cn)).abs();
                                            if delta <= p_tol {
                                                plane_n += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if total_n < 2 || (total_n >= 6 && plane_n < 2) {
                        None
                    } else {
                        Some(p)
                    }
                })
                .collect();
        } else {
            let mut by_oct: FastMap<i32, Vec<usize>> = FastMap::default();
            let mut octs = Vec::with_capacity(prune_cpts.len());
            for (idx, &pitch) in out_pitches.iter().enumerate() {
                let r = (pitch * 3.0).max(1e-9);
                let oct = r.log2().floor() as i32;
                octs.push(oct);
                by_oct.entry(oct).or_default().push(idx);
            }
            let oct_grids: FastMap<i32, FlatGrid> = by_oct
                .into_iter()
                .map(|(oct, subset)| {
                    (oct, FlatGrid::build(&prune_cpts, &subset, 2.0_f64.powi(oct + 1)))
                })
                .collect();
            return out_pts
                .par_iter()
                .enumerate()
                .filter_map(|(i, &p)| {
                    let r = (out_pitches[i] * 3.0).max(1e-9) as f32;
                    let r2 = r * r;
                    let p_tol = out_pitches[i] as f32 * plane_prune_mult;
                    let oct_i = octs[i];
                    let mut total_n = 0usize;
                    let mut plane_n = 0usize;
                    for d_oct in -1..=1 {
                        let Some(grid) = oct_grids.get(&(oct_i + d_oct)) else {
                            continue;
                        };
                        let inv_step = 1.0 / grid.step;
                        let rc = if d_oct < 0 { 2 } else { 1 };
                        let key = [
                            (f64::from(p.xyz[0]) * inv_step).floor() as i64,
                            (f64::from(p.xyz[1]) * inv_step).floor() as i64,
                            (f64::from(p.xyz[2]) * inv_step).floor() as i64,
                        ];
                        for dz in -rc..=rc {
                            for dy in -rc..=rc {
                                for dx in -rc..=rc {
                                    for &j_u32 in
                                        grid.cell([key[0] + dx, key[1] + dy, key[2] + dz])
                                    {
                                        let j = j_u32 as usize;
                                        if j == i {
                                            continue;
                                        }
                                        let pj = prune_cpts[j];
                                        let dv = [
                                            pj.xyz[0] - p.xyz[0],
                                            pj.xyz[1] - p.xyz[1],
                                            pj.xyz[2] - p.xyz[2],
                                        ];
                                        if dot32(dv, dv) <= r2 {
                                            total_n += 1;
                                            let cn = dot32(p.normal, pj.normal);
                                            if cn >= 0.72 {
                                                let n_avg = [
                                                    p.normal[0] + pj.normal[0],
                                                    p.normal[1] + pj.normal[1],
                                                    p.normal[2] + pj.normal[2],
                                                ];
                                                let delta = (dot32(dv, n_avg) / (1.0 + cn)).abs();
                                                if delta <= p_tol {
                                                    plane_n += 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if total_n < 2 || (total_n >= 6 && plane_n < 2) {
                        None
                    } else {
                        Some(p)
                    }
                })
                .collect();
        }
    }
    out_pts
}

fn rasterize_hull_bounds(view: &View<'_>, hull: &VisualHull) -> [HullBounds; LEVELS] {
    let last_level = LEVELS - 1;
    let fine = &view.levels[last_level];
    let fc = &view.fine_cam;
    let n = fine.width * fine.height;
    let mut z_min = vec![f32::INFINITY; n];
    let mut z_max = vec![0.0_f32; n];
    let mut front_n = vec![[0.0_f32, 0.0, 1.0]; n];
    let cam_verts: Vec<([f32; 3], F3)> = hull
        .cloud
        .points
        .iter()
        .map(|p| {
            let x = p.xyz[0];
            let y = p.xyz[1];
            let z_w = p.xyz[2];
            let cz = fc.r[6] * x + fc.r[7] * y + fc.r[8] * z_w + fc.t[2];
            let [u, v] = if cz > 1e-4 {
                let cx = fc.r[0] * x + fc.r[1] * y + fc.r[2] * z_w + fc.t[0];
                let cy = fc.r[3] * x + fc.r[4] * y + fc.r[5] * z_w + fc.t[1];
                let sc = fc.focal / cz;
                [fc.cx + sc * cx, fc.cy + sc * cy]
            } else {
                [-1e6, -1e6]
            };
            let nc = rotate(&fc.r, p.normal);
            let sign = if nc[2] <= 0.0 { -1.0_f32 } else { 1.0_f32 };
            let nz = (sign * nc[2]).max(0.25);
            let n_seed = [
                ((sign * nc[0]) / nz).clamp(-2.5, 2.5),
                ((sign * nc[1]) / nz).clamp(-2.5, 2.5),
                1.0_f32,
            ];
            ([u, v, cz], n_seed)
        })
        .collect();
    let w = fine.width;
    let h = fine.height;
    if !hull.cloud.faces.is_empty() {
        for &[ia, ib, ic] in &hull.cloud.faces {
            let (Some(&(p0, n0)), Some(&(p1, _)), Some(&(p2, _))) = (
                cam_verts.get(ia as usize),
                cam_verts.get(ib as usize),
                cam_verts.get(ic as usize),
            ) else {
                continue;
            };
            if p0[2] <= 1e-4 || p1[2] <= 1e-4 || p2[2] <= 1e-4 {
                continue;
            }
            let x_lo = p0[0].min(p1[0]).min(p2[0]);
            let x_hi = p0[0].max(p1[0]).max(p2[0]);
            let y_lo = p0[1].min(p1[1]).min(p2[1]);
            let y_hi = p0[1].max(p1[1]).max(p2[1]);
            if x_hi < 0.0 || y_hi < 0.0 || x_lo > (w - 1) as f32 || y_lo > (h - 1) as f32 {
                continue;
            }
            let min_x = x_lo.floor().max(0.0) as usize;
            let max_x = x_hi.ceil().min((w - 1) as f32) as usize;
            let min_y = y_lo.floor().max(0.0) as usize;
            let max_y = y_hi.ceil().min((h - 1) as f32) as usize;
            let denom = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
            if (max_x - min_x <= 1 && max_y - min_y <= 1) || denom.abs() < 1e-5 {
                let zlo = p0[2].min(p1[2]).min(p2[2]);
                let zhi = p0[2].max(p1[2]).max(p2[2]);
                for py in min_y..=max_y {
                    for px in min_x..=max_x {
                        let idx = py * w + px;
                        if zlo < z_min[idx] {
                            z_min[idx] = zlo;
                            front_n[idx] = n0;
                        }
                        if zhi > z_max[idx] {
                            z_max[idx] = zhi;
                        }
                    }
                }
            } else {
                let inv_d = 1.0 / denom;
                for py in min_y..=max_y {
                    let yf = py as f32;
                    for px in min_x..=max_x {
                        let xf = px as f32;
                        let w0 = ((p1[0] - xf) * (p2[1] - yf) - (p2[0] - xf) * (p1[1] - yf)) * inv_d;
                        let w1 = ((p2[0] - xf) * (p0[1] - yf) - (p0[0] - xf) * (p2[1] - yf)) * inv_d;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= -0.02 && w1 >= -0.02 && w2 >= -0.02 {
                            let z = (w0 * p0[2] + w1 * p1[2] + w2 * p2[2]).max(1e-4);
                            let idx = py * w + px;
                            if z < z_min[idx] {
                                z_min[idx] = z;
                                front_n[idx] = n0;
                            }
                            if z > z_max[idx] {
                                z_max[idx] = z;
                            }
                        }
                    }
                }
            }
        }
    } else {
        for &(p, n0) in &cam_verts {
            if p[2] <= 1e-4 {
                continue;
            }
            let cx = p[0].round() as i32;
            let cy = p[1].round() as i32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let px = cx + dx;
                    let py = cy + dy;
                    if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                        let idx = py as usize * w + px as usize;
                        if p[2] < z_min[idx] {
                            z_min[idx] = p[2];
                            front_n[idx] = n0;
                        }
                        if p[2] > z_max[idx] {
                            z_max[idx] = p[2];
                        }
                    }
                }
            }
        }
    }
    for _ in 0..3 {
        let prev_min = z_min.clone();
        let prev_max = z_max.clone();
        let prev_n = front_n.clone();
        for py in 0..h {
            for px in 0..w {
                let idx = py * w + px;
                if fine.valid[idx] == 0 || prev_min[idx].is_finite() {
                    continue;
                }
                let mut best_min = f32::INFINITY;
                let mut best_max = 0.0_f32;
                let mut best_n = [0.0_f32, 0.0, 1.0];
                for ny in py.saturating_sub(1)..=(py + 1).min(h - 1) {
                    for nx in px.saturating_sub(1)..=(px + 1).min(w - 1) {
                        let j = ny * w + nx;
                        if prev_min[j].is_finite() {
                            if prev_min[j] < best_min {
                                best_min = prev_min[j];
                                best_n = prev_n[j];
                            }
                            if prev_max[j] > best_max {
                                best_max = prev_max[j];
                            }
                        }
                    }
                }
                if best_min.is_finite() {
                    z_min[idx] = best_min;
                    z_max[idx] = best_max;
                    front_n[idx] = best_n;
                }
            }
        }
    }
    let pad = (hull.voxel_size_m * 2.5).max(1e-4) as f32;
    let mut inv_min_fine = vec![0.0_f32; n];
    let mut inv_max_fine = vec![0.0_f32; n];
    for i in 0..n {
        if z_min[i].is_finite() && z_max[i] > 0.0 {
            let zlo = (z_min[i] - pad).max(1e-4);
            let zhi = z_max[i] + pad;
            inv_min_fine[i] = 1.0 / zhi;
            inv_max_fine[i] = 1.0 / zlo;
        }
    }
    let fine_bounds = HullBounds {
        inv_min: inv_min_fine,
        inv_max: inv_max_fine,
        front_normal: front_n,
    };
    let downsample = |coarse: &Level| -> HullBounds {
        let m = coarse.width * coarse.height;
        let mut inv_min = vec![0.0_f32; m];
        let mut inv_max = vec![0.0_f32; m];
        let mut front_normal = vec![[0.0_f32, 0.0, 1.0]; m];
        let scale = fine.focal / coarse.focal;
        let r = (scale * 0.75).ceil().max(1.0) as i32;
        for py in 0..coarse.height {
            for px in 0..coarse.width {
                let idx = py * coarse.width + px;
                if coarse.valid[idx] == 0 {
                    continue;
                }
                let ray = coarse.ray(px as f32, py as f32);
                let [fu, fv] = fine.pixel(ray);
                let cx = fu.round() as i32;
                let cy = fv.round() as i32;
                let mut lo = f32::INFINITY;
                let mut hi = 0.0_f32;
                let mut best_n = [0.0_f32, 0.0, 1.0];
                for dy in -r..=r {
                    let ny = cy + dy;
                    if ny < 0 || ny as usize >= h {
                        continue;
                    }
                    for dx in -r..=r {
                        let nx = cx + dx;
                        if nx < 0 || nx as usize >= w {
                            continue;
                        }
                        let j = ny as usize * w + nx as usize;
                        let a = fine_bounds.inv_min[j];
                        let b = fine_bounds.inv_max[j];
                        if a > 0.0 && b >= a {
                            if a < lo {
                                lo = a;
                            }
                            if b > hi {
                                hi = b;
                                best_n = fine_bounds.front_normal[j];
                            }
                        }
                    }
                }
                if lo.is_finite() && hi >= lo {
                    inv_min[idx] = lo;
                    inv_max[idx] = hi;
                    front_normal[idx] = best_n;
                }
            }
        }
        HullBounds {
            inv_min,
            inv_max,
            front_normal,
        }
    };
    let b0 = downsample(&view.levels[0]);
    let b1 = downsample(&view.levels[1]);
    [b0, b1, fine_bounds]
}

fn select_specimen_views<'a>(
    registered: &[&'a CameraPose],
    hull_center: V3,
    limit: usize,
) -> Vec<&'a CameraPose> {
    if registered.len() <= limit {
        return registered.to_vec();
    }
    let dirs: Vec<V3> = registered
        .iter()
        .map(|p| unit(&sub(&p.center(), &hull_center)))
        .collect();
    let mut chosen = Vec::with_capacity(limit);
    let mut min_dist = vec![f64::INFINITY; registered.len()];
    chosen.push(0);
    for _ in 1..limit {
        let last = *chosen.last().unwrap();
        let mut best_i = 0;
        let mut best_d = -1.0;
        for (i, d) in min_dist.iter_mut().enumerate() {
            let sep = 1.0 - dot(&dirs[i], &dirs[last]);
            if sep < *d {
                *d = sep;
            }
            if *d > best_d {
                best_d = *d;
                best_i = i;
            }
        }
        chosen.push(best_i);
    }
    chosen.sort_unstable();
    chosen.into_iter().map(|i| registered[i]).collect()
}

fn fuse_specimen_cloud(
    dense_points: Vec<DensePoint>,
    verified_depths: &[Vec<DepthVote>],
    views: &[View<'_>],
    hull: &VisualHull,
    cell: f64,
) -> (DenseCloud, String) {
    let dense_count = dense_points.len();
    if dense_count < 200 {
        return (
            DenseCloud {
                kind: "visual hull".into(),
                ..hull.cloud.clone()
            },
            format!(
                "specimen dense: 0 dense + {} hull fallback (only {dense_count} stereo points, kept visual hull)",
                hull.cloud.points.len()
            ),
        );
    }
    let cover_radius = (hull.voxel_size_m * 4.2).max(cell * 3.2);
    let cover_r2 = (cover_radius * cover_radius) as f32;
    let inv_cov = 1.0 / cover_radius;
    let mut pairs: Vec<([i64; 3], [f32; 3])> = Vec::with_capacity(dense_points.len());
    for p in &dense_points {
        let key = p.xyz.map(|v| (f64::from(v) * inv_cov).floor() as i64);
        pairs.push((key, p.xyz));
    }
    pairs.sort_unstable_by_key(|&(k, _)| k);
    let mut grid_map: FastMap<[i64; 3], (u32, u32)> = FastMap::default();
    let mut grid_pts: Vec<[f32; 3]> = Vec::with_capacity(pairs.len());
    let mut s = 0usize;
    while s < pairs.len() {
        let k = pairs[s].0;
        let mut e = s + 1;
        while e < pairs.len() && pairs[e].0 == k {
            e += 1;
        }
        let start = grid_pts.len() as u32;
        for item in &pairs[s..e] {
            grid_pts.push(item.1);
        }
        grid_map.insert(k, (start, grid_pts.len() as u32));
        s = e;
    }
    let carve_margin = ((hull.voxel_size_m * 2.6).max(cell * 2.2)) as f32;
    let status: Vec<u8> = hull
        .cloud
        .points
        .par_iter()
        .map(|h| {
            let h_xyz = h.xyz;
            let h_nrm = h.normal;
            let mut carve_votes = 0usize;
            for (vi, view) in views.iter().enumerate() {
                let fc = &view.fine_cam;
                let to_cam = [
                    fc.center[0] - h_xyz[0],
                    fc.center[1] - h_xyz[1],
                    fc.center[2] - h_xyz[2],
                ];
                let d_tc = dot32(to_cam, to_cam).sqrt().max(1e-12);
                if dot32(h_nrm, to_cam) < 0.25 * d_tc {
                    continue;
                }
                let Some((ux, vy, cz)) = fc.project_fine(h_xyz) else {
                    continue;
                };
                let w = fc.w as usize;
                let depth_map = &verified_depths[vi];
                let mut valid_n = 0usize;
                let mut min_zd = f32::INFINITY;
                for dy in -1..=1 {
                    let row_off = (vy + dy) as usize * w;
                    for dx in -1..=1 {
                        let zd = depth_map[row_off + (ux + dx) as usize].z;
                        if zd > 0.0 {
                            valid_n += 1;
                            if zd < min_zd {
                                min_zd = zd;
                            }
                        }
                    }
                }
                if valid_n >= 4 && cz < min_zd - carve_margin {
                    carve_votes += 1;
                    if carve_votes >= 2 {
                        return 2;
                    }
                }
            }
            let key = h_xyz.map(|v| (f64::from(v) * inv_cov).floor() as i64);
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(&(st, en)) =
                            grid_map.get(&[key[0] + dx, key[1] + dy, key[2] + dz])
                        {
                            for q in &grid_pts[st as usize..en as usize] {
                                let d0 = h_xyz[0] - q[0];
                                let d1 = h_xyz[1] - q[1];
                                let d2 = h_xyz[2] - q[2];
                                if d0 * d0 + d1 * d1 + d2 * d2 <= cover_r2 {
                                    return 1;
                                }
                            }
                        }
                    }
                }
            }
            0
        })
        .collect();
    let mut carved = 0usize;
    let mut replaced = 0usize;
    let mut fallback = 0usize;
    let mut final_points = dense_points;
    for (h, &s) in hull.cloud.points.iter().zip(&status) {
        match s {
            2 => carved += 1,
            1 => replaced += 1,
            _ => {
                fallback += 1;
                final_points.push(*h);
            }
        }
    }
    let note = format!(
        "specimen dense: {dense_count} dense + {fallback} hull fallback = {} points (carved {carved}, replaced {replaced} hull vertices)",
        final_points.len()
    );
    (
        DenseCloud {
            points: final_points,
            faces: Vec::new(),
            kind: "dense MVS".into(),
        },
        note,
    )
}

pub fn reconstruct_dense_with_hull(
    packet: &IngestedPacket,
    model: &SparseModel,
    hull: &VisualHull,
    quality: DenseQuality,
) -> Result<(DenseCloud, String), String> {
    let widths = quality.specimen_widths();
    let last_level = LEVELS - 1;
    let config = MvsConfig::SPECIMEN;
    let registered: Vec<_> = model
        .poses
        .iter()
        .filter(|p| {
            p.registered
                && p.focal.is_finite()
                && p.focal > 0.0
                && p.frame_idx < packet.frames.len()
                && (!packet.has_masks || packet.masks.get(p.frame_idx).is_some_and(Option::is_some))
        })
        .collect();
    if registered.len() < 2 {
        return Err("dense: need at least two usable registered views".into());
    }
    if hull.cloud.points.is_empty() {
        return Err("dense: hull has no vertices".into());
    }
    let hull_center = {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &hull.cloud.points {
            for k in 0..3 {
                lo[k] = lo[k].min(f64::from(p.xyz[k]));
                hi[k] = hi[k].max(f64::from(p.xyz[k]));
            }
        }
        std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]))
    };
    let mask_for = |pose: &CameraPose| packet.masks.get(pose.frame_idx).and_then(Option::as_ref);
    let dilated_masks: Vec<_> = registered
        .par_iter()
        .filter_map(|&pose| mask_for(pose).map(|mask| DilatedMask::new(pose, mask, 2)))
        .collect();
    let selected = select_specimen_views(&registered, hull_center, MAX_SPECIMEN_VIEWS);
    let views: Vec<_> = selected
        .into_par_iter()
        .filter_map(|pose| {
            let img = load(packet.frames[pose.frame_idx].path.to_str()?).ok()?;
            let mask = mask_for(pose);
            let bounds = image_bounds(&img, mask, pose)?;
            let levels = std::array::from_fn(|lv| {
                Level::new(&img, mask, pose, bounds, widths[lv], lv < last_level)
            });
            Some(View::new(pose, img, levels))
        })
        .collect();
    if views.len() < 2 {
        return Err("dense: fewer than two registered images could be decoded".into());
    }
    let hull_bounds: Vec<_> = views
        .par_iter()
        .map(|v| rasterize_hull_bounds(v, hull))
        .collect();
    let sources: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| specimen_neighbours(&views, i, hull_center))
        .collect();
    let mut maps = None;
    for level in 0..=last_level {
        maps = Some(
            (0..views.len())
                .into_par_iter()
                .map(|i| {
                    if !sources[i].is_empty() {
                        solve_level(
                            &views,
                            i,
                            &sources[i],
                            level,
                            ([0.0, 0.0], 0.0),
                            maps.as_deref(),
                            Some(&hull_bounds[i][level]),
                            config,
                        )
                    } else {
                        vec![Plane::INVALID; views[i].levels[level].valid.len()]
                    }
                })
                .collect::<Vec<_>>(),
        );
    }
    let pass1 = maps.unwrap();
    let gc_maps: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| {
            if !sources[i].is_empty() {
                refine_gc_level(
                    &views,
                    i,
                    &sources[i],
                    last_level,
                    [0.0, 0.0],
                    &pass1,
                    Some(&hull_bounds[i][last_level]),
                    config,
                )
            } else {
                vec![Plane::INVALID; views[i].levels[last_level].valid.len()]
            }
        })
        .collect();
    drop(pass1);
    let maps: Vec<_> = gc_maps
        .into_par_iter()
        .enumerate()
        .map(|(i, map)| filter_depth_map(&views[i].levels[last_level], &map, config))
        .collect();
    let peers: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| fusion_peers(&views, i, Some(hull_center)))
        .collect();
    let empty_masks: [(&CameraPose, &MaskImage); 0] = [];
    let hull_tol = (hull.voxel_size_m * 2.6).max(1e-4) as f32;
    let (raw_tracks, mut verified_depths) = stereo_fuse(
        &views,
        &peers,
        &maps,
        last_level,
        &empty_masks,
        Some(&dilated_masks),
        config,
    );
    drop(maps);
    let mut kept_flags: Vec<bool> = raw_tracks
        .par_iter()
        .map(|tr| {
            dilated_silhouette_ok(tr.point.xyz, &dilated_masks)
                && hull_enclosure_ok(tr.point.xyz, &views, &hull_bounds, last_level, hull_tol)
        })
        .collect();
    drop(hull_bounds);
    retain_depth_votes(&mut verified_depths, &kept_flags);
    let mut pitches: Vec<f64> = raw_tracks
        .iter()
        .zip(&kept_flags)
        .filter_map(|(tr, &keep)| keep.then_some(tr.pitch))
        .collect();
    pitches.sort_unstable_by(f64::total_cmp);
    let cell = (pitches.get(pitches.len() / 2).copied().unwrap_or(hull.voxel_size_m) * 0.72)
        .max(hull.voxel_size_m * 0.55)
        .max(1e-9);
    let ghost_margin = ((hull.voxel_size_m * 3.8).max(cell * 3.0)) as f32;
    let view_stride = if views.len() > 48 { 2 } else { 1 };
    let uncarved: Vec<FusedTrack> = raw_tracks
        .into_par_iter()
        .zip(kept_flags.par_iter_mut())
        .filter_map(|(mut tr, keep)| {
            if !*keep {
                return None;
            }
            let p_xyz = tr.point.xyz;
            let mut behind = 0usize;
            let limit = ((tr.support as usize).max(2) + view_stride - 1) / view_stride;
            for vi in (0..views.len()).step_by(view_stride) {
                let fc = &views[vi].fine_cam;
                let Some((ux, vy, cz)) = fc.project_fine(p_xyz) else {
                    continue;
                };
                let w = fc.w as usize;
                let depth_map = &verified_depths[vi];
                let mut valid_n = 0usize;
                let mut min_zd = f32::INFINITY;
                for dy in -1..=1 {
                    let row_off = (vy + dy) as usize * w;
                    for dx in -1..=1 {
                        let zd = depth_map[row_off + (ux + dx) as usize].z;
                        if zd > 0.0 {
                            valid_n += 1;
                            if zd < min_zd {
                                min_zd = zd;
                            }
                        }
                    }
                }
                if valid_n >= 5 && cz < min_zd - ghost_margin {
                    behind += 1;
                    if behind > limit {
                        *keep = false;
                        return None;
                    }
                }
            }
            tr.pitch = tr.pitch.max(hull.voxel_size_m * 0.5);
            Some(tr)
        })
        .collect();
    retain_depth_votes(&mut verified_depths, &kept_flags);
    let dense_points = consolidate_surfels_adaptive(
        uncarved,
        3.6,
        3.3,
        0.42,
        1.65,
        &empty_masks,
        Some(&dilated_masks),
    );
    Ok(fuse_specimen_cloud(
        dense_points,
        &verified_depths,
        &views,
        hull,
        cell,
    ))
}

pub fn reconstruct_dense(
    packet: &IngestedPacket,
    model: &SparseModel,
    quality: DenseQuality,
) -> Result<DenseCloud, String> {
    let widths = quality.widths();
    let last_level = LEVELS - 1;
    let config = MvsConfig::STANDARD;
    let registered: Vec<_> = model
        .poses
        .iter()
        .filter(|p| {
            p.registered
                && p.focal.is_finite()
                && p.focal > 0.0
                && p.frame_idx < packet.frames.len()
                && (!packet.has_masks || packet.masks.get(p.frame_idx).is_some_and(Option::is_some))
        })
        .collect();
    if registered.len() < 2 {
        return Err("dense: need at least two usable registered views".into());
    }
    let count = registered.len().min(quality.max_views());
    let mask_for = |pose: &CameraPose| packet.masks.get(pose.frame_idx).and_then(Option::as_ref);
    let masks: Vec<_> = registered
        .iter()
        .filter_map(|&pose| mask_for(pose).map(|mask| (pose, mask)))
        .collect();
    let views: Vec<_> = (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let pose = registered[i * (registered.len() - 1) / (count - 1)];
            let img = load(packet.frames[pose.frame_idx].path.to_str()?).ok()?;
            let mask = mask_for(pose);
            let bounds = image_bounds(&img, mask, pose)?;
            let levels = std::array::from_fn(|lv| {
                Level::new(&img, mask, pose, bounds, widths[lv], false)
            });
            Some(View::new(pose, img, levels))
        })
        .collect();
    if views.len() < 2 {
        return Err("dense: fewer than two registered images could be decoded".into());
    }
    let ranges: Vec<_> = views
        .iter()
        .map(|v| depth_range(v, &views, model, packet.has_masks))
        .collect();
    let shared = shared_tracks(&views, model);
    let sources: Vec<_> = (0..views.len())
        .map(|i| ranges[i].map_or_else(Vec::new, |(_, seed)| neighbours(&views, i, seed, &shared)))
        .collect();
    let mut maps = None;
    for level in 0..=last_level {
        maps = Some(
            (0..views.len())
                .into_par_iter()
                .map(|i| match ranges[i] {
                    Some(range) if !sources[i].is_empty() => solve_level(
                        &views,
                        i,
                        &sources[i],
                        level,
                        range,
                        maps.as_deref(),
                        None,
                        config,
                    ),
                    _ => vec![Plane::INVALID; views[i].levels[level].valid.len()],
                })
                .collect::<Vec<_>>(),
        );
    }
    let pass1 = maps.unwrap();
    let gc_maps: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| match ranges[i] {
            Some((r, _)) if !sources[i].is_empty() => {
                refine_gc_level(&views, i, &sources[i], last_level, r, &pass1, None, config)
            }
            _ => vec![Plane::INVALID; views[i].levels[last_level].valid.len()],
        })
        .collect();
    drop(pass1);
    let maps: Vec<_> = gc_maps
        .into_par_iter()
        .enumerate()
        .map(|(i, map)| filter_depth_map(&views[i].levels[last_level], &map, config))
        .collect();
    let peers: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| fusion_peers(&views, i, None))
        .collect();
    let (tracks, verified_depths) =
        stereo_fuse(&views, &peers, &maps, last_level, &masks, None, config);
    drop(maps);
    let uncarved: Vec<FusedTrack> = tracks
        .into_par_iter()
        .filter_map(|tr| {
            let p_xyz = tr.point.xyz;
            let mut behind = 0usize;
            let limit = (tr.support as usize).max(2);
            for (vi, view) in views.iter().enumerate() {
                let fc = &view.fine_cam;
                let Some((ux, vy, cz)) = fc.project_fine(p_xyz) else {
                    continue;
                };
                let w = fc.w as usize;
                let depth_map = &verified_depths[vi];
                let mut valid_n = 0usize;
                let mut min_zd = f32::INFINITY;
                for dy in -1..=1 {
                    let row_off = (vy + dy) as usize * w;
                    for dx in -1..=1 {
                        let zd = depth_map[row_off + (ux + dx) as usize].z;
                        if zd > 0.0 {
                            valid_n += 1;
                            if zd < min_zd {
                                min_zd = zd;
                            }
                        }
                    }
                }
                let margin = (0.04 * cz).max(5.0 * tr.pitch as f32);
                if valid_n >= 6 && cz < min_zd - margin {
                    behind += 1;
                    if behind > limit {
                        return None;
                    }
                }
            }
            Some(tr)
        })
        .collect();
    drop(verified_depths);
    let points = consolidate_surfels_adaptive(uncarved, 4.0, 3.6, 0.65, 1.05, &masks, None);
    Ok(DenseCloud {
        points,
        faces: Vec::new(),
        kind: "dense MVS".into(),
    })
}
