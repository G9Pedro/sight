use crate::auto_types::{
    CameraPose, DenseCloud, DensePoint, IngestedPacket, MaskImage, SparseModel, VisualHull,
};
use crate::geom::{dot, mul3, mv3, norm, row, sub, tr3, unit, Rng, V3};
use crate::image::{load, Img};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;

const WIDTHS: [usize; 3] = [160, 320, 720];
const SPECIMEN_WIDTHS: [usize; 3] = [128, 240, 512];
const LEVELS: usize = WIDTHS.len();
const MAX_SOURCES: usize = 8;
const STANDARD_SOURCES: usize = 6;
const STANDARD_VERIFY_SOURCES: usize = 12;
const SPECIMEN_VERIFY_SOURCES: usize = 14;
const MAX_SPECIMEN_VIEWS: usize = 84;
const MAX_COST: f32 = 2.0;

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
    median_cost_cap: f32,
    specimen: bool,
}

impl MvsConfig {
    const STANDARD: Self = Self {
        min_variance: 0.00018,
        max_plane_cost: 0.35,
        max_evidence_cost: 0.42,
        max_depth_error: 0.01,
        max_back_proj_px: 1.0,
        min_normal_cos: 0.6,
        min_support: 3,
        strict_2view_cost: -1.0,
        fine_sources: 3,
        init_steps_l0: 5,
        median_cost_cap: 0.40,
        specimen: false,
    };

    const SPECIMEN: Self = Self {
        min_variance: 0.000025,
        max_plane_cost: 0.36,
        max_evidence_cost: 0.44,
        max_depth_error: 0.011,
        max_back_proj_px: 1.45,
        min_normal_cos: 0.60,
        min_support: 3,
        strict_2view_cost: 0.25,
        fine_sources: 3,
        init_steps_l0: 10,
        median_cost_cap: 0.44,
        specimen: true,
    };
}

struct HullBounds {
    inv_min: Vec<f32>,
    inv_max: Vec<f32>,
    front_normal: Vec<F3>,
}
const PATCH: [(i32, i32); 21] = [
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
    (-2, -1),
    (2, -1),
    (-2, 1),
    (2, 1),
    (-1, -2),
    (1, -2),
    (-1, 2),
    (1, 2),
];

type F3 = [f32; 3];

struct Level {
    width: usize,
    height: usize,
    focal: f32,
    cx: f32,
    cy: f32,
    pix: Vec<[f32; 5]>,
    valid: Vec<bool>,
    bilinear: Vec<bool>,
}

fn sample_rgb_norm(img: &Img, x: f64, y: f64) -> [f64; 3] {
    let x = x.clamp(0.0, (img.w - 1) as f64);
    let y = y.clamp(0.0, (img.h - 1) as f64);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(img.w - 1), (y0 + 1).min(img.h - 1));
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let a = img.get(x0, y0);
    let b = img.get(x1, y0);
    let c = img.get(x0, y1);
    let d = img.get(x1, y1);
    std::array::from_fn(|k| {
        (a[k] as f64 * w00 + b[k] as f64 * w10 + c[k] as f64 * w01 + d[k] as f64 * w11) / 255.0
    })
}

fn repair_mask_holes(mask: &MaskImage, max_hole_px: usize) -> MaskImage {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
    for y in 0..h {
        let row = &mask.foreground[y * w..(y + 1) * w];
        if let Some(lx) = row.iter().position(|&m| m != 0) {
            min_x = min_x.min(lx);
            min_y = min_y.min(y);
            max_x = max_x.max(row.iter().rposition(|&m| m != 0).unwrap());
            max_y = y;
        }
    }
    if min_x > max_x || min_y > max_y {
        return mask.clone();
    }
    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;
    let mut fg = mask.foreground.clone();
    let mut seen = vec![false; bw * bh];
    let mut comp = Vec::new();
    for ly in 0..bh {
        for lx in 0..bw {
            let li = ly * bw + lx;
            if seen[li] || fg[(min_y + ly) * w + (min_x + lx)] != 0 {
                continue;
            }
            comp.clear();
            comp.push(li);
            seen[li] = true;
            let mut touches_border = false;
            let mut head = 0;
            while head < comp.len() {
                let p = comp[head];
                head += 1;
                let cx = p % bw;
                let cy = p / bw;
                if cx == 0 || cy == 0 || cx + 1 == bw || cy + 1 == bh {
                    touches_border = true;
                }
                if cx > 0 {
                    let q = p - 1;
                    if !seen[q] && fg[(min_y + cy) * w + (min_x + cx - 1)] == 0 {
                        seen[q] = true;
                        comp.push(q);
                    }
                }
                if cx + 1 < bw {
                    let q = p + 1;
                    if !seen[q] && fg[(min_y + cy) * w + (min_x + cx + 1)] == 0 {
                        seen[q] = true;
                        comp.push(q);
                    }
                }
                if cy > 0 {
                    let q = p - bw;
                    if !seen[q] && fg[(min_y + cy - 1) * w + (min_x + cx)] == 0 {
                        seen[q] = true;
                        comp.push(q);
                    }
                }
                if cy + 1 < bh {
                    let q = p + bw;
                    if !seen[q] && fg[(min_y + cy + 1) * w + (min_x + cx)] == 0 {
                        seen[q] = true;
                        comp.push(q);
                    }
                }
            }
            if !touches_border && comp.len() <= max_hole_px {
                for &p in &comp {
                    let cx = p % bw;
                    let cy = p / bw;
                    fg[(min_y + cy) * w + (min_x + cx)] = 1;
                }
            }
        }
    }
    MaskImage {
        width: mask.width,
        height: mask.height,
        foreground: fg,
    }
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
            let [u, v] = crate::ba::undistort(&lens, p);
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

impl Level {
    fn new(
        img: &Img,
        mask: Option<&MaskImage>,
        pose: &CameraPose,
        [left, top, right, bottom]: [f64; 4],
        limit: usize,
    ) -> Self {
        let shrink = ((right - left).max(bottom - top) / (limit - 1) as f64).max(1.0);
        let width = ((right - left) / shrink).floor() as usize + 1;
        let height = ((bottom - top) / shrink).floor() as usize + 1;
        let mut pix = Vec::with_capacity(width * height);
        let mut valid = Vec::with_capacity(width * height);
        let blur = (shrink - 1.0) * 0.36;
        for y in 0..height {
            for x in 0..width {
                let u = (left + x as f64 * shrink - pose.cx) / pose.focal;
                let v = (top + y as f64 * shrink - pose.cy) / pose.focal;
                let [a, b] = pose.distort_normalized(u, v);
                let px = pose.cx + pose.focal * a;
                let py = pose.cy + pose.focal * b;
                let inside = px >= 0.0
                    && py >= 0.0
                    && px < img.w as f64
                    && py < img.h as f64
                    && mask.is_none_or(|m| m.is_foreground(px.round() as i64, py.round() as i64));
                valid.push(inside);
                let mut rgb = [0.0_f64; 3];
                if inside {
                    rgb = sample_rgb_norm(img, px, py);
                    if blur > 0.0 {
                        let mut sum = rgb;
                        let mut count = 1;
                        for (dx, dy) in [(-blur, -blur), (blur, -blur), (-blur, blur), (blur, blur)]
                        {
                            let (sx, sy) = (px + dx, py + dy);
                            if mask.is_none_or(|m| {
                                m.is_foreground(sx.round() as i64, sy.round() as i64)
                            }) {
                                let s = sample_rgb_norm(img, sx, sy);
                                for k in 0..3 {
                                    sum[k] += s[k];
                                }
                                count += 1;
                            }
                        }
                        let inv_c = 1.0 / f64::from(count);
                        for k in 0..3 {
                            rgb[k] = sum[k] * inv_c;
                        }
                    }
                }
                pix.push([rgb[0] as f32, rgb[1] as f32, rgb[2] as f32, 0.0, 0.0]);
            }
        }
        let luma: Vec<f32> = pix
            .iter()
            .map(|p| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2])
            .collect();
        let mut smooth = vec![0.0_f32; luma.len()];
        for y in 0..height {
            for x in 0..width {
                let i = y * width + x;
                if !valid[i] {
                    continue;
                }
                let mut sum = 4.0 * luma[i];
                let mut wsum = 4.0_f32;
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(height - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(width - 1);
                for yy in y0..=y1 {
                    let wy = if yy == y { 2.0_f32 } else { 1.0_f32 };
                    let row_off = yy * width;
                    for xx in x0..=x1 {
                        if xx == x && yy == y {
                            continue;
                        }
                        let j = row_off + xx;
                        if valid[j] {
                            let w = wy * if xx == x { 2.0 } else { 1.0 };
                            sum += w * luma[j];
                            wsum += w;
                        }
                    }
                }
                smooth[i] = sum / wsum;
            }
        }
        for y in 0..height {
            for x in 0..width {
                let i = y * width + x;
                if !valid[i] {
                    continue;
                }
                let has_l = x > 0 && valid[i - 1];
                let has_r = x + 1 < width && valid[i + 1];
                let gx = if has_l && has_r {
                    0.5 * (smooth[i + 1] - smooth[i - 1])
                } else if has_r {
                    smooth[i + 1] - smooth[i]
                } else if has_l {
                    smooth[i] - smooth[i - 1]
                } else {
                    0.0
                };
                let has_t = y > 0 && valid[i - width];
                let has_b = y + 1 < height && valid[i + width];
                let gy = if has_t && has_b {
                    0.5 * (smooth[i + width] - smooth[i - width])
                } else if has_b {
                    smooth[i + width] - smooth[i]
                } else if has_t {
                    smooth[i] - smooth[i - width]
                } else {
                    0.0
                };
                pix[i][3] = gx;
                pix[i][4] = gy;
            }
        }
        let mut bilinear = vec![false; pix.len()];
        for y in 0..height - 1 {
            for x in 0..width - 1 {
                let i = y * width + x;
                bilinear[i] = valid[i] && valid[i + 1] && valid[i + width] && valid[i + width + 1];
            }
        }
        Self {
            width,
            height,
            focal: (pose.focal / shrink) as f32,
            cx: ((pose.cx - left) / shrink) as f32,
            cy: ((pose.cy - top) / shrink) as f32,
            pix,
            valid,
            bilinear,
        }
    }

    fn ray(&self, x: f32, y: f32) -> F3 {
        [(x - self.cx) / self.focal, (y - self.cy) / self.focal, 1.0]
    }

    fn ray_at(&self, i: usize) -> F3 {
        self.ray((i % self.width) as f32, (i / self.width) as f32)
    }

    fn pixel(&self, ray: F3) -> [f32; 2] {
        let scale = self.focal / ray[2];
        [self.cx + scale * ray[0], self.cy + scale * ray[1]]
    }

    fn index(&self, u: f32, v: f32) -> Option<usize> {
        if u >= 0.0 && v >= 0.0 && u < self.width as f32 && v < self.height as f32 {
            Some(v as usize * self.width + u as usize)
        } else {
            None
        }
    }

    #[inline]
    fn sample_rgb(&self, u: f32, v: f32) -> Option<[f32; 3]> {
        if !(u >= 0.0 && v >= 0.0 && u < (self.width - 1) as f32 && v < (self.height - 1) as f32) {
            return None;
        }
        let iu = u as usize;
        let iv = v as usize;
        let i = iv * self.width + iu;
        if !self.bilinear[i] {
            return None;
        }
        let j = i + self.width;
        let x = u - iu as f32;
        let y = v - iv as f32;
        let ox = 1.0 - x;
        let oy = 1.0 - y;
        let w00 = ox * oy;
        let w10 = x * oy;
        let w01 = ox * y;
        let w11 = x * y;
        let p00 = self.pix[i];
        let p10 = self.pix[i + 1];
        let p01 = self.pix[j];
        let p11 = self.pix[j + 1];
        Some([
            p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
            p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
            p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
        ])
    }

    #[inline]
    fn sample_pix(&self, u: f32, v: f32) -> Option<[f32; 5]> {
        if !(u >= 0.0 && v >= 0.0 && u < (self.width - 1) as f32 && v < (self.height - 1) as f32) {
            return None;
        }
        let iu = u as usize;
        let iv = v as usize;
        let i = iv * self.width + iu;
        if !self.bilinear[i] {
            return None;
        }
        let j = i + self.width;
        let x = u - iu as f32;
        let y = v - iv as f32;
        let ox = 1.0 - x;
        let oy = 1.0 - y;
        let w00 = ox * oy;
        let w10 = x * oy;
        let w01 = ox * y;
        let w11 = x * y;
        let p00 = self.pix[i];
        let p10 = self.pix[i + 1];
        let p01 = self.pix[j];
        let p11 = self.pix[j + 1];
        Some([
            p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
            p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
            p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
            p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11,
            p00[4] * w00 + p10[4] * w10 + p01[4] * w01 + p11[4] * w11,
        ])
    }
}

struct View<'a> {
    pose: &'a CameraPose,
    img: Img,
    levels: [Level; LEVELS],
    center: V3,
    inverse: [f64; 9],
}

struct Source {
    index: usize,
    rotation: [f32; 9],
    inverse: [f32; 9],
    translation: F3,
}

impl Source {
    fn to_source(&self, ray: F3, inverse_depth: f32) -> F3 {
        let rotated = rotate(&self.rotation, ray);
        std::array::from_fn(|k| rotated[k] + self.translation[k] * inverse_depth)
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
    r: f32,
    g: f32,
    b: f32,
    gx: f32,
    gy: f32,
    weight: f32,
}

struct PatchData {
    samples: [Sample; PATCH.len()],
    count: usize,
    w_sum: f32,
    a_r: f32,
    a_g: f32,
    a_b: f32,
    aa_rgb: f32,
    ga2: f32,
    max_var_bound: f32,
}

fn dot32(a: F3, b: F3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normal_cos(a: F3, b: F3) -> f32 {
    dot32(a, b) / (dot32(a, a) * dot32(b, b)).sqrt()
}

fn rotate(m: &[f32; 9], v: F3) -> F3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn patch(level: &Level, x: usize, y: usize, dilation: i32) -> PatchData {
    let mut samples = [Sample::default(); PATCH.len()];
    let mut count = 0;
    let center = level.pix[y * level.width + x];
    let pitch = dilation as f32 / level.focal;
    let mut w_sum = 0.0_f32;
    let mut a_r = 0.0_f32;
    let mut a_g = 0.0_f32;
    let mut a_b = 0.0_f32;
    let mut aa_rgb = 0.0_f32;
    let mut ga2 = 0.0_f32;
    let mut min_c = [f32::INFINITY; 3];
    let mut max_c = [f32::NEG_INFINITY; 3];
    for (dx, dy) in PATCH {
        let u = x as i32 + dx * dilation;
        let v = y as i32 + dy * dilation;
        if u < 0 || v < 0 || u as usize >= level.width || v as usize >= level.height {
            continue;
        }
        let i = v as usize * level.width + u as usize;
        if !level.valid[i] {
            continue;
        }
        let p = level.pix[i];
        let dr = p[0] - center[0];
        let dg = p[1] - center[1];
        let db = p[2] - center[2];
        let color_d2 = (dr * dr + dg * dg + db * db) * 3.0;
        let weight = 1.0 / (1.0 + (dx * dx + dy * dy) as f32 * 0.16 + color_d2);
        samples[count] = Sample {
            dx: dx as f32 * pitch,
            dy: dy as f32 * pitch,
            r: p[0],
            g: p[1],
            b: p[2],
            gx: p[3],
            gy: p[4],
            weight,
        };
        w_sum += weight;
        a_r += weight * p[0];
        a_g += weight * p[1];
        a_b += weight * p[2];
        aa_rgb += weight * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        ga2 += weight * (p[3] * p[3] + p[4] * p[4]);
        for k in 0..3 {
            min_c[k] = min_c[k].min(p[k]);
            max_c[k] = max_c[k].max(p[k]);
        }
        count += 1;
    }
    let max_var_bound = if count > 1 {
        let s0 = max_c[0] - min_c[0];
        let s1 = max_c[1] - min_c[1];
        let s2 = max_c[2] - min_c[2];
        (s0 * s0 + s1 * s1 + s2 * s2) * (1.0 / 10.0)
    } else {
        0.0
    };
    PatchData {
        samples,
        count,
        w_sum,
        a_r,
        a_g,
        a_b,
        aa_rgb,
        ga2,
        max_var_bound,
    }
}

#[inline]
fn photo_cost<const USE_GRAD: bool>(
    image: &Level,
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
    let inv_cz = 1.0 / center[2];
    let cx_n = center[0] * inv_cz;
    let cy_n = center[1] * inv_cz;
    let cu_px = image.cx + image.focal * cx_n;
    let cv_px = image.cy + image.focal * cy_n;
    if !(cu_px >= 0.0
        && cv_px >= 0.0
        && cu_px < (image.width - 1) as f32
        && cv_px < (image.height - 1) as f32)
    {
        return MAX_COST;
    }
    if !image.bilinear[cv_px as usize * image.width + cu_px as usize] {
        return MAX_COST;
    }
    let scale_x = plane.normal[0] * plane_scale;
    let scale_y = plane.normal[1] * plane_scale;
    let dx: F3 = [
        source.rotation[0] + source.translation[0] * scale_x,
        source.rotation[3] + source.translation[1] * scale_x,
        source.rotation[6] + source.translation[2] * scale_x,
    ];
    let dy: F3 = [
        source.rotation[1] + source.translation[0] * scale_y,
        source.rotation[4] + source.translation[1] * scale_y,
        source.rotation[7] + source.translation[2] * scale_y,
    ];
    let j_ux = dx[0] - cx_n * dx[2];
    let j_vx = dx[1] - cy_n * dx[2];
    let j_uy = dy[0] - cx_n * dy[2];
    let j_vy = dy[1] - cy_n * dy[2];
    let cu = image.focal * center[0] + image.cx * center[2];
    let cv = image.focal * center[1] + image.cy * center[2];
    let cw = center[2];
    let dux = image.focal * dx[0] + image.cx * dx[2];
    let dvx = image.focal * dx[1] + image.cy * dx[2];
    let dwx = dx[2];
    let duy = image.focal * dy[0] + image.cx * dy[2];
    let dvy = image.focal * dy[1] + image.cy * dy[2];
    let dwy = dy[2];

    let mut w = pd.w_sum;
    let mut ar = pd.a_r;
    let mut ag = pd.a_g;
    let mut ab = pd.a_b;
    let mut aa = pd.aa_rgb;
    let mut ga2 = pd.ga2;

    let mut br = 0.0_f32;
    let mut bg = 0.0_f32;
    let mut bb = 0.0_f32;
    let mut bb_rgb = 0.0_f32;
    let mut cross_rgb = 0.0_f32;
    let mut gb2 = 0.0_f32;
    let mut cross_g = 0.0_f32;
    let mut support = 0usize;

    for s in &pd.samples[..pd.count] {
        let qw = cw + dwx * s.dx + dwy * s.dy;
        if qw > 0.0 {
            let inv_qw = 1.0 / qw;
            let u = (cu + dux * s.dx + duy * s.dy) * inv_qw;
            let v = (cv + dvx * s.dx + dvy * s.dy) * inv_qw;
            if USE_GRAD {
                if let Some(p) = image.sample_pix(u, v) {
                    let sw = s.weight;
                    br += sw * p[0];
                    bg += sw * p[1];
                    bb += sw * p[2];
                    bb_rgb += sw * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
                    cross_rgb += sw * (s.r * p[0] + s.g * p[1] + s.b * p[2]);
                    let wgx = j_ux * p[3] + j_vx * p[4];
                    let wgy = j_uy * p[3] + j_vy * p[4];
                    gb2 += sw * (wgx * wgx + wgy * wgy);
                    cross_g += sw * (s.gx * wgx + s.gy * wgy);
                    support += 1;
                    continue;
                }
            } else if let Some(p) = image.sample_rgb(u, v) {
                let sw = s.weight;
                br += sw * p[0];
                bg += sw * p[1];
                bb += sw * p[2];
                bb_rgb += sw * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
                cross_rgb += sw * (s.r * p[0] + s.g * p[1] + s.b * p[2]);
                support += 1;
                continue;
            }
        }
        let sw = s.weight;
        w -= sw;
        ar -= sw * s.r;
        ag -= sw * s.g;
        ab -= sw * s.b;
        aa -= sw * (s.r * s.r + s.g * s.g + s.b * s.b);
        if USE_GRAD {
            ga2 -= sw * (s.gx * s.gx + s.gy * s.gy);
        }
    }
    if support < 8 || support * 3 < pd.count * 2 || w <= 0.0 {
        return MAX_COST;
    }
    let inv_w = 1.0 / w;
    let va = (aa - (ar * ar + ag * ag + ab * ab) * inv_w).max(0.0);
    let vb = (bb_rgb - (br * br + bg * bg + bb * bb) * inv_w).max(0.0);
    if va.min(vb) < 2.5 * min_variance * w {
        return MAX_COST;
    }
    let cov = cross_rgb - (ar * br + ag * bg + ab * bb) * inv_w;
    let zncc = (cov / (va * vb).sqrt()).clamp(-1.0, 1.0);
    let cost_rgb = 1.0 - zncc;
    let cost = if USE_GRAD {
        let ga2 = ga2.max(0.0);
        let g_weight = 0.09 * (ga2 / (ga2 + 6.0 * min_variance * w));
        if g_weight > 1e-4 {
            let g_den = (ga2 * gb2).sqrt();
            let ncc_g = if g_den > 1e-9 {
                (cross_g / g_den).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            (1.0 - g_weight) * cost_rgb + g_weight * (1.0 - ncc_g)
        } else {
            cost_rgb
        }
    } else {
        cost_rgb
    };
    cost + 0.16 * (1.0 - support as f32 / pd.count as f32)
}

struct Evidence {
    inverse_depth: f32,
    source_ray: F3,
    normal: F3,
    cost: f32,
    depth_error: f32,
}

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

fn back_projection(reference: &Level, source: &Source, observed: &Evidence, x: f32, y: f32) -> f32 {
    let shifted = std::array::from_fn(|k| {
        observed.source_ray[k] - source.translation[k] * observed.inverse_depth
    });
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
    prior: Option<&'a [Vec<Plane>]>,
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
        let mut ranked = [(0.0, 0); MAX_SOURCES];
        for (i, source) in self.sources.iter().enumerate() {
            let q = source.to_source(ray, seed.inverse_depth);
            let image = &self.views[source.index].levels[self.level];
            let [u, v] = image.pixel(q);
            let valid = q[2] > 0.0 && image.index(u, v).is_some_and(|j| image.bilinear[j]);
            let mut cost = if valid { 0.4 } else { 1.0 };
            if valid {
                if let Some(prior) = self.prior {
                    let coarse = &self.views[source.index].levels[self.level - 1];
                    if let Some(found) = evidence(
                        coarse,
                        &prior[source.index],
                        q,
                        seed.inverse_depth,
                        self.config.max_evidence_cost,
                    ) {
                        cost = (found.depth_error * 10.0).min(0.7) + 0.25 * found.cost;
                    }
                }
            }
            ranked[i] = (cost, i);
        }
        let count = self.sources.len();
        ranked[..count].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let used = if self.level == 0 {
            count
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
        let mut best = [MAX_COST; 3];
        for &i in pixel.sources {
            let source = &self.sources[i];
            let image = &self.views[source.index].levels[self.level];
            let q = source.to_source(pixel.ray, plane.inverse_depth);
            let mut cost = if self.level == 0 {
                photo_cost::<false>(
                    image,
                    source,
                    q,
                    plane,
                    plane_scale,
                    pixel.patch,
                    self.config.min_variance,
                )
            } else {
                photo_cost::<true>(
                    image,
                    source,
                    q,
                    plane,
                    plane_scale,
                    pixel.patch,
                    self.config.min_variance,
                )
            };
            if cost >= MAX_COST {
                continue;
            }
            if let Some(prior) = self.prior {
                let coarse = &self.views[source.index].levels[self.level - 1];
                cost += if let Some(found) = evidence(
                    coarse,
                    &prior[source.index],
                    q,
                    plane.inverse_depth,
                    self.config.max_evidence_cost,
                ) {
                    let angle = normal_cos(rotate(&source.rotation, plane.normal), found.normal);
                    let back = back_projection(
                        self.reference,
                        source,
                        &found,
                        pixel.x as f32,
                        pixel.y as f32,
                    );
                    0.12 * (found.depth_error / 0.018).min(1.0)
                        + 0.06 * (back / 2.0).min(1.0)
                        + 0.06 * (1.0 - angle.clamp(0.0, 1.0))
                } else {
                    0.09
                };
            }
            if cost < best[2] {
                best[2] = cost;
                if best[2] < best[1] {
                    best.swap(1, 2);
                }
                if best[1] < best[0] {
                    best.swap(0, 1);
                }
            }
        }
        if best[2] < MAX_COST {
            0.52 * best[0] + 0.32 * best[1] + 0.16 * best[2]
        } else if best[1] < MAX_COST {
            0.64 * best[0] + 0.36 * best[1] + 0.012
        } else if best[0] < MAX_COST {
            best[0] + if self.sources.len() > 1 { 0.10 } else { 0.0 }
        } else {
            MAX_COST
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
        prior: previous.filter(|_| level + 1 == LEVELS),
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
    let disparity_step = 1.0 / (image.focal * baseline);
    let sweeps = [5, 2, 2][level];
    for sweep in 0..=sweeps {
        let reverse = sweep % 2 == 0;
        let dilation = if level > 0 && image.width.max(image.height) >= 220 {
            2
        } else {
            1
        };
        for yi in 0..image.height {
            let y = if reverse { image.height - 1 - yi } else { yi };
            for xi in 0..image.width {
                let x = if reverse { image.width - 1 - xi } else { xi };
                let i = y * image.width + x;
                if !image.valid[i] {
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
                let mut pd = patch(image, x, y, dilation);
                if dilation > 1 && pd.count < 14 {
                    let compact = patch(image, x, y, 1);
                    if compact.count > pd.count {
                        pd = compact;
                    }
                }
                if pd.count < 8 || pd.max_var_bound < config.min_variance {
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
                let eval_plane = |best: &mut Plane, depth: f32, normal: F3| -> f32 {
                    if depth >= range[0] && depth <= range[1] {
                        let mut p = Plane {
                            inverse_depth: depth,
                            normal,
                            cost: MAX_COST,
                        };
                        p.cost = matcher.score(p, &pixel);
                        if p.cost < best.cost {
                            *best = p;
                        }
                        p.cost
                    } else {
                        MAX_COST
                    }
                };
                if sweep == 0 {
                    let mut last = Plane::INVALID;
                    for p in candidates.into_iter().take(if level == 1 { 4 } else { 2 }) {
                        if p.inverse_depth > 0.0
                            && ((p.inverse_depth - last.inverse_depth).abs()
                                > disparity_step * 0.15
                                || normal_cos(p.normal, last.normal) < 0.98)
                        {
                            eval_plane(&mut best, p.inverse_depth, p.normal);
                            last = p;
                        }
                    }
                    if best.cost > 0.32 || level == 0 {
                        if let Some((hi, n)) = front_seed {
                            eval_plane(&mut best, hi, n);
                        }
                        eval_plane(&mut best, seed, Plane::INVALID.normal);
                        let steps = if level == 0 { config.init_steps_l0 } else { 2 };
                        for step in 0..steps {
                            let t = (step as f32 + rng.next_f64() as f32) / steps as f32;
                            eval_plane(
                                &mut best,
                                range[0] + (range[1] - range[0]) * t,
                                Plane::INVALID.normal,
                            );
                        }
                    }
                } else {
                    let delta = if reverse { 1.0 } else { -1.0 };
                    for (u, v) in [(x as f32 + delta, y as f32), (x as f32, y as f32 + delta)] {
                        if let Some(j) = image.index(u, v) {
                            let p = planes[j];
                            let depth = p.at(image.ray(u, v), ray);
                            if (depth - best.inverse_depth).abs() > disparity_step * 0.10
                                || normal_cos(p.normal, best.normal) < 0.992
                            {
                                eval_plane(&mut best, depth, p.normal);
                            }
                        }
                    }
                    if best.inverse_depth > 0.0 {
                        let perturb = |rng: &mut Rng| rng.range(-1.0, 1.0) as f32;
                        let d = best.inverse_depth;
                        let n = best.normal;
                        if level < 2 {
                            let radius = if level == 0 {
                                span * 0.40_f32.powi(sweep) + 0.5 * disparity_step
                            } else {
                                disparity_step * 0.7_f32.powi(sweep - 1)
                            };
                            let slope = [0.5, 0.22][level] * 0.73_f32.powi(sweep - 1);
                            let tilted = [
                                (n[0] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                                (n[1] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                                1.0,
                            ];
                            let c0 = best.cost;
                            let cm = eval_plane(&mut best, d - radius, n);
                            let cp = eval_plane(&mut best, d + radius, n);
                            if level == 1 && sweep == sweeps && c0 < cm && c0 < cp {
                                let denom = cm - 2.0 * c0 + cp;
                                if denom > 1e-6 {
                                    let shift = (0.5 * radius * (cm - cp) / denom)
                                        .clamp(-0.85 * radius, 0.85 * radius);
                                    if shift.abs() > 0.04 * disparity_step {
                                        eval_plane(&mut best, d + shift, n);
                                    }
                                }
                            }
                            let d_now = best.inverse_depth;
                            eval_plane(
                                &mut best,
                                d_now + radius * 0.45 * perturb(&mut rng),
                                tilted,
                            );
                        } else if sweep == 1 {
                            let slope = 0.14;
                            let tilted = [
                                (n[0] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                                (n[1] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                                1.0,
                            ];
                            eval_plane(
                                &mut best,
                                d + 0.50 * disparity_step * perturb(&mut rng),
                                tilted,
                            );
                        } else if best.cost <= config.max_plane_cost + 0.06 {
                            let h = 0.45 * disparity_step;
                            let c0 = best.cost;
                            let d0 = best.inverse_depth;
                            let n0 = best.normal;
                            let cm = eval_plane(&mut best, d0 - h, n0);
                            let cp = eval_plane(&mut best, d0 + h, n0);
                            let denom = cm - 2.0 * c0 + cp;
                            if c0 < cm && c0 < cp && denom > 1e-6 {
                                let shift = (0.5 * h * (cm - cp) / denom)
                                    .clamp(-0.85 * h, 0.85 * h);
                                if shift.abs() > 0.025 * disparity_step {
                                    eval_plane(&mut best, d0 + shift, n0);
                                }
                            } else if best.inverse_depth != d0 {
                                let d_win = best.inverse_depth;
                                let c_win = best.cost;
                                let d_mid = 0.5 * (d0 + d_win);
                                let c_mid = eval_plane(&mut best, d_mid, n0);
                                if c_mid < c0 && c_mid < c_win {
                                    let denom2 = c0 - 2.0 * c_mid + c_win;
                                    if denom2 > 1e-6 {
                                        let h2 = 0.5 * (d_win - d0);
                                        let shift = (0.5 * h2 * (c0 - c_win) / denom2)
                                            .clamp(-0.85 * h2.abs(), 0.85 * h2.abs());
                                        if shift.abs() > 0.02 * disparity_step {
                                            eval_plane(&mut best, d_mid + shift, n0);
                                        }
                                    }
                                }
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
            .is_some_and(|i| level.valid[i])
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
            if !level.valid[v * level.width + u] {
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
                .is_some_and(|i| destination.valid[i])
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

fn neighbours(
    views: &[View<'_>],
    index: usize,
    inverse_depth: f32,
    shared: &[Vec<usize>],
    limit: usize,
) -> Vec<Source> {
    let view = &views[index];
    let z = 1.0 / inverse_depth as f64;
    let forward = row(&view.pose.r_w2c, 2);
    let target = std::array::from_fn(|k| view.center[k] + z * forward[k]);
    let mut ranked = Vec::new();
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
        let above = (degrees - 45.0).max(0.0);
        let angle_weight =
            1.0 / (1.0 + 0.055 * (degrees - 12.0).abs() + 0.21 * below + 0.22 * above);
        let merit = angle_weight * (0.08 + overlap).sqrt() * (1.0 + 0.22 * (tracks as f64).ln_1p());
        ranked.push((merit, j, delta));
    }
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(limit)
        .map(|(_, j, delta)| {
            let other = views[j].pose;
            let rotation = mul3(&other.r_w2c, &view.inverse);
            Source {
                index: j,
                rotation: rotation.map(|v| v as f32),
                inverse: tr3(&rotation).map(|v| v as f32),
                translation: mv3(&other.r_w2c, &delta).map(|v| v as f32),
            }
        })
        .collect()
}

fn specimen_neighbours(
    views: &[View<'_>],
    index: usize,
    hull_center: V3,
    limit: usize,
) -> Vec<Source> {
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
        if !(4.0..=45.0).contains(&deg) {
            continue;
        }
        let (overlap, _) = frustum_overlap(view, other, z);
        if overlap < 0.15 {
            continue;
        }
        let below = (7.0 - deg).max(0.0);
        let above = (deg - 26.0).max(0.0);
        let angle_w = 1.0 / (1.0 + 0.05 * (deg - 13.0).abs() + 0.24 * below + 0.14 * above);
        let merit = angle_w * (0.1 + overlap).sqrt();
        let rel = mv3(&view.pose.r_w2c, &sub(&other.center, &view.center));
        let az = rel[1].atan2(rel[0]);
        candidates.push((merit, az, j, delta));
    }
    let mut picked: Vec<(f64, usize, V3)> = Vec::new();
    while picked.len() < limit && !candidates.is_empty() {
        let best_idx = candidates
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                let score = |c: &(f64, f64, usize, V3)| {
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
        let (_, az, j, delta) = candidates.swap_remove(best_idx);
        picked.push((az, j, delta));
    }
    picked
        .into_iter()
        .map(|(_, j, delta)| {
            let other = views[j].pose;
            let rotation = mul3(&other.r_w2c, &view.inverse);
            Source {
                index: j,
                rotation: rotation.map(|v| v as f32),
                inverse: tr3(&rotation).map(|v| v as f32),
                translation: mv3(&other.r_w2c, &delta).map(|v| v as f32),
            }
        })
        .collect()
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

fn filter_depth_map(
    image: &Level,
    sources: &[Source],
    map: &[Plane],
    cost_cap: f32,
) -> Vec<Plane> {
    let baseline = if sources.is_empty() {
        1.0
    } else {
        sources
            .iter()
            .map(|s| dot32(s.translation, s.translation).sqrt())
            .sum::<f32>()
            / sources.len() as f32
    };
    let disparity_step = if baseline > 1e-8 {
        1.0 / (image.focal * baseline)
    } else {
        0.0
    };
    let cleaned: Vec<Plane> = map
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            if p.cost > cost_cap {
                return Plane::INVALID;
            }
            let (x, y) = (i % image.width, i / image.width);
            let ray = image.ray_at(i);
            let mut local = [Plane::INVALID; 9];
            let mut count = 0;
            for v in y.saturating_sub(1)..=(y + 1).min(image.height - 1) {
                for u in x.saturating_sub(1)..=(x + 1).min(image.width - 1) {
                    let j = v * image.width + u;
                    let q = map[j];
                    if q.cost <= cost_cap {
                        let depth = q.at(image.ray_at(j), ray);
                        if depth > 0.0 {
                            local[count] = Plane {
                                inverse_depth: depth,
                                ..q
                            };
                            count += 1;
                        }
                    }
                }
            }
            if count < 4 {
                return Plane::INVALID;
            }
            let (_, median, _) = local[..count].select_nth_unstable_by(count / 2, |a, b| {
                a.inverse_depth.total_cmp(&b.inverse_depth)
            });
            let median = *median;
            let diff_tol = (0.020 * median.inverse_depth).max(2.0 * disparity_step);
            if (p.inverse_depth - median.inverse_depth).abs() > diff_tol {
                if local[..count]
                    .iter()
                    .filter(|q| {
                        (p.inverse_depth - q.inverse_depth).abs()
                            < (0.010 * p.inverse_depth).max(1.2 * disparity_step)
                    })
                    .count()
                    < 3
                {
                    return Plane::INVALID;
                }
                return p;
            }
            if median.cost <= p.cost + 0.045 {
                median
            } else {
                p
            }
        })
        .collect();

    cleaned
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            if p.cost > cost_cap {
                return Plane::INVALID;
            }
            let (x, y) = (i % image.width, i / image.width);
            let ray = image.ray_at(i);
            let d0 = p.inverse_depth;
            let n0 = p.normal;
            let sigma_d = (0.0075 * d0).max(0.85 * disparity_step).max(1e-7);
            let max_diff = 2.4 * sigma_d;
            let inv_2sd2 = 0.5 / (sigma_d * sigma_d);
            let inv_2ss2 = 0.5 / (1.35_f32 * 1.35_f32);
            let mut w_sum = 0.0_f32;
            let mut d_sum = 0.0_f32;
            let mut nx_sum = 0.0_f32;
            let mut ny_sum = 0.0_f32;
            let mut nz_sum = 0.0_f32;
            let mut inliers = 0usize;
            for v in y.saturating_sub(2)..=(y + 2).min(image.height - 1) {
                let dy = v as i32 - y as i32;
                let row_off = v * image.width;
                for u in x.saturating_sub(2)..=(x + 2).min(image.width - 1) {
                    let j = row_off + u;
                    let q = cleaned[j];
                    if q.cost > cost_cap {
                        continue;
                    }
                    let dq = q.at(image.ray_at(j), ray);
                    if dq <= 0.0 {
                        continue;
                    }
                    let dd = (dq - d0).abs();
                    if dd > max_diff {
                        continue;
                    }
                    let ncos = normal_cos(q.normal, n0);
                    if ncos < 0.80 {
                        continue;
                    }
                    let dx = u as i32 - x as i32;
                    let r2 = (dx * dx + dy * dy) as f32;
                    let ws = (-r2 * inv_2ss2).exp();
                    let wd = (-(dd * dd) * inv_2sd2).exp();
                    let wc = 1.0 / ((0.04 + q.cost) * (0.04 + q.cost));
                    let w = ws * wd * (ncos * ncos) * wc;
                    let nlen = dot32(q.normal, q.normal).sqrt().max(1e-6);
                    w_sum += w;
                    d_sum += w * dq;
                    nx_sum += w * (q.normal[0] / nlen);
                    ny_sum += w * (q.normal[1] / nlen);
                    nz_sum += w * (q.normal[2] / nlen);
                    inliers += 1;
                }
            }
            if inliers < 4 || w_sum <= 0.0 || nz_sum <= 1e-6 {
                return p;
            }
            let new_d = d_sum / w_sum;
            let new_n = [
                (nx_sum / nz_sum).clamp(-2.5, 2.5),
                (ny_sum / nz_sum).clamp(-2.5, 2.5),
                1.0,
            ];
            if dot32(new_n, ray) < 0.15 {
                return p;
            }
            Plane {
                inverse_depth: new_d,
                normal: new_n,
                cost: p.cost,
            }
        })
        .collect()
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

struct DilatedMask<'a> {
    pose: &'a CameraPose,
    width: usize,
    height: usize,
    fg: Vec<u8>,
}

impl<'a> DilatedMask<'a> {
    fn new(pose: &'a CameraPose, mask: &MaskImage, radius: usize) -> Self {
        let w = mask.width as usize;
        let h = mask.height as usize;
        let mut horiz = vec![0u8; w * h];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                if mask.foreground[row + x] != 0 {
                    let lo = x.saturating_sub(radius);
                    let hi = (x + radius).min(w - 1);
                    horiz[row + lo..=row + hi].fill(1);
                }
            }
        }
        let mut fg = vec![0u8; w * h];
        for y in 0..h {
            let lo = y.saturating_sub(radius);
            let hi = (y + radius).min(h - 1);
            for yy in lo..=hi {
                let src = &horiz[yy * w..yy * w + w];
                let dst = &mut fg[y * w..y * w + w];
                for x in 0..w {
                    dst[x] |= src[x];
                }
            }
        }
        Self {
            pose,
            width: w,
            height: h,
            fg,
        }
    }

    #[inline]
    fn contains(&self, x: i64, y: i64) -> bool {
        self.fg[y as usize * self.width + x as usize] != 0
    }
}

fn dilated_silhouette_ok(xyz: &V3, masks: &[DilatedMask<'_>]) -> bool {
    let total = masks.len();
    let max_fail = (total * 4) / 100;
    let mut in_frame = 0usize;
    let mut fails = 0usize;
    for m in masks {
        if let Some([u, v]) = m.pose.project(xyz) {
            let x = u.round() as i64;
            let y = v.round() as i64;
            if x >= 0 && y >= 0 && (x as usize) < m.width && (y as usize) < m.height {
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
    xyz: &V3,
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
        let view = &views[vi];
        let c = view.pose.to_camera(xyz);
        if c[2] <= 1e-4 {
            continue;
        }
        let img = &view.levels[level];
        let [u, v] = img.pixel(c.map(|x| x as f32));
        let Some(idx) = img.index(u.round(), v.round()) else {
            continue;
        };
        checked += 1;
        let b = &bounds[vi][level];
        let inv_min = b.inv_min[idx];
        let inv_max = b.inv_max[idx];
        let ok = if inv_min > 0.0 && inv_max >= inv_min {
            let z = c[2] as f32;
            let z_front = 1.0 / inv_max;
            let z_back = 1.0 / inv_min;
            z >= z_front - hull_tol && z <= z_back + hull_tol
        } else {
            false
        };
        if !ok {
            fails += 1;
            if fails > max_fail {
                return false;
            }
        }
    }
    checked > 0 && (checked - fails) * 100 >= checked * 94
}

fn consistent_points(
    views: &[View<'_>],
    sources: &[Source],
    maps: &[Vec<Plane>],
    level: usize,
    index: usize,
    masks: &[(&CameraPose, &MaskImage)],
    config: MvsConfig,
) -> Vec<(DensePoint, f64, f32, usize, f32)> {
    let view = &views[index];
    let image = &view.levels[level];
    let mut points = Vec::new();
    let required = if config.specimen {
        config.min_support.min(sources.len())
    } else if sources.len() >= 5 {
        3
    } else {
        2
    };
    for (i, &plane) in maps[index].iter().enumerate() {
        if plane.cost > config.max_plane_cost {
            continue;
        }
        let (x, y) = ((i % image.width) as f32, (i / image.width) as f32);
        let ray = image.ray(x, y);
        let depth = 1.0 / f64::from(plane.inverse_depth);
        let world = world_point(view, ray, depth);
        let reference_normal = mv3(&view.inverse, &unit(&plane.normal.map(f64::from)));
        let direction = unit(&sub(&world, &view.center));
        let ref_view_cos = dot(&reference_normal, &direction).clamp(0.18, 1.0);
        let reference_variance = center_variance(view.pose, &direction);
        let pitch = depth / f64::from(image.focal);
        let mut weight_sum = 0.0;
        let mut position = [0.0; 3];
        let mut normal = [0.0; 3];
        let mut uncertainty = 0.0;
        let mut support = 0usize;
        let mut obs_off = [[0.0_f64; 3]; 16];
        let mut obs_nrm = [[0.0_f64; 3]; 16];
        let mut obs_w = [0.0_f64; 16];
        for source in sources {
            let other = &views[source.index];
            let q = source.to_source(ray, plane.inverse_depth);
            let Some(found) = evidence(
                &other.levels[level],
                &maps[source.index],
                q,
                plane.inverse_depth,
                config.max_evidence_cost,
            ) else {
                continue;
            };
            if found.depth_error >= config.max_depth_error
                || back_projection(image, source, &found, x, y) >= config.max_back_proj_px
            {
                continue;
            }
            let other_normal = mv3(&other.inverse, &unit(&found.normal.map(f64::from)));
            if dot(&reference_normal, &other_normal) <= config.min_normal_cos {
                continue;
            }
            let other_point = world_point(
                other,
                found.source_ray,
                1.0 / f64::from(found.inverse_depth),
            );
            let offset = sub(&other_point, &world);
            let other_dir = unit(&sub(&world, &other.center));
            let cosine = dot(&direction, &other_dir).clamp(-1.0, 1.0);
            let sine_squared = (1.0 - cosine * cosine).max(1e-5);
            let other_view_cos = dot(&other_normal, &other_dir).clamp(0.18, 1.0);
            let cos_factor = (ref_view_cos * other_view_cos).max(0.04);
            let variance = (pitch * (0.12 + f64::from(plane.cost + found.cost))).powi(2)
                / (sine_squared * cos_factor)
                + reference_variance
                + center_variance(other.pose, &direction);
            let weight = 1.0 / variance.max(1e-18);
            for k in 0..3 {
                position[k] += weight * offset[k];
                normal[k] += weight * other_normal[k];
            }
            uncertainty += weight * dot(&offset, &offset);
            weight_sum += weight;
            if support < obs_off.len() {
                obs_off[support] = offset;
                obs_nrm[support] = other_normal;
                obs_w[support] = weight;
            }
            support += 1;
        }
        let enough = if config.specimen {
            support >= required || (support >= 2 && plane.cost <= config.strict_2view_cost)
        } else {
            support >= required
        };
        if !enough {
            continue;
        }
        let covariance = f64::from(support as u32) / weight_sum;
        let reference_weight = weight_sum / f64::from(support as u32);
        weight_sum += reference_weight;
        let mut mean_offset = position.map(|v| v / weight_sum);
        let mut final_wsum = weight_sum;
        let mut final_normal = std::array::from_fn(|k| normal[k] + reference_weight * reference_normal[k]);
        let mut final_unc = uncertainty;
        let stored_n = support.min(obs_off.len());
        if stored_n >= 4 {
            let mut r2s = [0.0_f64; 16];
            for idx_o in 0..stored_n {
                let d = sub(&obs_off[idx_o], &mean_offset);
                r2s[idx_o] = dot(&d, &d);
            }
            let mut sorted = r2s;
            sorted[..stored_n].sort_unstable_by(f64::total_cmp);
            let scale2 = sorted[stored_n / 2].max((0.4 * pitch).powi(2));
            let ref_r2 = dot(&mean_offset, &mean_offset);
            let mut rw_sum = reference_weight / (1.0 + ref_r2 / (2.5 * scale2));
            let mut r_pos = [0.0_f64; 3];
            let mut r_nrm = reference_normal.map(|v| v * rw_sum);
            let mut r_unc = 0.0_f64;
            for idx_o in 0..stored_n {
                let rw = obs_w[idx_o] / (1.0 + r2s[idx_o] / (2.5 * scale2));
                for k in 0..3 {
                    r_pos[k] += rw * obs_off[idx_o][k];
                    r_nrm[k] += rw * obs_nrm[idx_o][k];
                }
                r_unc += rw * dot(&obs_off[idx_o], &obs_off[idx_o]);
                rw_sum += rw;
            }
            if rw_sum > 0.0 {
                mean_offset = r_pos.map(|v| v / rw_sum);
                final_wsum = rw_sum;
                final_normal = r_nrm;
                final_unc = r_unc;
            }
        }
        let xyz = std::array::from_fn(|k| (world[k] + mean_offset[k]) as f32);
        let stored = xyz.map(f64::from);
        if !config.specimen && !foreground_visible(&stored, masks) {
            continue;
        }
        let normal = unit(&final_normal);
        let Some([u, v]) = view.pose.project(&stored) else {
            continue;
        };
        let spread = (final_unc / final_wsum - dot(&mean_offset, &mean_offset)).max(0.0);
        let sigma_m = (spread + covariance + (0.30 * pitch / ref_view_cos).powi(2)).sqrt() as f32;
        let z_fused = view.pose.to_camera(&stored)[2] as f32;
        points.push((
            DensePoint {
                xyz,
                normal: normal.map(|v| -v as f32),
                rgb: view.img.sample(u, v),
                sigma_m,
            },
            pitch,
            plane.cost,
            i,
            z_fused,
        ));
    }
    points
}

fn rasterize_hull_bounds(view: &View<'_>, hull: &VisualHull) -> [HullBounds; LEVELS] {
    let last_level = LEVELS - 1;
    let fine = &view.levels[last_level];
    let n = fine.width * fine.height;
    let mut z_min = vec![f32::INFINITY; n];
    let mut z_max = vec![0.0_f32; n];
    let mut front_n = vec![[0.0_f32, 0.0, 1.0]; n];
    let cam_verts: Vec<([f32; 3], F3)> = hull
        .cloud
        .points
        .iter()
        .map(|p| {
            let c = view.pose.to_camera(&p.xyz.map(f64::from));
            let z = c[2] as f32;
            let [u, v] = if z > 1e-4 {
                fine.pixel(c.map(|x| x as f32))
            } else {
                [-1e6, -1e6]
            };
            let nc = mv3(&view.pose.r_w2c, &p.normal.map(f64::from));
            let sign = if nc[2] <= 0.0 { -1.0 } else { 1.0 };
            let nz = (sign * nc[2]).max(0.25);
            let n_seed = [
                ((sign * nc[0]) / nz).clamp(-2.5, 2.5) as f32,
                ((sign * nc[1]) / nz).clamp(-2.5, 2.5) as f32,
                1.0_f32,
            ];
            ([u, v, z], n_seed)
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
    for _ in 0..2 {
        let prev_min = z_min.clone();
        let prev_max = z_max.clone();
        let prev_n = front_n.clone();
        for py in 0..h {
            for px in 0..w {
                let idx = py * w + px;
                if !fine.valid[idx] || prev_min[idx].is_finite() {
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
                if !coarse.valid[idx] {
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

fn consolidate_surface(
    mut points: Vec<DensePoint>,
    cell: f64,
    passes: usize,
    validate: impl Fn(&V3) -> bool + Sync,
) -> Vec<DensePoint> {
    if points.len() < 16 || !(cell > 0.0 && cell.is_finite()) {
        return points;
    }
    let sigma_floor2 = (0.25 * cell) * (0.25 * cell);
    for pass in 0..passes {
        let r_s = if pass == 0 { 3.2 * cell } else { 2.5 * cell };
        let r_s2 = r_s * r_s;
        let sigma_t = if pass == 0 { 1.6 * cell } else { 1.3 * cell };
        let sigma_n = if pass == 0 { 1.6 * cell } else { 0.9 * cell };
        let max_n = if pass == 0 { 2.6 * cell } else { 1.8 * cell };
        let inv_2st2 = 0.5 / (sigma_t * sigma_t);
        let inv_2sn2 = 0.5 / (sigma_n * sigma_n);
        let inv_r = 1.0 / r_s;
        let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::with_capacity(points.len() / 6);
        for (idx, p) in points.iter().enumerate() {
            let key = p.xyz.map(|v| (f64::from(v) * inv_r).floor() as i64);
            grid.entry(key).or_default().push(idx as u32);
        }
        let next: Vec<DensePoint> = points
            .par_iter()
            .filter_map(|&p| {
                let xi = p.xyz.map(f64::from);
                let ni = unit(&p.normal.map(f64::from));
                let key = xi.map(|v| (v * inv_r).floor() as i64);
                let mut w_sum = 0.0_f64;
                let mut shift_sum = 0.0_f64;
                let mut n_sum = [0.0_f64; 3];
                let mut inliers = 0usize;
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let Some(bucket) = grid.get(&[key[0] + dx, key[1] + dy, key[2] + dz])
                            else {
                                continue;
                            };
                            for &j in bucket {
                                let q = &points[j as usize];
                                let d0 = f64::from(q.xyz[0]) - xi[0];
                                let d1 = f64::from(q.xyz[1]) - xi[1];
                                let d2 = f64::from(q.xyz[2]) - xi[2];
                                let dist2 = d0 * d0 + d1 * d1 + d2 * d2;
                                if dist2 > r_s2 {
                                    continue;
                                }
                                let nj = q.normal.map(f64::from);
                                let ncos = ni[0] * nj[0] + ni[1] * nj[1] + ni[2] * nj[2];
                                if ncos < 0.74 {
                                    continue;
                                }
                                let delta_n = (d0 * (ni[0] + nj[0])
                                    + d1 * (ni[1] + nj[1])
                                    + d2 * (ni[2] + nj[2]))
                                    / (1.0 + ncos);
                                if delta_n.abs() > max_n {
                                    continue;
                                }
                                let dt2 = (dist2 - delta_n * delta_n).max(0.0);
                                let wt = (-dt2 * inv_2st2).exp();
                                let wn = (-(delta_n * delta_n) * inv_2sn2).exp();
                                let sq = f64::from(q.sigma_m);
                                let wc = 1.0 / (sq * sq + sigma_floor2);
                                let w = wt * wn * (ncos * ncos) * wc;
                                w_sum += w;
                                shift_sum += w * delta_n;
                                n_sum[0] += w * nj[0];
                                n_sum[1] += w * nj[1];
                                n_sum[2] += w * nj[2];
                                inliers += 1;
                            }
                        }
                    }
                }
                if pass == 0 && f64::from(p.sigma_m) < 1.5 * cell && inliers < 3 {
                    return None;
                }
                if inliers >= 4 && w_sum > 0.0 {
                    let shift = (shift_sum / w_sum).clamp(-max_n, max_n);
                    let new_xyz = [
                        xi[0] + shift * ni[0],
                        xi[1] + shift * ni[1],
                        xi[2] + shift * ni[2],
                    ];
                    let new_n = if norm(&n_sum) > 1e-9 {
                        unit(&n_sum).map(|v| v as f32)
                    } else {
                        p.normal
                    };
                    if validate(&new_xyz) {
                        return Some(DensePoint {
                            xyz: new_xyz.map(|v| v as f32),
                            normal: new_n,
                            ..p
                        });
                    }
                }
                Some(p)
            })
            .collect();
        points = next;
    }
    points
}

fn fuse_specimen_cloud(
    dense_points: Vec<DensePoint>,
    verified_depths: &[Vec<f32>],
    views: &[View<'_>],
    hull: &VisualHull,
    cell: f64,
) -> (DenseCloud, String) {
    let last_level = LEVELS - 1;
    let dense_count = dense_points.len();
    if dense_count < 200 {
        return (
            hull.cloud.clone(),
            format!("specimen dense: only {dense_count} dense points, kept visual hull"),
        );
    }
    let cover_radius = (hull.voxel_size_m * 3.5).max(cell * 2.5);
    let cover_r2 = cover_radius * cover_radius;
    let mut dense_grid: HashMap<[i64; 3], Vec<[f32; 3]>> = HashMap::new();
    for p in &dense_points {
        let key = p.xyz.map(|v| (f64::from(v) / cover_radius).floor() as i64);
        dense_grid.entry(key).or_default().push(p.xyz);
    }
    let carve_margin = (hull.voxel_size_m * 4.5) as f32;
    let status: Vec<u8> = hull
        .cloud
        .points
        .par_iter()
        .map(|h| {
            let h_xyz = h.xyz.map(f64::from);
            let h_nrm = h.normal.map(f64::from);
            let mut carve_votes = 0usize;
            for (vi, view) in views.iter().enumerate() {
                let to_cam = unit(&sub(&view.center, &h_xyz));
                if dot(&h_nrm, &to_cam) < 0.30 {
                    continue;
                }
                let c = view.pose.to_camera(&h_xyz);
                if c[2] <= 1e-4 {
                    continue;
                }
                let level = &view.levels[last_level];
                let [u, v] = level.pixel(c.map(|x| x as f32));
                let ux = u.round() as i32;
                let vy = v.round() as i32;
                if ux < 1
                    || vy < 1
                    || ux + 1 >= level.width as i32
                    || vy + 1 >= level.height as i32
                {
                    continue;
                }
                let depth_map = &verified_depths[vi];
                let mut valid_n = 0usize;
                let mut min_zd = f32::INFINITY;
                for dy in -1..=1 {
                    let row_off = (vy + dy) as usize * level.width;
                    for dx in -1..=1 {
                        let zd = depth_map[row_off + (ux + dx) as usize];
                        if zd > 0.0 {
                            valid_n += 1;
                            if zd < min_zd {
                                min_zd = zd;
                            }
                        }
                    }
                }
                if valid_n >= 5 && (c[2] as f32) < min_zd - carve_margin {
                    carve_votes += 1;
                    if carve_votes >= 2 {
                        return 2;
                    }
                }
            }
            let key = h.xyz.map(|v| (f64::from(v) / cover_radius).floor() as i64);
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(bucket) = dense_grid.get(&[key[0] + dx, key[1] + dy, key[2] + dz])
                        {
                            for q in bucket {
                                let d0 = f64::from(h.xyz[0] - q[0]);
                                let d1 = f64::from(h.xyz[1] - q[1]);
                                let d2 = f64::from(h.xyz[2] - q[2]);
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
) -> Result<(DenseCloud, String), String> {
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
    let repaired_masks: Vec<Option<MaskImage>> = packet
        .masks
        .par_iter()
        .map(|m| m.as_ref().map(|mask| repair_mask_holes(mask, 36)))
        .collect();
    let mask_for = |pose: &CameraPose| repaired_masks.get(pose.frame_idx).and_then(Option::as_ref);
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
            let levels = SPECIMEN_WIDTHS.map(|width| Level::new(&img, mask, pose, bounds, width));
            Some(View {
                pose,
                img,
                levels,
                center: pose.center(),
                inverse: tr3(&pose.r_w2c),
            })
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
        .map(|i| specimen_neighbours(&views, i, hull_center, MAX_SOURCES))
        .collect();
    let verify_sources: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| specimen_neighbours(&views, i, hull_center, SPECIMEN_VERIFY_SOURCES))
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
    let maps: Vec<_> = maps
        .unwrap()
        .into_par_iter()
        .enumerate()
        .map(|(i, map)| {
            filter_depth_map(
                &views[i].levels[last_level],
                &sources[i],
                &map,
                config.median_cost_cap,
            )
        })
        .collect();
    let hull_tol = (hull.voxel_size_m * 2.5).max(1e-4) as f32;
    let empty_masks: [(&CameraPose, &MaskImage); 0] = [];
    let per_view: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| {
            consistent_points(
                &views,
                &verify_sources[i],
                &maps,
                last_level,
                i,
                &empty_masks,
                config,
            )
        })
        .collect();
    let mut pitches: Vec<_> = per_view
        .iter()
        .filter_map(|p| p.get(p.len() / 2).map(|t| t.1))
        .collect();
    pitches.sort_unstable_by(f64::total_cmp);
    let cell = (pitches.get(pitches.len() / 2).copied().unwrap_or(hull.voxel_size_m) * 0.55)
        .max(hull.voxel_size_m * 0.42)
        .max(1e-9);
    struct VoxelAcc {
        xyz: [f64; 3],
        normal: [f64; 3],
        rgb: [f64; 3],
        best_normal: [f32; 3],
        best_sigma: f32,
        w_sum: f64,
        hits: u32,
        best_cost: f32,
    }
    let mut voxels: HashMap<[i64; 3], VoxelAcc> = HashMap::new();
    for pts in &per_view {
        for &(point, _, cost, _, _) in pts {
            let key = point.xyz.map(|v| (f64::from(v) / cell).floor() as i64);
            let w = 1.0 / (f64::from(point.sigma_m) * f64::from(point.sigma_m)).max(1e-12);
            let entry = voxels.entry(key).or_insert_with(|| VoxelAcc {
                xyz: [0.0; 3],
                normal: [0.0; 3],
                rgb: [0.0; 3],
                best_normal: point.normal,
                best_sigma: f32::INFINITY,
                w_sum: 0.0,
                hits: 0,
                best_cost: MAX_COST,
            });
            if entry.hits > 0 && dot32(point.normal, entry.best_normal) < 0.35 {
                if point.sigma_m < entry.best_sigma * 0.65 {
                    entry.xyz = point.xyz.map(|v| w * f64::from(v));
                    entry.normal = point.normal.map(|v| w * f64::from(v));
                    entry.rgb = point.rgb.map(|v| w * f64::from(v));
                    entry.best_normal = point.normal;
                    entry.best_sigma = point.sigma_m;
                    entry.w_sum = w;
                    entry.hits = 1;
                    entry.best_cost = cost;
                }
                continue;
            }
            for k in 0..3 {
                entry.xyz[k] += w * f64::from(point.xyz[k]);
                entry.normal[k] += w * f64::from(point.normal[k]);
                entry.rgb[k] += w * f64::from(point.rgb[k]);
            }
            if point.sigma_m < entry.best_sigma {
                entry.best_sigma = point.sigma_m;
                entry.best_normal = point.normal;
            }
            entry.w_sum += w;
            entry.hits += 1;
            if cost < entry.best_cost {
                entry.best_cost = cost;
            }
        }
    }
    let voxel_entries: Vec<_> = voxels
        .iter()
        .filter_map(|(&key, acc)| {
            if acc.hits < 2 && acc.best_cost > 0.28 {
                return None;
            }
            let inv_w = 1.0 / acc.w_sum;
            let xyz = acc.xyz.map(|v| (v * inv_w) as f32);
            let n = if norm(&acc.normal) > 0.3 * acc.w_sum {
                unit(&acc.normal).map(|v| v as f32)
            } else {
                acc.best_normal
            };
            let rgb = acc.rgb.map(|v| (v * inv_w).round().clamp(0.0, 255.0) as u8);
            let sigma_m = (1.0 / acc.w_sum).sqrt() as f32;
            Some((
                key,
                acc.hits,
                DensePoint {
                    xyz,
                    normal: n,
                    rgb,
                    sigma_m,
                },
            ))
        })
        .collect();
    let accepted: Vec<([i64; 3], u32, DensePoint)> = voxel_entries
        .into_par_iter()
        .filter_map(|(key, hits, point)| {
            let stored = point.xyz.map(f64::from);
            if !dilated_silhouette_ok(&stored, &dilated_masks) {
                return None;
            }
            if !hull_enclosure_ok(&stored, &views, &hull_bounds, last_level, hull_tol) {
                return None;
            }
            Some((key, hits, point))
        })
        .collect();
    let accepted_keys: std::collections::HashSet<[i64; 3]> =
        accepted.iter().map(|&(k, _, _)| k).collect();
    let verified_depths: Vec<Vec<f32>> = views
        .par_iter()
        .zip(&per_view)
        .map(|(view, pts)| {
            let mut depth_map = vec![0.0_f32; view.levels[last_level].valid.len()];
            for &(point, _, _, px_idx, z_fused) in pts {
                if z_fused > 0.0 && z_fused.is_finite() {
                    let key = point.xyz.map(|v| (f64::from(v) / cell).floor() as i64);
                    if accepted_keys.contains(&key) {
                        depth_map[px_idx] = z_fused;
                    }
                }
            }
            depth_map
        })
        .collect();
    let ghost_margin = (hull.voxel_size_m * 5.0) as f32;
    let dense_points: Vec<DensePoint> = accepted
        .into_par_iter()
        .filter_map(|(_, hits, point)| {
            let p_xyz = point.xyz.map(f64::from);
            let mut behind = 0usize;
            let limit = (hits as usize).max(2);
            for (vi, view) in views.iter().enumerate() {
                let c = view.pose.to_camera(&p_xyz);
                if c[2] <= 1e-4 {
                    continue;
                }
                let level = &view.levels[last_level];
                let [u, v] = level.pixel(c.map(|x| x as f32));
                let ux = u.round() as i32;
                let vy = v.round() as i32;
                if ux < 1
                    || vy < 1
                    || ux + 1 >= level.width as i32
                    || vy + 1 >= level.height as i32
                {
                    continue;
                }
                let depth_map = &verified_depths[vi];
                let mut valid_n = 0usize;
                let mut min_zd = f32::INFINITY;
                for dy in -1..=1 {
                    let row_off = (vy + dy) as usize * level.width;
                    for dx in -1..=1 {
                        let zd = depth_map[row_off + (ux + dx) as usize];
                        if zd > 0.0 {
                            valid_n += 1;
                            if zd < min_zd {
                                min_zd = zd;
                            }
                        }
                    }
                }
                if valid_n >= 5 && (c[2] as f32) < min_zd - ghost_margin {
                    behind += 1;
                    if behind > limit {
                        return None;
                    }
                }
            }
            Some(point)
        })
        .collect();
    let dense_points = consolidate_surface(dense_points, cell, 2, |xyz| {
        dilated_silhouette_ok(xyz, &dilated_masks)
    });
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
) -> Result<DenseCloud, String> {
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
    let count = registered.len().min(24);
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
            let levels = WIDTHS.map(|width| Level::new(&img, mask, pose, bounds, width));
            Some(View {
                pose,
                img,
                levels,
                center: pose.center(),
                inverse: tr3(&pose.r_w2c),
            })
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
        .map(|i| {
            ranges[i].map_or_else(Vec::new, |(_, seed)| {
                neighbours(&views, i, seed, &shared, STANDARD_SOURCES)
            })
        })
        .collect();
    let verify_sources: Vec<_> = (0..views.len())
        .map(|i| {
            ranges[i].map_or_else(Vec::new, |(_, seed)| {
                neighbours(&views, i, seed, &shared, STANDARD_VERIFY_SOURCES)
            })
        })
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
    let maps: Vec<_> = maps
        .unwrap()
        .into_par_iter()
        .enumerate()
        .map(|(i, map)| {
            filter_depth_map(
                &views[i].levels[last_level],
                &sources[i],
                &map,
                config.median_cost_cap,
            )
        })
        .collect();
    let per_view: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| {
            consistent_points(
                &views,
                &verify_sources[i],
                &maps,
                last_level,
                i,
                &masks,
                config,
            )
        })
        .collect();
    let mut pitches: Vec<_> = per_view
        .iter()
        .filter_map(|p| p.get(p.len() / 2).map(|t| t.1))
        .collect();
    pitches.sort_unstable_by(f64::total_cmp);
    let cell = (pitches.get(pitches.len() / 2).copied().unwrap_or(1.0) * 0.60).max(1e-9);
    struct StdVoxelAcc {
        xyz: [f64; 3],
        normal: [f64; 3],
        rgb: [f64; 3],
        best_point: DensePoint,
        w_sum: f64,
        hits: u32,
    }
    let mut voxels: HashMap<[i64; 3], StdVoxelAcc> = HashMap::new();
    for (point, _, _, _, _) in per_view.into_iter().flatten() {
        let key = point.xyz.map(|v| (f64::from(v) / cell).floor() as i64);
        let w = 1.0 / (f64::from(point.sigma_m) * f64::from(point.sigma_m)).max(1e-12);
        let entry = voxels.entry(key).or_insert_with(|| StdVoxelAcc {
            xyz: [0.0; 3],
            normal: [0.0; 3],
            rgb: [0.0; 3],
            best_point: point,
            w_sum: 0.0,
            hits: 0,
        });
        if entry.hits > 0 && dot32(point.normal, entry.best_point.normal) < 0.35 {
            if point.sigma_m < entry.best_point.sigma_m * 0.65 {
                entry.xyz = point.xyz.map(|v| w * f64::from(v));
                entry.normal = point.normal.map(|v| w * f64::from(v));
                entry.rgb = point.rgb.map(|v| w * f64::from(v));
                entry.best_point = point;
                entry.w_sum = w;
                entry.hits = 1;
            }
            continue;
        }
        for k in 0..3 {
            entry.xyz[k] += w * f64::from(point.xyz[k]);
            entry.normal[k] += w * f64::from(point.normal[k]);
            entry.rgb[k] += w * f64::from(point.rgb[k]);
        }
        if point.sigma_m < entry.best_point.sigma_m {
            entry.best_point = point;
        }
        entry.w_sum += w;
        entry.hits += 1;
    }
    let points: Vec<DensePoint> = voxels
        .into_values()
        .map(|acc| {
            let inv_w = 1.0 / acc.w_sum;
            let xyz = acc.xyz.map(|v| (v * inv_w) as f32);
            if !masks.is_empty() && !foreground_visible(&xyz.map(f64::from), &masks) {
                return acc.best_point;
            }
            let normal = if norm(&acc.normal) > 0.3 * acc.w_sum {
                unit(&acc.normal).map(|v| v as f32)
            } else {
                acc.best_point.normal
            };
            let rgb = acc.rgb.map(|v| (v * inv_w).round().clamp(0.0, 255.0) as u8);
            let sigma_m = (1.0 / acc.w_sum).sqrt() as f32;
            DensePoint {
                xyz,
                normal,
                rgb,
                sigma_m,
            }
        })
        .collect();
    let points = consolidate_surface(points, cell, 2, |xyz| {
        masks.is_empty() || foreground_visible(xyz, &masks)
    });
    Ok(DenseCloud {
        points,
        faces: Vec::new(),
        kind: "dense MVS".into(),
    })
}
