//! Image bounds, mask-aware resampling and texture pyramid access.

use super::{Level, Texel, F3};
use crate::auto_types::{CameraPose, MaskImage};
use crate::image::Img;

const INV_SQRT3: f32 = 0.57735027;
const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
const INV_SQRT6: f32 = 0.40824829;

pub(super) fn image_bounds(img: &Img, mask: Option<&MaskImage>, pose: &CameraPose) -> Option<[f64; 4]> {
    let Some(mask) = mask else {
        return Some([0.0, 0.0, (img.w - 1) as f64, (img.h - 1) as f64]);
    };
    let [left, top, right, bottom] = foreground_bounds(mask)?;
    let lens = [pose.focal, pose.cx, pose.cy, pose.k1, pose.k2, pose.p1, pose.p2];
    let aspect = if pose.focal > 0.0 { pose.fy() / pose.focal } else { 1.0 };
    let mut bounds = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for i in 0..=32 {
        let x = left as f64 + (right - left) as f64 * i as f64 / 32.0;
        let y = top as f64 + (bottom - top) as f64 * i as f64 / 32.0;
        for p in [[x, top as f64], [x, bottom as f64], [left as f64, y], [right as f64, y]] {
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
        (w00 * px[i00] as f32 + w10 * px[i10] as f32 + w01 * px[i01] as f32 + w11 * px[i11] as f32) * inv255,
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
    ((r + g + b) * INV_SQRT3, (r - b) * INV_SQRT2, (r - 2.0 * g + b) * INV_SQRT6)
}

impl Level {
    pub(super) fn new(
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
                let center_fg = mask.is_none_or(|m| m.is_foreground(px.round() as i64, py.round() as i64));
                let idx = y * width + x;
                if !use_aa {
                    if !center_fg {
                        continue;
                    }
                    let rgb = sample_img_rgb(img, px, py);
                    let (oy, c1, c2) = rgb_to_ortho(rgb[0], rgb[1], rgb[2]);
                    tex[idx] = Texel { y: oy, c1, c2, gx: 0.0, gy: 0.0 };
                    valid[idx] = 1;
                } else if center_fg || (allow_coarse_fg_preserve && shrink > 1.5 && mask.is_some()) {
                    let mut acc = [0.0_f32; 3];
                    let mut w_sum = 0.0_f32;
                    let mut fg_hits = 0usize;
                    for &(dx, dy, wt) in &taps {
                        let sx = px + dx;
                        let sy = py + dy;
                        if sx < 0.0 || sy < 0.0 || sx >= img.w as f64 || sy >= img.h as f64 {
                            continue;
                        }
                        if mask.is_some_and(|m| !m.is_foreground(sx.round() as i64, sy.round() as i64)) {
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
                        let (oy, c1, c2) = rgb_to_ortho(acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w);
                        tex[idx] = Texel { y: oy, c1, c2, gx: 0.0, gy: 0.0 };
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
                    let d = edge_dist[i + 1].min(edge_dist[i + width]).saturating_add(1);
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
            achromatic: tex.iter().all(|p| p.c1 == 0.0 && p.c2 == 0.0),
            tex,
            valid,
            bilinear,
            edge_dist,
            unmasked_full: mask.is_none() && all_bi,
        }
    }

    #[inline(always)]
    pub(super) fn ray(&self, x: f32, y: f32) -> F3 {
        [(x - self.cx) / self.focal, (y - self.cy) / self.focal, 1.0]
    }

    #[inline(always)]
    pub(super) fn ray_at(&self, i: usize) -> F3 {
        self.ray((i % self.width) as f32, (i / self.width) as f32)
    }

    #[inline(always)]
    pub(super) fn pixel(&self, ray: F3) -> [f32; 2] {
        let scale = self.focal / ray[2];
        [self.cx + scale * ray[0], self.cy + scale * ray[1]]
    }

    #[inline(always)]
    pub(super) fn index(&self, u: f32, v: f32) -> Option<usize> {
        if u >= 0.0 && v >= 0.0 && u < self.width as f32 && v < self.height as f32 {
            Some(v as usize * self.width + u as usize)
        } else {
            None
        }
    }

    #[inline(always)]
    pub(super) fn can_sample(&self, u: f32, v: f32) -> bool {
        if !(u >= 0.0 && v >= 0.0) {
            return false;
        }
        let x0 = u as usize;
        let y0 = v as usize;
        if x0 >= self.width.saturating_sub(1) || y0 >= self.height.saturating_sub(1) {
            return false;
        }
        self.width.checked_mul(self.height) == Some(self.tex.len())
            && self.bilinear.get(y0 * self.width + x0).is_some_and(|&mode| mode != 0)
    }

    #[inline(always)]
    pub(super) fn sample_texel_fast(&self, u: f32, v: f32) -> Texel {
        self.interpolate::<true>(u, v)
    }

    #[inline(always)]
    fn interpolate<const SIMD: bool>(&self, u: f32, v: f32) -> Texel {
        // Fold to a constant on baseline x86-64. Tests force the scalar branch too.
        #[cfg(target_arch = "x86_64")]
        let packed = SIMD && is_x86_feature_detected!("sse2");
        let scalar_weights = || {
            let (x, y) = (u as usize, v as usize);
            let (fx, fy) = (u - x as f32, v - y as f32);
            (x, y, [(1. - fx) * (1. - fy), fx * (1. - fy), (1. - fx) * fy, fx * fy])
        };
        // Compute both coordinates and all four bilinear weights together.
        #[cfg(target_arch = "x86_64")]
        let (x0, y0, [w00, w10, w01, w11]) = if packed {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 checked above. storeu writes exactly four weights into
            // the four-float local array. No image pointer is used here.
            unsafe {
                let uv = _mm_setr_ps(u, v, 0., 0.);
                let xy = _mm_cvttps_epi32(_mm_max_ps(uv, _mm_setzero_ps()));
                let frac = _mm_sub_ps(uv, _mm_cvtepi32_ps(xy));
                let inv = _mm_sub_ps(_mm_set1_ps(1.), frac);
                let taps = _mm_unpacklo_ps(inv, frac);
                let weights =
                    _mm_mul_ps(_mm_shuffle_ps::<0x44>(taps, taps), _mm_shuffle_ps::<0xfa>(taps, taps));
                let x = _mm_cvtsi128_si32(xy);
                let y = _mm_cvtsi128_si32(_mm_srli_si128::<4>(xy));
                let mut w = [0.; 4];
                _mm_storeu_ps(w.as_mut_ptr(), weights);
                (x as usize, y as usize, w)
            }
        } else {
            scalar_weights()
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (x0, y0, [w00, w10, w01, w11]) = scalar_weights();
        if x0 >= self.width.saturating_sub(1)
            || y0 >= self.height.saturating_sub(1)
            || self.width.checked_mul(self.height) != Some(self.tex.len())
        {
            return Texel::default();
        }
        let i = y0 * self.width + x0;
        let j = i + self.width;
        let [t00, t10] = &self.tex[i..i + 2] else { unreachable!() };
        let [t01, t11] = &self.tex[j..j + 2] else { unreachable!() };
        let scalar_channels = || {
            [
                w00 * t00.y + w10 * t10.y + w01 * t01.y + w11 * t11.y,
                w00 * t00.gx + w10 * t10.gx + w01 * t01.gx + w11 * t11.gx,
                w00 * t00.gy + w10 * t10.gy + w01 * t01.gy + w11 * t11.gy,
                w00 * t00.c1 + w10 * t10.c1 + w01 * t01.c1 + w11 * t11.c1,
            ]
        };
        // SIMD across channels, never across the ordered patch reduction.
        #[cfg(target_arch = "x86_64")]
        let [y, gx, gy, c1] = if packed {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 checked above. Each checked Texel reference
            // starts with four contiguous f32 fields (repr(C)), and the output
            // holds exactly four floats. Neither load nor store needs alignment.
            unsafe {
                let weighted = |p: &Texel, w: f32| {
                    _mm_mul_ps(_mm_loadu_ps(std::ptr::from_ref(p).cast()), _mm_set1_ps(w))
                };
                let top = _mm_add_ps(weighted(t00, w00), weighted(t10, w10));
                let sum = _mm_add_ps(_mm_add_ps(top, weighted(t01, w01)), weighted(t11, w11));
                let mut out = [0.; 4];
                _mm_storeu_ps(out.as_mut_ptr(), sum);
                out
            }
        } else {
            scalar_channels()
        };
        #[cfg(not(target_arch = "x86_64"))]
        let [y, gx, gy, c1] = scalar_channels();
        let c2 = w00 * t00.c2 + w10 * t10.c2 + w01 * t01.c2 + w11 * t11.c2;
        Texel { y, gx, gy, c1, c2 }
    }

    #[inline(always)]
    pub(super) fn sample_texel(&self, u: f32, v: f32) -> Option<Texel> {
        if !(u >= 0.0 && v >= 0.0) {
            return None;
        }
        let x0 = u as usize;
        let y0 = v as usize;
        if x0 >= self.width.saturating_sub(1) || y0 >= self.height.saturating_sub(1) {
            return None;
        }
        if self.width.checked_mul(self.height) != Some(self.tex.len()) {
            return None;
        }
        let i = y0 * self.width + x0;
        let mode = *self.bilinear.get(i)?;
        if mode == 0 || (mode != 2 && self.valid.len() != self.tex.len()) {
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
        Some(Texel { y: out.y * inv, c1: out.c1 * inv, c2: out.c2 * inv, gx: out.gx * inv, gy: out.gy * inv })
    }
}

/// Inclusive foreground rectangle in source pixels, before undistortion.
pub(super) fn foreground_bounds(mask: &MaskImage) -> Option<[usize; 4]> {
    let (width, height) = (mask.width as usize, mask.height as usize);
    if width == 0 || height == 0 || width.checked_mul(height)? != mask.foreground.len() {
        return None;
    }
    let (mut left, mut top, mut right, mut bottom) = (width, height, 0, 0);
    for (y, line) in mask.foreground.chunks_exact(mask.width as usize).enumerate() {
        if let Some(x) = line.iter().position(|&m| m != 0) {
            left = left.min(x);
            top = top.min(y);
            right = right.max(line.iter().rposition(|&m| m != 0).unwrap_or(x));
            bottom = y;
        }
    }
    if left > right || top > bottom {
        return None;
    }
    Some([left, top, right, bottom])
}

#[test]
fn interior_bilinear_matches_ordered_scalar_channels() {
    let (width, height) = (17, 13);
    let tex = (0..width * height)
        .map(|i| {
            let value = |k: usize| ((i * 83 + k * 59) % 127) as f32 / 63. - 1.;
            Texel { y: value(0), gx: value(1), gy: value(2), c1: value(3), c2: value(4) }
        })
        .collect();
    let l = Level {
        width,
        height,
        focal: 1.,
        cx: 0.,
        cy: 0.,
        tex,
        valid: vec![],
        edge_dist: vec![],
        bilinear: vec![],
        unmasked_full: true,
        achromatic: false,
    };
    let lanes = |t: Texel| [t.y, t.gx, t.gy, t.c1, t.c2];
    for k in 0..4096 {
        let x = (k * 79 % 4096) as f32 / 256.;
        let y = (k * 109 % 3072) as f32 / 256.;
        let i = y as usize * width + x as usize;
        let (dx, dy) = (x.fract(), y.fract());
        let [a, b, c, d] = [i, i + 1, i + width, i + width + 1].map(|j| lanes(l.tex[j]));
        let expected = std::array::from_fn(|j| {
            (1. - dx) * (1. - dy) * a[j] + dx * (1. - dy) * b[j] + (1. - dx) * dy * c[j] + dx * dy * d[j]
        });
        assert_eq!(lanes(l.sample_texel_fast(x, y)), expected);
    }
}

#[test]
fn bilinear_tiny_and_odd_extents_match_scalar_bits() {
    let sizes = [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33];
    let bits = |t: Texel| [t.y, t.gx, t.gy, t.c1, t.c2].map(f32::to_bits);
    for width in sizes {
        for height in sizes {
            let n = width * height;
            let mut image = Level {
                width,
                height,
                focal: 1.,
                cx: 0.,
                cy: 0.,
                tex: (0..n)
                    .map(|i| {
                        let x = (i % 29) as f32 / 31.;
                        Texel { y: x, gx: -x, gy: x * 0.3, c1: 1. - x, c2: x + 0.2 }
                    })
                    .collect(),
                valid: vec![1; n],
                edge_dist: vec![],
                bilinear: vec![2; n],
                unmasked_full: true,
                achromatic: false,
            };
            for (x, y) in [(0., 0.), (width as f32 - 1.1, height as f32 - 1.7), (0.375, 0.125)] {
                assert_eq!(bits(image.interpolate::<false>(x, y)), bits(image.sample_texel_fast(x, y)));
                assert_eq!(image.sample_texel(x, y).is_some(), width >= 2 && height >= 2);
            }
            for invalid in [-1., f32::NAN, f32::MAX, f32::INFINITY, width as f32] {
                assert!(!image.can_sample(invalid, 0.));
                assert!(image.sample_texel(invalid, 0.).is_none());
            }
            image.tex.pop();
            assert!(image.sample_texel(0., 0.).is_none());
            assert_eq!(bits(image.sample_texel_fast(0., 0.)), [0; 5]);
        }
    }
}
