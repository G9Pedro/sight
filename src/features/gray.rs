//! Grayscale interpolation, masked contrast equalization and scale changes.

use crate::auto_types::MaskImage;
use std::path::Path;

#[derive(Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

impl Gray {
    #[inline]
    pub(crate) fn at(&self, x: isize, y: isize) -> f32 {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        self.v[y * self.w + x]
    }

    #[inline]
    pub fn sample_bilinear(&self, x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, (self.w - 1) as f32);
        let y = y.clamp(0.0, (self.h - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let a = self.v[y0 * self.w + x0] * (1.0 - fx) + self.v[y0 * self.w + x1] * fx;
        let b = self.v[y1 * self.w + x0] * (1.0 - fx) + self.v[y1 * self.w + x1] * fx;
        a * (1.0 - fy) + b * fy
    }

    #[inline]
    pub fn sample_bicubic(&self, x: f64, y: f64) -> f64 {
        let w = self.w as isize;
        let h = self.h as isize;
        let xi = x.floor() as isize;
        let yi = y.floor() as isize;
        let fx = x - xi as f64;
        let fy = y - yi as f64;
        let fx2 = fx * fx;
        let fx3 = fx2 * fx;
        let fy2 = fy * fy;
        let fy3 = fy2 * fy;
        let wx = [
            -0.5 * fx + fx2 - 0.5 * fx3,
            1.0 - 2.5 * fx2 + 1.5 * fx3,
            0.5 * fx + 2.0 * fx2 - 1.5 * fx3,
            -0.5 * fx2 + 0.5 * fx3,
        ];
        let wy = [
            -0.5 * fy + fy2 - 0.5 * fy3,
            1.0 - 2.5 * fy2 + 1.5 * fy3,
            0.5 * fy + 2.0 * fy2 - 1.5 * fy3,
            -0.5 * fy2 + 0.5 * fy3,
        ];
        let mut acc = 0.0;
        if xi >= 1 && yi >= 1 && xi + 2 < w && yi + 2 < h {
            let x0 = (xi - 1) as usize;
            let y0 = (yi - 1) as usize;
            for (j, &weight_y) in wy.iter().enumerate() {
                let row_ptr = &self.v[(y0 + j) * self.w + x0..];
                let row = wx[0] * row_ptr[0] as f64
                    + wx[1] * row_ptr[1] as f64
                    + wx[2] * row_ptr[2] as f64
                    + wx[3] * row_ptr[3] as f64;
                acc += weight_y * row;
            }
            return acc;
        }
        for j in 0..4isize {
            let yy = (yi + j - 1).clamp(0, h - 1) as usize * self.w;
            let mut row = 0.0;
            for i in 0..4isize {
                let xx = (xi + i - 1).clamp(0, w - 1) as usize;
                row += wx[i as usize] * self.v[yy + xx] as f64;
            }
            acc += wy[j as usize] * row;
        }
        acc
    }

    #[inline]
    pub fn sample_bicubic_with_grad(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let w = self.w as isize;
        let h = self.h as isize;
        let xi = x.floor() as isize;
        let yi = y.floor() as isize;
        let fx = x - xi as f64;
        let fy = y - yi as f64;
        let fx2 = fx * fx;
        let fx3 = fx2 * fx;
        let fy2 = fy * fy;
        let fy3 = fy2 * fy;
        let wx = [
            -0.5 * fx + fx2 - 0.5 * fx3,
            1.0 - 2.5 * fx2 + 1.5 * fx3,
            0.5 * fx + 2.0 * fx2 - 1.5 * fx3,
            -0.5 * fx2 + 0.5 * fx3,
        ];
        let dwx =
            [-0.5 + 2.0 * fx - 1.5 * fx2, -5.0 * fx + 4.5 * fx2, 0.5 + 4.0 * fx - 4.5 * fx2, -fx + 1.5 * fx2];
        let wy = [
            -0.5 * fy + fy2 - 0.5 * fy3,
            1.0 - 2.5 * fy2 + 1.5 * fy3,
            0.5 * fy + 2.0 * fy2 - 1.5 * fy3,
            -0.5 * fy2 + 0.5 * fy3,
        ];
        let dwy =
            [-0.5 + 2.0 * fy - 1.5 * fy2, -5.0 * fy + 4.5 * fy2, 0.5 + 4.0 * fy - 4.5 * fy2, -fy + 1.5 * fy2];
        let (mut val, mut gx, mut gy) = (0.0, 0.0, 0.0);
        if xi >= 1 && yi >= 1 && xi + 2 < w && yi + 2 < h {
            let x0 = (xi - 1) as usize;
            let y0 = (yi - 1) as usize;
            for j in 0..4usize {
                let row_ptr = &self.v[(y0 + j) * self.w + x0..];
                let p0 = row_ptr[0] as f64;
                let p1 = row_ptr[1] as f64;
                let p2 = row_ptr[2] as f64;
                let p3 = row_ptr[3] as f64;
                let rv = wx[0] * p0 + wx[1] * p1 + wx[2] * p2 + wx[3] * p3;
                let rgx = dwx[0] * p0 + dwx[1] * p1 + dwx[2] * p2 + dwx[3] * p3;
                val += wy[j] * rv;
                gx += wy[j] * rgx;
                gy += dwy[j] * rv;
            }
            return (val, gx, gy);
        }
        for j in 0..4isize {
            let yy = (yi + j - 1).clamp(0, h - 1) as usize * self.w;
            let (mut rv, mut rgx) = (0.0, 0.0);
            for i in 0..4isize {
                let xx = (xi + i - 1).clamp(0, w - 1) as usize;
                let pv = self.v[yy + xx] as f64;
                rv += wx[i as usize] * pv;
                rgx += dwx[i as usize] * pv;
            }
            val += wy[j as usize] * rv;
            gx += wy[j as usize] * rgx;
            gy += dwy[j as usize] * rv;
        }
        (val, gx, gy)
    }
}

pub fn clahe(g: &Gray, tiles: usize, clip: f32) -> Gray {
    masked_clahe(g, tiles, clip, None)
}

fn clipped_cdf(mut hist: [f32; 256], count: f32, clip: f32) -> [f32; 256] {
    if count == 0.0 {
        return std::array::from_fn(|k| k as f32 / 255.0);
    }
    let limit = (clip * count / 256.0).max(1.0);
    let mut excess = 0.0;
    for bin in &mut hist {
        excess += (*bin - limit).max(0.0);
        *bin = bin.min(limit);
    }
    let mut sum = 0.0;
    hist.map(|v| {
        sum += v + excess / 256.0;
        sum / count
    })
}

pub(super) fn masked_clahe(g: &Gray, tiles: usize, clip: f32, mask: Option<&MaskImage>) -> Gray {
    let (w, h) = (g.w, g.h);
    let tx = tiles.max(1);
    let ty = ((tiles as f32 * h as f32 / w.max(1) as f32).round() as usize).max(1);
    let tw = (w as f32 / tx as f32).max(1.0);
    let th = (h as f32 / ty as f32).max(1.0);
    let mut maps = vec![[0f32; 256]; tx * ty];
    let mut global = [0.0; 256];
    let mut empty = Vec::new();
    for j in 0..ty {
        for i in 0..tx {
            let x0 = (i as f32 * tw) as usize;
            let x1 = (((i + 1) as f32 * tw) as usize).min(w);
            let y0 = (j as f32 * th) as usize;
            let y1 = (((j + 1) as f32 * th) as usize).min(h);
            let mut hist = [0f32; 256];
            let mut count = 0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    if let Some(m) = mask {
                        if !m.is_foreground(
                            (x * m.width as usize / w) as i64,
                            (y * m.height as usize / h) as i64,
                        ) {
                            continue;
                        }
                    }
                    hist[(g.v[y * w + x].clamp(0.0, 1.0) * 255.0) as usize] += 1.0;
                    count += 1.0;
                }
            }
            if mask.is_some() {
                for (total, local) in global.iter_mut().zip(hist) {
                    *total += local;
                }
            }
            let index = j * tx + i;
            if count > 0.0 {
                maps[index] = clipped_cdf(hist, count, clip);
            } else {
                empty.push(index);
            }
        }
    }
    if !empty.is_empty() {
        let fallback = clipped_cdf(global, global.iter().sum(), clip);
        for index in empty {
            maps[index] = fallback;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        let fy = (y as f32 + 0.5) / th - 0.5;
        let j0 = fy.floor().clamp(0.0, (ty - 1) as f32) as usize;
        let j1 = (j0 + 1).min(ty - 1);
        let ay = (fy - j0 as f32).clamp(0.0, 1.0);
        for x in 0..w {
            let fx = (x as f32 + 0.5) / tw - 0.5;
            let i0 = fx.floor().clamp(0.0, (tx - 1) as f32) as usize;
            let i1 = (i0 + 1).min(tx - 1);
            let ax = (fx - i0 as f32).clamp(0.0, 1.0);
            let bf = g.v[y * w + x].clamp(0.0, 1.0) * 255.0;
            let b0 = (bf.floor() as usize).min(255);
            let b1 = (b0 + 1).min(255);
            let bf_frac = bf - b0 as f32;
            let m00 = maps[j0 * tx + i0][b0] * (1.0 - bf_frac) + maps[j0 * tx + i0][b1] * bf_frac;
            let m01 = maps[j0 * tx + i1][b0] * (1.0 - bf_frac) + maps[j0 * tx + i1][b1] * bf_frac;
            let m10 = maps[j1 * tx + i0][b0] * (1.0 - bf_frac) + maps[j1 * tx + i0][b1] * bf_frac;
            let m11 = maps[j1 * tx + i1][b0] * (1.0 - bf_frac) + maps[j1 * tx + i1][b1] * bf_frac;
            let top = m00 * (1.0 - ax) + m01 * ax;
            let bot = m10 * (1.0 - ax) + m11 * ax;
            out[y * w + x] = top * (1.0 - ay) + bot * ay;
        }
    }
    Gray { w, h, v: out }
}

pub fn blur(g: &Gray, sigma: f32) -> Gray {
    if sigma < 0.05 {
        return g.clone();
    }
    let r = (3.0 * sigma).ceil().max(1.0) as isize;
    let mut k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = k.iter().sum();
    for v in k.iter_mut() {
        *v /= s;
    }
    let (w, h) = (g.w, g.h);
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        let row = &g.v[y * w..(y + 1) * w];
        let out_row = &mut tmp[y * w..(y + 1) * w];
        // Sweep contiguous pixels for each tap so the compiler can vectorize
        // across x without changing the order of any floating-point sum.
        let start = (r as usize).min(w);
        let end = w.saturating_sub(r as usize).max(start);
        for x in (0..start).chain(end..w) {
            let mut acc = 0f32;
            for (i, &kv) in k.iter().enumerate() {
                let xx = (x as isize + i as isize - r).clamp(0, w as isize - 1) as usize;
                acc += kv * row[xx];
            }
            out_row[x] = acc;
        }
        if start < end {
            let inner = &mut out_row[start..end];
            for (i, &kv) in k.iter().enumerate() {
                let src = &row[i..i + inner.len()];
                for (dst, val) in inner.iter_mut().zip(src) {
                    *dst += kv * val;
                }
            }
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        let o = &mut out[y * w..(y + 1) * w];
        for (i, &kv) in k.iter().enumerate() {
            let yy = (y as isize + i as isize - r).clamp(0, h as isize - 1) as usize;
            let src = &tmp[yy * w..(yy + 1) * w];
            for x in 0..w {
                o[x] += kv * src[x];
            }
        }
    }
    Gray { w, h, v: out }
}

pub(crate) fn downsample(g: &Gray) -> Gray {
    let w = (g.w / 2).max(1);
    let h = (g.h / 2).max(1);
    let mut v = vec![0f32; w * h];
    for y in 0..h {
        let sy = (2 * y).min(g.h - 1) * g.w;
        for x in 0..w {
            v[y * w + x] = g.v[sy + (2 * x).min(g.w - 1)];
        }
    }
    Gray { w, h, v }
}

pub fn upsample_bicubic(g: &Gray) -> Gray {
    let (sw, sh) = (g.w, g.h);
    let (w, h) = (sw * 2, sh * 2);
    let mut tmp = vec![0f32; w * sh];
    for y in 0..sh {
        let src = &g.v[y * sw..(y + 1) * sw];
        let dst = &mut tmp[y * w..(y + 1) * w];
        for x in 0..sw {
            dst[2 * x] = src[x];
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(sw - 1);
            let xp2 = (x + 2).min(sw - 1);
            let v = (-src[xm1] + 9.0 * src[x] + 9.0 * src[xp1] - src[xp2]) * 0.0625;
            dst[2 * x + 1] = v.clamp(0.0, 1.0);
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..sh {
        let r0 = &tmp[y * w..(y + 1) * w];
        out[2 * y * w..(2 * y + 1) * w].copy_from_slice(r0);
        let rm1 = &tmp[y.saturating_sub(1) * w..(y.saturating_sub(1) + 1) * w];
        let r1 = &tmp[(y + 1).min(sh - 1) * w..((y + 1).min(sh - 1) + 1) * w];
        let r2 = &tmp[(y + 2).min(sh - 1) * w..((y + 2).min(sh - 1) + 1) * w];
        let dst = &mut out[(2 * y + 1) * w..(2 * y + 2) * w];
        for x in 0..w {
            dst[x] = ((-rm1[x] + 9.0 * r0[x] + 9.0 * r1[x] - r2[x]) * 0.0625).clamp(0.0, 1.0);
        }
    }
    Gray { w, h, v: out }
}

pub fn mask_roi_bounds(
    mask: &MaskImage,
    gw: usize,
    gh: usize,
    pad: usize,
) -> Option<(usize, usize, usize, usize)> {
    let mw = mask.width as usize;
    let mh = mask.height as usize;
    if mw == 0 || mh == 0 || gw == 0 || gh == 0 || mw.checked_mul(mh) != Some(mask.foreground.len()) {
        return None;
    }
    let (mut mx0, mut my0, mut mx1, mut my1) = (mw, mh, 0usize, 0usize);
    for y in 0..mh {
        let row = &mask.foreground[y * mw..(y + 1) * mw];
        if let Some(lx) = row.iter().position(|&v| v != 0) {
            let rx = row.iter().rposition(|&v| v != 0).unwrap_or(lx);
            mx0 = mx0.min(lx);
            my0 = my0.min(y);
            mx1 = mx1.max(rx);
            my1 = my1.max(y);
        }
    }
    if mx0 > mx1 || my0 > my1 {
        return None;
    }
    let sx = gw as f64 / mw as f64;
    let sy = gh as f64 / mh as f64;
    let ix0 = (mx0 as f64 * sx).floor() as usize;
    let iy0 = (my0 as f64 * sy).floor() as usize;
    let ix1 = ((mx1 + 1) as f64 * sx).ceil() as usize;
    let iy1 = ((my1 + 1) as f64 * sy).ceil() as usize;
    let span = (ix1 - ix0).max(iy1 - iy0);
    let p = pad.max(span / 14);
    let x0 = ix0.saturating_sub(p);
    let y0 = iy0.saturating_sub(p);
    let x1 = (ix1 + p).min(gw);
    let y1 = (iy1 + p).min(gh);
    (x1 > x0 + 16 && y1 > y0 + 16).then_some((x0, y0, x1, y1))
}

pub fn load_gray(path: &Path) -> crate::error::Result<(crate::image::Img, Gray)> {
    let (img, v) = crate::image::load_with_luma(path)?;
    let g = Gray { w: img.w, h: img.h, v };
    Ok((img, g))
}

#[cfg(test)]
mod tests {
    use super::{clahe, masked_clahe, Gray, MaskImage};

    #[test]
    fn masked_cdfs_ignore_the_background_and_fill_empty_tiles() {
        let mask =
            MaskImage { width: 8, height: 4, foreground: (0..32).map(|i| u8::from(i % 8 == 3)).collect() };
        let image = |bg| Gray {
            w: 16,
            h: 8,
            v: (0..128)
                .map(|i| if (6..8).contains(&(i % 16)) { 0.4 + 0.01 * (i / 16) as f32 } else { bg })
                .collect(),
        };
        let a = masked_clahe(&image(0.0), 4, 2.5, Some(&mask));
        let b = masked_clahe(&image(1.0), 4, 2.5, Some(&mask));
        for y in 0..8 {
            for x in 6..8 {
                let i = 16 * y + x;
                assert_eq!(a.v[i], b.v[i]);
                assert!(a.v[i] > 0.0);
            }
        }
        assert!(a.v[7 * 16 + 6] > a.v[6]);
        let c = masked_clahe(&image(0.44), 4, 2.5, Some(&mask));
        let global = masked_clahe(&image(0.44), 1, 2.5, Some(&mask));
        assert_eq!(c.v[0], global.v[0]);
        assert!(c.v[0] > 0.0);
        let full = MaskImage { width: 1, height: 1, foreground: vec![1] };
        assert_eq!(clahe(&image(0.0), 4, 2.5).v, masked_clahe(&image(0.0), 4, 2.5, Some(&full)).v);
    }
}
