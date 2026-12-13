use crate::auto_types::{CameraPose, FeatureSet, IngestedPacket, MaskImage};
use crate::features::{blur, clahe, load_gray, mutual_ratio_matches, Gray};
use crate::geom::{add, cross, dot, lm_small, mul3, mv3, norm, rodrigues, sub, tr3, unit, M3, V2, V3};
use crate::linalg::{chol_solve, cholesky_ridged, solve_small, Mat};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::{PI, TAU};
use std::time::Instant;

const SUPPORT_DIRS: usize = 32;
const DOG_SCALES: usize = 3;
const DOG_SIGMA0: f32 = 1.6;
const DOG_EDGE_R: f32 = 10.0;

fn percentile(values: &mut [f64], fraction: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * fraction).round() as usize]
}

fn downsample_gray(g: &Gray) -> Gray {
    let w = (g.w / 2).max(1);
    let h = (g.h / 2).max(1);
    let mut v = vec![0.0_f32; w * h];
    for y in 0..h {
        let sy = (2 * y).min(g.h - 1) * g.w;
        for x in 0..w {
            v[y * w + x] = g.v[sy + (2 * x).min(g.w - 1)];
        }
    }
    Gray { w, h, v }
}

fn upsample_gray(g: &Gray) -> Gray {
    let w = g.w * 2;
    let h = g.h * 2;
    let mut v = vec![0.0_f32; w * h];
    for y in 0..h {
        let sy = y as f32 * 0.5;
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(g.h - 1);
        let fy = sy - y0 as f32;
        for x in 0..w {
            let sx = x as f32 * 0.5;
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(g.w - 1);
            let fx = sx - x0 as f32;
            let a = g.v[y0 * g.w + x0] * (1.0 - fx) + g.v[y0 * g.w + x1] * fx;
            let b = g.v[y1 * g.w + x0] * (1.0 - fx) + g.v[y1 * g.w + x1] * fx;
            v[y * w + x] = a * (1.0 - fy) + b * fy;
        }
    }
    Gray { w, h, v }
}

fn mask_bbox(mask: &MaskImage, pad: usize) -> Option<(usize, usize, usize, usize)> {
    let (w, h) = (mask.width as usize, mask.height as usize);
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in 0..h {
        let row = &mask.foreground[y * w..(y + 1) * w];
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x0 > x1 || y0 > y1 {
        return None;
    }
    Some((
        x0.saturating_sub(pad),
        y0.saturating_sub(pad),
        (x1 + pad + 1).min(w),
        (y1 + pad + 1).min(h),
    ))
}

fn crop_gray(g: &Gray, x0: usize, y0: usize, x1: usize, y1: usize) -> Gray {
    let w = x1 - x0;
    let h = y1 - y0;
    let mut v = Vec::with_capacity(w * h);
    for y in y0..y1 {
        v.extend_from_slice(&g.v[y * g.w + x0..y * g.w + x1]);
    }
    Gray { w, h, v }
}

fn highpass_gray(gray: &Gray) -> Gray {
    let lo = blur(gray, 4.0);
    let v = gray
        .v
        .iter()
        .zip(&lo.v)
        .map(|(&a, &b)| ((a - b) * 3.0 + 0.5).clamp(0.0, 1.0))
        .collect();
    Gray { w: gray.w, h: gray.h, v }
}

struct GradField {
    w: usize,
    h: usize,
    mag: Vec<f32>,
    ang: Vec<f32>,
}

impl GradField {
    fn from_gray(g: &Gray) -> Self {
        let n = g.w * g.h;
        let mut mag = vec![0.0_f32; n];
        let mut ang = vec![0.0_f32; n];
        for y in 1..g.h.saturating_sub(1) {
            let row = y * g.w;
            for x in 1..g.w.saturating_sub(1) {
                let i = row + x;
                let gx = g.v[i + 1] - g.v[i - 1];
                let gy = g.v[i + g.w] - g.v[i - g.w];
                mag[i] = (gx * gx + gy * gy).sqrt();
                ang[i] = gy.atan2(gx);
            }
        }
        Self { w: g.w, h: g.h, mag, ang }
    }
}

fn dog_orientations(gf: &GradField, x: f32, y: f32, sigma: f32) -> Vec<f32> {
    const BINS: usize = 36;
    let sw = 1.5 * sigma;
    let rad = (3.0 * sw).round() as isize;
    let mut hist = [0.0_f32; BINS];
    let (cx, cy) = (x.round() as isize, y.round() as isize);
    let y_lo = (cy - rad).max(1);
    let y_hi = (cy + rad).min(gf.h as isize - 2);
    let x_lo = (cx - rad).max(1);
    let x_hi = (cx + rad).min(gf.w as isize - 2);
    let inv_2sw2 = -1.0 / (2.0 * sw * sw);
    let scale_b = BINS as f32 / std::f32::consts::TAU;
    for py in y_lo..=y_hi {
        let dy = (py - cy) as f32;
        let dy2 = dy * dy;
        let row = py as usize * gf.w;
        for px in x_lo..=x_hi {
            let dx = (px - cx) as f32;
            let idx = row + px as usize;
            let mag = gf.mag[idx];
            let wgt = ((dx * dx + dy2) * inv_2sw2).exp();
            let b = ((gf.ang[idx] + std::f32::consts::PI) * scale_b).floor() as isize;
            hist[b.rem_euclid(BINS as isize) as usize] += wgt * mag;
        }
    }
    for _ in 0..2 {
        let h0 = hist;
        for i in 0..BINS {
            hist[i] = (h0[(i + BINS - 2) % BINS] + h0[(i + 2) % BINS]) * 0.0625
                + (h0[(i + BINS - 1) % BINS] + h0[(i + 1) % BINS]) * 0.25
                + h0[i] * 0.375;
        }
    }
    let maxv = hist.iter().copied().fold(0.0_f32, f32::max);
    if !(maxv > 0.0) {
        return vec![0.0];
    }
    let mut peaks = Vec::new();
    for i in 0..BINS {
        let l = hist[(i + BINS - 1) % BINS];
        let r = hist[(i + 1) % BINS];
        let c = hist[i];
        if c > l && c > r && c >= 0.8 * maxv {
            let denom = l - 2.0 * c + r;
            let off = if denom.abs() > 1e-12 { 0.5 * (l - r) / denom } else { 0.0 };
            let ang = (i as f32 + 0.5 + off) / BINS as f32 * std::f32::consts::TAU - std::f32::consts::PI;
            peaks.push((c, ang));
        }
    }
    peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
    peaks.truncate(2);
    if peaks.is_empty() {
        vec![0.0]
    } else {
        peaks.into_iter().map(|p| p.1).collect()
    }
}

fn rootsift_desc(gf: &GradField, x: f32, y: f32, sigma: f32, angle: f32) -> [f32; 128] {
    const D: usize = 4;
    const N: usize = 8;
    let hw = 3.0 * sigma;
    let rad = ((hw * std::f32::consts::SQRT_2 * (D as f32 + 1.0) * 0.5).round() as isize)
        .min(((gf.w * gf.w + gf.h * gf.h) as f32).sqrt() as isize);
    let (ca, sa) = (angle.cos(), angle.sin());
    let mut hist = [0.0_f32; (D + 2) * (D + 2) * (N + 2)];
    let bins_per_rad = N as f32 / std::f32::consts::TAU;
    let exp_scale = -1.0 / (D as f32 * D as f32 * 0.5);
    let (cx, cy) = (x.round() as isize, y.round() as isize);
    let (fx, fy) = (x - cx as f32, y - cy as f32);
    let inv_hw = 1.0 / hw;
    let y_lo = (cy - rad).max(1);
    let y_hi = (cy + rad).min(gf.h as isize - 2);
    let x_lo = (cx - rad).max(1);
    let x_hi = (cx + rad).min(gf.w as isize - 2);
    for py in y_lo..=y_hi {
        let oy = (py - cy) as f32 - fy;
        let row = py as usize * gf.w;
        for px in x_lo..=x_hi {
            let ox = (px - cx) as f32 - fx;
            let c_rot = (ca * ox + sa * oy) * inv_hw;
            let r_rot = (-sa * ox + ca * oy) * inv_hw;
            let rbin = r_rot + D as f32 * 0.5 - 0.5;
            let cbin = c_rot + D as f32 * 0.5 - 0.5;
            if rbin <= -1.0 || rbin >= D as f32 || cbin <= -1.0 || cbin >= D as f32 {
                continue;
            }
            let idx = row + px as usize;
            let mag = gf.mag[idx] * ((c_rot * c_rot + r_rot * r_rot) * exp_scale).exp();
            let mut ori = gf.ang[idx] - angle;
            while ori < 0.0 {
                ori += std::f32::consts::TAU;
            }
            while ori >= std::f32::consts::TAU {
                ori -= std::f32::consts::TAU;
            }
            let obin = ori * bins_per_rad;
            let (r0, c0, o0) = (rbin.floor(), cbin.floor(), obin.floor());
            let (dr, dc, dob) = (rbin - r0, cbin - c0, obin - o0);
            let (r0, c0, o0) = (r0 as isize, c0 as isize, o0 as isize);
            for (ri, wr) in [(r0, 1.0 - dr), (r0 + 1, dr)] {
                if ri < -1 || ri > D as isize {
                    continue;
                }
                for (ci, wc) in [(c0, 1.0 - dc), (c0 + 1, dc)] {
                    if ci < -1 || ci > D as isize {
                        continue;
                    }
                    for (oi, wo) in [(o0, 1.0 - dob), (o0 + 1, dob)] {
                        let oi = oi.rem_euclid(N as isize) as usize;
                        let hidx = ((ri + 1) as usize * (D + 2) + (ci + 1) as usize) * (N + 2) + oi;
                        hist[hidx] += mag * wr * wc * wo;
                    }
                }
            }
        }
    }
    let mut d = [0.0_f32; 128];
    for r in 0..D {
        for c in 0..D {
            for o in 0..N {
                d[(r * D + c) * N + o] = hist[((r + 1) * (D + 2) + (c + 1)) * (N + 2) + o];
            }
        }
    }
    let n2 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    if n2 > 1e-12 {
        let clip = 0.2 * n2;
        for v in &mut d {
            *v = v.min(clip);
        }
    }
    let l1: f32 = d.iter().sum();
    if l1 > 1e-12 {
        for v in &mut d {
            *v = (*v / l1).sqrt();
        }
        let rn = d.iter().map(|v| v * v).sum::<f32>().sqrt();
        if rn > 1e-12 {
            for v in &mut d {
                *v /= rn;
            }
        }
    }
    d
}

fn detect_cropped_dog(
    crop: &Gray,
    ox: f64,
    oy: f64,
    mask: &MaskImage,
    spec: &SpecMask,
    contrast: f32,
    cap: usize,
) -> (Vec<V2>, Vec<f32>) {
    let up = crop.w.max(crop.h) <= 650;
    let (base_in, init_sig, coord_scale) = if up {
        (upsample_gray(crop), 1.0_f32, 0.5_f32)
    } else {
        (crop.clone(), 0.5_f32, 1.0_f32)
    };
    let base = blur(&base_in, (DOG_SIGMA0 * DOG_SIGMA0 - init_sig * init_sig).max(0.01).sqrt());
    let mut sig = vec![DOG_SIGMA0];
    for k in 1..DOG_SCALES + 3 {
        let prev = DOG_SIGMA0 * 2.0_f32.powf((k - 1) as f32 / DOG_SCALES as f32);
        let total = prev * 2.0_f32.powf(1.0 / DOG_SCALES as f32);
        sig.push((total * total - prev * prev).sqrt());
    }
    let mut octaves: Vec<(Vec<Gray>, Vec<Gray>)> = Vec::new();
    let mut cur = base;
    for _ in 0..5 {
        let mut gauss = vec![cur.clone()];
        for k in 1..DOG_SCALES + 3 {
            gauss.push(blur(&gauss[k - 1], sig[k]));
        }
        let dog: Vec<Gray> = (0..DOG_SCALES + 2)
            .map(|k| Gray {
                w: gauss[k].w,
                h: gauss[k].h,
                v: gauss[k + 1].v.iter().zip(&gauss[k].v).map(|(a, b)| a - b).collect(),
            })
            .collect();
        let next = downsample_gray(&gauss[DOG_SCALES]);
        octaves.push((gauss, dog));
        if next.w.min(next.h) < 28 {
            break;
        }
        cur = next;
    }

    let mut cands: Vec<(f32, usize, usize, f32, f32, f32)> = Vec::new();
    let pre = 0.5 * contrast;
    for (o, (_, d)) in octaves.iter().enumerate() {
        let (w, h) = (d[0].w, d[0].h);
        let scale_k = 2.0_f32.powi(o as i32) * coord_scale;
        let border = 5usize;
        if w <= 2 * border || h <= 2 * border {
            continue;
        }
        for s in 1..=DOG_SCALES {
            let (dm, dc, dp) = (&d[s - 1].v, &d[s].v, &d[s + 1].v);
            for y in border..h - border {
                for x in border..w - border {
                    let i = y * w + x;
                    let v = dc[i];
                    if v.abs() < pre {
                        continue;
                    }
                    let ix = (ox + f64::from(x as f32 * scale_k)).round() as i64;
                    let iy = (oy + f64::from(y as f32 * scale_k)).round() as i64;
                    if !mask.is_foreground(ix, iy) || spec.is_bad(ix, iy) {
                        continue;
                    }
                    let mut is_ext = true;
                    'n: for img in [dm, dc, dp] {
                        for dy in [-(w as isize), 0, w as isize] {
                            for dx in [-1isize, 0, 1] {
                                let j = (i as isize + dy + dx) as usize;
                                if std::ptr::eq(img, dc) && j == i {
                                    continue;
                                }
                                let u = img[j];
                                if (v > 0.0 && u >= v) || (v < 0.0 && u <= v) {
                                    is_ext = false;
                                    break 'n;
                                }
                            }
                        }
                    }
                    if !is_ext {
                        continue;
                    }
                    let (mut rx, mut ry, mut rs) = (x as isize, y as isize, s as isize);
                    let mut off = [0.0_f32; 3];
                    let mut grad = [0.0_f32; 3];
                    let mut val = 0.0_f32;
                    let mut hxy = (0.0_f32, 0.0_f32, 0.0_f32);
                    let mut ok = false;
                    let wi = w as isize;
                    for _ in 0..4 {
                        let at = |ss: isize, xx: isize, yy: isize| d[ss as usize].v[(yy * wi + xx) as usize];
                        let c = at(rs, rx, ry);
                        let dx = 0.5 * (at(rs, rx + 1, ry) - at(rs, rx - 1, ry));
                        let dy = 0.5 * (at(rs, rx, ry + 1) - at(rs, rx, ry - 1));
                        let ds = 0.5 * (at(rs + 1, rx, ry) - at(rs - 1, rx, ry));
                        let dxx = at(rs, rx + 1, ry) + at(rs, rx - 1, ry) - 2.0 * c;
                        let dyy = at(rs, rx, ry + 1) + at(rs, rx, ry - 1) - 2.0 * c;
                        let dss = at(rs + 1, rx, ry) + at(rs - 1, rx, ry) - 2.0 * c;
                        let dxy = 0.25
                            * (at(rs, rx + 1, ry + 1)
                                - at(rs, rx - 1, ry + 1)
                                - at(rs, rx + 1, ry - 1)
                                + at(rs, rx - 1, ry - 1));
                        let dxs = 0.25
                            * (at(rs + 1, rx + 1, ry)
                                - at(rs + 1, rx - 1, ry)
                                - at(rs - 1, rx + 1, ry)
                                + at(rs - 1, rx - 1, ry));
                        let dys = 0.25
                            * (at(rs + 1, rx, ry + 1)
                                - at(rs + 1, rx, ry - 1)
                                - at(rs - 1, rx, ry + 1)
                                + at(rs - 1, rx, ry - 1));
                        let hm = [
                            dxx as f64, dxy as f64, dxs as f64, dxy as f64, dyy as f64, dys as f64, dxs as f64,
                            dys as f64, dss as f64,
                        ];
                        let det = crate::sfm::det3(&hm);
                        if det.abs() < 1e-18 {
                            break;
                        }
                        let id = 1.0 / det;
                        let inv = [
                            (hm[4] * hm[8] - hm[5] * hm[7]) * id,
                            (hm[2] * hm[7] - hm[1] * hm[8]) * id,
                            (hm[1] * hm[5] - hm[2] * hm[4]) * id,
                            (hm[5] * hm[6] - hm[3] * hm[8]) * id,
                            (hm[0] * hm[8] - hm[2] * hm[6]) * id,
                            (hm[2] * hm[3] - hm[0] * hm[5]) * id,
                            (hm[3] * hm[7] - hm[4] * hm[6]) * id,
                            (hm[1] * hm[6] - hm[0] * hm[7]) * id,
                            (hm[0] * hm[4] - hm[1] * hm[3]) * id,
                        ];
                        let g = [dx as f64, dy as f64, ds as f64];
                        off = [
                            -(inv[0] * g[0] + inv[1] * g[1] + inv[2] * g[2]) as f32,
                            -(inv[3] * g[0] + inv[4] * g[1] + inv[5] * g[2]) as f32,
                            -(inv[6] * g[0] + inv[7] * g[1] + inv[8] * g[2]) as f32,
                        ];
                        grad = [dx, dy, ds];
                        val = c;
                        hxy = (dxx, dyy, dxy);
                        if off.iter().all(|v| v.abs() < 0.5) {
                            ok = true;
                            break;
                        }
                        rx += off[0].round() as isize;
                        ry += off[1].round() as isize;
                        rs += off[2].round() as isize;
                        if rs < 1
                            || rs > DOG_SCALES as isize
                            || rx < 5
                            || ry < 5
                            || rx >= wi - 5
                            || ry >= h as isize - 5
                        {
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let resp = (val + 0.5 * (grad[0] * off[0] + grad[1] * off[1] + grad[2] * off[2])).abs();
                    if resp < contrast {
                        continue;
                    }
                    let tr = hxy.0 + hxy.1;
                    let det = hxy.0 * hxy.1 - hxy.2 * hxy.2;
                    if det <= 0.0 || tr * tr * DOG_EDGE_R >= (DOG_EDGE_R + 1.0) * (DOG_EDGE_R + 1.0) * det {
                        continue;
                    }
                    let fx = rx as f32 + off[0];
                    let fy = ry as f32 + off[1];
                    let ix_f = (ox + f64::from(fx * scale_k)).round() as i64;
                    let iy_f = (oy + f64::from(fy * scale_k)).round() as i64;
                    if !mask.is_foreground(ix_f, iy_f) || spec.is_bad(ix_f, iy_f) {
                        continue;
                    }
                    let sigma_oct = DOG_SIGMA0 * 2.0_f32.powf((rs as f32 + off[2]) / DOG_SCALES as f32);
                    cands.push((resp, o, rs as usize, fx, fy, sigma_oct));
                }
            }
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    cands.truncate(cap);
    let stride_s = DOG_SCALES + 3;
    let mut grad_cache: Vec<Option<GradField>> = (0..octaves.len() * stride_s).map(|_| None).collect();
    let mut pts = Vec::with_capacity(cands.len());
    let mut descs = Vec::with_capacity(cands.len() * 128);
    for (_, o, s, x, y, sigma_oct) in cands {
        let slot = o * stride_s + s;
        let gf = grad_cache[slot].get_or_insert_with(|| GradField::from_gray(&octaves[o].0[s]));
        let scale_k = 2.0_f64.powi(o as i32) * f64::from(coord_scale);
        for ang in dog_orientations(gf, x, y, sigma_oct) {
            let d = rootsift_desc(gf, x, y, sigma_oct, ang);
            if d.iter().any(|&v| v > 0.0) {
                pts.push([ox + f64::from(x) * scale_k, oy + f64::from(y) * scale_k]);
                descs.extend_from_slice(&d);
            }
        }
    }
    (pts, descs)
}

fn support_dirs() -> [V2; SUPPORT_DIRS] {
    std::array::from_fn(|k| {
        let (s, c) = (k as f64 * TAU / SUPPORT_DIRS as f64).sin_cos();
        [c, s]
    })
}

fn mask_support(mask: &MaskImage, dirs: &[V2; SUPPORT_DIRS]) -> [f64; SUPPORT_DIRS] {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let mut sup = [f64::NEG_INFINITY; SUPPORT_DIRS];
    for y in 0..h {
        let row = &mask.foreground[y * w..(y + 1) * w];
        let mut left = w;
        let mut right = 0;
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                if left == w {
                    left = x;
                }
                right = x;
            }
        }
        if left <= right {
            let fy = y as f64;
            let pts = [[left as f64, fy], [right as f64, fy]];
            for p in pts {
                for (k, d) in dirs.iter().enumerate() {
                    let s = p[0] * d[0] + p[1] * d[1];
                    if s > sup[k] {
                        sup[k] = s;
                    }
                }
            }
        }
    }
    sup
}

fn edt_1d(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let fq = f[q];
        loop {
            let vk = v[k];
            let s = ((fq + (q * q) as f64) - (f[vk] + (vk * vk) as f64))
                / (2.0 * (q as f64 - vk as f64));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[1] = f64::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }
    let mut k = 0usize;
    for q in 0..n {
        let qf = q as f64;
        while z[k + 1] < qf {
            k += 1;
        }
        let d = qf - v[k] as f64;
        out[q] = d * d + f[v[k]];
    }
}

fn edt_2d(binary: &[bool], w: usize, h: usize, target: bool) -> Vec<f64> {
    let mut grid = vec![0.0_f64; w * h];
    let max_dim = w.max(h);
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0_f64; max_dim + 1];
    let mut line = vec![0.0_f64; max_dim];
    let mut out = vec![0.0_f64; max_dim];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            line[x] = if binary[row + x] == target { 0.0 } else { 1e12 };
        }
        edt_1d(&line[..w], &mut out[..w], &mut v, &mut z);
        grid[row..row + w].copy_from_slice(&out[..w]);
    }
    for x in 0..w {
        for y in 0..h {
            line[y] = grid[y * w + x];
        }
        edt_1d(&line[..h], &mut out[..h], &mut v, &mut z);
        for y in 0..h {
            grid[y * w + x] = out[y];
        }
    }
    grid
}

struct OuterSdf {
    ox: i32,
    oy: i32,
    w: usize,
    h: usize,
    sdf: Vec<f32>,
}

impl OuterSdf {
    fn from_mask(mask: &MaskImage) -> Self {
        let mw = mask.width as usize;
        let mh = mask.height as usize;
        let (mut x0, mut y0, mut x1, mut y1) = (mw, mh, 0usize, 0usize);
        for y in 0..mh {
            let row = &mask.foreground[y * mw..(y + 1) * mw];
            for (x, &val) in row.iter().enumerate() {
                if val != 0 {
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
            }
        }
        if x0 > x1 || y0 > y1 {
            return Self {
                ox: 0,
                oy: 0,
                w: 2,
                h: 2,
                sdf: vec![-10.0; 4],
            };
        }
        let pad = 20i32;
        let ox = x0 as i32 - pad;
        let oy = y0 as i32 - pad;
        let w = (x1 - x0 + 1) + 2 * pad as usize;
        let h = (y1 - y0 + 1) + 2 * pad as usize;
        let mut fg = vec![false; w * h];
        for y in 0..h {
            let my = oy + y as i32;
            for x in 0..w {
                let mx = ox + x as i32;
                fg[y * w + x] = mask.is_foreground(i64::from(mx), i64::from(my));
            }
        }
        let mut bg_seen = vec![false; w * h];
        let mut queue = Vec::with_capacity(w * h / 2);
        for x in 0..w {
            for y in [0, h - 1] {
                let idx = y * w + x;
                if !fg[idx] && !bg_seen[idx] {
                    bg_seen[idx] = true;
                    queue.push(idx);
                }
            }
        }
        for y in 0..h {
            for x in [0, w - 1] {
                let idx = y * w + x;
                if !fg[idx] && !bg_seen[idx] {
                    bg_seen[idx] = true;
                    queue.push(idx);
                }
            }
        }
        let mut head = 0usize;
        while head < queue.len() {
            let p = queue[head];
            head += 1;
            let px = p % w;
            let py = p / w;
            let nbrs = [
                (px > 0).then(|| p - 1),
                (px + 1 < w).then(|| p + 1),
                (py > 0).then(|| p - w),
                (py + 1 < h).then(|| p + w),
            ];
            for q in nbrs.into_iter().flatten() {
                if !fg[q] && !bg_seen[q] {
                    bg_seen[q] = true;
                    queue.push(q);
                }
            }
        }
        let mut outer = vec![false; w * h];
        for i in 0..w * h {
            outer[i] = !bg_seen[i];
        }
        let d_out_sq = edt_2d(&outer, w, h, true);
        let d_in_sq = edt_2d(&outer, w, h, false);
        let mut sdf = vec![0.0_f32; w * h];
        for i in 0..w * h {
            let val = if outer[i] {
                d_in_sq[i].sqrt() - 0.5
            } else {
                -(d_out_sq[i].sqrt() - 0.5)
            };
            sdf[i] = val as f32;
        }
        Self { ox, oy, w, h, sdf }
    }

    #[inline]
    fn sample(&self, u: f64, v: f64) -> f64 {
        let fx = u - self.ox as f64;
        let fy = v - self.oy as f64;
        let max_x = (self.w - 1) as f64;
        let max_y = (self.h - 1) as f64;
        if fx >= 0.0 && fy >= 0.0 && fx < max_x && fy < max_y {
            let x0 = fx as usize;
            let y0 = fy as usize;
            let a = fx - x0 as f64;
            let b = fy - y0 as f64;
            let i = y0 * self.w + x0;
            let v00 = f64::from(self.sdf[i]);
            let v10 = f64::from(self.sdf[i + 1]);
            let v01 = f64::from(self.sdf[i + self.w]);
            let v11 = f64::from(self.sdf[i + self.w + 1]);
            let top = v00 + a * (v10 - v00);
            let bot = v01 + a * (v11 - v01);
            top + b * (bot - top)
        } else {
            let cx = fx.clamp(0.0, max_x);
            let cy = fy.clamp(0.0, max_y);
            let xi = (cx as usize).min(self.w - 1);
            let yi = (cy as usize).min(self.h - 1);
            let base = f64::from(self.sdf[yi * self.w + xi]);
            base - (fx - cx).hypot(fy - cy)
        }
    }
}

fn select_check_views(dirs: &[V3], max_k: usize) -> Vec<usize> {
    let n = dirs.len();
    if n <= max_k {
        return (0..n).collect();
    }
    let mut picked = Vec::with_capacity(max_k);
    picked.push(0);
    while picked.len() < max_k {
        let mut best_i = 0;
        let mut best_max_dot = f64::INFINITY;
        for i in 0..n {
            if picked.contains(&i) {
                continue;
            }
            let max_d = picked
                .iter()
                .map(|&j| dot(&dirs[i], &dirs[j]))
                .fold(f64::NEG_INFINITY, f64::max);
            if max_d < best_max_dot {
                best_max_dot = max_d;
                best_i = i;
            }
        }
        picked.push(best_i);
    }
    picked
}

#[inline]
fn hull_visible(
    x: &V3,
    poses: &[CameraPose],
    sdfs: &[OuterSdf],
    check_views: &[usize],
    margin_px: f64,
) -> bool {
    let max_fail = usize::from(check_views.len() >= 6);
    let mut fails = 0usize;
    for &vi in check_views {
        let ok = poses[vi]
            .project(x)
            .is_some_and(|[u, v]| sdfs[vi].sample(u, v) >= -margin_px);
        if !ok {
            fails += 1;
            if fails > max_fail {
                return false;
            }
        }
    }
    true
}

fn outer_envelope(surface: &[(V3, V3)], center: V3) -> Vec<V3> {
    let n_dirs = 320usize;
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    let mut best_idx = Vec::with_capacity(n_dirs);
    for k in 0..n_dirs {
        let y = 1.0 - 2.0 * (k as f64 + 0.5) / n_dirs as f64;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let th = golden * k as f64;
        let d = [th.cos() * r, y, th.sin() * r];
        let mut best_s = f64::NEG_INFINITY;
        let mut best_i = 0;
        for (i, (p, _)) in surface.iter().enumerate() {
            let s = (p[0] - center[0]) * d[0] + (p[1] - center[1]) * d[1] + (p[2] - center[2]) * d[2];
            if s > best_s {
                best_s = s;
                best_i = i;
            }
        }
        best_idx.push(best_i);
    }
    best_idx.sort_unstable();
    best_idx.dedup();
    best_idx.into_iter().map(|i| surface[i].0).collect()
}

fn hull_symmetry(surface: &[(V3, V3)], center: V3, up: V3) -> f64 {
    let ax = if up[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let u = unit(&add(&ax, &up, -dot(&ax, &up)));
    let v = cross(&up, &u);
    let mut bins: [Vec<f64>; 16] = std::array::from_fn(|_| Vec::new());
    for (p, _) in surface {
        let rel = sub(p, &center);
        let h = add(&rel, &up, -dot(&rel, &up));
        let r = norm(&h);
        if r < 1e-12 {
            continue;
        }
        let ang = dot(&h, &v).atan2(dot(&h, &u));
        let bin = (((ang + PI) / TAU) * 16.0).floor().clamp(0.0, 15.0) as usize;
        bins[bin].push(r);
    }
    let mut r_lo = f64::INFINITY;
    let mut r_hi = 0.0_f64;
    for b in &mut bins {
        if b.len() < 4 {
            continue;
        }
        let r98 = percentile(b, 0.98);
        r_lo = r_lo.min(r98);
        r_hi = r_hi.max(r98);
    }
    if r_hi > 1e-9 && r_lo.is_finite() {
        r_lo / r_hi
    } else {
        0.0
    }
}

fn skew(t: &V3) -> M3 {
    [0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0]
}

fn fundamental(pa: &CameraPose, pb: &CameraPose) -> M3 {
    let r_rel = mul3(&pb.r_w2c, &tr3(&pa.r_w2c));
    let t_rel = sub(&pb.t_w2c, &mv3(&r_rel, &pa.t_w2c));
    let e = mul3(&skew(&t_rel), &r_rel);
    let ka_inv = [1.0 / pa.focal, 0.0, -pa.cx / pa.focal, 0.0, 1.0 / pa.focal, -pa.cy / pa.focal, 0.0, 0.0, 1.0];
    let kb_inv = [1.0 / pb.focal, 0.0, -pb.cx / pb.focal, 0.0, 1.0 / pb.focal, -pb.cy / pb.focal, 0.0, 0.0, 1.0];
    mul3(&mul3(&tr3(&kb_inv), &e), &ka_inv)
}

#[inline]
fn sampson_px(f: &M3, a: V2, b: V2) -> f64 {
    let fa0 = f[0] * a[0] + f[1] * a[1] + f[2];
    let fa1 = f[3] * a[0] + f[4] * a[1] + f[5];
    let fa2 = f[6] * a[0] + f[7] * a[1] + f[8];
    let ftb0 = f[0] * b[0] + f[3] * b[1] + f[6];
    let ftb1 = f[1] * b[0] + f[4] * b[1] + f[7];
    let num = b[0] * fa0 + b[1] * fa1 + fa2;
    let den = (fa0 * fa0 + fa1 * fa1 + ftb0 * ftb0 + ftb1 * ftb1).max(1e-24);
    num.abs() / den.sqrt()
}

#[inline]
fn midpoint_triangulate(
    pa: &CameraPose,
    ca: &V3,
    pb: &CameraPose,
    cb: &V3,
    a: V2,
    b: V2,
    min_depth: f64,
) -> Option<(V3, f64, f64)> {
    let d1 = unit(&mv3(&tr3(&pa.r_w2c), &[(a[0] - pa.cx) / pa.focal, (a[1] - pa.cy) / pa.focal, 1.0]));
    let d2 = unit(&mv3(&tr3(&pb.r_w2c), &[(b[0] - pb.cx) / pb.focal, (b[1] - pb.cy) / pb.focal, 1.0]));
    let b_dot = dot(&d1, &d2);
    let denom = 1.0 - b_dot * b_dot;
    if denom <= 0.002 {
        return None;
    }
    let w0 = sub(ca, cb);
    let d = dot(&d1, &w0);
    let e = dot(&d2, &w0);
    let t1 = (-d + b_dot * e) / denom;
    let t2 = (e - b_dot * d) / denom;
    if t1 <= min_depth || t2 <= min_depth {
        return None;
    }
    let x1 = add(ca, &d1, t1);
    let x2 = add(cb, &d2, t2);
    Some(([0.5 * (x1[0] + x2[0]), 0.5 * (x1[1] + x2[1]), 0.5 * (x1[2] + x2[2])], t1, t2))
}

fn rotate_pose_around(base: &CameraPose, center: &V3, axis: &V3, angle_rad: f64) -> CameraPose {
    let w = [axis[0] * angle_rad, axis[1] * angle_rad, axis[2] * angle_rad];
    let dr = rodrigues(&w);
    let c0 = base.center();
    let c1 = add(center, &mv3(&dr, &sub(&c0, center)), 1.0);
    let mut pose = base.clone();
    pose.r_w2c = mul3(&base.r_w2c, &tr3(&dr));
    pose.t_w2c = mv3(&pose.r_w2c, &c1).map(|v| -v);
    pose
}

fn pair_msac_score(
    pa: &CameraPose,
    ca: &V3,
    pb: &CameraPose,
    cb: &V3,
    matches: &[(V2, V2)],
    obj_center: &V3,
    hull_radius: f64,
    min_depth: f64,
    thr_px: f64,
) -> f64 {
    let f = fundamental(pa, pb);
    let inv_thr2 = 1.0 / (thr_px * thr_px);
    let mut score = 0.0;
    for &(a, b) in matches {
        let s = sampson_px(&f, a, b);
        if s >= thr_px {
            continue;
        }
        if let Some((xm, _, _)) = midpoint_triangulate(pa, ca, pb, cb, a, b, min_depth) {
            if norm(&sub(&xm, obj_center)) < hull_radius {
                score += 1.0 - s * s * inv_thr2;
            }
        }
    }
    score
}

fn feature_reproj_stats(
    poses: &[CameraPose],
    raw_pairs: &HashMap<(usize, usize), Vec<(V2, V2)>>,
    obj_center: &V3,
    hull_radius: f64,
    min_depth: f64,
) -> (f64, f64, usize) {
    let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let mut errs = Vec::new();
    for (&(a, b), matches) in raw_pairs {
        let pa = &poses[a];
        let pb = &poses[b];
        let ca = &centers[a];
        let cb = &centers[b];
        for &(ua, ub) in matches {
            let Some((xm, _, _)) = midpoint_triangulate(pa, ca, pb, cb, ua, ub, min_depth) else {
                continue;
            };
            if norm(&sub(&xm, obj_center)) >= hull_radius {
                continue;
            }
            let (Some(qa), Some(qb)) = (pa.project(&xm), pb.project(&xm)) else {
                continue;
            };
            let ea = (qa[0] - ua[0]).hypot(qa[1] - ua[1]);
            let eb = (qb[0] - ub[0]).hypot(qb[1] - ub[1]);
            let e = 0.5 * (ea + eb);
            if e < 8.0 && e.is_finite() {
                errs.push(e);
            }
        }
    }
    if errs.is_empty() {
        return (f64::NAN, f64::NAN, 0);
    }
    let count = errs.len();
    let mean = errs.iter().sum::<f64>() / count as f64;
    let med = percentile(&mut errs, 0.5);
    (med, mean, count)
}

fn solve_irls_azimuth(
    n: usize,
    edges: &[(usize, usize, f64, f64)],
    deg_cnt: &[usize],
    locked: &[bool],
    pw: f64,
) -> Vec<f64> {
    let mut delta = vec![0.0; n];
    if edges.is_empty() {
        return delta;
    }
    let pw2 = pw * pw;
    for _ in 0..25 {
        let mut a_mat = vec![vec![0.0; n]; n];
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            a_mat[i][i] = if locked[i] { 1e6 } else { pw2 };
        }
        for &(u, v, d_meas, prom) in edges {
            let r = (delta[v] - delta[u]) - d_meas;
            let w_h = if r.abs() < 1.0 { 1.0 } else { 1.0 / r.abs() };
            let mut w = w_h * (prom / 10.0).min(2.5);
            if deg_cnt[u] == 1 || deg_cnt[v] == 1 {
                w *= 0.3;
            }
            a_mat[u][u] += w;
            a_mat[v][v] += w;
            a_mat[u][v] -= w;
            a_mat[v][u] -= w;
            rhs[u] -= w * d_meas;
            rhs[v] += w * d_meas;
        }
        let Some(sol) = solve_small(&a_mat, &rhs) else {
            break;
        };
        if sol.iter().all(|v| v.is_finite()) {
            delta = sol;
        } else {
            break;
        }
    }
    if !locked.iter().any(|&l| l) {
        let mut copy = delta.clone();
        let med = percentile(&mut copy, 0.5);
        for d in &mut delta {
            *d -= med;
        }
    }
    for (i, d) in delta.iter_mut().enumerate() {
        if locked[i] {
            *d = 0.0;
        } else {
            *d = d.clamp(-6.0, 6.0);
        }
    }
    delta
}

fn fit_4dof_support(
    init: &CameraPose,
    ch_pts: &[V3],
    sdirs: &[V2; SUPPORT_DIRS],
    sup_obs: &[f64; SUPPORT_DIRS],
    scale_t: f64,
) -> (CameraPose, f64) {
    let base = init.clone();
    let res = |x: &[f64]| -> Vec<f64> {
        let r = mul3(&rodrigues(&[0.0, 0.0, x[0]]), &base.r_w2c);
        let t = [
            base.t_w2c[0] + x[1] * scale_t,
            base.t_w2c[1] + x[2] * scale_t,
            base.t_w2c[2] + x[3] * scale_t,
        ];
        let mut pred = [f64::NEG_INFINITY; SUPPORT_DIRS];
        for p in ch_pts {
            let c = [
                r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + t[0],
                r[3] * p[0] + r[4] * p[1] + r[5] * p[2] + t[1],
                r[6] * p[0] + r[7] * p[1] + r[8] * p[2] + t[2],
            ];
            let z = c[2].max(1e-3 * scale_t);
            let u = base.cx + base.focal * c[0] / z;
            let v = base.cy + base.focal * c[1] / z;
            for (k, d) in sdirs.iter().enumerate() {
                let s = u * d[0] + v * d[1];
                if s > pred[k] {
                    pred[k] = s;
                }
            }
        }
        let mut out = Vec::with_capacity(SUPPORT_DIRS + 4);
        for k in 0..SUPPORT_DIRS {
            let e = pred[k] - sup_obs[k];
            out.push(e / (1.0 + e.abs() / 10.0).sqrt());
        }
        out.push(x[0] * 0.05);
        out.push(x[1] * 0.05);
        out.push(x[2] * 0.05);
        out.push(x[3] * 0.05);
        out
    };
    let (x, _) = lm_small(&[0.0; 4], &res, 24);
    let mut pose = base.clone();
    pose.r_w2c = mul3(&rodrigues(&[0.0, 0.0, x[0]]), &base.r_w2c);
    pose.t_w2c = [
        base.t_w2c[0] + x[1] * scale_t,
        base.t_w2c[1] + x[2] * scale_t,
        base.t_w2c[2] + x[3] * scale_t,
    ];
    let r = res(&x);
    let sil_err = (r[..SUPPORT_DIRS].iter().map(|v| v * v).sum::<f64>() / SUPPORT_DIRS as f64).sqrt();
    (pose, sil_err)
}

fn pairwise_zncc_zbuf(
    pose_a: &CameraPose,
    center_a: &V3,
    gray_a: &Gray,
    poses: &[CameraPose],
    centers: &[V3],
    grays: &[Gray],
    nbrs: &[usize],
    surf_pts: &[(V3, V3)],
) -> f64 {
    let (w, h) = (gray_a.w, gray_a.h);
    let gw = w.div_ceil(2);
    let gh = h.div_ceil(2);
    let mut zb: HashMap<usize, (f64, usize, usize, usize)> = HashMap::new();
    for (idx, (p, n)) in surf_pts.iter().enumerate() {
        let vd = unit(&sub(center_a, p));
        if dot(n, &vd) <= 0.12 {
            continue;
        }
        let pc = pose_a.to_camera(p);
        if pc[2] <= 1e-4 {
            continue;
        }
        let u = pose_a.cx + pose_a.focal * pc[0] / pc[2];
        let v = pose_a.cy + pose_a.focal * pc[1] / pc[2];
        if !(u >= 3.0 && u < (w - 4) as f64 && v >= 3.0 && v < (h - 4) as f64) {
            continue;
        }
        let ui = u.round() as usize;
        let vi = v.round() as usize;
        let key = (vi / 2) * gw + (ui / 2);
        if key >= gw * gh {
            continue;
        }
        match zb.get(&key) {
            Some(&(z_old, _, _, _)) if z_old <= pc[2] => {}
            _ => {
                zb.insert(key, (pc[2], idx, ui, vi));
            }
        }
    }
    if zb.len() < 20 {
        return 0.0;
    }
    let vis: Vec<(usize, f64)> = zb
        .values()
        .map(|&(_, idx, ui, vi)| (idx, f64::from(gray_a.v[vi * w + ui])))
        .collect();
    let mut weighted_sum = 0.0;
    let mut weight_tot = 0.0;
    for &j in nbrs {
        let pj = &poses[j];
        let cj = &centers[j];
        let gj = &grays[j];
        let mut ga_v = Vec::new();
        let mut gj_v = Vec::new();
        for &(idx, va) in &vis {
            let (p, n) = &surf_pts[idx];
            let vd = unit(&sub(cj, p));
            if dot(n, &vd) <= 0.15 {
                continue;
            }
            let pc = pj.to_camera(p);
            if pc[2] <= 1e-4 {
                continue;
            }
            let u = pj.cx + pj.focal * pc[0] / pc[2];
            let v = pj.cy + pj.focal * pc[1] / pc[2];
            if !(u >= 3.0 && u < (gj.w - 4) as f64 && v >= 3.0 && v < (gj.h - 4) as f64) {
                continue;
            }
            let ui = u.round() as usize;
            let vi = v.round() as usize;
            ga_v.push(va);
            gj_v.push(f64::from(gj.v[vi * gj.w + ui]));
        }
        let cnt = ga_v.len();
        if cnt < 15 {
            continue;
        }
        let ma = ga_v.iter().sum::<f64>() / cnt as f64;
        let mj = gj_v.iter().sum::<f64>() / cnt as f64;
        let mut num = 0.0;
        let mut da = 0.0;
        let mut dj = 0.0;
        for (&a, &b) in ga_v.iter().zip(&gj_v) {
            let xa = a - ma;
            let xb = b - mj;
            num += xa * xb;
            da += xa * xa;
            dj += xb * xb;
        }
        let den = (da * dj).sqrt();
        if den > 1e-5 {
            weighted_sum += (num / den) * cnt as f64;
            weight_tot += cnt as f64;
        }
    }
    if weight_tot > 0.0 {
        weighted_sum / weight_tot
    } else {
        0.0
    }
}

#[derive(Clone, Copy)]
struct DomePrior {
    center: V3,
    up: V3,
    el0: f64,
    a0: f64,
    a1: f64,
    a2: f64,
    sigma: f64,
    sphere_r: f64,
    sphere_sigma: f64,
}

impl DomePrior {
    #[inline]
    fn target_radius(&self, c: &V3) -> f64 {
        let rel = sub(c, &self.center);
        let dist = norm(&rel).max(1e-9);
        let s = (dot(&rel, &self.up) / dist).clamp(-1.0, 1.0);
        let de = s.asin() - self.el0;
        self.a0 + self.a1 * de + self.a2 * de * de
    }

    #[inline]
    fn sphere_residual_norm(&self, c: &V3) -> f64 {
        let dist = norm(&sub(c, &self.center));
        (dist - self.sphere_r) / self.sphere_sigma
    }
}

fn fit_camera_dome(centers: &[V3], obj_center: &V3, up: &V3) -> Option<DomePrior> {
    let n = centers.len();
    if n < 8 {
        return None;
    }
    let mut els: Vec<f64> = centers
        .iter()
        .map(|c| dot(&unit(&sub(c, obj_center)), up).clamp(-1.0, 1.0).asin())
        .collect();
    let el_span = percentile(&mut els, 0.90) - percentile(&mut els, 0.10);
    if el_span < 0.15 {
        return None;
    }
    let mut weights = vec![1.0_f64; n];
    let mut center = *obj_center;
    let mut radius = 1.0_f64;
    for pass in 0..3 {
        let mut a = vec![vec![0.0_f64; 4]; 4];
        let mut b = vec![0.0_f64; 4];
        for (i, c) in centers.iter().enumerate() {
            let w = weights[i];
            let row = [2.0 * c[0], 2.0 * c[1], 2.0 * c[2], 1.0];
            let y = dot(c, c);
            for r in 0..4 {
                b[r] += w * row[r] * y;
                for col in 0..4 {
                    a[r][col] += w * row[r] * row[col];
                }
            }
        }
        let sol = solve_small(&a, &b)?;
        center = [sol[0], sol[1], sol[2]];
        let r2 = dot(&center, &center) + sol[3];
        if !(r2 > 1e-12 && r2.is_finite()) {
            return None;
        }
        radius = r2.sqrt();
        if pass < 2 {
            let delta = (0.015 * radius).max(1e-6);
            for (i, c) in centers.iter().enumerate() {
                let err = (norm(&sub(c, &center)) - radius).abs();
                weights[i] = if err <= delta { 1.0 } else { delta / err };
            }
        }
    }
    let mut errs_sph: Vec<f64> = centers
        .iter()
        .map(|c| (norm(&sub(c, &center)) - radius).abs())
        .collect();
    let mad_sph = 1.4826 * percentile(&mut errs_sph, 0.5);
    let p90_sph = percentile(&mut errs_sph, 0.90);
    let std_sph = mad_sph.max(0.5 * p90_sph);
    if !(std_sph.is_finite() && std_sph / radius < 0.04) {
        return None;
    }
    let rels: Vec<(f64, f64)> = centers
        .iter()
        .map(|c| {
            let rel = sub(c, &center);
            let dist = norm(&rel).max(1e-9);
            let el = (dot(&rel, up) / dist).clamp(-1.0, 1.0).asin();
            (dist, el)
        })
        .collect();
    let el0 = rels.iter().map(|&(_, el)| el).sum::<f64>() / n as f64;
    let mut a0 = radius;
    let mut a1 = 0.0_f64;
    let mut a2 = 0.0_f64;
    if el_span >= 0.25 && n >= 16 {
        let mut qw = vec![1.0_f64; n];
        for pass in 0..3 {
            let mut m = vec![vec![0.0_f64; 3]; 3];
            let mut rhs = vec![0.0_f64; 3];
            for (i, &(dist, el)) in rels.iter().enumerate() {
                let de = el - el0;
                let row = [1.0, de, de * de];
                let w = qw[i];
                for r in 0..3 {
                    rhs[r] += w * row[r] * dist;
                    for col in 0..3 {
                        m[r][col] += w * row[r] * row[col];
                    }
                }
            }
            let Some(sol) = solve_small(&m, &rhs) else {
                break;
            };
            if sol.iter().all(|v| v.is_finite()) && sol[0] > 0.5 * radius && sol[0] < 1.5 * radius {
                a0 = sol[0];
                a1 = sol[1];
                a2 = sol[2];
            } else {
                break;
            }
            if pass < 2 {
                let delta = (0.008 * radius).max(1e-6);
                for (i, &(dist, el)) in rels.iter().enumerate() {
                    let de = el - el0;
                    let err = (dist - (a0 + a1 * de + a2 * de * de)).abs();
                    qw[i] = if err <= delta { 1.0 } else { delta / err };
                }
            }
        }
    }
    let mut errs: Vec<f64> = rels
        .iter()
        .map(|&(dist, el)| {
            let de = el - el0;
            (dist - (a0 + a1 * de + a2 * de * de)).abs()
        })
        .collect();
    let mad = 1.4826 * percentile(&mut errs, 0.5);
    let p90 = percentile(&mut errs, 0.90);
    let std = mad.max(0.5 * p90);
    if !(std.is_finite() && std / radius < 0.03) {
        return None;
    }
    Some(DomePrior {
        center,
        up: *up,
        el0,
        a0,
        a1,
        a2,
        sigma: std.max(0.004 * radius),
        sphere_r: radius,
        sphere_sigma: std_sph.max(0.005 * radius),
    })
}

fn log_so3(r: &M3) -> V3 {
    let cos_th = ((r[0] + r[4] + r[8] - 1.0) * 0.5).clamp(-1.0, 1.0);
    let th = cos_th.acos();
    let v = [r[7] - r[5], r[2] - r[6], r[3] - r[1]];
    if th < 1e-7 {
        [0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]
    } else {
        let s = th / (2.0 * th.sin());
        [s * v[0], s * v[1], s * v[2]]
    }
}

fn inv3_mat(a: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if det.abs() < 1e-18 || !det.is_finite() {
        return None;
    }
    let inv_d = 1.0 / det;
    let c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]);
    let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
    let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    let c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]);
    let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    Some([
        [c00 * inv_d, c10 * inv_d, c20 * inv_d],
        [c01 * inv_d, c11 * inv_d, c21 * inv_d],
        [c02 * inv_d, c12 * inv_d, c22 * inv_d],
    ])
}

#[inline]
fn soft_l1_cost_w(r: f64, f_scale: f64) -> (f64, f64) {
    let s2 = f_scale * f_scale;
    let sq = (1.0 + (r * r) / s2).sqrt();
    (2.0 * s2 * (sq - 1.0), 1.0 / sq)
}

#[inline]
fn cauchy_cost_w(r: f64, f_scale: f64) -> (f64, f64) {
    let s2 = f_scale * f_scale;
    let q = 1.0 + (r * r) / s2;
    (s2 * q.ln(), 1.0 / q)
}

#[inline]
fn proj_jac(r: &M3, t: &V3, f: f64, cx: f64, cy: f64, x: &V3) -> Option<(V2, [[f64; 6]; 2], [[f64; 3]; 2])> {
    let rx = mv3(r, x);
    let xc = [rx[0] + t[0], rx[1] + t[1], rx[2] + t[2]];
    if !(xc[2] > 1e-6) {
        return None;
    }
    let iz = 1.0 / xc[2];
    let xn = xc[0] * iz;
    let yn = xc[1] * iz;
    let uv = [f * xn + cx, f * yn + cy];
    let g0 = [f * iz, 0.0, -f * xn * iz];
    let g1 = [0.0, f * iz, -f * yn * iz];
    let mut jc = [[0.0; 6]; 2];
    let mut jp = [[0.0; 3]; 2];
    for (row, g) in [g0, g1].iter().enumerate() {
        jc[row][0] = g[2] * rx[1] - g[1] * rx[2];
        jc[row][1] = g[0] * rx[2] - g[2] * rx[0];
        jc[row][2] = g[1] * rx[0] - g[0] * rx[1];
        jc[row][3] = g[0];
        jc[row][4] = g[1];
        jc[row][5] = g[2];
        for k in 0..3 {
            jp[row][k] = g[0] * r[k] + g[1] * r[3 + k] + g[2] * r[6 + k];
        }
    }
    Some((uv, jc, jp))
}

struct BaTrack {
    xyz: V3,
    obs: Vec<(usize, V2)>,
}

fn uf_find(parent: &mut HashMap<(usize, u8, u32), (usize, u8, u32)>, mut k: (usize, u8, u32)) -> (usize, u8, u32) {
    let mut path = Vec::new();
    while let Some(&p) = parent.get(&k) {
        if p == k {
            break;
        }
        path.push(k);
        k = p;
    }
    for node in path {
        parent.insert(node, k);
    }
    k
}

fn build_clean_tracks(
    poses: &[CameraPose],
    sdfs: &[OuterSdf],
    check_views: &[usize],
    idx_pairs: &[(usize, usize, Vec<(u8, u32, u32)>)],
    hp_pts: &[Vec<V2>],
    cl_pts: &[Vec<V2>],
    pre_pts: &[Vec<V2>],
    obj_center: &V3,
    hull_radius: f64,
    min_depth: f64,
    edge_px: f64,
    track_px: f64,
    min_par_deg: f64,
    prefer_three_plus: bool,
    max_tracks: usize,
) -> Vec<BaTrack> {
    let n = poses.len();
    let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let r_c2ws: Vec<M3> = poses.iter().map(|p| tr3(&p.r_w2c)).collect();
    let cos3 = 3.0_f64.to_radians().cos();
    let cos_par = min_par_deg.to_radians().cos();
    let pt_of = |src: u8, v: usize, idx: u32| -> V2 {
        match src {
            0 => hp_pts[v][idx as usize],
            1 => cl_pts[v][idx as usize],
            _ => pre_pts[v][idx as usize],
        }
    };

    let mut good_edges: Vec<(f64, usize, u8, u32, usize, u32)> = idx_pairs
        .par_iter()
        .flat_map_iter(|(a, b, ms)| {
            let pa = &poses[*a];
            let pb = &poses[*b];
            let ca = &centers[*a];
            let cb = &centers[*b];
            let rc2wa = &r_c2ws[*a];
            let rc2wb = &r_c2ws[*b];
            let mut out = Vec::new();
            for &(src, ia, ib) in ms {
                let uva = pt_of(src, *a, ia);
                let uvb = pt_of(src, *b, ib);
                let ra = unit(&mv3(rc2wa, &[(uva[0] - pa.cx) / pa.focal, (uva[1] - pa.cy) / pa.focal, 1.0]));
                let rb = unit(&mv3(rc2wb, &[(uvb[0] - pb.cx) / pb.focal, (uvb[1] - pb.cy) / pb.focal, 1.0]));
                if dot(&ra, &rb) > cos3 {
                    continue;
                }
                let d = sub(cb, ca);
                let bb = dot(&ra, &rb);
                let det = 1.0 - bb * bb;
                if det < 1e-6 {
                    continue;
                }
                let s1 = (dot(&d, &ra) - bb * dot(&d, &rb)) / det;
                let s2 = (bb * dot(&d, &ra) - dot(&d, &rb)) / det;
                if s1 < min_depth || s2 < min_depth {
                    continue;
                }
                let x = [
                    0.5 * (ca[0] + s1 * ra[0] + cb[0] + s2 * rb[0]),
                    0.5 * (ca[1] + s1 * ra[1] + cb[1] + s2 * rb[1]),
                    0.5 * (ca[2] + s1 * ra[2] + cb[2] + s2 * rb[2]),
                ];
                if norm(&sub(&x, obj_center)) > hull_radius {
                    continue;
                }
                let (Some(qa), Some(qb)) = (pa.project(&x), pb.project(&x)) else {
                    continue;
                };
                let ea = (qa[0] - uva[0]).hypot(qa[1] - uva[1]);
                let eb = (qb[0] - uvb[0]).hypot(qb[1] - uvb[1]);
                if ea < edge_px && eb < edge_px {
                    out.push((ea + eb, *a, src, ia, *b, ib));
                }
            }
            out
        })
        .collect();

    good_edges.sort_unstable_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.4.cmp(&y.4))
            .then_with(|| x.3.cmp(&y.3))
    });

    let mut parent: HashMap<(usize, u8, u32), (usize, u8, u32)> = HashMap::new();
    let mut comp_views: HashMap<(usize, u8, u32), Vec<usize>> = HashMap::new();
    for &(_, a, src, ia, b, ib) in &good_edges {
        let na = (a, src, ia);
        let nb = (b, src, ib);
        if !parent.contains_key(&na) {
            parent.insert(na, na);
            comp_views.insert(na, vec![a]);
        }
        if !parent.contains_key(&nb) {
            parent.insert(nb, nb);
            comp_views.insert(nb, vec![b]);
        }
        let ra = uf_find(&mut parent, na);
        let rb = uf_find(&mut parent, nb);
        if ra == rb {
            continue;
        }
        let overlap = {
            let va = &comp_views[&ra];
            let vb = &comp_views[&rb];
            va.iter().any(|v| vb.contains(v))
        };
        if !overlap {
            let (keep, drop) = if comp_views[&ra].len() >= comp_views[&rb].len() {
                (ra, rb)
            } else {
                (rb, ra)
            };
            parent.insert(drop, keep);
            if let Some(dropped_views) = comp_views.remove(&drop) {
                if let Some(kv) = comp_views.get_mut(&keep) {
                    kv.extend(dropped_views);
                }
            }
        }
    }
    let mut groups: HashMap<(usize, u8, u32), Vec<(usize, u8, u32)>> = HashMap::new();
    let keys: Vec<(usize, u8, u32)> = parent.keys().copied().collect();
    for k in keys {
        let r = uf_find(&mut parent, k);
        groups.entry(r).or_default().push(k);
    }

    let mut tracks: Vec<BaTrack> = Vec::new();
    for nodes in groups.into_values() {
        if nodes.len() < 2 {
            continue;
        }
        let mut seen_v = HashSet::new();
        let mut obs = Vec::with_capacity(nodes.len());
        for (v, src, idx) in nodes {
            if seen_v.insert(v) {
                obs.push((v, pt_of(src, v, idx)));
            }
        }
        if obs.len() < 2 {
            continue;
        }
        obs.sort_unstable_by_key(|&(v, _)| v);
        loop {
            if obs.len() < 2 {
                break;
            }
            let mut a_mat = [[0.0_f64; 3]; 3];
            let mut b_vec = [0.0_f64; 3];
            let mut rays = Vec::with_capacity(obs.len());
            for &(v, uv) in &obs {
                let p = &poses[v];
                let r = unit(&mv3(&r_c2ws[v], &[(uv[0] - p.cx) / p.focal, (uv[1] - p.cy) / p.focal, 1.0]));
                rays.push(r);
                let c = &centers[v];
                for row in 0..3 {
                    for col in 0..3 {
                        let pij = (if row == col { 1.0 } else { 0.0 }) - r[row] * r[col];
                        a_mat[row][col] += pij;
                        b_vec[row] += pij * c[col];
                    }
                }
            }
            let mut min_cos = 1.0_f64;
            for i in 0..rays.len() {
                for j in (i + 1)..rays.len() {
                    min_cos = min_cos.min(dot(&rays[i], &rays[j]));
                }
            }
            if min_cos > cos_par {
                break;
            }
            let Some(a_inv) = inv3_mat(&a_mat) else {
                break;
            };
            let x = [
                a_inv[0][0] * b_vec[0] + a_inv[0][1] * b_vec[1] + a_inv[0][2] * b_vec[2],
                a_inv[1][0] * b_vec[0] + a_inv[1][1] * b_vec[1] + a_inv[1][2] * b_vec[2],
                a_inv[2][0] * b_vec[0] + a_inv[2][1] * b_vec[1] + a_inv[2][2] * b_vec[2],
            ];
            if !x.iter().all(|v| v.is_finite()) || norm(&sub(&x, obj_center)) > hull_radius {
                break;
            }
            let mut worst_k = usize::MAX;
            let mut worst_err = -1.0_f64;
            let mut depth_bad = false;
            for (k, &(v, uv)) in obs.iter().enumerate() {
                let xc = poses[v].to_camera(&x);
                if xc[2] < min_depth {
                    depth_bad = true;
                    worst_k = k;
                    break;
                }
                let Some(q) = poses[v].project(&x) else {
                    depth_bad = true;
                    worst_k = k;
                    break;
                };
                let e = (q[0] - uv[0]).hypot(q[1] - uv[1]);
                if e > worst_err {
                    worst_err = e;
                    worst_k = k;
                }
            }
            if depth_bad || worst_err > track_px {
                if obs.len() >= 3 && worst_k < obs.len() {
                    obs.remove(worst_k);
                    continue;
                }
                break;
            }
            if !hull_visible(&x, poses, sdfs, check_views, 5.0) {
                break;
            }
            tracks.push(BaTrack { xyz: x, obs });
            break;
        }
    }

    if prefer_three_plus {
        let n3 = tracks.iter().filter(|t| t.obs.len() >= 3).count();
        if n3 >= 350 {
            let mut per_v3 = vec![0usize; n];
            for tr in &tracks {
                if tr.obs.len() >= 3 {
                    for &(v, _) in &tr.obs {
                        per_v3[v] += 1;
                    }
                }
            }
            tracks.retain(|tr| tr.obs.len() >= 3 || tr.obs.iter().any(|&(v, _)| per_v3[v] < 15));
        }
    }

    tracks.sort_unstable_by(|a, b| {
        b.obs
            .len()
            .cmp(&a.obs.len())
            .then_with(|| a.obs[0].0.cmp(&b.obs[0].0))
            .then_with(|| a.obs[0].1[0].total_cmp(&b.obs[0].1[0]))
            .then_with(|| a.obs[0].1[1].total_cmp(&b.obs[0].1[1]))
    });

    if tracks.len() > max_tracks {
        let mut selected = vec![false; tracks.len()];
        let mut per_v = vec![0usize; n];
        let mut count = 0usize;
        for (idx, tr) in tracks.iter().enumerate() {
            if tr.obs.iter().any(|&(v, _)| per_v[v] < 40) {
                selected[idx] = true;
                count += 1;
                for &(v, _) in &tr.obs {
                    per_v[v] += 1;
                }
                if count >= max_tracks {
                    break;
                }
            }
        }
        if count < max_tracks {
            for idx in 0..tracks.len() {
                if !selected[idx] {
                    selected[idx] = true;
                    count += 1;
                    if count >= max_tracks {
                        break;
                    }
                }
            }
        }
        tracks = tracks
            .into_iter()
            .enumerate()
            .filter_map(|(i, t)| selected[i].then_some(t))
            .collect();
    }
    tracks
}

#[derive(Clone, Copy)]
struct BaParams {
    w_sil: f64,
    w_sil_low: f64,
    w_rad: f64,
    w_rad_low: f64,
    w_rot_p: f64,
    w_t_p: f64,
    w_two_view: f64,
    f_scale: f64,
    use_cauchy: bool,
    low_mult: f64,
    max_iters: usize,
}

fn eval_ba_cost(
    rs: &[M3],
    ts: &[V3],
    xs: &[V3],
    poses0: &[CameraPose],
    tracks: &[BaTrack],
    ch_pts: &[V3],
    sdirs: &[V2; SUPPORT_DIRS],
    obs_sup: &[[f64; SUPPORT_DIRS]],
    dome: Option<DomePrior>,
    target_r: &[f64],
    med_r: f64,
    obs_per_v: &[usize],
    bp: BaParams,
) -> Option<f64> {
    let mut cost = 0.0;
    let loss_fn = if bp.use_cauchy { cauchy_cost_w } else { soft_l1_cost_w };
    for (j, tr) in tracks.iter().enumerate() {
        let x = &xs[j];
        let tw = if tr.obs.len() >= 3 { 1.0 } else { bp.w_two_view };
        for &(v, uv) in &tr.obs {
            let rx = mv3(&rs[v], x);
            let xc = [rx[0] + ts[v][0], rx[1] + ts[v][1], rx[2] + ts[v][2]];
            if !(xc[2] > 1e-4) {
                return None;
            }
            let p0 = &poses0[v];
            let du = tw * (p0.focal * (xc[0] / xc[2]) + p0.cx - uv[0]);
            let dv = tw * (p0.focal * (xc[1] / xc[2]) + p0.cy - uv[1]);
            cost += loss_fn(du, bp.f_scale).0 + loss_fn(dv, bp.f_scale).0;
        }
    }
    let deg1 = 1.0_f64.to_radians();
    for v in 0..rs.len() {
        let p0 = &poses0[v];
        let w_sil_v = if obs_per_v[v] < 10 { bp.w_sil_low } else { bp.w_sil };
        if w_sil_v > 0.0 && !ch_pts.is_empty() {
            let mut max_s = [f64::NEG_INFINITY; SUPPORT_DIRS];
            for p in ch_pts {
                let rx = mv3(&rs[v], p);
                let xc = [rx[0] + ts[v][0], rx[1] + ts[v][1], rx[2] + ts[v][2]];
                if xc[2] <= 1e-4 {
                    continue;
                }
                let u = p0.focal * (xc[0] / xc[2]) + p0.cx;
                let vv = p0.focal * (xc[1] / xc[2]) + p0.cy;
                for k in 0..SUPPORT_DIRS {
                    let s = sdirs[k][0] * u + sdirs[k][1] * vv;
                    if s > max_s[k] {
                        max_s[k] = s;
                    }
                }
            }
            for k in 0..SUPPORT_DIRS {
                if max_s[k].is_finite() {
                    let e = w_sil_v * (max_s[k] - obs_sup[v][k]);
                    cost += soft_l1_cost_w(e, 1.5).0;
                }
            }
        }
        let w_rad_v = if obs_per_v[v] < 15 { bp.w_rad_low } else { bp.w_rad };
        if w_rad_v > 0.0 {
            if let Some(dm) = dome {
                let rt = tr3(&rs[v]);
                let c = mv3(&rt, &[-ts[v][0], -ts[v][1], -ts[v][2]]);
                let dist = norm(&sub(&c, &dm.center));
                let e = w_rad_v * (dist - target_r[v]) / dm.sigma;
                cost += soft_l1_cost_w(e, 1.5).0;
            }
        }
        let mult = if obs_per_v[v] < 6 { bp.low_mult } else { 1.0 };
        let r_rel = mul3(&rs[v], &tr3(&p0.r_w2c));
        let w_err = log_so3(&r_rel);
        let sr = bp.w_rot_p * mult / deg1;
        let st = bp.w_t_p * mult / (0.02 * med_r);
        for k in 0..3 {
            cost += soft_l1_cost_w(sr * w_err[k], 1.5).0;
            cost += soft_l1_cost_w(st * (ts[v][k] - p0.t_w2c[k]), 1.5).0;
        }
    }
    cost.is_finite().then_some(cost)
}

fn run_joint_ba(
    poses: &mut [CameraPose],
    locked: &[bool],
    tracks: &[BaTrack],
    ch_pts: &[V3],
    sdirs: &[V2; SUPPORT_DIRS],
    obs_sup: &[[f64; SUPPORT_DIRS]],
    dome: Option<DomePrior>,
    med_r: f64,
    bp: BaParams,
) -> bool {
    let n = poses.len();
    let m = tracks.len();
    if n < 4 || m < 20 {
        return false;
    }
    let deg1 = 1.0_f64.to_radians();
    let loss_fn = if bp.use_cauchy { cauchy_cost_w } else { soft_l1_cost_w };

    let poses0 = poses.to_vec();
    let target_r: Vec<f64> = poses0
        .iter()
        .map(|p| dome.map_or(0.0, |dm| dm.target_radius(&p.center())))
        .collect();
    let mut rs: Vec<M3> = poses.iter().map(|p| p.r_w2c).collect();
    let mut ts: Vec<V3> = poses.iter().map(|p| p.t_w2c).collect();
    let mut xs: Vec<V3> = tracks.iter().map(|t| t.xyz).collect();
    let mut obs_per_v = vec![0usize; n];
    for tr in tracks {
        for &(v, _) in &tr.obs {
            obs_per_v[v] += 1;
        }
    }

    let Some(mut cur_cost) = eval_ba_cost(
        &rs, &ts, &xs, &poses0, tracks, ch_pts, sdirs, obs_sup, dome, &target_r, med_r, &obs_per_v, bp,
    ) else {
        return false;
    };

    let nc = 6 * n;
    let mut lambda = 1e-2_f64;

    for _iter in 0..bp.max_iters {
        let mut h_cc = Mat::zeros(nc);
        let mut g_c = vec![0.0_f64; nc];
        let mut h_pp = vec![[[0.0_f64; 3]; 3]; m];
        let mut g_p = vec![[0.0_f64; 3]; m];
        let mut h_cp: Vec<Vec<(usize, [[f64; 3]; 6])>> = Vec::with_capacity(m);

        for (j, tr) in tracks.iter().enumerate() {
            let x = &xs[j];
            let tw = if tr.obs.len() >= 3 { 1.0 } else { bp.w_two_view };
            let mut cp_list = Vec::with_capacity(tr.obs.len());
            for &(v, uv) in &tr.obs {
                let p0 = &poses0[v];
                let Some((q, jc, jp)) = proj_jac(&rs[v], &ts[v], p0.focal, p0.cx, p0.cy, x) else {
                    continue;
                };
                let res = [tw * (q[0] - uv[0]), tw * (q[1] - uv[1])];
                let w = [
                    loss_fn(res[0], bp.f_scale).1,
                    loss_fn(res[1], bp.f_scale).1,
                ];
                let mut hcp_v = [[0.0_f64; 3]; 6];
                for row in 0..2 {
                    let wr = w[row];
                    let r_val = res[row];
                    for a in 0..6 {
                        let ja = tw * jc[row][a];
                        g_c[6 * v + a] += wr * ja * r_val;
                        for b in a..6 {
                            h_cc.add(6 * v + a, 6 * v + b, wr * ja * (tw * jc[row][b]));
                        }
                        for b in 0..3 {
                            hcp_v[a][b] += wr * ja * (tw * jp[row][b]);
                        }
                    }
                    for a in 0..3 {
                        let ja = tw * jp[row][a];
                        g_p[j][a] += wr * ja * r_val;
                        for b in 0..3 {
                            h_pp[j][a][b] += wr * ja * (tw * jp[row][b]);
                        }
                    }
                }
                cp_list.push((v, hcp_v));
            }
            h_cp.push(cp_list);
        }

        for v in 0..n {
            let p0 = &poses0[v];
            let w_sil_v = if obs_per_v[v] < 10 { bp.w_sil_low } else { bp.w_sil };
            if w_sil_v > 0.0 && !ch_pts.is_empty() {
                let mut best_s = [f64::NEG_INFINITY; SUPPORT_DIRS];
                let mut best_idx = [usize::MAX; SUPPORT_DIRS];
                for (pi, p) in ch_pts.iter().enumerate() {
                    let rx = mv3(&rs[v], p);
                    let xc = [rx[0] + ts[v][0], rx[1] + ts[v][1], rx[2] + ts[v][2]];
                    if xc[2] <= 1e-4 {
                        continue;
                    }
                    let u = p0.focal * (xc[0] / xc[2]) + p0.cx;
                    let vv = p0.focal * (xc[1] / xc[2]) + p0.cy;
                    for k in 0..SUPPORT_DIRS {
                        let s = sdirs[k][0] * u + sdirs[k][1] * vv;
                        if s > best_s[k] {
                            best_s[k] = s;
                            best_idx[k] = pi;
                        }
                    }
                }
                for k in 0..SUPPORT_DIRS {
                    let pi = best_idx[k];
                    if pi == usize::MAX {
                        continue;
                    }
                    if let Some((_, jc, _)) = proj_jac(&rs[v], &ts[v], p0.focal, p0.cx, p0.cy, &ch_pts[pi]) {
                        let res = w_sil_v * (best_s[k] - obs_sup[v][k]);
                        let w = soft_l1_cost_w(res, 1.5).1;
                        let mut j_row = [0.0_f64; 6];
                        for a in 0..6 {
                            j_row[a] = w_sil_v * (sdirs[k][0] * jc[0][a] + sdirs[k][1] * jc[1][a]);
                        }
                        for a in 0..6 {
                            g_c[6 * v + a] += w * j_row[a] * res;
                            for b in a..6 {
                                h_cc.add(6 * v + a, 6 * v + b, w * j_row[a] * j_row[b]);
                            }
                        }
                    }
                }
            }
            let w_rad_v = if obs_per_v[v] < 15 { bp.w_rad_low } else { bp.w_rad };
            if w_rad_v > 0.0 {
                if let Some(dm) = dome {
                    let rt = tr3(&rs[v]);
                    let c = mv3(&rt, &[-ts[v][0], -ts[v][1], -ts[v][2]]);
                    let rel = sub(&c, &dm.center);
                    let dist = norm(&rel).max(1e-9);
                    let u_rel = [rel[0] / dist, rel[1] / dist, rel[2] / dist];
                    let res = w_rad_v * (dist - target_r[v]) / dm.sigma;
                    let w = soft_l1_cost_w(res, 1.5).1;
                    let scale = w_rad_v / dm.sigma;
                    let d_res_dc = [scale * u_rel[0], scale * u_rel[1], scale * u_rel[2]];
                    let a_cam = mv3(&rs[v], &d_res_dc);
                    let j_w = cross(&ts[v], &a_cam);
                    let j_row = [j_w[0], j_w[1], j_w[2], -a_cam[0], -a_cam[1], -a_cam[2]];
                    for a in 0..6 {
                        g_c[6 * v + a] += w * j_row[a] * res;
                        for b in a..6 {
                            h_cc.add(6 * v + a, 6 * v + b, w * j_row[a] * j_row[b]);
                        }
                    }
                }
            }
            let mult = if obs_per_v[v] < 6 { bp.low_mult } else { 1.0 };
            let r_rel = mul3(&rs[v], &tr3(&p0.r_w2c));
            let w_err = log_so3(&r_rel);
            let sr = bp.w_rot_p * mult / deg1;
            let st = bp.w_t_p * mult / (0.02 * med_r);
            for k in 0..3 {
                let re = sr * w_err[k];
                let wr = soft_l1_cost_w(re, 1.5).1;
                g_c[6 * v + k] += wr * sr * re;
                h_cc.add(6 * v + k, 6 * v + k, wr * sr * sr);

                let te = st * (ts[v][k] - p0.t_w2c[k]);
                let wt = soft_l1_cost_w(te, 1.5).1;
                g_c[6 * v + 3 + k] += wt * st * te;
                h_cc.add(6 * v + 3 + k, 6 * v + 3 + k, wt * st * st);
            }
        }

        let mut accepted = false;
        let prev_cost = cur_cost;
        for _try in 0..8 {
            let mut s_mat = h_cc.clone();
            let mut rhs = g_c.clone();
            for i in 0..nc {
                let d = s_mat.at(i, i);
                s_mat.add(i, i, lambda * d.max(1e-4) + 1e-9);
            }
            let mut hpp_invs = vec![[[0.0_f64; 3]; 3]; m];
            let mut valid_p = vec![false; m];
            for j in 0..m {
                let mut hp = h_pp[j];
                for a in 0..3 {
                    hp[a][a] += lambda * hp[a][a].max(1e-4) + 1e-9;
                }
                let Some(inv) = inv3_mat(&hp) else {
                    continue;
                };
                hpp_invs[j] = inv;
                valid_p[j] = true;
                let ig = [
                    inv[0][0] * g_p[j][0] + inv[0][1] * g_p[j][1] + inv[0][2] * g_p[j][2],
                    inv[1][0] * g_p[j][0] + inv[1][1] * g_p[j][1] + inv[1][2] * g_p[j][2],
                    inv[2][0] * g_p[j][0] + inv[2][1] * g_p[j][1] + inv[2][2] * g_p[j][2],
                ];
                let list = &h_cp[j];
                for (ai, &(va, ref ha)) in list.iter().enumerate() {
                    for a in 0..6 {
                        rhs[6 * va + a] -= ha[a][0] * ig[0] + ha[a][1] * ig[1] + ha[a][2] * ig[2];
                    }
                    let mut ha_inv = [[0.0_f64; 3]; 6];
                    for a in 0..6 {
                        for b in 0..3 {
                            ha_inv[a][b] = ha[a][0] * inv[0][b] + ha[a][1] * inv[1][b] + ha[a][2] * inv[2][b];
                        }
                    }
                    for &(vb, ref hb) in &list[ai..] {
                        if va == vb {
                            for a in 0..6 {
                                for b in a..6 {
                                    let v_sub = ha_inv[a][0] * hb[b][0]
                                        + ha_inv[a][1] * hb[b][1]
                                        + ha_inv[a][2] * hb[b][2];
                                    s_mat.add(6 * va + a, 6 * va + b, -v_sub);
                                }
                            }
                        } else if va < vb {
                            for a in 0..6 {
                                for b in 0..6 {
                                    let v_sub = ha_inv[a][0] * hb[b][0]
                                        + ha_inv[a][1] * hb[b][1]
                                        + ha_inv[a][2] * hb[b][2];
                                    s_mat.add(6 * va + a, 6 * vb + b, -v_sub);
                                }
                            }
                        } else {
                            for a in 0..6 {
                                for b in 0..6 {
                                    let v_sub = ha_inv[a][0] * hb[b][0]
                                        + ha_inv[a][1] * hb[b][1]
                                        + ha_inv[a][2] * hb[b][2];
                                    s_mat.add(6 * vb + b, 6 * va + a, -v_sub);
                                }
                            }
                        }
                    }
                }
            }
            for i in 0..nc {
                for j in (i + 1)..nc {
                    s_mat.a[j * nc + i] = s_mat.a[i * nc + j];
                }
            }
            for v in 0..n {
                if locked[v] {
                    for a in 0..6 {
                        let idx = 6 * v + a;
                        for b in 0..nc {
                            s_mat.a[idx * nc + b] = 0.0;
                            s_mat.a[b * nc + idx] = 0.0;
                        }
                        s_mat.a[idx * nc + idx] = 1.0;
                        rhs[idx] = 0.0;
                    }
                }
            }
            let neg_rhs: Vec<f64> = rhs.iter().map(|v| -v).collect();
            let Some((chol, _)) = cholesky_ridged(&s_mat) else {
                lambda = (lambda * 4.0).min(1e8);
                continue;
            };
            let dx_c = chol_solve(&chol, &neg_rhs);
            if !dx_c.iter().all(|v| v.is_finite()) {
                lambda = (lambda * 4.0).min(1e8);
                continue;
            }
            let mut rs_cand = rs.clone();
            let mut ts_cand = ts.clone();
            for v in 0..n {
                if locked[v] {
                    continue;
                }
                let w = [dx_c[6 * v], dx_c[6 * v + 1], dx_c[6 * v + 2]];
                let dt = [dx_c[6 * v + 3], dx_c[6 * v + 4], dx_c[6 * v + 5]];
                rs_cand[v] = mul3(&rodrigues(&w), &rs[v]);
                ts_cand[v] = add(&ts[v], &dt, 1.0);
            }
            let mut xs_cand = xs.clone();
            for j in 0..m {
                if !valid_p[j] {
                    continue;
                }
                let mut sum_g = g_p[j];
                for &(v, ref hcp_v) in &h_cp[j] {
                    for b in 0..3 {
                        for a in 0..6 {
                            sum_g[b] += hcp_v[a][b] * dx_c[6 * v + a];
                        }
                    }
                }
                let inv = &hpp_invs[j];
                let dp = [
                    -(inv[0][0] * sum_g[0] + inv[0][1] * sum_g[1] + inv[0][2] * sum_g[2]),
                    -(inv[1][0] * sum_g[0] + inv[1][1] * sum_g[1] + inv[1][2] * sum_g[2]),
                    -(inv[2][0] * sum_g[0] + inv[2][1] * sum_g[1] + inv[2][2] * sum_g[2]),
                ];
                if dp.iter().all(|v| v.is_finite()) {
                    xs_cand[j] = add(&xs[j], &dp, 1.0);
                }
            }
            if let Some(cand_cost) = eval_ba_cost(
                &rs_cand, &ts_cand, &xs_cand, &poses0, tracks, ch_pts, sdirs, obs_sup, dome,
                &target_r, med_r, &obs_per_v, bp,
            ) {
                if cand_cost < cur_cost {
                    rs = rs_cand;
                    ts = ts_cand;
                    xs = xs_cand;
                    cur_cost = cand_cost;
                    lambda = (lambda * 0.35).max(1e-6);
                    accepted = true;
                    break;
                }
            }
            lambda = (lambda * 4.0).min(1e8);
        }
        if !accepted || (prev_cost - cur_cost) / prev_cost.max(1e-9) < 3e-5 {
            break;
        }
    }

    for v in 0..n {
        if !locked[v] {
            poses[v].r_w2c = rs[v];
            poses[v].t_w2c = ts[v];
        }
    }
    true
}

struct SpecMask {
    ox: usize,
    oy: usize,
    w: usize,
    h: usize,
    bad: Vec<bool>,
}

impl SpecMask {
    fn from_crop(gray: &Gray, mask: &MaskImage, x0: usize, y0: usize, x1: usize, y1: usize) -> Self {
        let w = x1 - x0;
        let h = y1 - y0;
        let mut inter_vals = Vec::new();
        let step = (w.max(h) / 64).max(1);
        let mut y = y0;
        while y < y1 {
            let mut x = x0;
            while x < x1 {
                let xi = x as i64;
                let yi = y as i64;
                if mask.is_foreground(xi, yi)
                    && mask.is_foreground(xi - 1, yi)
                    && mask.is_foreground(xi + 1, yi)
                    && mask.is_foreground(xi, yi - 1)
                    && mask.is_foreground(xi, yi + 1)
                {
                    inter_vals.push(gray.v[y * gray.w + x]);
                }
                x += step;
            }
            y += step;
        }
        if inter_vals.len() < 16 {
            return Self { ox: x0, oy: y0, w, h, bad: Vec::new() };
        }
        inter_vals.sort_unstable_by(f32::total_cmp);
        let fg_med = inter_vals[inter_vals.len() / 2];
        let fg_p99 = inter_vals[((inter_vals.len() - 1) as f64 * 0.99).round() as usize];
        if !(fg_med < 0.40 && fg_p99 > 0.85) {
            return Self { ox: x0, oy: y0, w, h, bad: Vec::new() };
        }
        let thr = (fg_med + 0.45).clamp(0.58, 0.78);
        let mut seed = vec![false; w * h];
        let mut any = false;
        for ly in 0..h {
            let gy = y0 + ly;
            let yi = gy as i64;
            for lx in 0..w {
                let gx = x0 + lx;
                if gray.v[gy * gray.w + gx] > thr {
                    let xi = gx as i64;
                    if mask.is_foreground(xi, yi)
                        && mask.is_foreground(xi - 1, yi)
                        && mask.is_foreground(xi + 1, yi)
                        && mask.is_foreground(xi, yi - 1)
                        && mask.is_foreground(xi, yi + 1)
                    {
                        seed[ly * w + lx] = true;
                        any = true;
                    }
                }
            }
        }
        if !any {
            return Self { ox: x0, oy: y0, w, h, bad: Vec::new() };
        }
        let rad = 3usize;
        let mut horiz = vec![false; w * h];
        for ly in 0..h {
            let row = ly * w;
            let mut run = 0usize;
            for lx in 0..w {
                if seed[row + lx] {
                    run = rad + 1;
                }
                if run > 0 {
                    horiz[row + lx] = true;
                    run -= 1;
                }
            }
            run = 0;
            for lx in (0..w).rev() {
                if seed[row + lx] {
                    run = rad + 1;
                }
                if run > 0 {
                    horiz[row + lx] = true;
                    run -= 1;
                }
            }
        }
        let mut bad = vec![false; w * h];
        for lx in 0..w {
            let mut run = 0usize;
            for ly in 0..h {
                if horiz[ly * w + lx] {
                    run = rad + 1;
                }
                if run > 0 {
                    bad[ly * w + lx] = true;
                    run -= 1;
                }
            }
            run = 0;
            for ly in (0..h).rev() {
                if horiz[ly * w + lx] {
                    run = rad + 1;
                }
                if run > 0 {
                    bad[ly * w + lx] = true;
                    run -= 1;
                }
            }
        }
        Self { ox: x0, oy: y0, w, h, bad }
    }

    #[inline]
    fn is_bad(&self, ix: i64, iy: i64) -> bool {
        if self.bad.is_empty() {
            return false;
        }
        let lx = ix - self.ox as i64;
        let ly = iy - self.oy as i64;
        if lx < 0 || ly < 0 || lx >= self.w as i64 || ly >= self.h as i64 {
            return false;
        }
        self.bad[ly as usize * self.w + lx as usize]
    }
}

fn extract_pre_features(
    fs: &FeatureSet,
    mask: &MaskImage,
    spec: &SpecMask,
    cap: usize,
) -> (Vec<V2>, Vec<f32>) {
    let mut pts = Vec::new();
    let mut descs = Vec::new();
    for kp in &fs.keypoints {
        if !(kp.scale.is_finite() && kp.scale <= 5.0) {
            continue;
        }
        let x = f64::from(kp.x);
        let y = f64::from(kp.y);
        let ix = x.round() as i64;
        let iy = y.round() as i64;
        if !mask.is_foreground(ix, iy) || spec.is_bad(ix, iy) {
            continue;
        }
        let n2: f32 = kp.descriptor.iter().map(|v| v * v).sum::<f32>().sqrt();
        if !(n2 > 1e-6 && n2.is_finite()) {
            continue;
        }
        pts.push([x, y]);
        if (n2 - 1.0).abs() > 1e-3 {
            let inv = 1.0 / n2;
            for &v in &kp.descriptor {
                descs.push(v * inv);
            }
        } else {
            descs.extend_from_slice(&kp.descriptor);
        }
        if pts.len() >= cap {
            break;
        }
    }
    (pts, descs)
}

pub fn refine_silhouette_poses(
    packet: &IngestedPacket,
    poses: &mut [CameraPose],
    locked: &[bool],
    surface: &[(V3, V3)],
    pre_features: Option<&[FeatureSet]>,
    notes: &mut Vec<String>,
) -> bool {
    refine_silhouette_poses_with_recarve(packet, poses, locked, surface, pre_features, None, notes)
}

pub fn refine_silhouette_poses_with_recarve(
    packet: &IngestedPacket,
    poses: &mut [CameraPose],
    locked: &[bool],
    surface: &[(V3, V3)],
    pre_features: Option<&[FeatureSet]>,
    mut recarve: Option<&mut dyn FnMut(&[CameraPose]) -> Vec<(V3, V3)>>,
    notes: &mut Vec<String>,
) -> bool {
    let t_all = Instant::now();
    let n = poses.len();
    if n < 4 || surface.is_empty() || !packet.has_masks || locked.iter().all(|&l| l) {
        return false;
    }
    let has_images = poses
        .iter()
        .all(|p| packet.frames.get(p.frame_idx).is_some_and(|f| f.path.exists()));
    if !has_images {
        return false;
    }
    let masks: Option<Vec<&MaskImage>> = poses
        .iter()
        .map(|p| packet.masks.get(p.frame_idx).and_then(Option::as_ref))
        .collect();
    let Some(masks) = masks else {
        return false;
    };

    let obj_center = surface
        .iter()
        .fold([0.0; 3], |acc, (p, _)| add(&acc, p, 1.0 / surface.len() as f64));
    let hull_radius = surface
        .iter()
        .map(|(p, _)| norm(&sub(p, &obj_center)))
        .fold(0.0_f64, f64::max)
        * 1.15;
    if !(hull_radius > 1e-9 && hull_radius.is_finite()) {
        return false;
    }
    let mut init_dists: Vec<f64> = poses.iter().map(|p| norm(&sub(&p.center(), &obj_center))).collect();
    let init_med_dist = percentile(&mut init_dists, 0.5).max(1e-6);
    let min_depth = 0.30 * init_med_dist;

    let up = unit(
        &poses
            .iter()
            .fold([0.0; 3], |acc, p| add(&acc, &sub(&p.center(), &obj_center), 1.0)),
    );
    let sym_ratio = hull_symmetry(surface, obj_center, up);
    let ch_pts = outer_envelope(surface, obj_center);
    let surf_stride = (surface.len() / 4000).max(1);
    let surf_sub: Vec<(V3, V3)> = surface.iter().step_by(surf_stride).copied().collect();
    let sdirs = support_dirs();

    let pre_map: HashMap<usize, &FeatureSet> = pre_features
        .map(|fs| fs.iter().map(|f| (f.frame_idx, f)).collect())
        .unwrap_or_default();

    let t_feat = Instant::now();
    let loaded: Option<Vec<(Gray, OuterSdf, (Vec<V2>, Vec<f32>), (Vec<V2>, Vec<f32>), (Vec<V2>, Vec<f32>), [f64; SUPPORT_DIRS])>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let fidx = poses[i].frame_idx;
            let (_, gray) = load_gray(&packet.frames[fidx].path).ok()?;
            let mask = masks[i];
            let sup = mask_support(mask, &sdirs);
            let sdf = OuterSdf::from_mask(mask);
            let Some((x0, y0, x1, y1)) = mask_bbox(mask, 20) else {
                return Some((gray, sdf, (vec![], vec![]), (vec![], vec![]), (vec![], vec![]), sup));
            };
            let spec = SpecMask::from_crop(&gray, mask, x0, y0, x1, y1);
            let pre = pre_map
                .get(&fidx)
                .map(|fs| extract_pre_features(fs, mask, &spec, 1200))
                .unwrap_or_else(|| (vec![], vec![]));
            let crop = crop_gray(&gray, x0, y0, x1, y1);
            let hp_crop = highpass_gray(&crop);
            let cl_crop = clahe(&crop, 4, 2.5);
            let hp = detect_cropped_dog(&hp_crop, x0 as f64, y0 as f64, mask, &spec, 0.0022, 1800);
            let cl = detect_cropped_dog(&cl_crop, x0 as f64, y0 as f64, mask, &spec, 0.0022, 1800);
            Some((gray, sdf, cl, hp, pre, sup))
        })
        .collect();
    let Some(loaded) = loaded else {
        return false;
    };
    let dt_feat = t_feat.elapsed().as_secs_f64();

    let mut grays = Vec::with_capacity(n);
    let mut sdfs = Vec::with_capacity(n);
    let mut cl_pts = Vec::with_capacity(n);
    let mut cl_desc = Vec::with_capacity(n);
    let mut hp_pts = Vec::with_capacity(n);
    let mut hp_desc = Vec::with_capacity(n);
    let mut pre_pts = Vec::with_capacity(n);
    let mut pre_desc = Vec::with_capacity(n);
    let mut obs_sup = Vec::with_capacity(n);
    for (g, sdf, (cp, cd), (hp, hd), (pp, pd), sup) in loaded {
        grays.push(g);
        sdfs.push(sdf);
        cl_pts.push(cp);
        cl_desc.push(cd);
        hp_pts.push(hp);
        hp_desc.push(hd);
        pre_pts.push(pp);
        pre_desc.push(pd);
        obs_sup.push(sup);
    }

    let t_match = Instant::now();
    let dirs0: Vec<V3> = poses.iter().map(|p| unit(&sub(&p.center(), &obj_center))).collect();
    let cos42 = 42.0_f64.to_radians().cos();
    let mut pair_list = Vec::new();
    let mut pair_seen = HashSet::new();
    for a in 0..n {
        let mut order: Vec<(usize, f64)> = (0..n)
            .filter(|&b| b != a)
            .map(|b| (b, dot(&dirs0[a], &dirs0[b])))
            .filter(|&(_, c)| c >= cos42)
            .collect();
        order.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
        for &(b, _) in order.iter().take(18) {
            let key = (a.min(b), a.max(b));
            if pair_seen.insert(key) {
                pair_list.push(key);
            }
        }
    }

    let matched_all: Vec<((usize, usize), Vec<(V2, V2)>, Vec<(u8, u32, u32)>, [usize; 3])> = pair_list
        .par_iter()
        .filter_map(|&(a, b)| {
            let mut combined: Vec<(V2, V2)> = Vec::new();
            let mut idx_ms: Vec<(u8, u32, u32)> = Vec::new();
            let mut cnts = [0usize; 3];
            for (src, ratio, (pts, descs)) in [
                (0_u8, 0.84_f32, (&hp_pts, &hp_desc)),
                (1_u8, 0.84_f32, (&cl_pts, &cl_desc)),
                (2_u8, 0.78_f32, (&pre_pts, &pre_desc)),
            ] {
                if pts[a].len() < 8 || pts[b].len() < 8 {
                    continue;
                }
                let add_to_raw = src < 2 || combined.len() < 30;
                for m in mutual_ratio_matches(&descs[a], &descs[b], ratio) {
                    cnts[src as usize] += 1;
                    let pa = pts[a][m[0] as usize];
                    let pb = pts[b][m[1] as usize];
                    idx_ms.push((src, m[0], m[1]));
                    if add_to_raw {
                        let dup = combined.iter().any(|&(qa, qb)| {
                            (pa[0] - qa[0]).abs() < 2.0
                                && (pa[1] - qa[1]).abs() < 2.0
                                && (pb[0] - qb[0]).abs() < 2.0
                                && (pb[1] - qb[1]).abs() < 2.0
                        });
                        if !dup {
                            combined.push((pa, pb));
                        }
                    }
                }
            }
            (combined.len() >= 10).then_some(((a, b), combined, idx_ms, cnts))
        })
        .collect();
    let dt_match = t_match.elapsed().as_secs_f64();

    let mut raw_pairs: HashMap<(usize, usize), Vec<(V2, V2)>> = HashMap::with_capacity(matched_all.len());
    let mut idx_pairs: Vec<(usize, usize, Vec<(u8, u32, u32)>)> = Vec::with_capacity(matched_all.len());
    let mut tot_m = [0usize; 3];
    for ((a, b), coords, idxs, cnts) in matched_all {
        raw_pairs.insert((a, b), coords);
        idx_pairs.push((a, b, idxs));
        for k in 0..3 {
            tot_m[k] += cnts[k];
        }
    }

    if raw_pairs.is_empty() {
        return false;
    }

    let (before_med, before_mean, before_cnt) =
        feature_reproj_stats(poses, &raw_pairs, &obj_center, hull_radius, min_depth);

    let t_s1 = Instant::now();
    let mut view_msac0 = vec![0.0_f64; n];
    let mut s1_kept_counts = [0usize; 2];
    for (pass_idx, &(d_max, d_step, thr_px)) in [(10.0_f64, 0.5_f64, 2.0_f64), (4.0_f64, 0.25_f64, 2.0_f64)].iter().enumerate() {
        let steps = ((2.0 * d_max / d_step).round() as usize) + 1;
        let degs: Vec<f64> = (0..steps).map(|k| -d_max + k as f64 * d_step).collect();
        let mid_k = steps / 2;
        let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
        let mut pair_vec: Vec<((usize, usize), &Vec<(V2, V2)>)> =
            raw_pairs.iter().map(|(&k, v)| (k, v)).collect();
        pair_vec.sort_unstable_by_key(|&(k, _)| k);

        let scored: Vec<(usize, usize, f64, Option<(f64, f64, f64)>)> = pair_vec
            .par_iter()
            .map(|&((a, b), matches)| {
                let pa = &poses[a];
                let ca = &centers[a];
                let pb = &poses[b];
                let mut scs = Vec::with_capacity(steps);
                for &d in &degs {
                    let pbp = rotate_pose_around(pb, &obj_center, &up, d.to_radians());
                    let cbp = pbp.center();
                    scs.push(pair_msac_score(pa, ca, &pbp, &cbp, matches, &obj_center, hull_radius, min_depth, thr_px));
                }
                let sc0 = scs[mid_k];
                let mut best_k = 0;
                for k in 1..steps {
                    if scs[k] > scs[best_k] {
                        best_k = k;
                    }
                }
                let peak = scs[best_k];
                if peak < 7.0 || best_k == 0 || best_k + 1 == steps {
                    return (a, b, sc0, None);
                }
                let mut sorted = scs.clone();
                let med = percentile(&mut sorted, 0.5);
                let prom = peak - med;
                let far_cut = (d_step * 4.0).max(2.0);
                let second = degs
                    .iter()
                    .zip(&scs)
                    .filter(|&(&d, _)| (d - degs[best_k]).abs() > far_cut)
                    .map(|(_, &s)| s)
                    .fold(0.0_f64, f64::max);
                if prom < 3.5 || second >= 0.85 * peak {
                    return (a, b, sc0, None);
                }
                let (y0, y1, y2) = (scs[best_k - 1], scs[best_k], scs[best_k + 1]);
                let denom = y0 - 2.0 * y1 + y2;
                let sub = if denom.abs() > 1e-9 {
                    (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let best_d = degs[best_k] + sub * d_step;
                (a, b, sc0, Some((best_d, peak, prom)))
            })
            .collect();

        let mut pair_obs = Vec::new();
        for (a, b, sc0, opt) in scored {
            if pass_idx == 0 {
                view_msac0[a] += sc0;
                view_msac0[b] += sc0;
            }
            if let Some((best_d, _peak, prom)) = opt {
                pair_obs.push((a, b, best_d, prom));
            }
        }
        let mut adj: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
        for &(a, b, d, _) in &pair_obs {
            adj[a].insert(b, d);
            adj[b].insert(a, -d);
        }
        let mut kept = Vec::new();
        for &(a, b, d, prom) in &pair_obs {
            let mut min_cyc = f64::INFINITY;
            let mut has_common = false;
            for (&c, &dac) in &adj[a] {
                if let Some(&dcb) = adj[c].get(&b) {
                    has_common = true;
                    min_cyc = min_cyc.min(((dac + dcb) - d).abs());
                }
            }
            if has_common && min_cyc > 3.0 {
                continue;
            }
            kept.push((a, b, d, prom));
        }
        s1_kept_counts[pass_idx] = kept.len();
        let mut deg_cnt = vec![0usize; n];
        for &(a, b, _, _) in &kept {
            deg_cnt[a] += 1;
            deg_cnt[b] += 1;
        }
        let pw = if pass_idx == 0 {
            if sym_ratio > 0.7 { 0.12 } else { 0.55 }
        } else if sym_ratio > 0.7 {
            0.15
        } else {
            0.85
        };
        let delta = solve_irls_azimuth(n, &kept, &deg_cnt, locked, pw);
        for i in 0..n {
            if !locked[i] && delta[i].abs() > 1e-6 {
                poses[i] = rotate_pose_around(&poses[i], &obj_center, &up, delta[i].to_radians());
            }
        }
    }
    let dt_s1 = t_s1.elapsed().as_secs_f64();

    let t_s2 = Instant::now();
    let centers_s1: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let dirs_s1: Vec<V3> = centers_s1.iter().map(|c| unit(&sub(c, &obj_center))).collect();
    let dists_s1: Vec<f64> = centers_s1.iter().map(|c| norm(&sub(c, &obj_center))).collect();
    let mut dists_copy = dists_s1.clone();
    let med_r = percentile(&mut dists_copy, 0.5).max(1e-6);
    let sphere_s1 = fit_camera_dome(&centers_s1, &obj_center, &up);

    let mut msac_copy = view_msac0.clone();
    let med_msac = percentile(&mut msac_copy, 0.5);
    let wide_set: HashSet<usize> = (0..n)
        .filter(|&i| {
            let r_z = sphere_s1.map_or(0.0, |dm| dm.sphere_residual_norm(&centers_s1[i]).abs());
            if sym_ratio < 0.75 {
                view_msac0[i] < 0.35 * med_msac || (sphere_s1.is_some() && r_z > 2.5)
            } else {
                sphere_s1.is_some() && r_z > 2.5
            }
        })
        .collect();

    let poses_snap = poses.to_vec();
    let refined_out: Vec<(CameraPose, bool)> = (0..n)
        .into_par_iter()
        .map(|i| {
            if locked[i] {
                return (poses_snap[i].clone(), false);
            }
            let is_wide = wide_set.contains(&i);
            let base = &poses_snap[i];
            if sym_ratio >= 0.75 && !is_wide {
                let (_, se0) = fit_4dof_support(base, &ch_pts, &sdirs, &obs_sup[i], med_r);
                if se0 <= 0.85 {
                    return (poses_snap[i].clone(), false);
                }
            }
            let mut nbr_order: Vec<(usize, f64)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| (j, dot(&dirs_s1[i], &dirs_s1[j])))
                .collect();
            nbr_order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut nbrs: Vec<usize> = nbr_order
                .iter()
                .filter(|&&(j, _)| !wide_set.contains(&j))
                .take(8)
                .map(|&(j, _)| j)
                .collect();
            if nbrs.len() < 4 {
                nbrs = nbr_order.iter().take(8).map(|&(j, _)| j).collect();
            }

            let nbr_matches: Vec<(usize, Vec<(V2, V2)>)> = nbrs
                .iter()
                .filter_map(|&j| {
                    let key = (i.min(j), i.max(j));
                    let m = raw_pairs.get(&key)?;
                    let oriented = if i < j {
                        m.clone()
                    } else {
                        m.iter().map(|&(a, b)| (b, a)).collect()
                    };
                    Some((j, oriented))
                })
                .collect();

            let right_ax = [base.r_w2c[0], base.r_w2c[1], base.r_w2c[2]];
            let eval = |d_el: f64, d_az: f64| -> (f64, f64, CameraPose) {
                let p1 = rotate_pose_around(base, &obj_center, &right_ax, d_el.to_radians());
                let p2 = rotate_pose_around(&p1, &obj_center, &up, d_az.to_radians());
                let (pf, se) = fit_4dof_support(&p2, &ch_pts, &sdirs, &obs_sup[i], med_r);
                let cf = pf.center();
                let mut ff = 0.0;
                for (j, matches) in &nbr_matches {
                    ff += pair_msac_score(&pf, &cf, &poses_snap[*j], &centers_s1[*j], matches, &obj_center, hull_radius, min_depth, 2.5);
                }
                let zncc = if sym_ratio < 0.75 {
                    pairwise_zncc_zbuf(&pf, &cf, &grays[i], &poses_snap, &centers_s1, &grays, &nbrs, &surf_sub)
                } else {
                    0.0
                };
                let r_pen = sphere_s1.map_or(0.0, |dm| dm.sphere_residual_norm(&cf).abs());
                let score = if sym_ratio < 0.75 {
                    2.0 * zncc + 0.06 * ff - 0.55 * se - 0.15 * r_pen
                } else {
                    0.02 * ff - 1.20 * se - 0.35 * r_pen
                };
                (score, se, pf)
            };

            let (sc0, se0, pf0) = eval(0.0, 0.0);
            let mut best_sc = sc0;
            let mut best_pose = pf0;
            let mut best_da = (0.0_f64, 0.0_f64);
            if sym_ratio < 0.75 {
                if is_wide {
                    for el_i in (-18..=12).step_by(3) {
                        for az_i in (-9..=9).step_by(3) {
                            if el_i == 0 && az_i == 0 {
                                continue;
                            }
                            let (sc, _, pf) = eval(el_i as f64, az_i as f64);
                            if sc > best_sc {
                                best_sc = sc;
                                best_pose = pf;
                                best_da = (el_i as f64, az_i as f64);
                            }
                        }
                    }
                } else {
                    for el_i in -2..=2 {
                        for az_i in -2..=2 {
                            if el_i == 0 && az_i == 0 {
                                continue;
                            }
                            let (sc, _, pf) = eval(el_i as f64, az_i as f64);
                            if sc > best_sc {
                                best_sc = sc;
                                best_pose = pf;
                                best_da = (el_i as f64, az_i as f64);
                            }
                        }
                    }
                }
                let refine_steps: &[f64] = if is_wide { &[1.0, 0.5, 0.25] } else { &[0.5, 0.25] };
                for &st in refine_steps {
                    let (ce, ca) = best_da;
                    for de in [-st, 0.0, st] {
                        for da in [-st, 0.0, st] {
                            if de == 0.0 && da == 0.0 {
                                continue;
                            }
                            let (sc, _, pf) = eval(ce + de, ca + da);
                            if sc > best_sc {
                                best_sc = sc;
                                best_pose = pf;
                                best_da = (ce + de, ca + da);
                            }
                        }
                    }
                }
                (best_pose, best_da.0.abs() > 1e-6 || best_da.1.abs() > 1e-6)
            } else {
                let mut best_se = se0;
                let lim = if is_wide { 4 } else { 3 };
                for el_i in -lim..=lim {
                    if el_i == 0 {
                        continue;
                    }
                    let (sc, se, pf) = eval(el_i as f64, 0.0);
                    if sc > best_sc {
                        best_sc = sc;
                        best_se = se;
                        best_pose = pf;
                        best_da = (el_i as f64, 0.0);
                    }
                }
                for &st in &[0.5_f64, 0.25] {
                    let ce = best_da.0;
                    for de in [-st, st] {
                        let (sc, se, pf) = eval(ce + de, 0.0);
                        if sc > best_sc {
                            best_sc = sc;
                            best_se = se;
                            best_pose = pf;
                            best_da = (ce + de, 0.0);
                        }
                    }
                }
                if is_wide || (best_sc > sc0 + 0.10 && best_se < se0 - 0.15) {
                    (best_pose, true)
                } else {
                    (poses_snap[i].clone(), false)
                }
            }
        })
        .collect();
    let mut s2_moved = 0usize;
    for (i, (p, mv)) in refined_out.into_iter().enumerate() {
        poses[i] = p;
        if mv {
            s2_moved += 1;
        }
    }
    let dt_s2 = t_s2.elapsed().as_secs_f64();

    let centers_s2: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let dirs_s2: Vec<V3> = centers_s2.iter().map(|c| unit(&sub(c, &obj_center))).collect();
    let mut extra_pairs = Vec::new();
    for a in 0..n {
        let mut order: Vec<(usize, f64)> = (0..n)
            .filter(|&b| b != a)
            .map(|b| (b, dot(&dirs_s2[a], &dirs_s2[b])))
            .filter(|&(_, c)| c >= cos42)
            .collect();
        order.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
        for &(b, _) in order.iter().take(18) {
            let key = (a.min(b), a.max(b));
            if pair_seen.insert(key) {
                extra_pairs.push(key);
            }
        }
    }
    if !extra_pairs.is_empty() {
        let extra_matched: Vec<(usize, usize, Vec<(u8, u32, u32)>)> = extra_pairs
            .par_iter()
            .filter_map(|&(a, b)| {
                let mut idx_ms: Vec<(u8, u32, u32)> = Vec::new();
                for (src, ratio, (pts, descs)) in [
                    (0_u8, 0.84_f32, (&hp_pts, &hp_desc)),
                    (1_u8, 0.84_f32, (&cl_pts, &cl_desc)),
                    (2_u8, 0.78_f32, (&pre_pts, &pre_desc)),
                ] {
                    if pts[a].len() < 8 || pts[b].len() < 8 {
                        continue;
                    }
                    for m in mutual_ratio_matches(&descs[a], &descs[b], ratio) {
                        idx_ms.push((src, m[0], m[1]));
                    }
                }
                (idx_ms.len() >= 10).then_some((a, b, idx_ms))
            })
            .collect();
        idx_pairs.extend(extra_matched);
    }

    let t_rc1 = Instant::now();
    let check_views = select_check_views(&dirs_s2, 12);
    let (ch_ba, obj_c_ba, hull_r_ba) = if sym_ratio < 0.75 || !wide_set.is_empty() {
        if let Some(ref mut rc) = recarve {
            let fresh = rc(poses);
            if fresh.len() >= 100 {
                let oc = fresh
                    .iter()
                    .fold([0.0; 3], |acc, (p, _)| add(&acc, p, 1.0 / fresh.len() as f64));
                let hr = fresh
                    .iter()
                    .map(|(p, _)| norm(&sub(p, &oc)))
                    .fold(0.0_f64, f64::max)
                    * 1.15;
                (outer_envelope(&fresh, oc), oc, hr.max(hull_radius * 0.5))
            } else {
                (ch_pts.clone(), obj_center, hull_radius)
            }
        } else {
            (ch_pts.clone(), obj_center, hull_radius)
        }
    } else {
        (ch_pts.clone(), obj_center, hull_radius)
    };
    let mut dt_rc = t_rc1.elapsed().as_secs_f64();

    let centers_p1: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let mut d_p1: Vec<f64> = centers_p1.iter().map(|c| norm(&sub(c, &obj_c_ba))).collect();
    let mr_p1 = percentile(&mut d_p1, 0.5).max(1e-6);
    let sp_p1 = fit_camera_dome(&centers_p1, &obj_c_ba, &up);

    let t_tr1 = Instant::now();
    let ba_tracks = build_clean_tracks(
        poses,
        &sdfs,
        &check_views,
        &idx_pairs,
        &hp_pts,
        &cl_pts,
        &pre_pts,
        &obj_c_ba,
        hull_r_ba,
        min_depth,
        4.0,
        3.5,
        4.0,
        false,
        2500,
    );
    let mut dt_tr = t_tr1.elapsed().as_secs_f64();
    let t_ba1 = Instant::now();
    let mut ba_ran = run_joint_ba(
        poses,
        locked,
        &ba_tracks,
        &ch_ba,
        &sdirs,
        &obs_sup,
        sp_p1,
        mr_p1,
        BaParams {
            w_sil: 0.35,
            w_sil_low: 0.70,
            w_rad: 1.6,
            w_rad_low: 4.5,
            w_rot_p: 0.15,
            w_t_p: 0.15,
            w_two_view: 1.0,
            f_scale: 1.5,
            use_cauchy: false,
            low_mult: 5.0,
            max_iters: 20,
        },
    );
    let dt_ba1 = t_ba1.elapsed().as_secs_f64();
    let mut dt_ba2 = 0.0_f64;
    let mut ba_tracks2_len = 0usize;
    let mut rescued_ids: Vec<usize> = Vec::new();
    if ba_ran {
        let t_rc2 = Instant::now();
        let ch_ba2 = if sym_ratio < 0.75 {
            if let Some(rc) = recarve {
                let fresh2 = rc(poses);
                if fresh2.len() >= 100 {
                    outer_envelope(&fresh2, obj_c_ba)
                } else {
                    ch_ba.clone()
                }
            } else {
                ch_ba.clone()
            }
        } else {
            ch_ba.clone()
        };
        dt_rc += t_rc2.elapsed().as_secs_f64();
        let mut obs_p1 = vec![0usize; n];
        for tr in &ba_tracks {
            for &(v, _) in &tr.obs {
                obs_p1[v] += 1;
            }
        }
        let centers_p2: Vec<V3> = poses.iter().map(CameraPose::center).collect();
        let mut d_p2: Vec<f64> = centers_p2.iter().map(|c| norm(&sub(c, &obj_c_ba))).collect();
        let mr_p2 = percentile(&mut d_p2, 0.5).max(1e-6);
        let strong_centers: Vec<V3> = (0..n)
            .filter(|&i| obs_p1[i] >= 15)
            .map(|i| centers_p2[i])
            .collect();
        let sp_p2 = if strong_centers.len() >= 12 {
            fit_camera_dome(&strong_centers, &obj_c_ba, &up)
        } else {
            fit_camera_dome(&centers_p2, &obj_c_ba, &up)
        };
        if sym_ratio < 0.75 {
            let poses_p1 = poses.to_vec();
            let dirs_p1: Vec<V3> = centers_p2.iter().map(|c| unit(&sub(c, &obj_c_ba))).collect();
            let rescued: Vec<(usize, CameraPose)> = (0..n)
                .into_par_iter()
                .filter(|&i| !locked[i] && (obs_p1[i] < 10 || wide_set.contains(&i)))
                .filter_map(|i| {
                    let base = &poses_p1[i];
                    let (_, init_se) = fit_4dof_support(base, &ch_ba2, &sdirs, &obs_sup[i], mr_p2);
                    if obs_p1[i] >= 10 && init_se <= 1.25 {
                        return None;
                    }
                    let mut nbr_order: Vec<(usize, f64)> = (0..n)
                        .filter(|&j| j != i && obs_p1[j] >= 12)
                        .map(|j| (j, dot(&dirs_p1[i], &dirs_p1[j])))
                        .collect();
                    nbr_order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let nbr_matches: Vec<(usize, Vec<(V2, V2)>)> = nbr_order
                        .iter()
                        .take(8)
                        .filter_map(|&(j, _)| {
                            let key = (i.min(j), i.max(j));
                            let m = raw_pairs.get(&key)?;
                            let oriented = if i < j {
                                m.clone()
                            } else {
                                m.iter().map(|&(a, b)| (b, a)).collect()
                            };
                            Some((j, oriented))
                        })
                        .collect();
                    let right_ax = [base.r_w2c[0], base.r_w2c[1], base.r_w2c[2]];
                    let r_targ_i = sp_p2.map_or(0.0, |dm| dm.target_radius(&base.center()));
                    let eval_p1 = |d_el: f64, d_az: f64| -> (f64, f64, CameraPose) {
                        let p1 = rotate_pose_around(base, &obj_c_ba, &right_ax, d_el.to_radians());
                        let p2 = rotate_pose_around(&p1, &obj_c_ba, &up, d_az.to_radians());
                        let (pf, se) = fit_4dof_support(&p2, &ch_ba2, &sdirs, &obs_sup[i], mr_p2);
                        let cf = pf.center();
                        let mut ff = 0.0;
                        for (j, matches) in &nbr_matches {
                            ff += pair_msac_score(
                                &pf,
                                &cf,
                                &poses_p1[*j],
                                &centers_p2[*j],
                                matches,
                                &obj_c_ba,
                                hull_r_ba,
                                min_depth,
                                2.0,
                            );
                        }
                        let r_pen = sp_p2.map_or(0.0, |dm| {
                            (norm(&sub(&cf, &dm.center)) - r_targ_i).abs() / dm.sigma
                        });
                        (0.06 * ff - 0.85 * se - 0.45 * r_pen, se, pf)
                    };
                    let (sc0, se0, pf0) = eval_p1(0.0, 0.0);
                    let mut best_sc = sc0;
                    let mut best_se = se0;
                    let mut best_pose = pf0;
                    let mut best_da = (0.0_f64, 0.0_f64);
                    for el_i in -4..=4 {
                        for az_i in -4..=4 {
                            if el_i == 0 && az_i == 0 {
                                continue;
                            }
                            let (sc, se, pf) = eval_p1(el_i as f64, az_i as f64);
                            if sc > best_sc {
                                best_sc = sc;
                                best_se = se;
                                best_pose = pf;
                                best_da = (el_i as f64, az_i as f64);
                            }
                        }
                    }
                    for &st in &[0.5_f64, 0.25, 0.125] {
                        let (ce, ca) = best_da;
                        for de in [-st, 0.0, st] {
                            for da in [-st, 0.0, st] {
                                if de == 0.0 && da == 0.0 {
                                    continue;
                                }
                                let (sc, se, pf) = eval_p1(ce + de, ca + da);
                                if sc > best_sc {
                                    best_sc = sc;
                                    best_se = se;
                                    best_pose = pf;
                                    best_da = (ce + de, ca + da);
                                }
                            }
                        }
                    }
                    (best_sc > sc0 + 0.15 && (obs_p1[i] < 10 || best_se < se0 - 0.15))
                        .then_some((i, best_pose))
                })
                .collect();
            for (i, p) in rescued {
                rescued_ids.push(poses[i].frame_idx);
                poses[i] = p;
            }
        }
        let t_tr2 = Instant::now();
        let ba_tracks2 = build_clean_tracks(
            poses,
            &sdfs,
            &check_views,
            &idx_pairs,
            &hp_pts,
            &cl_pts,
            &pre_pts,
            &obj_c_ba,
            hull_r_ba,
            min_depth,
            2.2,
            1.8,
            if sym_ratio >= 0.75 { 5.0 } else { 4.0 },
            true,
            2500,
        );
        dt_tr += t_tr2.elapsed().as_secs_f64();
        ba_tracks2_len = ba_tracks2.len();
        if ba_tracks2.len() >= 40 {
            let t_b2 = Instant::now();
            ba_ran |= run_joint_ba(
                poses,
                locked,
                &ba_tracks2,
                &ch_ba2,
                &sdirs,
                &obs_sup,
                sp_p2,
                mr_p2,
                BaParams {
                    w_sil: 0.30,
                    w_sil_low: if sym_ratio >= 0.75 { 0.65 } else { 0.85 },
                    w_rad: 3.5,
                    w_rad_low: 4.5,
                    w_rot_p: 0.09,
                    w_t_p: 0.09,
                    w_two_view: 0.55,
                    f_scale: if sym_ratio >= 0.75 { 0.85 } else { 0.95 },
                    use_cauchy: true,
                    low_mult: if sym_ratio < 0.75 { 3.0 } else { 2.5 },
                    max_iters: 16,
                },
            );
            dt_ba2 = t_b2.elapsed().as_secs_f64();
        }
    }

    let (after_med, after_mean, after_cnt) =
        feature_reproj_stats(poses, &raw_pairs, &obj_center, hull_radius, min_depth);
    eprintln!(
        "[photo timing] total={:.2}s feat={:.2}s (m={:?}) match={:.2}s s1={:.2}s s2={:.2}s(mv={}) rc={:.2}s tr={:.2}s ba={:.2}+{:.2}s tracks=[{},{}] p1_resc={:?}",
        t_all.elapsed().as_secs_f64(),
        dt_feat,
        tot_m,
        dt_match,
        dt_s1,
        dt_s2,
        s2_moved,
        dt_rc,
        dt_tr,
        dt_ba1,
        dt_ba2,
        ba_tracks.len(),
        ba_tracks2_len,
        rescued_ids
    );
    notes.push(format!(
        "photo refine: sym={sym_ratio:.3}, pairs={}, az_edges={}/{}, wide_rescue={}, ba_tracks={}/{}({}), masked-feature reproj med {:.2}->{:.2} px (mean {:.2}->{:.2} px over {}->{} inliers)",
        raw_pairs.len(),
        s1_kept_counts[0],
        s1_kept_counts[1],
        wide_set.len(),
        ba_tracks.len(),
        ba_tracks2_len,
        if ba_ran { "ok" } else { "skip" },
        before_med,
        after_med,
        before_mean,
        after_mean,
        before_cnt,
        after_cnt,
    ));
    true
}
