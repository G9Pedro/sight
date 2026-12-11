use crate::auto_types::{CameraPose, FeatureSet, IngestedPacket, MaskImage};
use crate::ba::{self, BaCamera, BaLens, BaObs, BaProblem};
use crate::features::{blur, cached_gray, clahe, dot128, load_gray, mutual_ratio_matches, remember_gray, upsample_bicubic, Gray};
use crate::geom::{add, cross, dot, lm_small, mul3, mv3, norm, rodrigues, sub, tr3, unit, M3, V2, V3};
use crate::hull::MaskField;
use crate::linalg::{chol_solve, chol_solve_lower, cholesky_lower_inplace, cholesky_ridged, solve_small, Mat};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

const SUPPORT_DIRS: usize = 64;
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

#[inline]
fn gray_at(g: &Gray, x: isize, y: isize) -> f32 {
    let x = x.clamp(0, g.w as isize - 1) as usize;
    let y = y.clamp(0, g.h as isize - 1) as usize;
    g.v[y * g.w + x]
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

fn dog_orientations(g: &Gray, x: f32, y: f32, sigma: f32) -> Vec<f32> {
    const BINS: usize = 36;
    let sw = 1.5 * sigma;
    let rad = (3.0 * sw).round() as isize;
    let mut hist = [0.0_f32; BINS];
    let (cx, cy) = (x.round() as isize, y.round() as isize);
    let (fx, fy) = (x - cx as f32, y - cy as f32);
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let (px, py) = (cx + dx, cy + dy);
            if px < 1 || py < 1 || px >= g.w as isize - 1 || py >= g.h as isize - 1 {
                continue;
            }
            let ox = dx as f32 - fx;
            let oy = dy as f32 - fy;
            let gx = gray_at(g, px + 1, py) - gray_at(g, px - 1, py);
            let gy = gray_at(g, px, py + 1) - gray_at(g, px, py - 1);
            let mag = (gx * gx + gy * gy).sqrt();
            let wgt = (-(ox * ox + oy * oy) / (2.0 * sw * sw)).exp();
            let ang = gy.atan2(gx);
            let b = ((ang + std::f32::consts::PI) / std::f32::consts::TAU * BINS as f32).floor() as isize;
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

fn rootsift_desc(g: &Gray, x: f32, y: f32, sigma: f32, angle: f32) -> [f32; 128] {
    const D: usize = 4;
    const N: usize = 8;
    let hw = 3.0 * sigma;
    let rad = ((hw * std::f32::consts::SQRT_2 * (D as f32 + 1.0) * 0.5).round() as isize)
        .min(((g.w * g.w + g.h * g.h) as f32).sqrt() as isize);
    let (ca, sa) = (angle.cos(), angle.sin());
    let mut hist = [0.0_f32; (D + 2) * (D + 2) * (N + 2)];
    let bins_per_rad = N as f32 / std::f32::consts::TAU;
    let exp_scale = -1.0 / (D as f32 * D as f32 * 0.5);
    let (cx, cy) = (x.round() as isize, y.round() as isize);
    let (fx, fy) = (x - cx as f32, y - cy as f32);
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let ox = dx as f32 - fx;
            let oy = dy as f32 - fy;
            let c_rot = (ca * ox + sa * oy) / hw;
            let r_rot = (-sa * ox + ca * oy) / hw;
            let rbin = r_rot + D as f32 * 0.5 - 0.5;
            let cbin = c_rot + D as f32 * 0.5 - 0.5;
            if rbin <= -1.0 || rbin >= D as f32 || cbin <= -1.0 || cbin >= D as f32 {
                continue;
            }
            let (px, py) = (cx + dx, cy + dy);
            if px < 1 || py < 1 || px >= g.w as isize - 1 || py >= g.h as isize - 1 {
                continue;
            }
            let gx = gray_at(g, px + 1, py) - gray_at(g, px - 1, py);
            let gy = gray_at(g, px, py + 1) - gray_at(g, px, py - 1);
            let mag = (gx * gx + gy * gy).sqrt() * ((c_rot * c_rot + r_rot * r_rot) * exp_scale).exp();
            let mut ori = gy.atan2(gx) - angle;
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
                        let idx = ((ri + 1) as usize * (D + 2) + (ci + 1) as usize) * (N + 2) + oi;
                        hist[idx] += mag * wr * wc * wo;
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

fn is_interior_fg(mask: &MaskImage, ix: i64, iy: i64) -> bool {
    mask.is_foreground(ix, iy)
        && mask.is_foreground(ix - 1, iy)
        && mask.is_foreground(ix + 1, iy)
        && mask.is_foreground(ix, iy - 1)
        && mask.is_foreground(ix, iy + 1)
}

fn detect_cropped_dog(
    crop: &Gray,
    ox: f64,
    oy: f64,
    mask: &MaskImage,
    contrast: f32,
    cap: usize,
) -> (Vec<V2>, Vec<f32>) {
    let up = crop.w.max(crop.h) <= 720;
    let (base_in, init_sig, coord_scale) = if up {
        (upsample_bicubic(crop), 1.0_f32, 0.5_f32)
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
        if next.w.min(next.h) < 24 {
            break;
        }
        cur = next;
    }

    let mut cands: Vec<(f32, usize, usize, f32, f32, f32)> = Vec::new();
    let pre = 0.5 * contrast;
    for (o, (_, d)) in octaves.iter().enumerate() {
        let (w, h) = (d[0].w, d[0].h);
        let scale_k = 2.0_f64.powi(o as i32) * f64::from(coord_scale);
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
                    let ix = (ox + x as f64 * scale_k).round() as i64;
                    let iy = (oy + y as f64 * scale_k).round() as i64;
                    if !mask.is_foreground(ix, iy) {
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
                    let mut off = [0.0_f64; 3];
                    let mut grad = [0.0_f64; 3];
                    let mut val = 0.0_f64;
                    let mut hm_last = [0.0_f64; 9];
                    let mut det_last = 0.0_f64;
                    let mut ok = false;
                    let wi = w as isize;
                    for iter in 0..7 {
                        let at = |ss: isize, xx: isize, yy: isize| d[ss as usize].v[(yy * wi + xx) as usize] as f64;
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
                        let hm = [dxx, dxy, dxs, dxy, dyy, dys, dxs, dys, dss];
                        let det = crate::sfm::det3(&hm);
                        if det.abs() < 1e-18 || !det.is_finite() {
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
                        off = [
                            -(inv[0] * dx + inv[1] * dy + inv[2] * ds),
                            -(inv[3] * dx + inv[4] * dy + inv[5] * ds),
                            -(inv[6] * dx + inv[7] * dy + inv[8] * ds),
                        ];
                        grad = [dx, dy, ds];
                        val = c;
                        hm_last = hm;
                        det_last = det;
                        let lim = if iter < 5 { 0.5 } else { 0.58 };
                        if off.iter().all(|v| v.is_finite() && v.abs() < lim) {
                            ok = true;
                            break;
                        }
                        let sx = off[0].round().clamp(-1.0, 1.0) as isize;
                        let sy = off[1].round().clamp(-1.0, 1.0) as isize;
                        let ss = off[2].round().clamp(-1.0, 1.0) as isize;
                        if sx == 0 && sy == 0 && ss == 0 {
                            ok = off.iter().all(|v| v.is_finite() && v.abs() < 0.6);
                            break;
                        }
                        rx += sx;
                        ry += sy;
                        rs += ss;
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
                    let resp_s = val + 0.5 * (grad[0] * off[0] + grad[1] * off[1] + grad[2] * off[2]);
                    if !resp_s.is_finite() || resp_s.abs() < contrast as f64 {
                        continue;
                    }
                    let sign = if resp_s > 0.0 { -1.0 } else { 1.0 };
                    let h00 = sign * hm_last[0];
                    let h01 = sign * hm_last[1];
                    let h11 = sign * hm_last[4];
                    let h22 = sign * hm_last[8];
                    let det2 = h00 * h11 - h01 * h01;
                    if !(h00 > 0.0 && h11 > 0.0 && h22 > 0.0 && det2 > 0.0 && sign * det_last > 0.0) {
                        continue;
                    }
                    let tr = h00 + h11;
                    let er = DOG_EDGE_R as f64;
                    if tr * tr * er >= (er + 1.0) * (er + 1.0) * det2 {
                        continue;
                    }
                    let fx = (rx as f64 + off[0]) as f32;
                    let fy = (ry as f64 + off[1]) as f32;
                    let ix_f = (ox + f64::from(fx) * scale_k).round() as i64;
                    let iy_f = (oy + f64::from(fy) * scale_k).round() as i64;
                    if !is_interior_fg(mask, ix_f, iy_f) {
                        continue;
                    }
                    let sigma_oct = DOG_SIGMA0 * 2.0_f32.powf((rs as f32 + off[2] as f32) / DOG_SCALES as f32);
                    cands.push((resp_s.abs() as f32, o, rs as usize, fx, fy, sigma_oct));
                }
            }
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    cands.truncate(cap);
    let mut pts = Vec::with_capacity(cands.len());
    let mut descs = Vec::with_capacity(cands.len() * 128);
    for (_, o, s, x, y, sigma_oct) in cands {
        let g = &octaves[o].0[s];
        let scale_k = 2.0_f64.powi(o as i32) * f64::from(coord_scale);
        for ang in dog_orientations(g, x, y, sigma_oct) {
            let d = rootsift_desc(g, x, y, sigma_oct, ang);
            if d.iter().any(|&v| v > 0.0) {
                pts.push([ox + f64::from(x) * scale_k, oy + f64::from(y) * scale_k]);
                descs.extend_from_slice(&d);
            }
        }
    }
    (pts, descs)
}

fn extract_pre_fg_features(fs: &FeatureSet, mask: &MaskImage, gw: usize, gh: usize, cap: usize) -> (Vec<V2>, Vec<f32>) {
    let sx = mask.width as f64 / gw.max(1) as f64;
    let sy = mask.height as f64 / gh.max(1) as f64;
    let mut idxs: Vec<usize> = fs
        .keypoints
        .iter()
        .enumerate()
        .filter(|(_, k)| {
            let ix = (k.x as f64 * sx).round() as i64;
            let iy = (k.y as f64 * sy).round() as i64;
            is_interior_fg(mask, ix, iy) && k.descriptor.iter().any(|&v| v > 0.0)
        })
        .map(|(i, _)| i)
        .collect();
    if idxs.len() > cap {
        idxs.sort_by(|&a, &b| fs.keypoints[b].response.total_cmp(&fs.keypoints[a].response));
        idxs.truncate(cap);
    }
    let mut pts = Vec::with_capacity(idxs.len());
    let mut descs = Vec::with_capacity(idxs.len() * 128);
    for i in idxs {
        let k = &fs.keypoints[i];
        pts.push([k.x as f64, k.y as f64]);
        descs.extend_from_slice(&k.descriptor);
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

fn outer_envelope(surface: &[(V3, V3)], center: V3) -> Vec<V3> {
    let n_dirs = 600usize;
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

#[inline]
fn pose_ray_world(pose: &CameraPose, rc2w: &M3, uv: V2) -> V3 {
    let l = ba::lens_params(pose);
    let asp = ba::lens_aspect(pose);
    let n = ba::undistort_aspect(&l, asp, uv);
    unit(&mv3(rc2w, &[n[0], n[1], 1.0]))
}

fn fundamental(pa: &CameraPose, pb: &CameraPose) -> M3 {
    let r_rel = mul3(&pb.r_w2c, &tr3(&pa.r_w2c));
    let t_rel = sub(&pb.t_w2c, &mv3(&r_rel, &pa.t_w2c));
    let e = mul3(&skew(&t_rel), &r_rel);
    let fya = pa.fy();
    let fyb = pb.fy();
    let ka_inv = [1.0 / pa.focal, 0.0, -pa.cx / pa.focal, 0.0, 1.0 / fya, -pa.cy / fya, 0.0, 0.0, 1.0];
    let kb_inv = [1.0 / pb.focal, 0.0, -pb.cx / pb.focal, 0.0, 1.0 / fyb, -pb.cy / fyb, 0.0, 0.0, 1.0];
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
    let d1 = pose_ray_world(pa, &tr3(&pa.r_w2c), a);
    let d2 = pose_ray_world(pb, &tr3(&pb.r_w2c), b);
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
    let fy = base.fy();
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
            let v = base.cy + fy * c[1] / z;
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
    grays: &[Arc<Gray>],
    nbrs: &[usize],
    surf_pts: &[(V3, V3)],
) -> f64 {
    let (w, h) = (gray_a.w, gray_a.h);
    let gw = w.div_ceil(2);
    let gh = h.div_ceil(2);
    let mut zb: HashMap<usize, (f64, usize, f64, f64)> = HashMap::new();
    for (idx, (p, n)) in surf_pts.iter().enumerate() {
        let vd = unit(&sub(center_a, p));
        if dot(n, &vd) <= 0.12 {
            continue;
        }
        let pc = pose_a.to_camera(p);
        if pc[2] <= 1e-4 {
            continue;
        }
        let Some(uv) = pose_a.project(p) else { continue };
        if !(uv[0] >= 3.0 && uv[0] < (w - 4) as f64 && uv[1] >= 3.0 && uv[1] < (h - 4) as f64) {
            continue;
        }
        let key = (uv[1].round() as usize / 2) * gw + (uv[0].round() as usize / 2);
        if key >= gw * gh {
            continue;
        }
        match zb.get(&key) {
            Some(&(z_old, _, _, _)) if z_old <= pc[2] => {}
            _ => {
                zb.insert(key, (pc[2], idx, uv[0], uv[1]));
            }
        }
    }
    if zb.len() < 20 {
        return 0.0;
    }
    let vis: Vec<(usize, f64)> = zb
        .values()
        .map(|&(_, idx, u, v)| (idx, f64::from(gray_a.sample_bilinear(u as f32, v as f32))))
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
            let Some(uv) = pj.project(p) else { continue };
            if !(uv[0] >= 3.0 && uv[0] < (gj.w - 4) as f64 && uv[1] >= 3.0 && uv[1] < (gj.h - 4) as f64) {
                continue;
            }
            ga_v.push(va);
            gj_v.push(f64::from(gj.sample_bilinear(uv[0] as f32, uv[1] as f32)));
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

fn fit_camera_sphere(centers: &[V3], up: &V3) -> (V3, f64, f64, f64, f64, bool, bool) {
    let n = centers.len();
    if n < 6 {
        let mean = centers.iter().fold([0.0; 3], |a, c| add(&a, c, 1.0 / n.max(1) as f64));
        return (mean, 0.0, 1.0, 0.01, 1.0, false, false);
    }
    let mut weights = vec![1.0_f64; n];
    let mut s_dome = centers.iter().fold([0.0; 3], |a, c| add(&a, c, 1.0 / n as f64));
    for _ in 0..4 {
        let mut ata = vec![vec![0.0_f64; 4]; 4];
        let mut atb = vec![0.0_f64; 4];
        for (i, c) in centers.iter().enumerate() {
            let w = weights[i];
            let row = [2.0 * c[0], 2.0 * c[1], 2.0 * c[2], 1.0];
            let rhs = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
            for a in 0..4 {
                atb[a] += w * row[a] * rhs;
                for b in 0..4 {
                    ata[a][b] += w * row[a] * row[b];
                }
            }
        }
        for a in 0..4 {
            ata[a][a] += 1e-10;
        }
        let Some(sol) = solve_small(&ata, &atb) else {
            break;
        };
        if !sol.iter().all(|v| v.is_finite()) {
            break;
        }
        let cand = [sol[0], sol[1], sol[2]];
        let r2 = sol[3] + dot(&cand, &cand);
        if !(r2 > 1e-12) {
            break;
        }
        let r_est = r2.sqrt();
        s_dome = cand;
        let mut errs: Vec<f64> = centers.iter().map(|c| (norm(&sub(c, &s_dome)) - r_est).abs()).collect();
        let med_e = percentile(&mut errs, 0.5).max(1e-4 * r_est);
        let h = 2.0 * med_e;
        for (i, c) in centers.iter().enumerate() {
            let e = (norm(&sub(c, &s_dome)) - r_est).abs();
            weights[i] = if e <= h { 1.0 } else { h / e };
        }
    }
    let ds: Vec<f64> = centers.iter().map(|c| norm(&sub(c, &s_dome))).collect();
    let els: Vec<f64> = centers
        .iter()
        .map(|c| dot(&unit(&sub(c, &s_dome)), up).clamp(-1.0, 1.0).asin())
        .collect();
    let (sl, int, std) = linear_fit_radius(&els, &ds);
    let mut dc = ds.clone();
    let mr = percentile(&mut dc, 0.5).max(1e-6);
    let pure_res: Vec<f64> = ds.iter().map(|&d| (d - mr).abs()).collect();
    let mut pr_sorted = pure_res;
    let pure_mad = 1.4826 * percentile(&mut pr_sorted, 0.5);
    let mut el_sorted = els.clone();
    let el_span = percentile(&mut el_sorted, 0.92) - percentile(&mut el_sorted, 0.08);
    let use_rp = std / mr < 0.05;
    let is_pure_sphere = use_rp && pure_mad / mr < 0.015 && el_span >= 10.0_f64.to_radians();
    (s_dome, sl, int, std.max(0.004 * mr), mr, use_rp, is_pure_sphere)
}

fn linear_fit_radius(els: &[f64], dists: &[f64]) -> (f64, f64, f64) {
    let n = els.len() as f64;
    if n < 3.0 {
        return (0.0, dists.first().copied().unwrap_or(1.0), 1.0);
    }
    let mx = els.iter().sum::<f64>() / n;
    let my = dists.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&x, &y) in els.iter().zip(dists) {
        sxx += (x - mx) * (x - mx);
        sxy += (x - mx) * (y - my);
    }
    let slope = if sxx > 1e-9 { sxy / sxx } else { 0.0 };
    let intercept = my - slope * mx;
    let var = dists.iter().map(|&y| (y - my) * (y - my)).sum::<f64>() / n;
    (slope, intercept, var.sqrt())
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

#[derive(Clone, Copy)]
enum LossKind {
    Cauchy(f64),
    Huber(f64),
}

impl LossKind {
    #[inline]
    fn cost_w(self, e2: f64) -> (f64, f64) {
        match self {
            LossKind::Cauchy(c) => {
                let c2 = (c * c).max(1e-12);
                (c2 * (1.0 + e2 / c2).ln(), 1.0 / (1.0 + e2 / c2))
            }
            LossKind::Huber(h) => {
                let h = h.max(1e-6);
                let h2 = h * h;
                if e2 <= h2 {
                    (e2, 1.0)
                } else {
                    let e = e2.sqrt();
                    (2.0 * h * e - h2, h / e)
                }
            }
        }
    }
}

#[inline]
fn proj_jac_pose(r: &M3, t: &V3, p0: &CameraPose, x: &V3) -> Option<(V2, [[f64; 6]; 2], [[f64; 3]; 2])> {
    let rx = mv3(r, x);
    let xc = [rx[0] + t[0], rx[1] + t[1], rx[2] + t[2]];
    if !(xc[2] > 1e-6) {
        return None;
    }
    let iz = 1.0 / xc[2];
    let xn = xc[0] * iz;
    let yn = xc[1] * iz;
    let fx = p0.focal;
    let fy = p0.fy();
    let (k1, k2, p1, p2) = (p0.k1, p0.k2, p0.p1, p0.p2);
    let r2 = xn * xn + yn * yn;
    let rad = 1.0 + k1 * r2 + k2 * r2 * r2;
    let drad = k1 + 2.0 * k2 * r2;
    let dxp = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
    let dyp = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
    let uv = [fx * dxp + p0.cx, fy * dyp + p0.cy];
    if !uv[0].is_finite() || !uv[1].is_finite() {
        return None;
    }
    let a = rad + 2.0 * xn * xn * drad + 2.0 * p1 * yn + 6.0 * p2 * xn;
    let b = 2.0 * xn * yn * drad + 2.0 * p1 * xn + 2.0 * p2 * yn;
    let d = rad + 2.0 * yn * yn * drad + 6.0 * p1 * yn + 2.0 * p2 * xn;
    let g0 = [fx * a * iz, fx * b * iz, -fx * (a * xn + b * yn) * iz];
    let g1 = [fy * b * iz, fy * d * iz, -fy * (b * xn + d * yn) * iz];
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

#[derive(Clone)]
struct BaTrack {
    xyz: V3,
    src: u8,
    obs: Vec<(usize, u32, V2)>,
    weights: Vec<f64>,
}

fn uf_find_id(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let p = parent[x];
        parent[x] = parent[p];
        x = p;
    }
    x
}

fn triangulate_track_obs(
    poses: &[CameraPose],
    centers: &[V3],
    r_c2ws: &[M3],
    obs: &[(usize, u32, V2)],
    cos_min: f64,
    obj_center: &V3,
    hull_radius: f64,
    min_depth: f64,
) -> Option<V3> {
    if obs.len() < 2 {
        return None;
    }
    let mut a_mat = [[0.0_f64; 3]; 3];
    let mut b_vec = [0.0_f64; 3];
    let mut rays = Vec::with_capacity(obs.len());
    for &(v, _, uv) in obs {
        let r = pose_ray_world(&poses[v], &r_c2ws[v], uv);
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
    if min_cos > cos_min {
        return None;
    }
    let a_inv = inv3_mat(&a_mat)?;
    let x0 = [
        a_inv[0][0] * b_vec[0] + a_inv[0][1] * b_vec[1] + a_inv[0][2] * b_vec[2],
        a_inv[1][0] * b_vec[0] + a_inv[1][1] * b_vec[1] + a_inv[1][2] * b_vec[2],
        a_inv[2][0] * b_vec[0] + a_inv[2][1] * b_vec[1] + a_inv[2][2] * b_vec[2],
    ];
    if !x0.iter().all(|v| v.is_finite()) || norm(&sub(&x0, obj_center)) > hull_radius * 1.25 {
        return None;
    }
    let gn_obs: Vec<([f64; 9], [f64; 3], [f64; 7], f64, [f64; 2])> = obs
        .iter()
        .map(|&(v, _, uv)| (poses[v].r_w2c, poses[v].t_w2c, ba::lens_params(&poses[v]), ba::lens_aspect(&poses[v]), uv))
        .collect();
    let x = ba::refine_point_3d(&gn_obs, x0, 5).unwrap_or(x0);
    if !x.iter().all(|v| v.is_finite()) || norm(&sub(&x, obj_center)) > hull_radius {
        return None;
    }
    for &(v, _, _) in obs {
        if poses[v].to_camera(&x)[2] < min_depth {
            return None;
        }
    }
    Some(x)
}

fn build_clean_tracks(
    poses: &[CameraPose],
    idx_pairs: &[(usize, usize, Vec<(u8, u32, u32)>)],
    hp_pts: &[Vec<V2>],
    cl_pts: &[Vec<V2>],
    obj_center: &V3,
    hull_radius: f64,
    min_depth: f64,
    edge_px: f64,
    track_px: f64,
    prefer_three_plus: bool,
    max_tracks: usize,
) -> Vec<BaTrack> {
    let n = poses.len();
    let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let r_c2ws: Vec<M3> = poses.iter().map(|p| tr3(&p.r_w2c)).collect();
    let cos_edge = 3.0_f64.to_radians().cos();
    let cos_track = 3.8_f64.to_radians().cos();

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
                let uva = if src == 0 { hp_pts[*a][ia as usize] } else { cl_pts[*a][ia as usize] };
                let uvb = if src == 0 { hp_pts[*b][ib as usize] } else { cl_pts[*b][ib as usize] };
                let ra = pose_ray_world(pa, rc2wa, uva);
                let rb = pose_ray_world(pb, rc2wb, uvb);
                let bb = dot(&ra, &rb);
                if bb > cos_edge {
                    continue;
                }
                let det = 1.0 - bb * bb;
                if det < 1e-6 {
                    continue;
                }
                let d = sub(cb, ca);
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
            .then(x.1.cmp(&y.1))
            .then(x.4.cmp(&y.4))
            .then(x.3.cmp(&y.3))
    });

    let words = n.div_ceil(64).max(1);
    let mut key_to_id: HashMap<(usize, u8, u32), usize> = HashMap::new();
    let mut id_to_key: Vec<(usize, u8, u32)> = Vec::new();
    let mut parent: Vec<usize> = Vec::new();
    let mut view_bits: Vec<u64> = Vec::new();

    let get_id = |k: (usize, u8, u32),
                      key_to_id: &mut HashMap<(usize, u8, u32), usize>,
                      id_to_key: &mut Vec<(usize, u8, u32)>,
                      parent: &mut Vec<usize>,
                      view_bits: &mut Vec<u64>|
     -> usize {
        if let Some(&id) = key_to_id.get(&k) {
            return id;
        }
        let id = id_to_key.len();
        key_to_id.insert(k, id);
        id_to_key.push(k);
        parent.push(id);
        let base = view_bits.len();
        view_bits.resize(base + words, 0);
        view_bits[base + (k.0 / 64)] |= 1u64 << (k.0 % 64);
        id
    };

    for &(_, a, src, ia, b, ib) in &good_edges {
        let id_a = get_id((a, src, ia), &mut key_to_id, &mut id_to_key, &mut parent, &mut view_bits);
        let id_b = get_id((b, src, ib), &mut key_to_id, &mut id_to_key, &mut parent, &mut view_bits);
        let ra = uf_find_id(&mut parent, id_a);
        let rb = uf_find_id(&mut parent, id_b);
        if ra == rb {
            continue;
        }
        let ba = ra * words;
        let bb = rb * words;
        let mut conflict = false;
        for w in 0..words {
            if (view_bits[ba + w] & view_bits[bb + w]) != 0 {
                conflict = true;
                break;
            }
        }
        if !conflict {
            parent[ra] = rb;
            for w in 0..words {
                let va = view_bits[ba + w];
                view_bits[bb + w] |= va;
            }
        }
    }

    let mut groups: HashMap<usize, Vec<(usize, u8, u32)>> = HashMap::new();
    for id in 0..id_to_key.len() {
        let r = uf_find_id(&mut parent, id);
        groups.entry(r).or_default().push(id_to_key[id]);
    }
    let group_list: Vec<Vec<(usize, u8, u32)>> = groups.into_values().filter(|g| g.len() >= 2).collect();

    let mut tracks: Vec<BaTrack> = group_list
        .into_par_iter()
        .filter_map(|nodes| {
            let src = nodes[0].1;
            let mut obs: Vec<(usize, u32, V2)> = nodes
                .into_iter()
                .map(|(v, s, idx)| {
                    let uv = if s == 0 { hp_pts[v][idx as usize] } else { cl_pts[v][idx as usize] };
                    (v, idx, uv)
                })
                .collect();
            obs.sort_unstable_by_key(|&(v, _, _)| v);
            let mut x = triangulate_track_obs(poses, &centers, &r_c2ws, &obs, cos_track, obj_center, hull_radius, min_depth)?;
            loop {
                let mut worst_i = None;
                let mut worst_e = 0.0_f64;
                for (i, &(v, _, uv)) in obs.iter().enumerate() {
                    let e = match poses[v].project(&x) {
                        Some(q) => (q[0] - uv[0]).hypot(q[1] - uv[1]),
                        None => f64::INFINITY,
                    };
                    if e > worst_e {
                        worst_e = e;
                        worst_i = Some(i);
                    }
                }
                if worst_e <= track_px && worst_e.is_finite() {
                    let weights = vec![1.0_f64; obs.len()];
                    return Some(BaTrack { xyz: x, src, obs, weights });
                }
                if obs.len() <= 2 {
                    return None;
                }
                obs.remove(worst_i?);
                x = triangulate_track_obs(poses, &centers, &r_c2ws, &obs, cos_track, obj_center, hull_radius, min_depth)?;
            }
        })
        .collect();

    if prefer_three_plus {
        let n3 = tracks.iter().filter(|t| t.obs.len() >= 3).count();
        if n3 >= 500 {
            let mut per_v3 = vec![0usize; n];
            for tr in &tracks {
                if tr.obs.len() >= 3 {
                    for &(v, _, _) in &tr.obs {
                        per_v3[v] += 1;
                    }
                }
            }
            tracks.retain(|tr| tr.obs.len() >= 3 || tr.obs.iter().any(|&(v, _, _)| per_v3[v] < 25));
        }
    }

    tracks.sort_unstable_by(|a, b| {
        b.obs
            .len()
            .cmp(&a.obs.len())
            .then_with(|| a.obs[0].0.cmp(&b.obs[0].0))
            .then_with(|| a.obs[0].2[0].total_cmp(&b.obs[0].2[0]))
            .then_with(|| a.obs[0].2[1].total_cmp(&b.obs[0].2[1]))
            .then_with(|| a.src.cmp(&b.src))
            .then_with(|| a.obs[0].1.cmp(&b.obs[0].1))
    });

    if tracks.len() > max_tracks {
        let mut selected = vec![false; tracks.len()];
        let mut per_v = vec![0usize; n];
        let mut count = 0usize;
        for (idx, tr) in tracks.iter().enumerate() {
            if tr.obs.iter().any(|&(v, _, _)| per_v[v] < 80) {
                selected[idx] = true;
                count += 1;
                for &(v, _, _) in &tr.obs {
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

fn guided_complete_tracks(
    poses: &[CameraPose],
    tracks: &mut [BaTrack],
    hp_pts: &[Vec<V2>],
    hp_desc: &[Vec<f32>],
    cl_pts: &[Vec<V2>],
    cl_desc: &[Vec<f32>],
    obj_center: &V3,
    hull_radius: f64,
    min_depth: f64,
    rad_px: f64,
    min_cos: f32,
) -> usize {
    let n = poses.len();
    let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let r_c2ws: Vec<M3> = poses.iter().map(|p| tr3(&p.r_w2c)).collect();
    let dirs: Vec<V3> = centers.iter().map(|c| unit(&sub(c, obj_center))).collect();
    let cos52 = 52.0_f64.to_radians().cos();
    let cell = 8.0_f64;

    let mut used_hp: Vec<Vec<bool>> = hp_pts.iter().map(|p| vec![false; p.len()]).collect();
    let mut used_cl: Vec<Vec<bool>> = cl_pts.iter().map(|p| vec![false; p.len()]).collect();
    for tr in tracks.iter() {
        for &(v, idx, _) in &tr.obs {
            if tr.src == 0 {
                if let Some(u) = used_hp[v].get_mut(idx as usize) {
                    *u = true;
                }
            } else if let Some(u) = used_cl[v].get_mut(idx as usize) {
                *u = true;
            }
        }
    }

    let build_grids = |pts: &[Vec<V2>]| -> Vec<HashMap<(i32, i32), Vec<u32>>> {
        pts.iter()
            .map(|vp| {
                let mut g: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
                for (i, uv) in vp.iter().enumerate() {
                    let key = ((uv[0] / cell).floor() as i32, (uv[1] / cell).floor() as i32);
                    g.entry(key).or_default().push(i as u32);
                }
                g
            })
            .collect()
    };
    let grids_hp = build_grids(hp_pts);
    let grids_cl = build_grids(cl_pts);

    let mut added_total = 0usize;
    let cos_min = 3.0_f64.to_radians().cos();
    for tr in tracks.iter_mut() {
        let mut seen_v = vec![false; n];
        for &(v, _, _) in &tr.obs {
            seen_v[v] = true;
        }
        let (pts_all, desc_all, grids, used) = if tr.src == 0 {
            (hp_pts, hp_desc, &grids_hp, &mut used_hp)
        } else {
            (cl_pts, cl_desc, &grids_cl, &mut used_cl)
        };
        let mut mean_desc = [0.0_f32; 128];
        let mut valid_d = 0usize;
        for &(v, idx, _) in &tr.obs {
            let off = idx as usize * 128;
            if off + 128 <= desc_all[v].len() {
                for k in 0..128 {
                    mean_desc[k] += desc_all[v][off + k];
                }
                valid_d += 1;
            }
        }
        if valid_d == 0 {
            continue;
        }
        let dn = mean_desc.iter().map(|v| v * v).sum::<f32>().sqrt();
        if !(dn > 1e-9) {
            continue;
        }
        for v in &mut mean_desc {
            *v /= dn;
        }
        let mut attached = false;
        for v in 0..n {
            if seen_v[v] {
                continue;
            }
            if !tr.obs.iter().any(|&(ov, _, _)| dot(&dirs[v], &dirs[ov]) >= cos52) {
                continue;
            }
            if poses[v].to_camera(&tr.xyz)[2] < min_depth {
                continue;
            }
            let Some(proj) = poses[v].project(&tr.xyz) else { continue };
            let gx = (proj[0] / cell).floor() as i32;
            let gy = (proj[1] / cell).floor() as i32;
            let mut best: Option<(u32, f32, V2)> = None;
            let mut second_s = -1.0_f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grids[v].get(&(gx + dx, gy + dy)) {
                        for &cand in bucket {
                            if used[v][cand as usize] {
                                continue;
                            }
                            let uv = pts_all[v][cand as usize];
                            if (uv[0] - proj[0]).hypot(uv[1] - proj[1]) > rad_px {
                                continue;
                            }
                            let off = cand as usize * 128;
                            if off + 128 > desc_all[v].len() {
                                continue;
                            }
                            let s = dot128(&mean_desc, &desc_all[v][off..off + 128]);
                            if best.map_or(true, |b| s > b.1) {
                                if let Some(prev) = best {
                                    second_s = second_s.max(prev.1);
                                }
                                best = Some((cand, s, uv));
                            } else if s > second_s {
                                second_s = s;
                            }
                        }
                    }
                }
            }
            if let Some((cand, s1, uv)) = best {
                if s1 >= min_cos && (second_s < 0.0 || s1 - second_s >= 0.06) {
                    used[v][cand as usize] = true;
                    seen_v[v] = true;
                    tr.obs.push((v, cand, uv));
                    added_total += 1;
                    attached = true;
                }
            }
        }
        if attached {
            tr.obs.sort_unstable_by_key(|&(v, _, _)| v);
            tr.weights = vec![1.0_f64; tr.obs.len()];
            if let Some(nx) = triangulate_track_obs(poses, &centers, &r_c2ws, &tr.obs, cos_min, obj_center, hull_radius, min_depth) {
                tr.xyz = nx;
            }
        }
    }
    added_total
}

fn polish_tracks_photometric(
    poses: &[CameraPose],
    tracks: &mut [BaTrack],
    grays: &[Arc<Gray>],
    obj_center: &V3,
    hull_radius: f64,
    min_depth: f64,
) -> (usize, f64) {
    if tracks.is_empty() {
        return (0, 0.0);
    }
    let mut prob = BaProblem::default();
    for p in poses {
        let li = prob.lenses.len();
        prob.lenses.push(BaLens::fixed_with_aspect(ba::lens_params(p), ba::lens_aspect(p)));
        prob.cameras.push(BaCamera {
            r: p.r_w2c,
            t: p.t_w2c,
            lens: li,
            fixed: true,
            fixed_t: [true; 3],
        });
    }
    let mut map: Vec<(usize, usize)> = Vec::new();
    for (ti, tr) in tracks.iter().enumerate() {
        let pi = prob.points.len();
        prob.points.push(tr.xyz);
        for (oi, &(v, _, uv)) in tr.obs.iter().enumerate() {
            prob.obs.push(BaObs { cam: v, point: pi, px: uv });
            map.push((ti, oi));
        }
    }
    let gray_opts: Vec<Option<Arc<Gray>>> = grays.iter().map(|g| Some(g.clone())).collect();
    let (n_pol, med_shift, pol_mask) = ba::polish_problem_photometric_detailed(&mut prob, &gray_opts);
    if n_pol > 0 {
        for tr in tracks.iter_mut() {
            tr.weights = vec![0.60_f64; tr.obs.len()];
        }
        for (k, &(ti, oi)) in map.iter().enumerate() {
            tracks[ti].obs[oi].2 = prob.obs[k].px;
            if pol_mask[k] {
                tracks[ti].weights[oi] = 1.0;
            }
        }
        let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
        let r_c2ws: Vec<M3> = poses.iter().map(|p| tr3(&p.r_w2c)).collect();
        let cos_min = 3.0_f64.to_radians().cos();
        tracks.par_iter_mut().for_each(|tr| {
            if let Some(nx) = triangulate_track_obs(poses, &centers, &r_c2ws, &tr.obs, cos_min, obj_center, hull_radius, min_depth) {
                tr.xyz = nx;
            }
        });
    }
    (n_pol, med_shift)
}

struct ViewPriors {
    w_sil: f64,
    w_rad: f64,
    w_rot: f64,
    w_t: f64,
}

fn view_priors_for(
    obs_cnt: usize,
    any_locked: bool,
    use_radius_prior: bool,
    sil_base: f64,
    rad_base: f64,
    pose_base: f64,
) -> ViewPriors {
    if obs_cnt >= 35 {
        ViewPriors {
            w_sil: sil_base,
            w_rad: if use_radius_prior { rad_base } else { 0.0 },
            w_rot: if any_locked { 0.0 } else { pose_base },
            w_t: if any_locked { 0.0 } else { pose_base },
        }
    } else if obs_cnt >= 22 {
        ViewPriors {
            w_sil: (sil_base * 1.8).clamp(0.18, 0.36).max(sil_base),
            w_rad: if use_radius_prior { rad_base * 1.2 } else { 0.0 },
            w_rot: if any_locked { 0.0 } else { pose_base * 1.5 },
            w_t: if any_locked { 0.0 } else { pose_base * 1.5 },
        }
    } else if obs_cnt >= 10 {
        ViewPriors {
            w_sil: (sil_base * 2.4).clamp(0.28, 0.48),
            w_rad: if use_radius_prior { rad_base * 1.4 } else { 0.0 },
            w_rot: if any_locked { 0.06 } else { (pose_base * 3.0).max(0.08) },
            w_t: if any_locked { 0.06 } else { (pose_base * 3.0).max(0.08) },
        }
    } else {
        ViewPriors {
            w_sil: 0.62,
            w_rad: if use_radius_prior { (rad_base * 1.8).max(4.5) } else { 0.0 },
            w_rot: 0.72,
            w_t: 0.72,
        }
    }
}

#[inline]
fn contour_grad_weight(gray: &Gray, u: f64, v: f64) -> f64 {
    if u >= 2.0 && v >= 2.0 && u < gray.w as f64 - 3.0 && v < gray.h as f64 - 3.0 {
        let (_, gx, gy) = gray.sample_bicubic_with_grad(u, v);
        (0.75 + 4.5 * gx.hypot(gy)).clamp(0.75, 1.30)
    } else {
        1.0
    }
}

fn eval_ba_cost(
    rs: &[M3],
    ts: &[V3],
    xs: &[V3],
    poses0: &[CameraPose],
    poses_ref: &[CameraPose],
    deadzone_rad: f64,
    tracks: &[BaTrack],
    ch_pts: &[V3],
    sdirs: &[V2; SUPPORT_DIRS],
    obs_sup: &[[f64; SUPPORT_DIRS]],
    fields: &[Option<MaskField>],
    grays: &[Arc<Gray>],
    priors: &[ViewPriors],
    sphere_c: &V3,
    sphere_r: f64,
    free_sphere: bool,
    up: &V3,
    r_slope: f64,
    r_int: f64,
    r_sigma: f64,
    med_r: f64,
    loss: LossKind,
) -> Option<f64> {
    let feat_cost: Option<f64> = tracks
        .par_iter()
        .enumerate()
        .try_fold(
            || 0.0_f64,
            |mut acc, (j, tr)| {
                let x = &xs[j];
                for (oi, &(v, _, uv)) in tr.obs.iter().enumerate() {
                    let ow = tr.weights.get(oi).copied().unwrap_or(1.0);
                    let p0 = &poses0[v];
                    let rx = mv3(&rs[v], x);
                    let xc = [rx[0] + ts[v][0], rx[1] + ts[v][1], rx[2] + ts[v][2]];
                    if !(xc[2] > 1e-4) {
                        return None;
                    }
                    let xn = xc[0] / xc[2];
                    let yn = xc[1] / xc[2];
                    let d = p0.distort_normalized(xn, yn);
                    let du = p0.focal * d[0] + p0.cx - uv[0];
                    let dv = p0.fy() * d[1] + p0.cy - uv[1];
                    acc += ow * loss.cost_w(du * du + dv * dv).0;
                }
                Some(acc)
            },
        )
        .try_reduce(|| 0.0_f64, |a, b| Some(a + b));
    let mut cost = feat_cost?;
    let deg1 = 1.0_f64.to_radians();
    let sil_loss = LossKind::Huber(2.0);
    for v in 0..rs.len() {
        let p0 = &poses0[v];
        let pr = &priors[v];
        if pr.w_sil > 0.0 && !ch_pts.is_empty() {
            let mut max_s = [f64::NEG_INFINITY; SUPPORT_DIRS];
            let mut max_uv = [[0.0; 2]; SUPPORT_DIRS];
            for p in ch_pts {
                let rx = mv3(&rs[v], p);
                let xc = [rx[0] + ts[v][0], rx[1] + ts[v][1], rx[2] + ts[v][2]];
                if xc[2] <= 1e-4 {
                    continue;
                }
                let d = p0.distort_normalized(xc[0] / xc[2], xc[1] / xc[2]);
                let u = p0.focal * d[0] + p0.cx;
                let vv = p0.fy() * d[1] + p0.cy;
                for k in 0..SUPPORT_DIRS {
                    let s = sdirs[k][0] * u + sdirs[k][1] * vv;
                    if s > max_s[k] {
                        max_s[k] = s;
                        max_uv[k] = [u, vv];
                    }
                }
            }
            let fld = fields[v].as_ref();
            let sw = pr.w_sil * (32.0 / SUPPORT_DIRS as f64).sqrt();
            for k in 0..SUPPORT_DIRS {
                if max_s[k].is_finite() {
                    let e = sw * (max_s[k] - obs_sup[v][k]);
                    cost += sil_loss.cost_w(e * e).0;
                    if let Some(field) = fld {
                        let sdf = field.at(max_uv[k][0], max_uv[k][1]);
                        if sdf.abs() <= 5.0 {
                            let gw = contour_grad_weight(&grays[v], max_uv[k][0], max_uv[k][1]);
                            let ec = 0.35 * sw * gw * sdf;
                            cost += sil_loss.cost_w(ec * ec).0;
                        }
                    }
                }
            }
        }
        if pr.w_rad > 0.0 {
            let rt = tr3(&rs[v]);
            let c = mv3(&rt, &[-ts[v][0], -ts[v][1], -ts[v][2]]);
            let rel = sub(&c, sphere_c);
            let dist = norm(&rel).max(1e-9);
            let e = if free_sphere {
                pr.w_rad * (dist - sphere_r) / r_sigma
            } else {
                let el = (dot(&rel, up) / dist).clamp(-1.0, 1.0).asin();
                pr.w_rad * (dist - (r_slope * el + r_int)) / r_sigma
            };
            cost += sil_loss.cost_w(e * e).0;
        }
        if pr.w_rot > 0.0 || pr.w_t > 0.0 {
            let r_rel = mul3(&rs[v], &tr3(&p0.r_w2c));
            let w_err = log_so3(&r_rel);
            let sr = pr.w_rot / deg1;
            let st = pr.w_t / (0.02 * med_r);
            for k in 0..3 {
                let re = sr * w_err[k];
                let te = st * (ts[v][k] - p0.t_w2c[k]);
                cost += re * re + te * te;
            }
        }
        if deadzone_rad > 0.0 {
            let r_ref = mul3(&rs[v], &tr3(&poses_ref[v].r_w2c));
            let w_ref = log_so3(&r_ref);
            let th = norm(&w_ref);
            if th > deadzone_rad {
                let e = (th - deadzone_rad) * (6.0 / deg1);
                cost += e * e;
            }
        }
    }
    cost.is_finite().then_some(cost)
}

fn run_joint_ba(
    poses: &mut [CameraPose],
    poses_ref: &[CameraPose],
    deadzone_deg: f64,
    locked: &[bool],
    tracks: &mut [BaTrack],
    ch_pts: &[V3],
    sdirs: &[V2; SUPPORT_DIRS],
    obs_sup: &[[f64; SUPPORT_DIRS]],
    fields: &[Option<MaskField>],
    grays: &[Arc<Gray>],
    obj_center: &V3,
    up: &V3,
    use_radius_prior: bool,
    is_pure_sphere: bool,
    r_slope: f64,
    r_int: f64,
    r_sigma: f64,
    med_r: f64,
    sil_base: f64,
    rad_base: f64,
    pose_base: f64,
    loss: LossKind,
    max_iters: usize,
) -> bool {
    let n = poses.len();
    let m = tracks.len();
    if n < 4 || m < 20 {
        return false;
    }
    let deg1 = 1.0_f64.to_radians();
    let deadzone_rad = deadzone_deg.to_radians();
    let sil_loss = LossKind::Huber(2.0);
    let any_locked = locked.iter().any(|&l| l);

    let poses0 = poses.to_vec();
    let mut rs: Vec<M3> = poses.iter().map(|p| p.r_w2c).collect();
    let mut ts: Vec<V3> = poses.iter().map(|p| p.t_w2c).collect();
    let mut xs: Vec<V3> = tracks.iter().map(|t| t.xyz).collect();
    let mut obs_per_v = vec![0usize; n];
    for tr in tracks.iter() {
        for &(v, _, _) in &tr.obs {
            obs_per_v[v] += 1;
        }
    }
    let priors: Vec<ViewPriors> = (0..n)
        .map(|v| view_priors_for(obs_per_v[v], any_locked, use_radius_prior, sil_base, rad_base, pose_base))
        .collect();

    let free_sphere = use_radius_prior && is_pure_sphere && rad_base > 0.0 && n >= 8;
    let mut sphere_c = *obj_center;
    let mut sphere_r = med_r;

    let Some(mut cur_cost) = eval_ba_cost(
        &rs, &ts, &xs, &poses0, poses_ref, deadzone_rad, tracks, ch_pts, sdirs, obs_sup, fields, grays, &priors,
        &sphere_c, sphere_r, free_sphere, up, r_slope, r_int, r_sigma, med_r, loss,
    ) else {
        return false;
    };

    let nc = 6 * n;
    let nd = if free_sphere { nc + 4 } else { nc };
    let mut lambda = 1e-3_f64;

    for _iter in 0..max_iters {
        let track_lin: Vec<(Vec<(usize, [f64; 36], [f64; 6], [[f64; 3]; 6])>, [[f64; 3]; 3], [f64; 3])> = tracks
            .par_iter()
            .enumerate()
            .map(|(j, tr)| {
                let x = &xs[j];
                let mut hpp = [[0.0_f64; 3]; 3];
                let mut gp = [0.0_f64; 3];
                let mut cp_list = Vec::with_capacity(tr.obs.len());
                for (oi, &(v, _, uv)) in tr.obs.iter().enumerate() {
                    let ow = tr.weights.get(oi).copied().unwrap_or(1.0);
                    let p0 = &poses0[v];
                    let Some((q, jc, jp)) = proj_jac_pose(&rs[v], &ts[v], p0, x) else {
                        continue;
                    };
                    let res = [q[0] - uv[0], q[1] - uv[1]];
                    let e2 = res[0] * res[0] + res[1] * res[1];
                    let w = ow * loss.cost_w(e2).1;
                    let mut ucc = [0.0_f64; 36];
                    let mut gc_v = [0.0_f64; 6];
                    let mut hcp_v = [[0.0_f64; 3]; 6];
                    for row in 0..2 {
                        let r_val = res[row];
                        for a in 0..6 {
                            let ja = jc[row][a];
                            gc_v[a] += w * ja * r_val;
                            for b in a..6 {
                                let val = w * ja * jc[row][b];
                                ucc[a * 6 + b] += val;
                                if a != b {
                                    ucc[b * 6 + a] += val;
                                }
                            }
                            for b in 0..3 {
                                hcp_v[a][b] += w * ja * jp[row][b];
                            }
                        }
                        for a in 0..3 {
                            let ja = jp[row][a];
                            gp[a] += w * ja * r_val;
                            for b in 0..3 {
                                hpp[a][b] += w * ja * jp[row][b];
                            }
                        }
                    }
                    cp_list.push((v, ucc, gc_v, hcp_v));
                }
                (cp_list, hpp, gp)
            })
            .collect();

        let mut h_cc = vec![0.0_f64; nd * nd];
        let mut g_c = vec![0.0_f64; nd];
        let mut h_pp = Vec::with_capacity(m);
        let mut g_p = Vec::with_capacity(m);
        let mut h_cp: Vec<Vec<(usize, [[f64; 3]; 6])>> = Vec::with_capacity(m);

        for (cp_list, hpp, gp) in track_lin {
            let mut stripped = Vec::with_capacity(cp_list.len());
            for (v, ucc, gc_v, hcp_v) in cp_list {
                let bv = 6 * v;
                for a in 0..6 {
                    g_c[bv + a] += gc_v[a];
                    let row_off = (bv + a) * nd + bv;
                    for b in 0..6 {
                        h_cc[row_off + b] += ucc[a * 6 + b];
                    }
                }
                stripped.push((v, hcp_v));
            }
            h_pp.push(hpp);
            g_p.push(gp);
            h_cp.push(stripped);
        }

        for v in 0..n {
            let p0 = &poses0[v];
            let pr = &priors[v];
            let bv = 6 * v;
            if pr.w_sil > 0.0 && !ch_pts.is_empty() {
                let mut best_s = [f64::NEG_INFINITY; SUPPORT_DIRS];
                let mut best_idx = [usize::MAX; SUPPORT_DIRS];
                for (pi, p) in ch_pts.iter().enumerate() {
                    let rx = mv3(&rs[v], p);
                    let xc = [rx[0] + ts[v][0], rx[1] + ts[v][1], rx[2] + ts[v][2]];
                    if xc[2] <= 1e-4 {
                        continue;
                    }
                    let d = p0.distort_normalized(xc[0] / xc[2], xc[1] / xc[2]);
                    let u = p0.focal * d[0] + p0.cx;
                    let vv = p0.fy() * d[1] + p0.cy;
                    for k in 0..SUPPORT_DIRS {
                        let s = sdirs[k][0] * u + sdirs[k][1] * vv;
                        if s > best_s[k] {
                            best_s[k] = s;
                            best_idx[k] = pi;
                        }
                    }
                }
                let fld = fields[v].as_ref();
                let sw = pr.w_sil * (32.0 / SUPPORT_DIRS as f64).sqrt();
                for k in 0..SUPPORT_DIRS {
                    let pi = best_idx[k];
                    if pi == usize::MAX {
                        continue;
                    }
                    let Some((q, jc, _)) = proj_jac_pose(&rs[v], &ts[v], p0, &ch_pts[pi]) else {
                        continue;
                    };
                    let res = sw * (best_s[k] - obs_sup[v][k]);
                    let w = sil_loss.cost_w(res * res).1;
                    let mut j_row = [0.0_f64; 6];
                    for a in 0..6 {
                        j_row[a] = sw * (sdirs[k][0] * jc[0][a] + sdirs[k][1] * jc[1][a]);
                    }
                    for a in 0..6 {
                        g_c[bv + a] += w * j_row[a] * res;
                        let row_off = (bv + a) * nd + bv;
                        for b in 0..6 {
                            h_cc[row_off + b] += w * j_row[a] * j_row[b];
                        }
                    }
                    if let Some(field) = fld {
                        let (sdf, du, dv) = field.at_and_grad(q[0], q[1]);
                        if sdf.abs() <= 5.0 {
                            let gw = contour_grad_weight(&grays[v], q[0], q[1]);
                            let sc = 0.35 * sw * gw;
                            let rc = sc * sdf;
                            let wc = sil_loss.cost_w(rc * rc).1;
                            let mut jc_row = [0.0_f64; 6];
                            for a in 0..6 {
                                jc_row[a] = sc * (du * jc[0][a] + dv * jc[1][a]);
                            }
                            for a in 0..6 {
                                g_c[bv + a] += wc * jc_row[a] * rc;
                                let row_off = (bv + a) * nd + bv;
                                for b in 0..6 {
                                    h_cc[row_off + b] += wc * jc_row[a] * jc_row[b];
                                }
                            }
                        }
                    }
                }
            }
            if pr.w_rad > 0.0 {
                let rt = tr3(&rs[v]);
                let c = mv3(&rt, &[-ts[v][0], -ts[v][1], -ts[v][2]]);
                let rel = sub(&c, &sphere_c);
                let dist = norm(&rel).max(1e-9);
                let u_rel = [rel[0] / dist, rel[1] / dist, rel[2] / dist];
                let scale = pr.w_rad / r_sigma;
                if free_sphere {
                    let res = scale * (dist - sphere_r);
                    let w = sil_loss.cost_w(res * res).1;
                    let d_res_dc = [scale * u_rel[0], scale * u_rel[1], scale * u_rel[2]];
                    let a_cam = mv3(&rs[v], &d_res_dc);
                    let j_w = cross(&ts[v], &a_cam);
                    let j_cam = [j_w[0], j_w[1], j_w[2], -a_cam[0], -a_cam[1], -a_cam[2]];
                    let j_sph = [-scale * u_rel[0], -scale * u_rel[1], -scale * u_rel[2], -scale];
                    for a in 0..6 {
                        g_c[bv + a] += w * j_cam[a] * res;
                        let row_off = (bv + a) * nd;
                        for b in 0..6 {
                            h_cc[row_off + bv + b] += w * j_cam[a] * j_cam[b];
                        }
                        for s in 0..4 {
                            let val = w * j_cam[a] * j_sph[s];
                            h_cc[row_off + nc + s] += val;
                            h_cc[(nc + s) * nd + bv + a] += val;
                        }
                    }
                    for s1 in 0..4 {
                        g_c[nc + s1] += w * j_sph[s1] * res;
                        let row_off = (nc + s1) * nd + nc;
                        for s2 in 0..4 {
                            h_cc[row_off + s2] += w * j_sph[s1] * j_sph[s2];
                        }
                    }
                } else {
                    let sin_el = dot(&u_rel, up).clamp(-1.0, 1.0);
                    let el = sin_el.asin();
                    let cos_el = (1.0 - sin_el * sin_el).max(0.0).sqrt().max(0.05);
                    let res = scale * (dist - (r_slope * el + r_int));
                    let w = sil_loss.cost_w(res * res).1;
                    let d_el_dc = [
                        (up[0] - sin_el * u_rel[0]) / (dist * cos_el),
                        (up[1] - sin_el * u_rel[1]) / (dist * cos_el),
                        (up[2] - sin_el * u_rel[2]) / (dist * cos_el),
                    ];
                    let d_res_dc = [
                        scale * (u_rel[0] - r_slope * d_el_dc[0]),
                        scale * (u_rel[1] - r_slope * d_el_dc[1]),
                        scale * (u_rel[2] - r_slope * d_el_dc[2]),
                    ];
                    let a_cam = mv3(&rs[v], &d_res_dc);
                    let j_w = cross(&ts[v], &a_cam);
                    let j_row = [j_w[0], j_w[1], j_w[2], -a_cam[0], -a_cam[1], -a_cam[2]];
                    for a in 0..6 {
                        g_c[bv + a] += w * j_row[a] * res;
                        let row_off = (bv + a) * nd + bv;
                        for b in 0..6 {
                            h_cc[row_off + b] += w * j_row[a] * j_row[b];
                        }
                    }
                }
            }
            if pr.w_rot > 0.0 || pr.w_t > 0.0 {
                let r_rel = mul3(&rs[v], &tr3(&p0.r_w2c));
                let w_err = log_so3(&r_rel);
                let sr = pr.w_rot / deg1;
                let st = pr.w_t / (0.02 * med_r);
                for k in 0..3 {
                    g_c[bv + k] += sr * sr * w_err[k];
                    h_cc[(bv + k) * nd + (bv + k)] += sr * sr;
                    g_c[bv + 3 + k] += st * st * (ts[v][k] - p0.t_w2c[k]);
                    h_cc[(bv + 3 + k) * nd + (bv + 3 + k)] += st * st;
                }
            }
            if deadzone_rad > 0.0 {
                let r_ref = mul3(&rs[v], &tr3(&poses_ref[v].r_w2c));
                let w_ref = log_so3(&r_ref);
                let th = norm(&w_ref);
                if th > deadzone_rad {
                    let hk = 6.0 / deg1;
                    let hk2 = hk * hk;
                    let ex = th - deadzone_rad;
                    let u = [w_ref[0] / th, w_ref[1] / th, w_ref[2] / th];
                    let iso = 0.1 * hk2 * (ex / th);
                    for a in 0..3 {
                        g_c[bv + a] += hk2 * ex * u[a];
                        let row_off = (bv + a) * nd + bv;
                        for b in 0..3 {
                            let val = hk2 * u[a] * u[b] + if a == b { iso } else { 0.0 };
                            h_cc[row_off + b] += val;
                        }
                    }
                }
            }
        }

        let mut accepted = false;
        let prev_cost = cur_cost;
        let mut s_mat = vec![0.0_f64; nd * nd];
        let mut s_chol = vec![0.0_f64; nd * nd];
        let mut rhs = vec![0.0_f64; nd];
        let mut hpp_invs: Vec<Option<[[f64; 3]; 3]>> = vec![None; m];
        for _try in 0..8 {
            s_mat.copy_from_slice(&h_cc);
            rhs.copy_from_slice(&g_c);
            for j in 0..m {
                let mut hp = h_pp[j];
                for a in 0..3 {
                    hp[a][a] += lambda * hp[a][a].max(1e-5) + 1e-10;
                }
                let Some(inv) = inv3_mat(&hp) else {
                    hpp_invs[j] = None;
                    continue;
                };
                hpp_invs[j] = Some(inv);
                let ig = [
                    inv[0][0] * g_p[j][0] + inv[0][1] * g_p[j][1] + inv[0][2] * g_p[j][2],
                    inv[1][0] * g_p[j][0] + inv[1][1] * g_p[j][1] + inv[1][2] * g_p[j][2],
                    inv[2][0] * g_p[j][0] + inv[2][1] * g_p[j][1] + inv[2][2] * g_p[j][2],
                ];
                let list = &h_cp[j];
                for (ia, &(va, ref ha)) in list.iter().enumerate() {
                    let bva = 6 * va;
                    for a in 0..6 {
                        rhs[bva + a] -= ha[a][0] * ig[0] + ha[a][1] * ig[1] + ha[a][2] * ig[2];
                    }
                    let mut ha_inv = [[0.0_f64; 3]; 6];
                    for a in 0..6 {
                        for b in 0..3 {
                            ha_inv[a][b] = ha[a][0] * inv[0][b] + ha[a][1] * inv[1][b] + ha[a][2] * inv[2][b];
                        }
                    }
                    for (ib, &(vb, ref hb)) in list[..=ia].iter().enumerate() {
                        let bvb = 6 * vb;
                        if ia == ib {
                            for a in 0..6 {
                                let row_off = (bva + a) * nd + bvb;
                                for b in 0..=a {
                                    let v_sub = ha_inv[a][0] * hb[b][0]
                                        + ha_inv[a][1] * hb[b][1]
                                        + ha_inv[a][2] * hb[b][2];
                                    s_mat[row_off + b] -= v_sub;
                                }
                            }
                        } else if bva >= bvb {
                            for a in 0..6 {
                                let row_off = (bva + a) * nd + bvb;
                                for b in 0..6 {
                                    let v_sub = ha_inv[a][0] * hb[b][0]
                                        + ha_inv[a][1] * hb[b][1]
                                        + ha_inv[a][2] * hb[b][2];
                                    s_mat[row_off + b] -= v_sub;
                                }
                            }
                        } else {
                            for b in 0..6 {
                                let row_off = (bvb + b) * nd + bva;
                                for a in 0..6 {
                                    let v_sub = ha_inv[a][0] * hb[b][0]
                                        + ha_inv[a][1] * hb[b][1]
                                        + ha_inv[a][2] * hb[b][2];
                                    s_mat[row_off + a] -= v_sub;
                                }
                            }
                        }
                    }
                }
            }
            for i in 0..nd {
                let d = h_cc[i * nd + i].max(1e-5);
                s_mat[i * nd + i] += lambda * d + 1e-10;
                for j in 0..i {
                    s_mat[j * nd + i] = s_mat[i * nd + j];
                }
            }
            for v in 0..n {
                if locked[v] {
                    for a in 0..6 {
                        let idx = 6 * v + a;
                        for b in 0..nd {
                            s_mat[idx * nd + b] = 0.0;
                            s_mat[b * nd + idx] = 0.0;
                        }
                        s_mat[idx * nd + idx] = 1.0;
                        rhs[idx] = 0.0;
                    }
                }
            }
            let neg_rhs: Vec<f64> = rhs.iter().map(|v| -v).collect();
            s_chol.copy_from_slice(&s_mat);
            let dx_c = if cholesky_lower_inplace(nd, &mut s_chol) {
                chol_solve_lower(nd, &s_chol, &neg_rhs)
            } else if let Some((chol, _)) = cholesky_ridged(&Mat { n: nd, a: s_mat.clone() }) {
                chol_solve(&chol, &neg_rhs)
            } else {
                lambda = (lambda * 4.0).min(1e8);
                continue;
            };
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
            let (sc_cand, sr_cand) = if free_sphere {
                (
                    [sphere_c[0] + dx_c[nc], sphere_c[1] + dx_c[nc + 1], sphere_c[2] + dx_c[nc + 2]],
                    (sphere_r + dx_c[nc + 3]).max(1e-4),
                )
            } else {
                (sphere_c, sphere_r)
            };
            let xs_cand: Vec<V3> = (0..m)
                .into_par_iter()
                .map(|j| {
                    let Some(inv) = hpp_invs[j] else {
                        return xs[j];
                    };
                    let mut sum_g = g_p[j];
                    for &(v, ref hcp_v) in &h_cp[j] {
                        for b in 0..3 {
                            for a in 0..6 {
                                sum_g[b] += hcp_v[a][b] * dx_c[6 * v + a];
                            }
                        }
                    }
                    let dp = [
                        -(inv[0][0] * sum_g[0] + inv[0][1] * sum_g[1] + inv[0][2] * sum_g[2]),
                        -(inv[1][0] * sum_g[0] + inv[1][1] * sum_g[1] + inv[1][2] * sum_g[2]),
                        -(inv[2][0] * sum_g[0] + inv[2][1] * sum_g[1] + inv[2][2] * sum_g[2]),
                    ];
                    if dp.iter().all(|v| v.is_finite()) {
                        add(&xs[j], &dp, 1.0)
                    } else {
                        xs[j]
                    }
                })
                .collect();
            if let Some(cand_cost) = eval_ba_cost(
                &rs_cand, &ts_cand, &xs_cand, &poses0, poses_ref, deadzone_rad, tracks, ch_pts, sdirs, obs_sup, fields,
                grays, &priors, &sc_cand, sr_cand, free_sphere, up, r_slope, r_int, r_sigma, med_r, loss,
            ) {
                if cand_cost < cur_cost {
                    rs = rs_cand;
                    ts = ts_cand;
                    xs = xs_cand;
                    sphere_c = sc_cand;
                    sphere_r = sr_cand;
                    cur_cost = cand_cost;
                    lambda = (lambda * 0.35).max(1e-8);
                    accepted = true;
                    break;
                }
            }
            lambda = (lambda * 4.0).min(1e8);
        }
        if !accepted || (prev_cost - cur_cost) / prev_cost.max(1e-9) < 1e-7 {
            break;
        }
    }

    for v in 0..n {
        if !locked[v] {
            poses[v].r_w2c = rs[v];
            poses[v].t_w2c = ts[v];
        }
    }
    for (tr, x) in tracks.iter_mut().zip(xs) {
        tr.xyz = x;
    }
    true
}

fn prune_tracks(poses: &[CameraPose], tracks: Vec<BaTrack>, thr_px: f64) -> Vec<BaTrack> {
    tracks
        .into_iter()
        .filter_map(|mut tr| {
            let mut new_obs = Vec::with_capacity(tr.obs.len());
            let mut new_w = Vec::with_capacity(tr.obs.len());
            for (oi, &(v, idx, uv)) in tr.obs.iter().enumerate() {
                if poses[v]
                    .project(&tr.xyz)
                    .is_some_and(|q| (q[0] - uv[0]).hypot(q[1] - uv[1]) <= thr_px)
                {
                    new_obs.push((v, idx, uv));
                    new_w.push(tr.weights.get(oi).copied().unwrap_or(1.0));
                }
            }
            tr.obs = new_obs;
            tr.weights = new_w;
            (tr.obs.len() >= 2).then_some(tr)
        })
        .collect()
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

    let loaded: Option<Vec<(Arc<Gray>, Option<MaskField>, (Vec<V2>, Vec<f32>), (Vec<V2>, Vec<f32>), [f64; SUPPORT_DIRS])>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let fidx = poses[i].frame_idx;
            let path = &packet.frames[fidx].path;
            let gray = if let Some(g) = cached_gray(path) {
                g
            } else {
                let (_, g) = load_gray(path).ok()?;
                remember_gray(path, g)
            };
            let mask = masks[i];
            let field = MaskField::from_mask(mask);
            let sup = mask_support(mask, &sdirs);
            let Some((x0, y0, x1, y1)) = mask_bbox(mask, 20) else {
                return Some((gray, field, (vec![], vec![]), (vec![], vec![]), sup));
            };
            let crop = crop_gray(&gray, x0, y0, x1, y1);
            let hp_crop = highpass_gray(&crop);
            let hp = detect_cropped_dog(&hp_crop, x0 as f64, y0 as f64, mask, 0.0022, 1800);
            let cl = if let Some(fs) = pre_map.get(&fidx) {
                let mut pre = extract_pre_fg_features(fs, mask, gray.w, gray.h, 2400);
                if sym_ratio >= 0.75 || pre.0.len() < 180 {
                    let cl_crop = clahe(&crop, 4, 2.5);
                    let (cp, cd) = detect_cropped_dog(&cl_crop, x0 as f64, y0 as f64, mask, 0.0022, 1800);
                    if pre.0.is_empty() {
                        (cp, cd)
                    } else {
                        for (k, &p) in cp.iter().enumerate() {
                            let dup = pre.0.iter().any(|&q| (p[0] - q[0]).abs() < 2.0 && (p[1] - q[1]).abs() < 2.0);
                            if !dup {
                                pre.0.push(p);
                                pre.1.extend_from_slice(&cd[k * 128..(k + 1) * 128]);
                            }
                        }
                        pre
                    }
                } else {
                    pre
                }
            } else {
                let cl_crop = clahe(&crop, 4, 2.5);
                detect_cropped_dog(&cl_crop, x0 as f64, y0 as f64, mask, 0.0022, 1800)
            };
            Some((gray, field, cl, hp, sup))
        })
        .collect();
    let Some(loaded) = loaded else {
        return false;
    };
    let mut grays = Vec::with_capacity(n);
    let mut fields = Vec::with_capacity(n);
    let mut cl_pts = Vec::with_capacity(n);
    let mut cl_desc = Vec::with_capacity(n);
    let mut hp_pts = Vec::with_capacity(n);
    let mut hp_desc = Vec::with_capacity(n);
    let mut obs_sup = Vec::with_capacity(n);
    for (g, fld, (cp, cd), (hp, hd), sup) in loaded {
        grays.push(g);
        fields.push(fld);
        cl_pts.push(cp);
        cl_desc.push(cd);
        hp_pts.push(hp);
        hp_desc.push(hd);
        obs_sup.push(sup);
    }

    let dirs0: Vec<V3> = poses.iter().map(|p| unit(&sub(&p.center(), &obj_center))).collect();
    let cos44 = 44.0_f64.to_radians().cos();
    let mut pair_list = Vec::new();
    let mut pair_seen = HashSet::new();
    for a in 0..n {
        let mut order: Vec<(usize, f64)> = (0..n)
            .filter(|&b| b != a)
            .map(|b| (b, dot(&dirs0[a], &dirs0[b])))
            .filter(|&(_, c)| c >= cos44)
            .collect();
        order.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
        for &(b, _) in order.iter().take(20) {
            let key = (a.min(b), a.max(b));
            if pair_seen.insert(key) {
                pair_list.push(key);
            }
        }
    }

    let matched_all: Vec<((usize, usize), Vec<(V2, V2)>, Vec<(u8, u32, u32)>)> = pair_list
        .par_iter()
        .filter_map(|&(a, b)| {
            let mut combined: Vec<(V2, V2)> = Vec::new();
            let mut idx_ms: Vec<(u8, u32, u32)> = Vec::new();
            for (src, (pts, descs)) in [(0_u8, (&hp_pts, &hp_desc)), (1_u8, (&cl_pts, &cl_desc))] {
                if pts[a].len() < 8 || pts[b].len() < 8 {
                    continue;
                }
                for m in mutual_ratio_matches(&descs[a], &descs[b], 0.84) {
                    let pa = pts[a][m[0] as usize];
                    let pb = pts[b][m[1] as usize];
                    idx_ms.push((src, m[0], m[1]));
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
            (combined.len() >= 10).then_some(((a, b), combined, idx_ms))
        })
        .collect();

    let mut raw_pairs: HashMap<(usize, usize), Vec<(V2, V2)>> = HashMap::with_capacity(matched_all.len());
    let mut idx_pairs: Vec<(usize, usize, Vec<(u8, u32, u32)>)> = Vec::with_capacity(matched_all.len());
    for ((a, b), coords, idxs) in matched_all {
        raw_pairs.insert((a, b), coords);
        idx_pairs.push((a, b, idxs));
    }

    if raw_pairs.is_empty() {
        return false;
    }

    let (before_med, before_mean, before_cnt) =
        feature_reproj_stats(poses, &raw_pairs, &obj_center, hull_radius, min_depth);

    let centers_s0: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let (s_dome_s0, _, _, _, _, _, _) = fit_camera_sphere(&centers_s0, &up);
    let s1_pivot = if sym_ratio < 0.75 { s_dome_s0 } else { obj_center };
    let mut view_msac0 = vec![0.0_f64; n];
    let mut s1_kept_counts = [0usize; 2];
    for (pass_idx, &(d_max, d_step)) in [(10.0_f64, 0.5_f64), (4.0_f64, 0.25_f64)].iter().enumerate() {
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
                    let pbp = rotate_pose_around(pb, &s1_pivot, &up, d.to_radians());
                    let cbp = pbp.center();
                    scs.push(pair_msac_score(pa, ca, &pbp, &cbp, matches, &obj_center, hull_radius, min_depth, 2.0));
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
            if sym_ratio > 0.7 { 0.30 } else { 0.65 }
        } else if sym_ratio > 0.7 {
            0.45
        } else {
            1.0
        };
        let delta = solve_irls_azimuth(n, &kept, &deg_cnt, locked, pw);
        for i in 0..n {
            if !locked[i] && delta[i].abs() > 1e-6 {
                poses[i] = rotate_pose_around(&poses[i], &s1_pivot, &up, delta[i].to_radians());
            }
        }
    }

    let centers_s1: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let dirs_s1: Vec<V3> = centers_s1.iter().map(|c| unit(&sub(c, &obj_center))).collect();
    let (s_dome_s1, r_slope, r_int, r_sigma, med_r, use_radius_prior, _) = fit_camera_sphere(&centers_s1, &up);
    let dists_s1: Vec<f64> = centers_s1.iter().map(|c| norm(&sub(c, &s_dome_s1))).collect();
    let els_s1: Vec<f64> = centers_s1
        .iter()
        .map(|c| dot(&unit(&sub(c, &s_dome_s1)), &up).clamp(-1.0, 1.0).asin())
        .collect();

    let mut msac_copy = view_msac0.clone();
    let med_msac = percentile(&mut msac_copy, 0.5);
    let wide_set: HashSet<usize> = (0..n)
        .filter(|&i| {
            let r_pred = r_slope * els_s1[i] + r_int;
            let r_diff = (dists_s1[i] - r_pred).abs();
            let r_z = r_diff / r_sigma;
            if sym_ratio < 0.75 {
                view_msac0[i] < 0.30 * med_msac || (use_radius_prior && r_diff > 0.015 * med_r && r_z > 3.0)
            } else {
                use_radius_prior && r_z > 2.2
            }
        })
        .collect();

    let poses_snap = poses.to_vec();
    let refined_poses: Vec<CameraPose> = (0..n)
        .into_par_iter()
        .map(|i| {
            if locked[i] {
                return poses_snap[i].clone();
            }
            let base = &poses_snap[i];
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
            let eval = |d_el: f64, d_az: f64| -> (f64, CameraPose) {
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
                let r_pen = if use_radius_prior {
                    let rel = sub(&cf, &s_dome_s1);
                    let dist = norm(&rel);
                    let el = dot(&unit(&rel), &up).clamp(-1.0, 1.0).asin();
                    let pred = r_slope * el + r_int;
                    (dist - pred).abs() / r_sigma
                } else {
                    0.0
                };
                let w_r = if sym_ratio < 0.75 { 0.20 } else { 0.25 };
                let score = 2.0 * zncc + 0.06 * ff - 0.55 * se - w_r * r_pen;
                (score, pf)
            };

            let (mut best_sc, mut best_pose) = eval(0.0, 0.0);
            let mut best_da = (0.0_f64, 0.0_f64);
            let is_wide = wide_set.contains(&i);
            if sym_ratio < 0.75 {
                if is_wide {
                    for el_i in (-18..=12).step_by(3) {
                        for az_i in (-9..=9).step_by(3) {
                            if el_i == 0 && az_i == 0 {
                                continue;
                            }
                            let (sc, pf) = eval(el_i as f64, az_i as f64);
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
                            let (sc, pf) = eval(el_i as f64, az_i as f64);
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
                            let (sc, pf) = eval(ce + de, ca + da);
                            if sc > best_sc {
                                best_sc = sc;
                                best_pose = pf;
                                best_da = (ce + de, ca + da);
                            }
                        }
                    }
                }
            } else if is_wide {
                for el_i in -4..=4 {
                    for az_i in [-2, 0, 2] {
                        if el_i == 0 && az_i == 0 {
                            continue;
                        }
                        let (sc, pf) = eval(el_i as f64, az_i as f64);
                        if sc > best_sc {
                            best_sc = sc;
                            best_pose = pf;
                            best_da = (el_i as f64, az_i as f64);
                        }
                    }
                }
                for &st in &[0.5_f64, 0.25] {
                    let (ce, ca) = best_da;
                    for de in [-st, 0.0, st] {
                        for da in [-st, 0.0, st] {
                            if de == 0.0 && da == 0.0 {
                                continue;
                            }
                            let (sc, pf) = eval(ce + de, ca + da);
                            if sc > best_sc {
                                best_sc = sc;
                                best_pose = pf;
                                best_da = (ce + de, ca + da);
                            }
                        }
                    }
                }
            } else {
                return poses_snap[i].clone();
            }
            best_pose
        })
        .collect();

    poses.clone_from_slice(&refined_poses);

    let centers_s2: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let dirs_s2: Vec<V3> = centers_s2.iter().map(|c| unit(&sub(c, &obj_center))).collect();
    let mut extra_pairs = Vec::new();
    for a in 0..n {
        let mut order: Vec<(usize, f64)> = (0..n)
            .filter(|&b| b != a)
            .map(|b| (b, dot(&dirs_s2[a], &dirs_s2[b])))
            .filter(|&(_, c)| c >= cos44)
            .collect();
        order.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
        for &(b, _) in order.iter().take(20) {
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
                for (src, (pts, descs)) in [(0_u8, (&hp_pts, &hp_desc)), (1_u8, (&cl_pts, &cl_desc))] {
                    if pts[a].len() < 8 || pts[b].len() < 8 {
                        continue;
                    }
                    for m in mutual_ratio_matches(&descs[a], &descs[b], 0.84) {
                        idx_ms.push((src, m[0], m[1]));
                    }
                }
                (idx_ms.len() >= 10).then_some((a, b, idx_ms))
            })
            .collect();
        idx_pairs.extend(extra_matched);
    }

    let mut ch_ba = ch_pts.clone();
    let mut obj_c_ba = obj_center;
    let mut hull_r_ba = hull_radius;
    if sym_ratio < 0.75 {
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
                ch_ba = outer_envelope(&fresh, oc);
                obj_c_ba = oc;
                hull_r_ba = hr.max(hull_radius * 0.5);
            }
        }
    }

    let radius_stats = |ps: &[CameraPose]| -> (V3, f64, f64, f64, f64, bool, bool) {
        let cs: Vec<V3> = ps.iter().map(CameraPose::center).collect();
        fit_camera_sphere(&cs, &up)
    };

    let poses_s2 = poses.to_vec();
    let deadzone_deg = if sym_ratio >= 0.75 { 3.5 } else { 5.0 };
    let (sd1, rs1, ri1, rsig1, mr1, urp1, pure1) = radius_stats(poses);
    let mut ba_tracks1 = build_clean_tracks(
        poses,
        &idx_pairs,
        &hp_pts,
        &cl_pts,
        &obj_c_ba,
        hull_r_ba,
        min_depth,
        4.0,
        3.2,
        false,
        9000,
    );
    let mut ba_ran = run_joint_ba(
        poses,
        &poses_s2,
        deadzone_deg,
        locked,
        &mut ba_tracks1,
        &ch_ba,
        &sdirs,
        &obs_sup,
        &fields,
        &grays,
        &sd1,
        &up,
        urp1,
        pure1,
        rs1,
        ri1,
        rsig1,
        mr1,
        0.28,
        3.0,
        0.05,
        LossKind::Cauchy(1.5),
        35,
    );

    let mut ba_tracks2_len = 0usize;
    let mut guided_added = 0usize;
    let mut pol_n = 0usize;
    let mut pol_med = 0.0_f64;
    let mut ba_med_px = f64::NAN;
    if ba_ran {
        if let Some(ref mut rc) = recarve {
            let fresh2 = rc(poses);
            if fresh2.len() >= 100 {
                let oc = fresh2
                    .iter()
                    .fold([0.0; 3], |acc, (p, _)| add(&acc, p, 1.0 / fresh2.len() as f64));
                let hr = fresh2
                    .iter()
                    .map(|(p, _)| norm(&sub(p, &oc)))
                    .fold(0.0_f64, f64::max)
                    * 1.15;
                ch_ba = outer_envelope(&fresh2, oc);
                obj_c_ba = oc;
                hull_r_ba = hr.max(hull_radius * 0.5);
            }
        }
        let (sd2, rs2, ri2, rsig2, mr2, urp2, pure2) = radius_stats(poses);
        let mut ba_tracks2 = build_clean_tracks(
            poses,
            &idx_pairs,
            &hp_pts,
            &cl_pts,
            &obj_c_ba,
            hull_r_ba,
            min_depth,
            2.4,
            2.1,
            false,
            12000,
        );
        guided_added = guided_complete_tracks(
            poses,
            &mut ba_tracks2,
            &hp_pts,
            &hp_desc,
            &cl_pts,
            &cl_desc,
            &obj_c_ba,
            hull_r_ba,
            min_depth,
            2.0,
            0.87,
        );
        let n3 = ba_tracks2.iter().filter(|t| t.obs.len() >= 3).count();
        if n3 >= 500 {
            let mut per_v3 = vec![0usize; n];
            for tr in &ba_tracks2 {
                if tr.obs.len() >= 3 {
                    for &(v, _, _) in &tr.obs {
                        per_v3[v] += 1;
                    }
                }
            }
            ba_tracks2.retain(|tr| tr.obs.len() >= 3 || tr.obs.iter().any(|&(v, _, _)| per_v3[v] < 35));
        }
        let (pn, pm) = polish_tracks_photometric(poses, &mut ba_tracks2, &grays, &obj_c_ba, hull_r_ba, min_depth);
        pol_n = pn;
        pol_med = pm;
        ba_tracks2_len = ba_tracks2.len();
        if ba_tracks2.len() >= 40 {
            ba_ran |= run_joint_ba(
                poses,
                &poses_s2,
                deadzone_deg,
                locked,
                &mut ba_tracks2,
                &ch_ba,
                &sdirs,
                &obs_sup,
                &fields,
                &grays,
                &sd2,
                &up,
                urp2,
                pure2,
                rs2,
                ri2,
                rsig2,
                mr2,
                0.14,
                2.2,
                0.02,
                LossKind::Huber(0.55),
                40,
            );
            if let Some(rc) = recarve {
                let fresh3 = rc(poses);
                if fresh3.len() >= 100 {
                    let oc = fresh3
                        .iter()
                        .fold([0.0; 3], |acc, (p, _)| add(&acc, p, 1.0 / fresh3.len() as f64));
                    let hr = fresh3
                        .iter()
                        .map(|(p, _)| norm(&sub(p, &oc)))
                        .fold(0.0_f64, f64::max)
                        * 1.15;
                    ch_ba = outer_envelope(&fresh3, oc);
                    obj_c_ba = oc;
                    hull_r_ba = hr.max(hull_radius * 0.5);
                }
            }
            let mut ba_tracks3 = prune_tracks(poses, ba_tracks2, 1.5);
            let g3 = guided_complete_tracks(
                poses,
                &mut ba_tracks3,
                &hp_pts,
                &hp_desc,
                &cl_pts,
                &cl_desc,
                &obj_c_ba,
                hull_r_ba,
                min_depth,
                1.6,
                0.87,
            );
            guided_added += g3;
            if ba_tracks3.len() >= 40 {
                let (pn3, pm3) = polish_tracks_photometric(poses, &mut ba_tracks3, &grays, &obj_c_ba, hull_r_ba, min_depth);
                if pn3 > 0 {
                    pol_n = pn3;
                    pol_med = pm3;
                }
                ba_tracks2_len = ba_tracks3.len();
                let (sd3, rs3, ri3, rsig3, mr3, urp3, pure3) = radius_stats(poses);
                ba_ran |= run_joint_ba(
                    poses,
                    &poses_s2,
                    deadzone_deg,
                    locked,
                    &mut ba_tracks3,
                    &ch_ba,
                    &sdirs,
                    &obs_sup,
                    &fields,
                    &grays,
                    &sd3,
                    &up,
                    urp3,
                    pure3,
                    rs3,
                    ri3,
                    rsig3,
                    mr3,
                    0.08,
                    1.8,
                    0.01,
                    LossKind::Huber(0.35),
                    35,
                );
                let mut tr_errs: Vec<f64> = ba_tracks3
                    .iter()
                    .flat_map(|tr| {
                        tr.obs.iter().filter_map(|&(v, _, uv)| {
                            poses[v].project(&tr.xyz).map(|q| (q[0] - uv[0]).hypot(q[1] - uv[1]))
                        })
                    })
                    .collect();
                if !tr_errs.is_empty() {
                    ba_med_px = percentile(&mut tr_errs, 0.5);
                }
            }
        }
    }

    let (after_med, after_mean, after_cnt) =
        feature_reproj_stats(poses, &raw_pairs, &obj_center, hull_radius, min_depth);
    notes.push(format!(
        "photo refine: sym={sym_ratio:.3}, pairs={}, az_edges={}/{}, wide_rescue={}, ba_tracks={}/{}({}), guided=+{guided_added}, polished={pol_n}({pol_med:.3}px), ba_med={ba_med_px:.3}px, masked-feature reproj med {:.2}->{:.2} px (mean {:.2}->{:.2} px over {}->{} inliers)",
        raw_pairs.len(),
        s1_kept_counts[0],
        s1_kept_counts[1],
        wide_set.len(),
        ba_tracks1.len(),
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
