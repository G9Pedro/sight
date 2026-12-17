//! Extract scale-space features from masked image crops.

use crate::auto_types::{FeatureSet, MaskImage};
use crate::features::{blur, downsample, rootsift_desc, upsample_bicubic, Gray};
use crate::geom::V2;

const DOG_SCALES: usize = 3;
const DOG_SIGMA0: f32 = 1.6;
const DOG_EDGE_R: f32 = 10.0;

pub(super) fn mask_bbox(mask: &MaskImage, pad: usize) -> Option<(usize, usize, usize, usize)> {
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
    Some((x0.saturating_sub(pad), y0.saturating_sub(pad), (x1 + pad + 1).min(w), (y1 + pad + 1).min(h)))
}

pub(super) fn crop_gray(g: &Gray, x0: usize, y0: usize, x1: usize, y1: usize) -> Gray {
    let w = x1 - x0;
    let h = y1 - y0;
    let mut v = Vec::with_capacity(w * h);
    for y in y0..y1 {
        v.extend_from_slice(&g.v[y * g.w + x0..y * g.w + x1]);
    }
    Gray { w, h, v }
}

pub(super) fn highpass_gray(gray: &Gray) -> Gray {
    let lo = blur(gray, 4.0);
    let v = gray.v.iter().zip(&lo.v).map(|(&a, &b)| ((a - b) * 3.0 + 0.5).clamp(0.0, 1.0)).collect();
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
            let gx = g.at(px + 1, py) - g.at(px - 1, py);
            let gy = g.at(px, py + 1) - g.at(px, py - 1);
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
    if maxv.is_nan() || maxv <= 0.0 {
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

fn is_interior_fg(mask: &MaskImage, ix: i64, iy: i64) -> bool {
    mask.is_foreground(ix, iy)
        && mask.is_foreground(ix - 1, iy)
        && mask.is_foreground(ix + 1, iy)
        && mask.is_foreground(ix, iy - 1)
        && mask.is_foreground(ix, iy + 1)
}

pub(super) fn detect_cropped_dog(
    crop: &Gray,
    ox: f64,
    oy: f64,
    mask: &MaskImage,
    contrast: f32,
    cap: usize,
) -> (Vec<V2>, Vec<f32>) {
    let up = crop.w.max(crop.h) <= 720;
    let (base_in, init_sig, coord_scale) =
        if up { (upsample_bicubic(crop), 1.0_f32, 0.5_f32) } else { (crop.clone(), 0.5_f32, 1.0_f32) };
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
        let next = downsample(&gauss[DOG_SCALES]);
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
                        let at = |ss: isize, xx: isize, yy: isize| {
                            d[ss as usize].v[(yy * wi + xx) as usize] as f64
                        };
                        let c = at(rs, rx, ry);
                        let dx = 0.5 * (at(rs, rx + 1, ry) - at(rs, rx - 1, ry));
                        let dy = 0.5 * (at(rs, rx, ry + 1) - at(rs, rx, ry - 1));
                        let ds = 0.5 * (at(rs + 1, rx, ry) - at(rs - 1, rx, ry));
                        let dxx = at(rs, rx + 1, ry) + at(rs, rx - 1, ry) - 2.0 * c;
                        let dyy = at(rs, rx, ry + 1) + at(rs, rx, ry - 1) - 2.0 * c;
                        let dss = at(rs + 1, rx, ry) + at(rs - 1, rx, ry) - 2.0 * c;
                        let dxy = 0.25
                            * (at(rs, rx + 1, ry + 1) - at(rs, rx - 1, ry + 1) - at(rs, rx + 1, ry - 1)
                                + at(rs, rx - 1, ry - 1));
                        let dxs = 0.25
                            * (at(rs + 1, rx + 1, ry) - at(rs + 1, rx - 1, ry) - at(rs - 1, rx + 1, ry)
                                + at(rs - 1, rx - 1, ry));
                        let dys = 0.25
                            * (at(rs + 1, rx, ry + 1) - at(rs + 1, rx, ry - 1) - at(rs - 1, rx, ry + 1)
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
                    let sigma_oct =
                        DOG_SIGMA0 * 2.0_f32.powf((rs as f32 + off[2] as f32) / DOG_SCALES as f32);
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

pub(super) fn extract_pre_fg_features(
    fs: &FeatureSet,
    mask: &MaskImage,
    gw: usize,
    gh: usize,
    cap: usize,
) -> (Vec<V2>, Vec<f32>) {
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
