use crate::auto_types::{FeatureSet, IngestedPacket, Keypoint, MaskImage, MatchPair};
use crate::sfm::{ransac_epipolar, sampson2, M3, V2};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

const SCALES: usize = 3;
const SIGMA0: f32 = 1.6;
const CONTRAST: f32 = 0.008;
const MASKED_CONTRAST: f32 = 0.0035;
const EDGE_R: f32 = 10.0;

pub struct FrameSamples {
    pub xy: Vec<[f32; 2]>,
    pub rgb: Vec<[u8; 3]>,
}

fn cache() -> &'static Mutex<HashMap<PathBuf, Arc<FrameSamples>>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<FrameSamples>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn gray_cache() -> &'static Mutex<HashMap<PathBuf, Arc<Gray>>> {
    static GRAY_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Gray>>>> = OnceLock::new();
    GRAY_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn remember_gray(path: &Path, g: Gray) -> Arc<Gray> {
    let a = Arc::new(g);
    if let Ok(mut m) = gray_cache().lock() {
        m.insert(path.to_path_buf(), a.clone());
    }
    a
}

pub fn cached_gray(path: &Path) -> Option<Arc<Gray>> {
    gray_cache().lock().ok().and_then(|m| m.get(path).cloned())
}

pub fn remember_samples(path: &Path, s: FrameSamples) -> Arc<FrameSamples> {
    let a = Arc::new(s);
    if let Ok(mut m) = cache().lock() {
        m.insert(path.to_path_buf(), a.clone());
    }
    a
}

pub fn cached_samples(path: &Path) -> Option<Arc<FrameSamples>> {
    cache().lock().ok().and_then(|m| m.get(path).cloned())
}

pub fn frame_samples(packet: &IngestedPacket, idx: usize) -> Result<Arc<FrameSamples>, String> {
    let frame = packet.frames.get(idx).ok_or_else(|| format!("features: no frame {idx}"))?;
    if let Some(s) = cached_samples(&frame.path) {
        return Ok(s);
    }
    let (kps, rgb) = extract_frame(packet, idx, cap_for(packet.frames.len()))?;
    Ok(remember_samples(&frame.path, FrameSamples { xy: kps.iter().map(|k| [k.x, k.y]).collect(), rgb }))
}

fn cap_for(n: usize) -> usize {
    if n <= 40 {
        4000
    } else if n <= 100 {
        3000
    } else {
        2000
    }
}

#[derive(Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

impl Gray {
    #[inline]
    fn at(&self, x: isize, y: isize) -> f32 {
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
            for j in 0..4usize {
                let row_ptr = &self.v[(y0 + j) * self.w + x0..];
                let row = wx[0] * row_ptr[0] as f64
                    + wx[1] * row_ptr[1] as f64
                    + wx[2] * row_ptr[2] as f64
                    + wx[3] * row_ptr[3] as f64;
                acc += wy[j] * row;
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
        let dwx = [
            -0.5 + 2.0 * fx - 1.5 * fx2,
            -5.0 * fx + 4.5 * fx2,
            0.5 + 4.0 * fx - 4.5 * fx2,
            -fx + 1.5 * fx2,
        ];
        let wy = [
            -0.5 * fy + fy2 - 0.5 * fy3,
            1.0 - 2.5 * fy2 + 1.5 * fy3,
            0.5 * fy + 2.0 * fy2 - 1.5 * fy3,
            -0.5 * fy2 + 0.5 * fy3,
        ];
        let dwy = [
            -0.5 + 2.0 * fy - 1.5 * fy2,
            -5.0 * fy + 4.5 * fy2,
            0.5 + 4.0 * fy - 4.5 * fy2,
            -fy + 1.5 * fy2,
        ];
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

fn masked_clahe(g: &Gray, tiles: usize, clip: f32, mask: Option<&MaskImage>) -> Gray {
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
                        if !m.is_foreground((x * m.width as usize / w) as i64, (y * m.height as usize / h) as i64) {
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
        for x in 0..w {
            let mut acc = 0f32;
            if x as isize >= r && (x as isize + r) < w as isize {
                let base = x - r as usize;
                for (i, &kv) in k.iter().enumerate() {
                    acc += kv * row[base + i];
                }
            } else {
                for (i, &kv) in k.iter().enumerate() {
                    let xx = (x as isize + i as isize - r).clamp(0, w as isize - 1) as usize;
                    acc += kv * row[xx];
                }
            }
            out_row[x] = acc;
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

fn downsample(g: &Gray) -> Gray {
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

pub fn mask_roi_bounds(mask: &MaskImage, gw: usize, gh: usize, pad: usize) -> Option<(usize, usize, usize, usize)> {
    let mw = mask.width as usize;
    let mh = mask.height as usize;
    if mw == 0 || mh == 0 || gw == 0 || gh == 0 || mask.foreground.len() != mw * mh {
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

struct Octave {
    gauss: Vec<Gray>,
    dog: Vec<Gray>,
}

fn build_pyramid(base: &Gray, min_dim: usize) -> Vec<Octave> {
    let mut sig = vec![SIGMA0];
    for k in 1..SCALES + 3 {
        let prev = SIGMA0 * 2f32.powf((k - 1) as f32 / SCALES as f32);
        let total = prev * 2f32.powf(1.0 / SCALES as f32);
        sig.push((total * total - prev * prev).sqrt());
    }
    let mut octaves = vec![];
    let mut cur = base.clone();
    loop {
        let mut gauss = vec![cur.clone()];
        for k in 1..SCALES + 3 {
            let g = blur(&gauss[k - 1], sig[k]);
            gauss.push(g);
        }
        let dog = (0..SCALES + 2)
            .map(|k| Gray {
                w: gauss[k].w,
                h: gauss[k].h,
                v: gauss[k + 1].v.iter().zip(&gauss[k].v).map(|(a, b)| a - b).collect(),
            })
            .collect();
        let next = downsample(&gauss[SCALES]);
        octaves.push(Octave { gauss, dog });
        if next.w.min(next.h) < min_dim || octaves.len() >= 8 {
            break;
        }
        cur = next;
    }
    octaves
}

struct Cand {
    o: usize,
    s: usize,
    x: f32,
    y: f32,
    sigma_oct: f32,
    response: f32,
    harris: bool,
    from_raw: bool,
}

fn dog_extrema(oct: &Octave, o: usize, threshold: f32, out: &mut Vec<Cand>) {
    let d = &oct.dog;
    let (w, h) = (d[0].w, d[0].h);
    let border = 5usize;
    if w <= 2 * border || h <= 2 * border {
        return;
    }
    let pre = 0.5 * threshold;
    for s in 1..=SCALES {
        let (dm, dc, dp) = (&d[s - 1].v, &d[s].v, &d[s + 1].v);
        for y in border..h - border {
            for x in border..w - border {
                let i = y * w + x;
                let v = dc[i];
                if v.abs() < pre {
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
                if let Some(c) = refine_dog(oct, o, x, y, s, threshold) {
                    out.push(c);
                }
            }
        }
    }
}

fn refine_dog(oct: &Octave, o: usize, x0: usize, y0: usize, s0: usize, threshold: f32) -> Option<Cand> {
    let d = &oct.dog;
    let (w, h) = (d[0].w as isize, d[0].h as isize);
    let (mut x, mut y, mut s) = (x0 as isize, y0 as isize, s0 as isize);
    let mut off = [0f64; 3];
    let mut grad = [0f64; 3];
    let mut val = 0f64;
    let mut hm_last = [0f64; 9];
    let mut det_last = 0f64;
    let mut converged = false;
    for iter in 0..8 {
        let at = |ss: isize, xx: isize, yy: isize| d[ss as usize].v[(yy * w + xx) as usize] as f64;
        let c = at(s, x, y);
        let dx = 0.5 * (at(s, x + 1, y) - at(s, x - 1, y));
        let dy = 0.5 * (at(s, x, y + 1) - at(s, x, y - 1));
        let ds = 0.5 * (at(s + 1, x, y) - at(s - 1, x, y));
        let dxx = at(s, x + 1, y) + at(s, x - 1, y) - 2.0 * c;
        let dyy = at(s, x, y + 1) + at(s, x, y - 1) - 2.0 * c;
        let dss = at(s + 1, x, y) + at(s - 1, x, y) - 2.0 * c;
        let dxy = 0.25 * (at(s, x + 1, y + 1) - at(s, x - 1, y + 1) - at(s, x + 1, y - 1) + at(s, x - 1, y - 1));
        let dxs = 0.25 * (at(s + 1, x + 1, y) - at(s + 1, x - 1, y) - at(s - 1, x + 1, y) + at(s - 1, x - 1, y));
        let dys = 0.25 * (at(s + 1, x, y + 1) - at(s + 1, x, y - 1) - at(s - 1, x, y + 1) + at(s - 1, x, y - 1));
        let hm = [dxx, dxy, dxs, dxy, dyy, dys, dxs, dys, dss];
        let det = crate::sfm::det3(&hm);
        if det.abs() < 1e-18 || !det.is_finite() {
            return None;
        }
        let inv = inv3(&hm, det);
        off = [
            -(inv[0] * dx + inv[1] * dy + inv[2] * ds),
            -(inv[3] * dx + inv[4] * dy + inv[5] * ds),
            -(inv[6] * dx + inv[7] * dy + inv[8] * ds),
        ];
        grad = [dx, dy, ds];
        val = c;
        hm_last = hm;
        det_last = det;
        let lim = if iter < 6 { 0.5 } else { 0.58 };
        if off.iter().all(|v| v.is_finite() && v.abs() < lim) {
            converged = true;
            break;
        }
        let sx = off[0].round().clamp(-1.0, 1.0) as isize;
        let sy = off[1].round().clamp(-1.0, 1.0) as isize;
        let ss = off[2].round().clamp(-1.0, 1.0) as isize;
        if sx == 0 && sy == 0 && ss == 0 {
            converged = off.iter().all(|v| v.is_finite() && v.abs() < 0.6);
            break;
        }
        x += sx;
        y += sy;
        s += ss;
        if s < 1 || s > SCALES as isize || x < 5 || y < 5 || x >= w - 5 || y >= h - 5 {
            return None;
        }
    }
    if !converged {
        return None;
    }
    let contrast = val + 0.5 * (grad[0] * off[0] + grad[1] * off[1] + grad[2] * off[2]);
    if !contrast.is_finite() || contrast.abs() < threshold as f64 {
        return None;
    }
    let sign = if contrast > 0.0 { -1.0 } else { 1.0 };
    let h00 = sign * hm_last[0];
    let h01 = sign * hm_last[1];
    let h11 = sign * hm_last[4];
    let h22 = sign * hm_last[8];
    let det2 = h00 * h11 - h01 * h01;
    let det3_s = sign * det_last;
    if !(h00 > 0.0 && h11 > 0.0 && h22 > 0.0 && det2 > 0.0 && det3_s > 0.0) {
        return None;
    }
    let tr = h00 + h11;
    let er = EDGE_R as f64;
    if tr * tr * er >= (er + 1.0) * (er + 1.0) * det2 {
        return None;
    }
    let ss = (s as f64 + off[2]) as f32;
    Some(Cand {
        o,
        s: s as usize,
        x: (x as f64 + off[0]) as f32,
        y: (y as f64 + off[1]) as f32,
        sigma_oct: SIGMA0 * 2f32.powf(ss / SCALES as f32),
        response: contrast.abs() as f32,
        harris: false,
        from_raw: false,
    })
}

fn inv3(m: &M3, det: f64) -> M3 {
    let id = 1.0 / det;
    [
        (m[4] * m[8] - m[5] * m[7]) * id,
        (m[2] * m[7] - m[1] * m[8]) * id,
        (m[1] * m[5] - m[2] * m[4]) * id,
        (m[5] * m[6] - m[3] * m[8]) * id,
        (m[0] * m[8] - m[2] * m[6]) * id,
        (m[2] * m[3] - m[0] * m[5]) * id,
        (m[3] * m[7] - m[4] * m[6]) * id,
        (m[1] * m[6] - m[0] * m[7]) * id,
        (m[0] * m[4] - m[1] * m[3]) * id,
    ]
}

fn tangent_corner_energy(g: &Gray, qx: f64, qy: f64) -> f64 {
    let inv2s2 = -0.5 / (1.6 * 1.6);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for dy in -3..=3 {
        for dx in -3..=3 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let dxf = dx as f64;
            let dyf = dy as f64;
            let (_, gx, gy) = g.sample_bicubic_with_grad(qx + dxf, qy + dyf);
            let g2 = gx * gx + gy * gy;
            let d2 = dxf * dxf + dyf * dyf;
            let wgt = (d2 * inv2s2).exp();
            let gd = gx * dxf + gy * dyf;
            num += wgt * gd * gd;
            den += wgt * g2 * d2;
        }
    }
    if den > 1e-18 {
        num / den
    } else {
        1.0
    }
}

fn forstner_polish(g: &Gray, x0: f32, y0: f32) -> (f32, f32, bool) {
    let (w, h) = (g.w as f32, g.h as f32);
    if x0 < 5.0 || y0 < 5.0 || x0 >= w - 5.0 || y0 >= h - 5.0 {
        return (x0, y0, false);
    }
    let e0 = tangent_corner_energy(g, x0 as f64, y0 as f64);
    if e0 > 0.35 {
        return (x0, y0, false);
    }
    let (mut qx, mut qy) = (x0 as f64, y0 as f64);
    let mut e_cur = e0;
    let inv2s2 = -0.5 / (1.6 * 1.6);
    for _ in 0..8 {
        let mut a00 = 0.0f64;
        let mut a01 = 0.0f64;
        let mut a11 = 0.0f64;
        let mut b0 = 0.0f64;
        let mut b1 = 0.0f64;
        for dy in -3..=3 {
            for dx in -3..=3 {
                let dxf = dx as f64;
                let dyf = dy as f64;
                let (_, gx, gy) = g.sample_bicubic_with_grad(qx + dxf, qy + dyf);
                let wgt = ((dxf * dxf + dyf * dyf) * inv2s2).exp();
                let gd = gx * dxf + gy * dyf;
                a00 += wgt * gx * gx;
                a01 += wgt * gx * gy;
                a11 += wgt * gy * gy;
                b0 += wgt * gx * gd;
                b1 += wgt * gy * gd;
            }
        }
        let det = a00 * a11 - a01 * a01;
        let tr = a00 + a11;
        if !(det > 1e-12) || tr * tr > 12.0 * det {
            break;
        }
        let step_x = (a11 * b0 - a01 * b1) / det;
        let step_y = (-a01 * b0 + a00 * b1) / det;
        if !step_x.is_finite() || !step_y.is_finite() {
            break;
        }
        let sn = step_x.hypot(step_y);
        if sn > 0.75 {
            break;
        }
        let nx = qx + step_x;
        let ny = qy + step_y;
        if (nx - x0 as f64).hypot(ny - y0 as f64) > 1.25 {
            break;
        }
        let e_new = tangent_corner_energy(g, nx, ny);
        if e_new < e_cur {
            qx = nx;
            qy = ny;
            e_cur = e_new;
            if sn < 1e-3 {
                break;
            }
        } else {
            break;
        }
    }
    if e_cur < 0.28 {
        (qx as f32, qy as f32, true)
    } else {
        (x0, y0, false)
    }
}

fn harris_laplace(oct: &Octave, o: usize, out: &mut Vec<Cand>) {
    if o > 1 {
        return;
    }
    let (w, h) = (oct.gauss[0].w, oct.gauss[0].h);
    let border = 6usize;
    if w <= 2 * border || h <= 2 * border {
        return;
    }
    let fine_img = &oct.gauss[0];
    for s in 1..=2.min(SCALES) {
        let g = &oct.gauss[s];
        let sigma = SIGMA0 * 2f32.powf(s as f32 / SCALES as f32);
        let mut ixx = Gray { w, h, v: vec![0.0; w * h] };
        let mut iyy = ixx.clone();
        let mut ixy = ixx.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let gx = 0.5 * (g.v[i + 1] - g.v[i - 1]);
                let gy = 0.5 * (g.v[i + w] - g.v[i - w]);
                ixx.v[i] = gx * gx;
                iyy.v[i] = gy * gy;
                ixy.v[i] = gx * gy;
            }
        }
        let si = 1.4 * sigma;
        let (ixx, iyy, ixy) = (blur(&ixx, si), blur(&iyy, si), blur(&ixy, si));
        let resp: Vec<f32> = (0..w * h)
            .map(|i| {
                let det = ixx.v[i] * iyy.v[i] - ixy.v[i] * ixy.v[i];
                let tr = ixx.v[i] + iyy.v[i];
                (det - 0.04 * tr * tr) * sigma.powi(4)
            })
            .collect();
        let maxr = resp.iter().copied().fold(0f32, f32::max);
        if !(maxr > 0.0) {
            continue;
        }
        let thr = (0.005 * maxr).max(2e-8);
        let (dm, dc, dp) = (&oct.dog[s - 1].v, &oct.dog[s].v, &oct.dog[s + 1].v);
        for y in border..h - border {
            for x in border..w - border {
                let i = y * w + x;
                let r = resp[i];
                if r < thr {
                    continue;
                }
                let mut is_max = true;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if (dx != 0 || dy != 0) && resp[(i as isize + dy * w as isize + dx) as usize] >= r {
                            is_max = false;
                        }
                    }
                }
                if !is_max {
                    continue;
                }
                let lap = dc[i].abs();
                if lap < 0.5 * CONTRAST || lap < dm[i].abs() || lap < dp[i].abs() {
                    continue;
                }
                let rx = |dx: isize, dy: isize| resp[(i as isize + dy * w as isize + dx) as usize];
                let gx = 0.5 * (rx(1, 0) - rx(-1, 0));
                let gy = 0.5 * (rx(0, 1) - rx(0, -1));
                let hxx = rx(1, 0) + rx(-1, 0) - 2.0 * r;
                let hyy = rx(0, 1) + rx(0, -1) - 2.0 * r;
                let hxy = 0.25 * (rx(1, 1) - rx(-1, 1) - rx(1, -1) + rx(-1, -1));
                let det = hxx * hyy - hxy * hxy;
                let (mut ox, mut oy) = (0.0, 0.0);
                if det.abs() > 1e-20 {
                    ox = -(hyy * gx - hxy * gy) / det;
                    oy = -(hxx * gy - hxy * gx) / det;
                    if ox.abs() > 0.75 || oy.abs() > 0.75 {
                        ox = 0.0;
                        oy = 0.0;
                    }
                }
                let (px, py, ok) = forstner_polish(fine_img, x as f32 + ox, y as f32 + oy);
                if !ok {
                    continue;
                }
                out.push(Cand { o, s, x: px, y: py, sigma_oct: sigma, response: r / maxr, harris: true, from_raw: true });
            }
        }
    }
}

fn orientations(g: &Gray, x: f32, y: f32, sigma: f32) -> Vec<f32> {
    const BINS: usize = 36;
    let sw = 1.5 * sigma;
    let rad = (3.0 * sw).round() as isize;
    let mut hist = [0f32; BINS];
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
            let b = ((ang + std::f32::consts::PI) / (2.0 * std::f32::consts::PI) * BINS as f32).floor() as isize;
            hist[b.rem_euclid(BINS as isize) as usize] += wgt * mag;
        }
    }
    for _ in 0..2 {
        let h0 = hist;
        for i in 0..BINS {
            hist[i] = (h0[(i + BINS - 2) % BINS] + h0[(i + 2) % BINS]) / 16.0
                + 4.0 * (h0[(i + BINS - 1) % BINS] + h0[(i + 1) % BINS]) / 16.0
                + 6.0 * h0[i] / 16.0;
        }
    }
    let maxv = hist.iter().copied().fold(0f32, f32::max);
    if !(maxv > 0.0) {
        return vec![0.0];
    }
    let mut peaks: Vec<(f32, f32)> = vec![];
    for i in 0..BINS {
        let l = hist[(i + BINS - 1) % BINS];
        let r = hist[(i + 1) % BINS];
        let c = hist[i];
        if c > l && c > r && c >= 0.8 * maxv {
            let denom = l - 2.0 * c + r;
            let off = if denom.abs() > 1e-12 { 0.5 * (l - r) / denom } else { 0.0 };
            let bin = i as f32 + 0.5 + off;
            let ang = bin / BINS as f32 * 2.0 * std::f32::consts::PI - std::f32::consts::PI;
            peaks.push((c, ang));
        }
    }
    peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    peaks.truncate(2);
    if peaks.is_empty() {
        vec![0.0]
    } else {
        peaks.into_iter().map(|p| p.1).collect()
    }
}

fn descriptor(g: &Gray, x: f32, y: f32, sigma: f32, angle: f32) -> [f32; 128] {
    const D: usize = 4;
    const N: usize = 8;
    let hw = 3.0 * sigma;
    let rad = ((hw * std::f32::consts::SQRT_2 * (D as f32 + 1.0) * 0.5).round() as isize)
        .min(((g.w * g.w + g.h * g.h) as f32).sqrt() as isize);
    let (ca, sa) = (angle.cos(), angle.sin());
    let mut hist = [0f32; (D + 2) * (D + 2) * (N + 2)];
    let bins_per_rad = N as f32 / (2.0 * std::f32::consts::PI);
    let exp_scale = -1.0 / (D as f32 * D as f32 * 0.5);
    let (cx, cy) = (x.round() as isize, y.round() as isize);
    let (fx, fy) = (x - cx as f32, y - cy as f32);
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let ox = dx as f32 - fx;
            let oy = dy as f32 - fy;
            let c_rot = (ca * ox + sa * oy) / hw;
            let r_rot = (-sa * ox + ca * oy) / hw;
            let rbin = r_rot + D as f32 / 2.0 - 0.5;
            let cbin = c_rot + D as f32 / 2.0 - 0.5;
            if rbin <= -1.0 || rbin >= D as f32 || cbin <= -1.0 || cbin >= D as f32 {
                continue;
            }
            let (px, py) = (cx + dx, cy + dy);
            if px < 1 || py < 1 || px >= g.w as isize - 1 || py >= g.h as isize - 1 {
                continue;
            }
            let gx = g.at(px + 1, py) - g.at(px - 1, py);
            let gy = g.at(px, py + 1) - g.at(px, py - 1);
            let mag = (gx * gx + gy * gy).sqrt() * ((c_rot * c_rot + r_rot * r_rot) * exp_scale).exp();
            let mut ori = gy.atan2(gx) - angle;
            while ori < 0.0 {
                ori += 2.0 * std::f32::consts::PI;
            }
            while ori >= 2.0 * std::f32::consts::PI {
                ori -= 2.0 * std::f32::consts::PI;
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
    let mut d = [0f32; 128];
    for r in 0..D {
        for c in 0..D {
            for o in 0..N {
                d[(r * D + c) * N + o] = hist[((r + 1) * (D + 2) + (c + 1)) * (N + 2) + o];
            }
        }
    }
    let n2: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    if n2 > 1e-12 {
        let clip = 0.2 * n2;
        for v in d.iter_mut() {
            *v = v.min(clip);
        }
    }
    let l1: f32 = d.iter().sum();
    if l1 > 1e-12 {
        for v in d.iter_mut() {
            *v = (*v / l1).sqrt();
        }
        let rn: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
        if rn > 1e-12 {
            for v in d.iter_mut() {
                *v /= rn;
            }
        }
    }
    d
}

pub fn load_gray(path: &Path) -> Result<(crate::image::Img, Gray), String> {
    let img = crate::image::load(&path.to_string_lossy())?;
    let v = img
        .px
        .chunks_exact(3)
        .map(|c| (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.0)
        .collect();
    let g = Gray { w: img.w, h: img.h, v };
    Ok((img, g))
}

fn near_foreground(mask: &MaskImage, w: usize, h: usize, x: f32, y: f32, r: i64) -> bool {
    let sx = mask.width as f32 / w.max(1) as f32;
    let sy = mask.height as f32 / h.max(1) as f32;
    let (mx, my) = ((x * sx).round() as i64, (y * sy).round() as i64);
    for dy in [-r, 0, r] {
        for dx in [-r, 0, r] {
            if mask.is_foreground(mx + dx, my + dy) {
                return true;
            }
        }
    }
    false
}

fn polish_cand_on_raw(raw_oct: &Octave, eq_oct: &Octave, c: &Cand) -> (f32, f32, f32) {
    if !c.harris {
        let eq_d = &eq_oct.dog[c.s];
        let raw_d = &raw_oct.dog[c.s];
        let (w, h) = (raw_d.w as isize, raw_d.h as isize);
        let cx = c.x.round() as isize;
        let cy = c.y.round() as isize;
        if cx < 6 || cy < 6 || cx >= w - 6 || cy >= h - 6 {
            return (c.x, c.y, c.sigma_oct);
        }
        let eq_v = eq_d.v[(cy * w + cx) as usize];
        let pos = eq_v >= 0.0;
        let mut best_x = cx;
        let mut best_y = cy;
        let mut best_v = if pos { f32::NEG_INFINITY } else { f32::INFINITY };
        for dy in -1..=1 {
            for dx in -1..=1 {
                let v = raw_d.v[((cy + dy) * w + (cx + dx)) as usize];
                if (pos && v > best_v) || (!pos && v < best_v) {
                    best_v = v;
                    best_x = cx + dx;
                    best_y = cy + dy;
                }
            }
        }
        if (pos && best_v > 0.0008) || (!pos && best_v < -0.0008) {
            if let Some(rc) = refine_dog(raw_oct, c.o, best_x as usize, best_y as usize, c.s, 0.0012) {
                if (rc.x - c.x).hypot(rc.y - c.y) <= 1.25 {
                    return (rc.x, rc.y, rc.sigma_oct);
                }
            }
        }
        return (c.x, c.y, c.sigma_oct);
    }
    let raw_g = if c.o <= 1 { &raw_oct.gauss[0] } else { &raw_oct.gauss[c.s] };
    let (fx, fy, ok) = forstner_polish(raw_g, c.x, c.y);
    if ok && (fx - c.x).hypot(fy - c.y) <= 1.25 {
        return (fx, fy, c.sigma_oct);
    }
    (c.x, c.y, c.sigma_oct)
}

fn detect_inner(gray: &Gray, mask: Option<&MaskImage>, cap: usize) -> Vec<Keypoint> {
    let eq = masked_clahe(gray, if mask.is_some() { 6 } else { 8 }, 2.5, mask);
    let up = gray.w.max(gray.h) <= 1000;
    let (base, raw_base, init_sigma, coord_scale) = if up {
        (upsample_bicubic(&eq), upsample_bicubic(gray), 1.0f32, 0.5f32)
    } else {
        (eq, gray.clone(), 0.5f32, 1.0f32)
    };
    let blur_s = (SIGMA0 * SIGMA0 - init_sigma * init_sigma).max(0.01).sqrt();
    let base = blur(&base, blur_s);
    let raw_base = blur(&raw_base, blur_s);
    let octaves = build_pyramid(&base, 24);
    let raw_octaves = build_pyramid(&raw_base, 24);
    let dog_thr = if mask.is_some() { MASKED_CONTRAST } else { CONTRAST };
    let raw_thr = dog_thr;
    let eq_thr = if mask.is_some() { 0.0065 } else { CONTRAST };
    let raw_cands: Vec<Cand> = raw_octaves
        .par_iter()
        .enumerate()
        .flat_map_iter(|(o, oct)| {
            let mut dog = vec![];
            dog_extrema(oct, o, raw_thr, &mut dog);
            for c in &mut dog {
                c.from_raw = true;
            }
            let mut har = vec![];
            harris_laplace(oct, o, &mut har);
            dog.into_iter().chain(har)
        })
        .collect();
    let eq_cands: Vec<Cand> = octaves
        .par_iter()
        .enumerate()
        .flat_map_iter(|(o, oct)| {
            let mut dog = vec![];
            dog_extrema(oct, o, eq_thr, &mut dog);
            dog
        })
        .collect();
    let to_img = |c: &Cand| -> (f32, f32, f32) {
        let k = 2f32.powi(c.o as i32) * coord_scale;
        (c.x * k, c.y * k, c.sigma_oct * k)
    };
    let mut raw_grid: HashMap<(i32, i32), Vec<(f32, f32, f32)>> = HashMap::new();
    for c in &raw_cands {
        let (x, y, s) = to_img(c);
        raw_grid.entry(((x / 3.0) as i32, (y / 3.0) as i32)).or_default().push((x, y, s));
    }
    let mut cands = raw_cands;
    for mut c in eq_cands {
        let (x, y, s) = to_img(&c);
        let (gx, gy) = ((x / 3.0) as i32, (y / 3.0) as i32);
        let mut dup = false;
        'dup_chk: for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(v) = raw_grid.get(&(gx + dx, gy + dy)) {
                    for &(rx, ry, rs) in v {
                        let ratio = (rs / s).max(s / rs);
                        if (rx - x).hypot(ry - y) < 2.5 && ratio < 1.8 {
                            dup = true;
                            break 'dup_chk;
                        }
                    }
                }
            }
        }
        if !dup {
            let (px, py, ps) = polish_cand_on_raw(&raw_octaves[c.o], &octaves[c.o], &c);
            c.x = px;
            c.y = py;
            c.sigma_oct = ps;
            cands.push(c);
        }
    }
    if let Some(m) = mask {
        cands.retain(|c| {
            let (x, y, s) = to_img(c);
            if !c.harris && c.response < CONTRAST {
                return m.is_foreground(
                    (x * m.width as f32 / gray.w as f32).round() as i64,
                    (y * m.height as f32 / gray.h as f32).round() as i64,
                );
            }
            near_foreground(m, gray.w, gray.h, x, y, (s.max(2.0)) as i64)
        });
    }
    let mut dog_r: Vec<f32> = cands.iter().filter(|c| !c.harris).map(|c| c.response).collect();
    let mut har_r: Vec<f32> = cands.iter().filter(|c| c.harris).map(|c| c.response).collect();
    dog_r.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    har_r.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |sorted: &[f32], v: f32| -> f32 { sorted.partition_point(|x| *x < v) as f32 / sorted.len().max(1) as f32 };
    let cell = (gray.w.max(gray.h) as f32 / 16.0).max(8.0);
    let gw = (gray.w as f32 / cell).ceil() as usize + 1;
    let mut grid: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    let dogs: Vec<(f32, f32, f32)> = cands.iter().filter(|c| !c.harris).map(|c| to_img(c)).collect();
    let mut dog_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (k, d) in dogs.iter().enumerate() {
        dog_grid.entry(((d.0 / 4.0) as i32, (d.1 / 4.0) as i32)).or_default().push(k);
    }
    let mut scored: Vec<(f32, usize)> = vec![];
    for (k, c) in cands.iter().enumerate() {
        let (x, y, s) = to_img(c);
        if c.harris {
            let (gx, gy) = ((x / 4.0) as i32, (y / 4.0) as i32);
            let mut dup = false;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(v) = dog_grid.get(&(gx + dx, gy + dy)) {
                        for &j in v {
                            let d = dogs[j];
                            let ratio = (d.2 / s).max(s / d.2);
                            if (d.0 - x).hypot(d.1 - y) < 2.0 && ratio < 1.6 {
                                dup = true;
                            }
                        }
                    }
                }
            }
            if dup {
                continue;
            }
        }
        let p = if c.harris { pct(&har_r, c.response) } else { pct(&dog_r, c.response) };
        let scale_pref = 1.0 / (1.0 + 0.14 * (s - 1.2).max(0.0));
        let raw_pref = if c.from_raw { 1.0 } else { 0.70 };
        scored.push((p * scale_pref * raw_pref, k));
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
    for &(p, k) in &scored {
        let (x, y, _) = to_img(&cands[k]);
        let cidx = (y / cell) as usize * gw + (x / cell) as usize;
        grid.entry(cidx).or_default().push((k, (p * 1e6) as usize));
    }
    let mut cells: Vec<(usize, Vec<(usize, usize)>)> = grid.into_iter().collect();
    cells.sort_by_key(|c| c.0);
    let mut chosen: Vec<usize> = vec![];
    let mut round = 0;
    let want_pts = (cap * 9 / 10).max(1);
    loop {
        let mut layer: Vec<(usize, usize)> = cells.iter().filter_map(|(_, v)| v.get(round).copied()).collect();
        if layer.is_empty() {
            break;
        }
        layer.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        for (k, _) in layer {
            if chosen.len() >= want_pts {
                break;
            }
            chosen.push(k);
        }
        if chosen.len() >= want_pts {
            break;
        }
        round += 1;
    }
    let score_of: HashMap<usize, f32> = scored.iter().map(|q| (q.1, q.0)).collect();
    let mut kps: Vec<Keypoint> = chosen
        .par_iter()
        .flat_map_iter(|&k| {
            let c = &cands[k];
            let g = &octaves[c.o].gauss[c.s];
            let oris = orientations(g, c.x, c.y, c.sigma_oct);
            let (x, y, s) = to_img(c);
            let resp = score_of.get(&k).copied().unwrap_or(0.0);
            oris.into_iter()
                .map(move |a| Keypoint {
                    x,
                    y,
                    scale: s,
                    angle: a,
                    response: resp,
                    descriptor: descriptor(g, c.x, c.y, c.sigma_oct, a),
                })
                .collect::<Vec<_>>()
        })
        .collect();
    kps.retain(|k| {
        k.x >= 0.0
            && k.y >= 0.0
            && k.x <= (gray.w - 1) as f32
            && k.y <= (gray.h - 1) as f32
            && k.descriptor.iter().any(|v| *v > 0.0)
    });
    kps.truncate(cap);
    kps
}

pub fn detect(gray: &Gray, mask: Option<&MaskImage>, cap: usize) -> Vec<Keypoint> {
    if let Some(m) = mask {
        let Some((x0, y0, x1, y1)) = mask_roi_bounds(m, gray.w, gray.h, 32) else {
            return vec![];
        };
        let rw = x1 - x0;
        let rh = y1 - y0;
        if rw * rh * 4 < gray.w * gray.h * 3 {
            let mut sub_v = Vec::with_capacity(rw * rh);
            for y in y0..y1 {
                sub_v.extend_from_slice(&gray.v[y * gray.w + x0..y * gray.w + x1]);
            }
            let sub_gray = Gray { w: rw, h: rh, v: sub_v };
            let mut sub_fg = vec![0u8; rw * rh];
            for ly in 0..rh {
                let my = ((y0 + ly) * m.height as usize / gray.h.max(1)) as i64;
                let row = &mut sub_fg[ly * rw..(ly + 1) * rw];
                for lx in 0..rw {
                    let mx = ((x0 + lx) * m.width as usize / gray.w.max(1)) as i64;
                    if m.is_foreground(mx, my) {
                        row[lx] = 1;
                    }
                }
            }
            let sub_mask = MaskImage { width: rw as u32, height: rh as u32, foreground: sub_fg };
            let mut kps = detect_inner(&sub_gray, Some(&sub_mask), cap);
            let (ox, oy) = (x0 as f32, y0 as f32);
            for kp in &mut kps {
                kp.x += ox;
                kp.y += oy;
            }
            kps.retain(|k| k.x >= 0.0 && k.y >= 0.0 && k.x <= (gray.w - 1) as f32 && k.y <= (gray.h - 1) as f32);
            return kps;
        }
    }
    detect_inner(gray, mask, cap)
}

fn extract_frame(packet: &IngestedPacket, idx: usize, cap: usize) -> Result<(Vec<Keypoint>, Vec<[u8; 3]>), String> {
    let frame = &packet.frames[idx];
    let (img, gray) = load_gray(&frame.path)?;
    remember_gray(&frame.path, gray.clone());
    let mask = packet.masks.get(idx).and_then(|m| m.as_ref());
    let kps = detect(&gray, mask, cap);
    let rgb = kps.iter().map(|k| img.sample(k.x as f64, k.y as f64)).collect();
    Ok((kps, rgb))
}

fn flat(kps: &[Keypoint], n: usize) -> Vec<f32> {
    let n = n.min(kps.len());
    let mut v = Vec::with_capacity(n * 128);
    for k in &kps[..n] {
        v.extend_from_slice(&k.descriptor);
    }
    v
}

#[derive(Clone, Copy)]
struct RowBest {
    s1: f32,
    s2: f32,
    j: u32,
}

#[inline]
pub(crate) fn dot128(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for k in (0..128).step_by(8) {
        for l in 0..8 {
            acc[l] += a[k + l] * b[k + l];
        }
    }
    acc.iter().sum()
}

#[inline]
fn update(rows: &mut [RowBest], cols: &mut [RowBest], i: usize, j: usize, s: f32) {
    let r = &mut rows[i];
    if s > r.s1 {
        r.s2 = r.s1;
        r.s1 = s;
        r.j = j as u32;
    } else if s > r.s2 {
        r.s2 = s;
    }
    let c = &mut cols[j];
    if s > c.s1 {
        c.s2 = c.s1;
        c.s1 = s;
        c.j = i as u32;
    } else if s > c.s2 {
        c.s2 = s;
    }
}

fn match_scalar(a: &[f32], na: usize, b: &[f32], nb: usize, rows: &mut [RowBest], cols: &mut [RowBest]) {
    for i in 0..na {
        let ai = &a[i * 128..(i + 1) * 128];
        for j in 0..nb {
            let s = dot128(ai, &b[j * 128..(j + 1) * 128]);
            update(rows, cols, i, j, s);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn match_avx2(a: &[f32], na: usize, b: &[f32], nb: usize, rows: &mut [RowBest], cols: &mut [RowBest]) {
    use std::arch::x86_64::*;
    let blocks = na / 4;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    for bi in 0..blocks {
        let i0 = bi * 4;
        let q0 = pa.add(i0 * 128);
        let q1 = pa.add((i0 + 1) * 128);
        let q2 = pa.add((i0 + 2) * 128);
        let q3 = pa.add((i0 + 3) * 128);
        for j in 0..nb {
            let t = pb.add(j * 128);
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            let mut c2 = _mm256_setzero_ps();
            let mut c3 = _mm256_setzero_ps();
            let mut k = 0;
            while k < 128 {
                let tv = _mm256_loadu_ps(t.add(k));
                c0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(k)), tv, c0);
                c1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(k)), tv, c1);
                c2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(k)), tv, c2);
                c3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(k)), tv, c3);
                k += 8;
            }
            let s01 = _mm256_hadd_ps(c0, c1);
            let s23 = _mm256_hadd_ps(c2, c3);
            let s = _mm256_hadd_ps(s01, s23);
            let r = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
            let mut out = [0f32; 4];
            _mm_storeu_ps(out.as_mut_ptr(), r);
            for l in 0..4 {
                update(rows, cols, i0 + l, j, out[l]);
            }
        }
    }
    for i in blocks * 4..na {
        let ai = &a[i * 128..(i + 1) * 128];
        for j in 0..nb {
            let s = dot128(ai, &b[j * 128..(j + 1) * 128]);
            update(rows, cols, i, j, s);
        }
    }
}

fn match_tables(a: &[f32], b: &[f32]) -> (Vec<RowBest>, Vec<RowBest>) {
    let na = a.len() / 128;
    let nb = b.len() / 128;
    if na == 0 || nb == 0 {
        return (vec![], vec![]);
    }
    let init = RowBest { s1: -2.0, s2: -2.0, j: 0 };
    let mut rows = vec![init; na];
    let mut cols = vec![init; nb];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { match_avx2(a, na, b, nb, &mut rows, &mut cols) };
        } else {
            match_scalar(a, na, b, nb, &mut rows, &mut cols);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    match_scalar(a, na, b, nb, &mut rows, &mut cols);
    (rows, cols)
}

pub fn mutual_ratio_matches(a: &[f32], b: &[f32], ratio: f32) -> Vec<[u32; 2]> {
    let nb = b.len() / 128;
    let (rows, cols) = match_tables(a, b);
    if rows.is_empty() || cols.is_empty() {
        return vec![];
    }
    let r2 = ratio * ratio;
    let mut out = vec![];
    for (i, r) in rows.iter().enumerate() {
        let j = r.j as usize;
        if cols[j].j as usize != i {
            continue;
        }
        let d1a = (2.0 - 2.0 * r.s1).max(0.0);
        let d2a = (2.0 - 2.0 * r.s2).max(0.0);
        if nb == 1 || d1a < r2 * d2a {
            out.push([i as u32, j as u32]);
        }
    }
    out
}

fn wrap_angle(mut a: f32) -> f32 {
    while a > std::f32::consts::PI {
        a -= 2.0 * std::f32::consts::PI;
    }
    while a < -std::f32::consts::PI {
        a += 2.0 * std::f32::consts::PI;
    }
    a
}

fn dominant_ori_scale(ka: &[Keypoint], kb: &[Keypoint], cands: &[(u32, u32, f32)], ang_tol: f32, scale_tol: f32) -> (f32, f32, Vec<(u32, u32, f32)>) {
    if cands.is_empty() {
        return (0.0, 1.0, vec![]);
    }
    let mut bins = [0usize; 36];
    for &(i, j, _) in cands {
        let da = wrap_angle(kb[j as usize].angle - ka[i as usize].angle);
        let b = ((da + std::f32::consts::PI) / (2.0 * std::f32::consts::PI) * 36.0).floor() as isize;
        bins[b.rem_euclid(36) as usize] += 1;
    }
    let mut best_bin = 0usize;
    let mut best_sum = 0usize;
    for b in 0..36 {
        let s = bins[(b + 35) % 36] + bins[b] + bins[(b + 1) % 36];
        if s > best_sum {
            best_sum = s;
            best_bin = b;
        }
    }
    let a0 = (best_bin as f32 + 0.5) / 36.0 * 2.0 * std::f32::consts::PI - std::f32::consts::PI;
    let mut logs: Vec<f32> = cands
        .iter()
        .filter(|&&(i, j, _)| wrap_angle(kb[j as usize].angle - ka[i as usize].angle - a0).abs() <= ang_tol)
        .filter_map(|&(i, j, _)| {
            let sa = ka[i as usize].scale;
            let sb = kb[j as usize].scale;
            (sa > 1e-4 && sb > 1e-4).then(|| (sb / sa).log2())
        })
        .collect();
    logs.sort_by(|a, b| a.total_cmp(b));
    let ls0 = logs.get(logs.len() / 2).copied().unwrap_or(0.0);
    let kept: Vec<(u32, u32, f32)> = cands
        .iter()
        .copied()
        .filter(|&(i, j, _)| {
            let da = wrap_angle(kb[j as usize].angle - ka[i as usize].angle - a0).abs();
            let sa = ka[i as usize].scale.max(1e-4);
            let sb = kb[j as usize].scale.max(1e-4);
            let ls = (sb / sa).log2();
            da <= ang_tol && (ls - ls0).abs() <= scale_tol
        })
        .collect();
    (a0, 2f32.powf(ls0), kept)
}

fn spread_ok(pts: &[V2], diag: f64) -> bool {
    if pts.len() < 4 {
        return false;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
    let (mut minx, mut maxx, mut miny, mut maxy) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for p in pts {
        minx = minx.min(p[0]);
        maxx = maxx.max(p[0]);
        miny = miny.min(p[1]);
        maxy = maxy.max(p[1]);
        let dx = p[0] - mx;
        let dy = p[1] - my;
        cxx += dx * dx / n;
        cxy += dx * dy / n;
        cyy += dy * dy / n;
    }
    if (maxx - minx).hypot(maxy - miny) < 0.12 * diag {
        return false;
    }
    let tr = cxx + cyy;
    let disc = ((cxx - cyy).powi(2) + 4.0 * cxy * cxy).sqrt();
    let lam_min = 0.5 * (tr - disc).max(0.0);
    lam_min.sqrt() >= 0.015 * diag
}

fn local_motion_filter(pa: &[V2], pb: &[V2], cands: &[(u32, u32, f32)], a0: f32, sc0: f32, diag: f64, min_nb: usize) -> Vec<(u32, u32, f32)> {
    let (ca, sa) = ((a0 as f64).cos(), (a0 as f64).sin());
    let sc = sc0 as f64;
    let pts1: Vec<V2> = cands.iter().map(|c| pa[c.0 as usize]).collect();
    let pts2: Vec<V2> = cands.iter().map(|c| pb[c.1 as usize]).collect();
    let shifts: Vec<V2> = pts1
        .iter()
        .zip(&pts2)
        .map(|(a, b)| {
            let rx = sc * (ca * a[0] - sa * a[1]);
            let ry = sc * (sa * a[0] + ca * a[1]);
            [b[0] - rx, b[1] - ry]
        })
        .collect();
    let rad2 = (0.18 * diag).powi(2);
    let tol2 = (0.045 * diag).powi(2);
    let min_sep2 = 9.0;
    let mut kept = vec![];
    for i in 0..cands.len() {
        let mut agree = 0usize;
        for j in 0..cands.len() {
            if i == j {
                continue;
            }
            let d1 = (pts1[i][0] - pts1[j][0]).powi(2) + (pts1[i][1] - pts1[j][1]).powi(2);
            let d2 = (pts2[i][0] - pts2[j][0]).powi(2) + (pts2[i][1] - pts2[j][1]).powi(2);
            if d1 <= min_sep2 || d2 <= min_sep2 || d1 > rad2 {
                continue;
            }
            let s2 = (shifts[i][0] - shifts[j][0]).powi(2) + (shifts[i][1] - shifts[j][1]).powi(2);
            if s2 <= tol2 {
                agree += 1;
                if agree >= min_nb {
                    break;
                }
            }
        }
        if agree >= min_nb {
            kept.push(cands[i]);
        }
    }
    kept
}

fn select_pairs(packet: &IngestedPacket, n: usize, previews: &[Vec<f32>]) -> Vec<(usize, usize)> {
    let mut set: std::collections::BTreeSet<(usize, usize)> = std::collections::BTreeSet::new();
    let all: Vec<(usize, usize)> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect();
    if n <= 40 {
        return all;
    }
    let counts: Vec<usize> = all.par_iter().map(|&(i, j)| mutual_ratio_matches(&previews[i], &previews[j], 0.82).len()).collect();
    let mut per = vec![Vec::new(); n];
    let mut per_cross = vec![Vec::new(); n];
    for ((i, j), count) in all.into_iter().zip(counts) {
        if j - i <= 8 {
            set.insert((i, j));
        }
        per[i].push((count, j));
        per[j].push((count, i));
        let ta = packet.frames.get(i).and_then(|f| f.take.as_deref());
        let tb = packet.frames.get(j).and_then(|f| f.take.as_deref());
        if ta != tb {
            per_cross[i].push((count, j));
            per_cross[j].push((count, i));
        }
    }
    for (i, v) in per.iter_mut().enumerate() {
        v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(_, j) in v.iter().take(16) {
            set.insert((i.min(j), i.max(j)));
        }
    }
    for (i, v) in per_cross.iter_mut().enumerate() {
        v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(c, j) in v.iter().take(6) {
            if c >= 4 {
                set.insert((i.min(j), i.max(j)));
            }
        }
    }
    set.into_iter().collect()
}

fn f_from_e(e: &M3, la: &[f64; 7], lb: &[f64; 7]) -> M3 {
    let kinv = |l: &[f64; 7]| -> M3 { [1.0 / l[0], 0.0, -l[1] / l[0], 0.0, 1.0 / l[0], -l[2] / l[0], 0.0, 0.0, 1.0] };
    let ka = kinv(la);
    let kb = kinv(lb);
    let f = crate::geom::mul3(&crate::geom::mul3(&crate::geom::tr3(&kb), e), &ka);
    let n = f.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
    f.map(|v| v / n)
}

fn finalize_unmasked_pair(packet: &IngestedPacket, i: usize, j: usize, pa: &[V2], pb: &[V2], mut corr: Vec<[u32; 2]>, fm: M3, thr: f64, seed: u64) -> Option<MatchPair> {
    corr.sort_unstable();
    let c1: Vec<V2> = corr.iter().map(|c| pa[c[0] as usize]).collect();
    let c2: Vec<V2> = corr.iter().map(|c| pb[c[1] as usize]).collect();
    let fm = crate::sfm::eight_point(&c1, &c2, false)
        .filter(|f| c1.iter().zip(&c2).filter(|(a, b)| sampson2(f, a, b) < thr * thr).count() >= corr.len())
        .unwrap_or(fm);
    let mut pair = MatchPair { i, j, correspondences: corr, inlier_f: Some(fm), inlier_e: None };
    if let Some(k) = &packet.intrinsics {
        let fi = &packet.frames[i];
        let fj = &packet.frames[j];
        let la = crate::sfm::lens_from_intrinsics(k, fi.width, fi.height);
        let lb = crate::sfm::lens_from_intrinsics(k, fj.width, fj.height);
        let n1: Vec<V2> = pair.correspondences.iter().map(|c| crate::ba::undistort(&la, pa[c[0] as usize])).collect();
        let n2: Vec<V2> = pair.correspondences.iter().map(|c| crate::ba::undistort(&lb, pb[c[1] as usize])).collect();
        let f = 0.5 * (la[0] + lb[0]);
        if let Some(es) = ransac_epipolar(&n1, &n2, thr / f, seed ^ 0xe, true, 1000) {
            if es.count >= 15 {
                pair.correspondences = pair.correspondences.iter().zip(&es.inliers).filter(|(_, &ok)| ok).map(|(c, _)| *c).collect();
                pair.inlier_e = Some(es.model);
                pair.inlier_f = Some(f_from_e(&es.model, &la, &lb));
            } else {
                return None;
            }
        }
    }
    Some(pair)
}

fn verify_high_sim_fallback(packet: &IngestedPacket, ka: &[Keypoint], kb: &[Keypoint], pa: &[V2], pb: &[V2], rows: &[RowBest], cols: &[RowBest], i: usize, j: usize, seed: u64) -> Option<MatchPair> {
    let mut muts: Vec<(u32, u32, f32)> = vec![];
    for (u, r) in rows.iter().enumerate() {
        let v = r.j as usize;
        if cols[v].j as usize == u && r.s1 >= 0.84 {
            muts.push((u as u32, v as u32, r.s1));
        }
    }
    if muts.len() < 16 {
        return None;
    }
    let (a0, sc0, filt) = dominant_ori_scale(ka, kb, &muts, 32f32.to_radians(), 1.2);
    if filt.len() < 16 {
        return None;
    }
    let d = packet.frames[i].width.max(packet.frames[i].height) as f64;
    let diag = (packet.frames[i].width as f64).hypot(packet.frames[i].height as f64);
    let mut coherent = local_motion_filter(pa, pb, &filt, a0, sc0, diag, 4);
    if coherent.len() < 16 {
        return None;
    }
    coherent.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    let top_n = coherent.len().min(260);
    let pool = &coherent[..top_n];
    let p1: Vec<V2> = pool.iter().map(|c| pa[c.0 as usize]).collect();
    let p2: Vec<V2> = pool.iter().map(|c| pb[c.1 as usize]).collect();
    let thr = (0.0035 * d).max(1.5);
    let thr2 = thr * thr;
    let mut best_f: Option<(M3, usize)> = None;
    for cap in [pool.len().min(60), pool.len()] {
        if cap < 16 {
            continue;
        }
        if let Some(rs) = ransac_epipolar(&p1[..cap], &p2[..cap], thr, seed ^ (cap as u64).wrapping_mul(0x9e37), false, 2500) {
            let cnt = p1.iter().zip(&p2).filter(|(a, b)| sampson2(&rs.model, a, b) < thr2).count();
            if best_f.map_or(true, |b| cnt > b.1) {
                best_f = Some((rs.model, cnt));
            }
        }
    }
    let (fm, _) = best_f?;
    let inl_epi: Vec<(u32, u32, f32)> = coherent
        .iter()
        .copied()
        .filter(|c| sampson2(&fm, &pa[c.0 as usize], &pb[c.1 as usize]) < thr2)
        .collect();
    let mut inl = local_motion_filter(pa, pb, &inl_epi, a0, sc0, diag, 3);
    if inl.len() < 16 {
        return None;
    }
    inl.sort_by(|a, b| a.2.total_cmp(&b.2));
    let med_sim = inl[inl.len() / 2].2;
    if med_sim < 0.87 {
        return None;
    }
    let corr: Vec<[u32; 2]> = inl.iter().map(|c| [c.0, c.1]).collect();
    let c1: Vec<V2> = corr.iter().map(|c| pa[c[0] as usize]).collect();
    let c2: Vec<V2> = corr.iter().map(|c| pb[c[1] as usize]).collect();
    if !spread_ok(&c1, diag) || !spread_ok(&c2, diag) {
        return None;
    }
    finalize_unmasked_pair(packet, i, j, pa, pb, corr, fm, thr, seed ^ 0x22)
}

fn verify_pair_strict(packet: &IngestedPacket, feats: &[FeatureSet], descs: &[Vec<f32>], i: usize, j: usize) -> Option<MatchPair> {
    let masked = packet.has_masks && [i, j].iter().all(|&v| packet.masks.get(v).is_some_and(Option::is_some));
    let (rows, cols) = match_tables(&descs[i], &descs[j]);
    if rows.is_empty() || cols.is_empty() {
        return None;
    }
    let ratio = if masked { 0.84f32 } else { 0.80f32 };
    let r2 = ratio * ratio;
    let nb = cols.len();
    let mut tent: Vec<[u32; 2]> = vec![];
    for (u, r) in rows.iter().enumerate() {
        let v = r.j as usize;
        if cols[v].j as usize != u {
            continue;
        }
        let d1a = (2.0 - 2.0 * r.s1).max(0.0);
        let d2a = (2.0 - 2.0 * r.s2).max(0.0);
        if nb == 1 || d1a < r2 * d2a {
            tent.push([u as u32, v as u32]);
        }
    }
    if tent.len() < 15 {
        return None;
    }
    let ka = &feats[i].keypoints;
    let kb = &feats[j].keypoints;
    let pa: Vec<V2> = ka.iter().map(|k| [k.x as f64, k.y as f64]).collect();
    let pb: Vec<V2> = kb.iter().map(|k| [k.x as f64, k.y as f64]).collect();
    let d = packet.frames[i].width.max(packet.frames[i].height) as f64;
    let thr = (0.005 * d).max(2.0);
    let seed = 0x5eed ^ ((i as u64) << 32) ^ j as u64;
    let t1: Vec<V2> = tent.iter().map(|c| pa[c[0] as usize]).collect();
    let t2: Vec<V2> = tent.iter().map(|c| pb[c[1] as usize]).collect();
    if let Some(k) = packet.intrinsics.as_ref().filter(|_| masked) {
        let (fi, fj) = (&packet.frames[i], &packet.frames[j]);
        let la = crate::sfm::lens_from_intrinsics(k, fi.width, fi.height);
        let lb = crate::sfm::lens_from_intrinsics(k, fj.width, fj.height);
        let n1: Vec<_> = t1.iter().map(|p| crate::ba::undistort(&la, *p)).collect();
        let n2: Vec<_> = t2.iter().map(|p| crate::ba::undistort(&lb, *p)).collect();
        let es = ransac_epipolar(&n1, &n2, 1.5 / la[0].max(lb[0]), seed, true, 2500)?;
        if es.count < 15 {
            return None;
        }
        let correspondences = tent.into_iter().zip(es.inliers).filter_map(|(c, ok)| ok.then_some(c)).collect();
        return Some(MatchPair { i, j, correspondences, inlier_f: Some(f_from_e(&es.model, &la, &lb)), inlier_e: Some(es.model) });
    }
    let rs = ransac_epipolar(&t1, &t2, thr, seed, false, 2000)?;
    if rs.count < 15 {
        return None;
    }
    let corr: Vec<[u32; 2]> = tent.iter().zip(&rs.inliers).filter(|(_, &ok)| ok).map(|(c, _)| *c).collect();
    if !masked && corr.len() < 22 {
        let cands: Vec<(u32, u32, f32)> = corr.iter().map(|c| (c[0], c[1], 1.0)).collect();
        let (_, _, ori_ok) = dominant_ori_scale(ka, kb, &cands, 40f32.to_radians(), 1.5);
        let tight = corr.iter().filter(|c| sampson2(&rs.model, &pa[c[0] as usize], &pb[c[1] as usize]) < 0.25 * thr * thr).count();
        if ori_ok.len() * 2 < corr.len() || tight < 10 {
            return None;
        }
    }
    finalize_unmasked_pair(packet, i, j, &pa, &pb, corr, rs.model, thr, seed)
}

fn verify_pair_fallback(packet: &IngestedPacket, feats: &[FeatureSet], descs: &[Vec<f32>], i: usize, j: usize) -> Option<MatchPair> {
    let masked = packet.has_masks && [i, j].iter().all(|&v| packet.masks.get(v).is_some_and(Option::is_some));
    if masked {
        return None;
    }
    let (rows, cols) = match_tables(&descs[i], &descs[j]);
    if rows.is_empty() || cols.is_empty() {
        return None;
    }
    let ka = &feats[i].keypoints;
    let kb = &feats[j].keypoints;
    let pa: Vec<V2> = ka.iter().map(|k| [k.x as f64, k.y as f64]).collect();
    let pb: Vec<V2> = kb.iter().map(|k| [k.x as f64, k.y as f64]).collect();
    let seed = 0x5eed ^ ((i as u64) << 32) ^ j as u64;
    verify_high_sim_fallback(packet, ka, kb, &pa, &pb, &rows, &cols, i, j, seed)
}

fn component_ids(n: usize, matches: &[MatchPair]) -> (Vec<usize>, Vec<usize>) {
    let mut parent: Vec<usize> = (0..n).collect();
    let mut deg = vec![0usize; n];
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for m in matches {
        if m.i < n && m.j < n {
            deg[m.i] += 1;
            deg[m.j] += 1;
            let a = find(&mut parent, m.i);
            let b = find(&mut parent, m.j);
            if a != b {
                parent[b] = a;
            }
        }
    }
    let comp = (0..n).map(|i| find(&mut parent, i)).collect();
    (comp, deg)
}

pub fn match_features(packet: &IngestedPacket, feats: &[FeatureSet]) -> Vec<MatchPair> {
    let n = feats.len();
    let descs: Vec<Vec<f32>> = feats.par_iter().map(|f| flat(&f.keypoints, usize::MAX)).collect();
    let previews: Vec<Vec<f32>> = if n > 40 { feats.par_iter().map(|f| flat(&f.keypoints, 500)).collect() } else { Vec::new() };
    let pairs = select_pairs(packet, n, &previews);
    let mut out: Vec<MatchPair> = pairs.par_iter().filter_map(|&(i, j)| verify_pair_strict(packet, feats, &descs, i, j)).collect();
    if !packet.has_masks && n >= 2 {
        let mut verified = std::collections::HashSet::with_capacity(out.len());
        let mut take_edges: HashMap<(Option<&str>, Option<&str>), usize> = HashMap::new();
        for m in &out {
            verified.insert((m.i, m.j));
            let ta = packet.frames.get(m.i).and_then(|f| f.take.as_deref());
            let tb = packet.frames.get(m.j).and_then(|f| f.take.as_deref());
            if ta != tb {
                let key = if ta <= tb { (ta, tb) } else { (tb, ta) };
                *take_edges.entry(key).or_default() += 1;
            }
        }
        let (comp, deg) = component_ids(n, &out);
        let fallback_pairs: Vec<(usize, usize)> = pairs
            .iter()
            .copied()
            .filter(|&(i, j)| {
                if verified.contains(&(i, j)) {
                    return false;
                }
                if comp[i] != comp[j] || deg[i] < 3 || deg[j] < 3 {
                    return true;
                }
                let ta = packet.frames.get(i).and_then(|f| f.take.as_deref());
                let tb = packet.frames.get(j).and_then(|f| f.take.as_deref());
                if ta != tb {
                    let key = if ta <= tb { (ta, tb) } else { (tb, ta) };
                    return take_edges.get(&key).copied().unwrap_or(0) < 3;
                }
                false
            })
            .collect();
        if !fallback_pairs.is_empty() {
            let extra: Vec<MatchPair> = fallback_pairs.par_iter().filter_map(|&(i, j)| verify_pair_fallback(packet, feats, &descs, i, j)).collect();
            out.extend(extra);
        }
    }
    out.sort_by_key(|m| (m.i, m.j));
    out
}

pub fn extract_and_match(packet: &IngestedPacket) -> Result<(Vec<FeatureSet>, Vec<MatchPair>), String> {
    let n = packet.frames.len();
    if n == 0 {
        return Err("features: no frames".into());
    }
    let cap = cap_for(n);
    let extracted: Vec<Result<(Vec<Keypoint>, Vec<[u8; 3]>), String>> = (0..n).into_par_iter().map(|i| extract_frame(packet, i, cap)).collect();
    let mut feats = Vec::with_capacity(n);
    let mut failures = vec![];
    for (i, r) in extracted.into_iter().enumerate() {
        match r {
            Ok((kps, rgb)) => {
                remember_samples(&packet.frames[i].path, FrameSamples { xy: kps.iter().map(|k| [k.x, k.y]).collect(), rgb });
                feats.push(FeatureSet { frame_idx: i, keypoints: kps });
            }
            Err(e) => {
                failures.push(format!("{}: {e}", packet.frames[i].id));
                feats.push(FeatureSet { frame_idx: i, keypoints: vec![] });
            }
        }
    }
    if failures.len() == n {
        return Err(format!("features: no frame could be read ({})", failures.join("; ")));
    }
    let matches = match_features(packet, &feats);
    if matches.is_empty() {
        return Err("features: no image pair passed geometric verification".into());
    }
    Ok((feats, matches))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_cdfs_ignore_the_background_and_fill_empty_tiles() {
        let mask = MaskImage { width: 8, height: 4, foreground: (0..32).map(|i| u8::from(i % 8 == 3)).collect() };
        let image = |bg| Gray { w: 16, h: 8, v: (0..128).map(|i| if (6..8).contains(&(i % 16)) { 0.4 + 0.01 * (i / 16) as f32 } else { bg }).collect() };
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
