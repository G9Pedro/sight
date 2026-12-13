use crate::auto_types::{FeatureSet, IngestedPacket, Keypoint, MaskImage, MatchPair};
use crate::sfm::{ransac_epipolar, sampson2, M3, V2};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

const SCALES: usize = 3;
const SIGMA0: f32 = 1.6;
const CONTRAST: f32 = 0.008;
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
    static GCACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Gray>>>> = OnceLock::new();
    GCACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn cached_or_load_gray(path: &Path) -> Option<Arc<Gray>> {
    if let Some(g) = gray_cache().lock().ok().and_then(|m| m.get(path).cloned()) {
        return Some(g);
    }
    if !path.exists() {
        return None;
    }
    let (_, g) = load_gray(path).ok()?;
    let a = Arc::new(g);
    if let Ok(mut m) = gray_cache().lock() {
        m.insert(path.to_path_buf(), a.clone());
    }
    Some(a)
}

#[inline]
pub(crate) fn sample_bicubic_grad(g: &Gray, x: f64, y: f64) -> Option<(f64, f64, f64)> {
    if !(x >= 2.0 && y >= 2.0 && x <= (g.w as f64 - 3.0) && y <= (g.h as f64 - 3.0)) {
        return None;
    }
    let ix = x.floor() as isize;
    let iy = y.floor() as isize;
    let tx = x - ix as f64;
    let ty = y - iy as f64;
    let catmull = |t: f64| -> ([f64; 4], [f64; 4]) {
        let t2 = t * t;
        let t3 = t2 * t;
        (
            [
                0.5 * (-t + 2.0 * t2 - t3),
                0.5 * (2.0 - 5.0 * t2 + 3.0 * t3),
                0.5 * (t + 4.0 * t2 - 3.0 * t3),
                0.5 * (-t2 + t3),
            ],
            [
                0.5 * (-1.0 + 4.0 * t - 3.0 * t2),
                0.5 * (-10.0 * t + 9.0 * t2),
                0.5 * (1.0 + 8.0 * t - 9.0 * t2),
                0.5 * (-2.0 * t + 3.0 * t2),
            ],
        )
    };
    let (wx, dwx) = catmull(tx);
    let (wy, dwy) = catmull(ty);
    let w = g.w;
    let mut val = 0.0;
    let mut gx = 0.0;
    let mut gy = 0.0;
    for j in 0..4isize {
        let row = ((iy + j - 1) as usize) * w;
        let x0 = (ix - 1) as usize;
        let p0 = g.v[row + x0] as f64;
        let p1 = g.v[row + x0 + 1] as f64;
        let p2 = g.v[row + x0 + 2] as f64;
        let p3 = g.v[row + x0 + 3] as f64;
        let rv = wx[0] * p0 + wx[1] * p1 + wx[2] * p2 + wx[3] * p3;
        let rdx = dwx[0] * p0 + dwx[1] * p1 + dwx[2] * p2 + dwx[3] * p3;
        let ju = j as usize;
        val += wy[ju] * rv;
        gx += wy[ju] * rdx;
        gy += dwy[ju] * rv;
    }
    Some((val, gx, gy))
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
    fn at(&self, x: isize, y: isize) -> f32 {
        let x = x.clamp(0, self.w as isize - 1) as usize;
        let y = y.clamp(0, self.h as isize - 1) as usize;
        self.v[y * self.w + x]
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
    masked_clahe_roi(g, tiles, clip, mask, 0, 0, g.w, g.h)
}

fn masked_clahe_roi(
    g: &Gray,
    tiles: usize,
    clip: f32,
    mask: Option<&MaskImage>,
    ox: usize,
    oy: usize,
    full_w: usize,
    full_h: usize,
) -> Gray {
    let (w, h) = (g.w, g.h);
    let tx = tiles.max(1);
    let ty = ((tiles as f32 * h as f32 / w.max(1) as f32).round() as usize).max(1);
    let tw = (w as f32 / tx as f32).max(1.0);
    let th = (h as f32 / ty as f32).max(1.0);
    let mut maps = vec![[0f32; 256]; tx * ty];
    let mut global = [0.0; 256];
    let mut empty = Vec::new();
    let fw = full_w.max(1);
    let fh = full_h.max(1);
    for j in 0..ty {
        for i in 0..tx {
            let x0 = (i as f32 * tw) as usize;
            let x1 = (((i + 1) as f32 * tw) as usize).min(w);
            let y0 = (j as f32 * th) as usize;
            let y1 = (((j + 1) as f32 * th) as usize).min(h);
            let mut hist = [0f32; 256];
            let mut count = 0f32;
            for y in y0..y1 {
                let fy = oy + y;
                for x in x0..x1 {
                    if let Some(m) = mask {
                        let fx = ox + x;
                        if !m.is_foreground((fx * m.width as usize / fw) as i64, (fy * m.height as usize / fh) as i64) {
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
            let b = (g.v[y * w + x].clamp(0.0, 1.0) * 255.0) as usize;
            let top = maps[j0 * tx + i0][b] * (1.0 - ax) + maps[j0 * tx + i1][b] * ax;
            let bot = maps[j1 * tx + i0][b] * (1.0 - ax) + maps[j1 * tx + i1][b] * ax;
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
    let ru = r as usize;
    let kc = k[ru];
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        let row = &g.v[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = kc * row[x];
            if x >= ru && x + ru < w {
                for d in 1..=ru {
                    acc += k[ru - d] * (row[x - d] + row[x + d]);
                }
            } else {
                for d in 1..=ru {
                    let xl = (x as isize - d as isize).max(0) as usize;
                    let xr = (x + d).min(w - 1);
                    acc += k[ru - d] * (row[xl] + row[xr]);
                }
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        let o = &mut out[y * w..(y + 1) * w];
        for (i, kv) in k.iter().enumerate() {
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
        for x in 0..w {
            v[y * w + x] = g.v[(2 * y).min(g.h - 1) * g.w + (2 * x).min(g.w - 1)];
        }
    }
    Gray { w, h, v }
}

fn upsample(g: &Gray) -> Gray {
    let (gw, gh) = (g.w, g.h);
    let w = gw * 2;
    let h = gh * 2;
    let mut tmp = vec![0f32; w * gh];
    for y in 0..gh {
        let src = &g.v[y * gw..(y + 1) * gw];
        let dst = &mut tmp[y * w..(y + 1) * w];
        for x in 0..gw {
            let p1 = src[x];
            dst[2 * x] = p1;
            let p0 = src[x.saturating_sub(1)];
            let p2 = src[(x + 1).min(gw - 1)];
            let p3 = src[(x + 2).min(gw - 1)];
            dst[2 * x + 1] = -0.0625 * (p0 + p3) + 0.5625 * (p1 + p2);
        }
    }
    let mut v = vec![0f32; w * h];
    for y in 0..gh {
        let r0 = &tmp[y.saturating_sub(1) * w..(y.saturating_sub(1) + 1) * w];
        let r1 = &tmp[y * w..(y + 1) * w];
        let r2 = &tmp[(y + 1).min(gh - 1) * w..((y + 1).min(gh - 1) + 1) * w];
        let r3 = &tmp[(y + 2).min(gh - 1) * w..((y + 2).min(gh - 1) + 1) * w];
        v[(2 * y) * w..(2 * y + 1) * w].copy_from_slice(r1);
        let odd = &mut v[(2 * y + 1) * w..(2 * y + 2) * w];
        for x in 0..w {
            odd[x] = -0.0625 * (r0[x] + r3[x]) + 0.5625 * (r1[x] + r2[x]);
        }
    }
    Gray { w, h, v }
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
            .map(|k| Gray { w: gauss[k].w, h: gauss[k].h, v: gauss[k + 1].v.iter().zip(&gauss[k].v).map(|(a, b)| a - b).collect() })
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
    let mut off = [0f32; 3];
    let mut grad = [0f32; 3];
    let mut val = 0f32;
    let mut hxy = (0f32, 0f32, 0f32);
    let mut converged = false;
    for _ in 0..6 {
        let at = |s: isize, x: isize, y: isize| d[s as usize].v[(y * w + x) as usize];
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
        let hm = [dxx as f64, dxy as f64, dxs as f64, dxy as f64, dyy as f64, dys as f64, dxs as f64, dys as f64, dss as f64];
        let det = crate::sfm::det3(&hm);
        if det.abs() < 1e-18 {
            return None;
        }
        let inv = inv3(&hm, det);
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
            converged = true;
            break;
        }
        x += off[0].round() as isize;
        y += off[1].round() as isize;
        s += off[2].round() as isize;
        if s < 1 || s > SCALES as isize || x < 5 || y < 5 || x >= w - 5 || y >= h - 5 {
            return None;
        }
    }
    if !converged {
        return None;
    }
    let contrast = val + 0.5 * (grad[0] * off[0] + grad[1] * off[1] + grad[2] * off[2]);
    if contrast.abs() < threshold {
        return None;
    }
    let tr = hxy.0 + hxy.1;
    let det = hxy.0 * hxy.1 - hxy.2 * hxy.2;
    if det <= 0.0 || tr * tr * EDGE_R >= (EDGE_R + 1.0) * (EDGE_R + 1.0) * det {
        return None;
    }
    let ss = s as f32 + off[2];
    Some(Cand { o, s: s as usize, x: x as f32 + off[0], y: y as f32 + off[1], sigma_oct: SIGMA0 * 2f32.powf(ss / SCALES as f32), response: contrast.abs(), harris: false })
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

fn harris_laplace(oct: &Octave, o: usize, out: &mut Vec<Cand>) {
    let (w, h) = (oct.gauss[0].w, oct.gauss[0].h);
    let border = 6usize;
    if w <= 2 * border || h <= 2 * border {
        return;
    }
    for s in 1..=SCALES {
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
                let (mut ix, mut iy) = (x as isize, y as isize);
                let (mut ox, mut oy) = (0.0f32, 0.0f32);
                for _ in 0..3 {
                    let ci = (iy * w as isize + ix) as usize;
                    let rc = resp[ci];
                    let rx = |dx: isize, dy: isize| resp[(ci as isize + dy * w as isize + dx) as usize];
                    let gx = 0.5 * (rx(1, 0) - rx(-1, 0));
                    let gy = 0.5 * (rx(0, 1) - rx(0, -1));
                    let hxx = rx(1, 0) + rx(-1, 0) - 2.0 * rc;
                    let hyy = rx(0, 1) + rx(0, -1) - 2.0 * rc;
                    let hxy = 0.25 * (rx(1, 1) - rx(-1, 1) - rx(1, -1) + rx(-1, -1));
                    let det = hxx * hyy - hxy * hxy;
                    if det.abs() <= 1e-20 || hxx >= 0.0 || hyy >= 0.0 {
                        ox = 0.0;
                        oy = 0.0;
                        break;
                    }
                    let nx = -(hyy * gx - hxy * gy) / det;
                    let ny = -(hxx * gy - hxy * gx) / det;
                    if !nx.is_finite() || !ny.is_finite() || nx.abs() > 0.75 || ny.abs() > 0.75 {
                        ox = 0.0;
                        oy = 0.0;
                        break;
                    }
                    ox = nx;
                    oy = ny;
                    if ox.abs() < 0.5 && oy.abs() < 0.5 {
                        break;
                    }
                    let tx = ix + ox.round() as isize;
                    let ty = iy + oy.round() as isize;
                    if tx < border as isize || ty < border as isize || tx >= w as isize - border as isize || ty >= h as isize - border as isize {
                        break;
                    }
                    ix = tx;
                    iy = ty;
                }
                let ld = dm[i].abs();
                let lc = dc[i].abs();
                let lp = dp[i].abs();
                let ds_den = ld - 2.0 * lc + lp;
                let ds = if ds_den.abs() > 1e-12 { (0.5 * (ld - lp) / ds_den).clamp(-0.5, 0.5) } else { 0.0 };
                let sigma_ref = SIGMA0 * 2f32.powf((s as f32 + ds) / SCALES as f32);
                out.push(Cand { o, s, x: ix as f32 + ox, y: iy as f32 + oy, sigma_oct: sigma_ref, response: r / maxr, harris: true });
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
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let (px, py) = (cx + dx, cy + dy);
            if px < 1 || py < 1 || px >= g.w as isize - 1 || py >= g.h as isize - 1 {
                continue;
            }
            let gx = g.at(px + 1, py) - g.at(px - 1, py);
            let gy = g.at(px, py + 1) - g.at(px, py - 1);
            let mag = (gx * gx + gy * gy).sqrt();
            let wgt = (-((dx * dx + dy * dy) as f32) / (2.0 * sw * sw)).exp();
            let ang = gy.atan2(gx);
            let b = ((ang + std::f32::consts::PI) / (2.0 * std::f32::consts::PI) * BINS as f32).floor() as isize;
            hist[b.rem_euclid(BINS as isize) as usize] += wgt * mag;
        }
    }
    for _ in 0..2 {
        let h0 = hist;
        for i in 0..BINS {
            hist[i] = (h0[(i + BINS - 2) % BINS] + h0[(i + 2) % BINS]) / 16.0 + 4.0 * (h0[(i + BINS - 1) % BINS] + h0[(i + 1) % BINS]) / 16.0 + 6.0 * h0[i] / 16.0;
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
    let rad = ((hw * std::f32::consts::SQRT_2 * (D as f32 + 1.0) * 0.5).round() as isize).min(((g.w * g.w + g.h * g.h) as f32).sqrt() as isize);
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
    }
    d
}

pub fn load_gray(path: &Path) -> Result<(crate::image::Img, Gray), String> {
    let img = crate::image::load(&path.to_string_lossy())?;
    let v = img.px.chunks_exact(3).map(|c| (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.0).collect();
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

fn mask_roi(mask: &MaskImage, gw: usize, gh: usize, pad: usize) -> Option<(usize, usize, usize, usize)> {
    let (mw, mh) = (mask.width as usize, mask.height as usize);
    if mw == 0 || mh == 0 || gw == 0 || gh == 0 {
        return None;
    }
    let (mut mx0, mut my0, mut mx1, mut my1) = (mw, mh, 0usize, 0usize);
    for y in 0..mh {
        let row = &mask.foreground[y * mw..(y + 1) * mw];
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                mx0 = mx0.min(x);
                my0 = my0.min(y);
                mx1 = mx1.max(x);
                my1 = my1.max(y);
            }
        }
    }
    if mx0 > mx1 || my0 > my1 {
        return None;
    }
    let x0 = (mx0 * gw / mw).saturating_sub(pad);
    let y0 = (my0 * gh / mh).saturating_sub(pad);
    let x1 = (((mx1 + 1) * gw + mw - 1) / mw + pad).min(gw);
    let y1 = (((my1 + 1) * gh + mh - 1) / mh + pad).min(gh);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some((x0, y0, x1, y1))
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

pub fn detect(gray: &Gray, mask: Option<&MaskImage>, cap: usize) -> Vec<Keypoint> {
    if gray.w < 16 || gray.h < 16 {
        return vec![];
    }
    let up = gray.w.max(gray.h) <= 1000;
    let pad = if up { 24 } else { 40 };
    let (ox, oy, roi_owned): (usize, usize, Option<Gray>) = match mask {
        Some(m) => {
            let Some((x0, y0, x1, y1)) = mask_roi(m, gray.w, gray.h, pad) else {
                return vec![];
            };
            let rw = x1 - x0;
            let rh = y1 - y0;
            if rw >= 24 && rh >= 24 && rw * rh * 4 < gray.w * gray.h * 3 {
                (x0, y0, Some(crop_gray(gray, x0, y0, x1, y1)))
            } else {
                (0, 0, None)
            }
        }
        None => (0, 0, None),
    };
    let work = roi_owned.as_ref().unwrap_or(gray);
    let tiles = if roi_owned.is_some() {
        ((8.0 * work.w as f32 / gray.w.max(1) as f32).round() as usize).clamp(3, 8)
    } else {
        8
    };
    let eq = masked_clahe_roi(work, tiles, 2.5, mask, ox, oy, gray.w, gray.h);
    let (base, init_sigma, coord_scale) = if up { (upsample(&eq), 1.0f32, 0.5f32) } else { (eq, 0.5f32, 1.0f32) };
    let base = blur(&base, (SIGMA0 * SIGMA0 - init_sigma * init_sigma).max(0.01).sqrt());
    let octaves = build_pyramid(&base, 24);
    let mut cands: Vec<Cand> = octaves
        .par_iter()
        .enumerate()
        .flat_map_iter(|(o, oct)| {
            let mut dog = vec![];
            let thr = if mask.is_some() {
                0.004
            } else if o == 0 {
                0.0072
            } else {
                CONTRAST
            };
            dog_extrema(oct, o, thr, &mut dog);
            let mut har = vec![];
            harris_laplace(oct, o, &mut har);
            dog.into_iter().chain(har)
        })
        .collect();
    let to_img = |c: &Cand| -> (f32, f32, f32) {
        let k = 2f32.powi(c.o as i32) * coord_scale;
        (ox as f32 + c.x * k, oy as f32 + c.y * k, c.sigma_oct * k)
    };
    if let Some(m) = mask {
        cands.retain(|c| {
            let (x, y, s) = to_img(c);
            if !c.harris && c.response < CONTRAST {
                return m.is_foreground((x * m.width as f32 / gray.w as f32) as i64, (y * m.height as f32 / gray.h as f32) as i64);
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
        scored.push((p, k));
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
                .map(move |a| Keypoint { x, y, scale: s, angle: a, response: resp, descriptor: descriptor(g, c.x, c.y, c.sigma_oct, a) })
                .collect::<Vec<_>>()
        })
        .collect();
    kps.retain(|k| k.x >= 0.0 && k.y >= 0.0 && k.x <= (gray.w - 1) as f32 && k.y <= (gray.h - 1) as f32 && k.descriptor.iter().any(|v| *v > 0.0));
    kps.truncate(cap);
    kps
}

fn extract_frame(packet: &IngestedPacket, idx: usize, cap: usize) -> Result<(Vec<Keypoint>, Vec<[u8; 3]>), String> {
    let frame = &packet.frames[idx];
    let (img, gray) = load_gray(&frame.path)?;
    let mask = packet.masks.get(idx).and_then(|m| m.as_ref());
    let kps = detect(&gray, mask, cap);
    let rgb = kps.iter().map(|k| img.sample(k.x as f64, k.y as f64)).collect();
    if mask.is_none() {
        if let Ok(mut m) = gray_cache().lock() {
            m.insert(frame.path.clone(), Arc::new(gray));
        }
    }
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
fn update(rows: &mut [RowBest], cols: &mut [(f32, u32)], i: usize, j: usize, s: f32) {
    let r = &mut rows[i];
    if s > r.s1 {
        r.s2 = r.s1;
        r.s1 = s;
        r.j = j as u32;
    } else if s > r.s2 {
        r.s2 = s;
    }
    if s > cols[j].0 {
        cols[j] = (s, i as u32);
    }
}

fn match_scalar(a: &[f32], na: usize, b: &[f32], nb: usize, rows: &mut [RowBest], cols: &mut [(f32, u32)]) {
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
unsafe fn match_avx2(a: &[f32], na: usize, b: &[f32], nb: usize, rows: &mut [RowBest], cols: &mut [(f32, u32)]) {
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

fn match_tables(a: &[f32], b: &[f32]) -> (Vec<RowBest>, Vec<(f32, u32)>) {
    let na = a.len() / 128;
    let nb = b.len() / 128;
    if na == 0 || nb == 0 {
        return (vec![], vec![]);
    }
    let mut rows = vec![RowBest { s1: -2.0, s2: -2.0, j: 0 }; na];
    let mut cols = vec![(-2.0f32, 0u32); nb];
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
        if cols[j].1 as usize != i {
            continue;
        }
        let d1 = (2.0 - 2.0 * r.s1).max(0.0);
        let d2 = (2.0 - 2.0 * r.s2).max(0.0);
        if nb == 1 || d1 < r2 * d2 {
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

fn select_pairs(n: usize, previews: &[Vec<f32>]) -> Vec<(usize, usize)> {
    let mut set: std::collections::BTreeSet<(usize, usize)> = std::collections::BTreeSet::new();
    let all: Vec<(usize, usize)> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect();
    if n <= 40 {
        return all;
    }
    let counts: Vec<usize> = all.par_iter().map(|&(i, j)| mutual_ratio_matches(&previews[i], &previews[j], 0.8).len()).collect();
    let mut per = vec![Vec::new(); n];
    for ((i, j), count) in all.into_iter().zip(counts) {
        if j - i <= 8 {
            set.insert((i, j));
        }
        per[i].push((count, j));
        per[j].push((count, i));
    }
    for (i, v) in per.iter_mut().enumerate() {
        v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(_, j) in v.iter().take(14) {
            set.insert((i.min(j), i.max(j)));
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

fn verify_high_sim_fallback(packet: &IngestedPacket, ka: &[Keypoint], kb: &[Keypoint], pa: &[V2], pb: &[V2], rows: &[RowBest], cols: &[(f32, u32)], i: usize, j: usize, seed: u64) -> Option<MatchPair> {
    let mut muts: Vec<(u32, u32, f32)> = vec![];
    for (u, r) in rows.iter().enumerate() {
        let v = r.j as usize;
        if cols[v].1 as usize == u && r.s1 >= 0.85 {
            muts.push((u as u32, v as u32, r.s1));
        }
    }
    if muts.len() < 16 {
        return None;
    }
    let (a0, sc0, filt) = dominant_ori_scale(ka, kb, &muts, 30f32.to_radians(), 1.1);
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
    let top_n = coherent.len().min(240);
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
    if med_sim < 0.88 {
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
    let ratio = if masked { 0.84f32 } else { 0.8f32 };
    let r2 = ratio * ratio;
    let nb = cols.len();
    let mut tent: Vec<[u32; 2]> = vec![];
    for (u, r) in rows.iter().enumerate() {
        let v = r.j as usize;
        if cols[v].1 as usize != u {
            continue;
        }
        let d1 = (2.0 - 2.0 * r.s1).max(0.0);
        let d2 = (2.0 - 2.0 * r.s2).max(0.0);
        if nb == 1 || d1 < r2 * d2 {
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
    let pairs = select_pairs(n, &previews);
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
