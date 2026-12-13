use crate::auto_types::{FeatureSet, IngestedPacket, Keypoint, MaskImage, MatchPair};
use crate::ba::prof;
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
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { blur_avx2(g, sigma) };
        }
    }
    blur_impl(g, sigma)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blur_avx2(g: &Gray, sigma: f32) -> Gray {
    blur_impl(g, sigma)
}

#[inline(always)]
fn axpy(out: &mut [f32], src: &[f32], k: f32) {
    for (o, s) in out.iter_mut().zip(src) {
        *o += k * *s;
    }
}

// Separable Gaussian. Every output pixel sums its taps in kernel order, so the result does not depend on
// the vector width; the tap-outer loops are what let the compiler vectorise them.
#[inline(always)]
fn blur_impl(g: &Gray, sigma: f32) -> Gray {
    let r = (3.0 * sigma).ceil().max(1.0) as isize;
    let mut k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = k.iter().sum();
    for v in k.iter_mut() {
        *v /= s;
    }
    let (w, h) = (g.w, g.h);
    let ru = r as usize;
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        let row = &g.v[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        let (lo, hi) = if w > 2 * ru { (ru, w - ru) } else { (w, w) };
        for (i, kv) in k.iter().enumerate() {
            axpy(&mut out[lo..hi], &row[i..i + hi - lo], *kv);
        }
        for x in (0..lo).chain(hi..w) {
            let mut acc = 0f32;
            for (i, kv) in k.iter().enumerate() {
                let xx = (x as isize + i as isize - r).clamp(0, w as isize - 1) as usize;
                acc += kv * row[xx];
            }
            out[x] = acc;
        }
    }
    const STRIP: usize = 512;
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        let o = &mut out[y * w..(y + 1) * w];
        for x0 in (0..w).step_by(STRIP) {
            let x1 = (x0 + STRIP).min(w);
            for (i, kv) in k.iter().enumerate() {
                let yy = (y as isize + i as isize - r).clamp(0, h as isize - 1) as usize;
                axpy(&mut o[x0..x1], &tmp[yy * w + x0..yy * w + x1], *kv);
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
    let w = g.w * 2;
    let h = g.h * 2;
    let mut v = vec![0f32; w * h];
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
    for _ in 0..5 {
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
                out.push(Cand { o, s, x: x as f32 + ox, y: y as f32 + oy, sigma_oct: sigma, response: r / maxr, harris: true });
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

pub fn detect(gray: &Gray, mask: Option<&MaskImage>, cap: usize) -> Vec<Keypoint> {
    let t0 = std::time::Instant::now();
    let eq = masked_clahe(gray, 8, 2.5, mask);
    prof::add("extract.clahe(sum threads)", t0);
    let t0 = std::time::Instant::now();
    let up = gray.w.max(gray.h) <= 1000;
    let (base, init_sigma, coord_scale) = if up { (upsample(&eq), 1.0f32, 0.5f32) } else { (eq, 0.5f32, 1.0f32) };
    let base = blur(&base, (SIGMA0 * SIGMA0 - init_sigma * init_sigma).max(0.01).sqrt());
    let octaves = build_pyramid(&base, 24);
    prof::add("extract.pyramid(sum threads)", t0);
    let t0 = std::time::Instant::now();
    let mut cands: Vec<Cand> = octaves
        .par_iter()
        .enumerate()
        .flat_map_iter(|(o, oct)| {
            let mut dog = vec![];
            dog_extrema(oct, o, if mask.is_some() { 0.004 } else { CONTRAST }, &mut dog);
            let mut har = vec![];
            harris_laplace(oct, o, &mut har);
            dog.into_iter().chain(har)
        })
        .collect();
    prof::add("extract.detect(sum threads)", t0);
    let t0 = std::time::Instant::now();
    let to_img = |c: &Cand| -> (f32, f32, f32) {
        let k = 2f32.powi(c.o as i32) * coord_scale;
        (c.x * k, c.y * k, c.sigma_oct * k)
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
    prof::add("extract.select(sum threads)", t0);
    let t0 = std::time::Instant::now();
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
    prof::add("extract.describe(sum threads)", t0);
    kps
}

fn extract_frame(packet: &IngestedPacket, idx: usize, cap: usize) -> Result<(Vec<Keypoint>, Vec<[u8; 3]>), String> {
    let frame = &packet.frames[idx];
    let t0 = std::time::Instant::now();
    let (img, gray) = load_gray(&frame.path)?;
    prof::add("extract.decode(sum threads)", t0);
    let mask = packet.masks.get(idx).and_then(|m| m.as_ref());
    let kps = detect(&gray, mask, cap);
    let rgb = kps.iter().map(|k| img.sample(k.x as f64, k.y as f64)).collect();
    Ok((kps, rgb))
}

struct ProfGuard(&'static str, std::time::Instant);

impl Drop for ProfGuard {
    fn drop(&mut self) {
        prof::add(self.0, self.1);
    }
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

// Queries go four at a time against one target, as before, but in tiles: a 32-target tile stays in L1 while a
// 256-query block stays in L2. Every row still meets its targets in ascending order and every column its
// queries in ascending order, so ties resolve exactly as in the untiled loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn match_avx2(a: &[f32], na: usize, b: &[f32], nb: usize, rows: &mut [RowBest], cols: &mut [(f32, u32)]) {
    use std::arch::x86_64::*;
    const QUERY_BLOCK: usize = 256;
    const TARGET_TILE: usize = 32;
    let blocks = na / 4;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    for b0 in (0..blocks).step_by(QUERY_BLOCK / 4) {
        let b1 = (b0 + QUERY_BLOCK / 4).min(blocks);
        for j0 in (0..nb).step_by(TARGET_TILE) {
            let j1 = (j0 + TARGET_TILE).min(nb);
            for bi in b0..b1 {
                let i0 = bi * 4;
                let q0 = pa.add(i0 * 128);
                let q1 = pa.add((i0 + 1) * 128);
                let q2 = pa.add((i0 + 2) * 128);
                let q3 = pa.add((i0 + 3) * 128);
                for j in j0..j1 {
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

pub fn mutual_ratio_matches(a: &[f32], b: &[f32], ratio: f32) -> Vec<[u32; 2]> {
    let na = a.len() / 128;
    let nb = b.len() / 128;
    if na == 0 || nb == 0 {
        return vec![];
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

fn eprintln_pairs(n: usize, pairs: usize) {
    if std::env::var_os("SIGHT_PROFILE").is_some() {
        eprintln!("[prof] features {pairs} pairs selected of {} possible", n * n.saturating_sub(1) / 2);
    }
}

fn verify_pair(packet: &IngestedPacket, feats: &[FeatureSet], descs: &[Vec<f32>], i: usize, j: usize) -> Option<MatchPair> {
    let masked = packet.has_masks && [i, j].iter().all(|&v| packet.masks.get(v).is_some_and(Option::is_some));
    let t0 = std::time::Instant::now();
    let tent = mutual_ratio_matches(&descs[i], &descs[j], if masked { 0.84 } else { 0.8 });
    prof::add("match.descriptor(sum threads)", t0);
    let _g = ProfGuard("match.ransac(sum threads)", std::time::Instant::now());
    if tent.len() < 15 {
        return None;
    }
    let ka = &feats[i].keypoints;
    let kb = &feats[j].keypoints;
    let pa: Vec<V2> = ka.iter().map(|k| [k.x as f64, k.y as f64]).collect();
    let pb: Vec<V2> = kb.iter().map(|k| [k.x as f64, k.y as f64]).collect();
    let d = packet.frames[i].width.max(packet.frames[i].height) as f64;
    let thr = (0.005 * d).max(2.0);
    let t1: Vec<V2> = tent.iter().map(|c| pa[c[0] as usize]).collect();
    let t2: Vec<V2> = tent.iter().map(|c| pb[c[1] as usize]).collect();
    let seed = 0x5eed ^ ((i as u64) << 32) ^ j as u64;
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
    let mut corr: Vec<[u32; 2]> = tent.iter().zip(&rs.inliers).filter(|(_, &ok)| ok).map(|(c, _)| *c).collect();
    corr.sort_unstable();
    if corr.len() < 15 {
        return None;
    }
    let c1: Vec<V2> = corr.iter().map(|c| pa[c[0] as usize]).collect();
    let c2: Vec<V2> = corr.iter().map(|c| pb[c[1] as usize]).collect();
    let fm = crate::sfm::eight_point(&c1, &c2, false).filter(|f| {
        let good = c1.iter().zip(&c2).filter(|(a, b)| sampson2(f, a, b) < thr * thr).count();
        good >= rs.count
    });
    let fm = fm.unwrap_or(rs.model);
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

pub fn match_features(packet: &IngestedPacket, feats: &[FeatureSet]) -> Vec<MatchPair> {
    let n = feats.len();
    let descs: Vec<Vec<f32>> = feats.par_iter().map(|f| flat(&f.keypoints, usize::MAX)).collect();
    let previews: Vec<Vec<f32>> = if n > 40 { feats.par_iter().map(|f| flat(&f.keypoints, 500)).collect() } else { Vec::new() };
    let pairs = prof::time("match.select_pairs", || select_pairs(n, &previews));
    eprintln_pairs(n, pairs.len());
    let t0 = std::time::Instant::now();
    let mut out: Vec<MatchPair> = pairs.par_iter().filter_map(|&(i, j)| verify_pair(packet, feats, &descs, i, j)).collect();
    prof::add("match.verify_pairs", t0);
    out.sort_by_key(|m| (m.i, m.j));
    out
}

pub fn extract_and_match(packet: &IngestedPacket) -> Result<(Vec<FeatureSet>, Vec<MatchPair>), String> {
    let n = packet.frames.len();
    if n == 0 {
        return Err("features: no frames".into());
    }
    let cap = cap_for(n);
    let t0 = std::time::Instant::now();
    let extracted: Vec<Result<(Vec<Keypoint>, Vec<[u8; 3]>), String>> = (0..n).into_par_iter().map(|i| extract_frame(packet, i, cap)).collect();
    prof::add("extract", t0);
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
    let matches = prof::time("match", || match_features(packet, &feats));
    prof::dump("features");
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

    fn pseudo(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1u32 << 24) as f32
    }

    #[test]
    fn blur_matches_the_per_pixel_reference() {
        let mut seed = 3u32;
        for (w, h, sigma) in [(67usize, 41usize, 1.6f32), (9, 5, 2.4), (530, 23, 1.2), (3, 3, 4.0)] {
            let g = Gray { w, h, v: (0..w * h).map(|_| pseudo(&mut seed)).collect() };
            let r = (3.0 * sigma).ceil().max(1.0) as isize;
            let mut k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
            let s: f32 = k.iter().sum();
            k.iter_mut().for_each(|v| *v /= s);
            let mut tmp = Gray { w, h, v: vec![0.0; w * h] };
            let mut want = tmp.clone();
            for y in 0..h as isize {
                for x in 0..w as isize {
                    tmp.v[y as usize * w + x as usize] = k.iter().enumerate().fold(0f32, |acc, (i, kv)| acc + kv * g.at(x + i as isize - r, y));
                }
            }
            for y in 0..h as isize {
                for x in 0..w as isize {
                    want.v[y as usize * w + x as usize] = k.iter().enumerate().fold(0f32, |acc, (i, kv)| acc + kv * tmp.at(x, y + i as isize - r));
                }
            }
            let got = blur(&g, sigma);
            for (a, b) in got.v.iter().zip(&want.v) {
                assert!((a - b).abs() <= 1e-6, "{w}x{h} sigma {sigma}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn tiled_matcher_agrees_with_the_scalar_matcher() {
        let mut seed = 11u32;
        let mut set = |n: usize| -> Vec<f32> {
            let mut v: Vec<f32> = (0..n * 128).map(|_| pseudo(&mut seed)).collect();
            for d in v.chunks_mut(128) {
                let norm = d.iter().map(|x| x * x).sum::<f32>().sqrt();
                d.iter_mut().for_each(|x| *x /= norm);
            }
            v
        };
        let b = set(301);
        let mut a = set(263);
        for i in 0..120 {
            let j = (i * 7) % 301;
            for k in 0..128 {
                a[i * 128 + k] = 0.9 * b[j * 128 + k] + 0.1 * a[i * 128 + k];
            }
        }
        let (na, nb) = (263, 301);
        let mut rows = vec![RowBest { s1: -2.0, s2: -2.0, j: 0 }; na];
        let mut cols = vec![(-2.0f32, 0u32); nb];
        match_scalar(&a, na, &b, nb, &mut rows, &mut cols);
        let got = mutual_ratio_matches(&a, &b, 0.8);
        let mut want = vec![];
        for (i, r) in rows.iter().enumerate() {
            let j = r.j as usize;
            if cols[j].1 as usize == i && (2.0 - 2.0 * r.s1).max(0.0) < 0.64 * (2.0 - 2.0 * r.s2).max(0.0) {
                want.push([i as u32, j as u32]);
            }
        }
        assert!(want.len() >= 100, "only {} reference matches", want.len());
        assert_eq!(got, want);
    }
}
