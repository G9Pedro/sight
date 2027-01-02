//! Analysis rasters, corner detection and pyramidal Lucas-Kanade tracking.

use crate::geom::V2;
use crate::scheduler::prelude::*;

/// Longest side of the raster that tracking runs on.
pub(super) const ANALYSIS_SIDE: usize = 640;
const HALF: i32 = 5;
const SIDE: usize = (2 * HALF + 1) as usize;
const AREA: usize = SIDE * SIDE;
const MARGIN: f32 = (HALF + 2) as f32;
const MAX_LEVELS: usize = 5;

/// Antialiased luma in display orientation, 0..255.
#[derive(Clone, Debug)]
pub struct AnalysisFrame {
    pub w: usize,
    pub h: usize,
    pub luma: Vec<u8>,
}

impl AnalysisFrame {
    /// Box-filter a raster of `channels` interleaved bytes down to the analysis size.
    /// `rotation` is the clockwise display rotation in degrees.
    pub fn from_bytes(src: &[u8], w: usize, h: usize, channels: usize, rotation: u16) -> Self {
        let (dw, dh) = if rotation % 180 == 0 { (w, h) } else { (h, w) };
        let scale = (ANALYSIS_SIDE as f64 / dw.max(dh).max(1) as f64).min(1.0);
        let ow = ((dw as f64 * scale).round() as usize).max(1);
        let oh = ((dh as f64 * scale).round() as usize).max(1);
        let (sw, sh) = if rotation % 180 == 0 { (ow, oh) } else { (oh, ow) };
        let small = box_reduce(src, w, h, channels, sw, sh);
        if rotation == 0 {
            return Self { w: ow, h: oh, luma: small };
        }
        let mut luma = vec![0u8; ow * oh];
        for y in 0..oh {
            for x in 0..ow {
                let (sx, sy) = match rotation {
                    90 => (y, sh - 1 - x),
                    180 => (sw - 1 - x, sh - 1 - y),
                    270 => (sw - 1 - y, x),
                    _ => (x, y),
                };
                luma[y * ow + x] = small[sy * sw + sx];
            }
        }
        Self { w: ow, h: oh, luma }
    }

    pub(super) fn valid(&self) -> bool {
        self.w >= 32 && self.h >= 32 && self.luma.len() == self.w * self.h
    }

    pub(super) fn gray(&self) -> crate::features::Gray {
        crate::features::Gray {
            w: self.w,
            h: self.h,
            v: self.luma.iter().map(|&v| v as f32 / 255.0).collect(),
        }
    }
}

fn box_reduce(src: &[u8], w: usize, h: usize, channels: usize, ow: usize, oh: usize) -> Vec<u8> {
    let mut out = vec![0u8; ow * oh];
    if w == 0 || h == 0 || src.len() < w * h * channels {
        return out;
    }
    let cols: Vec<usize> = (0..=ow).map(|x| x * w / ow).collect();
    let mut acc = vec![0u32; ow];
    for (oy, row) in out.chunks_exact_mut(ow).enumerate() {
        let (y0, y1) = (oy * h / oh, ((oy + 1) * h / oh).max(oy * h / oh + 1));
        acc.fill(0);
        for y in y0..y1 {
            let line = &src[y * w * channels..(y + 1) * w * channels];
            for (ox, a) in acc.iter_mut().enumerate() {
                let (x0, x1) = (cols[ox], cols[ox + 1].max(cols[ox] + 1));
                if channels == 1 {
                    *a += line[x0..x1].iter().map(|&v| v as u32).sum::<u32>();
                } else {
                    for p in line[x0 * channels..x1 * channels].chunks_exact(channels) {
                        *a += (77 * p[0] as u32 + 150 * p[1] as u32 + 29 * p[2] as u32 + 128) >> 8;
                    }
                }
            }
        }
        for (ox, o) in row.iter_mut().enumerate() {
            let n = ((cols[ox + 1] - cols[ox]).max(1) * (y1 - y0)) as u32;
            *o = ((acc[ox] + n / 2) / n) as u8;
        }
    }
    out
}

struct Level {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

impl Level {
    #[inline]
    fn at(&self, x: i32, y: i32) -> f32 {
        let x = x.clamp(0, self.w as i32 - 1) as usize;
        let y = y.clamp(0, self.h as i32 - 1) as usize;
        self.v[y * self.w + x]
    }

    /// Bilinear window of `N`x`N` samples centred on (x, y).
    fn window<const N: usize>(&self, x: f32, y: f32, out: &mut [f32]) {
        let half = (N / 2) as i32;
        let (fx, fy) = (x.floor(), y.floor());
        let (ax, ay) = (x - fx, y - fy);
        let (x0, y0) = (fx as i32 - half, fy as i32 - half);
        let inside = x0 >= 0 && y0 >= 0 && x0 + (N as i32) < self.w as i32 && y0 + (N as i32) < self.h as i32;
        for r in 0..N {
            let dst = &mut out[r * N..(r + 1) * N];
            if inside {
                let i = (y0 as usize + r) * self.w + x0 as usize;
                let top = &self.v[i..i + N + 1];
                let bot = &self.v[i + self.w..i + self.w + N + 1];
                for c in 0..N {
                    let t = top[c] + ax * (top[c + 1] - top[c]);
                    let b = bot[c] + ax * (bot[c + 1] - bot[c]);
                    dst[c] = t + ay * (b - t);
                }
            } else {
                let yy = y0 + r as i32;
                for (c, d) in dst.iter_mut().enumerate() {
                    let xx = x0 + c as i32;
                    let t = self.at(xx, yy) + ax * (self.at(xx + 1, yy) - self.at(xx, yy));
                    let b = self.at(xx, yy + 1) + ax * (self.at(xx + 1, yy + 1) - self.at(xx, yy + 1));
                    *d = t + ay * (b - t);
                }
            }
        }
    }

    fn halved(&self) -> Level {
        let (w, h) = (self.w / 2, self.h / 2);
        let k = [0.0625f32, 0.25, 0.375, 0.25, 0.0625];
        let mut tmp = vec![0f32; w * self.h];
        for y in 0..self.h {
            for x in 0..w {
                let c = 2 * x as i32;
                tmp[y * w + x] = (0..5).map(|i| k[i] * self.at(c + i as i32 - 2, y as i32)).sum();
            }
        }
        let mut v = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let c = 2 * y as i32;
                v[y * w + x] = (0..5)
                    .map(|i| k[i] * tmp[(c + i as i32 - 2).clamp(0, self.h as i32 - 1) as usize * w + x])
                    .sum();
            }
        }
        Level { w, h, v }
    }
}

pub(super) struct Pyramid {
    levels: Vec<Level>,
}

impl Pyramid {
    pub(super) fn new(f: &AnalysisFrame) -> Self {
        let mut levels = vec![Level { w: f.w, h: f.h, v: f.luma.iter().map(|&v| v as f32).collect() }];
        while levels.len() < MAX_LEVELS {
            let Some(last) = levels.last() else { break };
            if last.w.min(last.h) < 48 {
                break;
            }
            let next = last.halved();
            levels.push(next);
        }
        Self { levels }
    }

    pub(super) fn size(&self) -> (usize, usize) {
        (self.levels[0].w, self.levels[0].h)
    }

    fn inside(&self, p: [f32; 2]) -> bool {
        let (w, h) = self.size();
        p[0] >= MARGIN && p[1] >= MARGIN && p[0] <= w as f32 - 1.0 - MARGIN && p[1] <= h as f32 - 1.0 - MARGIN
    }
}

/// Strongest Shi-Tomasi corner in every grid cell that holds no live point.
pub(super) fn detect(p: &Pyramid, live: &[V2], cells_long: usize) -> Vec<V2> {
    let l = &p.levels[0];
    let (w, h) = (l.w, l.h);
    let cell = (w.max(h) / cells_long.max(1)).max(8);
    let (gw, gh) = (w.div_ceil(cell), h.div_ceil(cell));
    let mut taken = vec![false; gw * gh];
    for q in live {
        let (cx, cy) =
            ((q[0].max(0.0) as usize / cell).min(gw - 1), (q[1].max(0.0) as usize / cell).min(gh - 1));
        taken[cy * gw + cx] = true;
    }
    let mut g = vec![[0f32; 3]; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let dx = 0.5 * (l.v[i + 1] - l.v[i - 1]);
            let dy = 0.5 * (l.v[i + w] - l.v[i - w]);
            g[i] = [dx * dx, dx * dy, dy * dy];
        }
    }
    let m = MARGIN as usize + 2;
    let found: Vec<(f32, V2)> = (0..gw * gh)
        .into_par_iter()
        .filter_map(|c| {
            if taken[c] {
                return None;
            }
            let (x0, y0) = ((c % gw) * cell, (c / gw) * cell);
            let mut best = (0f32, [0.0; 2]);
            for y in (y0.max(m)..(y0 + cell).min(h - m)).step_by(2) {
                for x in (x0.max(m)..(x0 + cell).min(w - m)).step_by(2) {
                    let mut s = [0f32; 3];
                    for yy in y - 3..=y + 3 {
                        for t in &g[yy * w + x - 3..=yy * w + x + 3] {
                            s[0] += t[0];
                            s[1] += t[1];
                            s[2] += t[2];
                        }
                    }
                    let mean = 0.5 * (s[0] + s[2]);
                    let e = mean - (0.25 * (s[0] - s[2]).powi(2) + s[1] * s[1]).sqrt();
                    if e > best.0 {
                        best = (e, [x as f64, y as f64]);
                    }
                }
            }
            (best.0 > 0.0).then_some(best)
        })
        .collect();
    let peak = found.iter().map(|f| f.0).fold(0f32, f32::max);
    // One grey level of gradient per pixel over the 7x7 window.
    let floor = (0.002 * peak).max(49.0 * 0.5);
    found.into_iter().filter(|f| f.0 >= floor).map(|f| f.1).collect()
}

struct Template {
    v: [f32; AREA],
    gx: [f32; AREA],
    gy: [f32; AREA],
    inv: [f32; 3],
}

impl Template {
    fn new(l: &Level, x: f32, y: f32) -> Option<Self> {
        const W: usize = SIDE + 2;
        let mut wide = [0f32; W * W];
        l.window::<W>(x, y, &mut wide);
        let mut t = Template { v: [0.0; AREA], gx: [0.0; AREA], gy: [0.0; AREA], inv: [0.0; 3] };
        let (mut a, mut b, mut c) = (0f32, 0f32, 0f32);
        for r in 0..SIDE {
            for col in 0..SIDE {
                let (i, k) = (r * SIDE + col, (r + 1) * W + col + 1);
                t.v[i] = wide[k];
                t.gx[i] = 0.5 * (wide[k + 1] - wide[k - 1]);
                t.gy[i] = 0.5 * (wide[k + W] - wide[k - W]);
                a += t.gx[i] * t.gx[i];
                b += t.gx[i] * t.gy[i];
                c += t.gy[i] * t.gy[i];
            }
        }
        let mean = t.v.iter().sum::<f32>() / AREA as f32;
        t.v.iter_mut().for_each(|v| *v -= mean);
        let det = a * c - b * b;
        let low = 0.5 * (a + c) - (0.25 * (a - c).powi(2) + b * b).sqrt();
        if low < 0.05 * AREA as f32 || det <= 0.0 {
            return None;
        }
        t.inv = [c / det, -b / det, a / det];
        Some(t)
    }

    /// Refine `q` and return the mean absolute residual.
    fn align(&self, l: &Level, q: &mut [f32; 2]) -> f32 {
        let mut win = [0f32; AREA];
        let mut prev = [0f32; 2];
        for _ in 0..20 {
            l.window::<SIDE>(q[0], q[1], &mut win);
            let mean = win.iter().sum::<f32>() / AREA as f32;
            let (mut bx, mut by) = (0f32, 0f32);
            for i in 0..AREA {
                let d = self.v[i] - (win[i] - mean);
                bx += d * self.gx[i];
                by += d * self.gy[i];
            }
            let dx = (self.inv[0] * bx + self.inv[1] * by).clamp(-4.0, 4.0);
            let dy = (self.inv[1] * bx + self.inv[2] * by).clamp(-4.0, 4.0);
            q[0] += dx;
            q[1] += dy;
            if dx * dx + dy * dy < 1e-4 {
                break;
            }
            if (dx + prev[0]).abs() < 0.01 && (dy + prev[1]).abs() < 0.01 {
                q[0] -= 0.5 * dx;
                q[1] -= 0.5 * dy;
                break;
            }
            prev = [dx, dy];
        }
        l.window::<SIDE>(q[0], q[1], &mut win);
        let mean = win.iter().sum::<f32>() / AREA as f32;
        (0..AREA).map(|i| (self.v[i] - (win[i] - mean)).abs()).sum::<f32>() / AREA as f32
    }
}

fn follow(a: &Pyramid, b: &Pyramid, p: [f32; 2], guess: [f32; 2]) -> Option<[f32; 2]> {
    let top = a.levels.len().min(b.levels.len()) - 1;
    let mut d = [guess[0] - p[0], guess[1] - p[1]];
    let mut residual = f32::INFINITY;
    for lv in (0..=top).rev() {
        let s = (1 << lv) as f32;
        let c = [p[0] / s, p[1] / s];
        let Some(t) = Template::new(&a.levels[lv], c[0], c[1]) else {
            if lv == 0 {
                return None;
            }
            continue;
        };
        let mut q = [c[0] + d[0] / s, c[1] + d[1] / s];
        residual = t.align(&b.levels[lv], &mut q);
        d = [(q[0] - c[0]) * s, (q[1] - c[1]) * s];
        if !d[0].is_finite() || !d[1].is_finite() {
            return None;
        }
    }
    let q = [p[0] + d[0], p[1] + d[1]];
    (residual < 24.0 && b.inside(q)).then_some(q)
}

/// Track points from `a` to `b`, keeping those that return to their start.
pub(super) fn track(a: &Pyramid, b: &Pyramid, pts: &[V2], guess: &[V2]) -> Vec<Option<V2>> {
    (0..pts.len())
        .into_par_iter()
        .map(|i| {
            let p = [pts[i][0] as f32, pts[i][1] as f32];
            let g = [guess[i][0] as f32, guess[i][1] as f32];
            let q = follow(a, b, p, g)?;
            let back = follow(b, a, q, p)?;
            let err = (back[0] - p[0]).hypot(back[1] - p[1]);
            (err < 0.7).then_some([q[0] as f64, q[1] as f64])
        })
        .collect()
}
