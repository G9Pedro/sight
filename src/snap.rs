use crate::cli::{load, next_step, save, sizes, Args, Ctx};
use crate::image::{line, load as load_img, save_png, text, Img};
use crate::scene::{Scene, ViewSpec};
use crate::solve;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;

pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

impl Gray {
    pub fn of(img: &Img, x0: usize, y0: usize, w: usize, h: usize) -> Gray {
        let mut v = Vec::with_capacity(w * h);
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                let c = img.get(x, y);
                v.push(0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32);
            }
        }
        Gray { w, h, v }
    }
}

fn gauss_blur(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as isize;
    let k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp() as f32).collect();
    let s: f32 = k.iter().sum();
    let k: Vec<f32> = k.iter().map(|x| x / s).collect();
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0f32;
            for (j, kv) in k.iter().enumerate() {
                let xx = (x as isize + j as isize - r).clamp(0, w as isize - 1) as usize;
                a += kv * src[y * w + xx];
            }
            tmp[y * w + x] = a;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0f32;
            for (j, kv) in k.iter().enumerate() {
                let yy = (y as isize + j as isize - r).clamp(0, h as isize - 1) as usize;
                a += kv * tmp[yy * w + x];
            }
            out[y * w + x] = a;
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct Snapped {
    pub from: [f64; 2],
    pub to: [f64; 2],
    pub moved: f64,
    pub sharpness: f64,
    pub sigma_px: f64,
    pub corner: bool,
    pub alternatives: Vec<([f64; 2], f64)>,
    pub warning: Option<String>,
}

struct Fields {
    w: usize,
    h: usize,
    gx: Gray,
    gy: Gray,
    resp: Vec<f32>,
}

fn fields(g: &Gray) -> Fields {
    let (w, h) = (g.w, g.h);
    let b = gauss_blur(&g.v, w, h, 0.8);
    let mut gx = vec![0f32; w * h];
    let mut gy = vec![0f32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            gx[i] = (3.0 * (b[i + 1 - w] - b[i - 1 - w]) + 10.0 * (b[i + 1] - b[i - 1]) + 3.0 * (b[i + 1 + w] - b[i - 1 + w])) / 32.0;
            gy[i] = (3.0 * (b[i + w - 1] - b[i - w - 1]) + 10.0 * (b[i + w] - b[i - w]) + 3.0 * (b[i + w + 1] - b[i - w + 1])) / 32.0;
        }
    }
    let xx: Vec<f32> = gx.iter().map(|a| a * a).collect();
    let yy: Vec<f32> = gy.iter().map(|a| a * a).collect();
    let xy: Vec<f32> = gx.iter().zip(&gy).map(|(a, b)| a * b).collect();
    let (sxx, syy, sxy) = (gauss_blur(&xx, w, h, 1.2), gauss_blur(&yy, w, h, 1.2), gauss_blur(&xy, w, h, 1.2));
    let resp = (0..w * h)
        .map(|i| {
            let det = sxx[i] * syy[i] - sxy[i] * sxy[i];
            let tr = sxx[i] + syy[i];
            det - 0.05 * tr * tr
        })
        .collect();
    Fields { w, h, gx: Gray { w, h, v: gx }, gy: Gray { w, h, v: gy }, resp }
}

fn refine(f: &Fields, start: [f64; 2], win: f64) -> Option<([f64; 2], f64, f64)> {
    let mut q = start;
    let mut step = f64::INFINITY;
    let n = win.ceil() as i64 + 1;
    let s2 = 2.0 * (win / 1.6).powi(2);
    let mut last = None;
    for _ in 0..40 {
        let (cx, cy) = (q[0].round(), q[1].round());
        let (mut a, mut b, mut c, mut bx, mut by, mut wsum) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut samples = Vec::with_capacity(((2 * n + 1) * (2 * n + 1)) as usize);
        for dy in -n..=n {
            for dx in -n..=n {
                let (x, y) = (cx + dx as f64, cy + dy as f64);
                if x < 2.0 || y < 2.0 || x > (f.w - 3) as f64 || y > (f.h - 3) as f64 {
                    continue;
                }
                let r2 = (x - q[0]).powi(2) + (y - q[1]).powi(2);
                if r2 > (win + 0.5).powi(2) {
                    continue;
                }
                let wt = (-r2 / s2).exp() * (1.0 - (-r2 / 1.2).exp());
                let ix = f.gx.v[y as usize * f.w + x as usize] as f64;
                let iy = f.gy.v[y as usize * f.w + x as usize] as f64;
                a += wt * ix * ix;
                b += wt * ix * iy;
                c += wt * iy * iy;
                bx += wt * (ix * ix * x + ix * iy * y);
                by += wt * (ix * iy * x + iy * iy * y);
                wsum += wt;
                samples.push((x, y, ix, iy, wt));
            }
        }
        let det = a * c - b * b;
        if !(det.abs() > 1e-9) || wsum <= 0.0 {
            return None;
        }
        let nq = [(c * bx - b * by) / det, (a * by - b * bx) / det];
        step = ((nq[0] - q[0]).powi(2) + (nq[1] - q[1]).powi(2)).sqrt();
        if step > win {
            return None;
        }
        q = nq;
        let rss: f64 = samples.iter().map(|&(x, y, ix, iy, wt)| wt * (ix * (x - q[0]) + iy * (y - q[1])).powi(2)).sum();
        let dof = (samples.len() as f64 - 2.0).max(1.0);
        last = Some((rss / dof * (a + c) / det / 2.0).sqrt());
        if step < 0.002 {
            break;
        }
    }
    Some((q, step, last.unwrap_or(f64::NAN)))
}

fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    if x >= 0.0 { y } else { -y }
}

fn phi(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

struct Patch {
    xs: Vec<(f64, f64, f64, f64)>,
}

impl Patch {
    fn model(p: &[f64], x: f64, y: f64) -> f64 {
        let s = p[6].exp();
        let d1 = p[2].cos() * (x - p[0]) + p[2].sin() * (y - p[1]);
        let d2 = p[3].cos() * (x - p[0]) + p[3].sin() * (y - p[1]);
        p[4] + (p[5] - p[4]) * phi(d1 / s) * phi(d2 / s)
    }
    fn grad(p: &[f64], x: f64, y: f64) -> (f64, [f64; 7]) {
        let s = p[6].exp();
        let (c1, s1, c2, s2) = (p[2].cos(), p[2].sin(), p[3].cos(), p[3].sin());
        let (dx, dy) = (x - p[0], y - p[1]);
        let (u1, u2) = ((c1 * dx + s1 * dy) / s, (c2 * dx + s2 * dy) / s);
        let (p1, p2) = (phi(u1), phi(u2));
        let k = 0.3989422804014327;
        let (q1, q2) = (k * (-0.5 * u1 * u1).exp(), k * (-0.5 * u2 * u2).exp());
        let a = p[5] - p[4];
        let m1 = a * q1 * p2 / s;
        let m2 = a * p1 * q2 / s;
        (
            p[4] + a * p1 * p2,
            [-m1 * c1 - m2 * c2, -m1 * s1 - m2 * s2, m1 * (-s1 * dx + c1 * dy), m2 * (-s2 * dx + c2 * dy), 1.0 - p1 * p2, p1 * p2, -a * (q1 * u1 * p2 + p1 * q2 * u2)],
        )
    }
    fn cost(&self, p: &[f64]) -> f64 {
        self.xs.iter().map(|&(x, y, v, w)| w * (Self::model(p, x, y) - v).powi(2)).sum()
    }
    fn fit(&self, mut p: Vec<f64>) -> Option<(Vec<f64>, f64, Vec<Vec<f64>>)> {
        let n = p.len();
        let mut lam = 1e-3;
        let mut cost = self.cost(&p);
        let mut jtj = vec![vec![0.0; n]; n];
        for _ in 0..60 {
            jtj = vec![vec![0.0; n]; n];
            let mut jtr = vec![0.0; n];
            for &(x, y, v, w) in &self.xs {
                let (m0, g) = Self::grad(&p, x, y);
                let r = m0 - v;
                for i in 0..n {
                    jtr[i] += w * g[i] * r;
                    for j in 0..n {
                        jtj[i][j] += w * g[i] * g[j];
                    }
                }
            }
            let mut improved = false;
            for _ in 0..8 {
                let mut a = jtj.clone();
                for i in 0..n {
                    a[i][i] *= 1.0 + lam;
                    a[i][i] += 1e-12;
                }
                let neg: Vec<f64> = jtr.iter().map(|x| -x).collect();
                let Some(d) = crate::linalg::solve_small(&a, &neg) else { lam *= 10.0; continue };
                let q: Vec<f64> = p.iter().zip(&d).map(|(a, b)| a + b).collect();
                let c = self.cost(&q);
                if c < cost {
                    let step = (d[0] * d[0] + d[1] * d[1]).sqrt();
                    p = q;
                    cost = c;
                    lam = (lam * 0.3).max(1e-7);
                    improved = true;
                    if step < 1e-3 {
                        return Some((p, cost, jtj));
                    }
                    break;
                }
                lam *= 10.0;
            }
            if !improved {
                break;
            }
        }
        Some((p, cost, jtj))
    }
}

fn model_fit(g: &Gray, f: &Fields, q0: [f64; 2], win: f64) -> Option<([f64; 2], f64)> {
    let r = (win + 2.0).ceil() as i64;
    let (cx, cy) = (q0[0].round() as i64, q0[1].round() as i64);
    let sw = 2.0 * (win * 0.8).powi(2);
    let mut xs = vec![];
    let mut hist = vec![0.0; 72];
    for y in cy - r..=cy + r {
        for x in cx - r..=cx + r {
            if x < 2 || y < 2 || x >= g.w as i64 - 2 || y >= g.h as i64 - 2 {
                continue;
            }
            let r2 = (x as f64 - q0[0]).powi(2) + (y as f64 - q0[1]).powi(2);
            if r2 > (win + 1.5).powi(2) {
                continue;
            }
            let w = (-r2 / sw).exp();
            let i = y as usize * g.w + x as usize;
            xs.push((x as f64, y as f64, g.v[i] as f64, w));
            let (gx, gy) = (f.gx.v[i] as f64, f.gy.v[i] as f64);
            let m2 = (gx * gx + gy * gy) * w;
            let a = gy.atan2(gx).rem_euclid(std::f64::consts::TAU);
            let b = a / std::f64::consts::TAU * 72.0;
            let (b0, fr) = (b.floor() as usize % 72, b - b.floor());
            hist[b0] += m2 * (1.0 - fr);
            hist[(b0 + 1) % 72] += m2 * fr;
        }
    }
    if xs.len() < 20 {
        return None;
    }
    let sm: Vec<f64> = (0..72).map(|i| hist[(i + 71) % 72] * 0.25 + hist[i] * 0.5 + hist[(i + 1) % 72] * 0.25).collect();
    let mut peaks: Vec<(usize, f64)> = (0..72).filter(|&i| sm[i] > sm[(i + 71) % 72] && sm[i] >= sm[(i + 1) % 72]).map(|i| (i, sm[i])).collect();
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let first = *peaks.first()?;
    let second = peaks.iter().skip(1).find(|p| {
        let d = (p.0 as i64 - first.0 as i64).rem_euclid(72);
        d.min(72 - d) >= 4
    })?;
    if second.1 < 0.08 * first.1 {
        return None;
    }
    let ang = |i: usize| {
        let (a, b, c) = (sm[(i + 71) % 72], sm[i], sm[(i + 1) % 72]);
        let den = a - 2.0 * b + c;
        let off = if den.abs() > 1e-12 { 0.5 * (a - c) / den } else { 0.0 };
        (i as f64 + 0.5 + off) / 72.0 * std::f64::consts::TAU
    };
    let (a1, a2) = (ang(first.0), ang(second.0));
    let mut vals: Vec<f64> = xs.iter().map(|p| p.2).collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    let (lo, hi) = (vals[vals.len() / 10], vals[vals.len() * 9 / 10]);
    let patch = Patch { xs };
    let mid = 0.5 * (lo + hi);
    let (bright, all) = patch.xs.iter().fold((0.0, 0.0), |(b, t), p| (b + if p.2 > mid { p.3 } else { 0.0 }, t + p.3));
    let start = if bright < 0.5 * all {
        vec![q0[0], q0[1], a1, a2, lo, hi, -0.5]
    } else {
        vec![q0[0], q0[1], a1 + std::f64::consts::PI, a2 + std::f64::consts::PI, hi, lo, -0.5]
    };
    let (p, cost, jtj) = patch.fit(start)?;
    let at = [p[0], p[1]];
    if ((at[0] - q0[0]).powi(2) + (at[1] - q0[1]).powi(2)).sqrt() > 2.5 || !(p[6].exp() < 4.0) || (p[5] - p[4]).abs() < 4.0 {
        return None;
    }
    let sep = ((p[2] - p[3]).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI).abs();
    if sep > std::f64::consts::PI * 0.92 {
        return None;
    }
    let wsum: f64 = patch.xs.iter().map(|x| x.3).sum();
    let n_eff = wsum.powi(2) / patch.xs.iter().map(|x| x.3 * x.3).sum::<f64>();
    let s2 = cost / wsum * n_eff / (n_eff - 7.0).max(1.0);
    let n = 7;
    let mut a = jtj.clone();
    for i in 0..n {
        a[i][i] += 1e-9;
    }
    let cx_ = crate::linalg::solve_small(&a, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])?;
    let cy_ = crate::linalg::solve_small(&a, &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])?;
    let scale = wsum / n_eff;
    let sig = ((cx_[0] + cy_[1]) / 2.0 * s2 * scale).max(0.0).sqrt();
    Some((at, (sig * sig + 0.045 * 0.045).sqrt()))
}

pub fn snap_point(img: &Img, from: [f64; 2], radius: f64) -> Snapped {
    let none = |w: String| Snapped { from, to: from, moved: 0.0, sharpness: 0.0, sigma_px: f64::NAN, corner: false, alternatives: vec![], warning: Some(w) };
    let pad = radius.ceil() as i64 + 11;
    let (fx, fy) = (from[0].round() as i64, from[1].round() as i64);
    let x0 = (fx - pad).max(0) as usize;
    let y0 = (fy - pad).max(0) as usize;
    let x1 = ((fx + pad + 1) as usize).min(img.w);
    let y1 = ((fy + pad + 1) as usize).min(img.h);
    if x1 <= x0 + 12 || y1 <= y0 + 12 {
        return none("the pick is at the edge of the image".into());
    }
    let g = Gray::of(img, x0, y0, x1 - x0, y1 - y0);
    let f = fields(&g);
    let local = [from[0] - x0 as f64, from[1] - y0 as f64];
    let mut peaks = vec![];
    for y in 3..f.h - 3 {
        for x in 3..f.w - 3 {
            if ((x as f64 - local[0]).powi(2) + (y as f64 - local[1]).powi(2)).sqrt() > radius {
                continue;
            }
            let v = f.resp[y * f.w + x];
            if !(v > 0.0) {
                continue;
            }
            let mut top = true;
            'o: for dy in -2i64..=2 {
                for dx in -2i64..=2 {
                    if (dx != 0 || dy != 0) && f.resp[((y as i64 + dy) as usize) * f.w + (x as i64 + dx) as usize] > v {
                        top = false;
                        break 'o;
                    }
                }
            }
            if top {
                peaks.push((x as f64, y as f64, v as f64));
            }
        }
    }
    if peaks.is_empty() {
        return none(format!("no corner within {radius} px: the pick is on a plain surface or along a straight edge. Pick where two edges meet, or keep the pick with a larger --sigma"));
    }
    let strongest = peaks.iter().map(|p| p.2).fold(0.0, f64::max);
    let win = (radius / 1.5).clamp(4.0, 7.0);
    let mut refined: Vec<([f64; 2], f64, f64, f64)> = peaks
        .iter()
        .filter(|p| p.2 > 0.1 * strongest)
        .filter_map(|p| {
            let (q, step, s) = refine(&f, [p.0, p.1], win)?;
            let at = [q[0] + x0 as f64, q[1] + y0 as f64];
            let moved = ((at[0] - from[0]).powi(2) + (at[1] - from[1]).powi(2)).sqrt();
            (step < 0.5 && moved <= radius + 1.0).then_some((at, p.2 / strongest, moved, s))
        })
        .collect();
    if refined.is_empty() {
        return none(format!("the corners within {radius} px did not settle to a point: blurred or a curve. Keep the pick with a larger --sigma"));
    }
    refined.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut distinct: Vec<([f64; 2], f64, f64, f64)> = vec![];
    for p in refined {
        if !distinct.iter().any(|d| ((d.0[0] - p.0[0]).powi(2) + (d.0[1] - p.0[1]).powi(2)).sqrt() < 1.5) {
            distinct.push(p);
        }
    }
    let score = |p: &([f64; 2], f64, f64, f64)| p.1 / (1.0 + (p.2 / (radius / 3.0).max(2.0)).powi(2));
    distinct.sort_by(|a, b| score(b).total_cmp(&score(a)));
    let mut best = distinct[0];
    let local_best = [best.0[0] - x0 as f64, best.0[1] - y0 as f64];
    if let Some((q, s)) = model_fit(&g, &f, local_best, win) {
        best.0 = [q[0] + x0 as f64, q[1] + y0 as f64];
        best.2 = ((best.0[0] - from[0]).powi(2) + (best.0[1] - from[1]).powi(2)).sqrt();
        best.3 = s;
    }
    let rest = &distinct[1..];
    let rival = rest.iter().map(score).fold(0.0, f64::max) / score(&best);
    Snapped {
        from,
        to: best.0,
        moved: best.2,
        sharpness: 1.0 - rival,
        sigma_px: best.3,
        corner: true,
        alternatives: rest.iter().take(4).map(|p| (p.0, p.1)).collect(),
        warning: (rival > 0.6).then(|| format!("another corner {:.1} px from the pick is nearly as good: look at the picture; if that one is meant, snap again from nearer to it with a smaller --r", rest[0].2)),
    }
}

fn r2(v: [f64; 2]) -> Value {
    json!([(v[0] * 100.0).round() / 100.0, (v[1] * 100.0).round() / 100.0])
}

fn sheet(img: &Img, snaps: &[Snapped], radius: f64) -> Img {
    let half = radius.ceil() as i64 + 10;
    let scale = (300.0 / (2 * half + 1) as f64).round().max(6.0);
    let tile = ((2 * half + 1) as f64 * scale) as usize;
    let cols = snaps.len().min(4);
    let rows = snaps.len().div_ceil(cols);
    let mut out = Img::new(cols * (tile + 6) + 6, rows * (tile + 6) + 6, [18, 18, 18]);
    for (i, s) in snaps.iter().enumerate() {
        let (cx, cy) = (s.from[0].round() as i64, s.from[1].round() as i64);
        let ox = 6 + (i % cols) * (tile + 6);
        let oy = 6 + (i / cols) * (tile + 6);
        for v in 0..tile {
            for u in 0..tile {
                let sx = cx - half + (u as f64 / scale) as i64;
                let sy = cy - half + (v as f64 / scale) as i64;
                if sx >= 0 && sy >= 0 && (sx as usize) < img.w && (sy as usize) < img.h {
                    out.set((ox + u) as i64, (oy + v) as i64, img.get(sx as usize, sy as usize));
                }
            }
        }
        let at = |p: [f64; 2]| [ox as f64 + (p[0] - (cx - half) as f64 + 0.5) * scale, oy as f64 + (p[1] - (cy - half) as f64 + 0.5) * scale];
        let cross = |o: &mut Img, p: [f64; 2], arm: f64, c: [u8; 3]| {
            line(o, [p[0] - arm, p[1]], [p[0] - 2.0, p[1]], c, 1.0);
            line(o, [p[0] + 2.0, p[1]], [p[0] + arm, p[1]], c, 1.0);
            line(o, [p[0], p[1] - arm], [p[0], p[1] - 2.0], c, 1.0);
            line(o, [p[0], p[1] + 2.0], [p[0], p[1] + arm], c, 1.0);
        };
        let p = at(s.from);
        for k in 0..64 {
            let a = k as f64 / 64.0 * std::f64::consts::TAU;
            let b = (k + 1) as f64 / 64.0 * std::f64::consts::TAU;
            let r = radius * scale;
            line(&mut out, [p[0] + r * a.cos(), p[1] + r * a.sin()], [p[0] + r * b.cos(), p[1] + r * b.sin()], [255, 40, 200], 0.6);
        }
        cross(&mut out, p, 10.0, [255, 40, 200]);
        for (q, _) in &s.alternatives {
            cross(&mut out, at(*q), 8.0, [40, 230, 255]);
        }
        if s.corner {
            cross(&mut out, at(s.to), 16.0, [40, 255, 90]);
        }
        text(&mut out, ox as i64 + 4, oy as i64 + 4, &(i + 1).to_string(), 3, [255, 255, 255], [0, 0, 0]);
    }
    out
}

pub fn auto(sc: &Scene, scene_path: &str) -> (Scene, Option<Value>) {
    let mut out = sc.clone();
    if sc.snap == Some(false) {
        return (out, None);
    }
    let mut moves = vec![];
    let mut tried = 0;
    for v in sc.views.keys() {
        let Ok(f) = crate::look::frame_path(sc, scene_path, v) else { continue };
        let Ok(img) = load_img(&f) else { continue };
        let picks: Vec<(String, [f64; 2])> = sc
            .points
            .iter()
            .filter(|(_, e)| e.get("snap").and_then(|x| x.as_bool()) != Some(false))
            .filter_map(|(n, _)| sc.point_pixel(n, v).map(|q| (n.clone(), q)))
            .collect();
        let snaps: Vec<Snapped> = picks.par_iter().map(|(_, q)| snap_point(&img, *q, 6.0)).collect();
        for ((n, _), s) in picks.iter().zip(&snaps) {
            tried += 1;
            if s.corner && s.warning.is_none() {
                if let Some(e) = out.points.get_mut(n) {
                    e.insert(v.clone(), json!([s.to[0], s.to[1]]));
                    moves.push(s.moved);
                }
            }
        }
    }
    if tried == 0 {
        return (out, None);
    }
    moves.sort_by(|a, b| a.total_cmp(b));
    let median = moves.get(moves.len() / 2).copied().unwrap_or(0.0);
    (out, Some(json!({ "picks": moves.len(), "of": tried, "medianMovePx": (median * 100.0).round() / 100.0, "read": "picks moved to the nearest corner in the frame for the solve; the scene keeps them as picked. \"snap\": false on a point, or on the scene, solves them as picked" })))
}

pub fn run(a: &Args, ctx: &Ctx) -> Result<Value, String> {
    let target = a.pos.get(1).ok_or("sight snap <scene|frame> [view] X,Y|point ... [--r PX] [--apply [names]]")?.clone();
    let lower = target.to_lowercase();
    let is_img = [".png", ".jpg", ".jpeg"].iter().any(|e| lower.ends_with(e));
    let (mut sc, view, rest) = if is_img {
        let mut sc = Scene::default();
        sc.views.insert("a".into(), ViewSpec { frame: Some(target.clone()), ..Default::default() });
        (sc, "a".to_string(), 2)
    } else {
        let sc = load(&target)?;
        match a.pos.get(2) {
            Some(v) if sc.views.contains_key(v) => (sc, v.clone(), 3),
            _ => {
                let v = sc.views.keys().next().cloned().ok_or(format!("the scene has no views: sight view {target} a --frame <png|jpg>"))?;
                (sc, v, 2)
            }
        }
    };
    let frame = if is_img { target.clone() } else { crate::look::frame_path(&sc, &target, &view)? };
    let img = load_img(&frame)?;
    let radius: f64 = match a.flags.get("r").and_then(|v| v.as_deref()) {
        Some(s) => s.parse().map_err(|_| format!("--r \"{s}\" is not a number"))?,
        None => 6.0,
    };
    if !(1.5..=40.0).contains(&radius) {
        return Err("--r is 1.5 to 40 pixels".into());
    }
    let mut picks: Vec<(Option<String>, [f64; 2])> = vec![];
    for t in &a.pos[rest..] {
        if let Some((x, y)) = t.split_once(',') {
            if let (Ok(x), Ok(y)) = (x.trim().parse(), y.trim().parse()) {
                picks.push((None, [x, y]));
                continue;
            }
        }
        let name = t.split_once('@').map_or(t.as_str(), |p| p.0);
        let q = sc.point_pixel(name, &view).ok_or_else(|| format!("\"{t}\" is neither X,Y nor a point picked in view \"{view}\""))?;
        picks.push((Some(name.to_string()), q));
    }
    if picks.is_empty() {
        let all: Vec<(Option<String>, [f64; 2])> = sc.points.keys().filter_map(|n| sc.point_pixel(n, &view).map(|q| (Some(n.clone()), q))).collect();
        if all.is_empty() {
            return Err(format!("give picks to snap: sight snap {target} {view} X,Y ... (or point names)"));
        }
        picks = all;
    }
    let snaps: Vec<Snapped> = picks.iter().map(|(_, q)| snap_point(&img, *q, radius)).collect();
    let dir = Path::new(&target).parent().map(Path::to_path_buf).unwrap_or_default();
    let out = match a.flags.get("out").and_then(|v| v.as_deref()) {
        Some(p) => p.to_string(),
        None => dir.join("look").join(format!("snap-{view}-{}-{}.png", snaps[0].from[0].round(), snaps[0].from[1].round())).to_string_lossy().into_owned(),
    };
    save_png(&sheet(&img, &snaps, radius), &out)?;
    let list: Vec<Value> = snaps
        .iter()
        .zip(&picks)
        .enumerate()
        .map(|(i, (s, (n, _)))| {
            let mut o = json!({ "n": i + 1, "from": r2(s.from) });
            if let Some(n) = n {
                o["point"] = json!(n);
            }
            if s.corner {
                o["to"] = r2(s.to);
                o["movedPx"] = json!((s.moved * 100.0).round() / 100.0);
                o["sigmaPx"] = json!((s.sigma_px * 1000.0).round() / 1000.0);
                o["sharpness"] = json!((s.sharpness * 100.0).round() / 100.0);
                if !s.alternatives.is_empty() {
                    o["alternatives"] = json!(s.alternatives.iter().map(|(q, st)| json!({ "at": r2(*q), "strength": (st * 100.0).round() / 100.0 })).collect::<Vec<_>>());
                }
            } else {
                o["to"] = Value::Null;
            }
            if let Some(w) = &s.warning {
                o["warning"] = json!(w);
            }
            o
        })
        .collect();
    let apply = a.flags.get("apply");
    if let Some(names) = apply {
        if is_img {
            return Err("--apply needs a scene: sight snap <scene> <view> ... --apply".into());
        }
        let given: Vec<String> = names.as_deref().map(|s| s.split(',').map(|x| x.trim().to_string()).collect()).unwrap_or_default();
        let mut done = vec![];
        for (i, (s, (n, _))) in snaps.iter().zip(&picks).enumerate() {
            let Some(name) = given.get(i).cloned().or_else(|| n.clone()) else {
                return Err(format!("pick {} has no point name: --apply name1,name2,... in the order of the picks", i + 1));
            };
            if !s.corner {
                continue;
            }
            let e = sc.points.entry(name.clone()).or_default();
            e.insert(view.clone(), r2(s.to));
            done.push(name);
        }
        let msg = format!("snapped {} in {view}", done.join(", "));
        sc.state.get_or_insert_with(Default::default).journal.push(msg.clone());
        let mut res = match sizes(&sc, &target).and_then(|sz| solve::report(&sc, &sz, &ctx.priors, ctx.full).map(|r| (r, sz))) {
            Ok((rep, sz)) => {
                sc.state = Some(rep.state);
                let mut o = rep.json;
                o["next"] = json!(next_step(ctx, &sc, &target, Some(&sz)));
                o
            }
            Err(e) => json!({ "ok": false, "waiting": e, "next": next_step(ctx, &sc, &target, None) }),
        };
        save(&target, &sc)?;
        res["changed"] = json!(msg);
        res["snaps"] = json!(list);
        res["picture"] = json!(out);
        return Ok(res);
    }
    let unsure: Vec<String> = snaps.iter().enumerate().filter(|(_, s)| !s.corner || s.warning.is_some()).map(|(i, _)| (i + 1).to_string()).collect();
    Ok(json!({
        "ok": true,
        "picture": out,
        "radius": radius,
        "snaps": list,
        "read": "Magenta: your pick and the search radius. Green: the corner chosen. Cyan: other corners in reach.",
        "next": if unsure.is_empty() {
            if is_img { "look at the picture; if each green cross is on the feature, pick \"to\"".to_string() } else { format!("look at the picture; if each green cross is on the feature, write them: sight snap {target} {view} <same picks> --apply <names>") }
        } else {
            format!("snaps {} need a decision (no corner, or two in reach): look at the picture, then snap again nearer with a smaller --r or keep the pick", unsure.join(", "))
        }
    }))
}
