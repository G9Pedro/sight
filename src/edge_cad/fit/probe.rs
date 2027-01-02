//! Subpixel edge localization along a normal, in image pixels.
use super::luma::Luma;
use crate::geom::V2;
use std::f64::consts::PI;

const STEP: f64 = 0.5;
const EXT: usize = 13;
const TAPS: usize = 29;

/// Margin in image pixels a probe of `range` needs inside the image.
pub(super) fn margin(range: f64) -> f64 {
    range + EXT as f64 * STEP + 3.0
}

#[derive(Clone, Copy)]
pub(super) struct Hit {
    pub offset: f64,
    /// Signed contrast along the normal.
    pub contrast: f64,
}

#[derive(Clone, Copy)]
pub(super) struct Query {
    pub at: V2,
    pub normal: V2,
    pub range: f64,
    pub prior: f64,
    /// Required gradient sign along the normal, 0 for any.
    pub sign: f64,
    pub ridge: bool,
}

pub(super) struct Prober<'a> {
    img: &'a Luma,
    floor: f64,
    window: [f64; TAPS],
    profile: Vec<f64>,
    grad: Vec<f64>,
}

impl<'a> Prober<'a> {
    pub(super) fn new(img: &'a Luma) -> Self {
        Prober {
            img,
            // The gradient of three averaged taps over 2 px; keep peaks well above noise.
            floor: (2.5 * img.noise).max(0.004),
            window: std::array::from_fn(|i| 0.5 + 0.5 * (PI * ((i as f64 - 14.0) * 0.25) / 3.75).cos()),
            profile: Vec::new(),
            grad: Vec::new(),
        }
    }

    pub(super) fn probe(&mut self, q: &Query) -> Option<Hit> {
        let m = ((q.range / STEP).round() as usize).max(2);
        let half = m + EXT;
        let mean = self.sample(q, half)?;
        // Dark regions carry less absolute contrast in linear light.
        let min_contrast = self.floor.max((0.08 * mean).min(0.03));
        let len = self.profile.len();
        self.grad.clear();
        self.grad.resize(len, 0.0);
        if q.ridge {
            return self.ridge(q, half, m, min_contrast);
        }
        for k in 2..len - 2 {
            self.grad[k] = self.profile[k + 2] - self.profile[k - 2];
        }
        let best = self.peak(q, half, m, 0.5 * min_contrast)?;
        let sign = if self.grad[best] > 0.0 { 1.0 } else { -1.0 };
        self.centroid(half, best, sign, q.range, min_contrast)
    }

    /// Fills the profile with three taps averaged across the normal. Returns its mean.
    fn sample(&mut self, q: &Query, half: usize) -> Option<f64> {
        let (w, h, data) = (self.img.width, self.img.height, &self.img.data);
        let ([u, v], [nx, ny]) = (q.at, q.normal);
        let reach = half as f64 * STEP;
        let ex = nx.abs() * reach + ny.abs() * 1.5 + 1.0;
        let ey = ny.abs() * reach + nx.abs() * 1.5 + 1.0;
        if !(u > ex && v > ey && u < w as f64 - 1.0 - ex && v < h as f64 - 1.0 - ey) {
            return None;
        }
        let (tx, ty) = (-ny * 1.5, nx * 1.5);
        let len = 2 * half + 1;
        self.profile.clear();
        let mut sum = 0.0;
        for k in 0..len {
            let s = (k as f64 - half as f64) * STEP;
            let (cx, cy) = (u + nx * s - tx, v + ny * s - ty);
            let mut a = 0.0;
            for t in 0..3 {
                let (x, y) = (cx + tx * f64::from(t), cy + ty * f64::from(t));
                let (i, j) = (x as usize, y as usize);
                let (fx, fy) = (x - i as f64, y - j as f64);
                let o = j * w + i;
                let lerp = |o: usize| {
                    let (l, r) = (f64::from(data[o]), f64::from(data[o + 1]));
                    l + (r - l) * fx
                };
                let top = lerp(o);
                a += top + (lerp(o + w) - top) * fy;
            }
            self.profile.push(a / 3.0);
            sum += a;
        }
        sum.is_finite().then_some(sum / (3.0 * len as f64))
    }

    fn peak(&self, q: &Query, half: usize, m: usize, floor: f64) -> Option<usize> {
        let g = &self.grad;
        let inv = 1.0 / (q.prior * q.prior);
        let (mut best, mut found) = (0.0, None);
        for k in half - m..=half + m {
            if q.sign != 0.0 && g[k] * q.sign <= 0.0 {
                continue;
            }
            let a = g[k].abs();
            if a < floor || a < g[k - 1].abs() || a < g[k + 1].abs() {
                continue;
            }
            let d = (k as f64 - half as f64) * STEP;
            let score = a / (1.0 + d * d * inv);
            if score > best {
                best = score;
                found = Some(k);
            }
        }
        found
    }

    fn at(&self, x: f64) -> f64 {
        let i = x as usize;
        self.profile[i] + (self.profile[i + 1] - self.profile[i]) * (x - i as f64)
    }

    /// Iterated centroid of the signed gradient under a raised-cosine window.
    fn centroid(&self, half: usize, best: usize, sign: f64, range: f64, min_contrast: f64) -> Option<Hit> {
        let mut c = (best as f64 - half as f64) * STEP;
        let mut contrast = 0.0;
        for _ in 0..6 {
            let (mut sw, mut sm) = (0.0, 0.0);
            let base = c / STEP + half as f64;
            for (i, weight) in self.window.iter().enumerate() {
                let q = (i as f64 - 14.0) * 0.25;
                let x = base + q / STEP;
                let a = (self.at(x + 1.5) - self.at(x - 1.5)) * sign * weight;
                sw += a;
                sm += a * q;
            }
            if sw <= 1e-9 {
                return None;
            }
            // Integrating a 1.5 px difference sampled every 0.25 px gives 6 times the step.
            contrast = (sw / 6.0) * 1.3;
            let step = (sm / sw).clamp(-1.5, 1.5);
            c += step * 1.3;
            if c.abs() > range + 1.5 {
                return None;
            }
            if step.abs() < 0.002 {
                break;
            }
        }
        (contrast >= min_contrast).then_some(Hit { offset: c, contrast: contrast * sign })
    }

    /// Response of a thin line: the smaller of the two opposite steps around `k`, signed.
    fn line(&self, k: usize, h: usize) -> f64 {
        let p = &self.profile;
        let (a, b) = (p[k] - p[k - h], p[k] - p[k + h]);
        if a * b <= 0.0 {
            0.0
        } else if a > 0.0 {
            a.min(b)
        } else {
            a.max(b)
        }
    }

    /// Thin bright or dark line up to about 5 px wide.
    fn ridge(&mut self, q: &Query, half: usize, m: usize, min_contrast: f64) -> Option<Hit> {
        for k in 10..self.profile.len() - 10 {
            let (a, b) = (self.line(k, 5), self.line(k, 9));
            self.grad[k] = if a.abs() > b.abs() { a } else { b };
        }
        let best = self.peak(q, half, m, min_contrast)?;
        let contrast = self.grad[best];
        let sign = contrast.signum();
        // Centroid of the excess over a linear background.
        let mut c = best as f64;
        for _ in 0..8 {
            let (lo, hi) = (self.at(c - 9.0), self.at(c + 9.0));
            let (mut sw, mut sm) = (0.0, 0.0);
            for i in -18..=18 {
                let o = f64::from(i) * 0.5;
                let bg = lo + (hi - lo) * (o + 9.0) / 18.0;
                let a = (self.at(c + o) - bg) * sign * (1.0 - (o / 9.5) * (o / 9.5));
                sw += a;
                sm += a * o;
            }
            if sw <= 1e-9 {
                return None;
            }
            let step = sm / sw;
            c += (1.3 * step).clamp(-3.0, 3.0);
            if (c - half as f64).abs() > m as f64 + 2.0 {
                return None;
            }
            if step.abs() < 0.004 {
                break;
            }
        }
        Some(Hit { offset: (c - half as f64) * STEP, contrast })
    }
}
