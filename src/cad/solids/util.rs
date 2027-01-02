//! Small numeric helpers shared by the solid fitter.
use crate::geom::{Rng, V2};
use crate::linalg::{chol_solve_lower, cholesky_lower_inplace};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

pub fn sub2(a: V2, b: V2) -> V2 {
    [a[0] - b[0], a[1] - b[1]]
}
pub fn add2(a: V2, b: V2, k: f64) -> V2 {
    [a[0] + k * b[0], a[1] + k * b[1]]
}
pub fn dot2(a: V2, b: V2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
pub fn len2(a: V2) -> f64 {
    a[0].hypot(a[1])
}
pub fn dist(a: V2, b: V2) -> f64 {
    len2(sub2(a, b))
}
pub fn unit2(a: V2) -> V2 {
    let l = len2(a);
    if l > 1e-300 {
        [a[0] / l, a[1] / l]
    } else {
        [0., 0.]
    }
}
pub fn perp(a: V2) -> V2 {
    [-a[1], a[0]]
}
pub fn heading(theta: f64) -> V2 {
    [theta.cos(), theta.sin()]
}
/// Into the frame turned by `theta`.
pub fn to_frame(p: V2, theta: f64) -> V2 {
    let u = heading(theta);
    [dot2(p, u), dot2(p, perp(u))]
}
pub fn from_frame(p: V2, theta: f64) -> V2 {
    let u = heading(theta);
    add2(add2([0., 0.], u, p[0]), perp(u), p[1])
}
/// Angle folded into [-45, 45) degrees.
pub fn fold90(a: f64) -> f64 {
    (a + FRAC_PI_4).rem_euclid(FRAC_PI_2) - FRAC_PI_4
}
pub fn wrap(a: f64) -> f64 {
    (a + PI).rem_euclid(TAU) - PI
}

pub fn pick(rng: &mut Rng, n: usize) -> usize {
    ((rng.next_f64() * n as f64) as usize).min(n.saturating_sub(1))
}

pub fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.;
    }
    let i = ((v.len() - 1) as f64 * q.clamp(0., 1.)).round() as usize;
    *v.select_nth_unstable_by(i, f64::total_cmp).1
}
pub fn median(v: &mut [f64]) -> f64 {
    quantile(v, 0.5)
}
pub fn median_of(it: impl Iterator<Item = f64>) -> f64 {
    median(&mut it.collect::<Vec<_>>())
}
/// Median absolute deviation scaled to a Gaussian sigma.
pub fn robust_sigma(v: &[f64]) -> f64 {
    let mut w = v.to_vec();
    let m = median(&mut w);
    w.iter_mut().for_each(|x| *x = (*x - m).abs());
    1.4826 * median(&mut w)
}
pub fn rms(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0., 0usize), |(s, n), x| (s + x * x, n + 1));
    (s / n.max(1) as f64).sqrt()
}
pub fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0., 0usize), |(s, n), x| (s + x, n + 1));
    s / n.max(1) as f64
}
/// The 1st to 99th percentile span along the longer plan axis.
pub fn extent(pts: impl Iterator<Item = V2> + Clone) -> f64 {
    let (lo, hi) = span2(pts, 0.01);
    (hi[0] - lo[0]).max(hi[1] - lo[1])
}
pub fn span2(pts: impl Iterator<Item = V2> + Clone, trim: f64) -> (V2, V2) {
    let (mut lo, mut hi) = ([0.; 2], [0.; 2]);
    for k in 0..2 {
        let mut v: Vec<f64> = pts.clone().map(|p| p[k]).collect();
        lo[k] = quantile(&mut v, trim);
        hi[k] = quantile(&mut v, 1. - trim);
    }
    (lo, hi)
}

/// Every k-th item so that about `n` remain.
pub fn thin<T: Clone>(v: &[T], n: usize) -> Vec<T> {
    if v.len() <= n {
        return v.to_vec();
    }
    (0..n).map(|i| v[i * v.len() / n].clone()).collect()
}

/// Cauchy weight.
pub fn weight(r: f64, s: f64) -> f64 {
    1. / (1. + (r / (2. * s)).powi(2))
}

/// Most populated run of occupied bins. Gaps of up to `bridge` bins are closed.
/// Returns the value range covered by that run.
pub fn main_run(v: &[f64], step: f64, share: f64, bridge: usize) -> (f64, f64) {
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if v.is_empty() {
        return (0., 0.);
    }
    let step = step.max((hi - lo) / 4000.).max(1e-12);
    let at = |x: f64| ((x - lo) / step) as usize;
    let mut h = vec![0usize; at(hi) + 1];
    v.iter().for_each(|x| h[at(*x)] += 1);
    let mut filled: Vec<f64> = h.iter().filter(|c| **c > 0).map(|c| *c as f64).collect();
    let floor = (share * median(&mut filled)).max(2.);
    let floor = if h.iter().any(|c| *c as f64 >= floor) { floor } else { 1. };
    let (mut best, mut best_mass) = ((0, h.len() - 1), 0);
    let mut run: Option<(usize, usize, usize)> = None;
    for (i, c) in h.iter().enumerate() {
        if (*c as f64) < floor {
            continue;
        }
        run = match run {
            Some((a, b, m)) if i - b <= bridge + 1 => Some((a, i, m + c)),
            other => {
                if let Some((a, b, m)) = other.filter(|r| r.2 > best_mass) {
                    (best, best_mass) = ((a, b), m);
                }
                Some((i, i, *c))
            }
        };
    }
    if let Some((a, b, _)) = run.filter(|r| r.2 > best_mass) {
        best = (a, b);
    }
    let inside = v.iter().copied().filter(|x| (best.0..=best.1).contains(&at(*x)));
    inside.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)))
}

/// Ends of a sampled extent where its density falls below `share` of the median.
pub fn dense_span(v: &[f64], step: f64, share: f64) -> (f64, f64) {
    let mut w = v.to_vec();
    let (lo, hi) = (quantile(&mut w, 0.005), quantile(&mut w, 0.995));
    if hi <= lo {
        return (lo, hi);
    }
    let n = (((hi - lo) / step) as usize).clamp(4, 60);
    let width = (hi - lo) / n as f64;
    let mut h = vec![0f64; n];
    for x in v.iter().filter(|x| (lo..=hi).contains(*x)) {
        h[(((*x - lo) / width) as usize).min(n - 1)] += 1.;
    }
    let floor = share * median(&mut h.clone());
    let a = h.iter().position(|c| *c >= floor && *c > 0.).unwrap_or(0);
    let b = h.iter().rposition(|c| *c >= floor && *c > 0.).unwrap_or(n - 1);
    let (a, b) = (lo + a as f64 * width, lo + (b + 1) as f64 * width);
    let mut kept: Vec<f64> = v.iter().copied().filter(|x| (a..=b).contains(x)).collect();
    (quantile(&mut kept, 0.01), quantile(&mut kept, 0.99))
}

/// Strongest modes of a 1D sample as (position, count within 2.5 sigma).
pub fn peaks(v: &[f64], s: f64, most: usize) -> Vec<(f64, usize)> {
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if v.is_empty() {
        return vec![];
    }
    let b = s.max((hi - lo) / 2000.).max(1e-12);
    let mut raw = vec![0f64; ((hi - lo) / b) as usize + 1];
    v.iter().for_each(|x| raw[((x - lo) / b) as usize] += 1.);
    let mut h: Vec<f64> = (0..raw.len())
        .map(|i| {
            raw[i] + 0.5 * if i > 0 { raw[i - 1] } else { 0. } + 0.5 * raw.get(i + 1).copied().unwrap_or(0.)
        })
        .collect();
    let top = h.iter().copied().fold(0., f64::max);
    let mut out = vec![];
    for _ in 0..most {
        let Some(i) = (0..h.len()).max_by(|a, b| h[*a].total_cmp(&h[*b])) else { break };
        if h[i] < 0.15 * top || h[i] <= 0. {
            break;
        }
        let mut c = lo + (i as f64 + 0.5) * b;
        let mut near = vec![];
        for _ in 0..4 {
            near = v.iter().copied().filter(|x| (x - c).abs() < 2.5 * s).collect();
            if near.len() < 3 {
                break;
            }
            c = median(&mut near);
        }
        out.push((c, near.len()));
        let reach = ((4. * s / b) as usize).max(4);
        let end = (i + reach + 1).min(h.len());
        h[i.saturating_sub(reach)..end].iter_mut().for_each(|x| *x = 0.);
    }
    out
}

/// Accumulated normal equations for a small least-squares problem.
#[derive(Clone)]
pub struct Normal {
    pub k: usize,
    pub a: Vec<f64>,
    pub g: Vec<f64>,
}

impl Normal {
    pub fn new(k: usize) -> Self {
        Normal { k, a: vec![0.; k * k], g: vec![0.; k] }
    }
    pub fn add(&mut self, j: &[f64], r: f64, w: f64) {
        for s in 0..self.k {
            self.g[s] -= w * j[s] * r;
            for t in 0..self.k {
                self.a[s * self.k + t] += w * j[s] * j[t];
            }
        }
    }
    fn factor(&self) -> Option<Vec<f64>> {
        let mut a = self.a.clone();
        for s in 0..self.k {
            a[s * self.k + s] = a[s * self.k + s] * (1. + 1e-10) + 1e-300;
        }
        cholesky_lower_inplace(self.k, &mut a).then_some(a)
    }
    pub fn solve(&self) -> Option<Vec<f64>> {
        Some(chol_solve_lower(self.k, &self.factor()?, &self.g))
    }
    pub fn inverse(&self) -> Option<Vec<f64>> {
        inverse(self.k, &self.factor()?)
    }
}

pub fn inverse(k: usize, l: &[f64]) -> Option<Vec<f64>> {
    let mut out = vec![0.; k * k];
    for c in 0..k {
        let mut e = vec![0.; k];
        e[c] = 1.;
        for (r, x) in chol_solve_lower(k, l, &e).into_iter().enumerate() {
            out[r * k + c] = x;
        }
    }
    out.iter().all(|x| x.is_finite()).then_some(out)
}

/// Row-major product of two square matrices.
pub fn matmul(k: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut o = vec![0.; k * k];
    for i in 0..k {
        for t in 0..k {
            let x = a[i * k + t];
            for j in 0..k {
                o[i * k + j] += x * b[t * k + j];
            }
        }
    }
    o
}
