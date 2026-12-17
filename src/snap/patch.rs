//! Fit a blurred wedge or saddle intensity model to local pixels.
use super::{Fields, Gray};
use crate::geom::V2;

struct PatchFit {
    params: Vec<f64>,
    cost: f64,
    normal: Vec<Vec<f64>>,
}

pub(super) struct PatchMatch {
    pub(super) at: V2,
    pub(super) sigma_px: f64,
    pub(super) kind: &'static str,
    cost: f64,
}
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * (-x * x).exp();
    if x >= 0.0 {
        y
    } else {
        -y
    }
}

fn phi(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

#[derive(Clone, Copy)]
enum PatchKind {
    Wedge,
    Saddle,
}

struct Patch {
    xs: Vec<(f64, f64, f64, f64)>,
    kind: PatchKind,
}

impl Patch {
    fn model(&self, p: &[f64], x: f64, y: f64) -> f64 {
        let s = p[6].exp();
        let d1 = p[2].cos() * (x - p[0]) + p[2].sin() * (y - p[1]);
        let d2 = p[3].cos() * (x - p[0]) + p[3].sin() * (y - p[1]);
        let (p1, p2) = (phi(d1 / s), phi(d2 / s));
        match self.kind {
            PatchKind::Wedge => p[4] + (p[5] - p[4]) * p1 * p2,
            PatchKind::Saddle => {
                let u = 2.0 * p1 - 1.0;
                let v = 2.0 * p2 - 1.0;
                p[4] + p[5] * u * v
            }
        }
    }

    fn grad(&self, p: &[f64], x: f64, y: f64) -> (f64, [f64; 7]) {
        let s = p[6].exp();
        let (c1, s1, c2, s2) = (p[2].cos(), p[2].sin(), p[3].cos(), p[3].sin());
        let (dx, dy) = (x - p[0], y - p[1]);
        let (u1, u2) = ((c1 * dx + s1 * dy) / s, (c2 * dx + s2 * dy) / s);
        let (p1, p2) = (phi(u1), phi(u2));
        let k = 0.3989422804014327;
        let (q1, q2) = (k * (-0.5 * u1 * u1).exp(), k * (-0.5 * u2 * u2).exp());
        match self.kind {
            PatchKind::Wedge => {
                let a = p[5] - p[4];
                let m1 = a * q1 * p2 / s;
                let m2 = a * p1 * q2 / s;
                (
                    p[4] + a * p1 * p2,
                    [
                        -m1 * c1 - m2 * c2,
                        -m1 * s1 - m2 * s2,
                        m1 * (-s1 * dx + c1 * dy),
                        m2 * (-s2 * dx + c2 * dy),
                        1.0 - p1 * p2,
                        p1 * p2,
                        -a * (q1 * u1 * p2 + p1 * q2 * u2),
                    ],
                )
            }
            PatchKind::Saddle => {
                let f1 = 2.0 * p1 - 1.0;
                let f2 = 2.0 * p2 - 1.0;
                let a = p[5];
                let m1 = 2.0 * a * q1 * f2 / s;
                let m2 = 2.0 * a * f1 * q2 / s;
                (
                    p[4] + a * f1 * f2,
                    [
                        -m1 * c1 - m2 * c2,
                        -m1 * s1 - m2 * s2,
                        m1 * (-s1 * dx + c1 * dy),
                        m2 * (-s2 * dx + c2 * dy),
                        1.0,
                        f1 * f2,
                        -2.0 * a * (q1 * u1 * f2 + f1 * q2 * u2),
                    ],
                )
            }
        }
    }

    fn cost(&self, p: &[f64]) -> f64 {
        self.xs.iter().map(|&(x, y, v, w)| w * (self.model(p, x, y) - v).powi(2)).sum()
    }

    fn fit(&self, mut p: Vec<f64>) -> Option<PatchFit> {
        let n = p.len();
        let mut lam = 1e-3;
        let mut cost = self.cost(&p);
        let mut jtj = vec![vec![0.0; n]; n];
        for _ in 0..60 {
            jtj = vec![vec![0.0; n]; n];
            let mut jtr = vec![0.0; n];
            for &(x, y, v, w) in &self.xs {
                let (m0, g) = self.grad(&p, x, y);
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
                for (i, row) in a[..n].iter_mut().enumerate() {
                    row[i] *= 1.0 + lam;
                    row[i] += 1e-12;
                }
                let neg: Vec<f64> = jtr.iter().map(|x| -x).collect();
                let Some(d) = crate::linalg::solve_small(&a, &neg) else {
                    lam *= 10.0;
                    continue;
                };
                let q: Vec<f64> = p.iter().zip(&d).map(|(a, b)| a + b).collect();
                let c = self.cost(&q);
                if c < cost {
                    let step = (d[0] * d[0] + d[1] * d[1]).sqrt();
                    p = q;
                    cost = c;
                    lam = (lam * 0.3).max(1e-7);
                    improved = true;
                    if step < 1e-3 {
                        return Some(PatchFit { params: p, cost, normal: jtj });
                    }
                    break;
                }
                lam *= 10.0;
            }
            if !improved {
                break;
            }
        }
        Some(PatchFit { params: p, cost, normal: jtj })
    }
}

fn eval_patch_sigma(patch: &Patch, p: &[f64], cost: f64, jtj: &[Vec<f64>]) -> Option<f64> {
    let wsum: f64 = patch.xs.iter().map(|x| x.3).sum();
    let n_eff = wsum.powi(2) / patch.xs.iter().map(|x| x.3 * x.3).sum::<f64>().max(1e-12);
    let s2 = cost / wsum.max(1e-12) * n_eff / (n_eff - 7.0).max(1.0);
    let mut a = jtj.to_vec();
    for (i, row) in a[..7].iter_mut().enumerate() {
        row[i] += 1e-9;
    }
    let cx_ = crate::linalg::solve_small(&a, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])?;
    let cy_ = crate::linalg::solve_small(&a, &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])?;
    let scale = wsum / n_eff;
    let sig = ((cx_[0] + cy_[1]) / 2.0 * s2 * scale).max(0.0).sqrt();
    let _ = p;
    Some((sig * sig + 0.045 * 0.045).sqrt())
}

pub(super) fn model_fit(g: &Gray, f: &Fields, q0: [f64; 2], win: f64) -> Option<PatchMatch> {
    let r = (win + 2.0).ceil() as i64;
    let (cx, cy) = (q0[0].round() as i64, q0[1].round() as i64);
    let sw = 2.0 * (win * 0.8).powi(2);
    let mut xs = vec![];
    let mut hist360 = vec![0.0; 72];
    let mut hist180 = vec![0.0; 36];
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
            hist360[b0] += m2 * (1.0 - fr);
            hist360[(b0 + 1) % 72] += m2 * fr;
            let b180 = (a.rem_euclid(std::f64::consts::PI)) / std::f64::consts::PI * 36.0;
            let (bi0, fri) = (b180.floor() as usize % 36, b180 - b180.floor());
            hist180[bi0] += m2 * (1.0 - fri);
            hist180[(bi0 + 1) % 36] += m2 * fri;
        }
    }
    if xs.len() < 20 {
        return None;
    }
    let mut vals: Vec<f64> = xs.iter().map(|p| p.2).collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    let (lo, hi) = (vals[vals.len() / 10], vals[vals.len() * 9 / 10]);
    let mid = 0.5 * (lo + hi);
    let mut best_fit: Option<PatchMatch> = None;

    let sm360: Vec<f64> = (0..72)
        .map(|i| hist360[(i + 71) % 72] * 0.25 + hist360[i] * 0.5 + hist360[(i + 1) % 72] * 0.25)
        .collect();
    let mut peaks360: Vec<(usize, f64)> = (0..72)
        .filter(|&i| sm360[i] > sm360[(i + 71) % 72] && sm360[i] >= sm360[(i + 1) % 72])
        .map(|i| (i, sm360[i]))
        .collect();
    peaks360.sort_by(|a, b| b.1.total_cmp(&a.1));
    if let Some(&first) = peaks360.first() {
        if let Some(&second) = peaks360.iter().skip(1).find(|p| {
            let d = (p.0 as i64 - first.0 as i64).rem_euclid(72);
            d.min(72 - d) >= 4 && (d - 36).abs() >= 4
        }) {
            if second.1 >= 0.08 * first.1 {
                let ang = |i: usize| {
                    let (a, b, c) = (sm360[(i + 71) % 72], sm360[i], sm360[(i + 1) % 72]);
                    let den = a - 2.0 * b + c;
                    let off = if den.abs() > 1e-12 { 0.5 * (a - c) / den } else { 0.0 };
                    (i as f64 + 0.5 + off) / 72.0 * std::f64::consts::TAU
                };
                let (a1, a2) = (ang(first.0), ang(second.0));
                let patch = Patch { xs: xs.clone(), kind: PatchKind::Wedge };
                let (bright, all) = patch
                    .xs
                    .iter()
                    .fold((0.0, 0.0), |(b, t), p| (b + if p.2 > mid { p.3 } else { 0.0 }, t + p.3));
                let start = if bright < 0.5 * all {
                    vec![q0[0], q0[1], a1, a2, lo, hi, -0.5]
                } else {
                    vec![q0[0], q0[1], a1 + std::f64::consts::PI, a2 + std::f64::consts::PI, hi, lo, -0.5]
                };
                if let Some(PatchFit { params: p, cost, normal: jtj }) = patch.fit(start) {
                    let at = [p[0], p[1]];
                    let sep = ((p[2] - p[3]).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI).abs();
                    if ((at[0] - q0[0]).powi(2) + (at[1] - q0[1]).powi(2)).sqrt() <= 2.5
                        && p[6].exp() < 4.0
                        && (p[5] - p[4]).abs() >= 4.0
                        && sep <= std::f64::consts::PI * 0.92
                    {
                        if let Some(sig) = eval_patch_sigma(&patch, &p, cost, &jtj) {
                            best_fit = Some(PatchMatch { at, sigma_px: sig, cost, kind: "corner" });
                        }
                    }
                }
            }
        }
    }

    let sm180: Vec<f64> = (0..36)
        .map(|i| hist180[(i + 35) % 36] * 0.25 + hist180[i] * 0.5 + hist180[(i + 1) % 36] * 0.25)
        .collect();
    let mut peaks180: Vec<(usize, f64)> = (0..36)
        .filter(|&i| sm180[i] > sm180[(i + 35) % 36] && sm180[i] >= sm180[(i + 1) % 36])
        .map(|i| (i, sm180[i]))
        .collect();
    peaks180.sort_by(|a, b| b.1.total_cmp(&a.1));
    if let Some(&first) = peaks180.first() {
        let opp1 = (first.0 + 36) % 72;
        let has_bipolar = sm360[first.0] > 0.2 * sm360[opp1].max(sm360[first.0])
            && sm360[opp1] > 0.2 * sm360[opp1].max(sm360[first.0]);
        if has_bipolar {
            if let Some(&second) = peaks180.iter().skip(1).find(|p| {
                let d = (p.0 as i64 - first.0 as i64).rem_euclid(36);
                d.min(36 - d) >= 4
            }) {
                if second.1 >= 0.12 * first.1 {
                    let ang180 = |i: usize| {
                        let (a, b, c) = (sm180[(i + 35) % 36], sm180[i], sm180[(i + 1) % 36]);
                        let den = a - 2.0 * b + c;
                        let off = if den.abs() > 1e-12 { 0.5 * (a - c) / den } else { 0.0 };
                        (i as f64 + 0.5 + off) / 36.0 * std::f64::consts::PI
                    };
                    let (a1, a2) = (ang180(first.0), ang180(second.0));
                    let patch = Patch { xs, kind: PatchKind::Saddle };
                    let amp0 = 0.5 * (hi - lo);
                    for sign in [1.0, -1.0] {
                        let start = vec![q0[0], q0[1], a1, a2, mid, sign * amp0, -0.5];
                        if let Some(PatchFit { params: p, cost, normal: jtj }) = patch.fit(start) {
                            let at = [p[0], p[1]];
                            let sep = (p[2] - p[3]).sin().abs();
                            if ((at[0] - q0[0]).powi(2) + (at[1] - q0[1]).powi(2)).sqrt() <= 2.5
                                && p[6].exp() < 4.0
                                && p[5].abs() >= 3.0
                                && sep > 0.25
                                && best_fit.as_ref().is_none_or(|b| cost < 0.85 * b.cost)
                            {
                                if let Some(sig) = eval_patch_sigma(&patch, &p, cost, &jtj) {
                                    best_fit = Some(PatchMatch { at, sigma_px: sig, cost, kind: "saddle" });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    best_fit
}
