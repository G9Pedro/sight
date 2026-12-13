use crate::auto_types::*;
use crate::ba::{self, prof, BaCamera, BaLens, BaObs, BaOptions, BaProblem};
use crate::geom::{cross, dot, mul3, mv3, norm, rodrigues, sub, tr3, unit, Rng};
use crate::linalg::{solve_small, sym_eig};
use rayon::prelude::*;
use std::collections::HashMap;

pub type M3 = [f64; 9];
pub type V3 = [f64; 3];
pub type V2 = [f64; 2];

pub const IDENTITY: M3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
const NONE: u32 = u32::MAX;

fn scale3(a: &V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn col(m: &M3, j: usize) -> V3 {
    [m[j], m[3 + j], m[6 + j]]
}

fn from_cols(a: &V3, b: &V3, c: &V3) -> M3 {
    [a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2]]
}

pub fn det3(m: &M3) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])
}

pub fn sym_eig3(m: &M3) -> ([f64; 3], [V3; 3]) {
    let mut a = *m;
    let mut v = IDENTITY;
    let scale = a.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
    for _ in 0..60 {
        let off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
        if off < 1e-30 * scale * scale {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[3 * p + q];
            if apq.abs() < 1e-300 {
                continue;
            }
            let theta = (a[3 * q + q] - a[3 * p + p]) / (2.0 * apq);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let akp = a[3 * k + p];
                let akq = a[3 * k + q];
                a[3 * k + p] = c * akp - s * akq;
                a[3 * k + q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let apk = a[3 * p + k];
                let aqk = a[3 * q + k];
                a[3 * p + k] = c * apk - s * aqk;
                a[3 * q + k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let vkp = v[3 * k + p];
                let vkq = v[3 * k + q];
                v[3 * k + p] = c * vkp - s * vkq;
                v[3 * k + q] = s * vkp + c * vkq;
            }
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&x, &y| a[4 * y].partial_cmp(&a[4 * x]).unwrap_or(std::cmp::Ordering::Equal));
    let vals = [a[4 * idx[0]], a[4 * idx[1]], a[4 * idx[2]]];
    let vecs = [col(&v, idx[0]), col(&v, idx[1]), col(&v, idx[2])];
    (vals, vecs)
}

fn any_perpendicular(u: &V3) -> V3 {
    let ax = if u[0].abs() < 0.6 { [1.0, 0.0, 0.0] } else if u[1].abs() < 0.6 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    unit(&cross(u, &ax))
}

pub fn svd3(a: &M3) -> (M3, V3, M3) {
    let ata = mul3(&tr3(a), a);
    let (_, ev) = sym_eig3(&ata);
    let v0 = unit(&ev[0]);
    let v1 = sub(&ev[1], &scale3(&v0, dot(&ev[1], &v0)));
    let v1 = if norm(&v1) > 1e-12 { unit(&v1) } else { any_perpendicular(&v0) };
    let v2 = cross(&v0, &v1);
    let av0 = mv3(a, &v0);
    let s0 = norm(&av0);
    let u0 = if s0 > 1e-300 { scale3(&av0, 1.0 / s0) } else { [1.0, 0.0, 0.0] };
    let av1 = mv3(a, &v1);
    let av1p = sub(&av1, &scale3(&u0, dot(&u0, &av1)));
    let s1 = norm(&av1p);
    let u1 = if s1 > 1e-14 * s0.max(1e-300) { scale3(&av1p, 1.0 / s1) } else { any_perpendicular(&u0) };
    let u2 = cross(&u0, &u1);
    let s2 = dot(&u2, &mv3(a, &v2));
    (from_cols(&u0, &u1, &u2), [s0, s1, s2], from_cols(&v0, &v1, &v2))
}

fn compose(u: &M3, s: &V3, v: &M3) -> M3 {
    let us = [u[0] * s[0], u[1] * s[1], u[2] * s[2], u[3] * s[0], u[4] * s[1], u[5] * s[2], u[6] * s[0], u[7] * s[1], u[8] * s[2]];
    mul3(&us, &tr3(v))
}

fn frob_normalize(m: &M3) -> M3 {
    let n = m.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    m.map(|x| x / n)
}

pub fn to_essential(f: &M3) -> M3 {
    let (u, _, v) = svd3(f);
    compose(&u, &[1.0, 1.0, 0.0], &v)
}

fn normalizer(p: &[V2]) -> M3 {
    let n = p.len().max(1) as f64;
    let cx = p.iter().map(|q| q[0]).sum::<f64>() / n;
    let cy = p.iter().map(|q| q[1]).sum::<f64>() / n;
    let d = p.iter().map(|q| (q[0] - cx).hypot(q[1] - cy)).sum::<f64>() / n;
    let s = if d > 1e-300 { std::f64::consts::SQRT_2 / d } else { 1.0 };
    [s, 0.0, -s * cx, 0.0, s, -s * cy, 0.0, 0.0, 1.0]
}

fn apply_h(t: &M3, p: &V2) -> V2 {
    let w = t[6] * p[0] + t[7] * p[1] + t[8];
    [(t[0] * p[0] + t[1] * p[1] + t[2]) / w, (t[3] * p[0] + t[4] * p[1] + t[5]) / w]
}

fn nullspace_rows(rows: &[[f64; 9]]) -> Option<[f64; 9]> {
    let mut m: Vec<[f64; 9]> = rows.to_vec();
    let nr = m.len();
    let scale = m.iter().flat_map(|r| r.iter()).map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
    let mut pivot_col = vec![usize::MAX; nr];
    let mut is_pivot = [false; 9];
    let mut r = 0;
    for c in 0..9 {
        if r >= nr {
            break;
        }
        let mut p = r;
        for i in r + 1..nr {
            if m[i][c].abs() > m[p][c].abs() {
                p = i;
            }
        }
        if m[p][c].abs() < 1e-11 * scale {
            continue;
        }
        m.swap(r, p);
        let pv = m[r][c];
        for k in 0..9 {
            m[r][k] /= pv;
        }
        for i in 0..nr {
            if i != r {
                let f = m[i][c];
                if f != 0.0 {
                    for k in 0..9 {
                        m[i][k] -= f * m[r][k];
                    }
                }
            }
        }
        pivot_col[r] = c;
        is_pivot[c] = true;
        r += 1;
    }
    let free = (0..9).filter(|&c| !is_pivot[c]).collect::<Vec<_>>();
    if free.len() != 1 {
        return None;
    }
    let fc = free[0];
    let mut x = [0.0; 9];
    x[fc] = 1.0;
    for i in 0..r {
        x[pivot_col[i]] = -m[i][fc];
    }
    Some(x)
}

pub fn eight_point(p1: &[V2], p2: &[V2], essential: bool) -> Option<M3> {
    let n = p1.len();
    if n < 8 || p2.len() != n {
        return None;
    }
    let t1 = normalizer(p1);
    let t2 = normalizer(p2);
    let rows: Vec<[f64; 9]> = p1
        .iter()
        .zip(p2)
        .map(|(a, b)| {
            let a = apply_h(&t1, a);
            let b = apply_h(&t2, b);
            [b[0] * a[0], b[0] * a[1], b[0], b[1] * a[0], b[1] * a[1], b[1], a[0], a[1], 1.0]
        })
        .collect();
    let f = if n == 8 {
        nullspace_rows(&rows)?
    } else {
        let mut ata = vec![vec![0.0; 9]; 9];
        for r in &rows {
            for i in 0..9 {
                for j in i..9 {
                    ata[i][j] += r[i] * r[j];
                }
            }
        }
        for i in 0..9 {
            for j in 0..i {
                ata[i][j] = ata[j][i];
            }
        }
        let (_, vecs) = sym_eig(&ata);
        let v = &vecs[0];
        [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]]
    };
    let (u, s, v) = svd3(&f);
    let fr = compose(&u, &[s[0], s[1], 0.0], &v);
    let out = mul3(&mul3(&tr3(&t2), &fr), &t1);
    let out = if essential { to_essential(&out) } else { out };
    let out = frob_normalize(&out);
    out.iter().all(|x| x.is_finite()).then_some(out)
}

#[inline]
pub fn sampson2(f: &M3, a: &V2, b: &V2) -> f64 {
    let fa = [f[0] * a[0] + f[1] * a[1] + f[2], f[3] * a[0] + f[4] * a[1] + f[5], f[6] * a[0] + f[7] * a[1] + f[8]];
    let ftb = [f[0] * b[0] + f[3] * b[1] + f[6], f[1] * b[0] + f[4] * b[1] + f[7]];
    let num = b[0] * fa[0] + b[1] * fa[1] + fa[2];
    let den = fa[0] * fa[0] + fa[1] * fa[1] + ftb[0] * ftb[0] + ftb[1] * ftb[1];
    if den <= 1e-300 {
        return f64::INFINITY;
    }
    num * num / den
}

pub struct RansacOut {
    pub model: M3,
    pub inliers: Vec<bool>,
    pub count: usize,
}

fn msac_score(f: &M3, p1: &[V2], p2: &[V2], thr2: f64) -> (f64, usize) {
    let mut s = 0.0;
    let mut c = 0;
    for (a, b) in p1.iter().zip(p2) {
        let e = sampson2(f, a, b);
        if e < thr2 {
            s += e;
            c += 1;
        } else {
            s += thr2;
        }
    }
    (s, c)
}

fn inlier_mask(f: &M3, p1: &[V2], p2: &[V2], thr2: f64) -> Vec<bool> {
    p1.iter().zip(p2).map(|(a, b)| sampson2(f, a, b) < thr2).collect()
}

fn sample_distinct(rng: &mut Rng, n: usize, k: usize, out: &mut Vec<usize>) {
    out.clear();
    while out.len() < k {
        let i = ((rng.next_f64() * n as f64) as usize).min(n - 1);
        if !out.contains(&i) {
            out.push(i);
        }
    }
}

fn ransac_iters(inlier_ratio: f64, k: i32, conf: f64, cap: usize) -> usize {
    let w = inlier_ratio.clamp(1e-6, 1.0 - 1e-12).powi(k);
    if w >= 1.0 - 1e-12 {
        return 1;
    }
    let n = ((1.0 - conf).ln() / (1.0 - w).ln()).ceil();
    if n.is_finite() && n > 0.0 {
        (n as usize).min(cap)
    } else {
        cap
    }
}

pub fn ransac_epipolar(p1: &[V2], p2: &[V2], thr: f64, seed: u64, essential: bool, max_iters: usize) -> Option<RansacOut> {
    let n = p1.len();
    if n < 8 {
        return None;
    }
    let thr2 = thr * thr;
    let mut rng = Rng::new(seed);
    let mut best: Option<(M3, f64, usize)> = None;
    let mut needed = max_iters;
    let mut sample = Vec::with_capacity(8);
    let mut it = 0;
    while it < needed.max(30).min(max_iters) {
        it += 1;
        sample_distinct(&mut rng, n, 8, &mut sample);
        let s1: Vec<V2> = sample.iter().map(|&i| p1[i]).collect();
        let s2: Vec<V2> = sample.iter().map(|&i| p2[i]).collect();
        let Some(f) = eight_point(&s1, &s2, essential) else { continue };
        let (score, count) = msac_score(&f, p1, p2, thr2);
        if best.as_ref().map_or(true, |b| score < b.1) {
            let mut cur = (f, score, count);
            if count >= 12 {
                for _ in 0..3 {
                    let mask = inlier_mask(&cur.0, p1, p2, thr2);
                    let i1: Vec<V2> = (0..n).filter(|&i| mask[i]).map(|i| p1[i]).collect();
                    let i2: Vec<V2> = (0..n).filter(|&i| mask[i]).map(|i| p2[i]).collect();
                    let Some(g) = eight_point(&i1, &i2, essential) else { break };
                    let (sc, c) = msac_score(&g, p1, p2, thr2);
                    if sc < cur.1 {
                        cur = (g, sc, c);
                    } else {
                        break;
                    }
                }
            }
            needed = ransac_iters(cur.2 as f64 / n as f64, 8, 0.9995, max_iters);
            best = Some(cur);
        }
    }
    let (f, _, _) = best?;
    let inliers = inlier_mask(&f, p1, p2, thr2);
    let count = inliers.iter().filter(|x| **x).count();
    Some(RansacOut { model: f, inliers, count })
}

pub fn midpoint_depths(r: &M3, t: &V3, a: &V2, b: &V2) -> (f64, f64, V3) {
    let d1 = [a[0], a[1], 1.0];
    let rt = tr3(r);
    let d2 = mv3(&rt, &[b[0], b[1], 1.0]);
    let c2 = scale3(&mv3(&rt, t), -1.0);
    let bb = c2;
    let a11 = dot(&d1, &d1);
    let a12 = dot(&d1, &d2);
    let a22 = dot(&d2, &d2);
    let r1 = dot(&d1, &bb);
    let r2 = dot(&d2, &bb);
    let det = -a11 * a22 + a12 * a12;
    if det.abs() < 1e-15 {
        return (0.0, 0.0, [0.0; 3]);
    }
    let l1 = (-r1 * a22 + a12 * r2) / det;
    let l2 = (a11 * r2 - a12 * r1) / det;
    let x1 = scale3(&d1, l1);
    let x2 = [c2[0] + l2 * d2[0], c2[1] + l2 * d2[1], c2[2] + l2 * d2[2]];
    (l1, l2, scale3(&[x1[0] + x2[0], x1[1] + x2[1], x1[2] + x2[2]], 0.5))
}

pub fn ray_angle(c1: &V3, c2: &V3, x: &V3) -> f64 {
    let a = unit(&sub(x, c1));
    let b = unit(&sub(x, c2));
    dot(&a, &b).clamp(-1.0, 1.0).acos()
}

pub fn decompose_essential(e: &M3) -> [(M3, V3); 4] {
    let (u, _, v) = svd3(e);
    let w = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let r1 = mul3(&mul3(&u, &w), &tr3(&v));
    let r2 = mul3(&mul3(&u, &tr3(&w)), &tr3(&v));
    let t = col(&u, 2);
    let nt = scale3(&t, -1.0);
    [(r1, t), (r1, nt), (r2, t), (r2, nt)]
}

pub fn pose_from_essential(e: &M3, p1: &[V2], p2: &[V2], mask: &[bool]) -> Option<(M3, V3, usize)> {
    let mut best: Option<(M3, V3, usize)> = None;
    for (r, t) in decompose_essential(e) {
        let mut good = 0;
        for i in 0..p1.len() {
            if !mask[i] {
                continue;
            }
            let (l1, l2, _) = midpoint_depths(&r, &t, &p1[i], &p2[i]);
            if l1 > 0.0 && l2 > 0.0 {
                good += 1;
            }
        }
        if best.as_ref().map_or(true, |b| good > b.2) {
            best = Some((r, t, good));
        }
    }
    best.filter(|b| b.2 > 0)
}

pub fn triangulate(obs: &[(M3, V3, V2)]) -> Option<V3> {
    if obs.len() < 2 {
        return None;
    }
    let mut ata = vec![vec![0.0; 4]; 4];
    for (r, t, x) in obs {
        let p = [[r[0], r[1], r[2], t[0]], [r[3], r[4], r[5], t[1]], [r[6], r[7], r[8], t[2]]];
        for (a, row_sel) in [(x[0], 0usize), (x[1], 1usize)] {
            let mut row = [0.0; 4];
            for k in 0..4 {
                row[k] = a * p[2][k] - p[row_sel][k];
            }
            let n = row.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
            for i in 0..4 {
                for j in 0..4 {
                    ata[i][j] += row[i] * row[j] / (n * n);
                }
            }
        }
    }
    let (_, vecs) = sym_eig(&ata);
    let v = &vecs[0];
    if v[3].abs() < 1e-14 {
        return None;
    }
    let x = [v[0] / v[3], v[1] / v[3], v[2] / v[3]];
    x.iter().all(|c| c.is_finite()).then_some(x)
}

fn poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

fn poly_add(a: &[f64], b: &[f64], kb: f64) -> Vec<f64> {
    let n = a.len().max(b.len());
    (0..n).map(|i| a.get(i).copied().unwrap_or(0.0) + kb * b.get(i).copied().unwrap_or(0.0)).collect()
}

fn poly_eval(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &k| acc * x + k)
}

pub fn real_roots(c: &[f64]) -> Vec<f64> {
    let maxc = c.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if !(maxc > 0.0) || !maxc.is_finite() {
        return vec![];
    }
    let mut deg = c.len() - 1;
    while deg > 0 && c[deg].abs() <= 1e-13 * maxc {
        deg -= 1;
    }
    match deg {
        0 => return vec![],
        1 => return vec![-c[0] / c[1]],
        2 => {
            let (a, b, cc) = (c[2], c[1], c[0]);
            let disc = b * b - 4.0 * a * cc;
            if disc < 0.0 {
                return vec![];
            }
            let s = disc.sqrt();
            let q = -0.5 * (b + b.signum() * s);
            let mut out = vec![];
            if q != 0.0 {
                out.push(cc / q);
            }
            if a != 0.0 {
                out.push(q / a);
            }
            return out;
        }
        _ => {}
    }
    let a: Vec<f64> = c[..=deg].iter().map(|x| x / c[deg]).collect();
    let mut z: Vec<(f64, f64)> = (0..deg)
        .map(|k| {
            let ang = 0.4 + 2.0 * std::f64::consts::PI * k as f64 / deg as f64;
            let rad = 1.0 + a.iter().take(deg).map(|x| x.abs()).fold(0.0, f64::max);
            (rad.sqrt() * ang.cos(), rad.sqrt() * ang.sin())
        })
        .collect();
    let cmul = |x: (f64, f64), y: (f64, f64)| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
    let cdiv = |x: (f64, f64), y: (f64, f64)| {
        let d = y.0 * y.0 + y.1 * y.1;
        ((x.0 * y.0 + x.1 * y.1) / d, (x.1 * y.0 - x.0 * y.1) / d)
    };
    for _ in 0..500 {
        let mut change: f64 = 0.0;
        for k in 0..deg {
            let mut p = (1.0, 0.0);
            for i in (0..deg).rev() {
                p = cmul(p, z[k]);
                p.0 += a[i];
            }
            let mut q = (1.0, 0.0);
            for j in 0..deg {
                if j != k {
                    q = cmul(q, (z[k].0 - z[j].0, z[k].1 - z[j].1));
                }
            }
            if q.0 == 0.0 && q.1 == 0.0 {
                q = (1e-12, 0.0);
            }
            let d = cdiv(p, q);
            z[k] = (z[k].0 - d.0, z[k].1 - d.1);
            change = change.max(d.0.abs() + d.1.abs());
        }
        if change < 1e-15 {
            break;
        }
    }
    let dc: Vec<f64> = (1..=deg).map(|i| i as f64 * c[i]).collect();
    z.iter()
        .filter(|r| r.1.abs() < 1e-6 * (1.0 + r.0.abs()))
        .map(|r| {
            let mut x = r.0;
            for _ in 0..4 {
                let d = poly_eval(&dc, x);
                if d.abs() < 1e-300 {
                    break;
                }
                x -= poly_eval(&c[..=deg], x) / d;
            }
            x
        })
        .filter(|x| x.is_finite())
        .collect()
}

pub fn kabsch(world: &[V3], cam: &[V3]) -> (M3, V3) {
    let n = world.len().max(1) as f64;
    let mut pw = [0.0; 3];
    let mut pc = [0.0; 3];
    for (a, b) in world.iter().zip(cam) {
        for k in 0..3 {
            pw[k] += a[k] / n;
            pc[k] += b[k] / n;
        }
    }
    let mut h = [0.0; 9];
    for (a, b) in world.iter().zip(cam) {
        let da = sub(a, &pw);
        let db = sub(b, &pc);
        for i in 0..3 {
            for j in 0..3 {
                h[3 * i + j] += da[i] * db[j];
            }
        }
    }
    let (u, _, v) = svd3(&h);
    let r = mul3(&v, &tr3(&u));
    let t = sub(&pc, &mv3(&r, &pw));
    (r, t)
}

pub fn p3p(bear: &[V3; 3], world: &[V3; 3]) -> Vec<(M3, V3)> {
    let j = [unit(&bear[0]), unit(&bear[1]), unit(&bear[2])];
    let a = norm(&sub(&world[1], &world[2]));
    let b = norm(&sub(&world[0], &world[2]));
    let c = norm(&sub(&world[0], &world[1]));
    if a < 1e-12 || b < 1e-12 || c < 1e-12 {
        return vec![];
    }
    let ca = dot(&j[1], &j[2]);
    let cb = dot(&j[0], &j[2]);
    let cg = dot(&j[0], &j[1]);
    let b2 = b * b;
    let k = (a * a - c * c) / b2;
    let q = c * c / b2;
    let nn = [1.0 + k, -2.0 * k * cb, k - 1.0];
    let dd = [2.0 * cg, -2.0 * ca];
    let qq = [q, -2.0 * q * cb, q];
    let d2 = poly_mul(&dd, &dd);
    let n2 = poly_mul(&nn, &nn);
    let nd = poly_mul(&nn, &dd);
    let qd2 = poly_mul(&qq, &d2);
    let poly = poly_add(&poly_add(&poly_add(&d2, &n2, 1.0), &nd, -2.0 * cg), &qd2, -1.0);
    let mut out = vec![];
    for v in real_roots(&poly) {
        if !(v > 0.0) {
            continue;
        }
        let den_u = 2.0 * (cg - v * ca);
        if den_u.abs() < 1e-12 {
            continue;
        }
        let u = poly_eval(&nn, v) / den_u;
        let den = 1.0 + v * v - 2.0 * v * cb;
        if !(den > 0.0) || !(u > 0.0) {
            continue;
        }
        let s1 = b / den.sqrt();
        let s = [s1, u * s1, v * s1];
        let pc = [scale3(&j[0], s[0]), scale3(&j[1], s[1]), scale3(&j[2], s[2])];
        let err = (norm(&sub(&pc[1], &pc[2])) - a).abs() + (norm(&sub(&pc[0], &pc[2])) - b).abs() + (norm(&sub(&pc[0], &pc[1])) - c).abs();
        if !(err < 1e-4 * (a + b + c)) {
            continue;
        }
        let (r, t) = kabsch(world, &pc);
        if r.iter().chain(t.iter()).all(|x| x.is_finite()) {
            out.push((r, t));
        }
    }
    out
}

fn reproj_norm(r: &M3, t: &V3, x: &V3, obs: &V2) -> Option<f64> {
    let c = [r[0] * x[0] + r[1] * x[1] + r[2] * x[2] + t[0], r[3] * x[0] + r[4] * x[1] + r[5] * x[2] + t[1], r[6] * x[0] + r[7] * x[1] + r[8] * x[2] + t[2]];
    if !(c[2] > 1e-12) {
        return None;
    }
    Some((c[0] / c[2] - obs[0]).hypot(c[1] / c[2] - obs[1]))
}

pub fn refine_pose(r: &mut M3, t: &mut V3, pts: &[V3], obs: &[V2], f: f64, huber_px: f64, iters: usize) {
    let cost = |r: &M3, t: &V3| -> f64 {
        pts.iter()
            .zip(obs)
            .map(|(x, o)| match reproj_norm(r, t, x, o) {
                Some(e) => {
                    let e = e * f;
                    if e <= huber_px {
                        e * e
                    } else {
                        2.0 * huber_px * e - huber_px * huber_px
                    }
                }
                None => 1e3 * huber_px * huber_px,
            })
            .sum()
    };
    let mut cur = cost(r, t);
    let mut lambda = 1e-3;
    for _ in 0..iters {
        let mut h = vec![vec![0.0; 6]; 6];
        let mut g = vec![0.0; 6];
        for (x, o) in pts.iter().zip(obs) {
            let rx = mv3(r, x);
            let c = [rx[0] + t[0], rx[1] + t[1], rx[2] + t[2]];
            if !(c[2] > 1e-12) {
                continue;
            }
            let z = c[2];
            let res = [f * (c[0] / z - o[0]), f * (c[1] / z - o[1])];
            let e = res[0].hypot(res[1]);
            let w = if e <= huber_px { 1.0 } else { huber_px / e };
            let dn = [[f / z, 0.0, -f * c[0] / (z * z)], [0.0, f / z, -f * c[1] / (z * z)]];
            let mut j = [[0.0; 6]; 2];
            for row in 0..2 {
                let gg = dn[row];
                j[row][0] = gg[2] * rx[1] - gg[1] * rx[2];
                j[row][1] = gg[0] * rx[2] - gg[2] * rx[0];
                j[row][2] = gg[1] * rx[0] - gg[0] * rx[1];
                j[row][3] = gg[0];
                j[row][4] = gg[1];
                j[row][5] = gg[2];
            }
            for a in 0..6 {
                g[a] += w * (j[0][a] * res[0] + j[1][a] * res[1]);
                for b in 0..6 {
                    h[a][b] += w * (j[0][a] * j[0][b] + j[1][a] * j[1][b]);
                }
            }
        }
        let mut accepted = false;
        for _ in 0..6 {
            let mut hd = h.clone();
            for a in 0..6 {
                hd[a][a] += lambda * h[a][a].max(1e-9);
            }
            let ng: Vec<f64> = g.iter().map(|v| -v).collect();
            let Some(d) = solve_small(&hd, &ng) else {
                lambda *= 10.0;
                continue;
            };
            let nr = mul3(&rodrigues(&[d[0], d[1], d[2]]), r);
            let nt = [t[0] + d[3], t[1] + d[4], t[2] + d[5]];
            let c = cost(&nr, &nt);
            if c < cur {
                let rel = (cur - c) / cur.max(1e-300);
                *r = nr;
                *t = nt;
                cur = c;
                lambda = (lambda * 0.3).max(1e-9);
                accepted = rel > 1e-10;
                break;
            }
            lambda *= 10.0;
        }
        if !accepted {
            break;
        }
    }
}

pub fn lens_groups(packet: &IngestedPacket) -> Vec<usize> {
    let shared = packet.intrinsics.is_some();
    let mut keys: Vec<(u32, u32, Option<String>)> = vec![];
    packet
        .frames
        .iter()
        .map(|f| {
            let k = (f.width, f.height, if shared { None } else { f.take.clone() });
            match keys.iter().position(|x| *x == k) {
                Some(i) => i,
                None => {
                    keys.push(k);
                    keys.len() - 1
                }
            }
        })
        .collect()
}

pub fn lens_from_intrinsics(k: &Intrinsics, w: u32, h: u32) -> [f64; 7] {
    let s = if k.width > 0 && w > 0 { w as f64 / k.width as f64 } else { 1.0 };
    let sy = if k.height > 0 && h > 0 { h as f64 / k.height as f64 } else { 1.0 };
    [k.focal * s, (k.cx + 0.5) * s - 0.5, (k.cy + 0.5) * sy - 0.5, k.k1, k.k2, k.p1, k.p2]
}

#[derive(Clone)]
struct View {
    px: Vec<V2>,
    norm: Vec<V2>,
    track: Vec<u32>,
    lens: usize,
    reg: bool,
    r: M3,
    t: V3,
    fail_count: usize,
}

#[derive(Clone)]
struct Track {
    obs: Vec<(u32, u32)>,
    xyz: V3,
    has: bool,
    active: Vec<bool>,
    tried_with: u32,
}

#[derive(Clone)]
struct Recon {
    views: Vec<View>,
    lenses: Vec<[f64; 7]>,
    focal_priors: Vec<f64>,
    lens_dims: Vec<(f64, f64)>,
    lens_known: bool,
    tracks: Vec<Track>,
    order: Vec<usize>,
    thr_px: f64,
    min_angle: f64,
    last_global: usize,
    seed: u64,
}

fn build_tracks(nframes: usize, kp_counts: &[usize], matches: &[MatchPair]) -> Vec<Track> {
    let mut off = vec![0usize; nframes + 1];
    for i in 0..nframes {
        off[i + 1] = off[i] + kp_counts[i];
    }
    let total = off[nframes];
    let mut parent: Vec<u32> = (0..total as u32).collect();
    let mut linked = vec![false; total];
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            let gp = p[p[x as usize] as usize];
            p[x as usize] = gp;
            x = gp;
        }
        x
    }
    let words = nframes / 64 + 1;
    let mut sets: HashMap<u32, Vec<u64>> = HashMap::new();
    let mut frame_of = vec![0u32; total];
    for f in 0..nframes {
        for k in off[f]..off[f + 1] {
            frame_of[k] = f as u32;
        }
    }
    let single = |f: u32| -> Vec<u64> {
        let mut v = vec![0u64; words];
        v[f as usize / 64] |= 1u64 << (f % 64);
        v
    };
    let mut order: Vec<usize> = (0..matches.len()).collect();
    order.sort_by(|&a, &b| matches[b].correspondences.len().cmp(&matches[a].correspondences.len()).then(a.cmp(&b)));
    for &mi in &order {
        let m = &matches[mi];
        if m.i >= nframes || m.j >= nframes || m.i == m.j {
            continue;
        }
        for c in &m.correspondences {
            if c[0] as usize >= kp_counts[m.i] || c[1] as usize >= kp_counts[m.j] {
                continue;
            }
            let a = (off[m.i] + c[0] as usize) as u32;
            let b = (off[m.j] + c[1] as usize) as u32;
            let ra = find(&mut parent, a);
            let rb = find(&mut parent, b);
            if ra == rb {
                continue;
            }
            let sa = sets.remove(&ra).unwrap_or_else(|| single(frame_of[ra as usize]));
            let sb = sets.remove(&rb).unwrap_or_else(|| single(frame_of[rb as usize]));
            if sa.iter().zip(&sb).any(|(x, y)| x & y != 0) {
                sets.insert(ra, sa);
                sets.insert(rb, sb);
                continue;
            }
            let merged: Vec<u64> = sa.iter().zip(&sb).map(|(x, y)| x | y).collect();
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            parent[hi as usize] = lo;
            sets.insert(lo, merged);
            linked[a as usize] = true;
            linked[b as usize] = true;
        }
    }
    let mut groups: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for node in 0..total {
        if !linked[node] {
            continue;
        }
        let r = find(&mut parent, node as u32);
        groups.entry(r).or_default().push((frame_of[node], (node - off[frame_of[node] as usize]) as u32));
    }
    let mut roots: Vec<u32> = groups.keys().copied().collect();
    roots.sort_unstable();
    let mut tracks = vec![];
    for r in roots {
        let mut obs = groups.remove(&r).unwrap_or_default();
        obs.sort_unstable();
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for o in &obs {
            *counts.entry(o.0).or_default() += 1;
        }
        obs.retain(|o| counts[&o.0] == 1);
        if obs.len() >= 2 {
            let n = obs.len();
            tracks.push(Track { obs, xyz: [0.0; 3], has: false, active: vec![false; n], tried_with: 0 });
        }
    }
    tracks
}

impl Recon {
    fn new(packet: &IngestedPacket, features: &[FeatureSet], tracks: &[Track], focal: Option<f64>, seed: u64) -> Recon {
        let n = packet.frames.len();
        let groups = lens_groups(packet);
        let ng = groups.iter().copied().max().map_or(0, |m| m + 1);
        let mut lenses = vec![[0.0; 7]; ng];
        let mut dims = vec![(1.0, 1.0); ng];
        for (fi, f) in packet.frames.iter().enumerate() {
            let g = groups[fi];
            dims[g] = (f.width as f64, f.height as f64);
            lenses[g] = match &packet.intrinsics {
                Some(k) => lens_from_intrinsics(k, f.width, f.height),
                None => {
                    let d = f.width.max(f.height) as f64;
                    [focal.unwrap_or(1.2 * d), (f.width as f64 - 1.0) / 2.0, (f.height as f64 - 1.0) / 2.0, 0.0, 0.0, 0.0, 0.0]
                }
            };
        }
        let mut by_frame: Vec<Option<&FeatureSet>> = vec![None; n];
        for fs in features {
            if fs.frame_idx < n {
                by_frame[fs.frame_idx] = Some(fs);
            }
        }
        let mut views: Vec<View> = (0..n)
            .map(|i| {
                let px: Vec<V2> = by_frame[i].map(|fs| fs.keypoints.iter().map(|k| [k.x as f64, k.y as f64]).collect()).unwrap_or_default();
                let m = px.len();
                View { px, norm: vec![], track: vec![NONE; m], lens: groups[i], reg: false, r: IDENTITY, t: [0.0; 3], fail_count: 0 }
            })
            .collect();
        for (ti, t) in tracks.iter().enumerate() {
            for &(f, k) in &t.obs {
                views[f as usize].track[k as usize] = ti as u32;
            }
        }
        let d = packet.frames.iter().map(|f| f.width.max(f.height)).max().unwrap_or(1000) as f64;
        let thr_px = if packet.intrinsics.is_some() { (0.003 * d).max(2.0) } else { (0.006 * d).max(3.0) };
        let mut r = Recon { views, focal_priors: lenses.iter().map(|l| l[0]).collect(), lenses, lens_dims: dims, lens_known: packet.intrinsics.is_some(), tracks: tracks.to_vec(), order: vec![], thr_px, min_angle: 1.5f64.to_radians(), last_global: 0, seed };
        r.update_norm();
        r
    }

    fn update_norm(&mut self) {
        let lenses = self.lenses.clone();
        self.views.par_iter_mut().for_each(|v| {
            let l = lenses[v.lens];
            v.norm = v.px.iter().map(|p| ba::undistort(&l, *p)).collect();
        });
    }

    fn focal(&self, v: usize) -> f64 {
        self.lenses[self.views[v].lens][0]
    }

    fn center(&self, v: usize) -> V3 {
        camera_center_from_w2c(&self.views[v].r, &self.views[v].t)
    }

    fn registered(&self) -> usize {
        self.order.len()
    }

    fn err_px(&self, v: usize, kp: usize, x: &V3) -> f64 {
        let view = &self.views[v];
        match ba::project_px(&view.r, &view.t, &self.lenses[view.lens], x) {
            Some(q) => (q[0] - view.px[kp][0]).hypot(q[1] - view.px[kp][1]),
            None => f64::INFINITY,
        }
    }

    fn max_angle(&self, x: &V3, views: &[usize]) -> f64 {
        let centers: Vec<V3> = views.iter().map(|&v| self.center(v)).collect();
        let mut best: f64 = 0.0;
        for a in 0..centers.len() {
            for b in a + 1..centers.len() {
                best = best.max(ray_angle(&centers[a], &centers[b], x));
            }
        }
        best
    }

    fn triangulate_track(&mut self, ti: usize) -> bool {
        let reg: Vec<(usize, usize, usize)> = self.tracks[ti]
            .obs
            .iter()
            .enumerate()
            .filter(|(_, o)| self.views[o.0 as usize].reg)
            .map(|(k, o)| (k, o.0 as usize, o.1 as usize))
            .collect();
        self.tracks[ti].tried_with = reg.len() as u32;
        if reg.len() < 2 {
            return false;
        }
        let tri = |sel: &[(usize, usize, usize)]| -> Option<V3> {
            let obs: Vec<(M3, V3, V2)> = sel.iter().map(|&(_, v, k)| (self.views[v].r, self.views[v].t, self.views[v].norm[k])).collect();
            triangulate(&obs)
        };
        let inliers_of = |x: &V3| -> Vec<(usize, usize, usize)> { reg.iter().copied().filter(|&(_, v, k)| self.err_px(v, k, x) < self.thr_px).collect() };
        let mut best: Option<(V3, Vec<(usize, usize, usize)>)> = None;
        if let Some(x) = tri(&reg) {
            let inl = inliers_of(&x);
            if inl.len() == reg.len() {
                best = Some((x, inl));
            } else if inl.len() >= 2 {
                best = Some((x, inl));
            }
        }
        if best.as_ref().map_or(true, |b| b.1.len() < reg.len()) {
            let mut tried = 0;
            'outer: for a in 0..reg.len() {
                for b in a + 1..reg.len() {
                    tried += 1;
                    if tried > 40 {
                        break 'outer;
                    }
                    let Some(x) = tri(&[reg[a], reg[b]]) else { continue };
                    let inl = inliers_of(&x);
                    if inl.len() >= 2 && best.as_ref().map_or(true, |bb| inl.len() > bb.1.len()) {
                        best = Some((x, inl));
                    }
                }
            }
        }
        let Some((mut x, mut inl)) = best else { return false };
        if inl.len() < reg.len() {
            if let Some(y) = tri(&inl) {
                let inl2 = inliers_of(&y);
                if inl2.len() >= inl.len() {
                    x = y;
                    inl = inl2;
                }
            }
        }
        if inl.len() < 2 {
            return false;
        }
        let vs: Vec<usize> = inl.iter().map(|o| o.1).collect();
        if self.max_angle(&x, &vs) < self.min_angle {
            return false;
        }
        let t = &mut self.tracks[ti];
        t.xyz = x;
        t.has = true;
        for a in t.active.iter_mut() {
            *a = false;
        }
        for o in inl {
            t.active[o.0] = true;
        }
        true
    }

    fn extend_track(&mut self, ti: usize, v: usize) {
        let x = self.tracks[ti].xyz;
        let Some(k) = self.tracks[ti].obs.iter().position(|o| o.0 as usize == v) else { return };
        let kp = self.tracks[ti].obs[k].1 as usize;
        if self.err_px(v, kp, &x) < self.thr_px {
            self.tracks[ti].active[k] = true;
        }
    }

    fn add_view_points(&mut self, v: usize) {
        let tids: Vec<u32> = self.views[v].track.iter().copied().filter(|&t| t != NONE).collect();
        for t in tids {
            let t = t as usize;
            if self.tracks[t].has {
                self.extend_track(t, v);
            } else {
                self.triangulate_track(t);
            }
        }
    }

    fn evaluate_pair(&self, m: &MatchPair) -> Option<(f64, M3, V3)> {
        let (i, j) = (m.i, m.j);
        if self.views[i].norm.is_empty() || self.views[j].norm.is_empty() {
            return None;
        }
        let p1: Vec<V2> = m.correspondences.iter().map(|c| self.views[i].norm[c[0] as usize]).collect();
        let p2: Vec<V2> = m.correspondences.iter().map(|c| self.views[j].norm[c[1] as usize]).collect();
        let f = 0.5 * (self.focal(i) + self.focal(j));
        let thr = self.thr_px / f;
        let rs = ransac_epipolar(&p1, &p2, thr, self.seed ^ ((i as u64) << 32 | j as u64), true, 2000)?;
        let (r, t, _) = pose_from_essential(&rs.model, &p1, &p2, &rs.inliers)?;
        let mut angles = vec![];
        let c2 = scale3(&mv3(&tr3(&r), &t), -1.0);
        for k in 0..p1.len() {
            if !rs.inliers[k] {
                continue;
            }
            let (l1, l2, x) = midpoint_depths(&r, &t, &p1[k], &p2[k]);
            if l1 > 0.0 && l2 > 0.0 {
                angles.push(ray_angle(&[0.0; 3], &c2, &x));
            }
        }
        let min_support = if self.lens_known { 20 } else { 30 };
        if angles.len() < min_support {
            return None;
        }
        let good = angles.iter().filter(|&&a| a >= self.min_angle).count();
        angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = angles[angles.len() / 2];
        if good < min_support || med < 0.75 * self.min_angle {
            return None;
        }
        let score = good as f64 * (med / 4f64.to_radians()).min(1.0);
        Some((score, r, t))
    }

    fn init_from(&mut self, i: usize, j: usize, r: M3, t: V3) -> bool {
        let tn = unit(&t);
        self.views[i].reg = true;
        self.views[i].r = IDENTITY;
        self.views[i].t = [0.0; 3];
        self.views[j].reg = true;
        self.views[j].r = r;
        self.views[j].t = tn;
        self.order = vec![i, j];
        let tids: Vec<u32> = self.views[i].track.iter().copied().filter(|&t| t != NONE).collect();
        for ti in tids {
            self.triangulate_track(ti as usize);
        }
        if self.point_count() < 20 {
            return false;
        }
        self.run_ba(true, None, false, 20);
        self.filter();
        self.point_count() >= 20
    }

    fn point_count(&self) -> usize {
        self.tracks.iter().filter(|t| t.has).count()
    }

    fn resect(&mut self, v: usize, min_inliers: usize) -> bool {
        let mut pts: Vec<V3> = vec![];
        let mut obs: Vec<V2> = vec![];
        for (k, &ti) in self.views[v].track.iter().enumerate() {
            if ti != NONE && self.tracks[ti as usize].has {
                pts.push(self.tracks[ti as usize].xyz);
                obs.push(self.views[v].norm[k]);
            }
        }
        let n = pts.len();
        if n < min_inliers.max(6) {
            return false;
        }
        let f = self.focal(v);
        let thr = self.thr_px / f;
        let bear: Vec<V3> = obs.iter().map(|o| unit(&[o[0], o[1], 1.0])).collect();
        let mut rng = Rng::new(self.seed ^ (v as u64).wrapping_mul(7919) ^ (n as u64) << 20);
        let mut best: Option<(M3, V3, f64, usize)> = None;
        let mut needed = 3000usize;
        let mut it = 0;
        let mut sample = Vec::with_capacity(3);
        let score = |r: &M3, t: &V3| -> (f64, usize) {
            let mut s = 0.0;
            let mut c = 0;
            for (x, o) in pts.iter().zip(&obs) {
                match reproj_norm(r, t, x, o) {
                    Some(e) if e < thr => {
                        s += e * e;
                        c += 1;
                    }
                    _ => s += thr * thr,
                }
            }
            (s, c)
        };
        while it < needed.clamp(50, 3000) {
            it += 1;
            sample_distinct(&mut rng, n, 3, &mut sample);
            let b = [bear[sample[0]], bear[sample[1]], bear[sample[2]]];
            let w = [pts[sample[0]], pts[sample[1]], pts[sample[2]]];
            for (r, t) in p3p(&b, &w) {
                let (s, c) = score(&r, &t);
                if best.as_ref().map_or(true, |bb| s < bb.2) {
                    best = Some((r, t, s, c));
                    needed = ransac_iters(c as f64 / n as f64, 3, 0.9999, 3000);
                }
            }
        }
        let Some((mut r, mut t, _, _)) = best else { return false };
        for _ in 0..2 {
            let mask: Vec<bool> = pts.iter().zip(&obs).map(|(x, o)| reproj_norm(&r, &t, x, o).map_or(false, |e| e < thr)).collect();
            let ip: Vec<V3> = (0..n).filter(|&i| mask[i]).map(|i| pts[i]).collect();
            let io: Vec<V2> = (0..n).filter(|&i| mask[i]).map(|i| obs[i]).collect();
            if ip.len() < 6 {
                return false;
            }
            refine_pose(&mut r, &mut t, &ip, &io, f, 0.5 * self.thr_px, 20);
        }
        let count = pts.iter().zip(&obs).filter(|(x, o)| reproj_norm(&r, &t, x, o).map_or(false, |e| e < thr)).count();
        if count < min_inliers || (count as f64) < 0.15 * n as f64 {
            return false;
        }
        let view = &mut self.views[v];
        view.r = r;
        view.t = t;
        view.reg = true;
        self.order.push(v);
        self.add_view_points(v);
        true
    }

    fn register_next(&mut self, min_inliers: usize) -> Option<usize> {
        let mut cands: Vec<(usize, usize)> = (0..self.views.len())
            .filter(|&v| !self.views[v].reg && !self.views[v].px.is_empty())
            .map(|v| (v, self.views[v].track.iter().filter(|&&t| t != NONE && self.tracks[t as usize].has).count()))
            .filter(|&(v, c)| c >= min_inliers && c >= self.views[v].fail_count + 8)
            .collect();
        cands.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        for &(v, c) in cands.iter().take(4) {
            if self.resect(v, min_inliers) {
                return Some(v);
            }
            self.views[v].fail_count = c;
        }
        None
    }

    fn covisible_window(&self, v: usize, size: usize) -> Vec<usize> {
        let mut shared: HashMap<usize, usize> = HashMap::new();
        for &ti in &self.views[v].track {
            if ti == NONE {
                continue;
            }
            let t = &self.tracks[ti as usize];
            if !t.has {
                continue;
            }
            for (k, o) in t.obs.iter().enumerate() {
                if t.active[k] && o.0 as usize != v {
                    *shared.entry(o.0 as usize).or_default() += 1;
                }
            }
        }
        let mut s: Vec<(usize, usize)> = shared.into_iter().collect();
        s.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut w = vec![v];
        w.extend(s.into_iter().take(size).map(|x| x.0));
        w
    }

    fn run_ba(&mut self, global: bool, window: Option<&[usize]>, lens_free: bool, iters: usize) {
        self.run_ba_with_huber(global, window, lens_free, iters, 0.5 * self.thr_px);
    }

    fn run_ba_with_huber(&mut self, global: bool, window: Option<&[usize]>, lens_free: bool, iters: usize, huber_px: f64) {
        let in_window: Vec<bool> = match window {
            Some(w) => {
                let mut m = vec![false; self.views.len()];
                for &v in w {
                    m[v] = true;
                }
                m
            }
            None => self.views.iter().map(|v| v.reg).collect(),
        };
        let mut prob = BaProblem::default();
        let mut cam_of = vec![usize::MAX; self.views.len()];
        let mut lens_of = vec![usize::MAX; self.lenses.len()];
        let mut point_track = vec![];
        let nreg = self.registered();
        for (ti, t) in self.tracks.iter().enumerate() {
            if !t.has {
                continue;
            }
            let touches = global || t.obs.iter().zip(&t.active).any(|(o, &a)| a && in_window[o.0 as usize]);
            if !touches {
                continue;
            }
            let pi = prob.points.len();
            let mut any = 0;
            for (o, &a) in t.obs.iter().zip(&t.active) {
                if !a {
                    continue;
                }
                let v = o.0 as usize;
                if cam_of[v] == usize::MAX {
                    let view = &self.views[v];
                    let l = view.lens;
                    if lens_of[l] == usize::MAX {
                        lens_of[l] = prob.lenses.len();
                        let (w, h) = self.lens_dims[l];
                        prob.lenses.push(if lens_free && !self.lens_known {
                            let mut lens = ba::self_calibration_lens(self.lenses[l], w, h, nreg);
                            lens.prior[0] = self.focal_priors[l];
                            lens.sigma[0] = 0.35 * lens.prior[0];
                            lens
                        } else { BaLens::fixed(self.lenses[l]) });
                    }
                    cam_of[v] = prob.cameras.len();
                    prob.cameras.push(BaCamera { r: view.r, t: view.t, lens: lens_of[l], fixed: !global && !in_window[v], fixed_t: [false; 3] });
                }
                prob.obs.push(BaObs { cam: cam_of[v], point: pi, px: self.views[v].px[o.1 as usize] });
                any += 1;
            }
            if any >= 2 {
                prob.points.push(t.xyz);
                point_track.push(ti);
            } else {
                prob.obs.truncate(prob.obs.len() - any);
            }
        }
        if prob.points.is_empty() || prob.cameras.len() < 2 {
            return;
        }
        let anchor_view = self.order[0];
        let anchor = if cam_of[anchor_view] != usize::MAX && (global || prob.cameras[cam_of[anchor_view]].fixed) {
            cam_of[anchor_view]
        } else {
            prob.cameras.iter().position(|c| c.fixed).unwrap_or_else(|| (0..prob.cameras.len()).min_by_key(|&c| self.order.iter().position(|&v| cam_of[v] == c).unwrap_or(usize::MAX)).unwrap_or(0))
        };
        ba::fix_gauge(&mut prob, anchor);
        ba::solve(&mut prob, &BaOptions { max_iters: iters, huber_px, rel_tol: 1e-6 });
        for (v, &c) in cam_of.iter().enumerate() {
            if c != usize::MAX {
                self.views[v].r = prob.cameras[c].r;
                self.views[v].t = prob.cameras[c].t;
            }
        }
        let mut lens_changed = false;
        for (l, &pl) in lens_of.iter().enumerate() {
            if pl != usize::MAX && prob.lenses[pl].p != self.lenses[l] {
                self.lenses[l] = prob.lenses[pl].p;
                lens_changed = true;
            }
        }
        for (pi, &ti) in point_track.iter().enumerate() {
            self.tracks[ti].xyz = prob.points[pi];
        }
        if lens_changed {
            self.update_norm();
        }
    }

    fn filter(&mut self) -> usize {
        let mut removed = 0;
        for ti in 0..self.tracks.len() {
            if !self.tracks[ti].has {
                continue;
            }
            let x = self.tracks[ti].xyz;
            let mut active_views = vec![];
            for k in 0..self.tracks[ti].obs.len() {
                if !self.tracks[ti].active[k] {
                    continue;
                }
                let (v, kp) = (self.tracks[ti].obs[k].0 as usize, self.tracks[ti].obs[k].1 as usize);
                if self.err_px(v, kp, &x) > self.thr_px {
                    self.tracks[ti].active[k] = false;
                    removed += 1;
                } else {
                    active_views.push(v);
                }
            }
            if active_views.len() < 2 || self.max_angle(&x, &active_views) < 0.5 * self.min_angle {
                let t = &mut self.tracks[ti];
                t.has = false;
                t.tried_with = 0;
                for a in t.active.iter_mut() {
                    *a = false;
                }
            }
        }
        removed
    }

    fn retriangulate(&mut self) {
        for ti in 0..self.tracks.len() {
            if self.tracks[ti].has {
                continue;
            }
            let nreg = self.tracks[ti].obs.iter().filter(|o| self.views[o.0 as usize].reg).count() as u32;
            if nreg >= 2 && nreg > self.tracks[ti].tried_with {
                self.triangulate_track(ti);
            }
        }
    }

    fn grow(&mut self, max_views: usize, lens_free: bool, min_inliers: usize) {
        while self.registered() < max_views {
            let Some(v) = prof::time("grow.register_next", || self.register_next(min_inliers)) else { break };
            let nreg = self.registered();
            if nreg <= 8 || nreg as f64 >= 1.3 * self.last_global as f64 {
                prof::time("grow.global_ba", || self.run_ba(true, None, lens_free && nreg >= 3, 15));
                self.last_global = nreg;
            } else {
                let w = self.covisible_window(v, 8);
                prof::time("grow.local_ba", || self.run_ba(false, Some(&w), false, 10));
            }
            prof::time("grow.filter", || self.filter());
            prof::time("grow.retriangulate", || self.retriangulate());
        }
    }

    fn polish(&mut self, lens_free: bool) {
        for _ in 0..2 {
            prof::time("polish.global_ba", || self.run_ba(true, None, lens_free, 30));
            prof::time("polish.filter", || self.filter());
            prof::time("polish.retriangulate", || self.retriangulate());
        }
        prof::time("polish.global_ba", || self.run_ba(true, None, lens_free, 20));
        prof::time("polish.filter", || self.filter());
    }

    fn complete_tracks(&mut self, features: &[FeatureSet]) -> (usize, usize) {
        let mut by_frame = vec![&[][..]; self.views.len()];
        for fs in features {
            if let Some(slot) = by_frame.get_mut(fs.frame_idx) {
                *slot = fs.keypoints.as_slice();
            }
        }
        let mut occupied: Vec<Vec<bool>> = by_frame.iter().map(|kps| vec![false; kps.len()]).collect();
        for t in self.tracks.iter().filter(|t| t.has) {
            for (&(f, k), &active) in t.obs.iter().zip(&t.active) {
                if active {
                    occupied[f as usize][k as usize] = true;
                }
            }
        }
        let proposals: Vec<_> = self.order.par_iter().map(|&f| {
            let view = &self.views[f];
            let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            let cell = |x: f64| (x / 4.0).floor() as i32;
            for (k, xy) in view.px.iter().enumerate() {
                if !occupied[f][k] {
                    grid.entry((cell(xy[0]), cell(xy[1]))).or_default().push(k);
                }
            }
            let mut candidates = Vec::new();
            let mut within_radius = 0;
            for (ti, t) in self.tracks.iter().enumerate().filter(|(_, t)| t.has) {
                if t.obs.iter().zip(&t.active).any(|(o, &active)| active && o.0 as usize == f) {
                    continue;
                }
                let Some(q) = ba::project_px(&view.r, &view.t, &self.lenses[view.lens], &t.xyz) else { continue };
                let (w, h) = self.lens_dims[view.lens];
                if !(q[0] >= -3.0 && q[0] < w + 3.0 && q[1] >= -3.0 && q[1] < h + 3.0) {
                    continue;
                }
                let (gx, gy) = (cell(q[0]), cell(q[1]));
                let mut best = None;
                let mut nearby = false;
                for y in gy - 1..=gy + 1 {
                    for x in gx - 1..=gx + 1 {
                        let Some(keys) = grid.get(&(x, y)) else { continue };
                        for &k in keys {
                            let px = view.px[k];
                            let d2 = (px[0] - q[0]).powi(2) + (px[1] - q[1]).powi(2);
                            if d2 > 9.0 {
                                continue;
                            }
                            nearby = true;
                            let descriptor = &by_frame[f][k].descriptor;
                            let mut cosine = 0.0f32;
                            let mut second = 0.0f32;
                            for (&(v, j), &active) in t.obs.iter().zip(&t.active) {
                                if active {
                                    let dot = crate::features::dot128(descriptor, &by_frame[v as usize][j as usize].descriptor);
                                    second = second.max(cosine.min(dot));
                                    cosine = cosine.max(dot);
                                }
                            }
                            if cosine >= 0.88 || (d2 <= 2.25 && cosine >= 0.84 && second >= 0.82) {
                                let score = cosine - 0.025 * (d2 / 9.0) as f32;
                                if best.is_none_or(|(s, _)| score > s) {
                                    best = Some((score, k));
                                }
                            }
                        }
                    }
                }
                within_radius += usize::from(nearby);
                if let Some((score, k)) = best {
                    candidates.push((score, ti, k));
                }
            }
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut claimed = vec![false; view.px.len()];
            let assigned = candidates.into_iter().filter_map(|(_, ti, k)| {
                (!std::mem::replace(&mut claimed[k], true)).then_some((ti, f, k))
            }).collect::<Vec<_>>();
            (assigned, within_radius)
        }).collect();
        let within_radius = proposals.iter().map(|p| p.1).sum();
        let mut additions = vec![Vec::new(); self.tracks.len()];
        for (ti, f, k) in proposals.into_iter().flat_map(|p| p.0) {
            additions[ti].push((f as u32, k as u32));
        }
        let mut added = 0;
        for (ti, new) in additions.into_iter().enumerate().filter(|(_, v)| !v.is_empty()) {
            let t = &self.tracks[ti];
            let old: Vec<_> = t.obs.iter().zip(&t.active).filter_map(|(&o, &active)| active.then_some(o)).collect();
            let rays: Vec<_> = old.iter().chain(&new).map(|&(f, k)| {
                let v = &self.views[f as usize];
                (v.r, v.t, v.norm[k as usize])
            }).collect();
            let Some(x) = triangulate(&rays) else { continue };
            if old.iter().any(|&(f, k)| self.err_px(f as usize, k as usize, &x) > self.thr_px.max(3.0))
                || new.iter().any(|&(f, k)| self.err_px(f as usize, k as usize, &x) > 3.0) {
                continue;
            }
            added += new.len();
            let t = &mut self.tracks[ti];
            t.xyz = x;
            t.obs = old;
            t.obs.extend(new);
            t.active = vec![true; t.obs.len()];
        }
        (added, within_radius)
    }

    fn inlier_score(&self) -> f64 {
        let mut s = 0.0;
        for t in &self.tracks {
            if !t.has {
                continue;
            }
            for (k, o) in t.obs.iter().enumerate() {
                if t.active[k] {
                    let e = self.err_px(o.0 as usize, o.1 as usize, &t.xyz);
                    if e < 0.5 * self.thr_px {
                        s += 1.0;
                    }
                }
            }
        }
        s
    }

    fn mean_error(&self) -> f64 {
        let mut s = 0.0;
        let mut n = 0usize;
        for t in &self.tracks {
            if !t.has {
                continue;
            }
            for (k, o) in t.obs.iter().enumerate() {
                if t.active[k] {
                    let e = self.err_px(o.0 as usize, o.1 as usize, &t.xyz);
                    if e.is_finite() {
                        s += e;
                        n += 1;
                    }
                }
            }
        }
        if n > 0 {
            s / n as f64
        } else {
            f64::NAN
        }
    }
}

fn rank_init_pairs(base: &Recon, matches: &[MatchPair], limit: usize) -> Vec<(usize, f64, M3, V3)> {
    let mut idx: Vec<usize> = (0..matches.len()).filter(|&k| matches[k].correspondences.len() >= 20).collect();
    idx.sort_by(|&a, &b| matches[b].correspondences.len().cmp(&matches[a].correspondences.len()).then(a.cmp(&b)));
    idx.truncate(limit);
    let mut scored: Vec<(usize, f64, M3, V3)> = idx.par_iter().filter_map(|&k| base.evaluate_pair(&matches[k]).map(|(s, r, t)| (k, s, r, t))).collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    scored
}

fn self_calibrate_focal(packet: &IngestedPacket, matches: &[MatchPair]) -> Option<f64> {
    let f0 = packet.frames.first()?;
    let (w, h) = (f0.width as f64, f0.height as f64);
    let d = w.max(h);
    let (cx, cy) = ((w - 1.0) / 2.0, (h - 1.0) / 2.0);
    let fs: Vec<(M3, f64)> = matches
        .iter()
        .filter(|m| m.correspondences.len() >= 40 && packet.frames.get(m.i).map_or(false, |f| f.width == f0.width && f.height == f0.height))
        .filter_map(|m| m.inlier_f.map(|f| (f, (m.correspondences.len() as f64).sqrt())))
        .collect();
    if fs.len() < 3 {
        return None;
    }
    let cost = |f: f64| -> f64 {
        let k = [f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0];
        let kt = tr3(&k);
        let mut costs: Vec<(f64, f64)> = fs
            .iter()
            .map(|(fm, w)| {
                let e = mul3(&mul3(&kt, fm), &k);
                let (_, s, _) = svd3(&e);
                let c = if s[0] > 1e-300 { (s[0] - s[1]) / (s[0] + s[1]) } else { 1.0 };
                (c, *w)
            })
            .collect();
        costs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let keep = (costs.len() * 3 / 4).max(1);
        costs[..keep].iter().map(|(c, w)| c * w).sum::<f64>() / costs[..keep].iter().map(|x| x.1).sum::<f64>()
    };
    let grid: Vec<f64> = (0..120).map(|i| d * 0.3 * (4.0f64 / 0.3).powf(i as f64 / 119.0)).collect();
    let vals: Vec<f64> = grid.par_iter().map(|&f| cost(f)).collect();
    let k = (0..grid.len()).min_by(|&a, &b| vals[a].partial_cmp(&vals[b]).unwrap_or(std::cmp::Ordering::Equal))?;
    let (mut lo, mut hi) = (grid[k.saturating_sub(1)], grid[(k + 1).min(grid.len() - 1)]);
    let g = 0.618_033_988_75;
    for _ in 0..40 {
        let a = hi - g * (hi - lo);
        let b = lo + g * (hi - lo);
        if cost(a) < cost(b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    let f = 0.5 * (lo + hi);
    (f.is_finite() && k > 0 && k + 1 < grid.len()).then_some(f)
}

fn attempt(base: &Recon, matches: &[MatchPair], pairs: &[(usize, f64, M3, V3)], max_views: usize, lens_free: bool, tries: usize) -> Option<(Recon, usize)> {
    let n = base.views.len();
    let mut best: Option<(Recon, usize)> = None;
    for &(k, _, r, t) in pairs.iter().take(tries) {
        let m = &matches[k];
        let mut rc = base.clone();
        if !rc.init_from(m.i, m.j, r, t) {
            continue;
        }
        rc.grow(max_views, lens_free, 15);
        let reg = rc.registered();
        if best.as_ref().map_or(true, |b| reg > b.0.registered()) {
            best = Some((rc, k));
        }
        if best.as_ref().map_or(false, |b| b.0.registered() as f64 >= 0.8 * n.min(max_views) as f64) {
            break;
        }
    }
    best
}

fn cache_keypoints(packet: &IngestedPacket, features: &[FeatureSet]) {
    for fs in features {
        let Some(frame) = packet.frames.get(fs.frame_idx) else { continue };
        let fresh = crate::features::cached_samples(&frame.path).map_or(true, |s| s.xy.len() != fs.keypoints.len() || s.xy.iter().zip(&fs.keypoints).any(|(a, k)| a[0] != k.x || a[1] != k.y));
        if fresh {
            crate::features::remember_samples(&frame.path, crate::features::FrameSamples { xy: fs.keypoints.iter().map(|k| [k.x, k.y]).collect(), rgb: vec![[128, 128, 128]; fs.keypoints.len()] });
        }
    }
}

pub fn reconstruct_sparse(packet: &IngestedPacket, features: &[FeatureSet], matches: &[MatchPair]) -> Result<SparseModel, String> {
    let n = packet.frames.len();
    if n < 2 {
        return Err(format!("sfm: {n} frames; need at least two"));
    }
    cache_keypoints(packet, features);
    let mut kp_counts = vec![0usize; n];
    for fs in features {
        if fs.frame_idx < n {
            kp_counts[fs.frame_idx] = fs.keypoints.len();
        }
    }
    let tracks = prof::time("build_tracks", || build_tracks(n, &kp_counts, matches));
    if tracks.is_empty() {
        return Err("sfm: no feature tracks".into());
    }
    let mut notes = vec![format!("{} tracks from {} verified pairs", tracks.len(), matches.len())];
    let known = packet.intrinsics.is_some();
    let d = packet.frames.iter().map(|f| f.width.max(f.height)).max().unwrap_or(1) as f64;
    let focal = if known {
        None
    } else {
        let sc = prof::time("focal.self_calibrate", || self_calibrate_focal(packet, matches));
        let t_probe = std::time::Instant::now();
        let mut cands: Vec<f64> = vec![];
        if let Some(f) = sc {
            cands.push(f);
        }
        for k in [0.6, 0.85, 1.2, 1.7] {
            let f = k * d;
            if cands.iter().all(|c| (c / f - 1.0).abs() > 0.12) {
                cands.push(f);
            }
        }
        let probe = 6.min(n);
        let results: Vec<(f64, f64, usize)> = cands
            .par_iter()
            .map(|&f| {
                let base = Recon::new(packet, features, &tracks, Some(f), 17);
                let pairs = rank_init_pairs(&base, matches, 12);
                match attempt(&base, matches, &pairs, probe, false, 2) {
                    Some((mut rc, _)) => {
                        rc.polish(false);
                        (f, rc.inlier_score(), rc.registered())
                    }
                    None => (f, 0.0, 0),
                }
            })
            .collect();
        prof::add("focal.probe(wall)", t_probe);
        prof::dump("sfm-probe");
        let best = results.iter().copied().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        notes.push(format!(
            "focal seeds: {}",
            results.iter().map(|(f, s, r)| format!("{f:.0}px score {s:.0} views {r}")).collect::<Vec<_>>().join(", ")
        ));
        if let Some(f) = sc {
            notes.push(format!("self-calibrated focal {f:.1} px"));
        }
        Some(best.filter(|b| b.1 > 0.0).map(|b| b.0).unwrap_or(sc.unwrap_or(1.2 * d)))
    };
    let base = Recon::new(packet, features, &tracks, focal, 17);
    let pairs = prof::time("rank_init_pairs", || rank_init_pairs(&base, matches, 30));
    if pairs.is_empty() {
        return Err("sfm: no image pair has enough parallax and inliers to initialise".into());
    }
    let (mut rc, init_k) = prof::time("attempt(total)", || attempt(&base, matches, &pairs, n, !known, 3)).ok_or("sfm: every initial pair failed to triangulate")?;
    prof::time("polish(total)", || rc.polish(!known));
    for _ in 0..3 {
        let before = rc.registered();
        rc.grow(n, !known, 10);
        if rc.registered() == before {
            break;
        }
        rc.polish(!known);
    }
    if known && packet.has_masks {
        let mut support = vec![0; n];
        for t in rc.tracks.iter().filter(|t| t.has) {
            for (&(f, k), &active) in t.obs.iter().zip(&t.active) {
                if active && rc.err_px(f as usize, k as usize, &t.xyz) <= 1.5 {
                    support[f as usize] += 1;
                }
            }
        }
        if rc.order.iter().any(|&f| support[f] < 20) {
            return Err("sfm: insufficient well-projected tracks for masked camera poses".into());
        }
    }
    for _ in 0..2 {
        let (added, nearby) = prof::time("complete_tracks", || rc.complete_tracks(features));
        notes.push(format!("guided completion attached {added} observations from {nearby} projected track-view pairs with unused keypoints within 3 px"));
        if added == 0 {
            break;
        }
        prof::time("complete.global_ba", || rc.run_ba_with_huber(true, None, !known, 40, 1.0));
        rc.filter();
    }
    prof::dump("sfm");
    let m = &matches[init_k];
    notes.push(format!("initial pair {} / {}", packet.frames[m.i].id, packet.frames[m.j].id));
    notes.push(format!("registered {} of {} views", rc.registered(), n));
    let mut poses = vec![];
    for (i, f) in packet.frames.iter().enumerate() {
        let v = &rc.views[i];
        let l = rc.lenses[v.lens];
        poses.push(CameraPose {
            frame_idx: i,
            id: f.id.clone(),
            r_w2c: if v.reg { v.r } else { IDENTITY },
            t_w2c: if v.reg { v.t } else { [0.0; 3] },
            focal: l[0],
            cx: l[1],
            cy: l[2],
            k1: l[3],
            k2: l[4],
            p1: l[5],
            p2: l[6],
            cov_center: [0.0; 9],
            registered: v.reg,
        });
    }
    let samples: Vec<Option<std::sync::Arc<crate::features::FrameSamples>>> = packet.frames.iter().map(|f| crate::features::cached_samples(&f.path)).collect();
    let mut out_tracks = vec![];
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for t in &rc.tracks {
        if !t.has {
            continue;
        }
        let mut obs = vec![];
        let mut errs = vec![];
        for (k, o) in t.obs.iter().enumerate() {
            if t.active[k] {
                obs.push((o.0 as usize, o.1 as usize));
                errs.push(rc.err_px(o.0 as usize, o.1 as usize, &t.xyz));
            }
        }
        if obs.len() < 2 {
            continue;
        }
        let rgb = samples[obs[0].0].as_ref().and_then(|s| s.rgb.get(obs[0].1).copied()).unwrap_or([128, 128, 128]);
        let mean = errs.iter().sum::<f64>() / errs.len() as f64;
        sum += errs.iter().sum::<f64>();
        cnt += errs.len();
        out_tracks.push(Track3D { xyz: t.xyz, rgb, cov: [0.0; 9], reproj_err_px: mean, obs });
    }
    let l0 = rc.lenses[0];
    notes.push(format!("sfm lens: focal {:.1} px, principal ({:.1}, {:.1}), k1 {:.4}, k2 {:.4}", l0[0], l0[1], l0[2], l0[3], l0[4]));
    let mean = if cnt > 0 { sum / cnt as f64 } else { rc.mean_error() };
    Ok(SparseModel { poses, inlier_tracks: out_tracks.len(), tracks: out_tracks, frame: FrameKind::ArbitraryScale, mean_reproj_px: mean, notes })
}
