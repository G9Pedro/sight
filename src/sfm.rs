use crate::auto_types::*;
use crate::ba::{self, BaCamera, BaLens, BaObs, BaOptions, BaProblem};
use crate::geom::{cross, dot, mul3, mv3, norm, rodrigues, sub, tr3, unit, Rng};
use crate::linalg::{chol_solve, cholesky_ridged, solve_small, sym_eig, Mat};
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

pub fn refine_pose_weighted(r: &mut M3, t: &mut V3, pts: &[V3], obs: &[V2], weights: &[f64], f: f64, huber_px: f64, iters: usize) {
    let cost = |r: &M3, t: &V3| -> f64 {
        pts.iter()
            .zip(obs)
            .zip(weights)
            .map(|((x, o), &pw)| match reproj_norm(r, t, x, o) {
                Some(e) => {
                    let e = e * f;
                    pw * if e <= huber_px {
                        e * e
                    } else {
                        2.0 * huber_px * e - huber_px * huber_px
                    }
                }
                None => pw * 1e3 * huber_px * huber_px,
            })
            .sum()
    };
    let mut cur = cost(r, t);
    let mut lambda = 1e-3;
    for _ in 0..iters {
        let mut h = vec![vec![0.0; 6]; 6];
        let mut g = vec![0.0; 6];
        for ((x, o), &pw) in pts.iter().zip(obs).zip(weights) {
            let rx = mv3(r, x);
            let c = [rx[0] + t[0], rx[1] + t[1], rx[2] + t[2]];
            if !(c[2] > 1e-12) {
                continue;
            }
            let z = c[2];
            let res = [f * (c[0] / z - o[0]), f * (c[1] / z - o[1])];
            let e = res[0].hypot(res[1]);
            let w = pw * if e <= huber_px { 1.0 } else { huber_px / e };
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

pub fn refine_pose(r: &mut M3, t: &mut V3, pts: &[V3], obs: &[V2], f: f64, huber_px: f64, iters: usize) {
    let w = vec![1.0; pts.len()];
    refine_pose_weighted(r, t, pts, obs, &w, f, huber_px, iters);
}

pub fn lens_groups(packet: &IngestedPacket) -> Vec<usize> {
    let mut keys: Vec<(u32, u32)> = vec![];
    packet
        .frames
        .iter()
        .map(|f| {
            let k = (f.width, f.height);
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
    angle: f64,
    pnp_weight: f64,
}

#[derive(Clone)]
struct Recon {
    views: Vec<View>,
    take_id: Vec<usize>,
    time_key: Vec<f64>,
    has_time: Vec<bool>,
    lenses: Vec<[f64; 7]>,
    lens_aspects: Vec<f64>,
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
            tracks.push(Track { obs, xyz: [0.0; 3], has: false, active: vec![false; n], tried_with: 0, angle: 0.0, pnp_weight: 0.01 });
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
        let mut take_keys: Vec<Option<String>> = vec![];
        let mut take_id = Vec::with_capacity(n);
        let mut take_counts: Vec<usize> = vec![];
        let mut time_key = Vec::with_capacity(n);
        let mut has_time = Vec::with_capacity(n);
        for f in &packet.frames {
            let tid = match take_keys.iter().position(|k| *k == f.take) {
                Some(i) => i,
                None => {
                    take_keys.push(f.take.clone());
                    take_counts.push(0);
                    take_keys.len() - 1
                }
            };
            let ord = take_counts[tid];
            take_counts[tid] += 1;
            take_id.push(tid);
            time_key.push(f.timestamp_s.unwrap_or(ord as f64));
            has_time.push(f.timestamp_s.is_some() || f.take.is_some());
        }
        let d = packet.frames.iter().map(|f| f.width.max(f.height)).max().unwrap_or(1000) as f64;
        let thr_px = if packet.intrinsics.is_some() { (0.003 * d).max(2.0) } else { (0.006 * d).max(3.0) };
        let lens_aspects = vec![1.0; lenses.len()];
        let mut r = Recon { views, take_id, time_key, has_time, focal_priors: lenses.iter().map(|l| l[0]).collect(), lenses, lens_aspects, lens_dims: dims, lens_known: packet.intrinsics.is_some(), tracks: tracks.to_vec(), order: vec![], thr_px, min_angle: 1.5f64.to_radians(), last_global: 0, seed };
        r.update_norm();
        r
    }

    fn update_norm(&mut self) {
        let lenses = self.lenses.clone();
        let aspects = self.lens_aspects.clone();
        self.views.par_iter_mut().for_each(|v| {
            let l = lenses[v.lens];
            let asp = aspects[v.lens];
            v.norm = v.px.iter().map(|p| ba::undistort_aspect(&l, asp, *p)).collect();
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
        match ba::project_px_aspect(&view.r, &view.t, &self.lenses[view.lens], self.lens_aspects[view.lens], x) {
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
        let gn_obs: Vec<_> = inl
            .iter()
            .map(|&(_, v, k)| {
                let vw = &self.views[v];
                (vw.r, vw.t, self.lenses[vw.lens], self.lens_aspects[vw.lens], vw.px[k])
            })
            .collect();
        if let Some(xr) = ba::refine_point_3d(&gn_obs, x, 5) {
            let inl_r = inliers_of(&xr);
            if inl_r.len() >= inl.len() {
                x = xr;
                inl = inl_r;
            }
        }
        let vs: Vec<usize> = inl.iter().map(|o| o.1).collect();
        let ang = self.max_angle(&x, &vs);
        if ang < self.min_angle {
            return false;
        }
        let aw = (ang / 3.0f64.to_radians()).clamp(0.10, 1.0);
        let ow = if vs.len() >= 3 { 1.25 } else { 1.0 };
        let t = &mut self.tracks[ti];
        t.xyz = x;
        t.has = true;
        t.angle = ang;
        t.pnp_weight = aw * aw * ow;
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
            let cv = self.center(v);
            let mut best = self.tracks[ti].angle;
            let mut nobs = 0usize;
            for (idx, o) in self.tracks[ti].obs.iter().enumerate() {
                if self.tracks[ti].active[idx] {
                    nobs += 1;
                    let u = o.0 as usize;
                    if u != v {
                        best = best.max(ray_angle(&cv, &self.center(u), &x));
                    }
                }
            }
            let aw = (best / 3.0f64.to_radians()).clamp(0.10, 1.0);
            let ow = if nobs >= 3 { 1.25 } else { 1.0 };
            self.tracks[ti].angle = best;
            self.tracks[ti].pnp_weight = aw * aw * ow;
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

    fn track_angle(&self, ti: usize) -> f64 {
        self.tracks[ti].angle
    }

    fn track_pnp_weight(&self, ti: usize) -> (f64, f64) {
        let t = &self.tracks[ti];
        (t.angle, t.pnp_weight)
    }

    fn take_registered(&self, tid: usize) -> Vec<usize> {
        let mut vs: Vec<usize> = (0..self.views.len()).filter(|&v| self.views[v].reg && self.take_id[v] == tid).collect();
        vs.sort_by(|&a, &b| self.time_key[a].total_cmp(&self.time_key[b]).then(a.cmp(&b)));
        vs
    }

    fn take_step_stats(&self, tid: usize) -> (f64, f64, usize) {
        let vs = self.take_registered(tid);
        if vs.len() < 2 {
            return (0.0, 0.0, 0);
        }
        let mut speeds = vec![];
        let mut ang_rates = vec![];
        for w in vs.windows(2) {
            let dt = (self.time_key[w[1]] - self.time_key[w[0]]).abs().max(1e-3);
            let d = norm(&sub(&self.center(w[1]), &self.center(w[0])));
            let a = rot_angle_between(&self.views[w[0]].r, &self.views[w[1]].r);
            speeds.push(d / dt);
            ang_rates.push(a / dt);
        }
        speeds.sort_by(|a, b| a.total_cmp(b));
        ang_rates.sort_by(|a, b| a.total_cmp(b));
        (speeds[speeds.len() / 2], ang_rates[ang_rates.len() / 2], speeds.len())
    }

    fn temporal_neighbors(&self, v: usize) -> (Option<usize>, Option<usize>) {
        let tid = self.take_id[v];
        let tv = self.time_key[v];
        let mut prev: Option<(f64, usize)> = None;
        let mut next: Option<(f64, usize)> = None;
        for u in 0..self.views.len() {
            if !self.views[u].reg || u == v || self.take_id[u] != tid {
                continue;
            }
            let tu = self.time_key[u];
            if tu < tv || (tu == tv && u < v) {
                let gap = (tv - tu).abs();
                if prev.map_or(true, |p| gap < p.0) {
                    prev = Some((gap, u));
                }
            } else {
                let gap = (tu - tv).abs();
                if next.map_or(true, |n| gap < n.0) {
                    next = Some((gap, u));
                }
            }
        }
        (prev.map(|x| x.1), next.map(|x| x.1))
    }

    fn neighbor_pose_seed(&self, v: usize) -> Option<(M3, V3)> {
        if !self.has_time[v] {
            return None;
        }
        let (prev, next) = self.temporal_neighbors(v);
        match (prev, next) {
            (Some(a), Some(b)) => {
                let ta = self.time_key[a];
                let tb = self.time_key[b];
                let tv = self.time_key[v];
                let alpha = if (tb - ta).abs() > 1e-6 { ((tv - ta) / (tb - ta)).clamp(0.0, 1.0) } else { 0.5 };
                let ca = self.center(a);
                let cb = self.center(b);
                let c = [ca[0] + alpha * (cb[0] - ca[0]), ca[1] + alpha * (cb[1] - ca[1]), ca[2] + alpha * (cb[2] - ca[2])];
                let r = if alpha <= 0.5 { self.views[a].r } else { self.views[b].r };
                let t = mv3(&r, &c).map(|x| -x);
                Some((r, t))
            }
            (Some(a), None) => {
                let vs = self.take_registered(self.take_id[v]);
                if vs.len() >= 2 {
                    let b = vs[vs.len() - 2];
                    let dt0 = (self.time_key[a] - self.time_key[b]).abs();
                    let dt1 = (self.time_key[v] - self.time_key[a]).abs();
                    if dt0 > 1e-6 && dt1 <= 3.0 * dt0 {
                        let k = dt1 / dt0;
                        let ca = self.center(a);
                        let cb = self.center(b);
                        let c = [ca[0] + k * (ca[0] - cb[0]), ca[1] + k * (ca[1] - cb[1]), ca[2] + k * (ca[2] - cb[2])];
                        let r = self.views[a].r;
                        return Some((r, mv3(&r, &c).map(|x| -x)));
                    }
                }
                Some((self.views[a].r, self.views[a].t))
            }
            (None, Some(b)) => {
                let vs = self.take_registered(self.take_id[v]);
                if vs.len() >= 2 {
                    let a = vs[1];
                    let dt0 = (self.time_key[a] - self.time_key[b]).abs();
                    let dt1 = (self.time_key[b] - self.time_key[v]).abs();
                    if dt0 > 1e-6 && dt1 <= 3.0 * dt0 {
                        let k = dt1 / dt0;
                        let ca = self.center(a);
                        let cb = self.center(b);
                        let c = [cb[0] + k * (cb[0] - ca[0]), cb[1] + k * (cb[1] - ca[1]), cb[2] + k * (cb[2] - ca[2])];
                        let r = self.views[b].r;
                        return Some((r, mv3(&r, &c).map(|x| -x)));
                    }
                }
                Some((self.views[b].r, self.views[b].t))
            }
            (None, None) => None,
        }
    }

    fn pose_smooth_ok(&self, v: usize, r: &M3, t: &V3) -> bool {
        if !self.has_time[v] {
            return true;
        }
        let tid = self.take_id[v];
        let (med_speed, med_ang, nsteps) = self.take_step_stats(tid);
        if nsteps < 3 || med_speed <= 1e-9 {
            return true;
        }
        let c = camera_center_from_w2c(r, t);
        let (prev, next) = self.temporal_neighbors(v);
        for nb in [prev, next].into_iter().flatten() {
            let dt = (self.time_key[v] - self.time_key[nb]).abs().max(1e-3);
            let d = norm(&sub(&c, &self.center(nb)));
            if d / dt > 4.0 * med_speed {
                return false;
            }
            let ang = rot_angle_between(r, &self.views[nb].r);
            if ang > 75f64.to_radians() && ang / dt > 6.0 * med_ang.max(10f64.to_radians()) {
                return false;
            }
        }
        true
    }

    fn max_take_jump_ratio(&self) -> f64 {
        let ntakes = self.take_id.iter().copied().max().map_or(0, |m| m + 1);
        let mut worst = 0.0f64;
        for tid in 0..ntakes {
            let vs = self.take_registered(tid);
            if vs.len() < 3 || !self.has_time[vs[0]] {
                continue;
            }
            let mut steps = vec![];
            for w in vs.windows(2) {
                steps.push(norm(&sub(&self.center(w[1]), &self.center(w[0]))));
            }
            let mut s = steps.clone();
            s.sort_by(|a, b| a.total_cmp(b));
            let med = s[s.len() / 2];
            if med > 1e-12 {
                let mx = steps.iter().copied().fold(0.0, f64::max);
                worst = worst.max(mx / med);
            }
        }
        worst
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
        if angles.len() < min_support || angles.len() * 100 < rs.count * 60 {
            return None;
        }
        let good = angles.iter().filter(|&&a| a >= self.min_angle).count();
        if good < min_support {
            return None;
        }
        angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = angles[angles.len() / 2];
        let near_med = angles[angles.len() - good + good / 2];
        let ok = med >= 0.75 * self.min_angle || (good >= min_support.max(40) && near_med >= 1.5 * self.min_angle);
        if !ok {
            return None;
        }
        let eff = med.max(0.75 * near_med);
        let score = good as f64 * (eff / 4f64.to_radians()).min(1.0);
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

    fn resect_pose_only(&self, v: usize, min_inliers: usize) -> Option<(M3, V3, usize, f64)> {
        let mut pts: Vec<V3> = vec![];
        let mut obs: Vec<V2> = vec![];
        let mut weights: Vec<f64> = vec![];
        let mut angles: Vec<f64> = vec![];
        for (k, &ti) in self.views[v].track.iter().enumerate() {
            if ti != NONE && self.tracks[ti as usize].has {
                let (ang, w) = self.track_pnp_weight(ti as usize);
                pts.push(self.tracks[ti as usize].xyz);
                obs.push(self.views[v].norm[k]);
                weights.push(w);
                angles.push(ang);
            }
        }
        let n = pts.len();
        if n < min_inliers.max(6) {
            return None;
        }
        let f = self.focal(v);
        let thr = self.thr_px / f;
        let bear: Vec<V3> = obs.iter().map(|o| unit(&[o[0], o[1], 1.0])).collect();
        let strong: Vec<usize> = (0..n).filter(|&i| angles[i] >= self.min_angle).collect();
        let mut rng = Rng::new(self.seed ^ (v as u64).wrapping_mul(7919) ^ (n as u64) << 20);
        let mut best: Option<(M3, V3, f64, usize)> = None;
        let mut needed = 3000usize;
        let mut it = 0;
        let mut sample = Vec::with_capacity(3);
        let score = |r: &M3, t: &V3| -> (f64, usize) {
            let mut s = 0.0;
            let mut c = 0;
            for ((x, o), &w) in pts.iter().zip(&obs).zip(&weights) {
                match reproj_norm(r, t, x, o) {
                    Some(e) if e < thr => {
                        s += w * e * e;
                        c += 1;
                    }
                    _ => s += w * thr * thr,
                }
            }
            (s, c)
        };
        while it < needed.clamp(50, 3000) {
            it += 1;
            let use_strong = strong.len() >= min_inliers.max(12) && (it % 5 != 0);
            let (i0, i1, i2) = if use_strong {
                sample_distinct(&mut rng, strong.len(), 3, &mut sample);
                (strong[sample[0]], strong[sample[1]], strong[sample[2]])
            } else {
                sample_distinct(&mut rng, n, 3, &mut sample);
                (sample[0], sample[1], sample[2])
            };
            let b = [bear[i0], bear[i1], bear[i2]];
            let w = [pts[i0], pts[i1], pts[i2]];
            for (r, t) in p3p(&b, &w) {
                let (s, c) = score(&r, &t);
                if best.as_ref().map_or(true, |bb| s < bb.2) {
                    best = Some((r, t, s, c));
                    needed = ransac_iters(c as f64 / n as f64, 3, 0.9999, 3000);
                }
            }
        }
        let refine_cand = |mut r: M3, mut t: V3, init_mult: f64| -> Option<(M3, V3, usize, f64)> {
            for step in 0..2 {
                let gate = if step == 0 { init_mult * thr } else { thr };
                let mask: Vec<bool> = pts.iter().zip(&obs).map(|(x, o)| reproj_norm(&r, &t, x, o).map_or(false, |e| e < gate)).collect();
                let ip: Vec<V3> = (0..n).filter(|&i| mask[i]).map(|i| pts[i]).collect();
                let io: Vec<V2> = (0..n).filter(|&i| mask[i]).map(|i| obs[i]).collect();
                let iw: Vec<f64> = (0..n).filter(|&i| mask[i]).map(|i| weights[i]).collect();
                if ip.len() < 6 {
                    return None;
                }
                refine_pose_weighted(&mut r, &mut t, &ip, &io, &iw, f, 0.5 * self.thr_px, 20);
            }
            let (s, count) = score(&r, &t);
            if count < min_inliers || (count as f64) < 0.15 * n as f64 {
                return None;
            }
            let strong_inl = (0..n)
                .filter(|&i| angles[i] >= 0.75 * self.min_angle && reproj_norm(&r, &t, &pts[i], &obs[i]).map_or(false, |e| e < thr))
                .count();
            if strong.len() >= min_inliers.min(8) && strong_inl < (strong.len() / 3).min(4) {
                return None;
            }
            Some((r, t, count, s))
        };
        let p3p_cand = best.and_then(|(r, t, _, _)| refine_cand(r, t, 1.0));
        let nb_cand = self.neighbor_pose_seed(v).and_then(|(r, t)| refine_cand(r, t, 3.0));
        match (p3p_cand, nb_cand) {
            (Some(a), Some(b)) => {
                let a_ok = self.pose_smooth_ok(v, &a.0, &a.1);
                let b_ok = self.pose_smooth_ok(v, &b.0, &b.1);
                if b_ok && (!a_ok || b.3 <= a.3 * 1.15) {
                    Some(b)
                } else {
                    Some(a)
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn resect(&mut self, v: usize, min_inliers: usize) -> bool {
        let Some((r, t, _, _)) = self.resect_pose_only(v, min_inliers) else { return false };
        if !self.pose_smooth_ok(v, &r, &t) {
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

    fn register_next_masked(&mut self, min_inliers: usize, allowed: Option<&[bool]>) -> Option<usize> {
        let mut cands: Vec<(usize, usize, f64)> = (0..self.views.len())
            .filter(|&v| !self.views[v].reg && !self.views[v].px.is_empty() && allowed.map_or(true, |m| m[v]))
            .map(|v| {
                let mut count = 0usize;
                let mut wsum = 0.0f64;
                for &t in &self.views[v].track {
                    if t != NONE && self.tracks[t as usize].has {
                        count += 1;
                        wsum += self.track_pnp_weight(t as usize).1;
                    }
                }
                let (p, nx) = self.temporal_neighbors(v);
                if p.is_some() || nx.is_some() {
                    wsum *= 1.35;
                }
                (v, count, wsum)
            })
            .filter(|&(v, c, _)| c >= min_inliers && c >= self.views[v].fail_count + 8)
            .collect();
        cands.sort_by(|a, b| b.2.total_cmp(&a.2).then(b.1.cmp(&a.1)).then(a.0.cmp(&b.0)));
        for &(v, c, _) in cands.iter().take(6) {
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
        let mut lens_counts = vec![0usize; self.lenses.len()];
        let active_pts: Vec<[f64; 3]> = self.tracks.iter().filter(|t| t.has).map(|t| t.xyz).collect();
        let thickness = ba::point_cloud_thickness(&active_pts);
        let active_obs: usize = self
            .tracks
            .iter()
            .filter(|t| t.has)
            .map(|t| t.active.iter().filter(|&&a| a).count())
            .sum();
        let mut lens_rots: Vec<Vec<[f64; 9]>> = vec![vec![]; self.lenses.len()];
        let mut lens_rot_span = vec![0.0f64; self.lenses.len()];
        for v in &self.views {
            if v.reg {
                lens_counts[v.lens] += 1;
                if let Some(r0) = lens_rots[v.lens].first() {
                    let a = rot_angle_between(r0, &v.r);
                    if a > lens_rot_span[v.lens] {
                        lens_rot_span[v.lens] = a;
                    }
                }
                lens_rots[v.lens].push(v.r);
            }
        }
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
                        let span = lens_rot_span[l];
                        prob.lenses.push(if lens_free && !self.lens_known {
                            let roll = ba::roll_span_rad(&lens_rots[l]);
                            let mut lens = ba::self_calibration_lens_with_geometry(
                                self.lenses[l],
                                w,
                                h,
                                lens_counts[l],
                                span,
                                roll,
                                thickness,
                                active_obs,
                            );
                            if lens.aspect_free {
                                lens.aspect = self.lens_aspects[l];
                            }
                            if span < 12f64.to_radians() {
                                let dim = w.max(h).max(1.0);
                                lens.prior[0] = dim;
                                lens.sigma[0] = 0.30 * dim;
                            } else {
                                lens.prior[0] = self.focal_priors[l];
                                lens.sigma[0] = 0.35 * lens.prior[0];
                            }
                            lens
                        } else { BaLens::fixed_with_aspect(self.lenses[l], self.lens_aspects[l]) });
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
            if pl != usize::MAX && (prob.lenses[pl].p != self.lenses[l] || (prob.lenses[pl].aspect - self.lens_aspects[l]).abs() > 1e-12) {
                self.lenses[l] = prob.lenses[pl].p;
                self.lens_aspects[l] = prob.lenses[pl].aspect;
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
            let ang = if active_views.len() >= 2 { self.max_angle(&x, &active_views) } else { 0.0 };
            if active_views.len() < 2 || ang < 0.5 * self.min_angle {
                let t = &mut self.tracks[ti];
                t.has = false;
                t.tried_with = 0;
                t.angle = 0.0;
                t.pnp_weight = 0.01;
                for a in t.active.iter_mut() {
                    *a = false;
                }
            } else {
                let aw = (ang / 3.0f64.to_radians()).clamp(0.10, 1.0);
                let ow = if active_views.len() >= 3 { 1.25 } else { 1.0 };
                let t = &mut self.tracks[ti];
                t.angle = ang;
                t.pnp_weight = aw * aw * ow;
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
        self.grow_masked(max_views, lens_free, min_inliers, None);
    }

    fn grow_masked(&mut self, max_views: usize, lens_free: bool, min_inliers: usize, allowed: Option<&[bool]>) {
        while self.registered() < max_views {
            let Some(v) = self.register_next_masked(min_inliers, allowed) else { break };
            let nreg = self.registered();
            if nreg <= 8 || nreg as f64 >= 1.3 * self.last_global as f64 {
                self.run_ba(true, None, lens_free && nreg >= 3, 15);
                self.last_global = nreg;
            } else {
                let w = self.covisible_window(v, 8);
                self.run_ba(false, Some(&w), false, 10);
            }
            self.filter();
            self.retriangulate();
        }
    }

    fn polish(&mut self, lens_free: bool) {
        for _ in 0..2 {
            self.run_ba(true, None, lens_free, 30);
            self.filter();
            self.retriangulate();
        }
        self.run_ba(true, None, lens_free, 20);
        self.filter();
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
                let Some(q) = ba::project_px_aspect(&view.r, &view.t, &self.lenses[view.lens], self.lens_aspects[view.lens], &t.xyz) else { continue };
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
            let Some(mut x) = triangulate(&rays) else { continue };
            let gn_obs: Vec<_> = old
                .iter()
                .chain(&new)
                .map(|&(f, k)| {
                    let v = &self.views[f as usize];
                    (v.r, v.t, self.lenses[v.lens], self.lens_aspects[v.lens], v.px[k as usize])
                })
                .collect();
            if let Some(xr) = ba::refine_point_3d(&gn_obs, x, 5) {
                x = xr;
            }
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

pub fn log_so3(r: &M3) -> V3 {
    let cos_th = ((r[0] + r[4] + r[8] - 1.0) * 0.5).clamp(-1.0, 1.0);
    let th = cos_th.acos();
    let v = [r[7] - r[5], r[2] - r[6], r[3] - r[1]];
    if th < 1e-7 {
        [0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]
    } else {
        let s = th / (2.0 * th.sin());
        [s * v[0], s * v[1], s * v[2]]
    }
}

pub fn average_rotations_so3(
    n: usize,
    edges: &[(usize, usize, M3, f64)],
    init: &[M3],
    fixed: &[bool],
    iters: usize,
) -> Vec<M3> {
    if n < 2 || edges.is_empty() || init.len() != n {
        return init.to_vec();
    }
    let mut rots = init.to_vec();
    let mut anchored = fixed.to_vec();
    if anchored.len() != n {
        anchored = vec![false; n];
    }
    if !anchored.iter().any(|&f| f) {
        anchored[0] = true;
    }
    let dim = 3 * n;
    for it in 0..iters {
        let scale_r = if it < iters / 2 { 5.0_f64.to_radians() } else { 1.5_f64.to_radians() };
        let mut h = Mat::zeros(dim);
        let mut g = vec![0.0; dim];
        for &(i, j, r_ij, w_base) in edges {
            if i >= n || j >= n || i == j || !(w_base > 0.0) {
                continue;
            }
            let r_pred = mul3(&r_ij, &rots[i]);
            let r_err_mat = mul3(&r_pred, &tr3(&rots[j]));
            let r_err = log_so3(&r_err_mat);
            let e_norm = norm(&r_err);
            let q = e_norm / scale_r;
            let w_rob = if it < iters / 2 {
                1.0 / (1.0 + q * q)
            } else {
                let d = 1.0 + q * q;
                1.0 / (d * d)
            };
            let w = w_base * w_rob;
            for row in 0..3 {
                let re = r_err[row];
                let a = [r_ij[3 * row], r_ij[3 * row + 1], r_ij[3 * row + 2]];
                for u in 0..3 {
                    g[3 * i + u] += w * a[u] * re;
                    for v in 0..3 {
                        h.add(3 * i + u, 3 * i + v, w * a[u] * a[v]);
                    }
                    h.add(3 * i + u, 3 * j + row, -w * a[u]);
                    h.add(3 * j + row, 3 * i + u, -w * a[u]);
                }
                g[3 * j + row] -= w * re;
                h.add(3 * j + row, 3 * j + row, w);
            }
        }
        for i in 0..n {
            if anchored[i] {
                for k in 0..3 {
                    let idx = 3 * i + k;
                    for c in 0..dim {
                        h.a[idx * dim + c] = 0.0;
                        h.a[c * dim + idx] = 0.0;
                    }
                    h.a[idx * dim + idx] = 1.0;
                    g[idx] = 0.0;
                }
            } else {
                for k in 0..3 {
                    let idx = 3 * i + k;
                    h.a[idx * dim + idx] += 1e-9;
                }
            }
        }
        let neg_g: Vec<f64> = g.iter().map(|v| -v).collect();
        let Some((chol, _)) = cholesky_ridged(&h) else {
            break;
        };
        let step = chol_solve(&chol, &neg_g);
        if !step.iter().all(|v| v.is_finite()) {
            break;
        }
        let mut max_step = 0.0_f64;
        for i in 0..n {
            if anchored[i] {
                continue;
            }
            let w = [step[3 * i], step[3 * i + 1], step[3 * i + 2]];
            let wn = norm(&w);
            let w_clamped = if wn > 0.35 { scale3(&w, 0.35 / wn) } else { w };
            max_step = max_step.max(norm(&w_clamped));
            rots[i] = mul3(&rodrigues(&w_clamped), &rots[i]);
        }
        if max_step < 1e-6 {
            break;
        }
    }
    rots
}

fn rot_angle_between(r1: &M3, r2: &M3) -> f64 {
    let m = mul3(r1, &tr3(r2));
    let tr = m[0] + m[4] + m[8];
    ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos()
}

fn rank_init_pairs_masked(base: &Recon, matches: &[MatchPair], allowed: Option<&[bool]>, limit: usize) -> Vec<(usize, f64, M3, V3)> {
    let n = base.views.len();
    let eligible = |k: usize| -> bool {
        let m = &matches[k];
        if m.correspondences.len() < 20 {
            return false;
        }
        match allowed {
            Some(mask) => mask[m.i] && mask[m.j],
            None => true,
        }
    };
    let mut all: Vec<usize> = (0..matches.len()).filter(|&k| eligible(k)).collect();
    all.sort_by(|&a, &b| matches[b].correspondences.len().cmp(&matches[a].correspondences.len()).then(a.cmp(&b)));
    let mut picked: Vec<usize> = vec![];
    let mut seen = vec![false; matches.len()];
    let mut per_frame = vec![0usize; n];
    for &k in &all {
        let m = &matches[k];
        if per_frame[m.i] < 4 || per_frame[m.j] < 4 {
            picked.push(k);
            seen[k] = true;
            per_frame[m.i] += 1;
            per_frame[m.j] += 1;
        }
    }
    for &k in &all {
        if picked.len() >= limit {
            break;
        }
        if !seen[k] {
            picked.push(k);
            seen[k] = true;
        }
    }
    picked.truncate(limit.max(60));
    let mut scored: Vec<(usize, f64, M3, V3)> = picked.par_iter().filter_map(|&k| base.evaluate_pair(&matches[k]).map(|(s, r, t)| (k, s, r, t))).collect();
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

fn diverse_pairs(base: &Recon, matches: &[MatchPair], pairs: &[(usize, f64, M3, V3)], tries: usize) -> Vec<(usize, f64, M3, V3)> {
    let mut out = vec![];
    let mut per_take: HashMap<(usize, usize), usize> = HashMap::new();
    for &p in pairs {
        if out.len() >= tries {
            break;
        }
        let m = &matches[p.0];
        let a = base.take_id[m.i];
        let b = base.take_id[m.j];
        let key = (a.min(b), a.max(b));
        let cnt = per_take.entry(key).or_default();
        if *cnt < 2 {
            *cnt += 1;
            out.push(p);
        }
    }
    for &p in pairs {
        if out.len() >= tries {
            break;
        }
        if !out.iter().any(|x| x.0 == p.0) {
            out.push(p);
        }
    }
    out
}

fn attempt(base: &Recon, matches: &[MatchPair], pairs: &[(usize, f64, M3, V3)], max_views: usize, lens_free: bool, tries: usize, allowed: Option<&[bool]>) -> Option<(Recon, usize)> {
    let n = allowed.map_or(base.views.len(), |m| m.iter().filter(|&&a| a).count());
    let mut best: Option<(Recon, usize)> = None;
    let chosen = diverse_pairs(base, matches, pairs, tries);
    for (k, _, r, t) in chosen {
        let m = &matches[k];
        let mut rc = base.clone();
        if !rc.init_from(m.i, m.j, r, t) {
            continue;
        }
        rc.grow_masked(max_views, lens_free, 15, allowed);
        let reg = rc.registered();
        let jump = rc.max_take_jump_ratio();
        let better = match &best {
            None => true,
            Some((b, _)) => {
                let b_jump = b.max_take_jump_ratio();
                let cur_clean = jump <= 4.0;
                let b_clean = b_jump <= 4.0;
                if cur_clean != b_clean {
                    cur_clean
                } else if reg != b.registered() {
                    reg > b.registered()
                } else {
                    rc.inlier_score() > b.inlier_score()
                }
            }
        };
        if better {
            best = Some((rc, k));
        }
        if best.as_ref().map_or(false, |b| b.0.registered() as f64 >= 0.85 * n.min(max_views) as f64 && b.0.max_take_jump_ratio() <= 4.0) {
            break;
        }
    }
    best
}

#[derive(Clone, Copy)]
struct Sim3 {
    s: f64,
    r: M3,
    t: V3,
}

impl Sim3 {
    fn point(&self, x: &V3) -> V3 {
        let rx = mv3(&self.r, x);
        [self.s * rx[0] + self.t[0], self.s * rx[1] + self.t[1], self.s * rx[2] + self.t[2]]
    }

    fn pose(&self, r_b: &M3, t_b: &V3) -> (M3, V3) {
        let r_a = mul3(r_b, &tr3(&self.r));
        let rt = mv3(&r_a, &self.t);
        let t_a = [self.s * t_b[0] - rt[0], self.s * t_b[1] - rt[1], self.s * t_b[2] - rt[2]];
        (r_a, t_a)
    }

    fn inverse(&self) -> Sim3 {
        let inv_s = 1.0 / self.s;
        let rt = tr3(&self.r);
        let t = scale3(&mv3(&rt, &self.t), -inv_s);
        Sim3 { s: inv_s, r: rt, t }
    }
}

fn sim3_from_3pts(src: &[V3; 3], dst: &[V3; 3]) -> Option<Sim3> {
    let mut ms = [0.0; 3];
    let mut md = [0.0; 3];
    for k in 0..3 {
        for j in 0..3 {
            ms[j] += src[k][j] / 3.0;
            md[j] += dst[k][j] / 3.0;
        }
    }
    let mut cov = [0.0; 9];
    let mut var = 0.0;
    for k in 0..3 {
        let a = sub(&src[k], &ms);
        let b = sub(&dst[k], &md);
        var += dot(&a, &a) / 3.0;
        for i in 0..3 {
            for j in 0..3 {
                cov[3 * i + j] += b[i] * a[j] / 3.0;
            }
        }
    }
    if !(var > 1e-12) {
        return None;
    }
    let (u, s, v) = svd3(&cov);
    let r = mul3(&u, &tr3(&v));
    let scale = (s[0] + s[1] + s[2]) / var;
    if !(scale.is_finite() && scale > 1e-5 && scale < 1e5) {
        return None;
    }
    let rm = mv3(&r, &ms);
    let t = [md[0] - scale * rm[0], md[1] - scale * rm[1], md[2] - scale * rm[2]];
    let out = Sim3 { s: scale, r, t };
    (out.r.iter().chain(out.t.iter()).all(|x| x.is_finite())).then_some(out)
}

fn scale_from_ray(w: &V3, u: &V3, d: &V3) -> Option<f64> {
    let ud = dot(u, d);
    let wd = dot(w, d);
    let up = sub(u, &scale3(d, ud));
    let wp = sub(w, &scale3(d, wd));
    let den = dot(&up, &up);
    if !(den > 1e-10) {
        return None;
    }
    let s = -dot(&wp, &up) / den;
    if !(s.is_finite() && s > 1e-4 && s < 1e4) {
        return None;
    }
    let depth = wd + s * ud;
    (depth > 1e-6).then_some(s)
}

struct BridgeObs {
    obs_a_in_b: Vec<(usize, usize, usize, V3, f64)>,
    obs_b_in_a: Vec<(usize, usize, usize, V3, f64)>,
}

fn eval_sim3(sim: &Sim3, main: &Recon, other: &Recon, bridge: &BridgeObs) -> (f64, usize) {
    let thr = main.thr_px;
    let thr2 = thr * thr;
    let mut score = 0.0;
    let mut tracks: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for &(v_b, kp_b, ti, x_a, w) in &bridge.obs_a_in_b {
        let (r_a, t_a) = sim.pose(&other.views[v_b].r, &other.views[v_b].t);
        let lens = &other.lenses[other.views[v_b].lens];
        let asp = other.lens_aspects[other.views[v_b].lens];
        let e = match ba::project_px_aspect(&r_a, &t_a, lens, asp, &x_a) {
            Some(q) => (q[0] - other.views[v_b].px[kp_b][0]).hypot(q[1] - other.views[v_b].px[kp_b][1]),
            None => f64::INFINITY,
        };
        if e < thr {
            score += w * e * e;
            tracks.insert(ti);
        } else {
            score += w * thr2;
        }
    }
    for &(v_a, kp_a, ti, x_b, w) in &bridge.obs_b_in_a {
        let x_a = sim.point(&x_b);
        let e = main.err_px(v_a, kp_a, &x_a);
        if e < thr {
            score += w * e * e;
            tracks.insert(ti);
        } else {
            score += w * thr2;
        }
    }
    (score, tracks.len())
}

fn refine_sim3(sim: &mut Sim3, main: &Recon, other: &Recon, bridge: &BridgeObs, huber_px: f64, iters: usize) {
    let perturb = |base: &Sim3, d: &[f64; 7]| -> Sim3 {
        let s = base.s * d[0].exp();
        let r = mul3(&rodrigues(&[d[1], d[2], d[3]]), &base.r);
        let t = [base.t[0] + d[4], base.t[1] + d[5], base.t[2] + d[6]];
        Sim3 { s, r, t }
    };
    let residuals = |cur: &Sim3| -> Vec<(f64, f64, f64)> {
        let mut out = Vec::with_capacity(bridge.obs_a_in_b.len() + bridge.obs_b_in_a.len());
        for &(v_b, kp_b, _, x_a, w) in &bridge.obs_a_in_b {
            let (r_a, t_a) = cur.pose(&other.views[v_b].r, &other.views[v_b].t);
            let lens = &other.lenses[other.views[v_b].lens];
            let asp = other.lens_aspects[other.views[v_b].lens];
            match ba::project_px_aspect(&r_a, &t_a, lens, asp, &x_a) {
                Some(q) => out.push((q[0] - other.views[v_b].px[kp_b][0], q[1] - other.views[v_b].px[kp_b][1], w)),
                None => out.push((1e3 * huber_px, 1e3 * huber_px, w)),
            }
        }
        for &(v_a, kp_a, _, x_b, w) in &bridge.obs_b_in_a {
            let x_a = cur.point(&x_b);
            let v = &main.views[v_a];
            match ba::project_px_aspect(&v.r, &v.t, &main.lenses[v.lens], main.lens_aspects[v.lens], &x_a) {
                Some(q) => out.push((q[0] - v.px[kp_a][0], q[1] - v.px[kp_a][1], w)),
                None => out.push((1e3 * huber_px, 1e3 * huber_px, w)),
            }
        }
        out
    };
    let cost_of = |cur: &Sim3| -> f64 {
        residuals(cur)
            .into_iter()
            .map(|(rx, ry, pw)| {
                let e = rx.hypot(ry);
                pw * if e <= huber_px { e * e } else { 2.0 * huber_px * e - huber_px * huber_px }
            })
            .sum()
    };
    let mut cur_cost = cost_of(sim);
    let mut lambda = 1e-3;
    let eps = 1e-6;
    for iter in 0..iters {
        let r0 = residuals(sim);
        let gate = if iter < iters / 2 { 8.0 * main.thr_px } else { 4.0 * main.thr_px };
        let mut cols = vec![vec![(0.0, 0.0); r0.len()]; 7];
        for p in 0..7 {
            let mut d = [0.0; 7];
            d[p] = eps;
            let rp = residuals(&perturb(sim, &d));
            for i in 0..r0.len() {
                cols[p][i] = ((rp[i].0 - r0[i].0) / eps, (rp[i].1 - r0[i].1) / eps);
            }
        }
        let mut h = vec![vec![0.0; 7]; 7];
        let mut g = vec![0.0; 7];
        for i in 0..r0.len() {
            let (rx, ry, pw) = r0[i];
            let e = rx.hypot(ry);
            if e > gate {
                continue;
            }
            let w = pw * if e <= huber_px { 1.0 } else { huber_px / e };
            for a in 0..7 {
                let (jax, jay) = cols[a][i];
                g[a] += w * (jax * rx + jay * ry);
                for b in a..7 {
                    let (jbx, jby) = cols[b][i];
                    let val = w * (jax * jbx + jay * jby);
                    h[a][b] += val;
                    if a != b {
                        h[b][a] += val;
                    }
                }
            }
        }
        let mut accepted = false;
        for _ in 0..6 {
            let mut hd = h.clone();
            for a in 0..7 {
                hd[a][a] += lambda * h[a][a].max(1e-6);
            }
            let ng: Vec<f64> = g.iter().map(|v| -v).collect();
            let Some(step) = solve_small(&hd, &ng) else {
                lambda *= 10.0;
                continue;
            };
            if step.iter().any(|x| !x.is_finite()) || step[0].abs() > 2.0 {
                lambda *= 10.0;
                continue;
            }
            let d = [step[0], step[1], step[2], step[3], step[4], step[5], step[6]];
            let cand = perturb(sim, &d);
            if !(cand.s.is_finite() && cand.s > 1e-4 && cand.s < 1e4) {
                lambda *= 10.0;
                continue;
            }
            let c = cost_of(&cand);
            if c < cur_cost {
                let rel = (cur_cost - c) / cur_cost.max(1e-300);
                *sim = cand;
                cur_cost = c;
                lambda = (lambda * 0.3).max(1e-9);
                accepted = rel > 1e-9;
                break;
            }
            lambda *= 10.0;
        }
        if !accepted {
            break;
        }
    }
}

fn boundary_sim3_candidates(src: &Recon, dst: &Recon, bridge: &BridgeObs, invert: bool) -> Vec<Sim3> {
    let mut counts: Vec<(usize, usize)> = (0..src.views.len())
        .filter(|&v| src.views[v].reg && !dst.views[v].reg)
        .map(|v| (v, src.views[v].track.iter().filter(|&&t| t != NONE && dst.tracks[t as usize].has).count()))
        .filter(|&(_, c)| c >= 6)
        .collect();
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut out = vec![];
    for &(v, _) in counts.iter().take(4) {
        let Some((r_va, t_va, _, _)) = dst.resect_pose_only(v, 6) else { continue };
        let c_va = camera_center_from_w2c(&r_va, &t_va);
        let r_vb = src.views[v].r;
        let c_vb = src.center(v);
        let r_ba = mul3(&tr3(&r_va), &r_vb);
        let mut scales = vec![];
        for (ti, t) in src.tracks.iter().enumerate() {
            if t.has && dst.tracks[ti].has {
                let da = norm(&sub(&dst.tracks[ti].xyz, &c_va));
                let db = norm(&sub(&t.xyz, &c_vb));
                if db > 1e-6 && da > 1e-6 {
                    scales.push(da / db);
                }
            }
        }
        for (v_dst, kp_dst, _, x_src, _) in if invert { &bridge.obs_a_in_b } else { &bridge.obs_b_in_a } {
            let u = mv3(&r_ba, &sub(x_src, &c_vb));
            let c_a = dst.center(*v_dst);
            let n = dst.views[*v_dst].norm[*kp_dst];
            let d = mv3(&tr3(&dst.views[*v_dst].r), &unit(&[n[0], n[1], 1.0]));
            let w = sub(&c_va, &c_a);
            if let Some(s) = scale_from_ray(&w, &u, &d) {
                scales.push(s);
            }
        }
        for (v_src, kp_src, _, x_dst, _) in if invert { &bridge.obs_b_in_a } else { &bridge.obs_a_in_b } {
            if *v_src == v {
                continue;
            }
            let b_vec = mv3(&r_ba, &sub(&src.center(*v_src), &c_vb));
            let n = src.views[*v_src].norm[*kp_src];
            let d = mv3(&r_ba, &mv3(&tr3(&src.views[*v_src].r), &unit(&[n[0], n[1], 1.0])));
            let w = sub(x_dst, &c_va);
            if let Some(s) = scale_from_ray(&w, &scale3(&b_vec, -1.0), &d) {
                scales.push(s);
            }
        }
        if scales.is_empty() {
            continue;
        }
        scales.sort_by(|a, b| a.total_cmp(b));
        let k = scales.len();
        let step = (k / 24).max(1);
        for idx in (0..k).step_by(step) {
            let s = scales[idx];
            let t = sub(&c_va, &scale3(&mv3(&r_ba, &c_vb), s));
            let sim = Sim3 { s, r: r_ba, t };
            out.push(if invert { sim.inverse() } else { sim });
        }
    }
    out
}

fn median_recon_speed(rc: &Recon) -> Option<f64> {
    let ntakes = rc.take_id.iter().copied().max().map_or(0, |m| m + 1);
    let mut speeds = vec![];
    for tid in 0..ntakes {
        let (sp, _, cnt) = rc.take_step_stats(tid);
        if cnt >= 2 && sp > 1e-9 {
            speeds.push(sp);
        }
    }
    if speeds.is_empty() {
        return None;
    }
    speeds.sort_by(|a, b| a.total_cmp(b));
    Some(speeds[speeds.len() / 2])
}

fn shared_view_sim3_candidates(main: &Recon, other: &Recon, pairs_3d: &[(V3, V3)], bridge: &BridgeObs) -> Vec<Sim3> {
    let shared: Vec<usize> = (0..main.views.len()).filter(|&v| main.views[v].reg && other.views[v].reg).collect();
    let mut out = vec![];
    for &v in &shared {
        let r_va = main.views[v].r;
        let c_va = main.center(v);
        let r_vb = other.views[v].r;
        let c_vb = other.center(v);
        let r_ba = mul3(&tr3(&r_va), &r_vb);
        let mut scales = vec![];
        for &u in &shared {
            if u != v {
                let da = norm(&sub(&main.center(u), &c_va));
                let db = norm(&sub(&other.center(u), &c_vb));
                if da > 1e-6 && db > 1e-6 {
                    scales.push(da / db);
                }
            }
        }
        for &(xb, xa) in pairs_3d {
            let da = norm(&sub(&xa, &c_va));
            let db = norm(&sub(&xb, &c_vb));
            if da > 1e-6 && db > 1e-6 {
                scales.push(da / db);
            }
        }
        for &(v_a, kp_a, _, x_b, _) in &bridge.obs_b_in_a {
            if v_a == v {
                continue;
            }
            let u = mv3(&r_ba, &sub(&x_b, &c_vb));
            let c_a = main.center(v_a);
            let n = main.views[v_a].norm[kp_a];
            let d = mv3(&tr3(&main.views[v_a].r), &unit(&[n[0], n[1], 1.0]));
            let w = sub(&c_va, &c_a);
            if let Some(s) = scale_from_ray(&w, &u, &d) {
                scales.push(s);
            }
        }
        for &(v_b, kp_b, _, x_a, _) in &bridge.obs_a_in_b {
            if v_b == v {
                continue;
            }
            let b_vec = mv3(&r_ba, &sub(&other.center(v_b), &c_vb));
            let n = other.views[v_b].norm[kp_b];
            let d = mv3(&r_ba, &mv3(&tr3(&other.views[v_b].r), &unit(&[n[0], n[1], 1.0])));
            let w = sub(&x_a, &c_va);
            if let Some(s) = scale_from_ray(&w, &scale3(&b_vec, -1.0), &d) {
                scales.push(s);
            }
        }
        if let (Some(sp_m), Some(sp_o)) = (median_recon_speed(main), median_recon_speed(other)) {
            let s0 = sp_m / sp_o;
            if s0.is_finite() && s0 > 1e-4 && s0 < 1e4 {
                scales.push(s0);
            }
        }
        if scales.is_empty() {
            continue;
        }
        scales.sort_by(|a, b| a.total_cmp(b));
        let k = scales.len();
        let step = (k / 32).max(1);
        for idx in (0..k).step_by(step) {
            let s = scales[idx];
            let t = sub(&c_va, &scale3(&mv3(&r_ba, &c_vb), s));
            out.push(Sim3 { s, r: r_ba, t });
        }
    }
    out
}

fn take_boundary_vel(rc: &Recon, v: usize) -> Option<(V3, f64, f64)> {
    let vs = rc.take_registered(rc.take_id[v]);
    if vs.len() < 2 {
        return None;
    }
    let pos = vs.iter().position(|&x| x == v)?;
    let (a, b) = if pos == 0 {
        (vs[0], vs[1])
    } else if pos + 1 == vs.len() {
        (vs[pos - 1], vs[pos])
    } else {
        (vs[pos - 1], vs[pos + 1])
    };
    let dt = (rc.time_key[b] - rc.time_key[a]).abs();
    if dt <= 1e-6 {
        return None;
    }
    let sign = if rc.time_key[b] >= rc.time_key[a] { 1.0 } else { -1.0 };
    let vel = scale3(&sub(&rc.center(b), &rc.center(a)), sign / dt);
    let mut dts = vec![];
    let mut min_cos = 1.0f64;
    let vecs: Vec<V3> = vs.windows(2).map(|w| sub(&rc.center(w[1]), &rc.center(w[0]))).collect();
    for w in vs.windows(2) {
        dts.push((rc.time_key[w[1]] - rc.time_key[w[0]]).abs());
    }
    for w in vecs.windows(2) {
        let na = norm(&w[0]);
        let nb = norm(&w[1]);
        if na > 1e-9 && nb > 1e-9 {
            min_cos = min_cos.min(dot(&w[0], &w[1]) / (na * nb));
        }
    }
    dts.sort_by(|a, b| a.total_cmp(b));
    let med_dt = dts[dts.len() / 2].max(1e-3);
    Some((vel, med_dt, min_cos))
}

fn closest_temporal_boundary(main: &Recon, other: &Recon) -> Option<(usize, usize, f64)> {
    let mut best: Option<(usize, usize, f64)> = None;
    for u in 0..main.views.len() {
        if !main.views[u].reg || !main.has_time[u] {
            continue;
        }
        for v in 0..other.views.len() {
            if !other.views[v].reg || !other.has_time[v] || main.views[v].reg {
                continue;
            }
            let dt = (other.time_key[v] - main.time_key[u]).abs();
            if dt > 1e-6 && best.map_or(true, |b| dt < b.2) {
                best = Some((u, v, dt));
            }
        }
    }
    best
}

fn inter_take_continuity_ok(rc: &Recon, main_mask: &[bool]) -> (bool, String) {
    let mut best: Option<(usize, usize, f64)> = None;
    for u in 0..rc.views.len() {
        if !rc.views[u].reg || !main_mask[u] || !rc.has_time[u] {
            continue;
        }
        for v in 0..rc.views.len() {
            if !rc.views[v].reg || main_mask[v] || !rc.has_time[v] {
                continue;
            }
            let dt = (rc.time_key[v] - rc.time_key[u]).abs();
            if dt > 1e-6 && best.map_or(true, |b| dt < b.2) {
                best = Some((u, v, dt));
            }
        }
    }
    let Some((u, v, dt)) = best else { return (true, String::new()) };
    let (sp_u, ang_u, nu) = rc.take_step_stats(rc.take_id[u]);
    let (sp_v, ang_v, nv) = rc.take_step_stats(rc.take_id[v]);
    if nu < 2 || nv < 2 || sp_u <= 1e-9 || sp_v <= 1e-9 {
        return (true, String::new());
    }
    let Some((vel_u, dt_u, cos_u)) = take_boundary_vel(rc, u) else { return (true, String::new()) };
    let Some((vel_v, dt_v, cos_v)) = take_boundary_vel(rc, v) else { return (true, String::new()) };
    let med_dt = 0.5 * (dt_u + dt_v);
    if dt > 12.0 * med_dt {
        return (true, String::new());
    }
    let rot = rot_angle_between(&rc.views[u].r, &rc.views[v].r);
    let max_rot = (12f64.to_radians()).max(6.0 * ang_u.max(ang_v) * dt);
    if rot > max_rot {
        return (false, format!("inter-take rot {:.1}deg > {:.1}deg", rot.to_degrees(), max_rot.to_degrees()));
    }
    let gap = sub(&rc.center(v), &rc.center(u));
    let sp_gap = norm(&gap) / dt;
    if sp_gap < 0.25 * sp_u.min(sp_v) || sp_gap > 3.5 * sp_u.max(sp_v) {
        return (false, format!("inter-take speed {:.3} vs [{:.3}, {:.3}]", sp_gap, sp_u.min(sp_v), sp_u.max(sp_v)));
    }
    if cos_u >= 0.85 && cos_v >= 0.85 {
        let sign = if rc.time_key[v] >= rc.time_key[u] { 1.0 } else { -1.0 };
        let pred_dir = unit(&scale3(&vel_u, sign));
        let act_dir = unit(&gap);
        let dir_cos = dot(&act_dir, &pred_dir);
        let vel_cos = dot(&unit(&vel_u), &unit(&vel_v));
        if dir_cos < 0.3 || vel_cos < 0.5 {
            return (false, format!("inter-take dir_cos={dir_cos:.2} vel_cos={vel_cos:.2}"));
        }
    }
    (true, format!("rot={:.2}deg sp_gap={:.3}", rot.to_degrees(), sp_gap))
}

fn temporal_continuation_sim3(main: &Recon, other: &Recon) -> Vec<Sim3> {
    let Some((u, v, dt)) = closest_temporal_boundary(main, other) else { return vec![] };
    let Some((vel_m, dt_m, _)) = take_boundary_vel(main, u) else { return vec![] };
    let Some((vel_o, dt_o, _)) = take_boundary_vel(other, v) else { return vec![] };
    let med_dt = 0.5 * (dt_m + dt_o);
    if dt > 12.0 * med_dt {
        return vec![];
    }
    let sp_m = norm(&vel_m);
    let sp_o = norm(&vel_o);
    if sp_m <= 1e-9 || sp_o <= 1e-9 {
        return vec![];
    }
    let r_ba = mul3(&tr3(&main.views[u].r), &other.views[v].r);
    let c_u = main.center(u);
    let c_v_o = other.center(v);
    let dt_signed = other.time_key[v] - main.time_key[u];
    let s0 = sp_m / sp_o;
    let mut out = vec![];
    for &sk in &[0.65, 0.8, 0.95, 1.1, 1.3] {
        let s = s0 * sk;
        for &dk in &[0.65, 0.85, 1.0, 1.15] {
            let c_v_pred = [c_u[0] + dk * dt_signed * vel_m[0], c_u[1] + dk * dt_signed * vel_m[1], c_u[2] + dk * dt_signed * vel_m[2]];
            let t = sub(&c_v_pred, &scale3(&mv3(&r_ba, &c_v_o), s));
            out.push(Sim3 { s, r: r_ba, t });
        }
    }
    out
}

fn epipolar_bridge_sim3_candidates(main: &Recon, other: &Recon, matches: &[MatchPair], bridge: &BridgeObs) -> Vec<Sim3> {
    let mut pairs: Vec<(usize, usize, &MatchPair, bool)> = vec![];
    for m in matches {
        if m.correspondences.len() < 15 {
            continue;
        }
        let a_in_m = main.views[m.i].reg && !other.views[m.i].reg;
        let b_in_o = other.views[m.j].reg && !main.views[m.j].reg;
        let b_in_m = main.views[m.j].reg && !other.views[m.j].reg;
        let a_in_o = other.views[m.i].reg && !main.views[m.i].reg;
        if a_in_m && b_in_o {
            pairs.push((m.i, m.j, m, false));
        } else if b_in_m && a_in_o {
            pairs.push((m.j, m.i, m, true));
        }
    }
    pairs.sort_by(|a, b| b.2.correspondences.len().cmp(&a.2.correspondences.len()));
    pairs.truncate(10);
    if pairs.is_empty() || bridge.obs_a_in_b.len() + bridge.obs_b_in_a.len() < 4 {
        return vec![];
    }

    let mut eqs: Vec<([f64; 4], f64, [f64; 4], f64)> = Vec::new();
    let mut rots: Vec<M3> = Vec::new();
    for (va, vb, m, flip) in pairs {
        let p1: Vec<V2> = m
            .correspondences
            .iter()
            .map(|c| {
                let ka = if flip { c[1] as usize } else { c[0] as usize };
                main.views[va].norm[ka]
            })
            .collect();
        let p2: Vec<V2> = m
            .correspondences
            .iter()
            .map(|c| {
                let kb = if flip { c[0] as usize } else { c[1] as usize };
                other.views[vb].norm[kb]
            })
            .collect();
        let f = 0.5 * (main.focal(va) + other.focal(vb));
        let thr = main.thr_px / f;
        let seed = main.seed ^ ((va as u64) << 24) ^ (vb as u64) ^ 0xbeef;
        let Some(rs) = ransac_epipolar(&p1, &p2, thr, seed, true, 1200) else {
            continue;
        };
        if rs.count < 15 {
            continue;
        }
        let Some((r_ab, _, _)) = pose_from_essential(&rs.model, &p1, &p2, &rs.inliers) else {
            continue;
        };
        let r_sim = mul3(&tr3(&main.views[va].r), &mul3(&tr3(&r_ab), &other.views[vb].r));
        if rots.iter().all(|r0| rot_angle_between(r0, &r_sim) > 3.0_f64.to_radians()) {
            rots.push(r_sim);
        }
    }
    let mut out = vec![];
    let mut rng = Rng::new(main.seed ^ 0x7711);
    for r_sim in rots.into_iter().take(6) {
        eqs.clear();
        let r_sim_t = tr3(&r_sim);
        for &(v_a, kp_a, _, x_b, _) in &bridge.obs_b_in_a {
            let va = &main.views[v_a];
            let n = va.norm[kp_a];
            let p = mv3(&va.r, &mv3(&r_sim, &x_b));
            let r = &va.r;
            let t = &va.t;
            let e0 = [p[0] - n[0] * p[2], r[0] - n[0] * r[6], r[1] - n[0] * r[7], r[2] - n[0] * r[8]];
            let b0 = n[0] * t[2] - t[0];
            let e1 = [p[1] - n[1] * p[2], r[3] - n[1] * r[6], r[4] - n[1] * r[7], r[5] - n[1] * r[8]];
            let b1 = n[1] * t[2] - t[1];
            eqs.push((e0, b0, e1, b1));
        }
        for &(v_b, kp_b, _, x_a, _) in &bridge.obs_a_in_b {
            let vb = &other.views[v_b];
            let n = vb.norm[kp_b];
            let ra = mul3(&vb.r, &r_sim_t);
            let q = mv3(&ra, &x_a);
            let tb = &vb.t;
            let e0 = [tb[0] - n[0] * tb[2], -(ra[0] - n[0] * ra[6]), -(ra[1] - n[0] * ra[7]), -(ra[2] - n[0] * ra[8])];
            let b0 = n[0] * q[2] - q[0];
            let e1 = [tb[1] - n[1] * tb[2], -(ra[3] - n[1] * ra[6]), -(ra[4] - n[1] * ra[7]), -(ra[5] - n[1] * ra[8])];
            let b1 = n[1] * q[2] - q[1];
            eqs.push((e0, b0, e1, b1));
        }
        let ne = eqs.len();
        if ne < 3 {
            continue;
        }
        let mut best_for_r: Option<(Sim3, f64)> = None;
        let trials = (ne * ne).clamp(24, 90);
        let mut sample = Vec::with_capacity(2);
        for _ in 0..trials {
            sample_distinct(&mut rng, ne, 2, &mut sample);
            let (e0, b0, e1, b1) = eqs[sample[0]];
            let (e2, b2, e3, b3) = eqs[sample[1]];
            let a_mat = vec![e0.to_vec(), e1.to_vec(), e2.to_vec(), e3.to_vec()];
            let rhs = vec![b0, b1, b2, b3];
            let Some(sol) = solve_small(&a_mat, &rhs) else {
                continue;
            };
            let s = sol[0];
            if !(s.is_finite() && s > 1e-4 && s < 1e4) {
                continue;
            }
            let sim = Sim3 { s, r: r_sim, t: [sol[1], sol[2], sol[3]] };
            let (sc, _) = eval_sim3(&sim, main, other, bridge);
            if best_for_r.map_or(true, |b| sc < b.1) {
                best_for_r = Some((sim, sc));
            }
        }
        if let Some((sim, _)) = best_for_r {
            out.push(sim);
        }
    }
    out
}

fn guided_bridge_obs(sim: &Sim3, main: &Recon, other: &Recon, features: &[FeatureSet], rad_px: f64, min_cos: f32) -> BridgeObs {
    let mut by_frame = vec![&[][..]; main.views.len()];
    for fs in features {
        if let Some(slot) = by_frame.get_mut(fs.frame_idx) {
            *slot = fs.keypoints.as_slice();
        }
    }
    let bnd = closest_temporal_boundary(main, other);
    let mut main_views: Vec<usize> = (0..main.views.len()).filter(|&v| main.views[v].reg && !other.views[v].reg).collect();
    let mut other_views: Vec<usize> = (0..other.views.len()).filter(|&v| other.views[v].reg && !main.views[v].reg).collect();
    let other_pts: Vec<V3> = other.tracks.iter().filter(|t| t.has && t.angle >= other.min_angle).step_by((other.tracks.len() / 400).max(1)).map(|t| sim.point(&t.xyz)).collect();
    let main_pts: Vec<V3> = main.tracks.iter().filter(|t| t.has && t.angle >= main.min_angle).step_by((main.tracks.len() / 400).max(1)).map(|t| t.xyz).collect();
    let covis_score = |r: &M3, t: &V3, l: &[f64; 7], asp: f64, dim: (f64, f64), pts: &[V3]| -> usize {
        pts.iter()
            .filter(|x| {
                ba::project_px_aspect(r, t, l, asp, x)
                    .is_some_and(|q| q[0] >= 0.0 && q[0] < dim.0 && q[1] >= 0.0 && q[1] < dim.1)
            })
            .count()
    };
    let mut main_ranked: Vec<(usize, usize)> = main_views
        .iter()
        .map(|&v| {
            let vw = &main.views[v];
            let s = covis_score(&vw.r, &vw.t, &main.lenses[vw.lens], main.lens_aspects[vw.lens], main.lens_dims[vw.lens], &other_pts);
            (v, s)
        })
        .collect();
    main_ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut other_ranked: Vec<(usize, usize)> = other_views
        .iter()
        .map(|&v| {
            let vw = &other.views[v];
            let (ra, ta) = sim.pose(&vw.r, &vw.t);
            let s = covis_score(&ra, &ta, &other.lenses[vw.lens], other.lens_aspects[vw.lens], other.lens_dims[vw.lens], &main_pts);
            (v, s)
        })
        .collect();
    other_ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    main_views = main_ranked.into_iter().take(6).map(|x| x.0).collect();
    other_views = other_ranked.into_iter().take(6).map(|x| x.0).collect();
    if let Some((u0, v0, _)) = bnd {
        if !main_views.contains(&u0) && main.views[u0].reg && !other.views[u0].reg {
            main_views.push(u0);
        }
        if !other_views.contains(&v0) && other.views[v0].reg && !main.views[v0].reg {
            other_views.push(v0);
        }
    }
    let rad2 = rad_px * rad_px;
    let cell_sz = rad_px.max(4.0);
    let ang_tol = 30f32.to_radians();
    let wrap_diff = |a: f32, b: f32| -> f32 {
        let mut d = a - b;
        while d > std::f32::consts::PI { d -= 2.0 * std::f32::consts::PI; }
        while d < -std::f32::consts::PI { d += 2.0 * std::f32::consts::PI; }
        d.abs()
    };
    let match_side = |src: &Recon, dst: &Recon, dst_views: &[usize], xform: &dyn Fn(&V3) -> V3, pose_fn: &dyn Fn(usize) -> (M3, V3, [f64; 7], f64)| -> Vec<(usize, usize, usize, V3, f64)> {
        let mut out = vec![];
        for &vd in dst_views {
            let kps_d = by_frame[vd];
            if kps_d.is_empty() {
                continue;
            }
            let (rd, td, ld, ad) = pose_fn(vd);
            let (w_img, h_img) = dst.lens_dims[dst.views[vd].lens];
            let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (k, kp) in kps_d.iter().enumerate() {
                grid.entry(((kp.x as f64 / cell_sz).floor() as i32, (kp.y as f64 / cell_sz).floor() as i32)).or_default().push(k);
            }
            let mut cands: Vec<(f32, usize, usize, V3, f64)> = vec![];
            for (ti, t) in src.tracks.iter().enumerate() {
                if !t.has || t.angle < src.min_angle {
                    continue;
                }
                let xw = xform(&t.xyz);
                let Some(q) = ba::project_px_aspect(&rd, &td, &ld, ad, &xw) else { continue };
                if !(q[0] >= 0.0 && q[0] < w_img && q[1] >= 0.0 && q[1] < h_img) {
                    continue;
                }
                let (gx, gy) = ((q[0] / cell_sz).floor() as i32, (q[1] / cell_sz).floor() as i32);
                let mut best: Option<(f32, f32, usize)> = None;
                for yy in gy - 1..=gy + 1 {
                    for xx in gx - 1..=gx + 1 {
                        let Some(keys) = grid.get(&(xx, yy)) else { continue };
                        for &kd in keys {
                            let dx = kps_d[kd].x as f64 - q[0];
                            let dy = kps_d[kd].y as f64 - q[1];
                            if dx * dx + dy * dy > rad2 {
                                continue;
                            }
                            let mut c_max = -2.0f32;
                            for (&(fs_v, fs_k), &act) in t.obs.iter().zip(&t.active) {
                                if !act {
                                    continue;
                                }
                                let ks = &by_frame[fs_v as usize][fs_k as usize];
                                if wrap_diff(ks.angle, kps_d[kd].angle) > ang_tol {
                                    continue;
                                }
                                let dot = crate::features::dot128(&ks.descriptor, &kps_d[kd].descriptor);
                                if dot > c_max {
                                    c_max = dot;
                                }
                            }
                            if c_max >= min_cos {
                                match best {
                                    None => best = Some((c_max, -2.0, kd)),
                                    Some((b1, b2, bk)) => {
                                        if c_max > b1 {
                                            best = Some((c_max, b1, kd));
                                        } else if c_max > b2 {
                                            best = Some((b1, c_max, bk));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some((b1, b2, kd)) = best {
                    let d1 = (2.0 - 2.0 * b1).max(0.0);
                    let d2 = (2.0 - 2.0 * b2).max(1e-6);
                    if b2 < 0.0 || d1 < 0.85 * 0.85 * d2 || b1 >= 0.92 {
                        let aw = (t.angle / 3.0f64.to_radians()).clamp(0.15, 1.0);
                        cands.push((b1, kd, ti, t.xyz, aw * aw));
                    }
                }
            }
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
            let mut used = vec![false; kps_d.len()];
            for (_, kd, ti, xyz, w) in cands {
                if !used[kd] {
                    used[kd] = true;
                    out.push((vd, kd, ti, xyz, w));
                }
            }
        }
        out
    };
    let obs_a_in_b = match_side(
        main,
        other,
        &other_views,
        &|x| *x,
        &|vb| {
            let (ra, ta) = sim.pose(&other.views[vb].r, &other.views[vb].t);
            let lidx = other.views[vb].lens;
            (ra, ta, other.lenses[lidx], other.lens_aspects[lidx])
        },
    );
    let obs_b_in_a = match_side(
        other,
        main,
        &main_views,
        &|x| sim.point(x),
        &|va| {
            let lidx = main.views[va].lens;
            (main.views[va].r, main.views[va].t, main.lenses[lidx], main.lens_aspects[lidx])
        },
    );
    BridgeObs { obs_a_in_b, obs_b_in_a }
}

fn try_merge_component(main: &Recon, other: &Recon, features: &[FeatureSet], matches: &[MatchPair], lens_free: bool, log: &mut Vec<String>) -> Option<(Recon, usize, f64)> {
    let mut pairs_3d: Vec<(V3, V3)> = vec![];
    let mut obs_a_in_b = vec![];
    let mut obs_b_in_a = vec![];
    for ti in 0..main.tracks.len() {
        let ta = &main.tracks[ti];
        let tb = &other.tracks[ti];
        let both = ta.has && tb.has;
        if both {
            pairs_3d.push((tb.xyz, ta.xyz));
        }
        if ta.has {
            let aw = (main.track_angle(ti) / 3.0f64.to_radians()).clamp(0.15, 1.0);
            let w = aw * aw * if both { 2.0 } else { 1.0 };
            let from_main_only = ta.obs.iter().zip(&ta.active).any(|(o, &a)| a && !other.views[o.0 as usize].reg);
            for &(f, kp) in &ta.obs {
                let v = f as usize;
                if other.views[v].reg && (both || !main.views[v].reg || from_main_only) {
                    obs_a_in_b.push((v, kp as usize, ti, ta.xyz, w));
                }
            }
        }
        if tb.has {
            let aw = (other.track_angle(ti) / 3.0f64.to_radians()).clamp(0.15, 1.0);
            let w = aw * aw * if both { 2.0 } else { 1.0 };
            let from_other_only = tb.obs.iter().zip(&tb.active).any(|(o, &a)| a && !main.views[o.0 as usize].reg);
            for &(f, kp) in &tb.obs {
                let v = f as usize;
                if main.views[v].reg && (both || !other.views[v].reg || from_other_only) {
                    obs_b_in_a.push((v, kp as usize, ti, tb.xyz, w));
                }
            }
        }
    }
    let shared_views = (0..main.views.len()).filter(|&v| main.views[v].reg && other.views[v].reg).count();
    let base_bridge = BridgeObs { obs_a_in_b, obs_b_in_a };
    let mut cands = shared_view_sim3_candidates(main, other, &pairs_3d, &base_bridge);
    if pairs_3d.len() >= 3 {
        let mut rng = Rng::new(main.seed ^ 0x51a3 ^ (pairs_3d.len() as u64));
        let mut sample = Vec::with_capacity(3);
        let iters = (pairs_3d.len() * pairs_3d.len()).clamp(50, 600);
        for _ in 0..iters {
            sample_distinct(&mut rng, pairs_3d.len(), 3, &mut sample);
            let src = [pairs_3d[sample[0]].0, pairs_3d[sample[1]].0, pairs_3d[sample[2]].0];
            let dst = [pairs_3d[sample[0]].1, pairs_3d[sample[1]].1, pairs_3d[sample[2]].1];
            if let Some(sim) = sim3_from_3pts(&src, &dst) {
                cands.push(sim);
            }
        }
    }
    cands.extend(boundary_sim3_candidates(other, main, &base_bridge, false));
    cands.extend(boundary_sim3_candidates(main, other, &base_bridge, true));
    cands.extend(epipolar_bridge_sim3_candidates(main, other, matches, &base_bridge));
    let temp_seeds = temporal_continuation_sim3(main, other);
    let mut best_temp: Option<(Sim3, usize)> = None;
    for seed in temp_seeds {
        let gb = guided_bridge_obs(&seed, main, other, features, 24.0, 0.87);
        let tot = gb.obs_a_in_b.len() + gb.obs_b_in_a.len();
        if best_temp.as_ref().map_or(true, |b| tot > b.1) {
            best_temp = Some((seed, tot));
        }
    }
    let mut guided_cands: Vec<(Sim3, BridgeObs)> = vec![];
    if let Some((mut sim, tot)) = best_temp {
        if tot >= 12 {
            for &(rad, min_c) in &[(24.0, 0.87f32), (10.0, 0.86f32), (5.0, 0.85f32)] {
                let mut gb = guided_bridge_obs(&sim, main, other, features, rad, min_c);
                gb.obs_a_in_b.extend(base_bridge.obs_a_in_b.iter().copied());
                gb.obs_b_in_a.extend(base_bridge.obs_b_in_a.iter().copied());
                if gb.obs_a_in_b.len() + gb.obs_b_in_a.len() >= 12 {
                    refine_sim3(&mut sim, main, other, &gb, 0.5 * main.thr_px, 20);
                }
            }
            let mut gb_final = guided_bridge_obs(&sim, main, other, features, 2.0 * main.thr_px, 0.86);
            gb_final.obs_a_in_b.extend(base_bridge.obs_a_in_b.iter().copied());
            gb_final.obs_b_in_a.extend(base_bridge.obs_b_in_a.iter().copied());
            guided_cands.push((sim, gb_final));
        }
    }
    if !cands.is_empty() {
        let use_base = base_bridge.obs_a_in_b.len() + base_bridge.obs_b_in_a.len() >= 6;
        let mut chosen_geoms: Vec<Sim3> = vec![];
        if use_base {
            let mut scored_cands: Vec<(Sim3, f64, usize)> = cands
                .into_iter()
                .map(|sim| {
                    let (sc, ntr) = eval_sim3(&sim, main, other, &base_bridge);
                    (sim, sc, ntr)
                })
                .collect();
            scored_cands.sort_by(|a, b| a.1.total_cmp(&b.1).then(b.2.cmp(&a.2)));
            for (sim, _, _) in scored_cands {
                if chosen_geoms.len() >= 2 {
                    break;
                }
                if chosen_geoms.iter().all(|g| rot_angle_between(&g.r, &sim.r) > 5.0_f64.to_radians() || (g.s / sim.s).max(sim.s / g.s) > 1.25) {
                    chosen_geoms.push(sim);
                }
            }
        } else {
            let mut dedup_cands: Vec<Sim3> = vec![];
            for sim in cands {
                if dedup_cands.len() >= 8 {
                    break;
                }
                if dedup_cands.iter().all(|g| rot_angle_between(&g.r, &sim.r) > 4.0_f64.to_radians() || (g.s / sim.s).max(sim.s / g.s) > 1.2) {
                    dedup_cands.push(sim);
                }
            }
            let mut scored_guided: Vec<(Sim3, usize)> = dedup_cands
                .into_iter()
                .map(|sim| {
                    let gb = guided_bridge_obs(&sim, main, other, features, 18.0, 0.86);
                    let tot = gb.obs_a_in_b.len() + gb.obs_b_in_a.len();
                    (sim, tot)
                })
                .filter(|&(_, tot)| tot >= 12)
                .collect();
            scored_guided.sort_by(|a, b| b.1.cmp(&a.1));
            for (sim, _) in scored_guided.into_iter().take(2) {
                chosen_geoms.push(sim);
            }
        }
        for mut sim in chosen_geoms {
            if use_base {
                refine_sim3(&mut sim, main, other, &base_bridge, 0.5 * main.thr_px, 25);
            }
            for &(rad, min_c) in &[(14.0, 0.86f32), (6.0, 0.85f32)] {
                let mut gb_step = guided_bridge_obs(&sim, main, other, features, rad, min_c);
                gb_step.obs_a_in_b.extend(base_bridge.obs_a_in_b.iter().copied());
                gb_step.obs_b_in_a.extend(base_bridge.obs_b_in_a.iter().copied());
                if gb_step.obs_a_in_b.len() + gb_step.obs_b_in_a.len() >= 12 {
                    refine_sim3(&mut sim, main, other, &gb_step, 0.5 * main.thr_px, 20);
                }
            }
            let mut gb = guided_bridge_obs(&sim, main, other, features, 2.0 * main.thr_px, 0.86);
            gb.obs_a_in_b.extend(base_bridge.obs_a_in_b.iter().copied());
            gb.obs_b_in_a.extend(base_bridge.obs_b_in_a.iter().copied());
            guided_cands.push((sim, gb));
        }
    }
    if guided_cands.is_empty() {
        log.push(format!("merge skip: no hypotheses ({}+{} obs, {shared_views} shared)", base_bridge.obs_a_in_b.len(), base_bridge.obs_b_in_a.len()));
        return None;
    }
    let mut best_merged: Option<(Recon, usize, f64)> = None;
    for (sim, bridge) in guided_cands {
        let (_, pre_tracks) = eval_sim3(&sim, main, other, &bridge);
        if pre_tracks < 12 || !(sim.s.is_finite() && sim.s > 1e-4 && sim.s < 1e4) {
            log.push(format!("merge cand reject pre-BA: {pre_tracks} tracks, scale {:.3}", sim.s));
            continue;
        }
        if let (Some(sp_m), Some(sp_o)) = (median_recon_speed(main), median_recon_speed(other)) {
            let ratio = (sim.s * sp_o) / sp_m;
            if !(0.15..=6.5).contains(&ratio) {
                log.push(format!("merge cand reject speed ratio {ratio:.2} (scale {:.3})", sim.s));
                continue;
            }
        }
        let mut merged = main.clone();
        let mut main_mask = vec![false; merged.views.len()];
        for v in 0..merged.views.len() {
            main_mask[v] = merged.views[v].reg;
        }
        for &v in &other.order {
            if merged.views[v].reg {
                continue;
            }
            let (r_a, t_a) = sim.pose(&other.views[v].r, &other.views[v].t);
            merged.views[v].r = r_a;
            merged.views[v].t = t_a;
            merged.views[v].reg = true;
            merged.views[v].fail_count = 0;
            merged.order.push(v);
        }
        let (cont_pre, cont_msg) = inter_take_continuity_ok(&merged, &main_mask);
        if !cont_pre && pre_tracks < 45 {
            log.push(format!("merge cand reject pre-BA continuity: {cont_msg} (pre={pre_tracks}, scale {:.3})", sim.s));
            continue;
        }
        let init_gate = 1.5 * merged.thr_px;
        for ti in 0..merged.tracks.len() {
            let tb = &other.tracks[ti];
            if !merged.tracks[ti].has && tb.has {
                let x = sim.point(&tb.xyz);
                let nobs = merged.tracks[ti].obs.len();
                let mut active = vec![false; nobs];
                let mut cnt = 0usize;
                for k in 0..nobs {
                    let o = merged.tracks[ti].obs[k];
                    let v = o.0 as usize;
                    if merged.views[v].reg && merged.err_px(v, o.1 as usize, &x) < init_gate {
                        active[k] = true;
                        cnt += 1;
                    }
                }
                if cnt >= 2 {
                    merged.tracks[ti].xyz = x;
                    merged.tracks[ti].has = true;
                    merged.tracks[ti].active = active;
                }
            } else if merged.tracks[ti].has {
                let x = merged.tracks[ti].xyz;
                let nobs = merged.tracks[ti].obs.len();
                for k in 0..nobs {
                    let o = merged.tracks[ti].obs[k];
                    let v = o.0 as usize;
                    if merged.views[v].reg && !merged.tracks[ti].active[k] && merged.err_px(v, o.1 as usize, &x) < init_gate {
                        merged.tracks[ti].active[k] = true;
                    }
                }
            }
        }
        let mut claimed: Vec<Vec<bool>> = merged.views.iter().map(|v| vec![false; v.px.len()]).collect();
        for t in merged.tracks.iter().filter(|t| t.has) {
            for (&(f, k), &act) in t.obs.iter().zip(&t.active) {
                if act {
                    claimed[f as usize][k as usize] = true;
                }
            }
        }
        for &(v_b, kp_b, ti, x_a, _) in &bridge.obs_a_in_b {
            if !merged.tracks[ti].has || claimed[v_b][kp_b] {
                continue;
            }
            if merged.err_px(v_b, kp_b, &x_a) < init_gate && !merged.tracks[ti].obs.iter().any(|o| o.0 as usize == v_b) {
                merged.tracks[ti].obs.push((v_b as u32, kp_b as u32));
                merged.tracks[ti].active.push(true);
                claimed[v_b][kp_b] = true;
            }
        }
        for &(v_a, kp_a, ti, _, _) in &bridge.obs_b_in_a {
            if !merged.tracks[ti].has || claimed[v_a][kp_a] {
                continue;
            }
            let x = merged.tracks[ti].xyz;
            if merged.err_px(v_a, kp_a, &x) < init_gate && !merged.tracks[ti].obs.iter().any(|o| o.0 as usize == v_a) {
                merged.tracks[ti].obs.push((v_a as u32, kp_a as u32));
                merged.tracks[ti].active.push(true);
                claimed[v_a][kp_a] = true;
            }
        }
        merged.retriangulate();
        merged.run_ba(true, None, lens_free, 20);
        merged.filter();
        merged.complete_tracks(features);
        merged.run_ba(true, None, lens_free, 25);
        merged.filter();
        let err_a = main.mean_error();
        let err_b = other.mean_error();
        let err_m = merged.mean_error();
        let max_err = (1.35 * err_a.max(err_b) + 0.35).min(1.4);
        if !err_m.is_finite() || err_m > max_err {
            log.push(format!("merge reject post-BA reproj {err_m:.3} > {max_err:.3}"));
            continue;
        }
        let jump = merged.max_take_jump_ratio();
        if jump > 4.0 {
            log.push(format!("merge reject post-BA jump ratio {jump:.2}"));
            continue;
        }
        let bridge_tracks = merged
            .tracks
            .iter()
            .filter(|t| {
                t.has
                    && t.obs.iter().zip(&t.active).any(|(o, &a)| a && main_mask[o.0 as usize])
                    && t.obs.iter().zip(&t.active).any(|(o, &a)| a && !main_mask[o.0 as usize])
            })
            .count();
        let (cont_post, post_msg) = inter_take_continuity_ok(&merged, &main_mask);
        if !cont_post && !(bridge_tracks >= 55 && err_m < 0.8) {
            log.push(format!("merge reject post-BA continuity: {post_msg} (reproj={err_m:.3})"));
            continue;
        }
        if bridge_tracks < 20 {
            log.push(format!("merge reject post-BA bridge tracks {bridge_tracks} < 20 (pre={pre_tracks}, reproj={err_m:.3}, {post_msg})"));
            continue;
        }
        if best_merged.as_ref().map_or(true, |b| bridge_tracks > b.1) {
            best_merged = Some((merged, bridge_tracks, sim.s));
        }
    }
    best_merged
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
    let tracks = build_tracks(n, &kp_counts, matches);
    if tracks.is_empty() {
        return Err("sfm: no feature tracks".into());
    }
    let mut notes = vec![format!("{} tracks from {} verified pairs", tracks.len(), matches.len())];
    let known = packet.intrinsics.is_some();
    let d = packet.frames.iter().map(|f| f.width.max(f.height)).max().unwrap_or(1) as f64;
    let focal = if known {
        None
    } else {
        let sc = self_calibrate_focal(packet, matches);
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
        let results: Vec<(f64, f64, usize, f64)> = cands
            .par_iter()
            .map(|&f| {
                let base = Recon::new(packet, features, &tracks, Some(f), 17);
                let pairs = rank_init_pairs_masked(&base, matches, None, 24);
                match attempt(&base, matches, &pairs, probe, false, 2, None) {
                    Some((mut rc, _)) => {
                        rc.polish(false);
                        let err = rc.mean_error();
                        (f, rc.inlier_score(), rc.registered(), if err.is_finite() { err } else { 1e9 })
                    }
                    None => (f, 0.0, 0, 1e9),
                }
            })
            .collect();
        let max_score = results.iter().map(|x| x.1).fold(0.0f64, f64::max);
        let best = results
            .iter()
            .copied()
            .filter(|x| x.1 >= 0.985 * max_score && x.1 > 0.0)
            .min_by(|a, b| a.3.total_cmp(&b.3));
        notes.push(format!(
            "focal seeds: {}",
            results.iter().map(|(f, s, r, _)| format!("{f:.0}px score {s:.0} views {r}")).collect::<Vec<_>>().join(", ")
        ));
        if let Some(f) = sc {
            notes.push(format!("self-calibrated focal {f:.1} px"));
        }
        Some(best.map(|b| b.0).unwrap_or(sc.unwrap_or(1.2 * d)))
    };
    let base = Recon::new(packet, features, &tracks, focal, 17);
    let pairs = rank_init_pairs_masked(&base, matches, None, 60);
    if pairs.is_empty() {
        return Err("sfm: no image pair has enough parallax and inliers to initialise".into());
    }
    let (mut rc, init_k) = attempt(&base, matches, &pairs, n, !known, 6, None).ok_or("sfm: every initial pair failed to triangulate")?;
    rc.polish(!known);
    for _ in 0..3 {
        let before = rc.registered();
        for v in rc.views.iter_mut() {
            v.fail_count = 0;
        }
        rc.grow(n, !known, 10);
        if rc.registered() == before {
            break;
        }
        rc.polish(!known);
    }
    if rc.registered() < n {
        let mut components: Vec<(Recon, usize)> = vec![(rc, init_k)];
        let mut assigned: Vec<bool> = components[0].0.views.iter().map(|v| v.reg).collect();
        for _ in 0..6 {
            let rem_mask: Vec<bool> = assigned.iter().map(|&a| !a).collect();
            if rem_mask.iter().filter(|&&a| a).count() < 2 {
                break;
            }
            let mut sub_base = base.clone();
            let shared_calibrated = !known && components[0].0.lenses.len() == sub_base.lenses.len();
            if shared_calibrated {
                sub_base.lenses = components[0].0.lenses.clone();
                sub_base.lens_aspects = components[0].0.lens_aspects.clone();
                sub_base.focal_priors = sub_base.lenses.iter().map(|l| l[0]).collect();
                sub_base.update_norm();
            }
            let sub_lens_free = !known && !shared_calibrated;
            let sub_pairs = rank_init_pairs_masked(&sub_base, matches, Some(&rem_mask), 40);
            let Some((mut sub_rc, sub_k)) = attempt(&sub_base, matches, &sub_pairs, n, sub_lens_free, 3, Some(&rem_mask)) else { break };
            sub_rc.polish(sub_lens_free);
            for _ in 0..2 {
                let before = sub_rc.registered();
                for v in sub_rc.views.iter_mut() {
                    v.fail_count = 0;
                }
                sub_rc.grow_masked(n, sub_lens_free, 10, Some(&rem_mask));
                if sub_rc.registered() == before {
                    break;
                }
                sub_rc.polish(sub_lens_free);
            }
            if sub_rc.registered() < 2 {
                break;
            }
            for (v, view) in sub_rc.views.iter().enumerate() {
                if view.reg {
                    assigned[v] = true;
                }
            }
            components.push((sub_rc, sub_k));
        }
        if components.len() > 1 {
            let sizes: Vec<usize> = components.iter().map(|c| c.0.registered()).collect();
            notes.push(format!("multi-component init produced {} components with view counts {:?}", components.len(), sizes));
            components.sort_by(|a, b| b.0.registered().cmp(&a.0.registered()).then(b.0.inlier_score().total_cmp(&a.0.inlier_score())));
            let (mut main_rc, main_k) = components.remove(0);
            let mut others = components;
            loop {
                let mut best_merge: Option<(usize, Recon, usize, f64)> = None;
                for (idx, (other, _)) in others.iter().enumerate() {
                    if let Some((merged, nbridge, scale)) = try_merge_component(&main_rc, other, features, matches, !known, &mut notes) {
                        if best_merge.as_ref().map_or(true, |b| nbridge > b.2) {
                            best_merge = Some((idx, merged, nbridge, scale));
                        }
                    }
                }
                if let Some((idx, merged, nbridge, scale)) = best_merge {
                    let added_views = merged.registered().saturating_sub(main_rc.registered());
                    notes.push(format!("merged component (+{added_views} views, {nbridge} bridge tracks, scale {scale:.3})"));
                    main_rc = merged;
                    for v in &mut main_rc.views {
                        if !v.reg {
                            v.fail_count = 0;
                        }
                    }
                    others.remove(idx);
                } else {
                    break;
                }
            }
            for v in &mut main_rc.views {
                if !v.reg {
                    v.fail_count = 0;
                }
            }
            for _ in 0..2 {
                let before = main_rc.registered();
                main_rc.grow(n, !known, 8);
                if main_rc.registered() == before {
                    break;
                }
                main_rc.polish(!known);
            }
            rc = main_rc;
            let m = &matches[main_k];
            notes.push(format!("primary component initial pair {} / {}", packet.frames[m.i].id, packet.frames[m.j].id));
        } else {
            rc = components.remove(0).0;
        }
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
        let (added, nearby) = rc.complete_tracks(features);
        notes.push(format!("guided completion attached {added} observations from {nearby} projected track-view pairs with unused keypoints within 3 px"));
        if added == 0 {
            break;
        }
        rc.run_ba_with_huber(true, None, !known, 40, 1.0);
        rc.filter();
    }
    if rc.registered() < n {
        for v in &mut rc.views {
            if !v.reg {
                v.fail_count = 0;
            }
        }
        let before = rc.registered();
        rc.grow(n, !known, 8);
        if rc.registered() > before {
            rc.polish(!known);
            let _ = rc.complete_tracks(features);
            rc.run_ba_with_huber(true, None, !known, 40, 1.0);
            rc.filter();
        }
    }
    let m = &matches[init_k];
    notes.push(format!("initial pair {} / {}", packet.frames[m.i].id, packet.frames[m.j].id));
    notes.push(format!("registered {} of {} views", rc.registered(), n));
    let mut poses = vec![];
    for (i, f) in packet.frames.iter().enumerate() {
        let v = &rc.views[i];
        let l = rc.lenses[v.lens];
        let asp = rc.lens_aspects[v.lens];
        poses.push(CameraPose {
            frame_idx: i,
            id: f.id.clone(),
            r_w2c: if v.reg { v.r } else { IDENTITY },
            t_w2c: if v.reg { v.t } else { [0.0; 3] },
            focal: l[0],
            focal_y: l[0] * asp,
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
    let fy0 = l0[0] * rc.lens_aspects[0];
    notes.push(format!("sfm lens: focal {:.1}/{:.1} px, principal ({:.1}, {:.1}), k1 {:.4}, k2 {:.4}", l0[0], fy0, l0[1], l0[2], l0[3], l0[4]));
    let mean = if cnt > 0 { sum / cnt as f64 } else { rc.mean_error() };
    Ok(SparseModel { poses, inlier_tracks: out_tracks.len(), tracks: out_tracks, frame: FrameKind::ArbitraryScale, mean_reproj_px: mean, notes })
}
