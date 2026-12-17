//! Robust epipolar estimation, relative pose recovery and triangulation.

use super::{col, compose, frob_normalize, scale3, svd3, M3, V2, V3};
use crate::geom::{dot, mul3, mv3, sub, tr3, unit, Rng};
use crate::linalg::sym_eig;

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
        for value in &mut m[r] {
            *value /= pv;
        }
        let pivot_row = m[r];
        for (i, row) in m[..nr].iter_mut().enumerate() {
            if i != r {
                let f = row[c];
                if f != 0.0 {
                    for (value, pivot) in row.iter_mut().zip(pivot_row) {
                        *value -= f * pivot;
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
        crate::linalg::mirror_upper(&mut ata);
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
    let fa = [
        f[0] * a[0] + f[1] * a[1] + f[2],
        f[3] * a[0] + f[4] * a[1] + f[5],
        f[6] * a[0] + f[7] * a[1] + f[8],
    ];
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

pub(super) fn sample_distinct(rng: &mut Rng, n: usize, k: usize, out: &mut Vec<usize>) {
    out.clear();
    while out.len() < k {
        let i = ((rng.next_f64() * n as f64) as usize).min(n - 1);
        if !out.contains(&i) {
            out.push(i);
        }
    }
}

pub(super) fn ransac_iters(inlier_ratio: f64, k: i32, conf: f64, cap: usize) -> usize {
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

pub fn ransac_epipolar(
    p1: &[V2],
    p2: &[V2],
    thr: f64,
    seed: u64,
    essential: bool,
    max_iters: usize,
) -> Option<RansacOut> {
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
        if best.as_ref().is_none_or(|b| score < b.1) {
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
        if best.as_ref().is_none_or(|b| good > b.2) {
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
