//! Fit and score projective maps between image planes.

use super::*;

pub fn inv3_m3(m: &M3) -> Option<M3> {
    let d = det3(m);
    if !(d.abs()).gt(&(1e-18)) || !d.is_finite() {
        return None;
    }
    let id = 1.0 / d;
    Some([
        (m[4] * m[8] - m[5] * m[7]) * id,
        (m[2] * m[7] - m[1] * m[8]) * id,
        (m[1] * m[5] - m[2] * m[4]) * id,
        (m[5] * m[6] - m[3] * m[8]) * id,
        (m[0] * m[8] - m[2] * m[6]) * id,
        (m[2] * m[3] - m[0] * m[5]) * id,
        (m[3] * m[7] - m[4] * m[6]) * id,
        (m[1] * m[6] - m[0] * m[7]) * id,
        (m[0] * m[4] - m[1] * m[3]) * id,
    ])
}

pub fn apply_homography(h: &M3, p: &V2) -> Option<V2> {
    let w = h[6] * p[0] + h[7] * p[1] + h[8];
    if w.abs() < 1e-12 || !w.is_finite() {
        return None;
    }
    Some([(h[0] * p[0] + h[1] * p[1] + h[2]) / w, (h[3] * p[0] + h[4] * p[1] + h[5]) / w])
}

pub fn homography_jacobian(h: &M3, p: &V2) -> Option<[[f64; 2]; 2]> {
    let w = h[6] * p[0] + h[7] * p[1] + h[8];
    if w.abs() < 1e-12 {
        return None;
    }
    let u = (h[0] * p[0] + h[1] * p[1] + h[2]) / w;
    let v = (h[3] * p[0] + h[4] * p[1] + h[5]) / w;
    Some([[(h[0] - h[6] * u) / w, (h[1] - h[7] * u) / w], [(h[3] - h[6] * v) / w, (h[4] - h[7] * v) / w]])
}

fn normalizer_2d(pts: &[V2]) -> M3 {
    let n = pts.len().max(1) as f64;
    let mx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let md = pts.iter().map(|p| (p[0] - mx).hypot(p[1] - my)).sum::<f64>() / n;
    let s = if md > 1e-12 { std::f64::consts::SQRT_2 / md } else { 1.0 };
    [s, 0.0, -s * mx, 0.0, s, -s * my, 0.0, 0.0, 1.0]
}

pub fn homography_dlt(p1: &[V2], p2: &[V2]) -> Option<M3> {
    let n = p1.len();
    if n < 4 || p2.len() != n {
        return None;
    }
    let t1 = normalizer_2d(p1);
    let t2 = normalizer_2d(p2);
    let t2_inv = inv3_m3(&t2)?;
    let mut ata = vec![vec![0.0; 9]; 9];
    for (a, b) in p1.iter().zip(p2) {
        let qa = apply_homography(&t1, a)?;
        let qb = apply_homography(&t2, b)?;
        let r1 = [-qa[0], -qa[1], -1.0, 0.0, 0.0, 0.0, qb[0] * qa[0], qb[0] * qa[1], qb[0]];
        let r2 = [0.0, 0.0, 0.0, -qa[0], -qa[1], -1.0, qb[1] * qa[0], qb[1] * qa[1], qb[1]];
        for row in [r1, r2] {
            for i in 0..9 {
                for j in i..9 {
                    ata[i][j] += row[i] * row[j];
                }
            }
        }
    }
    crate::linalg::mirror_upper(&mut ata);
    let (_, vecs) = sym_eig(&ata);
    let v = &vecs[0];
    let hn: M3 = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]];
    let mut h = mul3(&mul3(&t2_inv, &hn), &t1);
    let norm_h = h.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm_h <= 1e-18 || !norm_h.is_finite() {
        return None;
    }
    let sign = if h[8] < 0.0 { -1.0 } else { 1.0 };
    for x in &mut h {
        *x = *x / norm_h * sign;
    }
    inv3_m3(&h)?;
    Some(h)
}

pub fn homography_cheirality_ok(h: &M3, pts: &[V2]) -> bool {
    let mut sign = 0.0f64;
    for p in pts {
        let w = h[6] * p[0] + h[7] * p[1] + h[8];
        if w.abs() < 1e-9 || !w.is_finite() {
            return false;
        }
        if sign == 0.0 {
            sign = w.signum();
        } else if w * sign <= 0.0 {
            return false;
        }
        if let Some(j) = homography_jacobian(h, p) {
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det.is_nan() || det <= 1e-6 {
                return false;
            }
        } else {
            return false;
        }
    }
    true
}

pub fn homography_sym_err2(h: &M3, h_inv: &M3, a: &V2, b: &V2) -> f64 {
    let wa = h[6] * a[0] + h[7] * a[1] + h[8];
    let wb = h_inv[6] * b[0] + h_inv[7] * b[1] + h_inv[8];
    if wa.abs() < 1e-9 || wb.abs() < 1e-9 {
        return f64::INFINITY;
    }
    let pa = [(h[0] * a[0] + h[1] * a[1] + h[2]) / wa, (h[3] * a[0] + h[4] * a[1] + h[5]) / wa];
    let pb = [
        (h_inv[0] * b[0] + h_inv[1] * b[1] + h_inv[2]) / wb,
        (h_inv[3] * b[0] + h_inv[4] * b[1] + h_inv[5]) / wb,
    ];
    (pa[0] - b[0]).powi(2) + (pa[1] - b[1]).powi(2) + (pb[0] - a[0]).powi(2) + (pb[1] - a[1]).powi(2)
}

fn refine_homography(h0: &M3, p1: &[V2], p2: &[V2]) -> M3 {
    let scale = h0[8].abs().max(1e-9);
    let s = if h0[8] < 0.0 { -scale } else { scale };
    let base: Vec<f64> = h0[..8].iter().map(|x| x / s).collect();
    let res = |x: &[f64]| -> Vec<f64> {
        let h = [x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], 1.0];
        let mut out = Vec::with_capacity(p1.len() * 2);
        for (a, b) in p1.iter().zip(p2) {
            let w = h[6] * a[0] + h[7] * a[1] + 1.0;
            if w.abs() < 1e-6 {
                out.push(1e5);
                out.push(1e5);
            } else {
                out.push((h[0] * a[0] + h[1] * a[1] + h[2]) / w - b[0]);
                out.push((h[3] * a[0] + h[4] * a[1] + h[5]) / w - b[1]);
            }
        }
        out
    };
    let (x, _) = lm_small(&base, &res, 30);
    let mut h = [x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], 1.0];
    let n = h.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-18);
    for v in &mut h {
        *v /= n;
    }
    if inv3_m3(&h).is_some() {
        h
    } else {
        *h0
    }
}

#[derive(Clone, Debug)]
pub struct HomographyFit {
    pub h: M3,
    pub h_inv: M3,
    pub inliers: Vec<bool>,
    pub count: usize,
    pub median_px: f64,
}

fn quad_non_degenerate(pts: &[V2]) -> bool {
    for i in 0..4 {
        let a = pts[i];
        let b = pts[(i + 1) % 4];
        let c = pts[(i + 2) % 4];
        let area = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
        let l1 = dist2(&a, &b);
        let l2 = dist2(&b, &c);
        if l1 < 2.0 || l2 < 2.0 || area < 0.05 * l1 * l2 {
            return false;
        }
    }
    true
}

pub fn ransac_homography(
    p1: &[V2],
    p2: &[V2],
    thr: f64,
    seed: u64,
    max_iters: usize,
) -> Option<HomographyFit> {
    let n = p1.len();
    if n < 4 || p2.len() != n {
        return None;
    }
    let thr2 = 2.0 * thr * thr;
    let mut rng = Rng::new(seed);
    let mut best: Option<(M3, f64, usize)> = None;
    let mut needed = max_iters;
    let mut sample = [0usize; 4];
    let mut it = 0;
    while it < needed.max(40).min(max_iters) {
        it += 1;
        let mut k = 0;
        while k < 4 {
            let idx = ((rng.next_f64() * n as f64) as usize).min(n - 1);
            if !sample[..k].contains(&idx) {
                sample[k] = idx;
                k += 1;
            }
        }
        let s1 = [p1[sample[0]], p1[sample[1]], p1[sample[2]], p1[sample[3]]];
        let s2 = [p2[sample[0]], p2[sample[1]], p2[sample[2]], p2[sample[3]]];
        if !quad_non_degenerate(&s1) || !quad_non_degenerate(&s2) {
            continue;
        }
        let Some(h) = homography_dlt(&s1, &s2) else { continue };
        if !homography_cheirality_ok(&h, &s1) {
            continue;
        }
        let Some(hi) = inv3_m3(&h) else { continue };
        let s0_sign = (h[6] * s1[0][0] + h[7] * s1[0][1] + h[8]).signum();
        let mut score = 0.0;
        let mut count = 0usize;
        for (a, b) in p1.iter().zip(p2) {
            let wa = h[6] * a[0] + h[7] * a[1] + h[8];
            let e2 = if wa * s0_sign > 1e-9 { homography_sym_err2(&h, &hi, a, b) } else { f64::INFINITY };
            if e2 < thr2 {
                score += e2;
                count += 1;
            } else {
                score += thr2;
            }
        }
        if best.as_ref().is_none_or(|b| score < b.1) {
            best = Some((h, score, count));
            let w = (count as f64 / n as f64).clamp(1e-6, 1.0 - 1e-12).powi(4);
            if w < 1.0 - 1e-12 {
                let est = ((1.0 - 0.9995f64).ln() / (1.0 - w).ln()).ceil();
                if est.is_finite() && est > 0.0 {
                    needed = (est as usize).min(max_iters);
                }
            } else {
                needed = 1;
            }
        }
    }
    let (mut h, _, _) = best?;
    for _ in 0..3 {
        let Some(hi) = inv3_m3(&h) else { break };
        let i1: Vec<V2> = p1
            .iter()
            .zip(p2)
            .filter(|(a, b)| homography_sym_err2(&h, &hi, a, b) < thr2)
            .map(|(a, _)| *a)
            .collect();
        let i2: Vec<V2> = p1
            .iter()
            .zip(p2)
            .filter(|(a, b)| homography_sym_err2(&h, &hi, a, b) < thr2)
            .map(|(_, b)| *b)
            .collect();
        if i1.len() < 4 {
            break;
        }
        if let Some(h2) = homography_dlt(&i1, &i2) {
            h = h2;
        }
    }
    let hi0 = inv3_m3(&h)?;
    let i1: Vec<V2> = p1
        .iter()
        .zip(p2)
        .filter(|(a, b)| homography_sym_err2(&h, &hi0, a, b) < thr2)
        .map(|(a, _)| *a)
        .collect();
    let i2: Vec<V2> = p1
        .iter()
        .zip(p2)
        .filter(|(a, b)| homography_sym_err2(&h, &hi0, a, b) < thr2)
        .map(|(_, b)| *b)
        .collect();
    if i1.len() >= 4 {
        h = refine_homography(&h, &i1, &i2);
    }
    let h_inv = inv3_m3(&h)?;
    let inliers: Vec<bool> =
        p1.iter().zip(p2).map(|(a, b)| homography_sym_err2(&h, &h_inv, a, b) < thr2).collect();
    let count = inliers.iter().filter(|x| **x).count();
    let mut errs: Vec<f64> = p1
        .iter()
        .zip(p2)
        .zip(&inliers)
        .filter(|(_, &ok)| ok)
        .map(|((a, b), _)| (0.5 * homography_sym_err2(&h, &h_inv, a, b)).sqrt())
        .collect();
    errs.sort_by(|a, b| a.total_cmp(b));
    let median_px = errs.get(errs.len() / 2).copied().unwrap_or(f64::INFINITY);
    Some(HomographyFit { h, h_inv, inliers, count, median_px })
}
