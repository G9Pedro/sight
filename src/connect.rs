use crate::auto_types::Keypoint;
use crate::features::{blur, detect, dot128, Gray};
use crate::geom::{dist2, lm_small, mul3, M3, Rng, V2};
use crate::image::{load as load_img, Img};
use crate::linalg::sym_eig;
use crate::scene::Scene;
use crate::sfm::{det3, eight_point, ransac_epipolar, sampson2};
use indexmap::IndexMap;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub fn inv3_m3(m: &M3) -> Option<M3> {
    let d = det3(m);
    if !(d.abs() > 1e-18) || !d.is_finite() {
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
    Some([
        [(h[0] - h[6] * u) / w, (h[1] - h[7] * u) / w],
        [(h[3] - h[6] * v) / w, (h[4] - h[7] * v) / w],
    ])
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
    for i in 0..9 {
        for j in 0..i {
            ata[i][j] = ata[j][i];
        }
    }
    let (_, vecs) = sym_eig(&ata);
    let v = &vecs[0];
    let hn: M3 = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]];
    let mut h = mul3(&mul3(&t2_inv, &hn), &t1);
    let norm_h = h.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !(norm_h > 1e-18) || !norm_h.is_finite() {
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
            if !(det > 1e-6) {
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
    let pb = [(h_inv[0] * b[0] + h_inv[1] * b[1] + h_inv[2]) / wb, (h_inv[3] * b[0] + h_inv[4] * b[1] + h_inv[5]) / wb];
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
    if inv3_m3(&h).is_some() { h } else { *h0 }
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

pub fn ransac_homography(p1: &[V2], p2: &[V2], thr: f64, seed: u64, max_iters: usize) -> Option<HomographyFit> {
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
        if best.as_ref().map_or(true, |b| score < b.1) {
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
        let i1: Vec<V2> = p1.iter().zip(p2).filter(|(a, b)| homography_sym_err2(&h, &hi, a, b) < thr2).map(|(a, _)| *a).collect();
        let i2: Vec<V2> = p1.iter().zip(p2).filter(|(a, b)| homography_sym_err2(&h, &hi, a, b) < thr2).map(|(_, b)| *b).collect();
        if i1.len() < 4 {
            break;
        }
        if let Some(h2) = homography_dlt(&i1, &i2) {
            h = h2;
        }
    }
    let hi0 = inv3_m3(&h)?;
    let i1: Vec<V2> = p1.iter().zip(p2).filter(|(a, b)| homography_sym_err2(&h, &hi0, a, b) < thr2).map(|(a, _)| *a).collect();
    let i2: Vec<V2> = p1.iter().zip(p2).filter(|(a, b)| homography_sym_err2(&h, &hi0, a, b) < thr2).map(|(_, b)| *b).collect();
    if i1.len() >= 4 {
        h = refine_homography(&h, &i1, &i2);
    }
    let h_inv = inv3_m3(&h)?;
    let inliers: Vec<bool> = p1.iter().zip(p2).map(|(a, b)| homography_sym_err2(&h, &h_inv, a, b) < thr2).collect();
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

fn gray_from_img(img: &Img) -> Gray {
    let v = img.px.chunks_exact(3).map(|c| (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.0).collect();
    Gray { w: img.w, h: img.h, v }
}

fn sample_gray(g: &Gray, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (g.w - 1) as f32);
    let y = y.clamp(0.0, (g.h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(g.w - 1);
    let y1 = (y0 + 1).min(g.h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let a = g.v[y0 * g.w + x0] * (1.0 - fx) + g.v[y0 * g.w + x1] * fx;
    let b = g.v[y1 * g.w + x0] * (1.0 - fx) + g.v[y1 * g.w + x1] * fx;
    a * (1.0 - fy) + b * fy
}

fn warp_tilt(g: &Gray, tilt: f32, phi_deg: f32) -> (Gray, [f32; 6]) {
    let (w, h) = (g.w as f32, g.h as f32);
    let (cx, cy) = (0.5 * w, 0.5 * h);
    let phi = phi_deg.to_radians();
    let (sp, cp) = phi.sin_cos();
    let corners = [[-cx, -cy], [cx, -cy], [cx, cy], [-cx, cy]];
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for [dx, dy] in corners {
        let rx = cp * dx + sp * dy;
        let ry = -sp * dx + cp * dy;
        min_x = min_x.min(rx);
        max_x = max_x.max(rx);
        min_y = min_y.min(ry);
        max_y = max_y.max(ry);
    }
    let rw = (max_x - min_x).ceil().max(16.0) as usize;
    let rh = (max_y - min_y).ceil().max(16.0) as usize;
    let mut rot_v = vec![0f32; rw * rh];
    for y in 0..rh {
        let ry = min_y + y as f32;
        for x in 0..rw {
            let rx = min_x + x as f32;
            let sx = cx + cp * rx - sp * ry;
            let sy = cy + sp * rx + cp * ry;
            rot_v[y * rw + x] = if sx >= 0.0 && sy >= 0.0 && sx <= w - 1.0 && sy <= h - 1.0 { sample_gray(g, sx, sy) } else { 0.0 };
        }
    }
    let rotated = Gray { w: rw, h: rh, v: rot_v };
    let sigma_x = 0.8 * (tilt * tilt - 1.0).max(0.0).sqrt();
    let blurred = if sigma_x > 0.1 { blur_x(&rotated, sigma_x) } else { rotated };
    let tw = ((rw as f32 / tilt).ceil() as usize).max(16);
    let mut out = vec![0f32; tw * rh];
    for y in 0..rh {
        for x in 0..tw {
            let bx = (x as f32 * tilt).min((rw - 1) as f32);
            out[y * tw + x] = sample_gray(&blurred, bx, y as f32);
        }
    }
    let inv_params = [cx, cy, cp, sp, min_x, min_y];
    (Gray { w: tw, h: rh, v: out }, inv_params)
}

fn blur_x(g: &Gray, sigma: f32) -> Gray {
    let r = (3.0 * sigma).ceil().max(1.0) as isize;
    let mut k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = k.iter().sum();
    for v in &mut k {
        *v /= s;
    }
    let (w, h) = (g.w, g.h);
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        let row = &g.v[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0f32;
            for (i, kv) in k.iter().enumerate() {
                let xx = (x as isize + i as isize - r).clamp(0, w as isize - 1) as usize;
                acc += kv * row[xx];
            }
            out[y * w + x] = acc;
        }
    }
    Gray { w, h, v: out }
}

pub fn extract_affine_features(img: &Img, wide: bool, max_kps: usize) -> Vec<Keypoint> {
    let mut g = gray_from_img(img);
    let mut scale_back = 1.0f32;
    let max_dim = if wide { 1400usize } else { 1600usize };
    if g.w.max(g.h) > max_dim {
        let s = max_dim as f32 / g.w.max(g.h) as f32;
        let nw = (g.w as f32 * s).round() as usize;
        let nh = (g.h as f32 * s).round() as usize;
        let g_blur = blur(&g, 0.6 / s);
        let mut v = vec![0f32; nw * nh];
        for y in 0..nh {
            for x in 0..nw {
                v[y * nw + x] = sample_gray(&g_blur, x as f32 / s, y as f32 / s);
            }
        }
        g = Gray { w: nw, h: nh, v };
        scale_back = 1.0 / s;
    }
    let mut tilts: Vec<(f32, f32)> = vec![(1.0, 0.0), (1.414, 0.0), (1.414, 60.0), (1.414, 120.0), (2.0, 0.0), (2.0, 45.0), (2.0, 90.0), (2.0, 135.0)];
    if wide {
        tilts.extend([(2.828, 0.0), (2.828, 36.0), (2.828, 72.0), (2.828, 108.0), (2.828, 144.0)]);
    }
    let per_cap = (max_kps / 2).max(600);
    let (gw, gh) = (g.w as f32, g.h as f32);
    let mut all: Vec<Keypoint> = tilts
        .par_iter()
        .flat_map(|&(t, phi)| {
            if (t - 1.0).abs() < 1e-3 {
                detect(&g, None, max_kps)
                    .into_iter()
                    .map(|mut kp| {
                        kp.x *= scale_back;
                        kp.y *= scale_back;
                        kp.scale *= scale_back;
                        kp
                    })
                    .collect::<Vec<_>>()
            } else {
                let (warped, inv) = warp_tilt(&g, t, phi);
                let [cx, cy, cp, sp, min_x, min_y] = inv;
                detect(&warped, None, per_cap)
                    .into_iter()
                    .filter_map(|mut kp| {
                        let rx = min_x + kp.x * t;
                        let ry = min_y + kp.y;
                        let ox = cx + cp * rx - sp * ry;
                        let oy = cy + sp * rx + cp * ry;
                        if ox < 3.0 || oy < 3.0 || ox > gw - 4.0 || oy > gh - 4.0 {
                            return None;
                        }
                        kp.x = ox * scale_back;
                        kp.y = oy * scale_back;
                        kp.scale = kp.scale * t.sqrt() * scale_back;
                        Some(kp)
                    })
                    .collect::<Vec<_>>()
            }
        })
        .collect();
    all.sort_by(|a, b| b.response.total_cmp(&a.response));
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    let mut kept: Vec<Keypoint> = Vec::with_capacity(all.len().min(max_kps * 2));
    for kp in all {
        let gx = (kp.x / 3.0) as i32;
        let gy = (kp.y / 3.0) as i32;
        let mut dup = false;
        'c: for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = grid.get(&(gx + dx, gy + dy)) {
                    for &j in list {
                        let o = &kept[j];
                        if (o.x - kp.x).hypot(o.y - kp.y) < 2.2 && dot128(&o.descriptor, &kp.descriptor) > 0.94 {
                            dup = true;
                            break 'c;
                        }
                    }
                }
            }
        }
        if !dup {
            let idx = kept.len();
            grid.entry((gx, gy)).or_default().push(idx);
            kept.push(kp);
            if kept.len() >= max_kps * 2 {
                break;
            }
        }
    }
    kept
}

#[derive(Clone, Debug)]
pub struct PairMatchResult {
    pub va: String,
    pub vb: String,
    pub model: String,
    pub h: Option<M3>,
    pub f: Option<M3>,
    pub ties: Vec<(V2, V2, f64)>,
    pub median_err_px: f64,
}

fn affine_mutual_ratio_matches(ka: &[Keypoint], kb: &[Keypoint], ratio: f32, sep_px: f32) -> Vec<[u32; 2]> {
    let na = ka.len();
    let nb = kb.len();
    if na == 0 || nb == 0 {
        return vec![];
    }
    let sep2 = sep_px * sep_px;
    let best_a: Vec<(usize, f32, f32)> = (0..na)
        .into_par_iter()
        .map(|i| {
            let da = &ka[i].descriptor;
            let mut s1 = -2.0f32;
            let mut j1 = 0usize;
            for (j, b) in kb.iter().enumerate() {
                let s = dot128(da, &b.descriptor);
                if s > s1 {
                    s1 = s;
                    j1 = j;
                }
            }
            let (x1, y1) = (kb[j1].x, kb[j1].y);
            let mut s2 = -2.0f32;
            for b in kb {
                let dx = b.x - x1;
                let dy = b.y - y1;
                if dx * dx + dy * dy <= sep2 {
                    continue;
                }
                let s = dot128(da, &b.descriptor);
                if s > s2 {
                    s2 = s;
                }
            }
            (j1, s1, s2)
        })
        .collect();
    let best_b: Vec<(usize, f32)> = (0..nb)
        .into_par_iter()
        .map(|j| {
            let db = &kb[j].descriptor;
            let mut s1 = -2.0f32;
            let mut i1 = 0usize;
            for (i, a) in ka.iter().enumerate() {
                let s = dot128(&a.descriptor, db);
                if s > s1 {
                    s1 = s;
                    i1 = i;
                }
            }
            (i1, s1)
        })
        .collect();
    let r2 = ratio * ratio;
    let mut out = vec![];
    for (i, &(j, s1, s2)) in best_a.iter().enumerate() {
        let bi = best_b[j].0;
        let dx = ka[bi].x - ka[i].x;
        let dy = ka[bi].y - ka[i].y;
        if dx * dx + dy * dy > sep2 {
            continue;
        }
        let d1 = (2.0 - 2.0 * s1).max(0.0);
        let d2 = (2.0 - 2.0 * s2).max(0.0);
        if s2 <= -1.5 || d1 < r2 * d2 {
            out.push([i as u32, j as u32]);
        }
    }
    let mut dedup: Vec<[u32; 2]> = vec![];
    out.sort_by(|a, b| best_a[b[0] as usize].1.total_cmp(&best_a[a[0] as usize].1));
    for m in out {
        let pa = [ka[m[0] as usize].x, ka[m[0] as usize].y];
        let pb = [kb[m[1] as usize].x, kb[m[1] as usize].y];
        if !dedup.iter().any(|o| {
            let qa = [ka[o[0] as usize].x, ka[o[0] as usize].y];
            let qb = [kb[o[1] as usize].x, kb[o[1] as usize].y];
            (pa[0] - qa[0]).hypot(pa[1] - qa[1]) < 3.0 && (pb[0] - qb[0]).hypot(pb[1] - qb[1]) < 3.0
        }) {
            dedup.push(m);
        }
    }
    dedup
}

pub fn match_images_wide(img_a: &Img, img_b: &Img, wide: bool, max_ties: usize) -> PairMatchResult {
    let cap = if wide { 1200 } else { 1000 };
    let (ka, kb) = rayon::join(|| extract_affine_features(img_a, wide, cap), || extract_affine_features(img_b, wide, cap));
    match_keypoint_sets(&ka, &kb, [img_a.w as f64, img_a.h as f64], [img_b.w as f64, img_b.h as f64], max_ties)
}

pub fn match_keypoint_sets(ka: &[Keypoint], kb: &[Keypoint], size_a: [f64; 2], size_b: [f64; 2], max_ties: usize) -> PairMatchResult {
    let mut pairs = affine_mutual_ratio_matches(ka, kb, 0.85, 8.0);
    if pairs.len() < 12 {
        pairs = affine_mutual_ratio_matches(ka, kb, 0.91, 8.0);
    }
    let pa: Vec<V2> = pairs.iter().map(|p| [ka[p[0] as usize].x as f64, ka[p[0] as usize].y as f64]).collect();
    let pb: Vec<V2> = pairs.iter().map(|p| [kb[p[1] as usize].x as f64, kb[p[1] as usize].y as f64]).collect();
    let diag = size_a[0].hypot(size_a[1]).max(size_b[0].hypot(size_b[1])).max(100.0);
    let thr_h = (0.005 * diag).clamp(2.5, 10.0);
    let thr_f = (0.004 * diag).clamp(2.0, 8.0);
    let h_fit = ransac_homography(&pa, &pb, thr_h, 0x51a4, 2500);
    let f_fit = ransac_epipolar(&pa, &pb, thr_f, 0x9e37, false, 2500);
    let h_cnt = h_fit.as_ref().map(|x| x.count).unwrap_or(0);
    let f_cnt = f_fit.as_ref().map(|x| x.count).unwrap_or(0);
    let (model, chosen_idx, h_mat, f_mat, med_err) = if h_cnt >= 8 && (h_cnt * 10 >= f_cnt * 7 || f_cnt < 12) {
        let hf = h_fit.as_ref().unwrap();
        let idx: Vec<(usize, f64)> = (0..pairs.len())
            .filter(|&i| hf.inliers[i])
            .map(|i| (i, (0.5 * homography_sym_err2(&hf.h, &hf.h_inv, &pa[i], &pb[i])).sqrt()))
            .collect();
        ("homography".to_string(), idx, Some(hf.h), f_fit.as_ref().map(|x| x.model), hf.median_px)
    } else if f_cnt >= 10 {
        let ff = f_fit.as_ref().unwrap();
        let mut errs = vec![];
        let idx: Vec<(usize, f64)> = (0..pairs.len())
            .filter(|&i| ff.inliers[i])
            .map(|i| {
                let e = sampson2(&ff.model, &pa[i], &pb[i]).sqrt();
                errs.push(e);
                (i, e)
            })
            .collect();
        errs.sort_by(|a, b| a.total_cmp(b));
        let med = errs.get(errs.len() / 2).copied().unwrap_or(f64::INFINITY);
        ("fundamental".to_string(), idx, h_fit.as_ref().map(|x| x.h), Some(ff.model), med)
    } else {
        ("none".to_string(), vec![], None, None, f64::INFINITY)
    };
    let mut ranked: Vec<(V2, V2, f64, f64)> = chosen_idx
        .into_iter()
        .map(|(i, err)| {
            let [ia, ib] = pairs[i];
            let sim = dot128(&ka[ia as usize].descriptor, &kb[ib as usize].descriptor) as f64;
            (pa[i], pb[i], err, sim / (1.0 + err))
        })
        .collect();
    ranked.sort_by(|a, b| b.3.total_cmp(&a.3));
    let min_sep = (diag / ((max_ties as f64).sqrt().max(2.0) * 2.5)).clamp(12.0, 80.0);
    let mut selected: Vec<(V2, V2, f64)> = vec![];
    for (qa, qb, err, _) in &ranked {
        if selected.iter().all(|(sa, sb, _)| dist2(sa, qa) >= min_sep && dist2(sb, qb) >= min_sep) {
            selected.push((*qa, *qb, *err));
            if selected.len() >= max_ties {
                break;
            }
        }
    }
    if selected.len() < max_ties {
        for (qa, qb, err, _) in &ranked {
            if selected.iter().all(|(sa, sb, _)| dist2(sa, qa) >= 6.0 && dist2(sb, qb) >= 6.0) {
                selected.push((*qa, *qb, *err));
                if selected.len() >= max_ties {
                    break;
                }
            }
        }
    }
    PairMatchResult { va: String::new(), vb: String::new(), model, h: h_mat, f: f_mat, ties: selected, median_err_px: med_err }
}

fn split_seq_name(name: &str) -> Option<(String, i64)> {
    let bytes = name.as_bytes();
    let mut split = bytes.len();
    while split > 0 && bytes[split - 1].is_ascii_digit() {
        split -= 1;
    }
    if split == 0 || split == bytes.len() {
        return None;
    }
    let prefix = &name[..split];
    let num: i64 = name[split..].parse().ok()?;
    Some((prefix.to_string(), num))
}

#[inline]
fn cross2(a: &V2, b: &V2, c: &V2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn triple_handedness_stats(pa: &[V2], pb: &[V2], subset: &[usize]) -> (usize, usize, Vec<usize>, Vec<usize>) {
    let n = pa.len();
    let mut pt_agree = vec![0usize; n];
    let mut pt_flip = vec![0usize; n];
    let mut agree = 0usize;
    let mut flip = 0usize;
    let m = subset.len();
    if m < 3 {
        return (0, 0, pt_agree, pt_flip);
    }
    let step = if m > 22 { (m / 18).max(1) } else { 1 };
    let sample: Vec<usize> = subset.iter().step_by(step).copied().collect();
    let k = sample.len();
    for ii in 0..k {
        let i = sample[ii];
        for jj in ii + 1..k {
            let j = sample[jj];
            let dab = dist2(&pa[i], &pa[j]);
            let dbb = dist2(&pb[i], &pb[j]);
            if dab < 6.0 || dbb < 6.0 {
                continue;
            }
            for kk in jj + 1..k {
                let l = sample[kk];
                let ca = cross2(&pa[i], &pa[j], &pa[l]);
                let cb = cross2(&pb[i], &pb[j], &pb[l]);
                let min_h_a = ca.abs() / dab.max(dist2(&pa[j], &pa[l])).max(dist2(&pa[l], &pa[i])).max(1.0);
                let min_h_b = cb.abs() / dbb.max(dist2(&pb[j], &pb[l])).max(dist2(&pb[l], &pb[i])).max(1.0);
                if min_h_a < 4.0 || min_h_b < 4.0 {
                    continue;
                }
                if ca * cb > 0.0 {
                    agree += 1;
                    pt_agree[i] += 1;
                    pt_agree[j] += 1;
                    pt_agree[l] += 1;
                } else {
                    flip += 1;
                    pt_flip[i] += 1;
                    pt_flip[j] += 1;
                    pt_flip[l] += 1;
                }
            }
        }
    }
    (agree, flip, pt_agree, pt_flip)
}

fn homography_median_err(pa: &[V2], pb: &[V2]) -> f64 {
    if pa.len() < 4 {
        return f64::INFINITY;
    }
    let Some(h) = homography_dlt(pa, pb) else { return f64::INFINITY };
    if !homography_cheirality_ok(&h, pa) {
        return f64::INFINITY;
    }
    let Some(hi) = inv3_m3(&h) else { return f64::INFINITY };
    let mut errs: Vec<f64> = pa.iter().zip(pb).map(|(a, b)| (0.5 * homography_sym_err2(&h, &hi, a, b)).sqrt()).collect();
    errs.sort_by(|a, b| a.total_cmp(b));
    errs[errs.len() / 2]
}

fn epipolar_median_err(pa: &[V2], pb: &[V2]) -> f64 {
    if pa.len() < 8 {
        return f64::INFINITY;
    }
    let Some(f) = eight_point(pa, pb, false) else { return f64::INFINITY };
    let mut errs: Vec<f64> = pa.iter().zip(pb).map(|(a, b)| sampson2(&f, a, b).sqrt()).collect();
    errs.sort_by(|a, b| a.total_cmp(b));
    errs[errs.len() / 2]
}

#[derive(Clone, Debug)]
pub struct ValidationIssue {
    pub severity: String,
    pub kind: String,
    pub views: [String; 2],
    pub points: Vec<String>,
    pub message: String,
    pub suggested_remap: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct ValidationReport {
    pub ok: bool,
    pub issues: Vec<ValidationIssue>,
}

impl ValidationReport {
    pub fn to_json(&self) -> Value {
        json!({
            "ok": self.ok,
            "issueCount": self.issues.len(),
            "issues": self.issues.iter().map(|is| json!({
                "severity": is.severity,
                "kind": is.kind,
                "views": is.views,
                "points": is.points,
                "message": is.message,
                "suggestedRemap": is.suggested_remap,
            })).collect::<Vec<_>>()
        })
    }
}

pub fn validate_scene_correspondences(sc: &Scene) -> ValidationReport {
    let views: Vec<String> = sc.views.keys().cloned().collect();
    let mut issues = vec![];
    let mut planar_groups: Vec<(String, HashSet<String>)> = vec![];
    for (name, lv) in &sc.level {
        planar_groups.push((format!("level \"{name}\""), lv.points().iter().cloned().collect()));
    }
    for (i, rc) in sc.rects.iter().enumerate() {
        let nm = rc.name.clone().unwrap_or_else(|| format!("rect {}", i + 1));
        planar_groups.push((format!("rect \"{nm}\""), rc.points.iter().cloned().collect()));
    }
    for (i, pl) in sc.planes.iter().enumerate() {
        let nm = pl.name.clone().unwrap_or_else(|| format!("plane {}", i + 1));
        let mut s: HashSet<String> = pl.points.iter().cloned().collect();
        s.insert(pl.through.clone());
        planar_groups.push((format!("plane \"{nm}\""), s));
    }
    for (i, cp) in sc.coplanar.iter().enumerate() {
        let nm = cp.name.clone().unwrap_or_else(|| format!("coplanar {}", i + 1));
        planar_groups.push((format!("coplanar \"{nm}\""), cp.points.iter().cloned().collect()));
    }

    for vi in 0..views.len() {
        for vj in vi + 1..views.len() {
            let va = &views[vi];
            let vb = &views[vj];
            let mut names = vec![];
            let mut pa = vec![];
            let mut pb = vec![];
            for (pt_name, _) in &sc.points {
                if let (Some(qa), Some(qb)) = (sc.point_pixel(pt_name, va), sc.point_pixel(pt_name, vb)) {
                    names.push(pt_name.clone());
                    pa.push(qa);
                    pb.push(qb);
                }
            }
            let n = names.len();
            if n < 4 {
                continue;
            }
            let all_idx: Vec<usize> = (0..n).collect();
            let (ag_all, fl_all, pt_ag, pt_fl) = triple_handedness_stats(&pa, &pb, &all_idx);

            let mut groups_by_prefix: BTreeMap<String, Vec<(i64, usize)>> = BTreeMap::new();
            for (idx, nm) in names.iter().enumerate() {
                if let Some((pref, num)) = split_seq_name(nm) {
                    groups_by_prefix.entry(pref).or_default().push((num, idx));
                }
            }
            let mut caught_seq_inversion = false;
            for (_pref, mut members) in groups_by_prefix {
                if members.len() < 3 {
                    continue;
                }
                members.sort_by_key(|x| x.0);
                let idxs: Vec<usize> = members.iter().map(|x| x.1).collect();
                let mut pb_rev = pb.clone();
                let m = idxs.len();
                for t in 0..m {
                    pb_rev[idxs[t]] = pb[idxs[m - 1 - t]];
                }
                let (ag_rev, fl_rev, _, _) = triple_handedness_stats(&pa, &pb_rev, &all_idx);
                let orig_ratio = if ag_all + fl_all > 0 { ag_all as f64 / (ag_all + fl_all) as f64 } else { 1.0 };
                let rev_ratio = if ag_rev + fl_rev > 0 { ag_rev as f64 / (ag_rev + fl_rev) as f64 } else { 1.0 };
                let h_orig = homography_median_err(&pa, &pb);
                let h_rev = homography_median_err(&pa, &pb_rev);
                let f_orig = epipolar_median_err(&pa, &pb);
                let f_rev = epipolar_median_err(&pa, &pb_rev);
                let orient_fixed = ag_all + fl_all >= 3 && orig_ratio < 0.72 && rev_ratio > 0.90 && rev_ratio >= orig_ratio + 0.18;
                let h_much_better = h_orig.is_finite() && h_rev.is_finite() && h_orig > 8.0 && h_rev < 0.35 * h_orig && h_rev < 8.0;
                let f_much_better = f_orig.is_finite() && f_rev.is_finite() && f_orig > 6.0 && f_rev < 0.35 * f_orig && f_rev < 5.0;
                if (orient_fixed && (!h_orig.is_finite() || !h_rev.is_finite() || h_rev < 0.7 * h_orig))
                    || (h_much_better && rev_ratio >= orig_ratio + 0.05)
                    || (f_much_better && rev_ratio >= orig_ratio)
                {
                    caught_seq_inversion = true;
                    let seq_names: Vec<String> = idxs.iter().map(|&i| names[i].clone()).collect();
                    let remap: Vec<(String, String)> = (0..m).map(|t| (names[idxs[t]].clone(), names[idxs[m - 1 - t]].clone())).collect();
                    issues.push(ValidationIssue {
                        severity: "error".into(),
                        kind: "mirror_order_inversion".into(),
                        views: [va.clone(), vb.clone()],
                        points: seq_names.clone(),
                        message: format!(
                            "MIRROR/ORDER INVERSION between views \"{va}\" and \"{vb}\": sequence {}..{} ({} points) is reversed (triple orientation agreement {:.0}% -> {:.0}%, homography error {:.1} px -> {:.1} px if reversed in \"{vb}\")",
                            seq_names.first().unwrap(),
                            seq_names.last().unwrap(),
                            m,
                            orig_ratio * 100.0,
                            rev_ratio * 100.0,
                            h_orig.min(999.9),
                            h_rev.min(999.9),
                        ),
                        suggested_remap: remap,
                    });
                }
            }

            if !caught_seq_inversion {
                for (gname, set) in &planar_groups {
                    let sub: Vec<usize> = (0..n).filter(|i| set.contains(&names[*i])).collect();
                    if sub.len() < 4 {
                        continue;
                    }
                    let (ag, fl, _, _) = triple_handedness_stats(&pa, &pb, &sub);
                    if ag + fl >= 2 && fl > ag && (fl as f64 / (ag + fl) as f64) > 0.7 {
                        let pts_in: Vec<String> = sub.iter().map(|&i| names[i].clone()).collect();
                        issues.push(ValidationIssue {
                            severity: "error".into(),
                            kind: "handedness_flip".into(),
                            views: [va.clone(), vb.clone()],
                            points: pts_in,
                            message: format!(
                                "HANDEDNESS FLIP between views \"{va}\" and \"{vb}\" on {gname}: {fl}/{} point triples invert cyclic orientation (mirrored/reversed picks or flipped image)",
                                ag + fl
                            ),
                            suggested_remap: vec![],
                        });
                    }
                }
            }

            if !caught_seq_inversion && n >= 5 {
                let mut suspects: Vec<(f64, usize)> = (0..n)
                    .filter_map(|i| {
                        let tot = pt_ag[i] + pt_fl[i];
                        if tot >= 3 {
                            let fr = pt_fl[i] as f64 / tot as f64;
                            (fr > 0.35).then_some((fr, i))
                        } else {
                            None
                        }
                    })
                    .collect();
                suspects.sort_by(|a, b| b.0.total_cmp(&a.0));
                if suspects.len() >= 2 {
                    let i = suspects[0].1;
                    let j = suspects[1].1;
                    let mut pb_swap = pb.clone();
                    pb_swap.swap(i, j);
                    let (ag_sw, fl_sw, _, _) = triple_handedness_stats(&pa, &pb_swap, &all_idx);
                    let orig_r = if ag_all + fl_all > 0 { ag_all as f64 / (ag_all + fl_all) as f64 } else { 1.0 };
                    let sw_r = if ag_sw + fl_sw > 0 { ag_sw as f64 / (ag_sw + fl_sw) as f64 } else { 1.0 };
                    let h_o = homography_median_err(&pa, &pb);
                    let h_s = homography_median_err(&pa, &pb_swap);
                    if (sw_r > orig_r + 0.15 && sw_r > 0.85) || (h_o.is_finite() && h_s.is_finite() && h_o > 8.0 && h_s < 0.35 * h_o) {
                        issues.push(ValidationIssue {
                            severity: "error".into(),
                            kind: "swapped_tie_pair".into(),
                            views: [va.clone(), vb.clone()],
                            points: vec![names[i].clone(), names[j].clone()],
                            message: format!(
                                "SWAPPED TIES between views \"{va}\" and \"{vb}\": \"{}\" and \"{}\" appear swapped (swapping lifts orientation agreement {:.0}% -> {:.0}%)",
                                names[i],
                                names[j],
                                orig_r * 100.0,
                                sw_r * 100.0,
                            ),
                            suggested_remap: vec![(names[i].clone(), names[j].clone()), (names[j].clone(), names[i].clone())],
                        });
                    }
                }
            }

            if !caught_seq_inversion && n >= 10 {
                if let Some(ff) = ransac_epipolar(&pa, &pb, 6.0, 0x1234, false, 1000) {
                    if ff.count >= (n * 7) / 10 {
                        for i in 0..n {
                            if !ff.inliers[i] {
                                let e = sampson2(&ff.model, &pa[i], &pb[i]).sqrt();
                                if e > 15.0 {
                                    issues.push(ValidationIssue {
                                        severity: "warning".into(),
                                        kind: "epipolar_outlier".into(),
                                        views: [va.clone(), vb.clone()],
                                        points: vec![names[i].clone()],
                                        message: format!(
                                            "EPIPOLAR OUTLIER: \"{}\" between \"{va}\" and \"{vb}\" lies {:.1} px off the epipolar line",
                                            names[i], e
                                        ),
                                        suggested_remap: vec![],
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let ok = !issues.iter().any(|i| i.severity == "error");
    ValidationReport { ok, issues }
}

fn zncc_patch(img_a: &Img, pa: V2, img_b: &Img, pb_init: V2, h_jac: Option<[[f64; 2]; 2]>, epi_line: Option<[f64; 3]>, search_r: i64) -> Option<(V2, f64)> {
    let half = 7i64;
    let mut tmpl = Vec::with_capacity(((2 * half + 1) * (2 * half + 1)) as usize);
    let mut sum_a = 0.0;
    for dy in -half..=half {
        for dx in -half..=half {
            let v = img_a.gray(pa[0] + dx as f64, pa[1] + dy as f64);
            tmpl.push((dx as f64, dy as f64, v));
            sum_a += v;
        }
    }
    let m = tmpl.len() as f64;
    let mean_a = sum_a / m;
    let mut var_a = 0.0;
    for t in &mut tmpl {
        t.2 -= mean_a;
        var_a += t.2 * t.2;
    }
    if var_a < 10.0 {
        return None;
    }
    let jac = h_jac.unwrap_or([[1.0, 0.0], [0.0, 1.0]]);
    let score_at = |cx: f64, cy: f64| -> f64 {
        let mut sum_b = 0.0;
        let mut vals = Vec::with_capacity(tmpl.len());
        for &(dx, dy, _) in &tmpl {
            let bx = cx + jac[0][0] * dx + jac[0][1] * dy;
            let by = cy + jac[1][0] * dx + jac[1][1] * dy;
            if bx < 1.0 || by < 1.0 || bx > (img_b.w - 2) as f64 || by > (img_b.h - 2) as f64 {
                return -2.0;
            }
            let v = img_b.gray(bx, by);
            vals.push(v);
            sum_b += v;
        }
        let mean_b = sum_b / m;
        let (mut num, mut var_b) = (0.0, 0.0);
        for (t, vb) in tmpl.iter().zip(&vals) {
            let db = *vb - mean_b;
            num += t.2 * db;
            var_b += db * db;
        }
        if var_b < 10.0 {
            return -2.0;
        }
        num / (var_a * var_b).sqrt()
    };
    let (bx0, by0) = (pb_init[0].round() as i64, pb_init[1].round() as i64);
    let mut best = (-2.0f64, pb_init[0], pb_init[1]);
    let epi_norm = epi_line.map(|l| l[0].hypot(l[1]).max(1e-12));
    for sy in -search_r..=search_r {
        let y = (by0 + sy) as f64;
        for sx in -search_r..=search_r {
            let x = (bx0 + sx) as f64;
            if let (Some(l), Some(ln)) = (epi_line, epi_norm) {
                if (l[0] * x + l[1] * y + l[2]).abs() / ln > 4.5 {
                    continue;
                }
            }
            let sc = score_at(x, y);
            if sc > best.0 {
                best = (sc, x, y);
            }
        }
    }
    if best.0 < 0.45 {
        return None;
    }
    let (mut rx, mut ry) = (best.1, best.2);
    let s0 = best.0;
    let s_xm = score_at(rx - 1.0, ry);
    let s_xp = score_at(rx + 1.0, ry);
    let s_ym = score_at(rx, ry - 1.0);
    let s_yp = score_at(rx, ry + 1.0);
    let den_x = s_xm - 2.0 * s0 + s_xp;
    if den_x < -1e-6 {
        rx += (0.5 * (s_xm - s_xp) / den_x).clamp(-0.5, 0.5);
    }
    let den_y = s_ym - 2.0 * s0 + s_yp;
    if den_y < -1e-6 {
        ry += (0.5 * (s_ym - s_yp) / den_y).clamp(-0.5, 0.5);
    }
    Some(([rx, ry], best.0))
}

#[derive(Clone, Debug)]
pub struct TransferPrediction {
    pub point: String,
    pub view: String,
    pub at: V2,
    pub initial: V2,
    pub method: String,
    pub zncc: Option<f64>,
    pub sigma_px: Option<f64>,
    pub confident: bool,
}

pub fn predict_correspondences(sc: &Scene, scene_path: &str, target_view: Option<&str>) -> Result<Vec<TransferPrediction>, String> {
    let views: Vec<String> = sc.views.keys().cloned().collect();
    if views.len() < 2 {
        return Err("predict needs at least 2 views in the scene".into());
    }
    let targets: Vec<String> = match target_view {
        Some(tv) => {
            if !sc.views.contains_key(tv) {
                return Err(format!("no view \"{tv}\""));
            }
            vec![tv.to_string()]
        }
        None => views.clone(),
    };
    let mut imgs: HashMap<String, Img> = HashMap::new();
    for v in &views {
        if let Ok(fp) = crate::look::frame_path(sc, scene_path, v) {
            if let Ok(im) = load_img(&fp) {
                imgs.insert(v.clone(), im);
            }
        }
    }
    let mut pair_hf: HashMap<(String, String), (Option<M3>, Option<M3>)> = HashMap::new();
    for a in &views {
        for b in &views {
            if a == b {
                continue;
            }
            let mut pa = vec![];
            let mut pb = vec![];
            for (nm, _) in &sc.points {
                if let (Some(qa), Some(qb)) = (sc.point_pixel(nm, a), sc.point_pixel(nm, b)) {
                    pa.push(qa);
                    pb.push(qb);
                }
            }
            let h = if pa.len() >= 4 { ransac_homography(&pa, &pb, 6.0, 0x42, 600).map(|x| x.h) } else { None };
            let f = if pa.len() >= 8 { ransac_epipolar(&pa, &pb, 5.0, 0x43, false, 600).map(|x| x.model) } else { None };
            if h.is_some() || f.is_some() {
                pair_hf.insert((a.clone(), b.clone()), (h, f));
            }
        }
    }
    let mut preds = vec![];
    for tv in &targets {
        let img_t = imgs.get(tv);
        let size_t = img_t.map(|im| [im.w as f64, im.h as f64]).or_else(|| sc.views[tv].size);
        for (pt_name, _) in &sc.points {
            if sc.point_pixel(pt_name, tv).is_some() {
                continue;
            }
            let mut init_pt: Option<(V2, String, Option<f64>, Option<String>, Option<M3>, Option<M3>)> = None;
            if let Some(st) = &sc.state {
                if let (Some(cam), Some(x3)) = (st.cameras.get(tv), st.positions.get(pt_name)) {
                    let (q, z) = cam.project(x3);
                    if z > 0.0 && size_t.map_or(true, |sz| q[0] >= 0.0 && q[1] >= 0.0 && q[0] <= sz[0] && q[1] <= sz[1]) {
                        let sig = st.reproj_sigma_px.get(tv).and_then(|m| m.get(pt_name)).map(|s| s[0].hypot(s[1]));
                        let src = views.iter().find(|v| *v != tv && sc.point_pixel(pt_name, v).is_some()).cloned();
                        let (h, f) = src.as_ref().and_then(|sv| pair_hf.get(&(sv.clone(), tv.clone())).cloned()).unwrap_or((None, None));
                        init_pt = Some((q, "3d_projection".into(), sig, src, h, f));
                    }
                }
            }
            if init_pt.is_none() {
                for sv in &views {
                    if sv == tv {
                        continue;
                    }
                    let Some(qs) = sc.point_pixel(pt_name, sv) else { continue };
                    if let Some((Some(h), f)) = pair_hf.get(&(sv.clone(), tv.clone())) {
                        if let Some(q) = apply_homography(h, &qs) {
                            if size_t.map_or(true, |sz| q[0] >= 0.0 && q[1] >= 0.0 && q[0] <= sz[0] && q[1] <= sz[1]) {
                                init_pt = Some((q, format!("homography_from_{sv}"), Some(4.0), Some(sv.clone()), Some(*h), *f));
                                break;
                            }
                        }
                    }
                }
            }
            let Some((q0, method, sig, src_v, h_opt, f_opt)) = init_pt else { continue };
            let mut final_pt = q0;
            let mut zncc = None;
            let mut confident = sig.map_or(false, |s| s < 3.0);
            if let (Some(im_t), Some(sv)) = (img_t, src_v.as_ref()) {
                if let (Some(im_s), Some(qs)) = (imgs.get(sv), sc.point_pixel(pt_name, sv)) {
                    let h_jac = h_opt.as_ref().and_then(|h| homography_jacobian(h, &qs));
                    let epi = f_opt.as_ref().map(|f| {
                        [f[0] * qs[0] + f[1] * qs[1] + f[2], f[3] * qs[0] + f[4] * qs[1] + f[5], f[6] * qs[0] + f[7] * qs[1] + f[8]]
                    });
                    let sr = sig.map(|s| (2.5 * s).clamp(3.0, 22.0) as i64).unwrap_or(14);
                    if let Some((refined, sc_val)) = zncc_patch(im_s, qs, im_t, q0, h_jac, epi, sr) {
                        zncc = Some(sc_val);
                        if sc_val >= 0.78 || (method != "3d_projection" && sc_val >= 0.62) {
                            final_pt = refined;
                            confident = sc_val >= 0.72;
                        }
                    }
                }
            }
            preds.push(TransferPrediction {
                point: pt_name.clone(),
                view: tv.clone(),
                at: final_pt,
                initial: q0,
                method,
                zncc,
                sigma_px: sig,
                confident,
            });
        }
    }
    Ok(preds)
}

pub fn connect_scene(
    sc: &mut Scene,
    scene_path: &str,
    pair_filter: Option<(&str, &str)>,
    wide: bool,
    max_ties: usize,
    prefix: &str,
    apply: bool,
) -> Result<Value, String> {
    let views: Vec<String> = sc.views.keys().cloned().collect();
    if views.len() < 2 {
        return Err("connect needs at least 2 views in the scene".into());
    }
    let val_before = validate_scene_correspondences(sc);
    let mut imgs: Vec<(String, Img)> = vec![];
    for v in &views {
        let fp = crate::look::frame_path(sc, scene_path, v)?;
        imgs.push((v.clone(), load_img(&fp)?));
    }
    let cap = if wide { 1600 } else { 1400 };
    let feats: Vec<Vec<Keypoint>> = imgs.par_iter().map(|(_, im)| extract_affine_features(im, wide, cap)).collect();
    let mut pairs_to_run = vec![];
    for i in 0..views.len() {
        for j in i + 1..views.len() {
            if let Some((a, b)) = pair_filter {
                if !((views[i] == a && views[j] == b) || (views[i] == b && views[j] == a)) {
                    continue;
                }
            }
            pairs_to_run.push((i, j));
        }
    }
    if pairs_to_run.is_empty() {
        return Err("no matching view pair found".into());
    }
    let results: Vec<(usize, usize, PairMatchResult)> = pairs_to_run
        .par_iter()
        .map(|&(i, j)| {
            let mut r = match_keypoint_sets(
                &feats[i],
                &feats[j],
                [imgs[i].1.w as f64, imgs[i].1.h as f64],
                [imgs[j].1.w as f64, imgs[j].1.h as f64],
                max_ties,
            );
            r.va = views[i].clone();
            r.vb = views[j].clone();
            (i, j, r)
        })
        .collect();

    let mut tracks: Vec<IndexMap<usize, V2>> = vec![];
    for (i, j, res) in &results {
        for &(qa, qb, _) in &res.ties {
            let merged = tracks.iter_mut().find(|tr| {
                (tr.get(i).is_some_and(|p| dist2(p, &qa) < 4.0) && !tr.contains_key(j))
                    || (tr.get(j).is_some_and(|p| dist2(p, &qb) < 4.0) && !tr.contains_key(i))
            });
            if let Some(tr) = merged {
                tr.entry(*i).or_insert(qa);
                tr.entry(*j).or_insert(qb);
            } else {
                let mut tr = IndexMap::new();
                tr.insert(*i, qa);
                tr.insert(*j, qb);
                tracks.push(tr);
            }
        }
    }
    tracks.sort_by(|a, b| b.len().cmp(&a.len()));
    let mut chosen_tracks: Vec<IndexMap<usize, V2>> = vec![];
    for tr in tracks {
        let too_close = chosen_tracks.iter().any(|ex| {
            tr.iter().any(|(v, p)| ex.get(v).is_some_and(|q| dist2(p, q) < 10.0))
        });
        if !too_close {
            chosen_tracks.push(tr);
            if chosen_tracks.len() >= max_ties {
                break;
            }
        }
    }
    let mut added = vec![];
    if apply {
        let mut idx = 1usize;
        for tr in &chosen_tracks {
            while sc.points.contains_key(&format!("{prefix}{idx}")) {
                idx += 1;
            }
            let name = format!("{prefix}{idx}");
            let mut map = IndexMap::new();
            for (&vi, &pt) in tr {
                let snap = crate::snap::snap_point(&imgs[vi].1, pt, 4.0);
                let p = if snap.corner && snap.moved < 3.0 { snap.to } else { pt };
                map.insert(views[vi].clone(), json!([(p[0] * 100.0).round() / 100.0, (p[1] * 100.0).round() / 100.0]));
            }
            sc.points.insert(name.clone(), map);
            added.push(name);
            idx += 1;
        }
    }
    let pair_json: Vec<Value> = results
        .iter()
        .map(|(_, _, r)| {
            json!({
                "views": [r.va, r.vb],
                "model": r.model,
                "tiesFound": r.ties.len(),
                "medianErrPx": if r.median_err_px.is_finite() { json!((r.median_err_px * 100.0).round() / 100.0) } else { Value::Null },
            })
        })
        .collect();
    let track_json: Vec<Value> = chosen_tracks
        .iter()
        .enumerate()
        .map(|(k, tr)| {
            let mut m = serde_json::Map::new();
            for (&vi, &pt) in tr {
                m.insert(views[vi].clone(), json!([(pt[0] * 100.0).round() / 100.0, (pt[1] * 100.0).round() / 100.0]));
            }
            json!({ "name": format!("{prefix}{}", k + 1), "views": tr.len(), "picks": m })
        })
        .collect();
    Ok(json!({
        "ok": true,
        "wide": wide,
        "pairs": pair_json,
        "tracks": track_json,
        "applied": apply,
        "addedPoints": added,
        "validation": val_before.to_json(),
    }))
}
