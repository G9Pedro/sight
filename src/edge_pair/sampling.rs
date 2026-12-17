//! Image-space gradient peaks, subpixel refinement and support checks.
use super::{Peak, GAUSS_RAD, GAUSS_SIGMA};
use crate::image::Img;
#[inline]
fn luma_at(img: &Img, x: usize, y: usize) -> f64 {
    let i = (y * img.w + x) * 3;
    0.299 * img.px[i] as f64 + 0.587 * img.px[i + 1] as f64 + 0.114 * img.px[i + 2] as f64
}

fn in_bounds(img: &Img, x: f64, y: f64) -> bool {
    let m = GAUSS_RAD as f64 + 0.5;
    x >= m && y >= m && x <= img.w as f64 - 1.0 - m && y <= img.h as f64 - 1.0 - m
}

fn gauss_grad(img: &Img, x: f64, y: f64) -> Option<[f64; 2]> {
    if !in_bounds(img, x, y) {
        return None;
    }
    let ix0 = x.round() as isize;
    let iy0 = y.round() as isize;
    let inv2s2 = 0.5 / (GAUSS_SIGMA * GAUSS_SIGMA);
    let invs2 = 1.0 / (GAUSS_SIGMA * GAUSS_SIGMA);
    let mut wx = [0.0f64; 7];
    let mut dx = [0.0f64; 7];
    let mut wy = [0.0f64; 7];
    let mut dy = [0.0f64; 7];
    let mut swx = 0.0;
    let mut swy = 0.0;
    let mut swdx = 0.0;
    let mut swdy = 0.0;
    for k in 0..7 {
        let off = k as isize - GAUSS_RAD;
        let ddx = (ix0 + off) as f64 - x;
        let ddy = (iy0 + off) as f64 - y;
        let gx = (-ddx * ddx * inv2s2).exp();
        let gy = (-ddy * ddy * inv2s2).exp();
        dx[k] = ddx;
        dy[k] = ddy;
        wx[k] = gx;
        wy[k] = gy;
        swx += gx;
        swy += gy;
        swdx += gx * ddx;
        swdy += gy * ddy;
    }
    let sum_w = swx * swy;
    let mut sum_wi = 0.0;
    let mut sum_wxi = 0.0;
    let mut sum_wyi = 0.0;
    for ry in 0..7 {
        let yy = (iy0 + ry as isize - GAUSS_RAD) as usize;
        let mut row_i = 0.0;
        let mut row_xi = 0.0;
        for rx in 0..7 {
            let xx = (ix0 + rx as isize - GAUSS_RAD) as usize;
            let v = luma_at(img, xx, yy);
            let wv = wx[rx] * v;
            row_i += wv;
            row_xi += wv * dx[rx];
        }
        sum_wi += wy[ry] * row_i;
        sum_wxi += wy[ry] * row_xi;
        sum_wyi += wy[ry] * dy[ry] * row_i;
    }
    let i_mean = sum_wi / sum_w;
    let dx_mean = swdx / swx;
    let dy_mean = swdy / swy;
    let gx = (sum_wxi / sum_w - dx_mean * i_mean) * invs2;
    let gy = (sum_wyi / sum_w - dy_mean * i_mean) * invs2;
    Some([gx, gy])
}

fn dir_grad(img: &Img, x: f64, y: f64, n: [f64; 2]) -> Option<(f64, f64)> {
    let g = gauss_grad(img, x, y)?;
    let gn = g[0] * n[0] + g[1] * n[1];
    let mag = g[0].hypot(g[1]);
    let align = if mag > 1e-9 { (gn.abs() / mag).clamp(0.0, 1.0) } else { 0.0 };
    Some((gn, align))
}

fn sample_tangent_gray(img: &Img, x: f64, y: f64, t: [f64; 2]) -> Option<f64> {
    if !in_bounds(img, x, y) {
        return None;
    }
    let g0 = img.gray(x, y);
    let gm = img.gray(x - t[0], y - t[1]);
    let gp = img.gray(x + t[0], y + t[1]);
    Some(0.25 * gm + 0.5 * g0 + 0.25 * gp)
}

fn refine_moment_peak(img: &Img, base: [f64; 2], n: [f64; 2], t: [f64; 2], s0: f64, sign: i8) -> Option<f64> {
    let mut f = [0.0f64; 6];
    let offs = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5];
    for (k, &off) in offs.iter().enumerate() {
        let s = s0 + off;
        f[k] = sample_tangent_gray(img, base[0] + s * n[0], base[1] + s * n[1], t)?;
    }
    let sf = sign as f64;
    let dm2 = (sf * (f[1] - f[0])).max(0.0);
    let dm1 = (sf * (f[2] - f[1])).max(0.0);
    let d0 = (sf * (f[3] - f[2])).max(0.0);
    let dp1 = (sf * (f[4] - f[3])).max(0.0);
    let dp2 = (sf * (f[5] - f[4])).max(0.0);
    let sum3 = dm1 + d0 + dp1;
    if !(sum3 > 3.0 && d0 >= 0.25 * sum3) {
        return None;
    }
    let delta = if dm2 > 0.2 * d0 && dp2 > 0.2 * d0 {
        let sum5 = sum3 + dm2 + dp2;
        (-2.0 * dm2 - dm1 + dp1 + 2.0 * dp2) / sum5
    } else {
        (dp1 - dm1) / sum3
    };
    (delta.is_finite() && delta.abs() <= 0.75).then_some(s0 + delta)
}

pub(super) fn scan_edge_peaks(
    img: &Img,
    p0: [f64; 2],
    p1: [f64; 2],
    n: [f64; 2],
    search_px: f64,
    n_samples: usize,
) -> (Vec<Peak>, usize) {
    if search_px > (img.w as f64).hypot(img.h as f64)
        || n_samples > img.w.max(img.h).max(256).saturating_mul(4)
    {
        return (Vec::new(), 0);
    }
    let ds = 0.5;
    let nh = ((search_px + 1.0) / ds).ceil().max(4.0) as isize;
    let m = (2 * nh + 1) as usize;
    let mut vals = vec![0.0f64; m];
    let mut aligns = vec![0.0f64; m];
    let mut valid_t = 0usize;
    let mut peaks = Vec::with_capacity(n_samples * 2);
    for k in 0..n_samples {
        let frac = (k as f64 + 0.5) / n_samples as f64;
        let base = [p0[0] + frac * (p1[0] - p0[0]), p0[1] + frac * (p1[1] - p0[1])];
        let mut ok = true;
        for j in 0..m {
            let s = (j as isize - nh) as f64 * ds;
            match dir_grad(img, base[0] + s * n[0], base[1] + s * n[1], n) {
                Some((gn, al)) => {
                    vals[j] = gn;
                    aligns[j] = al;
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        valid_t += 1;
        let mut pos_cands: Vec<Peak> = Vec::new();
        let mut neg_cands: Vec<Peak> = Vec::new();
        for i in 1..m - 1 {
            let g0 = vals[i];
            let (is_pos, is_neg) = (
                g0 > 1.5 && g0 >= vals[i - 1] && g0 > vals[i + 1],
                g0 < -1.5 && g0 <= vals[i - 1] && g0 < vals[i + 1],
            );
            if !is_pos && !is_neg {
                continue;
            }
            let sign: i8 = if is_pos { 1 } else { -1 };
            let den = vals[i - 1] - 2.0 * g0 + vals[i + 1];
            let off = if den.abs() > 1e-12 {
                (0.5 * (vals[i - 1] - vals[i + 1]) / den).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let s0 = ((i as isize - nh) as f64 + off) * ds;
            let hf = 0.25;
            let (mut s_star, mut c_star, mut al_star) = (s0, g0.abs(), aligns[i]);
            if let (Some((gm, _)), Some((gc, ac)), Some((gp, _))) = (
                dir_grad(img, base[0] + (s0 - hf) * n[0], base[1] + (s0 - hf) * n[1], n),
                dir_grad(img, base[0] + s0 * n[0], base[1] + s0 * n[1], n),
                dir_grad(img, base[0] + (s0 + hf) * n[0], base[1] + (s0 + hf) * n[1], n),
            ) {
                let sf = sign as f64;
                let d2 = gm - 2.0 * gc + gp;
                if sf * gc > 1.5 && sf * d2 < -1e-9 {
                    let off2 = (0.5 * (gm - gp) / d2).clamp(-0.5, 0.5);
                    s_star = s0 + off2 * hf;
                    c_star = (gc - 0.25 * (gm - gp) * off2).abs();
                    al_star = ac;
                }
            }
            let t = [-n[1], n[0]];
            if let Some(sm) = refine_moment_peak(img, base, n, t, s_star, sign) {
                s_star = sm;
            }
            if s_star.abs() <= search_px {
                let pk = Peak {
                    transect: k,
                    p: [base[0] + s_star * n[0], base[1] + s_star * n[1]],
                    offset: s_star,
                    contrast: c_star,
                    align: al_star,
                    sign,
                };
                if sign > 0 {
                    pos_cands.push(pk);
                } else {
                    neg_cands.push(pk);
                }
            }
        }
        let rank =
            |pk: &Peak| pk.contrast * pk.align.max(0.2) / (1.0 + (pk.offset / (0.8 * search_px)).powi(2));
        pos_cands.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
        neg_cands.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
        peaks.extend(pos_cands.into_iter().take(3));
        peaks.extend(neg_cands.into_iter().take(3));
    }
    (peaks, valid_t)
}

pub(super) fn edge_support_sigma(
    img: &Img,
    a: [[f64; 2]; 2],
    b: [[f64; 2]; 2],
    n: [f64; 2],
    sa: i8,
    sb: i8,
) -> Option<f64> {
    let len = (a[1][0] - a[0][0]).hypot(a[1][1] - a[0][1]);
    let samples = ((len / 3.0).ceil() as usize).clamp(4, 512);
    let mut count = 0;
    let mut both = 0;
    let mut sum = [0.0; 2];
    let mut sq = [0.0; 2];
    let mut mean = [0.0; 2];
    let mut scatter = [0.0; 2];
    for i in 0..samples {
        let u = (i as f64 + 0.5) / samples as f64;
        let gradient = |edge: [[f64; 2]; 2], sign: i8| {
            let x = edge[0][0] + u * (edge[1][0] - edge[0][0]);
            let y = edge[0][1] + u * (edge[1][1] - edge[0][1]);
            dir_grad(img, x, y, n).map(|(g, _)| (g * sign as f64, img.gray(x, y)))
        };
        let (Some(ga), Some(gb)) = (gradient(a, sa), gradient(b, sb)) else { continue };
        count += 1;
        if ga.0 > 1.5 && gb.0 > 1.5 {
            both += 1;
        }
        for (j, (g, intensity)) in [ga, gb].into_iter().enumerate() {
            sum[j] += g;
            sq[j] += g * g;
            let delta = intensity - mean[j];
            mean[j] += delta / count as f64;
            scatter[j] += delta * (intensity - mean[j]);
        }
    }
    if count < 4 || both * 8 < count {
        return None;
    }
    let count = count as f64;
    let mut variance = 0.0;
    for j in 0..2 {
        let residual = (sq[j] - sum[j] * sum[j] / count).max(0.0);
        if sum[j] <= 4.0 * residual.sqrt() {
            return None;
        }
        let slope = sum[j] / count;
        variance += scatter[j] / ((count - 1.0) * slope * slope * count);
    }
    Some(variance.sqrt())
}
