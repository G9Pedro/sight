use crate::geom::{cross, dot, mv3, norm, sub, unit, Camera, Rng, RAD, V2, V3};
use crate::image::Img;
use crate::linalg::solve_small;
use serde::{Deserialize, Serialize};

const GAUSS_SIGMA: f64 = 0.85;
const GAUSS_RAD: isize = 3;
const SIGMA_FLOOR_PX: f64 = 0.008;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EdgePolarity {
    Opposite,
    Same,
    Auto,
}

impl EdgePolarity {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "opposite" | "opp" | "bar" | "cylinder" => Ok(EdgePolarity::Opposite),
            "same" | "rail" | "stripe" => Ok(EdgePolarity::Same),
            "auto" => Ok(EdgePolarity::Auto),
            _ => Err(format!("unknown edge polarity \"{s}\": use opposite, same, or auto")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            EdgePolarity::Opposite => "opposite",
            EdgePolarity::Same => "same",
            EdgePolarity::Auto => "auto",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EdgePairQuery {
    pub a0: [f64; 2],
    pub a1: [f64; 2],
    pub b0: [f64; 2],
    pub b1: [f64; 2],
    pub search_px: f64,
    pub samples: usize,
    pub polarity: EdgePolarity,
}

impl EdgePairQuery {
    pub fn from_segments(
        a0: [f64; 2],
        a1: [f64; 2],
        b0: [f64; 2],
        b1: [f64; 2],
        search_px: f64,
        samples: usize,
        polarity: EdgePolarity,
    ) -> Self {
        Self { a0, a1, b0, b1, search_px, samples, polarity }
    }

    pub fn from_centerline(
        c0: [f64; 2],
        c1: [f64; 2],
        half_width_px: f64,
        search_px: f64,
        samples: usize,
        polarity: EdgePolarity,
    ) -> Self {
        let dx = c1[0] - c0[0];
        let dy = c1[1] - c0[1];
        let len = dx.hypot(dy).max(1e-9);
        let nx = -dy / len;
        let ny = dx / len;
        let hw = half_width_px.abs();
        Self {
            a0: [c0[0] - hw * nx, c0[1] - hw * ny],
            a1: [c1[0] - hw * nx, c1[1] - hw * ny],
            b0: [c0[0] + hw * nx, c0[1] + hw * ny],
            b1: [c1[0] + hw * nx, c1[1] + hw * ny],
            search_px,
            samples,
            polarity,
        }
    }

    pub fn from_bar(
        p0: [f64; 2],
        p1: [f64; 2],
        along_px: f64,
        search_px: f64,
        samples: usize,
        polarity: EdgePolarity,
    ) -> Self {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = dx.hypot(dy).max(1e-9);
        let nx = dx / len;
        let ny = dy / len;
        let tx = -ny;
        let ty = nx;
        let half = 0.5 * along_px.abs();
        Self {
            a0: [p0[0] - half * tx, p0[1] - half * ty],
            a1: [p0[0] + half * tx, p0[1] + half * ty],
            b0: [p1[0] - half * tx, p1[1] - half * ty],
            b1: [p1[0] + half * tx, p1[1] + half * ty],
            search_px,
            samples,
            polarity,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EdgePairFit {
    pub separation_px: f64,
    pub sigma_px: f64,
    pub angle_rad: f64,
    pub normal: [f64; 2],
    pub edge_a: [[f64; 2]; 2],
    pub edge_b: [[f64; 2]; 2],
    pub midpoint: [f64; 2],
    pub contrast_a: f64,
    pub contrast_b: f64,
    pub inliers_a: usize,
    pub inliers_b: usize,
    pub rms_px: f64,
    pub polarity: EdgePolarity,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CylinderLimbObservation {
    pub left_edge: [[f64; 2]; 2],
    pub right_edge: [[f64; 2]; 2],
    pub top_width_px: f64,
    pub mid_width_px: f64,
    pub bot_width_px: f64,
    pub sigma_px: f64,
    pub taper_px_per_px: f64,
    pub taper_sigma: f64,
    pub axis_length_px: f64,
    pub midpoint: [f64; 2],
    pub contrast_left: f64,
    pub contrast_right: f64,
    pub inliers_left: usize,
    pub inliers_right: usize,
    pub rms_px: f64,
    pub polarity: EdgePolarity,
    pub parallel_fit: EdgePairFit,
    cov_left: [f64; 3],
    cov_right: [f64; 3],
    mu_left: [f64; 2],
    mu_right: [f64; 2],
    n_left: [f64; 2],
    n_right: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub enum CylinderConstraint {
    KnownRange {
        range_m: f64,
        range_sigma_m: f64,
    },
    KnownDiameter {
        diameter_m: f64,
        diameter_sigma_m: f64,
    },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CylinderLimbFit {
    pub diameter_m: f64,
    pub diameter_sigma_m: f64,
    pub range_m: f64,
    pub range_sigma_m: f64,
    pub half_angle_rad: f64,
    pub separation_px: f64,
    pub separation_sigma_px: f64,
    pub tilt_deg: f64,
    pub tilt_sigma_deg: f64,
    pub rms_px: f64,
}

#[derive(Clone, Copy)]
struct Peak {
    transect: usize,
    p: [f64; 2],
    offset: f64,
    contrast: f64,
    align: f64,
    sign: i8,
}

#[derive(Clone, Copy)]
struct SingleLineFit {
    n: [f64; 2],
    t: [f64; 2],
    mu: [f64; 2],
    d: f64,
    rms_px: f64,
    contrast: f64,
    inliers: usize,
    cov: [f64; 3],
}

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

fn refine_moment_peak(
    img: &Img,
    base: [f64; 2],
    n: [f64; 2],
    t: [f64; 2],
    s0: f64,
    sign: i8,
) -> Option<f64> {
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

fn scan_edge_peaks(
    img: &Img,
    p0: [f64; 2],
    p1: [f64; 2],
    n: [f64; 2],
    search_px: f64,
    n_samples: usize,
) -> (Vec<Peak>, usize) {
    if search_px > (img.w as f64).hypot(img.h as f64) || n_samples > img.w.max(img.h).max(256).saturating_mul(4) {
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
            let off = if den.abs() > 1e-12 { (0.5 * (vals[i - 1] - vals[i + 1]) / den).clamp(-0.5, 0.5) } else { 0.0 };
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
        let rank = |pk: &Peak| pk.contrast * pk.align.max(0.2) / (1.0 + (pk.offset / (0.8 * search_px)).powi(2));
        pos_cands.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
        neg_cands.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
        peaks.extend(pos_cands.into_iter().take(3));
        peaks.extend(neg_cands.into_iter().take(3));
    }
    (peaks, valid_t)
}

fn edge_support_sigma(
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

fn median_f64(xs: &mut [f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n % 2 == 1 { xs[n / 2] } else { 0.5 * (xs[n / 2 - 1] + xs[n / 2]) }
}

fn kernel_vif(du: f64) -> f64 {
    if !(du > 1e-6) {
        return 12.0;
    }
    let denom = 4.0 * GAUSS_SIGMA * GAUSS_SIGMA;
    let mut s = 0.0;
    for k in 1..=16 {
        let d = k as f64 * du;
        let r = (-d * d / denom).exp();
        if r < 1e-5 {
            break;
        }
        s += r;
    }
    (1.0 + 2.0 * s).clamp(1.0, 16.0)
}

fn empirical_vif(res_by_t: &[(usize, f64)]) -> f64 {
    if res_by_t.len() < 12 {
        return 1.0;
    }
    let mut num = 0.0;
    let mut den = 0.0;
    let mut pairs = 0usize;
    for i in 0..res_by_t.len() - 1 {
        if res_by_t[i + 1].0 == res_by_t[i].0 + 1 {
            num += res_by_t[i].1 * res_by_t[i + 1].1;
            den += 0.5 * (res_by_t[i].1 * res_by_t[i].1 + res_by_t[i + 1].1 * res_by_t[i + 1].1);
            pairs += 1;
        }
    }
    if pairs < 10 || !(den > 1e-12) {
        return 1.0;
    }
    let r1 = (num / den).clamp(0.0, 0.85);
    ((1.0 + r1) / (1.0 - r1)).clamp(1.0, 16.0)
}

fn associate_per_transect(peaks: &[Peak], sign: i8, n: [f64; 2], o: [f64; 2], d: f64, gate: f64, n_samples: usize) -> Vec<Peak> {
    let mut best: Vec<Option<(f64, Peak)>> = vec![None; n_samples];
    for &pk in peaks {
        if pk.sign != sign {
            continue;
        }
        let r = ((pk.p[0] - o[0]) * n[0] + (pk.p[1] - o[1]) * n[1] - d).abs();
        if r > gate {
            continue;
        }
        let sc = pk.contrast * pk.align.max(0.2) / (1.0 + (r / 0.6).powi(2));
        if best[pk.transect].map_or(true, |(bs, _)| sc > bs) {
            best[pk.transect] = Some((sc, pk));
        }
    }
    best.into_iter().filter_map(|x| x.map(|(_, pk)| pk)).collect()
}

fn fit_parallel_for_signs(
    peaks_a: &[Peak],
    peaks_b: &[Peak],
    sa: i8,
    sb: i8,
    o: [f64; 2],
    t0: [f64; 2],
    n0: [f64; 2],
    seed_da: f64,
    seed_db: f64,
    c0: [f64; 2],
    c1: [f64; 2],
    corridor_len: f64,
    n_samples: usize,
    valid_t: usize,
    search_px: f64,
) -> Option<(EdgePairFit, f64)> {
    let ca: Vec<Peak> = peaks_a.iter().copied().filter(|p| p.sign == sa).collect();
    let cb: Vec<Peak> = peaks_b.iter().copied().filter(|p| p.sign == sb).collect();
    let min_inliers = (valid_t / 4).max(6);
    if ca.len() < min_inliers || cb.len() < min_inliers {
        return None;
    }
    let mut rng = Rng::new(0xE09E_9A18 ^ ((sa as u64).wrapping_mul(31)) ^ ((sb as u64).wrapping_mul(131)));
    let mut best_prop: Option<([f64; 2], f64, f64, f64)> = None;
    let mut eval_proposal = |n_try: [f64; 2]| {
        let mut da_vals: Vec<f64> = ca.iter().map(|p| (p.p[0] - o[0]) * n_try[0] + (p.p[1] - o[1]) * n_try[1]).collect();
        let mut db_vals: Vec<f64> = cb.iter().map(|p| (p.p[0] - o[0]) * n_try[0] + (p.p[1] - o[1]) * n_try[1]).collect();
        let mut best_da = median_f64(&mut da_vals);
        let mut best_db = median_f64(&mut db_vals);
        let score_side = |cands: &[Peak], d_init: f64| -> (f64, f64) {
            let mut d_cur = d_init;
            let mut best_s = 0.0;
            let mut tries = vec![d_init];
            if cands.len() >= 4 {
                for step in [0, cands.len() / 4, cands.len() / 2, (3 * cands.len()) / 4] {
                    let p = cands[step];
                    tries.push((p.p[0] - o[0]) * n_try[0] + (p.p[1] - o[1]) * n_try[1]);
                }
            }
            for dt in tries {
                let mut per_t = vec![0.0f64; n_samples];
                for p in cands {
                    let r = ((p.p[0] - o[0]) * n_try[0] + (p.p[1] - o[1]) * n_try[1] - dt).abs();
                    if r < 1.25 {
                        let w = p.contrast * (1.0 - (r / 1.25).powi(2));
                        if w > per_t[p.transect] {
                            per_t[p.transect] = w;
                        }
                    }
                }
                let s: f64 = per_t.iter().sum();
                if s > best_s {
                    best_s = s;
                    d_cur = dt;
                }
            }
            (d_cur, best_s)
        };
        let (da_r, sa_sc) = score_side(&ca, best_da);
        let (db_r, sb_sc) = score_side(&cb, best_db);
        best_da = da_r;
        best_db = db_r;
        if best_db <= best_da + 1.0 {
            return;
        }
        let sc = (sa_sc * sb_sc).sqrt();
        if best_prop.map_or(true, |b| sc > b.3) {
            best_prop = Some((n_try, best_da, best_db, sc));
        }
    };

    eval_proposal(n0);
    for iter in 0..48 {
        let src = if iter % 2 == 0 { &ca } else { &cb };
        let i = ((rng.next_f64() * src.len() as f64) as usize).min(src.len() - 1);
        let j = ((rng.next_f64() * src.len() as f64) as usize).min(src.len() - 1);
        let dx = src[j].p[0] - src[i].p[0];
        let dy = src[j].p[1] - src[i].p[1];
        let l = dx.hypot(dy);
        if l < corridor_len * 0.2 {
            continue;
        }
        let mut n_try = [-dy / l, dx / l];
        if n_try[0] * n0[0] + n_try[1] * n0[1] < 0.0 {
            n_try = [-n_try[0], -n_try[1]];
        }
        if n_try[0] * n0[0] + n_try[1] * n0[1] < 0.75 {
            continue;
        }
        eval_proposal(n_try);
    }

    let (mut n, mut da, mut db, _) = best_prop?;
    let mut sel_a = associate_per_transect(peaks_a, sa, n, o, da, 2.2, n_samples);
    let mut sel_b = associate_per_transect(peaks_b, sb, n, o, db, 2.2, n_samples);
    if sel_a.len() < min_inliers || sel_b.len() < min_inliers {
        return None;
    }

    let mut med_ca_v: Vec<f64> = sel_a.iter().map(|p| p.contrast).collect();
    let mut med_cb_v: Vec<f64> = sel_b.iter().map(|p| p.contrast).collect();
    let med_ca = median_f64(&mut med_ca_v).max(1.0);
    let med_cb = median_f64(&mut med_cb_v).max(1.0);

    let mut wa = vec![1.0f64; sel_a.len()];
    let mut wb = vec![1.0f64; sel_b.len()];

    for iter in 0..14 {
        if iter == 4 {
            sel_a = associate_per_transect(peaks_a, sa, n, o, da, 1.8, n_samples);
            sel_b = associate_per_transect(peaks_b, sb, n, o, db, 1.8, n_samples);
            if sel_a.len() < min_inliers || sel_b.len() < min_inliers {
                return None;
            }
            wa.resize(sel_a.len(), 1.0);
            wb.resize(sel_b.len(), 1.0);
        }
        let mut abs_r: Vec<f64> = Vec::with_capacity(sel_a.len() + sel_b.len());
        for p in &sel_a {
            abs_r.push(((p.p[0] - o[0]) * n[0] + (p.p[1] - o[1]) * n[1] - da).abs());
        }
        for p in &sel_b {
            abs_r.push(((p.p[0] - o[0]) * n[0] + (p.p[1] - o[1]) * n[1] - db).abs());
        }
        let mad = (1.4826 * median_f64(&mut abs_r)).clamp(0.04, 1.2);
        let use_tukey = iter >= 5;
        let kh = (1.345 * mad).max(0.2);
        let ct = (4.685 * mad).max(0.45);
        for (i, p) in sel_a.iter().enumerate() {
            let r = ((p.p[0] - o[0]) * n[0] + (p.p[1] - o[1]) * n[1] - da).abs();
            let cw = (p.contrast / med_ca).clamp(0.35, 1.8);
            let rw = if use_tukey {
                let u = r / ct;
                if u < 1.0 { (1.0 - u * u).powi(2) } else { 0.0 }
            } else if r > 2.5 {
                0.0
            } else if r <= kh {
                1.0
            } else {
                kh / r
            };
            wa[i] = rw * cw;
        }
        for (j, p) in sel_b.iter().enumerate() {
            let r = ((p.p[0] - o[0]) * n[0] + (p.p[1] - o[1]) * n[1] - db).abs();
            let cw = (p.contrast / med_cb).clamp(0.35, 1.8);
            let rw = if use_tukey {
                let u = r / ct;
                if u < 1.0 { (1.0 - u * u).powi(2) } else { 0.0 }
            } else if r > 2.5 {
                0.0
            } else if r <= kh {
                1.0
            } else {
                kh / r
            };
            wb[j] = rw * cw;
        }
        let sum_wa: f64 = wa.iter().sum();
        let sum_wb: f64 = wb.iter().sum();
        if !(sum_wa > 1e-9 && sum_wb > 1e-9) {
            return None;
        }
        let mut mua = [0.0, 0.0];
        for (p, &w) in sel_a.iter().zip(&wa) {
            mua[0] += w * (p.p[0] - o[0]);
            mua[1] += w * (p.p[1] - o[1]);
        }
        mua[0] /= sum_wa;
        mua[1] /= sum_wa;
        let mut mub = [0.0, 0.0];
        for (p, &w) in sel_b.iter().zip(&wb) {
            mub[0] += w * (p.p[0] - o[0]);
            mub[1] += w * (p.p[1] - o[1]);
        }
        mub[0] /= sum_wb;
        mub[1] /= sum_wb;
        let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
        for (p, &w) in sel_a.iter().zip(&wa) {
            if w > 0.0 {
                let dx = (p.p[0] - o[0]) - mua[0];
                let dy = (p.p[1] - o[1]) - mua[1];
                cxx += w * dx * dx;
                cxy += w * dx * dy;
                cyy += w * dy * dy;
            }
        }
        for (p, &w) in sel_b.iter().zip(&wb) {
            if w > 0.0 {
                let dx = (p.p[0] - o[0]) - mub[0];
                let dy = (p.p[1] - o[1]) - mub[1];
                cxx += w * dx * dx;
                cxy += w * dx * dy;
                cyy += w * dy * dy;
            }
        }
        let phi = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let mut nn = [-phi.sin(), phi.cos()];
        if nn[0] * n[0] + nn[1] * n[1] < 0.0 {
            nn = [-nn[0], -nn[1]];
        }
        n = nn;
        da = n[0] * mua[0] + n[1] * mua[1];
        db = n[0] * mub[0] + n[1] * mub[1];
    }

    if db <= da + 1.0 {
        return None;
    }
    let inliers_a = wa.iter().filter(|&&w| w > 1e-6).count();
    let inliers_b = wb.iter().filter(|&&w| w > 1e-6).count();
    if inliers_a < min_inliers || inliers_b < min_inliers {
        return None;
    }
    let mut t = [-n[1], n[0]];
    if t[0] * t0[0] + t[1] * t0[1] < 0.0 {
        t = [-t[0], -t[1]];
    }

    let mut h = vec![vec![0.0; 3]; 3];
    let mut m_sw = vec![vec![0.0; 3]; 3];
    let mut rss_w = 0.0;
    let mut sum_w = 0.0;
    let mut res_a = Vec::with_capacity(inliers_a);
    let mut res_b = Vec::with_capacity(inliers_b);
    let mut con_a = Vec::with_capacity(inliers_a);
    let mut con_b = Vec::with_capacity(inliers_b);
    for (p, &w) in sel_a.iter().zip(&wa) {
        if w <= 1e-6 {
            continue;
        }
        let dx = p.p[0] - o[0];
        let dy = p.p[1] - o[1];
        let u = dx * t[0] + dy * t[1];
        let r = dx * n[0] + dy * n[1] - da;
        rss_w += w * r * r;
        sum_w += w;
        res_a.push((p.transect, r));
        con_a.push(p.contrast);
        let j = [u, -1.0, 0.0];
        for a in 0..3 {
            for b in 0..3 {
                h[a][b] += w * j[a] * j[b];
                m_sw[a][b] += w * w * j[a] * j[b];
            }
        }
    }
    for (p, &w) in sel_b.iter().zip(&wb) {
        if w <= 1e-6 {
            continue;
        }
        let dx = p.p[0] - o[0];
        let dy = p.p[1] - o[1];
        let u = dx * t[0] + dy * t[1];
        let r = dx * n[0] + dy * n[1] - db;
        rss_w += w * r * r;
        sum_w += w;
        res_b.push((p.transect, r));
        con_b.push(p.contrast);
        let j = [u, 0.0, -1.0];
        for a in 0..3 {
            for b in 0..3 {
                h[a][b] += w * j[a] * j[b];
                m_sw[a][b] += w * w * j[a] * j[b];
            }
        }
    }

    let n_tot = (inliers_a + inliers_b) as f64;
    let rms_px = (rss_w / sum_w.max(1e-12)).sqrt();
    let sigma_r2 = (rss_w / sum_w.max(1e-12)) * (n_tot / (n_tot - 3.0).max(1.0));
    let mut h_reg = h.clone();
    for i in 0..3 {
        h_reg[i][i] += 1e-12;
    }
    let g_sep = [0.0, -1.0, 1.0];
    let v = solve_small(&h_reg, &g_sep)?;
    let mut mv = [0.0; 3];
    for a in 0..3 {
        for b in 0..3 {
            mv[a] += m_sw[a][b] * v[b];
        }
    }
    let var_indep = (v[0] * mv[0] + v[1] * mv[1] + v[2] * mv[2]) * sigma_r2;
    let du = corridor_len / n_samples as f64;
    let vif = kernel_vif(du).max(empirical_vif(&res_a).max(empirical_vif(&res_b)));
    let sigma_px = (var_indep.max(0.0) * vif + SIGMA_FLOOR_PX * SIGMA_FLOOR_PX).sqrt();

    let u0 = (c0[0] - o[0]) * t[0] + (c0[1] - o[1]) * t[1];
    let u1 = (c1[0] - o[0]) * t[0] + (c1[1] - o[1]) * t[1];
    let um = 0.5 * (u0 + u1);
    let dm = 0.5 * (da + db);
    let edge_a = [
        [o[0] + u0 * t[0] + da * n[0], o[1] + u0 * t[1] + da * n[1]],
        [o[0] + u1 * t[0] + da * n[0], o[1] + u1 * t[1] + da * n[1]],
    ];
    let edge_b = [
        [o[0] + u0 * t[0] + db * n[0], o[1] + u0 * t[1] + db * n[1]],
        [o[0] + u1 * t[0] + db * n[0], o[1] + u1 * t[1] + db * n[1]],
    ];
    let midpoint = [o[0] + um * t[0] + dm * n[0], o[1] + um * t[1] + dm * n[1]];
    let contrast_a = median_f64(&mut con_a);
    let contrast_b = median_f64(&mut con_b);
    let sep = (db - da).abs();
    let seed_sep = (seed_db - seed_da).abs();
    let da_err = (da - seed_da).abs();
    let db_err = (db - seed_db).abs();
    let sep_err = (sep - seed_sep).abs();
    let cov = (inliers_a.min(inliers_b) as f64) / valid_t.max(1) as f64;
    let prox = 1.0
        / (1.0
            + (da_err / search_px.max(1.0)).powi(2)
            + (db_err / search_px.max(1.0)).powi(2)
            + 0.5 * (sep_err / search_px.max(1.0)).powi(2));
    let quality = (contrast_a * contrast_b).sqrt() * cov / (1.0 + (rms_px / 0.35).powi(2)) * prox;
    let pol = if sa * sb < 0 { EdgePolarity::Opposite } else { EdgePolarity::Same };
    Some((
        EdgePairFit {
            separation_px: sep,
            sigma_px,
            angle_rad: t[1].atan2(t[0]),
            normal: n,
            edge_a,
            edge_b,
            midpoint,
            contrast_a,
            contrast_b,
            inliers_a,
            inliers_b,
            rms_px,
            polarity: pol,
        },
        quality,
    ))
}

fn fit_single_edge_irls(
    peaks: &[Peak],
    sign: i8,
    p0: [f64; 2],
    p1: [f64; 2],
    n0: [f64; 2],
    corridor_len: f64,
    n_samples: usize,
    valid_t: usize,
) -> Option<SingleLineFit> {
    let cands: Vec<Peak> = peaks.iter().copied().filter(|p| p.sign == sign).collect();
    let min_inliers = (valid_t / 4).max(6);
    if cands.len() < min_inliers {
        return None;
    }
    let o = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let t0 = {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let l = dx.hypot(dy).max(1e-9);
        [dx / l, dy / l]
    };
    let mut rng = Rng::new(0x51A6_1E17 ^ ((sign as u64).wrapping_mul(73)));
    let mut best_prop: Option<([f64; 2], f64, f64)> = None;
    let mut eval_n = |n_try: [f64; 2]| {
        let mut ds: Vec<f64> = cands.iter().map(|p| (p.p[0] - o[0]) * n_try[0] + (p.p[1] - o[1]) * n_try[1]).collect();
        let d_med = median_f64(&mut ds);
        let mut tries = vec![d_med];
        for step in [0, cands.len() / 3, (2 * cands.len()) / 3] {
            let p = cands[step];
            tries.push((p.p[0] - o[0]) * n_try[0] + (p.p[1] - o[1]) * n_try[1]);
        }
        for dt in tries {
            let mut per_t = vec![0.0f64; n_samples];
            for p in &cands {
                let r = ((p.p[0] - o[0]) * n_try[0] + (p.p[1] - o[1]) * n_try[1] - dt).abs();
                if r < 1.25 {
                    let w = p.contrast * (1.0 - (r / 1.25).powi(2));
                    if w > per_t[p.transect] {
                        per_t[p.transect] = w;
                    }
                }
            }
            let sc: f64 = per_t.iter().sum();
            if best_prop.map_or(true, |b| sc > b.2) {
                best_prop = Some((n_try, dt, sc));
            }
        }
    };
    eval_n(n0);
    for _ in 0..40 {
        let i = ((rng.next_f64() * cands.len() as f64) as usize).min(cands.len() - 1);
        let j = ((rng.next_f64() * cands.len() as f64) as usize).min(cands.len() - 1);
        let dx = cands[j].p[0] - cands[i].p[0];
        let dy = cands[j].p[1] - cands[i].p[1];
        let l = dx.hypot(dy);
        if l < corridor_len * 0.2 {
            continue;
        }
        let mut n_try = [-dy / l, dx / l];
        if n_try[0] * n0[0] + n_try[1] * n0[1] < 0.0 {
            n_try = [-n_try[0], -n_try[1]];
        }
        if n_try[0] * n0[0] + n_try[1] * n0[1] < 0.75 {
            continue;
        }
        eval_n(n_try);
    }

    let (mut n, mut d, _) = best_prop?;
    let mut sel = associate_per_transect(peaks, sign, n, o, d, 2.2, n_samples);
    if sel.len() < min_inliers {
        return None;
    }
    let mut med_cv: Vec<f64> = sel.iter().map(|p| p.contrast).collect();
    let med_c = median_f64(&mut med_cv).max(1.0);
    let mut wt = vec![1.0f64; sel.len()];
    let mut mu_rel = [0.0, 0.0];

    for iter in 0..14 {
        if iter == 4 {
            sel = associate_per_transect(peaks, sign, n, o, d, 1.8, n_samples);
            if sel.len() < min_inliers {
                return None;
            }
            wt.resize(sel.len(), 1.0);
        }
        let mut abs_r: Vec<f64> = sel.iter().map(|p| ((p.p[0] - o[0]) * n[0] + (p.p[1] - o[1]) * n[1] - d).abs()).collect();
        let mad = (1.4826 * median_f64(&mut abs_r)).clamp(0.04, 1.2);
        let use_tukey = iter >= 5;
        let kh = (1.345 * mad).max(0.2);
        let ct = (4.685 * mad).max(0.45);
        for (i, p) in sel.iter().enumerate() {
            let r = ((p.p[0] - o[0]) * n[0] + (p.p[1] - o[1]) * n[1] - d).abs();
            let cw = (p.contrast / med_c).clamp(0.35, 1.8);
            let rw = if use_tukey {
                let u = r / ct;
                if u < 1.0 { (1.0 - u * u).powi(2) } else { 0.0 }
            } else if r > 2.5 {
                0.0
            } else if r <= kh {
                1.0
            } else {
                kh / r
            };
            wt[i] = rw * cw;
        }
        let sw: f64 = wt.iter().sum();
        if !(sw > 1e-9) {
            return None;
        }
        mu_rel = [0.0, 0.0];
        for (p, &w) in sel.iter().zip(&wt) {
            mu_rel[0] += w * (p.p[0] - o[0]);
            mu_rel[1] += w * (p.p[1] - o[1]);
        }
        mu_rel[0] /= sw;
        mu_rel[1] /= sw;
        let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
        for (p, &w) in sel.iter().zip(&wt) {
            if w > 0.0 {
                let dx = (p.p[0] - o[0]) - mu_rel[0];
                let dy = (p.p[1] - o[1]) - mu_rel[1];
                cxx += w * dx * dx;
                cxy += w * dx * dy;
                cyy += w * dy * dy;
            }
        }
        let phi = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let mut nn = [-phi.sin(), phi.cos()];
        if nn[0] * n[0] + nn[1] * n[1] < 0.0 {
            nn = [-nn[0], -nn[1]];
        }
        n = nn;
        d = n[0] * mu_rel[0] + n[1] * mu_rel[1];
    }

    let inliers = wt.iter().filter(|&&w| w > 1e-6).count();
    if inliers < min_inliers {
        return None;
    }
    let mu = [o[0] + mu_rel[0], o[1] + mu_rel[1]];
    let mut t = [-n[1], n[0]];
    if t[0] * t0[0] + t[1] * t0[1] < 0.0 {
        t = [-t[0], -t[1]];
    }
    let mut h00 = 0.0;
    let mut h11 = 0.0;
    let mut m00 = 0.0;
    let mut m01 = 0.0;
    let mut m11 = 0.0;
    let mut rss_w = 0.0;
    let mut res_t = Vec::with_capacity(inliers);
    let mut cons = Vec::with_capacity(inliers);
    for (p, &w) in sel.iter().zip(&wt) {
        if w <= 1e-6 {
            continue;
        }
        let dx = p.p[0] - mu[0];
        let dy = p.p[1] - mu[1];
        let u = dx * t[0] + dy * t[1];
        let r = dx * n[0] + dy * n[1];
        rss_w += w * r * r;
        h00 += w;
        h11 += w * u * u;
        m00 += w * w;
        m01 += -w * w * u;
        m11 += w * w * u * u;
        res_t.push((p.transect, r));
        cons.push(p.contrast);
    }
    if !(h00 > 1e-9 && h11 > 1e-6) {
        return None;
    }
    let rms_px = (rss_w / h00).sqrt();
    let sigma_r2 = (rss_w / h00) * (inliers as f64 / (inliers as f64 - 2.0).max(1.0));
    let du = corridor_len / n_samples as f64;
    let vif = kernel_vif(du).max(empirical_vif(&res_t));
    let scale = sigma_r2 * vif;
    let var_d = (m00 / (h00 * h00)) * scale + SIGMA_FLOOR_PX * SIGMA_FLOOR_PX;
    let cov_da = (m01 / (h00 * h11)) * scale;
    let ang_floor = SIGMA_FLOOR_PX / corridor_len.max(1.0);
    let var_a = (m11 / (h11 * h11)) * scale + ang_floor * ang_floor;
    Some(SingleLineFit {
        n,
        t,
        mu,
        d: n[0] * mu[0] + n[1] * mu[1],
        rms_px,
        contrast: median_f64(&mut cons),
        inliers,
        cov: [var_d, cov_da, var_a],
    })
}

fn orient_query(query: &EdgePairQuery) -> Result<([f64; 2], [f64; 2], [f64; 2], [f64; 2], [f64; 2], [f64; 2], [f64; 2], f64, f64, f64), String> {
    if !(query.search_px > 0.5 && query.search_px.is_finite()) {
        return Err("search_px must be a finite value > 0.5".into());
    }
    let a0 = query.a0;
    let a1 = query.a1;
    let mut b0 = query.b0;
    let mut b1 = query.b1;
    let da_vec = [a1[0] - a0[0], a1[1] - a0[1]];
    let db_vec = [b1[0] - b0[0], b1[1] - b0[1]];
    if da_vec[0] * db_vec[0] + da_vec[1] * db_vec[1] < 0.0 {
        std::mem::swap(&mut b0, &mut b1);
    }
    let c0 = [0.5 * (a0[0] + b0[0]), 0.5 * (a0[1] + b0[1])];
    let c1 = [0.5 * (a1[0] + b1[0]), 0.5 * (a1[1] + b1[1])];
    let dv = [c1[0] - c0[0], c1[1] - c0[1]];
    let len = dv[0].hypot(dv[1]);
    if !(len >= 4.0) {
        return Err("edge-pair corridor must be at least 4 px long".into());
    }
    let t0 = [dv[0] / len, dv[1] / len];
    let o = [0.5 * (c0[0] + c1[0]), 0.5 * (c0[1] + c1[1])];
    let a_mid = [0.5 * (a0[0] + a1[0]), 0.5 * (a0[1] + a1[1])];
    let b_mid = [0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1])];
    let mut n0 = [-t0[1], t0[0]];
    if (b_mid[0] - a_mid[0]) * n0[0] + (b_mid[1] - a_mid[1]) * n0[1] < 0.0 {
        n0 = [-n0[0], -n0[1]];
    }
    let seed_da = (a_mid[0] - o[0]) * n0[0] + (a_mid[1] - o[1]) * n0[1];
    let seed_db = (b_mid[0] - o[0]) * n0[0] + (b_mid[1] - o[1]) * n0[1];
    if seed_db - seed_da < 1.5 {
        return Err("seed edge separation must be at least 1.5 px".into());
    }
    Ok((a0, a1, b0, b1, c0, c1, o, len, seed_da, seed_db))
}

fn sign_pairs(pol: EdgePolarity) -> &'static [(i8, i8)] {
    match pol {
        EdgePolarity::Opposite => &[(1, -1), (-1, 1)],
        EdgePolarity::Same => &[(1, 1), (-1, -1)],
        EdgePolarity::Auto => &[(1, -1), (-1, 1), (1, 1), (-1, -1)],
    }
}

pub fn fit_edge_pair(img: &Img, query: &EdgePairQuery) -> Result<EdgePairFit, String> {
    let (a0, a1, b0, b1, c0, c1, o, len, seed_da, seed_db) = orient_query(query)?;
    let n_samples = if query.samples == 0 {
        let span = len.min((img.w as f64).hypot(img.h as f64));
        (span.round() as usize).clamp(64, 2048)
    } else {
        query.samples.max(8)
    };
    let t0 = [(c1[0] - c0[0]) / len, (c1[1] - c0[1]) / len];
    let a_mid = [0.5 * (a0[0] + a1[0]), 0.5 * (a0[1] + a1[1])];
    let b_mid = [0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1])];
    let mut n0 = [-t0[1], t0[0]];
    if (b_mid[0] - a_mid[0]) * n0[0] + (b_mid[1] - a_mid[1]) * n0[1] < 0.0 {
        n0 = [-n0[0], -n0[1]];
    }
    let (peaks_a, valid_a) = scan_edge_peaks(img, a0, a1, n0, query.search_px, n_samples);
    let (peaks_b, valid_b) = scan_edge_peaks(img, b0, b1, n0, query.search_px, n_samples);
    let valid_t = valid_a.min(valid_b);
    if valid_t < 8 {
        return Err("insufficient in-bounds transects along edge-pair corridor".into());
    }
    let mut best: Option<(EdgePairFit, f64, i8, i8)> = None;
    for &(sa, sb) in sign_pairs(query.polarity) {
        if let Some((mut fit, sc)) = fit_parallel_for_signs(
            &peaks_a,
            &peaks_b,
            sa,
            sb,
            o,
            t0,
            n0,
            seed_da,
            seed_db,
            c0,
            c1,
            len,
            n_samples,
            valid_t,
            query.search_px,
        ) {
            if best.map_or(true, |b| sc > b.1) {
                let Some(floor) = edge_support_sigma(img, fit.edge_a, fit.edge_b, fit.normal, sa, sb) else { continue };
                fit.sigma_px = fit.sigma_px.max(floor);
                best = Some((fit, sc, sa, sb));
            }
        }
    }
    let (fit1, _, sa, sb) = best.ok_or_else(|| "could not fit coherent parallel edge pair".to_string())?;
    let refine_search = (query.search_px * 0.5).clamp(2.0, 4.0).min(query.search_px);
    let (pa2, va2) = scan_edge_peaks(img, fit1.edge_a[0], fit1.edge_a[1], fit1.normal, refine_search, n_samples);
    let (pb2, vb2) = scan_edge_peaks(img, fit1.edge_b[0], fit1.edge_b[1], fit1.normal, refine_search, n_samples);
    let vt2 = va2.min(vb2);
    if vt2 >= 8 {
        let t1 = [fit1.angle_rad.cos(), fit1.angle_rad.sin()];
        let c0_2 = [0.5 * (fit1.edge_a[0][0] + fit1.edge_b[0][0]), 0.5 * (fit1.edge_a[0][1] + fit1.edge_b[0][1])];
        let c1_2 = [0.5 * (fit1.edge_a[1][0] + fit1.edge_b[1][0]), 0.5 * (fit1.edge_a[1][1] + fit1.edge_b[1][1])];
        let o2 = fit1.midpoint;
        let len2 = (c1_2[0] - c0_2[0]).hypot(c1_2[1] - c0_2[1]).max(1.0);
        let half_sep = 0.5 * fit1.separation_px;
        if let Some((mut fit2, _)) = fit_parallel_for_signs(
            &pa2,
            &pb2,
            sa,
            sb,
            o2,
            t1,
            fit1.normal,
            -half_sep,
            half_sep,
            c0_2,
            c1_2,
            len2,
            n_samples,
            vt2,
            refine_search,
        ) {
            if let Some(floor) = edge_support_sigma(img, fit2.edge_a, fit2.edge_b, fit2.normal, sa, sb) {
                fit2.sigma_px = fit2.sigma_px.max(floor);
                return Ok(fit2);
            }
        }
    }
    Ok(fit1)
}

pub fn edge_pair_from_bar(
    img: &Img,
    p0: [f64; 2],
    p1: [f64; 2],
    along_px: f64,
    search_px: f64,
    polarity: EdgePolarity,
) -> Result<EdgePairFit, String> {
    let query = EdgePairQuery::from_bar(p0, p1, along_px, search_px, 0, polarity);
    fit_edge_pair(img, &query)
}

fn intersect_line_with_axis_row(line_n: [f64; 2], line_d: f64, row_origin: [f64; 2], row_dir: [f64; 2]) -> Option<[f64; 2]> {
    let denom = line_n[0] * row_dir[0] + line_n[1] * row_dir[1];
    if denom.abs() < 1e-6 {
        return None;
    }
    let s = (line_d - (line_n[0] * row_origin[0] + line_n[1] * row_origin[1])) / denom;
    Some([row_origin[0] + s * row_dir[0], row_origin[1] + s * row_dir[1]])
}

pub fn measure_cylinder_limbs(
    img: &Img,
    top_left: [f64; 2],
    top_right: [f64; 2],
    bot_left: [f64; 2],
    bot_right: [f64; 2],
    search_px: f64,
) -> Result<CylinderLimbObservation, String> {
    if !(search_px > 0.5 && search_px.is_finite()) {
        return Err("search_px must be a finite value > 0.5".into());
    }
    let top_mid = [0.5 * (top_left[0] + top_right[0]), 0.5 * (top_left[1] + top_right[1])];
    let bot_mid = [0.5 * (bot_left[0] + bot_right[0]), 0.5 * (bot_left[1] + bot_right[1])];
    let ax_dx = bot_mid[0] - top_mid[0];
    let ax_dy = bot_mid[1] - top_mid[1];
    let axis_len = ax_dx.hypot(ax_dy);
    if !(axis_len >= 8.0) {
        return Err("cylinder limb corridor must be at least 8 px tall".into());
    }
    let t_down = [ax_dx / axis_len, ax_dy / axis_len];
    let mut n_right = [-t_down[1], t_down[0]];
    let w_seed_vec = [0.5 * (top_right[0] + bot_right[0]) - 0.5 * (top_left[0] + bot_left[0]), 0.5 * (top_right[1] + bot_right[1]) - 0.5 * (top_left[1] + bot_left[1])];
    if w_seed_vec[0] * n_right[0] + w_seed_vec[1] * n_right[1] < 0.0 {
        n_right = [-n_right[0], -n_right[1]];
    }
    let samples = (axis_len.round() as usize).clamp(64, 256);

    let limb_normal = |p0: [f64; 2], p1: [f64; 2]| -> [f64; 2] {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let l = dx.hypot(dy).max(1e-9);
        let mut n = [-dy / l, dx / l];
        if n[0] * n_right[0] + n[1] * n_right[1] < 0.0 {
            n = [-n[0], -n[1]];
        }
        n
    };

    let nl0 = limb_normal(top_left, bot_left);
    let nr0 = limb_normal(top_right, bot_right);
    let (peaks_l, vl) = scan_edge_peaks(img, top_left, bot_left, nl0, search_px, samples);
    let (peaks_r, vr) = scan_edge_peaks(img, top_right, bot_right, nr0, search_px, samples);
    let valid_t = vl.min(vr);
    if valid_t < 8 {
        return Err("insufficient in-bounds transects along cylinder limbs".into());
    }

    let mut best_pair: Option<(SingleLineFit, SingleLineFit, f64, i8, i8)> = None;
    for &(sl, sr) in sign_pairs(EdgePolarity::Auto) {
        let Some(fl) = fit_single_edge_irls(&peaks_l, sl, top_left, bot_left, nl0, axis_len, samples, valid_t) else {
            continue;
        };
        let Some(fr) = fit_single_edge_irls(&peaks_r, sr, top_right, bot_right, nr0, axis_len, samples, valid_t) else {
            continue;
        };
        let mid_c = [0.5 * (top_mid[0] + bot_mid[0]), 0.5 * (top_mid[1] + bot_mid[1])];
        let (Some(ml), Some(mr)) = (
            intersect_line_with_axis_row(fl.n, fl.d, mid_c, n_right),
            intersect_line_with_axis_row(fr.n, fr.d, mid_c, n_right),
        ) else {
            continue;
        };
        let w_mid = (mr[0] - ml[0]) * n_right[0] + (mr[1] - ml[1]) * n_right[1];
        if w_mid < 2.0 {
            continue;
        }
        let rms = (0.5 * (fl.rms_px * fl.rms_px + fr.rms_px * fr.rms_px)).sqrt();
        let cov = (fl.inliers.min(fr.inliers) as f64) / valid_t.max(1) as f64;
        let opp_bonus = if sl * sr < 0 { 1.05 } else { 1.0 };
        let sc = (fl.contrast * fr.contrast).sqrt() * cov / (1.0 + (rms / 0.35).powi(2)) * opp_bonus;
        if best_pair.map_or(true, |b| sc > b.2) {
            best_pair = Some((fl, fr, sc, sl, sr));
        }
    }
    let (mut fl, mut fr, _, sl, sr) = best_pair.ok_or_else(|| "could not fit left and right cylinder limb edges".to_string())?;

    let refine_search = (search_px * 0.5).clamp(2.0, 4.0).min(search_px);
    if let (Some(tl1), Some(bl1), Some(tr1), Some(br1)) = (
        intersect_line_with_axis_row(fl.n, fl.d, top_mid, n_right),
        intersect_line_with_axis_row(fl.n, fl.d, bot_mid, n_right),
        intersect_line_with_axis_row(fr.n, fr.d, top_mid, n_right),
        intersect_line_with_axis_row(fr.n, fr.d, bot_mid, n_right),
    ) {
        let (pl2, vl2) = scan_edge_peaks(img, tl1, bl1, fl.n, refine_search, samples);
        let (pr2, vr2) = scan_edge_peaks(img, tr1, br1, fr.n, refine_search, samples);
        let vt2 = vl2.min(vr2);
        if vt2 >= 8 {
            if let (Some(fl2), Some(fr2)) = (
                fit_single_edge_irls(&pl2, sl, tl1, bl1, fl.n, axis_len, samples, vt2),
                fit_single_edge_irls(&pr2, sr, tr1, br1, fr.n, axis_len, samples, vt2),
            ) {
                fl = fl2;
                fr = fr2;
            }
        }
    }

    let mid_seed = [0.5 * (top_mid[0] + bot_mid[0]), 0.5 * (top_mid[1] + bot_mid[1])];
    let tl = intersect_line_with_axis_row(fl.n, fl.d, top_mid, n_right).ok_or("left limb degenerate at top")?;
    let bl = intersect_line_with_axis_row(fl.n, fl.d, bot_mid, n_right).ok_or("left limb degenerate at bottom")?;
    let tr = intersect_line_with_axis_row(fr.n, fr.d, top_mid, n_right).ok_or("right limb degenerate at top")?;
    let br = intersect_line_with_axis_row(fr.n, fr.d, bot_mid, n_right).ok_or("right limb degenerate at bottom")?;
    let ml = intersect_line_with_axis_row(fl.n, fl.d, mid_seed, n_right).ok_or("left limb degenerate at mid")?;
    let mr = intersect_line_with_axis_row(fr.n, fr.d, mid_seed, n_right).ok_or("right limb degenerate at mid")?;

    let top_width_px = (tr[0] - tl[0]) * n_right[0] + (tr[1] - tl[1]) * n_right[1];
    let mid_width_px = (mr[0] - ml[0]) * n_right[0] + (mr[1] - ml[1]) * n_right[1];
    let bot_width_px = (br[0] - bl[0]) * n_right[0] + (br[1] - bl[1]) * n_right[1];
    if !(top_width_px > 1.0 && mid_width_px > 1.0 && bot_width_px > 1.0) {
        return Err("fitted cylinder limbs crossed or collapsed".into());
    }
    let floor = edge_support_sigma(img, [tl, bl], [tr, br], n_right, sl, sr)
        .ok_or("insufficient shared support for cylinder limbs")?;
    let midpoint = [0.5 * (ml[0] + mr[0]), 0.5 * (ml[1] + mr[1])];
    let taper_px_per_px = (bot_width_px - top_width_px) / axis_len;
    let sec_l = (fl.n[0] * n_right[0] + fl.n[1] * n_right[1]).abs().max(0.2);
    let sec_r = (fr.n[0] * n_right[0] + fr.n[1] * n_right[1]).abs().max(0.2);
    let u_ml = (ml[0] - fl.mu[0]) * fl.t[0] + (ml[1] - fl.mu[1]) * fl.t[1];
    let u_mr = (mr[0] - fr.mu[0]) * fr.t[0] + (mr[1] - fr.mu[1]) * fr.t[1];
    let var_l = quad_cov2([1.0, -u_ml], fl.cov) / (sec_l * sec_l);
    let var_r = quad_cov2([1.0, -u_mr], fr.cov) / (sec_r * sec_r);
    let sigma_px = (var_l.max(0.0) + var_r.max(0.0)).sqrt().max(floor);
    let taper_sigma = ((fl.cov[2] / sec_l.powi(4)) + (fr.cov[2] / sec_r.powi(4))).max(0.0).sqrt();

    let pol = if sl * sr < 0 { EdgePolarity::Opposite } else { EdgePolarity::Same };
    let par_query = EdgePairQuery::from_segments(tl, bl, tr, br, refine_search, samples, pol);
    let parallel_fit = fit_edge_pair(img, &par_query).unwrap_or(EdgePairFit {
        separation_px: mid_width_px,
        sigma_px,
        angle_rad: t_down[1].atan2(t_down[0]),
        normal: n_right,
        edge_a: [tl, bl],
        edge_b: [tr, br],
        midpoint,
        contrast_a: fl.contrast,
        contrast_b: fr.contrast,
        inliers_a: fl.inliers,
        inliers_b: fr.inliers,
        rms_px: (0.5 * (fl.rms_px * fl.rms_px + fr.rms_px * fr.rms_px)).sqrt(),
        polarity: pol,
    });
    let rms_px = ((fl.inliers as f64 * fl.rms_px * fl.rms_px + fr.inliers as f64 * fr.rms_px * fr.rms_px)
        / (fl.inliers + fr.inliers).max(1) as f64)
        .sqrt();

    Ok(CylinderLimbObservation {
        left_edge: [tl, bl],
        right_edge: [tr, br],
        top_width_px,
        mid_width_px,
        bot_width_px,
        sigma_px,
        taper_px_per_px,
        taper_sigma,
        axis_length_px: axis_len,
        midpoint,
        contrast_left: fl.contrast,
        contrast_right: fr.contrast,
        inliers_left: fl.inliers,
        inliers_right: fr.inliers,
        rms_px,
        polarity: pol,
        parallel_fit,
        cov_left: fl.cov,
        cov_right: fr.cov,
        mu_left: fl.mu,
        mu_right: fr.mu,
        n_left: fl.n,
        n_right: fr.n,
    })
}

fn line_from_segment(seg: [[f64; 2]; 2], inside: [f64; 2]) -> Option<[f64; 3]> {
    let dx = seg[1][0] - seg[0][0];
    let dy = seg[1][1] - seg[0][1];
    let l = dx.hypot(dy);
    if !(l > 1e-9) {
        return None;
    }
    let mut a = -dy / l;
    let mut b = dx / l;
    let mut c = -(a * seg[0][0] + b * seg[0][1]);
    if a * inside[0] + b * inside[1] + c < 0.0 {
        a = -a;
        b = -b;
        c = -c;
    }
    Some([a, b, c])
}

fn plane_normal_cam(line: [f64; 3], f: f64, cx: f64, cy: f64) -> V3 {
    unit(&[f * line[0], f * line[1], line[0] * cx + line[1] * cy + line[2]])
}

fn limbs_sin_theta_and_tilt(
    left: [[f64; 2]; 2],
    right: [[f64; 2]; 2],
    f_px: f64,
    cx: f64,
    cy: f64,
) -> Option<(f64, f64)> {
    let top_mid = [0.5 * (left[0][0] + right[0][0]), 0.5 * (left[0][1] + right[0][1])];
    let bot_mid = [0.5 * (left[1][0] + right[1][0]), 0.5 * (left[1][1] + right[1][1])];
    let mid = [0.5 * (top_mid[0] + bot_mid[0]), 0.5 * (top_mid[1] + bot_mid[1])];
    let l_l = line_from_segment(left, mid)?;
    let l_r = line_from_segment(right, mid)?;
    let n_l = plane_normal_cam(l_l, f_px, cx, cy);
    let n_r = plane_normal_cam(l_r, f_px, cx, cy);
    let sum_n = [n_l[0] + n_r[0], n_l[1] + n_r[1], n_l[2] + n_r[2]];
    let diff_n = [n_l[0] - n_r[0], n_l[1] - n_r[1], n_l[2] - n_r[2]];
    let half_angle = norm(&sum_n).atan2(norm(&diff_n));
    let sin_th = half_angle.sin();
    if !(sin_th > 1e-12 && sin_th < 1.0 - 1e-9) {
        return None;
    }
    let mut axis = unit(&cross(&n_l, &n_r));
    let r_top = unit(&[(top_mid[0] - cx) / f_px, (top_mid[1] - cy) / f_px, 1.0]);
    let r_bot = unit(&[(bot_mid[0] - cx) / f_px, (bot_mid[1] - cy) / f_px, 1.0]);
    let c_obs = cross(&r_bot, &r_top);
    let c_ax = cross(&r_bot, &axis);
    if dot(&c_obs, &c_ax) < 0.0 {
        axis = [-axis[0], -axis[1], -axis[2]];
    }
    let tilt_deg = axis[2].clamp(-1.0, 1.0).asin() * RAD;
    Some((sin_th, tilt_deg))
}

fn perturb_segment(seg: [[f64; 2]; 2], mu: [f64; 2], n: [f64; 2], dd: f64, da: f64) -> [[f64; 2]; 2] {
    let dx = seg[1][0] - seg[0][0];
    let dy = seg[1][1] - seg[0][1];
    let l = dx.hypot(dy).max(1e-9);
    let t = [dx / l, dy / l];
    let (s, c) = da.sin_cos();
    let t2 = [c * t[0] - s * n[0], c * t[1] - s * n[1]];
    let mu2 = [mu[0] + dd * n[0], mu[1] + dd * n[1]];
    let u0 = (seg[0][0] - mu[0]) * t[0] + (seg[0][1] - mu[1]) * t[1];
    let u1 = (seg[1][0] - mu[0]) * t[0] + (seg[1][1] - mu[1]) * t[1];
    [
        [mu2[0] + u0 * t2[0], mu2[1] + u0 * t2[1]],
        [mu2[0] + u1 * t2[0], mu2[1] + u1 * t2[1]],
    ]
}

fn quad_cov2(g: [f64; 2], cov: [f64; 3]) -> f64 {
    g[0] * g[0] * cov[0] + 2.0 * g[0] * g[1] * cov[1] + g[1] * g[1] * cov[2]
}

fn finish_cylinder_fit(
    sin_th: f64,
    sigma_sin_th: f64,
    sep_px: f64,
    sep_sigma_px: f64,
    tilt_deg: f64,
    tilt_sigma_deg: f64,
    rms_px: f64,
    constraint: CylinderConstraint,
) -> Result<CylinderLimbFit, String> {
    if !(sin_th > 1e-12 && sin_th < 1.0 - 1e-9) {
        return Err("cylinder angular half-width out of valid range".into());
    }
    let half_angle_rad = sin_th.asin();
    let limb_sys_px = (0.35 / sep_px.max(4.0)).min(0.035);
    let eff_sep_sigma = sep_sigma_px.hypot(limb_sys_px);
    let eff_sigma_sin = sigma_sin_th.hypot(sin_th * limb_sys_px / sep_px.max(1.0));
    match constraint {
        CylinderConstraint::KnownRange { range_m, range_sigma_m } => {
            if !(range_m > 0.0 && range_m.is_finite()) {
                return Err("range_m must be positive and finite".into());
            }
            let r_sig = range_sigma_m.max(0.0);
            let diameter_m = 2.0 * range_m * sin_th;
            let d_from_ang = 2.0 * range_m * eff_sigma_sin;
            let d_from_rng = 2.0 * sin_th * r_sig;
            let diameter_sigma_m = d_from_ang.hypot(d_from_rng);
            Ok(CylinderLimbFit {
                diameter_m,
                diameter_sigma_m,
                range_m,
                range_sigma_m: r_sig,
                half_angle_rad,
                separation_px: sep_px,
                separation_sigma_px: eff_sep_sigma,
                tilt_deg,
                tilt_sigma_deg,
                rms_px,
            })
        }
        CylinderConstraint::KnownDiameter { diameter_m, diameter_sigma_m } => {
            if !(diameter_m > 0.0 && diameter_m.is_finite()) {
                return Err("diameter_m must be positive and finite".into());
            }
            let d_sig = diameter_sigma_m.max(0.0);
            let range_m = 0.5 * diameter_m / sin_th;
            let r_from_ang = 0.5 * diameter_m * eff_sigma_sin / (sin_th * sin_th);
            let r_from_diam = 0.5 * d_sig / sin_th;
            let range_sigma_m = r_from_ang.hypot(r_from_diam);
            Ok(CylinderLimbFit {
                diameter_m,
                diameter_sigma_m: d_sig,
                range_m,
                range_sigma_m,
                half_angle_rad,
                separation_px: sep_px,
                separation_sigma_px: eff_sep_sigma,
                tilt_deg,
                tilt_sigma_deg,
                rms_px,
            })
        }
    }
}

pub fn solve_vertical_cylinder_limbs(
    obs: &CylinderLimbObservation,
    f_px: f64,
    principal: Option<[f64; 2]>,
    constraint: CylinderConstraint,
) -> Result<CylinderLimbFit, String> {
    if !(f_px > 1.0 && f_px.is_finite()) {
        return Err("f_px must be finite and > 1.0".into());
    }
    let pp = principal.unwrap_or(obs.midpoint);
    let (sin_th, tilt_deg) = limbs_sin_theta_and_tilt(obs.left_edge, obs.right_edge, f_px, pp[0], pp[1])
        .ok_or_else(|| "degenerate cylinder limb geometry".to_string())?;
    let eps_d = 1e-4;
    let eps_a = 1e-6;
    let eval_lr = |l: [[f64; 2]; 2], r: [[f64; 2]; 2]| -> (f64, f64) {
        limbs_sin_theta_and_tilt(l, r, f_px, pp[0], pp[1]).unwrap_or((sin_th, tilt_deg))
    };
    let (sp, tp) = eval_lr(perturb_segment(obs.left_edge, obs.mu_left, obs.n_left, eps_d, 0.0), obs.right_edge);
    let (sm, tm) = eval_lr(perturb_segment(obs.left_edge, obs.mu_left, obs.n_left, -eps_d, 0.0), obs.right_edge);
    let dsl_d = (sp - sm) / (2.0 * eps_d);
    let dtl_d = (tp - tm) / (2.0 * eps_d);

    let (sp, tp) = eval_lr(perturb_segment(obs.left_edge, obs.mu_left, obs.n_left, 0.0, eps_a), obs.right_edge);
    let (sm, tm) = eval_lr(perturb_segment(obs.left_edge, obs.mu_left, obs.n_left, 0.0, -eps_a), obs.right_edge);
    let dsl_a = (sp - sm) / (2.0 * eps_a);
    let dtl_a = (tp - tm) / (2.0 * eps_a);

    let (sp, tp) = eval_lr(obs.left_edge, perturb_segment(obs.right_edge, obs.mu_right, obs.n_right, eps_d, 0.0));
    let (sm, tm) = eval_lr(obs.left_edge, perturb_segment(obs.right_edge, obs.mu_right, obs.n_right, -eps_d, 0.0));
    let dsr_d = (sp - sm) / (2.0 * eps_d);
    let dtr_d = (tp - tm) / (2.0 * eps_d);

    let (sp, tp) = eval_lr(obs.left_edge, perturb_segment(obs.right_edge, obs.mu_right, obs.n_right, 0.0, eps_a));
    let (sm, tm) = eval_lr(obs.left_edge, perturb_segment(obs.right_edge, obs.mu_right, obs.n_right, 0.0, -eps_a));
    let dsr_a = (sp - sm) / (2.0 * eps_a);
    let dtr_a = (tp - tm) / (2.0 * eps_a);

    let var_sin = (quad_cov2([dsl_d, dsl_a], obs.cov_left) + quad_cov2([dsr_d, dsr_a], obs.cov_right)).max(0.0);
    let var_tilt = (quad_cov2([dtl_d, dtl_a], obs.cov_left) + quad_cov2([dtr_d, dtr_a], obs.cov_right)).max(0.0);
    finish_cylinder_fit(
        sin_th,
        var_sin.sqrt(),
        obs.mid_width_px,
        obs.sigma_px,
        tilt_deg,
        var_tilt.sqrt(),
        obs.rms_px,
        constraint,
    )
}

pub fn solve_vertical_cylinder_from_edge_pair(
    fit: &EdgePairFit,
    f_px: f64,
    principal: Option<[f64; 2]>,
    constraint: CylinderConstraint,
) -> Result<CylinderLimbFit, String> {
    if !(f_px > 1.0 && f_px.is_finite()) {
        return Err("f_px must be finite and > 1.0".into());
    }
    let pp = principal.unwrap_or(fit.midpoint);
    let (sin_th, tilt_deg) = limbs_sin_theta_and_tilt(fit.edge_a, fit.edge_b, f_px, pp[0], pp[1])
        .ok_or_else(|| "degenerate parallel edge-pair geometry".to_string())?;
    let eps = 1e-4;
    let shift = |seg: [[f64; 2]; 2], s: f64| -> [[f64; 2]; 2] {
        [
            [seg[0][0] + s * fit.normal[0], seg[0][1] + s * fit.normal[1]],
            [seg[1][0] + s * fit.normal[0], seg[1][1] + s * fit.normal[1]],
        ]
    };
    let sp = limbs_sin_theta_and_tilt(shift(fit.edge_a, -0.5 * eps), shift(fit.edge_b, 0.5 * eps), f_px, pp[0], pp[1])
        .map_or(sin_th, |x| x.0);
    let sm = limbs_sin_theta_and_tilt(shift(fit.edge_a, 0.5 * eps), shift(fit.edge_b, -0.5 * eps), f_px, pp[0], pp[1])
        .map_or(sin_th, |x| x.0);
    let dsin_dsep = (sp - sm) / (2.0 * eps);
    let sigma_sin = dsin_dsep.abs() * fit.sigma_px;
    finish_cylinder_fit(
        sin_th,
        sigma_sin,
        fit.separation_px,
        fit.sigma_px,
        tilt_deg,
        0.0,
        fit.rms_px,
        constraint,
    )
}

fn horizontal_sin_theta_from_rays(cam: &Camera, pa: V2, pb: V2) -> Option<f64> {
    let ra = cam.ray(&pa);
    let rb = cam.ray(&pb);
    let na = ra[0].hypot(ra[1]);
    let nb = rb[0].hypot(rb[1]);
    if !(na > 1e-6 && nb > 1e-6) {
        return None;
    }
    let ha = [ra[0] / na, ra[1] / na];
    let hb = [rb[0] / nb, rb[1] / nb];
    let diff = (ha[0] - hb[0]).hypot(ha[1] - hb[1]);
    let sum = (ha[0] + hb[0]).hypot(ha[1] + hb[1]);
    let half_ang = diff.atan2(sum);
    let sin_th = half_ang.sin();
    (sin_th > 1e-12 && sin_th < 1.0 - 1e-9).then_some(sin_th)
}

pub fn solve_vertical_cylinder_from_camera(
    fit: &EdgePairFit,
    cam: &Camera,
    axis_point: V3,
) -> Result<CylinderLimbFit, String> {
    let center = cam.center();
    let d_vec = sub(&axis_point, &center);
    let range_m = d_vec[0].hypot(d_vec[1]);
    if !(range_m > 1e-6) {
        return Err("camera center coincides with cylinder axis".into());
    }
    let ma = [0.5 * (fit.edge_a[0][0] + fit.edge_a[1][0]), 0.5 * (fit.edge_a[0][1] + fit.edge_a[1][1])];
    let mb = [0.5 * (fit.edge_b[0][0] + fit.edge_b[1][0]), 0.5 * (fit.edge_b[0][1] + fit.edge_b[1][1])];
    let sin_th = horizontal_sin_theta_from_rays(cam, ma, mb)
        .ok_or_else(|| "cylinder limb rays are nearly vertical or degenerate".to_string())?;
    let eps = 1e-4;
    let sp = horizontal_sin_theta_from_rays(
        cam,
        [ma[0] - 0.5 * eps * fit.normal[0], ma[1] - 0.5 * eps * fit.normal[1]],
        [mb[0] + 0.5 * eps * fit.normal[0], mb[1] + 0.5 * eps * fit.normal[1]],
    )
    .unwrap_or(sin_th);
    let sm = horizontal_sin_theta_from_rays(
        cam,
        [ma[0] + 0.5 * eps * fit.normal[0], ma[1] + 0.5 * eps * fit.normal[1]],
        [mb[0] - 0.5 * eps * fit.normal[0], mb[1] - 0.5 * eps * fit.normal[1]],
    )
    .unwrap_or(sin_th);
    let sigma_sin = ((sp - sm) / (2.0 * eps)).abs() * fit.sigma_px;
    let up_cam = mv3(&cam.r, &[0.0, 0.0, 1.0]);
    let tilt_deg = up_cam[2].clamp(-1.0, 1.0).asin() * RAD;
    finish_cylinder_fit(
        sin_th,
        sigma_sin,
        fit.separation_px,
        fit.sigma_px,
        tilt_deg,
        0.0,
        fit.rms_px,
        CylinderConstraint::KnownRange { range_m, range_sigma_m: 0.0 },
    )
}

pub fn solve_vertical_cylinder_limbs_from_camera(
    obs: &CylinderLimbObservation,
    cam: &Camera,
    axis_point: V3,
) -> Result<CylinderLimbFit, String> {
    let center = cam.center();
    let d_vec = sub(&axis_point, &center);
    let range_m = d_vec[0].hypot(d_vec[1]);
    if !(range_m > 1e-6) {
        return Err("camera center coincides with cylinder axis".into());
    }
    let ml = [0.5 * (obs.left_edge[0][0] + obs.left_edge[1][0]), 0.5 * (obs.left_edge[0][1] + obs.left_edge[1][1])];
    let mr = [0.5 * (obs.right_edge[0][0] + obs.right_edge[1][0]), 0.5 * (obs.right_edge[0][1] + obs.right_edge[1][1])];
    let sin_th = horizontal_sin_theta_from_rays(cam, ml, mr)
        .ok_or_else(|| "cylinder limb rays are nearly vertical or degenerate".to_string())?;
    let sep_vec = [mr[0] - ml[0], mr[1] - ml[1]];
    let sep_len = sep_vec[0].hypot(sep_vec[1]).max(1e-9);
    let n = [sep_vec[0] / sep_len, sep_vec[1] / sep_len];
    let eps = 1e-4;
    let sp = horizontal_sin_theta_from_rays(
        cam,
        [ml[0] - 0.5 * eps * n[0], ml[1] - 0.5 * eps * n[1]],
        [mr[0] + 0.5 * eps * n[0], mr[1] + 0.5 * eps * n[1]],
    )
    .unwrap_or(sin_th);
    let sm = horizontal_sin_theta_from_rays(
        cam,
        [ml[0] + 0.5 * eps * n[0], ml[1] + 0.5 * eps * n[1]],
        [mr[0] - 0.5 * eps * n[0], mr[1] - 0.5 * eps * n[1]],
    )
    .unwrap_or(sin_th);
    let sigma_sin = ((sp - sm) / (2.0 * eps)).abs() * obs.sigma_px;
    let up_cam = mv3(&cam.r, &[0.0, 0.0, 1.0]);
    let tilt_deg = up_cam[2].clamp(-1.0, 1.0).asin() * RAD;
    finish_cylinder_fit(
        sin_th,
        sigma_sin,
        obs.mid_width_px,
        obs.sigma_px,
        tilt_deg,
        0.0,
        obs.rms_px,
        CylinderConstraint::KnownRange { range_m, range_sigma_m: 0.0 },
    )
}
