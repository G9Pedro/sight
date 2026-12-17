//! Fit an independent image line to each limb so perspective taper is visible.
struct LimbSegment {
    p0: [f64; 2],
    p1: [f64; 2],
    n0: [f64; 2],
    corridor_len: f64,
}

use super::sampling::{edge_support_sigma, scan_edge_peaks};
use super::statistics::{associate_per_transect, empirical_vif, kernel_vif, median_f64, quad_cov2};
use super::{
    fit_edge_pair, sign_pairs, CylinderLimbObservation, EdgePairFit, EdgePairQuery, EdgePolarity, Peak,
    SIGMA_FLOOR_PX,
};
use crate::geom::{Rng, V2};
use crate::image::Img;

#[derive(Clone, Copy)]
struct LineProposal {
    normal: V2,
    offset: f64,
    score: f64,
}

#[derive(Clone, Copy)]
struct LimbPair {
    left: SingleLineFit,
    right: SingleLineFit,
    score: f64,
    signs: [i8; 2],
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

fn fit_single_edge_irls(
    peaks: &[Peak],
    sign: i8,
    LimbSegment { p0, p1, n0, corridor_len }: LimbSegment,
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
    let mut best_prop: Option<LineProposal> = None;
    let mut eval_n = |n_try: [f64; 2]| {
        let mut ds: Vec<f64> =
            cands.iter().map(|p| (p.p[0] - o[0]) * n_try[0] + (p.p[1] - o[1]) * n_try[1]).collect();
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
            if best_prop.is_none_or(|b| sc > b.score) {
                best_prop = Some(LineProposal { normal: n_try, offset: dt, score: sc });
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

    let LineProposal { normal: mut n, offset: mut d, .. } = best_prop?;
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
        let mut abs_r: Vec<f64> =
            sel.iter().map(|p| ((p.p[0] - o[0]) * n[0] + (p.p[1] - o[1]) * n[1] - d).abs()).collect();
        let mad = (1.4826 * median_f64(&mut abs_r)).clamp(0.04, 1.2);
        let use_tukey = iter >= 5;
        let kh = (1.345 * mad).max(0.2);
        let ct = (4.685 * mad).max(0.45);
        for (i, p) in sel.iter().enumerate() {
            let r = ((p.p[0] - o[0]) * n[0] + (p.p[1] - o[1]) * n[1] - d).abs();
            let cw = (p.contrast / med_c).clamp(0.35, 1.8);
            let rw = if use_tukey {
                let u = r / ct;
                if u < 1.0 {
                    (1.0 - u * u).powi(2)
                } else {
                    0.0
                }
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
        if sw.is_nan() || sw <= 1e-9 {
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

fn intersect_line_with_axis_row(
    line_n: [f64; 2],
    line_d: f64,
    row_origin: [f64; 2],
    row_dir: [f64; 2],
) -> Option<[f64; 2]> {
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
) -> crate::error::Result<CylinderLimbObservation> {
    if !(search_px > 0.5 && search_px.is_finite()) {
        return Err("search_px must be a finite value > 0.5".into());
    }
    let top_mid = [0.5 * (top_left[0] + top_right[0]), 0.5 * (top_left[1] + top_right[1])];
    let bot_mid = [0.5 * (bot_left[0] + bot_right[0]), 0.5 * (bot_left[1] + bot_right[1])];
    let ax_dx = bot_mid[0] - top_mid[0];
    let ax_dy = bot_mid[1] - top_mid[1];
    let axis_len = ax_dx.hypot(ax_dy);
    if axis_len.is_nan() || axis_len < 8.0 {
        return Err("cylinder limb corridor must be at least 8 px tall".into());
    }
    let t_down = [ax_dx / axis_len, ax_dy / axis_len];
    let mut n_right = [-t_down[1], t_down[0]];
    let w_seed_vec = [
        0.5 * (top_right[0] + bot_right[0]) - 0.5 * (top_left[0] + bot_left[0]),
        0.5 * (top_right[1] + bot_right[1]) - 0.5 * (top_left[1] + bot_left[1]),
    ];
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

    let mut best_pair: Option<LimbPair> = None;
    for &(sl, sr) in sign_pairs(EdgePolarity::Auto) {
        let Some(fl) = fit_single_edge_irls(
            &peaks_l,
            sl,
            LimbSegment { p0: top_left, p1: bot_left, n0: nl0, corridor_len: axis_len },
            samples,
            valid_t,
        ) else {
            continue;
        };
        let Some(fr) = fit_single_edge_irls(
            &peaks_r,
            sr,
            LimbSegment { p0: top_right, p1: bot_right, n0: nr0, corridor_len: axis_len },
            samples,
            valid_t,
        ) else {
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
        if best_pair.is_none_or(|b| sc > b.score) {
            best_pair = Some(LimbPair { left: fl, right: fr, score: sc, signs: [sl, sr] });
        }
    }
    let LimbPair { left: mut fl, right: mut fr, signs: [sl, sr], .. } =
        best_pair.ok_or_else(|| "could not fit left and right cylinder limb edges".to_string())?;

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
                fit_single_edge_irls(
                    &pl2,
                    sl,
                    LimbSegment { p0: tl1, p1: bl1, n0: fl.n, corridor_len: axis_len },
                    samples,
                    vt2,
                ),
                fit_single_edge_irls(
                    &pr2,
                    sr,
                    LimbSegment { p0: tr1, p1: br1, n0: fr.n, corridor_len: axis_len },
                    samples,
                    vt2,
                ),
            ) {
                fl = fl2;
                fr = fr2;
            }
        }
    }

    let mid_seed = [0.5 * (top_mid[0] + bot_mid[0]), 0.5 * (top_mid[1] + bot_mid[1])];
    let tl =
        intersect_line_with_axis_row(fl.n, fl.d, top_mid, n_right).ok_or("left limb degenerate at top")?;
    let bl =
        intersect_line_with_axis_row(fl.n, fl.d, bot_mid, n_right).ok_or("left limb degenerate at bottom")?;
    let tr =
        intersect_line_with_axis_row(fr.n, fr.d, top_mid, n_right).ok_or("right limb degenerate at top")?;
    let br = intersect_line_with_axis_row(fr.n, fr.d, bot_mid, n_right)
        .ok_or("right limb degenerate at bottom")?;
    let ml =
        intersect_line_with_axis_row(fl.n, fl.d, mid_seed, n_right).ok_or("left limb degenerate at mid")?;
    let mr =
        intersect_line_with_axis_row(fr.n, fr.d, mid_seed, n_right).ok_or("right limb degenerate at mid")?;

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
