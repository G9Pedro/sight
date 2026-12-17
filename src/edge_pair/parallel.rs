//! Parallel, constant-width fit in the oriented corridor.
use super::statistics::{associate_per_transect, empirical_vif, kernel_vif, median_f64};
use super::{Corridor, EdgePairFit, EdgePolarity, Peak, SIGMA_FLOOR_PX};
use crate::geom::{Rng, V2};
use crate::linalg::solve_small;

#[derive(Clone, Copy)]
struct Proposal {
    normal: V2,
    offsets: [f64; 2],
    score: f64,
}

pub(super) fn fit_parallel_for_signs(
    peaks_a: &[Peak],
    peaks_b: &[Peak],
    [sa, sb]: [i8; 2],
    corridor: &Corridor,
    n_samples: usize,
    valid_t: usize,
    search_px: f64,
) -> Option<(EdgePairFit, f64)> {
    let Corridor {
        origin: o,
        tangent: t0,
        normal: n0,
        offsets: [seed_da, seed_db],
        centerline: [c0, c1],
        length: corridor_len,
    } = *corridor;
    let ca: Vec<Peak> = peaks_a.iter().copied().filter(|p| p.sign == sa).collect();
    let cb: Vec<Peak> = peaks_b.iter().copied().filter(|p| p.sign == sb).collect();
    let min_inliers = (valid_t / 4).max(6);
    if ca.len() < min_inliers || cb.len() < min_inliers {
        return None;
    }
    let mut rng = Rng::new(0xE09E_9A18 ^ ((sa as u64).wrapping_mul(31)) ^ ((sb as u64).wrapping_mul(131)));
    let mut best_prop: Option<Proposal> = None;
    let mut eval_proposal = |n_try: [f64; 2]| {
        let mut da_vals: Vec<f64> =
            ca.iter().map(|p| (p.p[0] - o[0]) * n_try[0] + (p.p[1] - o[1]) * n_try[1]).collect();
        let mut db_vals: Vec<f64> =
            cb.iter().map(|p| (p.p[0] - o[0]) * n_try[0] + (p.p[1] - o[1]) * n_try[1]).collect();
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
        if best_prop.is_none_or(|b| sc > b.score) {
            best_prop = Some(Proposal { normal: n_try, offsets: [best_da, best_db], score: sc });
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

    let Proposal { normal: mut n, offsets: [mut da, mut db], .. } = best_prop?;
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
            wa[i] = rw * cw;
        }
        for (j, p) in sel_b.iter().enumerate() {
            let r = ((p.p[0] - o[0]) * n[0] + (p.p[1] - o[1]) * n[1] - db).abs();
            let cw = (p.contrast / med_cb).clamp(0.35, 1.8);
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
    for (i, row) in h_reg.iter_mut().enumerate() {
        row[i] += 1e-12;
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
