use crate::auto_types::Keypoint;
use crate::features::{blur, detect, dot128, Gray};
use crate::geom::{dist2, lm_small, mul3, Rng, M3, V2};
use crate::image::{load as load_img, Img};
use crate::json::IndexMap;
use crate::json::{json, Value};
use crate::linalg::sym_eig;
use crate::scene::Scene;
use crate::scheduler::prelude::*;
use crate::sfm::{det3, eight_point, ransac_epipolar, sampson2};
use std::collections::{BTreeMap, HashMap, HashSet};

mod homography;
pub use homography::{
    apply_homography, homography_cheirality_ok, homography_dlt, homography_jacobian, homography_sym_err2,
    inv3_m3, ransac_homography, HomographyFit,
};

fn gray_from_img(img: &Img) -> Gray {
    let v = img
        .px
        .chunks_exact(3)
        .map(|c| (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.0)
        .collect();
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
            rot_v[y * rw + x] = if sx >= 0.0 && sy >= 0.0 && sx <= w - 1.0 && sy <= h - 1.0 {
                sample_gray(g, sx, sy)
            } else {
                0.0
            };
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
    let mut tilts: Vec<(f32, f32)> = vec![
        (1.0, 0.0),
        (1.414, 0.0),
        (1.414, 60.0),
        (1.414, 120.0),
        (2.0, 0.0),
        (2.0, 45.0),
        (2.0, 90.0),
        (2.0, 135.0),
    ];
    if wide {
        tilts.extend([(2.828, 0.0), (2.828, 36.0), (2.828, 72.0), (2.828, 108.0), (2.828, 144.0)]);
    }
    let per_cap = (max_kps / 2).max(600);
    let (gw, gh) = (g.w as f32, g.h as f32);
    let mut all: Vec<Keypoint> = tilts
        .par_iter()
        .flat_map_iter(|&(t, phi)| {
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
                        if (o.x - kp.x).hypot(o.y - kp.y) < 2.2
                            && dot128(&o.descriptor, &kp.descriptor) > 0.94
                        {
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
    let (ka, kb) = crate::scheduler::join(
        || extract_affine_features(img_a, wide, cap),
        || extract_affine_features(img_b, wide, cap),
    );
    match_keypoint_sets(
        &ka,
        &kb,
        [img_a.w as f64, img_a.h as f64],
        [img_b.w as f64, img_b.h as f64],
        max_ties,
    )
}

pub fn match_keypoint_sets(
    ka: &[Keypoint],
    kb: &[Keypoint],
    size_a: [f64; 2],
    size_b: [f64; 2],
    max_ties: usize,
) -> PairMatchResult {
    let mut pairs = affine_mutual_ratio_matches(ka, kb, 0.85, 8.0);
    if pairs.len() < 12 {
        pairs = affine_mutual_ratio_matches(ka, kb, 0.91, 8.0);
    }
    let pa: Vec<V2> =
        pairs.iter().map(|p| [ka[p[0] as usize].x as f64, ka[p[0] as usize].y as f64]).collect();
    let pb: Vec<V2> =
        pairs.iter().map(|p| [kb[p[1] as usize].x as f64, kb[p[1] as usize].y as f64]).collect();
    let diag = size_a[0].hypot(size_a[1]).max(size_b[0].hypot(size_b[1])).max(100.0);
    let thr_h = (0.005 * diag).clamp(2.5, 10.0);
    let thr_f = (0.004 * diag).clamp(2.0, 8.0);
    let h_fit = ransac_homography(&pa, &pb, thr_h, 0x51a4, 2500);
    let f_fit = ransac_epipolar(&pa, &pb, thr_f, 0x9e37, false, 2500);
    let h_cnt = h_fit.as_ref().map(|x| x.count).unwrap_or(0);
    let f_cnt = f_fit.as_ref().map(|x| x.count).unwrap_or(0);
    let (model, chosen_idx, h_mat, f_mat, med_err) =
        if let Some(hf) = h_fit.as_ref().filter(|_| h_cnt >= 8 && (h_cnt * 10 >= f_cnt * 7 || f_cnt < 12)) {
            let idx: Vec<(usize, f64)> = (0..pairs.len())
                .filter(|&i| hf.inliers[i])
                .map(|i| (i, (0.5 * homography_sym_err2(&hf.h, &hf.h_inv, &pa[i], &pb[i])).sqrt()))
                .collect();
            ("homography".to_string(), idx, Some(hf.h), f_fit.as_ref().map(|x| x.model), hf.median_px)
        } else if let Some(ff) = f_fit.as_ref().filter(|_| f_cnt >= 10) {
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
    PairMatchResult {
        va: String::new(),
        vb: String::new(),
        model,
        h: h_mat,
        f: f_mat,
        ties: selected,
        median_err_px: med_err,
    }
}

mod validation;
pub use validation::{validate_scene_correspondences, ValidationIssue, ValidationReport};

fn zncc_patch(
    img_a: &Img,
    pa: V2,
    img_b: &Img,
    pb_init: V2,
    h_jac: Option<[[f64; 2]; 2]>,
    epi_line: Option<[f64; 3]>,
    search_r: i64,
) -> Option<(V2, f64)> {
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

pub fn predict_correspondences(
    sc: &Scene,
    scene_path: &str,
    target_view: Option<&str>,
) -> crate::error::Result<Vec<TransferPrediction>> {
    let views: Vec<String> = sc.views.keys().cloned().collect();
    if views.len() < 2 {
        return Err("predict needs at least 2 views in the scene".into());
    }
    let targets: Vec<String> = match target_view {
        Some(tv) => {
            if !sc.views.contains_key(tv) {
                return Err(crate::Error::InvalidInput(format!("no view \"{tv}\"")));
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
            let h =
                if pa.len() >= 4 { ransac_homography(&pa, &pb, 6.0, 0x42, 600).map(|x| x.h) } else { None };
            let f = if pa.len() >= 8 {
                ransac_epipolar(&pa, &pb, 5.0, 0x43, false, 600).map(|x| x.model)
            } else {
                None
            };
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
            struct TransferSeed {
                pixel: V2,
                method: String,
                sigma_px: Option<f64>,
                source: Option<String>,
                homography: Option<M3>,
                fundamental: Option<M3>,
            }
            let mut init_pt = None;
            if let Some(st) = &sc.state {
                if let (Some(cam), Some(x3)) = (st.cameras.get(tv), st.positions.get(pt_name)) {
                    let (q, z) = cam.project(x3);
                    if z > 0.0
                        && size_t
                            .is_none_or(|sz| q[0] >= 0.0 && q[1] >= 0.0 && q[0] <= sz[0] && q[1] <= sz[1])
                    {
                        let sig =
                            st.reproj_sigma_px.get(tv).and_then(|m| m.get(pt_name)).map(|s| s[0].hypot(s[1]));
                        let src =
                            views.iter().find(|v| *v != tv && sc.point_pixel(pt_name, v).is_some()).cloned();
                        let (h, f) = src
                            .as_ref()
                            .and_then(|sv| pair_hf.get(&(sv.clone(), tv.clone())).cloned())
                            .unwrap_or((None, None));
                        init_pt = Some(TransferSeed {
                            pixel: q,
                            method: "3d_projection".into(),
                            sigma_px: sig,
                            source: src,
                            homography: h,
                            fundamental: f,
                        });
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
                            if size_t
                                .is_none_or(|sz| q[0] >= 0.0 && q[1] >= 0.0 && q[0] <= sz[0] && q[1] <= sz[1])
                            {
                                init_pt = Some(TransferSeed {
                                    pixel: q,
                                    method: format!("homography_from_{sv}"),
                                    sigma_px: Some(4.),
                                    source: Some(sv.clone()),
                                    homography: Some(*h),
                                    fundamental: *f,
                                });
                                break;
                            }
                        }
                    }
                }
            }
            let Some(TransferSeed {
                pixel: q0,
                method,
                sigma_px: sig,
                source: src_v,
                homography: h_opt,
                fundamental: f_opt,
            }) = init_pt
            else {
                continue;
            };
            let mut final_pt = q0;
            let mut zncc = None;
            let mut confident = sig.is_some_and(|s| s < 3.0);
            if let (Some(im_t), Some(sv)) = (img_t, src_v.as_ref()) {
                if let (Some(im_s), Some(qs)) = (imgs.get(sv), sc.point_pixel(pt_name, sv)) {
                    let h_jac = h_opt.as_ref().and_then(|h| homography_jacobian(h, &qs));
                    let epi = f_opt.as_ref().map(|f| {
                        [
                            f[0] * qs[0] + f[1] * qs[1] + f[2],
                            f[3] * qs[0] + f[4] * qs[1] + f[5],
                            f[6] * qs[0] + f[7] * qs[1] + f[8],
                        ]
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
) -> crate::error::Result<Value> {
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
    let feats: Vec<Vec<Keypoint>> =
        imgs.par_iter().map(|(_, im)| extract_affine_features(im, wide, cap)).collect();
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
    tracks.sort_by_key(|b| std::cmp::Reverse(b.len()));
    let mut chosen_tracks: Vec<IndexMap<usize, V2>> = vec![];
    for tr in tracks {
        let too_close = chosen_tracks
            .iter()
            .any(|ex| tr.iter().any(|(v, p)| ex.get(v).is_some_and(|q| dist2(p, q) < 10.0)));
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
                map.insert(
                    views[vi].clone(),
                    json!([(p[0] * 100.0).round() / 100.0, (p[1] * 100.0).round() / 100.0]),
                );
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
            let mut m = crate::json::Map::new();
            for (&vi, &pt) in tr {
                m.insert(
                    views[vi].clone(),
                    json!([(pt[0] * 100.0).round() / 100.0, (pt[1] * 100.0).round() / 100.0]),
                );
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
