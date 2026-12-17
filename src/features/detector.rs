//! Mask-aware candidate selection and localization on raw image samples.

type ResponseGrid = HashMap<(i32, i32), Vec<(f32, f32, f32)>>;

use super::descriptor::{describe, orientations, Gradients};
use super::gray::{blur, mask_roi_bounds, masked_clahe, upsample_bicubic, Gray};
use super::scale_space::{build_pyramid, dog_extrema, forstner_polish, harris_laplace, refine_dog, SIGMA0};
use super::{Cand, Octave, CONTRAST};
use crate::auto_types::{Keypoint, MaskImage};
use crate::scheduler::prelude::*;
use std::collections::HashMap;

const MASKED_CONTRAST: f32 = 0.0035;

fn near_foreground(mask: &MaskImage, w: usize, h: usize, x: f32, y: f32, r: i64) -> bool {
    let sx = mask.width as f32 / w.max(1) as f32;
    let sy = mask.height as f32 / h.max(1) as f32;
    let (mx, my) = ((x * sx).round() as i64, (y * sy).round() as i64);
    for dy in [-r, 0, r] {
        for dx in [-r, 0, r] {
            if mask.is_foreground(mx + dx, my + dy) {
                return true;
            }
        }
    }
    false
}

fn polish_cand_on_raw(raw_oct: &Octave, eq_oct: &Octave, c: &Cand) -> (f32, f32, f32) {
    if !c.harris {
        let eq_d = &eq_oct.dog[c.s];
        let raw_d = &raw_oct.dog[c.s];
        let (w, h) = (raw_d.w as isize, raw_d.h as isize);
        let cx = c.x.round() as isize;
        let cy = c.y.round() as isize;
        if cx < 6 || cy < 6 || cx >= w - 6 || cy >= h - 6 {
            return (c.x, c.y, c.sigma_oct);
        }
        let eq_v = eq_d.v[(cy * w + cx) as usize];
        let pos = eq_v >= 0.0;
        let mut best_x = cx;
        let mut best_y = cy;
        let mut best_v = if pos { f32::NEG_INFINITY } else { f32::INFINITY };
        for dy in -1..=1 {
            for dx in -1..=1 {
                let v = raw_d.v[((cy + dy) * w + (cx + dx)) as usize];
                if (pos && v > best_v) || (!pos && v < best_v) {
                    best_v = v;
                    best_x = cx + dx;
                    best_y = cy + dy;
                }
            }
        }
        if (pos && best_v > 0.0008) || (!pos && best_v < -0.0008) {
            if let Some(rc) = refine_dog(raw_oct, c.o, best_x as usize, best_y as usize, c.s, 0.0012) {
                if (rc.x - c.x).hypot(rc.y - c.y) <= 1.25 {
                    return (rc.x, rc.y, rc.sigma_oct);
                }
            }
        }
        return (c.x, c.y, c.sigma_oct);
    }
    let raw_g = if c.o <= 1 { &raw_oct.gauss[0] } else { &raw_oct.gauss[c.s] };
    let (fx, fy, ok) = forstner_polish(raw_g, c.x, c.y);
    if ok && (fx - c.x).hypot(fy - c.y) <= 1.25 {
        return (fx, fy, c.sigma_oct);
    }
    (c.x, c.y, c.sigma_oct)
}

fn detect_inner(gray: &Gray, mask: Option<&MaskImage>, cap: usize) -> Vec<Keypoint> {
    let eq = masked_clahe(gray, if mask.is_some() { 6 } else { 8 }, 2.5, mask);
    let up = gray.w.max(gray.h) <= 1000;
    let (base, raw_base, init_sigma, coord_scale) = if up {
        (upsample_bicubic(&eq), upsample_bicubic(gray), 1.0f32, 0.5f32)
    } else {
        (eq, gray.clone(), 0.5f32, 1.0f32)
    };
    let blur_s = (SIGMA0 * SIGMA0 - init_sigma * init_sigma).max(0.01).sqrt();
    let base = blur(&base, blur_s);
    let raw_base = blur(&raw_base, blur_s);
    let octaves = build_pyramid(&base, 24);
    let raw_octaves = build_pyramid(&raw_base, 24);
    let dog_thr = if mask.is_some() { MASKED_CONTRAST } else { CONTRAST };
    let raw_thr = dog_thr;
    let eq_thr = if mask.is_some() { 0.0065 } else { CONTRAST };
    let raw_cands: Vec<Cand> = raw_octaves
        .par_iter()
        .enumerate()
        .flat_map_iter(|(o, oct)| {
            let mut dog = vec![];
            dog_extrema(oct, o, raw_thr, &mut dog);
            for c in &mut dog {
                c.from_raw = true;
            }
            let mut har = vec![];
            harris_laplace(oct, o, &mut har);
            dog.into_iter().chain(har)
        })
        .collect();
    let eq_cands: Vec<Cand> = octaves
        .par_iter()
        .enumerate()
        .flat_map_iter(|(o, oct)| {
            let mut dog = vec![];
            dog_extrema(oct, o, eq_thr, &mut dog);
            dog
        })
        .collect();
    let to_img = |c: &Cand| -> (f32, f32, f32) {
        let k = 2f32.powi(c.o as i32) * coord_scale;
        (c.x * k, c.y * k, c.sigma_oct * k)
    };
    let mut raw_grid: ResponseGrid = HashMap::new();
    for c in &raw_cands {
        let (x, y, s) = to_img(c);
        raw_grid.entry(((x / 3.0) as i32, (y / 3.0) as i32)).or_default().push((x, y, s));
    }
    let mut cands = raw_cands;
    for mut c in eq_cands {
        let (x, y, s) = to_img(&c);
        let (gx, gy) = ((x / 3.0) as i32, (y / 3.0) as i32);
        let mut dup = false;
        'dup_chk: for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(v) = raw_grid.get(&(gx + dx, gy + dy)) {
                    for &(rx, ry, rs) in v {
                        let ratio = (rs / s).max(s / rs);
                        if (rx - x).hypot(ry - y) < 2.5 && ratio < 1.8 {
                            dup = true;
                            break 'dup_chk;
                        }
                    }
                }
            }
        }
        if !dup {
            let (px, py, ps) = polish_cand_on_raw(&raw_octaves[c.o], &octaves[c.o], &c);
            c.x = px;
            c.y = py;
            c.sigma_oct = ps;
            cands.push(c);
        }
    }
    if let Some(m) = mask {
        cands.retain(|c| {
            let (x, y, s) = to_img(c);
            if !c.harris && c.response < CONTRAST {
                return m.is_foreground(
                    (x * m.width as f32 / gray.w as f32).round() as i64,
                    (y * m.height as f32 / gray.h as f32).round() as i64,
                );
            }
            near_foreground(m, gray.w, gray.h, x, y, (s.max(2.0)) as i64)
        });
    }
    let mut dog_r: Vec<f32> = cands.iter().filter(|c| !c.harris).map(|c| c.response).collect();
    let mut har_r: Vec<f32> = cands.iter().filter(|c| c.harris).map(|c| c.response).collect();
    dog_r.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    har_r.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |sorted: &[f32], v: f32| -> f32 {
        sorted.partition_point(|x| *x < v) as f32 / sorted.len().max(1) as f32
    };
    let cell = (gray.w.max(gray.h) as f32 / 16.0).max(8.0);
    let gw = (gray.w as f32 / cell).ceil() as usize + 1;
    let mut grid: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    let dogs: Vec<(f32, f32, f32)> = cands.iter().filter(|c| !c.harris).map(&to_img).collect();
    let mut dog_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (k, d) in dogs.iter().enumerate() {
        dog_grid.entry(((d.0 / 4.0) as i32, (d.1 / 4.0) as i32)).or_default().push(k);
    }
    let mut scored: Vec<(f32, usize)> = vec![];
    for (k, c) in cands.iter().enumerate() {
        let (x, y, s) = to_img(c);
        if c.harris {
            let (gx, gy) = ((x / 4.0) as i32, (y / 4.0) as i32);
            let mut dup = false;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(v) = dog_grid.get(&(gx + dx, gy + dy)) {
                        for &j in v {
                            let d = dogs[j];
                            let ratio = (d.2 / s).max(s / d.2);
                            if (d.0 - x).hypot(d.1 - y) < 2.0 && ratio < 1.6 {
                                dup = true;
                            }
                        }
                    }
                }
            }
            if dup {
                continue;
            }
        }
        let p = if c.harris { pct(&har_r, c.response) } else { pct(&dog_r, c.response) };
        let scale_pref = 1.0 / (1.0 + 0.14 * (s - 1.2).max(0.0));
        let raw_pref = if c.from_raw { 1.0 } else { 0.70 };
        scored.push((p * scale_pref * raw_pref, k));
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
    for &(p, k) in &scored {
        let (x, y, _) = to_img(&cands[k]);
        let cidx = (y / cell) as usize * gw + (x / cell) as usize;
        grid.entry(cidx).or_default().push((k, (p * 1e6) as usize));
    }
    let mut cells: Vec<(usize, Vec<(usize, usize)>)> = grid.into_iter().collect();
    cells.sort_by_key(|c| c.0);
    let mut chosen: Vec<usize> = vec![];
    let mut round = 0;
    let want_pts = (cap * 9 / 10).max(1);
    loop {
        let mut layer: Vec<(usize, usize)> =
            cells.iter().filter_map(|(_, v)| v.get(round).copied()).collect();
        if layer.is_empty() {
            break;
        }
        layer.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        for (k, _) in layer {
            if chosen.len() >= want_pts {
                break;
            }
            chosen.push(k);
        }
        if chosen.len() >= want_pts {
            break;
        }
        round += 1;
    }
    let score_of: HashMap<usize, f32> = scored.iter().map(|q| (q.1, q.0)).collect();
    // Cap scratch space per frame even when several large octaves are dense.
    let mut budget = 8 * 1024 * 1024 / std::mem::size_of::<(f32, f32)>();
    let mut counts: Vec<_> = octaves.iter().map(|o| vec![0usize; o.gauss.len()]).collect();
    for &k in &chosen {
        let c = &cands[k];
        counts[c.o][c.s] += 1;
    }
    let fields: Vec<Vec<_>> = octaves
        .iter()
        .zip(counts)
        .map(|(oct, counts)| {
            oct.gauss
                .iter()
                .zip(counts)
                .map(|(g, n)| {
                    let pixels = g.v.len();
                    let cache = n * 800 > pixels && pixels <= budget;
                    if cache {
                        budget -= pixels;
                    }
                    Gradients::new(g, cache)
                })
                .collect()
        })
        .collect();
    let mut kps: Vec<Keypoint> = chosen
        .par_iter()
        .flat_map_iter(|&k| {
            let c = &cands[k];
            let g = &fields[c.o][c.s];
            let oris = orientations(g, c.x, c.y, c.sigma_oct);
            let (x, y, s) = to_img(c);
            let resp = score_of.get(&k).copied().unwrap_or(0.0);
            oris.into_iter()
                .map(move |a| Keypoint {
                    x,
                    y,
                    scale: s,
                    angle: a,
                    response: resp,
                    descriptor: describe(g, c.x, c.y, c.sigma_oct, a),
                })
                .collect::<Vec<_>>()
        })
        .collect();
    kps.retain(|k| {
        k.x >= 0.0
            && k.y >= 0.0
            && k.x <= (gray.w - 1) as f32
            && k.y <= (gray.h - 1) as f32
            && k.descriptor.iter().any(|v| *v > 0.0)
    });
    kps.truncate(cap);
    kps
}

pub fn detect(gray: &Gray, mask: Option<&MaskImage>, cap: usize) -> Vec<Keypoint> {
    if let Some(m) = mask {
        let Some((x0, y0, x1, y1)) = mask_roi_bounds(m, gray.w, gray.h, 32) else {
            return vec![];
        };
        let rw = x1 - x0;
        let rh = y1 - y0;
        if rw * rh * 4 < gray.w * gray.h * 3 {
            let mut sub_v = Vec::with_capacity(rw * rh);
            for y in y0..y1 {
                sub_v.extend_from_slice(&gray.v[y * gray.w + x0..y * gray.w + x1]);
            }
            let sub_gray = Gray { w: rw, h: rh, v: sub_v };
            let mut sub_fg = vec![0u8; rw * rh];
            for ly in 0..rh {
                let my = ((y0 + ly) * m.height as usize / gray.h.max(1)) as i64;
                let row = &mut sub_fg[ly * rw..(ly + 1) * rw];
                for (lx, mask) in row[..rw].iter_mut().enumerate() {
                    let mx = ((x0 + lx) * m.width as usize / gray.w.max(1)) as i64;
                    if m.is_foreground(mx, my) {
                        *mask = 1;
                    }
                }
            }
            let sub_mask = MaskImage { width: rw as u32, height: rh as u32, foreground: sub_fg };
            let mut kps = detect_inner(&sub_gray, Some(&sub_mask), cap);
            let (ox, oy) = (x0 as f32, y0 as f32);
            for kp in &mut kps {
                kp.x += ox;
                kp.y += oy;
            }
            kps.retain(|k| {
                k.x >= 0.0 && k.y >= 0.0 && k.x <= (gray.w - 1) as f32 && k.y <= (gray.h - 1) as f32
            });
            return kps;
        }
    }
    detect_inner(gray, mask, cap)
}
