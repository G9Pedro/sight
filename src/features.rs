//! Frame extraction, keypoint observations and pair matching entry points.

type ColoredFeatures = (Vec<Keypoint>, Vec<[u8; 3]>);

mod cache;
mod descriptor;
mod detector;
mod gray;
mod scale_space;
mod similarity;
mod verification;

use crate::auto_types::{FeatureSet, IngestedPacket, Keypoint, MatchPair};
use crate::scheduler::prelude::*;
pub use cache::FeatureCache;
pub(crate) use descriptor::descriptor as rootsift_desc;
pub use detector::detect;
pub use gray::blur;
pub use gray::clahe;
pub(crate) use gray::downsample;
pub use gray::load_gray;
pub use gray::mask_roi_bounds;
pub use gray::upsample_bicubic;
pub use gray::Gray;
pub(crate) use similarity::dot128;
use similarity::flat;
pub use similarity::mutual_ratio_matches;
use std::collections::HashMap;
use std::sync::Arc;
use verification::{select_pairs, verify_pair_fallback, verify_pair_strict, verify_pair_strict_with_tables};

const CONTRAST: f32 = 0.008;

pub struct FrameSamples {
    pub xy: Vec<[f32; 2]>,
    pub rgb: Vec<[u8; 3]>,
}

pub fn frame_samples(packet: &IngestedPacket, idx: usize) -> crate::error::Result<Arc<FrameSamples>> {
    packet.frames.get(idx).ok_or_else(|| format!("features: no frame {idx}"))?;
    if let Some(s) = packet.cached_samples(idx) {
        return Ok(s);
    }
    let (kps, rgb) = extract_frame(packet, idx, cap_for(packet.frames.len()))?;
    Ok(packet.remember_samples(idx, FrameSamples { xy: kps.iter().map(|k| [k.x, k.y]).collect(), rgb }))
}

fn cap_for(n: usize) -> usize {
    if n <= 40 {
        4000
    } else if n <= 100 {
        3000
    } else {
        2000
    }
}

struct Octave {
    gauss: Vec<Gray>,
    dog: Vec<Gray>,
}

struct Cand {
    o: usize,
    s: usize,
    x: f32,
    y: f32,
    sigma_oct: f32,
    response: f32,
    harris: bool,
    from_raw: bool,
}

fn laplacian_sharpness(g: &Gray) -> f32 {
    if g.w < 4 || g.h < 4 {
        return 1.0;
    }
    let sx = (g.w / 64).max(1);
    let sy = (g.h / 64).max(1);
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut cnt = 0.0f64;
    let mut y = 1;
    while y + 1 < g.h {
        let mut x = 1;
        while x + 1 < g.w {
            let i = y * g.w + x;
            let lap = (-4.0 * g.v[i] + g.v[i - 1] + g.v[i + 1] + g.v[i - g.w] + g.v[i + g.w]) as f64;
            sum += lap;
            sum2 += lap * lap;
            cnt += 1.0;
            x += sx;
        }
        y += sy;
    }
    if cnt < 1.0 {
        return 1.0;
    }
    let mean = sum / cnt;
    (sum2 / cnt - mean * mean).max(0.0) as f32
}

fn deblur_and_compress_specular(g: &Gray) -> Gray {
    // 1. Soft-knee specular highlight compression (>0.82) so glossy reflections preserve local gradient structure
    let mut base = vec![0.0f32; g.v.len()];
    for (dst, &v) in base.iter_mut().zip(&g.v) {
        *dst = if v > 0.82 { 0.82 + 0.18 * ((v - 0.82) / 0.18).sqrt() * 0.65 } else { v };
    }
    // 2. Separable box blur (radius 2) + unsharp deconvolution boost for heavy motion blur
    let (w, h) = (g.w, g.h);
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut s = 0.0f32;
            let mut c = 0.0f32;
            for dx in -2isize..=2 {
                let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                s += base[row + xx];
                c += 1.0;
            }
            tmp[row + x] = s / c;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0f32;
            let mut c = 0.0f32;
            for dy in -2isize..=2 {
                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                s += tmp[yy * w + x];
                c += 1.0;
            }
            let blur = s / c;
            let orig = base[y * w + x];
            out[y * w + x] = (orig + 1.35 * (orig - blur)).clamp(0.0, 1.0);
        }
    }
    Gray { w, h, v: out }
}

fn affine_tilt_gray(g: &Gray, tilt: f32, phi_deg: f32) -> (Gray, [f32; 6]) {
    // Warps image by rotating by phi then compressing horizontally by `tilt` (ASIFT simulation).
    // Returns warped image and inverse mapping (u,v) -> (x,y) in original image coordinates.
    let phi = phi_deg.to_radians();
    let (sp, cp) = (phi.sin(), phi.cos());
    let cx = 0.5 * (g.w as f32 - 1.0);
    let cy = 0.5 * (g.h as f32 - 1.0);
    let ww = ((g.w as f32 / tilt).round() as usize).max(64);
    let wh = g.h.max(64);
    let wcx = 0.5 * (ww as f32 - 1.0);
    let wcy = 0.5 * (wh as f32 - 1.0);
    let mut v = vec![0.0f32; ww * wh];
    for y in 0..wh {
        let dy = y as f32 - wcy;
        for x in 0..ww {
            let dx = (x as f32 - wcx) * tilt;
            let ox = cp * dx + sp * dy + cx;
            let oy = -sp * dx + cp * dy + cy;
            if ox >= 0.0 && oy >= 0.0 && ox <= (g.w - 1) as f32 && oy <= (g.h - 1) as f32 {
                v[y * ww + x] = g.sample_bilinear(ox, oy);
            }
        }
    }
    // Inverse affine params: [tilt, cp, sp, wcx, wcy, cx, cy] packed concisely via closure helper
    (Gray { w: ww, h: wh, v }, [tilt, cp, sp, wcx, wcy, cx])
}

fn extract_frame(packet: &IngestedPacket, idx: usize, cap: usize) -> crate::error::Result<ColoredFeatures> {
    let frame = &packet.frames[idx];
    let (img, gray) = if let Some(img) = packet.source_image(idx) {
        (img, packet.frame_gray(idx).ok_or("missing cached luma")?)
    } else {
        let (img, v, focal) = crate::image::feature_input(&frame.path)?;
        let gray = Gray { w: img.w, h: img.h, v };
        (Arc::new(img), packet.remember_gray(idx, gray, focal))
    };
    let mask = packet.masks.get(idx).and_then(|m| m.as_ref());
    let mut kps = detect(&gray, mask, cap);
    // Blur & specular highlight resilience: if frame is blurry or sparse, supplement with deblurred/tone-compressed features
    let sharp = laplacian_sharpness(&gray);
    let specular_frac =
        gray.v.iter().step_by(8).filter(|&&v| v > 0.90).count() as f32 / ((gray.v.len() / 8).max(1) as f32);
    if sharp < 0.0012 || specular_frac > 0.08 || kps.len() < (cap / 6).max(240) {
        let enhanced = deblur_and_compress_specular(&gray);
        let extra = detect(&enhanced, mask, cap / 2);
        for ek in extra {
            if kps.len() >= cap {
                break;
            }
            let near = kps.iter().any(|k| (k.x - ek.x).hypot(k.y - ek.y) < 2.2);
            if !near {
                kps.push(ek);
            }
        }
    }
    let rgb = kps.iter().map(|k| img.sample(k.x as f64, k.y as f64)).collect();
    Ok((kps, rgb))
}

#[derive(Clone, Copy)]
struct RowBest {
    s1: f32,
    s2: f32,
    j: u32,
}

fn component_ids(n: usize, matches: &[MatchPair]) -> (Vec<usize>, Vec<usize>) {
    let mut parent: Vec<usize> = (0..n).collect();
    let mut deg = vec![0usize; n];
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for m in matches {
        if m.i < n && m.j < n {
            deg[m.i] += 1;
            deg[m.j] += 1;
            let a = find(&mut parent, m.i);
            let b = find(&mut parent, m.j);
            if a != b {
                parent[b] = a;
            }
        }
    }
    let comp = (0..n).map(|i| find(&mut parent, i)).collect();
    (comp, deg)
}

pub fn match_features(packet: &IngestedPacket, feats: &[FeatureSet]) -> Vec<MatchPair> {
    let n = feats.len();
    if n > packet.frames.len() {
        return Vec::new();
    }
    let descs: Vec<Vec<f32>> = feats.par_iter().map(|f| flat(&f.keypoints, usize::MAX)).collect();
    let previews: Vec<Vec<f32>> =
        if n > 40 { feats.par_iter().map(|f| flat(&f.keypoints, 500)).collect() } else { Vec::new() };
    let pairs = select_pairs(packet, n, &previews);
    // Share device-resident descriptors across all pairs in the batch.
    let gpu_tables: Option<Vec<(Vec<RowBest>, Vec<RowBest>)>> = crate::gpu::GpuContext::global()
        .filter(|_| pairs.len() >= 4)
        .and_then(|gpu| gpu.match_pairs_batch_128(&descs, &pairs).ok())
        .map(|batch| {
            batch
                .into_iter()
                .map(|(gr, gc)| {
                    (
                        gr.into_iter().map(|(s1, s2, j)| RowBest { s1, s2, j }).collect(),
                        gc.into_iter().map(|(s1, s2, j)| RowBest { s1, s2, j }).collect(),
                    )
                })
                .collect()
        });
    let mut out: Vec<MatchPair> = if let Some(ref tables) = gpu_tables {
        pairs
            .par_iter()
            .zip(tables.par_iter())
            .filter_map(|(&(i, j), (rows, cols))| {
                verify_pair_strict_with_tables(packet, feats, rows, cols, i, j)
            })
            .collect()
    } else {
        crate::scheduler::striped_map(pairs.len(), 1, |index| {
            let (i, j) = pairs[index];
            verify_pair_strict(packet, feats, &descs, i, j)
        })
        .into_iter()
        .flatten()
        .collect()
    };
    if !packet.has_masks && n >= 2 {
        let mut verified = std::collections::HashSet::with_capacity(out.len());
        let mut take_edges: HashMap<(Option<&str>, Option<&str>), usize> = HashMap::new();
        for m in &out {
            verified.insert((m.i, m.j));
            let ta = packet.frames.get(m.i).and_then(|f| f.take.as_deref());
            let tb = packet.frames.get(m.j).and_then(|f| f.take.as_deref());
            if ta != tb {
                let key = if ta <= tb { (ta, tb) } else { (tb, ta) };
                *take_edges.entry(key).or_default() += 1;
            }
        }
        let (comp, deg) = component_ids(n, &out);
        let fallback_pairs: Vec<(usize, usize)> = pairs
            .iter()
            .copied()
            .filter(|&(i, j)| {
                if verified.contains(&(i, j)) {
                    return false;
                }
                if comp[i] != comp[j] || deg[i] < 3 || deg[j] < 3 {
                    return true;
                }
                let ta = packet.frames.get(i).and_then(|f| f.take.as_deref());
                let tb = packet.frames.get(j).and_then(|f| f.take.as_deref());
                if ta != tb {
                    let key = if ta <= tb { (ta, tb) } else { (tb, ta) };
                    return take_edges.get(&key).copied().unwrap_or(0) < 3;
                }
                false
            })
            .collect();
        if !fallback_pairs.is_empty() {
            let extra: Vec<MatchPair> = fallback_pairs
                .par_iter()
                .filter_map(|&(i, j)| verify_pair_fallback(packet, feats, &descs, i, j))
                .collect();
            out.extend(extra);
        }
    }
    out.sort_by_key(|m| (m.i, m.j));
    out
}

fn asift_wide_baseline_rescue(
    packet: &IngestedPacket,
    feats: &mut [FeatureSet],
    matches: &mut Vec<MatchPair>,
) {
    let n = feats.len();
    if !(2..=48).contains(&n) || packet.has_masks {
        return;
    }
    let (comp, deg) = component_ids(n, matches);
    let distinct_comps: std::collections::HashSet<usize> = comp.iter().copied().collect();
    let has_weak = deg.contains(&0);
    if distinct_comps.len() <= 1 && !has_weak && !matches.is_empty() {
        return;
    }
    // Augment disconnected or weakly connected views with affine-tilted (ASIFT) descriptors
    let need_views: Vec<usize> = (0..n).filter(|&i| deg[i] < 2 || distinct_comps.len() > 1).collect();
    let tilts: &[(f32, f32)] = &[(1.75, 0.0), (1.75, 60.0), (1.75, 120.0)];
    let added_per_view: Vec<(usize, Vec<Keypoint>)> = need_views
        .par_iter()
        .filter_map(|&vi| {
            let gray = packet.frame_gray(vi)?;
            let cy = 0.5 * (gray.h as f32 - 1.0);
            let mut extra = vec![];
            for &(tilt, phi) in tilts {
                let (warped, p) = affine_tilt_gray(&gray, tilt, phi);
                let (t, cp, sp, wcx, wcy, cx) = (p[0], p[1], p[2], p[3], p[4], p[5]);
                let kps = detect(&warped, None, 900);
                for mut kp in kps {
                    let dx = (kp.x - wcx) * t;
                    let dy = kp.y - wcy;
                    let ox = cp * dx + sp * dy + cx;
                    let oy = -sp * dx + cp * dy + cy;
                    if ox >= 1.0 && oy >= 1.0 && ox <= (gray.w - 2) as f32 && oy <= (gray.h - 2) as f32 {
                        kp.x = ox;
                        kp.y = oy;
                        extra.push(kp);
                    }
                }
            }
            Some((vi, extra))
        })
        .collect();

    for (vi, extra) in added_per_view {
        if extra.is_empty() {
            continue;
        }
        feats[vi].keypoints.extend(extra);
        if let Some(img) = packet.frame_rgb(vi) {
            let xy = feats[vi].keypoints.iter().map(|k| [k.x, k.y]).collect();
            let rgb = feats[vi].keypoints.iter().map(|k| img.sample(k.x as f64, k.y as f64)).collect();
            packet.remember_samples(vi, FrameSamples { xy, rgb });
        }
    }

    let existing: std::collections::HashSet<(usize, usize)> = matches.iter().map(|m| (m.i, m.j)).collect();
    if n > packet.frames.len() {
        return;
    }
    let descs: Vec<Vec<f32>> = feats.par_iter().map(|f| flat(&f.keypoints, usize::MAX)).collect();
    let mut cand_pairs = vec![];
    for i in 0..n {
        for j in (i + 1)..n {
            if existing.contains(&(i, j)) {
                continue;
            }
            if comp[i] != comp[j] || deg[i] == 0 || deg[j] == 0 {
                cand_pairs.push((i, j));
            }
        }
    }
    let rescued: Vec<MatchPair> = cand_pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            verify_pair_strict(packet, feats, &descs, i, j)
                .or_else(|| verify_pair_fallback(packet, feats, &descs, i, j))
        })
        .collect();
    matches.extend(rescued);
    matches.sort_by_key(|m| (m.i, m.j));
}

pub fn extract_and_match(packet: &IngestedPacket) -> crate::error::Result<(Vec<FeatureSet>, Vec<MatchPair>)> {
    let n = packet.frames.len();
    if n == 0 {
        return Err("features: no frames".into());
    }
    let cap = cap_for(n);
    let extracted: Vec<crate::error::Result<ColoredFeatures>> =
        (0..n).into_par_iter().map(|i| extract_frame(packet, i, cap)).collect();
    let mut feats = Vec::with_capacity(n);
    let mut failures = vec![];
    for (i, r) in extracted.into_iter().enumerate() {
        match r {
            Ok((kps, rgb)) => {
                packet
                    .remember_samples(i, FrameSamples { xy: kps.iter().map(|k| [k.x, k.y]).collect(), rgb });
                feats.push(FeatureSet { frame_idx: i, keypoints: kps });
            }
            Err(e) => {
                failures.push(format!("{}: {e}", packet.frames[i].id));
                feats.push(FeatureSet { frame_idx: i, keypoints: vec![] });
            }
        }
    }
    if failures.len() == n {
        return Err(crate::Error::InvalidInput(format!(
            "features: no frame could be read ({})",
            failures.join("; ")
        )));
    }
    let mut matches = match_features(packet, &feats);
    asift_wide_baseline_rescue(packet, &mut feats, &mut matches);
    if matches.is_empty() {
        return Err("features: no image pair passed geometric verification".into());
    }
    Ok((feats, matches))
}
