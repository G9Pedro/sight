//! Filter pair proposals using appearance, local motion and epipolar geometry.

struct MatchTables<'a> {
    ka: &'a [Keypoint],
    kb: &'a [Keypoint],
    pa: &'a [V2],
    pb: &'a [V2],
    rows: &'a [RowBest],
    cols: &'a [RowBest],
}

struct ViewPair<'a> {
    i: usize,
    j: usize,
    pa: &'a [V2],
    pb: &'a [V2],
}

use super::similarity::{match_tables, mutual_ratio_matches};
use super::RowBest;
use crate::auto_types::{FeatureSet, IngestedPacket, Keypoint, MatchPair};
use crate::scheduler::prelude::*;
use crate::sfm::{ransac_epipolar, sampson2, M3, V2};

fn wrap_angle(mut a: f32) -> f32 {
    while a > std::f32::consts::PI {
        a -= 2.0 * std::f32::consts::PI;
    }
    while a < -std::f32::consts::PI {
        a += 2.0 * std::f32::consts::PI;
    }
    a
}

fn dominant_ori_scale(
    ka: &[Keypoint],
    kb: &[Keypoint],
    cands: &[(u32, u32, f32)],
    ang_tol: f32,
    scale_tol: f32,
) -> (f32, f32, Vec<(u32, u32, f32)>) {
    if cands.is_empty() {
        return (0.0, 1.0, vec![]);
    }
    let mut bins = [0usize; 36];
    for &(i, j, _) in cands {
        let da = wrap_angle(kb[j as usize].angle - ka[i as usize].angle);
        let b = ((da + std::f32::consts::PI) / (2.0 * std::f32::consts::PI) * 36.0).floor() as isize;
        bins[b.rem_euclid(36) as usize] += 1;
    }
    let mut best_bin = 0usize;
    let mut best_sum = 0usize;
    for b in 0..36 {
        let s = bins[(b + 35) % 36] + bins[b] + bins[(b + 1) % 36];
        if s > best_sum {
            best_sum = s;
            best_bin = b;
        }
    }
    let a0 = (best_bin as f32 + 0.5) / 36.0 * 2.0 * std::f32::consts::PI - std::f32::consts::PI;
    let mut logs: Vec<f32> = cands
        .iter()
        .filter(|&&(i, j, _)| wrap_angle(kb[j as usize].angle - ka[i as usize].angle - a0).abs() <= ang_tol)
        .filter_map(|&(i, j, _)| {
            let sa = ka[i as usize].scale;
            let sb = kb[j as usize].scale;
            (sa > 1e-4 && sb > 1e-4).then(|| (sb / sa).log2())
        })
        .collect();
    logs.sort_by(|a, b| a.total_cmp(b));
    let ls0 = logs.get(logs.len() / 2).copied().unwrap_or(0.0);
    let kept: Vec<(u32, u32, f32)> = cands
        .iter()
        .copied()
        .filter(|&(i, j, _)| {
            let da = wrap_angle(kb[j as usize].angle - ka[i as usize].angle - a0).abs();
            let sa = ka[i as usize].scale.max(1e-4);
            let sb = kb[j as usize].scale.max(1e-4);
            let ls = (sb / sa).log2();
            da <= ang_tol && (ls - ls0).abs() <= scale_tol
        })
        .collect();
    (a0, 2f32.powf(ls0), kept)
}

fn spread_ok(pts: &[V2], diag: f64) -> bool {
    if pts.len() < 4 {
        return false;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
    let (mut minx, mut maxx, mut miny, mut maxy) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for p in pts {
        minx = minx.min(p[0]);
        maxx = maxx.max(p[0]);
        miny = miny.min(p[1]);
        maxy = maxy.max(p[1]);
        let dx = p[0] - mx;
        let dy = p[1] - my;
        cxx += dx * dx / n;
        cxy += dx * dy / n;
        cyy += dy * dy / n;
    }
    if (maxx - minx).hypot(maxy - miny) < 0.12 * diag {
        return false;
    }
    let tr = cxx + cyy;
    let disc = ((cxx - cyy).powi(2) + 4.0 * cxy * cxy).sqrt();
    let lam_min = 0.5 * (tr - disc).max(0.0);
    lam_min.sqrt() >= 0.015 * diag
}

fn local_motion_filter(
    pa: &[V2],
    pb: &[V2],
    cands: &[(u32, u32, f32)],
    a0: f32,
    sc0: f32,
    diag: f64,
    min_nb: usize,
) -> Vec<(u32, u32, f32)> {
    let (ca, sa) = ((a0 as f64).cos(), (a0 as f64).sin());
    let sc = sc0 as f64;
    let pts1: Vec<V2> = cands.iter().map(|c| pa[c.0 as usize]).collect();
    let pts2: Vec<V2> = cands.iter().map(|c| pb[c.1 as usize]).collect();
    let shifts: Vec<V2> = pts1
        .iter()
        .zip(&pts2)
        .map(|(a, b)| {
            let rx = sc * (ca * a[0] - sa * a[1]);
            let ry = sc * (sa * a[0] + ca * a[1]);
            [b[0] - rx, b[1] - ry]
        })
        .collect();
    let rad2 = (0.18 * diag).powi(2);
    let tol2 = (0.045 * diag).powi(2);
    let min_sep2 = 9.0;
    let mut kept = vec![];
    for i in 0..cands.len() {
        let mut agree = 0usize;
        for j in 0..cands.len() {
            if i == j {
                continue;
            }
            let d1 = (pts1[i][0] - pts1[j][0]).powi(2) + (pts1[i][1] - pts1[j][1]).powi(2);
            let d2 = (pts2[i][0] - pts2[j][0]).powi(2) + (pts2[i][1] - pts2[j][1]).powi(2);
            if d1 <= min_sep2 || d2 <= min_sep2 || d1 > rad2 {
                continue;
            }
            let s2 = (shifts[i][0] - shifts[j][0]).powi(2) + (shifts[i][1] - shifts[j][1]).powi(2);
            if s2 <= tol2 {
                agree += 1;
                if agree >= min_nb {
                    break;
                }
            }
        }
        if agree >= min_nb {
            kept.push(cands[i]);
        }
    }
    kept
}

pub(super) fn select_pairs(packet: &IngestedPacket, n: usize, previews: &[Vec<f32>]) -> Vec<(usize, usize)> {
    let mut set: std::collections::BTreeSet<(usize, usize)> = std::collections::BTreeSet::new();
    let all: Vec<(usize, usize)> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect();
    if n <= 40 {
        return all;
    }
    let counts: Vec<usize> =
        all.par_iter().map(|&(i, j)| mutual_ratio_matches(&previews[i], &previews[j], 0.82).len()).collect();
    let mut per = vec![Vec::new(); n];
    let mut per_cross = vec![Vec::new(); n];
    for ((i, j), count) in all.into_iter().zip(counts) {
        if j - i <= 8 {
            set.insert((i, j));
        }
        per[i].push((count, j));
        per[j].push((count, i));
        let ta = packet.frames.get(i).and_then(|f| f.take.as_deref());
        let tb = packet.frames.get(j).and_then(|f| f.take.as_deref());
        if ta != tb {
            per_cross[i].push((count, j));
            per_cross[j].push((count, i));
        }
    }
    for (i, v) in per.iter_mut().enumerate() {
        v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(_, j) in v.iter().take(16) {
            set.insert((i.min(j), i.max(j)));
        }
    }
    for (i, v) in per_cross.iter_mut().enumerate() {
        v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(c, j) in v.iter().take(6) {
            if c >= 4 {
                set.insert((i.min(j), i.max(j)));
            }
        }
    }
    set.into_iter().collect()
}

fn f_from_e(e: &M3, la: &[f64; 7], lb: &[f64; 7]) -> M3 {
    let kinv = |l: &[f64; 7]| -> M3 {
        [1.0 / l[0], 0.0, -l[1] / l[0], 0.0, 1.0 / l[0], -l[2] / l[0], 0.0, 0.0, 1.0]
    };
    let ka = kinv(la);
    let kb = kinv(lb);
    let f = crate::geom::mul3(&crate::geom::mul3(&crate::geom::tr3(&kb), e), &ka);
    let n = f.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
    f.map(|v| v / n)
}

fn finalize_unmasked_pair(
    packet: &IngestedPacket,
    ViewPair { i, j, pa, pb }: ViewPair<'_>,
    mut corr: Vec<[u32; 2]>,
    fm: M3,
    thr: f64,
    seed: u64,
) -> Option<MatchPair> {
    corr.sort_unstable();
    let c1: Vec<V2> = corr.iter().map(|c| pa[c[0] as usize]).collect();
    let c2: Vec<V2> = corr.iter().map(|c| pb[c[1] as usize]).collect();
    let fm = crate::sfm::eight_point(&c1, &c2, false)
        .filter(|f| c1.iter().zip(&c2).filter(|(a, b)| sampson2(f, a, b) < thr * thr).count() >= corr.len())
        .unwrap_or(fm);
    let mut pair = MatchPair { i, j, correspondences: corr, inlier_f: Some(fm), inlier_e: None };
    if let Some(k) = &packet.intrinsics {
        let la = crate::sfm::frame_lens(packet, k, i);
        let lb = crate::sfm::frame_lens(packet, k, j);
        let n1: Vec<V2> =
            pair.correspondences.iter().map(|c| crate::ba::undistort(&la, pa[c[0] as usize])).collect();
        let n2: Vec<V2> =
            pair.correspondences.iter().map(|c| crate::ba::undistort(&lb, pb[c[1] as usize])).collect();
        let f = 0.5 * (la[0] + lb[0]);
        if let Some(es) = ransac_epipolar(&n1, &n2, thr / f, seed ^ 0xe, true, 1000) {
            if es.count >= 15 {
                pair.correspondences = pair
                    .correspondences
                    .iter()
                    .zip(&es.inliers)
                    .filter(|(_, &ok)| ok)
                    .map(|(c, _)| *c)
                    .collect();
                pair.inlier_e = Some(es.model);
                pair.inlier_f = Some(f_from_e(&es.model, &la, &lb));
            } else {
                return None;
            }
        }
    }
    Some(pair)
}

fn verify_high_sim_fallback(
    packet: &IngestedPacket,
    MatchTables { ka, kb, pa, pb, rows, cols }: MatchTables<'_>,
    i: usize,
    j: usize,
    seed: u64,
) -> Option<MatchPair> {
    let mut muts: Vec<(u32, u32, f32)> = vec![];
    for (u, r) in rows.iter().enumerate() {
        let v = r.j as usize;
        if cols[v].j as usize == u && r.s1 >= 0.84 {
            muts.push((u as u32, v as u32, r.s1));
        }
    }
    if muts.len() < 16 {
        return None;
    }
    let (a0, sc0, filt) = dominant_ori_scale(ka, kb, &muts, 32f32.to_radians(), 1.2);
    if filt.len() < 16 {
        return None;
    }
    let d = packet.frames[i].width.max(packet.frames[i].height) as f64;
    let diag = (packet.frames[i].width as f64).hypot(packet.frames[i].height as f64);
    let mut coherent = local_motion_filter(pa, pb, &filt, a0, sc0, diag, 4);
    if coherent.len() < 16 {
        return None;
    }
    coherent.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    let top_n = coherent.len().min(260);
    let pool = &coherent[..top_n];
    let p1: Vec<V2> = pool.iter().map(|c| pa[c.0 as usize]).collect();
    let p2: Vec<V2> = pool.iter().map(|c| pb[c.1 as usize]).collect();
    let thr = (0.0035 * d).max(1.5);
    let thr2 = thr * thr;
    let mut best_f: Option<(M3, usize)> = None;
    for cap in [pool.len().min(60), pool.len()] {
        if cap < 16 {
            continue;
        }
        if let Some(rs) = ransac_epipolar(
            &p1[..cap],
            &p2[..cap],
            thr,
            seed ^ (cap as u64).wrapping_mul(0x9e37),
            false,
            2500,
        ) {
            let cnt = p1.iter().zip(&p2).filter(|(a, b)| sampson2(&rs.model, a, b) < thr2).count();
            if best_f.is_none_or(|b| cnt > b.1) {
                best_f = Some((rs.model, cnt));
            }
        }
    }
    let (fm, _) = best_f?;
    let inl_epi: Vec<(u32, u32, f32)> = coherent
        .iter()
        .copied()
        .filter(|c| sampson2(&fm, &pa[c.0 as usize], &pb[c.1 as usize]) < thr2)
        .collect();
    let mut inl = local_motion_filter(pa, pb, &inl_epi, a0, sc0, diag, 3);
    if inl.len() < 16 {
        return None;
    }
    inl.sort_by(|a, b| a.2.total_cmp(&b.2));
    let med_sim = inl[inl.len() / 2].2;
    if med_sim < 0.87 {
        return None;
    }
    let corr: Vec<[u32; 2]> = inl.iter().map(|c| [c.0, c.1]).collect();
    let c1: Vec<V2> = corr.iter().map(|c| pa[c[0] as usize]).collect();
    let c2: Vec<V2> = corr.iter().map(|c| pb[c[1] as usize]).collect();
    if !spread_ok(&c1, diag) || !spread_ok(&c2, diag) {
        return None;
    }
    finalize_unmasked_pair(packet, ViewPair { i, j, pa, pb }, corr, fm, thr, seed ^ 0x22)
}

pub(super) fn verify_pair_strict_with_tables(
    packet: &IngestedPacket,
    feats: &[FeatureSet],
    rows: &[RowBest],
    cols: &[RowBest],
    i: usize,
    j: usize,
) -> Option<MatchPair> {
    let masked = packet.has_masks && [i, j].iter().all(|&v| packet.masks.get(v).is_some_and(Option::is_some));
    if rows.is_empty() || cols.is_empty() {
        return None;
    }
    let ratio = if masked { 0.84f32 } else { 0.80f32 };
    let r2 = ratio * ratio;
    let nb = cols.len();
    let mut tent: Vec<[u32; 2]> = vec![];
    for (u, r) in rows.iter().enumerate() {
        let v = r.j as usize;
        if cols[v].j as usize != u {
            continue;
        }
        let d1a = (2.0 - 2.0 * r.s1).max(0.0);
        let d2a = (2.0 - 2.0 * r.s2).max(0.0);
        if nb == 1 || d1a < r2 * d2a {
            tent.push([u as u32, v as u32]);
        }
    }
    if tent.len() < 15 {
        return None;
    }
    let ka = &feats[i].keypoints;
    let kb = &feats[j].keypoints;
    let pa: Vec<V2> = ka.iter().map(|k| [k.x as f64, k.y as f64]).collect();
    let pb: Vec<V2> = kb.iter().map(|k| [k.x as f64, k.y as f64]).collect();
    let d = packet.frames[i].width.max(packet.frames[i].height) as f64;
    let thr = (0.005 * d).max(2.0);
    let seed = 0x5eed ^ ((i as u64) << 32) ^ j as u64;
    let t1: Vec<V2> = tent.iter().map(|c| pa[c[0] as usize]).collect();
    let t2: Vec<V2> = tent.iter().map(|c| pb[c[1] as usize]).collect();
    if let Some(k) = packet.intrinsics.as_ref().filter(|_| masked) {
        let la = crate::sfm::frame_lens(packet, k, i);
        let lb = crate::sfm::frame_lens(packet, k, j);
        let n1: Vec<_> = t1.iter().map(|p| crate::ba::undistort(&la, *p)).collect();
        let n2: Vec<_> = t2.iter().map(|p| crate::ba::undistort(&lb, *p)).collect();
        let es = ransac_epipolar(&n1, &n2, 1.5 / la[0].max(lb[0]), seed, true, 2500)?;
        if es.count < 15 {
            return None;
        }
        let correspondences =
            tent.into_iter().zip(es.inliers).filter_map(|(c, ok)| ok.then_some(c)).collect();
        return Some(MatchPair {
            i,
            j,
            correspondences,
            inlier_f: Some(f_from_e(&es.model, &la, &lb)),
            inlier_e: Some(es.model),
        });
    }
    let rs = ransac_epipolar(&t1, &t2, thr, seed, false, 2000)?;
    if rs.count < 15 {
        return None;
    }
    let corr: Vec<[u32; 2]> = tent.iter().zip(&rs.inliers).filter(|(_, &ok)| ok).map(|(c, _)| *c).collect();
    if !masked && corr.len() < 22 {
        let cands: Vec<(u32, u32, f32)> = corr.iter().map(|c| (c[0], c[1], 1.0)).collect();
        let (_, _, ori_ok) = dominant_ori_scale(ka, kb, &cands, 40f32.to_radians(), 1.5);
        let tight = corr
            .iter()
            .filter(|c| sampson2(&rs.model, &pa[c[0] as usize], &pb[c[1] as usize]) < 0.25 * thr * thr)
            .count();
        if ori_ok.len() * 2 < corr.len() || tight < 10 {
            return None;
        }
    }
    finalize_unmasked_pair(packet, ViewPair { i, j, pa: &pa, pb: &pb }, corr, rs.model, thr, seed)
}

pub(super) fn verify_pair_strict(
    packet: &IngestedPacket,
    feats: &[FeatureSet],
    descs: &[Vec<f32>],
    i: usize,
    j: usize,
) -> Option<MatchPair> {
    let (rows, cols) = match_tables(&descs[i], &descs[j]);
    verify_pair_strict_with_tables(packet, feats, &rows, &cols, i, j)
}

pub(super) fn verify_pair_fallback(
    packet: &IngestedPacket,
    feats: &[FeatureSet],
    descs: &[Vec<f32>],
    i: usize,
    j: usize,
) -> Option<MatchPair> {
    let masked = packet.has_masks && [i, j].iter().all(|&v| packet.masks.get(v).is_some_and(Option::is_some));
    if masked {
        return None;
    }
    let (rows, cols) = match_tables(&descs[i], &descs[j]);
    if rows.is_empty() || cols.is_empty() {
        return None;
    }
    let ka = &feats[i].keypoints;
    let kb = &feats[j].keypoints;
    let pa: Vec<V2> = ka.iter().map(|k| [k.x as f64, k.y as f64]).collect();
    let pb: Vec<V2> = kb.iter().map(|k| [k.x as f64, k.y as f64]).collect();
    let seed = 0x5eed ^ ((i as u64) << 32) ^ j as u64;
    verify_high_sim_fallback(
        packet,
        MatchTables { ka, kb, pa: &pa, pb: &pb, rows: &rows, cols: &cols },
        i,
        j,
        seed,
    )
}
