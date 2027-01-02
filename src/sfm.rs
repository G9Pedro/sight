//! Sparse reconstruction state, shared geometry and reconstruction entry point.

mod bootstrap;
mod bundle;
mod merge;
mod pose;
mod registration;
mod rotations;
mod shot_lenses;
mod tracks;
mod two_view;

pub use pose::{
    kabsch, p3p, real_roots, refine_pose, refine_pose_weighted, refine_pose_with_weights, PoseRefinement,
};
pub use rotations::{average_rotations_so3, log_so3};
pub use two_view::{
    decompose_essential, eight_point, midpoint_depths, pose_from_essential, ransac_epipolar, ray_angle,
    sampson2, to_essential, triangulate, RansacOut,
};

use crate::auto_types::{
    camera_center_from_w2c, CameraPose, FeatureSet, FrameKind, IngestedPacket, Intrinsics, MatchPair,
    SparseModel, Track3D,
};
use crate::ba;
use crate::geom::{cross, dot, mul3, mv3, norm, sub, tr3, unit};
use crate::scheduler::prelude::*;
use bootstrap::{attempt, rank_init_pairs_masked, self_calibrate_focal};
use merge::try_merge_component;
use tracks::build_tracks;

// Preserve the public SfM names while sharing geometry's storage conventions.
pub use crate::geom::{M3, V2, V3};

pub const IDENTITY: M3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
const NONE: u32 = u32::MAX;

fn scale3(a: &V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn col(m: &M3, j: usize) -> V3 {
    [m[j], m[3 + j], m[6 + j]]
}

fn from_cols(a: &V3, b: &V3, c: &V3) -> M3 {
    [a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2]]
}

pub fn det3(m: &M3) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

pub fn sym_eig3(m: &M3) -> ([f64; 3], [V3; 3]) {
    let mut a = *m;
    let mut v = IDENTITY;
    let scale = a.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
    for _ in 0..60 {
        let off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
        if off < 1e-30 * scale * scale {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[3 * p + q];
            if apq.abs() < 1e-300 {
                continue;
            }
            let theta = (a[3 * q + q] - a[3 * p + p]) / (2.0 * apq);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let akp = a[3 * k + p];
                let akq = a[3 * k + q];
                a[3 * k + p] = c * akp - s * akq;
                a[3 * k + q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let apk = a[3 * p + k];
                let aqk = a[3 * q + k];
                a[3 * p + k] = c * apk - s * aqk;
                a[3 * q + k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let vkp = v[3 * k + p];
                let vkq = v[3 * k + q];
                v[3 * k + p] = c * vkp - s * vkq;
                v[3 * k + q] = s * vkp + c * vkq;
            }
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&x, &y| a[4 * y].partial_cmp(&a[4 * x]).unwrap_or(std::cmp::Ordering::Equal));
    let vals = [a[4 * idx[0]], a[4 * idx[1]], a[4 * idx[2]]];
    let vecs = [col(&v, idx[0]), col(&v, idx[1]), col(&v, idx[2])];
    (vals, vecs)
}

fn any_perpendicular(u: &V3) -> V3 {
    let ax = if u[0].abs() < 0.6 {
        [1.0, 0.0, 0.0]
    } else if u[1].abs() < 0.6 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    unit(&cross(u, &ax))
}

pub fn svd3(a: &M3) -> (M3, V3, M3) {
    let ata = mul3(&tr3(a), a);
    let (_, ev) = sym_eig3(&ata);
    let v0 = unit(&ev[0]);
    let v1 = sub(&ev[1], &scale3(&v0, dot(&ev[1], &v0)));
    let v1 = if norm(&v1) > 1e-12 { unit(&v1) } else { any_perpendicular(&v0) };
    let v2 = cross(&v0, &v1);
    let av0 = mv3(a, &v0);
    let s0 = norm(&av0);
    let u0 = if s0 > 1e-300 { scale3(&av0, 1.0 / s0) } else { [1.0, 0.0, 0.0] };
    let av1 = mv3(a, &v1);
    let av1p = sub(&av1, &scale3(&u0, dot(&u0, &av1)));
    let s1 = norm(&av1p);
    let u1 = if s1 > 1e-14 * s0.max(1e-300) { scale3(&av1p, 1.0 / s1) } else { any_perpendicular(&u0) };
    let u2 = cross(&u0, &u1);
    let s2 = dot(&u2, &mv3(a, &v2));
    (from_cols(&u0, &u1, &u2), [s0, s1, s2], from_cols(&v0, &v1, &v2))
}

fn compose(u: &M3, s: &V3, v: &M3) -> M3 {
    let us = [
        u[0] * s[0],
        u[1] * s[1],
        u[2] * s[2],
        u[3] * s[0],
        u[4] * s[1],
        u[5] * s[2],
        u[6] * s[0],
        u[7] * s[1],
        u[8] * s[2],
    ];
    mul3(&us, &tr3(v))
}

fn frob_normalize(m: &M3) -> M3 {
    let n = m.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    m.map(|x| x / n)
}

pub(crate) fn frame_lens(packet: &IngestedPacket, k: &Intrinsics, i: usize) -> [f64; 7] {
    let frame = &packet.frames[i];
    let mut lens = lens_from_intrinsics(k, frame.width, frame.height);
    if let Some(&f) = packet.frame_focals_px.get(i) {
        lens[0] = f;
    }
    lens
}

pub fn lens_groups(packet: &IngestedPacket) -> Vec<usize> {
    if !packet.frame_focals_px.is_empty() {
        return (0..packet.frames.len()).collect();
    }
    let mut keys: Vec<(u32, u32, Option<&str>)> = vec![];
    packet
        .frames
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let k = (f.width, f.height, shot_lenses::lens_take(packet, i));
            match keys.iter().position(|x| *x == k) {
                Some(i) => i,
                None => {
                    keys.push(k);
                    keys.len() - 1
                }
            }
        })
        .collect()
}

pub fn lens_from_intrinsics(k: &Intrinsics, w: u32, h: u32) -> [f64; 7] {
    let s = if k.width > 0 && w > 0 { w as f64 / k.width as f64 } else { 1.0 };
    let sy = if k.height > 0 && h > 0 { h as f64 / k.height as f64 } else { 1.0 };
    [k.focal * s, (k.cx + 0.5) * s - 0.5, (k.cy + 0.5) * sy - 0.5, k.k1, k.k2, k.p1, k.p2]
}

#[derive(Clone)]
struct View {
    px: Vec<V2>,
    norm: Vec<V2>,
    track: Vec<u32>,
    lens: usize,
    reg: bool,
    r: M3,
    t: V3,
    fail_count: usize,
}

#[derive(Clone)]
struct Track {
    obs: Vec<(u32, u32)>,
    xyz: V3,
    has: bool,
    active: Vec<bool>,
    tried_with: u32,
    angle: f64,
    pnp_weight: f64,
}

#[derive(Clone)]
struct Recon {
    views: Vec<View>,
    take_id: Vec<usize>,
    time_key: Vec<f64>,
    has_time: Vec<bool>,
    lenses: Vec<[f64; 7]>,
    lens_aspects: Vec<f64>,
    focal_priors: Vec<f64>,
    lens_dims: Vec<(f64, f64)>,
    lens_known: bool,
    tracks: Vec<Track>,
    order: Vec<usize>,
    thr_px: f64,
    min_angle: f64,
    last_global: usize,
    seed: u64,
}

impl Recon {
    fn new(
        packet: &IngestedPacket,
        features: &[FeatureSet],
        tracks: &[Track],
        focal: Option<f64>,
        seed: u64,
    ) -> Recon {
        let n = packet.frames.len();
        let groups = lens_groups(packet);
        let ng = groups.iter().copied().max().map_or(0, |m| m + 1);
        let mut lenses = vec![[0.0; 7]; ng];
        let mut dims = vec![(1.0, 1.0); ng];
        for (fi, f) in packet.frames.iter().enumerate() {
            let g = groups[fi];
            dims[g] = (f.width as f64, f.height as f64);
            lenses[g] = match &packet.intrinsics {
                Some(k) => frame_lens(packet, k, fi),
                None => {
                    let d = f.width.max(f.height) as f64;
                    [
                        focal.unwrap_or(1.2 * d),
                        (f.width as f64 - 1.0) / 2.0,
                        (f.height as f64 - 1.0) / 2.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ]
                }
            };
        }
        let mut by_frame: Vec<Option<&FeatureSet>> = vec![None; n];
        for fs in features {
            if fs.frame_idx < n {
                by_frame[fs.frame_idx] = Some(fs);
            }
        }
        let mut views: Vec<View> = (0..n)
            .map(|i| {
                let px: Vec<V2> = by_frame[i]
                    .map(|fs| fs.keypoints.iter().map(|k| [k.x as f64, k.y as f64]).collect())
                    .unwrap_or_default();
                let m = px.len();
                View {
                    px,
                    norm: vec![],
                    track: vec![NONE; m],
                    lens: groups[i],
                    reg: false,
                    r: IDENTITY,
                    t: [0.0; 3],
                    fail_count: 0,
                }
            })
            .collect();
        for (ti, t) in tracks.iter().enumerate() {
            for &(f, k) in &t.obs {
                views[f as usize].track[k as usize] = ti as u32;
            }
        }
        let mut take_keys: Vec<Option<String>> = vec![];
        let mut take_id = Vec::with_capacity(n);
        let mut take_counts: Vec<usize> = vec![];
        let mut time_key = Vec::with_capacity(n);
        let mut has_time = Vec::with_capacity(n);
        for f in &packet.frames {
            let tid = match take_keys.iter().position(|k| *k == f.take) {
                Some(i) => i,
                None => {
                    take_keys.push(f.take.clone());
                    take_counts.push(0);
                    take_keys.len() - 1
                }
            };
            let ord = take_counts[tid];
            take_counts[tid] += 1;
            take_id.push(tid);
            time_key.push(f.timestamp_s.unwrap_or(ord as f64));
            has_time.push(f.timestamp_s.is_some() || f.take.is_some());
        }
        let d = packet.frames.iter().map(|f| f.width.max(f.height)).max().unwrap_or(1000) as f64;
        let thr_px = if packet.intrinsics.is_some() { (0.003 * d).max(2.0) } else { (0.006 * d).max(3.0) };
        let lens_aspects = vec![1.0; lenses.len()];
        let mut r = Recon {
            views,
            take_id,
            time_key,
            has_time,
            focal_priors: lenses.iter().map(|l| l[0]).collect(),
            lenses,
            lens_aspects,
            lens_dims: dims,
            lens_known: packet.intrinsics.is_some(),
            tracks: tracks.to_vec(),
            order: vec![],
            thr_px,
            min_angle: 1.5f64.to_radians(),
            last_global: 0,
            seed,
        };
        r.update_norm();
        r
    }

    fn update_norm(&mut self) {
        let lenses = self.lenses.clone();
        let aspects = self.lens_aspects.clone();
        self.views.par_iter_mut().for_each(|v| {
            let l = lenses[v.lens];
            let asp = aspects[v.lens];
            v.norm = v.px.iter().map(|p| ba::undistort_aspect(&l, asp, *p)).collect();
        });
    }

    fn focal(&self, v: usize) -> f64 {
        self.lenses[self.views[v].lens][0]
    }

    fn center(&self, v: usize) -> V3 {
        camera_center_from_w2c(&self.views[v].r, &self.views[v].t)
    }

    fn registered(&self) -> usize {
        self.order.len()
    }

    fn err_px(&self, v: usize, kp: usize, x: &V3) -> f64 {
        let view = &self.views[v];
        match ba::project_px_aspect(
            &view.r,
            &view.t,
            &self.lenses[view.lens],
            self.lens_aspects[view.lens],
            x,
        ) {
            Some(q) => (q[0] - view.px[kp][0]).hypot(q[1] - view.px[kp][1]),
            None => f64::INFINITY,
        }
    }

    fn max_angle(&self, x: &V3, views: &[usize]) -> f64 {
        let centers: Vec<V3> = views.iter().map(|&v| self.center(v)).collect();
        let mut best: f64 = 0.0;
        for a in 0..centers.len() {
            for b in a + 1..centers.len() {
                best = best.max(ray_angle(&centers[a], &centers[b], x));
            }
        }
        best
    }

    fn inlier_score(&self) -> f64 {
        let mut s = 0.0;
        for t in &self.tracks {
            if !t.has {
                continue;
            }
            for (k, o) in t.obs.iter().enumerate() {
                if t.active[k] {
                    let e = self.err_px(o.0 as usize, o.1 as usize, &t.xyz);
                    if e < 0.5 * self.thr_px {
                        s += 1.0;
                    }
                }
            }
        }
        s
    }

    fn mean_error(&self) -> f64 {
        let mut s = 0.0;
        let mut n = 0usize;
        for t in &self.tracks {
            if !t.has {
                continue;
            }
            for (k, o) in t.obs.iter().enumerate() {
                if t.active[k] {
                    let e = self.err_px(o.0 as usize, o.1 as usize, &t.xyz);
                    if e.is_finite() {
                        s += e;
                        n += 1;
                    }
                }
            }
        }
        if n > 0 {
            s / n as f64
        } else {
            f64::NAN
        }
    }
}

fn cache_keypoints(packet: &IngestedPacket, features: &[FeatureSet]) {
    for fs in features {
        if fs.frame_idx >= packet.frames.len() {
            continue;
        }
        let fresh = packet.cached_samples(fs.frame_idx).is_none_or(|s| {
            s.xy.len() != fs.keypoints.len()
                || s.xy.iter().zip(&fs.keypoints).any(|(a, k)| a[0] != k.x || a[1] != k.y)
        });
        if fresh {
            packet.remember_samples(
                fs.frame_idx,
                crate::features::FrameSamples {
                    xy: fs.keypoints.iter().map(|k| [k.x, k.y]).collect(),
                    rgb: vec![[128, 128, 128]; fs.keypoints.len()],
                },
            );
        }
    }
}

pub fn reconstruct_sparse(
    packet: &IngestedPacket,
    features: &[FeatureSet],
    matches: &[MatchPair],
) -> crate::error::Result<SparseModel> {
    let n = packet.frames.len();
    if n < 2 {
        return Err(crate::Error::Geometry(format!("sfm: {n} frames; need at least two")));
    }
    cache_keypoints(packet, features);
    let mut kp_counts = vec![0usize; n];
    for fs in features {
        if fs.frame_idx < n {
            kp_counts[fs.frame_idx] = fs.keypoints.len();
        }
    }
    let tracks = build_tracks(n, &kp_counts, matches);
    if tracks.is_empty() {
        return Err("sfm: no feature tracks".into());
    }
    let mut notes = vec![format!("{} tracks from {} verified pairs", tracks.len(), matches.len())];
    let known = packet.intrinsics.is_some();
    let d = packet.frames.iter().map(|f| f.width.max(f.height)).max().unwrap_or(1) as f64;
    let focal = if known {
        None
    } else {
        let sc = self_calibrate_focal(packet, matches);
        let mut cands: Vec<f64> = vec![];
        if let Some(f) = sc {
            cands.push(f);
        }
        // Evaluate the median tagged field of view against image evidence.
        // Keep the geometric candidates even if metadata is stale after cropping.
        let mut tagged: Vec<_> = packet
            .frames
            .iter()
            .enumerate()
            .filter_map(|(i, frame)| {
                Some(packet.focal_hint(i)? * d / frame.width.max(frame.height).max(1) as f64)
            })
            .collect();
        tagged.sort_by(f64::total_cmp);
        if let Some(&f) = tagged.get(tagged.len() / 2) {
            notes.push(format!("lens metadata: {} frames, median focal seed {f:.1} px", tagged.len()));
            if cands.iter().all(|c| (c / f - 1.0).abs() > 0.001) {
                cands.push(f);
            }
        }
        for k in [0.6, 0.85, 1.2, 1.7] {
            let f = k * d;
            if sc.is_none_or(|c| (c / f - 1.0).abs() > 0.12)
                && cands.iter().all(|c| (c / f - 1.0).abs() > 0.001)
            {
                cands.push(f);
            }
        }
        let probe = 6.min(n);
        let results: Vec<(f64, f64, usize, f64)> = cands
            .par_iter()
            .map(|&f| {
                let base = Recon::new(packet, features, &tracks, Some(f), 17);
                let pairs = rank_init_pairs_masked(&base, matches, None, 24);
                match attempt(&base, matches, &pairs, probe, false, 2, None) {
                    Some((mut rc, _)) => {
                        rc.polish(false);
                        let err = rc.mean_error();
                        (f, rc.inlier_score(), rc.registered(), if err.is_finite() { err } else { 1e9 })
                    }
                    None => (f, 0.0, 0, 1e9),
                }
            })
            .collect();
        let max_score = results.iter().map(|x| x.1).fold(0.0f64, f64::max);
        let best = results
            .iter()
            .copied()
            .filter(|x| x.1 >= 0.985 * max_score && x.1 > 0.0)
            .min_by(|a, b| a.3.total_cmp(&b.3));
        notes.push(format!(
            "focal seeds: {}",
            results
                .iter()
                .map(|(f, s, r, _)| format!("{f:.0}px score {s:.0} views {r}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        if let Some(f) = sc {
            notes.push(format!("self-calibrated focal {f:.1} px"));
        }
        Some(best.map(|b| b.0).unwrap_or(sc.unwrap_or(1.2 * d)))
    };
    let base = Recon::new(packet, features, &tracks, focal, 17);
    let pairs = rank_init_pairs_masked(&base, matches, None, 60);
    if pairs.is_empty() {
        return Err("sfm: no image pair has enough parallax and inliers to initialise".into());
    }
    let (mut rc, init_k) = attempt(&base, matches, &pairs, n, !known, 6, None)
        .ok_or("sfm: every initial pair failed to triangulate")?;
    rc.polish(!known);
    for _ in 0..3 {
        let before = rc.registered();
        for v in rc.views.iter_mut() {
            v.fail_count = 0;
        }
        rc.grow(n, !known, 10);
        if rc.registered() == before {
            break;
        }
        rc.polish(!known);
    }
    if rc.registered() < n {
        let mut components: Vec<(Recon, usize)> = vec![(rc, init_k)];
        let mut assigned: Vec<bool> = components[0].0.views.iter().map(|v| v.reg).collect();
        for _ in 0..6 {
            let rem_mask: Vec<bool> = assigned.iter().map(|&a| !a).collect();
            if rem_mask.iter().filter(|&&a| a).count() < 2 {
                break;
            }
            let mut sub_base = base.clone();
            let shared_calibrated = !known && components[0].0.lenses.len() == sub_base.lenses.len();
            if shared_calibrated {
                sub_base.lenses = components[0].0.lenses.clone();
                sub_base.lens_aspects = components[0].0.lens_aspects.clone();
                sub_base.focal_priors = sub_base.lenses.iter().map(|l| l[0]).collect();
                sub_base.update_norm();
            }
            let sub_lens_free = !known && (!shared_calibrated || components[0].0.lacks_lens_for(&rem_mask));
            let sub_pairs = rank_init_pairs_masked(&sub_base, matches, Some(&rem_mask), 40);
            let Some((mut sub_rc, sub_k)) =
                attempt(&sub_base, matches, &sub_pairs, n, sub_lens_free, 3, Some(&rem_mask))
            else {
                break;
            };
            sub_rc.polish(sub_lens_free);
            for _ in 0..2 {
                let before = sub_rc.registered();
                for v in sub_rc.views.iter_mut() {
                    v.fail_count = 0;
                }
                sub_rc.grow_masked(n, sub_lens_free, 10, Some(&rem_mask));
                if sub_rc.registered() == before {
                    break;
                }
                sub_rc.polish(sub_lens_free);
            }
            if sub_rc.registered() < 2 {
                break;
            }
            for (v, view) in sub_rc.views.iter().enumerate() {
                if view.reg {
                    assigned[v] = true;
                }
            }
            components.push((sub_rc, sub_k));
        }
        if components.len() > 1 {
            let sizes: Vec<usize> = components.iter().map(|c| c.0.registered()).collect();
            notes.push(format!(
                "multi-component init produced {} components with view counts {:?}",
                components.len(),
                sizes
            ));
            components.sort_by(|a, b| {
                b.0.registered()
                    .cmp(&a.0.registered())
                    .then(b.0.inlier_score().total_cmp(&a.0.inlier_score()))
            });
            let (mut main_rc, main_k) = components.remove(0);
            let mut others = components;
            loop {
                let mut best_merge: Option<(usize, Recon, usize, f64)> = None;
                for (idx, (other, _)) in others.iter().enumerate() {
                    if let Some((merged, nbridge, scale)) =
                        try_merge_component(&main_rc, other, features, matches, !known, &mut notes)
                    {
                        if best_merge.as_ref().is_none_or(|b| nbridge > b.2) {
                            best_merge = Some((idx, merged, nbridge, scale));
                        }
                    }
                }
                if let Some((idx, merged, nbridge, scale)) = best_merge {
                    let added_views = merged.registered().saturating_sub(main_rc.registered());
                    notes.push(format!(
                        "merged component (+{added_views} views, {nbridge} bridge tracks, scale {scale:.3})"
                    ));
                    main_rc = merged;
                    for v in &mut main_rc.views {
                        if !v.reg {
                            v.fail_count = 0;
                        }
                    }
                    others.remove(idx);
                } else {
                    break;
                }
            }
            for v in &mut main_rc.views {
                if !v.reg {
                    v.fail_count = 0;
                }
            }
            for _ in 0..2 {
                let before = main_rc.registered();
                main_rc.grow(n, !known, 8);
                if main_rc.registered() == before {
                    break;
                }
                main_rc.polish(!known);
            }
            rc = main_rc;
            let m = &matches[main_k];
            notes.push(format!(
                "primary component initial pair {} / {}",
                packet.frames[m.i].id, packet.frames[m.j].id
            ));
        } else {
            rc = components.remove(0).0;
        }
    }
    if known && packet.has_masks {
        let mut support = vec![0; n];
        for t in rc.tracks.iter().filter(|t| t.has) {
            for (&(f, k), &active) in t.obs.iter().zip(&t.active) {
                if active && rc.err_px(f as usize, k as usize, &t.xyz) <= 1.5 {
                    support[f as usize] += 1;
                }
            }
        }
        if rc.order.iter().any(|&f| support[f] < 20) {
            return Err("sfm: insufficient well-projected tracks for masked camera poses".into());
        }
    }
    for _ in 0..2 {
        let (added, nearby) = rc.complete_tracks(features);
        notes.push(format!("guided completion attached {added} observations from {nearby} projected track-view pairs with unused keypoints within 3 px"));
        if added == 0 {
            break;
        }
        rc.run_ba_with_huber(true, None, !known, 40, 1.0);
        rc.filter();
    }
    if rc.registered() < n {
        for v in &mut rc.views {
            if !v.reg {
                v.fail_count = 0;
            }
        }
        let before = rc.registered();
        rc.grow(n, !known, 8);
        if rc.registered() > before {
            rc.polish(!known);
            let _ = rc.complete_tracks(features);
            rc.run_ba_with_huber(true, None, !known, 40, 1.0);
            rc.filter();
        }
    }
    let m = &matches[init_k];
    notes.push(format!("initial pair {} / {}", packet.frames[m.i].id, packet.frames[m.j].id));
    notes.push(format!("registered {} of {} views", rc.registered(), n));
    let mut poses = vec![];
    for (i, f) in packet.frames.iter().enumerate() {
        let v = &rc.views[i];
        let l = rc.lenses[v.lens];
        let asp = rc.lens_aspects[v.lens];
        poses.push(CameraPose {
            frame_idx: i,
            id: f.id.clone(),
            r_w2c: if v.reg { v.r } else { IDENTITY },
            t_w2c: if v.reg { v.t } else { [0.0; 3] },
            focal: l[0],
            focal_y: l[0] * asp,
            cx: l[1],
            cy: l[2],
            k1: l[3],
            k2: l[4],
            p1: l[5],
            p2: l[6],
            cov_center: [0.0; 9],
            registered: v.reg,
        });
    }
    let samples: Vec<Option<std::sync::Arc<crate::features::FrameSamples>>> =
        (0..packet.frames.len()).map(|i| packet.cached_samples(i)).collect();
    let mut out_tracks = vec![];
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for t in &rc.tracks {
        if !t.has {
            continue;
        }
        let mut obs = vec![];
        let mut errs = vec![];
        for (k, o) in t.obs.iter().enumerate() {
            if t.active[k] {
                obs.push((o.0 as usize, o.1 as usize));
                errs.push(rc.err_px(o.0 as usize, o.1 as usize, &t.xyz));
            }
        }
        if obs.len() < 2 {
            continue;
        }
        let rgb =
            samples[obs[0].0].as_ref().and_then(|s| s.rgb.get(obs[0].1).copied()).unwrap_or([128, 128, 128]);
        let mean = errs.iter().sum::<f64>() / errs.len() as f64;
        sum += errs.iter().sum::<f64>();
        cnt += errs.len();
        out_tracks.push(Track3D { xyz: t.xyz, rgb, cov: [0.0; 9], reproj_err_px: mean, obs });
    }
    let l0 = rc.lenses[0];
    let fy0 = l0[0] * rc.lens_aspects[0];
    notes.push(format!(
        "sfm lens: focal {:.1}/{:.1} px, principal ({:.1}, {:.1}), k1 {:.4}, k2 {:.4}",
        l0[0], fy0, l0[1], l0[2], l0[3], l0[4]
    ));
    notes.extend(rc.lens_summary());
    let mean = if cnt > 0 { sum / cnt as f64 } else { rc.mean_error() };
    Ok(SparseModel {
        poses,
        inlier_tracks: out_tracks.len(),
        tracks: out_tracks,
        frame: FrameKind::ArbitraryScale,
        mean_reproj_px: mean,
        notes,
    })
}
