//! Masked feature matching and staged silhouette pose refinement.

type FeatureMatches = Vec<(u8, u32, u32)>;
type IndexedPair = (usize, usize, FeatureMatches);
type PairMatches = ((usize, usize), Vec<(V2, V2)>, FeatureMatches);
pub type Recarve<'a> = dyn FnMut(&[CameraPose]) -> Vec<(V3, V3)> + 'a;

mod bundle;
mod foreground;
mod geometry;
mod objective;
mod orbit;
mod registration;
mod tracks;

use crate::auto_types::{CameraPose, FeatureSet, IngestedPacket, MaskImage};
use crate::features::{clahe, mutual_ratio_matches, Gray};
use crate::geom::{add, dot, norm, sub, unit, V2, V3};
use crate::hull::MaskField;
use crate::scheduler::prelude::*;
use bundle::{run_joint_ba, Round};
use foreground::{crop_gray, detect_cropped_dog, extract_pre_fg_features, highpass_gray, mask_bbox};
use geometry::{feature_reproj_stats, hull_symmetry, mask_support, outer_envelope, support_dirs};
use objective::LossKind;
use orbit::fit_camera_sphere;
use registration::{register_views, Registration};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use tracks::{build_clean_tracks, guided_complete_tracks, polish_tracks_photometric, prune_tracks};

const SUPPORT_DIRS: usize = 64;

/// Measurements and pose anchors held fixed through all adjustment rounds.
struct Constraints<'a> {
    poses_ref: &'a [CameraPose],
    locked: &'a [bool],
    deadzone_rad: f64,
    sdirs: &'a [V2; SUPPORT_DIRS],
    obs_sup: &'a [[f64; SUPPORT_DIRS]],
    fields: &'a [Option<MaskField>],
    grays: &'a [Arc<Gray>],
    up: &'a V3,
}

struct ForegroundView {
    gray: Arc<Gray>,
    field: Option<MaskField>,
    equalized: (Vec<V2>, Vec<f32>),
    highpass: (Vec<V2>, Vec<f32>),
    support: [f64; SUPPORT_DIRS],
}

fn percentile(values: &mut [f64], fraction: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * fraction).round() as usize]
}

fn inv3_mat(a: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if det.abs() < 1e-18 || !det.is_finite() {
        return None;
    }
    let inv_d = 1.0 / det;
    let c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]);
    let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
    let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    let c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]);
    let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    Some([
        [c00 * inv_d, c10 * inv_d, c20 * inv_d],
        [c01 * inv_d, c11 * inv_d, c21 * inv_d],
        [c02 * inv_d, c12 * inv_d, c22 * inv_d],
    ])
}

#[derive(Clone)]
struct BaTrack {
    xyz: V3,
    src: u8,
    obs: Vec<(usize, u32, V2)>,
    weights: Vec<f64>,
}

fn refreshed_hull(surface: &[(V3, V3)], initial_radius: f64) -> Option<(Vec<V3>, V3, f64)> {
    if surface.len() < 100 {
        return None;
    }
    let center = surface.iter().fold([0.0; 3], |acc, (p, _)| add(&acc, p, 1.0 / surface.len() as f64));
    let radius = surface.iter().map(|(p, _)| norm(&sub(p, &center))).fold(0.0_f64, f64::max) * 1.15;
    Some((outer_envelope(surface, center), center, radius.max(initial_radius * 0.5)))
}

pub fn refine_silhouette_poses(
    packet: &IngestedPacket,
    poses: &mut [CameraPose],
    locked: &[bool],
    surface: &[(V3, V3)],
    pre_features: Option<&[FeatureSet]>,
    notes: &mut Vec<String>,
) -> bool {
    refine_silhouette_poses_with_recarve(packet, poses, locked, surface, pre_features, None, notes)
}

pub fn refine_silhouette_poses_with_recarve(
    packet: &IngestedPacket,
    poses: &mut [CameraPose],
    locked: &[bool],
    surface: &[(V3, V3)],
    pre_features: Option<&[FeatureSet]>,
    mut recarve: Option<&mut Recarve<'_>>,
    notes: &mut Vec<String>,
) -> bool {
    let n = poses.len();
    if n < 4 || locked.len() != n || surface.is_empty() || !packet.has_masks || locked.iter().all(|&l| l) {
        return false;
    }
    let has_images = poses.iter().all(|p| {
        packet.source_image(p.frame_idx).is_some()
            || packet.frames.get(p.frame_idx).is_some_and(|f| f.path.exists())
    });
    if !has_images {
        return false;
    }
    let masks: Option<Vec<&MaskImage>> =
        poses.iter().map(|p| packet.masks.get(p.frame_idx).and_then(Option::as_ref)).collect();
    let Some(masks) = masks else {
        return false;
    };

    let obj_center = surface.iter().fold([0.0; 3], |acc, (p, _)| add(&acc, p, 1.0 / surface.len() as f64));
    let hull_radius = surface.iter().map(|(p, _)| norm(&sub(p, &obj_center))).fold(0.0_f64, f64::max) * 1.15;
    if !(hull_radius > 1e-9 && hull_radius.is_finite()) {
        return false;
    }
    let mut init_dists: Vec<f64> = poses.iter().map(|p| norm(&sub(&p.center(), &obj_center))).collect();
    let init_med_dist = percentile(&mut init_dists, 0.5).max(1e-6);
    let min_depth = 0.30 * init_med_dist;

    let up = unit(&poses.iter().fold([0.0; 3], |acc, p| add(&acc, &sub(&p.center(), &obj_center), 1.0)));
    let sym_ratio = hull_symmetry(surface, obj_center, up);
    let ch_pts = outer_envelope(surface, obj_center);
    let surf_stride = (surface.len() / 4000).max(1);
    let surf_sub: Vec<(V3, V3)> = surface.iter().step_by(surf_stride).copied().collect();
    let sdirs = support_dirs();

    let pre_map: HashMap<usize, &FeatureSet> =
        pre_features.map(|fs| fs.iter().map(|f| (f.frame_idx, f)).collect()).unwrap_or_default();

    let loaded: Option<Vec<ForegroundView>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let fidx = poses[i].frame_idx;
            let gray = packet.frame_gray(fidx)?;
            let mask = masks[i];
            let field = MaskField::from_mask(mask);
            let sup = mask_support(mask, &sdirs);
            let Some((x0, y0, x1, y1)) = mask_bbox(mask, 20) else {
                return Some(ForegroundView {
                    gray,
                    field,
                    equalized: Default::default(),
                    highpass: Default::default(),
                    support: sup,
                });
            };
            let crop = crop_gray(&gray, x0, y0, x1, y1);
            let hp_crop = highpass_gray(&crop);
            let hp = detect_cropped_dog(&hp_crop, x0 as f64, y0 as f64, mask, 0.0022, 1800);
            let cl = if let Some(fs) = pre_map.get(&fidx) {
                let mut pre = extract_pre_fg_features(fs, mask, gray.w, gray.h, 2400);
                if sym_ratio >= 0.75 || pre.0.len() < 180 {
                    let cl_crop = clahe(&crop, 4, 2.5);
                    let (cp, cd) = detect_cropped_dog(&cl_crop, x0 as f64, y0 as f64, mask, 0.0022, 1800);
                    if pre.0.is_empty() {
                        (cp, cd)
                    } else {
                        for (k, &p) in cp.iter().enumerate() {
                            let dup =
                                pre.0.iter().any(|&q| (p[0] - q[0]).abs() < 2.0 && (p[1] - q[1]).abs() < 2.0);
                            if !dup {
                                pre.0.push(p);
                                pre.1.extend_from_slice(&cd[k * 128..(k + 1) * 128]);
                            }
                        }
                        pre
                    }
                } else {
                    pre
                }
            } else {
                let cl_crop = clahe(&crop, 4, 2.5);
                detect_cropped_dog(&cl_crop, x0 as f64, y0 as f64, mask, 0.0022, 1800)
            };
            Some(ForegroundView { gray, field, equalized: cl, highpass: hp, support: sup })
        })
        .collect();
    let Some(loaded) = loaded else {
        return false;
    };
    let mut grays = Vec::with_capacity(n);
    let mut fields = Vec::with_capacity(n);
    let mut cl_pts = Vec::with_capacity(n);
    let mut cl_desc = Vec::with_capacity(n);
    let mut hp_pts = Vec::with_capacity(n);
    let mut hp_desc = Vec::with_capacity(n);
    let mut obs_sup = Vec::with_capacity(n);
    for ForegroundView { gray: g, field: fld, equalized: (cp, cd), highpass: (hp, hd), support: sup } in
        loaded
    {
        grays.push(g);
        fields.push(fld);
        cl_pts.push(cp);
        cl_desc.push(cd);
        hp_pts.push(hp);
        hp_desc.push(hd);
        obs_sup.push(sup);
    }

    let dirs0: Vec<V3> = poses.iter().map(|p| unit(&sub(&p.center(), &obj_center))).collect();
    let cos44 = 44.0_f64.to_radians().cos();
    let mut pair_list = Vec::new();
    let mut pair_seen = HashSet::new();
    for a in 0..n {
        let mut order: Vec<(usize, f64)> = (0..n)
            .filter(|&b| b != a)
            .map(|b| (b, dot(&dirs0[a], &dirs0[b])))
            .filter(|&(_, c)| c >= cos44)
            .collect();
        order.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
        for &(b, _) in order.iter().take(20) {
            let key = (a.min(b), a.max(b));
            if pair_seen.insert(key) {
                pair_list.push(key);
            }
        }
    }

    let matched_all: Vec<PairMatches> = pair_list
        .par_iter()
        .filter_map(|&(a, b)| {
            let mut combined: Vec<(V2, V2)> = Vec::new();
            let mut idx_ms: FeatureMatches = Vec::new();
            for (src, (pts, descs)) in [(0_u8, (&hp_pts, &hp_desc)), (1_u8, (&cl_pts, &cl_desc))] {
                if pts[a].len() < 8 || pts[b].len() < 8 {
                    continue;
                }
                for m in mutual_ratio_matches(&descs[a], &descs[b], 0.84) {
                    let pa = pts[a][m[0] as usize];
                    let pb = pts[b][m[1] as usize];
                    idx_ms.push((src, m[0], m[1]));
                    let dup = combined.iter().any(|&(qa, qb)| {
                        (pa[0] - qa[0]).abs() < 2.0
                            && (pa[1] - qa[1]).abs() < 2.0
                            && (pb[0] - qb[0]).abs() < 2.0
                            && (pb[1] - qb[1]).abs() < 2.0
                    });
                    if !dup {
                        combined.push((pa, pb));
                    }
                }
            }
            (combined.len() >= 10).then_some(((a, b), combined, idx_ms))
        })
        .collect();

    let mut raw_pairs: BTreeMap<(usize, usize), Vec<(V2, V2)>> = BTreeMap::new();
    let mut idx_pairs: Vec<IndexedPair> = Vec::with_capacity(matched_all.len());
    for ((a, b), coords, idxs) in matched_all {
        raw_pairs.insert((a, b), coords);
        idx_pairs.push((a, b, idxs));
    }

    if raw_pairs.is_empty() {
        return false;
    }

    let (before_med, before_mean, before_cnt) =
        feature_reproj_stats(poses, &raw_pairs, &obj_center, hull_radius, min_depth);

    let (s1_kept_counts, wide_count) = register_views(
        poses,
        Registration {
            locked,
            raw_pairs: &raw_pairs,
            obj_center,
            up,
            sym_ratio,
            hull_radius,
            min_depth,
            ch_pts: &ch_pts,
            sdirs: &sdirs,
            obs_sup: &obs_sup,
            grays: &grays,
            surf_sub: &surf_sub,
        },
    );
    let centers_s2: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let dirs_s2: Vec<V3> = centers_s2.iter().map(|c| unit(&sub(c, &obj_center))).collect();
    let mut extra_pairs = Vec::new();
    for a in 0..n {
        let mut order: Vec<(usize, f64)> = (0..n)
            .filter(|&b| b != a)
            .map(|b| (b, dot(&dirs_s2[a], &dirs_s2[b])))
            .filter(|&(_, c)| c >= cos44)
            .collect();
        order.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
        for &(b, _) in order.iter().take(20) {
            let key = (a.min(b), a.max(b));
            if pair_seen.insert(key) {
                extra_pairs.push(key);
            }
        }
    }
    if !extra_pairs.is_empty() {
        let extra_matched: Vec<IndexedPair> = extra_pairs
            .par_iter()
            .filter_map(|&(a, b)| {
                let mut idx_ms: FeatureMatches = Vec::new();
                for (src, (pts, descs)) in [(0_u8, (&hp_pts, &hp_desc)), (1_u8, (&cl_pts, &cl_desc))] {
                    if pts[a].len() < 8 || pts[b].len() < 8 {
                        continue;
                    }
                    for m in mutual_ratio_matches(&descs[a], &descs[b], 0.84) {
                        idx_ms.push((src, m[0], m[1]));
                    }
                }
                (idx_ms.len() >= 10).then_some((a, b, idx_ms))
            })
            .collect();
        idx_pairs.extend(extra_matched);
    }

    let mut ch_ba = ch_pts;
    let mut obj_c_ba = obj_center;
    let mut hull_r_ba = hull_radius;
    if sym_ratio < 0.75 {
        if let Some(ref mut rc) = recarve {
            if let Some(updated) = refreshed_hull(&rc(poses), hull_radius) {
                (ch_ba, obj_c_ba, hull_r_ba) = updated;
            }
        }
    }

    let radius_stats = |ps: &[CameraPose]| {
        let cs: Vec<V3> = ps.iter().map(CameraPose::center).collect();
        fit_camera_sphere(&cs, &up)
    };

    let poses_s2 = poses.to_vec();
    let constraints = Constraints {
        poses_ref: &poses_s2,
        locked,
        deadzone_rad: (if sym_ratio >= 0.75 { 3.5_f64 } else { 5.0_f64 }).to_radians(),
        sdirs: &sdirs,
        obs_sup: &obs_sup,
        fields: &fields,
        grays: &grays,
        up: &up,
    };
    let orbit1 = radius_stats(poses);
    let mut ba_tracks1 = build_clean_tracks(
        poses,
        &idx_pairs,
        &hp_pts,
        &cl_pts,
        geometry::ObjectBounds { obj_center: &obj_c_ba, hull_radius: hull_r_ba, min_depth },
        tracks::TrackPolicy { edge_px: 4.0, track_px: 3.2, prefer_three_plus: false, max_tracks: 9000 },
    );
    let mut ba_ran = run_joint_ba(
        poses,
        &constraints,
        &mut ba_tracks1,
        &ch_ba,
        &orbit1,
        Round { sil_base: 0.28, rad_base: 3.0, pose_base: 0.05, loss: LossKind::Cauchy(1.5), max_iters: 35 },
    );

    let mut ba_tracks2_len = 0usize;
    let mut guided_added = 0usize;
    let mut pol_n = 0usize;
    let mut pol_med = 0.0_f64;
    let mut ba_med_px = f64::NAN;
    if ba_ran {
        if let Some(ref mut rc) = recarve {
            if let Some(updated) = refreshed_hull(&rc(poses), hull_radius) {
                (ch_ba, obj_c_ba, hull_r_ba) = updated;
            }
        }
        let orbit2 = radius_stats(poses);
        let mut ba_tracks2 = build_clean_tracks(
            poses,
            &idx_pairs,
            &hp_pts,
            &cl_pts,
            geometry::ObjectBounds { obj_center: &obj_c_ba, hull_radius: hull_r_ba, min_depth },
            tracks::TrackPolicy { edge_px: 2.4, track_px: 2.1, prefer_three_plus: false, max_tracks: 12000 },
        );
        guided_added = guided_complete_tracks(
            poses,
            &mut ba_tracks2,
            tracks::TrackDescriptors {
                hp_pts: &hp_pts,
                hp_desc: &hp_desc,
                cl_pts: &cl_pts,
                cl_desc: &cl_desc,
            },
            geometry::ObjectBounds { obj_center: &obj_c_ba, hull_radius: hull_r_ba, min_depth },
            2.0,
            0.87,
        );
        let n3 = ba_tracks2.iter().filter(|t| t.obs.len() >= 3).count();
        if n3 >= 500 {
            let mut per_v3 = vec![0usize; n];
            for tr in &ba_tracks2 {
                if tr.obs.len() >= 3 {
                    for &(v, _, _) in &tr.obs {
                        per_v3[v] += 1;
                    }
                }
            }
            ba_tracks2.retain(|tr| tr.obs.len() >= 3 || tr.obs.iter().any(|&(v, _, _)| per_v3[v] < 35));
        }
        let (pn, pm) =
            polish_tracks_photometric(poses, &mut ba_tracks2, &grays, &obj_c_ba, hull_r_ba, min_depth);
        pol_n = pn;
        pol_med = pm;
        ba_tracks2_len = ba_tracks2.len();
        if ba_tracks2.len() >= 40 {
            ba_ran |= run_joint_ba(
                poses,
                &constraints,
                &mut ba_tracks2,
                &ch_ba,
                &orbit2,
                Round {
                    sil_base: 0.14,
                    rad_base: 2.2,
                    pose_base: 0.02,
                    loss: LossKind::Huber(0.55),
                    max_iters: 40,
                },
            );
            if let Some(rc) = recarve {
                if let Some(updated) = refreshed_hull(&rc(poses), hull_radius) {
                    (ch_ba, obj_c_ba, hull_r_ba) = updated;
                }
            }
            let mut ba_tracks3 = prune_tracks(poses, ba_tracks2, 1.5);
            let g3 = guided_complete_tracks(
                poses,
                &mut ba_tracks3,
                tracks::TrackDescriptors {
                    hp_pts: &hp_pts,
                    hp_desc: &hp_desc,
                    cl_pts: &cl_pts,
                    cl_desc: &cl_desc,
                },
                geometry::ObjectBounds { obj_center: &obj_c_ba, hull_radius: hull_r_ba, min_depth },
                1.6,
                0.87,
            );
            guided_added += g3;
            if ba_tracks3.len() >= 40 {
                let (pn3, pm3) = polish_tracks_photometric(
                    poses,
                    &mut ba_tracks3,
                    &grays,
                    &obj_c_ba,
                    hull_r_ba,
                    min_depth,
                );
                if pn3 > 0 {
                    pol_n = pn3;
                    pol_med = pm3;
                }
                ba_tracks2_len = ba_tracks3.len();
                let orbit3 = radius_stats(poses);
                ba_ran |= run_joint_ba(
                    poses,
                    &constraints,
                    &mut ba_tracks3,
                    &ch_ba,
                    &orbit3,
                    Round {
                        sil_base: 0.08,
                        rad_base: 1.8,
                        pose_base: 0.01,
                        loss: LossKind::Huber(0.35),
                        max_iters: 35,
                    },
                );
                let mut tr_errs: Vec<f64> = ba_tracks3
                    .iter()
                    .flat_map(|tr| {
                        tr.obs.iter().filter_map(|&(v, _, uv)| {
                            poses[v].project(&tr.xyz).map(|q| (q[0] - uv[0]).hypot(q[1] - uv[1]))
                        })
                    })
                    .collect();
                if !tr_errs.is_empty() {
                    ba_med_px = percentile(&mut tr_errs, 0.5);
                }
            }
        }
    }

    let (after_med, after_mean, after_cnt) =
        feature_reproj_stats(poses, &raw_pairs, &obj_center, hull_radius, min_depth);
    notes.push(format!(
        "photo refine: sym={sym_ratio:.3}, pairs={}, az_edges={}/{}, wide_rescue={}, ba_tracks={}/{}({}), guided=+{guided_added}, polished={pol_n}({pol_med:.3}px), ba_med={ba_med_px:.3}px, masked-feature reproj med {:.2}->{:.2} px (mean {:.2}->{:.2} px over {}->{} inliers)",
        raw_pairs.len(),
        s1_kept_counts[0],
        s1_kept_counts[1],
        wide_count,
        ba_tracks1.len(),
        ba_tracks2_len,
        if ba_ran { "ok" } else { "skip" },
        before_med,
        after_med,
        before_mean,
        after_mean,
        before_cnt,
        after_cnt,
    ));
    true
}
