//! Adapt registered frames and tracks to BA, refine and publish the updated sparse model.
use super::calibration::rot_span_rad;
use super::photometric::Polisher;
use super::{
    build_point_csr, calibrate_lens, covariances, fix_gauge, lens_aspect, lens_params, obs_errors,
    point_cloud_thickness, project_px_aspect, project_px_lens, refine_point_3d, roll_span_rad, solve_robust,
    solve_robust_weighted, undistort_aspect, BaCamera, BaLens, BaObs, BaOptions, BaProblem, RobustLoss,
};
use crate::auto_types::{IngestedPacket, SparseModel};
use crate::scheduler::prelude::*;

fn retriangulate_problem_points(p: &mut BaProblem, thr: f64) {
    let csr = build_point_csr(p);
    let cams = &p.cameras;
    let lenses = &p.lenses;
    let obs = &p.obs;
    let updated: Vec<[f64; 3]> = (0..p.points.len())
        .into_par_iter()
        .map(|pi| {
            let slice = &csr.obs[csr.off[pi]..csr.off[pi + 1]];
            if slice.len() < 2 {
                return p.points[pi];
            }
            let cur = p.points[pi];
            let mut max_e = 0.0f64;
            let mut dlt_obs = Vec::with_capacity(slice.len());
            let mut gn_obs = Vec::with_capacity(slice.len());
            for &oi in slice {
                let o = &obs[oi];
                let c = &cams[o.cam];
                let l = &lenses[c.lens];
                let e = match project_px_lens(&c.r, &c.t, l, &cur) {
                    Some(q) => (q[0] - o.px[0]).hypot(q[1] - o.px[1]),
                    None => f64::INFINITY,
                };
                if e > max_e {
                    max_e = e;
                }
                let n = undistort_aspect(&l.p, l.aspect, o.px);
                dlt_obs.push((c.r, c.t, n));
                gn_obs.push((c.r, c.t, l.p, l.aspect, o.px));
            }
            if max_e <= 0.6 * thr && max_e.is_finite() {
                return cur;
            }
            let seed = if max_e.is_finite() && max_e <= 3.0 * thr {
                cur
            } else {
                match crate::sfm::triangulate(&dlt_obs) {
                    Some(x) => x,
                    None => cur,
                }
            };
            let Some(cand) = refine_point_3d(&gn_obs, seed, 6) else {
                return cur;
            };
            let err_sum = |pt: &[f64; 3]| -> f64 {
                let mut s = 0.0;
                for (r, t, l, asp, px) in &gn_obs {
                    match project_px_aspect(r, t, l, *asp, pt) {
                        Some(q) => s += (q[0] - px[0]).powi(2) + (q[1] - px[1]).powi(2),
                        None => return f64::INFINITY,
                    }
                }
                s
            };
            if err_sum(&cand) < err_sum(&cur) {
                cand
            } else {
                cur
            }
        })
        .collect();
    p.points = updated;
}

pub fn bundle_adjust(packet: &IngestedPacket, model: &mut SparseModel) -> crate::error::Result<()> {
    bundle_adjust_with_frame_lenses(packet, model, false)
}

/// Compare a regularized per-camera lens model against the shared-lens fit.
/// A fixed calibration takes precedence over the opt-in flag.
pub fn bundle_adjust_with_frame_lenses(
    packet: &IngestedPacket,
    model: &mut SparseModel,
    frame_lenses: bool,
) -> crate::error::Result<()> {
    let reg: Vec<usize> = (0..model.poses.len()).filter(|&i| model.poses[i].registered).collect();
    if reg.len() < 2 {
        return Err(crate::Error::Geometry(format!("only {} registered cameras", reg.len())));
    }
    let mut cam_of = vec![usize::MAX; model.poses.len()];
    let lens_ids = crate::sfm::lens_groups(packet);
    let mut lens_of_group: Vec<(usize, usize)> = vec![];
    let mut prob = BaProblem::default();
    let track_pts: Vec<[f64; 3]> = model.tracks.iter().map(|t| t.xyz).collect();
    let thickness = point_cloud_thickness(&track_pts);
    let total_raw_obs: usize = model.tracks.iter().map(|t| t.obs.len()).sum();
    for &i in &reg {
        let pose = &model.poses[i];
        let g = lens_ids.get(pose.frame_idx).copied().unwrap_or(0);
        let li = match lens_of_group.iter().find(|(gg, _)| *gg == g) {
            Some((_, li)) => *li,
            None => {
                let f = &packet.frames.get(pose.frame_idx).cloned().unwrap_or_default();
                let rots: Vec<[f64; 9]> = reg
                    .iter()
                    .filter(|&&j| lens_ids.get(model.poses[j].frame_idx).copied().unwrap_or(0) == g)
                    .map(|&j| model.poses[j].r_w2c)
                    .collect();
                let span = rot_span_rad(&rots);
                let roll = roll_span_rad(&rots);
                let lens = match &packet.intrinsics {
                    Some(k) if k.fixed => BaLens::fixed_with_aspect(lens_params(pose), lens_aspect(pose)),
                    _ => {
                        let mut l = calibrate_lens(
                            lens_params(pose),
                            f.width.max(1) as f64,
                            f.height.max(1) as f64,
                            crate::ba::CalibrationEvidence {
                                registered: rots.len(),
                                rot_span: span,
                                roll_span: roll,
                                thickness,
                                n_obs: total_raw_obs,
                            },
                        );
                        if l.aspect_free {
                            l.aspect = lens_aspect(pose);
                        }
                        if span < 12f64.to_radians() {
                            let d = f.width.max(f.height).max(1) as f64;
                            l.prior[0] = d;
                            l.sigma[0] = 0.30 * d;
                        }
                        l
                    }
                };
                prob.lenses.push(lens);
                lens_of_group.push((g, prob.lenses.len() - 1));
                prob.lenses.len() - 1
            }
        };
        cam_of[i] = prob.cameras.len();
        prob.cameras.push(BaCamera {
            r: pose.r_w2c,
            t: pose.t_w2c,
            lens: li,
            fixed: false,
            fixed_t: [false; 3],
        });
    }
    let pose_of_frame: std::collections::HashMap<usize, usize> =
        model.poses.iter().enumerate().map(|(i, p)| (p.frame_idx, i)).collect();
    let mut samples: std::collections::HashMap<usize, std::sync::Arc<crate::features::FrameSamples>> =
        std::collections::HashMap::new();
    let mut track_of_point = vec![];
    for (ti, t) in model.tracks.iter().enumerate() {
        let mut obs = vec![];
        for &(frame, kp) in &t.obs {
            let Some(&pi) = pose_of_frame.get(&frame) else { continue };
            if cam_of[pi] == usize::MAX {
                continue;
            }
            if let std::collections::hash_map::Entry::Vacant(e) = samples.entry(frame) {
                e.insert(crate::features::frame_samples(packet, frame)?);
            }
            let Some(xy) = samples[&frame].xy.get(kp) else { continue };
            obs.push(BaObs { cam: cam_of[pi], point: prob.points.len(), px: [xy[0] as f64, xy[1] as f64] });
        }
        if obs.len() >= 2 && t.xyz.iter().all(|v| v.is_finite()) {
            prob.obs.extend(obs);
            prob.points.push(t.xyz);
            track_of_point.push(ti);
        }
    }
    if prob.points.is_empty() {
        return Err("no tracks with two registered observations".into());
    }
    let anchor = (0..prob.cameras.len()).min_by_key(|&c| reg[c]).unwrap_or(0);
    fix_gauge(&mut prob, anchor);
    let session = super::self_cal::Session::new(packet, &lens_of_group)?;
    if let Some(s) = &session {
        s.prepare(&mut prob);
    }
    let mut variable = false;
    if frame_lenses {
        let fixed = packet.intrinsics.as_ref().is_some_and(|k| k.fixed);
        let hints: Vec<_> = reg.iter().map(|&i| packet.focal_hint(model.poses[i].frame_idx)).collect();
        let calibrated: Option<Vec<_>> =
            reg.iter().map(|&i| packet.calibrated_focal(model.poses[i].frame_idx)).collect();
        let measured = calibrated.as_deref().filter(|_| !fixed).and_then(|f| {
            match super::frame_lenses::calibrated(&prob, f) {
                Ok(fit) => Some(fit),
                Err(reason) => {
                    model.notes.push(format!("pixel calibration skipped: {reason}"));
                    None
                }
            }
        });
        let selected = measured.map(Ok).unwrap_or_else(|| super::frame_lenses::select(&prob, fixed, &hints));
        match selected {
            Ok((candidate, evidence)) => {
                prob = candidate;
                variable = true;
                model.notes.push(format!("frame lenses selected: {evidence}"));
            }
            Err(reason) => model.notes.push(format!("frame lenses skipped: {reason}")),
        }
        model.notes.push("frame lenses use a global shutter per image. Rolling shutter and non-rigid stabilization remain unmodeled.".into());
    }
    let first = solve_robust(
        &mut prob,
        &BaOptions { max_iters: 45, huber_px: 1.5, rel_tol: 1e-8 },
        RobustLoss::Cauchy(1.5),
    );
    let errs = obs_errors(&prob);
    let mut sorted: Vec<f64> = errs.iter().copied().filter(|e| e.is_finite()).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = sorted.get(sorted.len() / 2).copied().unwrap_or(1.0);
    let thr = (3.5 * 1.4826 * med).clamp(1.8, 3.8);
    let keep: Vec<bool> = errs.iter().map(|e| e.is_finite() && *e <= thr).collect();
    let mut counts = vec![0usize; prob.points.len()];
    for (o, k) in prob.obs.iter().zip(&keep) {
        if *k {
            counts[o.point] += 1;
        }
    }
    let mut remap = vec![usize::MAX; prob.points.len()];
    let mut new_points = vec![];
    let mut new_tracks = vec![];
    for (i, &c) in counts.iter().enumerate() {
        if c >= 2 {
            remap[i] = new_points.len();
            new_points.push(prob.points[i]);
            new_tracks.push(track_of_point[i]);
        }
    }
    prob.obs = prob
        .obs
        .iter()
        .zip(&keep)
        .filter(|(o, k)| **k && remap[o.point] != usize::MAX)
        .map(|(o, _)| BaObs { point: remap[o.point], ..*o })
        .collect();
    prob.points = new_points;
    let track_of_point = new_tracks;
    retriangulate_problem_points(&mut prob, thr);
    let grays: Vec<Option<std::sync::Arc<crate::features::Gray>>> =
        reg.iter().map(|&pi| packet.frame_gray(model.poses[pi].frame_idx)).collect();
    let mut raw_anchors: Vec<[f64; 2]> = prob.obs.iter().map(|o| o.px).collect();
    let mut polisher = Polisher::new(&grays);
    let (mut polished_n, mut polished_med, mut polished_mask) = polisher.polish(&mut prob, &mut raw_anchors);
    let obs_weights1: Option<Vec<f64>> = if polished_n > 0 {
        retriangulate_problem_points(&mut prob, thr);
        Some(polished_mask.iter().map(|&pm| if pm { 1.0 } else { 0.30 }).collect())
    } else {
        None
    };
    let _mid = solve_robust_weighted(
        &mut prob,
        &BaOptions { max_iters: 45, huber_px: 0.55, rel_tol: 1e-10 },
        RobustLoss::Huber(0.55),
        obs_weights1.as_deref(),
    );
    if polished_n > 0 && polisher.repeats() {
        let (pn2, pm2, mask2) = polisher.polish(&mut prob, &mut raw_anchors);
        if pn2 > 0 {
            polished_n = pn2;
            polished_med = pm2;
            for (m, &m2) in polished_mask.iter_mut().zip(&mask2) {
                *m |= m2;
            }
            retriangulate_problem_points(&mut prob, thr);
        }
    }
    let mut track_of_point = track_of_point;
    if prob.obs.len() >= 200 {
        let errs2 = obs_errors(&prob);
        let mut s2: Vec<f64> = errs2.iter().copied().filter(|e| e.is_finite()).collect();
        s2.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med2 = s2.get(s2.len() / 2).copied().unwrap_or(0.5);
        let thr2 = (2.8 * 1.4826 * med2).clamp(0.95, 1.65);
        let p92 = s2.get((s2.len() * 92) / 100).copied().unwrap_or(thr2);
        let gate2 = thr2.max(p92);
        let keep2: Vec<bool> = errs2.iter().map(|e| e.is_finite() && *e <= gate2).collect();
        let mut cnt2 = vec![0usize; prob.points.len()];
        for (o, &k) in prob.obs.iter().zip(&keep2) {
            if k {
                cnt2[o.point] += 1;
            }
        }
        let kept_obs2 = prob.obs.iter().zip(&keep2).filter(|(o, &k)| k && cnt2[o.point] >= 2).count();
        if kept_obs2 * 100 >= prob.obs.len() * 90 && kept_obs2 < prob.obs.len() {
            let mut remap2 = vec![usize::MAX; prob.points.len()];
            let mut pts2 = Vec::with_capacity(prob.points.len());
            let mut trk2 = Vec::with_capacity(track_of_point.len());
            for (i, &c) in cnt2.iter().enumerate() {
                if c >= 2 {
                    remap2[i] = pts2.len();
                    pts2.push(prob.points[i]);
                    trk2.push(track_of_point[i]);
                }
            }
            let mut new_obs2 = Vec::with_capacity(kept_obs2);
            let mut new_pm2 = Vec::with_capacity(kept_obs2);
            let mut retained_anchors = Vec::with_capacity(kept_obs2);
            for (((o, &k), &pm), &anchor) in prob.obs.iter().zip(&keep2).zip(&polished_mask).zip(&raw_anchors)
            {
                if k && remap2[o.point] != usize::MAX {
                    new_obs2.push(BaObs { point: remap2[o.point], ..*o });
                    new_pm2.push(pm);
                    retained_anchors.push(anchor);
                }
            }
            raw_anchors = retained_anchors;
            prob.obs = new_obs2;
            prob.points = pts2;
            track_of_point = trk2;
            polished_mask = new_pm2;
        }
    }
    let obs_weights2: Option<Vec<f64>> = if polished_n > 0 {
        Some(polished_mask.iter().map(|&pm| if pm { 1.0 } else { 0.25 }).collect())
    } else {
        None
    };
    if let (false, Some(s)) = (variable, &session) {
        s.calibrate(&mut prob, model);
    }
    let second = solve_robust_weighted(
        &mut prob,
        &BaOptions { max_iters: 35, huber_px: 0.5, rel_tol: 1e-10 },
        RobustLoss::Huber(0.5),
        obs_weights2.as_deref(),
    );
    if variable {
        if !super::frame_lenses::bounded(&prob) {
            model
                .notes
                .push("frame lenses reverted: final fit lost support or exceeded calibration bounds".into());
            return bundle_adjust(packet, model);
        }
        model.notes.push(super::frame_lenses::summary(&prob));
        if let Some(s) = &session {
            s.judge_drift(&prob, model);
        }
    }
    let drift = session.as_ref().is_none_or(|s| s.allows_drift(model));
    if !variable && drift && packet.allow_intrinsics_drift && !packet.has_masks {
        let frame =
            packet.frames.get(model.poses[reg[0]].frame_idx).ok_or("registered camera lacks a frame")?;
        let center = packet
            .intrinsics
            .is_none()
            .then_some([(frame.width as f64 - 1.) * 0.5, (frame.height as f64 - 1.) * 0.5]);
        let calibrated: Option<Vec<_>> =
            reg.iter().map(|&i| packet.calibrated_focal(model.poses[i].frame_idx)).collect();
        match super::frame_lenses::refine(&prob, center, calibrated.as_deref(), obs_weights2.as_deref()) {
            Ok((mut candidate, evidence)) => {
                // Re-align only with an independently supplied calibration.
                // Otherwise a third image warp can reinforce focal-depth ambiguity.
                let mut prior_mask = polished_mask.clone();
                let (n, med, mask) = if center.is_none() {
                    polisher.repolish(&mut candidate, &mut raw_anchors, &mut prior_mask)
                } else {
                    (0, 0., Vec::new())
                };
                if n > 0 {
                    let weights: Vec<_> = mask
                        .iter()
                        .zip(&prior_mask)
                        .map(|(&a, &b)| if a || b { 1.0 } else { 0.25 })
                        .collect();
                    solve_robust_weighted(
                        &mut candidate,
                        &BaOptions { max_iters: 40, huber_px: 0.35, rel_tol: 1e-11 },
                        RobustLoss::Huber(0.35),
                        Some(&weights),
                    );
                }
                if !super::frame_lenses::bounded(&candidate) {
                    model.notes.push("optical drift reverted: final fit exceeded calibration bounds".into());
                } else if session.as_ref().is_some_and(|s| !s.accept_drift(&candidate, model)) {
                    model.notes.push("optical drift reverted: focal length remains unobservable".into());
                } else {
                    if n > 0 {
                        polished_n = n;
                        polished_med = med;
                        polished_mask = prior_mask;
                        for (pm, update) in polished_mask.iter_mut().zip(mask) {
                            *pm |= update;
                        }
                    }
                    model.notes.push(evidence);
                    model.notes.push(super::frame_lenses::summary(&candidate));
                    prob = candidate;
                }
            }
            Err(reason) => model.notes.push(format!("optical drift skipped: {reason}")),
        }
    }
    if let Some(s) = &session {
        s.finish(&prob, model);
    }
    let cov = covariances(&prob, 0.5);
    let errs = obs_errors(&prob);
    let (mut pol_sum, mut pol_cnt, mut unpol_sum, mut unpol_cnt) = (0.0, 0usize, 0.0, 0usize);
    for (&e, &pm) in errs.iter().zip(&polished_mask) {
        if !e.is_finite() {
            continue;
        }
        if pm {
            pol_sum += e;
            pol_cnt += 1;
        } else {
            unpol_sum += e;
            unpol_cnt += 1;
        }
    }
    let pol_mean = if pol_cnt > 0 { pol_sum / pol_cnt as f64 } else { 0.0 };
    let unpol_mean = if unpol_cnt > 0 { unpol_sum / unpol_cnt as f64 } else { 0.0 };
    for (&i, cam) in reg.iter().zip(&prob.cameras) {
        let lens = &prob.lenses[cam.lens];
        let l = &lens.p;
        let pose = &mut model.poses[i];
        pose.r_w2c = cam.r;
        pose.t_w2c = cam.t;
        pose.focal = l[0];
        pose.focal_y = lens.fy();
        pose.cx = l[1];
        pose.cy = l[2];
        pose.k1 = l[3];
        pose.k2 = l[4];
        pose.p1 = l[5];
        pose.p2 = l[6];
    }
    if let Some(c) = &cov {
        for (k, &i) in reg.iter().enumerate() {
            model.poses[i].cov_center = c.centers[k];
        }
    }
    let mut per_point: Vec<Vec<(usize, f64)>> = vec![vec![]; prob.points.len()];
    let frame_of_cam: Vec<usize> = reg.iter().map(|&i| model.poses[i].frame_idx).collect();
    let kp_lookup: std::collections::HashMap<(usize, usize), usize> = track_of_point
        .iter()
        .enumerate()
        .flat_map(|(pi, &ti)| model.tracks[ti].obs.iter().map(move |&(f, k)| ((pi, f), k)))
        .collect();
    for (o, e) in prob.obs.iter().zip(&errs) {
        per_point[o.point].push((o.cam, *e));
    }
    let mut tracks = vec![];
    let mut sum = 0.0;
    let mut count = 0usize;
    for (pi, &ti) in track_of_point.iter().enumerate() {
        let old = &model.tracks[ti];
        let obs: Vec<(usize, usize)> = per_point[pi]
            .iter()
            .filter_map(|&(c, _)| kp_lookup.get(&(pi, frame_of_cam[c])).map(|&k| (frame_of_cam[c], k)))
            .collect();
        let e: Vec<f64> = per_point[pi].iter().map(|x| x.1).filter(|e| e.is_finite()).collect();
        let mean = if e.is_empty() { f64::NAN } else { e.iter().sum::<f64>() / e.len() as f64 };
        sum += e.iter().sum::<f64>();
        count += e.len();
        tracks.push(crate::auto_types::Track3D {
            xyz: prob.points[pi],
            rgb: old.rgb,
            cov: cov.as_ref().map(|c| c.points[pi]).unwrap_or([0.0; 9]),
            reproj_err_px: mean,
            obs,
        });
    }
    model.evidence = super::evidence::record(
        &super::evidence::Fitted {
            problem: &prob,
            errors: &errs,
            refined: &polished_mask,
            frame_of_cam: &frame_of_cam,
            track_of_point: &track_of_point,
            keypoints: &kp_lookup,
        },
        model,
    );
    super::self_cal::export(packet, model);
    model.tracks = tracks;
    model.inlier_tracks = model.tracks.len();
    model.mean_reproj_px = if count > 0 { sum / count as f64 } else { f64::NAN };
    let l0 = &prob.lenses[0];
    model.notes.push(format!(
        "bundle adjustment: rms {:.3} -> {:.3} px, outlier gate {:.2} px, polished {} obs (med {:.3} px, pol {:.3} over {} / unpol {:.3} over {}), thickness {:.3}, mean reprojection {:.3} px over {} observations, focal {:.1}/{:.1} px, k1 {:.4}, k2 {:.4}, p1 {:.5}, p2 {:.5}",
        first.initial_rms_px, second.final_rms_px, thr, polished_n, polished_med, pol_mean, pol_cnt, unpol_mean, unpol_cnt, thickness, model.mean_reproj_px, count, l0.p[0], l0.fy(), l0.p[3], l0.p[4], l0.p[5], l0.p[6]
    ));
    Ok(())
}
