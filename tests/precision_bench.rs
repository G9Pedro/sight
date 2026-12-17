use sight::auto_types::*;
use sight::ba::{self, BaCamera, BaObs, BaOptions, BaProblem, RobustLoss};
use sight::features::{detect, mutual_ratio_matches, Gray};
use sight::geom::{cross, mul3, mv3, rodrigues, sub, tr3, unit, Rng};
use sight::sfm;
use std::path::PathBuf;

fn synth_scene_value(x: f64, y: f64, blobs: &[(f64, f64, f64, f64)]) -> f64 {
    let mut v = 0.5;
    for &(cx, cy, s, a) in blobs {
        let d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
        if d2 < 12.0 * s * s {
            v += a * (-d2 / (2.0 * s * s)).exp();
        }
    }
    if (100.0..=280.0).contains(&x) && (55.0..=205.0).contains(&y) {
        let sx = ((x - 100.0) * std::f64::consts::PI / 18.0).sin();
        let sy = ((y - 55.0) * std::f64::consts::PI / 18.0).sin();
        let ex = ((x - 190.0) / 85.0).powi(2);
        let ey = ((y - 130.0) / 70.0).powi(2);
        let win = (-0.5 * (ex * ex + ey * ey)).exp();
        v += 0.22 * win * (2.5 * sx).tanh() * (2.5 * sy).tanh();
    }
    v.clamp(0.02, 0.98)
}

fn make_blobs(w: usize, h: usize, seed: u64) -> Vec<(f64, f64, f64, f64)> {
    let mut rng = Rng::new(seed);
    (0..320)
        .map(|_| {
            (
                rng.range(20.0, w as f64 - 20.0),
                rng.range(20.0, h as f64 - 20.0),
                rng.range(2.2, 6.5),
                rng.range(-0.38, 0.38),
            )
        })
        .collect()
}

fn flat_descs(kps: &[Keypoint]) -> Vec<f32> {
    let mut out = Vec::with_capacity(kps.len() * 128);
    for k in kps {
        out.extend_from_slice(&k.descriptor);
    }
    out
}

#[test]
fn subpixel_keypoint_localization_below_0_1_px() {
    let (w, h) = (360usize, 260usize);
    let blobs = make_blobs(w, h, 701);
    let ang = 8.5_f64.to_radians();
    let (ca, sa) = (ang.cos(), ang.sin());
    let sc = 1.07_f64;
    let (tx, ty) = (7.37, -5.63);
    let (cx, cy) = (180.0, 130.0);
    let warp = |x: f64, y: f64| -> [f64; 2] {
        let (dx, dy) = (x - cx, y - cy);
        [cx + sc * (ca * dx - sa * dy) + tx, cy + sc * (sa * dx + ca * dy) + ty]
    };
    let inv = |x: f64, y: f64| -> [f64; 2] {
        let (dx, dy) = ((x - cx - tx) / sc, (y - cy - ty) / sc);
        [cx + ca * dx + sa * dy, cy - sa * dx + ca * dy]
    };
    let mut va = vec![0.0_f32; w * h];
    let mut vb = vec![0.0_f32; w * h];
    for y in 0..h {
        for x in 0..w {
            va[y * w + x] = synth_scene_value(x as f64, y as f64, &blobs) as f32;
            let p = inv(x as f64, y as f64);
            let raw = synth_scene_value(p[0], p[1], &blobs);
            vb[y * w + x] = (raw * 0.88 + 0.06).clamp(0.0, 1.0) as f32;
        }
    }
    let ga = Gray { w, h, v: va };
    let gb = Gray { w, h, v: vb };
    let ka = detect(&ga, None, 2000);
    let kb = detect(&gb, None, 2000);
    let matches = mutual_ratio_matches(&flat_descs(&ka), &flat_descs(&kb), 0.78);
    assert!(matches.len() >= 80, "expected >=80 matches, got {}", matches.len());
    let mut errs_info: Vec<(f64, f32)> = matches
        .iter()
        .map(|m| {
            let a = &ka[m[0] as usize];
            let b = &kb[m[1] as usize];
            let p = warp(a.x as f64, a.y as f64);
            ((p[0] - b.x as f64).hypot(p[1] - b.y as f64), a.scale)
        })
        .collect();
    errs_info.sort_by(|a, b| a.0.total_cmp(&b.0));
    let med = errs_info[errs_info.len() / 2].0;
    let mut fine_errs: Vec<f64> = errs_info.iter().filter(|x| x.1 < 2.2).map(|x| x.0).collect();
    fine_errs.sort_by(f64::total_cmp);
    let med_fine = fine_errs.get(fine_errs.len() / 2).copied().unwrap_or(med);
    let inliers = errs_info.iter().filter(|x| x.0 < 1.0).count();
    assert!(inliers * 10 >= errs_info.len() * 9, "inliers {inliers}/{}", errs_info.len());
    assert!(
        med < 0.10,
        "expected median sub-pixel error < 0.10 px, got med={med:.4} px (fine={med_fine:.4} px, n={})",
        errs_info.len()
    );
}

#[test]
fn masked_roi_extraction_matches_full_image_coordinates() {
    let (w, h) = (1200usize, 800usize);
    let (ox, oy, rw, rh) = (640usize, 320usize, 260usize, 220usize);
    let mut rng = Rng::new(711);
    let blobs: Vec<(f64, f64, f64, f64)> = (0..180)
        .map(|_| {
            (
                rng.range((ox + 15) as f64, (ox + rw - 15) as f64),
                rng.range((oy + 15) as f64, (oy + rh - 15) as f64),
                rng.range(2.2, 5.5),
                rng.range(-0.35, 0.35),
            )
        })
        .collect();
    let (dx, dy) = (4.35_f64, -3.72_f64);
    let make_frame = |sx: f64, sy: f64| -> (Gray, MaskImage) {
        let mut v = vec![0.50_f32; w * h];
        let mut fg = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let lx = x as f64 - sx - ox as f64;
                let ly = y as f64 - sy - oy as f64;
                let mut val = 0.5;
                if lx >= -18.0 && ly >= -18.0 && lx < rw as f64 + 18.0 && ly < rh as f64 + 18.0 {
                    for &(cx, cy, s, a) in &blobs {
                        let d2 = (x as f64 - sx - cx).powi(2) + (y as f64 - sy - cy).powi(2);
                        if d2 < 12.0 * s * s {
                            val += a * (-d2 / (2.0 * s * s)).exp();
                        }
                    }
                }
                v[y * w + x] = val.clamp(0.05, 0.95) as f32;
                if lx >= 0.0 && ly >= 0.0 && lx < rw as f64 && ly < rh as f64 {
                    fg[y * w + x] = 1;
                }
            }
        }
        (Gray { w, h, v }, MaskImage { width: w as u32, height: h as u32, foreground: fg })
    };
    let (ga, ma) = make_frame(0.0, 0.0);
    let (gb, mb) = make_frame(dx, dy);
    let ka = detect(&ga, Some(&ma), 1500);
    let kb = detect(&gb, Some(&mb), 1500);
    assert!(ka.len() >= 60, "expected >=60 ROI keypoints, got {}", ka.len());
    for k in &ka {
        assert!(
            k.x >= ox as f32 - 12.0
                && k.x <= (ox + rw) as f32 + 12.0
                && k.y >= oy as f32 - 12.0
                && k.y <= (oy + rh) as f32 + 12.0,
            "keypoint out of full-image ROI bounds: ({}, {})",
            k.x,
            k.y
        );
    }
    let matches = mutual_ratio_matches(&flat_descs(&ka), &flat_descs(&kb), 0.78);
    assert!(matches.len() >= 40, "expected >=40 ROI matches, got {}", matches.len());
    let mut errs: Vec<f64> = matches
        .iter()
        .map(|m| {
            let a = &ka[m[0] as usize];
            let b = &kb[m[1] as usize];
            ((a.x as f64 + dx) - b.x as f64).hypot((a.y as f64 + dy) - b.y as f64)
        })
        .collect();
    errs.sort_by(f64::total_cmp);
    let med = errs[errs.len() / 2];
    assert!(med < 0.10, "expected masked ROI median error < 0.10 px, got {med:.4} px");
}

fn look_at(eye: [f64; 3], target: [f64; 3]) -> ([f64; 9], [f64; 3]) {
    let fwd = unit(&sub(&target, &eye));
    let right = unit(&cross(&fwd, &[0.0, 0.0, 1.0]));
    let down = cross(&fwd, &right);
    let r = [right[0], right[1], right[2], down[0], down[1], down[2], fwd[0], fwd[1], fwd[2]];
    let t = mv3(&r, &eye).map(|v| -v);
    (r, t)
}

#[test]
fn sparse_schur_ba_recovers_full_8param_brown_conrady_lens_and_poses() {
    let mut rng = Rng::new(801);
    let (w, h) = (640.0, 480.0);
    let true_fx = 535.4;
    let true_fy = 539.8;
    let true_aspect = true_fy / true_fx;
    let true_p = [true_fx, 316.2, 244.7, 0.18, -0.35, -0.004, 0.003];
    let mut cams = Vec::new();
    for i in 0..16 {
        let a = i as f64 * 0.22 - 1.5;
        let elev = 0.6 + 0.55 * (i as f64 * 0.9).sin();
        let rad = 3.8 + 0.4 * (i as f64 * 0.6).cos();
        let (mut r, t) = look_at([rad * a.cos(), rad * a.sin(), elev], [0.05 * (i % 3) as f64, -0.05, 0.0]);
        let roll = rodrigues(&[0.0, 0.0, 0.25 * (i as f64 * 1.1).sin()]);
        r = mul3(&roll, &r);
        let c = camera_center_from_w2c(
            &look_at([rad * a.cos(), rad * a.sin(), elev], [0.05 * (i % 3) as f64, -0.05, 0.0]).0,
            &t,
        );
        let t_rot = mv3(&r, &c).map(|v| -v);
        cams.push((r, t_rot));
    }
    let points: Vec<[f64; 3]> =
        (0..650).map(|_| [rng.range(-1.8, 1.8), rng.range(-1.8, 1.8), rng.range(-1.4, 1.4)]).collect();

    let mut prob = BaProblem::default();
    let init_lens = ba::self_calibration_lens_with_diversity(
        [600.0, 319.5, 239.5, 0.0, 0.0, 0.0, 0.0],
        w,
        h,
        cams.len(),
        1.5,
    );
    prob.lenses.push(init_lens);
    for (ci, (r, t)) in cams.iter().enumerate() {
        let (rn, tn) = if ci == 0 {
            (*r, *t)
        } else {
            (
                mul3(
                    &rodrigues(&[
                        rng.range(-0.015, 0.015),
                        rng.range(-0.015, 0.015),
                        rng.range(-0.015, 0.015),
                    ]),
                    r,
                ),
                [t[0] + rng.range(-0.04, 0.04), t[1] + rng.range(-0.04, 0.04), t[2] + rng.range(-0.04, 0.04)],
            )
        };
        prob.cameras.push(BaCamera { r: rn, t: tn, lens: 0, fixed: false, fixed_t: [false; 3] });
    }
    for x in &points {
        let mut obs = Vec::new();
        for (ci, (r, t)) in cams.iter().enumerate() {
            if let Some(q) = ba::project_px_aspect(r, t, &true_p, true_aspect, x) {
                if q[0] >= 5.0 && q[1] >= 5.0 && q[0] < w - 5.0 && q[1] < h - 5.0 {
                    let is_out = rng.next_f64() < 0.04;
                    let noise = if is_out { 14.0 } else { 0.12 };
                    obs.push(BaObs {
                        cam: ci,
                        point: prob.points.len(),
                        px: [q[0] + noise * rng.gauss(), q[1] + noise * rng.gauss()],
                    });
                }
            }
        }
        if obs.len() >= 3 {
            prob.obs.extend(obs);
            prob.points.push([
                x[0] + rng.range(-0.04, 0.04),
                x[1] + rng.range(-0.04, 0.04),
                x[2] + rng.range(-0.04, 0.04),
            ]);
        }
    }
    ba::fix_gauge(&mut prob, 0);
    ba::solve_robust(
        &mut prob,
        &BaOptions { max_iters: 50, huber_px: 1.5, rel_tol: 1e-9 },
        RobustLoss::Cauchy(1.5),
    );
    let errs = ba::obs_errors(&prob);
    let keep: Vec<bool> = errs.iter().map(|&e| e < 2.0).collect();
    prob.obs = prob.obs.into_iter().zip(keep).filter_map(|(o, k)| k.then_some(o)).collect();
    let fin = ba::solve_robust(
        &mut prob,
        &BaOptions { max_iters: 50, huber_px: 0.8, rel_tol: 1e-10 },
        RobustLoss::Huber(0.8),
    );
    let l = &prob.lenses[0];
    assert!(fin.final_rms_px < 0.22, "expected final rms < 0.22 px, got {:.4}", fin.final_rms_px);
    assert!((l.p[0] - true_fx).abs() < 1.2, "fx {} vs {}", l.p[0], true_fx);
    assert!((l.fy() - true_fy).abs() < 1.2, "fy {} vs {}", l.fy(), true_fy);
    assert!((l.aspect - true_aspect).abs() < 0.002, "aspect {} vs {}", l.aspect, true_aspect);
    assert!((l.p[1] - true_p[1]).abs() < 1.5, "cx {} vs {}", l.p[1], true_p[1]);
    assert!((l.p[2] - true_p[2]).abs() < 1.5, "cy {} vs {}", l.p[2], true_p[2]);
    assert!((l.p[3] - true_p[3]).abs() < 0.025, "k1 {} vs {}", l.p[3], true_p[3]);
    assert!((l.p[4] - true_p[4]).abs() < 0.07, "k2 {} vs {}", l.p[4], true_p[4]);
    assert!((l.p[5] - true_p[5]).abs() < 0.002, "p1 {} vs {}", l.p[5], true_p[5]);
    assert!((l.p[6] - true_p[6]).abs() < 0.002, "p2 {} vs {}", l.p[6], true_p[6]);
}

#[test]
fn bundle_adjustment_is_bit_identical_across_thread_counts() {
    let mut rng = Rng::new(877);
    let lens = [520.0, 319.5, 239.5, 0.0, 0.0, 0.0, 0.0];
    let mut prob = BaProblem::default();
    prob.lenses.push(ba::self_calibration_lens_with_diversity(lens, 640.0, 480.0, 10, 1.5));
    for i in 0..10 {
        let a = i as f64 * 0.2 - 0.9;
        let (r, t) = look_at([4.0 * a.sin(), -4.0 * a.cos(), 0.4 * a], [0.0; 3]);
        prob.cameras.push(BaCamera { r, t, lens: 0, fixed: false, fixed_t: [false; 3] });
    }
    for _ in 0..600 {
        let x = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        for cam in 0..prob.cameras.len() {
            let pose = &prob.cameras[cam];
            let Some(q) = ba::project_px(&pose.r, &pose.t, &lens, &x) else { continue };
            prob.obs.push(BaObs {
                cam,
                point: prob.points.len(),
                px: [q[0] + 0.4 * rng.gauss(), q[1] + 0.4 * rng.gauss()],
            });
        }
        prob.points.push(x.map(|v| v + rng.range(-0.03, 0.03)));
    }
    ba::fix_gauge(&mut prob, 0);
    let solve = |threads: usize| {
        sight::scheduler::with_threads(threads, || {
            let mut p = prob.clone();
            let summary = ba::solve_robust(
                &mut p,
                &BaOptions { max_iters: 12, huber_px: 0.8, rel_tol: 1e-12 },
                RobustLoss::Huber(0.8),
            );
            let mut bits = vec![summary.final_cost.to_bits(), summary.final_rms_px.to_bits()];
            bits.extend(p.points.iter().flatten().map(|v| v.to_bits()));
            bits.extend(p.cameras.iter().flat_map(|c| c.r.iter().chain(&c.t)).map(|v| v.to_bits()));
            bits
        })
    };
    let single = solve(1);
    for threads in [2, 7, 8, 8, 8] {
        assert!(solve(threads) == single, "{threads} threads changed the result");
    }
}

#[test]
fn so3_rotation_averaging_recovers_loop_consistent_rotations() {
    let mut rng = Rng::new(901);
    let n = 12usize;
    let truth: Vec<[f64; 9]> = (0..n)
        .map(|i| {
            let a = i as f64 * std::f64::consts::TAU / n as f64;
            rodrigues(&[0.2 * a.sin(), a, 0.15 * a.cos()])
        })
        .collect();
    let mut edges = Vec::new();
    for i in 0..n {
        for step in [1usize, 2] {
            let j = (i + step) % n;
            let r_ij_true = mul3(&truth[j], &tr3(&truth[i]));
            let noise = if i == 3 && step == 1 {
                [0.6, -0.4, 0.3]
            } else {
                [rng.gauss() * 0.0025, rng.gauss() * 0.0025, rng.gauss() * 0.0025]
            };
            let r_ij = mul3(&rodrigues(&noise), &r_ij_true);
            edges.push((i, j, r_ij, 1.0));
        }
    }
    let init: Vec<[f64; 9]> = truth
        .iter()
        .enumerate()
        .map(|(i, r)| {
            if i == 0 {
                *r
            } else {
                mul3(&rodrigues(&[rng.range(-0.18, 0.18), rng.range(-0.18, 0.18), rng.range(-0.18, 0.18)]), r)
            }
        })
        .collect();
    let mut fixed = vec![false; n];
    fixed[0] = true;
    let est = sfm::average_rotations_so3(n, &edges, &init, &fixed, 25);
    let mut errs_deg: Vec<f64> = (0..n)
        .map(|i| {
            let d = mul3(&est[i], &tr3(&truth[i]));
            let tr = ((d[0] + d[4] + d[8] - 1.0) * 0.5).clamp(-1.0, 1.0);
            tr.acos().to_degrees()
        })
        .collect();
    errs_deg.sort_by(f64::total_cmp);
    assert!(errs_deg[n / 2] < 0.4, "median rot err {:.3} deg", errs_deg[n / 2]);
    assert!(*errs_deg.last().unwrap() < 1.0, "max rot err {:.3} deg", errs_deg.last().unwrap());
}

fn rand_desc(rng: &mut Rng) -> [f32; 128] {
    let mut d = [0.0f32; 128];
    let mut s = 0.0f32;
    for v in &mut d {
        let x = rng.range(0.0, 1.0) as f32;
        *v = x;
        s += x * x;
    }
    let inv = 1.0 / s.sqrt().max(1e-6);
    for v in &mut d {
        *v *= inv;
    }
    d
}

#[test]
fn cross_video_unordered_wide_angle_takes_bridge_without_timestamps() {
    let mut rng = Rng::new(951);
    let (w, h, f) = (640u32, 480u32, 520.0);
    let l = [f, 319.5, 239.5, 0.0, 0.0, 0.0, 0.0];
    let mut cams = Vec::new();
    for i in 0..8 {
        let a = -0.55 + 0.07 * i as f64;
        cams.push((look_at([4.2 * a.sin(), -4.2 * a.cos(), 0.4 + 0.1 * i as f64], [0.0, 0.0, 0.0]), "ep-a"));
    }
    for i in 0..8 {
        let a = 0.45 + 0.07 * i as f64;
        cams.push((look_at([4.4 * a.sin(), -4.4 * a.cos(), 0.9 - 0.08 * i as f64], [0.0, 0.0, 0.0]), "ep-b"));
    }
    let points: Vec<[f64; 3]> =
        (0..320).map(|_| [rng.range(-1.4, 1.4), rng.range(-1.0, 1.0), rng.range(-1.0, 1.2)]).collect();
    let descs: Vec<[f32; 128]> = (0..points.len()).map(|_| rand_desc(&mut rng)).collect();
    let mut frames = Vec::new();
    let mut feats = Vec::new();
    let mut kp_of: Vec<Vec<Option<u32>>> = Vec::new();
    for (i, ((r, t), take)) in cams.iter().enumerate() {
        frames.push(FrameEntry {
            id: format!("{take}-{i:02}"),
            path: PathBuf::from(format!("synthetic-xvid-{}/{take}-{i:02}.png", std::process::id())),
            timestamp_s: None,
            take: Some((*take).to_string()),
            width: w,
            height: h,
            sharpness: 1.0,
        });
        let mut kps = Vec::new();
        let mut map = vec![None; points.len()];
        for (pi, x) in points.iter().enumerate() {
            if let Some(q) = ba::project_px(r, t, &l, x) {
                if q[0] >= 4.0 && q[1] >= 4.0 && q[0] < w as f64 - 4.0 && q[1] < h as f64 - 4.0 {
                    map[pi] = Some(kps.len() as u32);
                    kps.push(Keypoint {
                        x: (q[0] + 0.12 * rng.gauss()) as f32,
                        y: (q[1] + 0.12 * rng.gauss()) as f32,
                        scale: 2.0,
                        angle: 0.0,
                        response: 1.0,
                        descriptor: descs[pi],
                    });
                }
            }
        }
        feats.push(FeatureSet { frame_idx: i, keypoints: kps });
        kp_of.push(map);
    }
    let mut matches = Vec::new();
    for i in 0..cams.len() {
        for j in i + 1..cams.len() {
            let same = cams[i].1 == cams[j].1;
            let sparse_bridge = (i == 7 && j == 8) || (i == 6 && j == 9);
            if !same && !sparse_bridge {
                continue;
            }
            let mut corr: Vec<[u32; 2]> =
                (0..points.len()).filter_map(|p| Some([kp_of[i][p]?, kp_of[j][p]?])).collect();
            if sparse_bridge {
                corr.truncate(32);
            }
            if corr.len() >= 20 {
                matches.push(MatchPair { i, j, correspondences: corr, inlier_f: None, inlier_e: None });
            }
        }
    }
    let intr =
        Intrinsics { width: w, height: h, focal: f, cx: l[1], cy: l[2], fixed: true, ..Default::default() };
    let packet = IngestedPacket {
        frames,
        masks: vec![None; cams.len()],
        intrinsics: Some(intr),
        ..Default::default()
    };
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    assert_eq!(model.registered_count(), 16, "notes: {:?}", model.notes);
    assert!(model.mean_reproj_px < 0.35, "mean reproj {}", model.mean_reproj_px);
}

#[test]
fn photometric_polishing_improves_noisy_tracks_and_poses() {
    let mut rng = Rng::new(977);
    let (w, h, f) = (320usize, 240usize, 360.0);
    let cx = (w as f64 - 1.0) * 0.5;
    let cy = (h as f64 - 1.0) * 0.5;
    let lens_p = [f, cx, cy, 0.0, 0.0, 0.0, 0.0];
    let blobs = make_blobs(360, 260, 991);
    let tex = |wx: f64, wy: f64| -> f32 {
        let u = 180.0 + wx * 110.0;
        let v = 130.0 + wy * 95.0;
        let base = synth_scene_value(u, v, &blobs);
        let p1 = (wx * 19.0).sin() * (wy * 23.0).cos();
        let p2 = ((wx * 31.0 + wy * 13.0).cos()) * ((wx * 11.0 - wy * 29.0).sin());
        (0.55 * base + 0.22 + 0.14 * p1 + 0.12 * p2).clamp(0.02, 0.98) as f32
    };
    let mut cams = Vec::new();
    for i in 0..8 {
        let a = -0.35 + 0.10 * i as f64;
        let el = 0.20 * ((i as f64) * 0.9).sin();
        let eye = [3.6 * a.sin(), -3.6 * a.cos(), 0.25 + el];
        cams.push(look_at(eye, [0.0, 0.0, 0.0]));
    }
    let grays: Vec<Option<std::sync::Arc<Gray>>> = cams
        .iter()
        .map(|(r, t)| {
            let rt = tr3(r);
            let c = camera_center_from_w2c(r, t);
            let mut v = vec![0.5f32; w * h];
            for py in 0..h {
                for px in 0..w {
                    let dir = mv3(&rt, &[(px as f64 - cx) / f, (py as f64 - cy) / f, 1.0]);
                    if dir[1].abs() > 1e-6 {
                        let s = -c[1] / dir[1];
                        if s > 0.1 {
                            let wx = c[0] + s * dir[0];
                            let wz = c[2] + s * dir[2];
                            v[py * w + px] = tex(wx, wz);
                        }
                    }
                }
            }
            Some(std::sync::Arc::new(Gray { w, h, v }))
        })
        .collect();

    let mut prob = BaProblem::default();
    prob.lenses.push(ba::BaLens::fixed(lens_p));
    for (ci, (r, t)) in cams.iter().enumerate() {
        let (rn, tn) = if ci == 0 {
            (*r, *t)
        } else {
            (
                mul3(
                    &rodrigues(&[
                        rng.range(-0.008, 0.008),
                        rng.range(-0.008, 0.008),
                        rng.range(-0.008, 0.008),
                    ]),
                    r,
                ),
                [t[0] + rng.range(-0.02, 0.02), t[1] + rng.range(-0.02, 0.02), t[2] + rng.range(-0.02, 0.02)],
            )
        };
        prob.cameras.push(BaCamera { r: rn, t: tn, lens: 0, fixed: false, fixed_t: [false; 3] });
    }
    for iy in 0..10 {
        for ix in 0..12 {
            let wx = -0.88 + 0.16 * ix as f64 + rng.range(-0.02, 0.02);
            let wz = -0.68 + 0.15 * iy as f64 + rng.range(-0.02, 0.02);
            let pt = [wx, 0.0, wz];
            let mut obs = Vec::new();
            for (ci, (r, t)) in cams.iter().enumerate() {
                if let Some(q) = ba::project_px(r, t, &lens_p, &pt) {
                    if q[0] >= 12.0 && q[1] >= 12.0 && q[0] < w as f64 - 12.0 && q[1] < h as f64 - 12.0 {
                        obs.push(BaObs {
                            cam: ci,
                            point: prob.points.len(),
                            px: [q[0] + 0.45 * rng.gauss(), q[1] + 0.45 * rng.gauss()],
                        });
                    }
                }
            }
            if obs.len() >= 4 {
                prob.obs.extend(obs);
                prob.points.push([
                    pt[0] + rng.range(-0.02, 0.02),
                    rng.range(-0.02, 0.02),
                    pt[2] + rng.range(-0.02, 0.02),
                ]);
            }
        }
    }
    ba::fix_gauge(&mut prob, 0);
    let s1 = ba::solve_robust(
        &mut prob,
        &BaOptions { max_iters: 40, huber_px: 1.5, rel_tol: 1e-9 },
        RobustLoss::Huber(1.5),
    );
    let rot_err = |p: &BaProblem| -> f64 {
        let mut errs: Vec<f64> = p
            .cameras
            .iter()
            .zip(&cams)
            .skip(1)
            .map(|(c, (rt, _))| {
                let d = mul3(&c.r, &tr3(rt));
                (((d[0] + d[4] + d[8] - 1.0) * 0.5).clamp(-1.0, 1.0)).acos().to_degrees()
            })
            .collect();
        errs.sort_by(f64::total_cmp);
        errs[errs.len() / 2]
    };
    let r_before = rot_err(&prob);
    let (pol_n, _) = ba::polish_problem_photometric(&mut prob, &grays);
    let s2 = ba::solve_robust(
        &mut prob,
        &BaOptions { max_iters: 40, huber_px: 0.6, rel_tol: 1e-10 },
        RobustLoss::Huber(0.6),
    );
    let r_after = rot_err(&prob);
    assert!(pol_n >= 200, "expected >=200 polished obs, got {pol_n}");
    assert!(
        s2.final_rms_px < 0.14 && s2.final_rms_px < 0.4 * s1.final_rms_px,
        "rms {:.4} -> {:.4}",
        s1.final_rms_px,
        s2.final_rms_px
    );
    assert!(r_after < 0.10 && r_after < r_before, "rot err {:.4} -> {:.4} deg", r_before, r_after);
}
