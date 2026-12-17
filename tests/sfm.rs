use sight::auto_types::*;
use sight::ba::{self, BaCamera, BaLens, BaObs, BaOptions, BaProblem};
use sight::geom::{cross, mul3, mv3, norm, rodrigues, sub, tr3, unit, Rng};
use sight::sfm;
use std::path::PathBuf;

const W: u32 = 640;
const H: u32 = 480;
const F: f64 = 500.0;

fn look_at(eye: [f64; 3], target: [f64; 3]) -> ([f64; 9], [f64; 3]) {
    let fwd = unit(&sub(&target, &eye));
    let right = unit(&cross(&fwd, &[0.0, 0.0, 1.0]));
    let down = cross(&fwd, &right);
    let r = [right[0], right[1], right[2], down[0], down[1], down[2], fwd[0], fwd[1], fwd[2]];
    let t = mv3(&r, &eye).map(|v| -v);
    (r, t)
}

fn lens() -> [f64; 7] {
    [F, (W as f64 - 1.0) / 2.0, (H as f64 - 1.0) / 2.0, 0.0, 0.0, 0.0, 0.0]
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sight-sfm-test-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

struct Scene {
    cams: Vec<([f64; 9], [f64; 3])>,
    points: Vec<[f64; 3]>,
}

fn scene(ncam: usize, npts: usize, seed: u64) -> Scene {
    let mut rng = Rng::new(seed);
    let cams = (0..ncam)
        .map(|i| {
            let a = 0.9 * i as f64 / ncam as f64 * std::f64::consts::PI;
            look_at([4.0 * a.cos(), 4.0 * a.sin(), 0.8 + 0.3 * (i % 3) as f64], [0.0, 0.0, 0.0])
        })
        .collect();
    let points =
        (0..npts).map(|_| [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]).collect();
    Scene { cams, points }
}

fn umeyama_rms(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let n = a.len() as f64;
    let mut ma = [0.0; 3];
    let mut mb = [0.0; 3];
    for (p, q) in a.iter().zip(b) {
        for k in 0..3 {
            ma[k] += p[k] / n;
            mb[k] += q[k] / n;
        }
    }
    let mut cov = [0.0; 9];
    let mut va = 0.0;
    for (p, q) in a.iter().zip(b) {
        let da = sub(p, &ma);
        let db = sub(q, &mb);
        va += da.iter().map(|v| v * v).sum::<f64>() / n;
        for i in 0..3 {
            for j in 0..3 {
                cov[3 * i + j] += db[i] * da[j] / n;
            }
        }
    }
    let (u, s, v) = sfm::svd3(&cov);
    let r = mul3(&u, &tr3(&v));
    let scale = (s[0] + s[1] + s[2]) / va;
    let mut err = 0.0;
    for (p, q) in a.iter().zip(b) {
        let x = mv3(&r, &sub(p, &ma));
        let y = [mb[0] + scale * x[0], mb[1] + scale * x[1], mb[2] + scale * x[2]];
        err += sub(&y, q).iter().map(|v| v * v).sum::<f64>();
    }
    (err / n).sqrt()
}

#[test]
fn svd3_reconstructs_and_is_proper() {
    let a = [2.0, -1.0, 0.5, 0.3, 1.7, -0.2, -0.4, 0.9, 3.1];
    let (u, s, v) = sfm::svd3(&a);
    assert!((sfm::det3(&u) - 1.0).abs() < 1e-9);
    assert!((sfm::det3(&v) - 1.0).abs() < 1e-9);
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
    let back = mul3(&us, &tr3(&v));
    for k in 0..9 {
        assert!((back[k] - a[k]).abs() < 1e-9, "{back:?} vs {a:?}");
    }
}

#[test]
fn p3p_recovers_the_true_pose() {
    let mut rng = Rng::new(3);
    for trial in 0..20 {
        let r = rodrigues(&[rng.range(-0.6, 0.6), rng.range(-0.6, 0.6), rng.range(-0.6, 0.6)]);
        let t = [rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), rng.range(3.0, 6.0)];
        let world: Vec<[f64; 3]> =
            (0..3).map(|_| [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]).collect();
        let bear: Vec<[f64; 3]> = world
            .iter()
            .map(|x| {
                unit(&mv3(&r, x).iter().zip(&t).map(|(a, b)| a + b).collect::<Vec<_>>().try_into().unwrap())
            })
            .collect();
        let sols = sfm::p3p(&[bear[0], bear[1], bear[2]], &[world[0], world[1], world[2]]);
        let best = sols
            .iter()
            .map(|(rs, ts)| {
                (0..9).map(|k| (rs[k] - r[k]).abs()).sum::<f64>()
                    + (0..3).map(|k| (ts[k] - t[k]).abs()).sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min);
        assert!(best < 1e-6, "trial {trial}: {} solutions, best error {best}", sols.len());
    }
}

#[test]
fn essential_matrix_recovers_relative_pose() {
    let sc = scene(2, 120, 5);
    let (r1, t1) = sc.cams[0];
    let (r2, t2) = sc.cams[1];
    let rel_r = mul3(&r2, &tr3(&r1));
    let rel_t = sub(&t2, &mv3(&rel_r, &t1));
    let norm_of = |r: &[f64; 9], t: &[f64; 3], x: &[f64; 3]| {
        let c = mv3(r, x);
        let c = [c[0] + t[0], c[1] + t[1], c[2] + t[2]];
        [c[0] / c[2], c[1] / c[2]]
    };
    let p1: Vec<[f64; 2]> = sc.points.iter().map(|x| norm_of(&r1, &t1, x)).collect();
    let p2: Vec<[f64; 2]> = sc.points.iter().map(|x| norm_of(&r2, &t2, x)).collect();
    let rs = sfm::ransac_epipolar(&p1, &p2, 1.0 / F, 9, true, 500).unwrap();
    assert!(rs.count >= 118);
    let (r, t, good) = sfm::pose_from_essential(&rs.model, &p1, &p2, &rs.inliers).unwrap();
    assert!(good >= 118);
    let rerr: f64 = (0..9).map(|k| (r[k] - rel_r[k]).abs()).sum();
    let tu = unit(&rel_t);
    let terr = norm(&sub(&unit(&t), &tu));
    assert!(rerr < 1e-6, "rotation error {rerr}");
    assert!(terr < 1e-6, "translation direction error {terr}");
    let x = sfm::triangulate(&[(r1, t1, p1[7]), (r2, t2, p2[7])]).unwrap();
    assert!(norm(&sub(&x, &sc.points[7])) < 1e-8);
}

#[test]
fn quaternion_and_center_conventions_agree() {
    let (r, t) = look_at([3.0, -2.0, 1.5], [0.2, 0.1, 0.0]);
    let pose = CameraPose {
        r_w2c: r,
        t_w2c: t,
        focal: F,
        cx: 319.5,
        cy: 239.5,
        registered: true,
        ..Default::default()
    };
    let c = pose.center();
    assert!(norm(&sub(&c, &[3.0, -2.0, 1.5])) < 1e-12);
    assert!(norm(&sub(&camera_center_from_w2c(&r, &t), &c)) < 1e-12);
    let c2w = qxyzw_to_rot_c2w(&pose.qxyzw());
    let rt = tr3(&r);
    for k in 0..9 {
        assert!((c2w[k] - rt[k]).abs() < 1e-9);
    }
    let fwd = [c2w[2], c2w[5], c2w[8]];
    assert!(norm(&sub(&fwd, &unit(&sub(&[0.2, 0.1, 0.0], &c)))) < 1e-9);
    let target = pose.project(&[0.2, 0.1, 0.0]).unwrap();
    assert!((target[0] - 319.5).abs() < 1e-9 && (target[1] - 239.5).abs() < 1e-9);
    let q = ba::project_px(&r, &t, &lens(), &[0.5, 0.3, 0.2]).unwrap();
    let p = pose.project(&[0.5, 0.3, 0.2]).unwrap();
    assert!((q[0] - p[0]).abs() < 1e-9 && (q[1] - p[1]).abs() < 1e-9);
}

#[test]
fn bundle_adjustment_reduces_error() {
    let sc = scene(6, 200, 11);
    let mut rng = Rng::new(12);
    let l = lens();
    let mut prob = BaProblem::default();
    prob.lenses.push(BaLens::fixed(l));
    for (i, (r, t)) in sc.cams.iter().enumerate() {
        let (r, t) = if i == 0 {
            (*r, *t)
        } else {
            (
                mul3(
                    &rodrigues(&[rng.range(-0.01, 0.01), rng.range(-0.01, 0.01), rng.range(-0.01, 0.01)]),
                    r,
                ),
                [t[0] + rng.range(-0.05, 0.05), t[1] + rng.range(-0.05, 0.05), t[2] + rng.range(-0.05, 0.05)],
            )
        };
        prob.cameras.push(BaCamera { r, t, lens: 0, fixed: false, fixed_t: [false; 3] });
    }
    for (pi, x) in sc.points.iter().enumerate() {
        prob.points.push([
            x[0] + rng.range(-0.05, 0.05),
            x[1] + rng.range(-0.05, 0.05),
            x[2] + rng.range(-0.05, 0.05),
        ]);
        for (ci, (r, t)) in sc.cams.iter().enumerate() {
            let q = ba::project_px(r, t, &l, x).unwrap();
            prob.obs.push(BaObs {
                cam: ci,
                point: pi,
                px: [q[0] + 0.3 * rng.gauss(), q[1] + 0.3 * rng.gauss()],
            });
        }
    }
    ba::fix_gauge(&mut prob, 0);
    let s = ba::solve(&mut prob, &BaOptions { max_iters: 50, huber_px: 2.0, rel_tol: 1e-10 });
    assert!(s.initial_rms_px > 5.0, "{s:?}");
    assert!(s.final_rms_px < 0.4, "{s:?}");
    let cov = ba::covariances(&prob, 2.0).unwrap();
    assert!(cov.centers.iter().all(|c| c.iter().all(|v| v.is_finite())));
}

fn synthetic_packet(
    sc: &Scene,
    tag: &str,
    noise: f64,
    seed: u64,
) -> (IngestedPacket, Vec<FeatureSet>, Vec<MatchPair>, Vec<Vec<Option<u32>>>) {
    let mut rng = Rng::new(seed);
    let l = lens();
    let mut frames = vec![];
    let mut feats = vec![];
    let mut kp_of: Vec<Vec<Option<u32>>> = vec![];
    for (i, (r, t)) in sc.cams.iter().enumerate() {
        frames.push(FrameEntry {
            id: format!("v{i:02}"),
            path: PathBuf::from(format!("synthetic-{tag}-{}/v{i:02}.png", std::process::id())),
            width: W,
            height: H,
            sharpness: 1.0,
            ..Default::default()
        });
        let mut kps = vec![];
        let mut map = vec![None; sc.points.len()];
        for (pi, x) in sc.points.iter().enumerate() {
            if let Some(q) = ba::project_px(r, t, &l, x) {
                if q[0] >= 0.0 && q[1] >= 0.0 && q[0] < W as f64 && q[1] < H as f64 {
                    map[pi] = Some(kps.len() as u32);
                    kps.push(Keypoint {
                        x: (q[0] + noise * rng.gauss()) as f32,
                        y: (q[1] + noise * rng.gauss()) as f32,
                        scale: 2.0,
                        angle: 0.0,
                        response: 1.0,
                        descriptor: [0.0; 128],
                    });
                }
            }
        }
        feats.push(FeatureSet { frame_idx: i, keypoints: kps });
        kp_of.push(map);
    }
    let mut matches = vec![];
    for i in 0..sc.cams.len() {
        for j in i + 1..sc.cams.len() {
            let corr: Vec<[u32; 2]> =
                (0..sc.points.len()).filter_map(|p| Some([kp_of[i][p]?, kp_of[j][p]?])).collect();
            if corr.len() >= 20 {
                matches.push(MatchPair { i, j, correspondences: corr, inlier_f: None, inlier_e: None });
            }
        }
    }
    let intr =
        Intrinsics { width: W, height: H, focal: F, cx: l[1], cy: l[2], fixed: true, ..Default::default() };
    let packet = IngestedPacket {
        frames,
        masks: vec![None; sc.cams.len()],
        intrinsics: Some(intr),
        ..Default::default()
    };
    (packet, feats, matches, kp_of)
}

#[test]
fn incremental_sfm_recovers_cameras_up_to_similarity() {
    let sc = scene(10, 500, 21);
    let (packet, feats, matches, _) = synthetic_packet(&sc, "inc", 0.3, 22);
    let mut model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    assert_eq!(model.poses.len(), 10);
    assert_eq!(model.registered_count(), 10, "{:?}", model.notes);
    assert_eq!(model.frame, FrameKind::ArbitraryScale);
    assert!(model.mean_reproj_px < 0.6, "{}", model.mean_reproj_px);
    assert!(model.inlier_tracks > 300);
    let truth: Vec<[f64; 3]> = sc.cams.iter().map(|(r, t)| camera_center_from_w2c(r, t)).collect();
    let got: Vec<[f64; 3]> = model.poses.iter().map(|p| p.center()).collect();
    let rms = umeyama_rms(&got, &truth);
    assert!(rms < 0.02, "center rms after similarity {rms}");
    let before = model.mean_reproj_px;
    ba::bundle_adjust(&packet, &mut model).unwrap();
    assert!(model.mean_reproj_px <= 1.01 * before, "{before} -> {}", model.mean_reproj_px);
    assert!(model.poses.iter().all(|p| p.cov_center.iter().all(|v| v.is_finite())));
    assert!(model.poses.iter().filter(|p| p.cov_center[0] > 0.0).count() >= 8);
    let got: Vec<[f64; 3]> = model.poses.iter().map(|p| p.center()).collect();
    assert!(umeyama_rms(&got, &truth) < 0.02);
}

#[test]
fn incremental_sfm_marks_disconnected_views_unregistered() {
    let sc = scene(8, 400, 31);
    let (mut packet, mut feats, mut matches, _) = synthetic_packet(&sc, "disc", 0.2, 32);
    let mut rng = Rng::new(33);
    let lonely = (0..200)
        .map(|_| Keypoint {
            x: rng.range(0.0, 639.0) as f32,
            y: rng.range(0.0, 479.0) as f32,
            scale: 2.0,
            angle: 0.0,
            response: 1.0,
            descriptor: [0.0; 128],
        })
        .collect();
    packet.frames.push(FrameEntry {
        id: "lonely".into(),
        path: PathBuf::from(format!("synthetic-disc-{}/lonely.png", std::process::id())),
        width: W,
        height: H,
        sharpness: 1.0,
        ..Default::default()
    });
    packet.masks.push(None);
    feats.push(FeatureSet { frame_idx: 8, keypoints: lonely });
    matches.retain(|m| m.i != 8 && m.j != 8);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    assert_eq!(model.poses.len(), 9);
    assert!(!model.poses[8].registered);
    assert_eq!(model.registered_count(), 8);
}

#[test]
fn self_calibrates_focal_without_intrinsics() {
    let sc = scene(10, 500, 41);
    let (mut packet, feats, mut matches, _) = synthetic_packet(&sc, "selfcal", 0.3, 42);
    packet.intrinsics = None;
    for m in matches.iter_mut() {
        let a: Vec<[f64; 2]> = m
            .correspondences
            .iter()
            .map(|c| {
                [feats[m.i].keypoints[c[0] as usize].x as f64, feats[m.i].keypoints[c[0] as usize].y as f64]
            })
            .collect();
        let b: Vec<[f64; 2]> = m
            .correspondences
            .iter()
            .map(|c| {
                [feats[m.j].keypoints[c[1] as usize].x as f64, feats[m.j].keypoints[c[1] as usize].y as f64]
            })
            .collect();
        m.inlier_f = sfm::eight_point(&a, &b, false);
    }
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    assert!(model.registered_count() >= 9, "{:?}", model.notes);
    let f = model.poses[0].focal;
    assert!((f / F - 1.0).abs() < 0.05, "focal {f}");
    assert!(model.mean_reproj_px < 0.8);
}

fn texture(w: usize, h: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let mut v = vec![0.5; w * h];
    for _ in 0..500 {
        let (cx, cy) = (rng.range(-20.0, w as f64 + 20.0), rng.range(-20.0, h as f64 + 20.0));
        let s = rng.range(2.0, 9.0);
        let a = rng.range(-0.45, 0.45);
        let r = (3.0 * s) as i64;
        for y in (cy as i64 - r).max(0)..(cy as i64 + r).min(h as i64) {
            for x in (cx as i64 - r).max(0)..(cx as i64 + r).min(w as i64) {
                let d2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2);
                v[y as usize * w + x as usize] += a * (-d2 / (2.0 * s * s)).exp();
            }
        }
    }
    v
}

fn to_img(w: usize, h: usize, f: impl Fn(f64, f64) -> f64) -> sight::image::Img {
    let mut img = sight::image::Img::new(w, h, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            let g = (f(x as f64, y as f64).clamp(0.0, 1.0) * 255.0).round() as u8;
            img.set(x as i64, y as i64, [g, g / 2 + 60, 255 - g]);
        }
    }
    img
}

fn bilinear(v: &[f64], w: usize, h: usize, x: f64, y: f64) -> f64 {
    if x < 0.0 || y < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 {
        return 0.5;
    }
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    v[y0 * w + x0] * (1.0 - fx) * (1.0 - fy)
        + v[y0 * w + x1] * fx * (1.0 - fy)
        + v[y1 * w + x0] * (1.0 - fx) * fy
        + v[y1 * w + x1] * fx * fy
}

#[test]
fn features_match_a_warped_texture() {
    let (w, h) = (320usize, 240usize);
    let tex = texture(w, h, 51);
    let ang: f64 = 6f64.to_radians();
    let (ca, sa) = (ang.cos(), ang.sin());
    let warp = |x: f64, y: f64| -> [f64; 2] {
        let (dx, dy) = (x - 160.0, y - 120.0);
        [160.0 + 1.04 * (ca * dx - sa * dy) + 6.0, 120.0 + 1.04 * (sa * dx + ca * dy) - 4.0]
    };
    let inv = |x: f64, y: f64| -> [f64; 2] {
        let (dx, dy) = ((x - 166.0) / 1.04, (y - 116.0) / 1.04);
        [160.0 + ca * dx + sa * dy, 120.0 - sa * dx + ca * dy]
    };
    let dir = temp_dir("feat");
    std::fs::create_dir_all(dir.join("frames")).unwrap();
    let a = to_img(w, h, |x, y| bilinear(&tex, w, h, x, y));
    let b = to_img(w, h, |x, y| {
        let p = inv(x, y);
        bilinear(&tex, w, h, p[0], p[1])
    });
    let pa = dir.join("frames").join("a.png");
    let pb = dir.join("frames").join("b.png");
    sight::image::save_png(&a, &pa.to_string_lossy()).unwrap();
    sight::image::save_png(&b, &pb.to_string_lossy()).unwrap();
    let frames = vec![
        FrameEntry {
            id: "a".into(),
            path: pa.clone(),
            width: w as u32,
            height: h as u32,
            sharpness: 1.0,
            ..Default::default()
        },
        FrameEntry {
            id: "b".into(),
            path: pb.clone(),
            width: w as u32,
            height: h as u32,
            sharpness: 1.0,
            ..Default::default()
        },
    ];
    let packet = IngestedPacket { frames, masks: vec![None, None], ..Default::default() };
    let (feats, matches) = sight::features::extract_and_match(&packet).unwrap();
    assert_eq!(feats.len(), 2);
    assert!(feats[0].keypoints.len() > 100, "{}", feats[0].keypoints.len());
    assert!(feats[0]
        .keypoints
        .iter()
        .all(|k| (k.descriptor.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-3));
    assert_eq!(matches.len(), 1);
    let m = &matches[0];
    assert!(m.inlier_f.is_some());
    assert!(m.correspondences.len() >= 40, "{}", m.correspondences.len());
    let good = m
        .correspondences
        .iter()
        .filter(|c| {
            let ka = &feats[0].keypoints[c[0] as usize];
            let kb = &feats[1].keypoints[c[1] as usize];
            let p = warp(ka.x as f64, ka.y as f64);
            (p[0] - kb.x as f64).hypot(p[1] - kb.y as f64) < 3.0
        })
        .count();
    assert!(good as f64 >= 0.9 * m.correspondences.len() as f64, "{good} of {}", m.correspondences.len());
    let s = sight::features::frame_samples(&packet, 1).unwrap();
    assert_eq!(s.xy.len(), feats[1].keypoints.len());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ingest_reads_frames_metadata_masks_and_intrinsics() {
    let dir = temp_dir("ingest");
    std::fs::create_dir_all(dir.join("frames")).unwrap();
    std::fs::create_dir_all(dir.join("masks")).unwrap();
    let tex = texture(96, 64, 61);
    let img = to_img(96, 64, |x, y| bilinear(&tex, 96, 64, x, y));
    for name in ["a.png", "b.png", "c.png"] {
        sight::image::save_png(&img, &dir.join("frames").join(name).to_string_lossy()).unwrap();
    }
    let mut mask = sight::image::Img::new(96, 64, [0, 0, 0]);
    for y in 10..40 {
        for x in 20..60 {
            mask.set(x, y, [255, 255, 255]);
        }
    }
    sight::image::save_png(&mask, &dir.join("masks").join("a.png").to_string_lossy()).unwrap();
    let meta = sight::json::json!({
        "frames": [{ "file": "frames/a.png", "id": "alpha", "timestampS": 1.5 }],
        "measurementRequests": [{ "id": "height", "definition": "top minus bottom" }]
    });
    std::fs::write(dir.join("inputs.json"), meta.to_string()).unwrap();
    let intr =
        sight::json::json!({ "size": [192, 128], "focal": 200.0, "principal": [95.5, 63.5], "k1": -0.1 });
    std::fs::write(dir.join("intrinsics.json"), intr.to_string()).unwrap();
    let args = AutoArgs { input: Some(dir.clone()), out: dir.join("out"), ..Default::default() };
    let p = sight::ingest::ingest_packet(&args).unwrap();
    let ids: Vec<&str> = p.frames.iter().map(|f| f.id.as_str()).collect();
    assert_eq!(ids, vec!["alpha", "b", "c"]);
    assert_eq!(p.frames[0].timestamp_s, Some(1.5));
    assert!(p.frames.iter().all(|f| f.width == 96 && f.height == 64 && f.sharpness > 0.0));
    assert!(p.has_masks);
    let m = p.masks[0].as_ref().unwrap();
    assert!(m.is_foreground(30, 20) && !m.is_foreground(5, 5));
    assert!(p.masks[1].is_none());
    let k = p.intrinsics.as_ref().unwrap();
    assert!((k.focal - 100.0).abs() < 1e-9, "{}", k.focal);
    assert!((k.k1 + 0.1).abs() < 1e-12);
    assert_eq!(p.requests.len(), 1);
    assert_eq!(p.requests[0].id, "height");
    assert!(p.warnings.iter().any(|w| w.contains("masks")));
    let model = SparseModel::default();
    assert!(!sight::auto::is_specimen(&p, &model));
    for name in ["b.png.png", "c.png.png"] {
        sight::image::save_png(&mask, &dir.join("masks").join(name).to_string_lossy()).unwrap();
    }
    let full = sight::ingest::ingest_packet(&args).unwrap();
    assert!(sight::auto::is_specimen(&full, &model));
    let subset = sight::ingest::ingest_packet(&AutoArgs { max_frames: Some(2), ..args }).unwrap();
    assert!(!subset.full_optical);
    assert!(!sight::auto::is_specimen(&subset, &model));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn footprints_parse_polygons_and_multipolygons() {
    let v = sight::json::json!({
        "type": "FeatureCollection",
        "features": [
            { "type": "Feature", "id": "tower", "properties": { "height": "64", "building": "yes" },
              "geometry": { "type": "Polygon", "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]] } },
            { "type": "Feature", "properties": { "building:levels": 3, "building": "house" },
              "geometry": { "type": "MultiPolygon", "coordinates": [[[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]], [[[2.0, 2.0], [3.0, 2.0], [2.0, 3.0], [2.0, 2.0]]]] } }
        ]
    });
    let fp = sight::ingest::parse_footprints(&v);
    assert_eq!(fp.len(), 3);
    assert_eq!(fp[0].height_m, Some(64.0));
    assert_eq!(fp[1].height_m, Some(9.0));
    assert_eq!(fp[1].kind.as_deref(), Some("house"));
    assert_ne!(fp[1].id, fp[2].id);
}

#[test]
fn guided_completion_recovers_withheld_observations() {
    let sc = scene(6, 280, 97);
    let (packet, mut features, mut matches, keys) = synthetic_packet(&sc, "complete", 0.1, 98);
    let last = keys.len() - 1;
    let visible: Vec<_> = (0..100).filter(|&p| keys.iter().all(|v| v[p].is_some())).collect();
    assert!(visible.len() > 30);
    for f in 0..keys.len() {
        for &p in &visible {
            features[f].keypoints[keys[f][p].unwrap() as usize].descriptor[p] = 1.0;
        }
    }
    let hidden: std::collections::HashSet<_> = visible.iter().map(|&p| keys[last][p].unwrap()).collect();
    for m in &mut matches {
        if m.j == last {
            m.correspondences.retain(|c| !hidden.contains(&c[1]));
        }
    }
    for (i, &p) in visible.iter().enumerate() {
        let keypoint = &mut features[last].keypoints[keys[last][p].unwrap() as usize];
        match i % 3 {
            0 => keypoint.descriptor = [0.0; 128],
            1 => keypoint.x += 9.0,
            _ => {}
        }
    }
    let model = sfm::reconstruct_sparse(&packet, &features, &matches).unwrap();
    assert_eq!(model.registered_count(), keys.len());
    let mut recovered = 0;
    for (i, &p) in visible.iter().enumerate() {
        let anchor = (0, keys[0][p].unwrap() as usize);
        let target = (last, keys[last][p].unwrap() as usize);
        let track = model.tracks.iter().find(|t| t.obs.contains(&anchor)).unwrap();
        assert_eq!(track.obs.contains(&target), i % 3 == 2);
        recovered += usize::from(track.obs.contains(&target));
    }
    assert_eq!(recovered, visible.len() / 3);
    assert!(model.mean_reproj_px < 0.3);
}

#[test]
fn calibrated_pair_with_twenty_four_inliers_can_initialize() {
    let sc = scene(2, 24, 107);
    let (packet, features, matches, _) = synthetic_packet(&sc, "small", 0.03, 108);
    let model = sfm::reconstruct_sparse(&packet, &features, &matches).unwrap();
    assert_eq!(model.registered_count(), 2);
    assert!(model.inlier_tracks >= 20);
    assert!(model.mean_reproj_px < 0.3);
}

fn rand_unit_desc(rng: &mut Rng) -> [f32; 128] {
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

fn descent_packet(
    cams: &[([f64; 9], [f64; 3], &str, f64)],
    points: &[[f64; 3]],
    descs: &[[f32; 128]],
    tag: &str,
    noise: f64,
    seed: u64,
    cross_take_matches: bool,
) -> (IngestedPacket, Vec<FeatureSet>, Vec<MatchPair>) {
    let mut rng = Rng::new(seed);
    let l = lens();
    let mut frames = vec![];
    let mut feats = vec![];
    let mut kp_of: Vec<Vec<Option<u32>>> = vec![];
    for (i, (r, t, take, ts)) in cams.iter().enumerate() {
        frames.push(FrameEntry {
            id: format!("{take}-{i:02}"),
            path: PathBuf::from(format!("synthetic-{tag}-{}/{take}-{i:02}.png", std::process::id())),
            timestamp_s: Some(*ts),
            take: Some((*take).to_string()),
            width: W,
            height: H,
            sharpness: 1.0,
        });
        let mut kps = vec![];
        let mut map = vec![None; points.len()];
        for (pi, x) in points.iter().enumerate() {
            if let Some(q) = ba::project_px(r, t, &l, x) {
                if q[0] >= 4.0 && q[1] >= 4.0 && q[0] < W as f64 - 4.0 && q[1] < H as f64 - 4.0 {
                    map[pi] = Some(kps.len() as u32);
                    kps.push(Keypoint {
                        x: (q[0] + noise * rng.gauss()) as f32,
                        y: (q[1] + noise * rng.gauss()) as f32,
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
    let mut matches = vec![];
    for i in 0..cams.len() {
        for j in i + 1..cams.len() {
            if !cross_take_matches && cams[i].2 != cams[j].2 {
                continue;
            }
            let corr: Vec<[u32; 2]> =
                (0..points.len()).filter_map(|p| Some([kp_of[i][p]?, kp_of[j][p]?])).collect();
            if corr.len() >= 20 {
                matches.push(MatchPair { i, j, correspondences: corr, inlier_f: None, inlier_e: None });
            }
        }
    }
    let intr =
        Intrinsics { width: W, height: H, focal: F, cx: l[1], cy: l[2], fixed: true, ..Default::default() };
    let packet = IngestedPacket {
        frames,
        masks: vec![None; cams.len()],
        intrinsics: Some(intr),
        ..Default::default()
    };
    (packet, feats, matches)
}

fn max_step_ratio(model: &SparseModel, indices: &[usize]) -> f64 {
    let mut pts = vec![];
    for &i in indices {
        if model.poses[i].registered {
            pts.push(model.poses[i].center());
        }
    }
    let steps: Vec<f64> = pts.windows(2).map(|w| norm(&sub(&w[1], &w[0]))).collect();
    if steps.len() < 2 {
        return 0.0;
    }
    let mut s = steps.clone();
    s.sort_by(|a, b| a.total_cmp(b));
    let med = s[s.len() / 2];
    if med <= 1e-12 {
        return 0.0;
    }
    steps.iter().copied().fold(0.0, f64::max) / med
}

#[test]
fn near_field_parallax_initializes_with_distant_background() {
    let mut rng = Rng::new(201);
    let mut cams = vec![];
    for i in 0..8 {
        let z = 20.0 - 0.8 * i as f64;
        let (r, t) = look_at([0.05 * i as f64, -12.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-a", i as f64 * 0.5));
    }
    let mut points = vec![];
    for _ in 0..100 {
        points.push([rng.range(-2.5, 2.5), rng.range(-1.0, 1.0), rng.range(12.0, 22.0)]);
    }
    for _ in 0..350 {
        points.push([rng.range(-120.0, 120.0), rng.range(240.0, 320.0), rng.range(-30.0, 80.0)]);
    }
    let descs: Vec<[f32; 128]> = (0..points.len()).map(|_| rand_unit_desc(&mut rng)).collect();
    let (packet, feats, matches) = descent_packet(&cams, &points, &descs, "nearbg", 0.2, 202, true);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    assert_eq!(model.registered_count(), 8, "{:?}", model.notes);
    assert!(model.mean_reproj_px < 0.6, "{}", model.mean_reproj_px);
    assert!(max_step_ratio(&model, &(0..8).collect::<Vec<_>>()) < 2.0);
    let truth: Vec<[f64; 3]> = cams.iter().map(|(r, t, _, _)| camera_center_from_w2c(r, t)).collect();
    let got: Vec<[f64; 3]> = model.poses.iter().map(|p| p.center()).collect();
    assert!(umeyama_rms(&got, &truth) < 0.15);
}

#[test]
fn multi_take_with_distant_background_avoids_pnp_jumps() {
    let mut rng = Rng::new(301);
    let mut cams = vec![];
    for i in 0..8 {
        let z = 30.0 - 0.9 * i as f64;
        let (r, t) = look_at([0.04 * i as f64, -14.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-a", 1.0 + i as f64 * 0.5));
    }
    for i in 0..8 {
        let z = 19.0 - 0.9 * i as f64;
        let (r, t) = look_at([0.35 + 0.03 * i as f64, -14.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-b", 7.0 + i as f64 * 0.5));
    }
    let mut points = vec![];
    for _ in 0..160 {
        points.push([rng.range(-3.0, 3.0), rng.range(-1.5, 1.5), rng.range(10.0, 32.0)]);
    }
    for _ in 0..260 {
        points.push([rng.range(-140.0, 140.0), rng.range(260.0, 340.0), rng.range(-40.0, 90.0)]);
    }
    let descs: Vec<[f32; 128]> = (0..points.len()).map(|_| rand_unit_desc(&mut rng)).collect();
    let (packet, feats, matches) = descent_packet(&cams, &points, &descs, "multitake", 0.2, 302, true);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    assert_eq!(model.registered_count(), 16, "{:?}", model.notes);
    assert!(model.mean_reproj_px < 0.6, "{}", model.mean_reproj_px);
    assert!(max_step_ratio(&model, &(0..8).collect::<Vec<_>>()) < 2.5);
    assert!(max_step_ratio(&model, &(8..16).collect::<Vec<_>>()) < 2.5);
    let truth: Vec<[f64; 3]> = cams.iter().map(|(r, t, _, _)| camera_center_from_w2c(r, t)).collect();
    let got: Vec<[f64; 3]> = model.poses.iter().map(|p| p.center()).collect();
    assert!(umeyama_rms(&got, &truth) < 0.2);
}

#[test]
fn multi_component_sim3_merge_joins_bridged_takes() {
    let mut rng = Rng::new(401);
    let mut cams = vec![];
    for i in 0..8 {
        let z = 24.0 - 0.8 * i as f64;
        let (r, t) = look_at([0.03 * i as f64, -12.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-a", 1.0 + i as f64 * 0.5));
    }
    for i in 0..8 {
        let z = 16.0 - 0.8 * i as f64;
        let (r, t) = look_at([0.24 + 0.03 * i as f64, -12.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-b", 6.0 + i as f64 * 0.5));
    }
    let mut points = vec![];
    for _ in 0..260 {
        points.push([rng.range(-4.5, 4.5), rng.range(-2.5, 4.5), rng.range(8.0, 26.0)]);
    }
    let descs: Vec<[f32; 128]> = (0..points.len()).map(|_| rand_unit_desc(&mut rng)).collect();
    let (packet, feats, matches) = descent_packet(&cams, &points, &descs, "sim3merge", 0.15, 402, false);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    assert_eq!(model.registered_count(), 16, "{:?}", model.notes);
    assert!(model.mean_reproj_px < 0.6, "{}", model.mean_reproj_px);
    assert!(max_step_ratio(&model, &(0..8).collect::<Vec<_>>()) < 2.5);
    assert!(max_step_ratio(&model, &(8..16).collect::<Vec<_>>()) < 2.5);
    let truth: Vec<[f64; 3]> = cams.iter().map(|(r, t, _, _)| camera_center_from_w2c(r, t)).collect();
    let got: Vec<[f64; 3]> = model.poses.iter().map(|p| p.center()).collect();
    assert!(umeyama_rms(&got, &truth) < 0.15);
}

#[test]
fn disconnected_takes_without_visual_overlap_do_not_false_merge() {
    let mut rng = Rng::new(501);
    let mut cams = vec![];
    for i in 0..8 {
        let z = 30.0 - 0.8 * i as f64;
        let (r, t) = look_at([0.02 * i as f64, -12.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-a", 1.0 + i as f64 * 0.5));
    }
    for i in 0..6 {
        let z = -30.0 - 0.8 * i as f64;
        let (r, t) = look_at([100.0 + 0.02 * i as f64, -12.0, z], [100.0, 0.0, z]);
        cams.push((r, t, "take-b", 6.0 + i as f64 * 0.5));
    }
    let mut points = vec![];
    for _ in 0..160 {
        points.push([rng.range(-3.0, 3.0), rng.range(-1.5, 2.0), rng.range(22.0, 32.0)]);
    }
    for _ in 0..140 {
        points.push([rng.range(97.0, 103.0), rng.range(-1.5, 2.0), rng.range(-36.0, -28.0)]);
    }
    let descs: Vec<[f32; 128]> = (0..points.len()).map(|_| rand_unit_desc(&mut rng)).collect();
    let (packet, feats, matches) = descent_packet(&cams, &points, &descs, "disjoint", 0.15, 502, false);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    assert_eq!(model.registered_count(), 8, "{:?}", model.notes);
    assert!(model.poses[..8].iter().all(|p| p.registered));
    assert!(model.poses[8..].iter().all(|p| !p.registered));
    assert!(model.mean_reproj_px < 0.6);
}
