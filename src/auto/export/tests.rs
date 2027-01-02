use super::*;
use crate::auto_types::evidence::{LensCalibration, PoseCovariance, SolveEvidence};
use crate::auto_types::{FrameEntry, Intrinsics, Keypoint};
use crate::features::FrameSamples;
use crate::geom::{add, mul3, mv3, rodrigues, tr3, Rng};
use crate::orient::FOCUS_AXES;

fn orbit(count: usize, sweep: f64, height: f64) -> Vec<V3> {
    (0..count)
        .map(|i| {
            let a = (sweep * i as f64 / (count - 1) as f64).to_radians();
            [5. * a.cos(), 5. * a.sin(), height]
        })
        .collect()
}

/// Six cameras with a distorted lens around 200 points, observed with noise.
fn fixture() -> (IngestedPacket, SparseModel, Vec<FeatureSet>) {
    let mut rng = Rng::new(4);
    let points: Vec<V3> =
        (0..200).map(|_| [rng.range(-1.2, 1.2), rng.range(-1.2, 1.2), rng.range(-0.8, 0.8)]).collect();
    let lens = Intrinsics {
        width: 640,
        height: 480,
        focal: 600.,
        cx: 322.,
        cy: 238.,
        k1: -0.12,
        k2: 0.03,
        p1: 0.001,
        p2: -0.0005,
        fixed: true,
    };
    let mut packet = IngestedPacket { intrinsics: Some(lens.clone()), ..Default::default() };
    let mut model = SparseModel::default();
    model.tracks = points.iter().map(|&xyz| Track3D { xyz, ..Default::default() }).collect();
    let mut features = Vec::new();
    for (i, mut eye) in orbit(6, 80., 1.5).into_iter().enumerate() {
        eye[2] += 0.3 * (i % 2) as f64;
        let id = format!("f{i:02}");
        packet.frames.push(FrameEntry {
            id: id.clone(),
            path: format!("export-fixture/{id}.png").into(),
            timestamp_s: Some(0.5 * i as f64),
            width: 640,
            height: 480,
            ..Default::default()
        });
        let c = crate::geom::Camera::look_at(eye, [0.; 3], 600., 322., 238.);
        let pose = CameraPose {
            frame_idx: i,
            id,
            r_w2c: c.r,
            t_w2c: c.t,
            focal: lens.focal,
            focal_y: 610.,
            cx: lens.cx,
            cy: lens.cy,
            k1: lens.k1,
            k2: lens.k2,
            p1: lens.p1,
            p2: lens.p2,
            registered: true,
            ..Default::default()
        };
        let keypoints: Vec<Keypoint> = points
            .iter()
            .enumerate()
            .map(|(k, x)| {
                let q = pose.project(x).unwrap();
                model.tracks[k].obs.push((i, k));
                Keypoint {
                    x: (q[0] + 0.3 * rng.gauss()) as f32,
                    y: (q[1] + 0.3 * rng.gauss()) as f32,
                    scale: 2.,
                    angle: 0.,
                    response: 1.,
                    descriptor: [0.; 128],
                }
            })
            .collect();
        let xy = keypoints.iter().map(|k| [k.x, k.y]).collect();
        packet.remember_samples(i, FrameSamples { xy, rgb: vec![[0; 3]; points.len()] });
        features.push(FeatureSet { frame_idx: i, keypoints });
        model.poses.push(pose);
    }
    (packet, model, features)
}

fn adjusted() -> (IngestedPacket, SparseModel) {
    let (packet, mut model, _) = fixture();
    crate::ba::bundle_adjust(&packet, &mut model).unwrap();
    (packet, model)
}

fn scene() -> SceneFrame {
    SceneFrame { up: [0., 0., 2.], focus: [0.; 3], focus_method: FOCUS_AXES.into(), ..Default::default() }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sight-export-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-9 * (1. + b.abs()), "{a} != {b}");
}

#[test]
fn exported_tracks_reproduce_the_solved_error() {
    let (packet, model) = adjusted();
    // No features: every pixel must come from the recorded evidence.
    let doc = build(&packet, &model, &[], Some(&scene())).unwrap();
    let dir = temp_dir("roundtrip");
    let path = dir.join(MODEL_FILE);
    doc.write(&path).unwrap();
    let back = ModelDocument::read(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(back, doc);

    close(back.reproj_px, model.mean_reproj_px);
    let (total, each) = back.reprojection();
    close(total.unwrap(), model.mean_reproj_px);
    for (c, e) in back.cameras.iter().zip(each) {
        close(c.reproj_px.unwrap(), e.unwrap());
    }

    assert_eq!(back.space, Space::Arbitrary);
    assert_eq!(back.lenses.len(), 1);
    let lens = &back.lenses[0];
    assert_eq!((lens.fx, lens.k1, lens.k2, lens.p1, lens.p2), (600., -0.12, 0.03, 0.001, -0.0005));
    close(lens.fy, 610.);
    assert_eq!(back.cameras[3].at, Some(1.5));
    assert!(back.cameras.iter().all(|c| c.cov.is_some() && c.pose_sigma_px.is_some()));
    assert_eq!(back.tracks[7].id, "f00:7");
    let sigma = back.tracks[0].seen[0].sigma_px.unwrap();
    assert!((sigma - 0.3).abs() < 0.05, "sigma {sigma}");
    assert_eq!(back.up, Some([0., 0., 1.]));
    assert!((back.arc_deg.unwrap() - 76.).abs() < 5., "{:?}", back.arc_deg);
}

#[test]
fn track_ids_survive_outliers_and_reordering() {
    let (packet, mut model, _) = fixture();
    let mut xy = packet.cached_samples(0).unwrap().xy.clone();
    xy[10][0] += 25.;
    packet.remember_samples(0, FrameSamples { xy, rgb: vec![[0; 3]; 200] });
    crate::ba::bundle_adjust(&packet, &mut model).unwrap();
    model.tracks.reverse();
    let doc = build(&packet, &model, &[], None).unwrap();
    let track = doc.tracks.iter().find(|t| t.id == "f00:10").unwrap();
    assert_eq!(track.seen.len(), 5);
    assert!(track.seen.iter().all(|s| s.frame != "f00"));
    close(doc.reproj_px, model.mean_reproj_px);
}

#[test]
fn refined_pixels_take_precedence_over_keypoints() {
    let (packet, mut model, features) = fixture();
    let raw = build(&packet, &model, &features, None).unwrap();
    assert!(raw.tracks[0].seen[0].sigma_px.is_none());
    model.evidence.tracks = model
        .tracks
        .iter()
        .map(|t| TrackEvidence {
            anchor: t.obs[0],
            seen: t
                .obs
                .iter()
                .map(|&(frame_idx, keypoint)| {
                    let q = model.poses[frame_idx].project(&t.xyz).unwrap();
                    Observation { frame_idx, keypoint, px: [q[0] + 0.25, q[1]], sigma_px: Some(0.2) }
                })
                .collect(),
        })
        .collect();
    close(build(&packet, &model, &features, None).unwrap().reproj_px, 0.25);
}

fn covariance() -> PoseCovariance {
    std::array::from_fn(|k| if k % 7 == 0 { 1. + (k / 7) as f64 } else { 0.1 * (k / 6 + k % 6) as f64 })
}

#[test]
fn missing_values_are_omitted() {
    let (mut packet, mut model, features) = fixture();
    packet.frames[0].timestamp_s = None;
    packet.frames[1].timestamp_s = Some(-1.);
    model.poses[5].focal = 700.;
    model.evidence = SolveEvidence {
        cameras: model
            .poses
            .iter()
            .map(|p| CameraEvidence {
                frame_idx: p.frame_idx,
                r_w2c: p.r_w2c,
                t_w2c: p.t_w2c,
                cov: (p.frame_idx == 0).then_some([0.; 36]),
                pose_sigma_px: Some(0.1),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let vague = SceneFrame { low_confidence: true, focus_method: FOCUS_CAMERAS.into(), ..scene() };
    model.tracks.truncate(5);
    let doc = build(&packet, &model, &features, Some(&vague)).unwrap();
    assert_eq!(doc.lenses.len(), 2);
    assert_eq!(doc.cameras[5].lens, "lens-1");
    let v: Value = crate::json::from_str(&doc.to_text()).unwrap();
    for key in ["up", "focus", "arcDeg"] {
        assert!(v.get(key).is_none(), "{key}");
    }
    for key in ["at", "cov", "poseSigmaPx"] {
        assert!(v["cameras"][0].get(key).is_none() && v["cameras"][1].get(key).is_none(), "{key}");
    }
    assert!(v["tracks"][0]["seen"][0].get("sigmaPx").is_none());
    assert!(build(&packet, &model, &[], None).is_none());
}

#[test]
fn covariance_follows_a_similarity_only() {
    let (packet, mut model, features) = fixture();
    model.evidence.cameras = model
        .poses
        .iter()
        .map(|p| CameraEvidence {
            frame_idx: p.frame_idx,
            lens: 0,
            r_w2c: p.r_w2c,
            t_w2c: p.t_w2c,
            cov: Some(covariance()),
            pose_sigma_px: Some(0.1),
        })
        .collect();
    // A quarter turn about z swaps the x and y variances.
    let (turn, scale) = (rodrigues(&[0., 0., std::f64::consts::FRAC_PI_2]), 3.);
    let carry = |x: &V3| add(&[100., 50., 7.], &mv3(&turn, x), scale);
    for p in &mut model.poses {
        let center = carry(&p.center());
        p.r_w2c = mul3(&p.r_w2c, &tr3(&turn));
        p.t_w2c = mv3(&p.r_w2c, &center).map(|v| -v);
    }
    for t in &mut model.tracks {
        t.xyz = carry(&t.xyz);
    }
    model.frame = FrameKind::Local;
    let doc = build(&packet, &model, &features, None).unwrap();
    assert_eq!(doc.space, Space::Metric);
    let cov = doc.cameras[2].cov.unwrap();
    close(cov[0], 2.);
    close(cov[7], 1.);
    close(cov[21], 45.);
    close(cov[35], 54.);
    close(cov[17], 0.7 * 3.);
    assert_eq!(doc.cameras[2].pose_sigma_px, Some(0.1));

    model.poses[1].t_w2c[0] += 0.5;
    let doc = build(&packet, &model, &features, None).unwrap();
    assert!(doc.cameras.iter().all(|c| c.cov.is_none() && c.pose_sigma_px.is_none()));
}

fn views(centers: &[V3], target: impl Fn(V3) -> V3) -> Vec<Camera> {
    centers
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let g = crate::geom::Camera::look_at(c, target(c), 600., 320., 240.);
            let pose = CameraPose { r_w2c: g.r, t_w2c: g.t, ..Default::default() };
            Camera {
                frame: i.to_string(),
                lens: "l".into(),
                center: c,
                quat: pose.qxyzw(),
                ..Default::default()
            }
        })
        .collect()
}

#[test]
fn arc_measures_travel_around_the_subject() {
    let (_, model, _) = fixture();
    let lens = [Lens { id: "l".into(), width: 640, height: 480, fx: 600., fy: 600., ..Default::default() }];
    let tracks: Vec<Track> = model.tracks.iter().map(|t| Track { at: t.xyz, ..Default::default() }).collect();
    let (deg, target) = arc::measure(&views(&orbit(9, 60., 0.), |_| [0.; 3]), &lens, &tracks).unwrap();
    assert!((deg - 60.).abs() < 4., "{deg}");
    assert!(norm(&target) < 0.5, "{target:?}");

    // Turning on the spot sweeps nothing.
    let eye = [5., 0., 0.];
    let mut pan = views(&[eye], |_| [0.; 3]);
    pan.extend(views(&[eye], |_| [0., 1., 0.]));
    close(arc::measure(&pan, &lens, &tracks).unwrap().0, 0.);
    assert!(arc::measure(&pan, &lens, &tracks[..5]).is_none());
}

#[test]
fn calibration_verdicts_follow_their_lenses() {
    let (packet, mut model, features) = fixture();
    model.evidence.cameras = model
        .poses
        .iter()
        .map(|p| CameraEvidence { frame_idx: p.frame_idx, lens: p.frame_idx / 3, ..Default::default() })
        .collect();
    let plain = build(&packet, &model, &features, None).unwrap();
    assert!(!plain.to_text().contains("calibration"));

    model.evidence.calibration = vec![LensCalibration {
        lens: 1,
        verdict: CalibrationVerdict::Unobservable,
        reasons: vec!["halves disagree".into(), String::new()],
        focal_sigma_rel: Some(f64::NAN),
        split_half_focal_px: Some([580., 640.]),
        hypotheses: vec![FocalHypothesis { focal_px: 600., held_out_px: Some(0.4), registered: Some(6) }],
        ..Default::default()
    }];
    let doc = build(&packet, &model, &features, None).unwrap();
    let v: Value = crate::json::from_str(&doc.to_text()).unwrap();
    let c = &v["calibration"][0];
    assert_eq!(doc.calibration.len(), 1);
    assert!(c["lens"] == "lens-1" && c["verdict"] == "unobservable" && c["model"] == "f+cx+cy+k1+k2+p");
    assert!(c.get("focalSigmaRel").is_none());
    assert_eq!(c["hypotheses"][0]["heldOutPx"].as_f64(), Some(0.4));
    assert_eq!(doc.calibration[0].reasons, ["halves disagree"]);
    assert!((70. ..140.).contains(&doc.calibration[0].parallax_deg.unwrap()));
    assert_eq!(crate::json::from_value::<ModelDocument>(v).unwrap(), doc);
}

#[test]
fn publishing_and_rescaling_manage_only_exports() {
    let (packet, model, features) = fixture();
    let mut doc = build(&packet, &model, &features, Some(&scene())).unwrap();
    doc.cameras[0].cov = Some(covariance());
    let (dir, other) = (temp_dir("publish"), temp_dir("scaled"));
    let path = dir.join(MODEL_FILE);
    let reliability = crate::json!({"status": "conditional", "blockers": [], "cautions": [], "action": "x"});
    assert_eq!(publish(&dir, Some(doc.clone()), &reliability).unwrap(), Some(path.clone()));
    assert_eq!(ModelDocument::read(&path).unwrap().reliability.status, "conditional");

    rescale(&dir, &other, 2.).unwrap();
    let scaled = ModelDocument::read(&other.join(MODEL_FILE)).unwrap();
    assert_eq!(scaled.space, Space::Metric);
    close(scaled.tracks[0].at[0], 2. * doc.tracks[0].at[0]);
    close(scaled.reprojection().0.unwrap(), doc.reproj_px);
    let cov = scaled.cameras[0].cov.unwrap();
    close(cov[0], 1.);
    close(cov[3], 0.6);
    close(cov[21], 16.);

    assert_eq!(publish(&dir, None, &reliability).unwrap(), None);
    assert!(!path.exists());
    rescale(&dir, &other, 2.).unwrap();
    assert!(!other.join(MODEL_FILE).exists());

    std::fs::write(&path, "{\"mine\": true}").unwrap();
    publish(&dir, None, &reliability).unwrap();
    assert!(path.exists() && ModelDocument::read(&path).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::remove_dir_all(&other).unwrap();
}

#[test]
fn self_calibration_reaches_the_exported_lenses() {
    let (packet, mut model, features) = fixture();
    model.evidence.cameras = model
        .poses
        .iter()
        .map(|p| CameraEvidence { frame_idx: p.frame_idx, lens: 1 + p.frame_idx / 3, ..Default::default() })
        .collect();
    model.calibration = vec![crate::ba::LensCalibration {
        model: "f+k1+per-frame".into(),
        focal_sigma_rel: 0.02,
        parallax_deg: 30.,
        verdict: crate::ba::Verdict::PriorDominated,
        ..Default::default()
    }];
    crate::ba::self_cal::export(&packet, &mut model);
    let doc = build(&packet, &model, &features, None).unwrap();
    assert_eq!(doc.calibration.len(), 2);
    for c in &doc.calibration {
        assert_eq!(c.verdict, CalibrationVerdict::Prior);
        assert_eq!(c.model, "f+k1+per-frame");
        assert_eq!(c.focal_sigma_rel, Some(0.02));
    }
}
