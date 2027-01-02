//! Self-calibration through sparse reconstruction and bundle adjustment.
use sight::auto_types::*;
use sight::ba::{self, FocalPrior, Verdict};
use sight::geom::{cross, mv3, sub, unit, Rng};
use sight::{auto, cli, sfm};
use std::path::PathBuf;

const W: u32 = 1280;
const H: u32 = 720;
const F: f64 = 3200.0;

fn look_at(eye: [f64; 3]) -> ([f64; 9], [f64; 3]) {
    let fwd = unit(&sub(&[0.0; 3], &eye));
    let right = unit(&cross(&fwd, &[0.0, -1.0, 0.0]));
    let down = cross(&fwd, &right);
    let r = [right[0], right[1], right[2], down[0], down[1], down[2], fwd[0], fwd[1], fwd[2]];
    (r, mv3(&r, &eye).map(|v| -v))
}

struct Capture {
    packet: IngestedPacket,
    feats: Vec<FeatureSet>,
    matches: Vec<MatchPair>,
}

/// A telephoto orbit of `arc_deg` about a shallow scene.
fn capture(tag: &str, arc_deg: f64) -> Capture {
    let mut rng = Rng::new(5);
    let lens = [F, 639.5, 359.5, 0.0, 0.0, 0.0, 0.0];
    let points: Vec<[f64; 3]> =
        (0..700).map(|_| [rng.range(-3.5, 3.5), rng.range(-2.0, 2.0), rng.range(-1.5, 1.5)]).collect();
    let (mut frames, mut feats, mut maps) = (Vec::new(), Vec::new(), Vec::new());
    let n = 14;
    for i in 0..n {
        let a = (arc_deg * (i as f64 / (n - 1) as f64 - 0.5)).to_radians();
        let (r, t) = look_at([20.0 * a.sin(), -4.0, -20.0 * a.cos()]);
        let mut keypoints = Vec::new();
        let mut map = vec![None; points.len()];
        for (k, x) in points.iter().enumerate() {
            let Some(q) = ba::project_px(&r, &t, &lens, x) else { continue };
            if q[0] > 0.0 && q[1] > 0.0 && q[0] < W as f64 && q[1] < H as f64 {
                map[k] = Some(keypoints.len() as u32);
                keypoints.push(Keypoint {
                    x: (q[0] + 0.3 * rng.gauss()) as f32,
                    y: (q[1] + 0.3 * rng.gauss()) as f32,
                    scale: 2.0,
                    angle: 0.0,
                    response: 1.0,
                    descriptor: [0.0; 128],
                });
            }
        }
        frames.push(FrameEntry {
            id: format!("v{i:02}"),
            path: PathBuf::from(format!("lens-{tag}-{}/v{i:02}.png", std::process::id())),
            width: W,
            height: H,
            sharpness: 1.0,
            ..Default::default()
        });
        feats.push(FeatureSet { frame_idx: i, keypoints });
        maps.push(map);
    }
    let mut matches = Vec::new();
    for i in 0..n {
        for j in i + 1..n.min(i + 6) {
            let correspondences =
                (0..points.len()).filter_map(|k| Some([maps[i][k]?, maps[j][k]?])).collect();
            matches.push(MatchPair { i, j, correspondences, inlier_f: None, inlier_e: None });
        }
    }
    let packet = IngestedPacket { frames, masks: vec![None; n], ..Default::default() };
    Capture { packet, feats, matches }
}

impl Capture {
    fn solve(&self) -> SparseModel {
        let mut model = sfm::reconstruct_sparse(&self.packet, &self.feats, &self.matches).unwrap();
        assert_eq!(model.registered_count(), self.packet.frames.len(), "{:?}", model.notes);
        ba::bundle_adjust(&self.packet, &mut model).unwrap();
        model
    }
}

#[test]
fn a_telephoto_orbit_finds_its_focal_length() {
    let model = capture("free", 50.0).solve();
    let c = &model.calibration[0];
    assert_eq!(c.verdict, Verdict::Observed, "{c:?}");
    assert!((model.poses[0].focal / F - 1.0).abs() < 0.02, "{c:?}");
    assert!(c.hypotheses.len() >= 4 && c.hypotheses.iter().filter(|h| h.selected).count() == 1);
    let v = c.json();
    assert_eq!(v["lens"], "l0");
    assert!(v["hypotheses"][0]["heldOutPx"].as_f64().is_some());
}

#[test]
fn a_prior_grows_several_starts() {
    let mut cap = capture("prior", 50.0);
    cap.packet.focal_prior = Some(FocalPrior::new(3250.0, 0.02).unwrap());
    let model = cap.solve();
    let c = &model.calibration[0];
    assert_eq!(c.verdict, Verdict::Observed, "{c:?}");
    assert!(c.hypotheses.len() >= 2, "{c:?}");
    assert!((c.focal_px / F - 1.0).abs() < 0.02, "{c:?}");
}

#[test]
fn supplied_intrinsics_carry_no_verdict() {
    let mut cap = capture("known", 50.0);
    cap.packet.intrinsics = Some(Intrinsics {
        width: W,
        height: H,
        focal: F,
        cx: 639.5,
        cy: 359.5,
        fixed: true,
        ..Default::default()
    });
    let model = cap.solve();
    assert!(model.calibration.is_empty());
    assert_eq!(model.poses[0].focal, F);
    assert!(model.notes.iter().any(|n| n.starts_with("initial pairs on")), "{:?}", model.notes);
}

#[test]
fn the_focal_prior_flag_is_parsed() {
    let parse = |v: &str| {
        let argv = ["auto", "--input", "in", "--out", "out", "--focal-prior", v].map(String::from);
        auto::parse_args(&cli::parse(&argv).flags)
    };
    assert_eq!(parse("5100:3%").unwrap().focal_prior, Some(FocalPrior::new(5100.0, 0.03).unwrap()));
    assert!(parse("5100").is_err());
}
