use super::hypotheses::compare_starts;
use super::*;
use crate::auto_types::FrameEntry;
use crate::ba::{fix_gauge, project_px, BaCamera, BaObs};
use crate::geom::{cross, mv3, sub, unit, Rng};

const W: f64 = 1280.0;
const H: f64 = 720.0;

fn look_at(eye: [f64; 3]) -> ([f64; 9], [f64; 3]) {
    let fwd = unit(&sub(&[0.0; 3], &eye));
    let right = unit(&cross(&fwd, &[0.0, -1.0, 0.0]));
    let down = cross(&fwd, &right);
    let r = [right[0], right[1], right[2], down[0], down[1], down[2], fwd[0], fwd[1], fwd[2]];
    (r, mv3(&r, &eye).map(|v| -v))
}

/// Cameras on an arc of `arc_deg` around a cloud that fills the view.
fn orbit(lens: [f64; 7], arc_deg: f64, views: usize, points: usize) -> BaProblem {
    let mut rng = Rng::new(7);
    let dist = 10.0;
    let half = 0.45 * W / lens[0] * dist;
    let mut p = BaProblem { lenses: vec![BaLens::fixed(lens)], ..Default::default() };
    for i in 0..views {
        let a = (arc_deg * (i as f64 / (views - 1) as f64 - 0.5)).to_radians();
        let lift = 0.3 * dist * arc_deg.to_radians().min(0.5) * (1.7 * i as f64).sin();
        let (r, t) = look_at([dist * a.sin(), lift, -dist * a.cos()]);
        p.cameras.push(BaCamera { r, t, lens: 0, fixed: false, fixed_t: [false; 3] });
    }
    for _ in 0..points {
        let x = [rng.range(-half, half), rng.range(-0.55, 0.55) * half, rng.range(-0.6, 0.6) * half];
        let point = p.points.len();
        let obs: Vec<BaObs> = p
            .cameras
            .iter()
            .enumerate()
            .filter_map(|(cam, c)| {
                let q = project_px(&c.r, &c.t, &lens, &x)?;
                let inside = q[0] > 0.0 && q[1] > 0.0 && q[0] < W && q[1] < H;
                inside.then(|| BaObs { cam, point, px: [q[0] + 0.3 * rng.gauss(), q[1] + 0.3 * rng.gauss()] })
            })
            .collect();
        if obs.len() >= 3 {
            p.points.push(x);
            p.obs.extend(obs);
        }
    }
    fix_gauge(&mut p, 0);
    p
}

fn packet(prior: Option<FocalPrior>) -> IngestedPacket {
    let frame = FrameEntry { width: W as u32, height: H as u32, ..Default::default() };
    IngestedPacket { frames: vec![frame; 12], focal_prior: prior, ..Default::default() }
}

fn judge(mut p: BaProblem, prior: Option<FocalPrior>) -> LensCalibration {
    let session = Session::new(&packet(prior), &[(0, 0)]).ok().flatten();
    let Some(session) = session else { panic!("no session") };
    let mut model = SparseModel::default();
    session.prepare(&mut p);
    session.calibrate(&mut p, &mut model);
    session.finish(&p, &mut model);
    model.calibration.remove(0)
}

fn lens(f: f64) -> [f64; 7] {
    PhysicalLens::new(W, H).pinhole(f)
}

#[test]
fn a_wide_arc_determines_focal_length_and_distortion() {
    let mut truth = lens(1000.0);
    truth[3] = -0.12;
    let mut p = orbit(truth, 70.0, 12, 700);
    refocus(&mut p, 0, 1060.0);
    let c = judge(p, None);
    assert_eq!(c.verdict, Verdict::Observed, "{c:?}");
    assert!((c.focal_px / 1000.0 - 1.0).abs() < 0.01, "{c:?}");
    assert!(c.model.contains("k1"), "{c:?}");
    assert!(c.split_half_focal_px.is_some() && c.focal_sigma_rel < FOCAL_SIGMA_LIMIT);
}

#[test]
fn a_narrow_arc_leaves_the_focal_length_unobservable() {
    let c = judge(orbit(lens(3000.0), 1.5, 12, 500), None);
    assert_eq!(c.verdict, Verdict::Unobservable, "{c:?}");
    assert!(!c.reasons.is_empty());
}

#[test]
fn a_tight_prior_carries_a_narrow_arc() {
    let prior = FocalPrior { focal_px: 3100.0, sigma_rel: 0.02 };
    let c = judge(orbit(lens(3000.0), 1.5, 12, 500), Some(prior));
    assert_eq!(c.verdict, Verdict::PriorDominated, "{c:?}");
    assert!((c.focal_px / 3100.0 - 1.0).abs() < 0.02 && c.focal_sigma_rel <= 0.02, "{c:?}");
    assert_eq!(c.json()["verdict"], "prior");

    let loose = FocalPrior { focal_px: 3100.0, sigma_rel: 0.2 };
    let c = judge(orbit(lens(3000.0), 1.5, 12, 500), Some(loose));
    assert_eq!(c.verdict, Verdict::Unobservable, "{c:?}");
}

#[test]
fn a_prior_that_contradicts_clear_evidence_blocks() {
    let prior = FocalPrior { focal_px: 1300.0, sigma_rel: 0.02 };
    let c = judge(orbit(lens(1000.0), 70.0, 12, 500), Some(prior));
    assert_eq!(c.verdict, Verdict::Unobservable, "{c:?}");
}

#[test]
fn a_prior_needs_one_unknown_lens() {
    let prior = Some(FocalPrior { focal_px: 1000.0, sigma_rel: 0.05 });
    let mut p = packet(prior);
    assert_eq!(prior_of(&p).ok(), Some(prior));
    p.frames[3].width = 640;
    assert!(prior_of(&p).is_err());
    assert!(prior_of(&packet(Some(FocalPrior { focal_px: 100.0, sigma_rel: 0.05 }))).is_err());
    let mut p = packet(prior);
    p.intrinsics = Some(Default::default());
    assert!(prior_of(&p).is_err());
}

fn split(p: &BaProblem) -> (Grown, Vec<RawTrack>) {
    let tracks = tracks_of(p);
    let keep: Vec<bool> = (0..tracks.len()).map(|i| i % 4 != 0).collect();
    let held = tracks
        .iter()
        .zip(&keep)
        .filter(|(_, &k)| !k)
        .map(|(t, _)| t.iter().map(|o| (o.cam, o.px)).collect())
        .collect();
    let camera_of = (0..p.cameras.len()).map(Some).collect();
    (Grown { seed: p.lenses[0].p[0] / W, problem: subset(p, &keep).0, camera_of }, held)
}

/// The same views with depth reversed, as a wrong initial pair produces.
fn reversed(p: &BaProblem) -> BaProblem {
    let mut q = p.clone();
    for x in &mut q.points {
        x[2] = -x[2];
    }
    q.cameras.reverse();
    q
}

#[test]
fn hypotheses_are_ranked_on_held_out_tracks() {
    let (good, held) = split(&orbit(lens(2400.0), 50.0, 12, 600));
    let mut wrong = good.problem.clone();
    refocus(&mut wrong, 0, 1200.0);
    let wrong = Grown { seed: 1200.0 / W, problem: reversed(&wrong), camera_of: good.camera_of.clone() };
    let Some(c) = compare(&[wrong, good], &held, &[(W, H)], None) else { panic!("no winner") };
    assert_eq!(c.winner, 1);
    let h = &c.calibration[0].hypotheses;
    assert!(h[1].selected && !h[0].selected);
    assert!(h[1].held_out_px < h[0].held_out_px);
    assert!((h[1].focal_px / 2400.0 - 1.0).abs() < 0.03, "{h:?}");
}

#[test]
fn only_a_clearly_better_start_replaces_the_first() {
    let truth = orbit(lens(2400.0), 50.0, 12, 600);
    let (good, held) = split(&truth);
    let bad =
        || Grown { seed: good.seed, problem: reversed(&good.problem), camera_of: good.camera_of.clone() };
    let twin = || Grown { seed: good.seed, problem: good.problem.clone(), camera_of: good.camera_of.clone() };
    let winner = |g: &[Grown]| compare_starts(g, &held, &[(W, H)]).map(|c| c.winner);
    assert_eq!(winner(&[bad(), twin()]), Some(1));
    assert_eq!(winner(&[twin(), bad()]), Some(0));
    assert_eq!(winner(&[twin(), twin()]), Some(0));
}

#[test]
fn seeds_cover_the_range_or_stay_near_a_prior() {
    let seeds = focal_seeds(&[2.6], None);
    assert!(seeds.len() >= 6 && seeds[0] < 0.6 && seeds[seeds.len() - 1] > 5.0);
    assert_eq!(focal_seeds(&[2.6], Some((2.0, 0.02))), vec![2.0]);
    let near = focal_seeds(&[], Some((2.0, 0.1)));
    assert!(near.len() == 3 && near.iter().all(|s| (s / 2.0f64).ln().abs() < 0.21));
}

#[test]
fn sparse_captures_keep_every_track() {
    assert!(hold_out(&[5; 100]).is_empty());
    let mask = hold_out(&[5; 2000]);
    let held = mask.iter().filter(|&&m| m).count();
    assert!((300..500).contains(&held), "{held}");
    assert!(hold_out(&[2; 2000]).is_empty());
}

/// Give each camera its own focal length around the shared one.
fn breathing(mut p: BaProblem) -> BaProblem {
    let shared = p.lenses[0].p;
    p.lenses = (0..p.cameras.len())
        .map(|i| {
            let mut l = shared;
            l[0] *= 1.0 + 0.03 * (2.1 * i as f64).sin();
            BaLens::fixed(l)
        })
        .collect();
    for o in &mut p.obs {
        let k = p.lenses[o.cam].p[0] / shared[0];
        o.px = [shared[1] + k * (o.px[0] - shared[1]), shared[2] + k * (o.px[1] - shared[2])];
    }
    for (i, c) in p.cameras.iter_mut().enumerate() {
        c.lens = i;
    }
    p
}

#[test]
fn per_frame_variation_is_removed_before_judging() {
    let session = Session::new(&packet(None), &[(0, 0)]).ok().flatten();
    let Some(session) = session else { panic!("no session") };
    let ph = PhysicalLens::new(W, H);
    let pending = LensCalibration::pending(0, &ph, 1000.0, None);
    let mut model = SparseModel { calibration: vec![pending.clone()], ..Default::default() };
    assert!(!session.allows_drift(&model));

    assert!(!session.accept_drift(&breathing(orbit(lens(3000.0), 1.5, 12, 500)), &mut model));
    assert_eq!(model.calibration, vec![pending]);

    let wide = breathing(orbit(lens(1000.0), 70.0, 12, 500));
    assert!(session.accept_drift(&wide, &mut model), "{:?}", model.calibration);
    session.finish(&wide, &mut model);
    assert_eq!(model.calibration[0].verdict, Verdict::Observed);
    assert_eq!(model.calibration[0].model, "f+per-frame");
}
