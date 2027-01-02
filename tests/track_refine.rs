use sight::auto_types::{FrameEntry, IngestedPacket, Intrinsics};
use sight::ba::{self, BaCamera, BaLens, BaObs, BaProblem, RefinedTrack};
use sight::features::Gray;
use sight::geom::{add, dot, mv3, norm, sub, tr3, Camera, Rng, V2, V3};
use sight::image::Img;
use std::sync::Arc;

const W: usize = 320;
const H: usize = 240;
const LENS: [f64; 7] = [300.0, 159.5, 119.5, 0.0, 0.0, 0.0, 0.0];

fn lattice(i: i64, j: i64, seed: u64) -> f64 {
    let mut h =
        (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= seed.wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 29;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> 40) as f64 / (1u64 << 24) as f64 - 0.5
}

fn texture(x: f64, y: f64, seed: u64) -> f64 {
    let mut v = 0.5;
    for (octave, (cell, amp)) in [(0.30, 0.5), (0.12, 0.4), (0.05, 0.25)].into_iter().enumerate() {
        let (u, w) = (x / cell, y / cell);
        let (i, j) = (u.floor(), w.floor());
        let smooth = |f: f64| f * f * (3.0 - 2.0 * f);
        let (fu, fw) = (smooth(u - i), smooth(w - j));
        let at = |a: i64, b: i64| lattice(i as i64 + a, j as i64 + b, seed * 8 + octave as u64);
        let top = at(0, 0) + fu * (at(1, 0) - at(0, 0));
        let bottom = at(0, 1) + fw * (at(1, 1) - at(0, 1));
        v += amp * (top + fw * (bottom - top));
    }
    v
}

struct Fixture {
    problem: BaProblem,
    grays: Vec<Option<Arc<Gray>>>,
    truth: Vec<V3>,
}

fn render(cam: &Camera, seed: u64, gain: f64, noise: f64) -> Arc<Gray> {
    let mut rng = Rng::new(seed * 100 + (gain * 1000.0) as u64);
    let rt = tr3(&cam.r);
    let c = mv3(&rt, &cam.t).map(|v| -v);
    let mut v = Vec::with_capacity(W * H);
    for y in 0..H {
        for x in 0..W {
            let d = mv3(&rt, &[(x as f64 - LENS[1]) / LENS[0], (y as f64 - LENS[2]) / LENS[0], 1.0]);
            let p = add(&c, &d, -c[2] / d[2]);
            v.push((gain * texture(p[0], p[1], seed) + noise * rng.gauss()).clamp(0.0, 1.0) as f32);
        }
    }
    Arc::new(Gray { w: W, h: H, v })
}

/// Six views of a textured ground plane from about 45 degrees elevation.
fn fixture(points: usize, jitter: f64, noise: f64) -> Fixture {
    let mut rng = Rng::new(5);
    let mut problem = BaProblem::default();
    problem.lenses.push(BaLens::fixed(LENS));
    let mut grays = vec![];
    for i in 0..6 {
        let a = -0.4 + 0.16 * i as f64;
        let cam = Camera::look_at([6.0 * a.sin(), -6.0 * a.cos(), 6.0], [0.0; 3], LENS[0], LENS[1], LENS[2]);
        grays.push(Some(render(&cam, 1, 0.9 + 0.03 * i as f64, noise)));
        problem.cameras.push(BaCamera { r: cam.r, t: cam.t, lens: 0, fixed: false, fixed_t: [false; 3] });
    }
    let mut truth = vec![];
    for point in 0..points {
        let x = [rng.range(-2.2, 2.2), rng.range(-2.0, 2.0), 0.0];
        truth.push(x);
        problem.points.push([x[0], x[1], 0.01 * rng.gauss()]);
        for (cam, c) in problem.cameras.iter().enumerate() {
            let q = ba::project_px(&c.r, &c.t, &LENS, &x).unwrap();
            let px = [q[0] + jitter * rng.gauss(), q[1] + jitter * rng.gauss()];
            problem.obs.push(BaObs { cam, point, px });
        }
    }
    Fixture { problem, grays, truth }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn tilt_deg(t: &RefinedTrack) -> f64 {
    dot(&t.normal, &[0.0, 0.0, 1.0]).min(1.0).acos().to_degrees()
}

/// Distance of each observation from the projection of the track's own point.
fn residuals(p: &BaProblem, obs: &[(usize, V2)], x: &V3) -> Vec<f64> {
    obs.iter()
        .map(|&(cam, q)| {
            let c = &p.cameras[cam];
            let e = ba::project_px(&c.r, &c.t, &LENS, x).unwrap();
            (e[0] - q[0]).hypot(e[1] - q[1])
        })
        .collect()
}

fn refined_residuals(p: &BaProblem, tracks: &[RefinedTrack]) -> Vec<f64> {
    tracks
        .iter()
        .flat_map(|t| {
            let obs: Vec<_> = t.obs.iter().map(|o| (p.obs[o.obs].cam, o.px)).collect();
            residuals(p, &obs, &t.xyz)
        })
        .collect()
}

#[test]
fn refinement_recovers_subpixel_tracks_and_the_surface_normal() {
    let f = fixture(60, 0.6, 0.005);
    let tracks = ba::refine_tracks(&f.problem, &f.grays);
    assert!(tracks.len() >= 57, "{} of 60 tracks refined", tracks.len());

    let before = median(
        f.problem
            .obs
            .iter()
            .flat_map(|o| residuals(&f.problem, &[(o.cam, o.px)], &f.truth[o.point]))
            .collect(),
    );
    let after = median(refined_residuals(&f.problem, &tracks));
    assert!(after < 0.1 && after < 0.2 * before, "{before:.3} -> {after:.3} px");

    let tilt = median(tracks.iter().map(tilt_deg).collect());
    assert!(tilt < 8.0, "median normal error {tilt:.1} deg");
    for t in &tracks {
        assert!((norm(&t.normal) - 1.0).abs() < 1e-9);
        assert!(norm(&sub(&t.xyz, &f.truth[t.point])) < 0.1);
        for o in &t.obs {
            assert_eq!(f.problem.obs[o.obs].point, t.point);
            assert!(o.ncc > 0.75 && o.ncc <= 1.0 + 1e-3);
            assert!(o.sigma_px() > 0.0 && o.sigma_px() < 0.5, "{o:?}");
        }
    }
}

#[test]
fn normal_is_fitted_without_a_neighbourhood_prior() {
    // Five points give no plane prior, so each fit starts facing the camera,
    // 45 degrees off the true normal.
    let f = fixture(5, 0.3, 0.0);
    let tracks = ba::refine_tracks(&f.problem, &f.grays);
    assert_eq!(tracks.len(), 5);
    let tilt = median(tracks.iter().map(tilt_deg).collect());
    assert!(tilt < 20.0, "median normal error {tilt:.1} deg");
}

#[test]
fn sigma_matches_the_observed_error() {
    let f = fixture(40, 0.3, 0.03);
    let tracks = ba::refine_tracks(&f.problem, &f.grays);
    let sigma = median(tracks.iter().flat_map(|t| t.obs.iter().map(|o| o.sigma_px())).collect());
    // Radial median to per-axis sigma, allowing for the fitted point.
    let observed = median(refined_residuals(&f.problem, &tracks)) / 1.177 * (12.0f64 / 9.0).sqrt();
    assert!(sigma > 0.7 * observed && sigma < 2.0 * observed, "sigma {sigma:.4}, observed {observed:.4}");
}

#[test]
fn inconsistent_view_is_dropped() {
    let f = fixture(40, 0.3, 0.005);
    let mut grays = f.grays.clone();
    let c = &f.problem.cameras[5];
    let cam = Camera { r: c.r, t: c.t, ..Camera::look_at([0.0, -6.0, 6.0], [0.0; 3], 300.0, 0.0, 0.0) };
    grays[5] = Some(render(&cam, 77, 1.0, 0.005));
    let tracks = ba::refine_tracks(&f.problem, &grays);
    assert!(tracks.len() >= 36);
    let kept = tracks.iter().flat_map(|t| &t.obs).filter(|o| f.problem.obs[o.obs].cam == 5).count();
    assert!(kept <= 2, "{kept} observations kept from an unrelated image");
}

#[test]
fn inconsistent_two_view_track_is_rejected() {
    const SHIFT: usize = 4;
    let f = fixture(40, 0.2, 0.005);
    let mut p = f.problem.clone();
    // The first 30 tracks avoid camera 5 and hold the gate at its minimum.
    // The rest pair cameras 0 and 5 only.
    p.obs.retain(|o| if o.point < 30 { o.cam < 5 } else { o.cam == 0 || o.cam == 5 });
    let pairs = |tracks: &[RefinedTrack]| tracks.iter().filter(|t| t.point >= 30).count();
    assert!(pairs(&ba::refine_tracks(&p, &f.grays)) >= 8);

    // Move the content of camera 5 across the epipolar lines.
    let mut grays = f.grays.clone();
    let g = grays[5].as_ref().unwrap();
    let v = g.v.iter().copied().cycle().skip(SHIFT * W).take(W * H).collect();
    grays[5] = Some(Arc::new(Gray { w: W, h: H, v }));
    p.obs.iter_mut().filter(|o| o.cam == 5).for_each(|o| o.px[1] -= SHIFT as f64);
    let tracks = ba::refine_tracks(&p, &grays);
    assert!(tracks.len() >= 27);
    assert_eq!(pairs(&tracks), 0);
}

#[test]
fn unusable_input_yields_no_tracks() {
    let f = fixture(10, 0.3, 0.0);
    assert!(ba::refine_tracks(&f.problem, &[]).is_empty());
    let flat = Arc::new(Gray { w: W, h: H, v: vec![0.5; W * H] });
    assert!(ba::refine_tracks(&f.problem, &vec![Some(flat); 6]).is_empty());
    let broken = Arc::new(Gray { w: W, h: H, v: vec![0.5; 10] });
    assert!(ba::refine_tracks(&f.problem, &vec![Some(broken); 6]).is_empty());
    let mut bad = f.problem.clone();
    bad.obs[0].cam = 99;
    assert!(ba::refine_tracks(&bad, &f.grays).is_empty());
}

#[test]
fn refinement_is_deterministic() {
    let f = fixture(20, 0.5, 0.01);
    assert_eq!(ba::refine_tracks(&f.problem, &f.grays), ba::refine_tracks(&f.problem, &f.grays));
}

#[test]
fn bundle_adjustment_uses_refined_tracks() {
    let f = fixture(1, 0.0, 0.005);
    let dir = std::env::temp_dir().join(format!("sight-track-refine-{}", std::process::id()));
    let frames = f
        .grays
        .iter()
        .flatten()
        .enumerate()
        .map(|(i, g)| {
            let path = dir.join(format!("f{i}.png"));
            let px = g.v.iter().flat_map(|v| [(v * 255.0).round() as u8; 3]).collect();
            sight::image::save_png(&Img { w: W, h: H, px }, path.to_str().unwrap()).unwrap();
            FrameEntry {
                id: format!("f{i}"),
                path,
                width: W as u32,
                height: H as u32,
                sharpness: 1.0,
                ..Default::default()
            }
        })
        .collect();
    let intrinsics = Intrinsics {
        width: W as u32,
        height: H as u32,
        focal: LENS[0],
        cx: LENS[1],
        cy: LENS[2],
        fixed: true,
        ..Default::default()
    };
    let packet =
        IngestedPacket { frames, masks: vec![None; 6], intrinsics: Some(intrinsics), ..Default::default() };
    let (features, matches) = sight::features::extract_and_match(&packet).unwrap();
    let mut model = sight::sfm::reconstruct_sparse(&packet, &features, &matches).unwrap();
    let before = model.mean_reproj_px;
    ba::bundle_adjust(&packet, &mut model).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();

    assert_eq!(model.registered_count(), 6);
    assert!(model.mean_reproj_px < 0.5 * before, "{before} -> {}", model.mean_reproj_px);
    // Only the shared-normal pass reports a first-pass median shift this large.
    let note = model.notes.iter().find(|n| n.starts_with("bundle adjustment:")).unwrap();
    let shift: f64 = note.split("(med ").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
    assert!(shift > 0.1, "{note}");
}
