//! Compare shared calibration to one regularized focal length and principal
//! point per frame. Reserved observations come from the same SfM tracks, so
//! this is a BA model selection check, not an independent accuracy benchmark.
use super::{
    build_point_csr, point_cloud_thickness, project_px_lens, solve, BaLens, BaObs, BaOptions, BaProblem,
};

const MIN_TRAIN: usize = 40;
const MIN_TEST: usize = 8;
const MIN_VIEWS: usize = 5;
const FOCAL_SIGMA: f64 = 0.03;
const CENTER_SIGMA: f64 = 0.015;

fn split(p: &BaProblem) -> crate::error::Result<(BaProblem, Vec<BaObs>)> {
    let csr = build_point_csr(p);
    let mut reserved = vec![false; p.obs.len()];
    for (i, bounds) in csr.off.windows(2).enumerate() {
        let track = &csr.obs[bounds[0]..bounds[1]];
        // Leave at least three observations of each validation point for BA.
        if track.len() < 4 {
            continue;
        }
        let mut cameras: Vec<_> = track.iter().map(|&oi| p.obs[oi].cam).collect();
        cameras.sort_unstable();
        if cameras.windows(2).any(|w| w[0] == w[1]) {
            return Err("duplicate camera on a validation track".into());
        }
        let count = track.len().div_ceil(7);
        for j in 0..count {
            let slot = (i + j * track.len() / count) % track.len();
            reserved[track[slot]] = true;
        }
    }
    let mut train = p.clone();
    let mut test = vec![];
    let mut counts = vec![0usize; p.cameras.len()];
    let mut support = vec![[0usize; 4]; p.cameras.len()];
    train.obs.clear();
    for (o, held) in p.obs.iter().zip(reserved) {
        if held {
            test.push(*o);
            counts[o.cam] += 1;
        } else {
            let l = &p.lenses[p.cameras[o.cam].lens].p;
            let quadrant = usize::from(o.px[0] >= l[1]) + 2 * usize::from(o.px[1] >= l[2]);
            support[o.cam][quadrant] += 1;
            train.obs.push(*o);
        }
    }
    for (i, q) in support.iter().enumerate() {
        if counts[i] < MIN_TEST || q.iter().sum::<usize>() < MIN_TRAIN || q.iter().any(|&n| n < 3) {
            return Err(crate::Error::Geometry(format!("camera {i} needs {MIN_TRAIN} training picks across all quadrants and {MIN_TEST} reserved observations")));
        }
    }
    Ok((train, test))
}

fn separate(p: &mut BaProblem) {
    let source = std::mem::take(&mut p.lenses);
    for (i, camera) in p.cameras.iter_mut().enumerate() {
        let base = &source[camera.lens];
        let mut lens = BaLens::fixed_with_aspect(base.p, base.aspect);
        let f = base.p[0];
        lens.free[..3].fill(true);
        lens.sigma[..3].copy_from_slice(&[FOCAL_SIGMA * f, CENTER_SIGMA * f, CENTER_SIGMA * f]);
        camera.lens = i;
        p.lenses.push(lens);
    }
}

pub(super) fn bounded(p: &BaProblem) -> bool {
    // Production outlier removal can invalidate an initially supported camera.
    let mut observations = vec![0usize; p.cameras.len()];
    for obs in &p.obs {
        observations[obs.cam] += 1;
    }
    if observations.iter().any(|&n| n < MIN_TRAIN) {
        return false;
    }
    p.lenses.iter().all(|lens| {
        (0..3).all(|k| (lens.p[k] - lens.prior[k]).abs() <= 3.0 * lens.sigma[k]) && lens.p[0] > 1.0
    })
}

pub(super) fn summary(p: &BaProblem) -> String {
    let mut focus = 0.0f64;
    let mut shift = 0.0f64;
    for l in &p.lenses {
        focus = focus.max((l.p[0] / l.prior[0] - 1.).abs());
        shift = shift.max((l.p[1] - l.prior[1]).hypot(l.p[2] - l.prior[2]));
    }
    format!(
        "frame lenses: {} cameras, max focal deviation {:.3}%, max principal shift {:.3} px from shared initialization",
        p.cameras.len(), 100.0 * focus, shift
    )
}

// Capped radial error limits leverage from mismatches. Invalid rays veto the
// comparison instead of disappearing from one model's denominator.
fn scores(p: &BaProblem, reserved: &[BaObs]) -> crate::error::Result<Vec<f64>> {
    let mut per_view = vec![(0.0, 0usize); p.cameras.len()];
    for o in reserved {
        let c = &p.cameras[o.cam];
        let q = project_px_lens(&c.r, &c.t, &p.lenses[c.lens], &p.points[o.point])
            .ok_or("reserved point behind camera")?;
        let e = (q[0] - o.px[0]).hypot(q[1] - o.px[1]);
        if !e.is_finite() {
            return Err("non-finite reserved projection".into());
        }
        per_view[o.cam].0 += e.min(8.0);
        per_view[o.cam].1 += 1;
    }
    Ok(per_view.iter().map(|(sum, n)| sum / *n as f64).collect())
}

/// Pixel calibrations offer a lower-dimensional hypothesis. Keep the optical
/// centre and distortion shared, and do not fit any new parameters to the
/// validation points. Rounded 35mm equivalents cannot select this model.
pub(super) fn calibrated(p: &BaProblem, focals: &[f64]) -> crate::error::Result<(BaProblem, String)> {
    if focals.len() != p.cameras.len() || focals.windows(2).all(|f| f[0] == f[1]) {
        return Err("need a calibrated focal range".into());
    }
    choose(p, false, &[], Some(focals))
}

pub(super) fn select(
    p: &BaProblem,
    fixed: bool,
    hints: &[Option<f64>],
) -> crate::error::Result<(BaProblem, String)> {
    choose(p, fixed, hints, None)
}

fn supported(p: &BaProblem) -> crate::error::Result<()> {
    if p.cameras.len() < MIN_VIEWS || p.lenses.len() != 1 {
        return Err(crate::Error::Geometry(format!(
            "need at least {MIN_VIEWS} cameras sharing one resolution"
        )));
    }
    if point_cloud_thickness(&p.points) < 0.04 {
        return Err("insufficient depth variation".into());
    }
    // Reject pure rotation and very short baselines, including when bad
    // triangulation has made an otherwise flat cloud look three-dimensional.
    let origin = crate::auto_types::camera_center_from_w2c;
    let centers: Vec<_> = p.cameras.iter().map(|c| origin(&c.r, &c.t)).collect();
    let mut angles = Vec::with_capacity(p.points.len());
    let csr = build_point_csr(p);
    for (x, span) in p.points.iter().zip(csr.off.windows(2)) {
        let ids = &csr.obs[span[0]..span[1]];
        if ids.len() >= 4 {
            let a = centers[p.obs[ids[0]].cam];
            let angle = ids[1..]
                .iter()
                .map(|&j| crate::sfm::ray_angle(&a, &centers[p.obs[j].cam], x))
                .fold(0.0, f64::max);
            angles.push(angle);
        }
    }
    angles.sort_by(f64::total_cmp);
    if angles.is_empty() || angles[angles.len() / 2] < 3f64.to_radians() {
        return Err("insufficient multiview parallax".into());
    }
    Ok(())
}

fn choose(
    p: &BaProblem,
    fixed: bool,
    hints: &[Option<f64>],
    calibration: Option<&[f64]>,
) -> crate::error::Result<(BaProblem, String)> {
    if fixed {
        return Err("fixed intrinsics".into());
    }
    supported(p)?;
    let (mut shared, reserved) = split(p)?;
    let mut candidate = shared.clone();
    separate(&mut candidate);
    if let Some(focals) = calibration {
        for (lens, &f) in candidate.lenses.iter_mut().zip(focals) {
            lens.p[0] = f;
            lens.free.fill(false);
        }
        if !bounded(&candidate) {
            return Err("calibrated focal outside shared bounds".into());
        }
    }
    // Use uncalibrated metadata for initialization only. The original shared prior, bounds
    // and held-out improvement requirements still apply to every camera.
    for (lens, hint) in candidate.lenses.iter_mut().zip(hints) {
        if let Some(f) = *hint {
            if (f - lens.prior[0]).abs() <= 3.0 * lens.sigma[0] {
                lens.p[0] = f;
            }
        }
    }
    let options = BaOptions { max_iters: 35, huber_px: 1.5, rel_tol: 1e-9 };
    solve(&mut shared, &options);
    solve(&mut candidate, &options);
    if !bounded(&candidate) {
        return Err("insufficient support or calibration outside 3-sigma prior bounds".into());
    }
    let before = scores(&shared, &reserved)?;
    let after = scores(&candidate, &reserved)?;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let a = mean(&before);
    let b = mean(&after);
    let wins = before.iter().zip(&after).filter(|(x, y)| y < x).count();
    let kind = if calibration.is_some() { "fixed pixel metadata" } else { "estimated" };
    let evidence = format!(
        "{kind}, {} reserved observations, view-balanced 8 px capped mean error {a:.4} -> {b:.4} px, {wins}/{} views improved",
        reserved.len(), before.len()
    );
    if a - b < 0.02
        || b > 0.9 * a
        || wins * 2 <= before.len()
        || before.iter().zip(&after).any(|(&x, &y)| y > x * 1.25 + 0.15)
    {
        return Err(crate::Error::Geometry(format!("insufficient predictive improvement: {evidence}")));
    }
    // Reintroduce all observations in original order for production refinement.
    candidate.obs.clone_from(&p.obs);
    Ok((candidate, evidence))
}

mod drift;
pub(super) use drift::refine;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ba::{fix_gauge, BaCamera};
    use crate::geom::{Camera, Rng};

    fn synthetic(variable: bool) -> (BaProblem, Vec<BaLens>) {
        let mut p = BaProblem::default();
        let mut base = BaLens::fixed([900., 640., 480., 0., 0., 0., 0.]);
        base.free[..3].fill(true);
        base.sigma[..3].copy_from_slice(&[100., 20., 20.]);
        p.lenses.push(base.clone());
        let mut truth = vec![];
        for i in 0..8 {
            let theta = std::f64::consts::TAU * i as f64 / 8.;
            let cam = Camera::look_at(
                [7. * theta.cos(), 7. * theta.sin(), 2.0 + 1.1 * (2. * theta).sin()],
                [0.; 3],
                900.,
                640.,
                480.,
            );
            p.cameras.push(BaCamera { r: cam.r, t: cam.t, lens: 0, fixed: false, fixed_t: [false; 3] });
            let mut lens = base.clone();
            if variable {
                lens.p[0] += if i % 2 == 0 { 27. } else { -27. };
                lens.p[1] += 9. * (3. * theta).cos();
                lens.p[2] += 8. * (3. * theta).sin();
            }
            truth.push(lens);
        }
        let mut rng = Rng::new(2843);
        for point in 0..144 {
            let x = [rng.range(-2., 2.), rng.range(-2., 2.), rng.range(-1.5, 1.5)];
            p.points.push(x);
            for (cam, c) in p.cameras.iter().enumerate() {
                let px = project_px_lens(&c.r, &c.t, &truth[cam], &x).unwrap();
                p.obs.push(BaObs { cam, point, px });
            }
        }
        fix_gauge(&mut p, 0);
        (p, truth)
    }

    #[test]
    fn isolated_drift_uses_only_supported_parameters() {
        let (shared, truth) = synthetic(true);
        for focus in [false, true] {
            let mut p = shared.clone();
            p.lenses[0].free.fill(false);
            for observation in &mut p.obs {
                let cam = &p.cameras[observation.cam];
                let mut varied = truth[observation.cam].clone();
                if focus {
                    varied.p[1..3].copy_from_slice(&p.lenses[0].p[1..3]);
                } else {
                    varied.p[0] = p.lenses[0].p[0];
                }
                observation.px =
                    project_px_lens(&cam.r, &cam.t, &varied, &p.points[observation.point]).unwrap();
            }
            let (chosen, _) = refine(&p, None, None, None).unwrap();
            for lens in chosen.lenses {
                assert_eq!(lens.free, [focus, !focus, !focus, false, false, false, false]);
            }
            assert_eq!(chosen.obs.len(), p.obs.len());
        }
        let (constant, _) = synthetic(false);
        assert!(refine(&constant, None, None, None).is_err());
    }

    #[test]
    fn recovers_breathing_and_principal_shifts_on_registered_views() {
        let (p, truth) = synthetic(true);
        let (candidate, evidence) = select(&p, false, &[]).unwrap();
        let mut shared = p.clone();
        solve(&mut shared, &BaOptions::default());
        let errors = |model: &BaProblem| {
            let mut f = 0.;
            let mut c = 0.;
            for (camera, reference) in model.cameras.iter().zip(&truth) {
                let l = &model.lenses[camera.lens];
                f += (l.p[0] - reference.p[0]).abs();
                c += (l.p[1] - reference.p[1]).hypot(l.p[2] - reference.p[2]);
            }
            (f / truth.len() as f64, c / truth.len() as f64)
        };
        let reference = errors(&shared);
        let refined = errors(&candidate);
        eprintln!("{evidence}; focal MAE and mean principal error in px {reference:?} -> {refined:?}");
        assert!(refined.0 < reference.0 * 0.25 && refined.1 < reference.1 * 0.5);
        assert_eq!(candidate.obs.len(), p.obs.len());
        assert_eq!(candidate.lenses.len(), p.cameras.len());
        for (i, c) in candidate.cameras.iter().enumerate() {
            assert_eq!(c.lens, i);
            assert_eq!(candidate.lenses[i].free, [true, true, true, false, false, false, false]);
        }
    }

    #[test]
    fn fixed_pixel_calibration_must_predict_reserved_observations() {
        let (mut p, _) = synthetic(false);
        let focal: Vec<_> = (0..p.cameras.len()).map(|i| if i % 2 == 0 { 882. } else { 918. }).collect();
        assert!(calibrated(&p, &focal).is_err());
        assert!(calibrated(&p, &focal[1..]).is_err());
        for o in &mut p.obs {
            let c = &p.cameras[o.cam];
            let mut lens = p.lenses[0].clone();
            lens.p[0] = focal[o.cam];
            o.px = project_px_lens(&c.r, &c.t, &lens, &p.points[o.point]).unwrap();
        }
        let (chosen, evidence) = calibrated(&p, &focal).unwrap();
        assert!(evidence.contains("fixed pixel metadata"));
        for (l, f) in chosen.lenses.iter().zip(focal) {
            assert_eq!(l.p[0], f);
            assert!(l.free.iter().all(|&free| !free));
        }
    }

    #[test]
    fn refuses_constant_lens_fixed_calibration_planarity_and_pure_rotation() {
        let (mut p, _) = synthetic(false);
        assert!(select(&p, true, &[]).unwrap_err().to_string().contains("fixed"));
        assert!(select(&p, false, &[]).unwrap_err().to_string().contains("insufficient predictive"));
        let copy = p.clone();
        for c in &mut p.cameras {
            c.t = [0.; 3];
        }
        assert!(select(&p, false, &[]).unwrap_err().to_string().contains("parallax"));
        p = copy;
        for x in &mut p.points {
            x[2] = 0.;
        }
        assert!(select(&p, false, &[]).unwrap_err().to_string().contains("depth variation"));
    }

    #[test]
    fn reserves_every_camera_and_rejects_unsupported_or_unsafe_splits() {
        let (mut p, _) = synthetic(true);
        let (train, test) = split(&p).unwrap();
        assert_eq!(test.len(), 2 * p.points.len());
        assert_eq!(train.obs.len() + test.len(), p.obs.len());
        for point in 0..p.points.len() {
            assert_eq!(train.obs.iter().filter(|o| o.point == point).count(), 6);
        }
        separate(&mut p);
        assert!(bounded(&p));
        p.lenses[0].p[0] *= 1.1;
        assert!(!bounded(&p));
        p.obs.truncate(12);
        assert!(split(&p).is_err());
    }
}
