//! Test low-dimensional optical drift after subpixel alignment. A single
//! shared lens can transfer autofocus to camera translation or EIS to yaw.
//! Focal and principal point hypotheses therefore compete separately. The
//! reserved observations are conditional on the existing tracks and alignment,
//! not an independent estimate of metric error.
use super::{bounded, scores, separate, split, supported};
use crate::ba::{solve, solve_robust_weighted, BaLens, BaOptions, BaProblem, RobustLoss};

#[derive(Clone, Copy)]
enum Model<'a> {
    Measured(&'a [f64]),
    Breathing,
    Stabilization,
    Uncalibrated,
}

impl Model<'_> {
    fn name(self) -> &'static str {
        match self {
            Self::Measured(_) => "calibrated focal metadata",
            Self::Breathing => "focal length",
            Self::Stabilization => "principal point",
            Self::Uncalibrated => "joint focal length and principal point",
        }
    }

    fn configure(self, candidate: &mut BaProblem, center: Option<[f64; 2]>) {
        if let Some([cx, cy]) = center {
            // Without a calibration contract, do not bake the shared fit's
            // spurious radial terms into the competing pinhole hypothesis.
            let f = candidate.lenses[0].p[0];
            candidate.lenses[0] = BaLens::fixed([f, cx, cy, 0., 0., 0., 0.]);
        }
        separate(candidate);
        for (i, lens) in candidate.lenses.iter_mut().enumerate() {
            lens.free.fill(false);
            match self {
                Self::Measured(values) => lens.p[0] = values[i],
                Self::Breathing => lens.free[0] = true,
                Self::Stabilization => lens.free[1..3].fill(true),
                Self::Uncalibrated => lens.free[..3].fill(true),
            }
        }
    }

    fn varies(self, candidate: &BaProblem) -> bool {
        // Require a change between frames. Better shared calibration alone
        // cannot justify declaring time-varying optics.
        let spread = |index: usize| {
            let values = candidate.lenses.iter().map(|l| l.p[index]);
            values.clone().fold(f64::NEG_INFINITY, f64::max) - values.fold(f64::INFINITY, f64::min)
        };
        let f = candidate.lenses[0].prior[0];
        match self {
            Self::Measured(_) | Self::Breathing | Self::Uncalibrated => spread(0) > 0.005 * f,
            Self::Stabilization => spread(1).hypot(spread(2)) > 0.005 * f,
        }
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn improves(before: &[f64], after: &[f64]) -> bool {
    let wins = before.iter().zip(after).filter(|(a, b)| b < a).count();
    let gain = mean(before) - mean(after);
    gain >= 0.01_f64.max(0.10 * mean(before))
        && 3 * wins >= 2 * before.len()
        && before.iter().zip(after).all(|(&a, &b)| b <= a * 1.25 + 0.05)
}

/// Return a replacement only after the held-out comparison and a bounded
/// production refit. The original BA state remains untouched on every failure.
pub(crate) fn refine(
    original: &BaProblem,
    center: Option<[f64; 2]>,
    calibrated: Option<&[f64]>,
    weights: Option<&[f64]>,
) -> crate::error::Result<(BaProblem, String)> {
    supported(original)?;
    let (mut shared, reserved) = split(original)?;
    let options = BaOptions { max_iters: 50, huber_px: 0.5, rel_tol: 1e-11 };
    solve(&mut shared, &options);
    let before = scores(&shared, &reserved)?;
    let mut best = None;
    let mut error = mean(&before);
    let measured =
        calibrated.filter(|f| f.len() == shared.cameras.len() && f.iter().all(|x| x.is_finite() && *x > 1.));
    // With no nominal lens the shared optical centre can be biased too.
    // Permit simultaneous corrections only when the centre is unknown.
    let models = measured
        .map(Model::Measured)
        .into_iter()
        .chain([Model::Breathing, Model::Stabilization])
        .chain(center.map(|_| Model::Uncalibrated));
    for model in models {
        let mut candidate = shared.clone();
        model.configure(&mut candidate, center);
        if !bounded(&candidate) {
            continue;
        }
        solve(&mut candidate, &options);
        if !bounded(&candidate) || !model.varies(&candidate) {
            continue;
        }
        let Ok(after) = scores(&candidate, &reserved) else { continue };
        if improves(&before, &after) && mean(&after) < error {
            error = mean(&after);
            best = Some((candidate, model));
            // Prefer an independently measured focal series when it predicts
            // the reserved tracks. It adds no per-view fitted parameters.
            if matches!(model, Model::Measured(_)) {
                break;
            }
        }
    }
    let Some((mut revised, model)) = best else {
        return Err(crate::Error::Geometry(format!(
            "no predictive gain over shared fit ({:.4} px)",
            mean(&before)
        )));
    };
    revised.obs.clone_from(&original.obs);
    let full = BaOptions { max_iters: 65, ..options };
    solve_robust_weighted(&mut revised, &full, RobustLoss::Huber(full.huber_px), weights);
    if !bounded(&revised) || !model.varies(&revised) {
        return Err(crate::Error::Geometry(
            "optical drift refit lost support or exceeded prior bounds".into(),
        ));
    }
    let evidence = format!(
        "optical drift: {} selected, {} reserved observations, view-balanced mean {:.4} -> {:.4} px",
        model.name(),
        reserved.len(),
        mean(&before),
        error
    );
    Ok((revised, evidence))
}
