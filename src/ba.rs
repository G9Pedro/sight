//! Bundle adjustment types and public entry points. Numerical kernels live
//! separately from the sparse-model ingestion and outlier-removal pipeline.

mod bundle;
mod calibration;
mod evidence;
mod frame_lenses;
mod photometric;
mod physical_lens;
mod projection;
mod schur;
pub(crate) mod self_cal;

pub use bundle::{bundle_adjust, bundle_adjust_with_frame_lenses};
pub use calibration::{
    calibrate_lens, lens_aspect, lens_params, point_cloud_thickness, roll_span_rad, self_calibration_lens,
    self_calibration_lens_with_diversity, self_calibration_lens_with_geometry, CalibrationEvidence,
};
pub(crate) use photometric::polish_problem_photometric_detailed;
pub use photometric::{
    align_patch, align_patch_iclk, polish_problem_photometric, refine_tracks, AlignmentLimits,
    RefinedObservation, RefinedTrack, TemplateGradients,
};
pub use physical_lens::PhysicalLens;
pub use projection::{
    distort, project_px, project_px_aspect, project_px_lens, refine_point_3d, refine_track, undistort,
    undistort_aspect, PointObservation, TrackObservation,
};
pub use schur::{
    covariances, fix_gauge, lens_covariance, obs_errors, solve, solve_robust, solve_robust_weighted,
    Covariances, LensCovariance,
};
pub use self_cal::{FocalHypothesis, FocalPrior, LensCalibration, SigmaParts, Verdict, FOCAL_SIGMA_LIMIT};

pub const LENS_PARAMS: usize = 7;

#[derive(Clone, Debug)]
pub struct BaCamera {
    pub r: [f64; 9],
    pub t: [f64; 3],
    pub lens: usize,
    pub fixed: bool,
    pub fixed_t: [bool; 3],
}

#[derive(Clone, Debug)]
pub struct BaLens {
    pub p: [f64; 7],
    pub free: [bool; 7],
    pub prior: [f64; 7],
    pub sigma: [f64; 7],
    pub aspect: f64,
    pub aspect_free: bool,
    pub aspect_prior: f64,
    pub aspect_sigma: f64,
    /// When set, steps and priors of `p` act in bounded physical coordinates.
    pub physical: Option<PhysicalLens>,
}

impl BaLens {
    pub fn fixed(p: [f64; 7]) -> BaLens {
        BaLens {
            p,
            free: [false; 7],
            prior: p,
            sigma: [0.0; 7],
            aspect: 1.0,
            aspect_free: false,
            aspect_prior: 1.0,
            aspect_sigma: 0.0,
            physical: None,
        }
    }

    pub fn fixed_with_aspect(p: [f64; 7], aspect: f64) -> BaLens {
        let a = if aspect > 0.0 && aspect.is_finite() { aspect } else { 1.0 };
        BaLens {
            p,
            free: [false; 7],
            prior: p,
            sigma: [0.0; 7],
            aspect: a,
            aspect_free: false,
            aspect_prior: a,
            aspect_sigma: 0.0,
            physical: None,
        }
    }

    /// Prior precision and residual in the optimizer's coordinates.
    fn prior_term(&self, k: usize) -> Option<(f64, f64)> {
        if let Some(physical) = self.physical.as_ref().filter(|_| k < LENS_PARAMS) {
            return physical.prior_term(&self.p, k);
        }
        let sig = self.sigma_at(k);
        (sig > 0.0).then(|| (1.0 / (sig * sig), self.param(k) - self.prior_at(k)))
    }

    #[inline]
    pub fn fy(&self) -> f64 {
        self.p[0] * self.aspect
    }

    #[inline]
    pub fn param(&self, k: usize) -> f64 {
        if k < 7 {
            self.p[k]
        } else {
            self.aspect
        }
    }

    #[inline]
    pub fn is_free(&self, k: usize) -> bool {
        if k < 7 {
            self.free[k]
        } else {
            self.aspect_free
        }
    }

    #[inline]
    pub fn prior_at(&self, k: usize) -> f64 {
        if k < 7 {
            self.prior[k]
        } else {
            self.aspect_prior
        }
    }

    #[inline]
    pub fn sigma_at(&self, k: usize) -> f64 {
        if k < 7 {
            self.sigma[k]
        } else {
            self.aspect_sigma
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BaObs {
    pub cam: usize,
    pub point: usize,
    pub px: [f64; 2],
}

#[derive(Clone, Debug, Default)]
pub struct BaProblem {
    pub cameras: Vec<BaCamera>,
    pub lenses: Vec<BaLens>,
    pub points: Vec<[f64; 3]>,
    pub obs: Vec<BaObs>,
}

#[derive(Clone, Copy, Debug)]
pub struct BaOptions {
    pub max_iters: usize,
    pub huber_px: f64,
    pub rel_tol: f64,
}

impl Default for BaOptions {
    fn default() -> BaOptions {
        BaOptions { max_iters: 30, huber_px: 2.0, rel_tol: 1e-7 }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum RobustLoss {
    Huber(f64),
    Cauchy(f64),
}

impl RobustLoss {
    #[inline]
    fn scale(self) -> f64 {
        match self {
            RobustLoss::Huber(h) | RobustLoss::Cauchy(h) => h.max(1e-6),
        }
    }

    #[inline]
    fn rho(self, e2: f64) -> f64 {
        match self {
            RobustLoss::Huber(h) => {
                let h = h.max(1e-6);
                let h2 = h * h;
                if e2 <= h2 {
                    e2
                } else {
                    2.0 * h * e2.sqrt() - h2
                }
            }
            RobustLoss::Cauchy(c) => {
                let c2 = (c * c).max(1e-12);
                c2 * (1.0 + e2 / c2).ln()
            }
        }
    }

    #[inline]
    fn weight(self, e2: f64) -> f64 {
        match self {
            RobustLoss::Huber(h) => {
                let h = h.max(1e-6);
                let h2 = h * h;
                if e2 <= h2 {
                    1.0
                } else {
                    h / e2.sqrt()
                }
            }
            RobustLoss::Cauchy(c) => {
                let c2 = (c * c).max(1e-12);
                1.0 / (1.0 + e2 / c2)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BaSummary {
    pub initial_rms_px: f64,
    pub final_rms_px: f64,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub iterations: usize,
}

struct PointCsr {
    off: Vec<usize>,
    obs: Vec<usize>,
}

fn build_point_csr(p: &BaProblem) -> PointCsr {
    let np = p.points.len();
    let mut counts = vec![0usize; np];
    for o in &p.obs {
        counts[o.point] += 1;
    }
    let mut off = vec![0usize; np + 1];
    for i in 0..np {
        off[i + 1] = off[i] + counts[i];
    }
    let mut obs = vec![0usize; p.obs.len()];
    let mut cursor = off[..np].to_vec();
    for (oi, o) in p.obs.iter().enumerate() {
        let dst = cursor[o.point];
        obs[dst] = oi;
        cursor[o.point] += 1;
    }
    PointCsr { off, obs }
}

#[inline]
fn damped_inv_sym3(v: &[f64; 6], lambda: f64) -> Option<crate::linalg::landmark::LandmarkInverse> {
    let scale = (v[0] + v[3] + v[5]).abs().max(1e-12);
    let d00 = v[0] + lambda * v[0].max(1e-9) + 1e-11 * scale;
    let d01 = v[1];
    let d02 = v[2];
    let d11 = v[3] + lambda * v[3].max(1e-9) + 1e-11 * scale;
    let d12 = v[4];
    let d22 = v[5] + lambda * v[5].max(1e-9) + 1e-11 * scale;
    crate::linalg::schur::invert_point_block([d00, d01, d02, d11, d12, d22], 1e-300)
        .map(crate::linalg::landmark::LandmarkInverse::from_upper)
}
