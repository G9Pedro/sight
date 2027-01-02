//! Entry point of the shared multi-view edge solver.
use super::camera::{Camera, Projector};
use super::math::{dist, median};
use super::observe::{Context, FreeParams, ViewState};
use super::optimize::{optimize, Problem};
use super::report::{failed, report};
use super::shape::{Occluders, Shape};
use super::{EdgeModel, EdgeParam, EdgeSolution, EdgeView, Lens, Unit};
use crate::error::Result;
use crate::geom::{dot, sub, unit, V3};
use std::collections::HashSet;
use std::f64::consts::{PI, TAU};

pub const DEFAULT_SEARCH_PX: f64 = 10.0;
pub const DEFAULT_POSE_SIGMA_PX: f64 = 1.0;
pub(super) const MIN_VIEWS: usize = 2;
const MAX_SEARCH_PX: f64 = 200.0;

#[derive(Clone, Debug, Default)]
pub struct EdgeOptions {
    pub search_px: Option<f64>,
    pub pose_sigma_px: Option<f64>,
    pub max_iterations: Option<usize>,
    pub occluders: Vec<Shape>,
    pub split_half: bool,
    /// Widens `sigmaM` and `splitHalfM` over the model's extent and leaves `cov` alone.
    pub scale_sigma_ppm: Option<f64>,
}
crate::json::record!(strict EdgeOptions {
    search_px: "searchPx" optional some,
    pose_sigma_px: "poseSigmaPx" optional some,
    max_iterations: "maxIterations" optional some,
    occluders: "occluders" optional always,
    split_half: "splitHalf" optional always,
    scale_sigma_ppm: "scaleSigmaPpm" optional some,
});

impl EdgeOptions {
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("searchPx", self.search_px),
            ("poseSigmaPx", self.pose_sigma_px),
            ("scaleSigmaPpm", self.scale_sigma_ppm),
        ] {
            if v.is_some_and(|v| !(v >= 0.0 && v.is_finite())) {
                return Err(format!("{name} must be a nonnegative number").into());
            }
        }
        if self.search_px.is_some_and(|s| s > MAX_SEARCH_PX) {
            return Err(format!("searchPx must be at most {MAX_SEARCH_PX}").into());
        }
        if self.max_iterations.is_some_and(|n| n > 500) {
            return Err("maxIterations must be at most 500".into());
        }
        self.occluders.iter().try_for_each(Shape::validate)
    }
}

pub(super) fn validate_params(params: &[EdgeParam]) -> Result<()> {
    let mut names = HashSet::new();
    for p in params {
        let name = &p.name;
        if !names.insert(name) {
            return Err(format!("duplicate edge parameter {name}").into());
        }
        if !p.value.is_finite() || [p.min, p.max].iter().flatten().any(|v| !v.is_finite()) {
            return Err(format!("edge parameter {name} is not finite").into());
        }
        if p.prior_sigma.is_some_and(|s| !(s > 0.0 && s.is_finite())) {
            return Err(format!("priorSigma of {name} must be positive").into());
        }
        if let (Some(lo), Some(hi)) = (p.min, p.max) {
            if lo > hi {
                return Err(format!("min of {name} exceeds max").into());
            }
        }
    }
    Ok(())
}

/// Expected image shift from pose error, in full-frame pixels.
pub(super) fn pose_sigma(cam: &Camera, lens: &Lens, center: &V3, opt: &EdgeOptions) -> f64 {
    if let Some(s) = opt.pose_sigma_px {
        return s.max(0.05);
    }
    if let Some(s) = cam.pose_sigma_px.filter(|s| *s > 0.0) {
        return s;
    }
    if let Some(c) = cam.cov.as_ref().filter(|c| c.len() == 36) {
        // Mean rotation and translation variance, as image shift.
        let d = dist(center, &cam.center);
        let rot = (c[0] + c[7] + c[14]) / 3.0;
        let tr = (c[21] + c[28] + c[35]) / 3.0;
        let s = lens.focal() * (rot.max(0.0) + tr.max(0.0) / (d * d)).sqrt();
        if s > 0.0 && s.is_finite() {
            return s.max(0.1);
        }
    }
    cam.reproj_px.map_or(DEFAULT_POSE_SIGMA_PX, |r| r.max(0.5))
}

/// Capture range in full-frame pixels. `px_unit` is full-frame pixels per image pixel.
pub(super) fn search_range(params: &[EdgeParam], opt: &EdgeOptions, gsd: f64, px_unit: f64) -> f64 {
    let search = opt.search_px.unwrap_or_else(|| {
        let seed = params
            .iter()
            .filter(|p| !p.fixed && p.unit == Unit::Meters)
            .filter_map(|p| p.prior_sigma)
            .fold(0.0, f64::max);
        (40.0 * px_unit).min((DEFAULT_SEARCH_PX * px_unit).max(2.0 * seed / gsd))
    });
    search.max(3.0 * px_unit)
}

/// Orders views along the arc, starting after the largest gap, and measures the arc.
pub(super) fn arc_of(centers: &[V3], c: &V3) -> (Vec<usize>, f64) {
    let n = centers.len();
    if n < 2 {
        return ((0..n).collect(), 0.0);
    }
    let az: Vec<f64> = centers.iter().map(|p| (p[1] - c[1]).atan2(p[0] - c[0])).collect();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| az[a].total_cmp(&az[b]));
    let (mut gap, mut at) = (-1.0, 0);
    for i in 0..n {
        let g = if i == n - 1 { az[idx[0]] + TAU - az[idx[i]] } else { az[idx[i + 1]] - az[idx[i]] };
        if g > gap {
            (gap, at) = (g, i);
        }
    }
    idx.rotate_left(at + 1);
    // A gap no wider than about twice the usual spacing closes the loop, provided
    // the views surround the target. With few views that spacing alone is too lax.
    let closed = n >= 3 && gap < (2.0 * TAU / n as f64).min(PI);
    let mut arc = if closed { TAU } else { TAU - gap };
    // Near-nadir views have unstable azimuths; use the widest angle between rays.
    let dirs: Vec<V3> = centers.iter().map(|p| unit(&sub(p, c))).collect();
    if dirs.iter().all(|d| d[2].abs() > 0.97) {
        arc = 0.0;
        for (i, a) in dirs.iter().enumerate() {
            for b in &dirs[i + 1..] {
                arc = arc.max(dot(a, b).clamp(-1.0, 1.0).acos());
            }
        }
    }
    (idx, arc.to_degrees())
}

fn build<'a>(model: &'a dyn EdgeModel, views: &[ViewState], opt: &EdgeOptions, gsd: f64) -> Problem<'a> {
    let params = model.params();
    let px_unit = median(&mut views.iter().map(|v| 1.0 / v.view.image.scale).collect::<Vec<_>>());
    let index: Vec<usize> = (0..params.len()).filter(|&i| !params[i].fixed).collect();
    let step = index
        .iter()
        .map(|&i| match params[i].unit {
            Unit::Meters => (0.01 * gsd).max(1e-5),
            Unit::Radians | Unit::Ratio => 1e-5 * params[i].value.abs().max(1.0),
        })
        .collect();
    Problem {
        params,
        x0: params.iter().map(|p| p.clamp(p.value)).collect(),
        prior: index.iter().map(|&i| params[i].prior_sigma.map_or(0.0, |s| 1.0 / (s * s))).collect(),
        ctx: Context {
            model,
            free: FreeParams { index, step },
            occluders: Occluders::new(&opt.occluders),
            gsd,
        },
        search: search_range(params, opt, gsd, px_unit),
        max_iterations: opt.max_iterations.unwrap_or(25),
        px_unit,
    }
}

/// Fits `model` to `views`. Invalid input is an error; a fit the images do not
/// support is a solution with status `failed`.
pub fn solve(model: &dyn EdgeModel, input: &[EdgeView], opt: &EdgeOptions) -> Result<EdgeSolution> {
    let params = model.params();
    validate_params(params)?;
    opt.validate()?;
    let mut ids = HashSet::new();
    for v in input {
        if !ids.insert(&v.id) {
            return Err(format!("duplicate view id {}", v.id).into());
        }
        v.camera.validate()?;
        v.lens.validate()?;
    }
    let c0 = model.center(&params.iter().map(|p| p.value).collect::<Vec<_>>());
    let mut views: Vec<ViewState> = input
        .iter()
        .map(|view| ViewState {
            view,
            proj: Projector::new(&view.camera, &view.lens),
            pose_sigma: pose_sigma(&view.camera, &view.lens, &c0, opt),
            offset: [0.0; 2],
        })
        .filter(|v| v.proj.depth(&c0) > 1e-6)
        .collect();
    if views.len() < MIN_VIEWS {
        return Ok(failed(
            params,
            format!("{} usable views; at least {MIN_VIEWS} are needed", views.len()),
            0.0,
        ));
    }
    let gsd = median(&mut views.iter().map(|v| v.view.camera.gsd(&v.view.lens, &c0)).collect::<Vec<_>>());
    let prob = build(model, &views, opt, gsd);
    if prob.ctx.free.index.is_empty() {
        return Ok(failed(params, "every parameter is fixed".into(), gsd));
    }
    match optimize(&prob, &mut views, &prob.x0, false)? {
        Some(fit) => report(&prob, &fit, &views, opt),
        None => Ok(failed(params, "no edges found near the seed".into(), gsd)),
    }
}
