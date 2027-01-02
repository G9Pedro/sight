//! Robust Gauss-Newton over parameters and per-view offsets.
use super::math::{mat3, pinv, Sym2};
use super::observe::{observe, Context, Search, ViewObs, ViewState};
use super::robust::weigh;
use super::system::{accumulate, reduce, solve_reduced, translation_response, Prior, Solved, System};
use super::EdgeParam;
use crate::error::Result;
use crate::geom::{dot, V3};
use crate::scheduler::ParallelSlice;

pub(super) struct Problem<'a> {
    pub ctx: Context<'a>,
    pub params: &'a [EdgeParam],
    pub x0: Vec<f64>,
    /// Prior precision per free parameter.
    pub prior: Vec<f64>,
    pub search: f64,
    pub max_iterations: usize,
    /// Full-frame pixels per image pixel.
    pub px_unit: f64,
}

/// The weighted observations at the solution and the gauges they were solved with.
pub(super) struct Fit<'a> {
    pub x: Vec<f64>,
    pub obs: Vec<ViewObs<'a>>,
    pub gauges: Vec<[V3; 2]>,
    pub pose_scale: f64,
}

/// Share of the search range, prior width and noise scale per iteration.
const SCHEDULE: [[f64; 3]; 5] =
    [[1.0, 6.0, 3.0], [1.0, 6.0, 3.0], [0.7, 4.0, 2.0], [0.0, 3.0, 1.5], [-1.0, 2.5, 1.0]];

impl<'a> Problem<'a> {
    fn gauges(&self, views: &[ViewState], x: &[f64]) -> Vec<[V3; 2]> {
        let c = self.ctx.model.center(x);
        views.iter().map(|v| v.proj.jacobian(&c, self.ctx.gsd.max(1e-3))).collect()
    }

    fn observe_all(&self, views: &[ViewState], x: &[f64], s: Search, jac: bool) -> Result<Vec<ViewObs<'a>>> {
        let out: Vec<Result<ViewObs<'a>>> =
            views.par_iter().enumerate().map(|(i, v)| observe(&self.ctx, v, i, x, s, jac)).collect();
        out.into_iter().collect()
    }

    pub(super) fn prior_rhs(&self, x: &[f64]) -> Vec<f64> {
        self.ctx.free.index.iter().zip(&self.prior).map(|(&i, w)| w * (self.x0[i] - x[i])).collect()
    }

    fn weighted(
        &self,
        views: &[ViewState],
        x: &[f64],
        s: Search,
        min_scale: f64,
        last: bool,
    ) -> Result<Option<Vec<ViewObs<'a>>>> {
        let mut obs = self.observe_all(views, x, s, true)?;
        weigh(&mut obs, min_scale, last, self.px_unit);
        Ok(obs.iter().any(ViewObs::live).then_some(obs))
    }

    pub(super) fn solve(&self, sys: &System, x: &[f64], gauge: &[V3], want_cov: bool) -> Option<Solved> {
        let rhs = self.prior_rhs(x);
        let prior = Prior { precision: &self.prior, rhs: &rhs };
        solve_reduced(sys, &reduce(sys), &prior, gauge, if want_cov { 1e-10 } else { 1e-6 }, want_cov)
    }

    fn apply_step(&self, x: &mut [f64], dx: &[f64], factor: f64) {
        for (&i, d) in self.ctx.free.index.iter().zip(dx) {
            x[i] = self.params[i].clamp(x[i] + factor * d);
        }
    }

    fn schedule(&self, it: usize, aligned: bool) -> (Search, f64) {
        let u = self.px_unit;
        let [f, prior, c] = SCHEDULE[it.min(SCHEDULE.len() - 1)];
        let coarse = f > 0.0;
        let mut range = if coarse {
            (6.0 * u).max(f * self.search)
        } else if f == 0.0 {
            6.0 * u
        } else {
            5.0 * u
        };
        let mut prior = (prior * u).max(if coarse { 0.6 * range } else { 0.0 });
        let mut min_scale = if coarse { (c * u).max(0.3 * range) } else { c * u };
        if aligned {
            range = range.min((8.0 * u).max(0.8 * self.search));
            prior = prior.min((4.0 * u).max(0.4 * self.search));
            min_scale = min_scale.min((3.0 * u).max(0.3 * self.search));
        }
        (Search { range, prior }, min_scale)
    }

    /// Shifts each view onto the current model on its own, removing the shift
    /// common to all views.
    fn align_views(&self, views: &mut [ViewState], x: &[f64], wide: f64) -> Result<()> {
        let u = self.px_unit;
        let mut range = (40.0 * u).min(3.0 * wide + 6.0 * u);
        for c in [2.0 * wide + 2.0 * u, wide + u, 2.0 * u, 1.5 * u] {
            let obs = self.observe_all(views, x, Search { range, prior: 2.0 * c + 2.0 * u }, false)?;
            for (o, v) in obs.iter().zip(views.iter_mut()) {
                let reg = 0.5 / (v.pose_sigma * v.pose_sigma / 4.0).max(1.0);
                let mut a = [reg, 0.0, reg];
                let mut e = [-reg * v.offset[0], -reg * v.offset[1]];
                for (&r, &[nx, ny]) in o.r.iter().zip(&o.nrm) {
                    let w = 1.0 / (1.0 + (r / c) * (r / c));
                    a[0] += w * nx * nx;
                    a[1] += w * nx * ny;
                    a[2] += w * ny * ny;
                    e[0] += w * nx * r;
                    e[1] += w * ny * r;
                }
                let d = Sym2(a).inverse(0.0).apply(e);
                v.offset = [v.offset[0] + d[0], v.offset[1] + d[1]];
            }
            range = (6.0 * u).max(range.min(3.0 * c));
        }
        remove_common_shift(views, &self.gauges(views, x));
        Ok(())
    }
}

/// Subtracts the world translation that best explains the offsets.
fn remove_common_shift(views: &mut [ViewState], gauges: &[[V3; 2]]) {
    let (mut a, mut b) = ([0.0; 9], [0.0; 3]);
    for (v, g) in views.iter().zip(gauges) {
        for (row, off) in g.iter().zip(v.offset) {
            for i in 0..3 {
                b[i] += row[i] * off;
                for j in 0..3 {
                    a[3 * i + j] += row[i] * row[j];
                }
            }
        }
    }
    let t = pinv(&mat3(&a), 1e-6).mul_vec(&b);
    let t = [t[0], t[1], t[2]];
    for (v, g) in views.iter_mut().zip(gauges) {
        v.offset = [v.offset[0] - dot(&g[0], &t), v.offset[1] - dot(&g[1], &t)];
    }
}

/// Largest image motion a step causes, in pixels.
fn step_px(sys: &System, dx: &[f64]) -> f64 {
    let mut max = 0f64;
    for bl in &sys.blocks {
        for k in (0..bl.obs.r.len()).step_by(3) {
            let s: f64 = bl.obs.row(k, dx.len()).iter().zip(dx).map(|(j, d)| j * d).sum();
            max = max.max(s.abs());
        }
    }
    max
}

pub(super) fn optimize<'a>(
    p: &Problem<'a>,
    views: &mut [ViewState],
    x0: &[f64],
    warm: bool,
) -> Result<Option<Fit<'a>>> {
    let mut x = x0.to_vec();
    let n = p.ctx.free.index.len();
    let wide = views.iter().map(|v| v.pose_sigma).fold(0.0, f64::max);
    let aligned = wide >= 0.75 * p.px_unit;
    if aligned && !warm {
        p.align_views(views, &x, wide)?;
    }
    let start = if warm { 3 } else { 0 };
    // Wide searches need extra coarse rounds to walk in.
    let extra =
        if warm { 0 } else { 2 * ((p.search / (10.0 * p.px_unit)).ceil() - 1.0).clamp(0.0, 4.0) as usize };
    let mut quiet = 0;
    let mut stepped = false;
    for it in start..start + p.max_iterations.max(8) + extra {
        let stage = it.saturating_sub(extra);
        let (s, min_scale) = p.schedule(stage, aligned);
        let gauges = p.gauges(views, &x);
        let step = p.weighted(views, &x, s, min_scale, stage >= 6)?.and_then(|obs| {
            let sys = accumulate(n, views, &obs, &gauges);
            let solved = p.solve(&sys, &x, &translation_response(&sys).gauge, false)?;
            let moved = step_px(&sys, &solved.dx);
            let ids: Vec<usize> = sys.blocks.iter().map(|b| b.obs.index).collect();
            Some((solved, moved, ids))
        });
        let Some((solved, moved, ids)) = step else {
            if stepped {
                break;
            }
            return Ok(None);
        };
        stepped = true;
        let factor = if moved > s.range { s.range / moved } else { 1.0 };
        p.apply_step(&mut x, &solved.dx, factor);
        for (i, d) in ids.into_iter().zip(&solved.doff) {
            views[i].offset[0] += factor * d[0];
            views[i].offset[1] += factor * d[1];
        }
        // Re-probing real images jitters by a few hundredths of a pixel, so two
        // small steps in a row also count.
        quiet = if stage >= 8 && moved < 0.05 * p.px_unit { quiet + 1 } else { 0 };
        if stage >= 8 && (moved < 0.01 * p.px_unit || quiet >= 2) {
            break;
        }
    }
    let (s, min_scale) = p.schedule(10, aligned);
    let Some(obs) = p.weighted(views, &x, s, min_scale, true)? else { return Ok(None) };
    let gauges = p.gauges(views, &x);
    let mut sys = accumulate(n, views, &obs, &gauges);
    let pose_scale = sys.pose_scale();
    sys.widen_pose(pose_scale);
    if p.solve(&sys, &x, &translation_response(&sys).gauge, true).is_none() {
        return Ok(None);
    }
    Ok(Some(Fit { x, obs, gauges, pose_scale }))
}
