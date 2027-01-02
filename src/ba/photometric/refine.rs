//! Multi-view track refinement with one photometrically fitted surface normal
//! per track. Every view is aligned coarse to fine through the tangent-plane
//! warp, then realigned to a consensus template of all views.

mod bundle;
mod kernel;
mod normal;
mod surface;

pub(crate) use bundle::Polisher;

use super::super::projection::project_jac_point;
use super::super::{build_point_csr, obs_errors, project_px_lens, refine_track, BaProblem, TrackObservation};
use crate::auto_types::camera_center_from_w2c;
use crate::features::Gray;
use crate::geom::{add, dist2, dot, norm, sub, unit, Pixel, WorldJacobian, WorldPoint, V2, V3};
use crate::scheduler::prelude::*;
use kernel::{sample, Filter, Level, Patch, Pyramid, Search, Template, Warp, IDENTITY};
use std::sync::Arc;
use surface::{plane_normal, Jacobian, Neighbourhood, Plane};

const MIN_CONTRAST: f64 = 0.01;
const MIN_NCC: f64 = 0.75;
const MIN_COARSE_NCC: f64 = 0.6;
const MAX_SHIFT: f64 = 3.0;
const MAX_COARSE_SHIFT: f64 = 4.0;
const MAX_CONSENSUS_SHIFT: f64 = 2.0;
/// Bound on the total displacement from the detected keypoint.
const MAX_DRIFT: f64 = 6.0;
const MIN_FACING: f64 = 0.25;
const POINT_ITERS: usize = 10;
/// Reprojection gate for refined observations, widened when the incoming
/// cameras are still far off, as under unmodelled lens drift.
const MIN_GATE: f64 = 1.5;
const GATE_PER_MEDIAN: f64 = 5.0;

const FINE: Search = Search { level: Level::Fine, filter: Filter::Bicubic, iters: 15, tolerance: 0.01 };
const COARSE: Search = Search { level: Level::Coarse, filter: Filter::Bilinear, iters: 15, tolerance: 0.05 };

/// One refined observation of a track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefinedObservation {
    /// Index into `BaProblem::obs`.
    pub obs: usize,
    pub px: V2,
    /// Normalized cross-correlation with the consensus template.
    pub ncc: f64,
    /// Pixel covariance `[xx, xy, yy]` from the alignment residual and Hessian,
    /// inflated by one factor per problem to agree with the reprojection
    /// residuals of the refined tracks.
    pub cov: [f64; 3],
}

impl RefinedObservation {
    /// Per-axis standard deviation in pixels, averaged in variance over both axes.
    pub fn sigma_px(&self) -> f64 {
        (0.5 * (self.cov[0] + self.cov[2])).sqrt()
    }
}

/// A track whose observations were aligned through one shared tangent plane.
#[derive(Clone, Debug, PartialEq)]
pub struct RefinedTrack {
    /// Index into `BaProblem::points`.
    pub point: usize,
    pub xyz: V3,
    /// Unit normal facing the reference view.
    pub normal: V3,
    /// Observations that survived alignment, in input order.
    pub obs: Vec<RefinedObservation>,
}

struct View {
    pyr: Pyramid,
    near: Neighbourhood,
}

struct Context<'a> {
    p: &'a BaProblem,
    views: Vec<Option<View>>,
    centers: Vec<V3>,
    global: Option<V3>,
    gate: f64,
}

impl Context<'_> {
    fn linearize(&self, cam: usize, x: &V3) -> Option<(V2, Jacobian)> {
        let c = &self.p.cameras[cam];
        project_jac_point(c, &self.p.lenses[c.lens], WorldPoint(*x))
            .map(|(Pixel(q), WorldJacobian(j))| (q, j))
    }

    fn fit_point(&self, aligned: &[Aligned], x: V3) -> Option<V3> {
        let obs: Vec<_> = aligned
            .iter()
            .map(|a| {
                let c = &self.p.cameras[a.s.cam];
                TrackObservation::new(c, &self.p.lenses[c.lens], Pixel(a.px))
            })
            .collect();
        refine_track(&obs, WorldPoint(x), POINT_ITERS).map(|w| w.0)
    }

    fn error(&self, cam: usize, x: &V3, q: V2) -> f64 {
        let c = &self.p.cameras[cam];
        project_px_lens(&c.r, &c.t, &self.p.lenses[c.lens], x).map_or(f64::INFINITY, |p| dist2(&p, &q))
    }
}

#[derive(Clone, Copy)]
struct Sighting<'a> {
    obs: usize,
    cam: usize,
    px: V2,
    anchor: V2,
    projected: V2,
    jac: Jacobian,
    view: &'a View,
}

struct Aligned<'a> {
    s: Sighting<'a>,
    px: V2,
    ncc: f64,
    warp: Warp,
    patch: Patch,
}

struct Model {
    reference: Jacobian,
    toward_camera: V3,
    x: V3,
    normal: V3,
    fine: Template,
    coarse: Option<Template>,
}

fn median(v: &mut [f64]) -> Option<f64> {
    let mid = v.len() / 2;
    (!v.is_empty()).then(|| *v.select_nth_unstable_by(mid, f64::total_cmp).1)
}

fn template(pyr: &Pyramid, level: Level, u: V2) -> Option<Template> {
    let mut patch = Patch::default();
    let std = sample(pyr, level, u, &IDENTITY, Filter::Bicubic, &mut patch)?;
    (std > MIN_CONTRAST).then(|| Template::new(patch)).flatten()
}

/// Views ordered by closeness to the mean viewing direction, which keeps
/// every warp small.
fn by_centrality(cx: &Context, x: &V3, seen: &[Sighting]) -> Vec<usize> {
    let dirs: Vec<V3> = seen.iter().map(|s| unit(&sub(&cx.centers[s.cam], x))).collect();
    let mean = unit(&dirs.iter().fold([0.0; 3], |a, d| add(&a, d, 1.0)));
    let mut order: Vec<usize> = (0..dirs.len()).collect();
    order.sort_by(|&i, &j| dot(&dirs[j], &mean).total_cmp(&dot(&dirs[i], &mean)));
    order
}

fn facing(n: V3, dir: &V3) -> Option<V3> {
    let d = dot(&n, dir);
    (d.abs() > MIN_FACING).then(|| if d < 0.0 { n.map(|v| -v) } else { n })
}

fn locate<'a>(m: &Model, plane: &Plane, s: Sighting<'a>) -> Option<Aligned<'a>> {
    let warp = plane.warp(&s.jac)?;
    let seed = if dist2(&s.projected, &s.px) < MAX_SHIFT { s.projected } else { s.px };
    let mut patch = Patch::default();
    let mut u = seed;
    let coarse = m.coarse.as_ref().and_then(|c| c.align(&s.view.pyr, u, &warp, COARSE, &mut patch));
    if let Some((q, z)) = coarse {
        if z > MIN_COARSE_NCC && dist2(&q, &u) < MAX_COARSE_SHIFT {
            u = q;
        }
    }
    let (px, ncc) = m.fine.align(&s.view.pyr, u, &warp, FINE, &mut patch)?;
    (ncc > MIN_NCC && dist2(&px, &seed) < MAX_SHIFT && dist2(&px, &s.anchor) < MAX_DRIFT).then_some(Aligned {
        s,
        px,
        ncc,
        warp,
        patch,
    })
}

/// Realign every view to the mean of all aligned patches.
fn consensus(cx: &Context, m: &mut Model, reference: usize, aligned: &mut Vec<Aligned>) -> Option<()> {
    let mut mean = Patch::default();
    aligned.iter().for_each(|a| mean.accumulate(&a.patch));
    if let Some(t) = mean.normalize().and_then(|_| Template::new(mean)) {
        m.fine = t;
    }
    let x = m.x;
    let plane = cx.linearize(reference, &x).and_then(|(_, j)| Plane::new(&j, &m.normal))?;
    aligned.retain_mut(|a| {
        let warp = if a.s.cam == reference {
            Some(IDENTITY)
        } else {
            cx.linearize(a.s.cam, &x).and_then(|(_, j)| plane.warp(&j))
        };
        let Some(warp) = warp else { return false };
        match m.fine.align(&a.s.view.pyr, a.px, &warp, FINE, &mut a.patch) {
            Some((q, z)) if z > MIN_NCC && dist2(&q, &a.px) < MAX_CONSENSUS_SHIFT => {
                (a.px, a.ncc, a.warp) = (q, z, warp);
                true
            }
            _ => false,
        }
    });
    m.x = cx.fit_point(aligned, x)?;
    Some(())
}

/// Remove the worst observation until all pass the gate. Fails when the last
/// two still disagree, since neither can be singled out.
fn drop_outliers(cx: &Context, m: &mut Model, aligned: &mut Vec<Aligned>) -> Option<()> {
    loop {
        let (worst, e) = aligned
            .iter()
            .enumerate()
            .map(|(i, a)| (i, cx.error(a.s.cam, &m.x, a.px)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        if e < cx.gate {
            return Some(());
        }
        if aligned.len() <= 2 {
            return None;
        }
        aligned.remove(worst);
        m.x = cx.fit_point(aligned, m.x)?;
    }
}

fn refine_one(cx: &Context, point: usize, ids: &[usize], anchors: &[V2]) -> Option<RefinedTrack> {
    let x = cx.p.points[point];
    let mut seen: Vec<Sighting> = ids
        .iter()
        .filter_map(|&obs| {
            let o = cx.p.obs[obs];
            let view = cx.views[o.cam].as_ref()?;
            let (projected, jac) = cx.linearize(o.cam, &x)?;
            Some(Sighting { obs, cam: o.cam, px: o.px, anchor: anchors[obs], projected, jac, view })
        })
        .collect();
    if seen.len() < 2 {
        return None;
    }
    seen.sort_by_key(|s| s.cam);
    let (index, fine) = by_centrality(cx, &x, &seen)
        .into_iter()
        .find_map(|i| Some((i, template(&seen[i].view.pyr, Level::Fine, seen[i].px)?)))?;
    let r = seen.remove(index);
    let offset = sub(&cx.centers[r.cam], &x);
    let dir = unit(&offset);
    let local = r.view.near.normal(r.px, norm(&offset)).and_then(|n| facing(n, &dir));
    let global = cx.global.and_then(|n| facing(n, &dir));
    let mut m = Model {
        reference: r.jac,
        toward_camera: dir,
        x,
        normal: local.or(global).unwrap_or(dir),
        fine,
        coarse: template(&r.view.pyr, Level::Coarse, r.px),
    };
    let candidates: Vec<V3> = global.into_iter().chain([dir]).collect();
    normal::fit(cx, &mut m, &seen, &candidates);

    let plane = Plane::new(&m.reference, &m.normal)?;
    let mut aligned = Vec::with_capacity(ids.len());
    aligned.push(Aligned { s: r, px: r.px, ncc: 1.0, warp: IDENTITY, patch: m.fine.patch });
    aligned.extend(seen.iter().filter_map(|&s| locate(&m, &plane, s)));
    let needed = ids.len().min(3);
    if aligned.len() < needed {
        return None;
    }
    m.x = cx.fit_point(&aligned, x)?;
    consensus(cx, &mut m, r.cam, &mut aligned)?;
    drop_outliers(cx, &mut m, &mut aligned)?;
    if aligned.len() < needed {
        return None;
    }
    let mut obs: Vec<RefinedObservation> = aligned
        .iter()
        .map(|a| RefinedObservation {
            obs: a.s.obs,
            px: a.px,
            ncc: a.ncc,
            cov: m.fine.covariance(a.ncc, &a.warp),
        })
        .collect();
    obs.sort_by_key(|o| o.obs);
    Some(RefinedTrack { point, xyz: m.x, normal: m.normal, obs })
}

fn outlier_gate(p: &BaProblem) -> f64 {
    let mut e: Vec<f64> = obs_errors(p).into_iter().filter(|e| e.is_finite()).collect();
    median(&mut e).map_or(MIN_GATE, |m| (GATE_PER_MEDIAN * m).max(MIN_GATE))
}

/// Prefiltering and compression correlate the samples of a patch, so the
/// photometric covariance is optimistic. Inflate it until the median
/// reprojection residual of redundant tracks matches.
fn calibrate_covariance(cx: &Context, tracks: &mut [RefinedTrack]) {
    const MIN_VIEWS: usize = 4;
    // Median of a Rayleigh distribution over its per-axis sigma.
    const RAYLEIGH_MEDIAN: f64 = 1.177_41;
    let mut ratios: Vec<f64> = tracks
        .iter()
        .filter(|t| t.obs.len() >= MIN_VIEWS)
        .flat_map(|t| {
            let dof = 2.0 * t.obs.len() as f64;
            let redundancy = (dof / (dof - 3.0)).sqrt() / RAYLEIGH_MEDIAN;
            t.obs.iter().filter_map(move |o| {
                let sigma = o.sigma_px();
                let e = cx.error(cx.p.obs[o.obs].cam, &t.xyz, o.px);
                (sigma > 0.0 && e.is_finite()).then_some(redundancy * e / sigma)
            })
        })
        .collect();
    let scale = median(&mut ratios).unwrap_or(1.0).max(1.0);
    for o in tracks.iter_mut().flat_map(|t| &mut t.obs) {
        o.cov = o.cov.map(|c| c * scale * scale);
    }
}

fn is_valid(p: &BaProblem) -> bool {
    p.obs.iter().all(|o| o.cam < p.cameras.len() && o.point < p.points.len())
        && p.cameras.iter().all(|c| c.lens < p.lenses.len())
}

fn refine_anchored(
    p: &BaProblem,
    anchors: &[V2],
    grays: &[Option<Arc<Gray>>],
    calibrate: bool,
) -> Vec<RefinedTrack> {
    if p.obs.is_empty() || p.obs.len() != anchors.len() || !is_valid(p) {
        return Vec::new();
    }
    let centers: Vec<V3> = p.cameras.iter().map(|c| camera_center_from_w2c(&c.r, &c.t)).collect();
    let mut views: Vec<Option<View>> = (0..p.cameras.len())
        .into_par_iter()
        .map(|i| {
            let pyr = Pyramid::new(grays.get(i)?.as_ref()?)?;
            let near = Neighbourhood::new(pyr.size());
            Some(View { pyr, near })
        })
        .collect();
    if views.iter().flatten().count() < 2 {
        return Vec::new();
    }
    for o in &p.obs {
        if let Some(v) = views[o.cam].as_mut() {
            v.near.insert(o.px, p.points[o.point], &centers[o.cam]);
        }
    }
    let csr = build_point_csr(p);
    let cx = Context {
        p,
        views,
        centers,
        global: plane_normal(p.points.iter().copied().filter(|x| x.iter().all(|v| v.is_finite()))),
        gate: outlier_gate(p),
    };
    let mut tracks: Vec<RefinedTrack> = crate::scheduler::striped_map(p.points.len(), 8, |i| {
        refine_one(&cx, i, &csr.obs[csr.off[i]..csr.off[i + 1]], anchors)
    })
    .into_iter()
    .flatten()
    .collect();
    if calibrate {
        calibrate_covariance(&cx, &mut tracks);
    }
    tracks
}

/// Refine every track of `p` whose observations align consistently. `grays`
/// is indexed like `p.cameras`, and cameras without an image are skipped.
/// The problem itself is left unchanged. Tracks come back in point order.
pub fn refine_tracks(p: &BaProblem, grays: &[Option<Arc<Gray>>]) -> Vec<RefinedTrack> {
    let anchors: Vec<V2> = p.obs.iter().map(|o| o.px).collect();
    refine_anchored(p, &anchors, grays, true)
}
