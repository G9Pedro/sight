//! Candidate solids: upright cylinders, boxes and panels found object by object above a ground model.
mod cylinder;
mod emit;
mod fit2d;
#[cfg(test)]
mod fixture;
mod ground;
mod lens;
mod noise;
mod refit;
mod sample;
mod segment;
mod select;
mod shape;
mod sigma;
#[cfg(test)]
mod tests;
mod util;
mod walls;

use crate::auto_types::DensePoint;
use crate::cad::reject::Rejected;
use crate::geom::{V2, V3};
use crate::json::Value;
use crate::orient::View;
use crate::scheduler::prelude::*;
use fit2d::Obs;
use ground::Ground;
use sample::{Frame, Grid2, Region, Sample};
use shape::{Basis, Body, Solid};
use util::{mean, median, rms, thin, unit2};

pub use emit::{brief, parse_roi};
pub use lens::half_width;

/// What the caller knows about the cloud.
pub struct Request<'a> {
    pub up: V3,
    /// The up axis came from an unoriented plane and may point down.
    pub up_unsigned: bool,
    pub views: &'a [View],
    /// Tangent of half the horizontal field of view.
    pub half_view: Option<f64>,
    /// Where the optical axes meet.
    pub focus: Option<V3>,
    pub roi: Option<(V3, V3)>,
    pub min_points: Option<usize>,
    pub seed: u64,
}

pub(crate) struct Context {
    pub oriented: bool,
    pub cell: f64,
    pub min_points: usize,
    pub noise: f64,
}

/// A near-horizontal sample.
#[derive(Clone, Copy)]
pub(crate) struct Level {
    pub x: V2,
    pub z: f64,
}

fn xy(p: &V3) -> V2 {
    [p[0], p[1]]
}

/// Fit candidates and return them as the `solids` block of `cad.json`.
pub fn fit(points: &[DensePoint], req: &Request) -> Value {
    let world: Vec<V3> = points.iter().map(sample::xyz).collect();
    let region = match req.roi {
        Some((min, max)) => Region::Given { min, max },
        None => sample::camera_region(&world, req.views, req.half_view, req.focus),
    };
    let kept: Vec<usize> = (0..world.len())
        .into_par_iter()
        .filter(|i| world[*i].iter().all(|v| v.is_finite()) && region.holds(&world[*i]))
        .collect();
    let probe = thin(&kept, 20_000);
    let origin: V3 =
        std::array::from_fn(|k| median(&mut probe.iter().map(|i| world[*i][k]).collect::<Vec<_>>()));
    let mut frame = Frame::new(origin, req.up);
    let input: Vec<(V3, V3)> = kept
        .par_iter()
        .map(|i| {
            let n = points[*i].normal.map(f64::from);
            let n = if n.iter().all(|v| v.is_finite()) { frame.dir_in(&n) } else { [0.; 3] };
            (frame.to_local(&world[*i]), n)
        })
        .collect();
    drop(world);
    let Some(mut s) = sample::build(input) else {
        return emit::empty(&region, kept.len(), "too few points in the region");
    };
    if req.up_unsigned && upside_down(&s) {
        // Half a turn about x keeps the frame right-handed.
        let flip = |p: &mut V3| *p = [p[0], -p[1], -p[2]];
        s.p.iter_mut().chain(s.n.iter_mut()).chain(s.raw.iter_mut()).for_each(flip);
        frame.axes[1] = frame.axes[1].map(|v| -v);
        frame.axes[2] = frame.axes[2].map(|v| -v);
    }
    let s0 = (1.5 * s.noise).max(0.5 * s.cell);
    let ground = ground::fit(&s.p, &s.n, s0, s.cell);
    let cut = ground.as_ref().map_or(0., |g| (3. * g.sigma).max(3. * s0));
    let above: Vec<usize> = (0..s.p.len())
        .filter(|i| ground.as_ref().is_none_or(|g| s.p[*i][2] - g.at(xy(&s.p[*i])) > cut))
        .collect();
    let cx = Context {
        oriented: s.oriented,
        cell: s.cell,
        min_points: req.min_points.unwrap_or((above.len() / 600).max(50)).max(20),
        noise: s.noise,
    };
    let parts = segment::components(&s, &above, 2 * cx.min_points);
    let found: Vec<(Vec<Solid>, Vec<Rejected>)> = spread(parts.len())
        .par_iter_min(1)
        .map(|c| {
            let (obs, roof) = split(&s, &parts[*c]);
            select::explain(&obs, &roof, &cx, req.seed.wrapping_add(*c as u64 * 7919))
        })
        .collect();
    let mut rejected = vec![];
    let mut solids = vec![];
    for (f, r) in found {
        solids.extend(f);
        rejected.extend(r);
    }
    let plan: Vec<V2> = above.iter().map(|i| xy(&s.p[*i])).collect();
    let grid = Grid2::new(&plan, 8. * s.cell);
    let near = |q: &Solid, pad: f64| -> Vec<usize> {
        let mut out = vec![];
        grid.near(q.centre(), q.reach() + pad, |j| out.push(above[j]));
        out
    };
    for q in solids.iter_mut() {
        close(q, &s, &near(q, 0.), ground.as_ref(), cut);
    }
    let pools: Vec<Vec<V3>> = solids
        .iter()
        .map(|q| {
            let pad = 3. * refit::band(q);
            near(q, pad)
                .into_iter()
                .filter(|i| q.distance(xy(&s.p[*i]), s.p[*i][2]) < pad + s.cell)
                .flat_map(|i| s.raw_of(i).iter().copied())
                .collect()
        })
        .collect();

    let floor = 0.01 * s.cell;
    let run = |widen: f64| -> (Vec<refit::Fit>, noise::Noise) {
        let fits: Vec<refit::Fit> = (0..solids.len())
            .collect::<Vec<_>>()
            .par_iter_min(1)
            .map(|i| refit::refit(&solids[*i], &pools[*i], widen, &cx))
            .collect();
        let surfaces: Vec<(Vec<noise::Row>, usize)> = fits
            .par_iter_min(1)
            .map(refit::Fit::surfaces)
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect();
        let refs: Vec<(&[noise::Row], usize)> = surfaces.iter().map(|(r, k)| (r.as_slice(), *k)).collect();
        let n = noise::estimate(&refs, floor);
        (fits, n)
    };
    let (mut fits, mut model) = run(0.);
    // A band that clips the residuals must widen to hold the correlated error too. Detection keeps
    // its narrow band.
    let need = 4. * model.total().sqrt();
    let typical = median(&mut solids.iter().map(refit::band).collect::<Vec<_>>());
    let fill = median(&mut fits.iter().map(refit::Fit::fill).collect::<Vec<_>>());
    if !solids.is_empty() && fill > 0.4 && need > 1.25 * typical {
        (fits, model) = run(need);
    }

    let ground_fit = ground.as_ref().map(|g| ground_sigma(g, &s, &model, floor));
    let seat = ground_fit.as_ref().map_or(0., |g| g.seat);
    let mut out: Vec<(refit::Fit, sigma::Params)> = fits
        .into_par_iter()
        .map(|f| {
            let p = sigma::params(&f, &model, seat, &cx);
            (f, p)
        })
        .collect();
    out.sort_by_key(|(_, p)| std::cmp::Reverse(p.points));

    let mut explained = vec![false; s.p.len()];
    for (f, _) in &out {
        for i in near(&f.solid, 3. * f.solid.s) {
            if !explained[i] && f.solid.distance(xy(&s.p[i]), s.p[i][2]) < 3. * f.solid.s {
                explained[i] = true;
            }
        }
    }
    let open = above.iter().filter(|i| !explained[**i]).count();
    let on_ground =
        ground.as_ref().map_or(0, |g| s.p.iter().filter(|p| (p[2] - g.at(xy(p))).abs() <= cut).count());
    emit::block(&emit::Report {
        frame: &frame,
        region: &region,
        region_points: kept.len(),
        sample: &s,
        components: parts.len(),
        min_points: cx.min_points,
        noise: &model,
        ground: ground.as_ref().zip(ground_fit.as_ref()),
        fits: &out,
        unexplained: (s.p.len() - on_ground - (above.len() - open)) as f64 / s.p.len().max(1) as f64,
        unexplained_above: open as f64 / above.len().max(1) as f64,
        rejected: crate::cad::reject::summarize(rejected),
    })
}

/// With no sign on up, solids stand on the side of the main level surface that holds more points.
fn upside_down(s: &Sample) -> bool {
    if s.oriented {
        return false;
    }
    let level: Vec<f64> = (0..s.p.len()).filter(|i| s.n[*i][2].abs() > 0.85).map(|i| s.p[i][2]).collect();
    let Some((z, _)) = util::peaks(&level, s.noise.max(s.cell), 1).first().copied() else { return false };
    let gap = 4. * s.noise.max(s.cell);
    let over = s.p.iter().filter(|p| p[2] > z + gap).count();
    let under = s.p.iter().filter(|p| p[2] < z - gap).count();
    under > over
}

fn split(s: &Sample, ids: &[usize]) -> (Vec<Obs>, Vec<Level>) {
    let (mut obs, mut roof) = (vec![], vec![]);
    for &i in ids {
        let (p, n) = (&s.p[i], &s.n[i]);
        if n[2].abs() < 0.6 {
            obs.push(Obs { x: xy(p), n: unit2(xy(n)), z: p[2] });
        } else if n[2].abs() > 0.8 {
            roof.push(Level { x: xy(p), z: p[2] });
        }
    }
    (obs, roof)
}

/// Cap a cylinder with its roof and seat any solid that reaches down to the ground.
fn close(q: &mut Solid, s: &Sample, near: &[usize], ground: Option<&Ground>, cut: f64) {
    if let Body::Cylinder(c) = &q.body {
        let window = (6. * q.s).max(0.15 * (q.z1 - q.z0));
        let inset = (2. * q.s).max(0.15 * c.circle.r);
        let zs: Vec<f64> = near
            .iter()
            .filter(|i| {
                s.n[**i][2].abs() > 0.8
                    && (s.p[**i][2] - q.z1).abs() < window
                    && q.inside(xy(&s.p[**i]), inset)
            })
            .map(|i| s.p[*i][2])
            .collect();
        if let Some(z) = walls::roof_level(&zs, q.s) {
            (q.z1, q.top) = (z, Basis::Surface);
        }
    }
    let Some(g) = ground else { return };
    let c = q.centre();
    let ring = q.footprint();
    let base = mean(ring.iter().map(|p| g.at(util::add2(c, util::sub2(*p, c), 0.7))).chain([g.at(c)]));
    if q.z0 - base < (0.35 * (q.z1 - base)).max(10. * q.s).max(cut + 4. * s.cell) {
        (q.z0, q.base) = (base, Basis::Ground);
    }
}

pub(crate) struct GroundSigma {
    /// Covariance of [height at centre, slope x, slope y].
    pub cov: Vec<f64>,
    pub rms: f64,
    pub points: usize,
    /// One-sigma error of a base seated on the model.
    pub seat: f64,
}

fn ground_sigma(g: &Ground, s: &Sample, model: &noise::Noise, floor: f64) -> GroundSigma {
    let ids = thin(&g.inliers, 40_000);
    let rows: Vec<noise::Row> = ids
        .iter()
        .filter_map(|i| s.raw_of(*i).first())
        .map(|p| {
            let (u, v) = (p[0] - g.centre[0], p[1] - g.centre[1]);
            let r = p[2] - (g.plane[0] * p[0] + g.plane[1] * p[1] + g.plane[2]);
            noise::Row { p: *p, r, j: [1., u, v, 0., 0., 0.], group: 0, uv: [u, v] }
        })
        .collect();
    let o = noise::bin(&rows, 3, 200);
    let n = model.at_least((o.rms * o.rms).max(floor * floor));
    let cov = noise::sandwich(&o, &n).unwrap_or_else(|| {
        let v = g.sigma.max(floor).powi(2);
        vec![v, 0., 0., 0., v / (g.step * g.step), 0., 0., 0., v / (g.step * g.step)]
    });
    // Under a footprint the ground is interpolated across a hole.
    let seat = (n.corr + 0.25 * n.white).sqrt().max(0.5 * g.sigma).max(floor);
    let points = g.inliers.iter().map(|i| s.raw_of(*i).len()).sum();
    GroundSigma { cov, rms: rms(rows.iter().map(|r| r.r)), points, seat }
}

/// Indices dealt round-robin, so that static work shares each get some of the largest parts.
fn spread(n: usize) -> Vec<usize> {
    const WAYS: usize = 8;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|i| (i % WAYS, *i));
    order
}
