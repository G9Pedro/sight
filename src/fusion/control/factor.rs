//! What each control item measures under a transform, and how uncertain that is.
use super::math::*;
use super::observe::{mean_dir, Located, Sighting};
use crate::geom::{add, cross, dot, norm, sub, M3, V2, V3};

const EARTH_RADIUS_M: f64 = 6_371_000.;
/// Apparent dip over geometric dip under standard refraction.
const REFRACTION: f64 = 0.92;

#[derive(Clone, Debug)]
pub(super) enum Seen {
    At { point: Located, dir: V3, range: f64 },
    Rays(Vec<Sighting>),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Edge {
    /// Normal of the plane through both rays, in the solve frame.
    pub normal: V3,
    pub span: f64,
    pub sigma_rad: f64,
    pub origin: V3,
    pub ends: [Sighting; 2],
}

#[derive(Clone, Debug)]
pub(super) enum Factor {
    Point { seen: Seen, at: V3, cov: M3, plan_only: bool },
    Plane { samples: Vec<Located>, origin: V3, normal: V3, sigma: f64, polygon: Vec<V2> },
    Bar { a: Located, b: Located, length: f64, sigma: f64 },
    Plumb { bottom: Located, top: Located, sigma: f64 },
    Edges { edges: Vec<Edge>, sigma: f64 },
    Horizon { rays: Vec<Sighting>, level_z: f64, sigma: f64 },
}

/// Covariance of a block's residuals.
#[derive(Clone, Debug)]
pub(super) enum Noise {
    /// Row-major n x n.
    Dense(Vec<f64>),
    /// Independent variances plus one error shared by every row, given as its loading per row.
    Shared { var: Vec<f64>, common: Vec<f64> },
}

/// measured - expected, in the rows' own units.
#[derive(Clone, Debug)]
pub(super) struct Block {
    pub r: Vec<f64>,
    pub j: Vec<Row>,
    pub noise: Noise,
    pub residual_m: f64,
}

/// Where the transform is perturbed and how large the evidence is.
#[derive(Clone, Copy, Debug)]
pub(super) struct Frame {
    pub pivot: V3,
    pub extent: f64,
    /// Middle of the evidence in the solve frame.
    pub focus: V3,
}

impl Factor {
    pub fn located(&self) -> Vec<Located> {
        match self {
            Factor::Point { seen: Seen::At { point, .. }, .. } => vec![*point],
            Factor::Plane { samples, .. } => samples.clone(),
            Factor::Bar { a, b, .. } => vec![*a, *b],
            Factor::Plumb { bottom, top, .. } => vec![*bottom, *top],
            _ => vec![],
        }
    }

    /// Site points at which placement error is judged.
    pub fn probes(&self, t: &Similarity) -> Vec<V3> {
        match self {
            Factor::Point { seen: Seen::Rays(_), at, plan_only: false, .. } => vec![*at],
            _ => self.located().iter().map(|p| t.apply(&p.at)).collect(),
        }
    }

    pub fn evaluate(&self, t: &Similarity, f: &Frame) -> Option<Block> {
        let block = match self {
            Factor::Point { seen, at, cov, plan_only } => point(seen, at, cov, *plan_only, t, f),
            Factor::Plane { samples, origin, normal, sigma, .. } => {
                Some(plane(samples, origin, normal, *sigma, t, f))
            }
            Factor::Bar { a, b, length, sigma } => bar(a, b, *length, *sigma, t, f),
            Factor::Plumb { bottom, top, sigma } => plumb(bottom, top, *sigma, t, f),
            Factor::Edges { edges, sigma } => Some(self::edges(edges, *sigma, t, f)),
            Factor::Horizon { rays, level_z, sigma } => Some(horizon(rays, *level_z, *sigma, t, f)),
        }?;
        block.r.iter().all(|v| v.is_finite()).then_some(block)
    }
}

fn across(axes: &[V3], x: &V3, d: &V3, cov: &M3, f: &Frame) -> Block {
    let r: Vec<f64> = axes.iter().map(|a| dot(a, d)).collect();
    let residual_m = if r.len() == 1 { r[0] } else { r.iter().map(|v| v * v).sum::<f64>().sqrt() };
    Block {
        j: axes.iter().map(|a| point_row(a, x, &f.pivot)).collect(),
        noise: Noise::Dense(sandwich(axes, cov)),
        r,
        residual_m,
    }
}

fn point(seen: &Seen, at: &V3, cov: &M3, plan_only: bool, t: &Similarity, f: &Frame) -> Option<Block> {
    const AXES: [V3; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    match seen {
        Seen::At { point, .. } => {
            let x = t.apply(&point.at);
            let total = add3(&t.covariance(&point.cov), cov);
            let axes = if plan_only { &AXES[..2] } else { &AXES[..] };
            Some(across(axes, &x, &sub(&x, at), &total, f))
        }
        Seen::Rays(rays) => {
            let dir = t.direction(&mean_dir(rays));
            let target = if plan_only { on_vertical(rays, t, at)? } else { *at };
            let (x, var) = nearest_on_rays(rays, t, &target)?;
            let total = add3(&diag3([var; 3]), cov);
            let d = sub(&x, &target);
            if plan_only {
                let h = dir[0].hypot(dir[1]);
                if h < 0.25 {
                    return None;
                }
                Some(across(&[[-dir[1] / h, dir[0] / h, 0.]], &x, &d, &total, f))
            } else {
                Some(across(&tangents(&dir), &x, &d, &total, f))
            }
        }
    }
}

/// Mean of the points on the rays nearest `target`, and the variance across them.
fn nearest_on_rays(rays: &[Sighting], t: &Similarity, target: &V3) -> Option<(V3, f64)> {
    let (mut x, mut info) = ([0.; 3], 0.);
    for s in rays {
        let (o, d) = (t.apply(&s.origin), t.direction(&s.dir));
        let depth = dot(&sub(target, &o), &d);
        if depth <= 0. {
            return None;
        }
        x = add(&x, &add(&o, &d, depth), 1. / rays.len() as f64);
        info += 1. / (s.sigma_rad * depth).powi(2);
    }
    Some((x, 1. / info))
}

/// Height at which the rays pass the vertical through `at`.
pub(super) fn on_vertical(rays: &[Sighting], t: &Similarity, at: &V3) -> Option<V3> {
    let (mut z, mut w) = (0., 0.);
    for s in rays {
        let (o, d) = (t.apply(&s.origin), t.direction(&s.dir));
        let hh = d[0] * d[0] + d[1] * d[1];
        if hh < 1e-6 {
            continue;
        }
        let k = ((at[0] - o[0]) * d[0] + (at[1] - o[1]) * d[1]) / hh;
        if k > 0. {
            z += hh * (o[2] + k * d[2]);
            w += hh;
        }
    }
    (w > 0.).then(|| [at[0], at[1], z / w])
}

fn combined(r: &[f64], lever: &[f64]) -> f64 {
    if r.len() == 1 {
        r[0] * lever[0]
    } else {
        rms(r.iter().zip(lever).map(|(a, b)| a * b))
    }
}

fn plane(samples: &[Located], origin: &V3, normal: &V3, sigma: f64, t: &Similarity, f: &Frame) -> Block {
    let mut b = Block { r: vec![], j: vec![], noise: Noise::Dense(vec![]), residual_m: 0. };
    let mut var = Vec::with_capacity(samples.len());
    for s in samples {
        let x = t.apply(&s.at);
        b.r.push(dot(normal, &sub(&x, origin)));
        b.j.push(point_row(normal, &x, &f.pivot));
        var.push(sigma * sigma + var_along(&s.cov, &mtv3(&t.rot, normal)) * t.scale * t.scale);
    }
    b.residual_m = if b.r.len() == 1 { b.r[0] } else { rms(b.r.iter().copied()) };
    b.noise = Noise::Shared { var, common: vec![] };
    b
}

fn difference_row(axis: &V3, a: &V3, b: &V3, f: &Frame) -> Row {
    let mut row = point_row(axis, a, &f.pivot);
    axpy(&mut row, &point_row(axis, b, &f.pivot), -1.);
    row
}

fn bar(a: &Located, b: &Located, length: f64, sigma: f64, t: &Similarity, f: &Frame) -> Option<Block> {
    let (xa, xb) = (t.apply(&a.at), t.apply(&b.at));
    let d = sub(&xa, &xb);
    let len = norm(&d);
    let u = direction(&d)?;
    let var = sigma * sigma + var_along(&t.covariance(&add3(&a.cov, &b.cov)), &u);
    let r = len - length;
    Some(Block {
        r: vec![r],
        j: vec![difference_row(&u, &xa, &xb, f)],
        noise: Noise::Dense(vec![var]),
        residual_m: r,
    })
}

/// A vertical says nothing about heading or scale. Without this, the noise in its tilt would seem to
/// fix heading.
fn tilt_only(row: Row) -> Row {
    [0., 0., 0., row[3], row[4], 0., 0.]
}

fn plumb(bottom: &Located, top: &Located, sigma: f64, t: &Similarity, f: &Frame) -> Option<Block> {
    let (xa, xb) = (t.apply(&bottom.at), t.apply(&top.at));
    let v = sub(&xb, &xa);
    let len = norm(&v);
    let d = direction(&v)?;
    // Tilt along east and north, growing monotonically up to pi.
    let flat = d[0].hypot(d[1]);
    let tilt = flat.atan2(d[2]);
    let r = if flat > 1e-12 { vec![d[0] / flat * tilt, d[1] / flat * tilt] } else { vec![tilt, 0.] };
    let axes: [V3; 2] = [[1., 0., 0.], [0., 1., 0.]].map(|e| scale(&add(&e, &d, -dot(&e, &d)), 1. / len));
    let mut cov = sandwich(&axes, &t.covariance(&add3(&bottom.cov, &top.cov)));
    cov[0] += sigma * sigma;
    cov[3] += sigma * sigma;
    Some(Block {
        r,
        j: axes.iter().map(|a| tilt_only(difference_row(a, &xb, &xa, f))).collect(),
        noise: Noise::Dense(cov),
        residual_m: tilt * len,
    })
}

fn edges(edges: &[Edge], sigma: f64, t: &Similarity, f: &Frame) -> Block {
    let (mut r, mut j, mut var, mut lever, mut common) = (vec![], vec![], vec![], vec![], vec![]);
    // One lean of the edge shows in every frame; its sign follows the side it is seen from.
    let first = edges[0].normal;
    for e in edges {
        let n = t.direction(&e.normal);
        let c = n[2].clamp(-0.999_999, 0.999_999);
        r.push(c.asin());
        let k = 1. / (1. - c * c).sqrt();
        j.push(tilt_only(direction_row(&UP, &n).map(|v| v * k)));
        var.push(e.sigma_rad * e.sigma_rad);
        common.push(if dot(&e.normal, &first) < 0. { -sigma } else { sigma });
        lever.push(e.span * dist(&e.origin, &f.focus) * t.scale);
    }
    Block { residual_m: combined(&r, &lever), r, j, noise: Noise::Shared { var, common } }
}

pub(super) fn horizon_miss(s: &Sighting, level_z: f64, t: &Similarity) -> f64 {
    let from_center = sub(&t.apply(&s.origin), &[0., 0., level_z - EARTH_RADIUS_M]);
    let radius = norm(&from_center);
    let elevation = (dot(&t.direction(&s.dir), &from_center) / radius).clamp(-1., 1.).asin();
    // A soft floor keeps the slope of the dip finite at sea level.
    let h = radius - EARTH_RADIUS_M;
    let height = 0.5 * (h + (h * h + 1.).sqrt());
    elevation + REFRACTION * (2. * height / EARTH_RADIUS_M).sqrt()
}

fn horizon(rays: &[Sighting], level_z: f64, sigma: f64, t: &Similarity, f: &Frame) -> Block {
    let (mut r, mut j, mut var) = (vec![], vec![], vec![]);
    // The dip depends on camera height, so difference the whole miss.
    let moved: Vec<(Similarity, f64)> = (0..DOF)
        .map(|k| {
            let h = if k < 3 { 1e-4 * f.extent } else { 1e-6 };
            let mut d = [0.; DOF];
            d[k] = h;
            (t.perturbed(&f.pivot, &d), h)
        })
        .collect();
    for s in rays {
        let m = horizon_miss(s, level_z, t);
        r.push(m);
        let mut row: Row = std::array::from_fn(|k| (horizon_miss(s, level_z, &moved[k].0) - m) / moved[k].1);
        // The horizon looks the same whichever way the solve is turned.
        row[5] = 0.;
        j.push(row);
        var.push(s.sigma_rad * s.sigma_rad);
    }
    let lever = vec![f.extent; r.len()];
    let common = vec![sigma; r.len()];
    Block { residual_m: combined(&r, &lever), r, j, noise: Noise::Shared { var, common } }
}

pub(super) fn edge_of(bottom: &Sighting, top: &Sighting) -> Option<Edge> {
    let normal = direction(&cross(&bottom.dir, &top.dir))?;
    let span = angle(&bottom.dir, &top.dir);
    let len = (top.px[0] - bottom.px[0]).hypot(top.px[1] - bottom.px[1]);
    Some(Edge {
        normal,
        span,
        sigma_rad: bottom.sigma_px.hypot(top.sigma_px) / len,
        origin: bottom.origin,
        ends: [*bottom, *top],
    })
}
