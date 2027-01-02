//! Common measures: positions, planes, distances, plumb lines, priors, bounds and edges.
use super::factor::{Measure, Measured, Node};
use super::state::State;
use crate::geom::{add, cross, dist2, dot, norm, sub, unit, V2, V3};
use std::sync::Arc;

fn with_offset(nodes: Vec<Node>, offset: Option<usize>) -> Vec<Node> {
    nodes.into_iter().chain(offset.map(Node::Var)).collect()
}

fn shifted(s: &State, p: usize, offset: Option<usize>) -> V3 {
    match offset.and_then(|o| s.vars.get(o)) {
        Some(v) if v.value.len() == 3 => add(&s.points[p], &[v.value[0], v.value[1], v.value[2]], 1.),
        _ => s.points[p],
    }
}

/// Position of a point along the first `axes` world axes, plus a shared offset when given.
pub fn position(p: usize, at: V3, axes: usize, offset: Option<usize>) -> Arc<dyn Measure> {
    let axes = axes.min(3);
    Measured::shared(with_offset(vec![Node::Point(p)], offset), axes, move |s, r| {
        let x = shifted(s, p, offset);
        (0..axes).for_each(|k| r[k] = x[k] - at[k]);
        true
    })
}

/// Signed distance of a point from a plane.
pub fn on_plane(p: usize, origin: V3, normal: V3, offset: Option<usize>) -> Arc<dyn Measure> {
    Measured::shared(with_offset(vec![Node::Point(p)], offset), 1, move |s, r| {
        r[0] = dot(&normal, &sub(&shifted(s, p, offset), &origin));
        true
    })
}

/// Distance between two points.
pub fn distance(a: usize, b: usize, length: f64) -> Arc<dyn Measure> {
    Measured::shared(vec![Node::Point(a), Node::Point(b)], 1, move |s, r| {
        r[0] = norm(&sub(&s.points[a], &s.points[b])) - length;
        true
    })
}

/// Tilt of the line from `bottom` to `top` away from `up`, in radians along two axes.
pub fn plumb(bottom: usize, top: usize, up: V3) -> Arc<dyn Measure> {
    let up = unit(&up);
    let seed = if up[0].abs() < 0.9 { [1., 0., 0.] } else { [0., 1., 0.] };
    let e1 = unit(&add(&seed, &up, -dot(&seed, &up)));
    let e2 = cross(&up, &e1);
    Measured::shared(vec![Node::Point(bottom), Node::Point(top)], 2, move |s, r| {
        let v = sub(&s.points[top], &s.points[bottom]);
        let len = norm(&v);
        if len <= 0. {
            return false;
        }
        let (a, b) = (dot(&v, &e1) / len, dot(&v, &e2) / len);
        let flat = a.hypot(b);
        let tilt = flat.atan2(dot(&v, &up) / len);
        let k = if flat > 1e-12 { tilt / flat } else { 1. };
        r[0] = a * k;
        r[1] = b * k;
        true
    })
}

/// Distance of a variable from `mean`.
pub fn var_prior(v: usize, mean: Vec<f64>) -> Arc<dyn Measure> {
    Measured::shared(vec![Node::Var(v)], mean.len(), move |s, r| {
        let value = &s.vars[v].value;
        if value.len() != mean.len() {
            return false;
        }
        r.iter_mut().zip(value.iter().zip(&mean)).for_each(|(r, (x, m))| *r = x - m);
        true
    })
}

/// Offset of one lens term from where it started.
pub fn lens_prior(group: usize, term: usize) -> Arc<dyn Measure> {
    Measured::shared(vec![Node::Lens(group)], 1, move |s, r| {
        r[0] = s.groups[group].offset[term];
        true
    })
}

/// How far a one-dimensional measure leaves `[min, max]`; zero inside.
pub fn bounded(inner: Arc<dyn Measure>, min: Option<f64>, max: Option<f64>) -> Arc<dyn Measure> {
    Measured::shared(inner.nodes().to_vec(), 1, move |s, r| {
        let mut v = [0.];
        if inner.dim() != 1 || !inner.residual(s, &mut v) {
            return false;
        }
        r[0] = match (min, max) {
            (Some(lo), _) if v[0] < lo => v[0] - lo,
            (_, Some(hi)) if v[0] > hi => v[0] - hi,
            _ => 0.,
        };
        true
    })
}

/// Distance in pixels of `px` from the image of the line through `a` and `b`.
pub fn edge(cam: usize, a: usize, b: usize, px: V2) -> Arc<dyn Measure> {
    Measured::shared(vec![Node::Camera(cam), Node::Point(a), Node::Point(b)], 1, move |s, r| {
        let (Some(p), Some(q)) = (s.project(cam, &s.points[a]), s.project(cam, &s.points[b])) else {
            return false;
        };
        let len = dist2(&p, &q);
        if len < 1e-9 {
            return false;
        }
        r[0] = ((q[0] - p[0]) * (px[1] - p[1]) - (q[1] - p[1]) * (px[0] - p[0])) / len;
        true
    })
}

/// A cylinder whose axis runs through points `a` and `b` and whose radius is variable `radius`.
/// The residual is how far, in pixels, the ray through `px` passes outside its surface.
pub fn silhouette(cam: usize, a: usize, b: usize, radius: usize, px: V2) -> Arc<dyn Measure> {
    let nodes = vec![Node::Camera(cam), Node::Point(a), Node::Point(b), Node::Var(radius)];
    Measured::shared(nodes, 1, move |s, r| {
        let (Some(d), Some(&rad)) = (s.ray(cam, &px), s.vars[radius].value.first()) else { return false };
        let o = s.cameras[cam].center;
        let axis = sub(&s.points[b], &s.points[a]);
        let n = cross(&d, &axis);
        if norm(&n) <= 1e-12 * norm(&axis) {
            return false;
        }
        let n = unit(&n);
        let w = sub(&s.points[a], &o);
        let gap = dot(&w, &n).abs();
        let u = unit(&axis);
        let across = add(&d, &u, -dot(&d, &u));
        let depth = dot(&add(&w, &u, -dot(&w, &u)), &across) / dot(&across, &across);
        if depth <= 0. {
            return false;
        }
        let lens = s.camera_lens(cam);
        r[0] = (gap - rad) / depth * (lens.fx * lens.fy).sqrt();
        true
    })
}
