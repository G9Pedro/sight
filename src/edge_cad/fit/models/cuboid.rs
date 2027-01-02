//! Upright box with yaw: `[x, y, width, length, height, yawRad, base]`.
use super::{base, extent, gsd, meters, samples_for, Layout, ModelOptions, ShapeModel, Spec};
use crate::edge_cad::fit::camera::{axes_of, Quat};
use crate::edge_cad::fit::math::lerp;
use crate::edge_cad::fit::{Axis, EdgeKind, EdgeLayout, EdgeModel, EdgeParam, EdgeView, Shape, Unit};
use crate::error::Result;
use crate::geom::{cross, dot, norm, sub, V3};

/// A wall seen at grazing incidence puts two parallel edges a few pixels apart.
const GRAZING: f64 = 0.2;
const SHALLOW: f64 = 0.08;

pub(super) struct Cuboid {
    params: Vec<EdgeParam>,
    seated: bool,
    base_edges: bool,
    polarity: i8,
}

#[derive(Clone, Copy)]
struct Body {
    c: V3,
    size: V3,
    cos: f64,
    sin: f64,
}

impl Body {
    fn at(p: &[f64]) -> Body {
        let (sin, cos) = p[5].sin_cos();
        Body { c: [p[0], p[1], p[6]], size: [p[2], p[3], p[4]], cos, sin }
    }

    /// World point of a corner given in half-extents about the center.
    fn world(&self, f: V3) -> V3 {
        let (x, y) = (f[0] * self.size[0], f[1] * self.size[1]);
        [
            self.c[0] + self.cos * x - self.sin * y,
            self.c[1] + self.sin * x + self.cos * y,
            self.c[2] + (f[2] + 0.5) * self.size[2],
        ]
    }

    fn local(&self, p: &V3) -> V3 {
        let (dx, dy) = (p[0] - self.c[0], p[1] - self.c[1]);
        [dx * self.cos + dy * self.sin, -dx * self.sin + dy * self.cos, p[2] - self.c[2] - 0.5 * self.size[2]]
    }
}

/// The twelve edges as (start corner, axis), in a fixed order.
fn edges() -> Vec<(V3, usize)> {
    let mut out = Vec::with_capacity(12);
    for a in [-0.5, 0.5] {
        for b in [-0.5, 0.5] {
            out.push(([a, b, -0.5], 2));
        }
    }
    for z in [0.5, -0.5] {
        for a in [-0.5, 0.5] {
            out.push(([a, -0.5, z], 1));
            out.push(([-0.5, a, z], 0));
        }
    }
    out
}

impl Cuboid {
    pub(super) fn new(center: V3, size: V3, quat: Quat, opt: &ModelOptions) -> Result<Cuboid> {
        let [u, _, w] = axes_of(&quat);
        if w[2] < 0.9999 {
            return Err("a fitted box must stand upright, with its local z axis up".into());
        }
        let seated = opt.seated.unwrap_or(true);
        let (h, v) = (Some(Axis::H), Some(Axis::V));
        Ok(Cuboid {
            params: vec![
                meters("x", center[0], h),
                meters("y", center[1], h),
                extent("width", size[0], h),
                extent("length", size[1], h),
                extent("height", size[2], v),
                EdgeParam::new("yawRad", u[1].atan2(u[0]), Unit::Radians, h),
                base(center[2] - 0.5 * size[2], v, seated),
            ],
            seated,
            base_edges: opt.base_edges(),
            polarity: opt.polarity,
        })
    }

    /// Kind of an edge seen from local point `eye`, or `None` when it is not fitted.
    fn classify(&self, g: &Body, eye: V3, a: V3, axis: usize) -> Option<EdgeKind> {
        let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
        let sees = |k: usize| eye[k] * a[k].signum() > 0.5 * g.size[k];
        let grazing =
            |k: usize| k != 2 && sees(k) && (eye[k].abs() - 0.5 * g.size[k]) / eye[0].hypot(eye[1]) < GRAZING;
        let (si, sj) = (sees(i), sees(j));
        if !(si || sj) || grazing(i) || grazing(j) {
            return None;
        }
        // A shallow cap merges its near crease into its far silhouette.
        let shallow = (eye[2].abs() - 0.5 * g.size[2]) / norm(&eye) < SHALLOW;
        if axis != 2 && si && sj && shallow && !(self.seated && a[2] < 0.0) {
            return None;
        }
        if self.seated && axis != 2 && a[2] < 0.0 {
            return self.base_edges.then_some(EdgeKind::Base);
        }
        Some(if si && sj { EdgeKind::Crease } else { EdgeKind::Silhouette })
    }
}

impl EdgeModel for Cuboid {
    fn params(&self) -> &[EdgeParam] {
        &self.params
    }

    fn center(&self, p: &[f64]) -> V3 {
        Body::at(p).world([0.0; 3])
    }

    fn layout(&self, p: &[f64], view: &EdgeView) -> Box<dyn EdgeLayout + '_> {
        let g = Body::at(p);
        let eye = view.camera.center;
        let local = g.local(&eye);
        let mut out = Layout::new(Body::at);
        if (0..3).all(|k| local[k].abs() <= 0.5 * g.size[k]) {
            return Box::new(out);
        }
        let mid = g.world([0.0; 3]);
        for (id, (a, axis)) in edges().into_iter().enumerate() {
            let Some(kind) = self.classify(&g, local, a, axis) else { continue };
            let mut b = a;
            b[axis] = 0.5;
            // Point the tangent so that the inside lies to its left.
            let (wa, wb) = (g.world(a), g.world(b));
            let m = lerp(&wa, &wb, 0.5);
            let (a, b) = if dot(&cross(&sub(&wb, &wa), &sub(&m, &eye)), &sub(&mid, &m)) < 0.0 {
                (b, a)
            } else {
                (a, b)
            };
            let mut affects = vec![0, 1, 2, 3, 5, 6];
            if axis == 2 || a[2] > 0.0 {
                affects.push(4);
            }
            let spec = Spec {
                group: id as i32,
                kind,
                count: samples_for(0.8 * g.size[axis] / gsd(view, &m)),
                trim: 0.1,
                polarity: if kind == EdgeKind::Crease { 0 } else { self.polarity },
                affects,
            };
            out.edge(spec, move |q: &Body, t| {
                let (s, e) = (q.world(a), q.world(b));
                (lerp(&s, &e, t), sub(&e, &s))
            });
        }
        Box::new(out)
    }
}

impl ShapeModel for Cuboid {
    fn shape_at(&self, p: &[f64]) -> Shape {
        let (s, c) = (0.5 * p[5]).sin_cos();
        Shape::Box { center: self.center(p), size: [p[2], p[3], p[4]], quat: [0.0, 0.0, s, c] }
    }

    fn params_mut(&mut self) -> &mut [EdgeParam] {
        &mut self.params
    }
}
