//! Edge models of the contract's primitives.
mod cuboid;
mod round;

use super::{Axis, EdgeKind, EdgeLayout, EdgeModel, EdgeParam, EdgeSample, EdgeView, Shape, Unit};
use crate::error::Result;
use crate::geom::{norm, sub, V2, V3};

/// Which edges of a primitive to fit.
#[derive(Clone, Debug, Default)]
pub struct ModelOptions {
    /// Whether the lower end stands on the ground. Default: true for upright bodies.
    pub seated: Option<bool>,
    /// Whether to fit the edges where a seated body meets the ground. Default true.
    pub base_edges: Option<bool>,
    /// Whether the far side of a cylinder's rim is a clean silhouette. Default true;
    /// turn off for domed roofs and rails.
    pub far_rim: Option<bool>,
    /// +1 when the body is brighter than its surroundings in every view, -1 darker.
    pub polarity: i8,
    /// Share of a cylinder's length, from `from`, whose silhouette is sampled.
    pub wall: Option<V2>,
    /// Which ends of a cylinder show a rim, `[from, to]`.
    pub ends: Option<[bool; 2]>,
    /// Let a cylinder's axis lean about its middle.
    pub tilt: bool,
    /// Lowest latitude of a sphere's limb to sample, in degrees.
    pub min_latitude_deg: Option<f64>,
}
crate::json::record!(strict ModelOptions {
    seated: "seated" optional some,
    base_edges: "baseEdges" optional some,
    far_rim: "farRim" optional some,
    polarity: "polarity" optional always,
    wall: "wall" optional some,
    ends: "ends" optional some,
    tilt: "tilt" optional always,
    min_latitude_deg: "minLatitudeDeg" optional some,
});

impl ModelOptions {
    fn validate(&self) -> Result<()> {
        if !(-1..=1).contains(&self.polarity) {
            return Err("model.polarity must be -1, 0 or 1".into());
        }
        if self.wall.is_some_and(|[a, b]| !(a >= 0.0 && b <= 1.0 && a < b)) {
            return Err("model.wall must be an increasing range within [0, 1]".into());
        }
        if self.min_latitude_deg.is_some_and(|l| !(-90.0..90.0).contains(&l)) {
            return Err("model.minLatitudeDeg must lie in [-90, 90)".into());
        }
        Ok(())
    }

    fn base_edges(&self) -> bool {
        self.base_edges.unwrap_or(true)
    }
}

/// How one parameter may move.
#[derive(Clone, Debug, Default)]
pub struct Hold {
    pub prior_sigma: Option<f64>,
    pub fixed: Option<bool>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}
crate::json::record!(strict Hold {
    prior_sigma: "priorSigma" optional some,
    fixed: "fixed" optional some,
    min: "min" optional some,
    max: "max" optional some,
});

pub trait ShapeModel: EdgeModel {
    /// The primitive at `values`.
    fn shape_at(&self, values: &[f64]) -> Shape;
    fn params_mut(&mut self) -> &mut [EdgeParam];
    /// A value parameter `i` must stay above for the shape to remain valid.
    fn floor(&self, _i: usize) -> Option<f64> {
        None
    }
}

/// Builds the edge model of a seed shape.
pub fn model_for(shape: &Shape, opt: &ModelOptions) -> Result<Box<dyn ShapeModel>> {
    shape.validate()?;
    opt.validate()?;
    match *shape {
        Shape::Box { center, size, quat } => Ok(Box::new(cuboid::Cuboid::new(center, size, quat, opt)?)),
        Shape::Cylinder { from, to, radius, inner } => {
            Ok(Box::new(round::Cylinder::new(from, to, radius, inner, opt)))
        }
        Shape::Sphere { center, radius } => Ok(Box::new(round::Sphere::new(center, radius, opt))),
        Shape::Cone { .. } => {
            Err("cones can occlude but cannot be fitted; use box, cylinder or sphere".into())
        }
    }
}

/// Applies named holds. Giving a prior to a parameter held by default frees it.
pub fn apply_hold(model: &mut dyn ShapeModel, name: &str, hold: &Hold) -> Result<()> {
    let params = model.params();
    let Some(i) = params.iter().position(|p| p.name == name) else {
        let known: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
        return Err(format!("unknown parameter `{name:.40}`; this shape has {}", known.join(", ")).into());
    };
    if let (Some(floor), Some(min)) = (model.floor(i), hold.min) {
        if min <= floor {
            return Err(format!("min of {name} must exceed {floor}").into());
        }
    }
    let p = &mut model.params_mut()[i];
    if hold.prior_sigma.is_some() {
        p.prior_sigma = hold.prior_sigma;
        p.fixed = false;
    }
    p.fixed = hold.fixed.unwrap_or(p.fixed);
    p.min = hold.min.or(p.min);
    p.max = hold.max.or(p.max);
    Ok(())
}

fn meters(name: &str, value: f64, axis: Option<Axis>) -> EdgeParam {
    EdgeParam::new(name, value, Unit::Meters, axis)
}

/// A dimension, kept positive.
fn extent(name: &str, value: f64, axis: Option<Axis>) -> EdgeParam {
    EdgeParam { min: Some(0.05 * value), ..meters(name, value, axis) }
}

fn base(value: f64, axis: Option<Axis>, seated: bool) -> EdgeParam {
    EdgeParam { fixed: seated, ..meters("base", value, axis) }
}

/// Sample count for an edge `length_px` long: one every 6 px, between 6 and 48.
fn samples_for(length_px: f64) -> usize {
    (length_px / 6.0).round().clamp(6.0, 48.0) as usize
}

type Curve<G> = Box<dyn Fn(&G, f64) -> (V3, V3) + Send + Sync>;

struct CurveEdge<G> {
    group: i32,
    kind: EdgeKind,
    polarity: i8,
    affects: Vec<usize>,
    t: Vec<f64>,
    at: Curve<G>,
}

struct Spec {
    group: i32,
    kind: EdgeKind,
    count: usize,
    /// Share of the edge trimmed at each end, keeping samples off junctions.
    trim: f64,
    polarity: i8,
    affects: Vec<usize>,
}

struct Layout<G, F> {
    geometry: F,
    edges: Vec<CurveEdge<G>>,
}

impl<G, F> Layout<G, F> {
    fn new(geometry: F) -> Self {
        Layout { geometry, edges: Vec::new() }
    }

    fn edge(&mut self, s: Spec, at: impl Fn(&G, f64) -> (V3, V3) + Send + Sync + 'static) {
        let t = (0..s.count)
            .map(|k| {
                if s.count == 1 {
                    0.5
                } else {
                    s.trim + (1.0 - 2.0 * s.trim) * k as f64 / (s.count - 1) as f64
                }
            })
            .collect();
        self.edges.push(CurveEdge {
            group: s.group,
            kind: s.kind,
            polarity: s.polarity,
            affects: s.affects,
            t,
            at: Box::new(at),
        });
    }
}

impl<G, F: Fn(&[f64]) -> G + Send + Sync> EdgeLayout for Layout<G, F> {
    fn evaluate(&self, params: &[f64], out: &mut Vec<EdgeSample>) {
        let g = (self.geometry)(params);
        out.clear();
        for e in &self.edges {
            out.extend(e.t.iter().map(|&t| {
                let (point, tangent) = (e.at)(&g, t);
                EdgeSample { point, tangent, group: e.group, kind: e.kind, polarity: e.polarity }
            }));
        }
    }

    fn affects(&self, group: i32) -> Option<&[usize]> {
        Some(self.edges.iter().find(|e| e.group == group).map_or(&[], |e| &e.affects))
    }
}

fn gsd(view: &EdgeView, p: &V3) -> f64 {
    (norm(&sub(p, &view.camera.center)) / view.lens.focal()).max(1e-9)
}
