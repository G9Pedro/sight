//! Multi-view subpixel edge fitting of seeded primitives in native-resolution
//! crops. Semantics and the result shape follow the `EdgeSolver` contract of
//! Elonmap's production pipeline (`lib/produce/core/contract/services.ts`).
//!
//! Conventions: metres, z up, pixel centres at integers, cameras looking along
//! +z with +y down, quaternions `[x, y, z, w]` rotating local axes into world.
mod camera;
mod crop;
mod luma;
mod math;
pub mod models;
mod observe;
mod optimize;
mod probe;
mod report;
mod request;
mod robust;
mod shape;
mod solver;
mod system;
mod uncertainty;

#[cfg(test)]
mod coverage;
#[cfg(test)]
mod synth;
#[cfg(test)]
mod tests;

pub use camera::{Camera, Lens, Projector, Quat};
pub use crop::{CropRect, VideoCrops};
pub use luma::Mask;
pub use luma::{Encoding, Luma};
pub use request::Request;
pub use shape::Shape;
pub use solver::{solve, EdgeOptions};

use crate::geom::{V2, V3};
use crate::json::Map;

/// One calibrated view and the pixels kept around the target.
#[derive(Clone)]
pub struct EdgeView {
    pub id: String,
    pub camera: Camera,
    pub lens: Lens,
    pub image: Luma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    Meters,
    Radians,
    Ratio,
}

/// Axis a parameter's sigma feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    H,
    V,
}

#[derive(Clone, Debug)]
pub struct EdgeParam {
    pub name: String,
    pub value: f64,
    pub unit: Unit,
    /// Prior one-sigma about `value`.
    pub prior_sigma: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub fixed: bool,
    pub axis: Option<Axis>,
}

impl EdgeParam {
    pub fn new(name: &str, value: f64, unit: Unit, axis: Option<Axis>) -> Self {
        Self { name: name.into(), value, unit, prior_sigma: None, min: None, max: None, fixed: false, axis }
    }

    fn clamp(&self, v: f64) -> f64 {
        let v = self.min.map_or(v, |m| v.max(m));
        self.max.map_or(v, |m| v.min(m))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeKind {
    Silhouette,
    Crease,
    /// Where the body meets the ground.
    Base,
    /// Without polarity, either a step or a thin line.
    Marking,
    /// Centerline of a feature too thin to show two edges.
    Ridge,
}

#[derive(Clone, Copy, Debug)]
pub struct EdgeSample {
    pub point: V3,
    pub tangent: V3,
    /// Samples of one group in one view form one edge.
    pub group: i32,
    pub kind: EdgeKind,
    /// +1 brighter inside, -1 darker inside, 0 unknown. Inside lies along
    /// `cross(tangent, view_dir)`. For a ridge, +1 is a bright line.
    pub polarity: i8,
}

/// Fixed sample topology for one linearization.
pub trait EdgeLayout: Send + Sync {
    /// Appends the samples at `params` to an empty `out`. The count and grouping never change.
    fn evaluate(&self, params: &[f64], out: &mut Vec<EdgeSample>);
    /// Indices of the parameters that move `group`, or `None` when unknown.
    fn affects(&self, _group: i32) -> Option<&[usize]> {
        None
    }
}

pub trait EdgeModel: Sync {
    fn params(&self) -> &[EdgeParam];
    fn layout(&self, params: &[f64], view: &EdgeView) -> Box<dyn EdgeLayout + '_>;
    /// A point near the middle, used for the gauge.
    fn center(&self, params: &[f64]) -> V3;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    Weak,
    Failed,
}
crate::json::strings!(Status { Ok: "ok", Weak: "weak", Failed: "failed" });

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SigmaHV {
    pub h: f64,
    pub v: f64,
}
crate::json::record!(write SigmaHV {
    h: "h" field always,
    v: "v" field always,
});

#[derive(Clone, Debug)]
pub struct EdgeSupport {
    pub view: String,
    pub group: i32,
    pub expected: usize,
    pub used: usize,
    pub rms_px: Option<f64>,
}
crate::json::record!(write EdgeSupport {
    view: "view" field always,
    group: "group" field always,
    expected: "expected" field always,
    used: "used" field always,
    rms_px: "rmsPx" optional some,
});

/// The `EdgeSolution` of the contract.
#[derive(Clone, Debug)]
pub struct EdgeSolution {
    pub status: Status,
    pub values: Vec<f64>,
    /// Row-major covariance over every parameter. Fixed ones have zero rows.
    pub cov: Vec<f64>,
    pub sigma_m: SigmaHV,
    pub split_half_m: Option<SigmaHV>,
    pub prior_dominated: Vec<String>,
    pub views: Vec<String>,
    /// Per view, in full-frame pixels: observed = projected + offset.
    pub offsets: Map<String, V2>,
    pub groups: Option<Vec<EdgeSupport>>,
    pub arc_deg: f64,
    pub gsd_m: f64,
    pub rms_px: f64,
    pub support: f64,
    pub reason: Option<String>,
}
crate::json::record!(write EdgeSolution {
    status: "status" field always,
    values: "values" field always,
    cov: "cov" field always,
    sigma_m: "sigmaM" field always,
    split_half_m: "splitHalfM" optional some,
    prior_dominated: "priorDominated" field always,
    views: "views" field always,
    offsets: "offsets" field always,
    groups: "groups" optional some,
    arc_deg: "arcDeg" field always,
    gsd_m: "gsdM" field always,
    rms_px: "rmsPx" field always,
    support: "support" field always,
    reason: "reason" optional some,
});
