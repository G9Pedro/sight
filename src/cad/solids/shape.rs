//! Solids as the detector holds them, in the local gravity frame.
use super::fit2d::{Circle, Obs, Rect};
use super::util::{add2, dist, from_frame, heading, perp, to_frame};
use crate::geom::V2;

/// How one boundary of a solid was placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    /// Fitted to points on that surface.
    Surface,
    /// Where the points of an adjoining wall end.
    WallEnd,
    /// Where the points of the roof end.
    RoofEdge,
    /// Where the points of the surface end in height.
    Extent,
    /// The ground model under the footprint.
    Ground,
    /// The hidden part of a cylinder, continued from the seen arc.
    Arc,
}

impl Basis {
    pub fn observed(self) -> bool {
        self == Basis::Surface
    }
    pub fn name(self) -> &'static str {
        match self {
            Basis::Surface => "surface",
            Basis::WallEnd => "wall-end",
            Basis::RoofEdge => "roof-edge",
            Basis::Extent => "extent",
            Basis::Ground => "ground",
            Basis::Arc => "arc-continuation",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Alternative {
    pub kind: &'static str,
    /// Nats by which the chosen shape beats this one.
    pub margin: f64,
}

#[derive(Clone, Debug)]
pub struct Cylinder {
    pub circle: Circle,
    /// Start and length of the seen arc, radians counterclockwise.
    pub arc: (f64, f64),
    /// Scatter of the radius between height slices, as a sigma of their mean.
    pub slice_sigma: f64,
}

#[derive(Clone, Debug)]
pub struct Block {
    pub rect: Rect,
    /// Sides in the order -x, +x, -y, +y of the rectangle's frame.
    pub sides: [Basis; 4],
}

#[derive(Clone, Debug)]
pub enum Body {
    Cylinder(Cylinder),
    Box(Block),
    Panel(Block),
}

#[derive(Clone, Debug)]
pub struct Solid {
    pub body: Body,
    pub z0: f64,
    pub z1: f64,
    /// Lowest and highest supporting points.
    pub seen: (f64, f64),
    pub base: Basis,
    pub top: Basis,
    /// Surface thickness at object scale.
    pub s: f64,
    pub support: Vec<Obs>,
    pub alternatives: Vec<Alternative>,
}

pub fn side_at(r: &Rect, f: usize) -> f64 {
    if f % 2 == 0 {
        r.lo[f / 2]
    } else {
        r.hi[f / 2]
    }
}

pub fn set_side(r: &mut Rect, f: usize, v: f64) {
    if f % 2 == 0 {
        r.lo[f / 2] = v;
    } else {
        r.hi[f / 2] = v;
    }
}

pub fn side_normal(r: &Rect, f: usize) -> V2 {
    let u = heading(r.theta);
    let a = if f < 2 { u } else { perp(u) };
    if f % 2 == 0 {
        [-a[0], -a[1]]
    } else {
        a
    }
}

pub fn rect_centre(r: &Rect) -> V2 {
    from_frame([0.5 * (r.lo[0] + r.hi[0]), 0.5 * (r.lo[1] + r.hi[1])], r.theta)
}

pub fn rect_size(r: &Rect) -> V2 {
    [r.hi[0] - r.lo[0], r.hi[1] - r.lo[1]]
}

pub fn rect_corners(r: &Rect) -> [V2; 4] {
    [[r.lo[0], r.lo[1]], [r.hi[0], r.lo[1]], [r.hi[0], r.hi[1]], [r.lo[0], r.hi[1]]]
        .map(|p| from_frame(p, r.theta))
}

pub fn side_centre(r: &Rect, f: usize) -> V2 {
    let mut q = [0.5 * (r.lo[0] + r.hi[0]), 0.5 * (r.lo[1] + r.hi[1])];
    q[f / 2] = side_at(r, f);
    from_frame(q, r.theta)
}

impl Solid {
    pub fn kind(&self) -> &'static str {
        match self.body {
            Body::Cylinder(_) => "cylinder",
            Body::Box(_) => "box",
            Body::Panel(_) => "panel",
        }
    }
    pub fn centre(&self) -> V2 {
        match &self.body {
            Body::Cylinder(c) => c.circle.c,
            Body::Box(b) | Body::Panel(b) => rect_centre(&b.rect),
        }
    }
    /// Signed plan distance, positive outside.
    pub fn plan(&self, p: V2) -> f64 {
        match &self.body {
            Body::Cylinder(c) => c.circle.res(p),
            Body::Box(b) | Body::Panel(b) => b.rect.res(p),
        }
    }
    /// Distance to the surface of the solid.
    pub fn distance(&self, p: V2, z: f64) -> f64 {
        let d = self.plan(p);
        let dz = (z - self.z1).max(self.z0 - z);
        if dz > 0. {
            d.max(0.).hypot(dz)
        } else {
            d.max(z - self.z1).abs()
        }
    }
    pub fn reach(&self) -> f64 {
        match &self.body {
            Body::Cylinder(c) => c.circle.r,
            Body::Box(b) | Body::Panel(b) => {
                let s = rect_size(&b.rect);
                0.5 * s[0].hypot(s[1])
            }
        }
    }
    pub fn footprint(&self) -> Vec<V2> {
        match &self.body {
            Body::Cylinder(c) => (0..16)
                .map(|i| add2(c.circle.c, heading(i as f64 * std::f64::consts::TAU / 16.), c.circle.r))
                .collect(),
            Body::Box(b) | Body::Panel(b) => rect_corners(&b.rect).to_vec(),
        }
    }
    /// Whether a point lies inside the footprint, `inset` away from its edge.
    pub fn inside(&self, p: V2, inset: f64) -> bool {
        match &self.body {
            Body::Cylinder(c) => dist(p, c.circle.c) < c.circle.r - inset,
            Body::Box(b) | Body::Panel(b) => {
                let q = to_frame(p, b.rect.theta);
                (0..2).all(|k| q[k] > b.rect.lo[k] + inset && q[k] < b.rect.hi[k] - inset)
            }
        }
    }
}
