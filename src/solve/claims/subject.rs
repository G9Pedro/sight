//! What a metric measurement is about, read from the quantity the solver
//! resolved. A new kind of resolved quantity must be classified here.
use super::span::Row;
use crate::problem::Compiled;
use crate::scene::MeasureSpec;
use crate::solve::measurement::Quantity as Resolved;
use crate::solve::Fit;

/// Quantity classes scored separately. Names follow the geometry contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Quantity {
    Length,
    Rise,
    Height,
    Diameter,
    PositionH,
    PositionV,
}

impl Quantity {
    pub fn name(self) -> &'static str {
        match self {
            Self::Length => "length",
            Self::Rise => "rise",
            Self::Height => "height",
            Self::Diameter => "diameter",
            Self::PositionH => "position-h",
            Self::PositionV => "position-v",
        }
    }

    pub fn absolute(self) -> bool {
        matches!(self, Self::PositionH | Self::PositionV)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// Between two landmarks.
    Span { a: usize, b: usize },
    /// One axis of one landmark against the frame or the datum.
    Place { a: usize, axis: usize },
    /// A radius parameter.
    Radius(usize),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Subject {
    pub quantity: Quantity,
    shape: Shape,
    needs_up: bool,
}

pub(super) enum Classified {
    Metric(Subject),
    Angle,
    /// A metric quantity with no class to score it in.
    Unknown,
}

/// Landmark and axis of a parameter, when it is a landmark coordinate.
pub(super) fn coordinate(fit: &Fit, k: usize) -> Option<(usize, usize)> {
    let i = k.checked_sub(fit.prob.xo)?;
    (i < 3 * fit.c.n()).then_some((i / 3, i % 3))
}

impl Subject {
    pub fn of(fit: &Fit, m: &MeasureSpec) -> Classified {
        let Ok(resolved) = fit.resolved_measure(m) else { return Classified::Unknown };
        let found = match resolved {
            Resolved::Angle { a: _, b: _, c: _, planar: _ } => return Classified::Angle,
            Resolved::Diameter { radius, widening: _ } => {
                Some(Self { quantity: Quantity::Diameter, shape: Shape::Radius(radius), needs_up: false })
            }
            Resolved::Length { a, b, planar } => match (coordinate(fit, a), coordinate(fit, b)) {
                (Some((a, 0)), Some((b, 0))) => {
                    Some(Self { quantity: Quantity::Length, shape: Shape::Span { a, b }, needs_up: planar })
                }
                _ => None,
            },
            Resolved::Coordinate { index, origin } => Self::along(fit, m, index, origin),
        };
        found.map_or(Classified::Unknown, Classified::Metric)
    }

    pub fn metric(fit: &Fit, m: &MeasureSpec) -> Option<Self> {
        match Self::of(fit, m) {
            Classified::Metric(s) => Some(s),
            Classified::Angle | Classified::Unknown => None,
        }
    }

    fn along(fit: &Fit, m: &MeasureSpec, index: usize, origin: Option<usize>) -> Option<Self> {
        let (a, axis) = coordinate(fit, index)?;
        let place = Shape::Place { a, axis };
        let named = |n: Option<&String>| n.and_then(|n| fit.c.ref_index.get(n)).copied();
        let (quantity, shape) = match (axis, origin.map(|o| coordinate(fit, o))) {
            (0 | 1, None) => (Quantity::PositionH, place),
            (2, None) => (Quantity::PositionV, place),
            (2, Some(Some((o, 2)))) if named(Some(&m.a)) == Some(o) && named(m.b.as_ref()) == Some(a) => {
                (Quantity::Rise, Shape::Span { a: o, b: a })
            }
            (2, Some(Some((o, 2)))) if o == fit.c.datum_ref && named(Some(&m.a)) == Some(a) => {
                (Quantity::Height, place)
            }
            _ => return None,
        };
        Some(Self { quantity, shape, needs_up: true })
    }

    /// Parameters that identify what this subject reads. The shared datum is left out.
    pub fn landmarks(&self, fit: &Fit) -> Vec<usize> {
        let at = |r: usize| fit.prob.xo + 3 * r;
        match self.shape {
            Shape::Span { a, b } => vec![at(a), at(b)],
            Shape::Place { a, .. } => vec![at(a)],
            Shape::Radius(k) => {
                let center = match k.checked_sub(fit.prob.ro).and_then(|i| fit.c.circles.get(i)) {
                    Some(circle) => Some(at(circle.r)),
                    None => fit.prob.cyl_rad_idx.iter().position(|&i| i == k).map(|i| fit.prob.cyl_xy_idx[i]),
                };
                std::iter::once(k).chain(center).collect()
            }
        }
    }

    /// Orthonormal directions in which the two ends of a length can move
    /// apart. Empty for subjects that read a single direction.
    pub fn axes(&self, fit: &Fit) -> Vec<Row> {
        let half = std::f64::consts::FRAC_1_SQRT_2;
        match self.shape {
            Shape::Span { a, b } if self.quantity == Quantity::Length => (0..3)
                .map(|k| {
                    let at = |r: usize| fit.prob.xo + 3 * r + k;
                    let (lo, hi) = (at(a.min(b)), at(a.max(b)));
                    vec![(lo, half), (hi, -half)]
                })
                .collect(),
            _ => vec![],
        }
    }

    /// Identity of the measured thing, ignoring direction and projection.
    pub fn key(&self) -> (u8, usize, usize) {
        match self.shape {
            Shape::Span { a, b } => (0, a.min(b), a.max(b)),
            Shape::Place { a, axis } => (1, a, axis),
            Shape::Radius(k) => (2, k, k),
        }
    }

    /// Why the solved frame cannot express this subject.
    pub fn unsupported(&self, c: &Compiled) -> Option<&'static str> {
        if self.quantity == Quantity::PositionH {
            let mut held: Vec<usize> = c.controls.iter().filter(|k| k.xy.is_some()).map(|k| k.r).collect();
            held.sort_unstable();
            held.dedup();
            if held.len() < 2 {
                return Some("x and y need two or more control points to fix the frame");
            }
        }
        (self.needs_up && !c.has_up()).then_some("nothing in the scene fixes the vertical")
    }
}
