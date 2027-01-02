//! What a metric measurement is about: its quantity class and the landmarks it reads.
use crate::problem::Compiled;
use crate::scene::MeasureSpec;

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
pub(super) enum Axes {
    All,
    Plan,
    Vertical,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shape {
    /// Between two landmarks.
    Span {
        a: usize,
        b: usize,
        axes: Axes,
    },
    /// Of one landmark against the frame or the datum.
    Place {
        a: usize,
        axes: Axes,
    },
    Circle(usize),
    Cylinder(usize),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Subject {
    pub quantity: Quantity,
    pub shape: Shape,
    /// Distinguishes x from y of one landmark.
    axis: usize,
}

impl Subject {
    /// `None` for angles and for measurements the fit cannot resolve.
    pub fn of(c: &Compiled, m: &MeasureSpec) -> Option<Self> {
        let a = c.ref_index.get(&m.a).copied();
        let b = m.b.as_ref().and_then(|b| c.ref_index.get(b).copied());
        let (quantity, shape) = match m.kind.as_str() {
            "diameter" => {
                let shape = match c.circles.iter().position(|x| x.name == m.a) {
                    Some(i) => Shape::Circle(i),
                    None => Shape::Cylinder(c.cylinders.iter().position(|x| x.name == m.a)?),
                };
                (Quantity::Diameter, shape)
            }
            "z" | "height" if m.b.is_none() => {
                let q = if c.abs_z { Quantity::PositionV } else { Quantity::Height };
                (q, Shape::Place { a: a?, axes: Axes::Vertical })
            }
            "x" | "y" => (Quantity::PositionH, Shape::Place { a: a?, axes: Axes::Plan }),
            "distance" | "length" => (Quantity::Length, Shape::Span { a: a?, b: b?, axes: Axes::All }),
            "plan" => (Quantity::Length, Shape::Span { a: a?, b: b?, axes: Axes::Plan }),
            "rise" | "height" => (Quantity::Rise, Shape::Span { a: a?, b: b?, axes: Axes::Vertical }),
            _ => return None,
        };
        Some(Self { quantity, shape, axis: usize::from(m.kind == "y") })
    }

    /// Landmarks whose error this subject carries. The shared datum is left out.
    pub fn landmarks(&self, c: &Compiled) -> Vec<usize> {
        match self.shape {
            Shape::Span { a, b, .. } => vec![a, b],
            Shape::Place { a, .. } => vec![a],
            Shape::Circle(i) => vec![c.circles[i].r],
            Shape::Cylinder(i) => c.cylinders[i].axis_point.into_iter().collect(),
        }
    }

    /// Identity of the measured thing, ignoring direction and projection.
    pub fn key(&self) -> (u8, usize, usize) {
        match self.shape {
            Shape::Span { a, b, .. } => (0, a.min(b), a.max(b)),
            Shape::Place { a, .. } => (1, a, self.axis),
            Shape::Circle(i) => (2, i, i),
            Shape::Cylinder(i) => (3, i, i),
        }
    }

    /// Why the solved frame cannot express this subject.
    pub fn unsupported(&self, c: &Compiled) -> Option<&'static str> {
        let (Shape::Span { axes, .. } | Shape::Place { axes, .. }) = self.shape else { return None };
        if self.quantity == Quantity::PositionH {
            let mut held: Vec<usize> = c.controls.iter().filter(|k| k.xy.is_some()).map(|k| k.r).collect();
            held.sort_unstable();
            held.dedup();
            if held.len() < 2 {
                return Some("x and y need two or more control points to fix the frame");
            }
        }
        (axes != Axes::All && !c.has_up()).then_some("nothing in the scene fixes the vertical")
    }
}
