//! Lens terms as offsets shared by a group of lenses.
use crate::fusion::control::Lens;
use crate::geom::{V2, V3};

pub const LENS_TERMS: usize = 7;

/// A term of a lens that the graph may adjust.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LensTerm {
    /// Logarithm of the focal length. `fy` keeps its ratio to `fx`.
    Focal,
    /// Principal point, as a share of the longer image side.
    Cx,
    Cy,
    /// Radial distortion, as the shift it causes at the image corner over the corner's radius.
    K1,
    K2,
    /// Tangential distortion in the same unit.
    P1,
    P2,
}

impl LensTerm {
    pub const ALL: [LensTerm; LENS_TERMS] =
        [LensTerm::Focal, LensTerm::Cx, LensTerm::Cy, LensTerm::K1, LensTerm::K2, LensTerm::P1, LensTerm::P2];

    pub fn name(self) -> &'static str {
        match self {
            LensTerm::Focal => "f",
            LensTerm::Cx => "cx",
            LensTerm::Cy => "cy",
            LensTerm::K1 => "k1",
            LensTerm::K2 => "k2",
            LensTerm::P1 => "p1",
            LensTerm::P2 => "p2",
        }
    }

    /// Largest change from the starting lens that the graph accepts.
    fn bound(self) -> f64 {
        match self {
            LensTerm::Focal => 0.7,
            LensTerm::Cx | LensTerm::Cy => 0.25,
            LensTerm::K1 | LensTerm::K2 => 0.5,
            LensTerm::P1 | LensTerm::P2 => 0.05,
        }
    }
}

/// Reads a model such as `f+cx+cy+k1` or `fixed`. `None` when a term is unknown.
pub fn parse_terms(model: &str) -> Option<[bool; LENS_TERMS]> {
    let mut free = [false; LENS_TERMS];
    if model.trim() == "fixed" {
        return Some(free);
    }
    for part in model.split('+').map(str::trim) {
        match part {
            "p" => free[5..7].fill(true),
            "c" => free[1..3].fill(true),
            _ => free[LensTerm::ALL.iter().position(|t| t.name() == part)?] = true,
        }
    }
    Some(free)
}

pub fn terms_name(free: &[bool; LENS_TERMS]) -> String {
    let names: Vec<&str> =
        LensTerm::ALL.iter().zip(free).filter(|(_, f)| **f).map(|(t, _)| t.name()).collect();
    if names.is_empty() {
        "fixed".into()
    } else {
        names.join("+")
    }
}

/// Offsets shared by every lens of a group, measured from where the group started.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensGroup {
    pub free: [bool; LENS_TERMS],
    pub offset: [f64; LENS_TERMS],
    side: f64,
    corner2: f64,
}

impl LensGroup {
    pub fn new(reference: &Lens, free: [bool; LENS_TERMS]) -> LensGroup {
        let (x, y) = (0.5 * reference.width / reference.fx, 0.5 * reference.height / reference.fy);
        LensGroup {
            free,
            offset: [0.; LENS_TERMS],
            side: reference.width.max(reference.height),
            corner2: x * x + y * y,
        }
    }

    pub fn is_fixed(&self) -> bool {
        !self.free.contains(&true)
    }

    fn gain(&self, term: usize) -> f64 {
        match term {
            0 => 1.,
            1 | 2 => self.side,
            4 => 1. / (self.corner2 * self.corner2),
            _ => 1. / self.corner2,
        }
    }

    /// `base` moved by this group's offsets.
    pub fn apply(&self, base: &Lens) -> Lens {
        let d = |i: usize| self.offset[i] * self.gain(i);
        let k = d(0).exp();
        Lens {
            fx: base.fx * k,
            fy: base.fy * k,
            cx: base.cx + d(1),
            cy: base.cy + d(2),
            k: [base.k[0] + d(3), base.k[1] + d(4), base.k[2]],
            p: [base.p[0] + d(5), base.p[1] + d(6)],
            ..*base
        }
    }

    pub(super) fn within_bounds(&self, base: &Lens) -> bool {
        if LensTerm::ALL.iter().zip(self.offset).any(|(t, o)| o.is_nan() || o.abs() > t.bound()) {
            return false;
        }
        if !(self.free[3] || self.free[4]) {
            return true;
        }
        // The mapping must keep growing outward up to the corner, or the image folds over.
        let [k1, k2, k3] = self.apply(base).k;
        (1..=8).all(|i| {
            let r2 = self.corner2 * (i as f64 / 8.).powi(2);
            1. + r2 * (3. * k1 + r2 * (5. * k2 + r2 * 7. * k3)) > 0.05
        })
    }

    /// d(pixel)/d(offset) at camera-frame point `c`, which projects to `px`.
    pub(super) fn jacobian(&self, lens: &Lens, c: &V3, px: &V2) -> [[f64; LENS_TERMS]; 2] {
        let (x, y) = (c[0] / c[2], c[1] / c[2]);
        let r2 = x * x + y * y;
        let (k1, k2) = (r2 / self.corner2, (r2 / self.corner2).powi(2));
        let t = 1. / self.corner2;
        let (fx, fy) = (lens.fx, lens.fy);
        [
            [
                px[0] - lens.cx,
                self.side,
                0.,
                fx * x * k1,
                fx * x * k2,
                fx * t * 2. * x * y,
                fx * t * (r2 + 2. * x * x),
            ],
            [
                px[1] - lens.cy,
                0.,
                self.side,
                fy * y * k1,
                fy * y * k2,
                fy * t * (r2 + 2. * y * y),
                fy * t * 2. * x * y,
            ],
        ]
    }
}
