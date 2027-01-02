//! One-sided limits on a length. A bound costs nothing inside its interval and
//! grows quadratically outside it, in units of its stated sigma.
use super::factors::{invalid, Names};
use super::{Circ, Compiled, Cyl, Problem, R};
use crate::geom::{norm, sub};
use crate::linalg::SparseRow;
use crate::scene::factors::BoundSpec;

/// Violation, in sigmas, beyond which a bound and the evidence disagree.
pub const BOUND_CONFLICT_SIGMA: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bounded {
    Length { a: usize, b: usize, planar: bool },
    Rise { a: usize, b: usize },
    Height { a: usize },
    CircleDiameter(usize),
    CylinderDiameter(usize),
}

impl Bounded {
    pub fn points(&self) -> Vec<usize> {
        match *self {
            Self::Length { a, b, .. } | Self::Rise { a, b } => vec![a, b],
            Self::Height { a } => vec![a],
            Self::CircleDiameter(_) | Self::CylinderDiameter(_) => vec![],
        }
    }

    fn signed(&self) -> bool {
        matches!(self, Self::Rise { .. } | Self::Height { .. })
    }
}

#[derive(Clone, Debug)]
pub struct Bound {
    pub name: String,
    pub kind: String,
    pub quantity: Bounded,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub sigma: f64,
    pub source: Option<String>,
}

impl Bound {
    pub(super) fn compile(spec: &BoundSpec, names: &Names, circles: &[Circ], cylinders: &[Cyl]) -> R<Self> {
        let name = spec.label();
        let what = format!("bound \"{name}\"");
        let kind = spec.kind();
        let quantity = resolve(spec, &what, names, circles, cylinders)?;
        if spec.min_m.is_none() && spec.max_m.is_none() {
            return invalid(format!("{what}: give minM, maxM or both"));
        }
        if !(spec.sigma_m > 0.0 && spec.sigma_m.is_finite()) {
            return invalid(format!("{what}: sigmaM must be positive"));
        }
        for limit in [spec.min_m, spec.max_m].into_iter().flatten() {
            if !limit.is_finite() || (limit < 0.0 && !quantity.signed()) {
                return invalid(format!("{what}: {limit} m is not a valid limit for \"{kind}\""));
            }
        }
        if let (Some(lo), Some(hi)) = (spec.min_m, spec.max_m) {
            if lo > hi {
                return invalid(format!("{what}: minM exceeds maxM"));
            }
        }
        Ok(Self {
            name,
            kind: kind.to_owned(),
            quantity,
            min: spec.min_m,
            max: spec.max_m,
            sigma: spec.sigma_m,
            source: spec.source.clone(),
        })
    }

    /// Signed distance outside the interval in metres: negative below, positive above.
    pub fn excess(&self, value: f64) -> f64 {
        match (self.min, self.max) {
            (Some(lo), _) if value < lo => value - lo,
            (_, Some(hi)) if value > hi => value - hi,
            _ => 0.0,
        }
    }

    /// Each stated limit with the sign that makes its slack positive inside.
    fn sides(&self) -> impl Iterator<Item = (f64, f64)> {
        [self.min.map(|lo| (lo, 1.0)), self.max.map(|hi| (hi, -1.0))].into_iter().flatten()
    }
}

fn resolve(spec: &BoundSpec, what: &str, names: &Names, circles: &[Circ], cylinders: &[Cyl]) -> R<Bounded> {
    let kind = spec.kind();
    let point = || (names.point)(&spec.a, what);
    let pair = || -> R<(usize, usize)> {
        let Some(b) = &spec.b else { return invalid(format!("{what}: \"{kind}\" needs b")) };
        let (a, b) = (point()?, (names.point)(b, what)?);
        if a == b {
            return invalid(format!("{what}: needs two different points"));
        }
        Ok((a, b))
    };
    match kind {
        "distance" | "length" | "plan" => {
            let (a, b) = pair()?;
            Ok(Bounded::Length { a, b, planar: kind == "plan" })
        }
        "z" | "height" if spec.b.is_none() => Ok(Bounded::Height { a: point()? }),
        "rise" | "height" => {
            let (a, b) = pair()?;
            Ok(Bounded::Rise { a, b })
        }
        "diameter" => {
            if let Some(i) = circles.iter().position(|c| c.name == spec.a) {
                return Ok(Bounded::CircleDiameter(i));
            }
            match cylinders.iter().position(|c| c.name == spec.a) {
                Some(i) => Ok(Bounded::CylinderDiameter(i)),
                None => invalid(format!("{what}: no circle or cylinder named \"{}\"", spec.a)),
            }
        }
        _ => invalid(format!("{what}: kind \"{kind}\": use distance, plan, rise, height, z or diameter")),
    }
}

/// One limit of one bound, linearized for the optimizer's active set.
pub(crate) struct BoundSide {
    bound: usize,
    limit: f64,
    sign: f64,
    /// Slack in sigmas at the linearization point, positive inside.
    pub row: SparseRow,
}

impl BoundSide {
    pub fn violated(&self, c: &Compiled, prob: &Problem, p: &[f64]) -> bool {
        let value = prob.bounded_value(c, p, c.factors.bounds[self.bound].quantity);
        self.sign * (value - self.limit) < 0.0
    }
}

impl Problem {
    pub fn bounded_value(&self, c: &Compiled, p: &[f64], q: Bounded) -> f64 {
        self.bounded(c, p, q, false).0
    }

    fn bounded(&self, c: &Compiled, p: &[f64], q: Bounded, gradient: bool) -> (f64, Vec<(usize, f64)>) {
        let at = |r: usize| self.xo + 3 * r;
        let difference = |hi: usize, lo: Option<usize>| {
            let value = p[hi] - lo.map_or(0.0, |i| p[i]);
            let mut g = vec![];
            if gradient && lo != Some(hi) {
                g.push((hi, 1.0));
                g.extend(lo.map(|i| (i, -1.0)));
            }
            (value, g)
        };
        let diameter = |i: usize| (2.0 * p[i], if gradient { vec![(i, 2.0)] } else { vec![] });
        match q {
            Bounded::Length { a, b, planar } => {
                let mut d = sub(&self.at(p, a), &self.at(p, b));
                if planar {
                    d[2] = 0.0;
                }
                let len = norm(&d);
                let mut g = vec![];
                if gradient && len > 1e-12 {
                    for (k, dk) in d.iter().enumerate().filter(|(_, dk)| **dk != 0.0) {
                        g.push((at(a) + k, dk / len));
                        g.push((at(b) + k, -dk / len));
                    }
                }
                (len, g)
            }
            Bounded::Rise { a, b } => difference(at(b) + 2, Some(at(a) + 2)),
            Bounded::Height { a } => difference(at(a) + 2, (!c.abs_z).then(|| at(c.datum_ref) + 2)),
            Bounded::CircleDiameter(i) => diameter(self.ro + i),
            Bounded::CylinderDiameter(i) => diameter(self.cyl_rad_idx[i]),
        }
    }

    pub(super) fn bound_residual(&self, c: &Compiled, p: &[f64], b: &Bound) -> f64 {
        b.excess(self.bounded_value(c, p, b.quantity)) / b.sigma
    }

    pub(crate) fn bound_row(&self, c: &Compiled, p: &[f64], b: &Bound) -> (f64, Vec<(usize, f64)>) {
        let (value, mut g) = self.bounded(c, p, b.quantity, true);
        let excess = b.excess(value);
        if excess == 0.0 {
            return (0.0, vec![]);
        }
        g.iter_mut().for_each(|e| e.1 /= b.sigma);
        (excess / b.sigma, g)
    }

    pub(crate) fn bound_sides(&self, c: &Compiled, p: &[f64]) -> Vec<BoundSide> {
        let mut out = vec![];
        for (bound, b) in c.factors.bounds.iter().enumerate() {
            let (value, g) = self.bounded(c, p, b.quantity, true);
            for (limit, sign) in b.sides() {
                let k = sign / b.sigma;
                let entries = g.iter().map(|&(i, d)| (i, d * k)).collect();
                let row = SparseRow { res: (value - limit) * k, weight: 1.0, entries };
                out.push(BoundSide { bound, limit, sign, row });
            }
        }
        out
    }
}
