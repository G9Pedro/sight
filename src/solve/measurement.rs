//! Resolve scene names once. A measurement and its differential share the
//! same coordinates, datum, units and parameter layout.
use super::{arc_widening, cross, dot, norm, Fit, Func, MeasureSpec, R, RAD, V3};
use crate::Error;

#[derive(Clone, Copy)]
pub(super) enum Quantity {
    Coordinate { index: usize, origin: Option<usize> },
    Diameter { radius: usize, widening: f64 },
    Length { a: usize, b: usize, planar: bool },
    Angle { a: usize, b: usize, c: usize, planar: bool },
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SubjectKind {
    Size,
    Place,
    Angle,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct Subject {
    pub points: Vec<usize>,
    pub cylinder: Option<usize>,
    pub kind: SubjectKind,
}

fn direction(p: &[f64], a: usize, b: usize, planar: bool) -> V3 {
    [p[a] - p[b], p[a + 1] - p[b + 1], if planar { 0. } else { p[a + 2] - p[b + 2] }]
}

fn length(v: V3, planar: bool) -> f64 {
    if planar {
        v[0].hypot(v[1])
    } else {
        norm(&v)
    }
}

impl Quantity {
    fn resolve(fit: &Fit, m: &MeasureSpec) -> R<Self> {
        let scene = &fit.c;
        let base = fit.prob.xo;
        let point = |name: &str| {
            scene.ref_index.get(name).map(|i| base + 3 * i).ok_or_else(|| {
                Error::InvalidInput(format!("measure {}: no point or circle named \"{name}\"", m.label()))
            })
        };
        let endpoint = |name: &Option<String>, what: &str| {
            point(name.as_deref().ok_or_else(|| {
                Error::InvalidInput(format!("measure {}: \"{}\" needs {what}", m.label(), m.kind))
            })?)
        };
        match m.kind.as_str() {
            "diameter" => {
                if let Some(i) = scene.circles.iter().position(|x| x.name == m.a) {
                    let circle = &scene.circles[i];
                    let widening = if circle.diameter.is_none() {
                        arc_widening(circle.rims.iter().map(|r| r.arc).fold(0., f64::max))
                    } else {
                        1.
                    };
                    return Ok(Self::Diameter { radius: fit.prob.ro + i, widening });
                }
                if let Some(i) = scene.cylinders.iter().position(|x| x.name == m.a) {
                    return Ok(Self::Diameter { radius: fit.prob.cyl_rad_idx[i], widening: 1. });
                }
                Err(Error::InvalidInput(format!(
                    "measure {}: no circle or cylinder named \"{}\"",
                    m.label(),
                    m.a
                )))
            }
            "z" | "height" if m.b.is_none() => Ok(Self::Coordinate {
                index: point(&m.a)? + 2,
                origin: (!scene.abs_z).then(|| base + 3 * scene.datum_ref + 2),
            }),
            "x" | "y" => {
                Ok(Self::Coordinate { index: point(&m.a)? + usize::from(m.kind == "y"), origin: None })
            }
            "distance" | "length" | "plan" => {
                Ok(Self::Length { a: point(&m.a)?, b: endpoint(&m.b, "b")?, planar: m.kind == "plan" })
            }
            "rise" | "height" => {
                Ok(Self::Coordinate { origin: Some(point(&m.a)? + 2), index: endpoint(&m.b, "b")? + 2 })
            }
            "angle" | "angle3d" => Ok(Self::Angle {
                a: point(&m.a)?,
                b: endpoint(&m.b, "b")?,
                c: endpoint(&m.c, "c (the angle is at b)")?,
                planar: m.kind == "angle",
            }),
            k => Err(Error::InvalidInput(format!(
                "measure kind \"{k}\": use distance, plan, rise, z, x, y, diameter, angle or angle3d"
            ))),
        }
    }

    fn evaluate(self, p: &[f64]) -> f64 {
        match self {
            Self::Coordinate { index, origin } => p[index] - origin.map_or(0., |i| p[i]),
            Self::Diameter { radius, .. } => 2. * p[radius],
            Self::Length { a, b, planar } => length(direction(p, a, b, planar), planar),
            Self::Angle { a, b, c, planar } => {
                let u = direction(p, a, b, planar);
                let v = direction(p, c, b, planar);
                let product = length(u, planar) * length(v, planar);
                if product <= 0. || !product.is_finite() {
                    return f64::NAN;
                }
                (dot(&u, &v) / product).clamp(-1., 1.).acos() * RAD
            }
        }
    }

    fn gradient(self, p: &[f64]) -> R<Vec<f64>> {
        let mut g = vec![0.; p.len()];
        match self {
            Self::Coordinate { index, origin } => {
                g[index] = 1.;
                if let Some(i) = origin {
                    g[i] -= 1.;
                }
            }
            Self::Diameter { radius, .. } => g[radius] = 2.,
            Self::Length { a, b, planar } => {
                let d = self.evaluate(p);
                if !d.is_finite() || d <= 1e-12 {
                    return Err(Error::Geometry(
                        "undefined length derivative at coincident endpoints".into(),
                    ));
                }
                for (k, component) in direction(p, a, b, planar).into_iter().enumerate() {
                    g[a + k] = component / d;
                    g[b + k] = -g[a + k];
                }
            }
            Self::Angle { a, b, c, planar } => {
                let u = direction(p, a, b, planar);
                let v = direction(p, c, b, planar);
                let (lu, lv) = (length(u, planar), length(v, planar));
                let axis = cross(&u, &v);
                let area = norm(&axis);
                if !(lu > 1e-12 && lv > 1e-12 && area.is_finite() && area > 1e-12 * lu * lv) {
                    return Err(Error::Geometry(
                        "undefined angle derivative at coincident or collinear points".into(),
                    ));
                }
                // Differentiating about the unit normal avoids division by
                // sqrt(1 - cos² θ) after rounding near parallel rays.
                let normal = axis.map(|x| x / area);
                let du = cross(&u, &normal);
                let dv = cross(&normal, &v);
                for k in 0..3 {
                    g[a + k] = RAD * du[k] / (lu * lu);
                    g[c + k] = RAD * dv[k] / (lv * lv);
                    g[b + k] = -g[a + k] - g[c + k];
                }
            }
        }
        Ok(g)
    }
}

impl Fit {
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn resolved_measure(&self, m: &MeasureSpec) -> R<Quantity> {
        Quantity::resolve(self, m)
    }

    pub fn measure_fn<'a>(&'a self, m: &MeasureSpec) -> R<(Func<'a>, &'static str, f64)> {
        let q = Quantity::resolve(self, m)?;
        let unit = if matches!(q, Quantity::Angle { .. }) { "deg" } else { "m" };
        let widening = if let Quantity::Diameter { widening, .. } = q { widening } else { 1. };
        Ok((Box::new(move |p| q.evaluate(p)), unit, widening))
    }

    /// The points and outlines a measurement reads.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn measurement_subject(&self, measure: &MeasureSpec) -> R<Subject> {
        let point = |k: usize| (k - self.prob.xo) / 3;
        let points = |list: Vec<usize>, kind| Subject { points: list, cylinder: None, kind };
        Ok(match Quantity::resolve(self, measure)? {
            Quantity::Coordinate { index, origin } => match (origin, &measure.b) {
                (Some(o), Some(_)) => points(vec![point(o), point(index)], SubjectKind::Size),
                (Some(o), None) => {
                    let mut list = vec![point(index)];
                    if point(o) != point(index) {
                        list.push(point(o));
                    }
                    let kind = if measure.kind == "height" { SubjectKind::Size } else { SubjectKind::Place };
                    points(list, kind)
                }
                (None, _) => {
                    let kind = if measure.kind == "height" { SubjectKind::Size } else { SubjectKind::Place };
                    points(vec![point(index)], kind)
                }
            },
            Quantity::Length { a, b, .. } => points(vec![point(a), point(b)], SubjectKind::Size),
            Quantity::Angle { a, b, c, .. } => points(vec![point(a), point(b), point(c)], SubjectKind::Angle),
            Quantity::Diameter { radius, .. } => {
                match self.c.circles.iter().position(|x| x.name == measure.a) {
                    Some(i) => points(vec![self.c.circles[i].r], SubjectKind::Size),
                    None => Subject {
                        points: vec![],
                        cylinder: self.prob.cyl_rad_idx.iter().position(|&k| k == radius),
                        kind: SubjectKind::Size,
                    },
                }
            }
        })
    }

    /// Exact differential for every named measurement in the scene contract.
    pub fn measurement_gradient(&self, measure: &MeasureSpec) -> R<Vec<f64>> {
        Quantity::resolve(self, measure)?.gradient(&self.p)
    }
}

#[cfg(test)]
mod tests {
    use super::Quantity;

    #[test]
    fn derivatives_agree_with_independent_central_differences() {
        let mut p = [2.1, 0.35, -0.9, 0.1, -1.6, 0.4, -0.75, 1.9, 3.3];
        for q in [
            Quantity::Angle { a: 0, b: 3, c: 6, planar: true },
            Quantity::Angle { a: 0, b: 3, c: 6, planar: false },
            Quantity::Length { a: 0, b: 3, planar: true },
            Quantity::Length { a: 0, b: 3, planar: false },
            Quantity::Coordinate { index: 0, origin: None },
            Quantity::Coordinate { index: 2, origin: Some(5) },
            Quantity::Coordinate { index: 2, origin: Some(2) },
            Quantity::Diameter { radius: 3, widening: 2. },
        ] {
            for (i, exact) in q.gradient(&p).unwrap().into_iter().enumerate() {
                let saved = p[i];
                p[i] = saved + 1e-6;
                let above = q.evaluate(&p);
                p[i] = saved - 1e-6;
                let below = q.evaluate(&p);
                p[i] = saved;
                let numeric = (above - below) / 2e-6;
                assert!((exact - numeric).abs() < 1e-7, "column {i}: {exact} vs {numeric}");
            }
        }
    }

    #[test]
    fn degenerate_angles_cannot_claim_zero_uncertainty() {
        let q = Quantity::Angle { a: 0, b: 3, c: 6, planar: false };
        assert!(q.gradient(&[1., 0., 0., 0., 0., 0., -1., 0., 0.]).is_err());
        assert!(q.gradient(&[0.; 9]).is_err());
        assert!(q.evaluate(&[0.; 9]).is_nan());
    }
}
