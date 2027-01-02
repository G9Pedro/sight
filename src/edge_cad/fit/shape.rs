//! Contract shapes and ray tests against them.
use super::camera::{axes_of, valid_quat, Quat};
use super::math::{dist, scale, Frame};
use crate::error::Result;
use crate::geom::{add, dot, norm, sub, V2, V3};
use crate::json::{check_keys, field, object, optional, Decode, Encode, Value};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Box { center: V3, size: V3, quat: Quat },
    Cylinder { from: V3, to: V3, radius: f64, inner: Option<f64> },
    Cone { from: V3, to: V3, radii: V2, inner: Option<V2> },
    Sphere { center: V3, radius: f64 },
}

pub const IDENTITY: Quat = [0.0, 0.0, 0.0, 1.0];

impl Decode for Shape {
    fn decode(v: &Value) -> crate::json::Result<Self> {
        let m = object(v)?;
        let kind: String = field(m, "type")?;
        let shape = match kind.as_str() {
            "box" => {
                check_keys(m, &["type", "center", "size", "quat"])?;
                let quat: Option<Quat> = optional(m, "quat")?;
                Shape::Box {
                    center: field(m, "center")?,
                    size: field(m, "size")?,
                    quat: quat.unwrap_or(IDENTITY),
                }
            }
            "cylinder" => {
                check_keys(m, &["type", "from", "to", "radius", "inner"])?;
                Shape::Cylinder {
                    from: field(m, "from")?,
                    to: field(m, "to")?,
                    radius: field(m, "radius")?,
                    inner: optional(m, "inner")?,
                }
            }
            "cone" => {
                check_keys(m, &["type", "from", "to", "radii", "inner"])?;
                Shape::Cone {
                    from: field(m, "from")?,
                    to: field(m, "to")?,
                    radii: field(m, "radii")?,
                    inner: optional(m, "inner")?,
                }
            }
            "sphere" => {
                check_keys(m, &["type", "center", "radius"])?;
                Shape::Sphere { center: field(m, "center")?, radius: field(m, "radius")? }
            }
            other => {
                return Err(
                    format!("unsupported shape `{other:.40}`; use box, cylinder, cone or sphere").into()
                )
            }
        };
        shape.validate().map_err(|e| e.to_string())?;
        Ok(shape)
    }
}

impl Encode for Shape {
    fn encode(&self) -> Value {
        let mut v = match *self {
            Shape::Box { center, size, quat } => {
                crate::json!({"type": "box", "center": center, "size": size, "quat": quat})
            }
            Shape::Cylinder { from, to, radius, .. } => {
                crate::json!({"type": "cylinder", "from": from, "to": to, "radius": radius})
            }
            Shape::Cone { from, to, radii, .. } => {
                crate::json!({"type": "cone", "from": from, "to": to, "radii": radii})
            }
            Shape::Sphere { center, radius } => {
                crate::json!({"type": "sphere", "center": center, "radius": radius})
            }
        };
        match *self {
            Shape::Cylinder { inner: Some(r), .. } => v["inner"] = r.encode(),
            Shape::Cone { inner: Some(r), .. } => v["inner"] = r.encode(),
            _ => {}
        }
        v
    }
}

fn positive(v: f64) -> bool {
    v > 0.0 && v.is_finite()
}

fn finite(p: &V3) -> bool {
    p.iter().all(|v| v.is_finite())
}

impl Shape {
    pub fn validate(&self) -> Result<()> {
        let ok = match *self {
            Shape::Box { center, size, quat } => {
                finite(&center) && size.into_iter().all(positive) && valid_quat(&quat)
            }
            Shape::Cylinder { from, to, radius, inner } => {
                finite(&from)
                    && finite(&to)
                    && dist(&from, &to) > 0.0
                    && positive(radius)
                    && inner.is_none_or(|r| r >= 0.0 && r < radius)
            }
            Shape::Cone { from, to, radii, inner } => {
                finite(&from)
                    && finite(&to)
                    && dist(&from, &to) > 0.0
                    && radii.iter().all(|r| *r >= 0.0 && r.is_finite())
                    && radii[0] + radii[1] > 0.0
                    && inner.is_none_or(|i| {
                        i.iter().all(|r| *r >= 0.0 && r.is_finite()) && (i[0] < radii[0] || i[1] < radii[1])
                    })
            }
            Shape::Sphere { center, radius } => finite(&center) && positive(radius),
        };
        if ok {
            Ok(())
        } else {
            Err("shape needs finite coordinates, positive dimensions and a unit quaternion".into())
        }
    }

    /// Center and radius of a bounding sphere.
    pub fn bounds(&self) -> (V3, f64) {
        match *self {
            Shape::Box { center, size, .. } => (center, 0.5 * norm(&size)),
            Shape::Cylinder { from, to, radius, .. } => {
                (add(&from, &sub(&to, &from), 0.5), (0.5 * dist(&from, &to)).hypot(radius))
            }
            Shape::Cone { from, to, radii, .. } => {
                (add(&from, &sub(&to, &from), 0.5), (0.5 * dist(&from, &to)).hypot(radii[0].max(radii[1])))
            }
            Shape::Sphere { center, radius } => (center, radius),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Body {
    Box {
        half: V3,
    },
    /// Capped frustum along local z from 0 to `len`.
    Frustum {
        len: f64,
        r: V2,
        inner: V2,
    },
    Sphere {
        r: f64,
    },
}

/// Where a ray enters a solid.
#[derive(Clone, Copy, Debug)]
pub(super) struct Entry {
    pub t: f64,
    /// Face index within the solid.
    #[cfg(test)]
    pub face: usize,
}

/// A shape prepared for ray tests.
#[derive(Clone, Copy, Debug)]
pub(super) struct Solid {
    pub frame: Frame,
    pub body: Body,
    center: V3,
    radius: f64,
}

/// Interval of a ray inside a region, with the face that opened it.
#[derive(Clone, Copy)]
struct Span {
    lo: f64,
    hi: f64,
    face: usize,
}

impl Span {
    fn clip(&mut self, lo: f64, hi: f64, face: usize) -> bool {
        if lo > self.lo {
            self.lo = lo;
            self.face = face;
        }
        self.hi = self.hi.min(hi);
        self.lo <= self.hi
    }

    fn slab(&mut self, p: f64, d: f64, lo: f64, hi: f64, face: usize) -> bool {
        if d.abs() < 1e-300 {
            return p >= lo && p <= hi;
        }
        let (a, b) = ((lo - p) / d, (hi - p) / d);
        if a < b {
            self.clip(a, b, face)
        } else {
            self.clip(b, a, face + 1)
        }
    }

    /// Clips to the inside of the cone of radius `r0 + k z`, within the slab already applied.
    fn cone(&mut self, r0: f64, k: f64, p: V3, d: V3, face: usize) -> bool {
        let r = r0 + k * p[2];
        let a = d[0] * d[0] + d[1] * d[1] - k * k * d[2] * d[2];
        let b = p[0] * d[0] + p[1] * d[1] - r * k * d[2];
        let c = p[0] * p[0] + p[1] * p[1] - r * r;
        let inside = |t: f64| (a * t + 2.0 * b) * t + c <= 0.0;
        let scale = d[0] * d[0] + d[1] * d[1] + k * k * d[2] * d[2];
        if a.abs() <= 1e-12 * scale.max(1e-300) {
            if b.abs() < 1e-300 {
                return c <= 0.0;
            }
            let t = -c / (2.0 * b);
            return if b > 0.0 {
                self.clip(f64::NEG_INFINITY, t, face)
            } else {
                self.clip(t, f64::INFINITY, face)
            };
        }
        let disc = b * b - a * c;
        if disc < 0.0 {
            return a < 0.0;
        }
        // Numerically stable roots.
        let q = -(b + disc.sqrt().copysign(b));
        let (t0, t1) = if q == 0.0 { (0.0, 0.0) } else { (q / a, c / q) };
        let (t0, t1) = (t0.min(t1), t0.max(t1));
        if a > 0.0 {
            return self.clip(t0, t1, face);
        }
        // Steeper than the cone: the inside lies outside the roots. Within the
        // slab of one nappe at most one side applies.
        if self.hi <= t0 || (self.lo < t0 && inside(self.lo)) {
            self.clip(f64::NEG_INFINITY, t0, face)
        } else {
            self.clip(t1, f64::INFINITY, face)
        }
    }
}

impl Solid {
    pub(super) fn new(shape: &Shape) -> Solid {
        let (center, radius) = shape.bounds();
        let frustum = |from: V3, to: V3, r: V2, inner: V2| {
            (Frame::along(from, &sub(&to, &from)), Body::Frustum { len: dist(&from, &to), r, inner })
        };
        let (frame, body) = match *shape {
            Shape::Box { center, size, quat } => {
                let [u, v, w] = axes_of(&quat);
                (Frame { origin: center, u, v, w }, Body::Box { half: scale(&size, 0.5) })
            }
            Shape::Cylinder { from, to, radius, inner } => {
                frustum(from, to, [radius; 2], [inner.unwrap_or(0.0); 2])
            }
            Shape::Cone { from, to, radii, inner } => frustum(from, to, radii, inner.unwrap_or([0.0; 2])),
            Shape::Sphere { center, radius } => {
                (Frame::along(center, &[0.0, 0.0, 1.0]), Body::Sphere { r: radius })
            }
        };
        Solid { frame, body, center, radius }
    }

    /// First point of the solid along unit `dir` before `limit`; `t` is 0 from inside.
    pub(super) fn trace(&self, o: &V3, dir: &V3, limit: f64) -> Option<Entry> {
        let rel = sub(&self.center, o);
        let along = dot(&rel, dir);
        let r2 = self.radius * self.radius;
        if along + self.radius < 0.0
            || along - self.radius > limit
            || dot(&rel, &rel) - along * along > r2 * (1.0 + 1e-9)
        {
            return None;
        }
        let p = self.frame.local(o);
        let d = self.frame.local_dir(dir);
        let mut s = Span { lo: 0.0, hi: f64::INFINITY, face: 0 };
        match self.body {
            Body::Box { half } => {
                for k in 0..3 {
                    if !s.slab(p[k], d[k], -half[k], half[k], 2 * k) {
                        return None;
                    }
                }
            }
            Body::Sphere { r } => {
                let b = dot(&p, &d);
                let disc = b * b - (dot(&p, &p) - r * r);
                if disc < 0.0 {
                    return None;
                }
                let root = disc.sqrt();
                if !s.clip(-b - root, -b + root, 0) {
                    return None;
                }
            }
            Body::Frustum { len, r, inner } => {
                if !s.slab(p[2], d[2], 0.0, len, 0) || s.lo > limit {
                    return None;
                }
                if !s.cone(r[0], (r[1] - r[0]) / len, p, d, 2) {
                    return None;
                }
                if inner[0] > 0.0 || inner[1] > 0.0 {
                    let mut hole = s;
                    if hole.cone(inner[0], (inner[1] - inner[0]) / len, p, d, 3) && hole.lo <= s.lo {
                        if hole.hi >= s.hi {
                            return None;
                        }
                        s.lo = hole.hi;
                        s.face = 3;
                    }
                }
            }
        }
        (s.lo <= limit).then_some(Entry {
            t: s.lo,
            #[cfg(test)]
            face: s.face,
        })
    }
}

/// Neighbouring shapes that may hide the target.
#[derive(Default)]
pub(super) struct Occluders(Vec<Solid>);

impl Occluders {
    pub(super) fn new(shapes: &[Shape]) -> Occluders {
        Occluders(shapes.iter().map(Solid::new).collect())
    }

    /// True when an occluder crosses the segment, ignoring its last `slack` metres.
    pub(super) fn hides(&self, eye: &V3, point: &V3, slack: f64) -> bool {
        if self.0.is_empty() {
            return false;
        }
        let d = sub(point, eye);
        let len = norm(&d);
        let limit = len - slack.max(0.0);
        if !(limit > 0.0 && limit.is_finite()) {
            return false;
        }
        let dir = scale(&d, 1.0 / len);
        self.0.iter().any(|s| s.trace(eye, &dir, limit).is_some_and(|e| e.t < limit))
    }
}
