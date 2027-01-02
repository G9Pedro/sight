//! Cylinders and spheres.
use super::{base, extent, gsd, meters, samples_for, Layout, ModelOptions, ShapeModel, Spec};
use crate::edge_cad::fit::math::{dist, Frame};
use crate::edge_cad::fit::{Axis, EdgeKind, EdgeLayout, EdgeModel, EdgeParam, EdgeView, Shape, Unit};
use crate::geom::{add, norm, sub, unit, V2, V3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// cos 10 degrees.
const UPRIGHT: f64 = 0.984_807_753;
/// Bodies narrower than this show one ridge instead of two silhouettes.
const THIN_PX: f64 = 6.0;
/// Half-angle of the rim arc sampled, radians.
const RIM_HALF: f64 = 1.2;
/// Below this opening (sine of elevation) the two halves of a rim merge.
const RIM_OPEN: f64 = 0.08;
/// A cap thinner than this cannot keep its near crease apart from its far silhouette.
const SHALLOW_CAP_PX: f64 = 24.0;
const TILT_SIGMA_RAD: f64 = 0.05;

/// First id of each family of edge groups.
const SIDE: i32 = 0;
const TOP_NEAR: i32 = 100;
const TOP_FAR: i32 = 200;
const BASE_NEAR: i32 = 300;
const BASE_FAR: i32 = 400;
const LIMB: i32 = 500;

fn axis_of(d: &V3) -> Option<Axis> {
    if d[2].abs() > UPRIGHT {
        Some(Axis::V)
    } else if d[2].abs() < 0.2 {
        Some(Axis::H)
    } else {
        None
    }
}

/// `[x, y, radius, height, base]` plus two tilt angles when enabled. A plumb
/// cylinder uses world coordinates; any other uses offsets from its seed.
pub(super) struct Cylinder {
    params: Vec<EdgeParam>,
    geom: Geometry,
    inner: Option<f64>,
    seated: bool,
    far_rim: bool,
    wall: V2,
    ends: [bool; 2],
    polarity: i8,
}

#[derive(Clone, Copy)]
struct Geometry {
    frame: Frame,
    len: f64,
    tilt: bool,
}

#[derive(Clone, Copy)]
struct Body {
    f: Frame,
    a: f64,
    b: f64,
    r: f64,
    lo: f64,
    hi: f64,
}

impl Geometry {
    fn at(&self, p: &[f64]) -> Body {
        let mut f = self.frame;
        if self.tilt {
            let pivot = f.world([0.0, 0.0, 0.5 * self.len]);
            let w = unit(&add(&add(&f.w, &f.u, p[5]), &f.v, p[6]));
            f = Frame::with_reference(add(&pivot, &w, -0.5 * self.len), w, &f.u);
        }
        Body { f, a: p[0], b: p[1], r: p[2], lo: p[4], hi: p[4] + p[3] }
    }
}

impl Body {
    fn mid(&self) -> V3 {
        self.f.world([self.a, self.b, 0.5 * (self.lo + self.hi)])
    }

    fn toward(&self, eye: V3) -> f64 {
        (eye[1] - self.b).atan2(eye[0] - self.a)
    }

    fn sample(&self, ang: f64, h: f64, t: V3) -> (V3, V3) {
        let (s, c) = ang.sin_cos();
        (self.f.world([self.a + self.r * c, self.b + self.r * s, h]), self.f.dir(t))
    }
}

type CylLayout<F> = Layout<Body, F>;

/// Splits a long edge into separately judged pieces.
fn pieces<F>(
    out: &mut CylLayout<F>,
    spec: Spec,
    length_px: f64,
    at: impl Fn(&Body, f64) -> (V3, V3) + Send + Sync + Copy + 'static,
) {
    let n = ((length_px / 60.0) as usize).clamp(1, 3);
    for k in 0..n {
        let piece = Spec {
            group: spec.group + k as i32,
            count: samples_for(length_px / n as f64),
            trim: if n > 1 { 0.04 } else { 0.0 },
            affects: spec.affects.clone(),
            ..spec
        };
        out.edge(piece, move |q, t| at(q, (k as f64 + t) / n as f64));
    }
}

struct Seen {
    eye: V3,
    dist: f64,
    gsd: f64,
    scale: f64,
}

impl Cylinder {
    pub(super) fn new(from: V3, to: V3, radius: f64, inner: Option<f64>, opt: &ModelOptions) -> Cylinder {
        let axis = sub(&to, &from);
        let len = norm(&axis);
        let mut frame = Frame::along(from, &axis);
        let upright = frame.w[2] > UPRIGHT;
        let seated = opt.seated.unwrap_or(upright);
        // Absolute coordinates only where the frame is the world's and cannot lean.
        let plumb = frame.w[2] > 1.0 - 1e-12 && !opt.tilt;
        let start = if plumb {
            frame = Frame { origin: [0.0; 3], u: [1.0, 0.0, 0.0], v: [0.0, 1.0, 0.0], w: [0.0, 0.0, 1.0] };
            from
        } else {
            [0.0; 3]
        };
        let (na, nb, nl) = if upright { ("x", "y", "height") } else { ("across1", "across2", "length") };
        let along = axis_of(&frame.w);
        let mut params = vec![
            meters(na, start[0], axis_of(&frame.u)),
            meters(nb, start[1], axis_of(&frame.v)),
            extent("radius", radius, upright.then_some(Axis::H)),
            extent(nl, len, along),
            base(start[2], along, seated),
        ];
        if let Some(inner) = inner.filter(|r| *r > 0.0) {
            // Keep a wall around the bore, or half the seed's wall when that is thinner.
            let floor = inner + (0.01 * inner).min(0.5 * (radius - inner));
            params[2].min = params[2].min.map(|m| m.max(floor));
        }
        if opt.tilt {
            for name in ["tilt1Rad", "tilt2Rad"] {
                let p = EdgeParam::new(name, 0.0, Unit::Radians, None);
                params.push(EdgeParam { prior_sigma: Some(TILT_SIGMA_RAD), ..p });
            }
        }
        let mut ends = opt.ends.unwrap_or([true, true]);
        ends[0] &= !seated || opt.base_edges();
        Cylinder {
            params,
            geom: Geometry { frame, len, tilt: opt.tilt },
            inner,
            seated,
            far_rim: opt.far_rim.unwrap_or(true),
            wall: opt.wall.unwrap_or([0.1, 0.9]),
            ends,
            polarity: opt.polarity,
        }
    }

    fn spec(&self, group: i32, kind: EdgeKind, affects: &[usize]) -> Spec {
        let mut affects = affects.to_vec();
        if self.geom.tilt {
            affects.extend([5, 6]);
        }
        let polarity = if kind == EdgeKind::Crease { 0 } else { self.polarity };
        Spec { group, kind, count: 0, trim: 0.0, polarity, affects }
    }

    fn walls<F>(&self, g: &Body, s: &Seen, out: &mut CylLayout<F>) {
        let [w0, w1] = self.wall;
        let wall_px = (w1 - w0) * (g.hi - g.lo) / s.gsd;
        let rise = s.eye[2] - 0.5 * (g.lo + g.hi);
        if s.dist <= 1.2 * g.r || s.dist / s.dist.hypot(rise) * wall_px <= 12.0 {
            return;
        }
        let height = move |q: &Body, t: f64| q.lo + (w0 + (w1 - w0) * t) * (q.hi - q.lo);
        if 2.0 * g.r / s.gsd < THIN_PX {
            pieces(out, self.spec(SIDE, EdgeKind::Ridge, &[0, 1, 3, 4]), wall_px, move |q, t| {
                (q.f.world([q.a, q.b, height(q, t)]), q.f.w)
            });
            return;
        }
        let eye = s.eye;
        for (side, id) in [(1.0, SIDE), (-1.0, SIDE + 50)] {
            pieces(out, self.spec(id, EdgeKind::Silhouette, &[0, 1, 2, 3, 4]), wall_px, move |q, t| {
                let d = (eye[0] - q.a).hypot(eye[1] - q.b).max(q.r * 1.001);
                // cross(tangent, view_dir) points inside when the tangent runs up
                // the counterclockwise side.
                q.sample(q.toward(eye) + side * (q.r / d).acos(), height(q, t), [0.0, 0.0, side])
            });
        }
    }

    fn rim<F>(&self, g: &Body, s: &Seen, top: bool, out: &mut CylLayout<F>) {
        let rise = if top { s.eye[2] - g.hi } else { g.lo - s.eye[2] };
        let open = rise / s.dist.hypot(rise);
        let on_ground = !top && self.seated;
        let (axial, all): (&[usize], &[usize]) =
            if top { (&[3, 4], &[0, 1, 2, 3, 4]) } else { (&[4], &[0, 1, 2, 4]) };
        let (near_id, far_id) = if top { (TOP_NEAR, TOP_FAR) } else { (BASE_NEAR, BASE_FAR) };
        let eye = s.eye;
        let mut half = |far: bool, kind: EdgeKind, affects: &[usize]| {
            // Inside of the cap lies toward its center; seen edge-on or from within, toward the body.
            let sign = if (far || open > 0.0) == top { 1.0 } else { -1.0 };
            let spec = self.spec(if far { far_id } else { near_id }, kind, affects);
            pieces(out, spec, 2.0 * RIM_HALF * g.r / s.gsd, move |q, t| {
                let ang = q.toward(eye) + if far { PI } else { 0.0 } + (2.0 * t - 1.0) * RIM_HALF;
                let (sn, cs) = ang.sin_cos();
                q.sample(ang, if top { q.hi } else { q.lo }, [-sn * sign, cs * sign, 0.0])
            });
        };
        let shallow = !on_ground && open > 0.0 && 2.0 * g.r * open * s.scale / s.gsd < SHALLOW_CAP_PX;
        if shallow && !self.far_rim {
            // Only the position along the axis is trusted here, so a dome or rail cannot resize the body.
            half(true, EdgeKind::Silhouette, axial);
            return;
        }
        if (s.dist > 1.2 * g.r || open > 0.0) && !(shallow && open > RIM_OPEN) {
            let kind = match (on_ground, open > 0.0) {
                (true, _) => EdgeKind::Base,
                (false, true) => EdgeKind::Crease,
                (false, false) => EdgeKind::Silhouette,
            };
            half(false, kind, all);
        }
        if open > RIM_OPEN && !on_ground && self.far_rim {
            half(true, EdgeKind::Silhouette, all);
        }
    }
}

impl EdgeModel for Cylinder {
    fn params(&self) -> &[EdgeParam] {
        &self.params
    }

    fn center(&self, p: &[f64]) -> V3 {
        self.geom.at(p).mid()
    }

    fn layout(&self, p: &[f64], view: &EdgeView) -> Box<dyn EdgeLayout + '_> {
        let geom = self.geom;
        let g = geom.at(p);
        let eye = g.f.local(&view.camera.center);
        let s = Seen {
            eye,
            dist: (eye[0] - g.a).hypot(eye[1] - g.b),
            gsd: gsd(view, &g.mid()),
            scale: view.image.scale(),
        };
        let mut out = Layout::new(move |p: &[f64]| geom.at(p));
        self.walls(&g, &s, &mut out);
        if 2.0 * g.r / s.gsd >= 2.0 * THIN_PX {
            if self.ends[1] {
                self.rim(&g, &s, true, &mut out);
            }
            if self.ends[0] {
                self.rim(&g, &s, false, &mut out);
            }
        }
        Box::new(out)
    }
}

impl ShapeModel for Cylinder {
    fn shape_at(&self, p: &[f64]) -> Shape {
        let g = self.geom.at(p);
        Shape::Cylinder {
            from: g.f.world([g.a, g.b, g.lo]),
            to: g.f.world([g.a, g.b, g.hi]),
            radius: g.r,
            inner: self.inner,
        }
    }

    fn params_mut(&mut self) -> &mut [EdgeParam] {
        &mut self.params
    }

    fn floor(&self, i: usize) -> Option<f64> {
        self.inner.filter(|r| i == 2 && *r > 0.0)
    }
}

/// `[x, y, z, radius]`.
pub(super) struct Sphere {
    params: Vec<EdgeParam>,
    min_sin: f64,
    polarity: i8,
}

impl Sphere {
    pub(super) fn new(c: V3, r: f64, opt: &ModelOptions) -> Sphere {
        let h = Some(Axis::H);
        Sphere {
            params: vec![
                meters("x", c[0], h),
                meters("y", c[1], h),
                meters("z", c[2], Some(Axis::V)),
                extent("radius", r, h),
            ],
            min_sin: opt.min_latitude_deg.map_or(-FRAC_PI_2, f64::to_radians).sin(),
            polarity: opt.polarity,
        }
    }
}

impl EdgeModel for Sphere {
    fn params(&self) -> &[EdgeParam] {
        &self.params
    }

    fn center(&self, p: &[f64]) -> V3 {
        [p[0], p[1], p[2]]
    }

    fn layout(&self, p: &[f64], view: &EdgeView) -> Box<dyn EdgeLayout + '_> {
        let mut out = Layout::new(|p: &[f64]| ([p[0], p[1], p[2]], p[3]));
        let (eye, c, r) = (view.camera.center, self.center(p), p[3]);
        let d = dist(&eye, &c);
        if d < 1.2 * r {
            return Box::new(out);
        }
        let f = Frame::along([0.0; 3], &sub(&eye, &c));
        let k = r / d;
        let ring = TAU * r / gsd(view, &c);
        let n = ((ring / 60.0).ceil() as usize).clamp(2, 8);
        let span = TAU / n as f64;
        for j in 0..n {
            let (s, co) = ((j as f64 + 0.5) * span).sin_cos();
            let open = (1.0 - k * k).sqrt();
            if f.dir([co * open, s * open, k])[2] < self.min_sin {
                continue;
            }
            let spec = Spec {
                group: LIMB + j as i32,
                kind: EdgeKind::Silhouette,
                count: samples_for(ring / n as f64),
                trim: 0.04,
                polarity: self.polarity,
                affects: vec![0, 1, 2, 3],
            };
            out.edge(spec, move |&(c, r): &(V3, f64), t| {
                let w = sub(&eye, &c);
                let d = norm(&w).max(r * 1.001);
                let (s, co) = ((j as f64 + t) * span).sin_cos();
                let rad = r * (1.0 - (r / d) * (r / d)).sqrt();
                // Reprojecting the fixed reference keeps samples smooth as the center moves.
                let g = Frame::with_reference(c, unit(&w), &f.u);
                (g.world([rad * co, rad * s, r * r / d]), g.dir([-s, co, 0.0]))
            });
        }
        Box::new(out)
    }
}

impl ShapeModel for Sphere {
    fn shape_at(&self, p: &[f64]) -> Shape {
        Shape::Sphere { center: self.center(p), radius: p[3] }
    }

    fn params_mut(&mut self) -> &mut [EdgeParam] {
        &mut self.params
    }
}
