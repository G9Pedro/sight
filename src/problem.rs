//! Shared scene factors, parameter types and geometry used by both objective paths.

struct RimGeometry<'a> {
    circle: usize,
    center: &'a V3,
    radius: f64,
}

use crate::geom::*;
use crate::json::IndexMap;
use crate::linalg::SchurPartition;
use crate::scene::ViewSpec;
use std::collections::{HashMap, HashSet};

// The browser kernel imports this file by path, outside the native module tree.
#[path = "problem/bounds.rs"]
pub mod bounds;
#[path = "problem/compile.rs"]
mod compile;
#[path = "problem/factor_rows.rs"]
pub mod factor_rows;
#[path = "problem/factor_seed.rs"]
mod factor_seed;
#[path = "problem/factors.rs"]
pub mod factors;
#[path = "problem/initialize.rs"]
mod initialize;
#[path = "problem/layout.rs"]
mod layout;
#[path = "problem/linearize.rs"]
mod linearize;
#[path = "problem/reprojection.rs"]
mod reprojection;
#[path = "problem/residuals.rs"]
mod residuals;
#[path = "problem/seed.rs"]
mod seed;
#[path = "problem/tangents.rs"]
mod tangents;
pub(crate) use bounds::BoundSide;
use factors::{Factors, Silhouette};
pub(crate) use reprojection::{ProjectionFrame, Reprojection};

pub const LOOSE_M: f64 = 10.0;

#[derive(Clone, Debug)]
pub struct Obs {
    pub v: usize,
    pub r: usize,
    pub q: V2,
    pub(crate) whitening: [V2; 2],
}

impl Obs {
    pub fn whiten(&self, d: V2) -> V2 {
        self.whitening.map(|row| row[0] * d[0] + row[1] * d[1])
    }

    pub fn residual(&self, q: V2) -> V2 {
        self.whiten([q[0] - self.q[0], q[1] - self.q[1]])
    }
}
#[derive(Clone, Debug)]
pub struct Rim {
    pub v: usize,
    pub pts: Vec<V2>,
    pub ellipse: Option<Ellipse>,
    pub arc: f64,
}
#[derive(Clone, Debug)]
pub struct Circ {
    pub name: String,
    pub r: usize,
    pub rims: Vec<Rim>,
    pub diameter: Option<f64>,
    pub source: Option<String>,
    pub sigma: f64,
    pub vertical: bool,
}
#[derive(Clone, Debug)]
pub struct Level {
    pub name: String,
    pub refs: Vec<usize>,
    pub sigma: f64,
    pub z: Option<f64>,
    pub z_sigma: f64,
}
#[derive(Clone, Debug)]
pub struct Bar {
    pub name: String,
    pub a: usize,
    pub b: usize,
    pub l: f64,
    pub sigma: f64,
    pub source: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RectOrient {
    Any,
    Horizontal,
    Vertical,
}
#[derive(Clone, Debug)]
pub struct Rect {
    pub name: String,
    pub pts: [usize; 4],
    pub w: f64,
    pub h: f64,
    pub w_sigma: f64,
    pub h_sigma: f64,
    pub orient: RectOrient,
    pub source: String,
}
#[derive(Clone, Debug)]
pub struct Coplanar {
    pub name: String,
    pub refs: Vec<usize>,
    pub sigma: f64,
}
#[derive(Clone, Debug)]
pub struct Plane {
    pub name: String,
    pub through: usize,
    pub u0: usize,
    pub u1: usize,
    pub refs: Vec<usize>,
    pub sigma: f64,
}
#[derive(Clone, Debug)]
pub struct Pair {
    pub name: String,
    pub a: [usize; 2],
    pub b: [usize; 2],
    pub sigma: f64,
}
#[derive(Clone, Debug)]
pub struct Shadow {
    pub top: usize,
    pub tip: usize,
    pub view: usize,
    pub group: usize,
    pub sigma: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveKind {
    Parabola,
    Circle,
    Catenary,
}
impl CurveKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            CurveKind::Parabola => "parabola",
            CurveKind::Circle => "circle",
            CurveKind::Catenary => "catenary",
        }
    }
}
#[derive(Clone, Debug)]
pub struct Curve {
    pub name: String,
    pub kind: CurveKind,
    pub refs: Vec<usize>,
    pub plane: Option<[usize; 3]>,
    pub sigma: f64,
}
#[derive(Clone, Debug)]
pub struct Bay {
    pub name: String,
    pub refs: Vec<usize>,
    pub indices: Vec<f64>,
    pub pitch: Option<f64>,
    pub pitch_sigma: f64,
    pub source: Option<String>,
    pub sigma: f64,
}
#[derive(Clone, Debug)]
pub struct CylLimb {
    pub v: usize,
    pub left: [V2; 2],
    pub right: [V2; 2],
}
#[derive(Clone, Debug)]
pub struct Cyl {
    pub name: String,
    pub limbs: Vec<CylLimb>,
    pub diameter: Option<f64>,
    pub source: Option<String>,
    pub sigma: f64,
    pub axis_point: Option<usize>,
    /// Second point on a free axis; `axis_point` holds the first.
    pub axis_end: Option<usize>,
    pub silhouettes: Vec<Silhouette>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RobustMode {
    None,
    Huber,
    Tukey,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    Click,
    Rim,
    Level,
    Vertical,
    Scale,
    Rect,
    Coplanar,
    Angle,
    Plane,
    Parallel,
    Equal,
    Shadow,
    Curve,
    Bay,
    Cylinder,
    Horizon,
    Lens,
    Tilt,
    Depth,
    Gauge,
    Control,
    Datum,
    Edge,
    Bound,
}
impl Class {
    pub fn name(&self) -> &'static str {
        match self {
            Class::Click => "click",
            Class::Rim => "rim",
            Class::Level => "level",
            Class::Vertical => "vertical",
            Class::Scale => "scale",
            Class::Rect => "rect",
            Class::Coplanar => "coplanar",
            Class::Angle => "right angle",
            Class::Plane => "plane",
            Class::Parallel => "parallel",
            Class::Equal => "equal",
            Class::Shadow => "shadow",
            Class::Curve => "curve",
            Class::Bay => "bay",
            Class::Cylinder => "cylinder",
            Class::Horizon => "horizon",
            Class::Lens => "lens",
            Class::Tilt => "tilt",
            Class::Depth => "depth guess",
            Class::Gauge => "gauge",
            Class::Control => "map control",
            Class::Datum => "imagery shift",
            Class::Edge => "edge",
            Class::Bound => "bound",
        }
    }
}
#[derive(Clone, Debug)]
pub struct Label {
    pub class: Class,
    pub item: String,
}

pub struct Compiled {
    pub views: Vec<String>,
    pub specs: Vec<ViewSpec>,
    pub sizes: Vec<[f64; 2]>,
    pub refs: Vec<String>,
    pub ref_index: HashMap<String, usize>,
    pub obs: Vec<Obs>,
    pub circles: Vec<Circ>,
    pub levels: Vec<Level>,
    pub verticals: Vec<(usize, usize, f64)>,
    pub bars: Vec<Bar>,
    pub rects: Vec<Rect>,
    pub coplanar: Vec<Coplanar>,
    pub angles: Vec<[usize; 3]>,
    pub angles_3d: Vec<[usize; 3]>,
    pub angle_sigma: f64,
    pub planes: Vec<Plane>,
    pub parallel: Vec<Pair>,
    pub equal: Vec<Pair>,
    pub shadows: Vec<Shadow>,
    pub sun_groups: Vec<String>,
    pub curves: Vec<Curve>,
    pub bays: Vec<Bay>,
    pub cylinders: Vec<Cyl>,
    pub factors: Factors,
    pub unpicked: HashSet<usize>,
    pub horizons: Vec<(usize, Vec<V2>, f64)>,
    pub held: Vec<(usize, f64, f64)>,
    pub same_lens: Vec<(usize, usize, f64)>,
    pub seen: Vec<IndexMap<usize, V2>>,
    pub datum_name: Option<String>,
    pub origin_ref: usize,
    pub datum_ref: usize,
    pub abs_z: bool,
    pub x_axis: Option<usize>,
    pub click: f64,
    pub robust: bool,
    pub robust_mode: RobustMode,
    pub controls: Vec<Ctl>,
    pub datums: Vec<(String, f64)>,
    pub geo_origin: Option<V2>,
    pub k1: Vec<Option<f64>>,
    pub k1_fixed: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Ctl {
    pub r: usize,
    pub xy: Option<V2>,
    pub z: Option<f64>,
    pub sigma: f64,
    pub z_sigma: f64,
    pub datum: Option<usize>,
}

pub const EARTH_R: f64 = 6378137.0;

const RING: usize = 96;
const TAU: f64 = std::f64::consts::TAU;
pub const RIM_SPREAD: f64 = 0.3;

pub fn enu(origin: &V2, ll: &V2) -> V2 {
    let k = std::f64::consts::PI / 180.0;
    [(ll[0] - origin[0]) * k * EARTH_R * (origin[1] * k).cos(), (ll[1] - origin[1]) * k * EARTH_R]
}

pub fn lnglat(origin: &V2, xy: &V2) -> V2 {
    let k = std::f64::consts::PI / 180.0;
    [origin[0] + xy[0] / (k * EARTH_R * (origin[1] * k).cos()), origin[1] + xy[1] / (k * EARTH_R)]
}

use crate::error::Result as R;

fn plane_normal(a: &V3, b: &V3) -> Option<V2> {
    let d = (b[0] - a[0]).hypot(b[1] - a[1]);
    if d > 1e-9 {
        Some([-(b[1] - a[1]) / d, (b[0] - a[0]) / d])
    } else {
        None
    }
}

pub fn sun_vec(az: f64, el: f64) -> V3 {
    let (sa, ca) = az.sin_cos();
    let (se, ce) = el.sin_cos();
    [ce * ca, ce * sa, se]
}

pub fn sun_basis(az: f64, el: f64) -> (V3, V3, V3) {
    let (sa, ca) = az.sin_cos();
    let (se, ce) = el.sin_cos();
    let s = [ce * ca, ce * sa, se];
    let e1 = [-sa, ca, 0.0];
    let e2 = [-se * ca, -se * sa, ce];
    (s, e1, e2)
}

pub fn catenary_term(k: f64, du: f64) -> (f64, f64, f64) {
    let x = k * du;
    if x.abs() < 1e-4 {
        let x2 = x * x;
        let f = 0.5 * k * du * du * (1.0 + x2 / 12.0 + x2 * x2 / 360.0);
        let df_ddu = x * (1.0 + x2 / 6.0 + x2 * x2 / 120.0);
        let df_dk = du * du * (0.5 + x2 / 8.0 + x2 * x2 / 144.0);
        (f, df_ddu, df_dk)
    } else {
        let xc = x.clamp(-20.0, 20.0);
        let ch = xc.cosh();
        let sh = xc.sinh();
        let f = (ch - 1.0) / k;
        let df_ddu = if x.abs() <= 20.0 { sh } else { 0.0 };
        let df_dk = if x.abs() <= 20.0 { (x * sh - (ch - 1.0)) / (k * k) } else { -(ch - 1.0) / (k * k) };
        (f, df_ddu, df_dk)
    }
}

fn limb_pixel_width(limb: &CylLimb) -> f64 {
    let lm = [0.5 * (limb.left[0][0] + limb.left[1][0]), 0.5 * (limb.left[0][1] + limb.left[1][1])];
    let rm = [0.5 * (limb.right[0][0] + limb.right[1][0]), 0.5 * (limb.right[0][1] + limb.right[1][1])];
    let dl0 = [limb.left[1][0] - limb.left[0][0], limb.left[1][1] - limb.left[0][1]];
    let nl = dl0[0].hypot(dl0[1]);
    let dr0 = [limb.right[1][0] - limb.right[0][0], limb.right[1][1] - limb.right[0][1]];
    let nr = dr0[0].hypot(dr0[1]);
    if nl > 1e-9 && nr > 1e-9 {
        let dl = [dl0[0] / nl, dl0[1] / nl];
        let mut dr = [dr0[0] / nr, dr0[1] / nr];
        if dl[0] * dr[0] + dl[1] * dr[1] < 0.0 {
            dr = [-dr[0], -dr[1]];
        }
        let avg = [dl[0] + dr[0], dl[1] + dr[1]];
        let na = avg[0].hypot(avg[1]);
        if na > 1e-9 {
            let dir = [avg[0] / na, avg[1] / na];
            return ((rm[0] - lm[0]) * dir[1] - (rm[1] - lm[1]) * dir[0]).abs();
        }
    }
    dist2(&lm, &rm)
}

pub fn eval_cylinder_limb(
    cam: &Camera,
    cx: f64,
    cy: f64,
    rad: f64,
    limb: &CylLimb,
    flip: bool,
    click: f64,
) -> [f64; 4] {
    let eye = cam.center();
    let dx = cx - eye[0];
    let dy = cy - eye[1];
    let d = dx.hypot(dy);
    if (rad.is_nan() || rad <= 1e-6) || !(d).gt(&(rad + 1e-6)) || !d.is_finite() {
        let pen = 1e4 * (1.0 + (rad - d).max(0.0) + (1e-6 - rad).max(0.0));
        return [pen; 4];
    }
    let ux = dx / d;
    let uy = dy / d;
    let vx = -uy;
    let vy = ux;
    let s = (rad / d).min(1.0 - 1e-12);
    let c = (1.0 - s * s).sqrt();
    let sgn_left = if flip { 1.0 } else { -1.0 };
    let sgn_right = -sgn_left;
    let side_err = |sgn: f64, pts: &[V2; 2]| -> [f64; 2] {
        let nw = [s * ux + sgn * c * vx, s * uy + sgn * c * vy, 0.0];
        let gx = c * ux - sgn * s * vx;
        let gy = c * uy - sgn * s * vy;
        let nc = mv3(&cam.r, &nw);
        let nxy = nc[0].hypot(nc[1]);
        if nxy.is_nan() || nxy <= 1e-12 {
            return [1e4, 1e4];
        }
        let inv = 1.0 / (nxy * click);
        let mut res = [0.0; 2];
        for (i, q) in pts.iter().enumerate() {
            let ray = cam.ray(q);
            if ray[0] * gx + ray[1] * gy <= 0.0 {
                res[i] = 1e4;
                continue;
            }
            let qu = cam.undistort(q);
            res[i] = (nc[0] * (qu[0] - cam.cx) + nc[1] * (qu[1] - cam.cy) + cam.f * nc[2]) * inv;
        }
        res
    };
    let el = side_err(sgn_left, &limb.left);
    let er = side_err(sgn_right, &limb.right);
    [el[0], el[1], er[0], er[1]]
}

#[derive(Clone, Copy, Debug)]
pub struct Wp {
    pub r: M3,
    pub s: f64,
    pub o: V2,
}
fn wp_project(c: &Wp, x: &V3) -> V2 {
    [c.o[0] + c.s * dot(&row(&c.r, 0), x), c.o[1] + c.s * dot(&row(&c.r, 1), x)]
}
fn wp_ray(c: &Wp, q: &V2) -> (V3, V3) {
    let r0 = row(&c.r, 0);
    let r1 = row(&c.r, 1);
    let d = row(&c.r, 2);
    let a = add(&add(&[0.0; 3], &r0, (q[0] - c.o[0]) / c.s), &r1, (q[1] - c.o[1]) / c.s);
    (a, d)
}

#[derive(Clone, Debug)]
pub struct Hint {
    pub tilt: Option<f64>,
    pub rolls: Vec<f64>,
    pub sure: bool,
    pub has_ellipse: bool,
    pub roll_free: bool,
}

#[derive(Clone, Debug)]
pub struct Start {
    pub wps: Vec<Wp>,
    pub x: Vec<V3>,
    pub radii: Vec<f64>,
    pub orphans: HashSet<usize>,
    pub loose: HashSet<usize>,
    pub notes: Vec<String>,
    pub ranges: Option<Vec<f64>>,
    pub cams: Option<Vec<Camera>>,
}

#[derive(Clone, Debug)]
pub struct ViewPrior {
    pub lr: f64,
    pub sigma: f64,
    pub lf: Option<f64>,
    pub f_sigma: f64,
    pub has_explicit_range: bool,
}

#[derive(Clone, Debug)]
pub struct Problem {
    pub r0: Vec<M3>,
    pub t0: Vec<V3>,
    pub start: Vec<f64>,
    pub prior: Vec<ViewPrior>,
    pub orphans: Vec<usize>,
    pub loose: Vec<usize>,
    pub yaw_ref: Option<usize>,
    pub yaw0: f64,
    pub xo: usize,
    pub ro: usize,
    pub dto: usize,
    pub kidx: Vec<Option<usize>>,
    pub azidx: Vec<Option<usize>>,
    pub suno: usize,
    pub curve_off: Vec<usize>,
    pub curve_ref_xy: Vec<V2>,
    pub bayo: usize,
    /// XY offset in the parameter vector, shared with a landmark or owned by the cylinder.
    pub cyl_xy_idx: Vec<usize>,
    pub cyl_rad_idx: Vec<usize>,
    pub cyl_limb_flip: Vec<Vec<bool>>,
    pub cyl_sides: Vec<Vec<f64>>,
    pub p: usize,
    pub weights: Vec<f64>,
    pub partition: SchurPartition,
}

impl Problem {
    pub fn cyl_center_xy(&self, _c: &Compiled, p: &[f64], cyi: usize) -> V2 {
        let i = self.cyl_xy_idx[cyi];
        [p[i], p[i + 1]]
    }

    pub fn curve_profile_off(&self, c: &Compiled, ci: usize) -> usize {
        self.curve_off[ci] + if c.curves[ci].plane.is_some() { 0 } else { 2 }
    }

    pub fn curve_plane_basis(&self, c: &Compiled, p: &[f64], ci: usize) -> (V2, V2, V2, f64) {
        if let Some([th, u0, u1]) = c.curves[ci].plane {
            let pt = self.at(p, th);
            let p0 = self.at(p, u0);
            let p1 = self.at(p, u1);
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let l = dx.hypot(dy);
            let (t, n) =
                if l > 1e-9 { ([dx / l, dy / l], [-dy / l, dx / l]) } else { ([1.0, 0.0], [0.0, 1.0]) };
            ([pt[0], pt[1]], t, n, 0.0)
        } else {
            let off = self.curve_off[ci];
            let (sp, cp) = p[off].sin_cos();
            (self.curve_ref_xy[ci], [cp, sp], [-sp, cp], p[off + 1])
        }
    }

    pub fn cam(&self, c: &Compiled, p: &[f64], v: usize) -> Camera {
        let r = mul3(&rodrigues(&[p[7 * v], p[7 * v + 1], p[7 * v + 2]]), &self.r0[v]);
        let range = p[7 * v + 6].exp();
        let rt = mv3(&r, &self.t0[v]);
        let [w, h] = c.sizes[v];
        Camera {
            f: p[7 * v + 5].exp() * range,
            cx: w / 2.0,
            cy: h / 2.0,
            r,
            t: [p[7 * v + 3] - rt[0], p[7 * v + 4] - rt[1], range - rt[2]],
            k1: self.kidx[v].map(|i| p[i]).unwrap_or(c.k1_fixed[v]),
        }
    }

    pub fn circle_point(&self, p: &[f64], ci: usize, ctr: &V3, rad: f64, t: f64) -> V3 {
        if let Some(ai) = self.azidx[ci] {
            let az = p[ai];
            let (sa, ca) = az.sin_cos();
            let (st, ct) = t.sin_cos();
            [ctr[0] + rad * ct * ca, ctr[1] + rad * ct * sa, ctr[2] + rad * st]
        } else {
            [ctr[0] + rad * t.cos(), ctr[1] + rad * t.sin(), ctr[2]]
        }
    }

    #[inline]
    pub fn at(&self, p: &[f64], r: usize) -> V3 {
        [p[self.xo + 3 * r], p[self.xo + 3 * r + 1], p[self.xo + 3 * r + 2]]
    }

    fn eval_rim_point(
        &self,
        cam: &Camera,
        p: &[f64],
        RimGeometry { circle: ci, center: ctr, radius: rad }: RimGeometry<'_>,
        q: &V2,
        ring: &[V2],
    ) -> (V2, f64) {
        let at = |t: f64| cam.project(&self.circle_point(p, ci, ctr, rad, t)).0;
        let k0 = (0..RING).min_by(|a, b| dist2(&ring[*a], q).total_cmp(&dist2(&ring[*b], q))).unwrap_or(0);
        let step = TAU / RING as f64;
        let (mut lo, mut hi) = ((k0 as f64 - 1.0) * step, (k0 as f64 + 1.0) * step);
        for _ in 0..30 {
            let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
            if dist2(&at(m1), q) < dist2(&at(m2), q) {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        let t = (lo + hi) / 2.0;
        (at(t), t)
    }
}
