//! Scan to CAD: fit planes, cylinders, spheres and boxes to a reconstructed point cloud, relate and
//! dimension them, cut sections, and export `cad.json` (see docs/cad-json.md), STEP and DXF.

pub mod cloud;
pub mod detect;
pub mod dxf;
pub mod fit;
pub mod outline;
pub mod relate;
pub mod section;
pub mod step;

use crate::auto_types::{write_ply, DensePoint};
use crate::geom::{add, cross, dot, sub, unit, V2, V3};
use cloud::Work;
use detect::Found;
use fit::Shape;
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const SCHEMA: &str = "sight.cad/1";
pub const JSON_FILE: &str = "cad.json";
pub const STEP_FILE: &str = "cad.step";
pub const DXF_FILE: &str = "cad.dxf";
pub const SEGMENTS_FILE: &str = "cad-segments.ply";
/// Base tolerance, in degrees, for parallel, perpendicular and coaxial relationships.
pub const ANGLE_TOLERANCE_DEG: f64 = 3.;
/// A cylinder seen over at least this much arc is exported as a closed, capped solid.
const SOLID_ARC_DEG: f64 = 270.;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaneSigma {
    pub offset: f64,
    pub normal_deg: f64,
    pub outline: f64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaneOutline {
    pub outer: Vec<V2>,
    pub holes: Vec<Vec<V2>>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlaneOutline3 {
    pub outer: Vec<V3>,
    pub holes: Vec<Vec<V3>>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlanePrim {
    pub id: String,
    pub inliers: usize,
    pub source_points: usize,
    pub rms: f64,
    pub residual_correlation: f64,
    pub contrast: f64,
    pub normal_spread_deg: f64,
    pub color: [u8; 3],
    pub point: V3,
    pub normal: V3,
    pub offset: f64,
    pub u: V3,
    pub v: V3,
    pub sigma: PlaneSigma,
    pub area: f64,
    pub size: [f64; 2],
    pub outline: PlaneOutline,
    pub outline3d: PlaneOutline3,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub part_of: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CylinderSigma {
    pub radius: f64,
    pub axis_deg: f64,
    pub position: f64,
    pub height: f64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CylinderPrim {
    pub id: String,
    pub inliers: usize,
    pub source_points: usize,
    pub rms: f64,
    pub residual_correlation: f64,
    pub contrast: f64,
    pub normal_spread_deg: f64,
    pub color: [u8; 3],
    pub center: V3,
    pub axis: V3,
    pub base: V3,
    pub top: V3,
    pub radius: f64,
    pub height: f64,
    pub arc_deg: f64,
    pub solid: bool,
    pub sigma: CylinderSigma,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SphereSigma {
    pub center: f64,
    pub radius: f64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SpherePrim {
    pub id: String,
    pub inliers: usize,
    pub source_points: usize,
    pub rms: f64,
    pub residual_correlation: f64,
    pub contrast: f64,
    pub normal_spread_deg: f64,
    pub color: [u8; 3],
    pub center: V3,
    pub radius: f64,
    pub coverage: f64,
    pub sigma: SphereSigma,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BoxSigma {
    pub size: [f64; 3],
    pub center: f64,
    pub axes_deg: f64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BoxPrim {
    pub id: String,
    pub inliers: usize,
    pub source_points: usize,
    pub rms: f64,
    pub color: [u8; 3],
    pub center: V3,
    pub axes: [V3; 3],
    pub size: [f64; 3],
    pub faces: Vec<String>,
    pub bounds: [[String; 2]; 3],
    pub squareness_deg: f64,
    pub sigma: BoxSigma,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Primitive {
    Plane(PlanePrim),
    Cylinder(CylinderPrim),
    Sphere(SpherePrim),
    Box(BoxPrim),
}

impl Primitive {
    pub fn id(&self) -> &str {
        match self {
            Primitive::Plane(p) => &p.id,
            Primitive::Cylinder(c) => &c.id,
            Primitive::Sphere(s) => &s.id,
            Primitive::Box(b) => &b.id,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Relationship {
    pub kind: String,
    pub a: String,
    pub b: String,
    pub deviation: f64,
    pub tolerance: f64,
    pub unit: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Dimension {
    pub id: String,
    pub kind: String,
    pub value: f64,
    pub sigma: f64,
    pub refs: Vec<String>,
    pub line: [V3; 2],
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Polyline {
    pub source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primitive: Option<String>,
    pub closed: bool,
    pub points: Vec<V3>,
    pub uv: Vec<V2>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Section {
    pub id: String,
    pub label: String,
    pub point: V3,
    pub normal: V3,
    pub u: V3,
    pub v: V3,
    pub thickness: f64,
    pub polylines: Vec<Polyline>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RejectedFit {
    pub kind: String,
    pub reason: String,
    pub inliers: usize,
    pub rms: f64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FrameInfo {
    pub kind: String,
    pub up: V3,
    pub up_source: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Bounds {
    pub min: V3,
    pub max: V3,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceInfo {
    pub path: String,
    pub points: usize,
    pub working_points: usize,
    pub voxel_size: f64,
    pub noise_sigma: f64,
    pub oriented_normals: bool,
    pub bounds: Bounds,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Tolerances {
    pub distance: f64,
    pub min_inliers: usize,
    pub angle_deg: f64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CadModel {
    pub schema: String,
    pub generator: String,
    pub units: String,
    pub frame: FrameInfo,
    pub source: SourceInfo,
    pub tolerances: Tolerances,
    pub primitives: Vec<Primitive>,
    pub relationships: Vec<Relationship>,
    pub dimensions: Vec<Dimension>,
    pub sections: Vec<Section>,
    pub rejected: Vec<RejectedFit>,
    pub rejected_count: usize,
    pub unassigned_fraction: f64,
    pub exports: Map<String, Value>,
    pub timings: Map<String, Value>,
}

#[derive(Clone, Debug)]
pub struct CadOptions {
    /// Distance from a surface within which a point is its inlier. Default: from the measured noise.
    pub tolerance: Option<f64>,
    /// Fewest working points (voxels) a primitive may have. Default: max(50, working points / 400).
    pub min_inliers: Option<usize>,
    /// Working voxel size. Default: chosen so the working cloud has at most `max_points` voxels.
    pub voxel: Option<f64>,
    pub max_points: usize,
    /// Section cuts: `x=..`, `y=..`, `z=..`, `up=..` or `n=nx,ny,nz,d`.
    pub sections: Vec<String>,
    pub seed: u64,
    /// `m` when the cloud is metric, `arbitrary` when its scale is unknown.
    pub units: String,
    pub frame_kind: String,
    pub source_path: String,
}

impl Default for CadOptions {
    fn default() -> Self {
        CadOptions { tolerance: None, min_inliers: None, voxel: None, max_points: 300_000, sections: vec![], seed: 7, units: "arbitrary".into(), frame_kind: "unknown".into(), source_path: String::new() }
    }
}

pub struct CadFit {
    pub model: CadModel,
    /// The working cloud, coloured by the primitive each point was assigned to (grey: none).
    pub segments: Vec<DensePoint>,
}

fn neg(v: &V3) -> V3 {
    [-v[0], -v[1], -v[2]]
}

fn tally(w: &Work, idx: &[u32]) -> ([u8; 3], usize) {
    let (mut sum, mut total) = ([0f64; 3], 0f64);
    for i in idx {
        let c = w.count[*i as usize] as f64;
        for k in 0..3 {
            sum[k] += c * w.rgb[*i as usize][k] as f64;
        }
        total += c;
    }
    let t = total.max(1.);
    ([(sum[0] / t).round() as u8, (sum[1] / t).round() as u8, (sum[2] / t).round() as u8], total as usize)
}

fn build_plane(w: &Work, f: &Found) -> Result<(PlanePrim, Vec<V3>), String> {
    let Shape::Plane { n, .. } = f.fit.shape else { return Err("not a plane".into()) };
    let facing: f64 = f.idx.iter().map(|i| dot(&w.n[*i as usize], &n)).sum();
    let normal = if w.oriented && facing < 0. { neg(&n) } else { n };
    let u = unit(&add(&f.fit.axes[0], &normal, -dot(&f.fit.axes[0], &normal)));
    let v = cross(&normal, &u);
    let point = f.fit.center;
    let points: Vec<V3> = f.idx.iter().map(|i| w.p[*i as usize]).collect();
    let flat: Vec<V2> = points.iter().map(|p| [dot(&sub(p, &point), &u), dot(&sub(p, &point), &v)]).collect();
    let o = outline::trace(&flat, 2. * w.cell).ok_or("inliers do not form a region with a clean boundary")?;
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in &o.outer {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let (a, b) = (hi[0] - lo[0], hi[1] - lo[1]);
    let lift = |ring: &Vec<V2>| -> Vec<V3> { ring.iter().map(|q| add(&add(&point, &u, q[0]), &v, q[1])).collect() };
    let outline3d = PlaneOutline3 { outer: lift(&o.outer), holes: o.holes.iter().map(lift).collect() };
    let (color, source_points) = tally(w, &f.idx);
    let prim = PlanePrim {
        id: String::new(),
        inliers: f.idx.len(),
        source_points,
        rms: f.fit.rms,
        residual_correlation: f.correlation,
        contrast: f.contrast,
        normal_spread_deg: f.normal_spread,
        color,
        point,
        normal,
        offset: dot(&normal, &point),
        u,
        v,
        sigma: PlaneSigma { offset: f.fit.sigma_size * f.inflation, normal_deg: (f.fit.sigma_angle * f.inflation).to_degrees(), outline: o.cell / 2. },
        area: o.area,
        size: [a.max(b), a.min(b)],
        outline: PlaneOutline { outer: o.outer, holes: o.holes },
        outline3d,
        part_of: None,
    };
    Ok((prim, points))
}

fn build_cylinder(w: &Work, f: &Found, up: &V3) -> Option<CylinderPrim> {
    let Shape::Cylinder { c, a, r } = f.fit.shape else { return None };
    let axis = if dot(&a, up) < 0. { neg(&a) } else { a };
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in &f.idx {
        let s = dot(&sub(&w.p[*i as usize], &c), &axis);
        lo = lo.min(s);
        hi = hi.max(s);
    }
    let (base, top) = (add(&c, &axis, lo), add(&c, &axis, hi));
    let (color, source_points) = tally(w, &f.idx);
    Some(CylinderPrim {
        id: String::new(),
        inliers: f.idx.len(),
        source_points,
        rms: f.fit.rms,
        residual_correlation: f.correlation,
        contrast: f.contrast,
        normal_spread_deg: f.normal_spread,
        color,
        center: add(&c, &axis, (lo + hi) / 2.),
        axis,
        base,
        top,
        radius: r,
        height: hi - lo,
        arc_deg: f.coverage,
        solid: f.coverage >= SOLID_ARC_DEG,
        sigma: CylinderSigma {
            radius: f.fit.sigma_size * f.inflation,
            axis_deg: (f.fit.sigma_angle * f.inflation).to_degrees(),
            position: f.fit.sigma_position * f.inflation,
            height: w.cell * std::f64::consts::FRAC_1_SQRT_2,
        },
    })
}

fn build_sphere(w: &Work, f: &Found) -> Option<SpherePrim> {
    let Shape::Sphere { c, r } = f.fit.shape else { return None };
    let (color, source_points) = tally(w, &f.idx);
    Some(SpherePrim {
        id: String::new(),
        inliers: f.idx.len(),
        source_points,
        rms: f.fit.rms,
        residual_correlation: f.correlation,
        contrast: f.contrast,
        normal_spread_deg: f.normal_spread,
        color,
        center: c,
        radius: r,
        coverage: f.coverage,
        sigma: SphereSigma { center: f.fit.sigma_position * f.inflation, radius: f.fit.sigma_size * f.inflation },
    })
}

const PALETTE: [[u8; 3]; 10] = [[230, 80, 60], [60, 140, 230], [70, 190, 90], [240, 180, 40], [160, 90, 220], [40, 200, 200], [240, 120, 180], [150, 200, 50], [250, 140, 60], [110, 110, 240]];

/// Fit primitives to the cloud, relate and dimension them, and cut the requested sections.
pub fn fit_cloud(points: &[DensePoint], opts: &CadOptions) -> Result<CadFit, String> {
    let mut timings = Map::new();
    let mut clock = Instant::now();
    let mut lap = |name: &str, timings: &mut Map<String, Value>| {
        timings.insert(name.into(), json!(clock.elapsed().as_secs_f64()));
        clock = Instant::now();
    };
    if let Some(t) = opts.tolerance {
        if !(t > 0.) || !t.is_finite() {
            return Err(format!("--tolerance {t} must be a positive length"));
        }
    }
    let w = cloud::build(points, opts.voxel, opts.max_points.max(1000))?;
    lap("voxelSeconds", &mut timings);
    let tol = opts.tolerance.unwrap_or_else(|| (3. * w.noise).clamp(0.1 * w.cell, 1.5 * w.cell));
    let min_inliers = opts.min_inliers.unwrap_or_else(|| (w.len() / 400).max(50)).max(12);
    let par = detect::Params { tol, min_inliers, cos_strict: 25f64.to_radians().cos(), cos_loose: 40f64.to_radians().cos(), seed: opts.seed };
    let (found, rejected) = detect::detect(&w, &par);
    lap("detectSeconds", &mut timings);

    let mut rejected: Vec<RejectedFit> = rejected.into_iter().map(|r| RejectedFit { kind: r.kind.into(), reason: r.reason, inliers: r.inliers, rms: r.rms }).collect();
    let mut planes: Vec<(PlanePrim, Vec<V3>, usize)> = vec![];
    for (at, f) in found.iter().enumerate() {
        if f.fit.shape.kind() != 0 {
            continue;
        }
        match build_plane(&w, f) {
            Ok((p, pts)) => planes.push((p, pts, at)),
            Err(reason) => rejected.push(RejectedFit { kind: "plane".into(), reason, inliers: f.idx.len(), rms: f.fit.rms }),
        }
    }
    planes.sort_by(|a, b| b.0.area.total_cmp(&a.0.area));
    let mut owner: Vec<Option<String>> = vec![None; found.len()];
    for (i, p) in planes.iter_mut().enumerate() {
        p.0.id = format!("plane-{}", i + 1);
        owner[p.2] = Some(p.0.id.clone());
    }
    let (up, up_source) = match planes.first() {
        Some(p) => (p.0.normal, format!("normal of {}", p.0.id)),
        None => ([0., 0., 1.], "default +z: no plane was fitted".to_string()),
    };
    let ground = planes.first().map(|p| p.0.point);
    let mut cylinders: Vec<(CylinderPrim, usize)> = found.iter().enumerate().filter_map(|(at, f)| build_cylinder(&w, f, &up).map(|c| (c, at))).collect();
    cylinders.sort_by(|a, b| b.0.inliers.cmp(&a.0.inliers));
    for (i, c) in cylinders.iter_mut().enumerate() {
        c.0.id = format!("cylinder-{}", i + 1);
        owner[c.1] = Some(c.0.id.clone());
    }
    let mut spheres: Vec<(SpherePrim, usize)> = found.iter().enumerate().filter_map(|(at, f)| build_sphere(&w, f).map(|s| (s, at))).collect();
    spheres.sort_by(|a, b| b.0.inliers.cmp(&a.0.inliers));
    for (i, s) in spheres.iter_mut().enumerate() {
        s.0.id = format!("sphere-{}", i + 1);
        owner[s.1] = Some(s.0.id.clone());
    }
    let plane_points: Vec<Vec<V3>> = planes.iter().map(|p| p.1.clone()).collect();
    let mut planes: Vec<PlanePrim> = planes.into_iter().map(|p| p.0).collect();
    let cylinders: Vec<CylinderPrim> = cylinders.into_iter().map(|c| c.0).collect();
    let spheres: Vec<SpherePrim> = spheres.into_iter().map(|s| s.0).collect();
    let boxes = relate::boxes(&mut planes, &plane_points, w.cell, w.oriented, &up);
    let relationships = relate::relationships(&planes, &cylinders, &spheres, ANGLE_TOLERANCE_DEG, tol);
    let dimensions = relate::dimensions(&planes, &cylinders, &spheres, &boxes, &relationships);

    let mut order: Vec<String> = vec![];
    let mut primitives: Vec<Primitive> = vec![];
    primitives.extend(planes.into_iter().map(Primitive::Plane));
    primitives.extend(cylinders.into_iter().map(Primitive::Cylinder));
    primitives.extend(spheres.into_iter().map(Primitive::Sphere));
    order.extend(primitives.iter().map(|p| p.id().to_string()));
    primitives.extend(boxes.into_iter().map(Primitive::Box));

    let grey = [96u8, 96, 96];
    let mut colour = vec![grey; w.len()];
    let mut assigned = 0usize;
    for (at, f) in found.iter().enumerate() {
        let Some(id) = &owner[at] else { continue };
        let slot = order.iter().position(|o| o == id).unwrap_or(0);
        assigned += f.idx.len();
        for i in &f.idx {
            colour[*i as usize] = PALETTE[slot % PALETTE.len()];
        }
    }
    let segments: Vec<DensePoint> = (0..w.len())
        .map(|i| DensePoint { xyz: [w.p[i][0] as f32, w.p[i][1] as f32, w.p[i][2] as f32], normal: [w.n[i][0] as f32, w.n[i][1] as f32, w.n[i][2] as f32], rgb: colour[i], sigma_m: 0. })
        .collect();
    lap("modelSeconds", &mut timings);

    let mut sections = vec![];
    for (i, spec) in opts.sections.iter().enumerate() {
        let cut = section::parse_cut(spec, ground.as_ref().map(|g| (g, &up)))?;
        sections.push(section::section(i, &cut, points, &primitives, w.cell, 0.75 * w.cell));
    }
    lap("sectionSeconds", &mut timings);

    rejected.sort_by(|a, b| b.inliers.cmp(&a.inliers));
    let rejected_count = rejected.len();
    rejected.truncate(40);
    let model = CadModel {
        schema: SCHEMA.into(),
        generator: format!("sight {}", env!("CARGO_PKG_VERSION")),
        units: opts.units.clone(),
        frame: FrameInfo { kind: opts.frame_kind.clone(), up, up_source },
        source: SourceInfo { path: opts.source_path.clone(), points: w.source_points, working_points: w.len(), voxel_size: w.cell, noise_sigma: w.noise, oriented_normals: w.oriented, bounds: Bounds { min: w.lo, max: w.hi } },
        tolerances: Tolerances { distance: tol, min_inliers, angle_deg: ANGLE_TOLERANCE_DEG },
        primitives,
        relationships,
        dimensions,
        sections,
        rejected,
        rejected_count,
        unassigned_fraction: 1. - assigned as f64 / w.len().max(1) as f64,
        exports: Map::new(),
        timings,
    };
    Ok(CadFit { model, segments })
}

/// Round every float to nine significant digits so the file stays compact and diffable.
fn round_floats(v: &mut Value) {
    match v {
        Value::Number(n) if n.is_f64() => {
            let x = n.as_f64().unwrap_or(0.);
            let r: f64 = format!("{x:.8e}").parse().unwrap_or(x);
            *v = json!(if r == 0. { 0. } else { r });
        }
        Value::Array(a) => a.iter_mut().for_each(round_floats),
        Value::Object(o) => o.values_mut().for_each(round_floats),
        _ => {}
    }
}

pub fn to_json(model: &CadModel) -> Result<Value, String> {
    let mut v = serde_json::to_value(model).map_err(|e| format!("cad.json: {e}"))?;
    round_floats(&mut v);
    Ok(v)
}

fn circle(centre: &V3, axis: &V3, r: f64) -> Vec<V3> {
    let (e1, e2) = fit::frame(axis);
    (0..72).map(|i| i as f64 / 72. * std::f64::consts::TAU).map(|a| add(&add(centre, &e1, r * a.cos()), &e2, r * a.sin())).collect()
}

/// Plane outlines, box edges, cylinder rims and sphere great circles, plus every section polyline, in 3D.
pub fn dxf_lines(model: &CadModel) -> Vec<dxf::DxfLine> {
    let mut out = vec![];
    let mut push = |layer: &str, closed: bool, points: Vec<V3>| out.push(dxf::DxfLine { layer: layer.into(), closed, flat: false, points });
    for prim in &model.primitives {
        match prim {
            Primitive::Plane(p) => {
                push(&p.id, true, p.outline3d.outer.clone());
                for h in &p.outline3d.holes {
                    push(&p.id, true, h.clone());
                }
            }
            Primitive::Cylinder(c) => {
                push(&c.id, true, circle(&c.base, &c.axis, c.radius));
                push(&c.id, true, circle(&c.top, &c.axis, c.radius));
                push(&c.id, false, vec![c.base, c.top]);
            }
            Primitive::Sphere(s) => {
                for axis in [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]] {
                    push(&s.id, true, circle(&s.center, &axis, s.radius));
                }
            }
            Primitive::Box(b) => {
                let corner = |x: f64, y: f64, z: f64| add(&add(&add(&b.center, &b.axes[0], x * b.size[0] / 2.), &b.axes[1], y * b.size[1] / 2.), &b.axes[2], z * b.size[2] / 2.);
                let ring = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)];
                for z in [-1., 1.] {
                    push(&b.id, true, ring.iter().map(|(x, y)| corner(*x, *y, z)).collect());
                }
                for (x, y) in ring {
                    push(&b.id, false, vec![corner(x, y, -1.), corner(x, y, 1.)]);
                }
            }
        }
    }
    for s in &model.sections {
        for l in &s.polylines {
            push(&format!("{}-{}", s.id, l.source), l.closed, l.points.clone());
        }
    }
    out
}

/// One section in its own plane coordinates (u, v), as 2D polylines on layers CLOUD and MODEL.
pub fn section_dxf_lines(s: &Section) -> Vec<dxf::DxfLine> {
    s.polylines.iter().map(|l| dxf::DxfLine { layer: l.source.clone(), closed: l.closed, flat: true, points: l.uv.iter().map(|p| [p[0], p[1], 0.]).collect() }).collect()
}

#[derive(Clone, Debug, Default)]
pub struct ExportOptions {
    pub step: bool,
    pub dxf: bool,
    pub ply: bool,
}

fn save(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn file_label(label: &str) -> String {
    label.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).take(40).collect()
}

/// Write `cad.json` and the requested STEP, DXF and segment files into `out`. Every STEP and DXF
/// file is read back and checked before it is reported; a file that fails its check is an error.
pub fn export(fit: &mut CadFit, out: &Path, e: &ExportOptions) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|err| format!("{}: {err}", out.display()))?;
    let start = Instant::now();
    let mut exports = Map::new();
    exports.insert("json".into(), json!(JSON_FILE));
    if e.step {
        let text = step::write_step(&fit.model, "sight-cad");
        let check = step::check_step(&text).map_err(|err| format!("{STEP_FILE} failed its own check: {err}"))?;
        save(&out.join(STEP_FILE), &text)?;
        exports.insert("step".into(), json!({ "path": STEP_FILE, "schema": "AP214 (AUTOMOTIVE_DESIGN)", "entities": check.entities, "solids": check.solids, "openShells": check.open_shells, "faces": check.faces }));
    }
    if e.dxf {
        let text = dxf::write_dxf(&dxf_lines(&fit.model));
        let check = dxf::check_dxf(&text).map_err(|err| format!("{DXF_FILE} failed its own check: {err}"))?;
        save(&out.join(DXF_FILE), &text)?;
        exports.insert("dxf".into(), json!({ "path": DXF_FILE, "version": "R12 (AC1009)", "polylines": check.polylines }));
        let mut files = vec![];
        for s in &fit.model.sections {
            let name = format!("{}-{}.dxf", s.id, file_label(&s.label));
            let text = dxf::write_dxf(&section_dxf_lines(s));
            let check = dxf::check_dxf(&text).map_err(|err| format!("{name} failed its own check: {err}"))?;
            save(&out.join(&name), &text)?;
            files.push(json!({ "section": s.id, "path": name, "polylines": check.polylines }));
        }
        if !files.is_empty() {
            exports.insert("sectionDxf".into(), json!(files));
        }
    }
    if e.ply {
        write_ply(&out.join(SEGMENTS_FILE), &fit.segments, &[])?;
        exports.insert("segments".into(), json!(SEGMENTS_FILE));
    }
    fit.model.exports = exports;
    fit.model.timings.insert("exportSeconds".into(), json!(start.elapsed().as_secs_f64()));
    let v = to_json(&fit.model)?;
    save(&out.join(JSON_FILE), &serde_json::to_string(&v).map_err(|err| err.to_string())?)
}

/// What the command prints: where the files went and one line per primitive.
pub fn summary(model: &CadModel, out: &Path) -> Value {
    let count = |name: &str| model.primitives.iter().filter(|p| matches!((p, name), (Primitive::Plane(_), "plane") | (Primitive::Cylinder(_), "cylinder") | (Primitive::Sphere(_), "sphere") | (Primitive::Box(_), "box"))).count();
    let brief: Vec<Value> = model
        .primitives
        .iter()
        .map(|p| match p {
            Primitive::Plane(p) => json!({ "id": p.id, "inliers": p.inliers, "rms": p.rms, "area": p.area, "size": p.size, "sigmaOffset": p.sigma.offset, "sigmaNormalDeg": p.sigma.normal_deg, "partOf": p.part_of }),
            Primitive::Cylinder(c) => json!({ "id": c.id, "inliers": c.inliers, "rms": c.rms, "radius": c.radius, "sigmaRadius": c.sigma.radius, "height": c.height, "arcDeg": c.arc_deg, "sigmaAxisDeg": c.sigma.axis_deg }),
            Primitive::Sphere(s) => json!({ "id": s.id, "inliers": s.inliers, "rms": s.rms, "radius": s.radius, "sigmaRadius": s.sigma.radius, "coverage": s.coverage }),
            Primitive::Box(b) => json!({ "id": b.id, "inliers": b.inliers, "rms": b.rms, "size": b.size, "sigmaSize": b.sigma.size, "faces": b.faces }),
        })
        .collect();
    let mut v = json!({
        "status": "ok",
        "out": out.display().to_string(),
        "exports": model.exports,
        "units": model.units,
        "workingPoints": model.source.working_points,
        "voxelSize": model.source.voxel_size,
        "tolerance": model.tolerances.distance,
        "minInliers": model.tolerances.min_inliers,
        "counts": { "plane": count("plane"), "cylinder": count("cylinder"), "sphere": count("sphere"), "box": count("box") },
        "primitives": brief,
        "relationships": model.relationships.len(),
        "dimensions": model.dimensions.len(),
        "sections": model.sections.iter().map(|s| json!({ "id": s.id, "label": s.label, "polylines": s.polylines.len() })).collect::<Vec<_>>(),
        "rejected": model.rejected_count,
        "unassignedFraction": model.unassigned_fraction,
        "timings": model.timings,
    });
    round_floats(&mut v);
    v
}

#[derive(Clone, Debug, Default)]
pub struct CadArgs {
    pub input: PathBuf,
    pub out: PathBuf,
    pub export: ExportOptions,
    pub sections: Vec<String>,
    pub min_inliers: Option<usize>,
    pub tolerance: Option<f64>,
    pub voxel: Option<f64>,
    pub max_points: Option<usize>,
    pub units: Option<String>,
}

pub fn parse_args(pos: &[String], flags: &indexmap::IndexMap<String, Option<String>>, argv: &[String]) -> Result<CadArgs, String> {
    const USAGE: &str = "sight cad <cloud.ply | auto-output-dir> --out <dir> [--step] [--dxf] [--ply] [--section axis=value ...] [--min-inliers N] [--tolerance M]";
    let value = |k: &str| flags.get(k).and_then(|v| v.as_deref());
    let input = PathBuf::from(pos.get(1).ok_or_else(|| format!("sight cad: give a cloud or an auto output directory\n  {USAGE}"))?);
    let out = PathBuf::from(value("out").ok_or_else(|| format!("sight cad: give --out <dir>\n  {USAGE}"))?);
    let number = |k: &str| -> Result<Option<f64>, String> {
        match value(k) {
            Some(s) => s.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.).map(Some).ok_or_else(|| format!("--{k} \"{s}\" is not a positive number")),
            None => Ok(None),
        }
    };
    let count = |k: &str| -> Result<Option<usize>, String> {
        match value(k) {
            Some(s) => s.parse::<usize>().ok().filter(|v| *v > 0).map(Some).ok_or_else(|| format!("--{k} \"{s}\" is not a count")),
            None => Ok(None),
        }
    };
    let mut sections: Vec<String> = argv.windows(2).filter(|w| w[0] == "--section").map(|w| w[1].clone()).collect();
    sections.extend(argv.iter().filter_map(|a| a.strip_prefix("--section=").map(str::to_string)));
    let units = match value("units") {
        Some(u @ ("m" | "arbitrary")) => Some(u.to_string()),
        Some(u) => return Err(format!("--units \"{u}\": use m or arbitrary")),
        None => None,
    };
    Ok(CadArgs {
        input,
        out,
        export: ExportOptions { step: flags.contains_key("step"), dxf: flags.contains_key("dxf"), ply: flags.contains_key("ply") },
        sections,
        min_inliers: count("min-inliers")?,
        tolerance: number("tolerance")?,
        voxel: number("voxel")?,
        max_points: count("max-points")?,
        units,
    })
}

fn units_of(frame_kind: &str) -> &'static str {
    if frame_kind == "local" || frame_kind == "reference" {
        "m"
    } else {
        "arbitrary"
    }
}

/// The cloud to read and the frame it is in: a PLY file, or the geometry named by an auto output
/// directory's result.json. A result.json beside a PLY (`result.json`, or `<name>-result.json` for
/// `<name>-dense.ply`) supplies the frame.
fn resolve(input: &Path) -> Result<(PathBuf, String), String> {
    let frame_of = |result: &Path| -> Option<(Value, String)> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(result).ok()?).ok()?;
        let kind = v.get("frame")?.as_str()?.to_string();
        Some((v, kind))
    };
    if input.is_dir() {
        let result = input.join(crate::auto::RESULT_FILE);
        let (v, kind) = frame_of(&result).ok_or_else(|| format!("{}: no readable result.json with a frame; pass the .ply itself", input.display()))?;
        let name = v.pointer("/geometry/path").and_then(|p| p.as_str()).ok_or_else(|| format!("{}: this run produced no geometry", result.display()))?;
        return Ok((input.join(name), kind));
    }
    if !input.is_file() {
        return Err(format!("{}: no such file or directory", input.display()));
    }
    let dir = input.parent().unwrap_or(Path::new("."));
    let name = input.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let mut beside = vec![dir.join(crate::auto::RESULT_FILE)];
    for suffix in ["dense.ply", "sparse.ply"] {
        if let Some(prefix) = name.strip_suffix(suffix) {
            beside.insert(0, dir.join(format!("{prefix}result.json")));
        }
    }
    let kind = beside.iter().find_map(|p| frame_of(p)).map_or("unknown".to_string(), |f| f.1);
    Ok((input.to_path_buf(), kind))
}

pub fn run(args: &CadArgs) -> Result<Value, String> {
    let start = Instant::now();
    let (path, frame_kind) = resolve(&args.input)?;
    let points = cloud::read_ply(&path)?;
    let load = start.elapsed().as_secs_f64();
    let opts = CadOptions {
        tolerance: args.tolerance,
        min_inliers: args.min_inliers,
        voxel: args.voxel,
        max_points: args.max_points.unwrap_or(CadOptions::default().max_points),
        sections: args.sections.clone(),
        units: args.units.clone().unwrap_or_else(|| units_of(&frame_kind).to_string()),
        frame_kind,
        source_path: path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string(),
        ..Default::default()
    };
    let mut fit = fit_cloud(&points, &opts)?;
    fit.model.timings.insert("loadSeconds".into(), json!(load));
    export(&mut fit, &args.out, &args.export)?;
    fit.model.timings.insert("totalSeconds".into(), json!(start.elapsed().as_secs_f64()));
    Ok(summary(&fit.model, &args.out))
}

/// Run at the end of `sight auto --cad`: fit the cloud the pipeline just wrote, export beside it,
/// and return the block that result.json carries under `cad`.
pub fn run_for_auto(points: &[DensePoint], out: &Path, frame_kind: &str, geometry: &str) -> Result<Value, String> {
    let opts = CadOptions { units: units_of(frame_kind).to_string(), frame_kind: frame_kind.to_string(), source_path: geometry.to_string(), ..Default::default() };
    let mut fit = fit_cloud(points, &opts)?;
    export(&mut fit, out, &ExportOptions { step: true, dxf: true, ply: false })?;
    let s = summary(&fit.model, out);
    Ok(json!({ "path": JSON_FILE, "schema": SCHEMA, "step": STEP_FILE, "dxf": DXF_FILE, "units": fit.model.units, "counts": s["counts"], "relationships": s["relationships"], "dimensions": s["dimensions"], "rejected": s["rejected"] }))
}
