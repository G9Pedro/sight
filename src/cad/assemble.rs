//! Convert fitted supports into oriented primitives and assemble their relationships.
use super::fit::Shape;
use super::frame::{self, SceneContext};
use super::model::{
    Bounds, CadModel, CylinderPrim, CylinderSigma, FrameInfo, PlaneOutline, PlaneOutline3, PlanePrim,
    PlaneSigma, Primitive, SourceInfo, SpherePrim, SphereSigma, Tolerances,
};
use super::reject::{self, Reason, Rejected};
use super::{cloud, detect, outline, relate, section, ANGLE_TOLERANCE_DEG, SCHEMA};
use crate::auto_types::DensePoint;
use crate::geom::{add, cross, dot, sub, unit, V2, V3};
use crate::json::{json, Map, Value};
use cloud::Work;
use detect::Found;
use std::time::Instant;

const SOLID_ARC_DEG: f64 = 270.;

#[derive(Clone, Debug)]
pub struct CadOptions {
    pub tolerance: Option<f64>,
    pub min_inliers: Option<usize>,
    pub voxel: Option<f64>,
    pub max_points: usize,
    pub sections: Vec<String>,
    pub seed: u64,
    pub units: String,
    pub frame_kind: String,
    pub source_path: String,
    /// Up axis to use as given.
    pub up: Option<V3>,
    /// Capture orientation and cameras, used to choose up.
    pub scene: Option<SceneContext>,
    /// Box in which to look for solid candidates.
    pub roi: Option<(V3, V3)>,
}

impl Default for CadOptions {
    fn default() -> Self {
        CadOptions {
            tolerance: None,
            min_inliers: None,
            voxel: None,
            max_points: 300_000,
            sections: vec![],
            seed: 7,
            units: "arbitrary".into(),
            frame_kind: "unknown".into(),
            source_path: String::new(),
            up: None,
            scene: None,
            roi: None,
        }
    }
}

pub struct CadFit {
    pub model: CadModel,
    pub segments: Vec<DensePoint>,
}

fn neg(v: &V3) -> V3 {
    [-v[0], -v[1], -v[2]]
}

fn tally(w: &Work, idx: &[u32]) -> ([u8; 3], usize) {
    let (mut sum, mut total) = ([0f64; 3], 0f64);
    for i in idx {
        let c = w.count[*i as usize] as f64;
        for (k, total) in sum.iter_mut().enumerate() {
            *total += c * w.rgb[*i as usize][k] as f64;
        }
        total += c;
    }
    let t = total.max(1.);
    ([(sum[0] / t).round() as u8, (sum[1] / t).round() as u8, (sum[2] / t).round() as u8], total as usize)
}

pub(super) fn build_plane(w: &Work, f: &Found) -> crate::error::Result<(PlanePrim, Vec<V3>)> {
    plane_with_boundary(w, f, &[])
}

pub(super) fn plane_with_boundary(
    w: &Work,
    f: &Found,
    boundary: &[u32],
) -> crate::error::Result<(PlanePrim, Vec<V3>)> {
    let Shape::Plane { n, .. } = f.fit.shape else { return Err("not a plane".into()) };
    let facing: f64 = f.idx.iter().map(|i| dot(&w.n[*i as usize], &n)).sum();
    let normal = if w.oriented && facing < 0. { neg(&n) } else { n };
    let u = unit(&add(&f.fit.axes[0], &normal, -dot(&f.fit.axes[0], &normal)));
    let v = cross(&normal, &u);
    let point = f.fit.center;
    let points: Vec<V3> = f.idx.iter().map(|i| w.p[*i as usize]).collect();
    let flat: Vec<V2> = points
        .iter()
        .chain(boundary.iter().map(|&i| &w.p[i as usize]))
        .map(|p| [dot(&sub(p, &point), &u), dot(&sub(p, &point), &v)])
        .collect();
    let mut o =
        outline::trace(&flat, 2. * w.cell).ok_or("inliers do not form a region with a clean boundary")?;
    if !boundary.is_empty() {
        outline::panel::stabilize(&mut o);
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in &o.outer {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let (a, b) = (hi[0] - lo[0], hi[1] - lo[1]);
    let lift =
        |ring: &Vec<V2>| -> Vec<V3> { ring.iter().map(|q| add(&add(&point, &u, q[0]), &v, q[1])).collect() };
    let outline3d = PlaneOutline3 { outer: lift(&o.outer), holes: o.holes.iter().map(lift).collect() };
    let (color, source_points) = tally(w, &f.idx);
    let prim = PlanePrim {
        id: String::new(),
        inliers: f.idx.len(),
        source_points,
        boundary_points: (!boundary.is_empty()).then_some(boundary.len()),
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
        sigma: PlaneSigma {
            offset: f.fit.sigma_size * f.inflation,
            normal_deg: (f.fit.sigma_angle * f.inflation).to_degrees(),
            outline: o.cell / 2.,
        },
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
        sigma: SphereSigma {
            center: f.fit.sigma_position * f.inflation,
            radius: f.fit.sigma_size * f.inflation,
        },
    })
}

const PALETTE: [[u8; 3]; 10] = [
    [230, 80, 60],
    [60, 140, 230],
    [70, 190, 90],
    [240, 180, 40],
    [160, 90, 220],
    [40, 200, 200],
    [240, 120, 180],
    [150, 200, 50],
    [250, 140, 60],
    [110, 110, 240],
];

pub fn fit_cloud(points: &[DensePoint], opts: &CadOptions) -> crate::error::Result<CadFit> {
    let mut timings = Map::new();
    let mut clock = Instant::now();
    let mut lap = |name: &str, timings: &mut Map<String, Value>| {
        timings.insert(name.into(), json!(clock.elapsed().as_secs_f64()));
        clock = Instant::now();
    };
    if let Some(t) = opts.tolerance {
        if t <= 0. || !t.is_finite() {
            return Err(crate::Error::InvalidInput(format!("--tolerance {t} must be a positive length")));
        }
    }
    if let Some(up) = opts.up.filter(|u| frame::direction(u).is_none()) {
        return Err(crate::Error::InvalidInput(format!("up {up:?} must be a nonzero direction")));
    }
    let w = cloud::build(points, opts.voxel, opts.max_points.max(1000))?;
    lap("voxelSeconds", &mut timings);
    let tol = opts.tolerance.unwrap_or_else(|| (3. * w.noise).clamp(0.1 * w.cell, 1.5 * w.cell));
    let min_inliers = opts.min_inliers.unwrap_or_else(|| (w.len() / 400).max(50)).max(12);
    let par = detect::Params {
        tol,
        min_inliers,
        cos_strict: 25f64.to_radians().cos(),
        cos_loose: 40f64.to_radians().cos(),
        seed: opts.seed,
    };
    let detect::Detection { mut found, mut rejected, stop } =
        detect::search(&w, &par, opts.tolerance.is_none());
    let boundaries = if opts.tolerance.is_none() {
        detect::footprints(&w, &par, &mut found, &mut rejected)
    } else {
        Vec::new()
    };
    lap("detectSeconds", &mut timings);

    let mut planes: Vec<(PlanePrim, Vec<V3>, usize)> = vec![];
    for (at, f) in found.iter().enumerate() {
        if f.fit.shape.kind() != 0 {
            continue;
        }
        match plane_with_boundary(&w, f, boundaries.get(at).map_or(&[], Vec::as_slice)) {
            Ok((p, pts)) => planes.push((p, pts, at)),
            Err(reason) => rejected.push(Rejected {
                kind: "plane",
                code: Reason::NoOutline,
                reason: reason.to_string(),
                inliers: f.idx.len(),
                rms: f.fit.rms,
            }),
        }
    }
    planes.sort_by(|a, b| b.0.area.total_cmp(&a.0.area));
    let mut owner: Vec<Option<String>> = vec![None; found.len()];
    for (i, p) in planes.iter_mut().enumerate() {
        p.0.id = format!("plane-{}", i + 1);
        owner[p.2] = Some(p.0.id.clone());
    }
    let ranked: Vec<&PlanePrim> = planes.iter().map(|p| &p.0).collect();
    let frame::Frame { up, source: up_source, method: up_method, confidence: up_confidence, ground } =
        frame::choose(opts.up, opts.scene.as_ref(), &ranked, &found, &w);
    let mut cylinders: Vec<(CylinderPrim, usize)> =
        found.iter().enumerate().filter_map(|(at, f)| build_cylinder(&w, f, &up).map(|c| (c, at))).collect();
    cylinders.sort_by_key(|b| std::cmp::Reverse(b.0.inliers));
    for (i, c) in cylinders.iter_mut().enumerate() {
        c.0.id = format!("cylinder-{}", i + 1);
        owner[c.1] = Some(c.0.id.clone());
    }
    let mut spheres: Vec<(SpherePrim, usize)> =
        found.iter().enumerate().filter_map(|(at, f)| build_sphere(&w, f).map(|s| (s, at))).collect();
    spheres.sort_by_key(|b| std::cmp::Reverse(b.0.inliers));
    for (i, s) in spheres.iter_mut().enumerate() {
        s.0.id = format!("sphere-{}", i + 1);
        owner[s.1] = Some(s.0.id.clone());
    }
    let plane_points: Vec<Vec<V3>> = planes.iter().map(|p| p.1.clone()).collect();
    let mut planes: Vec<PlanePrim> = planes.into_iter().map(|p| p.0).collect();
    let cylinders: Vec<CylinderPrim> = cylinders.into_iter().map(|c| c.0).collect();
    let spheres: Vec<SpherePrim> = spheres.into_iter().map(|s| s.0).collect();
    let (boxes, missed) = relate::assemble(&mut planes, &plane_points, w.cell, w.oriented, &up);
    rejected.extend(missed);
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
        .map(|i| DensePoint {
            xyz: [w.p[i][0] as f32, w.p[i][1] as f32, w.p[i][2] as f32],
            normal: [w.n[i][0] as f32, w.n[i][1] as f32, w.n[i][2] as f32],
            rgb: colour[i],
            sigma_m: 0.,
        })
        .collect();
    lap("modelSeconds", &mut timings);

    let mut sections = vec![];
    for (i, spec) in opts.sections.iter().enumerate() {
        let cut = section::parse_cut(spec, ground.as_ref().map(|g| (g, &up)))?;
        sections.push(section::section(i, &cut, points, &primitives, w.cell, 0.75 * w.cell));
    }
    lap("sectionSeconds", &mut timings);

    let scene = opts.scene.as_ref();
    let solids = super::solids::fit(
        points,
        &super::solids::Request {
            up,
            up_unsigned: up_method == frame::UP_LARGEST_PLANE,
            views: scene.map_or(&[], |s| s.views.as_slice()),
            half_view: scene.and_then(|s| s.half_view),
            // Only a focus where the optical axes meet marks the subject.
            focus: scene
                .and_then(|s| s.scene.as_ref())
                .filter(|s| s.focus_method == crate::orient::FOCUS_AXES)
                .map(|s| s.focus),
            roi: opts.roi,
            min_points: opts.min_inliers,
            seed: opts.seed,
        },
    );
    lap("solidsSeconds", &mut timings);

    let rejected = reject::summarize(rejected);
    let model = CadModel {
        schema: SCHEMA.into(),
        generator: format!("sight {}", env!("CARGO_PKG_VERSION")),
        units: opts.units.clone(),
        frame: FrameInfo { kind: opts.frame_kind.clone(), up, up_source, up_method, up_confidence },
        source: SourceInfo {
            path: opts.source_path.clone(),
            points: w.source_points,
            working_points: w.len(),
            voxel_size: w.cell,
            noise_sigma: w.noise,
            oriented_normals: w.oriented,
            bounds: Bounds { min: w.lo, max: w.hi },
        },
        tolerances: Tolerances { distance: tol, min_inliers, angle_deg: ANGLE_TOLERANCE_DEG },
        primitives,
        relationships,
        dimensions,
        sections,
        rejected: rejected.listed,
        rejected_count: rejected.count,
        rejected_by_reason: rejected.histogram,
        search_stop: stop,
        unassigned_fraction: 1. - assigned as f64 / w.len().max(1) as f64,
        solids,
        exports: Map::new(),
        timings,
    };
    Ok(CadFit { model, segments })
}
