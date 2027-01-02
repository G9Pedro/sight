//! Derive drawings, interchange files and a compact summary from a fitted model.
use super::{
    dxf, fit, step, CadFit, CadModel, Primitive, Section, DXF_FILE, JSON_FILE, SEGMENTS_FILE, STEP_FILE,
};
use crate::auto_types::write_ply;
use crate::geom::{add, V3};
use crate::json::{json, Map, Value};
use std::path::Path;
use std::time::Instant;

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

pub fn to_json(model: &CadModel) -> crate::error::Result<Value> {
    let mut v = crate::json::to_value(model).map_err(|e| format!("cad.json: {e}"))?;
    round_floats(&mut v);
    Ok(v)
}

fn circle(centre: &V3, axis: &V3, r: f64) -> Vec<V3> {
    let (e1, e2) = fit::frame(axis);
    (0..72)
        .map(|i| i as f64 / 72. * std::f64::consts::TAU)
        .map(|a| add(&add(centre, &e1, r * a.cos()), &e2, r * a.sin()))
        .collect()
}

pub fn dxf_lines(model: &CadModel) -> Vec<dxf::DxfLine> {
    let mut out = vec![];
    let mut push = |layer: &str, closed: bool, points: Vec<V3>| {
        out.push(dxf::DxfLine { layer: layer.into(), closed, flat: false, points })
    };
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
                let corner = |x: f64, y: f64, z: f64| {
                    add(
                        &add(&add(&b.center, &b.axes[0], x * b.size[0] / 2.), &b.axes[1], y * b.size[1] / 2.),
                        &b.axes[2],
                        z * b.size[2] / 2.,
                    )
                };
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

pub fn section_dxf_lines(s: &Section) -> Vec<dxf::DxfLine> {
    s.polylines
        .iter()
        .map(|l| dxf::DxfLine {
            layer: l.source.clone(),
            closed: l.closed,
            flat: true,
            points: l.uv.iter().map(|p| [p[0], p[1], 0.]).collect(),
        })
        .collect()
}

#[derive(Clone, Debug, Default)]
pub struct ExportOptions {
    pub step: bool,
    pub dxf: bool,
    pub ply: bool,
}

fn save(path: &Path, text: &str) -> crate::error::Result<()> {
    std::fs::write(path, text).map_err(|e| crate::Error::io(path, e))
}

fn file_label(label: &str) -> String {
    label
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' })
        .take(40)
        .collect()
}

pub fn export(fit: &mut CadFit, out: &Path, e: &ExportOptions) -> crate::error::Result<()> {
    std::fs::create_dir_all(out).map_err(|err| format!("{}: {err}", out.display()))?;
    let start = Instant::now();
    let mut exports = Map::new();
    exports.insert("json".into(), json!(JSON_FILE));
    if e.step {
        let text = step::write_step(&fit.model, "sight-cad");
        let check =
            step::check_step(&text).map_err(|err| format!("{STEP_FILE} failed its own check: {err}"))?;
        save(&out.join(STEP_FILE), &text)?;
        exports.insert("step".into(), json!({ "path": STEP_FILE, "schema": "AP214 (AUTOMOTIVE_DESIGN)", "entities": check.entities, "solids": check.solids, "openShells": check.open_shells, "faces": check.faces }));
    }
    if e.dxf {
        let text = dxf::write_dxf(&dxf_lines(&fit.model));
        let check = dxf::check_dxf(&text).map_err(|err| format!("{DXF_FILE} failed its own check: {err}"))?;
        save(&out.join(DXF_FILE), &text)?;
        exports.insert(
            "dxf".into(),
            json!({ "path": DXF_FILE, "version": "R12 (AC1009)", "polylines": check.polylines }),
        );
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
    save(&out.join(JSON_FILE), &crate::json::to_string(&v).map_err(|err| err.to_string())?)
}

pub fn summary(model: &CadModel, out: &Path) -> Value {
    let count = |name: &str| {
        model
            .primitives
            .iter()
            .filter(|p| {
                matches!(
                    (p, name),
                    (Primitive::Plane(_), "plane")
                        | (Primitive::Cylinder(_), "cylinder")
                        | (Primitive::Sphere(_), "sphere")
                        | (Primitive::Box(_), "box")
                )
            })
            .count()
    };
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
        "frame": model.frame,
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
        "rejectedByReason": model.rejected_by_reason,
        "searchStop": model.search_stop,
        "unassignedFraction": model.unassigned_fraction,
        "solids": super::solids::brief(&model.solids),
        "timings": model.timings,
    });
    round_floats(&mut v);
    v
}
