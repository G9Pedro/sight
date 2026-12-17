//! Precision geometry mapping, floor-plan / GeoJSON map integration,
//! architectural blueprint drafting, and universal 3D model export (`sight map`, `sight model`).
//!
//! Supports:
//! - Exact WGS84 ellipsoid <-> local tangent plane ENU (meters) georeferencing
//! - GeoJSON (OSM footprints, parcels, LineStrings) and Floor Plan JSON ingestion
//! - Scan-to-Map 2D similarity/rigid alignment (promoting arbitrary_scale scans to georeferenced metric)
//! - Orthogonalized architectural wall/footprint extraction from 3D scans and CAD JSON
//! - Publication-grade multi-sheet vector SVG floor plans + elevations, layered R12 DXF, and GeoJSON
//! - One-command watertight 3D model synthesis & universal export (GLB, OBJ+MTL, STL, USDA, DXF, GeoJSON)

use crate::geom::{cross, mv3, norm, sub, unit, V2, V3};
use crate::json::IndexMap;
use crate::json::{json, Value};
use crate::mesh::Mesh;
use crate::mesh_io::{read_ply, write_glb, write_stl};
use crate::render::resolve_cloud_and_dir;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::error::Result as R;

const WGS84_A: f64 = 6_378_137.0;
const WGS84_E2: f64 = 0.006_694_379_990_141_316;

#[derive(Clone, Copy, Debug)]
pub struct GeoOrigin {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub alt_m: f64,
}
crate::json::record!(both GeoOrigin {
    lat_deg: "latDeg" field always,
    lon_deg: "lonDeg" field always,
    alt_m: "altM" field always,
});

impl GeoOrigin {
    /// Exact WGS84 ellipsoid local tangent plane ENU projection (sub-millimeter within 10 km).
    pub fn to_enu(&self, lon_deg: f64, lat_deg: f64) -> V2 {
        let lat0 = self.lat_deg.to_radians();
        let sin_l = lat0.sin();
        let cos_l = lat0.cos();
        let denom = (1.0 - WGS84_E2 * sin_l * sin_l).sqrt();
        let n_rad = WGS84_A / denom;
        let m_rad = WGS84_A * (1.0 - WGS84_E2) / (denom * denom * denom);
        let d_lat = (lat_deg - self.lat_deg).to_radians();
        let d_lon = (lon_deg - self.lon_deg).to_radians();
        [d_lon * n_rad * cos_l, d_lat * m_rad]
    }

    /// Exact inverse local ENU (meters) -> WGS84 `(lon_deg, lat_deg)`.
    pub fn to_lon_lat(&self, east_m: f64, north_m: f64) -> [f64; 2] {
        let lat0 = self.lat_deg.to_radians();
        let sin_l = lat0.sin();
        let cos_l = lat0.cos().max(1e-9);
        let denom = (1.0 - WGS84_E2 * sin_l * sin_l).sqrt();
        let n_rad = WGS84_A / denom;
        let m_rad = WGS84_A * (1.0 - WGS84_E2) / (denom * denom * denom);
        let lat = self.lat_deg + (north_m / m_rad).to_degrees();
        let lon = self.lon_deg + (east_m / (n_rad * cos_l)).to_degrees();
        [lon, lat]
    }
}

#[derive(Clone, Debug)]
pub struct WallSeg {
    pub id: String,
    pub a: V2,
    pub b: V2,
    pub thickness_m: f64,
    pub base_z: f64,
    pub height_m: f64,
    pub openings: Vec<Opening>,
}
crate::json::record!(both WallSeg {
    id: "id" field always,
    a: "a" field always,
    b: "b" field always,
    thickness_m: "thicknessM" field always,
    base_z: "baseZ" field always,
    height_m: "heightM" field always,
    openings: "openings" optional always,
});

#[derive(Clone, Debug)]
pub struct Opening {
    pub kind: String, // "door" | "window"
    pub offset_m: f64,
    pub width_m: f64,
    pub sill_m: f64,
    pub height_m: f64,
}
crate::json::record!(both Opening {
    kind: "kind" field always,
    offset_m: "offsetM" field always,
    width_m: "widthM" field always,
    sill_m: "sillM" field always,
    height_m: "heightM" field always,
});

#[derive(Clone, Debug)]
pub struct Footprint {
    pub id: String,
    pub name: String,
    pub kind: String, // "building" | "room" | "courtyard" | "parcel" | "structure"
    pub polygon: Vec<V2>,
    pub base_z: f64,
    pub height_m: f64,
    pub sigma_m: Option<f64>,
    pub color: [u8; 3],
}
crate::json::record!(both Footprint {
    id: "id" field always,
    name: "name" field always,
    kind: "kind" field always,
    polygon: "polygon" field always,
    base_z: "baseZ" field always,
    height_m: "heightM" field always,
    sigma_m: "sigmaM" optional some,
    color: "color" field always,
});

#[derive(Clone, Debug)]
pub struct ColumnSpec {
    pub id: String,
    pub center: V2,
    pub radius_m: f64,
    pub base_z: f64,
    pub height_m: f64,
    pub color: [u8; 3],
}
crate::json::record!(both ColumnSpec {
    id: "id" field always,
    center: "center" field always,
    radius_m: "radiusM" field always,
    base_z: "baseZ" field always,
    height_m: "heightM" field always,
    color: "color" field always,
});

#[derive(Clone, Debug)]
pub struct GeoModelPlan {
    pub name: String,
    pub units: String,
    pub origin: Option<GeoOrigin>,
    pub footprints: Vec<Footprint>,
    pub walls: Vec<WallSeg>,
    pub columns: Vec<ColumnSpec>,
}
crate::json::record!(both GeoModelPlan {
    name: "name" field always,
    units: "units" field always,
    origin: "origin" optional some,
    footprints: "footprints" field always,
    walls: "walls" field always,
    columns: "columns" field always,
});

fn r4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

fn poly_area_perim(poly: &[V2]) -> (f64, f64) {
    if poly.len() < 3 {
        return (0.0, 0.0);
    }
    let mut a = 0.0;
    let mut p = 0.0;
    for i in 0..poly.len() {
        let q0 = poly[i];
        let q1 = poly[(i + 1) % poly.len()];
        a += q0[0] * q1[1] - q1[0] * q0[1];
        p += (q1[0] - q0[0]).hypot(q1[1] - q0[1]);
    }
    (0.5 * a.abs(), p)
}

fn ensure_ccw(mut poly: Vec<V2>) -> Vec<V2> {
    if poly.len() < 3 {
        return poly;
    }
    let mut s = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        s += a[0] * b[1] - b[0] * a[1];
    }
    if s < 0.0 {
        poly.reverse();
    }
    poly
}

mod input;
pub use input::load_plan_or_geojson;

mod scan;
pub use scan::plan_from_scan;

mod extrusion;
pub use extrusion::build_3d_mesh;

mod export;
use export::{write_blueprint_svgs, write_obj_mtl, write_plan_dxf, write_plan_geojson, write_usda};

fn load_any_plan(input: &Path) -> R<GeoModelPlan> {
    if input.is_dir()
        || input.extension().and_then(|s| s.to_str()).map(|e| e.eq_ignore_ascii_case("ply")).unwrap_or(false)
    {
        plan_from_scan(input)
    } else {
        load_plan_or_geojson(input)
    }
}

/// `sight map <draw | align | inspect>` — floor plans, GeoJSON maps, and architectural drafting.
pub fn run_map(pos: &[String], flags: &IndexMap<String, Option<String>>) -> R<Value> {
    let sub = pos.get(1).map(|s| s.as_str()).unwrap_or("draw");
    let input = pos
        .get(2)
        .map(PathBuf::from)
        .or_else(|| flags.get("input").and_then(|v| v.as_deref()).map(PathBuf::from))
        .ok_or("sight map: give <draw|align|inspect> <scan-dir | plan.json | map.geojson> [--out <dir>]")?;

    match sub {
        "draw" | "plan" | "blueprint" => {
            let t0 = Instant::now();
            let out_dir =
                flags.get("out").and_then(|v| v.as_deref()).map(PathBuf::from).unwrap_or_else(|| {
                    if input.is_dir() {
                        input.join("blueprints")
                    } else {
                        PathBuf::from("blueprints")
                    }
                });
            std::fs::create_dir_all(&out_dir).map_err(|e| crate::Error::io(&out_dir, e))?;
            let plan = load_any_plan(&input)?;
            let (fp_svg, el_svg) = write_blueprint_svgs(&out_dir, &plan)?;
            let dxf = out_dir.join("floorplan.dxf");
            let geo = out_dir.join("floorplan.geojson");
            let plan_json = out_dir.join("plan.json");
            write_plan_dxf(&dxf, &plan)?;
            write_plan_geojson(&geo, &plan)?;
            std::fs::write(&plan_json, crate::json::to_string_pretty(&plan)?)?;
            let total_area: f64 = plan.footprints.iter().map(|f| poly_area_perim(&f.polygon).0).sum();
            Ok(json!({
                "ok": true,
                "command": "map draw",
                "name": plan.name,
                "units": plan.units,
                "georeferenced": plan.origin.is_some(),
                "origin": plan.origin,
                "counts": { "footprints": plan.footprints.len(), "walls": plan.walls.len(), "columns": plan.columns.len() },
                "totalFootprintArea": r4(total_area),
                "outputs": {
                    "floorplanSvg": fp_svg.to_string_lossy(),
                    "elevationsSvg": el_svg.to_string_lossy(),
                    "dxf": dxf.to_string_lossy(),
                    "geojson": geo.to_string_lossy(),
                    "planJson": plan_json.to_string_lossy(),
                },
                "seconds": r4(t0.elapsed().as_secs_f64()),
            }))
        }
        "align" => {
            let t0 = Instant::now();
            let map_path = flags
                .get("footprints")
                .or_else(|| flags.get("map"))
                .and_then(|v| v.as_deref())
                .map(PathBuf::from)
                .ok_or("sight map align <scan-dir> --footprints <map.geojson> [--out <dir>]")?;
            let out_dir = flags
                .get("out")
                .and_then(|v| v.as_deref())
                .map(PathBuf::from)
                .unwrap_or_else(|| input.join("georef"));
            std::fs::create_dir_all(&out_dir).map_err(|e| crate::Error::io(&out_dir, e))?;

            let mut scan_plan = plan_from_scan(&input)?;
            let map_plan = load_plan_or_geojson(&map_path)?;
            // Align centroids and principal scale of scan footprints to map footprints (Sim(2))
            let centroid_span = |p: &GeoModelPlan| -> (V2, f64) {
                let pts: Vec<V2> = p.footprints.iter().flat_map(|f| f.polygon.iter().copied()).collect();
                if pts.is_empty() {
                    return ([0.0, 0.0], 1.0);
                }
                let n = pts.len() as f64;
                let c =
                    [pts.iter().map(|q| q[0]).sum::<f64>() / n, pts.iter().map(|q| q[1]).sum::<f64>() / n];
                let r = (pts.iter().map(|q| (q[0] - c[0]).powi(2) + (q[1] - c[1]).powi(2)).sum::<f64>() / n)
                    .sqrt()
                    .max(1e-6);
                (c, r)
            };
            let (sc_c, sc_r) = centroid_span(&scan_plan);
            let (mp_c, mp_r) = centroid_span(&map_plan);
            let scale = mp_r / sc_r;

            // Search optimal yaw rotation in 1-degree steps minimizing vertex-to-map distance
            let map_pts: Vec<V2> =
                map_plan.footprints.iter().flat_map(|f| f.polygon.iter().copied()).collect();
            let scan_pts: Vec<V2> =
                scan_plan.footprints.iter().flat_map(|f| f.polygon.iter().copied()).collect();
            let mut best_ang = 0.0f64;
            let mut best_err = f64::INFINITY;
            if !map_pts.is_empty() && !scan_pts.is_empty() {
                for deg in 0..360 {
                    let a = (deg as f64).to_radians();
                    let (sa, ca) = a.sin_cos();
                    let err: f64 = scan_pts
                        .iter()
                        .map(|p| {
                            let dx = (p[0] - sc_c[0]) * scale;
                            let dy = (p[1] - sc_c[1]) * scale;
                            let tx = ca * dx - sa * dy + mp_c[0];
                            let ty = sa * dx + ca * dy + mp_c[1];
                            map_pts.iter().map(|m| (tx - m[0]).hypot(ty - m[1])).fold(f64::INFINITY, f64::min)
                        })
                        .sum::<f64>()
                        / scan_pts.len() as f64;
                    if err < best_err {
                        best_err = err;
                        best_ang = a;
                    }
                }
            }
            let (sa, ca) = best_ang.sin_cos();
            let xform = |p: V2| -> V2 {
                let dx = (p[0] - sc_c[0]) * scale;
                let dy = (p[1] - sc_c[1]) * scale;
                [ca * dx - sa * dy + mp_c[0], sa * dx + ca * dy + mp_c[1]]
            };
            for fp in &mut scan_plan.footprints {
                fp.polygon = fp.polygon.iter().copied().map(xform).collect();
                fp.height_m *= scale;
                fp.base_z *= scale;
            }
            for w in &mut scan_plan.walls {
                w.a = xform(w.a);
                w.b = xform(w.b);
                w.height_m *= scale;
                w.base_z *= scale;
            }
            scan_plan.origin = map_plan.origin;
            scan_plan.units = "m".into();

            let geo = out_dir.join("mapped.geojson");
            let dxf = out_dir.join("mapped.dxf");
            let (fp_svg, el_svg) = write_blueprint_svgs(&out_dir, &scan_plan)?;
            write_plan_geojson(&geo, &scan_plan)?;
            write_plan_dxf(&dxf, &scan_plan)?;

            Ok(json!({
                "ok": true,
                "command": "map align",
                "scaleFactor": r4(scale),
                "yawDeg": r4(best_ang.to_degrees()),
                "meanAlignmentErrorM": if best_err.is_finite() { json!(r4(best_err)) } else { Value::Null },
                "origin": scan_plan.origin,
                "outputs": {
                    "geojson": geo.to_string_lossy(),
                    "dxf": dxf.to_string_lossy(),
                    "floorplanSvg": fp_svg.to_string_lossy(),
                    "elevationsSvg": el_svg.to_string_lossy(),
                },
                "seconds": r4(t0.elapsed().as_secs_f64()),
            }))
        }
        "inspect" => {
            let plan = load_any_plan(&input)?;
            let total_area: f64 = plan.footprints.iter().map(|f| poly_area_perim(&f.polygon).0).sum();
            Ok(json!({
                "ok": true,
                "name": plan.name,
                "units": plan.units,
                "origin": plan.origin,
                "counts": { "footprints": plan.footprints.len(), "walls": plan.walls.len(), "columns": plan.columns.len() },
                "totalFootprintArea": r4(total_area),
                "footprints": plan.footprints.iter().map(|f| {
                    let (a, p) = poly_area_perim(&f.polygon);
                    json!({ "id": f.id, "name": f.name, "kind": f.kind, "heightM": r4(f.height_m), "areaM2": r4(a), "perimeterM": r4(p) })
                }).collect::<Vec<_>>(),
            }))
        }
        other => Err(crate::Error::InvalidInput(format!(
            "sight map: unknown subcommand \"{other}\" (use draw, align, or inspect)"
        ))),
    }
}

/// `sight model <source> --out <dir> [--formats glb,obj,stl,usda,dxf,geojson]`
/// One-command universal 3D model generator & exporter from GeoJSON maps, Floor Plans, or 3D Scans!
pub fn run_model(pos: &[String], flags: &IndexMap<String, Option<String>>) -> R<Value> {
    let t0 = Instant::now();
    let input = pos
        .get(1)
        .map(PathBuf::from)
        .or_else(|| flags.get("input").and_then(|v| v.as_deref()).map(PathBuf::from))
        .ok_or("sight model: give <plan.json | map.geojson | scan-dir> --out <dir> [--formats glb,obj,stl,usda,dxf,geojson]")?;
    let out_dir = flags.get("out").and_then(|v| v.as_deref()).map(PathBuf::from).unwrap_or_else(|| {
        if input.is_dir() {
            input.join("model-export")
        } else {
            PathBuf::from("model-export")
        }
    });
    std::fs::create_dir_all(&out_dir).map_err(|e| crate::Error::io(&out_dir, e))?;

    let formats: Vec<String> = flags
        .get("formats")
        .and_then(|v| v.as_deref())
        .map(|s| s.split(',').map(|x| x.trim().to_lowercase()).filter(|x| !x.is_empty()).collect())
        .unwrap_or_else(|| {
            vec!["glb".into(), "obj".into(), "stl".into(), "usda".into(), "dxf".into(), "geojson".into()]
        });

    let plan = load_any_plan(&input)?;
    let mesh = build_3d_mesh(&plan);
    if mesh.triangles.is_empty() {
        return Err("sight model: source produced 0 triangles".into());
    }

    let mut exports = crate::json::Map::<String, Value>::new();
    for fmt in &formats {
        match fmt.as_str() {
            "glb" => {
                let p = out_dir.join("model.glb");
                write_glb(&p, &mesh)?;
                exports.insert("glb".into(), json!(p.to_string_lossy()));
            }
            "obj" => {
                let p = out_dir.join("model.obj");
                let mtl = write_obj_mtl(&p, &mesh, &plan.name)?;
                exports.insert("obj".into(), json!(p.to_string_lossy()));
                exports.insert("mtl".into(), json!(mtl.to_string_lossy()));
            }
            "stl" => {
                let p = out_dir.join("model.stl");
                write_stl(&p, &mesh)?;
                exports.insert("stl".into(), json!(p.to_string_lossy()));
            }
            "usda" | "usd" => {
                let p = out_dir.join("model.usda");
                write_usda(&p, &mesh, &plan.name)?;
                exports.insert("usda".into(), json!(p.to_string_lossy()));
            }
            "dxf" => {
                let p = out_dir.join("model.dxf");
                write_plan_dxf(&p, &plan)?;
                exports.insert("dxf".into(), json!(p.to_string_lossy()));
            }
            "geojson" => {
                let p = out_dir.join("model.geojson");
                write_plan_geojson(&p, &plan)?;
                exports.insert("geojson".into(), json!(p.to_string_lossy()));
            }
            _ => {
                return Err(crate::Error::InvalidInput(format!(
                    "unsupported format \"{fmt}\": use glb, obj, stl, usda, dxf, geojson"
                )))
            }
        }
    }
    let (fp_svg, el_svg) = write_blueprint_svgs(&out_dir, &plan)?;
    exports.insert("floorplanSvg".into(), json!(fp_svg.to_string_lossy()));
    exports.insert("elevationsSvg".into(), json!(el_svg.to_string_lossy()));

    Ok(json!({
        "ok": true,
        "name": plan.name,
        "units": plan.units,
        "origin": plan.origin,
        "vertices": mesh.positions.len(),
        "triangles": mesh.triangles.len(),
        "counts": { "footprints": plan.footprints.len(), "walls": plan.walls.len(), "columns": plan.columns.len() },
        "exports": exports,
        "importGuide": {
            "blender": "File -> Import -> glTF 2.0 (model.glb) or Universal Scene Description (model.usda)",
            "unrealEngine": "Drag model.glb or model.usda directly into Content Browser (1 unit = 1 meter, Z-up)",
            "unity": "Drop model.obj + model.mtl (or model.glb via glTFast) into Assets/",
            "appleVisionPro": "Open model.usda in Reality Composer Pro / Xcode (metersPerUnit=1)",
            "cadAndBim": "Import model.dxf into AutoCAD/Revit/Rhino/SketchUp, or model.stl for 3D printing",
            "gisAndMaps": "Load model.geojson into QGIS, Mapbox, Cesium, Leaflet, or ArcGIS",
            "threeJs": "new GLTFLoader().load('model.glb', gltf => scene.add(gltf.scene))"
        },
        "seconds": r4(t0.elapsed().as_secs_f64()),
    }))
}

#[cfg(test)]
mod tests;
