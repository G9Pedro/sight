//! Fit point clouds and export CAD documents. The CLI and automatic pipeline share these entry points.
mod assemble;
mod model;
mod output;

pub mod cloud;
pub mod detect;
pub mod dxf;
pub mod fit;
pub mod outline;
pub mod relate;
pub mod section;
pub mod step;
use crate::auto_types::DensePoint;
use crate::json::{json, Value};
use assemble::build_plane;
pub use assemble::{fit_cloud, CadFit, CadOptions};
pub use model::{
    Bounds, BoxPrim, BoxSigma, CadModel, CylinderPrim, CylinderSigma, Dimension, FrameInfo, PlaneOutline,
    PlaneOutline3, PlanePrim, PlaneSigma, Polyline, Primitive, RejectedFit, Relationship, Section,
    SourceInfo, SpherePrim, SphereSigma, Tolerances,
};
pub use output::{dxf_lines, export, section_dxf_lines, summary, to_json, ExportOptions};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const SCHEMA: &str = "sight.cad/1";
pub const JSON_FILE: &str = "cad.json";
pub const STEP_FILE: &str = "cad.step";
pub const DXF_FILE: &str = "cad.dxf";
pub const SEGMENTS_FILE: &str = "cad-segments.ply";
pub const ANGLE_TOLERANCE_DEG: f64 = 3.;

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

pub fn parse_args(
    pos: &[String],
    flags: &crate::json::IndexMap<String, Option<String>>,
    argv: &[String],
) -> crate::error::Result<CadArgs> {
    let usage = crate::command_spec::cad_usage();
    let value = |k: &str| flags.get(k).and_then(|v| v.as_deref());
    let input = PathBuf::from(
        pos.get(1)
            .ok_or_else(|| format!("sight cad: give a cloud or an auto output directory\n  {usage}"))?,
    );
    let out = PathBuf::from(value("out").ok_or_else(|| format!("sight cad: give --out <dir>\n  {usage}"))?);
    let number = |k: &str| -> crate::error::Result<Option<f64>> {
        match value(k) {
            Some(s) => Ok(s
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.)
                .map(Some)
                .ok_or_else(|| format!("--{k} \"{s}\" is not a positive number"))?),
            None => Ok(None),
        }
    };
    let count = |k: &str| -> crate::error::Result<Option<usize>> {
        match value(k) {
            Some(s) => Ok(s
                .parse::<usize>()
                .ok()
                .filter(|v| *v > 0)
                .map(Some)
                .ok_or_else(|| format!("--{k} \"{s}\" is not a count"))?),
            None => Ok(None),
        }
    };
    let mut sections: Vec<String> =
        argv.windows(2).filter(|w| w[0] == "--section").map(|w| w[1].clone()).collect();
    sections.extend(argv.iter().filter_map(|a| a.strip_prefix("--section=").map(str::to_string)));
    let units = match value("units") {
        Some(u @ ("m" | "arbitrary")) => Some(u.to_string()),
        Some(u) => return Err(crate::Error::InvalidInput(format!("--units \"{u}\": use m or arbitrary"))),
        None => None,
    };
    Ok(CadArgs {
        input,
        out,
        export: ExportOptions {
            step: flags.contains_key("step"),
            dxf: flags.contains_key("dxf"),
            ply: flags.contains_key("ply"),
        },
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

fn resolve(input: &Path) -> crate::error::Result<(PathBuf, String)> {
    let frame_of = |result: &Path| -> Option<(Value, String)> {
        let v: Value = crate::json::from_str(&std::fs::read_to_string(result).ok()?).ok()?;
        let kind = v.get("frame")?.as_str()?.to_string();
        Some((v, kind))
    };
    if input.is_dir() {
        let result = input.join(crate::auto::RESULT_FILE);
        let (v, kind) = frame_of(&result).ok_or_else(|| {
            format!("{}: no readable result.json with a frame; pass the .ply itself", input.display())
        })?;
        let name = v
            .pointer("/geometry/path")
            .and_then(|p| p.as_str())
            .ok_or_else(|| format!("{}: this run produced no geometry", result.display()))?;
        return Ok((input.join(name), kind));
    }
    if !input.is_file() {
        return Err(crate::Error::InvalidInput(format!("{}: no such file or directory", input.display())));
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

pub fn run(args: &CadArgs) -> crate::error::Result<Value> {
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

pub fn run_for_auto(
    points: &[DensePoint],
    out: &Path,
    frame_kind: &str,
    geometry: &str,
) -> crate::error::Result<Value> {
    let opts = CadOptions {
        units: units_of(frame_kind).to_string(),
        frame_kind: frame_kind.to_string(),
        source_path: geometry.to_string(),
        ..Default::default()
    };
    let mut fit = fit_cloud(points, &opts)?;
    export(&mut fit, out, &ExportOptions { step: true, dxf: true, ply: false })?;
    let s = summary(&fit.model, out);
    Ok(
        json!({ "path": JSON_FILE, "schema": SCHEMA, "step": STEP_FILE, "dxf": DXF_FILE, "units": fit.model.units, "counts": s["counts"], "relationships": s["relationships"], "dimensions": s["dimensions"], "rejected": s["rejected"] }),
    )
}
