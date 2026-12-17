//! Load and orient the point cloud, camera poses and CAD overlays.

use super::R;
use crate::auto_types::{qxyzw_to_rot_c2w, DensePoint};
use crate::geom::{mv3, norm, sub, unit, M3, V3};
use crate::json::Value;
use crate::mesh_io::read_ply;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct LoadedCamera {
    pub id: String,
    pub center: V3,
    pub right: V3,
    pub up: V3,
    pub forward: V3,
}

#[derive(Clone, Debug)]
pub enum CadOverlay {
    Box { id: String, center: V3, axes: [V3; 3], size: [f64; 3], color: [u8; 3] },
    Cylinder { id: String, base: V3, top: V3, axis: V3, radius: f64, color: [u8; 3] },
    Sphere { id: String, center: V3, radius: f64, color: [u8; 3] },
    Plane { id: String, outer: Vec<V3>, color: [u8; 3] },
    Dimension { label: String, a: V3, b: V3 },
}

pub struct RenderScene {
    pub points: Vec<DensePoint>,
    pub raw_point_count: usize,
    pub cameras: Vec<LoadedCamera>,
    pub cad: Vec<CadOverlay>,
    pub upright_rot: M3,
    pub upright_trans: V3,
    pub units: String,
    pub frame_kind: String,
    pub source_label: String,
    pub bmin: V3,
    pub bmax: V3,
    pub focus: V3,
    pub radius: f64,
    pub ground_y: f64,
    pub has_normals: bool,
    pub quality: Option<String>,
    pub mean_reproj_px: Option<f64>,
}

fn read_v3(v: &Value) -> Option<V3> {
    let a = v.as_array()?;
    if a.len() < 3 {
        return None;
    }
    let out = [a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?];
    out.iter().all(|x| x.is_finite()).then_some(out)
}

fn read_m3(v: &Value) -> Option<M3> {
    let a = v.as_array()?;
    if a.len() != 9 {
        return None;
    }
    let mut m = [0.0; 9];
    for i in 0..9 {
        m[i] = a[i].as_f64()?;
        if !m[i].is_finite() {
            return None;
        }
    }
    Some(m)
}

fn read_rgb(v: &Value, fallback: [u8; 3]) -> [u8; 3] {
    v.as_array()
        .filter(|a| a.len() >= 3)
        .and_then(|a| Some([a[0].as_u64()? as u8, a[1].as_u64()? as u8, a[2].as_u64()? as u8]))
        .unwrap_or(fallback)
}

/// A single snapshot keeps camera poses and report metrics consistent.
pub(crate) struct SceneFiles {
    pub(crate) ply_path: PathBuf,
    pub(crate) run_dir: Option<PathBuf>,
    pub(crate) result_json: Option<Value>,
    pub(crate) cad_json: Option<Value>,
}

fn optional_metadata(dir: &Path, name: &str) -> Option<Value> {
    let text = std::fs::read_to_string(dir.join(name)).ok()?;
    crate::json::from_str(&text).ok()
}

impl SceneFiles {
    pub(crate) fn open(input: &Path) -> R<Self> {
        let run_dir = if input.is_dir() {
            Some(input.to_path_buf())
        } else if input.is_file() {
            input
                .parent()
                .filter(|d| d.join("result.json").is_file() || d.join("cad.json").is_file())
                .map(Path::to_path_buf)
        } else {
            return Err(crate::Error::InvalidInput(format!(
                "{}: no such file or directory",
                input.display()
            )));
        };
        let result_json = run_dir.as_deref().and_then(|dir| optional_metadata(dir, "result.json"));
        let cad_json = run_dir.as_deref().and_then(|dir| optional_metadata(dir, "cad.json"));
        let ply_path = if input.is_dir() {
            let preferred = result_json.as_ref().and_then(|v| v["geometry"]["path"].as_str());
            preferred
                .into_iter()
                .chain(["dense.ply", "sparse.ply", "cad-segments.ply"])
                .map(|name| input.join(name))
                .find(|p| p.is_file())
                .ok_or_else(|| format!("{}: no PLY cloud found in directory", input.display()))?
        } else {
            input.to_path_buf()
        };
        Ok(Self { ply_path, run_dir, result_json, cad_json })
    }
}

pub fn resolve_cloud_and_dir(input: &Path) -> R<(PathBuf, Option<PathBuf>)> {
    let files = SceneFiles::open(input)?;
    Ok((files.ply_path, files.run_dir))
}

fn transform_pt(rot: &M3, trans: &V3, p: V3) -> V3 {
    let r = mv3(rot, &p);
    [r[0] + trans[0], r[1] + trans[1], r[2] + trans[2]]
}

fn percentile_sorted(vals: &mut [f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let idx = ((vals.len() - 1) as f64 * q).round() as usize;
    *vals.select_nth_unstable_by(idx, |a, b| a.total_cmp(b)).1
}

pub fn load_render_scene(input: &Path, title_override: Option<&str>) -> R<RenderScene> {
    let files = SceneFiles::open(input)?;
    render_scene(&files, input, title_override)
}

pub(crate) fn render_scene(files: &SceneFiles, input: &Path, title_override: Option<&str>) -> R<RenderScene> {
    let SceneFiles { ply_path, result_json, cad_json, .. } = files;
    let cloud = read_ply(ply_path)?;
    if cloud.points.is_empty() {
        return Err(crate::Error::InvalidInput(format!("{}: point cloud is empty", ply_path.display())));
    }
    let raw_point_count = cloud.points.len();
    let frame_kind = result_json.as_ref().and_then(|v| v["frame"].as_str()).unwrap_or("unknown").to_string();
    let units = if matches!(frame_kind.as_str(), "local" | "reference") {
        "m".to_string()
    } else if let Some(u) = cad_json.as_ref().and_then(|c| c["units"].as_str()) {
        u.to_string()
    } else {
        "u".to_string()
    };
    let quality = result_json.as_ref().and_then(|v| v["runtime"]["denseQuality"].as_str()).map(String::from);
    let mean_reproj_px = result_json.as_ref().and_then(|v| v["runtime"]["meanReprojPx"].as_f64());

    // Default orientation maps Z-up clouds to Y-up rendering.
    let (rot, trans) = result_json
        .as_ref()
        .and_then(|v| {
            let tu = &v["scene"]["toUpright"];
            Some((read_m3(&tu["rotation"])?, read_v3(&tu["translation"])?))
        })
        .unwrap_or(([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0]));
    let mut has_normals = false;
    let mut points: Vec<DensePoint> = Vec::with_capacity(cloud.points.len());
    for p in &cloud.points {
        if !p.xyz.iter().all(|v| v.is_finite()) {
            continue;
        }
        let q = transform_pt(&rot, &trans, [p.xyz[0] as f64, p.xyz[1] as f64, p.xyz[2] as f64]);
        let n_raw = [p.normal[0] as f64, p.normal[1] as f64, p.normal[2] as f64];
        let nl = norm(&n_raw);
        let n = if nl > 1e-4 && nl.is_finite() {
            has_normals = true;
            let nr = mv3(&rot, &[n_raw[0] / nl, n_raw[1] / nl, n_raw[2] / nl]);
            [nr[0] as f32, nr[1] as f32, nr[2] as f32]
        } else {
            [0.0, 0.0, 0.0]
        };
        points.push(DensePoint {
            xyz: [q[0] as f32, q[1] as f32, q[2] as f32],
            normal: n,
            rgb: p.rgb,
            sigma_m: p.sigma_m,
        });
    }
    if points.is_empty() {
        return Err(crate::Error::InvalidInput(format!("{}: no finite points", ply_path.display())));
    }

    // Robust bounds (p01..p99 for framing, full min..max for HUD)
    let mut xs: Vec<f64> = points.iter().map(|p| p.xyz[0] as f64).collect();
    let mut ys: Vec<f64> = points.iter().map(|p| p.xyz[1] as f64).collect();
    let mut zs: Vec<f64> = points.iter().map(|p| p.xyz[2] as f64).collect();
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for p in &points {
        for k in 0..3 {
            let v = p.xyz[k] as f64;
            if v < bmin[k] {
                bmin[k] = v;
            }
            if v > bmax[k] {
                bmax[k] = v;
            }
        }
    }
    let p_lo = [
        percentile_sorted(&mut xs, 0.015),
        percentile_sorted(&mut ys, 0.015),
        percentile_sorted(&mut zs, 0.015),
    ];
    let p_hi = [
        percentile_sorted(&mut xs, 0.985),
        percentile_sorted(&mut ys, 0.985),
        percentile_sorted(&mut zs, 0.985),
    ];
    let (focus, radius) = if let (Some(sf), Some(sr)) = (
        result_json.as_ref().and_then(|v| read_v3(&v["scene"]["focus"])),
        result_json
            .as_ref()
            .and_then(|v| v["scene"]["radius"].as_f64())
            .filter(|&r| r.is_finite() && r > 1e-4),
    ) {
        (transform_pt(&rot, &trans, sf), sr * 1.15)
    } else {
        let f = [0.5 * (p_lo[0] + p_hi[0]), 0.5 * (p_lo[1] + p_hi[1]), 0.5 * (p_lo[2] + p_hi[2])];
        let span = [p_hi[0] - p_lo[0], p_hi[1] - p_lo[1], p_hi[2] - p_lo[2]];
        (f, (0.5 * norm(&span)).max(1e-3))
    };
    let ground_y = p_lo[1];

    // Load cameras in upright frame
    let mut cameras = vec![];
    if let Some(arr) = result_json.as_ref().and_then(|v| v["cameras"].as_array()) {
        for c in arr {
            let Some(center_raw) = read_v3(&c["center"]) else { continue };
            let center = transform_pt(&rot, &trans, center_raw);
            let (right, up, forward) = if let Some(q_arr) = c["qxyzw"].as_array().filter(|a| a.len() == 4) {
                if let (Some(q0), Some(q1), Some(q2), Some(q3)) =
                    (q_arr[0].as_f64(), q_arr[1].as_f64(), q_arr[2].as_f64(), q_arr[3].as_f64())
                {
                    let rc2w = qxyzw_to_rot_c2w(&[q0, q1, q2, q3]);
                    let r_col = mv3(&rot, &[rc2w[0], rc2w[3], rc2w[6]]);
                    let u_col = mv3(&rot, &[-rc2w[1], -rc2w[4], -rc2w[7]]);
                    let f_col = mv3(&rot, &[rc2w[2], rc2w[5], rc2w[8]]);
                    (unit(&r_col), unit(&u_col), unit(&f_col))
                } else {
                    ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], unit(&sub(&focus, &center)))
                }
            } else {
                ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], unit(&sub(&focus, &center)))
            };
            cameras.push(LoadedCamera {
                id: c["id"].as_str().unwrap_or("cam").to_string(),
                center,
                right,
                up,
                forward,
            });
        }
    }

    // Load CAD overlays in upright frame
    let mut cad = vec![];
    if let Some(cj) = cad_json.as_ref() {
        if let Some(prims) = cj["primitives"].as_array() {
            for pr in prims {
                let id = pr["id"].as_str().unwrap_or("").to_string();
                match pr["type"].as_str().unwrap_or("") {
                    "box" => {
                        if let (Some(c), Some(ax), Some(sz)) =
                            (read_v3(&pr["center"]), pr["axes"].as_array(), read_v3(&pr["size"]))
                        {
                            if ax.len() == 3 {
                                if let (Some(a0), Some(a1), Some(a2)) =
                                    (read_v3(&ax[0]), read_v3(&ax[1]), read_v3(&ax[2]))
                                {
                                    cad.push(CadOverlay::Box {
                                        id,
                                        center: transform_pt(&rot, &trans, c),
                                        axes: [
                                            unit(&mv3(&rot, &a0)),
                                            unit(&mv3(&rot, &a1)),
                                            unit(&mv3(&rot, &a2)),
                                        ],
                                        size: sz,
                                        color: [56, 232, 255],
                                    });
                                }
                            }
                        }
                    }
                    "cylinder" => {
                        if let (Some(b), Some(t), Some(a), Some(rad)) = (
                            read_v3(&pr["base"]),
                            read_v3(&pr["top"]),
                            read_v3(&pr["axis"]),
                            pr["radius"].as_f64(),
                        ) {
                            cad.push(CadOverlay::Cylinder {
                                id,
                                base: transform_pt(&rot, &trans, b),
                                top: transform_pt(&rot, &trans, t),
                                axis: unit(&mv3(&rot, &a)),
                                radius: rad,
                                color: [255, 196, 61],
                            });
                        }
                    }
                    "sphere" => {
                        if let (Some(c), Some(rad)) = (read_v3(&pr["center"]), pr["radius"].as_f64()) {
                            cad.push(CadOverlay::Sphere {
                                id,
                                center: transform_pt(&rot, &trans, c),
                                radius: rad,
                                color: [192, 132, 252],
                            });
                        }
                    }
                    "plane" if pr.get("partOf").and_then(Value::as_str).is_none() => {
                        if let Some(outer_arr) = pr["outline3d"]["outer"].as_array() {
                            let pts: Vec<V3> = outer_arr
                                .iter()
                                .filter_map(read_v3)
                                .map(|q| transform_pt(&rot, &trans, q))
                                .collect();
                            if pts.len() >= 3 {
                                let col = read_rgb(&pr["color"], [74, 222, 128]);
                                // Brighten wireframe tint for crisp visibility on dark bg
                                let bright = [
                                    ((col[0] as u16 + 180) / 2).min(255) as u8,
                                    ((col[1] as u16 + 240) / 2).min(255) as u8,
                                    ((col[2] as u16 + 180) / 2).min(255) as u8,
                                ];
                                cad.push(CadOverlay::Plane { id, outer: pts, color: bright });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(dims) = cj["dimensions"].as_array() {
            for d in dims.iter().take(12) {
                if let (Some(val), Some(line_arr)) = (d["value"].as_f64(), d["line"].as_array()) {
                    if line_arr.len() == 2 {
                        if let (Some(a), Some(b)) = (read_v3(&line_arr[0]), read_v3(&line_arr[1])) {
                            let u = if units == "m" { "m" } else { "u" };
                            let label = match d["sigma"].as_f64() {
                                Some(s) if s.is_finite() => format!("{:.3}+/-{:.3}{u}", val, s),
                                _ => format!("{:.3}{u}", val),
                            };
                            cad.push(CadOverlay::Dimension {
                                label,
                                a: transform_pt(&rot, &trans, a),
                                b: transform_pt(&rot, &trans, b),
                            });
                        }
                    }
                }
            }
        }
    }

    let source_label = title_override
        .map(String::from)
        .unwrap_or_else(|| input.file_name().and_then(|s| s.to_str()).unwrap_or("sight").to_string());

    Ok(RenderScene {
        points,
        raw_point_count,
        cameras,
        cad,
        upright_rot: rot,
        upright_trans: trans,
        units,
        frame_kind,
        source_label,
        bmin,
        bmax,
        focus,
        radius,
        ground_y,
        has_normals,
        quality,
        mean_reproj_px,
    })
}
