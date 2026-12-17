//! Infer plan geometry from CAD primitives or a reconstruction.

use super::*;

/// Extract an orthogonalized architectural `GeoModelPlan` directly from a `sight auto` run or `cad.json`!
pub fn plan_from_scan(input: &Path) -> R<GeoModelPlan> {
    let (ply_path, run_dir) = resolve_cloud_and_dir(input)?;
    let result_json: Option<Value> = run_dir
        .as_ref()
        .and_then(|d| std::fs::read_to_string(d.join("result.json")).ok())
        .and_then(|t| crate::json::from_str(&t).ok());
    let cad_json: Option<Value> = run_dir
        .as_ref()
        .and_then(|d| std::fs::read_to_string(d.join("cad.json")).ok())
        .and_then(|t| crate::json::from_str(&t).ok());

    let rot = result_json
        .as_ref()
        .and_then(|v| v["scene"]["toUpright"]["rotation"].as_array())
        .and_then(|a| {
            if a.len() != 9 {
                return None;
            }
            let mut m = [0.0; 9];
            for i in 0..9 {
                m[i] = a[i].as_f64()?;
            }
            Some(m)
        })
        .unwrap_or([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0]);
    let trans = result_json
        .as_ref()
        .and_then(|v| v["scene"]["toUpright"]["translation"].as_array())
        .and_then(|a| Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?]))
        .unwrap_or([0.0, 0.0, 0.0]);
    // Upright frame has +Y up; map to architectural plan (X, Z) with height = Y - ground_y
    let to_plan = |p: V3| -> V3 {
        let q = mv3(&rot, &p);
        [q[0] + trans[0], -(q[2] + trans[2]), q[1] + trans[1]]
    };

    let cloud = read_ply(&ply_path)?;
    let pts: Vec<V3> = cloud
        .points
        .iter()
        .filter(|p| p.xyz.iter().all(|x| x.is_finite()))
        .map(|p| to_plan([p.xyz[0] as f64, p.xyz[1] as f64, p.xyz[2] as f64]))
        .collect();
    if pts.is_empty() {
        return Err(crate::Error::InvalidInput(format!("{}: no finite points", ply_path.display())));
    }
    let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
    let idx_lo = ((zs.len() - 1) as f64 * 0.02) as usize;
    let ground_z = *zs.select_nth_unstable_by(idx_lo, |a, b| a.total_cmp(b)).1;

    let mut footprints = vec![];
    let mut walls = vec![];
    let mut columns = vec![];

    if let Some(cj) = cad_json.as_ref() {
        if let Some(prims) = cj["primitives"].as_array() {
            for pr in prims {
                let id = pr["id"].as_str().unwrap_or("prim").to_string();
                let kind = pr["type"].as_str().unwrap_or("");
                match kind {
                    "box" => {
                        let vector = |data: &Value| -> R<V3> {
                            Ok(crate::json::from_value(data.clone())
                                .map_err(|e| format!("invalid box {id} vector: {e}"))?)
                        };
                        let c = to_plan(vector(&pr["center"])?);
                        let sz = vector(&pr["size"])?;
                        if sz.iter().any(|s| *s <= 0.) {
                            return Err(crate::Error::InvalidInput(format!(
                                "invalid box {id}: nonpositive size"
                            )));
                        }
                        let basis: [V3; 3] = crate::json::from_value(pr["axes"].clone())
                            .map_err(|e| format!("invalid box {id} axes: {e}"))?;
                        if basis.iter().any(|axis| norm(axis) < 1e-12) {
                            return Err(crate::Error::InvalidInput(format!(
                                "invalid box {id}: zero direction"
                            )));
                        }
                        let axes = basis.map(|axis| {
                            let v = mv3(&rot, &axis);
                            unit(&[v[0], -v[2], v[1]])
                        });
                        // Find vertical axis (largest |z|)
                        let v_idx = (0..3)
                            .max_by(|&a, &b| axes[a][2].abs().total_cmp(&axes[b][2].abs()))
                            .unwrap_or(2);
                        let h_axes: Vec<usize> = (0..3).filter(|&k| k != v_idx).collect();
                        let h = sz[v_idx];
                        let bz = (c[2] - 0.5 * h - ground_z).max(0.0);
                        let u = [axes[h_axes[0]][0], axes[h_axes[0]][1]];
                        let v = [axes[h_axes[1]][0], axes[h_axes[1]][1]];
                        let hu = 0.5 * sz[h_axes[0]];
                        let hv = 0.5 * sz[h_axes[1]];
                        let poly = ensure_ccw(vec![
                            [c[0] - u[0] * hu - v[0] * hv, c[1] - u[1] * hu - v[1] * hv],
                            [c[0] + u[0] * hu - v[0] * hv, c[1] + u[1] * hu - v[1] * hv],
                            [c[0] + u[0] * hu + v[0] * hv, c[1] + u[1] * hu + v[1] * hv],
                            [c[0] - u[0] * hu + v[0] * hv, c[1] - u[1] * hu + v[1] * hv],
                        ]);
                        footprints.push(Footprint {
                            id: id.clone(),
                            name: id,
                            kind: "building".into(),
                            polygon: poly,
                            base_z: bz,
                            height_m: h,
                            sigma_m: pr["sigma"]["size"]
                                .as_array()
                                .and_then(|a| a.first())
                                .and_then(Value::as_f64),
                            color: [186, 204, 224],
                        });
                    }
                    "cylinder" => {
                        let Some(b_arr) = pr["base"].as_array() else { continue };
                        let Some(t_arr) = pr["top"].as_array() else { continue };
                        let b = to_plan([
                            b_arr[0].as_f64().unwrap_or(0.0),
                            b_arr[1].as_f64().unwrap_or(0.0),
                            b_arr[2].as_f64().unwrap_or(0.0),
                        ]);
                        let t = to_plan([
                            t_arr[0].as_f64().unwrap_or(0.0),
                            t_arr[1].as_f64().unwrap_or(0.0),
                            t_arr[2].as_f64().unwrap_or(0.0),
                        ]);
                        let r = pr["radius"].as_f64().unwrap_or(0.5);
                        let bz = (b[2].min(t[2]) - ground_z).max(0.0);
                        let h = (t[2] - b[2]).abs().max(pr["height"].as_f64().unwrap_or(1.0));
                        columns.push(ColumnSpec {
                            id,
                            center: [0.5 * (b[0] + t[0]), 0.5 * (b[1] + t[1])],
                            radius_m: r,
                            base_z: bz,
                            height_m: h,
                            color: [232, 188, 96],
                        });
                    }
                    "plane" => {
                        if pr.get("partOf").and_then(Value::as_str).is_some() {
                            continue;
                        }
                        let Some(n_arr) = pr["normal"].as_array() else { continue };
                        let n_raw = mv3(
                            &rot,
                            &[
                                n_arr[0].as_f64().unwrap_or(0.0),
                                n_arr[1].as_f64().unwrap_or(0.0),
                                n_arr[2].as_f64().unwrap_or(0.0),
                            ],
                        );
                        let n = unit(&[n_raw[0], -n_raw[2], n_raw[1]]);
                        let Some(outer) = pr["outline3d"]["outer"].as_array() else { continue };
                        let pts3: Vec<V3> = outer
                            .iter()
                            .filter_map(|q| {
                                let a = q.as_array()?;
                                Some(to_plan([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?]))
                            })
                            .collect();
                        if pts3.len() < 3 {
                            continue;
                        }
                        let zmin = pts3.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
                        let zmax = pts3.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
                        let h = zmax - zmin;
                        if n[2].abs() < 0.35 && h > 0.35 {
                            // Vertical wall plane -> project endpoints along wall tangent!
                            let tang = unit(&[-n[1], n[0], 0.0]);
                            let mut t_lo = f64::INFINITY;
                            let mut t_hi = f64::NEG_INFINITY;
                            let mut p_lo = [0.0, 0.0];
                            let mut p_hi = [0.0, 0.0];
                            for p in &pts3 {
                                let s = p[0] * tang[0] + p[1] * tang[1];
                                if s < t_lo {
                                    t_lo = s;
                                    p_lo = [p[0], p[1]];
                                }
                                if s > t_hi {
                                    t_hi = s;
                                    p_hi = [p[0], p[1]];
                                }
                            }
                            if (p_hi[0] - p_lo[0]).hypot(p_hi[1] - p_lo[1]) > 0.25 {
                                walls.push(WallSeg {
                                    id,
                                    a: p_lo,
                                    b: p_hi,
                                    thickness_m: 0.24,
                                    base_z: (zmin - ground_z).max(0.0),
                                    height_m: h,
                                    openings: vec![],
                                });
                            }
                        } else if n[2].abs() > 0.85 && zmax - ground_z > 0.6 {
                            // Elevated horizontal roof/slab plane -> extrude down to ground as structure footprint!
                            let poly: Vec<V2> = pts3.iter().map(|p| [p[0], p[1]]).collect();
                            let (area, _) = poly_area_perim(&poly);
                            if area > 0.5 && area < 20_000.0 {
                                footprints.push(Footprint {
                                    id: id.clone(),
                                    name: id,
                                    kind: "structure".into(),
                                    polygon: ensure_ccw(poly),
                                    base_z: 0.0,
                                    height_m: zmax - ground_z,
                                    sigma_m: pr["sigma"]["offset"].as_f64(),
                                    color: [164, 196, 224],
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Fallback: if no CAD boxes/roofs extracted yet, cluster elevated structures above ground_z + 1.0m
    if footprints.is_empty() && walls.is_empty() {
        let elev: Vec<V3> = pts.iter().copied().filter(|p| p[2] > ground_z + 1.0).collect();
        if elev.len() >= 20 {
            let mut xmin = f64::INFINITY;
            let mut xmax = f64::NEG_INFINITY;
            let mut ymin = f64::INFINITY;
            let mut ymax = f64::NEG_INFINITY;
            let mut zmax = f64::NEG_INFINITY;
            for p in &elev {
                xmin = xmin.min(p[0]);
                xmax = xmax.max(p[0]);
                ymin = ymin.min(p[1]);
                ymax = ymax.max(p[1]);
                zmax = zmax.max(p[2]);
            }
            footprints.push(Footprint {
                id: "massing-1".into(),
                name: "Primary Structure".into(),
                kind: "structure".into(),
                polygon: vec![[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]],
                base_z: 0.0,
                height_m: (zmax - ground_z).max(1.0),
                sigma_m: None,
                color: [180, 200, 220],
            });
        }
    }

    let units = result_json
        .as_ref()
        .and_then(|v| v["frame"].as_str())
        .map(|f| if matches!(f, "local" | "reference") { "m" } else { "u" })
        .unwrap_or("m")
        .to_string();
    let name = input.file_name().and_then(|s| s.to_str()).unwrap_or("scan").to_string();
    Ok(GeoModelPlan { name, units, origin: None, footprints, walls, columns })
}
