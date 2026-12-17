//! Read local plans and convert geographic coordinates into the plan frame.

use super::*;

fn looks_like_wgs84(coords: &[V2]) -> bool {
    if coords.is_empty() {
        return false;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in coords {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    // Typical WGS84 (lon, lat): within [-180..180, -90..90], tiny degree span (< 0.5 deg), non-zero coords
    let in_range = min_x >= -180.0 && max_x <= 180.0 && min_y >= -90.0 && max_y <= 90.0;
    let small_span =
        (max_x - min_x) < 0.25 && (max_y - min_y) < 0.25 && (max_x - min_x).hypot(max_y - min_y) > 1e-6;
    let non_origin = min_x.abs() > 1.0 || min_y.abs() > 1.0;
    in_range && small_span && non_origin
}

fn parse_ring_coords(arr: &[Value]) -> Vec<V2> {
    let mut pts: Vec<V2> = arr
        .iter()
        .filter_map(|p| {
            let a = p.as_array()?;
            Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])
        })
        .collect();
    if let [first, .., last] = pts.as_slice() {
        if (first[0] - last[0]).hypot(first[1] - last[1]) < 1e-9 {
            pts.pop();
        }
    }
    pts
}

fn parse_height_prop(props: &Value, default_h: f64) -> f64 {
    if let Some(h) = props.get("height").or_else(|| props.get("heightM")).and_then(|v| {
        v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim_end_matches('m').trim().parse::<f64>().ok()))
    }) {
        if h.is_finite() && h > 0.05 {
            return h;
        }
    }
    if let Some(lv) = props
        .get("building:levels")
        .or_else(|| props.get("levels"))
        .and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok())))
    {
        if lv.is_finite() && lv > 0.0 {
            return lv * 3.2;
        }
    }
    default_h
}

/// Load a GeoJSON map or Floor Plan JSON into a unified `GeoModelPlan`.
pub fn load_plan_or_geojson(path: &Path) -> R<GeoModelPlan> {
    let raw = std::fs::read_to_string(path).map_err(|e| crate::Error::io(path, e))?;
    let v: Value = crate::json::from_str(crate::priors::strip_bom(&raw))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let name = v["name"]
        .as_str()
        .map(String::from)
        .unwrap_or_else(|| path.file_stem().and_then(|s| s.to_str()).unwrap_or("plan").to_string());

    // Case 1: Native Sight Floor Plan JSON (`walls`, `rooms`, `footprints`, `columns`)
    if v.get("walls").is_some() || v.get("rooms").is_some() || v.get("footprints").is_some() {
        let mut footprints = vec![];
        let mut walls = vec![];
        let mut columns = vec![];
        let def_h = v["defaultHeightM"].as_f64().unwrap_or(3.0);
        let def_t = v["defaultWallThicknessM"].as_f64().unwrap_or(0.20);

        if let Some(arr) = v["footprints"].as_array().or_else(|| v["rooms"].as_array()) {
            for (idx, r) in arr.iter().enumerate() {
                let poly = r["polygon"].as_array().map(|a| parse_ring_coords(a)).unwrap_or_default();
                if poly.len() >= 3 {
                    let h = r["heightM"].as_f64().or_else(|| r["height"].as_f64()).unwrap_or(def_h);
                    let bz = r["baseZ"].as_f64().unwrap_or(0.0);
                    let kind = r["kind"].as_str().unwrap_or("room").to_string();
                    let col = if kind == "building" { [198, 206, 218] } else { [112, 168, 214] };
                    footprints.push(Footprint {
                        id: r["id"].as_str().map(String::from).unwrap_or_else(|| format!("fp-{}", idx + 1)),
                        name: r["name"]
                            .as_str()
                            .map(String::from)
                            .unwrap_or_else(|| format!("Space {}", idx + 1)),
                        kind,
                        polygon: ensure_ccw(poly),
                        base_z: bz,
                        height_m: h,
                        sigma_m: r["sigmaM"].as_f64(),
                        color: col,
                    });
                }
            }
        }
        if let Some(arr) = v["walls"].as_array() {
            for (idx, w) in arr.iter().enumerate() {
                let (Some(a), Some(b)) = (w["a"].as_array(), w["b"].as_array()) else { continue };
                let (Some(ax), Some(ay), Some(bx), Some(by)) = (
                    a.first().and_then(Value::as_f64),
                    a.get(1).and_then(Value::as_f64),
                    b.first().and_then(Value::as_f64),
                    b.get(1).and_then(Value::as_f64),
                ) else {
                    continue;
                };
                let openings: Vec<Opening> = w["openings"]
                    .as_array()
                    .map(|oa| {
                        oa.iter()
                            .filter_map(|o| {
                                Some(Opening {
                                    kind: o["kind"].as_str().unwrap_or("door").to_string(),
                                    offset_m: o["offsetM"].as_f64()?,
                                    width_m: o["widthM"].as_f64()?,
                                    sill_m: o["sillM"].as_f64().unwrap_or(0.0),
                                    height_m: o["heightM"].as_f64().unwrap_or(2.1),
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                walls.push(WallSeg {
                    id: w["id"].as_str().map(String::from).unwrap_or_else(|| format!("wall-{}", idx + 1)),
                    a: [ax, ay],
                    b: [bx, by],
                    thickness_m: w["thicknessM"].as_f64().unwrap_or(def_t),
                    base_z: w["baseZ"].as_f64().unwrap_or(0.0),
                    height_m: w["heightM"].as_f64().unwrap_or(def_h),
                    openings,
                });
            }
        }
        if let Some(arr) = v["columns"].as_array() {
            for (idx, c) in arr.iter().enumerate() {
                let Some(ctr) = c["center"].as_array() else { continue };
                let (Some(cx), Some(cy)) =
                    (ctr.first().and_then(Value::as_f64), ctr.get(1).and_then(Value::as_f64))
                else {
                    continue;
                };
                columns.push(ColumnSpec {
                    id: c["id"].as_str().map(String::from).unwrap_or_else(|| format!("col-{}", idx + 1)),
                    center: [cx, cy],
                    radius_m: c["radiusM"].as_f64().unwrap_or(0.25),
                    base_z: c["baseZ"].as_f64().unwrap_or(0.0),
                    height_m: c["heightM"].as_f64().unwrap_or(def_h),
                    color: [224, 180, 92],
                });
            }
        }
        let origin = v.get("origin").and_then(|o| crate::json::from_value(o.clone()).ok());
        return Ok(GeoModelPlan {
            name,
            units: v["units"].as_str().unwrap_or("m").to_string(),
            origin,
            footprints,
            walls,
            columns,
        });
    }

    // Case 2: GeoJSON (FeatureCollection | Feature | Polygon | MultiPolygon | LineString)
    let features: Vec<Value> = match v["type"].as_str().unwrap_or("") {
        "FeatureCollection" => v["features"].as_array().cloned().unwrap_or_default(),
        "Feature" => vec![v.clone()],
        "Polygon" | "MultiPolygon" | "LineString" => {
            vec![json!({ "type": "Feature", "properties": {}, "geometry": v })]
        }
        _ => {
            return Err(crate::Error::InvalidInput(format!(
                "{}: not a recognized GeoJSON or Floor Plan JSON",
                path.display()
            )))
        }
    };

    // Collect raw coordinates to detect WGS84 (lon, lat) vs local metric
    let mut raw_rings: Vec<(String, String, String, Vec<V2>, f64, f64)> = vec![];
    let mut raw_lines: Vec<(String, Vec<V2>, f64, f64)> = vec![];
    let mut all_coords: Vec<V2> = vec![];

    for (fi, feat) in features.iter().enumerate() {
        let props = &feat["properties"];
        let geom = &feat["geometry"];
        let gtype = geom["type"].as_str().unwrap_or("");
        let id = props["id"]
            .as_str()
            .or_else(|| feat["id"].as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("feat-{}", fi + 1));
        let fname = props["name"].as_str().map(String::from).unwrap_or_else(|| id.clone());
        let kind = props["kind"]
            .as_str()
            .or_else(|| props["building"].as_str().map(|_| "building"))
            .unwrap_or("building")
            .to_string();
        let h = parse_height_prop(props, 6.0);
        let bz = props["min_height"].as_f64().or_else(|| props["baseZ"].as_f64()).unwrap_or(0.0);

        match gtype {
            "Polygon" => {
                if let Some(outer) =
                    geom["coordinates"].as_array().and_then(|a| a.first()).and_then(Value::as_array)
                {
                    let ring = parse_ring_coords(outer);
                    if ring.len() >= 3 {
                        all_coords.extend_from_slice(&ring);
                        raw_rings.push((id, fname, kind, ring, bz, h));
                    }
                }
            }
            "MultiPolygon" => {
                if let Some(polys) = geom["coordinates"].as_array() {
                    for (pi, poly) in polys.iter().enumerate() {
                        if let Some(outer) = poly.as_array().and_then(|a| a.first()).and_then(Value::as_array)
                        {
                            let ring = parse_ring_coords(outer);
                            if ring.len() >= 3 {
                                all_coords.extend_from_slice(&ring);
                                raw_rings.push((
                                    format!("{id}-{pi}"),
                                    fname.clone(),
                                    kind.clone(),
                                    ring,
                                    bz,
                                    h,
                                ));
                            }
                        }
                    }
                }
            }
            "LineString" => {
                if let Some(arr) = geom["coordinates"].as_array() {
                    let pts = parse_ring_coords(arr);
                    if pts.len() >= 2 {
                        all_coords.extend_from_slice(&pts);
                        let thick = props["thickness"].as_f64().unwrap_or(0.25);
                        raw_lines.push((id, pts, thick, h));
                    }
                }
            }
            _ => {}
        }
    }

    let origin = if looks_like_wgs84(&all_coords) {
        let n = all_coords.len() as f64;
        let lon0 = all_coords.iter().map(|c| c[0]).sum::<f64>() / n;
        let lat0 = all_coords.iter().map(|c| c[1]).sum::<f64>() / n;
        Some(GeoOrigin { lat_deg: lat0, lon_deg: lon0, alt_m: 0.0 })
    } else {
        None
    };

    let proj = |p: V2| -> V2 {
        match origin {
            Some(o) => o.to_enu(p[0], p[1]),
            None => p,
        }
    };

    let palette: &[[u8; 3]] =
        &[[194, 208, 224], [176, 198, 222], [218, 186, 146], [154, 206, 182], [188, 174, 220]];
    let footprints: Vec<Footprint> = raw_rings
        .into_iter()
        .enumerate()
        .map(|(i, (id, fname, kind, ring, bz, h))| Footprint {
            id,
            name: fname,
            kind,
            polygon: ensure_ccw(ring.into_iter().map(proj).collect()),
            base_z: bz,
            height_m: h,
            sigma_m: None,
            color: palette[i % palette.len()],
        })
        .collect();

    let mut walls = vec![];
    for (id, pts, thick, h) in raw_lines {
        let p2: Vec<V2> = pts.into_iter().map(proj).collect();
        for (si, seg) in p2.windows(2).enumerate() {
            walls.push(WallSeg {
                id: format!("{id}-s{}", si + 1),
                a: seg[0],
                b: seg[1],
                thickness_m: thick,
                base_z: 0.0,
                height_m: h,
                openings: vec![],
            });
        }
    }

    Ok(GeoModelPlan { name, units: "m".into(), origin, footprints, walls, columns: vec![] })
}
