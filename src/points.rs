use crate::json::IndexMap;
use crate::json::{json, Value};
use crate::problem::geo::SceneFrame;
use crate::scene::*;

pub fn is_points_file(v: &Value) -> bool {
    v.get("points").is_some_and(|p| p.is_array()) && v.get("views").is_none()
}

fn v2(v: &Value) -> Option<[f64; 2]> {
    Some([v.get(0)?.as_f64()?, v.get(1)?.as_f64()?])
}

pub fn to_scene(pf: &Value) -> crate::error::Result<Scene> {
    let mut sc = Scene { version: Some(1), reject: pf["reject"].as_bool(), ..Default::default() };
    sc.geo_origin =
        crate::json::from_value(pf["geoOrigin"].clone()).map_err(|e| format!("geoOrigin: {e}"))?;
    sc.click_px = Some(pf["clickPx"].as_f64().unwrap_or(1.0));
    let map_sigma = pf["mapSigmaM"].as_f64().unwrap_or(1.0);
    let mut view = ViewSpec {
        frame: pf["frame"].as_str().map(String::from),
        size: v2(&pf["size"]),
        ..Default::default()
    };
    let (fov, ln_sigma) = match pf["fovDeg"].as_f64() {
        Some(f) => (f, pf["fovSigmaDeg"].as_f64().unwrap_or(3.0).to_radians() / f.to_radians().sin()),
        None => (60.0, 0.7),
    };
    view.fov_deg = Some(fov);
    view.fov_sigma_deg = Some(ln_sigma * fov);
    if let Some(h) = pf["horizon"].as_array() {
        view.horizon = Some(h.iter().filter_map(v2).collect());
        view.horizon_sigma_deg = Some(pf["horizonSigmaDeg"].as_f64().unwrap_or(0.3));
    }
    view.k1 = match &pf["lens"] {
        Value::String(s) if s == "none" => None,
        Value::Object(o) => Some(
            json!({ "value": o.get("k1"), "sigma": o.get("sigma").and_then(|x| x.as_f64()).unwrap_or(0.005) }),
        ),
        _ => Some(json!("auto")),
    };
    sc.views.insert("a".into(), view);
    if let Some(d) = pf["datums"].as_object() {
        for (k, v) in d {
            sc.datums.insert(
                k.clone(),
                v["sigmaM"].as_f64().ok_or_else(|| format!("datum \"{k}\": give sigmaM"))?,
            );
        }
    }
    let pts = pf["points"].as_array().ok_or("points must be a list")?;
    let mut ground = vec![];
    for (i, p) in pts.iter().enumerate() {
        let base =
            p["name"].as_str().or(p["ref"].as_str()).map(String::from).unwrap_or_else(|| format!("c{i}"));
        let name = if sc.points.contains_key(&base) { format!("{base}~{i}") } else { base };
        let q = v2(&p["image"]).ok_or_else(|| format!("point {i}: give image [x, y]"))?;
        let mut e = IndexMap::new();
        e.insert("a".to_string(), json!(q));
        sc.points.insert(name.clone(), e);
        let Some(ll) = v2(&p["lngLat"]) else {
            ground.push(name);
            continue;
        };
        let s = p["sigma"].as_f64().unwrap_or(map_sigma);
        sc.control.push(ControlSpec {
            point: name,
            xy: None,
            datum: p["datum"].as_str().map(String::from),
            lng_lat: Some(ll),
            z: Some(p["z"].as_f64().unwrap_or(0.0)),
            sigma: s,
            z_sigma: Some(s),
            source: p["ref"].as_str().map(String::from),
        });
    }
    for (i, k) in pf["knowns"].as_array().cloned().unwrap_or_default().iter().enumerate() {
        let name = k["name"].as_str().map(String::from).unwrap_or_else(|| format!("known{i}"));
        let sigma = k["sigma"].as_f64();
        let len = |v: &Value| if v.is_number() { v.clone() } else { json!(v.as_str().unwrap_or("")) };
        let pick = |sc: &mut Scene, n: &str, q: [f64; 2]| {
            let mut e = IndexMap::new();
            e.insert("a".to_string(), json!(q));
            sc.points.insert(n.to_string(), e);
        };
        if let (Some(a), Some(b)) = (v2(&k["a"]), v2(&k["b"])) {
            let (na, nb) = (format!("{name}.a"), format!("{name}.b"));
            pick(&mut sc, &na, a);
            pick(&mut sc, &nb, b);
            let z = k["z"].as_f64().unwrap_or(0.0);
            sc.level.insert(
                format!("{name}.level"),
                LevelSpec::Full {
                    points: vec![na.clone(), nb.clone()],
                    sigma: None,
                    z: Some(z),
                    z_sigma: Some(0.05),
                },
            );
            sc.bars.push(BarSpec {
                name: Some(name.clone()),
                a: na,
                b: nb,
                length: len(&k["length"]),
                sigma,
            });
        } else if let (Some(base), Some(top)) = (v2(&k["base"]), v2(&k["top"])) {
            let (nb, nt) = (format!("{name}.base"), format!("{name}.top"));
            pick(&mut sc, &nb, base);
            pick(&mut sc, &nt, top);
            ground.push(nb.clone());
            sc.vertical.push(VerticalSpec::Pair([nb.clone(), nt.clone()]));
            sc.bars.push(BarSpec {
                name: Some(name.clone()),
                a: nb,
                b: nt,
                length: len(&k["height"]),
                sigma,
            });
        }
    }
    if !ground.is_empty() {
        sc.level.insert(
            "ground".into(),
            LevelSpec::Full { points: ground, sigma: None, z: Some(0.0), z_sigma: Some(0.05) },
        );
    }
    lift_levels(&mut sc)?;
    sc.note = pf["note"].as_str().map(String::from);
    Ok(sc)
}

/// Level groups here have no map position, so a 3D origin lifts them by the
/// curvature offset at the middle of the control.
fn lift_levels(sc: &mut Scene) -> crate::error::Result<()> {
    let Some(frame) = SceneFrame::of(sc)?.filter(SceneFrame::is_3d) else { return Ok(()) };
    let mut levels = std::mem::take(&mut sc.level);
    for level in levels.values_mut() {
        if let LevelSpec::Full { z: Some(z), .. } = level {
            *z = frame.unlocated_up(sc, *z);
        }
    }
    sc.level = levels;
    Ok(())
}
