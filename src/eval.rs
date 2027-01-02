use crate::cli::{load, sizes};
use crate::json::IndexMap;
use crate::json::{json, Value};
use crate::points::is_points_file;
use crate::priors::Priors;
use crate::problem::geo::SceneFrame;
use crate::scene::*;
use crate::solve;
use std::time::Instant;

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}
fn r3(x: f64) -> Value {
    if x.is_finite() {
        json!((x * 1000.0).round() / 1000.0)
    } else {
        Value::Null
    }
}
fn v2(v: &Value) -> Option<[f64; 2]> {
    Some([v.get(0)?.as_f64()?, v.get(1)?.as_f64()?])
}

pub struct Check {
    pub name: String,
    pub kind: String,
    pub truth: f64,
    pub truth_xy: Option<[f64; 2]>,
    /// Input height that the check's level group holds.
    pub z: f64,
    pub truth_sigma: f64,
}

fn pick(sc: &mut Scene, n: &str, q: [f64; 2]) {
    let mut e = IndexMap::new();
    e.insert("a".to_string(), json!(q));
    sc.points.insert(n.to_string(), e);
}

fn on_level(sc: &mut Scene, group: &str, z: f64, pts: &[String]) {
    let e = sc.level.entry(group.to_string()).or_insert(LevelSpec::Full {
        points: vec![],
        sigma: None,
        z: Some(z),
        z_sigma: Some(0.05),
    });
    for p in pts {
        e.points_mut().push(p.clone());
    }
}

/// In a 3D frame each check gets its own level group, because the curvature
/// drop depends on where the check is. The group starts at the drop over the
/// control and never reads the held-out truth.
fn check_level(sc: &mut Scene, curved: Option<SceneFrame>, id: &str, group: &str, z: f64, pts: &[String]) {
    match curved {
        Some(f) => {
            let up = f.unlocated_up(sc, z);
            on_level(sc, id, up, pts);
        }
        None => on_level(sc, group, z, pts),
    }
}

/// Move each check's level to the drop at its fitted position. Returns
/// whether any level moved.
fn follow_curvature(sc: &mut Scene, checks: &[Check], fitted: &State) -> bool {
    let Some(frame) = sc.geo_origin.map(SceneFrame::new).filter(SceneFrame::is_3d) else {
        return false;
    };
    let mut moved = false;
    for (i, c) in checks.iter().enumerate() {
        let Some(LevelSpec::Full { points, z: Some(z), .. }) = sc.level.get_mut(&format!("chk{i}")) else {
            continue;
        };
        let at: Vec<_> = points.iter().filter_map(|p| fitted.positions.get(p)).collect();
        if at.is_empty() {
            continue;
        }
        let n = at.len() as f64;
        let xy = [at.iter().map(|p| p[0]).sum::<f64>() / n, at.iter().map(|p| p[1]).sum::<f64>() / n];
        let up = frame.up_at(xy, c.z);
        if (up - *z).abs() > 1e-4 {
            *z = up;
            moved = true;
        }
    }
    moved
}

/// Solve, then refit until each check's level follows the curvature where
/// the fit puts it. Two-element origins solve once.
fn solve_checks(sc: &Scene, checks: &[Check], f: &str, priors: &Priors) -> crate::error::Result<Value> {
    let sz = sizes(sc, f)?;
    let mut rep = solve::report(sc, &sz, priors, false)?;
    let mut sc = sc.clone();
    for _ in 0..5 {
        if !follow_curvature(&mut sc, checks, &rep.state) {
            break;
        }
        sc.state = Some(rep.state);
        rep = solve::report(&sc, &sz, priors, false)?;
    }
    Ok(rep.json)
}

pub fn map_checks(sc: &mut Scene, raw: &[Value]) -> crate::error::Result<Vec<Check>> {
    let frame = SceneFrame::of(sc)?;
    sc.geo_origin = frame.map(|f| f.origin());
    let curved = frame.filter(SceneFrame::is_3d);
    let mut out = vec![];
    for (i, ch) in raw.iter().enumerate() {
        let kind = ch["kind"].as_str().unwrap_or("").to_string();
        let name = ch["name"]
            .as_str()
            .or(ch["measure"].as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("check{i}"));
        let id = format!("chk{i}");
        let ts = ch["truthSigmaM"].as_f64().unwrap_or(0.0);
        match kind.as_str() {
            "position" => {
                let q = v2(&ch["image"]).ok_or_else(|| format!("{name}: image"))?;
                pick(sc, &id, q);
                let z = ch["z"].as_f64().unwrap_or(0.0);
                let truth = v2(&ch["lngLat"]).or_else(|| v2(&ch["truthLngLat"]));
                check_level(sc, curved, &id, "ground", z, std::slice::from_ref(&id));
                sc.measures.push(MeasureSpec {
                    name: Some(format!("{name}#x")),
                    kind: "x".into(),
                    a: id.clone(),
                    b: None,
                    c: None,
                    truth: None,
                });
                sc.measures.push(MeasureSpec {
                    name: Some(format!("{name}#y")),
                    kind: "y".into(),
                    a: id.clone(),
                    b: None,
                    c: None,
                    truth: None,
                });
                let f = frame.ok_or("position checks need map control")?;
                let t = truth.map_or([f64::NAN; 2], |ll| {
                    let [e, n, _] = f.place(ll, z);
                    [e, n]
                });
                out.push(Check { name, kind, truth: 0.0, truth_xy: Some(t), z, truth_sigma: ts });
            }
            "distance" | "short" | "length" => {
                let (a, b) = (
                    v2(&ch["a"]).ok_or_else(|| format!("{name}: a"))?,
                    v2(&ch["b"]).ok_or_else(|| format!("{name}: b"))?,
                );
                let (na, nb) = (format!("{id}.a"), format!("{id}.b"));
                pick(sc, &na, a);
                pick(sc, &nb, b);
                let z = ch["z"].as_f64().unwrap_or(0.0);
                check_level(sc, curved, &id, &id, z, &[na.clone(), nb.clone()]);
                sc.measures.push(MeasureSpec {
                    name: Some(name.clone()),
                    kind: "distance".into(),
                    a: na,
                    b: Some(nb),
                    c: None,
                    truth: None,
                });
                out.push(Check {
                    name,
                    kind,
                    truth: ch["truth"].as_f64().unwrap_or(f64::NAN),
                    truth_xy: None,
                    z,
                    truth_sigma: ts,
                });
            }
            "height" => {
                let (a, b) = (
                    v2(&ch["base"]).ok_or_else(|| format!("{name}: base"))?,
                    v2(&ch["top"]).ok_or_else(|| format!("{name}: top"))?,
                );
                let (na, nb) = (format!("{id}.base"), format!("{id}.top"));
                pick(sc, &na, a);
                pick(sc, &nb, b);
                let z = ch["baseZ"].as_f64().unwrap_or(0.0);
                check_level(sc, curved, &id, "ground", z, std::slice::from_ref(&na));
                sc.vertical.push(VerticalSpec::Pair([na.clone(), nb.clone()]));
                sc.measures.push(MeasureSpec {
                    name: Some(name.clone()),
                    kind: "rise".into(),
                    a: na,
                    b: Some(nb),
                    c: None,
                    truth: None,
                });
                out.push(Check {
                    name,
                    kind,
                    truth: ch["truth"].as_f64().unwrap_or(f64::NAN),
                    truth_xy: None,
                    z,
                    truth_sigma: ts,
                });
            }
            "diameter" => {
                let rim: Vec<[f64; 2]> = ch["rim"]
                    .as_array()
                    .ok_or_else(|| format!("{name}: rim"))?
                    .iter()
                    .filter_map(v2)
                    .collect();
                let mut r = IndexMap::new();
                r.insert("a".to_string(), rim);
                sc.circles.insert(
                    id.clone(),
                    CircleSpec { rim: r, diameter: None, sigma: None, orientation: None },
                );
                let z = ch["z"].as_f64().unwrap_or(0.0);
                check_level(sc, curved, &id, &id, z, &[format!("{id}.center")]);
                sc.measures.push(MeasureSpec {
                    name: Some(name.clone()),
                    kind: "diameter".into(),
                    a: id.clone(),
                    b: None,
                    c: None,
                    truth: None,
                });
                out.push(Check {
                    name,
                    kind,
                    truth: ch["truth"].as_f64().unwrap_or(f64::NAN),
                    truth_xy: None,
                    z,
                    truth_sigma: ts,
                });
            }
            _ => return Err(crate::Error::InvalidInput(format!("{name}: unknown check kind \"{kind}\""))),
        }
    }
    Ok(out)
}

pub fn case(f: &str, priors: &Priors) -> crate::error::Result<Value> {
    let raw: Value = crate::json::from_str(&std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?)
        .map_err(|e| format!("{f}: {e}"))?;
    let name = raw.get("name").and_then(|v| v.as_str()).unwrap_or(f).to_string();
    let rc = raw.get("checks").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut sc = load(f)?;
    let inner = raw.get("points").filter(|p| p.is_object()).unwrap_or(&raw);
    let mapped = is_points_file(inner) || rc.iter().any(|c| c.get("measure").is_none());
    let checks: Vec<Check> = if mapped {
        map_checks(&mut sc, &rc)?
    } else {
        rc.iter()
            .map(|c| Check {
                name: c["measure"].as_str().unwrap_or("").into(),
                kind: c["kind"].as_str().unwrap_or("length").into(),
                truth: c["truth"].as_f64().unwrap_or(f64::NAN),
                truth_xy: None,
                z: 0.0,
                truth_sigma: c["truthSigmaM"].as_f64().unwrap_or(0.0),
            })
            .collect()
    };
    let t = Instant::now();
    let sc = crate::snap::auto(&sc, f).0;
    let rep = solve_checks(&sc, if mapped { &checks } else { &[] }, f, priors);
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let rep = match rep {
        Ok(r) => r,
        Err(e) => {
            return Ok(
                json!({ "name": name, "error": e, "checks": checks.iter().map(|c| json!({ "measure": c.name, "kind": c.kind, "error": "not solved" })).collect::<Vec<_>>() }),
            )
        }
    };
    let ms_list = rep["measures"].as_array().cloned().unwrap_or_default();
    let get = |n: &str| {
        ms_list
            .iter()
            .find(|x| x["name"].as_str() == Some(n))
            .and_then(|x| Some((x["value"].as_f64()?, x["errorM"].as_f64().unwrap_or(f64::NAN))))
    };
    let mut out = vec![];
    for c in &checks {
        let res = match c.truth_xy {
            Some(t) => match (get(&format!("{}#x", c.name)), get(&format!("{}#y", c.name))) {
                (Some((x, ex)), Some((y, ey))) => Some(((x - t[0]).hypot(y - t[1]), ex.hypot(ey), None)),
                _ => None,
            },
            None => get(&c.name).map(|(v, e)| ((v - c.truth), e, Some(v))),
        };
        match res {
            Some((miss, e, v)) => {
                let z = miss / (e * e + c.truth_sigma * c.truth_sigma).sqrt();
                out.push(json!({ "measure": c.name, "kind": c.kind, "truth": if c.truth_xy.is_some() { Value::Null } else { json!(c.truth) }, "value": v.map(r3), "miss": r3(miss), "errorM": r3(e), "z": r3(z) }));
            }
            None => out.push(json!({ "measure": c.name, "kind": c.kind, "error": "not measured" })),
        }
    }
    Ok(
        json!({ "name": name, "ms": r3(ms), "fit": rep["fit"], "views": rep["views"], "checks": out, "warnings": rep["warnings"] }),
    )
}

pub fn points_case(f: &str, priors: &Priors) -> crate::error::Result<Value> {
    let raw: Value = crate::json::from_str(&std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?)
        .map_err(|e| format!("{f}: {e}"))?;
    let pf = raw
        .get("points")
        .filter(|p| p.is_object())
        .ok_or_else(|| format!("{f}: give \"points\": a valid points object"))?;
    let mut sc = crate::points::to_scene(pf)?;
    let rc: Vec<Value> = raw["checks"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|mut c| {
            if let Some(o) = c.as_object_mut() {
                o.remove("truth");
                o.remove("truthLngLat");
            }
            c
        })
        .collect();
    let checks = map_checks(&mut sc, &rc)?;
    let t = Instant::now();
    let rep = solve_checks(&sc, &checks, f, priors)?;
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let list = rep["measures"].as_array().cloned().unwrap_or_default();
    let get = |n: &str| {
        list.iter()
            .find(|x| x["name"].as_str() == Some(n))
            .map(|x| (x["value"].as_f64(), x["errorM"].as_f64()))
    };
    let origin = sc.geo_origin.map(SceneFrame::new);
    let out: Vec<Value> = checks.iter().map(|c| {
        if c.truth_xy.is_some() {
            match (get(&format!("{}#x", c.name)), get(&format!("{}#y", c.name)), origin) {
                (Some((Some(x), ex)), Some((Some(y), ey)), Some(o)) => json!({ "kind": c.kind, "lngLat": o.lng_lat([x, y], c.z), "errorM": r3(ex.unwrap_or(f64::NAN).hypot(ey.unwrap_or(f64::NAN))) }),
                _ => json!({ "kind": c.kind, "value": null, "errorM": null }),
            }
        } else {
            let (v, e) = get(&c.name).unwrap_or((None, None));
            json!({ "kind": c.kind, "value": v.map(r3), "errorM": e.map(r3) })
        }
    }).collect();
    Ok(
        json!({ "ok": true, "checks": out, "ms": r3(ms), "fit": rep["fit"], "views": rep["views"], "rejected": rep["rejected"], "warnings": rep["warnings"] }),
    )
}

pub fn run(files: &[String], priors: &Priors) -> crate::error::Result<Value> {
    if files.is_empty() {
        return Err("sight eval <case.json>...".into());
    }
    let mut cases = vec![];
    let (mut misses, mut zs) = (vec![], vec![]);
    let mut failed = 0;
    for f in files {
        let c = case(f, priors)?;
        for k in c["checks"].as_array().into_iter().flatten() {
            match (k["miss"].as_f64(), k["z"].as_f64()) {
                (Some(m), z) => {
                    misses.push(m.abs());
                    if let Some(z) = z {
                        zs.push(z);
                    }
                }
                _ => failed += 1,
            }
        }
        cases.push(c);
    }
    let n = misses.len();
    let worst = misses.iter().cloned().fold(0.0, f64::max);
    let rms_z = (zs.iter().map(|z| z * z).sum::<f64>() / zs.len().max(1) as f64).sqrt();
    let share = |k: f64| zs.iter().filter(|z| z.abs() <= k).count() as f64 / zs.len().max(1) as f64;
    Ok(json!({
        "ok": true,
        "summary": { "checks": n, "failed": failed, "medianMissM": r3(median(&mut misses.clone())), "worstMissM": r3(worst), "rmsZ": r3(rms_z), "within1Sigma": r3(share(1.0)), "within2Sigma": r3(share(2.0)) },
        "cases": cases,
    }))
}
