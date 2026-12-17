//! Point and CAD primitive distances, clearances and nearest samples.

use super::{parse_v3, r4, r6, read_json_v3, CloudContext, R};
use crate::geom::{add, dot, norm, sub, unit, V3};
use crate::json::{json, Value};
use crate::scheduler::prelude::*;

fn find_cad_primitive<'a>(cad: &'a Value, id: &str) -> Option<&'a Value> {
    cad["primitives"].as_array()?.iter().find(|p| p["id"].as_str() == Some(id))
}

struct Anchor<'a> {
    point: V3,
    label: String,
    sigma: f64,
    direction: Option<V3>,
    primitive: Option<&'a Value>,
}

fn cad_anchor<'a>(pr: &'a Value, id: &str) -> Option<Anchor<'a>> {
    let kind = pr["type"].as_str()?;
    let (point_key, sigma_key, direction) = match kind {
        "plane" => ("point", "offset", read_json_v3(&pr["normal"])),
        "cylinder" => ("center", "position", read_json_v3(&pr["axis"])),
        "sphere" | "box" => ("center", "center", None),
        _ => return None,
    };
    Some(Anchor {
        point: read_json_v3(&pr[point_key])?,
        label: format!("cad:{kind}:{id}"),
        sigma: pr["sigma"][sigma_key].as_f64().unwrap_or(0.0),
        direction,
        primitive: Some(pr),
    })
}

fn resolve<'a>(ctx: &'a CloudContext, tok: &str) -> R<Anchor<'a>> {
    if let Ok(point) = parse_v3(tok) {
        return Ok(Anchor { point, label: "point".into(), sigma: 0.0, direction: None, primitive: None });
    }
    Ok(ctx
        .cad_json
        .as_ref()
        .and_then(|cad| find_cad_primitive(cad, tok))
        .and_then(|pr| cad_anchor(pr, tok))
        .ok_or_else(|| format!("\"{tok}\" is neither X,Y,Z nor a CAD primitive id in cad.json"))?)
}

pub(super) fn query_measure(ctx: &CloudContext, tok_a: &str, tok_b: &str) -> R<Value> {
    let from = resolve(ctx, tok_a)?;
    let to = resolve(ctx, tok_b)?;
    let delta = sub(&to.point, &from.point);
    let dist = norm(&delta);
    let dz = dot(&delta, &ctx.up);
    let horiz = (dist * dist - dz * dz).max(0.0).sqrt();

    let mut out = json!({
        "ok": true,
        "query": "measure",
        "units": ctx.units,
        "from": { "label": from.label, "point": from.point.map(r6) },
        "to": { "label": to.label, "point": to.point.map(r6) },
        "distance": r6(dist),
        "horizontalDistance": r6(horiz),
        "verticalDelta": r6(dz),
        "delta": delta.map(r6),
        "sigma": r6(from.sigma.hypot(to.sigma)),
    });

    if let (Some(u), Some(v)) = (from.direction, to.direction) {
        let cos_a = dot(&unit(&u), &unit(&v)).abs().min(1.0);
        out["angleDeg"] = json!(r4(cos_a.acos().to_degrees()));
    }
    // Special surface-to-surface clearance for CAD pairs
    if let (Some(a), Some(b)) = (from.primitive, to.primitive) {
        let ta = a["type"].as_str().unwrap_or("");
        let tb = b["type"].as_str().unwrap_or("");
        if ta == "plane" && tb == "plane" {
            if let (Some(na), Some(nb)) = (read_json_v3(&a["normal"]), read_json_v3(&b["normal"])) {
                if dot(&unit(&na), &unit(&nb)).abs() > 0.995 {
                    let plane_gap = dot(&delta, &unit(&na)).abs();
                    out["parallelPlaneDistance"] = json!(r6(plane_gap));
                }
            }
        } else if ta == "cylinder" && tb == "cylinder" {
            let ra = a["radius"].as_f64().unwrap_or(0.0);
            let rb = b["radius"].as_f64().unwrap_or(0.0);
            if let (Some(aa), Some(ab)) = (read_json_v3(&a["axis"]), read_json_v3(&b["axis"])) {
                if dot(&unit(&aa), &unit(&ab)).abs() > 0.995 {
                    let ax = unit(&aa);
                    let perp = sub(&delta, &add(&[0.0; 3], &ax, dot(&delta, &ax)));
                    let axis_gap = norm(&perp);
                    out["axisDistance"] = json!(r6(axis_gap));
                    out["surfaceClearance"] = json!(r6((axis_gap - ra - rb).max(0.0)));
                }
            }
        } else if ta == "sphere" && tb == "sphere" {
            let ra = a["radius"].as_f64().unwrap_or(0.0);
            let rb = b["radius"].as_f64().unwrap_or(0.0);
            out["surfaceClearance"] = json!(r6((dist - ra - rb).max(0.0)));
        }
    }
    Ok(out)
}

pub(super) fn query_nearest(ctx: &CloudContext, q: V3, k: usize) -> Value {
    let k = k.clamp(1, 50);
    let mut scored: Vec<(f64, usize)> = ctx
        .points
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let dx = p.xyz[0] as f64 - q[0];
            let dy = p.xyz[1] as f64 - q[1];
            let dz = p.xyz[2] as f64 - q[2];
            (dx * dx + dy * dy + dz * dz, i)
        })
        .collect();
    if scored.len() > k {
        scored.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
        scored.truncate(k);
    }
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    let matches: Vec<Value> = scored
        .iter()
        .map(|&(d2, idx)| {
            let p = &ctx.points[idx];
            json!({
                "index": idx,
                "distance": r6(d2.sqrt()),
                "xyz": [r6(p.xyz[0] as f64), r6(p.xyz[1] as f64), r6(p.xyz[2] as f64)],
                "normal": [r4(p.normal[0] as f64), r4(p.normal[1] as f64), r4(p.normal[2] as f64)],
                "rgb": p.rgb,
            })
        })
        .collect();
    json!({
        "ok": true,
        "query": "nearest",
        "units": ctx.units,
        "target": q.map(r6),
        "k": matches.len(),
        "matches": matches,
    })
}
