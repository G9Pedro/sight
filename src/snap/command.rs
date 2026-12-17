//! Snap command, JSON output and annotated contact sheet.
use super::{snap_edge_pair, snap_rim, snap_with_mode, SnapMode, Snapped, SnappedRim};
use crate::cli::{load, next_step, save, sizes, Args, Ctx};
use crate::edge_pair::EdgePolarity;
use crate::geom::RAD;
use crate::image::{line, load as load_img, save_png, text, Img};
use crate::json::{json, Value};
use crate::scene::{Scene, ViewSpec};
use crate::solve;
use std::path::Path;
fn r2(v: [f64; 2]) -> Value {
    json!([(v[0] * 100.0).round() / 100.0, (v[1] * 100.0).round() / 100.0])
}

fn sheet(img: &Img, snaps: &[Snapped], radius: f64) -> Img {
    let half = radius.ceil() as i64 + 10;
    let scale = (300.0 / (2 * half + 1) as f64).round().max(6.0);
    let tile = ((2 * half + 1) as f64 * scale) as usize;
    let cols = snaps.len().min(4);
    let rows = snaps.len().div_ceil(cols);
    let mut out = Img::new(cols * (tile + 6) + 6, rows * (tile + 6) + 6, [18, 18, 18]);
    for (i, s) in snaps.iter().enumerate() {
        let (cx, cy) = (s.from[0].round() as i64, s.from[1].round() as i64);
        let ox = 6 + (i % cols) * (tile + 6);
        let oy = 6 + (i / cols) * (tile + 6);
        for v in 0..tile {
            for u in 0..tile {
                let sx = cx - half + (u as f64 / scale) as i64;
                let sy = cy - half + (v as f64 / scale) as i64;
                if sx >= 0 && sy >= 0 && (sx as usize) < img.w && (sy as usize) < img.h {
                    out.set((ox + u) as i64, (oy + v) as i64, img.get(sx as usize, sy as usize));
                }
            }
        }
        let at = |p: [f64; 2]| {
            [
                ox as f64 + (p[0] - (cx - half) as f64 + 0.5) * scale,
                oy as f64 + (p[1] - (cy - half) as f64 + 0.5) * scale,
            ]
        };
        let cross = |o: &mut Img, p: [f64; 2], arm: f64, c: [u8; 3]| {
            line(o, [p[0] - arm, p[1]], [p[0] - 2.0, p[1]], c, 1.0);
            line(o, [p[0] + 2.0, p[1]], [p[0] + arm, p[1]], c, 1.0);
            line(o, [p[0], p[1] - arm], [p[0], p[1] - 2.0], c, 1.0);
            line(o, [p[0], p[1] + 2.0], [p[0], p[1] + arm], c, 1.0);
        };
        let p = at(s.from);
        for k in 0..64 {
            let a = k as f64 / 64.0 * std::f64::consts::TAU;
            let b = (k + 1) as f64 / 64.0 * std::f64::consts::TAU;
            let r = radius * scale;
            line(
                &mut out,
                [p[0] + r * a.cos(), p[1] + r * a.sin()],
                [p[0] + r * b.cos(), p[1] + r * b.sin()],
                [255, 40, 200],
                0.6,
            );
        }
        cross(&mut out, p, 10.0, [255, 40, 200]);
        for (q, _) in &s.alternatives {
            cross(&mut out, at(*q), 8.0, [40, 230, 255]);
        }
        if s.corner {
            cross(&mut out, at(s.to), 16.0, [40, 255, 90]);
        }
        text(&mut out, ox as i64 + 4, oy as i64 + 4, &(i + 1).to_string(), 3, [255, 255, 255], [0, 0, 0]);
    }
    out
}

fn rim_result(sr: &SnappedRim) -> Value {
    json!({
        "ok":true,
        "mode":"rim",
            "rmsPx": (sr.rms_px * 1000.0).round() / 1000.0,
            "arcDeg": (sr.arc_deg * 10.0).round() / 10.0,
            "medianMovePx": (sr.moved_median_px * 100.0).round() / 100.0,
            "ellipse": { "center": r2(sr.ellipse.center), "a": (sr.ellipse.a * 100.0).round() / 100.0, "b": (sr.ellipse.b * 100.0).round() / 100.0 },
            "points": sr.to.iter().map(|p| r2(*p)).collect::<Vec<_>>(),
    })
}
pub fn run(a: &Args, ctx: &Ctx) -> crate::error::Result<Value> {
    let target = a.pos.get(1).ok_or("sight snap <scene|frame> [view] X,Y|point ... [--r PX] [--mode off|corner|edge|rim|edge-pair] [--circle NAME] [--apply [names]]")?.clone();
    let lower = target.to_lowercase();
    let is_img = [".png", ".jpg", ".jpeg"].iter().any(|e| lower.ends_with(e));
    let (mut sc, view, rest) =
        if is_img {
            let mut sc = Scene::default();
            sc.views.insert("a".into(), ViewSpec { frame: Some(target.clone()), ..Default::default() });
            (sc, "a".to_string(), 2)
        } else {
            let sc = load(&target)?;
            match a.pos.get(2) {
                Some(v) if sc.views.contains_key(v) => (sc, v.clone(), 3),
                _ => {
                    let v =
                        sc.views.keys().next().cloned().ok_or(format!(
                            "the scene has no views: sight view {target} a --frame <png|jpg>"
                        ))?;
                    (sc, v, 2)
                }
            }
        };
    let frame = if is_img { target.clone() } else { crate::look::frame_path(&sc, &target, &view)? };
    let img = load_img(&frame)?;
    let radius: f64 = match a.flags.get("r").and_then(|v| v.as_deref()) {
        Some(s) => s.parse().map_err(|_| format!("--r \"{s}\" is not a number"))?,
        None => 6.0,
    };
    if !(1.5..=40.0).contains(&radius) {
        return Err("--r is 1.5 to 40 pixels".into());
    }
    let mode_str = a.flags.get("mode").and_then(|v| v.as_deref()).unwrap_or("auto");
    let snap_mode = SnapMode::parse(mode_str)?;
    if let Some(cname) = a.flags.get("circle").and_then(|v| v.as_deref()) {
        let circ = sc.circles.get(cname).ok_or_else(|| format!("no circle named \"{cname}\""))?;
        let pts = circ
            .rim
            .get(&view)
            .ok_or_else(|| format!("circle \"{cname}\" has no rim picks in view \"{view}\""))?
            .clone();
        let sr = snap_rim(&img, &pts, radius)?;
        if a.flags.contains_key("apply") {
            if let Some(c) = sc.circles.get_mut(cname) {
                c.rim.insert(view.clone(), sr.to.clone());
            }
            save(&target, &sc)?;
        }

        let mut result = rim_result(&sr);
        result["circle"] = json!(cname);
        result["view"] = json!(view);
        result["applied"] = json!(a.flags.contains_key("apply"));
        return Ok(result);
    }
    if snap_mode == SnapMode::Rim {
        let mut pts = vec![];
        for t in &a.pos[rest..] {
            let (x, y) = t.split_once(',').ok_or_else(|| format!("\"{t}\": give X,Y"))?;
            pts.push([
                x.trim().parse::<f64>().map_err(|_| format!("\"{t}\""))?,
                y.trim().parse::<f64>().map_err(|_| format!("\"{t}\""))?,
            ]);
        }
        let sr = snap_rim(&img, &pts, radius)?;
        return Ok(rim_result(&sr));
    }
    if snap_mode == SnapMode::EdgePair {
        if a.pos.len() < rest + 2 {
            return Err(crate::Error::InvalidInput(format!("edge-pair needs two opposing picks: sight snap {target} {view} X0,Y0 X1,Y1 --mode edge-pair [--along PX] [--r PX]")));
        }
        let parse_xy = |t: &str| -> crate::error::Result<[f64; 2]> {
            let (x, y) = t.split_once(',').ok_or_else(|| format!("\"{t}\": give X,Y"))?;
            Ok([
                x.trim().parse::<f64>().map_err(|_| format!("\"{t}\""))?,
                y.trim().parse::<f64>().map_err(|_| format!("\"{t}\""))?,
            ])
        };
        let p0 = parse_xy(&a.pos[rest])?;
        let p1 = parse_xy(&a.pos[rest + 1])?;
        let along_px: f64 = match a.flags.get("along").and_then(|v| v.as_deref()) {
            Some(s) => s.parse().map_err(|_| format!("--along \"{s}\" is not a number"))?,
            None => 120.0,
        };
        let pol = match a.flags.get("polarity").and_then(|v| v.as_deref()) {
            Some(s) => EdgePolarity::parse(s)?,
            None => EdgePolarity::Auto,
        };
        let fit = snap_edge_pair(&img, p0, p1, along_px, radius, pol)?;
        return Ok(json!({
            "ok": true,
            "mode": "edge-pair",
            "separationPx": (fit.separation_px * 1000.0).round() / 1000.0,
            "sigmaPx": (fit.sigma_px * 1000.0).round() / 1000.0,
            "angleDeg": (fit.angle_rad * RAD * 100.0).round() / 100.0,
            "normal": [ (fit.normal[0] * 10000.0).round() / 10000.0, (fit.normal[1] * 10000.0).round() / 10000.0 ],
            "edgeA": [r2(fit.edge_a[0]), r2(fit.edge_a[1])],
            "edgeB": [r2(fit.edge_b[0]), r2(fit.edge_b[1])],
            "midpoint": r2(fit.midpoint),
            "contrastA": (fit.contrast_a * 10.0).round() / 10.0,
            "contrastB": (fit.contrast_b * 10.0).round() / 10.0,
            "inliersA": fit.inliers_a,
            "inliersB": fit.inliers_b,
            "rmsPx": (fit.rms_px * 1000.0).round() / 1000.0,
            "polarity": fit.polarity.as_str(),
        }));
    }
    let mut picks: Vec<(Option<String>, [f64; 2])> = vec![];
    for t in &a.pos[rest..] {
        if let Some((x, y)) = t.split_once(',') {
            if let (Ok(x), Ok(y)) = (x.trim().parse(), y.trim().parse()) {
                picks.push((None, [x, y]));
                continue;
            }
        }
        let name = t.split_once('@').map_or(t.as_str(), |p| p.0);
        let q = sc
            .point_pixel(name, &view)
            .ok_or_else(|| format!("\"{t}\" is neither X,Y nor a point picked in view \"{view}\""))?;
        picks.push((Some(name.to_string()), q));
    }
    if picks.is_empty() {
        let all: Vec<(Option<String>, [f64; 2])> =
            sc.points.keys().filter_map(|n| sc.point_pixel(n, &view).map(|q| (Some(n.clone()), q))).collect();
        if all.is_empty() {
            return Err(crate::Error::InvalidInput(format!(
                "give picks to snap: sight snap {target} {view} X,Y ... (or point names)"
            )));
        }
        picks = all;
    }
    if snap_mode == SnapMode::Off {
        let list: Vec<Value> = picks
            .iter()
            .enumerate()
            .map(|(i, (n, q))| {
                let mut o =
                    json!({ "n": i + 1, "from": r2(*q), "to": r2(*q), "movedPx": 0.0, "kind": "off" });
                if let Some(n) = n {
                    o["point"] = json!(n);
                }
                o
            })
            .collect();
        return Ok(json!({ "ok": true, "mode": "off", "snaps": list }));
    }
    let snaps: Vec<Snapped> =
        picks.iter().map(|(_, q)| snap_with_mode(&img, *q, radius, snap_mode)).collect();
    let dir = Path::new(&target).parent().map(Path::to_path_buf).unwrap_or_default();
    let out = match a.flags.get("out").and_then(|v| v.as_deref()) {
        Some(p) => p.to_string(),
        None => dir
            .join("look")
            .join(format!("snap-{view}-{}-{}.png", snaps[0].from[0].round(), snaps[0].from[1].round()))
            .to_string_lossy()
            .into_owned(),
    };
    save_png(&sheet(&img, &snaps, radius), &out)?;
    let list: Vec<Value> = snaps
        .iter()
        .zip(&picks)
        .enumerate()
        .map(|(i, (s, (n, _)))| {
            let mut o = json!({ "n": i + 1, "from": r2(s.from), "kind": s.kind });
            if let Some(n) = n {
                o["point"] = json!(n);
            }
            if s.corner {
                o["to"] = r2(s.to);
                o["movedPx"] = json!((s.moved * 100.0).round() / 100.0);
                o["sigmaPx"] = json!((s.sigma_px * 1000.0).round() / 1000.0);
                o["sharpness"] = json!((s.sharpness * 100.0).round() / 100.0);
                if !s.alternatives.is_empty() {
                    o["alternatives"] = json!(s
                        .alternatives
                        .iter()
                        .map(|(q, st)| json!({ "at": r2(*q), "strength": (st * 100.0).round() / 100.0 }))
                        .collect::<Vec<_>>());
                }
            } else {
                o["to"] = Value::Null;
            }
            if let Some(w) = &s.warning {
                o["warning"] = json!(w);
            }
            o
        })
        .collect();
    let apply = a.flags.get("apply");
    if let Some(names) = apply {
        if is_img {
            return Err("--apply needs a scene: sight snap <scene> <view> ... --apply".into());
        }
        let given: Vec<String> = names
            .as_deref()
            .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
            .unwrap_or_default();
        let mut done = vec![];
        for (i, (s, (n, _))) in snaps.iter().zip(&picks).enumerate() {
            let Some(name) = given.get(i).cloned().or_else(|| n.clone()) else {
                return Err(crate::Error::InvalidInput(format!(
                    "pick {} has no point name: --apply name1,name2,... in the order of the picks",
                    i + 1
                )));
            };
            if !s.corner {
                continue;
            }
            let e = sc.points.entry(name.clone()).or_default();
            e.insert(view.clone(), r2(s.to));
            done.push(name);
        }
        let msg = format!("snapped {} in {view}", done.join(", "));
        sc.state.get_or_insert_with(Default::default).journal.push(msg.clone());
        let mut res = match sizes(&sc, &target)
            .and_then(|sz| solve::report(&sc, &sz, &ctx.priors, ctx.full).map(|r| (r, sz)))
        {
            Ok((rep, sz)) => {
                sc.state = Some(rep.state);
                let mut o = rep.json;
                o["next"] = json!(next_step(ctx, &sc, &target, Some(&sz)));
                o
            }
            Err(e) => json!({ "ok": false, "waiting": e, "next": next_step(ctx, &sc, &target, None) }),
        };
        save(&target, &sc)?;
        res["changed"] = json!(msg);
        res["snaps"] = json!(list);
        res["picture"] = json!(out);
        return Ok(res);
    }
    let unsure: Vec<String> = snaps
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.corner || s.warning.is_some())
        .map(|(i, _)| (i + 1).to_string())
        .collect();
    Ok(json!({
        "ok": true,
        "picture": out,
        "radius": radius,
        "mode": mode_str,
        "snaps": list,
        "read": "Magenta: your pick and the search radius. Green: the corner/intersection chosen. Cyan: other corners in reach.",
        "next": if unsure.is_empty() {
            if is_img { "look at the picture; if each green cross is on the feature, pick \"to\"".to_string() } else { format!("look at the picture; if each green cross is on the feature, write them: sight snap {target} {view} <same picks> --apply <names>") }
        } else {
            format!("snaps {} need a decision (no corner, or two in reach): look at the picture, then snap again nearer with a smaller --r or keep the pick", unsure.join(", "))
        }
    }))
}
