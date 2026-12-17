use super::*;

fn svg(sc: &Scene, path: &str, view: &str, a: &Args, ctx: &Ctx, solve_scene: bool) -> R<Value> {
    let solved = if solve_scene {
        sizes(sc, path).ok().and_then(|sz| {
            let s = crate::snap::auto(sc, path).0;
            solve::report(&s, &sz, &ctx.priors, true).ok().map(|r| r.json)
        })
    } else {
        None
    };
    crate::look::write_svg_if_requested(sc, path, view, solved.as_ref(), a)?
        .ok_or_else(|| "missing SVG output".into())
}

pub(super) fn run(cmd: &str, a: &Args, ctx: &Ctx) -> R<Value> {
    Ok(match cmd {
        "edge-pair" => {
            let target = a.need(1, "scene or frame")?.to_string();
            let lower = target.to_lowercase();
            let is_img = [".png", ".jpg", ".jpeg"].iter().any(|e| lower.ends_with(e));
            let (mut sc, view, rest) = if is_img {
                let mut sc = Scene::default();
                sc.views.insert("a".into(), ViewSpec { frame: Some(target.clone()), ..Default::default() });
                (sc, "a".to_string(), 2)
            } else {
                let sc = load(&target)?;
                match a.pos.get(2) {
                    Some(v) if sc.views.contains_key(v) => (sc, v.clone(), 3),
                    _ => {
                        let v = sc.views.keys().next().cloned().ok_or_else(|| {
                            format!("the scene has no views: sight view {target} a --frame <png|jpg>")
                        })?;
                        (sc, v, 2)
                    }
                }
            };
            let tok_a = a.need(rest, "first edge point or X,Y")?.to_string();
            let tok_b = a.need(rest + 1, "second edge point or X,Y")?.to_string();
            let resolve_pt = |tok: &str| -> R<(Option<String>, [f64; 2])> {
                if let Ok(q) = xy(tok) {
                    Ok((None, q))
                } else if let Some(q) = sc.point_pixel(tok, &view) {
                    Ok((Some(tok.to_string()), q))
                } else {
                    Err(crate::Error::InvalidInput(format!(
                        "\"{tok}\" is neither X,Y nor a point picked in view \"{view}\""
                    )))
                }
            };
            let (name_a, p0) = resolve_pt(&tok_a)?;
            let (name_b, p1) = resolve_pt(&tok_b)?;
            let frame = if is_img { target.clone() } else { crate::look::frame_path(&sc, &target, &view)? };
            let img = crate::image::load(&frame)?;
            let along_px = a.f("along")?.unwrap_or(140.0);
            let search_px = a.f("r")?.unwrap_or(6.0);
            let pol = match a.get("polarity") {
                Some(s) => crate::edge_pair::EdgePolarity::parse(s)?,
                None => crate::edge_pair::EdgePolarity::Auto,
            };
            let fit = crate::edge_pair::edge_pair_from_bar(&img, p0, p1, along_px, search_px, pol)?;
            let mid_a =
                [0.5 * (fit.edge_a[0][0] + fit.edge_a[1][0]), 0.5 * (fit.edge_a[0][1] + fit.edge_a[1][1])];
            let mid_b =
                [0.5 * (fit.edge_b[0][0] + fit.edge_b[1][0]), 0.5 * (fit.edge_b[0][1] + fit.edge_b[1][1])];
            let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
            let r2p = |p: [f64; 2]| [(p[0] * 100.0).round() / 100.0, (p[1] * 100.0).round() / 100.0];
            let mut out = json!({
                "ok": true,
                "view": view,
                "separationPx": r3(fit.separation_px),
                "sigmaPx": r3(fit.sigma_px),
                "rmsPx": r3(fit.rms_px),
                "angleDeg": (fit.angle_rad * crate::geom::RAD * 100.0).round() / 100.0,
                "polarity": fit.polarity.as_str(),
                "pointA": r2p(mid_a),
                "pointB": r2p(mid_b),
                "edgeA": [r2p(fit.edge_a[0]), r2p(fit.edge_a[1])],
                "edgeB": [r2p(fit.edge_b[0]), r2p(fit.edge_b[1])],
                "inliersA": fit.inliers_a,
                "inliersB": fit.inliers_b,
            });
            if a.flags.contains_key("apply") {
                let (Some(na), Some(nb)) = (name_a, name_b) else {
                    return Err("--apply requires two named scene points (not raw X,Y)".into());
                };
                let sigma_each = (fit.sigma_px / std::f64::consts::SQRT_2).max(0.01);
                for (nm, original, mid, key) in [(&na, p0, mid_a, "pointA"), (&nb, p1, mid_b, "pointB")] {
                    let pick = EdgePick::from_fit(original, mid, fit.normal, sigma_each);
                    let e = sc.points.entry(nm.clone()).or_default();
                    e.insert(view.clone(), json!(pick));
                    out[key] = json!(r2p(pick.xy));
                }
                out["applied"] = json!([format!("{na}@{view}"), format!("{nb}@{view}")]);
                out["solve"] = solve_and_save(ctx, &target, &mut sc, Some(format!("edge-pair {na}-{nb}")))?;
            }
            out
        }
        "look" => {
            let target = a.need(1, "scene or frame")?.to_string();
            let lower = target.to_lowercase();
            let is_img = [".png", ".jpg", ".jpeg"].iter().any(|e| lower.ends_with(e));
            let (sc, path, view, rest) = if is_img {
                let abs = std::fs::canonicalize(&target)
                    .map_err(|e| format!("{target}: {e}"))?
                    .to_string_lossy()
                    .trim_start_matches(r"\\?\")
                    .to_string();
                let mut sc = Scene::default();
                sc.views.insert("a".into(), ViewSpec { frame: Some(abs), ..Default::default() });
                (sc, target.clone(), "a".to_string(), 2)
            } else {
                let sc = load(&target)?;
                let v = a
                    .pos
                    .get(2)
                    .cloned()
                    .or_else(|| sc.views.keys().next().cloned())
                    .ok_or("the scene has no views: sight view <scene> a --frame <png|jpg>")?;
                (sc, target.clone(), v, 3)
            };
            if a.flags.contains_key("svg") {
                svg(&sc, &path, &view, a, ctx, !is_img)?
            } else {
                let want_plate = a.flags.contains_key("plate") || a.pos.len() > rest + 1;
                if want_plate {
                    let mut targets: Vec<(String, [f64; 2])> = vec![];
                    for tok in a.pos.get(rest..).unwrap_or_default() {
                        if let Ok(q) = xy(tok) {
                            targets.push((format!("{:.0},{:.0}", q[0], q[1]), q));
                        } else if let Some(q) = sc.point_pixel(tok, &view) {
                            targets.push((tok.clone(), q));
                        } else {
                            return Err(crate::Error::InvalidInput(format!(
                                "\"{tok}\" is neither X,Y nor a point picked in view \"{view}\""
                            )));
                        }
                    }
                    if targets.is_empty() {
                        for nm in sc.points.keys() {
                            if let Some(q) = sc.point_pixel(nm, &view) {
                                targets.push((nm.clone(), q));
                            }
                        }
                    }
                    crate::look::look_plate(
                        &sc,
                        &path,
                        &view,
                        &targets,
                        a.f("r")?.unwrap_or(28.0),
                        a.get("out"),
                    )?
                } else {
                    let at = match a.pos.get(rest) {
                        None => None,
                        Some(tok) => match xy(tok) {
                            Ok(q) => Some(q),
                            Err(_) => Some(sc.point_pixel(tok, &view).ok_or_else(|| {
                                format!("\"{tok}\" is neither X,Y nor a point in view \"{view}\"")
                            })?),
                        },
                    };
                    crate::look::look(&sc, &path, &view, at, a.f("r")?, a.get("out"))?
                }
            }
        }
        "overlay" => {
            let path = a.need(1, "scene path")?;
            let sc = load(path)?;
            let view = a
                .pos
                .get(2)
                .cloned()
                .or_else(|| sc.views.keys().next().cloned())
                .ok_or("scene has no views")?;
            if a.flags.contains_key("svg") {
                let svg_res = svg(&sc, path, &view, a, ctx, true)?;
                if a.get("out").is_some() {
                    let mut png_res =
                        crate::look::overlay(&sc, path, &view, &ctx.priors, a.get("out"), a.f("vec-scale")?)?;
                    png_res["svg"] = svg_res;
                    png_res
                } else {
                    svg_res
                }
            } else {
                crate::look::overlay(&sc, path, &view, &ctx.priors, a.get("out"), a.f("vec-scale")?)?
            }
        }
        "rectify" => {
            let path = a.need(1, "scene path")?;
            let view = a.need(2, "view")?;
            let plane = a.need(3, "plane name or A,B,C")?;
            let sc = load(path)?;
            let units = a.get("units").unwrap_or("both");
            crate::look::rectify_with_options(
                &sc,
                path,
                view,
                plane,
                &ctx.priors,
                crate::look::PlaneExport { ppm: a.f("ppm")?, pad: a.f("pad")?, units, out: a.get("out") },
            )?
        }
        "ortho" => {
            let path = a.need(1, "scene path")?;
            let sc = load(path)?;
            let view = a
                .pos
                .get(2)
                .cloned()
                .or_else(|| sc.views.keys().next().cloned())
                .ok_or("scene has no views")?;
            let units = a.get("units").unwrap_or("both");
            crate::look::ortho_with_options(
                &sc,
                path,
                &view,
                &ctx.priors,
                a.f("z")?,
                a.get("level"),
                crate::look::PlaneExport { ppm: a.f("ppm")?, pad: a.f("pad")?, units, out: a.get("out") },
            )?
        }
        _ => return Err(crate::Error::InvalidInput(format!("unknown view command {cmd}"))),
    })
}
