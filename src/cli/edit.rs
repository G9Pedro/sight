use super::*;
fn length_value(s: &str) -> R<Value> {
    match s.parse::<f64>() {
        Ok(n) if n.is_finite() => Ok(json!(n)),
        Ok(_) => Err("length must be finite".into()),
        Err(_) => Ok(json!(s)),
    }
}

pub fn apply(sc: &mut Scene, a: &Args) -> R<String> {
    let cmd = a.need(0, "command")?;
    match cmd {
        "view" => {
            let name = a.need(1, "view name")?.to_string();
            if a.flags.contains_key("rm") {
                sc.views.shift_remove(&name);
                return Ok(format!("removed view {name}"));
            }
            let v = sc.views.entry(name.clone()).or_default();
            if let Some(f) = a.get("frame") {
                v.frame = Some(f.to_string());
            }
            if let Some(s) = a.get("size") {
                v.size = Some(xy(s)?);
            }
            if let Some(x) = a.f("fov")? {
                v.fov_deg = Some(x);
            }
            if let Some(x) = a.f("fov-sigma")? {
                v.fov_sigma_deg = Some(x);
            }
            if let Some(x) = a.f("range")? {
                v.range_m = Some(x);
            }
            if let Some(x) = a.f("range-sigma")? {
                v.range_sigma = Some(x);
            }
            if let Some(x) = a.f("tilt")? {
                v.tilt_deg = Some(x);
            }
            if let Some(x) = a.f("tilt-sigma")? {
                v.tilt_sigma_deg = Some(x);
            }
            if let Some(x) = a.get("lens") {
                v.lens = Some(x.to_string());
            }
            if let Some(x) = a.get("video") {
                v.video = Some(x.to_string());
            }
            if let Some(x) = a.f("t")? {
                v.t = Some(x);
            }
            if let Some(x) = a.get("utc") {
                v.utc = Some(x.to_string());
            }
            if let Some(u) = a.get("up") {
                let n: Vec<f64> = u.split(',').map(num).collect::<R<_>>()?;
                if n.len() != 4 {
                    return Err(
                        "--up X1,Y1,X2,Y2: a line in the frame from bottom to top of something vertical"
                            .into(),
                    );
                }
                v.up = Some([[n[0], n[1]], [n[2], n[3]]]);
            }
            Ok(format!("view {name}"))
        }
        "pick" => {
            let sigma = a.f("sigma")?;
            let snap_opt = match a.get("snap") {
                Some(s) => Some(crate::snap::SnapMode::parse(s)? != crate::snap::SnapMode::Off),
                None => None,
            };
            let mut n = 0;
            for p in &a.pos[1..] {
                let (lhs, rhs) = p.split_once('=').ok_or_else(|| format!("\"{p}\": give point@view=X,Y"))?;
                let (pt, view) =
                    lhs.split_once('@').ok_or_else(|| format!("\"{p}\": give point@view=X,Y"))?;
                if !sc.views.contains_key(view) {
                    return Err(crate::Error::InvalidInput(format!(
                        "\"{p}\": no view \"{view}\" (add it with `sight view`)"
                    )));
                }
                if rhs == "-" {
                    if let Some(e) = sc.points.get_mut(pt) {
                        e.shift_remove(view);
                        if e.keys().all(|k| k == "sigmaPx" || k == "snap") {
                            sc.points.shift_remove(pt);
                        }
                    }
                    continue;
                }
                let q = xy(rhs)?;
                let e = sc.points.entry(pt.to_string()).or_default();
                e.insert(view.to_string(), json!(q));
                if let Some(s) = sigma {
                    e.insert("sigmaPx".into(), json!(s));
                }
                if let Some(sn) = snap_opt {
                    e.insert("snap".into(), json!(sn));
                }
                n += 1;
            }
            Ok(format!("{n} picks"))
        }
        "cylinder" => {
            let name = a.need(1, "cylinder name")?.to_string();
            let view = a.need(2, "view")?.to_string();
            if !sc.views.contains_key(&view) {
                return Err(crate::Error::InvalidInput(format!(
                    "no view \"{view}\" (add it with `sight view`)"
                )));
            }
            let l0 = xy(a.need(3, "L0 X,Y")?)?;
            let l1 = xy(a.need(4, "L1 X,Y")?)?;
            let r0 = xy(a.need(5, "R0 X,Y")?)?;
            let r1 = xy(a.need(6, "R1 X,Y")?)?;
            let c = sc.cylinders.entry(name.clone()).or_insert(CylinderSpec {
                limbs: IndexMap::new(),
                diameter: None,
                sigma: None,
                axis_point: None,
            });
            c.limbs.insert(view, [[l0, l1], [r0, r1]]);
            if let Some(d) = a.get("diameter") {
                c.diameter = Some(length_value(d)?);
            }
            if let Some(s) = a.f("sigma")? {
                c.sigma = Some(s);
            }
            if let Some(ax) = a.get("axis") {
                c.axis_point = Some(ax.to_string());
            }
            Ok(format!("cylinder {name}"))
        }
        "shadow" => {
            let top = a.need(1, "top point")?.to_string();
            let tip = a.need(2, "shadow tip point")?.to_string();
            let view = a.need(3, "view")?.to_string();
            if !sc.views.contains_key(&view) {
                return Err(crate::Error::InvalidInput(format!(
                    "no view \"{view}\" (add it with `sight view`)"
                )));
            }
            let sigma_deg = a.f("sigma")?;
            let group = a.get("group").map(String::from);
            sc.shadows.retain(|s| !(s.top == top && s.tip == tip && s.view == view));
            sc.shadows.push(ShadowSpec { top: top.clone(), tip: tip.clone(), view, sigma_deg, group });
            Ok(format!("shadow {top}->{tip}"))
        }
        "curve" => {
            let kind = a.need(1, "curve kind (parabola|circle|catenary)")?.to_string();
            let pts: Vec<String> = a.pos[2..].to_vec();
            if pts.len() < 4 {
                return Err("curve needs 4 or more point names".into());
            }
            let plane = match a.get("plane") {
                Some(s) => {
                    let parts: Vec<String> =
                        s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
                    if parts.len() != 3 {
                        return Err("--plane needs three point names: through,along1,along2".into());
                    }
                    Some([parts[0].clone(), parts[1].clone(), parts[2].clone()])
                }
                None => None,
            };
            sc.curves.push(CurveSpec {
                name: a.get("name").map(String::from),
                kind: kind.clone(),
                points: pts,
                plane,
                sigma: a.f("sigma")?,
            });
            Ok(format!("curve {kind}"))
        }
        "bay" => {
            let pts: Vec<String> = a.pos[1..].to_vec();
            if pts.len() < 3 {
                return Err("bay needs 3 or more point names".into());
            }
            let indices = match a.get("indices") {
                Some(s) => Some(s.split(',').map(|x| num(x.trim())).collect::<R<Vec<f64>>>()?),
                None => None,
            };
            sc.bays.push(BaySpec {
                name: a.get("name").map(String::from),
                points: pts,
                indices,
                pitch: a.get("pitch").map(length_value).transpose()?,
                sigma: a.f("sigma")?,
            });
            Ok("bay".into())
        }
        "circle" => {
            let name = a.need(1, "circle name")?.to_string();
            let view = a.need(2, "view")?.to_string();
            let pts: Vec<[f64; 2]> = a.pos[3..].iter().map(|s| xy(s)).collect::<R<_>>()?;
            let c = sc.circles.entry(name.clone()).or_insert(CircleSpec {
                rim: IndexMap::new(),
                diameter: None,
                sigma: None,
                orientation: None,
            });
            if !pts.is_empty() {
                c.rim.insert(view, pts);
            }
            if let Some(d) = a.get("diameter") {
                c.diameter = Some(length_value(d)?);
            }
            if let Some(s) = a.f("sigma")? {
                c.sigma = Some(s);
            }
            if a.flags.contains_key("vertical") {
                c.orientation = Some("vertical".into());
            } else if let Some(o) = a.get("orientation") {
                c.orientation = Some(o.to_string());
            }
            Ok(format!("circle {name}"))
        }
        "bar" => {
            let (x, y, l) = (a.need(1, "A")?, a.need(2, "B")?, a.need(3, "length (meters or OBJECT.DIM)")?);
            sc.bars.retain(|b| !((b.a == x && b.b == y) || (b.a == y && b.b == x)));
            sc.bars.push(BarSpec {
                name: a.get("name").map(String::from),
                a: x.into(),
                b: y.into(),
                length: length_value(l)?,
                sigma: a.f("sigma")?,
            });
            Ok(format!("bar {x}-{y}"))
        }
        "rect" => {
            let pts = [
                a.need(1, "P0")?.into(),
                a.need(2, "P1")?.into(),
                a.need(3, "P2")?.into(),
                a.need(4, "P3")?.into(),
            ];
            let w = length_value(a.need(5, "width")?)?;
            let h = length_value(a.need(6, "height")?)?;
            let orient = if a.flags.contains_key("vertical") {
                Some("vertical".into())
            } else {
                a.get("orientation").map(String::from)
            };
            sc.rects.push(RectSpec {
                name: a.get("name").map(String::from),
                points: pts,
                width: w,
                height: h,
                orientation: orient,
                sigma: a.f("sigma")?,
            });
            Ok("rect".into())
        }
        "coplanar" => {
            let pts: Vec<String> = a.pos[1..].to_vec();
            if pts.len() < 4 {
                return Err("coplanar needs 4 or more point names".into());
            }
            sc.coplanar.push(CoplanarSpec {
                name: a.get("name").map(String::from),
                points: pts,
                sigma: a.f("sigma")?,
            });
            Ok("coplanar".into())
        }
        "level" => {
            let g = a.need(1, "group")?.to_string();
            let pts: Vec<String> = a.pos[2..].to_vec();
            let (sigma, z, zs) = (a.f("sigma")?, a.f("z")?, a.f("z-sigma")?);
            let e = sc.level.entry(g.clone()).or_insert(LevelSpec::List(vec![]));
            for p in pts {
                if !e.points().contains(&p) {
                    e.points_mut().push(p);
                }
            }
            if sigma.is_some() || z.is_some() || zs.is_some() {
                let pts = e.points().clone();
                let (s0, z0, zs0) = match e {
                    LevelSpec::Full { sigma, z, z_sigma, .. } => (*sigma, *z, *z_sigma),
                    _ => (None, None, None),
                };
                *e = LevelSpec::Full { points: pts, sigma: sigma.or(s0), z: z.or(z0), z_sigma: zs.or(zs0) };
            }
            Ok(format!("level {g}"))
        }
        "vertical" => {
            let (x, y) = (a.need(1, "A")?, a.need(2, "B")?);
            sc.vertical.push(match a.f("sigma")? {
                Some(s) => VerticalSpec::Full { points: [x.into(), y.into()], sigma: Some(s) },
                None => VerticalSpec::Pair([x.into(), y.into()]),
            });
            Ok(format!("vertical {x}-{y}"))
        }
        "right" => {
            let tri = [a.need(1, "A")?.into(), a.need(2, "B")?.into(), a.need(3, "C")?.into()];
            if a.flags.contains_key("3d") {
                sc.right_angles_3d.push(tri);
                Ok("right angle 3d".into())
            } else {
                sc.right_angles.push(tri);
                Ok("right angle".into())
            }
        }
        "parallel" | "equal" => {
            let p = PairSpec {
                name: a.get("name").map(String::from),
                a: [a.need(1, "A")?.into(), a.need(2, "B")?.into()],
                b: [a.need(3, "C")?.into(), a.need(4, "D")?.into()],
                sigma: a.f("sigma")?,
            };
            if cmd == "parallel" {
                sc.parallel.push(p)
            } else {
                sc.equal.push(p)
            }
            Ok(cmd.to_string())
        }
        "plane" => {
            sc.planes.push(PlaneSpec {
                name: a.get("name").map(String::from),
                through: a.need(1, "through")?.into(),
                along: [a.need(2, "along1")?.into(), a.need(3, "along2")?.into()],
                points: a.pos[4..].to_vec(),
                sigma: a.f("sigma")?,
            });
            Ok("plane".into())
        }
        "horizon" => {
            let view = a.need(1, "view")?.to_string();
            let pts: Vec<[f64; 2]> = a.pos[2..].iter().map(|s| xy(s)).collect::<R<_>>()?;
            let v = sc.views.get_mut(&view).ok_or_else(|| format!("no view \"{view}\""))?;
            v.horizon = Some(pts);
            if let Some(s) = a.f("sigma")? {
                v.horizon_sigma_deg = Some(s);
            }
            Ok(format!("horizon {view}"))
        }
        "measure" => {
            let kind = a.need(1, "kind")?.to_string();
            let m = MeasureSpec {
                name: a.get("name").map(String::from),
                kind,
                a: a.need(2, "A")?.into(),
                b: a.pos.get(3).cloned(),
                c: a.pos.get(4).cloned(),
                truth: a.f("truth")?,
            };
            let label = m.label();
            sc.measures.retain(|x| x.label() != label);
            sc.measures.push(m);
            Ok(format!("measure {label}"))
        }
        "rm" => {
            let (kind, name) = (a.need(1, "kind")?, a.need(2, "name")?);
            match kind {
                "point" => {
                    sc.points.shift_remove(name);
                }
                "pick" => {
                    let (p, v) = name.split_once('@').ok_or("rm pick point@view")?;
                    if let Some(e) = sc.points.get_mut(p) {
                        e.shift_remove(v);
                    }
                }
                "view" => {
                    sc.views.shift_remove(name);
                    for e in sc.points.values_mut() {
                        e.shift_remove(name);
                    }
                }
                "circle" => {
                    sc.circles.shift_remove(name);
                }
                "cylinder" => {
                    sc.cylinders.shift_remove(name);
                }
                "shadow" => {
                    sc.shadows.retain(|s| format!("{}-{}", s.top, s.tip) != name && s.top != name && s.group.as_deref() != Some(name));
                }
                "curve" => {
                    sc.curves.retain(|c| c.name.as_deref() != Some(name));
                }
                "bay" => {
                    sc.bays.retain(|b| b.name.as_deref() != Some(name));
                }
                "plane" => {
                    sc.planes.retain(|p| p.name.as_deref() != Some(name) && p.through != name);
                }
                "level" => {
                    sc.level.shift_remove(name);
                }
                "bar" => sc.bars.retain(|b| b.name.as_deref() != Some(name) && format!("{}-{}", b.a, b.b) != name && format!("{} to {}", b.a, b.b) != name),
                "rect" => sc.rects.retain(|r| r.name.as_deref() != Some(name)),
                "coplanar" => sc.coplanar.retain(|c| c.name.as_deref() != Some(name)),
                "measure" => sc.measures.retain(|m| m.label() != name),
                _ => return Err("rm kinds: point, pick, view, circle, cylinder, shadow, curve, bay, plane, level, bar, rect, coplanar, measure".into()),
            }
            Ok(format!("removed {kind} {name}"))
        }
        "note" => {
            sc.note = Some(a.pos[1..].join(" "));
            Ok("note".into())
        }
        _ => Err(crate::Error::InvalidInput(format!("unknown command \"{cmd}\" (sight help)"))),
    }
}

pub(crate) fn batch(ctx: &Ctx, path: &str, text: &str) -> R<Value> {
    let mut sc =
        if Path::new(path).exists() { load(path)? } else { Scene { version: Some(1), ..Default::default() } };
    let mut n = 0;
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let words = split_words(line);
        let la = parse(&words);
        apply(&mut sc, &la).map_err(|e| format!("line {}: {e}", i + 1))?;
        n += 1;
    }

    solve_and_save(ctx, path, &mut sc, Some(format!("batch of {n}")))
}
pub fn split_words(s: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut q = false;
    for ch in s.chars() {
        match ch {
            '"' => q = !q,
            c if c.is_whitespace() && !q => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
