//! Resolve named observations, constraints, scale anchors and per-view metadata.

use super::factors::{compile_silhouettes, Factors, Names};
use super::{
    enu, Bar, Bay, Circ, Compiled, Coplanar, Ctl, Curve, CurveKind, Cyl, CylLimb, Level, Obs, Pair, Plane,
    Rect, RectOrient, Rim, RobustMode, Shadow, R,
};
use crate::geom::*;
use crate::json::IndexMap;
use crate::priors::Priors;
use crate::scene::{EdgePick, LevelSpec, PairSpec, Scene, ViewSpec};
use std::collections::{HashMap, HashSet};

impl Compiled {
    pub fn new(sc: &Scene, sizes: &IndexMap<String, [f64; 2]>, priors: &Priors) -> R<Compiled> {
        let click = sc.click();
        let views: Vec<String> = sc.views.keys().cloned().collect();
        if views.is_empty() {
            return Err("no views: add one with `sight view <scene> <name> --frame <png>`".into());
        }
        let vi: HashMap<&str, usize> = views.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
        let mut refs: Vec<String> = vec![];
        let mut ref_index: HashMap<String, usize> = HashMap::new();
        let add_ref = |n: &str, refs: &mut Vec<String>, ri: &mut HashMap<String, usize>| -> R<usize> {
            if ri.contains_key(n) {
                return Err(crate::Error::InvalidInput(format!("\"{n}\" is named twice")));
            }
            ri.insert(n.to_string(), refs.len());
            refs.push(n.to_string());
            Ok(refs.len() - 1)
        };
        let mut obs = vec![];
        for (name, spec) in &sc.points {
            let r = add_ref(name, &mut refs, &mut ref_index)?;
            let sg = spec.get("sigmaPx").and_then(|v| v.as_f64()).unwrap_or(click);
            for (k, val) in spec {
                if k == "sigmaPx" || k == "snap" {
                    continue;
                }
                let v = *vi.get(k.as_str()).ok_or_else(|| {
                    format!("point \"{name}\": no view named \"{k}\" (views: {})", views.join(", "))
                })?;
                if !sg.is_finite() || sg <= 0.0 {
                    return Err(crate::Error::InvalidInput(format!(
                        "point \"{name}\": pick uncertainty must be positive"
                    )));
                }
                let (q, whitening) = if val.is_object() {
                    let edge: EdgePick = crate::json::from_value(val.clone())
                        .map_err(|e| format!("point \"{name}\" in view \"{k}\": invalid edge pick: {e}"))?;
                    let [nx, ny] = edge.normal;
                    let sn = edge.sigma_normal_px;
                    if sn <= 0.0 || (nx.hypot(ny) - 1.0).abs() > 1e-6 {
                        return Err(crate::Error::InvalidInput(format!("point \"{name}\" in view \"{k}\": expected a unit normal and positive sigmaNormalPx")));
                    }
                    (edge.xy, [[nx / sn, ny / sn], [-ny / sg, nx / sg]])
                } else {
                    let q = sc
                        .point_pixel(name, k)
                        .ok_or_else(|| format!("point \"{name}\" in view \"{k}\": give [x, y]"))?;
                    (q, [[1.0 / sg, 0.0], [0.0, 1.0 / sg]])
                };
                obs.push(Obs { v, r, q, whitening });
            }
        }
        let mut circles = vec![];
        for (name, c) in &sc.circles {
            let r = add_ref(&format!("{name}.center"), &mut refs, &mut ref_index)?;
            ref_index.entry(name.clone()).or_insert(r);
            let mut rims = vec![];
            for (k, pts) in &c.rim {
                let v =
                    *vi.get(k.as_str()).ok_or_else(|| format!("circle \"{name}\": no view named \"{k}\""))?;
                let ellipse = fit_ellipse(pts);
                let arc = ellipse.as_ref().map(|e| arc_covered(e, pts)).unwrap_or(0.0);
                rims.push(Rim { v, pts: pts.clone(), ellipse, arc });
            }
            if !rims.iter().any(|x| x.ellipse.is_some()) {
                return Err(crate::Error::InvalidInput(format!("circle \"{name}\": give 6 or more rim points, spread round the rim, in at least one view")));
            }
            let (diameter, source, prior_sigma) = match &c.diameter {
                None => (None, None, None),
                Some(v) => {
                    let k = priors.length(v)?;
                    (Some(k.meters), Some(k.source), k.sigma)
                }
            };
            let vertical = c.orientation.as_deref().is_some_and(|o| o.eq_ignore_ascii_case("vertical"));
            circles.push(Circ {
                name: name.clone(),
                r,
                rims,
                diameter,
                source,
                sigma: c.sigma.or(prior_sigma).unwrap_or(0.05),
                vertical,
            });
        }
        {
            let mut ensure_ref = |nm: &str| {
                if ref_index.contains_key(nm) {
                    return;
                }
                if let Some(base) = nm.strip_suffix(".center") {
                    if let Some(&r) = ref_index.get(base) {
                        ref_index.insert(nm.to_string(), r);
                        return;
                    }
                }
                let r = refs.len();
                ref_index.insert(nm.to_string(), r);
                refs.push(nm.to_string());
            };
            for spec in sc.level.values() {
                for p in spec.points() {
                    ensure_ref(p);
                }
            }
            for v in &sc.vertical {
                let (a, b, _) = v.pair();
                ensure_ref(a);
                ensure_ref(b);
            }
            for b in &sc.bars {
                ensure_ref(&b.a);
                ensure_ref(&b.b);
            }
            for rc in &sc.rects {
                for p in &rc.points {
                    ensure_ref(p);
                }
            }
            for cp in &sc.coplanar {
                for p in &cp.points {
                    ensure_ref(p);
                }
            }
            for t in &sc.right_angles {
                for p in t {
                    ensure_ref(p);
                }
            }
            for t in &sc.right_angles_3d {
                for p in t {
                    ensure_ref(p);
                }
            }
            for pl in &sc.planes {
                ensure_ref(&pl.through);
                ensure_ref(&pl.along[0]);
                ensure_ref(&pl.along[1]);
                for p in &pl.points {
                    ensure_ref(p);
                }
            }
            for pr in sc.parallel.iter().chain(&sc.equal) {
                for p in pr.a.iter().chain(&pr.b) {
                    ensure_ref(p);
                }
            }
            for sh in &sc.shadows {
                ensure_ref(&sh.top);
                ensure_ref(&sh.tip);
            }
            for cv in &sc.curves {
                for p in &cv.points {
                    ensure_ref(p);
                }
                if let Some(pl) = &cv.plane {
                    for p in pl {
                        ensure_ref(p);
                    }
                }
            }
            for bay in &sc.bays {
                for p in &bay.points {
                    ensure_ref(p);
                }
            }
            for cy in sc.cylinders.values() {
                if let Some(ap) = &cy.axis_point {
                    ensure_ref(ap);
                }
                for p in cy.axis_ends.iter().flatten() {
                    ensure_ref(p);
                }
            }
            for e in &sc.edges {
                ensure_ref(&e.a);
                ensure_ref(&e.b);
            }
        }
        let n = refs.len();
        if n == 0 {
            return Err("no points or circles to fit".into());
        }
        let circle_refs: HashSet<usize> = circles.iter().map(|c| c.r).collect();
        let mut picked_refs: HashSet<usize> = HashSet::new();
        for o in &obs {
            picked_refs.insert(o.r);
        }
        let unpicked: HashSet<usize> =
            (0..n).filter(|r| !picked_refs.contains(r) && !circle_refs.contains(r)).collect();
        let rf = |nm: &str, wh: &str| -> R<usize> {
            if let Some(&r) = ref_index.get(nm) {
                return Ok(r);
            }
            if let Some(base) = nm.strip_suffix(".center") {
                if let Some(&r) = ref_index.get(base) {
                    return Ok(r);
                }
            }
            Err(crate::Error::InvalidInput(format!("{wh}: no point or circle named \"{nm}\"")))
        };
        let mut levels = vec![];
        for (name, spec) in &sc.level {
            let pts = spec.points();
            if pts.is_empty() {
                return Err(crate::Error::InvalidInput(format!("level group \"{name}\" has no points")));
            }
            let (sigma, z, zs) = match spec {
                LevelSpec::List(_) => (None, None, None),
                LevelSpec::Full { sigma, z, z_sigma, .. } => (*sigma, *z, *z_sigma),
            };
            let refs_: R<Vec<usize>> =
                pts.iter().map(|p| rf(p, &format!("level group \"{name}\""))).collect();
            levels.push(Level {
                name: name.clone(),
                refs: refs_?,
                sigma: sigma.unwrap_or(0.03),
                z,
                z_sigma: zs.unwrap_or(1.0),
            });
        }
        let mut verticals = vec![];
        for v in &sc.vertical {
            let (a, b, s) = v.pair();
            verticals.push((rf(a, "vertical")?, rf(b, "vertical")?, s.unwrap_or(0.03)));
        }
        let mut bars = vec![];
        for b in &sc.bars {
            let k = priors.length(&b.length)?;
            bars.push(Bar {
                name: b.name.clone().unwrap_or_else(|| format!("{} to {}", b.a, b.b)),
                a: rf(&b.a, "bar")?,
                b: rf(&b.b, "bar")?,
                l: k.meters,
                sigma: b.sigma.unwrap_or(k.sigma.unwrap_or(0.05)),
                source: k.source,
            });
        }
        let mut rects = vec![];
        for (i, rc) in sc.rects.iter().enumerate() {
            let name = rc.name.clone().unwrap_or_else(|| format!("rect {}", i + 1));
            let pts = [
                rf(&rc.points[0], &name)?,
                rf(&rc.points[1], &name)?,
                rf(&rc.points[2], &name)?,
                rf(&rc.points[3], &name)?,
            ];
            let kw = priors.length(&rc.width)?;
            let kh = priors.length(&rc.height)?;
            let orient = match rc.orientation.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
                Some("horizontal" | "level") => RectOrient::Horizontal,
                Some("vertical" | "wall") => RectOrient::Vertical,
                _ => RectOrient::Any,
            };
            rects.push(Rect {
                name,
                pts,
                w: kw.meters,
                h: kh.meters,
                w_sigma: rc.sigma.or(kw.sigma).unwrap_or(0.01),
                h_sigma: rc.sigma.or(kh.sigma).unwrap_or(0.01),
                orient,
                source: format!("{} x {}", kw.source, kh.source),
            });
        }
        check_distances(&refs, &bars, &rects)?;
        let mut coplanar = vec![];
        for (i, cp) in sc.coplanar.iter().enumerate() {
            let name = cp.name.clone().unwrap_or_else(|| format!("coplanar {}", i + 1));
            if cp.points.len() < 4 {
                return Err(crate::Error::InvalidInput(format!("{name}: give 4 or more points")));
            }
            let rfs: R<Vec<usize>> = cp.points.iter().map(|p| rf(p, &name)).collect();
            coplanar.push(Coplanar { name, refs: rfs?, sigma: cp.sigma.unwrap_or(0.02) });
        }
        let mut angles = vec![];
        for t in &sc.right_angles {
            angles.push([rf(&t[0], "rightAngles")?, rf(&t[1], "rightAngles")?, rf(&t[2], "rightAngles")?]);
        }
        let mut angles_3d = vec![];
        for t in &sc.right_angles_3d {
            angles_3d.push([
                rf(&t[0], "rightAngles3d")?,
                rf(&t[1], "rightAngles3d")?,
                rf(&t[2], "rightAngles3d")?,
            ]);
        }
        let mut planes = vec![];
        for (i, pl) in sc.planes.iter().enumerate() {
            let wh = format!("plane {}", pl.name.clone().unwrap_or((i + 1).to_string()));
            let refs_: R<Vec<usize>> = pl.points.iter().map(|p| rf(p, &wh)).collect();
            planes.push(Plane {
                name: wh.clone(),
                through: rf(&pl.through, &wh)?,
                u0: rf(&pl.along[0], &wh)?,
                u1: rf(&pl.along[1], &wh)?,
                refs: refs_?,
                sigma: pl.sigma.unwrap_or(0.05),
            });
        }
        let pairs = |list: &Vec<PairSpec>, kind: &str, def: f64| -> R<Vec<Pair>> {
            list.iter()
                .map(|p| {
                    Ok(Pair {
                        name: p
                            .name
                            .clone()
                            .unwrap_or_else(|| format!("{kind} {}-{} {}-{}", p.a[0], p.a[1], p.b[0], p.b[1])),
                        a: [rf(&p.a[0], kind)?, rf(&p.a[1], kind)?],
                        b: [rf(&p.b[0], kind)?, rf(&p.b[1], kind)?],
                        sigma: p.sigma.unwrap_or(def),
                    })
                })
                .collect()
        };
        let parallel = pairs(&sc.parallel, "parallel", 1.0)?;
        let equal = pairs(&sc.equal, "equal", 0.05)?;
        let mut sun_groups: Vec<String> = vec![];
        let mut shadows = vec![];
        for sh in &sc.shadows {
            let v =
                *vi.get(sh.view.as_str()).ok_or_else(|| format!("shadow: no view named \"{}\"", sh.view))?;
            let gname = sh
                .group
                .as_deref()
                .filter(|g| !g.trim().is_empty())
                .map(|g| g.trim().to_string())
                .or_else(|| {
                    sc.views[&sh.view]
                        .utc
                        .as_deref()
                        .filter(|u| !u.trim().is_empty())
                        .map(|u| u.trim().to_string())
                })
                .unwrap_or_else(|| sh.view.clone());
            let group = match sun_groups.iter().position(|g| g == &gname) {
                Some(idx) => idx,
                None => {
                    sun_groups.push(gname);
                    sun_groups.len() - 1
                }
            };
            shadows.push(Shadow {
                top: rf(&sh.top, "shadow")?,
                tip: rf(&sh.tip, "shadow")?,
                view: v,
                group,
                sigma: sh.sigma_deg.unwrap_or(0.5) / RAD,
            });
        }
        let mut curves = vec![];
        for (i, cv) in sc.curves.iter().enumerate() {
            let name = cv.name.clone().unwrap_or_else(|| format!("curve {}", i + 1));
            let kind = match cv.kind.to_ascii_lowercase().as_str() {
                "parabola" => CurveKind::Parabola,
                "circle" => CurveKind::Circle,
                "catenary" => CurveKind::Catenary,
                other => {
                    return Err(crate::Error::InvalidInput(format!(
                        "{name}: unknown curve kind \"{other}\" (use parabola, circle, or catenary)"
                    )))
                }
            };
            let min_pts = if cv.plane.is_some() { 3 } else { 4 };
            if cv.points.len() < min_pts {
                return Err(crate::Error::InvalidInput(format!("{name}: give {min_pts} or more points")));
            }
            let rfs: R<Vec<usize>> = cv.points.iter().map(|p| rf(p, &name)).collect();
            let plane = match &cv.plane {
                Some([th, u0, u1]) => Some([rf(th, &name)?, rf(u0, &name)?, rf(u1, &name)?]),
                None => None,
            };
            curves.push(Curve { name, kind, refs: rfs?, plane, sigma: cv.sigma.unwrap_or(0.03) });
        }
        let mut bays = vec![];
        for (i, bay) in sc.bays.iter().enumerate() {
            let name = bay.name.clone().unwrap_or_else(|| format!("bay {}", i + 1));
            if bay.points.len() < 2 {
                return Err(crate::Error::InvalidInput(format!("{name}: give 2 or more points")));
            }
            let rfs: R<Vec<usize>> = bay.points.iter().map(|p| rf(p, &name)).collect();
            let indices = match &bay.indices {
                Some(idx) => {
                    if idx.len() != bay.points.len() {
                        return Err(crate::Error::InvalidInput(format!(
                            "{name}: indices length ({}) must match points length ({})",
                            idx.len(),
                            bay.points.len()
                        )));
                    }
                    idx.clone()
                }
                None => (0..bay.points.len()).map(|k| k as f64).collect(),
            };
            let (pitch, source, prior_sigma) = match &bay.pitch {
                None => (None, None, None),
                Some(v) => {
                    let k = priors.length(v)?;
                    (Some(k.meters), Some(k.source), k.sigma)
                }
            };
            let sigma = bay.sigma.unwrap_or(0.03);
            bays.push(Bay {
                name,
                refs: rfs?,
                indices,
                pitch,
                pitch_sigma: prior_sigma.unwrap_or(sigma),
                source,
                sigma,
            });
        }
        let names = Names { views: &vi, point: &rf, click };
        let mut cylinders = vec![];
        for (name, cy) in &sc.cylinders {
            if cy.limbs.is_empty() && cy.silhouettes.values().all(Vec::is_empty) {
                return Err(crate::Error::InvalidInput(format!(
                    "cylinder \"{name}\": give limb edges or silhouettes in at least one view"
                )));
            }
            let mut limbs = vec![];
            for (k, edges) in &cy.limbs {
                let v = *vi
                    .get(k.as_str())
                    .ok_or_else(|| format!("cylinder \"{name}\": no view named \"{k}\""))?;
                limbs.push(CylLimb { v, left: edges[0], right: edges[1] });
            }
            let (diameter, source, prior_sigma) = match &cy.diameter {
                None => (None, None, None),
                Some(v) => {
                    let k = priors.length(v)?;
                    (Some(k.meters), Some(k.source), k.sigma)
                }
            };
            let axis_point = match &cy.axis_point {
                Some(ap) => Some(rf(ap, &format!("cylinder \"{name}\""))?),
                None => None,
            };
            let mut compiled = Cyl {
                name: name.clone(),
                limbs,
                diameter,
                source,
                sigma: cy.sigma.or(prior_sigma).unwrap_or(0.05),
                axis_point,
                axis_end: None,
                silhouettes: vec![],
            };
            compile_silhouettes(&mut compiled, cy, &names)?;
            cylinders.push(compiled);
        }
        let factors = Factors::compile(sc, &names, &circles, &cylinders)?;
        if bars.is_empty()
            && rects.is_empty()
            && !circles.iter().any(|c| c.diameter.is_some())
            && !cylinders.iter().any(|cy| cy.diameter.is_some())
            && !bays.iter().any(|b| b.pitch.is_some())
            && sc.control.iter().filter(|k| k.xy.is_some() || k.lng_lat.is_some()).count() < 2
        {
            return Err("nothing gives the scale: `sight bar <scene> A B <meters|object.dim>` between two picked points (sight priors lists objects of published size), `sight rect`, a circle or cylinder with --diameter, a bay pitch, or two map control points".into());
        }
        let mut seen: Vec<IndexMap<usize, V2>> = views.iter().map(|_| IndexMap::new()).collect();
        for o in &obs {
            seen[o.v].insert(o.r, o.q);
        }
        for c in &circles {
            for rim in &c.rims {
                if let Some(e) = &rim.ellipse {
                    seen[rim.v].insert(c.r, e.center);
                }
            }
        }
        for (v, nm) in views.iter().enumerate() {
            let has_cyl = cylinders.iter().any(|cy| cy.seen_in(v));
            if seen[v].is_empty() && !has_cyl {
                return Err(crate::Error::InvalidInput(format!("view \"{nm}\" has no points")));
            }
        }
        let datum_name = sc.datum.clone().or_else(|| levels.first().map(|l| l.name.clone()));
        let datum_level = datum_name.as_ref().and_then(|d| levels.iter().find(|l| &l.name == d));
        let first_picked =
            |rs: &[usize]| rs.iter().copied().find(|r| !unpicked.contains(r)).or_else(|| rs.first().copied());
        let origin_ref = match &sc.origin {
            Some(o) => rf(o, "origin")?,
            None => circles
                .first()
                .map(|c| c.r)
                .or_else(|| datum_level.and_then(|l| first_picked(&l.refs)))
                .or_else(|| (0..n).find(|r| !unpicked.contains(r)))
                .unwrap_or(0),
        };
        let datum_ref = match (datum_level, &datum_name) {
            (Some(l), _) => first_picked(&l.refs).unwrap_or(l.refs[0]),
            (None, Some(d)) => rf(d, "datum")?,
            _ => origin_ref,
        };
        let x_axis = match &sc.x_axis {
            Some(x) => Some(rf(x, "xAxis")?),
            None => None,
        };
        let specs: Vec<ViewSpec> = sc.views.values().cloned().collect();
        let mut sz = vec![];
        for nm in &views {
            sz.push(*sizes.get(nm).ok_or_else(|| {
                format!("view \"{nm}\" has no frame or size: give --frame <image> or --size W,H")
            })?);
        }
        let mut horizons = vec![];
        let mut held = vec![];
        let mut same_lens = vec![];
        for (v, sp) in specs.iter().enumerate() {
            if let Some(h) = &sp.horizon {
                if h.len() < 2 {
                    return Err(crate::Error::InvalidInput(format!(
                        "view \"{}\": give two or more horizon points",
                        views[v]
                    )));
                }
                horizons.push((v, h.clone(), sp.horizon_sigma_deg.unwrap_or(0.3) / RAD));
            }
            if let Some(ts) = sp.tilt_sigma_deg {
                let t = sp
                    .tilt_deg
                    .ok_or_else(|| format!("view \"{}\": tiltSigmaDeg needs tiltDeg", views[v]))?;
                if ts <= 0.0 {
                    return Err(crate::Error::InvalidInput(format!(
                        "view \"{}\": tiltSigmaDeg must be above 0",
                        views[v]
                    )));
                }
                held.push((v, t / RAD, ts / RAD));
            }
            if let Some(l) = &sp.lens {
                let u = *vi.get(l.as_str()).filter(|&&u| u != v).ok_or_else(|| format!("view \"{}\": \"lens\" names another view shot through the same lens; \"{l}\" is not one", views[v]))?;
                same_lens.push((v, u, sp.lens_sigma.unwrap_or(0.02)));
            }
        }
        let geo_origin = sc.geo_origin.or_else(|| {
            let ll: Vec<V2> = sc.control.iter().filter_map(|k| k.lng_lat).collect();
            (!ll.is_empty()).then(|| {
                [
                    ll.iter().map(|q| q[0]).sum::<f64>() / ll.len() as f64,
                    ll.iter().map(|q| q[1]).sum::<f64>() / ll.len() as f64,
                ]
            })
        });
        let datums: Vec<(String, f64)> = sc.datums.iter().map(|(k, v)| (k.clone(), *v)).collect();
        let mut controls = vec![];
        for k in &sc.control {
            let Some(&r) = ref_index.get(&k.point) else { continue };
            let xy = k.xy.or_else(|| Some(enu(geo_origin.as_ref()?, k.lng_lat.as_ref()?)));
            let datum = match &k.datum {
                Some(d) => Some(datums.iter().position(|x| &x.0 == d).ok_or_else(|| format!("control \"{}\": datum \"{d}\" is not in \"datums\" (give \"datums\": {{\"{d}\": <sigma m>}})", k.point))?),
                None => None,
            };
            controls.push(Ctl {
                r,
                xy,
                z: k.z,
                sigma: k.sigma,
                z_sigma: k.z_sigma.unwrap_or(k.sigma),
                datum,
            });
        }
        let k1: Vec<Option<f64>> = specs
            .iter()
            .map(|sp| match &sp.k1 {
                Some(crate::json::Value::String(s)) if s == "auto" => Some(0.05),
                Some(crate::json::Value::Object(o)) => o.get("sigma").and_then(|x| x.as_f64()),
                _ => None,
            })
            .collect();
        let k1_fixed: Vec<f64> = specs
            .iter()
            .map(|sp| {
                sp.k1
                    .as_ref()
                    .and_then(|v| v.as_f64().or_else(|| v.get("value").and_then(|x| x.as_f64())))
                    .unwrap_or(0.0)
            })
            .collect();
        let abs_z = controls.iter().any(|k| k.z.is_some());
        let robust_mode = match sc.robust.as_deref() {
            Some("none") => RobustMode::None,
            Some("tukey") => RobustMode::Tukey,
            Some("auto") => RobustMode::Auto,
            _ => RobustMode::Huber,
        };
        Ok(Compiled {
            abs_z,
            k1_fixed,
            controls,
            datums,
            geo_origin,
            k1,
            views,
            specs,
            sizes: sz,
            refs,
            ref_index,
            obs,
            circles,
            levels,
            verticals,
            bars,
            rects,
            coplanar,
            angles,
            angles_3d,
            angle_sigma: sc.angle_sigma_deg.unwrap_or(1.0) / RAD,
            planes,
            parallel,
            equal,
            shadows,
            sun_groups,
            curves,
            bays,
            cylinders,
            factors,
            unpicked,
            horizons,
            held,
            same_lens,
            seen,
            datum_name,
            origin_ref,
            datum_ref,
            x_axis,
            click,
            robust: robust_mode != RobustMode::None,
            robust_mode,
        })
    }
    pub fn has_up(&self) -> bool {
        !self.levels.is_empty()
            || !self.verticals.is_empty()
            || !self.horizons.is_empty()
            || !self.planes.is_empty()
            || !self.circles.is_empty()
            || !self.curves.is_empty()
            || self.cylinders.iter().any(Cyl::upright)
            || self.rects.iter().any(|r| r.orient != RectOrient::Any)
            || self.abs_z
            || self.specs.iter().any(|s| s.tilt_deg.is_some())
    }
    pub fn n(&self) -> usize {
        self.refs.len()
    }
    pub fn nv(&self) -> usize {
        self.views.len()
    }
}

/// Reject mutually exclusive dimensions before optimization can compromise
/// between them. Reversing the endpoints does not change the observation.
fn check_distances(refs: &[String], bars: &[Bar], rects: &[Rect]) -> R<()> {
    use crate::error::{ScaleConflict, ScaleReading};
    let mut seen: HashMap<(usize, usize), Vec<ScaleReading>> = HashMap::new();
    let mut record = |a: usize, b: usize, name: &str, meters: f64, sigma: f64| -> R<()> {
        if a == b || !meters.is_finite() || meters <= 0. || !sigma.is_finite() || sigma <= 0. {
            return Err(crate::Error::InvalidInput(format!(
                "invalid scale {name}: require distinct endpoints, positive length and positive sigma"
            )));
        }
        let previous = seen.entry((a.min(b), a.max(b))).or_default();
        let reading = ScaleReading { name: name.to_owned(), meters, sigma };
        for prior in previous.iter() {
            let combined_sigma = (prior.meters - meters).abs() / prior.sigma.hypot(sigma);
            if combined_sigma > 5.0 {
                return Err(crate::Error::ScaleConflict(Box::new(ScaleConflict {
                    endpoints: [refs[a].clone(), refs[b].clone()],
                    readings: [prior.clone(), reading],
                    combined_sigma,
                })));
            }
        }
        previous.push(reading);
        Ok(())
    };
    for bar in bars {
        record(bar.a, bar.b, &bar.name, bar.l, bar.sigma)?;
    }
    for rect in rects {
        let [a, b, c, d] = rect.pts;
        for (i, j) in [(a, b), (c, d)] {
            record(i, j, &rect.name, rect.w, rect.w_sigma)?;
        }
        for (i, j) in [(b, c), (a, d)] {
            record(i, j, &rect.name, rect.h, rect.h_sigma)?;
        }
        for (i, j) in [(a, c), (b, d)] {
            record(i, j, &rect.name, rect.w.hypot(rect.h), rect.w_sigma.hypot(rect.h_sigma))?;
        }
    }
    Ok(())
}
