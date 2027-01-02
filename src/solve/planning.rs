//! Variance attribution and discrete candidate observation planning.
type CovarianceUpdate = dyn Fn(&Fit, &[Vec<f64>]) -> Option<Vec<f64>> + Sync;

use super::*;

#[cfg(not(target_arch = "wasm32"))]
pub fn explain(
    sc: &Scene,
    sizes: &IndexMap<String, [f64; 2]>,
    priors: &Priors,
    which: Option<&str>,
) -> R<Value> {
    let (report, fit) = super::reporting::report_with_fit(sc, sizes, priors, false)?;
    let list: Vec<_> = sc
        .measures
        .iter()
        .enumerate()
        .filter(|(_, m)| which.is_none_or(|w| m.label() == w || m.name.as_deref() == Some(w)))
        .collect();
    if list.is_empty() {
        return Err(match which {
            Some(w) => crate::Error::InvalidInput(format!(
                "no measure named \"{w}\" (measures: {})",
                sc.measures.iter().map(|m| m.label()).collect::<Vec<_>>().join(", ")
            )),
            None => "no measures: add one with `sight measure <scene> distance A B`".into(),
        });
    }
    let mut out = vec![];
    for (index, m) in list {
        let mut o = report.json["measures"][index].clone();
        let (_, unit, widen) = fit.measure_fn(m)?;
        let key = if unit == "m" { "errorM" } else { "errorDeg" };
        let Some(err) = o[key].as_f64() else {
            out.push(o);
            continue;
        };
        let g = fit.measurement_gradient(m)?;
        let Some((total, parts)) = fit.gradient_contributions(&g) else {
            o["subInchReady"] = json!(false);
            out.push(o);
            continue;
        };
        if !total.is_finite() || total <= 0. {
            o["subInchReady"] = json!(false);
            out.push(o);
            continue;
        }
        let mut by_class: IndexMap<Class, f64> = IndexMap::new();
        let mut by_item: IndexMap<(Class, String), f64> = IndexMap::new();
        for (l, v) in fit.labels.iter().zip(&parts) {
            *by_class.entry(l.class).or_insert(0.0) += v;
            let item = match l.class {
                Class::Click => {
                    format!("clicks in view {}", l.item.rsplit_once('@').map(|x| x.1).unwrap_or(&l.item))
                }
                _ => l.item.clone(),
            };
            *by_item.entry((l.class, item)).or_insert(0.0) += v;
        }
        let added = fit.systematic.variance(&g, total);
        let total = total + added;
        let mut classes: Vec<(&str, f64)> = by_class.into_iter().map(|(c, v)| (c.name(), v)).collect();
        let mut items: Vec<((&str, String), f64)> =
            by_item.into_iter().map(|((c, i), v)| ((c.name(), i), v)).collect();
        if added > 0.0 {
            classes.push(("systematic", added));
            items.push((("systematic", fit.systematic.source().into()), added));
        }
        classes.sort_by(|a, b| b.1.total_cmp(&a.1));
        items.sort_by(|a, b| b.1.total_cmp(&a.1));
        let chain: Vec<Value> = items
            .iter()
            .take(6)
            .filter(|(_, v)| *v / total > 0.01)
            .map(|((cl, it), v)| {
                let local = (total - 0.75 * v).max(0.0).sqrt() * widen;
                let halved = if err > total.sqrt() * widen * (1.0 + 1e-6) { err } else { local };
                json!({ "source": format!("{}: {}", cl, it), "share": r3(v / total), "ifHalved": r3(halved) })
            })
            .collect();
        let scale: Vec<Value> = fit
            .c
            .bars
            .iter()
            .map(|b| json!(format!("{} = {} m +- {} ({})", b.name, b.l, b.sigma, b.source)))
            .chain(fit.c.rects.iter().map(|rc| {
                json!(format!("rect {} = {}x{} m +- {} ({})", rc.name, rc.w, rc.h, rc.w_sigma, rc.source))
            }))
            .chain(fit.c.circles.iter().filter_map(|ci| {
                ci.diameter.map(|d| {
                    json!(format!(
                        "{} diameter = {} m +- {} ({})",
                        ci.name,
                        d,
                        ci.sigma,
                        ci.source.clone().unwrap_or_default()
                    ))
                })
            }))
            .chain(fit.c.cylinders.iter().filter_map(|cy| {
                cy.diameter.map(|d| {
                    json!(format!(
                        "{} cylinder diameter = {} m +- {} ({})",
                        cy.name,
                        d,
                        cy.sigma,
                        cy.source.clone().unwrap_or_default()
                    ))
                })
            }))
            .chain(fit.c.bays.iter().filter_map(|b| {
                b.pitch.map(|pk| {
                    json!(format!(
                        "{} bay pitch = {} m +- {} ({})",
                        b.name,
                        pk,
                        b.pitch_sigma,
                        b.source.clone().unwrap_or_default()
                    ))
                })
            }))
            .collect();
        o["byClass"] = json!(classes
            .iter()
            .filter(|(_, v)| *v / total > 0.005)
            .map(|(c, v)| json!([c, r3(v / total)]))
            .collect::<Vec<_>>());
        o["chain"] = json!(chain);
        o["scaleFrom"] = json!(scale);
        if widen > 1.0 {
            o["note"] = json!(format!("widened {:.1}x for a rim picked round less than half", widen));
        }
        out.push(o);
    }
    Ok(
        json!({ "ok": true, "explain": out, "reliability": report.json["reliability"], "fit": report.json["fit"], "varianceFactor": r3(fit.vf), "scaleFusion": fit.scale_fusion_json(), "diagnostics": report.json["diagnostics"], "warnings": report.json["warnings"], "scaleResiduals":report.json["scaleResiduals"] }),
    )
}

struct Action {
    what: String,
    cmd: String,
    rows: Vec<Vec<(usize, f64)>>,
    extra: Option<Box<CovarianceUpdate>>,
}

fn gain(scov: &SchurCov, vf: f64, us: &[Vec<f64>], rows: &[Vec<(usize, f64)>]) -> Vec<f64> {
    let k = rows.len();
    let p = scov.part.p;
    let ca: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| {
            let mut v = vec![0.0; p];
            for &(j, val) in r {
                v[j] = val;
            }
            scov.mul_vec(&v)
        })
        .collect();
    let dot_sparse = |r: &Vec<(usize, f64)>, x: &[f64]| r.iter().map(|(j, v)| v * x[*j]).sum::<f64>();
    let mut s = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            s[i][j] = dot_sparse(&rows[i], &ca[j]) + if i == j { 1.0 } else { 0.0 };
        }
    }
    us.iter()
        .map(|u| {
            let au: Vec<f64> = rows.iter().map(|r| dot_sparse(r, u)).collect();
            match solve_small(&s, &au) {
                Some(x) => vf * au.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>(),
                None => 0.0,
            }
        })
        .collect()
}

pub fn next(
    sc: &Scene,
    sizes: &IndexMap<String, [f64; 2]>,
    priors: &Priors,
    which: Option<&str>,
    scene_path: &str,
    top: usize,
) -> R<Value> {
    let (fit, _) = fit_rejecting(sc, sizes, priors, sc.state.as_ref())?;
    let c = &fit.c;
    let Some(scov) = fit.scov.as_ref() else {
        return Err(
            "no covariance: the fit is not held in every direction; read the warnings of `sight solve` first"
                .into(),
        );
    };
    let targets: Vec<&MeasureSpec> = sc
        .measures
        .iter()
        .filter(|m| which.is_none_or(|w| m.label() == w || m.name.as_deref() == Some(w)))
        .collect();
    if targets.is_empty() {
        return Err("no measures to improve: add one with `sight measure`".into());
    }
    let funcs: Vec<(Func, f64)> =
        targets.iter().map(|m| fit.measure_fn(m).map(|(f, _, w)| (f, w))).collect::<R<Vec<_>>>()?;
    let gs: Vec<_> = targets.iter().map(|m| fit.measurement_gradient(m)).collect::<R<_>>()?;
    let us: Vec<Vec<f64>> = gs.iter().map(|g| scov.mul_vec(g)).collect();
    let var0: Vec<f64> =
        gs.iter().zip(&us).map(|(g, u)| fit.vf * g.iter().zip(u).map(|(a, b)| a * b).sum::<f64>()).collect();
    let cams: Vec<Camera> = (0..c.nv()).map(|v| fit.cam(v)).collect();
    let p = &fit.p;
    let mut acts: Vec<Action> = vec![];
    for v in 0..c.nv() {
        let [w, h] = c.sizes[v];
        for r in 0..c.n() {
            if c.seen[v].contains_key(&r) || c.circles.iter().any(|ci| ci.r == r) {
                continue;
            }
            let Some(prediction) = fit.prediction(v, r) else { continue };
            let q = prediction.pixel.0;
            if !(q[0] >= 0. && q[1] >= 0. && q[0] <= w && q[1] <= h) {
                continue;
            }
            let Some([sx, sy]) = fit.prediction_sigma(&prediction) else { continue };
            // Use all fitted columns, including radial calibration when free.
            let mut rows = Vec::from(prediction.rows);
            for (_, value) in rows.iter_mut().flatten() {
                *value /= c.click;
            }
            acts.push(Action {
                what: format!(
                    "pick \"{}\" in view \"{}\": the fit puts it at ({:.1}, {:.1}) +- {:.1} px",
                    c.refs[r],
                    c.views[v],
                    q[0],
                    q[1],
                    2.0 * sx.hypot(sy)
                ),
                cmd: format!("sight pick {scene_path} {}@{}={:.1},{:.1}", c.refs[r], c.views[v], q[0], q[1]),
                rows,
                extra: None,
            });
        }
    }
    for v in 0..c.nv() {
        if c.specs[v].firm_fov().is_some() {
            continue;
        }
        let lens_row = vec![(7 * v + 5, 100.), (7 * v + 6, 100.)];
        acts.push(Action { what: format!("give the lens of view \"{}\" (horizontal field of view to 1%, from the camera model and zoom)", c.views[v]), cmd: format!("sight view {scene_path} {} --fov <deg>", c.views[v]), rows: vec![lens_row], extra: None });
    }
    for b in &c.bars {
        if b.sigma / b.l > 0.005 {
            let tight = (b.l * 0.002).max(0.005);
            let delta = sub(&fit.at(b.a), &fit.at(b.b));
            let distance = norm(&delta);
            if distance <= 1e-12 || !distance.is_finite() {
                continue;
            }
            let mut row = Vec::with_capacity(6);
            for (point, sign) in [(b.a, 1.), (b.b, -1.)] {
                for (axis, difference) in delta.into_iter().enumerate() {
                    row.push((fit.prob.xo + 3 * point + axis, sign * difference / distance / tight));
                }
            }
            acts.push(Action {
                what: format!("tighten scale bar \"{}\" (currently +- {:.3} m) or add a tighter known object (ISO container, pallet, wheel rim, license plate)", b.name, b.sigma),
                cmd: format!("sight bar {scene_path} {} {} <known> --sigma {:.3}", c.refs[b.a], c.refs[b.b], tight),
                rows: vec![row],
                extra: None,
            });
        }
    }
    for (v, camera) in cams[..c.nv()].iter().enumerate() {
        if c.horizons.iter().any(|h| h.0 == v) {
            continue;
        }
        let tilt = camera.tilt_from_nadir_deg();
        let vfov = 2.0 * (c.sizes[v][1] / 2.0 / camera.f).atan() * RAD;
        let Some(gradient) = camera.tilt_gradient(&[p[7 * v], p[7 * v + 1], p[7 * v + 2]]) else { continue };
        let row_t: Vec<_> =
            gradient.into_iter().enumerate().map(|(k, derivative)| (7 * v + k, derivative / 0.3)).collect();
        if 90.0 - tilt < vfov / 2.0 {
            acts.push(Action {
                what: format!(
                    "pick the horizon in view \"{}\" (it should be in the frame, near y = {:.0})",
                    c.views[v],
                    c.sizes[v][1] / 2.0 - camera.f * ((90.0 - tilt) / RAD).tan()
                ),
                cmd: format!("sight horizon {scene_path} {} X1,Y1 X2,Y2", c.views[v]),
                rows: vec![row_t.clone(), row_t],
                extra: None,
            });
        }
    }
    for r in 0..c.n() {
        if c.levels.iter().any(|l| l.refs.contains(&r)) || r == c.datum_ref {
            continue;
        }
        let xo = fit.prob.xo;
        let dr = c.datum_ref;

        let gname = c.datum_name.clone().unwrap_or("ground".into());
        acts.push(Action {
            what: format!(
                "if \"{}\" is at the height of \"{}\" (both on the ground, say), say so",
                c.refs[r], c.refs[dr]
            ),
            cmd: format!("sight level {scene_path} {gname} {} {}", c.refs[dr], c.refs[r]),
            rows: vec![vec![(xo + 3 * r + 2, 1. / 0.03), (xo + 3 * dr + 2, -1. / 0.03)]],
            extra: None,
        });
    }
    let mid = (0..c.n()).fold([0.0; 3], |s, r| add(&s, &fit.at(r), 1.0 / c.n() as f64));
    let base = &cams[0];
    let eye = base.center();
    let rel = sub(&eye, &mid);
    let horiz = rel[0].hypot(rel[1]);
    for (label, turn, steeper) in [
        ("45 degrees to the side", 45.0f64, 0.0f64),
        ("90 degrees to the side", 90.0, 0.0),
        ("45 degrees other side", -45.0, 0.0),
        ("30 degrees steeper", 0.0, 30.0),
        ("45 degrees aside and 25 degrees steeper", 45.0, 25.0),
    ] {
        let az = rel[1].atan2(rel[0]) + turn / RAD;
        let elev = (rel[2].atan2(horiz) + steeper / RAD).min(89.0 / RAD);
        let dist = norm(&rel);
        let e2 = [
            mid[0] + dist * elev.cos() * az.cos(),
            mid[1] + dist * elev.cos() * az.sin(),
            mid[2] + dist * elev.sin(),
        ];
        let cam = Camera::look_at(e2, mid, base.f, base.cx, base.cy);
        let label = label.to_string();
        acts.push(Action {
            what: format!("add a frame from {label} of view \"{}\", showing the same points", c.views[0]),
            cmd: format!("sight view {scene_path} <name> --frame <png>, then `sight connect {scene_path} --apply` or pick the same points"),
            rows: vec![],
            extra: Some(Box::new(move |fit: &Fit, gs: &[Vec<f64>]| new_view_variance(fit, &cam, gs))),
        });
    }

    // New picks shrink the noise share; systematic error found here stays.
    let added: Vec<f64> = gs.iter().zip(&var0).map(|(g, v)| fit.with_systematic(g, *v) - v).collect();
    let scored: Vec<(f64, Vec<f64>, usize)> = acts
        .par_iter()
        .enumerate()
        .map(|(i, a)| {
            let new: Vec<f64> = match &a.extra {
                Some(f) => f(&fit, &gs).unwrap_or_else(|| var0.clone()),
                None => gain(scov, fit.vf, &us, &a.rows)
                    .iter()
                    .zip(&var0)
                    .map(|(g, v)| (v - g).max(0.0))
                    .collect(),
            };
            let score: f64 = new
                .iter()
                .zip(&var0)
                .zip(&added)
                .map(|((n, v), a)| if *v > 0.0 { 1.0 - ((n + a) / (v + a)).sqrt() } else { 0.0 })
                .sum();
            (score, new, i)
        })
        .collect();
    let mut scored = scored;
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let list: Vec<Value> = scored
        .iter()
        .take(top)
        .filter(|s| s.0 > 1e-3)
        .map(|(score, new, i)| {
            let a = &acts[*i];
            let after: Vec<Value> = targets
                .iter()
                .zip(new)
                .zip(&funcs)
                .zip(var0.iter().zip(&added))
                .map(|(((m, n), (_, w)), (v0, a))| {
                    json!([m.label(), r3((v0 + a).sqrt() * w), r3((n + a).sqrt() * w)])
                })
                .collect();
            json!({ "do": a.what, "cmd": a.cmd, "gain": r3(*score), "errorM": after })
        })
        .collect();
    Ok(
        json!({ "ok": true, "next": list, "note": "errorM lists [measure, now, after]. Gains assume the new picks are as good as the old ones; a new view assumes every point is visible in it" }),
    )
}

fn new_view_variance(fit: &Fit, cam: &Camera, gs: &[Vec<f64>]) -> Option<Vec<f64>> {
    let c = &fit.c;
    let p0 = fit.p.len();
    let pn = p0 + 7;
    if pn > 420 {
        return None;
    }
    let sys0 = SchurSystem::assemble(fit.prob.partition.clone(), &fit.rows);
    let info = sys0.to_dense_normal();
    let mut big = Mat::zeros(pn);
    for i in 0..p0 {
        for j in 0..p0 {
            big.a[i * pn + j] = info.a[i * p0 + j];
        }
    }
    let xo = fit.prob.xo;
    for r in 0..c.n() {
        let Some(projection) = cam.linearize_visible(WorldPoint(fit.at(r)), 0.) else {
            continue;
        };
        let Pixel([u, v]) = projection.pixel;
        if u < 0.0 || v < 0.0 || u > c.sizes[0][0] || v > c.sizes[0][1] {
            continue;
        }
        // This trial varies R and t independently. Capture guidance instead
        // rotates the entire camera frame, including t.
        let rotation = projection.camera.left_rotation(projection.rotated);
        for (k, rotation_row) in rotation.into_iter().enumerate() {
            let row: [(usize, f64); 10] = std::array::from_fn(|j| {
                let (column, derivative) = match j {
                    0..=2 => (p0 + j, rotation_row[j]),
                    3..=5 => (p0 + j, projection.camera.0[k][j - 3]),
                    6 => (p0 + 6, projection.log_focal[k]),
                    _ => (xo + 3 * r + j - 7, projection.world.0[k][j - 7]),
                };
                (column, derivative / c.click)
            });
            for &(i, a) in &row {
                for &(j, b) in &row {
                    big.a[i * pn + j] += a * b;
                }
            }
        }
    }
    for j in 0..7 {
        big.a[(p0 + j) * pn + p0 + j] += 1e-6;
    }
    let (lb, _) = cholesky_ridged(&big)?;
    Some(
        gs.iter()
            .map(|g| {
                let mut gg = g.clone();
                gg.resize(pn, 0.0);
                let x = chol_solve(&lb, &gg);
                fit.vf * gg.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>()
            })
            .collect(),
    )
}
