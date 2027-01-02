//! Control rejection and native report serialization.
use super::*;

fn control_drops(fit: &Fit) -> Vec<(String, f64)> {
    let Some(sc) = &fit.scov else { return vec![] };
    let mut rows: IndexMap<&str, Vec<usize>> = IndexMap::new();
    for (i, l) in fit.labels.iter().enumerate() {
        if l.class == Class::Control {
            rows.entry(l.item.as_str()).or_default().push(i);
        }
    }
    let np = fit.prob.p;
    rows.into_iter()
        .map(|(name, ix)| {
            let m = ix.len();
            let jr: Vec<Vec<f64>> = ix
                .iter()
                .map(|&i| {
                    let mut v = vec![0.0; np];
                    let w = fit.rows[i].weight;
                    for &(k, val) in &fit.rows[i].entries {
                        v[k] = val * w;
                    }
                    v
                })
                .collect();
            let cj: Vec<Vec<f64>> = jr.iter().map(|row| sc.mul_vec(row)).collect();
            let mut a = Mat::zeros(m);
            for (u, residual_row) in jr[..m].iter().enumerate() {
                for (v, covariance_column) in cj[..m].iter().enumerate() {
                    a.add(
                        u,
                        v,
                        if u == v { 1.0 + 1e-9 } else { 0.0 } - dot_n(residual_row, covariance_column),
                    );
                }
            }
            let rk: Vec<f64> = ix.iter().map(|&i| fit.rows[i].res * fit.rows[i].weight).collect();
            let drop = match cholesky(&a) {
                Some(l) => {
                    let ai = chol_inverse(&l);
                    let q = ai.mul_vec(&rk);
                    dot_n(&rk, &q)
                }
                None => 0.0,
            };
            (name.to_string(), drop)
        })
        .collect()
}

fn dot_n(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn state_of(fit: &Fit) -> State {
    let c = &fit.c;
    let mut st = State::default();
    for (v, view) in c.views.iter().enumerate() {
        st.cameras.insert(view.clone(), fit.cam(v));
    }
    for (r, reference) in c.refs.iter().enumerate() {
        st.positions.insert(reference.clone(), fit.at(r));
    }
    for (i, ci) in c.circles.iter().enumerate() {
        st.radii.insert(ci.name.clone(), fit.p[fit.prob.ro + i]);
        if let Some(ai) = fit.prob.azidx[i] {
            st.circle_azimuths.insert(ci.name.clone(), fit.p[ai]);
        }
    }
    if fit.scov.is_some() && c.n() <= 200 && c.nv() <= 40 {
        for (v, view) in c.views.iter().enumerate() {
            let mut per_pt = IndexMap::new();
            for (r, reference) in c.refs.iter().enumerate() {
                if let Some(sig) = fit.reproj_sigma_px(v, r) {
                    per_pt.insert(reference.clone(), sig);
                }
            }
            if !per_pt.is_empty() {
                st.reproj_sigma_px.insert(view.clone(), per_pt);
            }
        }
    }
    st
}

pub fn fit_rejecting(
    sc: &Scene,
    sizes: &IndexMap<String, [f64; 2]>,
    priors: &Priors,
    warm: Option<&State>,
) -> R<(Fit, Vec<(String, f64)>)> {
    let mut f = fit(sc, sizes, priors, false, warm)?;
    let placed = |s: &Scene| s.control.iter().filter(|k| k.xy.is_some() || k.lng_lat.is_some()).count();
    let n0 = placed(sc);
    if sc.reject == Some(false) || n0 < 7 {
        return Ok((f, vec![]));
    }
    let limit = (n0 / 5).max(1);
    let mut cur = sc.clone();
    let mut gone = vec![];
    while gone.len() < limit && placed(&cur) > 6 {
        let mut drops = control_drops(&f);
        drops.sort_by(|a, b| b.1.total_cmp(&a.1));
        let Some((name, d)) = drops.into_iter().next() else { break };
        if d < 30.0 {
            break;
        }
        let mut trial = cur.clone();
        trial.control.retain(|k| k.point != name);
        let held = state_of(&f);
        let Ok(g) = fit(&trial, sizes, priors, false, Some(&held)) else { break };
        let real = f.chi2 - g.chi2;
        if real < 30.0 || real < 0.2 * f.chi2 || g.dof <= 0 {
            break;
        }
        gone.push((name, real));
        cur = trial;
        f = g;
    }
    Ok((f, gone))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn report(sc: &Scene, sizes: &IndexMap<String, [f64; 2]>, priors: &Priors, full: bool) -> R<Report> {
    report_with_fit(sc, sizes, priors, full).map(|(report, _)| report)
}

/// Explain consumes the same fitted graph and uncertainty envelope, including
/// rejected map controls and the single-camera focal-length sensitivity scan.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn report_with_fit(
    sc: &Scene,
    sizes: &IndexMap<String, [f64; 2]>,
    priors: &Priors,
    full: bool,
) -> R<(Report, Fit)> {
    let val_rep = crate::connect::validate_scene_correspondences(sc);
    let warm = sc.state.as_ref();
    let (fit, gone) = fit_rejecting(sc, sizes, priors, warm)?;
    let c = &fit.c;
    let nv = c.nv();
    let mut warnings: Vec<String> = val_rep.issues.iter().map(|i| i.message.clone()).collect();
    warnings.extend(fit.notes.clone());
    for (name, d) in &gone {
        warnings.push(format!("set aside the map position of \"{name}\": the rest disagree with it (chi-squared drops {d:.0} without it). It is probably matched to a look-alike corner, or the corner moved: zoom on it in the frame and on the map, fix its match, or give \"reject\": false to keep it"));
    }
    if fit.dof <= 0 {
        warnings.push("no redundancy (as many unknowns as readings): nothing checks the picks; errors come from the stated sigmas alone. Add points seen in more views, or more constraints".into());
    }
    if fit.scov.is_none() {
        warnings.push("the fit is not held in every direction (a camera, a point or a group has nothing fixing it): no errors could be worked out".into());
    }
    let (diag_msgs, rank_info) = fit.geometry_diagnostics();
    warnings.extend(diag_msgs);
    let cams: Vec<Camera> = (0..nv).map(|v| fit.cam(v)).collect();
    let sigma_limit = 3.0 * fit.vf.sqrt();
    let mut worst: Vec<(f64, String)> = vec![];
    for o in &c.obs {
        let q = cams[o.v].project(&fit.at(o.r)).0;
        let px = dist2(&q, &o.q);
        worst.push((px, format!("{}@{}", c.refs[o.r], c.views[o.v])));
        let [rx, ry] = o.residual(q);
        if rx.hypot(ry) > sigma_limit.max(3.5) && px > 3.0 {
            warnings.push(format!(
                "\"{}\" in view \"{}\" is {:.1} px from where the fit puts it ({:.0}, {:.0}): re-pick it, or run `sight pick {}@{}=-` to drop it if it is not the same feature as in the other views",
                c.refs[o.r], c.views[o.v], px, q[0], q[1], c.refs[o.r], c.views[o.v]
            ));
        }
    }
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    if fit.vf > 4.0 {
        warnings.push(format!("the picks and constraints disagree by {:.1} times their stated sigmas; every error is widened by that. Look at the largest residuals first", fit.vf.sqrt()));
    }
    let mut runaway = false;
    for (v, current_camera) in cams[..nv].iter().enumerate() {
        if c.specs[v].fov_deg.is_none() {
            let hfov = current_camera.hfov_deg(c.sizes[v][0]);
            let solved_range = norm(&sub(&current_camera.center(), &fit.at(c.origin_ref)));
            let range_runaway = c.specs[v]
                .range_m
                .is_some_and(|rm| rm > 0.0 && (solved_range > 2.2 * rm || solved_range < 0.4 * rm));
            if hfov < 6.0 || range_runaway {
                runaway = true;
                let exp = c.specs[v].range_m.map(|rm| format!(" vs rangeM {rm:.0} m")).unwrap_or_default();
                warnings.push(format!(
                    "ORTHOGRAPHIC DEGENERACY: view \"{}\" solved to {:.1} deg HFOV (range {:.0} m{exp}) with no --fov prior; narrow-FOV runaway biases depths and heights. Pass --fov DEG (and --fov-sigma) for the camera/drone lens",
                    c.views[v], hfov, solved_range
                ));
            }
        }
    }
    let shared_px_sep = |a: usize, b: usize| -> f64 {
        (0..nv)
            .filter_map(|v| match (c.seen[v].get(&a), c.seen[v].get(&b)) {
                (Some(qa), Some(qb)) => Some(dist2(qa, qb)),
                _ => None,
            })
            .fold(0.0f64, f64::max)
    };
    for &[a, b, cc] in &c.angles {
        let la = (fit.at(a)[0] - fit.at(b)[0]).hypot(fit.at(a)[1] - fit.at(b)[1]);
        let lc = (fit.at(cc)[0] - fit.at(b)[0]).hypot(fit.at(cc)[1] - fit.at(b)[1]);
        for (u, v_pt, len) in [(a, b, la), (cc, b, lc)] {
            let px_sep = shared_px_sep(u, v_pt);
            if len < 0.05 && (px_sep > 4.0 || len < 0.01) {
                warnings.push(format!(
                    "COLLAPSED RIGHT ANGLE: edge \"{}\"- \"{}\" in right-angle {}-{}-{} collapsed to {:.3} m (picked {:.0} px apart); right-angle constraints have zero residual at zero length. Add a scale bar or wider view",
                    c.refs[u], c.refs[v_pt], c.refs[a], c.refs[b], c.refs[cc], len, px_sep
                ));
            }
        }
    }
    for &[a, b, cc] in &c.angles_3d {
        let la = norm(&sub(&fit.at(a), &fit.at(b)));
        let lc = norm(&sub(&fit.at(cc), &fit.at(b)));
        for (u, v_pt, len) in [(a, b, la), (cc, b, lc)] {
            let px_sep = shared_px_sep(u, v_pt);
            if len < 0.05 && (px_sep > 4.0 || len < 0.01) {
                warnings.push(format!(
                    "COLLAPSED RIGHT ANGLE: edge \"{}\"- \"{}\" in 3D right-angle {}-{}-{} collapsed to {:.3} m (picked {:.0} px apart); right-angle constraints have zero residual at zero length. Add a scale bar or wider view",
                    c.refs[u], c.refs[v_pt], c.refs[a], c.refs[b], c.refs[cc], len, px_sep
                ));
            }
        }
    }
    if !fit.prob.orphans.is_empty() {
        let names: Vec<String> = fit.prob.orphans.iter().take(6).map(|&r| c.refs[r].clone()).collect();
        let more = if fit.prob.orphans.len() > 6 {
            format!(" (+{} more)", fit.prob.orphans.len() - 6)
        } else {
            String::new()
        };
        warnings.push(format!(
            "UNCONSTRAINED POINTS (z pulled to datum): {}{more} appear in one view with no level/vertical/plane height constraint and drift toward z = 0. Pick them in a second view or bind them to a level/vertical/plane",
            names.join(", ")
        ));
    }
    for &(a, b, _) in &c.verticals {
        if fit.at(b)[2] - fit.at(a)[2] < 0.0 {
            warnings.push(format!("\"{}\" was given as straight above \"{}\" but comes out below it: the fit may be upside down (give a view's `up`), or the pair is the wrong way round", c.refs[b], c.refs[a]));
        }
    }
    if nv > 1 {
        for a in 0..nv {
            let mut widest: f64 = 0.0;
            for b in 0..nv {
                if a != b {
                    widest =
                        widest.max(dot(&row(&cams[a].r, 2), &row(&cams[b].r, 2)).abs().min(1.0).acos() * RAD);
                }
            }
            if widest < 10.0 {
                warnings.push(format!("view \"{}\" looks from within {:.0} degrees of every other view: it adds little depth. Heights and depths need views 15 degrees or more apart", c.views[a], widest));
            }
        }
    }
    for circ in &c.circles {
        for rim in &circ.rims {
            if rim.arc < 200.0 {
                warnings.push(format!("rim of circle \"{}\" in view \"{}\" goes round {:.0} degrees: under half a circle gives no tilt and a loose diameter. Pick it out to its widest points on both sides", circ.name, c.views[rim.v], rim.arc));
            }
        }
    }
    let tilt_err: Vec<f64> = (0..nv).map(|v| fit.tilt_error(v)).collect();
    if nv == 1 {
        let sp = &c.specs[0];
        let barred =
            |a: usize, b: usize| c.bars.iter().any(|x| (x.a == a && x.b == b) || (x.a == b && x.b == a));
        let rect = c.angles.iter().any(|[a, b, cc]| barred(*a, *b) && barred(*b, *cc)) || !c.rects.is_empty();
        let full_rim = c.circles.iter().any(|ci| !ci.vertical && ci.rims.iter().any(|r| r.arc >= 200.0));
        let upright =
            |x: &Bar| c.verticals.iter().any(|v| (v.0 == x.a && v.1 == x.b) || (v.0 == x.b && v.1 == x.a));
        let mast = c.bars.iter().any(&upright) && c.bars.iter().any(|b| !upright(b));
        if !rect && !full_rim && !mast && c.horizons.is_empty() && sp.tilt_sigma_deg.is_none() {
            warnings.push("TILT NOT FIXED: one view, and nothing says how steeply the camera looks down, so a length along the view can be off by tens of percent. Add one: a level circle picked round more than half (`sight circle`); a known rectangle (`sight rect`); a rectangle with both sides as bars and a right angle (`sight right`); a vertical pair of known height next to a level bar; the horizon (`sight horizon`); or `--tilt D --tilt-sigma S` on the view. `sight next` ranks them".into());
        }
    } else {
        let loose: Vec<String> = (0..nv)
            .filter(|v| tilt_err[*v] > 5.0)
            .map(|v| {
                format!("\"{}\" ({:.0} +- {:.0} deg)", c.views[v], cams[v].tilt_from_nadir_deg(), tilt_err[v])
            })
            .collect();
        if !loose.is_empty() && c.has_up() {
            warnings.push(format!("TILT NOT FIXED: view {}. Long-lens views from two directions leave the tilt open, and every height and length along a view with it. Add a view from a third direction, a vertical pair of known rise, a known rectangle (`sight rect`), or `--tilt 0 --tilt-sigma 2` on a straight-down frame", loose.join(", ")));
        }
    }
    for b in &c.bars {
        let only: Vec<usize> =
            (0..nv).filter(|v| c.seen[*v].contains_key(&b.a) || c.seen[*v].contains_key(&b.b)).collect();
        if only.len() != 1 || !c.seen[only[0]].contains_key(&b.a) || !c.seen[only[0]].contains_key(&b.b) {
            continue;
        }
        let stated = |r: usize| c.levels.iter().position(|l| l.refs.contains(&r) && l.z.is_some());
        if let (Some(x), Some(y)) = (stated(b.a), stated(b.b)) {
            if x != y {
                continue;
            }
        }
        if c.angles.iter().any(|t| t.contains(&b.a) && t.contains(&b.b)) {
            continue;
        }
        let fwd = row(&cams[only[0]].r, 2);
        let fh = fwd[0].hypot(fwd[1]);
        let (pa, pb) = (fit.at(b.a), fit.at(b.b));
        let plan = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
        if fh < 1e-6 || plan < 1e-6 {
            continue;
        }
        let along = (((pb[0] - pa[0]) * fwd[0] + (pb[1] - pa[1]) * fwd[1]) / (plan * fh)).abs();
        let per_m = fh / fwd[2].abs().max(0.05) * along;
        if per_m > 0.4 {
            warnings.push(format!("BAR ALONG THE VIEW: bar \"{}\" is in view \"{}\" alone and runs along it: every 0.1 m its ends differ in height changes it by {:.2} m ({:.1}%), and every length scaled from it. Pick both ends at one height (tyres on the ground, both ends of a roof), put each end in a level group with its z, or take the scale from an object across the view", b.name, c.views[only[0]], per_m * 0.1, per_m * 10.0 / b.l));
        }
    }
    for b in &c.bars {
        let fitted = norm(&sub(&fit.at(b.a), &fit.at(b.b)));
        if (fitted - b.l).abs() > 3.0 * b.sigma {
            warnings.push(format!("bar \"{}\" is {} m but the fit makes it {:.2} m: the scale objects disagree, or this one is not what it was taken for", b.name, b.l, fitted));
        }
    }

    let rank_verified = fit.verified_rank();
    let scale_witnesses: Vec<_> = fit
        .rows
        .iter()
        .zip(&fit.labels)
        .filter(|(row, label)| matches!(label.class, Class::Scale | Class::Rect) && row.res.abs() > 3.0)
        .map(|(row, label)| json!({"source":label.item,"residualSigma":row.res}))
        .collect();
    if !scale_witnesses.is_empty() {
        warnings.push("INCONSISTENT SCALE: inspect scaleResiduals and verify the object identity and dimensions independently".into());
    }
    let only_catalog_bar = fit.catalog_only();
    if only_catalog_bar {
        warnings.push("UNVERIFIED OBJECT SCALE: catalog dimensions alone fix the scale. Pixels alone cannot detect a misidentified object. Supply an independent anchor".into());
    }
    let mut verdicts = fit.assess(&sc.measures);
    let camera_blocks = runaway && (!rank_verified || verdicts.cameras_block());
    let mut assessment =
        crate::reliability::Assessment::fit(&fit, camera_blocks, !scale_witnesses.is_empty());
    if runaway && !camera_blocks {
        assessment.review("cameraFlagged");
    }
    let reference =
        c.bars.iter().map(|b| b.l).chain(c.rects.iter().map(|r| r.w.max(r.h))).fold(0.0, f64::max);
    let mut measures = vec![];
    let mut mstate: IndexMap<String, MeasureState> = IndexMap::new();
    let prev = sc.state.as_ref();
    let solves = prev.map(|s| s.solves).unwrap_or(0) + 1;
    let mut values = vec![];
    for m in &sc.measures {
        let (f, unit, widen) = fit.measure_fn(m)?;
        let value = f(&fit.p);
        let gradient = fit.measurement_gradient(m).ok();
        let err = gradient
            .as_ref()
            .and_then(|g| fit.scov.as_ref().map(|cov| (fit.vf * cov.quad_form(g)).sqrt() * widen))
            .unwrap_or(f64::NAN);
        values.push((m.label(), value, err, unit));
        let dom = gradient.map(|g| fit.dominant_gradient(&g, 3)).unwrap_or_default();
        let label = m.label();
        let mut o = json!({ "name": label, "value": r3(value), "unit": unit });
        let error_key = if unit == "deg" { "errorDeg" } else { "errorM" };
        o[error_key] = json!(err);
        if let Some((cls, item, share)) = dom.first() {
            o["limitedBy"] = json!(format!("{cls}: {item} ({:.0}%)", share * 100.0));
        }
        if unit == "m"
            && ["distance", "diameter", "rise", "height", "length"].contains(&m.kind.as_str())
            && !(err).le(&(2.0 * value.abs()))
        {
            o["value"] = Value::Null;
            o["cannotTell"] = json!(format!("the fit puts it at {:.3} +- {:.3} m, an error over twice the size: this is a diagnostic, not a measurement. Follow limitedBy and next", value, err));
        }
        if let Some(t) = m.truth {
            o["truth"] = json!(t);
            o["miss"] = r3(value - t);
        }
        let mut hist =
            prev.and_then(|s| s.measures.get(&label)).map(|s| s.history.clone()).unwrap_or_default();
        if let Some(old) = prev.and_then(|s| s.measures.get(&label)) {
            let moved = value - old.value;
            if moved.abs() > 1e-4 || (err - old.error_m).abs() > 1e-4 {
                o["was"] = json!(format!("{:.3} +- {:.3}", old.value, old.error_m));
            }
        }
        if hist.last().is_none_or(|h| (h[1] - value).abs() > 1e-6 || (h[2] - err).abs() > 1e-6) {
            hist.push([solves as f64, value, err]);
        }
        mstate.insert(label, MeasureState { value, error_m: err, history: hist });
        measures.push(o);
    }

    let mut lens_scan = Value::Null;
    if nv == 1 && c.specs[0].fov_deg.is_none() && !sc.measures.is_empty() {
        let name = &c.views[0];
        let fov0 = cams[0].hfov_deg(c.sizes[0][0]);
        let ks = [0.5, 0.63, 0.8, 1.25, 1.6, 2.0];
        let rows: Vec<Option<(f64, f64, Vec<f64>)>> = ks
            .par_iter()
            .map(|k| {
                let fov = fov0 * k;
                if fov > 130.0 {
                    return None;
                }
                let mut alt = sc.clone();
                alt.state = None;
                let v = alt.views.get_mut(name)?;
                v.fov_deg = Some(fov);
                v.fov_sigma_deg = Some(fov * 0.005);
                v.range_m = None;
                let f2 = crate::solve::fit(&alt, sizes, priors, true, None).ok()?;
                let vals: Vec<f64> = sc
                    .measures
                    .iter()
                    .map(|m| f2.measure_fn(m).map(|(f, _, _)| f(&f2.p)).unwrap_or(f64::NAN))
                    .collect();
                Some((fov, f2.chi2, vals))
            })
            .collect();
        let rows: Vec<(f64, f64, Vec<f64>)> = rows.into_iter().flatten().collect();
        let weight = |c2: f64| (-(c2 - fit.chi2).max(0.0) / (2.0 * fit.vf)).exp();
        let near: Vec<&(f64, f64, Vec<f64>)> =
            rows.iter().filter(|r| weight(r.1) > (-1.35f64).exp()).collect();
        let mut widened: Option<(String, f64, f64)> = None;
        for (i, (label, value, _, unit)) in values.iter().enumerate() {
            let (mut sw, mut s2) = (1.0, 0.0);
            for r in &rows {
                let w = weight(r.1);
                if r.2[i].is_finite() {
                    sw += w;
                    s2 += w * (r.2[i] - value).powi(2);
                }
            }
            let spread = (s2 / sw).sqrt();
            let key = if *unit == "deg" { "errorDeg" } else { "errorM" };
            let cur = measures[i][key].as_f64().unwrap_or(f64::NAN);
            if spread.is_finite() && spread > cur && cur > 0.0 {
                measures[i][key] = json!(spread);
                measures[i]["limitedBy"] = json!("lens: the picks fit a range of lens widths (see lensScan)");
                if let Some(s) = mstate.get_mut(label) {
                    s.error_m = spread;
                    if let Some(last) = s.history.last_mut() {
                        last[2] = spread;
                    }
                }
            }
            if *unit != "m" {
                continue;
            }
            let lo = near.iter().map(|r| r.2[i]).fold(*value, f64::min);
            let hi = near.iter().map(|r| r.2[i]).fold(*value, f64::max);
            if (hi - lo) / value.abs().max(1e-6) > 0.1
                && hi - lo > 0.5
                && widened.as_ref().is_none_or(|w| hi - lo > w.2 - w.1)
            {
                widened = Some((label.clone(), lo, hi));
            }
        }
        if let Some((nm, lo, hi)) = widened {
            let fs: Vec<f64> = near.iter().map(|r| r.0).chain([fov0]).collect();
            warnings.push(format!("LENS NOT FIXED: the picks agree about as well with a lens {:.0} to {:.0} degrees wide, and \"{nm}\" runs {lo:.1} to {hi:.1} m between them (the error covers it). Fix the lens: `--fov D` on the view when the camera is known; the horizon plus a level circle seen whole; the horizon plus a large rectangle with both sides as bars; or a second view", fs.iter().cloned().fold(f64::INFINITY, f64::min), fs.iter().cloned().fold(0.0, f64::max)));
        }
        let mut all: Vec<Value> = rows.iter().map(|r| json!({ "hfovDeg": r3(r.0), "chi2": r3(r.1), "values": r.2.iter().map(|x| r3(*x)).collect::<Vec<_>>() })).collect();
        all.push(json!({ "hfovDeg": r3(fov0), "chi2": r3(fit.chi2), "values": values.iter().map(|v| r3(v.1)).collect::<Vec<_>>(), "best": true }));
        all.sort_by(|a, b| {
            a["hfovDeg"].as_f64().unwrap_or(0.0).total_cmp(&b["hfovDeg"].as_f64().unwrap_or(0.0))
        });
        lens_scan = json!(all);
    }

    for ((item, (label, value, local_error, unit)), verdict) in
        measures.iter_mut().zip(&values).zip(&mut verdicts.verdicts)
    {
        let key = if *unit == "deg" { "errorDeg" } else { "errorM" };
        let sigma = item[key].as_f64().unwrap_or(f64::NAN);
        let valid = super::evidence::resolved(*value, *local_error, sigma);
        if !valid || (runaway && !rank_verified) {
            item["value"] = Value::Null;
            item[key] = Value::Null;
            item["cannotTell"] =
                json!("unresolved covariance or camera gauge: add independent scale and lens controls");
            mstate.shift_remove(label);
        }
        let extreme =
            *unit == "m" && value.is_finite() && crate::reliability::extreme_span(*value, reference);
        if extreme {
            assessment.review("extremeScaleRatio");
            warnings.push(format!("{label} is over 10,000 times the largest reference dimension. Check units, depth and camera geometry."));
        }
        verdict.recheck(sigma);
        if item["value"].is_null() {
            assessment.block("unresolvedMeasurement");
            verdict.withhold("the report withholds this value (see cannotTell)");
        } else if verdict.status == status::Status::Unobservable {
            assessment.review("unobservableMeasurement");
        }
        verdict.write(item);
        item["subInchReady"] = json!(
            !extreme
                && valid
                && verdict.eligible()
                && !runaway
                && *unit == "m"
                && item["value"].is_number()
                && sigma < 0.025
        );
    }

    if let Some(w) = crate::problem::geo::curvature_warning(sc) {
        assessment.review("earthCurvature");
        warnings.push(w);
    }
    if !warnings.is_empty() {
        assessment.review("warnings");
    }
    if assessment.blocked() {
        for item in &mut measures {
            item["subInchReady"] = json!(false);
        }
    }

    let mut views: Vec<Value> = (0..nv)
        .map(|v| {
            let cam = &cams[v];
            let mine: Vec<f64> = c
                .obs
                .iter()
                .filter(|o| o.v == v)
                .map(|o| dist2(&cam.project(&fit.at(o.r)).0, &o.q))
                .collect();
            json!({
                "name": c.views[v],
                "points": mine.len(),
                "rmsPx": r3((mine.iter().map(|x| x * x).sum::<f64>() / mine.len().max(1) as f64).sqrt()),
                "tiltDeg": if c.has_up() { r3(cam.tilt_from_nadir_deg()) } else { Value::Null },
                "tiltErrorDeg": if c.has_up() { r3(tilt_err[v]) } else { Value::Null },
                "azimuthDeg": r3(cam.look_azimuth_deg()),
                "rangeM": r3(norm(&sub(&cam.center(), &fit.at(c.origin_ref)))),
                "hfovDeg": r3(cam.hfov_deg(c.sizes[v][0])),
            })
        })
        .collect();

    views.iter_mut().zip(&verdicts.cameras).for_each(|(view, check)| check.write(view));

    let mut out = json!({
        "ok": true,
        "reliability": assessment.json(),
        "solve": solves,
        "ms": r3(fit.ms),
        "measures": measures,
        "fit": { "chi2": r3(fit.chi2), "dof": fit.dof, "varianceFactor": r3(fit.vf) },
        "views": views,
        "worstPx": worst.iter().take(3).map(|(px, n)| json!([n, r3(*px)])).collect::<Vec<_>>(),
        "scaleFusion": fit.scale_fusion_json(),
        "scaleResiduals": scale_witnesses,
        "warnings": warnings,
    });
    if let Some(o) = verdicts.json() {
        out["observability"] = o;
    }
    if !rank_info.is_null() {
        out["diagnostics"] = rank_info;
    }
    if let Some(start) = &fit.start {
        out["start"] = start.json();
    }
    if !gone.is_empty() {
        out["rejected"] =
            json!(gone.iter().map(|(n, d)| json!({ "point": n, "chi2Drop": r3(*d) })).collect::<Vec<_>>());
    }
    if !lens_scan.is_null() {
        out["lensScan"] = lens_scan;
    }
    let circle_refs: Vec<usize> = c.circles.iter().map(|x| x.r).collect();
    let project_point_views = |r: usize| -> IndexMap<String, Value> {
        let pt = fit.at(r);
        let mut bp = IndexMap::new();
        for (v, camera) in cams[..nv].iter().enumerate() {
            let (q, depth) = camera.project(&pt);
            if depth > 0.0 && q[0].is_finite() && q[1].is_finite() {
                bp.insert(c.views[v].clone(), json!([r3(q[0]), r3(q[1])]));
            }
        }
        bp
    };
    if !c.unpicked.is_empty() {
        let mut bps: IndexMap<String, Value> = IndexMap::new();
        let mut occ: IndexMap<String, Value> = IndexMap::new();
        for r in 0..c.n() {
            if !c.unpicked.contains(&r) {
                continue;
            }
            let bp = project_point_views(r);
            let e: Vec<Value> = (0..3).map(|k| r3(fit.parameter_error(fit.prob.xo + 3 * r + k))).collect();
            bps.insert(c.refs[r].clone(), json!(bp));
            occ.insert(
                c.refs[r].clone(),
                json!({
                    "xyz": fit.at(r).iter().map(|x| r3(*x)).collect::<Vec<_>>(),
                    "errorM": e,
                    "backprojections": bp,
                }),
            );
        }
        out["backprojections"] = json!(bps);
        out["occluded"] = json!(occ);
    }
    if full {
        let pts: IndexMap<String, Value> = (0..c.n())
            .filter(|r| !circle_refs.contains(r))
            .map(|r| {
                let e: Vec<Value> =
                    (0..3).map(|k| r3(fit.parameter_error(fit.prob.xo + 3 * r + k))).collect();
                let mut o =
                    json!({ "xyz": fit.at(r).iter().map(|x| r3(*x)).collect::<Vec<_>>(), "errorM": e });
                if c.unpicked.contains(&r) {
                    o["occluded"] = json!(true);
                    o["backprojections"] = json!(project_point_views(r));
                }
                (c.refs[r].clone(), o)
            })
            .collect();
        out["points"] = json!(pts);
        out["bars"] = json!(c.bars.iter().map(|b| json!({ "name": b.name, "known": b.l, "fitted": r3(norm(&sub(&fit.at(b.a), &fit.at(b.b)))), "source": b.source })).collect::<Vec<_>>());
    }
    if !c.circles.is_empty() {
        out["circles"] = json!(c
            .circles
            .iter()
            .enumerate()
            .map(|(i, ci)| {
                let w = if ci.diameter.is_none() { arc_widening(ci.rims.iter().map(|r| r.arc).fold(0.0, f64::max)) } else { 1.0 };
                let ro = fit.prob.ro;
                json!({ "name": ci.name, "orientation": if ci.vertical { "vertical" } else { "level" }, "diameterM": r3(2.0 * fit.p[ro + i]), "errorM": r3(2.0 * fit.parameter_error(ro + i) * w) })
            })
            .collect::<Vec<_>>());
    }
    if !c.shadows.is_empty() {
        let suno = fit.prob.suno;
        let mut sun_map: IndexMap<String, Value> = IndexMap::new();
        for (g, gname) in c.sun_groups.iter().enumerate() {
            let az = fit.p[suno + 2 * g];
            let el = fit.p[suno + 2 * g + 1];
            let sv = sun_vec(az, el);
            let az_deg = (sv[1].atan2(sv[0]) * RAD + 360.0) % 360.0;
            let el_deg = sv[2].clamp(-1.0, 1.0).asin() * RAD;
            let az_err = fit.parameter_error(suno + 2 * g) * RAD;
            let el_err = fit.parameter_error(suno + 2 * g + 1) * RAD;
            let sh_list: Vec<Value> = c
                .shadows
                .iter()
                .filter(|sh| sh.group == g)
                .map(|sh| {
                    let d = sub(&fit.at(sh.top), &fit.at(sh.tip));
                    let dh = unit(&d);
                    let ang = dot(&dh, &sv).clamp(-1.0, 1.0).acos() * RAD;
                    json!({ "top": c.refs[sh.top], "tip": c.refs[sh.tip], "view": c.views[sh.view], "angleErrDeg": r3(ang) })
                })
                .collect();
            sun_map.insert(
                gname.clone(),
                json!({
                    "azimuthDeg": r3(az_deg),
                    "elevationDeg": r3(el_deg),
                    "elevationErrorDeg": r3(el_err),
                    "azimuthErrorDeg": r3(az_err),
                    "shadows": sh_list,
                }),
            );
        }
        out["sun"] = json!(sun_map);
    }
    if !c.curves.is_empty() {
        let dz = if c.abs_z { 0.0 } else { fit.at(c.datum_ref)[2] };
        let cv_out: Vec<Value> = c
            .curves
            .iter()
            .enumerate()
            .map(|(ci, cv)| {
                let (orig, tang, norm2, d_pl) = fit.prob.curve_plane_basis(c, &fit.p, ci);
                let poff = fit.prob.curve_profile_off(c, ci);
                let (p0, p1, p2) = (fit.p[poff], fit.p[poff + 1], fit.p[poff + 2]);
                let mut u_min = f64::INFINITY;
                let mut u_max = f64::NEG_INFINITY;
                let mut sum_z = 0.0;
                let mut ss = 0.0;
                for &r in &cv.refs {
                    let pt = fit.at(r);
                    let ex = pt[0] - orig[0];
                    let ey = pt[1] - orig[1];
                    let u = tang[0] * ex + tang[1] * ey;
                    let v = norm2[0] * ex + norm2[1] * ey;
                    u_min = u_min.min(u);
                    u_max = u_max.max(u);
                    sum_z += pt[2];
                    let pe = match cv.kind {
                        CurveKind::Parabola => pt[2] - (p0 + p1 * u + p2 * u * u),
                        CurveKind::Circle => (u - p0).hypot(pt[2] - p1) - p2,
                        CurveKind::Catenary => pt[2] - (p1 + catenary_term(p2, u - p0).0),
                    };
                    ss += (v - d_pl).powi(2) + pe * pe;
                }
                let span_m = (u_max - u_min).max(0.0);
                let rms_m = (ss / cv.refs.len().max(1) as f64).sqrt();
                let (apex_abs, sag_m, radius_m) = match cv.kind {
                    CurveKind::Parabola => {
                        let z_at = |u: f64| p0 + p1 * u + p2 * u * u;
                        let u_mid = 0.5 * (u_min + u_max);
                        let z_ends = 0.5 * (z_at(u_min) + z_at(u_max));
                        let (apex_abs, sag) = if p2.abs() > 1e-9 {
                            let uv = -p1 / (2.0 * p2);
                            if uv >= u_min - span_m && uv <= u_max + span_m {
                                let zv = z_at(uv);
                                (zv, (zv - z_ends).abs())
                            } else {
                                (z_at(u_mid), (z_at(u_mid) - z_ends).abs())
                            }
                        } else {
                            (z_at(u_mid), (z_at(u_mid) - z_ends).abs())
                        };
                        let rad = if p2.abs() > 1e-9 { 1.0 / (2.0 * p2.abs()) } else { f64::NAN };
                        (apex_abs, sag, rad)
                    }
                    CurveKind::Circle => {
                        let rad = p2.abs();
                        let mean_z = sum_z / cv.refs.len().max(1) as f64;
                        let sgn = if mean_z >= p1 { 1.0 } else { -1.0 };
                        let apex_abs = p1 + sgn * rad;
                        let z_at = |u: f64| p1 + sgn * (rad * rad - (u - p0).powi(2)).max(0.0).sqrt();
                        let z_ends = 0.5 * (z_at(u_min) + z_at(u_max));
                        (apex_abs, (apex_abs - z_ends).abs(), rad)
                    }
                    CurveKind::Catenary => {
                        let z_at = |u: f64| p1 + catenary_term(p2, u - p0).0;
                        let z_ends = 0.5 * (z_at(u_min) + z_at(u_max));
                        let rad = if p2.abs() > 1e-9 { 1.0 / p2.abs() } else { f64::NAN };
                        (p1, (p1 - z_ends).abs(), rad)
                    }
                };
                json!({
                    "name": cv.name,
                    "kind": cv.kind.as_str(),
                    "spanM": r3(span_m),
                    "sagM": r3(sag_m),
                    "apexZ": r3(apex_abs - dz),
                    "radiusM": r3(radius_m),
                    "rmsM": r3(rms_m),
                })
            })
            .collect();
        out["curves"] = json!(cv_out);
    }
    if !c.bays.is_empty() {
        let bay_out: Vec<Value> = c
            .bays
            .iter()
            .enumerate()
            .map(|(bi, bay)| {
                let bo = fit.prob.bayo + 6 * bi;
                let orig = [fit.p[bo], fit.p[bo + 1], fit.p[bo + 2]];
                let dir = sun_vec(fit.p[bo + 3], fit.p[bo + 4]);
                let pitch = fit.p[bo + 5];
                let pitch_err = fit.parameter_error(bo + 5);
                let i_min = bay.indices.iter().cloned().fold(f64::INFINITY, f64::min);
                let i_max = bay.indices.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ss: f64 = bay
                    .refs
                    .iter()
                    .zip(&bay.indices)
                    .map(|(&r, &ik)| {
                        let d = sub(&fit.at(r), &add(&orig, &dir, ik * pitch));
                        dot(&d, &d)
                    })
                    .sum();
                let rms_m = (ss / bay.refs.len().max(1) as f64).sqrt();
                json!({
                    "name": bay.name,
                    "pitchM": r3(pitch),
                    "pitchErrorM": r3(pitch_err),
                    "totalSpanM": r3(pitch.abs() * (i_max - i_min)),
                    "count": bay.refs.len(),
                    "rmsM": r3(rms_m),
                })
            })
            .collect();
        out["bays"] = json!(bay_out);
    }
    if !c.cylinders.is_empty() {
        let cyl_out: Vec<Value> = c
            .cylinders
            .iter()
            .enumerate()
            .map(|(cyi, cy)| {
                let [cx, cy_y] = fit.prob.cyl_center_xy(c, &fit.p, cyi);
                let ri = fit.prob.cyl_rad_idx[cyi];
                let rad = fit.p[ri];
                let diam_err = 2.0 * fit.parameter_error(ri);
                let mut ss_px = 0.0;
                let mut n_px = 0usize;
                let mut ranges: IndexMap<String, Value> = IndexMap::new();
                for (li, limb) in cy.limbs.iter().enumerate() {
                    let es = eval_cylinder_limb(
                        &cams[limb.v],
                        cx,
                        cy_y,
                        rad,
                        limb,
                        fit.prob.cyl_limb_flip[cyi][li],
                        1.0,
                    );
                    for e in es {
                        ss_px += e * e;
                        n_px += 1;
                    }
                    let eye = cams[limb.v].center();
                    ranges.insert(c.views[limb.v].clone(), r3((cx - eye[0]).hypot(cy_y - eye[1])));
                }
                let rms_px = (ss_px / n_px.max(1) as f64).sqrt();
                json!({
                    "name": cy.name,
                    "cx": r3(cx),
                    "cy": r3(cy_y),
                    "diameterM": r3(2.0 * rad),
                    "errorM": r3(diam_err),
                    "rmsPx": r3(rms_px),
                    "rangeM": ranges,
                })
            })
            .collect();
        out["cylinders"] = json!(cyl_out);
    }
    let state = State {
        solves,
        measures: mstate,
        journal: prev.map(|s| s.journal.clone()).unwrap_or_default(),
        ..state_of(&fit)
    };
    Ok((Report { json: out, state }, fit))
}
