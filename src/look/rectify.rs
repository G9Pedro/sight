//! Resample a calibrated image onto a metric plane.

pub struct PlaneExport<'a> {
    pub ppm: Option<f64>,
    pub pad: Option<f64>,
    pub units: &'a str,
    pub out: Option<&'a str>,
}

struct PlaneOutput<'a> {
    ppm_opt: Option<f64>,
    pad_opt: Option<f64>,
    units: &'a str,
    out_path: &'a str,
}

use super::*;

struct RectPlane {
    name: String,
    origin: V3,
    u: V3,
    v: V3,
    n: V3,
    pts: Vec<usize>,
}

fn resolve_plane(sc: &Scene, fit: &solve::Fit, spec: &str) -> crate::error::Result<RectPlane> {
    if spec.eq_ignore_ascii_case("ground") || spec.eq_ignore_ascii_case("datum") {
        let z0 = fit.at(fit.c.datum_ref)[2];
        let pts: Vec<usize> = (0..fit.c.n()).filter(|&r| (fit.at(r)[2] - z0).abs() < 0.35).collect();
        let pts = if pts.len() >= 2 { pts } else { (0..fit.c.n()).collect() };
        let o = fit.at(fit.c.origin_ref);
        return Ok(RectPlane {
            name: "ground".into(),
            origin: [o[0], o[1], z0],
            u: [1.0, 0.0, 0.0],
            v: [0.0, 1.0, 0.0],
            n: [0.0, 0.0, 1.0],
            pts,
        });
    }
    if let Some(pl) =
        fit.c.planes.iter().find(|p| {
            p.name.eq_ignore_ascii_case(spec) || p.name.eq_ignore_ascii_case(&format!("plane {spec}"))
        })
    {
        let p0 = fit.at(pl.u0);
        let p1 = fit.at(pl.u1);
        let d = [p1[0] - p0[0], p1[1] - p0[1], 0.0];
        let u = unit(&d);
        let v = [0.0, 0.0, 1.0];
        let n = unit(&cross(&u, &v));
        let mut pts = vec![pl.through, pl.u0, pl.u1];
        pts.extend(&pl.refs);
        return Ok(RectPlane { name: pl.name.clone(), origin: fit.at(pl.through), u, v, n, pts });
    }
    if let Some(rc) = fit.c.rects.iter().find(|r| r.name.eq_ignore_ascii_case(spec)) {
        let p0 = fit.at(rc.pts[0]);
        let p1 = fit.at(rc.pts[1]);
        let p3 = fit.at(rc.pts[3]);
        let u = unit(&sub(&p1, &p0));
        let raw_v = sub(&p3, &p0);
        let n = unit(&cross(&u, &raw_v));
        let mut v = unit(&cross(&n, &u));
        if v[2] < -0.5 {
            v = [-v[0], -v[1], -v[2]];
        }
        return Ok(RectPlane { name: rc.name.clone(), origin: p0, u, v, n, pts: rc.pts.to_vec() });
    }
    if let Some(lv) = fit.c.levels.iter().find(|l| l.name.eq_ignore_ascii_case(spec)) {
        let z0 = lv.refs.iter().map(|&r| fit.at(r)[2]).sum::<f64>() / lv.refs.len().max(1) as f64;
        let o = fit.at(lv.refs[0]);
        return Ok(RectPlane {
            name: lv.name.clone(),
            origin: [o[0], o[1], z0],
            u: [1.0, 0.0, 0.0],
            v: [0.0, 1.0, 0.0],
            n: [0.0, 0.0, 1.0],
            pts: lv.refs.clone(),
        });
    }
    if let Some(cp) = fit.c.coplanar.iter().find(|c| c.name.eq_ignore_ascii_case(spec)) {
        let pts3: Vec<V3> = cp.refs.iter().map(|&r| fit.at(r)).collect();
        let mu = pts3.iter().fold([0.0; 3], |a, p| add(&a, p, 1.0 / pts3.len() as f64));
        let mut cov = vec![vec![0.0; 3]; 3];
        for p in &pts3 {
            let d = sub(p, &mu);
            for i in 0..3 {
                for j in 0..3 {
                    cov[i][j] += d[i] * d[j];
                }
            }
        }
        let (_, vecs) = sym_eig(&cov);
        let n = unit(&[vecs[0][0], vecs[0][1], vecs[0][2]]);
        let u = unit(&[vecs[2][0], vecs[2][1], vecs[2][2]]);
        let mut v = unit(&cross(&n, &u));
        if v[2] < 0.0 {
            v = [-v[0], -v[1], -v[2]];
        }
        return Ok(RectPlane { name: cp.name.clone(), origin: mu, u, v, n, pts: cp.refs.clone() });
    }
    let parts: Vec<&str> = spec.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    if parts.len() >= 3 {
        let idxs: crate::error::Result<Vec<usize>> = parts
            .iter()
            .map(|p| {
                fit.c
                    .ref_index
                    .get(*p)
                    .copied()
                    .ok_or_else(|| crate::Error::InvalidInput(format!("no point named \"{p}\"")))
            })
            .collect();
        let idxs = idxs?;
        let p0 = fit.at(idxs[0]);
        let p1 = fit.at(idxs[1]);
        let p2 = fit.at(idxs[2]);
        let u = unit(&sub(&p1, &p0));
        let n = unit(&cross(&u, &sub(&p2, &p0)));
        if norm(&n) < 0.5 {
            return Err(crate::Error::InvalidInput(format!(
                "points {spec} are collinear and do not define a plane"
            )));
        }
        let mut v = unit(&cross(&n, &u));
        if v[2] < -0.5 {
            v = [-v[0], -v[1], -v[2]];
        }
        return Ok(RectPlane { name: spec.to_string(), origin: p0, u, v, n, pts: idxs });
    }
    let _ = sc;
    Err(crate::Error::InvalidInput(format!("unknown plane \"{spec}\": pass a plane/rect/level/coplanar name, \"ground\", or 3+ point names A,B,C")))
}

fn render_plane_unwarp(
    sc: &Scene,
    fit: &solve::Fit,
    img: &Img,
    vi: usize,
    view: &str,
    plane: &RectPlane,
    PlaneOutput { ppm_opt, pad_opt, units, out_path }: PlaneOutput<'_>,
) -> crate::error::Result<Value> {
    let cam = fit.cam(vi);
    let (fw, fh) = (img.w as f64, img.h as f64);
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut plane_pts = vec![];
    for &r in &plane.pts {
        let d = sub(&fit.at(r), &plane.origin);
        let uu = dot(&d, &plane.u);
        let vv = dot(&d, &plane.v);
        u_min = u_min.min(uu);
        u_max = u_max.max(uu);
        v_min = v_min.min(vv);
        v_max = v_max.max(vv);
        plane_pts.push((r, uu, vv));
    }
    if !u_min.is_finite() || (u_max - u_min) < 1e-3 || (v_max - v_min) < 1e-3 {
        for r in 0..fit.c.n() {
            let d = sub(&fit.at(r), &plane.origin);
            let uu = dot(&d, &plane.u);
            let vv = dot(&d, &plane.v);
            u_min = u_min.min(uu);
            u_max = u_max.max(uu);
            v_min = v_min.min(vv);
            v_max = v_max.max(vv);
        }
    }
    let span = (u_max - u_min).max(v_max - v_min).max(0.5);
    let pad = pad_opt.unwrap_or_else(|| (span * 0.15).clamp(0.15, 2.0));
    u_min -= pad;
    u_max += pad;
    v_min -= pad;
    v_max += pad;
    let w_m = (u_max - u_min).max(0.1);
    let h_m = (v_max - v_min).max(0.1);
    let center_3d =
        add(&add(&plane.origin, &plane.u, 0.5 * (u_min + u_max)), &plane.v, 0.5 * (v_min + v_max));
    let (q0, z0) = cam.project(&center_3d);
    let (qu, _) = cam.project(&add(&center_3d, &plane.u, 0.1));
    let (qv, _) = cam.project(&add(&center_3d, &plane.v, 0.1));
    let native_ppm =
        if z0 > 0.0 { (dist2(&q0, &qu).max(dist2(&q0, &qv)) * 10.0).clamp(20.0, 2000.0) } else { 100.0 };
    let max_dim = if ppm_opt.is_some() { 4096.0 } else { 2000.0 };
    let mut ppm = ppm_opt.unwrap_or(native_ppm).max(5.0);
    if w_m * ppm > max_dim || h_m * ppm > max_dim {
        ppm = (max_dim / w_m.max(h_m)).max(5.0);
    }
    let ow = ((w_m * ppm).round() as usize).clamp(64, 4096);
    let oh = ((h_m * ppm).round() as usize).clamp(64, 4096);
    let hud_h = 34usize;
    let total_h = oh + hud_h;
    let mut px = vec![0u8; ow * total_h * 3];
    let row_stride = ow * 3;
    px[hud_h * row_stride..].par_chunks_mut(row_stride).enumerate().for_each(|(oy, row_buf)| {
        let vm = v_max - (oy as f64 + 0.5) / ppm;
        for ox in 0..ow {
            let um = u_min + (ox as f64 + 0.5) / ppm;
            let p3 = [
                plane.origin[0] + um * plane.u[0] + vm * plane.v[0],
                plane.origin[1] + um * plane.u[1] + vm * plane.v[1],
                plane.origin[2] + um * plane.u[2] + vm * plane.v[2],
            ];
            let (q, z) = cam.project(&p3);
            let c = if z > 1e-4 && q[0] >= 0.0 && q[1] >= 0.0 && q[0] <= fw - 1.0 && q[1] <= fh - 1.0 {
                img.sample_bicubic(q[0], q[1])
            } else {
                [24, 26, 30]
            };
            row_buf[3 * ox..3 * ox + 3].copy_from_slice(&c);
        }
    });
    let mut out = Img { w: ow, h: total_h, px };
    let to_px = |um: f64, vm: f64| [(um - u_min) * ppm, hud_h as f64 + (v_max - vm) * ppm];
    let step_m = nice_step(w_m.max(h_m), 10.0);
    let grid_col = [255, 230, 40];
    let sub_col = [80, 220, 255];
    let mut g = (u_min / step_m).ceil() * step_m;
    while g <= u_max {
        let x = to_px(g, 0.0)[0];
        line(&mut out, [x, hud_h as f64], [x, total_h as f64 - 1.0], grid_col, 0.55);
        let lab = match units {
            "in" => format!("{:.0}IN", g / 0.0254),
            "both" => format!("{}/{:.0}IN", fmt_grid_m(g, step_m), g / 0.0254),
            _ => fmt_grid_m(g, step_m),
        };
        if x > 45.0 && x < ow as f64 - 45.0 {
            text(
                &mut out,
                (x - text_width(&lab, 2) as f64 * 0.5) as i64,
                hud_h as i64 + 4,
                &lab,
                2,
                grid_col,
                [0, 0, 0],
            );
            text(
                &mut out,
                (x - text_width(&lab, 2) as f64 * 0.5) as i64,
                total_h as i64 - 16,
                &lab,
                2,
                grid_col,
                [0, 0, 0],
            );
        }
        g += step_m;
    }
    let mut g = (v_min / step_m).ceil() * step_m;
    while g <= v_max {
        let y = to_px(0.0, g)[1];
        line(&mut out, [0.0, y], [ow as f64 - 1.0, y], grid_col, 0.55);
        let lab = match units {
            "in" => format!("{:.0}IN", g / 0.0254),
            _ => fmt_grid_m(g, step_m),
        };
        if y > hud_h as f64 + 18.0 && y < total_h as f64 - 22.0 {
            text(&mut out, 4, (y - 5.0) as i64, &lab, 2, grid_col, [0, 0, 0]);
            text(
                &mut out,
                ow as i64 - text_width(&lab, 2) - 4,
                (y - 5.0) as i64,
                &lab,
                2,
                grid_col,
                [0, 0, 0],
            );
        }
        g += step_m;
    }
    let inch_step = if ppm >= 80.0 {
        Some(0.0254 * 12.0)
    } else if ppm >= 20.0 {
        Some(0.0254 * 36.0)
    } else {
        None
    };
    if matches!(units, "in" | "both") {
        if let Some(ist) = inch_step {
            let mut gi = (u_min / ist).ceil() * ist;
            while gi <= u_max {
                let x = to_px(gi, 0.0)[0];
                line(&mut out, [x, hud_h as f64], [x, hud_h as f64 + 10.0], sub_col, 0.8);
                gi += ist;
            }
        }
    }

    let mut on_plane_json = vec![];
    for r in 0..fit.c.n() {
        let d = sub(&fit.at(r), &plane.origin);
        let off_n = dot(&d, &plane.n).abs();
        if off_n > 0.25 && !plane.pts.contains(&r) {
            continue;
        }
        let uu = dot(&d, &plane.u);
        let vv = dot(&d, &plane.v);
        let p = to_px(uu, vv);
        crosshair(&mut out, p, 2.0, 9.0, PICK, 1.0);
        text(&mut out, (p[0] + 7.0) as i64, (p[1] - 6.0) as i64, &fit.c.refs[r], 2, PICK, [0, 0, 0]);
        on_plane_json.push(json!({ "name": fit.c.refs[r], "uvM": [(uu * 1000.0).round() / 1000.0, (vv * 1000.0).round() / 1000.0], "offPlaneM": (off_n * 1000.0).round() / 1000.0, "pixel": [(p[0] * 10.0).round() / 10.0, (p[1] * 10.0).round() / 10.0] }));
    }
    for m in &sc.measures {
        if let (Ok((f, unit, widen)), Some(b_name)) = (fit.measure_fn(m), m.b.as_ref()) {
            if unit == "m" {
                if let (Some(&ra), Some(&rb)) = (fit.c.ref_index.get(&m.a), fit.c.ref_index.get(b_name)) {
                    let da = sub(&fit.at(ra), &plane.origin);
                    let db = sub(&fit.at(rb), &plane.origin);
                    if dot(&da, &plane.n).abs() <= 0.3 && dot(&db, &plane.n).abs() <= 0.3 {
                        let qa = to_px(dot(&da, &plane.u), dot(&da, &plane.v));
                        let qb = to_px(dot(&db, &plane.u), dot(&db, &plane.v));
                        thick_line(&mut out, qa, qb, 1, CALIPER, 0.9);
                        let val = f(&fit.p);
                        let err = fit.error(&*f) * widen;
                        let lab = format!("{:.3}M +-{:.3}M", val, err);
                        let mid = [0.5 * (qa[0] + qb[0]), 0.5 * (qa[1] + qb[1])];
                        text(
                            &mut out,
                            (mid[0] - text_width(&lab, 2) as f64 * 0.5) as i64,
                            (mid[1] - 12.0) as i64,
                            &lab,
                            2,
                            CALIPER,
                            [0, 0, 0],
                        );
                    }
                }
            }
        }
    }

    let bar_m = nice_step(w_m * 0.22, 1.0);
    let bar_px = bar_m * ppm;
    let bx0 = 18.0;
    let by0 = total_h as f64 - 28.0;
    rect_fill(
        &mut out,
        (bx0 - 6.0) as i64,
        (by0 - 18.0) as i64,
        (bx0 + bar_px + 12.0) as i64,
        (by0 + 10.0) as i64,
        [10, 12, 16],
        0.85,
    );
    thick_line(&mut out, [bx0, by0], [bx0 + bar_px, by0], 2, [255, 255, 255], 1.0);
    thick_line(&mut out, [bx0, by0 - 5.0], [bx0, by0 + 5.0], 1, [255, 255, 255], 1.0);
    thick_line(&mut out, [bx0 + bar_px, by0 - 5.0], [bx0 + bar_px, by0 + 5.0], 1, [255, 255, 255], 1.0);
    let bar_lab = format!("{:.2}M ({:.1}IN)", bar_m, bar_m / 0.0254);
    text(&mut out, bx0 as i64, (by0 - 16.0) as i64, &bar_lab, 2, [255, 255, 255], [10, 12, 16]);

    rect_fill(&mut out, 0, 0, ow as i64 - 1, hud_h as i64 - 1, [12, 14, 18], 1.0);
    let gsd_mm = 1000.0 / ppm;
    let hud = format!(
        "RECTIFY {} VIEW {} | {:.1} PX/M | GSD {:.2} MM/PX | {:.2}X{:.2}M | GRID {}",
        plane.name,
        view,
        ppm,
        gsd_mm,
        w_m,
        h_m,
        fmt_grid_m(step_m, step_m)
    );
    text(&mut out, 8, 10, &hud, 2, [245, 248, 255], [12, 14, 18]);

    save_png(&out, out_path)?;
    Ok(json!({
        "ok": true,
        "image": out_path,
        "view": view,
        "plane": plane.name,
        "ppm": (ppm * 100.0).round() / 100.0,
        "gsdMmPx": (gsd_mm * 100.0).round() / 100.0,
        "sizePx": [ow, total_h],
        "hudHeightPx": hud_h,
        "boundsM": { "uMin": (u_min * 1000.0).round() / 1000.0, "uMax": (u_max * 1000.0).round() / 1000.0, "vMin": (v_min * 1000.0).round() / 1000.0, "vMax": (v_max * 1000.0).round() / 1000.0 },
        "widthM": (w_m * 1000.0).round() / 1000.0,
        "heightM": (h_m * 1000.0).round() / 1000.0,
        "gridStepM": step_m,
        "origin3d": plane.origin,
        "axisU": plane.u,
        "axisV": plane.v,
        "normal": plane.n,
        "pointsOnPlane": on_plane_json,
    }))
}

pub fn rectify_with_options(
    sc: &Scene,
    scene_path: &str,
    view: &str,
    plane_spec: &str,
    priors: &Priors,
    PlaneExport { ppm, pad, units, out }: PlaneExport<'_>,
) -> crate::error::Result<Value> {
    let fit = solve_for_viz(sc, scene_path, priors)?;
    let vi = fit.c.views.iter().position(|v| v == view).ok_or_else(|| format!("no view \"{view}\""))?;
    let plane = resolve_plane(sc, &fit, plane_spec)?;
    let img = load(&frame_path(sc, scene_path, view)?)?;
    let path = match out {
        Some(p) => p.to_string(),
        None => {
            let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
            let slug: String =
                plane.name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
            dir.join("look").join(format!("rectify-{view}-{slug}.png")).to_string_lossy().into_owned()
        }
    };
    render_plane_unwarp(
        sc,
        &fit,
        &img,
        vi,
        view,
        &plane,
        PlaneOutput { ppm_opt: ppm, pad_opt: pad, units, out_path: &path },
    )
}

pub fn ortho_with_options(
    sc: &Scene,
    scene_path: &str,
    view: &str,
    priors: &Priors,
    z_opt: Option<f64>,
    level_opt: Option<&str>,
    PlaneExport { ppm, pad, units, out }: PlaneExport<'_>,
) -> crate::error::Result<Value> {
    let fit = solve_for_viz(sc, scene_path, priors)?;
    let vi = fit.c.views.iter().position(|v| v == view).ok_or_else(|| format!("no view \"{view}\""))?;
    let mut plane = if let Some(lv) = level_opt {
        resolve_plane(sc, &fit, lv)?
    } else {
        resolve_plane(sc, &fit, "ground")?
    };
    if let Some(z) = z_opt {
        plane.origin[2] = z;
        plane.name = format!("ortho-z{z:.2}");
    } else if level_opt.is_none() {
        plane.name = "ortho".into();
    }
    let img = load(&frame_path(sc, scene_path, view)?)?;
    let path = match out {
        Some(p) => p.to_string(),
        None => {
            let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
            dir.join("look").join(format!("ortho-{view}.png")).to_string_lossy().into_owned()
        }
    };
    render_plane_unwarp(
        sc,
        &fit,
        &img,
        vi,
        view,
        &plane,
        PlaneOutput { ppm_opt: ppm, pad_opt: pad, units, out_path: &path },
    )
}

/// Compatibility entry point for existing callers. New code should use [rectify_with_options].
#[expect(clippy::too_many_arguments, reason = "Keep the public positional API source-compatible")]
pub fn rectify(
    sc: &Scene,
    scene_path: &str,
    view: &str,
    plane_spec: &str,
    priors: &Priors,
    ppm: Option<f64>,
    pad: Option<f64>,
    units: &str,
    out: Option<&str>,
) -> crate::error::Result<Value> {
    rectify_with_options(sc, scene_path, view, plane_spec, priors, PlaneExport { ppm, pad, units, out })
}

/// Compatibility entry point for existing callers. New code should use [ortho_with_options].
#[expect(clippy::too_many_arguments, reason = "Keep the public positional API source-compatible")]
pub fn ortho(
    sc: &Scene,
    scene_path: &str,
    view: &str,
    priors: &Priors,
    z_opt: Option<f64>,
    level_opt: Option<&str>,
    ppm: Option<f64>,
    pad: Option<f64>,
    units: &str,
    out: Option<&str>,
) -> crate::error::Result<Value> {
    ortho_with_options(sc, scene_path, view, priors, z_opt, level_opt, PlaneExport { ppm, pad, units, out })
}
