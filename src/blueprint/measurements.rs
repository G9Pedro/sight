//! Reference bars, angular arcs and linear dimension calipers.
use super::{draw_badge, f1, f2, f3, format_length_val, in_view_margin, point_2d, point_3d, Drawing};
use crate::geom::{dist2, norm, sub, RAD};
use crate::json::Value;
use crate::scene::{MeasureSpec, Scene};
use std::f64::consts::{PI, TAU};
use std::fmt::Write;
fn measure_value_err(
    sc: &Scene,
    solved: Option<&Value>,
    m: &MeasureSpec,
    dz: f64,
) -> Option<(f64, Option<f64>, &'static str)> {
    let label = m.label();
    if let Some(arr) = solved.and_then(|v| v.get("measures")).and_then(|v| v.as_array()) {
        for entry in arr {
            let nm = entry.get("name").and_then(|x| x.as_str());
            if nm == Some(label.as_str()) || (m.name.is_some() && nm == m.name.as_deref()) {
                if let Some(val) = entry.get("value").and_then(|x| x.as_f64()) {
                    let unit =
                        if entry.get("unit").and_then(|x| x.as_str()) == Some("deg") { "deg" } else { "m" };
                    let err = entry.get("errorM").or_else(|| entry.get("errorDeg")).and_then(|x| x.as_f64());
                    return Some((val, err, unit));
                }
            }
        }
    }
    if let Some(ms) = sc.state.as_ref().and_then(|st| st.measures.get(&label)) {
        let unit = if matches!(m.kind.as_str(), "angle" | "angle3d") { "deg" } else { "m" };
        let err = ms.error_m.is_finite().then_some(ms.error_m);
        return Some((ms.value, err, unit));
    }
    let st = sc.state.as_ref()?;
    match m.kind.as_str() {
        "diameter" => Some((2.0 * *st.radii.get(&m.a)?, None, "m")),
        "z" | "height" if m.b.is_none() => Some((point_3d(sc, &m.a)?[2] - dz, None, "m")),
        "x" => Some((point_3d(sc, &m.a)?[0], None, "m")),
        "y" => Some((point_3d(sc, &m.a)?[1], None, "m")),
        "distance" | "length" => {
            let (pa, pb) = (point_3d(sc, &m.a)?, point_3d(sc, m.b.as_deref()?)?);
            Some((norm(&sub(&pa, &pb)), None, "m"))
        }
        "plan" => {
            let (pa, pb) = (point_3d(sc, &m.a)?, point_3d(sc, m.b.as_deref()?)?);
            Some(((pb[0] - pa[0]).hypot(pb[1] - pa[1]), None, "m"))
        }
        "rise" | "height" => {
            let (pa, pb) = (point_3d(sc, &m.a)?, point_3d(sc, m.b.as_deref()?)?);
            Some((pb[2] - pa[2], None, "m"))
        }
        "angle" => {
            let (pa, pb, pc) =
                (point_3d(sc, &m.a)?, point_3d(sc, m.b.as_deref()?)?, point_3d(sc, m.c.as_deref()?)?);
            let u = [pa[0] - pb[0], pa[1] - pb[1]];
            let w = [pc[0] - pb[0], pc[1] - pb[1]];
            let deg = ((u[0] * w[0] + u[1] * w[1]) / (u[0].hypot(u[1]) * w[0].hypot(w[1])).max(1e-9))
                .clamp(-1.0, 1.0)
                .acos()
                * RAD;
            Some((deg, None, "deg"))
        }
        "angle3d" => {
            let (pa, pb, pc) =
                (point_3d(sc, &m.a)?, point_3d(sc, m.b.as_deref()?)?, point_3d(sc, m.c.as_deref()?)?);
            let u = sub(&pa, &pb);
            let w = sub(&pc, &pb);
            let deg = ((u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) / (norm(&u) * norm(&w)).max(1e-9))
                .clamp(-1.0, 1.0)
                .acos()
                * RAD;
            Some((deg, None, "deg"))
        }
        _ => None,
    }
}

impl Drawing<'_> {
    pub(super) fn measures(&self, out: &mut String) {
        let Self {
            scene: sc,
            view,
            solved,
            camera: cam_opt,
            palette: ref pal,
            datum_z: dz,
            size: [fw, fh],
            ..
        } = *self;

        let _ = writeln!(out, "  <g id=\"measures\">");
        let margin = fw.max(fh) * 0.12;
        for b in &sc.bars {
            let (Some(pa), Some(pb)) =
                (point_2d(sc, view, cam_opt, &b.a, false), point_2d(sc, view, cam_opt, &b.b, false))
            else {
                continue;
            };
            if !in_view_margin(pa, fw, fh, margin) || !in_view_margin(pb, fw, fh, margin) {
                continue;
            }
            let dx = pb[0] - pa[0];
            let dy = pb[1] - pa[1];
            let len = dx.hypot(dy).max(1.0);
            let (nx, ny) = (-dy / len * 8.0, dx / len * 8.0);
            let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" opacity=\"0.85\"/>",
            f2(pa[0] - nx), f2(pa[1] - ny), f2(pa[0] + nx), f2(pa[1] + ny), pal.bar
        );
            let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" opacity=\"0.85\"/>",
            f2(pb[0] - nx), f2(pb[1] - ny), f2(pb[0] + nx), f2(pb[1] + ny), pal.bar
        );
            let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.6\" stroke-dasharray=\"5,3\" marker-start=\"url(#arr-bar-s)\" marker-end=\"url(#arr-bar-e)\"/>",
            f2(pa[0]), f2(pa[1]), f2(pb[0]), f2(pb[1]), pal.bar
        );
            let fitted = point_3d(sc, &b.a).zip(point_3d(sc, &b.b)).map(|(a, b3)| norm(&sub(&a, &b3)));
            let label = match (&b.name, fitted) {
                (Some(nm), Some(l)) => format!("BAR {nm}: {}m", f3(l)),
                (None, Some(l)) => format!("BAR {}m", f3(l)),
                (Some(nm), None) => format!("BAR {nm}: {}", format_length_val(&b.length)),
                (None, None) => format!("BAR {}", format_length_val(&b.length)),
            };
            let mid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
            draw_badge(out, mid[0], (mid[1] + 15.0).min(fh - 16.0), &label, pal.bar, pal);
        }

        for m in &sc.measures {
            let Some((val, err_opt, unit)) = measure_value_err(sc, solved, m, dz) else { continue };
            let label = m.label();
            let val_str = if unit == "deg" {
                match err_opt {
                    Some(err) => format!("{label}: {}\u{00b0} \u{00b1} {}\u{00b0}", f1(val), f1(err)),
                    None => format!("{label}: {}\u{00b0}", f1(val)),
                }
            } else {
                match err_opt {
                    Some(err) => format!("{label}: {} \u{00b1} {}m", f3(val), f3(err)),
                    None => format!("{label}: {}m", f3(val)),
                }
            };

            if matches!(m.kind.as_str(), "angle" | "angle3d") {
                let (Some(b_name), Some(c_name)) = (m.b.as_deref(), m.c.as_deref()) else { continue };
                let (Some(pa), Some(pb), Some(pc)) = (
                    point_2d(sc, view, cam_opt, &m.a, false),
                    point_2d(sc, view, cam_opt, b_name, false),
                    point_2d(sc, view, cam_opt, c_name, false),
                ) else {
                    continue;
                };
                if !in_view_margin(pa, fw, fh, margin)
                    || !in_view_margin(pb, fw, fh, margin)
                    || !in_view_margin(pc, fw, fh, margin)
                {
                    continue;
                }
                let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.4\" stroke-dasharray=\"4,3\"/>",
                f2(pb[0]), f2(pb[1]), f2(pa[0]), f2(pa[1]), pal.caliper
            );
                let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.4\" stroke-dasharray=\"4,3\"/>",
                f2(pb[0]), f2(pb[1]), f2(pc[0]), f2(pc[1]), pal.caliper
            );
                let a1 = (pa[1] - pb[1]).atan2(pa[0] - pb[0]);
                let a2 = (pc[1] - pb[1]).atan2(pc[0] - pb[0]);
                let mut delta = (a2 - a1).rem_euclid(TAU);
                if delta > PI {
                    delta -= TAU;
                }
                let r = (0.32 * dist2(&pb, &pa).min(dist2(&pb, &pc))).clamp(18.0, 56.0);
                let sx = pb[0] + r * a1.cos();
                let sy = pb[1] + r * a1.sin();
                let ex = pb[0] + r * a2.cos();
                let ey = pb[1] + r * a2.sin();
                let sweep = if delta >= 0.0 { 1 } else { 0 };
                let _ = writeln!(
                out,
                "    <path d=\"M {},{} A {},{} 0 0,{} {},{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.8\"/>",
                f2(sx), f2(sy), f2(r), f2(r), sweep, f2(ex), f2(ey), pal.caliper
            );
                let mid_a = a1 + 0.5 * delta;
                let lx = (pb[0] + (r + 22.0) * mid_a.cos()).clamp(50.0, (fw - 50.0).max(50.0));
                let ly = (pb[1] + (r + 22.0) * mid_a.sin()).clamp(18.0, (fh - 18.0).max(18.0));
                draw_badge(out, lx, ly, &val_str, pal.caliper, pal);
            } else if let Some(b_name) = m.b.as_deref() {
                let (Some(pa), Some(pb)) =
                    (point_2d(sc, view, cam_opt, &m.a, false), point_2d(sc, view, cam_opt, b_name, false))
                else {
                    continue;
                };
                if !in_view_margin(pa, fw, fh, margin) || !in_view_margin(pb, fw, fh, margin) {
                    continue;
                }
                let dx = pb[0] - pa[0];
                let dy = pb[1] - pa[1];
                let len = dx.hypot(dy).max(1.0);
                let (ux, uy) = (-dy / len, dx / len);
                let off = 14.0;
                let ext = 19.0;
                let da = [pa[0] + ux * off, pa[1] + uy * off];
                let db = [pb[0] + ux * off, pb[1] + uy * off];
                let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.0\" opacity=\"0.80\"/>",
                f2(pa[0] + ux * 3.0), f2(pa[1] + uy * 3.0), f2(pa[0] + ux * ext), f2(pa[1] + uy * ext), pal.caliper
            );
                let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.0\" opacity=\"0.80\"/>",
                f2(pb[0] + ux * 3.0), f2(pb[1] + uy * 3.0), f2(pb[0] + ux * ext), f2(pb[1] + uy * ext), pal.caliper
            );
                let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.8\" marker-start=\"url(#arr-cal-s)\" marker-end=\"url(#arr-cal-e)\"/>",
                f2(da[0]), f2(da[1]), f2(db[0]), f2(db[1]), pal.caliper
            );
                let mid = [0.5 * (da[0] + db[0]), 0.5 * (da[1] + db[1])];
                draw_badge(
                    out,
                    mid[0],
                    (mid[1] - 13.0).clamp(16.0, (fh - 16.0).max(16.0)),
                    &val_str,
                    pal.caliper,
                    pal,
                );
            } else if let Some(pa) = point_2d(sc, view, cam_opt, &m.a, false) {
                if in_view_margin(pa, fw, fh, margin) {
                    let lx = (pa[0] + 54.0).clamp(60.0, (fw - 60.0).max(60.0));
                    let ly = (pa[1] - 24.0).clamp(18.0, (fh - 18.0).max(18.0));
                    let _ = writeln!(
                    out,
                    "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.1\" stroke-dasharray=\"3,2\"/>",
                    f2(pa[0]), f2(pa[1]), f2(lx), f2(ly), pal.caliper
                );
                    draw_badge(out, lx, ly, &val_str, pal.caliper, pal);
                }
            }
        }
        let _ = writeln!(out, "  </g>");
    }
}
