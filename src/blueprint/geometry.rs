//! Project the horizon, visible circle segments and shadow directions.
use super::{draw_badge, f1, f2, f3, in_view_margin, point_2d, xml_escape, Drawing};
use crate::geom::{fit_ellipse, Camera, V2, V3};
use crate::json::Value;
use crate::scene::Scene;
use std::f64::consts::TAU;
use std::fmt::Write;
fn circle_point_3d(ctr: &V3, rad: f64, az: Option<f64>, t: f64) -> V3 {
    if let Some(az) = az {
        let (sa, ca) = az.sin_cos();
        let (st, ct) = t.sin_cos();
        [ctr[0] + rad * ct * ca, ctr[1] + rad * ct * sa, ctr[2] + rad * st]
    } else {
        [ctr[0] + rad * t.cos(), ctr[1] + rad * t.sin(), ctr[2]]
    }
}

fn horizon_curve(cam: &Camera, dip_rad: f64, fw: f64, fh: f64) -> Vec<V2> {
    let mut pts = vec![];
    let target = -dip_rad.sin();
    let steps = 64usize;
    for i in 0..=steps {
        let x = fw * i as f64 / steps as f64;
        let eval_el = |y: f64| -> f64 {
            let ray = cam.ray(&[x, y]);
            ray[2] - target
        };
        let f_top = eval_el(0.0);
        let f_bot = eval_el(fh - 1.0);
        if f_top * f_bot <= 0.0 {
            let (mut lo, mut hi) = (0.0, fh - 1.0);
            let mut flo = f_top;
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                let fm = eval_el(mid);
                if flo * fm <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                    flo = fm;
                }
            }
            pts.push([x, 0.5 * (lo + hi)]);
        }
    }
    pts
}

fn circle_error_m(solved: Option<&Value>, sc: &Scene, cname: &str) -> Option<f64> {
    if let Some(arr) = solved.and_then(|v| v.get("circles")).and_then(|v| v.as_array()) {
        for c in arr {
            if c.get("name").and_then(|x| x.as_str()) == Some(cname) {
                if let Some(e) = c.get("errorM").and_then(|x| x.as_f64()) {
                    return Some(e);
                }
            }
        }
    }
    let st = sc.state.as_ref()?;
    for m in &sc.measures {
        if m.kind == "diameter" && m.a == cname {
            if let Some(ms) = st.measures.get(&m.label()) {
                return Some(ms.error_m);
            }
        }
    }
    None
}

fn sun_callout(solved: Option<&Value>) -> Option<String> {
    let sun = solved.and_then(|v| v.get("sun"))?;
    let el = sun
        .get("elevationDeg")
        .or_else(|| sun.get("elevation_deg"))
        .or_else(|| sun.get("altDeg"))
        .or_else(|| sun.get("altitudeDeg"))
        .and_then(|x| x.as_f64());
    let az = sun
        .get("azimuthDeg")
        .or_else(|| sun.get("azimuth_deg"))
        .or_else(|| sun.get("azDeg"))
        .and_then(|x| x.as_f64());
    match (el, az) {
        (Some(e), Some(a)) => Some(format!("SUN EL {:.1}\u{00b0} AZ {:.1}\u{00b0}", e, a)),
        (Some(e), None) => Some(format!("SUN EL {:.1}\u{00b0}", e)),
        _ => None,
    }
}

impl Drawing<'_> {
    pub(super) fn horizon(&self, out: &mut String) {
        let Self { camera: cam_opt, palette: ref pal, datum_z: dz, size: [fw, fh], .. } = *self;

        let _ = writeln!(out, "  <g id=\"horizon\">");
        if let Some(cam) = cam_opt {
            let dip = ((2.0 * (cam.center()[2] - dz).max(1.0)) / 6.371e6).sqrt() * 0.93;
            let h_pts = horizon_curve(cam, dip, fw, fh);
            if h_pts.len() >= 2 {
                let mut d = String::new();
                for (i, p) in h_pts.iter().enumerate() {
                    let cmd = if i == 0 { "M" } else { "L" };
                    let _ = write!(d, "{cmd} {},{} ", f2(p[0]), f2(p[1]));
                }
                let _ = writeln!(
                out,
                "    <path d=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.6\" stroke-dasharray=\"10,6\" opacity=\"0.92\"/>",
                d.trim_end(), pal.horizon
            );
                let mid = h_pts[h_pts.len() / 2];
                let lab = format!("HORIZON | TILT {}\u{00b0}", f1(cam.tilt_from_nadir_deg()));
                draw_badge(
                    out,
                    mid[0].clamp(90.0, (fw - 90.0).max(90.0)),
                    (mid[1] - 14.0).clamp(24.0, (fh - 24.0).max(24.0)),
                    &lab,
                    pal.horizon,
                    pal,
                );
            }
        }
        let _ = writeln!(out, "  </g>");
    }

    pub(super) fn circles(&self, out: &mut String) -> usize {
        let Self { scene: sc, view, solved, camera: cam_opt, palette: ref pal, size: [fw, fh], .. } = *self;

        let _ = writeln!(out, "  <g id=\"circles\">");
        let mut circles_drawn = 0usize;
        for (cname, cspec) in &sc.circles {
            let mut drew_3d = false;
            if let (Some(st), Some(cam)) = (&sc.state, cam_opt) {
                let ctr_opt =
                    st.positions.get(&format!("{cname}.center")).or_else(|| st.positions.get(cname));
                let rad_opt = st.radii.get(cname).copied();
                if let (Some(ctr), Some(rad)) = (ctr_opt, rad_opt) {
                    let az = st.circle_azimuths.get(cname).copied().or_else(|| {
                        cspec
                            .orientation
                            .as_deref()
                            .filter(|o| o.eq_ignore_ascii_case("vertical"))
                            .map(|_| 0.0)
                    });
                    let segs = 128usize;
                    let mut rings: Vec<Vec<V2>> = vec![];
                    let mut cur: Vec<V2> = vec![];
                    let mut all_visible = true;
                    for k in 0..segs {
                        let t = k as f64 / segs as f64 * TAU;
                        let p3 = circle_point_3d(ctr, rad, az, t);
                        let (q, z) = cam.project(&p3);
                        if z > 0.0 && q[0].is_finite() && q[1].is_finite() {
                            cur.push(q);
                        } else {
                            all_visible = false;
                            if cur.len() >= 2 {
                                rings.push(std::mem::take(&mut cur));
                            } else {
                                cur.clear();
                            }
                        }
                    }
                    if cur.len() >= 2 {
                        rings.push(cur);
                    }
                    for ring in &rings {
                        let mut d = String::with_capacity(ring.len() * 16);
                        for (i, p) in ring.iter().enumerate() {
                            let cmd = if i == 0 { "M" } else { "L" };
                            let _ = write!(d, "{cmd} {},{} ", f2(p[0]), f2(p[1]));
                        }
                        if all_visible && rings.len() == 1 {
                            d.push('Z');
                        }
                        let _ = writeln!(
                        out,
                        "    <path data-circle=\"{}\" d=\"{}\" fill=\"{}\" fill-opacity=\"0.06\" stroke=\"{}\" stroke-width=\"2.0\"/>",
                        xml_escape(cname), d.trim_end(), pal.circle, pal.circle
                    );
                    }
                    if !rings.is_empty() {
                        drew_3d = true;
                        circles_drawn += 1;
                    }
                    let (cq, cz) = cam.project(ctr);
                    if cz > 0.0 && in_view_margin(cq, fw, fh, 60.0) {
                        let _ = writeln!(
                        out,
                        "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.4\"/>",
                        f2(cq[0] - 8.0), f2(cq[1]), f2(cq[0] + 8.0), f2(cq[1]), pal.circle
                    );
                        let _ = writeln!(
                        out,
                        "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.4\"/>",
                        f2(cq[0]), f2(cq[1] - 8.0), f2(cq[0]), f2(cq[1] + 8.0), pal.circle
                    );
                        let _ = writeln!(
                            out,
                            "    <circle cx=\"{}\" cy=\"{}\" r=\"2.5\" fill=\"{}\"/>",
                            f2(cq[0]),
                            f2(cq[1]),
                            pal.circle
                        );
                        let lab = match circle_error_m(solved, sc, cname) {
                            Some(err) => format!("{cname} \u{00d8}{} \u{00b1} {}m", f3(2.0 * rad), f3(err)),
                            None => format!("{cname} \u{00d8}{}m", f3(2.0 * rad)),
                        };
                        draw_badge(out, cq[0], (cq[1] - 18.0).max(16.0), &lab, pal.circle, pal);
                    }
                }
            }
            if let Some(rim_pts) = cspec.rim.get(view) {
                if !drew_3d {
                    if let Some(el) = fit_ellipse(rim_pts) {
                        let minor = [-el.major[1], el.major[0]];
                        let segs = 96usize;
                        let mut d = String::new();
                        for k in 0..segs {
                            let t = k as f64 / segs as f64 * TAU;
                            let (st, ct) = t.sin_cos();
                            let px = el.center[0] + el.a * ct * el.major[0] + el.b * st * minor[0];
                            let py = el.center[1] + el.a * ct * el.major[1] + el.b * st * minor[1];
                            let cmd = if k == 0 { "M" } else { "L" };
                            let _ = write!(d, "{cmd} {},{} ", f2(px), f2(py));
                        }
                        d.push('Z');
                        let _ = writeln!(
                        out,
                        "    <path data-circle=\"{}\" d=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.8\" stroke-dasharray=\"6,3\"/>",
                        xml_escape(cname), d.trim_end(), pal.circle
                    );
                        circles_drawn += 1;
                    }
                }
                for rp in rim_pts {
                    let _ = writeln!(
                        out,
                        "    <circle cx=\"{}\" cy=\"{}\" r=\"2.2\" fill=\"{}\" opacity=\"0.85\"/>",
                        f2(rp[0]),
                        f2(rp[1]),
                        pal.circle
                    );
                }
            }
        }
        let _ = writeln!(out, "  </g>");

        circles_drawn
    }

    pub(super) fn shadows(&self, out: &mut String) {
        let Self { scene: sc, view, solved, camera: cam_opt, palette: ref pal, size: [fw, _], .. } = *self;

        let _ = writeln!(out, "  <g id=\"shadows\">");
        let sun_lab = sun_callout(solved);
        let mut sun_labeled = false;
        for sh in &sc.shadows {
            if sh.view != view {
                continue;
            }
            let Some(p_top) = point_2d(sc, view, cam_opt, &sh.top, true) else { continue };
            let Some(p_tip) = point_2d(sc, view, cam_opt, &sh.tip, true) else { continue };
            let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"2.0\" stroke-dasharray=\"7,4\" marker-end=\"url(#arr-sun)\"/>",
            f2(p_top[0]), f2(p_top[1]), f2(p_tip[0]), f2(p_tip[1]), pal.shadow
        );
            let _ = writeln!(
                out,
                "    <circle cx=\"{}\" cy=\"{}\" r=\"3.2\" fill=\"{}\"/>",
                f2(p_top[0]),
                f2(p_top[1]),
                pal.shadow
            );
            let _ = writeln!(
            out,
            "    <circle cx=\"{}\" cy=\"{}\" r=\"2.8\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.5\"/>",
            f2(p_tip[0]), f2(p_tip[1]), pal.shadow
        );
            let mid = [0.5 * (p_top[0] + p_tip[0]), 0.5 * (p_top[1] + p_tip[1])];
            let tag = match &sun_lab {
                Some(s) if !sun_labeled => {
                    sun_labeled = true;
                    format!("{s} ({}\u{2192}{})", sh.top, sh.tip)
                }
                _ => format!("SHADOW {}\u{2192}{}", sh.top, sh.tip),
            };
            draw_badge(out, mid[0], (mid[1] - 14.0).max(16.0), &tag, pal.shadow, pal);
        }
        if let (Some(s), false) = (&sun_lab, sun_labeled) {
            draw_badge(out, 108.0_f64.min(fw * 0.5), 34.0, s, pal.shadow, pal);
        }
        let _ = writeln!(out, "  </g>");
    }
}
