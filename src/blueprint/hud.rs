//! Summarize the rendered layers without reprojecting their geometry.
use super::{f1, f2, format_length_val, xml_escape, Drawing, PickStats, Summary};
use crate::json::Value;
use crate::scene::Scene;
use std::fmt::Write;
fn collect_scale_priors(sc: &Scene) -> String {
    let mut parts = vec![];
    for b in &sc.bars {
        parts.push(format!("{}-{}={}", b.a, b.b, format_length_val(&b.length)));
    }
    for (name, c) in &sc.circles {
        if let Some(d) = &c.diameter {
            parts.push(format!("{name}.D={}", format_length_val(d)));
        }
    }
    for r in &sc.rects {
        let nm = r.name.as_deref().unwrap_or("rect");
        parts.push(format!("{nm}={} x {}", format_length_val(&r.width), format_length_val(&r.height)));
    }
    if !sc.control.is_empty() {
        parts.push(format!("{} control", sc.control.len()));
    }
    if parts.is_empty() {
        "NONE".to_string()
    } else {
        parts.join(", ")
    }
}

fn solved_view_metric(solved: Option<&Value>, view: &str, key: &str) -> Option<f64> {
    let arr = solved.and_then(|v| v.get("views")).and_then(|v| v.as_array())?;
    arr.iter()
        .find(|v| v.get("name").and_then(|x| x.as_str()) == Some(view))
        .and_then(|v| v.get(key))
        .and_then(|x| x.as_f64())
}

impl Drawing<'_> {
    pub(super) fn hud(&self, out: &mut String, stats: Summary) {
        let Self {
            scene: sc,
            view,
            spec: vs,
            solved,
            options: opts,
            camera: cam_opt,
            palette: ref pal,
            grid_step: step,
            size: [fw, fh],
            ..
        } = *self;
        let Summary {
            circles: circles_drawn,
            occluded: occ_count,
            picks: PickStats { count: pick_count, sum_squared_px: resid_sq, residual_count: resid_n },
        } = stats;
        let _ = writeln!(out, "  <g id=\"hud\">");
        let fov_deg = cam_opt
            .map(|c| c.hfov_deg(fw))
            .or_else(|| solved_view_metric(solved, view, "hfovDeg"))
            .or(vs.fov_deg);
        let tilt_deg = cam_opt
            .map(|c| c.tilt_from_nadir_deg())
            .or_else(|| solved_view_metric(solved, view, "tiltDeg"))
            .or(vs.tilt_deg);
        let rms_px = if resid_n > 0 {
            Some((resid_sq / resid_n as f64).sqrt())
        } else {
            solved_view_metric(solved, view, "rmsPx")
        };
        let title = match &sc.site {
            Some(site) if !site.is_empty() => format!("SIGHT BLUEPRINT | VIEW {view} | {site}"),
            _ => format!("SIGHT BLUEPRINT | VIEW {view}"),
        };
        let fov_s = fov_deg.map(|x| format!("{}\u{00b0}", f1(x))).unwrap_or_else(|| "--".into());
        let tilt_s = tilt_deg.map(|x| format!("{}\u{00b0}", f1(x))).unwrap_or_else(|| "--".into());
        let rms_s = rms_px.map(|x| format!("{} px", f2(x))).unwrap_or_else(|| "--".into());
        let line1 =
            format!("RES {} x {} px | HFOV {fov_s} | TILT {tilt_s}", fw.round() as i64, fh.round() as i64);
        let line2 =
            format!("RMS {rms_s} | OBS {pick_count} | OCCLUDED {occ_count} | CIRCLES {circles_drawn}");
        let priors_s = collect_scale_priors(sc);
        let line3_raw = format!("SCALE PRIORS: {priors_s}");
        let line4 = format!(
            "GRID {} px | VEC {}x | THEME {}",
            step.round() as i64,
            f1(opts.vec_scale),
            opts.theme.as_str().to_uppercase()
        );
        let max_chars = [
            title.chars().count(),
            line1.chars().count(),
            line2.chars().count(),
            line3_raw.chars().count(),
            line4.chars().count(),
        ]
        .into_iter()
        .max()
        .unwrap_or(32);
        let hud_w = ((max_chars as f64 * 6.5 + 24.0).clamp(250.0, 520.0)).min((fw - 24.0).max(160.0));
        let max_line3 = ((hud_w - 22.0) / 6.2).floor().max(20.0) as usize;
        let line3 = if line3_raw.chars().count() > max_line3 {
            let mut s: String = line3_raw.chars().take(max_line3.saturating_sub(3)).collect();
            s.push_str("...");
            s
        } else {
            line3_raw
        };
        let hud_h = 98.0_f64.min((fh - 24.0).max(76.0));
        let hx = (fw - hud_w - 14.0).max(12.0);
        let hy = (fh - hud_h - 14.0).max(12.0);
        let _ = writeln!(
        out,
        "    <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" rx=\"4\" fill=\"{}\" fill-opacity=\"0.90\" stroke=\"{}\" stroke-width=\"1.4\"/>",
        f2(hx), f2(hy), f2(hud_w), f2(hud_h), pal.hud_bg, pal.hud_border
    );
        let _ = writeln!(
        out,
        "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"0.9\" opacity=\"0.7\"/>",
        f2(hx + 8.0), f2(hy + 22.0), f2(hx + hud_w - 8.0), f2(hy + 22.0), pal.hud_border
    );
        let _ = writeln!(
            out,
            "    <text x=\"{}\" y=\"{}\" font-size=\"11\" font-weight=\"700\" fill=\"{}\">{}</text>",
            f2(hx + 10.0),
            f2(hy + 15.0),
            pal.hud_title,
            xml_escape(&title)
        );
        let _ = writeln!(
            out,
            "    <text x=\"{}\" y=\"{}\" font-size=\"10\" fill=\"{}\">{}</text>",
            f2(hx + 10.0),
            f2(hy + 37.0),
            pal.hud_text,
            xml_escape(&line1)
        );
        let _ = writeln!(
            out,
            "    <text x=\"{}\" y=\"{}\" font-size=\"10\" fill=\"{}\">{}</text>",
            f2(hx + 10.0),
            f2(hy + 53.0),
            pal.hud_text,
            xml_escape(&line2)
        );
        let _ = writeln!(
            out,
            "    <text x=\"{}\" y=\"{}\" font-size=\"9.5\" fill=\"{}\">{}</text>",
            f2(hx + 10.0),
            f2(hy + 69.0),
            pal.hud_sub,
            xml_escape(&line3)
        );
        let _ = writeln!(
            out,
            "    <text x=\"{}\" y=\"{}\" font-size=\"9.5\" fill=\"{}\">{}</text>",
            f2(hx + 10.0),
            f2(hy + 85.0),
            pal.hud_sub,
            xml_escape(&line4)
        );
        let _ = writeln!(out, "  </g>");
    }
}
