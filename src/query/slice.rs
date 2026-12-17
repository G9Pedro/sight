//! Plane sections, convex footprints and SVG export.

struct SliceMetrics {
    u_span: f64,
    v_span: f64,
    area: f64,
    perim: f64,
}

use super::{finite, r6, CloudContext, R};
use crate::geom::{add, cross, dot, norm, sub, unit, V3};
use crate::json::{json, Value};
use std::path::Path;

fn convex_hull_2d(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut s = pts.to_vec();
    s.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    let cross2 =
        |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut lower: Vec<[f64; 2]> = vec![];
    for &p in &s {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f64; 2]> = vec![];
    for &p in s.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn parse_slice_plane(ctx: &CloudContext, spec: &str) -> R<(V3, V3)> {
    let (lhs, rhs) = spec
        .split_once('=')
        .ok_or_else(|| format!("slice \"{spec}\": use x=V, y=V, z=V, up=H, or n=nx,ny,nz,d"))?;
    match lhs.to_lowercase().as_str() {
        "x" => {
            let v: f64 = finite(rhs).ok_or_else(|| format!("invalid x value \"{rhs}\""))?;
            Ok(([v, 0.0, 0.0], [1.0, 0.0, 0.0]))
        }
        "y" => {
            let v: f64 = finite(rhs).ok_or_else(|| format!("invalid y value \"{rhs}\""))?;
            Ok(([0.0, v, 0.0], [0.0, 1.0, 0.0]))
        }
        "z" => {
            let v: f64 = finite(rhs).ok_or_else(|| format!("invalid z value \"{rhs}\""))?;
            Ok(([0.0, 0.0, v], [0.0, 0.0, 1.0]))
        }
        "up" => {
            let h: f64 = finite(rhs).ok_or_else(|| format!("invalid up height \"{rhs}\""))?;
            let base =
                ctx.result_json.as_ref().and_then(|v| v["scene"]["groundHeight"].as_f64()).unwrap_or_else(
                    || {
                        ctx.points
                            .iter()
                            .map(|p| dot(&[p.xyz[0] as f64, p.xyz[1] as f64, p.xyz[2] as f64], &ctx.up))
                            .fold(f64::INFINITY, f64::min)
                    },
                );
            Ok((add(&[0.0; 3], &ctx.up, base + h), ctx.up))
        }
        "n" => {
            let vals: Vec<f64> = rhs
                .split(',')
                .map(|s| {
                    finite(s.trim()).ok_or_else(|| crate::Error::InvalidInput(format!("bad plane \"{rhs}\"")))
                })
                .collect::<R<_>>()?;
            if vals.len() != 4 {
                return Err("n=nx,ny,nz,d requires 4 numbers".into());
            }
            let raw = [vals[0], vals[1], vals[2]];
            let length = norm(&raw);
            if !length.is_finite() || length == 0.0 {
                return Err("slice: expected a finite nonzero normal".into());
            }
            let n = unit(&raw);
            Ok((add(&[0.0; 3], &n, vals[3]), n))
        }
        _ => Err(crate::Error::InvalidInput(format!(
            "slice \"{spec}\": use x=V, y=V, z=V, up=H, or n=nx,ny,nz,d"
        ))),
    }
}

fn write_slice_svg(
    path: &Path,
    spec: &str,
    units: &str,
    uv: &[[f64; 2]],
    hull: &[[f64; 2]],
    SliceMetrics { u_span, v_span, area, perim }: SliceMetrics,
) -> R<()> {
    let w = 960.0;
    let h = 720.0;
    let pad = 70.0;
    let mut umin = f64::INFINITY;
    let mut umax = f64::NEG_INFINITY;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &[u, v] in uv {
        umin = umin.min(u);
        umax = umax.max(u);
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    let scale =
        ((w - 2.0 * pad) / (umax - umin).max(1e-6)).min((h - 2.0 * pad - 40.0) / (vmax - vmin).max(1e-6));
    let ox = 0.5 * w - 0.5 * (umin + umax) * scale;
    let oy = 0.5 * (h + 40.0) + 0.5 * (vmin + vmax) * scale;
    let map = |p: [f64; 2]| (ox + p[0] * scale, oy - p[1] * scale);

    let mut svg = String::new();
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">\n"
    ));
    svg.push_str("<rect width=\"100%\" height=\"100%\" fill=\"#0b0f17\"/>\n");
    svg.push_str("<rect x=\"0\" y=\"0\" width=\"100%\" height=\"46\" fill=\"#0f172a\"/>\n");
    svg.push_str("<line x1=\"0\" y1=\"46\" x2=\"960\" y2=\"46\" stroke=\"#38bdf8\" stroke-width=\"1.5\"/>\n");
    svg.push_str(&format!(
        "<text x=\"18\" y=\"29\" fill=\"#f8fafc\" font-family=\"ui-monospace,Consolas,monospace\" font-size=\"15\" font-weight=\"700\">SIGHT CROSS-SECTION  //  {spec}</text>\n"
    ));
    let u = if units == "m" { "m" } else { "u" };
    svg.push_str(&format!(
        "<text x=\"942\" y=\"29\" text-anchor=\"end\" fill=\"#38bdf8\" font-family=\"ui-monospace,Consolas,monospace\" font-size=\"13\">W: {:.3}{u}  D: {:.3}{u}  AREA: {:.3}{u}2  PERIM: {:.3}{u}</text>\n",
        u_span, v_span, area, perim
    ));
    // Grid lines
    for i in 0..=8 {
        let gx = pad + (w - 2.0 * pad) * i as f64 / 8.0;
        let gy = 56.0 + (h - 76.0) * i as f64 / 8.0;
        svg.push_str(&format!("<line x1=\"{gx:.1}\" y1=\"56\" x2=\"{gx:.1}\" y2=\"{:.1}\" stroke=\"#1e293b\" stroke-width=\"1\"/>\n", h - 20.0));
        svg.push_str(&format!("<line x1=\"{pad}\" y1=\"{gy:.1}\" x2=\"{:.1}\" y2=\"{gy:.1}\" stroke=\"#1e293b\" stroke-width=\"1\"/>\n", w - pad));
    }
    // Points (downsampled for compact SVG)
    let step = (uv.len() / 6000).max(1);
    svg.push_str("<g fill=\"#38bdf8\" fill-opacity=\"0.65\">\n");
    for &p in uv.iter().step_by(step) {
        let (x, y) = map(p);
        svg.push_str(&format!("<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"1.6\"/>\n"));
    }
    svg.push_str("</g>\n");
    // Hull polygon
    if hull.len() >= 3 {
        let pts_s: String = hull
            .iter()
            .map(|&p| {
                let (x, y) = map(p);
                format!("{x:.1},{y:.1}")
            })
            .collect::<Vec<_>>()
            .join(" ");
        svg.push_str(&format!(
            "<polygon points=\"{pts_s}\" fill=\"#f59e0b\" fill-opacity=\"0.08\" stroke=\"#fbbf24\" stroke-width=\"2\"/>\n"
        ));
    }
    svg.push_str("</svg>\n");
    if let Some(d) = path.parent() {
        if !d.as_os_str().is_empty() {
            std::fs::create_dir_all(d).map_err(|e| crate::Error::io(d, e))?;
        }
    }
    std::fs::write(path, svg).map_err(|e| crate::Error::io(path, e))
}

pub(super) fn query_slice(
    ctx: &CloudContext,
    spec: &str,
    thickness: Option<f64>,
    svg_out: Option<&Path>,
) -> R<Value> {
    let (origin, normal) = parse_slice_plane(ctx, spec)?;
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for p in &ctx.points {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p.xyz[k] as f64);
            bmax[k] = bmax[k].max(p.xyz[k] as f64);
        }
    }
    let diag = norm(&sub(&bmax, &bmin));
    let thick = thickness.unwrap_or((diag * 0.015).max(0.01));
    let half = 0.5 * thick;
    let ref_v = if normal[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u_ax = unit(&cross(&normal, &ref_v));
    let v_ax = unit(&cross(&normal, &u_ax));

    let mut uv: Vec<[f64; 2]> = vec![];
    for p in &ctx.points {
        let q = [p.xyz[0] as f64, p.xyz[1] as f64, p.xyz[2] as f64];
        let d = sub(&q, &origin);
        if dot(&d, &normal).abs() <= half {
            uv.push([dot(&d, &u_ax), dot(&d, &v_ax)]);
        }
    }
    if uv.is_empty() {
        return Err(crate::Error::InvalidInput(format!(
            "slice \"{spec}\" with thickness {:.4} matched 0 points",
            thick
        )));
    }
    let mut umin = f64::INFINITY;
    let mut umax = f64::NEG_INFINITY;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let mut sum = [0.0; 2];
    for &[u, v] in &uv {
        umin = umin.min(u);
        umax = umax.max(u);
        vmin = vmin.min(v);
        vmax = vmax.max(v);
        sum[0] += u;
        sum[1] += v;
    }
    let hull = convex_hull_2d(&uv);
    let mut area = 0.0;
    let mut perim = 0.0;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        area += a[0] * b[1] - b[0] * a[1];
        perim += (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    area = 0.5 * area.abs();
    let u_span = umax - umin;
    let v_span = vmax - vmin;
    if let Some(p) = svg_out {
        write_slice_svg(p, spec, &ctx.units, &uv, &hull, SliceMetrics { u_span, v_span, area, perim })?;
    }
    Ok(json!({
        "ok": true,
        "query": "slice",
        "spec": spec,
        "units": ctx.units,
        "thickness": r6(thick),
        "points": uv.len(),
        "plane": { "origin": origin.map(r6), "normal": normal.map(r6), "u": u_ax.map(r6), "v": v_ax.map(r6) },
        "width": r6(u_span),
        "depth": r6(v_span),
        "convexArea": r6(area),
        "convexPerimeter": r6(perim),
        "centroidUv": [r6(sum[0] / uv.len() as f64), r6(sum[1] / uv.len() as f64)],
        "hullVertices": hull.len(),
        "hullUv": hull.iter().map(|p| [r6(p[0]), r6(p[1])]).collect::<Vec<_>>(),
        "svg": svg_out.map(|p| p.to_string_lossy().to_string()),
    }))
}
