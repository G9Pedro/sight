use crate::blueprint::{write_svg, BlueprintOpts, BlueprintTheme};
use crate::cli::{sizes, Args};
use crate::geom::{add, cross, dist2, dot, norm, sub, unit, Camera, V2, V3};
use crate::image::{arrow, crosshair, dashed_line, ellipse_outline, line, load, rect_fill, save_png, text, text_width, thick_line, Img};
use crate::linalg::sym_eig;
use crate::priors::Priors;
use crate::scene::{Scene, State};
use crate::solve;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;

const PICK: [u8; 3] = [255, 45, 200];
const SOLVED: [u8; 3] = [50, 255, 110];
const PRED: [u8; 3] = [40, 230, 255];
const RESID: [u8; 3] = [255, 90, 40];
const CALIPER: [u8; 3] = [255, 220, 40];
const CIRCLE_COL: [u8; 3] = [80, 240, 220];
const HORIZON: [u8; 3] = [255, 180, 40];

fn nice_step(span: f64, lines: f64) -> f64 {
    let raw = (span / lines.max(1.0)).max(1e-9);
    let p = 10f64.powf(raw.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if m * p >= raw {
            return m * p;
        }
    }
    10.0 * p
}

fn fmt_grid_m(v: f64, step: f64) -> String {
    if step >= 1.0 {
        format!("{:.0}M", v)
    } else if step >= 0.1 {
        format!("{:.1}M", v)
    } else {
        format!("{:.2}M", v)
    }
}

fn circle_point_3d(ctr: &V3, rad: f64, az: Option<f64>, t: f64) -> V3 {
    if let Some(az) = az {
        let (sa, ca) = az.sin_cos();
        let (st, ct) = t.sin_cos();
        [ctr[0] + rad * ct * ca, ctr[1] + rad * ct * sa, ctr[2] + rad * st]
    } else {
        [ctr[0] + rad * t.cos(), ctr[1] + rad * t.sin(), ctr[2]]
    }
}

fn clip_segment(a: V2, b: V2, max_x: f64, max_y: f64) -> Option<(V2, V2)> {
    if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() {
        return None;
    }
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for (p, q) in [(-dx, a[0]), (dx, max_x - a[0]), (-dy, a[1]), (dy, max_y - a[1])] {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some(([a[0] + t0 * dx, a[1] + t0 * dy], [a[0] + t1 * dx, a[1] + t1 * dy]))
}

pub fn blueprint_opts_from_args(args: &Args) -> Result<BlueprintOpts, String> {
    let mut opts = BlueprintOpts::default();
    if let Some(Some(t)) = args.flags.get("theme") {
        opts.theme = BlueprintTheme::parse(t)?;
    }
    if let Some(Some(vs)) = args.flags.get("vec-scale") {
        opts.vec_scale = vs.parse::<f64>().map_err(|_| format!("\"{vs}\" is not a number"))?;
    }
    if let Some(Some(gs)) = args.flags.get("grid") {
        opts.grid_step_px = Some(gs.parse::<f64>().map_err(|_| format!("\"{gs}\" is not a number"))?);
    }
    if args.flags.contains_key("embed-image") {
        opts.embed_image = true;
    }
    Ok(opts)
}

pub fn write_svg_if_requested(
    sc: &Scene,
    scene_path: &str,
    view: &str,
    solved: Option<&Value>,
    args: &Args,
) -> Result<Option<Value>, String> {
    let Some(flag_val) = args.flags.get("svg") else { return Ok(None) };
    let opts = blueprint_opts_from_args(args)?;
    let out_path = match flag_val {
        Some(p) if !p.is_empty() => p.clone(),
        _ => {
            let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
            dir.join("look").join(format!("blueprint-{view}.svg")).to_string_lossy().into_owned()
        }
    };
    write_svg(sc, scene_path, Some(view), &out_path, solved, &opts).map(Some)
}

pub fn frame_path(sc: &Scene, scene_path: &str, view: &str) -> Result<String, String> {
    let v = sc.views.get(view).ok_or_else(|| format!("no view \"{view}\" (views: {})", sc.views.keys().cloned().collect::<Vec<_>>().join(", ")))?;
    let f = v.frame.as_ref().ok_or_else(|| format!("view \"{view}\" has no frame: sight view {scene_path} {view} --frame <png|jpg>"))?;
    let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
    Ok(if Path::new(f).is_absolute() { f.clone() } else { dir.join(f).to_string_lossy().into_owned() })
}

fn render_crop(sc: &Scene, img: &Img, view: &str, x0: f64, y0: f64, x1: f64, y1: f64, target: f64, zoomed: bool) -> (Img, f64, f64, Vec<Value>) {
    let (fw, fh) = (img.w as f64, img.h as f64);
    let s = (target / (x1 - x0).max(y1 - y0)).min(if zoomed { 40.0 } else { 1.0 });
    let (ow, oh) = ((((x1 - x0) * s).round() as usize).max(16), (((y1 - y0) * s).round() as usize).max(16));
    let mut o = Img::new(ow, oh, [0, 0, 0]);
    let to_out = |fx: f64, fy: f64| [(fx - x0 + 0.5) * s - 0.5, (fy - y0 + 0.5) * s - 0.5];
    for v in 0..oh {
        for u in 0..ow {
            let fx = x0 + (u as f64 + 0.5) / s - 0.5;
            let fy = y0 + (v as f64 + 0.5) / s - 0.5;
            let c = if fx < -0.5 || fy < -0.5 || fx > fw - 0.5 || fy > fh - 0.5 {
                [28, 28, 28]
            } else if s >= 4.0 {
                img.get(fx.round().clamp(0.0, fw - 1.0) as usize, fy.round().clamp(0.0, fh - 1.0) as usize)
            } else {
                img.sample(fx, fy)
            };
            let i = (v * ow + u) * 3;
            o.px[i..i + 3].copy_from_slice(&c);
        }
    }
    let bright = o.mean_luma() > 155.0;
    let grid_col = if bright { [20, 90, 220] } else { [255, 230, 0] };
    let grid_alpha = if bright { 0.5 } else { 0.45 };
    let label_bg = if bright { [245, 245, 245] } else { [10, 10, 10] };
    let step = nice_step(x1 - x0, if zoomed { 10.0 } else { 16.0 });
    if zoomed && step >= 2.0 {
        let minor = step / 5.0;
        let mut mg = (x0 / minor).ceil() * minor;
        while mg <= x1 {
            let u = to_out(mg, 0.0)[0];
            line(&mut o, [u, 0.0], [u, oh as f64 - 1.0], grid_col, 0.16);
            mg += minor;
        }
        let mut mg = (y0 / minor).ceil() * minor;
        while mg <= y1 {
            let v = to_out(0.0, mg)[1];
            line(&mut o, [0.0, v], [ow as f64 - 1.0, v], grid_col, 0.16);
            mg += minor;
        }
    }
    let k = 2;
    let mut g = (x0 / step).ceil() * step;
    while g <= x1 {
        let u = to_out(g, 0.0)[0];
        line(&mut o, [u, 0.0], [u, oh as f64 - 1.0], grid_col, grid_alpha);
        let lab = format!("{}", g.round() as i64);
        if u > 52.0 && u < ow as f64 - 52.0 {
            text(&mut o, (u - text_width(&lab, k) as f64 / 2.0) as i64, 3, &lab, k, grid_col, label_bg);
            text(&mut o, (u - text_width(&lab, k) as f64 / 2.0) as i64, oh as i64 - 6 * k - 3, &lab, k, grid_col, label_bg);
        }
        g += step;
    }
    let mut g = (y0 / step).ceil() * step;
    while g <= y1 {
        let v = to_out(0.0, g)[1];
        line(&mut o, [0.0, v], [ow as f64 - 1.0, v], grid_col, grid_alpha);
        let lab = format!("{}", g.round() as i64);
        if v > 20.0 && v < oh as f64 - 20.0 {
            text(&mut o, 3, (v - 2.5 * k as f64) as i64, &lab, k, grid_col, label_bg);
            text(&mut o, ow as i64 - text_width(&lab, k) - 3, (v - 2.5 * k as f64) as i64, &lab, k, grid_col, label_bg);
        }
        g += step;
    }
    let mut marks = vec![];
    let mut n = 0;
    let arm = if zoomed { (s * 1.4).clamp(8.0, 26.0) } else { 9.0 };
    let cam_opt = sc.state.as_ref().and_then(|st| st.cameras.get(view));
    let vec_amp = if zoomed { 1.0 } else { 8.0 };
    if let (Some(st), Some(cam)) = (&sc.state, cam_opt) {
        for (cname, cspec) in &sc.circles {
            let Some(rad) = st.radii.get(cname).copied() else { continue };
            let Some(ctr) = st.positions.get(&format!("{cname}.center")).or_else(|| st.positions.get(cname)) else { continue };
            let az = st.circle_azimuths.get(cname).copied().or_else(|| {
                cspec.orientation.as_deref().filter(|o| o.eq_ignore_ascii_case("vertical")).map(|_| 0.0)
            });
            let segs = 128usize;
            let mut prev: Option<V2> = None;
            for k in 0..=segs {
                let t = k as f64 / segs as f64 * std::f64::consts::TAU;
                let p3 = circle_point_3d(ctr, rad, az, t);
                let (q, z) = cam.project(&p3);
                if z > 0.0 {
                    let qp = to_out(q[0], q[1]);
                    if let Some(pr) = prev {
                        if let Some((ca, cb)) = clip_segment(pr, qp, ow as f64 - 1.0, oh as f64 - 1.0) {
                            thick_line(&mut o, ca, cb, 1, CIRCLE_COL, 0.9);
                        }
                    }
                    prev = Some(qp);
                } else {
                    prev = None;
                }
            }
            let (cq, cz) = cam.project(ctr);
            if cz > 0.0 && cq[0] >= x0 && cq[1] >= y0 && cq[0] <= x1 && cq[1] <= y1 {
                let cp = to_out(cq[0], cq[1]);
                crosshair(&mut o, cp, 3.0, arm, CIRCLE_COL, 1.0);
                let lab = format!("{} D={:.3}M", cname, 2.0 * rad);
                text(&mut o, (cp[0] + arm * 0.7 + 2.0) as i64, (cp[1] - 8.0) as i64, &lab, 2, CIRCLE_COL, [0, 0, 0]);
                n += 1;
                marks.push(json!({
                    "n": n,
                    "name": cname,
                    "at": [(cq[0] * 100.0).round() / 100.0, (cq[1] * 100.0).round() / 100.0],
                    "diameterM": (2.0 * rad * 1000.0).round() / 1000.0,
                    "kind": "circle"
                }));
            }
        }
    }
    for (name, e) in &sc.points {
        if !e.contains_key(view) {
            continue;
        }
        let Some(q) = sc.point_pixel(name, view) else { continue };
        if q[0] < x0 || q[1] < y0 || q[0] > x1 || q[1] > y1 {
            continue;
        }
        n += 1;
        let p = to_out(q[0], q[1]);
        crosshair(&mut o, p, 3.0, arm, PICK, 1.0);
        let mut entry = json!({ "n": n, "name": name, "at": [(q[0] * 100.0).round() / 100.0, (q[1] * 100.0).round() / 100.0], "kind": "picked" });
        if let (Some(cam), Some(x3)) = (cam_opt, sc.state.as_ref().and_then(|st| st.positions.get(name))) {
            let (rp, d) = cam.project(x3);
            if d > 0.0 {
                let err_px = dist2(&q, &rp);
                entry["reproj"] = json!([(rp[0] * 100.0).round() / 100.0, (rp[1] * 100.0).round() / 100.0]);
                entry["residPx"] = json!((err_px * 100.0).round() / 100.0);
                let rp_out = to_out(rp[0], rp[1]);
                crosshair(&mut o, rp_out, 2.0, arm * 0.7, SOLVED, 0.95);
                if err_px > 0.2 {
                    let tip = [p[0] + (rp_out[0] - p[0]) * vec_amp, p[1] + (rp_out[1] - p[1]) * vec_amp];
                    arrow(&mut o, p, tip, RESID, 0.95);
                }
            }
        }
        let tag = format!("{n}:{name}");
        text(&mut o, (p[0] + arm * 0.7 + 2.0) as i64, (p[1] + arm * 0.5) as i64, &tag, 2, PICK, [0, 0, 0]);
        marks.push(entry);
    }
    if let (Some(st), Some(cam)) = (&sc.state, cam_opt) {
        for (name, x) in &st.positions {
            if sc.point_pixel(name, view).is_some()
                || sc.circles.contains_key(name)
                || name.strip_suffix(".center").is_some_and(|c| sc.circles.contains_key(c))
            {
                continue;
            }
            let (q, d) = cam.project(x);
            if d <= 0.0 || q[0] < x0 || q[1] < y0 || q[0] > x1 || q[1] > y1 {
                continue;
            }
            n += 1;
            let p = to_out(q[0], q[1]);
            ellipse_outline(&mut o, p, arm, arm, PRED, 1.0);
            let mut entry = json!({ "n": n, "name": name, "at": [(q[0] * 100.0).round() / 100.0, (q[1] * 100.0).round() / 100.0], "kind": "predicted" });
            if let Some(sig) = st.reproj_sigma_px.get(view).and_then(|m| m.get(name)) {
                let rx = (2.0 * sig[0] * s).clamp(3.0, 90.0);
                let ry = (2.0 * sig[1] * s).clamp(3.0, 90.0);
                ellipse_outline(&mut o, p, rx, ry, [120, 200, 255], 0.65);
                entry["sigmaPx"] = json!([(sig[0] * 100.0).round() / 100.0, (sig[1] * 100.0).round() / 100.0]);
            }
            let tag = format!("{n}:{name}");
            text(&mut o, (p[0] + arm * 0.7 + 2.0) as i64, (p[1] + arm * 0.5) as i64, &tag, 2, PRED, [0, 0, 0]);
            marks.push(entry);
        }
    }
    (o, s, step, marks)
}

pub fn look(sc: &Scene, scene_path: &str, view: &str, at: Option<[f64; 2]>, radius: Option<f64>, out: Option<&str>) -> Result<Value, String> {
    if let Some(p) = out {
        if p.to_ascii_lowercase().ends_with(".svg") {
            return write_svg(sc, scene_path, Some(view), p, None, &BlueprintOpts::default());
        }
    }
    let img = load(&frame_path(sc, scene_path, view)?)?;
    let (fw, fh) = (img.w as f64, img.h as f64);
    let (x0, y0, x1, y1) = match at {
        Some([x, y]) => {
            let r = radius.unwrap_or(40.0).max(4.0);
            (x - r, y - r, x + r, y + r)
        }
        None => (0.0, 0.0, fw, fh),
    };
    let target = if at.is_some() { 900.0 } else { 1600.0 };
    let (o, s, step, marks) = render_crop(sc, &img, view, x0, y0, x1, y1, target, at.is_some());
    let path = match out {
        Some(p) => p.to_string(),
        None => {
            let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
            let f = match at {
                Some([x, y]) => format!("{view}-{}-{}.png", x.round(), y.round()),
                None => format!("{view}.png"),
            };
            dir.join("look").join(f).to_string_lossy().into_owned()
        }
    };
    save_png(&o, &path)?;
    Ok(json!({
        "ok": true,
        "image": path,
        "frame": [fw, fh],
        "shows": [x0, y0, x1, y1],
        "zoom": (s * 100.0).round() / 100.0,
        "gridPx": step,
        "marks": marks,
        "read": "Adaptive pixel grid with frame coordinates. Magenta crosses: picks. Green crosses + orange arrows: solved reprojections and residual vectors. Cyan circles + ellipses: predicted unpicked points with 2-sigma uncertainty. Teal ellipses: fitted 360-degree circle rims.",
        "next": match at {
            None => {
                let lower = scene_path.to_lowercase();
                if [".png", ".jpg", ".jpeg"].iter().any(|e| lower.ends_with(e)) {
                    format!("zoom where you will pick: sight look {scene_path} X,Y --r 30")
                } else {
                    format!("zoom where you will pick: sight look {scene_path} {view} X,Y --r 30")
                }
            }
            Some(_) => format!("pick what you read: sight pick {scene_path} <name>@{view}=X,Y"),
        }
    }))
}

pub fn look_plate(sc: &Scene, scene_path: &str, view: &str, targets: &[(String, V2)], radius: f64, out: Option<&str>) -> Result<Value, String> {
    let img = load(&frame_path(sc, scene_path, view)?)?;
    if targets.is_empty() {
        return Err("look plate needs at least one target point or coordinate".into());
    }
    let tile_px = 420.0;
    let tiles: Vec<(String, V2, Img)> = targets
        .par_iter()
        .map(|(label, pt)| {
            let (mut tile, _, _, _) = render_crop(sc, &img, view, pt[0] - radius, pt[1] - radius, pt[0] + radius, pt[1] + radius, tile_px, true);
            let hdr = format!("{label} ({:.1},{:.1})", pt[0], pt[1]);
            text(&mut tile, 6, 6, &hdr, 2, [255, 255, 255], [0, 0, 0]);
            (label.clone(), *pt, tile)
        })
        .collect();
    let tw = tiles[0].2.w;
    let th = tiles[0].2.h;
    let cols = tiles.len().min(4);
    let rows = tiles.len().div_ceil(cols);
    let pad = 8usize;
    let mut plate = Img::new(cols * (tw + pad) + pad, rows * (th + pad) + pad, [18, 20, 24]);
    for (idx, (_, _, tile)) in tiles.iter().enumerate() {
        let ox = pad + (idx % cols) * (tw + pad);
        let oy = pad + (idx / cols) * (th + pad);
        for y in 0..tile.h.min(th) {
            for x in 0..tile.w.min(tw) {
                plate.set((ox + x) as i64, (oy + y) as i64, tile.get(x, y));
            }
        }
    }
    let path = match out {
        Some(p) => p.to_string(),
        None => {
            let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
            dir.join("look").join(format!("{view}-plate.png")).to_string_lossy().into_owned()
        }
    };
    save_png(&plate, &path)?;
    Ok(json!({
        "ok": true,
        "image": path,
        "view": view,
        "tiles": tiles.len(),
        "radiusPx": radius,
        "targets": targets.iter().map(|(l, p)| json!({ "label": l, "at": [(p[0] * 100.0).round() / 100.0, (p[1] * 100.0).round() / 100.0] })).collect::<Vec<_>>(),
    }))
}

fn solve_for_viz(sc: &Scene, scene_path: &str, priors: &Priors) -> Result<solve::Fit, String> {
    let sz = sizes(sc, scene_path)?;
    let snapped = crate::snap::auto(sc, scene_path).0;
    solve::fit(&snapped, &sz, priors, false, sc.state.as_ref())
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

pub fn overlay(sc: &Scene, scene_path: &str, view: &str, priors: &Priors, out: Option<&str>, vec_scale: Option<f64>) -> Result<Value, String> {
    let fit = solve_for_viz(sc, scene_path, priors)?;
    let vi = fit.c.views.iter().position(|v| v == view).ok_or_else(|| format!("no view \"{view}\""))?;
    let cam = fit.cam(vi);
    let img = load(&frame_path(sc, scene_path, view)?)?;
    let (fw, fh) = (img.w as f64, img.h as f64);
    let s = (1920.0 / fw.max(fh)).min(1.0);
    let (ow, oh) = ((fw * s).round() as usize, (fh * s).round() as usize);
    let mut o = Img::new(ow, oh, [0, 0, 0]);
    for v in 0..oh {
        for u in 0..ow {
            let c = if (s - 1.0).abs() < 1e-6 { img.get(u, v) } else { img.sample(u as f64 / s, v as f64 / s) };
            let idx = (v * ow + u) * 3;
            o.px[idx..idx + 3].copy_from_slice(&c);
        }
    }
    let to_out = |p: V2| [p[0] * s, p[1] * s];
    let vamp = vec_scale.unwrap_or(10.0);

    let dz = if fit.c.abs_z { 0.0 } else { fit.at(fit.c.datum_ref)[2] };
    let dip = ((2.0 * (cam.center()[2] - dz).max(1.0)) / 6.371e6).sqrt() * 0.93;
    let h_pts = horizon_curve(&cam, dip, fw, fh);
    if h_pts.len() >= 2 {
        for w in h_pts.windows(2) {
            dashed_line(&mut o, to_out(w[0]), to_out(w[1]), 10.0, 6.0, HORIZON, 0.9);
        }
        let mid = to_out(h_pts[h_pts.len() / 2]);
        let lab = format!("HORIZON TILT {:.1} DEG", cam.tilt_from_nadir_deg());
        text(&mut o, (mid[0] - text_width(&lab, 2) as f64 * 0.5) as i64, (mid[1] - 18.0) as i64, &lab, 2, HORIZON, [0, 0, 0]);
    }

    let mut circle_overlays = vec![];
    for (ci, circ) in fit.c.circles.iter().enumerate() {
        let rad = fit.p[fit.prob.ro + ci];
        let ctr = fit.at(circ.r);
        let segs = 128usize;
        let mut prev: Option<V2> = None;
        for k in 0..=segs {
            let t = k as f64 / segs as f64 * std::f64::consts::TAU;
            let p3 = fit.prob.circle_point(&fit.p, ci, &ctr, rad, t);
            let (q, z) = cam.project(&p3);
            if z > 0.0 {
                let qp = to_out(q);
                if let Some(pr) = prev {
                    thick_line(&mut o, pr, qp, 1, CIRCLE_COL, 0.9);
                }
                prev = Some(qp);
            } else {
                prev = None;
            }
        }
        let (cq, cz) = cam.project(&ctr);
        if cz > 0.0 && cq[0] >= 0.0 && cq[1] >= 0.0 && cq[0] <= fw && cq[1] <= fh {
            let cp = to_out(cq);
            crosshair(&mut o, cp, 3.0, 12.0, CIRCLE_COL, 1.0);
            let derr = 2.0 * fit.error(&|p: &[f64]| p[fit.prob.ro + ci]);
            let lab = format!("{} D={:.3}M +-{:.3}M", circ.name, 2.0 * rad, derr);
            text(&mut o, (cp[0] + 10.0) as i64, (cp[1] - 8.0) as i64, &lab, 2, CIRCLE_COL, [0, 0, 0]);
            circle_overlays.push(json!({ "name": circ.name, "diameterM": (2.0 * rad * 1000.0).round() / 1000.0, "errorM": (derr * 1000.0).round() / 1000.0 }));
        }
    }

    let mut calipers = vec![];
    let mut draw_caliper = |o: &mut Img, a: usize, b: usize, label: &str, col: [u8; 3]| {
        let (pa, za) = cam.project(&fit.at(a));
        let (pb, zb) = cam.project(&fit.at(b));
        if za <= 0.0 || zb <= 0.0 {
            return;
        }
        if pa[0] < -50.0 || pb[0] < -50.0 || pa[0] > fw + 50.0 || pb[0] > fw + 50.0 || pa[1] < -50.0 || pb[1] < -50.0 || pa[1] > fh + 50.0 || pb[1] > fh + 50.0 {
            return;
        }
        let qa = to_out(pa);
        let qb = to_out(pb);
        thick_line(o, qa, qb, 1, col, 0.9);
        let dx = qb[0] - qa[0];
        let dy = qb[1] - qa[1];
        let l = dx.hypot(dy).max(1.0);
        let nx = -dy / l * 7.0;
        let ny = dx / l * 7.0;
        thick_line(o, [qa[0] - nx, qa[1] - ny], [qa[0] + nx, qa[1] + ny], 1, col, 0.95);
        thick_line(o, [qb[0] - nx, qb[1] - ny], [qb[0] + nx, qb[1] + ny], 1, col, 0.95);
        let mid = [0.5 * (qa[0] + qb[0]), 0.5 * (qa[1] + qb[1])];
        text(o, (mid[0] - text_width(label, 2) as f64 * 0.5) as i64, (mid[1] - 12.0) as i64, label, 2, col, [0, 0, 0]);
        calipers.push(json!({ "label": label, "a": fit.c.refs[a], "b": fit.c.refs[b] }));
    };
    for b in &fit.c.bars {
        let fitted = norm(&sub(&fit.at(b.a), &fit.at(b.b)));
        let lab = format!("BAR {:.3}M", fitted);
        draw_caliper(&mut o, b.a, b.b, &lab, [110, 230, 255]);
    }
    for m in &sc.measures {
        if let (Ok((f, unit, widen)), Some(b_name)) = (fit.measure_fn(m), m.b.as_ref()) {
            if unit == "m" {
                if let (Some(&ra), Some(&rb)) = (fit.c.ref_index.get(&m.a), fit.c.ref_index.get(b_name)) {
                    let val = f(&fit.p);
                    let err = fit.error(&*f) * widen;
                    let lab = format!("{:.3}M +-{:.3}M", val, err);
                    draw_caliper(&mut o, ra, rb, &lab, CALIPER);
                }
            }
        }
    }

    let mut resid_sq = 0.0;
    let mut resid_n = 0usize;
    let mut picks_json = vec![];
    for obs in fit.c.obs.iter().filter(|x| x.v == vi) {
        let (rp, z) = cam.project(&fit.at(obs.r));
        if z <= 0.0 {
            continue;
        }
        let err = dist2(&obs.q, &rp);
        resid_sq += err * err;
        resid_n += 1;
        let pq = to_out(obs.q);
        let pr = to_out(rp);
        crosshair(&mut o, pq, 2.0, 9.0, PICK, 1.0);
        crosshair(&mut o, pr, 2.0, 7.0, SOLVED, 1.0);
        let tip = [pq[0] + (pr[0] - pq[0]) * vamp, pq[1] + (pr[1] - pq[1]) * vamp];
        if err * s * vamp >= 2.0 {
            arrow(&mut o, pq, tip, RESID, 0.95);
        }
        let lab = if err > 1.2 { format!("{} {:.1}PX", fit.c.refs[obs.r], err) } else { fit.c.refs[obs.r].clone() };
        text(&mut o, (pq[0] + 8.0) as i64, (pq[1] + 5.0) as i64, &lab, 2, [255, 255, 255], [0, 0, 0]);
        picks_json.push(json!({ "name": fit.c.refs[obs.r], "picked": [(obs.q[0] * 100.0).round() / 100.0, (obs.q[1] * 100.0).round() / 100.0], "reproj": [(rp[0] * 100.0).round() / 100.0, (rp[1] * 100.0).round() / 100.0], "residPx": (err * 100.0).round() / 100.0 }));
    }
    for r in 0..fit.c.n() {
        if fit.c.seen[vi].contains_key(&r) || fit.c.circles.iter().any(|ci| ci.r == r) {
            continue;
        }
        let (rp, z) = cam.project(&fit.at(r));
        if z <= 0.0 || rp[0] < 0.0 || rp[1] < 0.0 || rp[0] > fw || rp[1] > fh {
            continue;
        }
        let pr = to_out(rp);
        ellipse_outline(&mut o, pr, 8.0, 8.0, PRED, 0.95);
        if let Some([sx, sy]) = fit.reproj_sigma_px(vi, r) {
            ellipse_outline(&mut o, pr, (2.0 * sx * s).clamp(4.0, 80.0), (2.0 * sy * s).clamp(4.0, 80.0), PRED, 0.55);
        }
        text(&mut o, (pr[0] + 8.0) as i64, (pr[1] + 5.0) as i64, &fit.c.refs[r], 2, PRED, [0, 0, 0]);
    }

    let rms_px = (resid_sq / resid_n.max(1) as f64).sqrt();
    let tilt_deg = cam.tilt_from_nadir_deg();
    let hfov_deg = cam.hfov_deg(fw);
    let range_m = norm(&sub(&cam.center(), &fit.at(fit.c.origin_ref)));
    rect_fill(&mut o, 0, 0, ow as i64 - 1, 28, [12, 14, 18], 0.85);
    let hud = format!(
        "VIEW {} | RMS {:.2} PX | TILT {:.1} DEG | HFOV {:.1} DEG | RANGE {:.1}M | VEC {:.0}X",
        view, rms_px, tilt_deg, hfov_deg, range_m, vamp
    );
    text(&mut o, 8, 8, &hud, 2, [245, 248, 255], [12, 14, 18]);

    let path = match out {
        Some(p) => p.to_string(),
        None => {
            let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
            dir.join("look").join(format!("overlay-{view}.png")).to_string_lossy().into_owned()
        }
    };
    if path.to_ascii_lowercase().ends_with(".svg") {
        let mut sc_svg = sc.clone();
        let mut st = State::default();
        for v in 0..fit.c.nv() {
            st.cameras.insert(fit.c.views[v].clone(), fit.cam(v));
        }
        for r in 0..fit.c.n() {
            st.positions.insert(fit.c.refs[r].clone(), fit.at(r));
        }
        for (i, ci) in fit.c.circles.iter().enumerate() {
            st.radii.insert(ci.name.clone(), fit.p[fit.prob.ro + i]);
            if let Some(ai) = fit.prob.azidx[i] {
                st.circle_azimuths.insert(ci.name.clone(), fit.p[ai]);
            }
        }
        sc_svg.state = Some(st);
        let measures_json: Vec<Value> = sc
            .measures
            .iter()
            .filter_map(|m| {
                let (f, unit, widen) = fit.measure_fn(m).ok()?;
                let val = f(&fit.p);
                let err = fit.error(&*f) * widen;
                let key = if unit == "deg" { "errorDeg" } else { "errorM" };
                Some(json!({ "name": m.label(), "value": val, key: err, "unit": unit }))
            })
            .collect();
        let solved = json!({
            "views": [{ "name": view, "rmsPx": (rms_px * 1000.0).round() / 1000.0, "tiltDeg": (tilt_deg * 100.0).round() / 100.0, "hfovDeg": (hfov_deg * 100.0).round() / 100.0 }],
            "circles": circle_overlays,
            "measures": measures_json,
        });
        let opts = BlueprintOpts { vec_scale: vamp, ..BlueprintOpts::default() };
        return write_svg(&sc_svg, scene_path, Some(view), &path, Some(&solved), &opts);
    }
    save_png(&o, &path)?;
    Ok(json!({
        "ok": true,
        "image": path,
        "view": view,
        "rmsPx": (rms_px * 1000.0).round() / 1000.0,
        "tiltDeg": (tilt_deg * 100.0).round() / 100.0,
        "hfovDeg": (hfov_deg * 100.0).round() / 100.0,
        "rangeM": (range_m * 100.0).round() / 100.0,
        "horizonInFrame": h_pts.len() >= 2,
        "vecScale": vamp,
        "picks": picks_json,
        "circles": circle_overlays,
        "calipers": calipers,
    }))
}

struct RectPlane {
    name: String,
    origin: V3,
    u: V3,
    v: V3,
    n: V3,
    pts: Vec<usize>,
}

fn resolve_plane(sc: &Scene, fit: &solve::Fit, spec: &str) -> Result<RectPlane, String> {
    if spec.eq_ignore_ascii_case("ground") || spec.eq_ignore_ascii_case("datum") {
        let z0 = fit.at(fit.c.datum_ref)[2];
        let pts: Vec<usize> = (0..fit.c.n()).filter(|&r| (fit.at(r)[2] - z0).abs() < 0.35).collect();
        let pts = if pts.len() >= 2 { pts } else { (0..fit.c.n()).collect() };
        let o = fit.at(fit.c.origin_ref);
        return Ok(RectPlane { name: "ground".into(), origin: [o[0], o[1], z0], u: [1.0, 0.0, 0.0], v: [0.0, 1.0, 0.0], n: [0.0, 0.0, 1.0], pts });
    }
    if let Some(pl) = fit.c.planes.iter().find(|p| p.name.eq_ignore_ascii_case(spec) || p.name.eq_ignore_ascii_case(&format!("plane {spec}"))) {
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
        return Ok(RectPlane { name: lv.name.clone(), origin: [o[0], o[1], z0], u: [1.0, 0.0, 0.0], v: [0.0, 1.0, 0.0], n: [0.0, 0.0, 1.0], pts: lv.refs.clone() });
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
        let idxs: Result<Vec<usize>, String> = parts.iter().map(|p| fit.c.ref_index.get(*p).copied().ok_or_else(|| format!("no point named \"{p}\""))).collect();
        let idxs = idxs?;
        let p0 = fit.at(idxs[0]);
        let p1 = fit.at(idxs[1]);
        let p2 = fit.at(idxs[2]);
        let u = unit(&sub(&p1, &p0));
        let n = unit(&cross(&u, &sub(&p2, &p0)));
        if norm(&n) < 0.5 {
            return Err(format!("points {spec} are collinear and do not define a plane"));
        }
        let mut v = unit(&cross(&n, &u));
        if v[2] < -0.5 {
            v = [-v[0], -v[1], -v[2]];
        }
        return Ok(RectPlane { name: spec.to_string(), origin: p0, u, v, n, pts: idxs });
    }
    let _ = sc;
    Err(format!("unknown plane \"{spec}\": pass a plane/rect/level/coplanar name, \"ground\", or 3+ point names A,B,C"))
}

fn render_plane_unwarp(
    sc: &Scene,
    fit: &solve::Fit,
    img: &Img,
    vi: usize,
    view: &str,
    plane: &RectPlane,
    ppm_opt: Option<f64>,
    pad_opt: Option<f64>,
    units: &str,
    out_path: &str,
) -> Result<Value, String> {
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
    let center_3d = add(&add(&plane.origin, &plane.u, 0.5 * (u_min + u_max)), &plane.v, 0.5 * (v_min + v_max));
    let (q0, z0) = cam.project(&center_3d);
    let (qu, _) = cam.project(&add(&center_3d, &plane.u, 0.1));
    let (qv, _) = cam.project(&add(&center_3d, &plane.v, 0.1));
    let native_ppm = if z0 > 0.0 { (dist2(&q0, &qu).max(dist2(&q0, &qv)) * 10.0).clamp(20.0, 2000.0) } else { 100.0 };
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
    px[hud_h * row_stride..]
        .par_chunks_mut(row_stride)
        .enumerate()
        .for_each(|(oy, row_buf)| {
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
            text(&mut out, (x - text_width(&lab, 2) as f64 * 0.5) as i64, hud_h as i64 + 4, &lab, 2, grid_col, [0, 0, 0]);
            text(&mut out, (x - text_width(&lab, 2) as f64 * 0.5) as i64, total_h as i64 - 16, &lab, 2, grid_col, [0, 0, 0]);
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
            text(&mut out, ow as i64 - text_width(&lab, 2) - 4, (y - 5.0) as i64, &lab, 2, grid_col, [0, 0, 0]);
        }
        g += step_m;
    }
    let inch_step = if ppm >= 80.0 { Some(0.0254 * 12.0) } else if ppm >= 20.0 { Some(0.0254 * 36.0) } else { None };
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
                        text(&mut out, (mid[0] - text_width(&lab, 2) as f64 * 0.5) as i64, (mid[1] - 12.0) as i64, &lab, 2, CALIPER, [0, 0, 0]);
                    }
                }
            }
        }
    }

    let bar_m = nice_step(w_m * 0.22, 1.0);
    let bar_px = bar_m * ppm;
    let bx0 = 18.0;
    let by0 = total_h as f64 - 28.0;
    rect_fill(&mut out, (bx0 - 6.0) as i64, (by0 - 18.0) as i64, (bx0 + bar_px + 12.0) as i64, (by0 + 10.0) as i64, [10, 12, 16], 0.85);
    thick_line(&mut out, [bx0, by0], [bx0 + bar_px, by0], 2, [255, 255, 255], 1.0);
    thick_line(&mut out, [bx0, by0 - 5.0], [bx0, by0 + 5.0], 1, [255, 255, 255], 1.0);
    thick_line(&mut out, [bx0 + bar_px, by0 - 5.0], [bx0 + bar_px, by0 + 5.0], 1, [255, 255, 255], 1.0);
    let bar_lab = format!("{:.2}M ({:.1}IN)", bar_m, bar_m / 0.0254);
    text(&mut out, bx0 as i64, (by0 - 16.0) as i64, &bar_lab, 2, [255, 255, 255], [10, 12, 16]);

    rect_fill(&mut out, 0, 0, ow as i64 - 1, hud_h as i64 - 1, [12, 14, 18], 1.0);
    let gsd_mm = 1000.0 / ppm;
    let hud = format!(
        "RECTIFY {} VIEW {} | {:.1} PX/M | GSD {:.2} MM/PX | {:.2}X{:.2}M | GRID {}",
        plane.name, view, ppm, gsd_mm, w_m, h_m, fmt_grid_m(step_m, step_m)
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

pub fn rectify(sc: &Scene, scene_path: &str, view: &str, plane_spec: &str, priors: &Priors, ppm: Option<f64>, pad: Option<f64>, units: &str, out: Option<&str>) -> Result<Value, String> {
    let fit = solve_for_viz(sc, scene_path, priors)?;
    let vi = fit.c.views.iter().position(|v| v == view).ok_or_else(|| format!("no view \"{view}\""))?;
    let plane = resolve_plane(sc, &fit, plane_spec)?;
    let img = load(&frame_path(sc, scene_path, view)?)?;
    let path = match out {
        Some(p) => p.to_string(),
        None => {
            let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
            let slug: String = plane.name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
            dir.join("look").join(format!("rectify-{view}-{slug}.png")).to_string_lossy().into_owned()
        }
    };
    render_plane_unwarp(sc, &fit, &img, vi, view, &plane, ppm, pad, units, &path)
}

pub fn ortho(sc: &Scene, scene_path: &str, view: &str, priors: &Priors, z_opt: Option<f64>, level_opt: Option<&str>, ppm: Option<f64>, pad: Option<f64>, units: &str, out: Option<&str>) -> Result<Value, String> {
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
    render_plane_unwarp(sc, &fit, &img, vi, view, &plane, ppm, pad, units, &path)
}
