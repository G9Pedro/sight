use crate::geom::{dist2, fit_ellipse, norm, sub, Camera, RAD, V2, V3};
use crate::imgsize::image_size;
use crate::scene::{LevelSpec, MeasureSpec, Scene};
use indexmap::IndexSet;
use serde_json::{json, Value};
use std::f64::consts::{PI, TAU};
use std::fmt::Write;
use std::path::Path;

const SVG_NS: &str = "http://www.w3.org/2000/svg";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlueprintTheme {
    Dark,
    Light,
}

impl Default for BlueprintTheme {
    fn default() -> Self {
        Self::Dark
    }
}

impl BlueprintTheme {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dark" | "blueprint" => Ok(Self::Dark),
            "light" | "drafting" | "paper" => Ok(Self::Light),
            other => Err(format!("unknown blueprint theme \"{other}\": use dark or light")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlueprintOpts {
    pub vec_scale: f64,
    pub grid_step_px: Option<f64>,
    pub embed_image: bool,
    pub theme: BlueprintTheme,
}

impl Default for BlueprintOpts {
    fn default() -> Self {
        Self { vec_scale: 10.0, grid_step_px: None, embed_image: false, theme: BlueprintTheme::Dark }
    }
}

struct Palette {
    bg: &'static str,
    border: &'static str,
    grid_major: &'static str,
    grid_minor: &'static str,
    ruler_text: &'static str,
    horizon: &'static str,
    circle: &'static str,
    pick_base: &'static str,
    resid_low: &'static str,
    resid_med: &'static str,
    resid_high: &'static str,
    solved_mark: &'static str,
    occluded: &'static str,
    shadow: &'static str,
    caliper: &'static str,
    bar: &'static str,
    badge_bg: &'static str,
    badge_stroke: &'static str,
    hud_bg: &'static str,
    hud_border: &'static str,
    hud_title: &'static str,
    hud_text: &'static str,
    hud_sub: &'static str,
    img_opacity: &'static str,
}

fn palette(theme: BlueprintTheme) -> Palette {
    match theme {
        BlueprintTheme::Dark => Palette {
            bg: "#0b1628",
            border: "#1e3a5f",
            grid_major: "#21446c",
            grid_minor: "#132946",
            ruler_text: "#7eb8da",
            horizon: "#f59e0b",
            circle: "#22d3ee",
            pick_base: "#38bdf8",
            resid_low: "#34d399",
            resid_med: "#fbbf24",
            resid_high: "#f87171",
            solved_mark: "#34d399",
            occluded: "#a78bfa",
            shadow: "#fbbf24",
            caliper: "#fcd34d",
            bar: "#38bdf8",
            badge_bg: "#07101f",
            badge_stroke: "#334155",
            hud_bg: "#070f1d",
            hud_border: "#38bdf8",
            hud_title: "#e0f2fe",
            hud_text: "#cbd5e1",
            hud_sub: "#94a3b8",
            img_opacity: "0.40",
        },
        BlueprintTheme::Light => Palette {
            bg: "#fafbfc",
            border: "#94a3b8",
            grid_major: "#cbd5e1",
            grid_minor: "#e2e8f0",
            ruler_text: "#475569",
            horizon: "#d97706",
            circle: "#0284c7",
            pick_base: "#0369a1",
            resid_low: "#059669",
            resid_med: "#d97706",
            resid_high: "#dc2626",
            solved_mark: "#059669",
            occluded: "#7c3aed",
            shadow: "#b45309",
            caliper: "#b45309",
            bar: "#0369a1",
            badge_bg: "#ffffff",
            badge_stroke: "#94a3b8",
            hud_bg: "#ffffff",
            hud_border: "#334155",
            hud_title: "#0f172a",
            hud_text: "#1e293b",
            hud_sub: "#475569",
            img_opacity: "0.45",
        },
    }
}

pub fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

fn clean_zero(v: f64) -> f64 {
    if v.abs() < 1e-9 { 0.0 } else { v }
}

fn f1(v: f64) -> String {
    format!("{:.1}", clean_zero(v))
}

fn f2(v: f64) -> String {
    format!("{:.2}", clean_zero(v))
}

fn f3(v: f64) -> String {
    format!("{:.3}", clean_zero(v))
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn nice_grid_step(span: f64) -> f64 {
    for step in [10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0] {
        if span / step <= 12.0 {
            return step;
        }
    }
    2000.0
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

fn resolve_frame_file(scene_path: &str, frame: &str) -> String {
    if Path::new(frame).is_absolute() {
        frame.to_string()
    } else {
        let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
        dir.join(frame).to_string_lossy().into_owned()
    }
}

fn resolve_view_size(sc: &Scene, scene_path: &str, view: &str, cam_opt: Option<&Camera>) -> Result<[f64; 2], String> {
    let vs = sc.views.get(view).ok_or_else(|| format!("no view \"{view}\""))?;
    if let Some([w, h]) = vs.size {
        if w > 0.0 && h > 0.0 && w.is_finite() && h.is_finite() {
            return Ok([w, h]);
        }
    }
    if let Some(f) = &vs.frame {
        let path = resolve_frame_file(scene_path, f);
        if let Ok([w, h]) = image_size(&path) {
            if w > 0.0 && h > 0.0 {
                return Ok([w, h]);
            }
        }
    }
    if let Some(cam) = cam_opt {
        if cam.cx > 0.0 && cam.cy > 0.0 {
            return Ok([2.0 * cam.cx, 2.0 * cam.cy]);
        }
    }
    Err(format!("view \"{view}\" has no size, readable frame, or solved camera"))
}

fn datum_z(sc: &Scene) -> f64 {
    let Some(st) = sc.state.as_ref() else { return 0.0 };
    if sc.level.values().any(|lv| matches!(lv, LevelSpec::Full { z: Some(_), .. })) {
        return 0.0;
    }
    if let Some(d) = &sc.datum {
        if let Some(p) = st.positions.get(d) {
            return p[2];
        }
    }
    for lv in sc.level.values() {
        for pt in lv.points() {
            if let Some(p) = st.positions.get(pt) {
                return p[2];
            }
        }
    }
    if let Some(o) = &sc.origin {
        if let Some(p) = st.positions.get(o) {
            return p[2];
        }
    }
    0.0
}

fn point_3d(sc: &Scene, name: &str) -> Option<V3> {
    let st = sc.state.as_ref()?;
    st.positions.get(name).copied().or_else(|| st.positions.get(&format!("{name}.center")).copied())
}

fn point_2d(sc: &Scene, view: &str, cam_opt: Option<&Camera>, name: &str, prefer_pick: bool) -> Option<V2> {
    if prefer_pick {
        if let Some(q) = sc.point_pixel(name, view) {
            return Some(q);
        }
    }
    if let (Some(cam), Some(p3)) = (cam_opt, point_3d(sc, name)) {
        let (q, z) = cam.project(&p3);
        if z > 0.0 && q[0].is_finite() && q[1].is_finite() {
            return Some(q);
        }
    }
    sc.point_pixel(name, view)
}

fn in_view_margin(p: V2, fw: f64, fh: f64, margin: f64) -> bool {
    p[0].is_finite()
        && p[1].is_finite()
        && p[0] >= -margin
        && p[1] >= -margin
        && p[0] <= fw + margin
        && p[1] <= fh + margin
}

fn parse_xy(v: &Value) -> Option<V2> {
    let a = v.as_array()?;
    if a.len() < 2 {
        return None;
    }
    let (x, y) = (a[0].as_f64()?, a[1].as_f64()?);
    (x.is_finite() && y.is_finite()).then_some([x, y])
}

struct OccludedEntry {
    name: String,
    px: V2,
    ground_px: Option<V2>,
    partner: Option<String>,
}

fn collect_backprojections(solved: Option<&Value>, view: &str) -> Vec<OccludedEntry> {
    let mut out = vec![];
    let Some(bp) = solved.and_then(|v| v.get("backprojections")) else { return out };
    let parse_obj = |name_fallback: Option<&str>, obj: &serde_json::Map<String, Value>| -> Option<OccludedEntry> {
        if let Some(v) = obj.get("view").and_then(|x| x.as_str()) {
            if v != view {
                return None;
            }
        }
        let name = obj
            .get("name")
            .or_else(|| obj.get("point"))
            .and_then(|x| x.as_str())
            .or(name_fallback)?
            .to_string();
        let px = obj
            .get("at")
            .or_else(|| obj.get("px"))
            .or_else(|| obj.get("pixel"))
            .or_else(|| obj.get("xy"))
            .and_then(parse_xy)?;
        let ground_px = obj
            .get("ground")
            .or_else(|| obj.get("drop"))
            .or_else(|| obj.get("partnerPx"))
            .and_then(parse_xy);
        let partner = obj
            .get("partner")
            .or_else(|| obj.get("groundPoint"))
            .and_then(|x| x.as_str())
            .map(String::from);
        Some(OccludedEntry { name, px, ground_px, partner })
    };
    if let Some(arr) = bp.as_array() {
        for item in arr {
            if let Some(obj) = item.as_object() {
                if let Some(e) = parse_obj(None, obj) {
                    out.push(e);
                }
            }
        }
    } else if let Some(map) = bp.as_object() {
        if let Some(v_entry) = map.get(view) {
            if let Some(arr) = v_entry.as_array() {
                for item in arr {
                    if let Some(obj) = item.as_object() {
                        if let Some(e) = parse_obj(None, obj) {
                            out.push(e);
                        }
                    }
                }
            } else if let Some(vmap) = v_entry.as_object() {
                for (k, val) in vmap {
                    if let Some(px) = parse_xy(val) {
                        out.push(OccludedEntry { name: k.clone(), px, ground_px: None, partner: None });
                    } else if let Some(obj) = val.as_object() {
                        if let Some(e) = parse_obj(Some(k), obj) {
                            out.push(e);
                        }
                    }
                }
            }
        } else {
            for (k, val) in map {
                if let Some(px) = parse_xy(val) {
                    out.push(OccludedEntry { name: k.clone(), px, ground_px: None, partner: None });
                } else if let Some(obj) = val.as_object() {
                    if let Some(e) = parse_obj(Some(k), obj) {
                        out.push(e);
                    }
                }
            }
        }
    }
    out
}

fn measure_value_err(sc: &Scene, solved: Option<&Value>, m: &MeasureSpec, dz: f64) -> Option<(f64, Option<f64>, &'static str)> {
    let label = m.label();
    if let Some(arr) = solved.and_then(|v| v.get("measures")).and_then(|v| v.as_array()) {
        for entry in arr {
            let nm = entry.get("name").and_then(|x| x.as_str());
            if nm == Some(label.as_str()) || (m.name.is_some() && nm == m.name.as_deref()) {
                if let Some(val) = entry.get("value").and_then(|x| x.as_f64()) {
                    let unit = if entry.get("unit").and_then(|x| x.as_str()) == Some("deg") { "deg" } else { "m" };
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
            let (pa, pb, pc) = (point_3d(sc, &m.a)?, point_3d(sc, m.b.as_deref()?)?, point_3d(sc, m.c.as_deref()?)?);
            let u = [pa[0] - pb[0], pa[1] - pb[1]];
            let w = [pc[0] - pb[0], pc[1] - pb[1]];
            let deg = ((u[0] * w[0] + u[1] * w[1]) / (u[0].hypot(u[1]) * w[0].hypot(w[1])).max(1e-9)).clamp(-1.0, 1.0).acos() * RAD;
            Some((deg, None, "deg"))
        }
        "angle3d" => {
            let (pa, pb, pc) = (point_3d(sc, &m.a)?, point_3d(sc, m.b.as_deref()?)?, point_3d(sc, m.c.as_deref()?)?);
            let u = sub(&pa, &pb);
            let w = sub(&pc, &pb);
            let deg = ((u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) / (norm(&u) * norm(&w)).max(1e-9)).clamp(-1.0, 1.0).acos() * RAD;
            Some((deg, None, "deg"))
        }
        _ => None,
    }
}

fn draw_badge(out: &mut String, cx: f64, cy: f64, text: &str, fg: &str, pal: &Palette) {
    let char_w = 6.6;
    let w = (text.chars().count() as f64 * char_w + 12.0).max(36.0);
    let h = 17.0;
    let x = cx - w * 0.5;
    let y = cy - h * 0.5;
    let _ = writeln!(
        out,
        "    <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" rx=\"3\" fill=\"{}\" fill-opacity=\"0.90\" stroke=\"{}\" stroke-width=\"0.9\"/>",
        f2(x), f2(y), f2(w), f2(h), pal.badge_bg, pal.badge_stroke
    );
    let _ = writeln!(
        out,
        "    <text x=\"{}\" y=\"{}\" text-anchor=\"middle\" dominant-baseline=\"central\" font-size=\"10.5\" font-weight=\"600\" fill=\"{}\">{}</text>",
        f2(cx), f2(cy), fg, xml_escape(text)
    );
}

fn format_length_val(v: &Value) -> String {
    if let Some(m) = v.as_f64() {
        format!("{:.3}m", m)
    } else if let Some(s) = v.as_str() {
        s.to_string()
    } else {
        v.to_string()
    }
}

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

fn solved_view_metric(solved: Option<&Value>, view: &str, key: &str) -> Option<f64> {
    let arr = solved.and_then(|v| v.get("views")).and_then(|v| v.as_array())?;
    arr.iter()
        .find(|v| v.get("name").and_then(|x| x.as_str()) == Some(view))
        .and_then(|v| v.get(key))
        .and_then(|x| x.as_f64())
}

pub fn render_svg(
    sc: &Scene,
    scene_path: &str,
    view_name: Option<&str>,
    solved: Option<&Value>,
    opts: &BlueprintOpts,
) -> Result<String, String> {
    let view = match view_name {
        Some(v) => v,
        None => sc.views.keys().next().map(|s| s.as_str()).ok_or("scene has no views")?,
    };
    let vs = sc.views.get(view).ok_or_else(|| format!("no view \"{view}\""))?;
    let cam_opt = sc.state.as_ref().and_then(|st| st.cameras.get(view));
    let [fw, fh] = resolve_view_size(sc, scene_path, view, cam_opt)?;
    let pal = palette(opts.theme);
    let step = opts.grid_step_px.filter(|s| s.is_finite() && *s > 0.0).unwrap_or_else(|| nice_grid_step(fw.max(fh)));
    let dz = datum_z(sc);

    let mut out = String::with_capacity(16384);
    let _ = writeln!(out, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
    let _ = writeln!(
        out,
        "<svg xmlns=\"{SVG_NS}\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\" font-family=\"ui-monospace, SFMono-Regular, Menlo, Consolas, monospace\">",
        f2(fw), f2(fh), f2(fw), f2(fh)
    );

    let _ = writeln!(out, "  <defs>");
    for (id, col) in [
        ("arr-low", pal.resid_low),
        ("arr-med", pal.resid_med),
        ("arr-high", pal.resid_high),
        ("arr-cal-e", pal.caliper),
        ("arr-bar-e", pal.bar),
        ("arr-sun", pal.shadow),
    ] {
        let _ = writeln!(
            out,
            "    <marker id=\"{id}\" viewBox=\"0 0 8 8\" refX=\"7\" refY=\"4\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto\"><path d=\"M 0,1 L 8,4 L 0,7 Z\" fill=\"{col}\"/></marker>"
        );
    }
    for (id, col) in [("arr-cal-s", pal.caliper), ("arr-bar-s", pal.bar)] {
        let _ = writeln!(
            out,
            "    <marker id=\"{id}\" viewBox=\"0 0 8 8\" refX=\"1\" refY=\"4\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto\"><path d=\"M 8,1 L 0,4 L 8,7 Z\" fill=\"{col}\"/></marker>"
        );
    }
    let _ = writeln!(out, "  </defs>");

    if let Some(frame) = &vs.frame {
        let _ = writeln!(out, "  <g id=\"backdrop\" data-frame=\"{}\">", xml_escape(frame));
    } else {
        let _ = writeln!(out, "  <g id=\"backdrop\">");
    }
    let _ = writeln!(
        out,
        "    <rect x=\"0\" y=\"0\" width=\"{}\" height=\"{}\" fill=\"{}\"/>",
        f2(fw), f2(fh), pal.bg
    );
    if opts.embed_image {
        if let Some(frame) = &vs.frame {
            let fpath = resolve_frame_file(scene_path, frame);
            let href = match std::fs::read(&fpath) {
                Ok(bytes) if bytes.starts_with(b"\x89PNG") => format!("data:image/png;base64,{}", base64_encode(&bytes)),
                Ok(bytes) if bytes.starts_with(&[0xFF, 0xD8]) => format!("data:image/jpeg;base64,{}", base64_encode(&bytes)),
                _ => xml_escape(frame),
            };
            let _ = writeln!(
                out,
                "    <image x=\"0\" y=\"0\" width=\"{}\" height=\"{}\" href=\"{}\" opacity=\"{}\" preserveAspectRatio=\"none\"/>",
                f2(fw), f2(fh), href, pal.img_opacity
            );
        }
    }
    let _ = writeln!(
        out,
        "    <rect x=\"0.5\" y=\"0.5\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.5\"/>",
        f2((fw - 1.0).max(1.0)), f2((fh - 1.0).max(1.0)), pal.border
    );
    let _ = writeln!(out, "  </g>");

    let _ = writeln!(out, "  <g id=\"grid\">");
    let minor = if step >= 200.0 { step / 4.0 } else { step / 2.0 };
    if minor >= 5.0 {
        let mut x = minor;
        while x < fw {
            if (x % step).abs() > 1e-3 && (step - (x % step)).abs() > 1e-3 {
                let _ = writeln!(
                    out,
                    "    <line x1=\"{}\" y1=\"0\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"0.6\" opacity=\"0.45\"/>",
                    f2(x), f2(x), f2(fh), pal.grid_minor
                );
            }
            x += minor;
        }
        let mut y = minor;
        while y < fh {
            if (y % step).abs() > 1e-3 && (step - (y % step)).abs() > 1e-3 {
                let _ = writeln!(
                    out,
                    "    <line x1=\"0\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"0.6\" opacity=\"0.45\"/>",
                    f2(y), f2(fw), f2(y), pal.grid_minor
                );
            }
            y += minor;
        }
    }
    let mut x = 0.0;
    while x <= fw + 1e-6 {
        let cx = x.min(fw);
        if cx > 0.0 && cx < fw {
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"0\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"0.9\" opacity=\"0.70\"/>",
                f2(cx), f2(cx), f2(fh), pal.grid_major
            );
        }
        let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"0\" x2=\"{}\" y2=\"7\" stroke=\"{}\" stroke-width=\"1.2\"/>",
            f2(cx), f2(cx), pal.ruler_text
        );
        let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\"/>",
            f2(cx), f2(fh - 7.0), f2(cx), f2(fh), pal.ruler_text
        );
        if cx > 18.0 && cx < fw - 18.0 {
            let _ = writeln!(
                out,
                "    <text x=\"{}\" y=\"17\" text-anchor=\"middle\" font-size=\"9.5\" fill=\"{}\">{}</text>",
                f2(cx), pal.ruler_text, x.round() as i64
            );
        }
        x += step;
    }
    let mut y = 0.0;
    while y <= fh + 1e-6 {
        let cy = y.min(fh);
        if cy > 0.0 && cy < fh {
            let _ = writeln!(
                out,
                "    <line x1=\"0\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"0.9\" opacity=\"0.70\"/>",
                f2(cy), f2(fw), f2(cy), pal.grid_major
            );
        }
        let _ = writeln!(
            out,
            "    <line x1=\"0\" y1=\"{}\" x2=\"7\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\"/>",
            f2(cy), f2(cy), pal.ruler_text
        );
        let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\"/>",
            f2(fw - 7.0), f2(cy), f2(fw), f2(cy), pal.ruler_text
        );
        if cy > 18.0 && cy < fh - 18.0 {
            let _ = writeln!(
                out,
                "    <text x=\"10\" y=\"{}\" dominant-baseline=\"central\" font-size=\"9.5\" fill=\"{}\">{}</text>",
                f2(cy), pal.ruler_text, y.round() as i64
            );
        }
        y += step;
    }
    let _ = writeln!(out, "  </g>");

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
            draw_badge(&mut out, mid[0].clamp(90.0, (fw - 90.0).max(90.0)), (mid[1] - 14.0).clamp(24.0, (fh - 24.0).max(24.0)), &lab, pal.horizon, &pal);
        }
    }
    let _ = writeln!(out, "  </g>");

    let _ = writeln!(out, "  <g id=\"circles\">");
    let mut circles_drawn = 0usize;
    for (cname, cspec) in &sc.circles {
        let mut drew_3d = false;
        if let (Some(st), Some(cam)) = (&sc.state, cam_opt) {
            let ctr_opt = st.positions.get(&format!("{cname}.center")).or_else(|| st.positions.get(cname));
            let rad_opt = st.radii.get(cname).copied();
            if let (Some(ctr), Some(rad)) = (ctr_opt, rad_opt) {
                let az = st.circle_azimuths.get(cname).copied().or_else(|| {
                    cspec.orientation.as_deref().filter(|o| o.eq_ignore_ascii_case("vertical")).map(|_| 0.0)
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
                        f2(cq[0]), f2(cq[1]), pal.circle
                    );
                    let lab = match circle_error_m(solved, sc, cname) {
                        Some(err) => format!("{cname} \u{00d8}{} \u{00b1} {}m", f3(2.0 * rad), f3(err)),
                        None => format!("{cname} \u{00d8}{}m", f3(2.0 * rad)),
                    };
                    draw_badge(&mut out, cq[0], (cq[1] - 18.0).max(16.0), &lab, pal.circle, &pal);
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
                    f2(rp[0]), f2(rp[1]), pal.circle
                );
            }
        }
    }
    let _ = writeln!(out, "  </g>");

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
            f2(p_top[0]), f2(p_top[1]), pal.shadow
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
        draw_badge(&mut out, mid[0], (mid[1] - 14.0).max(16.0), &tag, pal.shadow, &pal);
    }
    if let (Some(s), false) = (&sun_lab, sun_labeled) {
        draw_badge(&mut out, 108.0_f64.min(fw * 0.5), 34.0, s, pal.shadow, &pal);
    }
    let _ = writeln!(out, "  </g>");

    let _ = writeln!(out, "  <g id=\"measures\">");
    let margin = fw.max(fh) * 0.12;
    for b in &sc.bars {
        let (Some(pa), Some(pb)) = (point_2d(sc, view, cam_opt, &b.a, false), point_2d(sc, view, cam_opt, &b.b, false)) else { continue };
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
        draw_badge(&mut out, mid[0], (mid[1] + 15.0).min(fh - 16.0), &label, pal.bar, &pal);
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
            ) else { continue };
            if !in_view_margin(pa, fw, fh, margin) || !in_view_margin(pb, fw, fh, margin) || !in_view_margin(pc, fw, fh, margin) {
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
            draw_badge(&mut out, lx, ly, &val_str, pal.caliper, &pal);
        } else if let Some(b_name) = m.b.as_deref() {
            let (Some(pa), Some(pb)) = (point_2d(sc, view, cam_opt, &m.a, false), point_2d(sc, view, cam_opt, b_name, false)) else { continue };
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
            draw_badge(&mut out, mid[0], (mid[1] - 13.0).clamp(16.0, (fh - 16.0).max(16.0)), &val_str, pal.caliper, &pal);
        } else if let Some(pa) = point_2d(sc, view, cam_opt, &m.a, false) {
            if in_view_margin(pa, fw, fh, margin) {
                let lx = (pa[0] + 54.0).clamp(60.0, (fw - 60.0).max(60.0));
                let ly = (pa[1] - 24.0).clamp(18.0, (fh - 18.0).max(18.0));
                let _ = writeln!(
                    out,
                    "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.1\" stroke-dasharray=\"3,2\"/>",
                    f2(pa[0]), f2(pa[1]), f2(lx), f2(ly), pal.caliper
                );
                draw_badge(&mut out, lx, ly, &val_str, pal.caliper, &pal);
            }
        }
    }
    let _ = writeln!(out, "  </g>");

    let _ = writeln!(out, "  <g id=\"occluded\">");
    let mut occ_seen: IndexSet<String> = IndexSet::new();
    let mut occ_items = collect_backprojections(solved, view);
    for e in &occ_items {
        occ_seen.insert(e.name.clone());
    }
    if let (Some(st), Some(cam)) = (&sc.state, cam_opt) {
        for (name, pos) in &st.positions {
            if sc.point_pixel(name, view).is_some()
                || occ_seen.contains(name)
                || name.ends_with(".center")
                || sc.circles.contains_key(name)
            {
                continue;
            }
            let (q, z) = cam.project(pos);
            if z > 0.0 && q[0] >= 0.0 && q[1] >= 0.0 && q[0] <= fw && q[1] <= fh {
                occ_seen.insert(name.clone());
                occ_items.push(OccludedEntry { name: name.clone(), px: q, ground_px: None, partner: None });
            }
        }
    }
    let occ_count = occ_items.len();
    for item in &occ_items {
        let q = item.px;
        let ground_px = item
            .ground_px
            .or_else(|| item.partner.as_deref().and_then(|p| point_2d(sc, view, cam_opt, p, false)))
            .or_else(|| {
                for v in &sc.vertical {
                    let (a, b, _) = v.pair();
                    if a == &item.name {
                        if let Some(gp) = point_2d(sc, view, cam_opt, b, false) {
                            return Some(gp);
                        }
                    } else if b == &item.name {
                        if let Some(gp) = point_2d(sc, view, cam_opt, a, false) {
                            return Some(gp);
                        }
                    }
                }
                let cam = cam_opt?;
                let p3 = point_3d(sc, &item.name)?;
                if (p3[2] - dz).abs() > 0.05 {
                    let (gq, gz) = cam.project(&[p3[0], p3[1], dz]);
                    if gz > 0.0 && in_view_margin(gq, fw, fh, 40.0) && dist2(&q, &gq) > 2.0 {
                        return Some(gq);
                    }
                }
                None
            });
        if let Some(gq) = ground_px {
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"4,3\" opacity=\"0.85\"/>",
                f2(q[0]), f2(q[1]), f2(gq[0]), f2(gq[1]), pal.occluded
            );
            let _ = writeln!(
                out,
                "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.3\"/>",
                f2(gq[0] - 5.0), f2(gq[1]), f2(gq[0] + 5.0), f2(gq[1]), pal.occluded
            );
        }
        if let Some(sig) = sc.state.as_ref().and_then(|st| st.reproj_sigma_px.get(view)).and_then(|m| m.get(&item.name)) {
            let rx = (2.0 * sig[0]).clamp(4.0, 80.0);
            let ry = (2.0 * sig[1]).clamp(4.0, 80.0);
            let _ = writeln!(
                out,
                "    <ellipse cx=\"{}\" cy=\"{}\" rx=\"{}\" ry=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.0\" stroke-dasharray=\"3,3\" opacity=\"0.65\"/>",
                f2(q[0]), f2(q[1]), f2(rx), f2(ry), pal.occluded
            );
        }
        let _ = writeln!(
            out,
            "    <circle cx=\"{}\" cy=\"{}\" r=\"6.5\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.3\" stroke-dasharray=\"3,2\"/>",
            f2(q[0]), f2(q[1]), pal.occluded
        );
        let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"3,2\"/>",
            f2(q[0] - 10.0), f2(q[1]), f2(q[0] + 10.0), f2(q[1]), pal.occluded
        );
        let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"3,2\"/>",
            f2(q[0]), f2(q[1] - 10.0), f2(q[0]), f2(q[1] + 10.0), pal.occluded
        );
        let _ = writeln!(
            out,
            "    <text x=\"{}\" y=\"{}\" font-size=\"10.5\" font-style=\"italic\" fill=\"{}\">{}</text>",
            f2(q[0] + 10.0), f2(q[1] - 6.0), pal.occluded, xml_escape(&item.name)
        );
    }
    let _ = writeln!(out, "  </g>");

    let _ = writeln!(out, "  <g id=\"picks\">");
    let mut pick_count = 0usize;
    let mut resid_sq = 0.0;
    let mut resid_n = 0usize;
    for (name, entry) in &sc.points {
        if !entry.contains_key(view) {
            continue;
        }
        let Some(q) = sc.point_pixel(name, view) else { continue };
        pick_count += 1;
        let mut col = pal.pick_base;
        let mut err_opt: Option<f64> = None;
        if let (Some(cam), Some(p3)) = (cam_opt, sc.state.as_ref().and_then(|st| st.positions.get(name))) {
            let (rp, z) = cam.project(p3);
            if z > 0.0 && rp[0].is_finite() && rp[1].is_finite() {
                let err = dist2(&q, &rp);
                err_opt = Some(err);
                resid_sq += err * err;
                resid_n += 1;
                let (rc, marker_id) = if err <= 1.0 {
                    (pal.resid_low, "arr-low")
                } else if err <= 3.0 {
                    (pal.resid_med, "arr-med")
                } else {
                    (pal.resid_high, "arr-high")
                };
                col = rc;
                let _ = writeln!(
                    out,
                    "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" opacity=\"0.9\"/>",
                    f2(rp[0] - 5.0), f2(rp[1]), f2(rp[0] + 5.0), f2(rp[1]), pal.solved_mark
                );
                let _ = writeln!(
                    out,
                    "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" opacity=\"0.9\"/>",
                    f2(rp[0]), f2(rp[1] - 5.0), f2(rp[0]), f2(rp[1] + 5.0), pal.solved_mark
                );
                if err * opts.vec_scale >= 1.5 {
                    let tip = [q[0] + (rp[0] - q[0]) * opts.vec_scale, q[1] + (rp[1] - q[1]) * opts.vec_scale];
                    let _ = writeln!(
                        out,
                        "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.6\" marker-end=\"url(#{marker_id})\"/>",
                        f2(q[0]), f2(q[1]), f2(tip[0]), f2(tip[1]), rc
                    );
                }
            }
        }
        let gap = 2.5;
        let arm = 9.5;
        let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.5\"/>",
            f2(q[0] - arm), f2(q[1]), f2(q[0] - gap), f2(q[1]), col
        );
        let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.5\"/>",
            f2(q[0] + gap), f2(q[1]), f2(q[0] + arm), f2(q[1]), col
        );
        let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.5\"/>",
            f2(q[0]), f2(q[1] - arm), f2(q[0]), f2(q[1] - gap), col
        );
        let _ = writeln!(
            out,
            "    <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.5\"/>",
            f2(q[0]), f2(q[1] + gap), f2(q[0]), f2(q[1] + arm), col
        );
        let _ = writeln!(
            out,
            "    <circle cx=\"{}\" cy=\"{}\" r=\"1.3\" fill=\"{}\"/>",
            f2(q[0]), f2(q[1]), col
        );
        let tag = match err_opt {
            Some(err) if err > 1.0 => format!("{name} ({}px)", f1(err)),
            _ => name.clone(),
        };
        let _ = writeln!(
            out,
            "    <text x=\"{}\" y=\"{}\" font-size=\"10.5\" font-weight=\"600\" fill=\"{}\">{}</text>",
            f2(q[0] + 10.0), f2(q[1] + 4.0), col, xml_escape(&tag)
        );
    }
    let _ = writeln!(out, "  </g>");

    let _ = writeln!(out, "  <g id=\"hud\">");
    let fov_deg = cam_opt.map(|c| c.hfov_deg(fw)).or_else(|| solved_view_metric(solved, view, "hfovDeg")).or(vs.fov_deg);
    let tilt_deg = cam_opt.map(|c| c.tilt_from_nadir_deg()).or_else(|| solved_view_metric(solved, view, "tiltDeg")).or(vs.tilt_deg);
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
    let line1 = format!("RES {} x {} px | HFOV {fov_s} | TILT {tilt_s}", fw.round() as i64, fh.round() as i64);
    let line2 = format!("RMS {rms_s} | OBS {pick_count} | OCCLUDED {occ_count} | CIRCLES {circles_drawn}");
    let priors_s = collect_scale_priors(sc);
    let line3_raw = format!("SCALE PRIORS: {priors_s}");
    let line4 = format!("GRID {} px | VEC {}x | THEME {}", step.round() as i64, f1(opts.vec_scale), opts.theme.as_str().to_uppercase());
    let max_chars = [title.chars().count(), line1.chars().count(), line2.chars().count(), line3_raw.chars().count(), line4.chars().count()]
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
        f2(hx + 10.0), f2(hy + 15.0), pal.hud_title, xml_escape(&title)
    );
    let _ = writeln!(
        out,
        "    <text x=\"{}\" y=\"{}\" font-size=\"10\" fill=\"{}\">{}</text>",
        f2(hx + 10.0), f2(hy + 37.0), pal.hud_text, xml_escape(&line1)
    );
    let _ = writeln!(
        out,
        "    <text x=\"{}\" y=\"{}\" font-size=\"10\" fill=\"{}\">{}</text>",
        f2(hx + 10.0), f2(hy + 53.0), pal.hud_text, xml_escape(&line2)
    );
    let _ = writeln!(
        out,
        "    <text x=\"{}\" y=\"{}\" font-size=\"9.5\" fill=\"{}\">{}</text>",
        f2(hx + 10.0), f2(hy + 69.0), pal.hud_sub, xml_escape(&line3)
    );
    let _ = writeln!(
        out,
        "    <text x=\"{}\" y=\"{}\" font-size=\"9.5\" fill=\"{}\">{}</text>",
        f2(hx + 10.0), f2(hy + 85.0), pal.hud_sub, xml_escape(&line4)
    );
    let _ = writeln!(out, "  </g>");
    let _ = writeln!(out, "</svg>");

    Ok(out)
}

pub fn write_svg(
    sc: &Scene,
    scene_path: &str,
    view_name: Option<&str>,
    out_path: &str,
    solved: Option<&Value>,
    opts: &BlueprintOpts,
) -> Result<Value, String> {
    let view = match view_name {
        Some(v) => v,
        None => sc.views.keys().next().map(|s| s.as_str()).ok_or("scene has no views")?,
    };
    let cam_opt = sc.state.as_ref().and_then(|st| st.cameras.get(view));
    let [fw, fh] = resolve_view_size(sc, scene_path, view, cam_opt)?;
    let svg = render_svg(sc, scene_path, Some(view), solved, opts)?;
    if let Some(dir) = Path::new(out_path).parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
    }
    std::fs::write(out_path, &svg).map_err(|e| format!("{out_path}: {e}"))?;
    Ok(json!({
        "ok": true,
        "svg": out_path,
        "view": view,
        "size": [fw, fh],
        "theme": opts.theme.as_str(),
        "bytes": svg.len(),
        "vecScale": opts.vec_scale,
        "embedImage": opts.embed_image,
    }))
}
