//! SVG blueprint composition. Each layer appends to one output buffer in paint order.
mod canvas;
mod geometry;
mod hud;
mod measurements;
mod observations;

use crate::geom::{Camera, V2, V3};
use crate::imgsize::image_size;
use crate::json::{json, Value};
use crate::scene::{LevelSpec, Scene, ViewSpec};
use std::fmt::Write;
use std::path::Path;

const SVG_NS: &str = "http://www.w3.org/2000/svg";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BlueprintTheme {
    #[default]
    Dark,
    Light,
}

impl BlueprintTheme {
    pub fn parse(s: &str) -> crate::error::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dark" | "blueprint" => Ok(Self::Dark),
            "light" | "drafting" | "paper" => Ok(Self::Light),
            other => Err(crate::Error::InvalidInput(format!(
                "unknown blueprint theme \"{other}\": use dark or light"
            ))),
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
    if v.abs() < 1e-9 {
        0.0
    } else {
        v
    }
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

fn nice_grid_step(span: f64) -> f64 {
    for step in [10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0] {
        if span / step <= 12.0 {
            return step;
        }
    }
    2000.0
}

fn resolve_frame_file(scene_path: &str, frame: &str) -> String {
    if Path::new(frame).is_absolute() {
        frame.to_string()
    } else {
        let dir = Path::new(scene_path).parent().map(Path::to_path_buf).unwrap_or_default();
        dir.join(frame).to_string_lossy().into_owned()
    }
}

fn resolve_view_size(
    vs: &ViewSpec,
    scene_path: &str,
    view: &str,
    cam_opt: Option<&Camera>,
) -> crate::error::Result<[f64; 2]> {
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
    Err(crate::Error::InvalidInput(format!("view \"{view}\" has no size, readable frame, or solved camera")))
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

/// Resolve dimensions and camera once, before any layer writes SVG.
struct Drawing<'a> {
    scene: &'a Scene,
    scene_path: &'a str,
    view: &'a str,
    spec: &'a ViewSpec,
    solved: Option<&'a Value>,
    camera: Option<&'a Camera>,
    options: &'a BlueprintOpts,
    size: V2,
    grid_step: f64,
    datum_z: f64,
    palette: Palette,
}

struct PickStats {
    count: usize,
    residual_count: usize,
    sum_squared_px: f64,
}

struct Summary {
    circles: usize,
    occluded: usize,
    picks: PickStats,
}

impl<'a> Drawing<'a> {
    fn resolve(
        sc: &'a Scene,
        scene_path: &'a str,
        view_name: Option<&'a str>,
        solved: Option<&'a Value>,
        opts: &'a BlueprintOpts,
    ) -> crate::error::Result<Self> {
        let view = match view_name {
            Some(v) => v,
            None => sc.views.keys().next().map(|s| s.as_str()).ok_or("scene has no views")?,
        };
        let vs = sc.views.get(view).ok_or_else(|| format!("no view \"{view}\""))?;
        let cam_opt = sc.state.as_ref().and_then(|st| st.cameras.get(view));
        let [fw, fh] = resolve_view_size(vs, scene_path, view, cam_opt)?;
        let pal = palette(opts.theme);
        let step = opts
            .grid_step_px
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or_else(|| nice_grid_step(fw.max(fh)));
        let dz = datum_z(sc);

        Ok(Self {
            scene: sc,
            scene_path,
            view,
            spec: vs,
            solved,
            camera: cam_opt,
            options: opts,
            size: [fw, fh],
            grid_step: step,
            datum_z: dz,
            palette: pal,
        })
    }

    fn render(&self) -> String {
        let mut out = String::with_capacity(16384);
        self.header(&mut out);
        self.backdrop(&mut out);
        self.grid(&mut out);
        self.horizon(&mut out);
        let circles = self.circles(&mut out);
        self.shadows(&mut out);
        self.measures(&mut out);
        let occluded = self.occluded(&mut out);
        let picks = self.picks(&mut out);
        self.hud(&mut out, Summary { circles, occluded, picks });
        out.push_str("</svg>\n");
        out
    }
}
pub fn render_svg(
    sc: &Scene,
    scene_path: &str,
    view_name: Option<&str>,
    solved: Option<&Value>,
    opts: &BlueprintOpts,
) -> crate::error::Result<String> {
    Ok(Drawing::resolve(sc, scene_path, view_name, solved, opts)?.render())
}
pub fn write_svg(
    sc: &Scene,
    scene_path: &str,
    view_name: Option<&str>,
    out_path: &str,
    solved: Option<&Value>,
    opts: &BlueprintOpts,
) -> crate::error::Result<Value> {
    let drawing = Drawing::resolve(sc, scene_path, view_name, solved, opts)?;
    let view = drawing.view;
    let [fw, fh] = drawing.size;
    let svg = drawing.render();
    if let Some(dir) = Path::new(out_path).parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| crate::Error::io(dir, e))?;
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
