//! Render options and CLI validation.

use super::R;
use crate::json::IndexMap;
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMode {
    Shaded,
    Rgb,
    Height,
    Normal,
    Cad,
}

impl ColorMode {
    pub fn parse(s: &str) -> R<Self> {
        match s.to_lowercase().as_str() {
            "shaded" | "lit" => Ok(Self::Shaded),
            "rgb" | "color" => Ok(Self::Rgb),
            "height" | "elevation" | "z" => Ok(Self::Height),
            "normal" | "normals" => Ok(Self::Normal),
            "cad" => Ok(Self::Cad),
            _ => Err(crate::Error::InvalidInput(format!(
                "--color \"{s}\": use shaded, rgb, height, normal, or cad"
            ))),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Shaded => "shaded",
            Self::Rgb => "rgb",
            Self::Height => "height",
            Self::Normal => "normal",
            Self::Cad => "cad",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewLayout {
    Sheet,
    Modes,
    Hero,
    Top,
    Front,
    Side,
    Turntable,
}

impl ViewLayout {
    pub fn parse(s: &str) -> R<Self> {
        match s.to_lowercase().as_str() {
            "sheet" | "quad" | "contact" => Ok(Self::Sheet),
            "modes" | "diagnostic" | "diag" => Ok(Self::Modes),
            "hero" | "persp" | "perspective" => Ok(Self::Hero),
            "top" | "plan" => Ok(Self::Top),
            "front" => Ok(Self::Front),
            "side" | "right" => Ok(Self::Side),
            "turntable" | "orbit" => Ok(Self::Turntable),
            _ => Err(crate::Error::InvalidInput(format!(
                "--views \"{s}\": use sheet, modes, hero, top, front, side, or turntable"
            ))),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sheet => "sheet",
            Self::Modes => "modes",
            Self::Hero => "hero",
            Self::Top => "top",
            Self::Front => "front",
            Self::Side => "side",
            Self::Turntable => "turntable",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RenderArgs {
    pub input: PathBuf,
    pub out: PathBuf,
    pub layout: ViewLayout,
    pub color: ColorMode,
    pub width: usize,
    pub height: usize,
    pub az_deg: f64,
    pub el_deg: f64,
    pub zoom: f64,
    pub splat: Option<i32>,
    pub show_cameras: bool,
    pub show_cad: bool,
    pub show_grid: bool,
    pub frames: usize,
    pub title: Option<String>,
}

pub fn parse_args(pos: &[String], flags: &IndexMap<String, Option<String>>) -> R<RenderArgs> {
    let input = pos
        .get(1)
        .map(PathBuf::from)
        .or_else(|| flags.get("input").and_then(|v| v.as_deref()).map(PathBuf::from))
        .ok_or("sight render: give <cloud.ply | auto-dir> --out <png | dir>")?;
    let layout = match flags.get("views").and_then(|v| v.as_deref()) {
        Some(s) => ViewLayout::parse(s)?,
        None => ViewLayout::Sheet,
    };
    let out = match flags.get("out").and_then(|v| v.as_deref()) {
        Some(s) => PathBuf::from(s),
        None => {
            if layout == ViewLayout::Turntable {
                if input.is_dir() {
                    input.join("turntable")
                } else {
                    PathBuf::from("turntable")
                }
            } else if input.is_dir() {
                input.join(format!("render-{}.png", layout.as_str()))
            } else {
                let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("cloud");
                input.with_file_name(format!("{stem}-{}.png", layout.as_str()))
            }
        }
    };
    let color = match flags.get("color").and_then(|v| v.as_deref()) {
        Some(s) => ColorMode::parse(s)?,
        None => ColorMode::Shaded,
    };
    let num = |k: &str, d: f64| -> R<f64> {
        match flags.get(k).and_then(|v| v.as_deref()) {
            Some(s) => Ok(s
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or_else(|| format!("--{k} \"{s}\" is not a number"))?),
            None => Ok(d),
        }
    };
    let (def_w, def_h) = match layout {
        ViewLayout::Sheet => (1600, 1040),
        ViewLayout::Modes => (1600, 960),
        ViewLayout::Turntable => (960, 720),
        _ => (1280, 840),
    };
    let width = (num("width", def_w as f64)? as usize).clamp(320, 4096);
    let height = (num("height", def_h as f64)? as usize).clamp(240, 4096);
    let az_deg = num("az", 38.0)?;
    let el_deg = num("el", 26.0)?;
    let zoom = num("zoom", 1.0)?.clamp(0.25, 8.0);
    let splat = match flags.get("splat").and_then(|v| v.as_deref()) {
        Some(s) => {
            Some((s.parse::<i32>().map_err(|_| format!("--splat \"{s}\" is not an integer"))?).clamp(0, 6))
        }
        None => None,
    };
    let frames = (num("frames", 8.0)? as usize).clamp(2, 36);
    let show_cameras = !flags.contains_key("no-cameras");
    let show_cad = !flags.contains_key("no-cad");
    let show_grid = !flags.contains_key("no-grid");
    let title = flags.get("title").and_then(|v| v.as_deref()).map(String::from);
    Ok(RenderArgs {
        input,
        out,
        layout,
        color,
        width,
        height,
        az_deg,
        el_deg,
        zoom,
        splat,
        show_cameras,
        show_cad,
        show_grid,
        frames,
        title,
    })
}
