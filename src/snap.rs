//! Feature-local refinements and the scene's automatic snapping pass.
mod command;
mod corners;
mod intersection;
mod patch;
mod rim;

use crate::edge_pair::{edge_pair_from_bar, EdgePairFit, EdgePolarity};
use crate::image::{load as load_img, Img};
use crate::json::{json, Value};
use crate::scene::Scene;
use crate::scheduler::prelude::*;
pub use command::run;
pub use corners::snap_point;
pub use intersection::snap_edge_intersect;
pub use rim::{snap_rim, SnappedRim};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapMode {
    Off,
    Corner,
    Edge,
    Rim,
    EdgePair,
}

impl SnapMode {
    pub fn parse(s: &str) -> crate::error::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" => Ok(SnapMode::Off),
            "corner" | "auto" | "on" | "true" => Ok(SnapMode::Corner),
            "edge" | "edge-intersect" | "edge_intersect" => Ok(SnapMode::Edge),
            "rim" | "circle" => Ok(SnapMode::Rim),
            "edge-pair" | "edge_pair" | "edgepair" | "pair" | "cylinder" => Ok(SnapMode::EdgePair),
            _ => Err(crate::Error::InvalidInput(format!(
                "unknown snap mode \"{s}\": use off, corner, edge, rim, or edge-pair"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            SnapMode::Off => "off",
            SnapMode::Corner => "corner",
            SnapMode::Edge => "edge",
            SnapMode::Rim => "rim",
            SnapMode::EdgePair => "edge-pair",
        }
    }
}

pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

impl Gray {
    pub fn of(img: &Img, x0: usize, y0: usize, w: usize, h: usize) -> Gray {
        let mut v = Vec::with_capacity(w * h);
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                let c = img.get(x, y);
                v.push(0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32);
            }
        }
        Gray { w, h, v }
    }

    pub fn sample(&self, x: f64, y: f64) -> f64 {
        let x = x.clamp(0.0, (self.w - 1) as f64);
        let y = y.clamp(0.0, (self.h - 1) as f64);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        let a = self.v[y0 * self.w + x0] as f64 * (1.0 - fx) + self.v[y0 * self.w + x1] as f64 * fx;
        let b = self.v[y1 * self.w + x0] as f64 * (1.0 - fx) + self.v[y1 * self.w + x1] as f64 * fx;
        a * (1.0 - fy) + b * fy
    }
}

fn gauss_blur(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as isize;
    let k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp() as f32).collect();
    let s: f32 = k.iter().sum();
    let k: Vec<f32> = k.iter().map(|x| x / s).collect();
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0f32;
            for (j, kv) in k.iter().enumerate() {
                let xx = (x as isize + j as isize - r).clamp(0, w as isize - 1) as usize;
                a += kv * src[y * w + xx];
            }
            tmp[y * w + x] = a;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0f32;
            for (j, kv) in k.iter().enumerate() {
                let yy = (y as isize + j as isize - r).clamp(0, h as isize - 1) as usize;
                a += kv * tmp[yy * w + x];
            }
            out[y * w + x] = a;
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct Snapped {
    pub from: [f64; 2],
    pub to: [f64; 2],
    pub moved: f64,
    pub sharpness: f64,
    pub sigma_px: f64,
    pub corner: bool,
    pub kind: String,
    pub alternatives: Vec<([f64; 2], f64)>,
    pub warning: Option<String>,
}

struct Fields {
    w: usize,
    h: usize,
    gx: Gray,
    gy: Gray,
    mag: Vec<f32>,
    resp: Vec<f32>,
}

fn fields(g: &Gray) -> Fields {
    let (w, h) = (g.w, g.h);
    let b = gauss_blur(&g.v, w, h, 0.8);
    let mut gx = vec![0f32; w * h];
    let mut gy = vec![0f32; w * h];
    let mut mag = vec![0f32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let dx = (3.0 * (b[i + 1 - w] - b[i - 1 - w])
                + 10.0 * (b[i + 1] - b[i - 1])
                + 3.0 * (b[i + 1 + w] - b[i - 1 + w]))
                / 32.0;
            let dy = (3.0 * (b[i + w - 1] - b[i - w - 1])
                + 10.0 * (b[i + w] - b[i - w])
                + 3.0 * (b[i + w + 1] - b[i - w + 1]))
                / 32.0;
            gx[i] = dx;
            gy[i] = dy;
            mag[i] = dx.hypot(dy);
        }
    }
    let xx: Vec<f32> = gx.iter().map(|a| a * a).collect();
    let yy: Vec<f32> = gy.iter().map(|a| a * a).collect();
    let xy: Vec<f32> = gx.iter().zip(&gy).map(|(a, b)| a * b).collect();
    let (sxx, syy, sxy) =
        (gauss_blur(&xx, w, h, 1.2), gauss_blur(&yy, w, h, 1.2), gauss_blur(&xy, w, h, 1.2));
    let resp = (0..w * h)
        .map(|i| {
            let det = sxx[i] * syy[i] - sxy[i] * sxy[i];
            let tr = sxx[i] + syy[i];
            det - 0.045 * tr * tr
        })
        .collect();
    Fields { w, h, gx: Gray { w, h, v: gx }, gy: Gray { w, h, v: gy }, mag, resp }
}

impl Snapped {
    fn missed(from: [f64; 2], warning: String) -> Self {
        Self {
            from,
            to: from,
            moved: 0.0,
            sharpness: 0.0,
            sigma_px: f64::NAN,
            corner: false,
            kind: "none".into(),
            alternatives: vec![],
            warning: Some(warning),
        }
    }
}
pub fn snap_with_mode(img: &Img, from: [f64; 2], radius: f64, mode: SnapMode) -> Snapped {
    match mode {
        SnapMode::Off => Snapped {
            from,
            to: from,
            moved: 0.0,
            sharpness: 1.0,
            sigma_px: f64::NAN,
            corner: false,
            kind: "off".into(),
            alternatives: vec![],
            warning: None,
        },
        SnapMode::Corner => snap_point(img, from, radius),
        SnapMode::Edge => snap_edge_intersect(img, from, radius),
        SnapMode::Rim => Snapped {
            from,
            to: from,
            moved: 0.0,
            sharpness: 0.0,
            sigma_px: f64::NAN,
            corner: false,
            kind: "rim".into(),
            alternatives: vec![],
            warning: Some("rim snapping requires at least 5 points; use snap_rim".into()),
        },
        SnapMode::EdgePair => Snapped {
            from,
            to: from,
            moved: 0.0,
            sharpness: 0.0,
            sigma_px: f64::NAN,
            corner: false,
            kind: "edge-pair".into(),
            alternatives: vec![],
            warning: Some("edge-pair snapping requires two opposing picks; use snap_edge_pair".into()),
        },
    }
}

pub fn snap_edge_pair(
    img: &Img,
    p0: [f64; 2],
    p1: [f64; 2],
    along_px: f64,
    search_px: f64,
    polarity: EdgePolarity,
) -> crate::error::Result<EdgePairFit> {
    edge_pair_from_bar(img, p0, p1, along_px, search_px, polarity)
}

pub fn auto_with_mode(sc: &Scene, scene_path: &str, mode: SnapMode) -> (Scene, Option<Value>) {
    let mut out = sc.clone();
    if mode == SnapMode::Off || sc.snap == Some(false) {
        return (out, None);
    }
    let mut moves = vec![];
    let mut tried = 0;
    for v in sc.views.keys() {
        let Ok(f) = crate::look::frame_path(sc, scene_path, v) else { continue };
        let Ok(img) = load_img(&f) else { continue };
        let picks: Vec<(String, [f64; 2])> = sc
            .points
            .iter()
            .filter(|(_, e)| e.get("snap").and_then(|x| x.as_bool()) != Some(false))
            .filter(|(_, e)| e.get(v).is_some_and(Value::is_array))
            .filter_map(|(n, _)| sc.point_pixel(n, v).map(|q| (n.clone(), q)))
            .collect();
        let snaps: Vec<Snapped> =
            picks.par_iter().map(|(_, q)| snap_with_mode(&img, *q, 6.0, mode)).collect();
        for ((n, _), s) in picks.iter().zip(&snaps) {
            tried += 1;
            if s.corner && s.warning.is_none() {
                if let Some(e) = out.points.get_mut(n) {
                    e.insert(v.clone(), json!([s.to[0], s.to[1]]));
                    moves.push(s.moved);
                }
            }
        }
    }
    if tried == 0 {
        return (out, None);
    }
    moves.sort_by(|a, b| a.total_cmp(b));
    let median = moves.get(moves.len() / 2).copied().unwrap_or(0.0);
    (
        out,
        Some(
            json!({ "picks": moves.len(), "of": tried, "medianMovePx": (median * 100.0).round() / 100.0, "read": "picks moved to the nearest corner in the frame for the solve; the scene keeps them as picked. \"snap\": false on a point, or on the scene, solves them as picked" }),
        ),
    )
}

pub fn auto(sc: &Scene, scene_path: &str) -> (Scene, Option<Value>) {
    auto_with_mode(sc, scene_path, SnapMode::Corner)
}
