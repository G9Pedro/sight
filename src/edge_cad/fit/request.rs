//! The `edge-cad` request that fits a contract shape.
use super::crop::{CropRect, VideoCrops};
use super::models::{apply_hold, model_for, Hold, ModelOptions, ShapeModel};
use super::probe::margin;
use super::solver::{arc_of, pose_sigma, search_range, solve, validate_params, EdgeOptions};
use super::{
    Camera, EdgeModel, EdgeSolution, EdgeView, Encoding, Lens, Luma, Mask, Projector, Shape, Status,
};
use crate::error::Result;
use crate::geom::{V2, V3};
use crate::json::{Encode, Map, Value};
use crate::scheduler::ParallelSlice;
use std::collections::HashSet;
use std::path::PathBuf;

/// Views kept when a request offers more and sets no `maxViews`.
const DEFAULT_MAX_VIEWS: usize = 24;

pub struct Request {
    shape: Shape,
    params: Map<String, Hold>,
    model: ModelOptions,
    lenses: Vec<Lens>,
    views: Vec<ViewSpec>,
    video: Option<VideoSpec>,
    encoding: Encoding,
    masks: Vec<Mask>,
    max_views: Option<usize>,
    options: EdgeOptions,
}
crate::json::record!(strict Request {
    shape: "shape" field always,
    params: "params" optional always,
    model: "model" optional always,
    lenses: "lenses" optional always,
    views: "views" field always,
    video: "video" optional some,
    encoding: "encoding" optional always,
    masks: "masks" optional always,
    max_views: "maxViews" optional some,
    options: "options" optional always,
});

/// Accepts a contract `FootageFile`.
struct VideoSpec {
    path: PathBuf,
    offset_s: f64,
}
crate::json::record!(read VideoSpec {
    path: "path" field always,
    offset_s: "offsetS" optional always,
});

struct ViewSpec {
    id: Option<String>,
    camera: Camera,
    lens: Option<Lens>,
    image: Option<String>,
    origin: Option<V2>,
    scale: Option<f64>,
    crop: Option<CropRect>,
    masks: Vec<Mask>,
}
crate::json::record!(strict ViewSpec {
    id: "id" optional some,
    camera: "camera" field always,
    lens: "lens" optional some,
    image: "image" optional some,
    origin: "origin" optional some,
    scale: "scale" optional some,
    crop: "crop" optional some,
    masks: "masks" optional always,
});

struct Planned<'r> {
    spec: &'r ViewSpec,
    id: String,
    lens: &'r Lens,
    masks: Vec<Mask>,
    /// Crop of the full frame, or `None` for an image that is already cropped.
    crop: Option<CropRect>,
}

impl Request {
    fn model(&self) -> Result<Box<dyn ShapeModel>> {
        let mut model = model_for(&self.shape, &self.model)?;
        for (name, hold) in self.params.iter() {
            apply_hold(model.as_mut(), name, hold)?;
        }
        validate_params(model.params())?;
        Ok(model)
    }

    fn lens_of<'r>(&'r self, v: &'r ViewSpec) -> Result<&'r Lens> {
        let lens = match &v.lens {
            Some(l) => l,
            None => self
                .lenses
                .iter()
                .find(|l| l.id == v.camera.lens)
                .ok_or_else(|| format!("camera {}: unknown lens `{}`", v.camera.frame, v.camera.lens))?,
        };
        lens.validate()?;
        Ok(lens)
    }

    /// Pixels kept around the target so that the widest search stays inside the crop.
    fn crop_margin(&self, model: &dyn EdgeModel, v: &ViewSpec, lens: &Lens, center: &V3, scale: f64) -> f64 {
        let unit = 1.0 / scale;
        let search = search_range(model.params(), &self.options, v.camera.gsd(lens, center), unit);
        let pose = pose_sigma(&v.camera, lens, center, &self.options);
        let widest = search.max((40.0 * unit).min(3.0 * pose + 6.0 * unit));
        (margin(widest * scale) + 4.0) * unit
    }

    fn plan(&self, model: &dyn EdgeModel) -> Result<Vec<Planned<'_>>> {
        let (center, radius) = self.shape.bounds();
        let mut ids = HashSet::new();
        let mut out = Vec::new();
        for v in &self.views {
            v.camera.validate()?;
            let id = v.id.clone().unwrap_or_else(|| v.camera.frame.clone());
            if !ids.insert(id.clone()) {
                return Err(format!("duplicate view id {id}").into());
            }
            let lens = self.lens_of(v)?;
            let scale = v.scale.unwrap_or(1.0);
            if !(scale > 0.0 && scale.is_finite()) {
                return Err(format!("view {id}: scale must be positive").into());
            }
            if v.image.is_none() {
                if self.video.is_none() {
                    return Err(format!("view {id} needs an image or a top-level video").into());
                }
                if v.origin.is_some() || v.scale.is_some() {
                    return Err(format!("view {id}: origin and scale apply to images only").into());
                }
            } else if v.origin.is_some() && v.crop.is_some() {
                return Err(
                    format!("view {id}: give origin for a cropped image or crop for a full frame").into()
                );
            }
            let mut masks = self.masks.clone();
            masks.extend_from_slice(&v.masks);
            let crop = if v.origin.is_some() {
                None
            } else if v.crop.is_some() {
                v.crop
            } else {
                let proj = Projector::new(&v.camera, lens);
                let pad = self.crop_margin(model, v, lens, &center, scale);
                match CropRect::around(&proj, &center, radius, pad) {
                    Some(c) if proj.depth(&center) > 1e-6 => Some(c),
                    _ => continue,
                }
            };
            out.push(Planned { spec: v, id, lens, masks, crop });
        }
        let limit = self.max_views.unwrap_or(DEFAULT_MAX_VIEWS);
        if limit < 2 {
            return Err("maxViews must be at least 2".into());
        }
        Ok(spread(out, &center, limit))
    }

    fn load_image(&self, p: &Planned) -> Result<Luma> {
        let v = p.spec;
        let img = crate::image::load(v.image.as_deref().unwrap_or_default())?;
        let scale = v.scale.unwrap_or(1.0);
        let Some(c) = p.crop else {
            return Luma::from_rgb(
                &img,
                [0, 0, img.w, img.h],
                v.origin.unwrap_or_default(),
                scale,
                self.encoding,
                &p.masks,
            );
        };
        let expect = |n: usize| (n as f64 * scale).round();
        if (img.w as f64 - expect(p.lens.width)).abs() > 1.0
            || (img.h as f64 - expect(p.lens.height)).abs() > 1.0
        {
            return Err(format!(
                "image is {}x{} but its lens is {}x{}; give origin for a cropped image",
                img.w, img.h, p.lens.width, p.lens.height
            )
            .into());
        }
        let cell = |a: usize, n: usize| ((a as f64 * scale).round() as usize).min(n);
        let (x0, y0) = (cell(c.x, img.w), cell(c.y, img.h));
        let (x1, y1) = (cell(c.x.saturating_add(c.width), img.w), cell(c.y.saturating_add(c.height), img.h));
        Luma::from_rgb(&img, [x0, y0, x1 - x0, y1 - y0], [0.0; 2], scale, self.encoding, &p.masks)
    }

    fn load(&self, plan: &[Planned]) -> Result<Vec<EdgeView>> {
        let stills: Vec<Result<Option<Luma>>> = plan
            .par_iter()
            .map(|p| match p.spec.image {
                Some(_) => self.load_image(p).map(Some).map_err(|e| e.context(format!("view {}", p.id))),
                None => Ok(None),
            })
            .collect();
        let mut images = stills.into_iter().collect::<Result<Vec<_>>>()?;
        if let Some(video) = self.video.as_ref().filter(|_| images.iter().any(Option::is_none)) {
            let mut reader = VideoCrops::open(&video.path, video.offset_s)?;
            let mut order = Vec::new();
            for (i, p) in plan.iter().enumerate() {
                if images[i].is_none() {
                    let f =
                        reader.frame_at(p.spec.camera.at).map_err(|e| e.context(format!("view {}", p.id)))?;
                    order.push((f, i));
                }
            }
            // In presentation order the decoder reuses its references.
            order.sort_unstable();
            for (f, i) in order {
                let p = &plan[i];
                if let Some(c) = p.crop {
                    let img = reader.read(f, [p.lens.width, p.lens.height], c, self.encoding, &p.masks);
                    images[i] = Some(img.map_err(|e| e.context(format!("view {}", p.id)))?);
                }
            }
        }
        Ok(plan
            .iter()
            .zip(images)
            .filter_map(|(p, image)| {
                Some(EdgeView {
                    id: p.id.clone(),
                    camera: p.spec.camera.clone(),
                    lens: p.lens.clone(),
                    image: image?,
                })
            })
            .collect())
    }

    pub fn run(self) -> Result<Value> {
        self.options.validate()?;
        let model = self.model()?;
        let views = self.load(&self.plan(model.as_ref())?)?;
        let solution = solve(model.as_ref(), &views, &self.options)?;
        Ok(describe(solution, model.as_ref(), &views))
    }
}

/// Keeps `limit` views evenly spaced along the arc, in their original order.
fn spread<'r>(items: Vec<Planned<'r>>, center: &V3, limit: usize) -> Vec<Planned<'r>> {
    if items.len() <= limit {
        return items;
    }
    let eyes: Vec<V3> = items.iter().map(|p| p.spec.camera.center).collect();
    let (order, arc) = arc_of(&eyes, center);
    let az = |i: usize| (eyes[i][1] - center[1]).atan2(eyes[i][0] - center[0]);
    let mut along = vec![0.0; order.len()];
    for k in 1..order.len() {
        along[k] = along[k - 1] + (az(order[k]) - az(order[k - 1])).rem_euclid(std::f64::consts::TAU);
    }
    // Overhead or coincident views have no useful azimuth; spread them in order.
    if along[order.len() - 1] < 0.02 || arc <= 0.0 {
        along = (0..order.len()).map(|k| k as f64).collect();
    }
    // On a closed loop the last view stops one spacing short of the first.
    let span = if arc >= 360.0 {
        std::f64::consts::TAU * (limit - 1) as f64 / limit as f64
    } else {
        along[order.len() - 1]
    };
    let mut keep = vec![false; items.len()];
    let mut next = 0;
    for j in 0..limit {
        let target = span * j as f64 / (limit - 1) as f64;
        let last = order.len() - (limit - j);
        let mut k = next;
        while k < last && (along[k + 1] - target).abs() <= (along[k] - target).abs() {
            k += 1;
        }
        keep[order[k]] = true;
        next = k + 1;
    }
    items.into_iter().zip(keep).filter_map(|(p, k)| k.then_some(p)).collect()
}

/// The `EdgeSolution` fields, followed by what a caller outside the process
/// needs to read them: parameter names, the fitted shape and the crops used.
fn describe(solution: EdgeSolution, model: &dyn ShapeModel, views: &[EdgeView]) -> Value {
    let mut out = solution.encode();
    out["names"] = model.params().iter().map(|p| p.name.as_str()).collect::<Vec<_>>().encode();
    if solution.status != Status::Failed {
        out["shape"] = model.shape_at(&solution.values).encode();
    }
    let crops: Map<String, Value> = views
        .iter()
        .map(|v| {
            let ([x, y], [width, height]) = (v.image.origin(), v.image.size());
            (v.id.clone(), crate::json!({"x": x, "y": y, "width": width, "height": height}))
        })
        .collect();
    out["crops"] = Value::Object(crops);
    out
}
