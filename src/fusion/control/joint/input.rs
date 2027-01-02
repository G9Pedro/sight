//! What the joint solve reads beyond the cameras and control: tracks, lens verdicts and options.
use super::super::input::read_json;
use super::super::read::Fields;
use super::super::{CameraModel, Lens};
use crate::error::{Error, Result};
use crate::geom::{V2, V3};
use crate::graph::{parse_terms, LENS_TERMS};
use crate::json::Value;
use std::collections::HashMap;
use std::path::{Component, Path};

#[derive(Clone, Debug, PartialEq)]
pub struct Tie {
    pub id: String,
    pub at: V3,
    /// Camera index, pixel and stated sigma.
    pub seen: Vec<(usize, V2, Option<f64>)>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Verdict {
    pub model: String,
    pub verdict: String,
    pub focal_sigma: Option<f64>,
}

/// A camera solve with the tracks behind it.
#[derive(Clone, Debug)]
pub struct TiedModel {
    pub cameras: CameraModel,
    pub lenses: Vec<(String, Lens)>,
    /// Lens of each camera.
    pub lens_of: Vec<usize>,
    pub verdicts: Vec<Option<Verdict>>,
    pub ties: Vec<Tie>,
}

impl TiedModel {
    /// Reads a `model.json`, or a camera solve whose `tracks` names a file beside it.
    pub fn load(path: &Path) -> Result<(TiedModel, Value)> {
        let raw = read_json(path)?;
        let model =
            TiedModel::parse(&raw, path.parent()).map_err(|e| e.context(path.display().to_string()))?;
        Ok((model, raw))
    }

    pub fn parse(raw: &Value, dir: Option<&Path>) -> Result<TiedModel> {
        let cameras = CameraModel::parse(raw)?;
        let f = Fields::new(raw, "model")?;
        let mut ids: Vec<String> = vec![];
        let mut lenses = vec![];
        let mut lens_of = vec![];
        for (c, v) in f.list("cameras")?.iter().zip(&cameras.views) {
            let id = c["lens"].as_str().unwrap_or_default();
            let k = match ids.iter().position(|i| i == id) {
                Some(k) => k,
                None => {
                    ids.push(id.into());
                    lenses.push((id.to_string(), v.lens));
                    ids.len() - 1
                }
            };
            lens_of.push(k);
        }
        let mut verdicts = vec![None; ids.len()];
        for c in f.list("calibration")? {
            let c = Fields::new(c, "model.calibration")?;
            let id: String = c.or("lens", String::new())?;
            if let Some(k) = ids.iter().position(|i| *i == id) {
                verdicts[k] = Some(Verdict {
                    model: c.or("model", String::new())?,
                    verdict: c.or("verdict", String::new())?,
                    focal_sigma: c.positive_opt("focalSigmaRel")?,
                });
            }
        }
        let frames: HashMap<&str, usize> =
            cameras.views.iter().enumerate().map(|(i, v)| (v.frame.as_str(), i)).collect();
        let loaded;
        let list = match f.get("tracks") {
            Some(Value::String(name)) => {
                let rel = Path::new(name);
                if !rel.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir)) {
                    return Err(f.error("`tracks` must be a relative path inside the model's directory"));
                }
                loaded = read_json(&dir.unwrap_or(Path::new("")).join(rel))?;
                loaded
                    .as_array()
                    .map(Vec::as_slice)
                    .ok_or_else(|| f.error("`tracks` file must hold a list"))?
            }
            Some(_) => f.list("tracks")?,
            None => &[],
        };
        let mut ties = Vec::with_capacity(list.len());
        for (i, t) in list.iter().enumerate() {
            let t = Fields::new(t, format!("model.tracks[{i}]"))?;
            let mut seen: Vec<(usize, V2, Option<f64>)> = vec![];
            for s in t.list("seen")? {
                let s = Fields::new(s, "model.tracks.seen")?;
                let frame = s.need("frame")?.as_str().unwrap_or_default();
                let Some(&cam) = frames.get(frame) else { continue };
                if seen.iter().all(|o| o.0 != cam) {
                    seen.push((cam, s.vec("px")?, s.positive_opt("sigmaPx")?));
                }
            }
            if seen.len() >= 2 {
                ties.push(Tie { id: t.or("id", format!("{i}"))?, at: t.vec("at")?, seen });
            }
        }
        if ties.is_empty() {
            return Err(Error::InvalidInput(
                "model: the joint solve needs `tracks` seen by at least two cameras".into(),
            ));
        }
        Ok(TiedModel { cameras, lenses, lens_of, verdicts, ties })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct JointOptions {
    /// Lens terms to adjust in every lens, overriding what the model says.
    pub lens: Option<[bool; LENS_TERMS]>,
    /// Sigma (h, v) of an offset shared by every point and plane citing a source.
    pub shared: Vec<(String, [f64; 2])>,
    /// Whether to refit without each group.
    pub holdout: bool,
}

impl Default for JointOptions {
    fn default() -> Self {
        JointOptions { lens: None, shared: vec![], holdout: true }
    }
}

impl JointOptions {
    /// Reads the `joint` section of a control document.
    pub fn parse(control: &Value) -> Result<JointOptions> {
        let mut o = JointOptions::default();
        let Some(v) = control.get("joint").filter(|v| !v.is_null()) else { return Ok(o) };
        let f = Fields::strict(v, "control.joint", &[&["lens", "sharedSigmaM", "holdout"]])?;
        if let Some(model) = f.opt::<String>("lens")? {
            o.lens = Some(parse_terms(&model).ok_or_else(|| {
                f.error(&format!("unknown lens model `{model}`; use `fixed` or terms such as `f+k1`"))
            })?);
        }
        o.holdout = f.or("holdout", true)?;
        if let Some(shared) = f.get("sharedSigmaM") {
            let map =
                shared.as_object().ok_or_else(|| f.error("`sharedSigmaM` must map sources to sigmas"))?;
            let all = Fields::new(shared, f.path("sharedSigmaM"))?;
            for (source, s) in map.iter() {
                let sigma = if s.is_object() {
                    let s = Fields::strict(s, all.path(source), &[&["h", "v"]])?;
                    [s.positive("h")?, s.positive("v")?]
                } else {
                    [all.positive(source)?; 2]
                };
                o.shared.push((source.clone(), sigma));
            }
        }
        Ok(o)
    }
}
