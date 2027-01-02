//! `sight register --joint` and the JSON form of its result.
use super::super::apply::write;
use super::super::input::read_json;
use super::super::math::quat_of;
use super::super::observe::{locate, Fix, Index};
use super::super::{CameraModel, Control, Lens, Pick, Settings};
use super::{register_joint, Joint, JointOptions, LensReport, Summary, TiedModel};
use crate::error::Result;
use crate::geom::{tr3, V3};
use crate::json::{json, IndexMap, Value};
use std::collections::HashMap;
use std::path::Path;

fn lens(l: &LensReport) -> Value {
    let mut v = json!({ "lens": l.lens, "model": l.model, "focalChangeRel": l.focal_change });
    if let Some(s) = l.focal_sigma {
        v["focalSigmaRel"] = json!(s);
    }
    v["terms"] = Value::Array(
        l.terms.iter().map(|&(t, c, s)| json!({ "term": t, "change": c, "sigma": s })).collect(),
    );
    v
}

impl Summary {
    pub fn json(&self) -> Value {
        let mut v = json!({
            "converged": self.outcome.converged,
            "iterations": self.outcome.iterations,
            "initialCost": self.outcome.initial,
            "cost": self.outcome.cost,
            "tracks": self.tracks,
            "reprojPx": self.reproj_px,
            "trackScale": self.track_scale,
            "clusterScale": self.cluster_scale,
            "bendM": self.bend_m,
        });
        if let Some(r) = self.relative_m {
            v["relativeSigmaM"] = json!(r);
        }
        if let Some((rigid, joint)) = self.held_out {
            v["heldOutM"] = json!({ "rigid": rigid, "joint": joint });
        }
        v["lenses"] = Value::Array(self.lenses.iter().map(lens).collect());
        if !self.shared.is_empty() {
            v["shared"] =
                Value::Array(self.shared.iter().map(|(s, o)| json!({ "source": s, "offsetM": o })).collect());
        }
        v
    }
}

fn put_lens(v: &mut Value, l: &Lens) {
    for (k, x) in [("fx", l.fx), ("fy", l.fy), ("cx", l.cx), ("cy", l.cy)] {
        v[k] = json!(x);
    }
    for (k, x) in [("k1", l.k[0]), ("k2", l.k[1]), ("p1", l.p[0]), ("p2", l.p[1])] {
        if x != 0. || v.get(k).is_some() {
            v[k] = json!(x);
        }
    }
}

fn drop_key(v: &mut Value, k: &str) {
    if let Some(o) = v.as_object_mut() {
        o.shift_remove(k);
    }
}

impl Joint {
    /// The registration record with adjusted lenses and cameras, shaped after the input `raw`.
    pub fn json(&self, model: &TiedModel, raw: &Value) -> Value {
        let mut v = self.registration.json();
        v["refined"] = json!(true);
        let mut rigid = self.rigid.json();
        drop_key(&mut rigid, "ok");
        v["joint"] = self.summary.json();
        v["joint"]["rigid"] = rigid;

        let by_lens: HashMap<&str, &Lens> = model
            .lens_of
            .iter()
            .zip(&self.cameras.views)
            .map(|(&l, view)| (model.lenses[l].0.as_str(), &view.lens))
            .collect();
        let mut lenses = raw["lenses"].clone();
        for l in lenses.as_array_mut().into_iter().flatten() {
            if let Some(now) = l["id"].as_str().and_then(|id| by_lens.get(id)) {
                put_lens(l, now);
            }
        }
        v["lenses"] = lenses;
        let scale = raw["solvedScale"].as_f64().filter(|s| *s > 0.).unwrap_or(1.);
        let input = raw["cameras"].as_array().into_iter().flatten();
        v["cameras"] = Value::Array(
            input
                .zip(&self.cameras.views)
                .enumerate()
                .map(|(i, (c, view))| {
                    let mut c = c.clone();
                    c["center"] = json!(view.center);
                    c["quat"] = json!(quat_of(&tr3(&view.r_w2c)));
                    drop_key(&mut c, "poseSigmaPx");
                    match self.reproj[i] {
                        Some(e) => c["reprojPx"] = json!(e / scale),
                        None => drop_key(&mut c, "reprojPx"),
                    }
                    match &self.camera_cov[i] {
                        Some(m) => c["cov"] = json!(m),
                        None => drop_key(&mut c, "cov"),
                    }
                    c
                })
                .collect(),
        );
        v
    }

    /// Adjusted tracks in the site frame.
    pub fn tracks_json(&self, model: &TiedModel) -> Value {
        Value::Array(
            model
                .ties
                .iter()
                .zip(&self.ties)
                .filter_map(|(t, x)| {
                    let seen: Vec<Value> = t
                        .seen
                        .iter()
                        .map(|&(c, px, sigma)| {
                            let mut s = json!({ "frame": model.cameras.views[c].frame, "px": px });
                            if let Some(sigma) = sigma {
                                s["sigmaPx"] = json!(sigma);
                            }
                            s
                        })
                        .collect();
                    Some(json!({ "id": t.id, "at": (*x)?, "seen": seen }))
                })
                .collect(),
        )
    }
}

/// `sight register <model.json> --control <control.json> --joint [--out <file>] [--tracks <file>]`
pub fn register_joint_file(model: &str, flags: &IndexMap<String, Option<String>>) -> Result<Value> {
    let flag = |k: &str| -> Result<Option<&str>> {
        match flags.get(k) {
            None => Ok(None),
            Some(Some(v)) if !v.is_empty() => Ok(Some(v)),
            Some(_) => Err(format!("--{k} needs a file").into()),
        }
    };
    let path = Path::new(flag("control")?.ok_or("sight register: give --control <file>")?);
    let (out, tracks) = (flag("out")?, flag("tracks")?);
    let doc = read_json(path)?;
    let at = || path.display().to_string();
    let control = Control::parse(&doc).map_err(|e| e.context(at()))?;
    let options = JointOptions::parse(&doc).map_err(|e| e.context(at()))?;
    let (tied, raw) = TiedModel::load(Path::new(model))?;
    let mut v = match register_joint(&tied, &control, &options) {
        Ok(j) => {
            if let Some(file) = tracks {
                write(Path::new(file), &j.tracks_json(&tied))?;
            }
            j.json(&tied, &raw)
        }
        Err(e) => e.json(),
    };
    if let Some(c) = &tied.cameras.capture {
        v["capture"] = json!(c);
    }
    if let Some(out) = out {
        write(Path::new(out), &v)?;
    }
    Ok(v)
}

/// Triangulates points through fixed cameras, in the order given.
pub(crate) fn triangulate(model: &CameraModel, points: &[Vec<Pick>]) -> Vec<Option<V3>> {
    let index = Index::new(model, &Settings::default(), None);
    points
        .iter()
        .map(|picks| {
            let seen: Vec<_> = picks.iter().filter_map(|p| index.sight(p).ok().flatten()).collect();
            match locate(&index, &seen) {
                Fix::Located { point, .. } => Some(point.at),
                _ => None,
            }
        })
        .collect()
}
