//! Entry points: the `sight auto --control` stage and the `sight register` command.
use super::input::read_json;
use super::math::{quat_of, rot_of, Similarity};
use super::report::outcome;
use super::{register, CameraModel, Control, Mode, Registration};
use crate::auto_types::{AutoArgs, AutoControl, FrameKind, IngestedPacket, SparseModel, VisualHull};
use crate::error::{Error, Result};
use crate::geom::{mul3, mv3, tr3};
use crate::json::{json, Decode, IndexMap, Value};
use std::path::Path;

pub const REGISTRATION_FILE: &str = "registration.json";

/// Control registration inside `sight auto`, standing in for legacy fusion when control is given.
pub(crate) struct Stage {
    control: Option<Control>,
    report: Option<Value>,
    placed: Vec<AutoControl>,
}

impl Stage {
    /// Reads and validates the control document before any reconstruction work.
    pub fn load(args: &AutoArgs) -> Result<Stage> {
        let control = args.control.as_deref().map(Control::load).transpose()?;
        Ok(Stage { control, report: None, placed: vec![] })
    }

    /// Whether control should wait for the hull stage, which may recover cameras still unsolved.
    pub fn waits_for_hull(&self, packet: &IngestedPacket, model: &SparseModel) -> bool {
        self.control.is_some()
            && packet.has_masks
            && packet
                .masks
                .iter()
                .enumerate()
                .any(|(i, m)| m.is_some() && !model.poses.iter().any(|p| p.frame_idx == i && p.registered))
    }

    pub fn run(&mut self, packet: &IngestedPacket, model: &mut SparseModel) -> Result<()> {
        self.apply(packet, model, None)
    }

    /// Registers after the hull stage and carries the hull along with the model.
    pub fn run_after_hull(
        &mut self,
        packet: &IngestedPacket,
        model: &mut SparseModel,
        hull: Option<&mut VisualHull>,
    ) -> Result<()> {
        self.apply(packet, model, hull)
    }

    fn apply(
        &mut self,
        packet: &IngestedPacket,
        model: &mut SparseModel,
        hull: Option<&mut VisualHull>,
    ) -> Result<()> {
        let Some(control) = &self.control else {
            return super::super::fuse_multimodal(packet, model);
        };
        let result = register(&CameraModel::from_sparse(packet, model), control);
        self.report = Some(outcome(&result));
        let r = result.map_err(|e| Error::Geometry(format!("control not applied: {}", e.reason)))?;
        move_model(model, &r);
        if let Some(h) = hull {
            move_hull(h, &r.transform);
        }
        if !packet.scale_hints.is_empty() || !packet.footprints.is_empty() {
            model.notes.push("Packet scale hints and footprints were ignored in favor of control.".into());
        }
        self.placed = r.placed.into_iter().map(|(id, center)| AutoControl { id, center }).collect();
        Ok(())
    }

    pub fn controls(&self) -> Option<Vec<AutoControl>> {
        (!self.placed.is_empty()).then(|| self.placed.clone())
    }

    /// Adds the report to the result and writes it beside it.
    pub fn attach(self, out: &Path, result: &mut Value) -> Result<()> {
        let Some(report) = self.report else { return Ok(()) };
        if report["reliability"]["status"] == "review" {
            let why: Vec<&str> = report["reliability"]["cautions"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            let text = format!("control registration needs review: {}", why.join("; "));
            match result.get_mut("warnings").and_then(Value::as_array_mut) {
                Some(w) => w.push(json!(text)),
                None => result["warnings"] = json!([text]),
            }
        }
        write(&out.join(REGISTRATION_FILE), &report)?;
        result["control"] = report;
        Ok(())
    }
}

pub(crate) fn summarize(result: &Value, summary: &mut Value) {
    let Some(c) = result.get("control") else { return };
    let count = |k: &str| c[k].as_array().map_or(0, Vec::len);
    let mut s = json!({ "ok": c["ok"], "path": REGISTRATION_FILE, "rejected": count("rejected") });
    if c["ok"] == true {
        s["mode"] = c["mode"].clone();
        s["registration"] = c["registration"].clone();
    } else {
        s["error"] = c["reason"].clone();
        summary["ok"] = json!(false);
    }
    summary["control"] = s;
}

fn move_model(model: &mut SparseModel, r: &Registration) {
    let t = &r.transform;
    let back = tr3(&t.rot);
    for pose in &mut model.poses {
        let center = t.apply(&pose.center());
        pose.r_w2c = mul3(&pose.r_w2c, &back);
        pose.t_w2c = mv3(&pose.r_w2c, &center).map(|x| -x);
        pose.cov_center = t.covariance(&pose.cov_center);
    }
    for track in &mut model.tracks {
        track.xyz = t.apply(&track.xyz);
        track.cov = t.covariance(&track.cov);
    }
    model.frame = match r.mode {
        Mode::Absolute => FrameKind::Reference,
        Mode::Relative => FrameKind::Local,
    };
    model.notes.push(format!(
        "{} registration to control: scale {:.9} m/unit, {} item(s) used, {} rejected.",
        if r.mode == Mode::Absolute { "Absolute" } else { "Relative" },
        t.scale,
        r.residuals.iter().filter(|x| x.used).count(),
        r.rejected.len()
    ));
    model.notes.push(format!("{}{}", super::super::SCALE_SIGMA_NOTE, r.scale_sigma));
}

fn move_hull(hull: &mut VisualHull, t: &Similarity) {
    for p in &mut hull.cloud.points {
        p.xyz = t.apply(&p.xyz.map(f64::from)).map(|x| x as f32);
        p.normal = mv3(&t.rot, &p.normal.map(f64::from)).map(|x| x as f32);
        p.sigma_m *= t.scale as f32;
    }
    hull.voxel_size_m *= t.scale;
}

pub(super) fn write(path: &Path, v: &Value) -> Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| Error::io(dir, e))?;
    }
    std::fs::write(path, crate::json::to_string_pretty(v)?).map_err(|e| Error::io(path, e))
}

/// `sight register <model.json> --control <control.json> [--out <file>]`
pub fn register_file(model: &str, flags: &IndexMap<String, Option<String>>) -> Result<Value> {
    if flags.contains_key("joint") {
        return super::register_joint_file(model, flags);
    }
    if flags.contains_key("tracks") {
        return Err("--tracks needs --joint".into());
    }
    let flag = |k: &str| -> Result<Option<&str>> {
        match flags.get(k) {
            None => Ok(None),
            Some(Some(v)) if !v.is_empty() => Ok(Some(v)),
            Some(_) => Err(format!("--{k} needs a file").into()),
        }
    };
    let control = Control::load(Path::new(flag("control")?.ok_or("sight register: give --control <file>")?))?;
    let raw = read_json(Path::new(model))?;
    let cameras = CameraModel::parse(&raw).map_err(|e| e.context(model))?;
    let result = register(&cameras, &control);
    let mut v = outcome(&result);
    if let Some(c) = &cameras.capture {
        v["capture"] = json!(c);
    }
    if let Ok(r) = &result {
        v["lenses"] = raw["lenses"].clone();
        let moved = raw["cameras"].as_array().into_iter().flatten().zip(&cameras.views);
        v["cameras"] = Value::Array(
            moved
                .map(|(c, view)| {
                    let mut c = c.clone();
                    c["center"] = json!(r.transform.apply(&view.center));
                    let q = <[f64; 4]>::decode(&c["quat"]).unwrap_or([0., 0., 0., 1.]);
                    c["quat"] = json!(quat_of(&mul3(&r.transform.rot, &rot_of(&q))));
                    if let Some(cov) = c.get("cov") {
                        match Vec::<f64>::decode(cov).ok().and_then(|m| move_cov(&r.transform, &m)) {
                            Some(m) => c["cov"] = json!(m),
                            None => {
                                if let Some(o) = c.as_object_mut() {
                                    o.shift_remove("cov");
                                }
                            }
                        }
                    }
                    c
                })
                .collect(),
        );
    }
    if let Some(out) = flag("out")? {
        write(Path::new(out), &v)?;
    }
    Ok(v)
}

/// Carries a camera's own 6x6 covariance of [rotation vector, center] through the transform.
fn move_cov(t: &Similarity, m: &[f64]) -> Option<Vec<f64>> {
    if m.len() != 36 {
        return None;
    }
    let j = |i: usize, k: usize| {
        if i / 3 != k / 3 {
            0.
        } else {
            t.rot[3 * (i % 3) + k % 3] * if i < 3 { 1. } else { t.scale }
        }
    };
    let mut half = [0.; 36];
    for a in 0..6 {
        for b in 0..6 {
            half[6 * a + b] = (0..6).map(|k| j(a, k) * m[6 * k + b]).sum();
        }
    }
    Some((0..36).map(|x| (0..6).map(|k| half[6 * (x / 6) + k] * j(x % 6, k)).sum()).collect())
}
