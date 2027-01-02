//! Export the solved cameras, lenses and tracks of `sight auto` as `model.json`.
//! The format is described in `docs/model-json.md`.
mod arc;
mod calibration;
mod document;
#[cfg(test)]
mod tests;

pub use crate::auto_types::evidence::{CalibrationRecord, CalibrationVerdict, FocalHypothesis};
pub use document::{
    Camera, Lens, ModelDocument, Producer, Projector, Reliability, Seen, Space, Track, MODEL_FILE,
    MODEL_SCHEMA,
};

use crate::auto_types::evidence::{track_anchor, CameraEvidence, Observation, TrackEvidence};
use crate::auto_types::{CameraPose, FeatureSet, FrameKind, IngestedPacket, SparseModel, Track3D};
use crate::geom::{norm, unit, V3};
use crate::json::Value;
use crate::orient::{SceneFrame, FOCUS_CAMERAS};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

fn finite(v: &V3) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn space_of(frame: FrameKind) -> Space {
    match frame {
        FrameKind::ArbitraryScale => Space::Arbitrary,
        FrameKind::Local => Space::Metric,
        FrameKind::Reference => Space::Site,
    }
}

fn lens_of(pose: &CameraPose, width: u32, height: u32) -> Lens {
    Lens {
        id: String::new(),
        width,
        height,
        fx: pose.focal,
        fy: pose.fy(),
        cx: pose.cx,
        cy: pose.cy,
        k1: pose.k1,
        k2: pose.k2,
        p1: pose.p1,
        p2: pose.p2,
    }
}

fn valid_lens(l: &Lens) -> bool {
    l.width > 0
        && l.height > 0
        && l.fx > 0.0
        && l.fy > 0.0
        && [l.fx, l.fy, l.cx, l.cy, l.k1, l.k2, l.p1, l.p2].iter().all(|v| v.is_finite())
}

/// Lenses in order of first use. Cameras share one when the solve gave them
/// the same lens and their parameters still agree.
#[derive(Default)]
struct Lenses {
    groups: Vec<(Option<usize>, Lens)>,
}

impl Lenses {
    fn id_for(&mut self, group: Option<usize>, mut lens: Lens) -> String {
        for (g, known) in &self.groups {
            lens.id.clone_from(&known.id);
            if *g == group && *known == lens {
                return lens.id;
            }
        }
        lens.id = format!("lens-{}", self.groups.len());
        self.groups.push((group, lens.clone()));
        lens.id
    }
}

struct View<'a> {
    id: &'a str,
    projector: Projector,
}

/// Observations of a track, from the evidence or else from raw keypoints.
fn observations(
    track: &Track3D,
    evidence: Option<&TrackEvidence>,
    raw: &HashMap<usize, &FeatureSet>,
) -> Vec<Observation> {
    let fitted = |key: (usize, usize), i: usize| {
        let seen = &evidence?.seen;
        seen.get(i).filter(|o| o.key() == key).or_else(|| seen.iter().find(|o| o.key() == key)).copied()
    };
    track
        .obs
        .iter()
        .enumerate()
        .filter_map(|(i, &(frame_idx, keypoint))| {
            fitted((frame_idx, keypoint), i).or_else(|| {
                let k = raw.get(&frame_idx)?.keypoints.get(keypoint)?;
                Some(Observation { frame_idx, keypoint, px: [k.x as f64, k.y as f64], sigma_px: None })
            })
        })
        .collect()
}

fn frame_name(packet: &IngestedPacket, frame: usize) -> String {
    match packet.frames.get(frame) {
        Some(f) if !f.id.is_empty() => f.id.clone(),
        _ => format!("#{frame}"),
    }
}

fn tracks(
    packet: &IngestedPacket,
    model: &SparseModel,
    views: &HashMap<usize, View>,
    features: &[FeatureSet],
) -> Vec<Track> {
    let raw: HashMap<usize, &FeatureSet> = features.iter().map(|f| (f.frame_idx, f)).collect();
    let mut ids = HashSet::new();
    let mut out = Vec::with_capacity(model.tracks.len());
    for (track, evidence) in model.tracks.iter().zip(model.evidence.align(&model.tracks)) {
        let Some((frame, keypoint)) = evidence.map(|e| e.anchor).or_else(|| track_anchor(&track.obs)) else {
            continue;
        };
        if !finite(&track.xyz) {
            continue;
        }
        let seen: Vec<Seen> = observations(track, evidence, &raw)
            .into_iter()
            .filter_map(|o| {
                let view = views.get(&o.frame_idx)?;
                view.projector.error(&track.xyz, &o.px)?;
                let sigma_px = o.sigma_px.filter(|s| s.is_finite() && *s > 0.0);
                Some(Seen { frame: view.id.to_string(), px: o.px, sigma_px })
            })
            .collect();
        if seen.is_empty() {
            continue;
        }
        let base = format!("{}:{keypoint}", frame_name(packet, frame));
        let mut id = base.clone();
        let mut repeat = 1;
        while !ids.insert(id.clone()) {
            repeat += 1;
            id = format!("{base}#{repeat}");
        }
        out.push(Track { id, at: track.xyz, seen });
    }
    out
}

/// Build the document for a solved model. `features` supplies pixels for
/// tracks without recorded evidence. `None` when nothing was observed.
pub fn build(
    packet: &IngestedPacket,
    model: &SparseModel,
    features: &[FeatureSet],
    scene: Option<&SceneFrame>,
) -> Option<ModelDocument> {
    let evidence: HashMap<usize, &CameraEvidence> =
        model.evidence.cameras.iter().map(|c| (c.frame_idx, c)).collect();
    let covariances = model.pose_covariances();
    let mut lenses = Lenses::default();
    let mut views = HashMap::new();
    let mut ids = HashSet::new();
    let mut cameras = Vec::new();
    for pose in model.poses.iter().filter(|p| p.registered) {
        let Some(frame) = packet.frames.get(pose.frame_idx) else { continue };
        let (center, quat) = (pose.center(), pose.qxyzw());
        let lens = lens_of(pose, frame.width, frame.height);
        if pose.id.is_empty()
            || !finite(&center)
            || !pose.r_w2c.iter().all(|v| v.is_finite())
            || !valid_lens(&lens)
            || views.contains_key(&pose.frame_idx)
            || !ids.insert(pose.id.as_str())
        {
            continue;
        }
        let known = evidence.get(&pose.frame_idx);
        let cov = covariances.get(&pose.frame_idx).copied();
        let mut camera = Camera {
            frame: pose.id.clone(),
            at: frame.timestamp_s.filter(|t| t.is_finite() && *t >= 0.0),
            lens: String::new(),
            center,
            quat,
            reproj_px: None,
            pose_sigma_px: cov.and(known.and_then(|c| c.pose_sigma_px)).filter(|s| s.is_finite() && *s > 0.0),
            cov,
        };
        views.insert(pose.frame_idx, View { id: &pose.id, projector: Projector::new(&camera, &lens) });
        camera.lens = lenses.id_for(known.map(|c| c.lens), lens);
        cameras.push(camera);
    }
    let tracks = tracks(packet, model, &views, features);
    let up = scene.filter(|s| !s.low_confidence && finite(&s.up) && norm(&s.up) > 0.0).map(|s| unit(&s.up));
    let calibration = calibration::records(&model.evidence.calibration, &lenses.groups, &cameras, &tracks);
    let lenses: Vec<Lens> = lenses.groups.into_iter().map(|(_, l)| l).collect();
    let arc = arc::measure(&cameras, &lenses, &tracks);
    let focus = arc
        .map(|(_, target)| target)
        .or_else(|| scene.filter(|s| s.focus_method != FOCUS_CAMERAS).map(|s| s.focus))
        .filter(finite);
    let mut doc = ModelDocument {
        schema: MODEL_SCHEMA.into(),
        space: space_of(model.frame),
        lenses,
        calibration,
        offered: packet.frames.len().max(cameras.len()),
        cameras,
        reproj_px: 0.0,
        arc_deg: arc.map(|(deg, _)| deg),
        up,
        focus,
        producer: Producer { tool: "sight".into(), version: env!("CARGO_PKG_VERSION").into() },
        reliability: Reliability { status: "review".into(), ..Default::default() },
        tracks,
    };
    let (total, each) = doc.reprojection();
    doc.reproj_px = total?;
    for (c, e) in doc.cameras.iter_mut().zip(each) {
        c.reproj_px = e;
    }
    Some(doc)
}

/// Remove an earlier export. Unrelated files of the same name stay.
fn remove_stale(path: &Path) -> crate::error::Result<()> {
    if !is_export(path) {
        return Ok(());
    }
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(crate::Error::io(path, e)),
        _ => Ok(()),
    }
}

fn is_export(path: &Path) -> bool {
    let mut head = Vec::new();
    let read = std::fs::File::open(path).and_then(|f| f.take(256).read_to_end(&mut head));
    read.is_ok() && String::from_utf8_lossy(&head).contains(MODEL_SCHEMA)
}

/// Write the document of a finished run with that run's reliability, or
/// remove the one an earlier run left in `dir`.
pub(super) fn publish(
    dir: &Path,
    doc: Option<ModelDocument>,
    reliability: &Value,
) -> crate::error::Result<Option<PathBuf>> {
    let path = dir.join(MODEL_FILE);
    let Some(mut doc) = doc else {
        remove_stale(&path)?;
        return Ok(None);
    };
    doc.reliability = crate::json::from_value(reliability.clone())?;
    doc.write(&path)?;
    Ok(Some(path))
}

/// Carry the document of `from` into `to` under a metric scale.
pub(crate) fn rescale(from: &Path, to: &Path, scale: f64) -> crate::error::Result<()> {
    let source = from.join(MODEL_FILE);
    let target = to.join(MODEL_FILE);
    if !is_export(&source) {
        return remove_stale(&target);
    }
    let mut doc = ModelDocument::read(&source)?;
    doc.rescale(scale);
    doc.write(&target)
}
