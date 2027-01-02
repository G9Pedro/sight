//! Applies the path check to each timed take of a solved model.

use super::{check, median, PathCheck, Verdict, MIN_CAMERAS};
use crate::auto_types::{CameraPose, FrameEntry, IngestedPacket, SparseModel};
use crate::geom::{norm, sub, V3};
use crate::json::{json, Value};

/// Smallest travel that counts, as a share of the image width at scene depth.
/// This is the spacing below which ingest drops keyframes as duplicates.
const MIN_PARALLAX: f64 = 0.0025;
const NOISE_SIGMAS: f64 = 3.0;

const LIMITS: &str = "Checks only takes with timestamps or a take name. A constant slip, or one that never reverses the path, passes.";

struct Sample<'a> {
    frame: &'a FrameEntry,
    pose: &'a CameraPose,
    center: V3,
    /// Position among all frames of the take, registered or not.
    order: usize,
}

struct Take<'a> {
    name: Option<&'a str>,
    frames: usize,
    samples: Vec<Sample<'a>>,
}

/// Report the path check for `runtime.captureDiagnostics.path`.
pub(crate) fn screen(packet: &IngestedPacket, model: &SparseModel, warnings: &mut Vec<String>) -> Value {
    let takes = group_takes(packet, model);
    let depths = if takes.is_empty() { vec![] } else { scene_depths(packet, model) };
    let mut worst = Verdict::Unknown;
    let mut total = 0;
    let mut reports = vec![];
    for mut take in takes {
        let (times, timing) = timeline(&mut take.samples);
        let centers: Vec<V3> = take.samples.iter().map(|s| s.center).collect();
        let noise = noise_floor(&take.samples, &depths, model.mean_reproj_px);
        let result = check(&centers, &times, noise);
        worst = worst.max(result.verdict);
        total += result.folds.len();
        if let Some(w) = warning(&take, &result) {
            warnings.push(w);
        }
        reports.push(take_json(&take, timing, &result));
    }
    let reason = match (worst, reports.is_empty()) {
        (Verdict::Unknown, true) => Some("no frame has a timestamp or take"),
        (Verdict::Unknown, false) => Some("too few registered cameras in any take"),
        _ => None,
    };
    json!({"verdict":worst.as_str(),"folds":total,"reason":reason,"minCameras":MIN_CAMERAS,"takes":reports,"limits":LIMITS})
}

fn group_takes<'a>(packet: &'a IngestedPacket, model: &'a SparseModel) -> Vec<Take<'a>> {
    let mut poses = vec![None; packet.frames.len()];
    for p in model.poses.iter().filter(|p| p.registered) {
        if let Some(slot) = poses.get_mut(p.frame_idx) {
            *slot = Some(p);
        }
    }
    let mut takes: Vec<Take> = vec![];
    for (frame, pose) in packet.frames.iter().zip(poses) {
        if frame.take.is_none() && frame.timestamp_s.is_none() {
            continue;
        }
        let name = frame.take.as_deref();
        let k = match takes.iter().position(|t| t.name == name) {
            Some(k) => k,
            None => {
                takes.push(Take { name, frames: 0, samples: vec![] });
                takes.len() - 1
            }
        };
        let take = &mut takes[k];
        if let Some(pose) = pose {
            let center = pose.center();
            if center.iter().all(|c| c.is_finite()) {
                take.samples.push(Sample { frame, pose, center, order: take.frames });
            }
        }
        take.frames += 1;
    }
    takes
}

/// Sort samples and return their times. Frame order stands in when timestamps
/// are missing or repeated.
fn timeline(samples: &mut [Sample]) -> (Vec<f64>, &'static str) {
    let stamp = |s: &Sample| s.frame.timestamp_s.filter(|t| t.is_finite());
    if samples.iter().all(|s| stamp(s).is_some()) {
        samples.sort_by(|a, b| stamp(a).unwrap_or(0.0).total_cmp(&stamp(b).unwrap_or(0.0)));
        let times: Vec<f64> = samples.iter().filter_map(stamp).collect();
        if times.windows(2).all(|w| w[1] > w[0]) {
            return (times, "timestamps");
        }
        samples.sort_by_key(|s| s.order);
    }
    (samples.iter().map(|s| s.order as f64).collect(), "order")
}

/// Median distance from each camera to the points it observes.
fn scene_depths(packet: &IngestedPacket, model: &SparseModel) -> Vec<f64> {
    let n = packet.frames.len();
    let mut centers = vec![None; n];
    for p in model.poses.iter().filter(|p| p.registered && p.frame_idx < n) {
        centers[p.frame_idx] = Some(p.center());
    }
    let mut seen: Vec<Vec<f64>> = vec![vec![]; n];
    for t in &model.tracks {
        for &(i, _) in &t.obs {
            if let Some(Some(c)) = centers.get(i) {
                let d = norm(&sub(&t.xyz, c));
                if d.is_finite() {
                    seen[i].push(d);
                }
            }
        }
    }
    seen.iter_mut().map(|d| median(d)).collect()
}

/// Travel too small to tell from pose error, in path units.
fn noise_floor(samples: &[Sample], depths: &[f64], reproj_px: f64) -> f64 {
    let reproj = if reproj_px.is_finite() { reproj_px.max(0.0) } else { 0.0 };
    let mut parallax = vec![];
    let mut sigma = vec![];
    for s in samples {
        let depth = depths.get(s.pose.frame_idx).copied().unwrap_or(0.0);
        if depth > 0.0 && s.pose.focal > 0.0 {
            let size = s.frame.width.max(s.frame.height) as f64;
            let px = (MIN_PARALLAX * size).max(NOISE_SIGMAS * reproj);
            parallax.push(px * depth / s.pose.focal);
        }
        let c = &s.pose.cov_center;
        let var = (c[0] + c[4] + c[8]) / 3.0;
        if var.is_finite() && var > 0.0 {
            sigma.push(NOISE_SIGMAS * var.sqrt());
        }
    }
    median(&mut parallax).max(median(&mut sigma))
}

fn warning(take: &Take, result: &PathCheck) -> Option<String> {
    let first = result.folds.first()?;
    let name = take.name.map_or(String::new(), |n| format!(" in take {n}"));
    Some(format!(
        "Camera path folds back {} time(s){name}, first between {} and {}. Repeated structure can shift cameras by whole periods even with low residuals. Sample frames more densely or add distinctive features.",
        result.folds.len(),
        take.samples[first.from].frame.id,
        take.samples[first.to].frame.id,
    ))
}

fn take_json(take: &Take, timing: &str, result: &PathCheck) -> Value {
    let events: Vec<Value> = result
        .folds
        .iter()
        .map(|f| {
            json!({"from":take.samples[f.from].frame.id,"to":take.samples[f.to].frame.id,
                "extentSteps":f.extent,"atEnd":f.at_end})
        })
        .collect();
    json!({"take":take.name,"cameras":take.samples.len(),"timing":timing,
        "verdict":result.verdict.as_str(),"reversals":result.reversals,"folds":events})
}
