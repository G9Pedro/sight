//! Check-point error of a `sight auto` camera solution.

use crate::scene::{Cam, Scene};
use crate::Res;
use sight::auto_types::qxyzw_to_rot_c2w;
use sight::ba::{refine_point_3d, undistort_aspect, PointObservation};
use sight::bench::metrics::{quantile_sorted, umeyama};
use sight::geom::{dot, mv3, norm, sub, tr3, unit, Rng, M3, V2, V3};
use sight::json::Value;
use std::collections::HashMap;

const CHECKS_PER_FRAME: usize = 25;
const MAX_RANGE_M: f64 = 300.0;
const MIN_VIEWS: usize = 4;
const MIN_PARALLAX_DEG: f64 = 5.0;

/// A surface point with its exact pixels in every frame that sees it.
pub struct Check {
    x: V3,
    obs: Vec<(usize, V2)>,
}

pub fn checks(scene: &Scene, cams: &[Cam]) -> Vec<Check> {
    let mut rng = Rng::new(99);
    let mut out = vec![];
    for c in cams {
        for _ in 0..CHECKS_PER_FRAME {
            let p = [rng.range(0.05, 0.95) * c.w as f64, rng.range(0.1, 0.95) * c.h as f64];
            let Some(hit) = scene.at(c, p).filter(|h| h.t <= MAX_RANGE_M) else { continue };
            let obs: Vec<(usize, V2)> = cams
                .iter()
                .enumerate()
                .filter_map(|(j, d)| {
                    let q = d.proj(&hit.x)?;
                    let inside = q[0] > 0. && q[1] > 0. && q[0] < d.w as f64 && q[1] < d.h as f64;
                    (inside && scene.at(d, q)?.id == hit.id).then_some((j, q))
                })
                .collect();
            let ray = |i: usize| unit(&sub(&cams[obs[i].0].c(), &hit.x));
            // Well-determined points only, so the error reflects the cameras.
            if obs.len() >= MIN_VIEWS
                && dot(&ray(0), &ray(obs.len() - 1)) < MIN_PARALLAX_DEG.to_radians().cos()
            {
                out.push(Check { x: hit.x, obs });
            }
        }
    }
    out
}

pub struct Solved {
    r: M3,
    t: V3,
    center: V3,
    lens: [f64; 7],
    aspect: f64,
}

impl Solved {
    pub fn focal(&self) -> f64 {
        self.lens[0]
    }
}

fn numbers<const N: usize>(v: &Value, what: &str) -> Res<[f64; N]> {
    let a = v.as_array().filter(|a| a.len() == N).ok_or(format!("missing {what}"))?;
    let mut out = [0.0; N];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64().ok_or(format!("invalid {what}"))?;
    }
    Ok(out)
}

/// `result.json` reports distortion only in the bundle adjustment note. Its
/// rounding of k1 and k2 moves the median error of run C by up to 0.5 mm.
fn distortion(notes: &[Value]) -> Res<[f64; 4]> {
    let note = notes
        .iter()
        .rev()
        .filter_map(Value::as_str)
        .find(|n| n.starts_with("bundle adjustment:"))
        .ok_or("no bundle adjustment note")?;
    let mut out = [0.0; 4];
    for (o, key) in out.iter_mut().zip(["k1", "k2", "p1", "p2"]) {
        let prefix = format!("{key} ");
        *o = note
            .split(", ")
            .find_map(|f| f.strip_prefix(prefix.as_str()))
            .ok_or(format!("no {key} in the bundle adjustment note"))?
            .parse()?;
    }
    Ok(out)
}

pub fn read_solution(result: &Value, frames: usize) -> Res<Vec<Solved>> {
    let runtime = &result["runtime"];
    let diagnostics = &runtime["captureDiagnostics"];
    if diagnostics["opticalDriftAdjusted"].as_bool() == Some(true) {
        return Err("the solution uses per-frame lenses, whose distortion is not reported".into());
    }
    let [k1, k2, p1, p2] = distortion(runtime["notes"].as_array().ok_or("no runtime notes")?)?;
    let by_id = |v: &Value| -> HashMap<String, Value> {
        let list = v.as_array().map(Vec::as_slice).unwrap_or_default();
        list.iter().filter_map(|c| Some((c["id"].as_str()?.to_string(), c.clone()))).collect()
    };
    let (cams, views) = (by_id(&result["cameras"]), by_id(&diagnostics["views"]));
    (0..frames)
        .map(|i| {
            let id = crate::frame_id(i);
            let cam = cams.get(&id).ok_or(format!("{id} was not registered"))?;
            let lens = &views.get(&id).ok_or(format!("{id} has no diagnostics"))?["lens"];
            let center: V3 = numbers(&cam["center"], "camera center")?;
            let r = tr3(&qxyzw_to_rot_c2w(&numbers(&cam["qxyzw"], "camera rotation")?));
            let [fx, fy] = numbers(&lens["focalPx"], "focal length")?;
            let [cx, cy] = numbers(&lens["principalPx"], "principal point")?;
            let t = mv3(&r, &center).map(|v| -v);
            Ok(Solved { r, t, center, lens: [fx, cx, cy, k1, k2, p1, p2], aspect: fy / fx })
        })
        .collect()
}

pub struct Score {
    pub points: usize,
    pub median_mm: f64,
    pub p90_mm: f64,
    pub rms_mm: f64,
    pub camera_rms_mm: f64,
}

fn triangulate(check: &Check, solved: &[Solved]) -> Option<V3> {
    let rays: Vec<_> = check
        .obs
        .iter()
        .map(|&(v, q)| {
            let c = &solved[v];
            (c.r, c.t, undistort_aspect(&c.lens, c.aspect, q))
        })
        .collect();
    let obs: Vec<PointObservation> = check
        .obs
        .iter()
        .map(|&(v, q)| (solved[v].r, solved[v].t, solved[v].lens, solved[v].aspect, q))
        .collect();
    refine_point_3d(&obs, sight::sfm::triangulate(&rays)?, 30)
}

fn rms_mm(e: &[f64]) -> f64 {
    1000. * (e.iter().map(|v| v * v).sum::<f64>() / e.len().max(1) as f64).sqrt()
}

/// Triangulate every check point through the solved cameras and compare with
/// the truth after one best-fit similarity, which removes scale error.
pub fn score(checks: &[Check], solved: &[Solved], truth: &[Cam]) -> Res<Score> {
    let est = checks
        .iter()
        .map(|c| triangulate(c, solved))
        .collect::<Option<Vec<V3>>>()
        .ok_or("a check point did not triangulate through the solved cameras")?;
    let gt: Vec<V3> = checks.iter().map(|c| c.x).collect();
    let sim = umeyama(&est, &gt).ok_or("cannot align the check points")?;
    let mut e: Vec<f64> = est.iter().zip(&gt).map(|(a, b)| norm(&sub(&sim.apply(a), b))).collect();
    e.sort_by(f64::total_cmp);
    let cam: Vec<f64> =
        solved.iter().zip(truth).map(|(a, b)| norm(&sub(&sim.apply(&a.center), &b.c()))).collect();
    Ok(Score {
        points: e.len(),
        median_mm: 1000. * quantile_sorted(&e, 0.5),
        p90_mm: 1000. * quantile_sorted(&e, 0.9),
        rms_mm: rms_mm(&e),
        camera_rms_mm: rms_mm(&cam),
    })
}
