//! Compares the post-hoc fit to control with the joint solve, on check points neither was given.
use super::metrics::umeyama;
use super::options::BinSpec;
use super::render::{GtSample, Scene};
use super::report::{Card, Kind};
use super::{put, Metrics};
use crate::fusion::control::{triangulate, CameraModel, FrameRef, Pick};
use crate::geom::{dot, norm, sub, Rng, V2, V3};
use crate::json::{json, Value};
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

const CONTROL_POINTS: usize = 8;
const CHECK_POINTS: usize = 60;
const DRAWS: usize = 3;
const PICKS: usize = 12;
const MIN_PICKS: usize = 6;
const PICK_SIGMA_PX: f64 = 0.2;
const TRIES: usize = 200;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Grade {
    name: &'static str,
    h: f64,
    v: f64,
}

const GRADES: [Grade; 3] = [
    Grade { name: "surveyed", h: 0.010, v: 0.015 },
    Grade { name: "coarse", h: 0.3, v: 0.5 },
    Grade { name: "map", h: 1.0, v: 1.0 },
];

pub(super) fn parse_grades(list: &str) -> super::R<Vec<Grade>> {
    list.split(',')
        .map(|g| {
            GRADES.iter().find(|k| k.name == g).copied().ok_or_else(|| {
                crate::Error::InvalidInput(format!(
                    "--control: no grade \"{g}\" (have surveyed, coarse, map)"
                ))
            })
        })
        .collect()
}

/// Key, label, direction and digits of each metric.
pub(super) const METRICS: [(&str, &str, i8, usize); 9] = [
    ("checkRmsMm", "held-out check error, RMS 3D (mm)", -1, 1),
    ("checkHMm", "held-out check error, RMS horizontal (mm)", -1, 1),
    ("checkVMm", "held-out check error, RMS vertical (mm)", -1, 1),
    ("checkShapeMm", "held-out shape error after best fit, RMS (mm)", -1, 1),
    ("controlCamMm", "camera position error in the site frame, RMS (mm)", -1, 1),
    ("leaveOneOutMm", "control left out one by one, RMS (mm)", -1, 1),
    ("statedSigmaMm", "stated placement sigma, horizontal (mm)", 0, 1),
    ("controlRejected", "control points rejected", 0, 1),
    ("registerSeconds", "registration time (s)", -1, 1),
];

struct Mark {
    at: V3,
    seen: Vec<Pick>,
}

fn mark(scene: &Scene, s: &GtSample, solved: &HashSet<&str>, rng: &mut Rng) -> Option<Mark> {
    let (p, n) = (s.p.map(f64::from), s.n.map(f64::from));
    let (w, h) = (scene.intr.w as f64, scene.intr.h as f64);
    let reach = 2.5 * scene.view_distance();
    let seen: Vec<(&str, V2)> = scene
        .cams
        .iter()
        .filter(|c| solved.contains(c.id.as_str()))
        .filter_map(|c| {
            let v = sub(&p, &c.center);
            let d = norm(&v);
            if d > reach || dot(&n, &v) > -0.25 * d {
                return None;
            }
            let (px, z) = scene.intr.project(c, &p)?;
            // Far off axis the distortion polynomial folds back into the frame.
            if z < 0.6 * d {
                return None;
            }
            let inside = px[0] > 0.05 * w && px[0] < 0.95 * w && px[1] > 0.05 * h && px[1] < 0.95 * h;
            (inside && !scene.occluded(&c.center, &v.map(|x| x / d), d - 2e-3 * scene.tex_scale))
                .then_some((c.id.as_str(), px))
        })
        .collect();
    if seen.len() < MIN_PICKS {
        return None;
    }
    let k = seen.len().min(PICKS);
    let seen = (0..k)
        .map(|i| {
            let (id, px) = seen[i * (seen.len() - 1) / (k - 1)];
            Pick {
                frame: FrameRef::Id(id.into()),
                px: px.map(|x| x + PICK_SIGMA_PX * rng.gauss()),
                sigma_px: PICK_SIGMA_PX,
                size: Some([w, h]),
                capture: None,
            }
        })
        .collect();
    Some(Mark { at: p, seen })
}

/// One well-seen mark in each of `n` equal slices along the scene's longer side.
fn marks(scene: &Scene, samples: &[GtSample], solved: &HashSet<&str>, n: usize, rng: &mut Rng) -> Vec<Mark> {
    let extent = |k: usize| {
        let (lo, hi) = samples.iter().fold((f32::MAX, f32::MIN), |a, s| (a.0.min(s.p[k]), a.1.max(s.p[k])));
        hi - lo
    };
    let axis = usize::from(extent(1) > extent(0));
    let mut order: Vec<&GtSample> = samples.iter().collect();
    order.sort_by(|a, b| a.p[axis].total_cmp(&b.p[axis]));
    (0..n)
        .filter_map(|i| {
            let slice = &order[i * order.len() / n..(i + 1) * order.len() / n];
            if slice.is_empty() {
                return None;
            }
            (0..TRIES).find_map(|_| {
                let s = slice[(rng.next_f64() * slice.len() as f64) as usize % slice.len()];
                mark(scene, s, solved, rng)
            })
        })
        .collect()
}

fn document(marks: &[Mark], g: Grade, rng: &mut Rng) -> Value {
    let points: Vec<Value> = marks
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let at = [m.at[0] + g.h * rng.gauss(), m.at[1] + g.h * rng.gauss(), m.at[2] + g.v * rng.gauss()];
            let seen: Vec<Value> = m
                .seen
                .iter()
                .filter_map(|p| match &p.frame {
                    FrameRef::Id(id) => {
                        Some(json!({ "frame": id, "px": p.px, "sigmaPx": p.sigma_px, "size": p.size }))
                    }
                    FrameRef::At(_) => None,
                })
                .collect();
            let id = format!("c{i}");
            json!({ "id": id, "group": id, "at": at, "sigmaM": { "h": g.h, "v": g.v }, "seen": seen })
        })
        .collect();
    json!({ "points": points })
}

fn read(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    crate::json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn register(
    bin: &BinSpec,
    model: &Path,
    control: &Path,
    out: &Path,
    joint: bool,
) -> Result<(Value, f64), String> {
    let _ = std::fs::remove_file(out);
    let mut c = std::process::Command::new(&bin.path);
    c.arg("register").arg(model).arg("--control").arg(control).arg("--out").arg(out);
    if joint {
        c.arg("--joint");
    }
    let t = Instant::now();
    let done = c.output().map_err(|e| format!("{}: {e}", bin.path.display()))?;
    let seconds = t.elapsed().as_secs_f64();
    let v = read(out).map_err(|_| {
        let said = String::from_utf8_lossy(&[&done.stdout[..], &done.stderr[..]].concat()).into_owned();
        format!("register wrote nothing: {}", said.chars().take(300).collect::<String>())
    })?;
    if v["ok"] != true {
        return Err(v["reason"].as_str().unwrap_or("registration failed").into());
    }
    Ok((v, seconds))
}

fn rms_mm(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0., 0), |a, x| (a.0 + x * x, a.1 + 1));
    1000. * (s / f64::from(n)).sqrt()
}

fn score(scene: &Scene, v: &Value, seconds: f64, truth: &[V3], found: &[V3]) -> Result<Metrics, String> {
    let mut m = Metrics::new();
    let d: Vec<V3> = found.iter().zip(truth).map(|(a, b)| sub(a, b)).collect();
    put(&mut m, "checkRmsMm", rms_mm(d.iter().map(norm)));
    put(&mut m, "checkHMm", rms_mm(d.iter().map(|d| d[0].hypot(d[1]))));
    put(&mut m, "checkVMm", rms_mm(d.iter().map(|d| d[2])));
    if let Some(fit) = umeyama(found, truth) {
        put(
            &mut m,
            "checkShapeMm",
            rms_mm(found.iter().zip(truth).map(|(a, b)| norm(&sub(&fit.apply(a), b)))),
        );
    }
    let cams = CameraModel::parse(v).map_err(|e| e.to_string())?;
    put(
        &mut m,
        "controlCamMm",
        rms_mm(cams.views.iter().filter_map(|c| {
            let t = scene.cams.iter().find(|t| t.id == c.frame)?;
            Some(norm(&sub(&c.center, &t.center)))
        })),
    );
    let list = |k: &str| v[k].as_array().map(Vec::as_slice).unwrap_or(&[]);
    put(&mut m, "leaveOneOutMm", rms_mm(list("residuals").iter().filter_map(|r| r["leaveOneOutM"].as_f64())));
    put(&mut m, "statedSigmaMm", 1000. * v["registration"]["sigmaM"]["h"].as_f64().unwrap_or(f64::NAN));
    put(&mut m, "controlRejected", list("rejected").len() as f64);
    put(&mut m, "registerSeconds", seconds);
    Ok(m)
}

fn mean(all: &[Metrics]) -> Metrics {
    let mut m = Metrics::new();
    for (k, ..) in METRICS {
        let v: Vec<f64> = all.iter().filter_map(|a| super::get(a, k)).collect();
        if !v.is_empty() {
            put(&mut m, k, v.iter().sum::<f64>() / v.len() as f64);
        }
    }
    m
}

fn compare(
    scene: &Scene,
    samples: &[GtSample],
    bin: &BinSpec,
    dir: &Path,
    g: Grade,
) -> Result<[Metrics; 2], String> {
    let model = dir.join("model.json");
    let cams = CameraModel::parse(&read(&model)?).map_err(|e| e.to_string())?;
    let solved: HashSet<&str> = cams.views.iter().map(|v| v.frame.as_str()).collect();
    let mut rng = Rng::new(scene.seed ^ 0xC0_47_01);
    let checks = marks(scene, samples, &solved, CHECK_POINTS, &mut rng);
    let picks: Vec<Vec<Pick>> = checks.iter().map(|c| c.seen.clone()).collect();
    let mut both: [Vec<Metrics>; 2] = [vec![], vec![]];
    for draw in 0..DRAWS {
        let control = marks(scene, samples, &solved, CONTROL_POINTS, &mut rng);
        let file = dir.join(format!("control-{}-{draw}.json", g.name));
        std::fs::write(&file, document(&control, g, &mut rng).to_string()).map_err(|e| e.to_string())?;
        let mut runs = vec![];
        for (joint, tag) in [(false, "rigid"), (true, "joint")] {
            let out = dir.join(format!("{tag}-{}-{draw}.json", g.name));
            let (v, s) = register(bin, &model, &file, &out, joint)?;
            let found = triangulate(&CameraModel::parse(&v).map_err(|e| e.to_string())?, &picks);
            runs.push((v, s, found));
        }
        // Score only the check points both located.
        let kept: Vec<usize> = (0..checks.len()).filter(|&i| runs.iter().all(|r| r.2[i].is_some())).collect();
        if kept.len() < 3 {
            return Err("too few check points could be located".into());
        }
        let truth: Vec<V3> = kept.iter().map(|&i| checks[i].at).collect();
        for (side, (v, s, found)) in both.iter_mut().zip(&runs) {
            let found: Vec<V3> = kept.iter().filter_map(|&i| found[i]).collect();
            side.push(score(scene, v, *s, &truth, &found)?);
        }
    }
    Ok([mean(&both[0]), mean(&both[1])])
}

/// One card per grade, filled run by run.
pub(super) fn cards(scene: &Scene, grades: &[Grade]) -> Vec<Card> {
    grades
        .iter()
        .map(|g| Card {
            name: format!("synthetic/{} + {} control", scene.name, g.name),
            kind: Kind::Control,
            about: format!(
                "{CONTROL_POINTS} control points with sigma {} m horizontal and {} m vertical, scored on up to {CHECK_POINTS} check points held out of both fits",
                g.h, g.v
            ),
            notes: vec![
                format!("each point is picked in up to {PICKS} frames with {PICK_SIGMA_PX} px noise; check points are triangulated through the registered cameras"),
                format!("every value is the mean over {DRAWS} draws of control; post-hoc is `sight register`, joint is `sight register --joint`"),
            ],
            rows: vec![],
        })
        .collect()
}

pub(super) fn add(card: &mut Card, g: Grade, scene: &Scene, samples: &[GtSample], bin: &BinSpec, dir: &Path) {
    let pair = compare(scene, samples, bin, dir, g).unwrap_or_else(|why| {
        let mut m = Metrics::new();
        m.insert("failed".into(), json!(why));
        [m.clone(), m]
    });
    for (m, tag) in pair.into_iter().zip(["post-hoc", "joint"]) {
        let label = format!("{} {tag}", bin.label);
        match card.rows.iter_mut().find(|r| r.0 == label) {
            Some(r) => r.1.push(m),
            None => card.rows.push((label, vec![m])),
        }
    }
}
