//! `sight bench`: the referee. Scores any `sight` binary as a black box (it is run as
//! `<bin> auto --input <frames> --out <dir>` and only its result.json and point cloud are read)
//! on accuracy, completeness and speed, and compares builds side by side.
//!
//! Three kinds of scene: laser-scanned real scenes (ETH3D, millimetres against a scan), rendered
//! scenes with exact ground truth (millimetres against the analytic surface), and real frame
//! sequences without ground truth (repeatability between interleaved halves, not accuracy).

pub mod eth3d;
pub mod metrics;
pub mod real;
pub mod render;

use crate::geom::V3;
use metrics::{PosedCam, SceneTruth, Truth, INCH_MM};
use rayon::prelude::*;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

type R<T> = Result<T, String>;
type Metrics = Map<String, Value>;

pub const USAGE: &str = r#"sight bench: score sight binaries on accuracy, completeness and speed
  sight bench --bin [label=]<sight binary> [--engine-args "<flags>"] [--frame-scale 0.5]
              [--bin ...]                      more binaries: the first is the baseline of the deltas
              [--scenes tower,yard,model|none] rendered scenes with exact ground truth (default: all)
              [--eth3d <scene dir>]...         unpacked ETH3D scenes (laser-scan ground truth)
              [--eth3d-divisor 3]              ETH3D photos are fed shrunk by this whole factor
              [--real <frames dir>]...         frame sequences without ground truth (repeatability)
              [--repeats 2] [--width 1920] [--frames N] [--seed 7] [--thresholds 1,2,4]
              [--out <dir>] [--cache <dir>] [--keep-runs]
--engine-args and --frame-scale apply to the --bin before them. Scenes, runs and scorecards go
under the system temp directory unless --cache / --out say otherwise."#;

struct BinSpec {
    label: String,
    path: PathBuf,
    extra: Vec<String>,
    divisor: usize,
}

struct Opts {
    bins: Vec<BinSpec>,
    scenes: Vec<String>,
    eth3d: Vec<PathBuf>,
    eth3d_divisor: usize,
    real: Vec<PathBuf>,
    repeats: usize,
    width: usize,
    frames: Option<usize>,
    seed: u64,
    thresholds: Vec<f64>,
    out: PathBuf,
    cache: PathBuf,
    keep_runs: bool,
}

fn parse_opts(argv: &[String]) -> R<Opts> {
    let root = std::env::temp_dir().join("sight-bench");
    let mut o = Opts { bins: vec![], scenes: render::SCENES.iter().map(|s| s.to_string()).collect(), eth3d: vec![], eth3d_divisor: 3, real: vec![], repeats: 2, width: 1920, frames: None, seed: 7, thresholds: vec![1.0, 2.0, 4.0], out: PathBuf::new(), cache: root.clone(), keep_runs: false };
    let mut out = None;
    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        if flag == "--keep-runs" {
            o.keep_runs = true;
            i += 1;
            continue;
        }
        let (flag, val) = match flag.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, v.to_string()),
            _ => {
                i += 1;
                (flag, argv.get(i).cloned().ok_or(format!("{flag} needs a value\n{USAGE}"))?)
            }
        };
        i += 1;
        let num = |what: &str| val.parse::<f64>().map_err(|_| format!("{flag}: \"{val}\" is not {what}"));
        match flag {
            "--bin" => {
                let (label, path) = match val.split_once('=') {
                    Some((l, p)) if !l.is_empty() && !l.contains(['/', '\\', ':']) => (l.to_string(), PathBuf::from(p)),
                    _ => (Path::new(&val).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), PathBuf::from(&val)),
                };
                if !path.is_file() {
                    return Err(format!("--bin {}: no such file", path.display()));
                }
                if o.bins.iter().any(|b| b.label == label) {
                    return Err(format!("--bin: two binaries are labelled \"{label}\"; give each its own (--bin name=path)"));
                }
                o.bins.push(BinSpec { label, path, extra: vec![], divisor: 1 });
            }
            "--engine-args" => o.bins.last_mut().ok_or("--engine-args comes after the --bin it is for")?.extra = crate::cli::split_words(&val),
            "--frame-scale" => {
                let s = num("a scale")?;
                let d = (1.0 / s).round();
                if !(s > 0.0 && s <= 1.0) || (d * s - 1.0).abs() > 0.02 {
                    return Err(format!("--frame-scale {val}: use 1, 0.5, 0.333 or 0.25 (frames shrink by a whole factor)"));
                }
                o.bins.last_mut().ok_or("--frame-scale comes after the --bin it is for")?.divisor = d as usize;
            }
            "--scenes" => {
                o.scenes = val.split(',').filter(|s| !s.is_empty() && *s != "none").map(str::to_string).collect();
                if let Some(bad) = o.scenes.iter().find(|s| !render::SCENES.contains(&s.as_str())) {
                    return Err(format!("--scenes: no scene \"{bad}\" (have {})", render::SCENES.join(", ")));
                }
            }
            "--eth3d" => o.eth3d.push(PathBuf::from(&val)),
            "--eth3d-divisor" => o.eth3d_divisor = (num("a whole number")? as usize).max(1),
            "--real" => o.real.push(PathBuf::from(&val)),
            "--repeats" => o.repeats = (num("a count")? as usize).max(1),
            "--width" => o.width = num("a width")? as usize,
            "--frames" => o.frames = Some(num("a count")? as usize),
            "--seed" => o.seed = num("a seed")? as u64,
            "--thresholds" => {
                o.thresholds = val.split(',').map(|s| s.trim().parse::<f64>().map_err(|_| format!("--thresholds: \"{s}\" is not a number"))).collect::<R<Vec<f64>>>()?;
                if o.thresholds.is_empty() || o.thresholds.iter().any(|t| !(*t > 0.0)) {
                    return Err("--thresholds: give positive pixel distances, e.g. 1,2,4".into());
                }
            }
            "--out" => out = Some(PathBuf::from(&val)),
            "--cache" => o.cache = PathBuf::from(&val),
            _ => return Err(format!("unknown flag {flag}\n{USAGE}")),
        }
    }
    if o.bins.is_empty() {
        return Err(format!("no --bin given\n{USAGE}"));
    }
    if o.scenes.is_empty() && o.eth3d.is_empty() && o.real.is_empty() {
        return Err("nothing to run: --scenes none and no --eth3d or --real".into());
    }
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    o.out = out.unwrap_or_else(|| root.join("out").join(format!("run-{stamp}")));
    Ok(o)
}

/// The x, y, z of a binary little-endian PLY's vertices (the first element of the file).
pub fn read_ply_xyz(path: &Path) -> R<Vec<[f32; 3]>> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = |why: &str| format!("{}: {why}", path.display());
    let marker = b"end_header\n";
    let end = data.windows(marker.len()).take(1 << 16).position(|w| w == marker).ok_or_else(|| bad("not a PLY file (no end_header)"))?;
    let header = String::from_utf8_lossy(&data[..end]);
    if !header.contains("format binary_little_endian") {
        return Err(bad("only binary little-endian PLY is read"));
    }
    let (mut count, mut in_vertex, mut stride) = (None, false, 0usize);
    let mut off = [None; 3];
    for line in header.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.as_slice() {
            ["element", "vertex", n] if count.is_none() => {
                count = n.parse::<usize>().ok();
                in_vertex = true;
            }
            ["element", ..] => {
                if count.is_none() {
                    return Err(bad("the vertices are not the first element"));
                }
                in_vertex = false;
            }
            ["property", "list", ..] if in_vertex => return Err(bad("list property on a vertex")),
            ["property", ty, name] if in_vertex => {
                let size = match *ty {
                    "float" | "float32" | "int" | "uint" | "int32" | "uint32" => 4,
                    "double" | "float64" => 8,
                    "uchar" | "char" | "uint8" | "int8" => 1,
                    "short" | "ushort" | "int16" | "uint16" => 2,
                    _ => return Err(bad("unknown property type")),
                };
                if let Some(k) = ["x", "y", "z"].iter().position(|a| a == name) {
                    if !matches!(*ty, "float" | "float32") {
                        return Err(bad("x, y, z are not 32-bit floats"));
                    }
                    off[k] = Some(stride);
                }
                stride += size;
            }
            _ => {}
        }
    }
    let (Some(n), [Some(ox), Some(oy), Some(oz)]) = (count, off) else { return Err(bad("no vertex x, y, z")) };
    let body = &data[end + marker.len()..];
    if n > 0 && body.len() / stride < n {
        return Err(bad("the file is shorter than its header says"));
    }
    let f = |c: &[u8], o: usize| f32::from_le_bytes([c[o], c[o + 1], c[o + 2], c[o + 3]]);
    Ok(body[..n * stride].par_chunks(stride.max(1)).map(|c| [f(c, ox), f(c, oy), f(c, oz)]).filter(|p| p.iter().all(|v| v.is_finite())).collect())
}

fn put(m: &mut Metrics, k: &str, v: f64) {
    m.insert(k.into(), if v.is_finite() { json!(v) } else { Value::Null });
}

fn get(m: &Metrics, k: &str) -> Option<f64> {
    m.get(k).and_then(Value::as_f64)
}

fn stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

fn plain(p: &Path) -> String {
    p.to_string_lossy().trim_start_matches(r"\\?\").to_string()
}

/// The last "focal <number> px" the engine's notes mention: result.json has no field for it.
fn focal_from_notes(notes: &[String]) -> Option<f64> {
    notes.iter().rev().find_map(|n| {
        n.rmatch_indices("focal ").find_map(|(i, _)| {
            let rest = &n[i + 6..];
            let num: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
            if rest[num.len()..].trim_start().starts_with("px") { num.parse::<f64>().ok() } else { None }
        })
    })
}

/// What one engine run gave back.
struct EngineRun {
    cams: Vec<PosedCam>,
    cloud: Vec<[f32; 3]>,
    focal: Option<f64>,
    m: Metrics,
}

fn run_engine(bin: &BinSpec, frames: &Path, out: &Path, extra: &[String]) -> EngineRun {
    let mut run = EngineRun { cams: vec![], cloud: vec![], focal: None, m: Map::new() };
    let fail = |mut run: EngineRun, why: String| {
        run.m.insert("failed".into(), json!(why));
        run
    };
    let _ = std::fs::remove_dir_all(out);
    if let Err(e) = std::fs::create_dir_all(out) {
        return fail(run, format!("{}: {e}", out.display()));
    }
    let t0 = Instant::now();
    let done = std::process::Command::new(&bin.path).arg("auto").arg("--input").arg(frames).arg("--out").arg(out).args(&bin.extra).args(extra).output();
    put(&mut run.m, "harnessSeconds", t0.elapsed().as_secs_f64());
    let done = match done {
        Ok(d) => d,
        Err(e) => return fail(run, format!("{}: {e}", bin.path.display())),
    };
    let _ = std::fs::write(out.join("engine.log"), [&done.stdout[..], &done.stderr[..]].concat());
    let text = match std::fs::read_to_string(out.join("result.json")) {
        Ok(t) => t,
        Err(_) => return fail(run, format!("the engine wrote no result.json ({}): {}", done.status, String::from_utf8_lossy(&done.stdout).chars().take(300).collect::<String>())),
    };
    let v: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => return fail(run, format!("result.json: {e}")),
    };
    let rt = &v["runtime"];
    if let Some(w) = v["cost"]["wallSeconds"].as_f64() {
        put(&mut run.m, "wallSeconds", w);
    }
    if let Some(stages) = rt["stageSeconds"].as_object() {
        for (k, s) in stages {
            if let Some(s) = s.as_f64() {
                put(&mut run.m, &format!("stage.{k}"), s);
            }
        }
    }
    for (key, name) in [("meanReprojPx", "meanReprojPx"), ("tracks", "tracks"), ("frames", "framesRead")] {
        if let Some(x) = rt[key].as_f64() {
            put(&mut run.m, name, x);
        }
    }
    let notes: Vec<String> = rt["notes"].as_array().map(|a| a.iter().filter_map(|n| n.as_str().map(str::to_string)).collect()).unwrap_or_default();
    run.focal = focal_from_notes(&notes);
    if let Some(f) = run.focal {
        put(&mut run.m, "focalPx", f);
    }
    let v3 = |x: &Value| -> Option<V3> {
        let a = x.as_array()?;
        Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?])
    };
    for c in v["cameras"].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
        let (Some(id), Some(center)) = (c["id"].as_str(), v3(&c["center"])) else { continue };
        let q: Vec<f64> = c["qxyzw"].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
        let r_c2w = (q.len() == 4).then(|| eth3d::quat_to_rot([q[3], q[0], q[1], q[2]]));
        run.cams.push(PosedCam { id: id.to_string(), center, r_c2w });
    }
    if v["status"].as_str() == Some("unavailable") || run.cams.is_empty() {
        let why = v["reason"].as_str().unwrap_or("the engine returned no cameras").to_string();
        return fail(run, why);
    }
    let ply = v["geometry"]["path"].as_str().map(PathBuf::from).map(|p| if p.is_absolute() { p } else { out.join(p) }).filter(|p| p.is_file()).unwrap_or_else(|| out.join("dense.ply"));
    match read_ply_xyz(&ply) {
        Ok(c) => run.cloud = c,
        Err(e) => {
            run.m.insert("cloudProblem".into(), json!(e));
        }
    }
    put(&mut run.m, "points", run.cloud.len() as f64);
    run
}

/// Copies frames into `dest` (shrunk by a whole factor when `divisor` > 1), once: `.done` marks a
/// finished directory. The engine reads every image in a directory, so each set gets its own.
fn prepare_frames(src: &[PathBuf], dest: &Path, divisor: usize, crop: Option<[usize; 2]>) -> R<()> {
    if dest.join(".done").is_file() {
        return Ok(());
    }
    let _ = std::fs::remove_dir_all(dest);
    std::fs::create_dir_all(dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    src.par_iter()
        .map(|p| {
            if divisor <= 1 && crop.is_none() {
                let name = p.file_name().ok_or("frame without a name")?;
                return std::fs::copy(p, dest.join(name)).map(|_| ()).map_err(|e| format!("{}: {e}", p.display()));
            }
            let mut img = crate::image::load(&plain(p))?;
            if let Some([w, h]) = crop.filter(|c| c[0] < img.w || c[1] < img.h) {
                let (w, h) = (w.min(img.w), h.min(img.h));
                let px: Vec<u8> = (0..h).flat_map(|y| img.px[y * img.w * 3..(y * img.w + w) * 3].iter().copied()).collect();
                img = crate::image::Img { w, h, px };
            }
            render::save_jpeg(&render::shrink(&img, divisor), &dest.join(format!("{}.jpg", stem(p))), 92)
        })
        .collect::<R<Vec<()>>>()?;
    std::fs::write(dest.join(".done"), b"ok").map_err(|e| format!("{}: {e}", dest.display()))
}

fn list_frames(dir: &Path) -> R<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && matches!(p.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref(), Some("jpg" | "jpeg" | "png")))
        .collect();
    v.sort();
    Ok(v)
}

/// Cameras, then the cloud, against ground truth in metres.
fn score_metric(truth: &Truth, run: &EngineRun, m: &mut Metrics) {
    if let Some(sim) = metrics::score_cameras(truth, &run.cams, m) {
        if !run.cloud.is_empty() {
            let cloud: Vec<[f32; 3]> = run.cloud.par_iter().map(|p| sim.apply32(p)).collect();
            metrics::score_cloud(truth, &cloud, m);
        }
    } else {
        m.entry("failed").or_insert(json!("too few registered cameras to align with the reference"));
    }
}

struct Card {
    name: String,
    kind: &'static str,
    about: String,
    notes: Vec<String>,
    /// One row per binary: its label and the metrics of each repeat.
    rows: Vec<(String, Vec<Metrics>)>,
}

struct Agg {
    mean: f64,
    min: f64,
    max: f64,
}

fn agg(runs: &[Metrics], key: &str) -> Option<Agg> {
    let v: Vec<f64> = runs.iter().filter_map(|m| get(m, key)).collect();
    if v.is_empty() {
        return None;
    }
    Some(Agg { mean: v.iter().sum::<f64>() / v.len() as f64, min: v.iter().cloned().fold(f64::INFINITY, f64::min), max: v.iter().cloned().fold(f64::NEG_INFINITY, f64::max) })
}

/// A line of a comparison table: where the number is, which way is better (+1 higher, -1 lower,
/// 0 neither), and how big a difference has to be before it counts (relative and absolute floors,
/// on top of the spread between repeats).
struct Spec {
    key: String,
    label: String,
    dir: i8,
    rel: f64,
    abs: f64,
    digits: usize,
    scale: f64,
}

fn spec(key: &str, label: &str, dir: i8, rel: f64, abs: f64, digits: usize) -> Spec {
    Spec { key: key.into(), label: label.into(), dir, rel, abs, digits, scale: 1.0 }
}

fn pct(key: &str, label: &str, dir: i8) -> Spec {
    Spec { key: key.into(), label: label.into(), dir, rel: 0.0, abs: 0.3, digits: 1, scale: 100.0 }
}

fn specs(kind: &str, thresholds: &[f64], runs: &[Metrics]) -> Vec<Spec> {
    let mut s = vec![];
    let stages = |s: &mut Vec<Spec>| {
        s.push(spec("wallSeconds", "total wall time (s)", -1, 0.05, 0.5, 1));
        for st in ["ingest", "features", "sfm", "ba", "fusion", "dense", "measure", "write"] {
            s.push(spec(&format!("stage.{st}"), &format!("stage {st} (s)"), -1, 0.1, 0.3, 1));
        }
    };
    if kind == "real" {
        s.push(pct("viewsRegisteredShare", "views registered (%)", 1));
        s.push(spec("meanReprojPx", "mean reprojection (px)", -1, 0.03, 0.01, 3));
        s.push(spec("points", "points", 0, 0.0, 0.0, 0));
        s.push(pct("halfRegisteredShare", "views registered in the halves (%)", 1));
        s.push(spec("repeatMedianPx", "halves apart, median (px at subject)", -1, 0.05, 0.02, 3));
        s.push(spec("repeatP90Px", "halves apart, P90 (px at subject)", -1, 0.05, 0.05, 3));
        s.push(spec("repeatMedianPermille", "halves apart, median (permille of distance)", -1, 0.05, 0.01, 3));
        s.push(spec("repeatP90Permille", "halves apart, P90 (permille of distance)", -1, 0.05, 0.02, 3));
        for t in thresholds {
            s.push(pct(&format!("mutualCompleteness@{t}px"), &format!("mutual completeness at {t} px (%)"), 1));
        }
        s.push(pct("overlapShare", "points in the commonly covered box (%)", 0));
        s.push(spec("pathResidualPermille", "camera paths apart, median (permille)", -1, 0.1, 0.02, 3));
        stages(&mut s);
        return s;
    }
    s.push(spec("gsdMm", "pixel footprint at subject, GSD (mm)", 0, 0.0, 0.0, 2));
    s.push(pct("viewsRegisteredShare", "views registered (%)", 1));
    s.push(spec("camPosMeanMm", "camera position error, mean (mm)", -1, 0.05, 0.1, 2));
    s.push(spec("camPosMaxMm", "camera position error, max (mm)", -1, 0.1, 0.2, 2));
    s.push(spec("camPosMeanPermille", "camera position error, mean (permille of path radius)", -1, 0.05, 0.01, 3));
    s.push(spec("camRotMeanDeg", "camera rotation error, mean (deg)", -1, 0.05, 0.005, 3));
    s.push(spec("focalAbsErrPct", "focal length error (%)", -1, 0.05, 0.03, 3));
    s.push(spec("accMeanMm", "accuracy, mean (mm)", -1, 0.03, 0.05, 2));
    s.push(spec("accMedianMm", "accuracy, median (mm)", -1, 0.03, 0.05, 2));
    s.push(spec("accP90Mm", "accuracy, P90 (mm)", -1, 0.03, 0.1, 2));
    s.push(spec("accP95Mm", "accuracy, P95 (mm)", -1, 0.03, 0.1, 2));
    s.push(pct("within25.4mm", "points within 1 inch (%)", 1));
    s.push(pct("within12.7mm", "points within 1/2 inch (%)", 1));
    for t in metrics::MM_THRESHOLDS {
        s.push(pct(&format!("completeness@{t}mm"), &format!("completeness at {t} mm (%)"), 1));
    }
    s.push(pct("fscore@25.4mm", "F-score at 1 inch (%)", 1));
    s.push(pct("outlierRate", "outlier rate (%)", -1));
    s.push(spec("points", "points", 0, 0.0, 0.0, 0));
    s.push(spec("accMedianPx", "accuracy, median (px at subject)", -1, 0.03, 0.01, 3));
    s.push(spec("accP90Px", "accuracy, P90 (px at subject)", -1, 0.03, 0.02, 3));
    s.push(spec("accMedianPermille", "accuracy, median (permille of path radius)", -1, 0.03, 0.005, 4));
    for t in thresholds {
        s.push(pct(&format!("fscore@{t}px"), &format!("F-score at {t} px (%)"), 1));
    }
    s.push(spec("icp.accMedianMm", "after ICP re-fit: accuracy, median (mm)", -1, 0.03, 0.05, 2));
    s.push(spec("icp.accP90Mm", "after ICP re-fit: accuracy, P90 (mm)", -1, 0.03, 0.1, 2));
    s.push(pct("icp.within25.4mm", "after ICP re-fit: within 1 inch (%)", 1));
    s.push(pct("icp.fscore@25.4mm", "after ICP re-fit: F-score at 1 inch (%)", 1));
    s.push(spec("cloudScaleBiasPct", "cloud scale bias found by ICP (%)", 0, 0.0, 0.0, 3));
    s.push(spec("icpShiftMedianMm", "cloud shift found by ICP, median (mm)", 0, 0.0, 0.0, 2));
    for r in render::Region::ALL {
        if runs.iter().any(|m| get(m, &format!("truthSamples.{}", r.key())).is_some_and(|n| n > 0.0)) {
            s.push(pct(&format!("completeness@25.4mm.{}", r.key()), &format!("{}: completeness at 1 inch (%)", r.key()), 1));
            s.push(pct(&format!("within25.4mm.{}", r.key()), &format!("{}: points within 1 inch (%)", r.key()), 1));
            s.push(spec(&format!("accP90Mm.{}", r.key()), &format!("{}: accuracy, P90 (mm)", r.key()), -1, 0.03, 0.1, 2));
        }
    }
    s.push(spec("meanReprojPx", "mean reprojection (px)", -1, 0.03, 0.01, 3));
    stages(&mut s);
    s
}

fn cell(a: &Option<Agg>, sp: &Spec, repeats: usize) -> String {
    match a {
        None => "n/a".into(),
        Some(a) if repeats > 1 => format!("{:.*} ±{:.*}", sp.digits, sp.scale * a.mean, sp.digits, sp.scale * (a.max - a.min) / 2.0),
        Some(a) => format!("{:.*}", sp.digits, sp.scale * a.mean),
    }
}

/// Difference to the baseline and whether it is better, worse or inside the noise: the larger of
/// the two spreads between repeats, the metric's relative floor and its absolute floor.
fn judge(base: &Option<Agg>, other: &Option<Agg>, sp: &Spec) -> (String, &'static str) {
    let (Some(a), Some(b)) = (base, other) else { return ("".into(), "") };
    let delta = sp.scale * (b.mean - a.mean);
    let noise = (sp.scale * (a.max - a.min)).max(sp.scale * (b.max - b.min)).max(sp.rel * (sp.scale * a.mean).abs()).max(sp.abs);
    let word = if sp.dir == 0 {
        ""
    } else if delta.abs() <= noise {
        "within noise"
    } else if (delta > 0.0) == (sp.dir > 0) {
        "better"
    } else {
        "worse"
    };
    (format!("{:+.*}", sp.digits, delta), word)
}

fn inches(mm: f64) -> String {
    format!("{:.2} mm ({:.3} in)", mm, mm / INCH_MM)
}

/// The plain sub-inch verdict for one binary on one scene, from its worst repeat.
fn verdict(runs: &[Metrics]) -> (String, Value) {
    let (Some(med), Some(p90), Some(within)) = (agg(runs, "accMedianMm"), agg(runs, "accP90Mm"), agg(runs, "within25.4mm")) else {
        return ("no result: nothing to score".into(), json!({ "subInch": "no result" }));
    };
    let (med, p90, within) = (med.max, p90.max, within.min);
    let (level, text) = if p90 <= INCH_MM {
        ("at 90%", "sub-inch at 90% of points".to_string())
    } else if med <= INCH_MM {
        ("at median only", format!("sub-inch at the median only: P90 misses by {:.1} mm", p90 - INCH_MM))
    } else {
        ("no", format!("NOT sub-inch: median misses by {:.1} mm, P90 by {:.1} mm", med - INCH_MM, p90 - INCH_MM))
    };
    (text, json!({ "subInch": level, "within1InchWorst": within, "accMedianMmWorst": med, "accP90MmWorst": p90, "p90MissMm": (p90 - INCH_MM).max(0.0), "medianMissMm": (med - INCH_MM).max(0.0) }))
}

/// Regions of a rendered scene, worst first by the share of their points within an inch.
fn worst_regions(runs: &[Metrics]) -> String {
    let mut v: Vec<(f64, String)> = render::Region::ALL
        .iter()
        .filter_map(|r| {
            let within = agg(runs, &format!("within25.4mm.{}", r.key()))?.min;
            let compl = agg(runs, &format!("completeness@25.4mm.{}", r.key())).map_or(f64::NAN, |a| a.min);
            Some((within.min(compl), format!("{} ({:.0}% within, {:.0}% complete)", r.key(), 100.0 * within, 100.0 * compl)))
        })
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v.iter().take(2).map(|x| x.1.clone()).collect::<Vec<_>>().join("; ")
}

fn markdown(o: &Opts, cards: &[Card], seconds: f64) -> String {
    let mut md = String::from("# sight bench scorecard\n\n");
    for b in &o.bins {
        md += &format!("- `{}`: {}{}{}\n", b.label, plain(&b.path), if b.extra.is_empty() { String::new() } else { format!(", engine flags `{}`", b.extra.join(" ")) }, if b.divisor > 1 { format!(", frames shrunk {}x", b.divisor) } else { String::new() });
    }
    md += &format!("- {} repeat(s) of every run; cells are the mean ± half the range between repeats; whole suite took {:.0} s\n\n", o.repeats, seconds);
    let metric: Vec<&Card> = cards.iter().filter(|c| c.kind != "real").collect();
    if !metric.is_empty() {
        md += "## Sub-inch verdict (ground truth in millimetres)\n\nWorst repeat of each binary. A point's error is its distance to the true surface after aligning the reconstruction to the reference camera positions only (no fitting of the cloud to the truth).\n\n";
        md += "| scene | binary | GSD | within 1 in | within 1/2 in | median error | P90 error | complete at 1 in | verdict | weakest regions |\n|---|---|---|---|---|---|---|---|---|---|\n";
        for c in &metric {
            for (label, runs) in &c.rows {
                let f = |k: &str, worst_low: bool| agg(runs, k).map(|a| if worst_low { a.min } else { a.max });
                let p = |v: Option<f64>| v.map_or("n/a".to_string(), |v| format!("{:.1}%", 100.0 * v));
                let mm = |v: Option<f64>| v.map_or("n/a".to_string(), inches);
                let fails: Vec<&str> = runs.iter().filter_map(|m| m.get("failed").and_then(Value::as_str)).collect();
                let mut text = verdict(runs).0;
                if !fails.is_empty() {
                    text += &format!(" ({} of {} runs FAILED: {})", fails.len(), runs.len(), fails[0]);
                }
                md += &format!("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n", c.name, label, f("gsdMm", false).map_or("n/a".into(), |g| format!("{g:.1} mm/px")), p(f("within25.4mm", true)), p(f("within12.7mm", true)), mm(f("accMedianMm", false)), mm(f("accP90Mm", false)), p(f("completeness@25.4mm", true)), text, worst_regions(runs));
            }
        }
        md += "\n";
    }
    for c in cards {
        let kind = match c.kind {
            "eth3d" => "laser-scan ground truth",
            "synthetic" => "rendered, exact ground truth",
            _ => "no ground truth: repeatability",
        };
        md += &format!("## {} ({kind})\n\n{}\n\n", c.name, c.about);
        for n in &c.notes {
            md += &format!("- {n}\n");
        }
        if c.kind == "real" {
            md += "\n**This measures repeatability, not absolute accuracy.** Odd and even frames are reconstructed independently and compared; an error both halves share (a wrong focal length, a bowed model, a wrong scale) does not show here.\n";
        }
        let all: Vec<Metrics> = c.rows.iter().flat_map(|r| r.1.iter().cloned()).collect();
        md += "\n| metric |";
        let mut rule = String::from("|---|");
        for (i, (label, _)) in c.rows.iter().enumerate() {
            md += &format!(" {label} |");
            rule += "---|";
            if i > 0 {
                md += &format!(" Δ vs {} | |", c.rows[0].0);
                rule += "---|---|";
            }
        }
        md += &format!("\n{rule}\n");
        for sp in specs(c.kind, &o.thresholds, &all) {
            let aggs: Vec<Option<Agg>> = c.rows.iter().map(|r| agg(&r.1, &sp.key)).collect();
            if aggs.iter().all(Option::is_none) {
                continue;
            }
            md += &format!("| {} |", sp.label);
            for (i, a) in aggs.iter().enumerate() {
                md += &format!(" {} |", cell(a, &sp, o.repeats));
                if i > 0 {
                    let (d, w) = judge(&aggs[0], a, &sp);
                    md += &format!(" {d} | {w} |");
                }
            }
            md += "\n";
        }
        for (label, runs) in &c.rows {
            for (i, m) in runs.iter().enumerate() {
                for key in ["failed", "cloudProblem", "halvesProblem", "icpProblem"] {
                    if let Some(why) = m.get(key).and_then(Value::as_str) {
                        md += &format!("\n- `{label}` repeat {}: {key}: {why}", i + 1);
                    }
                }
            }
        }
        md += "\n\n";
    }
    md
}

pub fn run(argv: &[String]) -> R<Value> {
    if argv.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(Value::Null);
    }
    let o = parse_opts(argv)?;
    let t0 = Instant::now();
    std::fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let say = |s: String| eprintln!("[bench {:6.0}s] {s}", t0.elapsed().as_secs_f64());
    let run_dir = |data: &str, bin: &BinSpec, rep: usize, part: &str| o.out.join("runs").join(data.replace(['/', ' ', '+'], "_")).join(&bin.label).join(format!("r{}{part}", rep + 1));
    let tidy = |dir: &Path| {
        if o.keep_runs {
            return;
        }
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                if !matches!(e.file_name().to_str(), Some("result.json" | "engine.log")) {
                    let _ = if e.path().is_dir() { std::fs::remove_dir_all(e.path()) } else { std::fs::remove_file(e.path()) };
                }
            }
        }
    };
    let mut cards: Vec<Card> = vec![];

    for dir in &o.eth3d {
        say(format!("eth3d: loading {}", dir.display()));
        let sc = eth3d::Eth3dScene::load(dir)?;
        let observed = |p: &V3| sc.observed(p);
        let px_m = sc.gsd_m * o.eth3d_divisor as f64;
        let truth = Truth { surface: &sc.scan, samples: &sc.samples, regions: None, cams: &sc.cams, px_m, thresholds_px: &o.thresholds, outlier_m: 0.1, observed: Some(&observed) };
        let about = format!("ETH3D `{}`: {} DSLR photos ({}x{}, fed at 1/{} size), laser scan of {} points in metres; {} scan cells (5 mm) seen by two or more photos are the completeness set. Mean pixel footprint on the surface {:.2} mm at full size.", sc.name, sc.images.len(), sc.intr[0], sc.intr[1], o.eth3d_divisor, sc.scan_points, sc.samples.len(), 1000.0 * sc.gsd_m);
        for with_k in [false, true] {
            let name = format!("eth3d/{}{}", sc.name, if with_k { " +K" } else { "" });
            let mut card = Card { name: name.clone(), kind: "eth3d", about: about.clone(), notes: sc.files.iter().map(|f| format!("file: {f}")).collect(), rows: vec![] };
            card.notes.insert(0, if with_k { "engine given the dataset's intrinsics (`--intrinsics`), nothing else".to_string() } else { "engine given the photos only: no intrinsics, no poses, no scale".to_string() });
            for bin in &o.bins {
                let d = o.eth3d_divisor * bin.divisor;
                let base = o.cache.join("eth3d-frames").join(&sc.name).join(format!("div{d}"));
                prepare_frames(&sc.images, &base.join("frames"), d, Some([sc.intr[0] as usize, sc.intr[1] as usize]))?;
                let kfile = base.join("intrinsics.json");
                std::fs::write(&kfile, sc.intrinsics_json(d).to_string()).map_err(|e| format!("{}: {e}", kfile.display()))?;
                let extra = if with_k { vec!["--intrinsics".to_string(), plain(&kfile)] } else { vec![] };
                let mut runs = vec![];
                for rep in 0..o.repeats {
                    say(format!("{name}: {} repeat {}", bin.label, rep + 1));
                    let out = run_dir(&name, bin, rep, "");
                    let mut run = run_engine(bin, &base.join("frames"), &out, &extra);
                    put(&mut run.m, "gsdMm", 1000.0 * sc.gsd_m * d as f64);
                    if let Some(f) = run.focal {
                        let want = 0.5 * (sc.intr[2] + sc.intr[3]) / d as f64;
                        put(&mut run.m, "focalErrPct", 100.0 * (f / want - 1.0));
                        put(&mut run.m, "focalAbsErrPct", 100.0 * (f / want - 1.0).abs());
                    }
                    let mut m = std::mem::take(&mut run.m);
                    score_metric(&truth, &run, &mut m);
                    tidy(&out);
                    runs.push(m);
                }
                card.rows.push((bin.label.clone(), runs));
            }
            cards.push(card);
        }
    }

    for name in &o.scenes {
        let frames = o.frames.unwrap_or_else(|| render::default_frames(name));
        let scene = render::build(name, o.seed, o.width, frames)?;
        let dir = o.cache.join("scenes").join(format!("{name}-seed{}-w{}-n{frames}-v{}", o.seed, o.width, render::RENDER_VERSION));
        let t = Instant::now();
        let cached = dir.join("done").is_file().then(|| render::read_samples_ply(&dir.join("gt_surface.ply"))).flatten();
        let samples = cached.unwrap_or_else(|| scene.surface_samples(scene.sample_spacing()));
        let native = render::ensure_rendered(&scene, &dir, &samples)?;
        say(format!("synthetic/{name}: {} frames, {} truth samples ({:.1} s to render or find cached)", frames, samples.len(), t.elapsed().as_secs_f64()));
        let st = SceneTruth::new(&scene, &samples);
        let truth = st.truth(&scene, scene.gsd(), &o.thresholds);
        let mut card = Card { name: format!("synthetic/{name}"), kind: "synthetic", about: scene.about.clone(), notes: vec![format!("{} frames of {}x{}, seed {}, lens f {:.0} px, k1 {}, k2 {}; engine given the frames only", frames, scene.intr.w, scene.intr.h, o.seed, scene.intr.f, scene.intr.k1, scene.intr.k2), format!("\"px\" is one pixel's footprint on the subject at the rendered size: {:.2} mm", 1000.0 * scene.gsd())], rows: vec![] };
        for bin in &o.bins {
            let fed = if bin.divisor > 1 {
                let d = dir.join(format!("frames_div{}", bin.divisor));
                prepare_frames(&list_frames(&native)?, &d, bin.divisor, None)?;
                d
            } else {
                native.clone()
            };
            let mut runs = vec![];
            for rep in 0..o.repeats {
                say(format!("synthetic/{name}: {} repeat {}", bin.label, rep + 1));
                let out = run_dir(&card.name, bin, rep, "");
                let mut run = run_engine(bin, &fed, &out, &[]);
                put(&mut run.m, "gsdMm", 1000.0 * scene.gsd() * bin.divisor as f64);
                if let Some(f) = run.focal {
                    let want = scene.intr.f / bin.divisor as f64;
                    put(&mut run.m, "focalErrPct", 100.0 * (f / want - 1.0));
                    put(&mut run.m, "focalAbsErrPct", 100.0 * (f / want - 1.0).abs());
                }
                let mut m = std::mem::take(&mut run.m);
                score_metric(&truth, &run, &mut m);
                tidy(&out);
                runs.push(m);
            }
            card.rows.push((bin.label.clone(), runs));
        }
        cards.push(card);
    }

    for dir in &o.real {
        let all = list_frames(dir)?;
        if all.len() < 12 {
            return Err(format!("{}: {} frames; the odd/even comparison needs at least 12", dir.display(), all.len()));
        }
        let name = format!("real/{}", stem(dir));
        let index: std::collections::HashMap<String, usize> = all.iter().enumerate().map(|(i, p)| (stem(p), i)).collect();
        let mut card = Card { name: name.clone(), kind: "real", about: format!("{} frames from {}", all.len(), plain(dir)), notes: vec!["\"px at subject\" is one pixel's footprint at the median viewing distance, for the frames as fed to that binary".into()], rows: vec![] };
        for bin in &o.bins {
            let base = o.cache.join("real-frames").join(stem(dir)).join(format!("div{}", bin.divisor));
            let parts: Vec<(&str, Vec<PathBuf>)> = vec![("all", all.clone()), ("even", all.iter().step_by(2).cloned().collect()), ("odd", all.iter().skip(1).step_by(2).cloned().collect())];
            for (part, files) in &parts {
                prepare_frames(files, &base.join(part), bin.divisor, None)?;
            }
            let size = crate::imgsize::image_size(&plain(&list_frames(&base.join("all"))?[0]))?;
            let mut runs = vec![];
            for rep in 0..o.repeats {
                say(format!("{name}: {} repeat {} (all frames, then each half)", bin.label, rep + 1));
                let out = run_dir(&name, bin, rep, "");
                let full = run_engine(bin, &base.join("all"), &out, &[]);
                tidy(&out);
                let mut m = full.m.clone();
                put(&mut m, "viewsRegistered", full.cams.len() as f64);
                put(&mut m, "viewsRegisteredShare", full.cams.len() as f64 / all.len() as f64);
                let mut halves = vec![];
                let mut registered = 0;
                for part in ["even", "odd"] {
                    let out = run_dir(&name, bin, rep, &format!("-{part}"));
                    let h = run_engine(bin, &base.join(part), &out, &[]);
                    tidy(&out);
                    registered += h.cams.len();
                    put(&mut m, &format!("wallSeconds.{part}"), get(&h.m, "wallSeconds").unwrap_or(f64::NAN));
                    halves.push(real::Half { cams: h.cams.iter().filter_map(|c| index.get(&c.id).map(|i| (*i, c.center))).collect(), cloud: h.cloud });
                }
                put(&mut m, "halfRegisteredShare", registered as f64 / all.len() as f64);
                let focal = full.focal.unwrap_or(1.2 * size[0].max(size[1]));
                match real::score_halves(&halves[0], &halves[1], focal, &o.thresholds) {
                    Ok(more) => m.extend(more),
                    Err(e) => {
                        m.insert("halvesProblem".into(), json!(e));
                    }
                }
                runs.push(m);
            }
            card.rows.push((bin.label.clone(), runs));
        }
        cards.push(card);
    }

    let seconds = t0.elapsed().as_secs_f64();
    let md = markdown(&o, &cards, seconds);
    let card_json: Vec<Value> = cards
        .iter()
        .map(|c| {
            let rows: Vec<Value> = c
                .rows
                .iter()
                .map(|(label, runs)| {
                    let mut keys: Vec<&String> = vec![];
                    for m in runs {
                        for k in m.keys() {
                            if !keys.contains(&k) {
                                keys.push(k);
                            }
                        }
                    }
                    let summary: Metrics = keys.iter().filter_map(|k| agg(runs, k).map(|a| ((*k).clone(), json!({ "mean": a.mean, "min": a.min, "max": a.max })))).collect();
                    let mut row = json!({ "bin": label, "summary": summary, "runs": runs });
                    if c.kind != "real" {
                        let (text, v) = verdict(runs);
                        row["verdict"] = json!({ "text": text, "detail": v, "weakestRegions": worst_regions(runs) });
                    }
                    row
                })
                .collect();
            json!({ "scene": c.name, "kind": c.kind, "about": c.about, "notes": c.notes, "measures": if c.kind == "real" { "repeatability between interleaved halves, not absolute accuracy" } else { "distance to ground truth in millimetres" }, "rows": rows })
        })
        .collect();
    let bins: Vec<Value> = o.bins.iter().map(|b| json!({ "label": b.label, "path": plain(&b.path), "engineArgs": b.extra, "frameDivisor": b.divisor })).collect();
    let card = json!({ "version": 1, "repeats": o.repeats, "seed": o.seed, "width": o.width, "thresholdsPx": o.thresholds, "inchMm": INCH_MM, "totalSeconds": seconds, "bins": bins, "scenes": card_json });
    let (jpath, mpath) = (o.out.join("scorecard.json"), o.out.join("scorecard.md"));
    std::fs::write(&jpath, serde_json::to_string_pretty(&card).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", jpath.display()))?;
    std::fs::write(&mpath, &md).map_err(|e| format!("{}: {e}", mpath.display()))?;
    eprintln!("\n{md}");
    Ok(json!({ "ok": true, "scorecard": plain(&jpath), "markdown": plain(&mpath), "seconds": seconds }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(vals: &[f64]) -> Vec<Metrics> {
        vals.iter().map(|v| [("x".to_string(), json!(v))].into_iter().collect()).collect()
    }

    #[test]
    fn differences_inside_the_spread_are_noise_and_the_direction_decides_better_or_worse() {
        let lower = spec("x", "x", -1, 0.05, 0.1, 2);
        let (a, slower, close) = (agg(&runs(&[10.0, 10.4]), "x"), agg(&runs(&[12.0, 12.2]), "x"), agg(&runs(&[10.5, 10.6]), "x"));
        assert_eq!(judge(&a, &slower, &lower).1, "worse");
        assert_eq!(judge(&slower, &a, &lower).1, "better");
        assert_eq!(judge(&a, &close, &lower).1, "within noise");
        let higher = spec("x", "x", 1, 0.0, 0.3, 1);
        assert_eq!(judge(&a, &slower, &higher).1, "better");
        assert_eq!(judge(&a, &None, &higher).1, "");
    }

    #[test]
    fn verdict_uses_the_worst_repeat_and_does_not_round_towards_a_pass() {
        let mk = |med: f64, p90: f64, within: f64| -> Metrics { [("accMedianMm".to_string(), json!(med)), ("accP90Mm".to_string(), json!(p90)), ("within25.4mm".to_string(), json!(within))].into_iter().collect() };
        assert_eq!(verdict(&[mk(4.0, 20.0, 0.95), mk(4.0, 25.4, 0.9)]).1["subInch"], "at 90%");
        // 25.41 mm is not an inch, and one bad repeat decides.
        assert_eq!(verdict(&[mk(4.0, 20.0, 0.95), mk(4.0, 25.41, 0.9)]).1["subInch"], "at median only");
        let (text, v) = verdict(&[mk(30.0, 90.0, 0.4)]);
        assert_eq!(v["subInch"], "no");
        assert!(text.contains("median misses by 4.6 mm"), "{text}");
        assert_eq!(verdict(&[Map::new()]).1["subInch"], "no result");
    }

    #[test]
    fn reads_the_focal_length_from_the_notes_and_binary_ply_vertices() {
        let notes = vec!["sfm: start focal 1900.0 px".to_string(), "bundle adjustment: 60 views, focal 1418.9 px, k1 -0.04".to_string(), "dense: 5 px steps".to_string()];
        assert_eq!(focal_from_notes(&notes), Some(1418.9));
        assert_eq!(focal_from_notes(&["no such thing".to_string()]), None);
        let dir = std::env::temp_dir().join(format!("sight-bench-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cloud.ply");
        let mut buf = b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n".to_vec();
        for p in [[1.0f32, 2.0, 3.0], [-4.0, 5.5, 6.25]] {
            for v in p.iter().chain([0.0f32, 0.0, 1.0].iter()) {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf.extend_from_slice(&[9, 9, 9]);
        }
        std::fs::write(&path, buf).unwrap();
        assert_eq!(read_ply_xyz(&path).unwrap(), vec![[1.0, 2.0, 3.0], [-4.0, 5.5, 6.25]]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flags_attach_to_the_binary_before_them() {
        let exe = std::env::current_exe().unwrap().to_string_lossy().into_owned();
        let argv: Vec<String> = ["--bin", &format!("main={exe}"), "--bin", &format!("half={exe}"), "--frame-scale", "0.5", "--engine-args", "--max-frames 40", "--scenes", "tower", "--repeats", "3"].iter().map(|s| s.to_string()).collect();
        let o = parse_opts(&argv).unwrap();
        assert_eq!((o.bins[0].label.as_str(), o.bins[0].divisor, o.bins[0].extra.len()), ("main", 1, 0));
        assert_eq!((o.bins[1].label.as_str(), o.bins[1].divisor), ("half", 2));
        assert_eq!(o.bins[1].extra, vec!["--max-frames", "40"]);
        assert_eq!((o.scenes.len(), o.repeats), (1, 3));
        let twice: Vec<String> = argv[..2].iter().chain(argv[..2].iter()).cloned().collect();
        assert!(parse_opts(&twice).is_err(), "duplicate labels");
        assert!(parse_opts(&["--scenes".to_string(), "tower".to_string()]).is_err(), "no binary");
    }
}
