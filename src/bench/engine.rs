//! Frame preparation and the external engine process boundary.
use super::metrics::{PosedCam, Truth};
use super::{eth3d, metrics, plain, put, render, stem, BinSpec, Metrics, R};
use crate::geom::V3;
use crate::json::{json, Map, Value};
use crate::scheduler::prelude::*;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub fn read_ply_xyz(path: &Path) -> R<Vec<[f32; 3]>> {
    let data = std::fs::read(path).map_err(|e| crate::Error::io(path, e))?;
    let bad = |why: &str| format!("{}: {why}", path.display());
    let header = crate::ply::Header::read(&data[..]).map_err(|e| bad(&e.to_string()))?;
    if header.format != "binary_little_endian" || header.vi != 0 {
        return Err(crate::Error::InvalidInput(bad("expected binary little-endian PLY with vertices first")));
    }
    let vertex = &header.elements[header.vi];
    let offsets = header.xyz.map(|i| &vertex.props[i]);
    if offsets.iter().any(|p| p.kind != crate::ply::Scalar::F32) {
        return Err(crate::Error::InvalidInput(bad("x, y, z are not 32-bit floats")));
    }
    let end = vertex.end_offset(header.body_start).map_err(bad)?;
    let body = data.get(header.body_start..end).ok_or_else(|| bad("truncated PLY vertices"))?;
    let stride = vertex.stride().ok_or_else(|| bad("invalid vertex stride"))?;
    Ok(body
        .par_chunks_exact(stride)
        .map(|record| offsets.map(|p| p.kind.read(&record[p.offset..]) as f32))
        .filter(|p| p.iter().all(|v| v.is_finite()))
        .collect())
}

fn focal_from_notes(notes: &[String]) -> Option<f64> {
    notes.iter().rev().find_map(|n| {
        n.rmatch_indices("focal ").find_map(|(i, _)| {
            let rest = &n[i + 6..];
            let num: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
            let tail =
                rest[num.len()..].trim_start_matches(|c: char| c == '/' || c == '.' || c.is_ascii_digit());
            if tail.trim_start().starts_with("px") {
                num.parse::<f64>().ok()
            } else {
                None
            }
        })
    })
}

pub(super) struct EngineRun {
    pub(super) cams: Vec<PosedCam>,
    pub(super) cloud: Vec<[f32; 3]>,
    pub(super) focal: Option<f64>,
    pub(super) m: Metrics,
}

pub(super) fn run_engine(bin: &BinSpec, frames: &Path, out: &Path, extra: &[String]) -> EngineRun {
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
    let done = std::process::Command::new(&bin.path)
        .arg("auto")
        .arg("--input")
        .arg(frames)
        .arg("--out")
        .arg(out)
        .args(&bin.extra)
        .args(extra)
        .output();
    put(&mut run.m, "harnessSeconds", t0.elapsed().as_secs_f64());
    let done = match done {
        Ok(d) => d,
        Err(e) => return fail(run, format!("{}: {e}", bin.path.display())),
    };
    let _ = std::fs::write(out.join("engine.log"), [&done.stdout[..], &done.stderr[..]].concat());
    let text = match std::fs::read_to_string(out.join("result.json")) {
        Ok(t) => t,
        Err(_) => {
            return fail(
                run,
                format!(
                    "the engine wrote no result.json ({}): {}",
                    done.status,
                    String::from_utf8_lossy(&done.stdout).chars().take(300).collect::<String>()
                ),
            )
        }
    };
    let v: Value = match crate::json::from_str(&text) {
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
    let notes: Vec<String> = rt["notes"]
        .as_array()
        .map(|a| a.iter().filter_map(|n| n.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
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
        let q: Vec<f64> =
            c["qxyzw"].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
        let r_c2w = (q.len() == 4).then(|| eth3d::quat_to_rot([q[3], q[0], q[1], q[2]]));
        run.cams.push(PosedCam { id: id.to_string(), center, r_c2w });
    }
    if v["status"].as_str() == Some("unavailable") || run.cams.is_empty() {
        let why = v["reason"].as_str().unwrap_or("the engine returned no cameras").to_string();
        return fail(run, why);
    }
    let ply = v["geometry"]["path"]
        .as_str()
        .map(PathBuf::from)
        .map(|p| if p.is_absolute() { p } else { out.join(p) })
        .filter(|p| p.is_file())
        .unwrap_or_else(|| out.join("dense.ply"));
    match read_ply_xyz(&ply) {
        Ok(c) => run.cloud = c,
        Err(e) => {
            run.m.insert("cloudProblem".into(), json!(e));
        }
    }
    put(&mut run.m, "points", run.cloud.len() as f64);
    run
}

pub(super) fn prepare_frames(
    src: &[PathBuf],
    dest: &Path,
    divisor: usize,
    crop: Option<[usize; 2]>,
) -> R<()> {
    if dest.join(".done").is_file() {
        return Ok(());
    }
    let _ = std::fs::remove_dir_all(dest);
    std::fs::create_dir_all(dest).map_err(|e| crate::Error::io(dest, e))?;
    src.par_iter()
        .map(|p| {
            if divisor <= 1 && crop.is_none() {
                let name = p.file_name().ok_or("frame without a name")?;
                return std::fs::copy(p, dest.join(name)).map(|_| ()).map_err(|e| crate::Error::io(p, e));
            }
            let mut img = crate::image::load(&plain(p))?;
            if let Some([w, h]) = crop.filter(|c| c[0] < img.w || c[1] < img.h) {
                let (w, h) = (w.min(img.w), h.min(img.h));
                let px: Vec<u8> =
                    (0..h).flat_map(|y| img.px[y * img.w * 3..(y * img.w + w) * 3].iter().copied()).collect();
                img = crate::image::Img { w, h, px };
            }
            render::save_jpeg(&render::shrink(&img, divisor), &dest.join(format!("{}.jpg", stem(p))), 92)
        })
        .collect::<R<Vec<()>>>()?;
    std::fs::write(dest.join(".done"), b"ok").map_err(|e| crate::Error::io(dest, e))
}

pub(super) fn list_frames(dir: &Path) -> R<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && matches!(
                    p.extension().and_then(|e| e.to_str()).map(str::to_lowercase).as_deref(),
                    Some("jpg" | "jpeg" | "png")
                )
        })
        .collect();
    v.sort();
    Ok(v)
}

/// Reference values at the resolution actually passed to the engine.
pub(super) struct Calibration {
    pub(super) gsd_mm: f64,
    pub(super) focal_px: f64,
}

impl EngineRun {
    pub(super) fn score(self, truth: &Truth, reference: Calibration) -> Metrics {
        let Self { cams, cloud, focal, mut m } = self;
        put(&mut m, "gsdMm", reference.gsd_mm);
        if let Some(f) = focal {
            let error = f / reference.focal_px - 1.0;
            put(&mut m, "focalErrPct", 100.0 * error);
            put(&mut m, "focalAbsErrPct", 100.0 * error.abs());
        }
        if let Some(sim) = metrics::score_cameras(truth, &cams, &mut m) {
            if !cloud.is_empty() {
                let aligned: Vec<[f32; 3]> = cloud.par_iter().map(|p| sim.apply32(p)).collect();
                metrics::score_cloud(truth, &aligned, &mut m);
            }
        } else {
            m.entry("failed".into())
                .or_insert(json!("too few registered cameras to align with the reference"));
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_focal_length_from_the_notes_and_binary_ply_vertices() {
        let notes = vec![
            "sfm: start focal 1900.0 px".to_string(),
            "bundle adjustment: 60 views, focal 1418.9 px, k1 -0.04".to_string(),
            "dense: 5 px steps".to_string(),
        ];
        assert_eq!(focal_from_notes(&notes), Some(1418.9));
        let both = vec![
            "self-calibrated focal 396.8 px".to_string(),
            "bundle adjustment: focal 999.7/999.5 px, k1 -0.04".to_string(),
        ];
        assert_eq!(focal_from_notes(&both), Some(999.7));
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
}
