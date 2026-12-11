//! Dense-stage benchmark: `cargo run --release --example dense_bench -- <frames dir> <cache.json> <out dir>
//! [--quality draft|standard|high|ultra] [--width N] [--views N] [--ply]`.
//!
//! Runs ingest, features, SfM and bundle adjustment once and keeps the sparse model in `cache.json`, then
//! times the dense stage alone. Every ninth registered view is held out of the dense stage; the cloud is
//! drawn into each held-out view with a z-buffer and compared with that photo (colour) and with the sparse
//! tracks seen there (depth). Prints one JSON object.
//!
//! With `synthetic` as the frames dir it renders a scene of known geometry instead (a textured yard with a
//! low-texture lawn, a tower and a box under an empty sky, 36 views at 1920x1080 with exact poses) and
//! reports each point's distance to the true surface and how much of the true surface the cloud reaches.

use serde_json::{json, Value};
use sight::auto_types::{write_ply, AutoArgs, CameraPose, DenseCloud, IngestedPacket, SparseModel, Track3D};
use sight::dense::{reconstruct_dense_with, DenseOptions, DenseQuality};
use sight::image::{load, save_png, Img};
use rayon::prelude::*;
use sight::auto_types::FrameEntry;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn floats<const N: usize>(v: &Value) -> [f64; N] {
    std::array::from_fn(|i| v[i].as_f64().unwrap_or(0.0))
}

fn model_json(model: &SparseModel) -> Value {
    json!({
        "frame": model.frame,
        "meanReprojPx": model.mean_reproj_px,
        "poses": model.poses.iter().map(|p| json!({
            "frameIdx": p.frame_idx, "id": p.id, "r": p.r_w2c, "t": p.t_w2c, "focal": p.focal, "cx": p.cx, "cy": p.cy,
            "k1": p.k1, "k2": p.k2, "p1": p.p1, "p2": p.p2, "cov": p.cov_center, "registered": p.registered,
        })).collect::<Vec<_>>(),
        "tracks": model.tracks.iter().map(|t| json!({ "xyz": t.xyz, "rgb": t.rgb, "cov": t.cov, "obs": t.obs })).collect::<Vec<_>>(),
    })
}

fn model_from(v: &Value) -> SparseModel {
    let poses = v["poses"].as_array().unwrap().iter().map(|p| CameraPose {
        frame_idx: p["frameIdx"].as_u64().unwrap() as usize,
        id: p["id"].as_str().unwrap().into(),
        r_w2c: floats(&p["r"]),
        t_w2c: floats(&p["t"]),
        focal: p["focal"].as_f64().unwrap(),
        cx: p["cx"].as_f64().unwrap(),
        cy: p["cy"].as_f64().unwrap(),
        k1: p["k1"].as_f64().unwrap(),
        k2: p["k2"].as_f64().unwrap(),
        p1: p["p1"].as_f64().unwrap(),
        p2: p["p2"].as_f64().unwrap(),
        cov_center: floats(&p["cov"]),
        registered: p["registered"].as_bool().unwrap(),
    });
    let tracks = v["tracks"].as_array().unwrap().iter().map(|t| Track3D {
        xyz: floats(&t["xyz"]),
        rgb: floats::<3>(&t["rgb"]).map(|c| c as u8),
        cov: floats(&t["cov"]),
        obs: t["obs"].as_array().unwrap().iter().map(|o| (o[0].as_u64().unwrap() as usize, o[1].as_u64().unwrap() as usize)).collect(),
        ..Track3D::default()
    });
    SparseModel {
        poses: poses.collect(),
        tracks: tracks.collect(),
        frame: serde_json::from_value(v["frame"].clone()).unwrap_or_default(),
        mean_reproj_px: v["meanReprojPx"].as_f64().unwrap_or(0.0),
        ..SparseModel::default()
    }
}

fn sparse(packet: &IngestedPacket, cache: &Path) -> SparseModel {
    if let Ok(text) = std::fs::read_to_string(cache) {
        return model_from(&serde_json::from_str(&text).unwrap());
    }
    let (features, matches) = sight::features::extract_and_match(packet).unwrap();
    let mut model = sight::sfm::reconstruct_sparse(packet, &features, &matches).unwrap();
    sight::ba::bundle_adjust(packet, &mut model).unwrap();
    let _ = sight::fusion::fuse_multimodal(packet, &mut model);
    std::fs::write(cache, serde_json::to_string(&model_json(&model)).unwrap()).unwrap();
    model
}

struct Held {
    cover: f64,
    colour: f64,
    tracks: usize,
    track_cover: f64,
    depth_median: f64,
    depth_bad: f64,
    depth_front: f64,
}

/// Draws the cloud into `pose` at `width` pixels and compares it with the photo and the sparse tracks.
fn held_out(cloud: &DenseCloud, pose: &CameraPose, photo: &Img, tracks: &[Track3D], width: usize, shot: Option<&Path>) -> Held {
    let shrink = photo.w as f64 / width as f64;
    let height = (photo.h as f64 / shrink).floor() as usize;
    let center = pose.center();
    let mut depth = vec![f32::INFINITY; width * height];
    let mut colour = vec![[0u8; 3]; width * height];
    let cell = |xyz: &[f64; 3]| {
        let [u, v] = pose.project(xyz)?;
        let (x, y) = ((u + 0.5) / shrink, (v + 0.5) / shrink);
        (x >= 0.0 && y >= 0.0 && x < width as f64 && y < height as f64).then(|| y as usize * width + x as usize)
    };
    for p in &cloud.points {
        let xyz = p.xyz.map(f64::from);
        let facing: f64 = (0..3).map(|k| f64::from(p.normal[k]) * (center[k] - xyz[k])).sum();
        if facing <= 0.0 {
            continue;
        }
        let Some(i) = cell(&xyz) else { continue };
        let z = pose.to_camera(&xyz)[2] as f32;
        if z < depth[i] {
            depth[i] = z;
            colour[i] = p.rgb;
        }
    }
    let mut covered = 0usize;
    let mut difference = 0.0;
    let mut image = Img::new(width, height, [255, 0, 255]);
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            if !depth[i].is_finite() {
                continue;
            }
            let mut sum = [0.0; 3];
            let mut count = 0.0;
            let (x0, y0) = ((x as f64 * shrink) as usize, (y as f64 * shrink) as usize);
            let (x1, y1) = ((((x + 1) as f64 * shrink) as usize).min(photo.w), (((y + 1) as f64 * shrink) as usize).min(photo.h));
            for v in y0..y1.max(y0 + 1).min(photo.h) {
                for u in x0..x1.max(x0 + 1).min(photo.w) {
                    let c = photo.get(u, v);
                    for k in 0..3 {
                        sum[k] += f64::from(c[k]);
                    }
                    count += 1.0;
                }
            }
            covered += 1;
            difference += (0..3).map(|k| (sum[k] / count - f64::from(colour[i][k])).abs()).sum::<f64>() / 3.0;
            image.set(x as i64, y as i64, colour[i]);
        }
    }
    if let Some(path) = shot {
        save_png(&image, path.to_str().unwrap()).unwrap();
    }
    let mut seen = 0usize;
    let mut errors = Vec::new();
    for t in tracks.iter().filter(|t| t.obs.iter().any(|&(f, _)| f == pose.frame_idx)) {
        let Some(i) = cell(&t.xyz) else { continue };
        seen += 1;
        if depth[i].is_finite() {
            errors.push(f64::from(depth[i]) / pose.to_camera(&t.xyz)[2] - 1.0);
        }
    }
    let n = errors.len().max(1) as f64;
    let front = errors.iter().filter(|e| **e < -0.02).count() as f64 / n;
    let bad = errors.iter().filter(|e| e.abs() > 0.02).count() as f64 / n;
    let mut magnitude: Vec<_> = errors.iter().map(|e| e.abs()).collect();
    magnitude.sort_unstable_by(f64::total_cmp);
    Held {
        cover: covered as f64 / (width * height) as f64,
        colour: difference / covered.max(1) as f64,
        tracks: seen,
        track_cover: errors.len() as f64 / seen.max(1) as f64,
        depth_median: magnitude.get(magnitude.len() / 2).copied().unwrap_or(f64::NAN),
        depth_bad: bad,
        depth_front: front,
    }
}

type P3 = [f64; 3];

const SIZE: (usize, usize) = (1920, 1080);
const FOCAL: f64 = 1600.0;
const YARD: f64 = 14.0;
const TOWER: (f64, f64) = (1.0, 4.0);
const BOX_CENTER: P3 = [3.0, 2.0, 0.75];
const BOX_HALF: P3 = [1.0, 0.75, 0.75];
const LAWN: (f64, f64, f64) = (-3.5, -1.0, 2.6);

fn hash(x: i64, y: i64, z: i64, octave: u64) -> f64 {
    let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ (z as u64).wrapping_mul(0x1656_67B1_9E37_79F9) ^ octave.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 32;
    h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 29;
    (h >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn noise(p: &P3, wavelength: f64, octave: u64) -> f64 {
    let q = p.map(|v| v / wavelength);
    let base = q.map(f64::floor);
    let f: P3 = std::array::from_fn(|k| {
        let t = q[k] - base[k];
        t * t * (3.0 - 2.0 * t)
    });
    let mut sum = 0.0;
    for corner in 0..8 {
        let o = [corner & 1, (corner >> 1) & 1, corner >> 2];
        let w: f64 = (0..3).map(|k| if o[k] == 1 { f[k] } else { 1.0 - f[k] }).product();
        sum += w * hash(base[0] as i64 + o[0] as i64, base[1] as i64 + o[1] as i64, base[2] as i64 + o[2] as i64, octave);
    }
    sum
}

fn on_lawn(p: &P3) -> bool {
    p[2].abs() < 1e-6 && (p[0] - LAWN.0).hypot(p[1] - LAWN.1) < LAWN.2
}

fn shade(p: &P3, light: f64) -> [f64; 3] {
    let mut texture = 0.0;
    let mut amplitude = 1.0;
    let mut wavelength = 1.6;
    for octave in 0..8 {
        texture += amplitude * noise(p, wavelength, octave);
        amplitude *= 0.72;
        wavelength *= 0.5;
    }
    if on_lawn(p) {
        // Mown grass: faint stripes and very little contrast at any scale.
        let stripes = (p[0] * 5.0).sin() * 2.0;
        return [70.0 + 4.0 * texture + stripes, 120.0 + 7.0 * texture + stripes, 50.0 + 3.0 * texture];
    }
    let v = (128.0 + 95.0 * texture) * light;
    [v * 1.02, v * 0.97, v * 0.9]
}

/// Nearest surface along the ray: depth and the light it receives.
fn cast(o: &P3, d: &P3) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    let mut take = |t: f64, light: f64| {
        if t > 1e-6 && best.map_or(true, |(b, _)| t < b) {
            best = Some((t, light));
        }
    };
    let at = |t: f64| -> P3 { std::array::from_fn(|k| o[k] + t * d[k]) };
    if d[2] < -1e-9 {
        let t = -o[2] / d[2];
        let p = at(t);
        if p[0].hypot(p[1]) < YARD {
            take(t, 1.0);
        }
    }
    let (a, b, c) = (d[0] * d[0] + d[1] * d[1], o[0] * d[0] + o[1] * d[1], o[0] * o[0] + o[1] * o[1] - TOWER.0 * TOWER.0);
    let disc = b * b - a * c;
    if a > 1e-12 && disc > 0.0 {
        let t = (-b - disc.sqrt()) / a;
        let p = at(t);
        if p[2] > 0.0 && p[2] < TOWER.1 {
            take(t, 0.72 + 0.28 * (0.6 * p[0] + 0.8 * p[1]) / TOWER.0);
        }
    }
    if d[2].abs() > 1e-9 {
        let t = (TOWER.1 - o[2]) / d[2];
        let p = at(t);
        if p[0].hypot(p[1]) < TOWER.0 {
            take(t, 0.95);
        }
    }
    let (mut near, mut far, mut axis) = (f64::NEG_INFINITY, f64::INFINITY, 0);
    for k in 0..3 {
        let (lo, hi) = ((BOX_CENTER[k] - BOX_HALF[k] - o[k]) / d[k], (BOX_CENTER[k] + BOX_HALF[k] - o[k]) / d[k]);
        let (lo, hi) = (lo.min(hi), lo.max(hi));
        if lo > near {
            near = lo;
            axis = k;
        }
        far = far.min(hi);
    }
    if near < far {
        take(near, [0.62, 0.8, 0.98][axis]);
    }
    best
}

/// Unsigned distance from a point to the nearest true surface.
fn surface_distance(p: &P3) -> f64 {
    let r = p[0].hypot(p[1]);
    let ground = if r <= YARD { p[2].abs() } else { p[2].hypot(r - YARD) };
    let capped = |dr: f64, dz: f64| if dr <= 0.0 && dz <= 0.0 { dr.max(dz).abs() } else { dr.max(0.0).hypot(dz.max(0.0)) };
    let tower = capped(r - TOWER.0, (p[2] - TOWER.1 / 2.0).abs() - TOWER.1 / 2.0);
    let q: P3 = std::array::from_fn(|k| (p[k] - BOX_CENTER[k]).abs() - BOX_HALF[k]);
    let outside = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2) + q[2].max(0.0).powi(2)).sqrt();
    let boxed = if outside > 0.0 { outside } else { q[0].max(q[1]).max(q[2]).abs() };
    ground.min(tower).min(boxed)
}

fn orbit(i: usize, count: usize) -> CameraPose {
    let angle = i as f64 / count as f64 * std::f64::consts::TAU;
    let radius = 9.0 + 0.8 * (3.0 * angle).sin();
    let eye = [radius * angle.cos(), radius * angle.sin(), 5.0 + 0.7 * (2.0 * angle).cos()];
    let target = [0.0, 0.0, 1.4];
    let unit = |v: P3| {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|x| x / n)
    };
    let forward = unit(std::array::from_fn(|k| target[k] - eye[k]));
    let right = unit([forward[1], -forward[0], 0.0]);
    let down = [forward[1] * right[2] - forward[2] * right[1], forward[2] * right[0] - forward[0] * right[2], forward[0] * right[1] - forward[1] * right[0]];
    let r: [f64; 9] = std::array::from_fn(|k| [right, down, forward][k / 3][k % 3]);
    let t = std::array::from_fn(|k| -(r[k * 3] * eye[0] + r[k * 3 + 1] * eye[1] + r[k * 3 + 2] * eye[2]));
    CameraPose { frame_idx: i, id: format!("s{i:03}"), r_w2c: r, t_w2c: t, focal: FOCAL, cx: (SIZE.0 - 1) as f64 / 2.0, cy: (SIZE.1 - 1) as f64 / 2.0, registered: true, ..CameraPose::default() }
}

fn ray_of(pose: &CameraPose, x: f64, y: f64) -> P3 {
    let c = [(x - pose.cx) / pose.focal, (y - pose.cy) / pose.focal, 1.0];
    let r = &pose.r_w2c;
    std::array::from_fn(|k| r[k] * c[0] + r[3 + k] * c[1] + r[6 + k] * c[2])
}

/// Renders the scene (once: frames are kept in `dir`) and returns it with exact poses and a few tracks.
fn synthetic(dir: &Path) -> (IngestedPacket, SparseModel) {
    const VIEWS: usize = 36;
    std::fs::create_dir_all(dir).unwrap();
    let mut packet = IngestedPacket::default();
    let mut model = SparseModel::default();
    for i in 0..VIEWS {
        let pose = orbit(i, VIEWS);
        let path = dir.join(format!("{}.png", pose.id));
        packet.frames.push(FrameEntry { id: pose.id.clone(), path, width: SIZE.0 as u32, height: SIZE.1 as u32, ..FrameEntry::default() });
        packet.masks.push(None);
        model.poses.push(pose);
    }
    (0..VIEWS).into_par_iter().filter(|&i| !packet.frames[i].path.is_file()).for_each(|i| {
        let pose = &model.poses[i];
        let eye = pose.center();
        let gain = 1.0 + 0.04 * hash(i as i64, 7, 7, 99);
        let mut image = Img::new(SIZE.0, SIZE.1, [0; 3]);
        for y in 0..SIZE.1 {
            for x in 0..SIZE.0 {
                let mut sum = [0.0; 3];
                for (dx, dy) in [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)] {
                    let d = ray_of(pose, x as f64 + dx, y as f64 + dy);
                    let c = match cast(&eye, &d) {
                        Some((t, light)) => shade(&std::array::from_fn(|k| eye[k] + t * d[k]), light),
                        None => [150.0 + 30.0 * d[2], 185.0 + 25.0 * d[2], 235.0],
                    };
                    for k in 0..3 {
                        sum[k] += c[k] / 4.0;
                    }
                }
                let grain = 3.0 * hash(x as i64, y as i64, i as i64, 1234);
                image.set(x as i64, y as i64, sum.map(|v| (v * gain + grain).round().clamp(0.0, 255.0) as u8));
            }
        }
        save_png(&image, packet.frames[i].path.to_str().unwrap()).unwrap();
    });
    for j in 0..400i64 {
        let view = (j as usize * 7) % VIEWS;
        let pose = &model.poses[view];
        let (x, y) = ((hash(j, 1, 0, 5) + 0.5) * SIZE.0 as f64, (hash(j, 2, 0, 5) + 0.5) * SIZE.1 as f64);
        let (eye, d) = (pose.center(), ray_of(pose, x, y));
        let Some((t, _)) = cast(&eye, &d) else { continue };
        let xyz: P3 = std::array::from_fn(|k| eye[k] + t * d[k]);
        let obs = model.poses.iter().filter(|p| p.project(&xyz).is_some_and(|[u, v]| u >= 0.0 && v >= 0.0 && u < SIZE.0 as f64 && v < SIZE.1 as f64)).map(|p| (p.frame_idx, j as usize)).collect();
        model.tracks.push(Track3D { xyz, obs, ..Track3D::default() });
    }
    (packet, model)
}

fn truth_report(cloud: &DenseCloud, model: &SparseModel) -> Value {
    let mut errors: Vec<f64> = cloud.points.par_iter().map(|p| surface_distance(&p.xyz.map(f64::from))).collect();
    let n = errors.len().max(1);
    let mean_sigma = cloud.points.iter().map(|p| f64::from(p.sigma_m)).sum::<f64>() / n as f64;
    let within_sigma = cloud.points.iter().zip(&errors).filter(|(p, e)| **e <= f64::from(p.sigma_m)).count() as f64 / n as f64;
    let within_2sigma = cloud.points.iter().zip(&errors).filter(|(p, e)| **e <= 2.0 * f64::from(p.sigma_m)).count() as f64 / n as f64;
    let rms = (errors.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt();
    let over = |limit: f64| errors.iter().filter(|e| **e > limit).count() as f64 / n as f64;
    let (o20, o50, o200) = (over(0.02), over(0.05), over(0.2));
    errors.sort_unstable_by(f64::total_cmp);
    let pick = |q: f64| errors.get(((n - 1) as f64 * q) as usize).copied();
    const TAU: f64 = 0.025;
    let mut grid: HashMap<[i32; 3], Vec<[f32; 3]>> = HashMap::new();
    for p in &cloud.points {
        grid.entry(p.xyz.map(|v| (f64::from(v) / TAU).floor() as i32)).or_default().push(p.xyz);
    }
    let reached = |p: &P3| {
        let c = p.map(|v| (v / TAU).floor() as i32);
        (0..27).any(|o| {
            grid.get(&[c[0] + o % 3 - 1, c[1] + o / 3 % 3 - 1, c[2] + o / 9 - 1]).is_some_and(|cell| cell.iter().any(|q| (0..3).map(|k| (f64::from(q[k]) - p[k]).powi(2)).sum::<f64>() < TAU * TAU))
        })
    };
    let mut counts = [[0usize; 2]; 2];
    for pose in model.poses.iter().step_by(3) {
        let eye = pose.center();
        for y in (2..SIZE.1).step_by(6) {
            for x in (2..SIZE.0).step_by(6) {
                let d = ray_of(pose, x as f64, y as f64);
                if let Some((t, _)) = cast(&eye, &d) {
                    let p: P3 = std::array::from_fn(|k| eye[k] + t * d[k]);
                    let lawn = usize::from(on_lawn(&[p[0], p[1], 0.0]) && p[2].abs() < 1e-6);
                    counts[lawn][0] += 1;
                    counts[lawn][1] += usize::from(reached(&p));
                }
            }
        }
    }
    json!({
        "errMedian": pick(0.5), "errP90": pick(0.9), "errP99": pick(0.99), "errRms": rms,
        "over0.02": o20, "over0.05": o50, "over0.2": o200,
        "sigmaMean": mean_sigma, "within1Sigma": within_sigma, "within2Sigma": within_2sigma,
        "completeTextured": counts[0][1] as f64 / counts[0][0].max(1) as f64,
        "completeLawn": counts[1][1] as f64 / counts[1][0].max(1) as f64,
        "completeAll": (counts[0][1] + counts[1][1]) as f64 / (counts[0][0] + counts[1][0]).max(1) as f64,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let (input, cache, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]), PathBuf::from(&args[2]));
    std::fs::create_dir_all(&out).unwrap();
    let options = DenseOptions {
        quality: flag("--quality").map(|q| DenseQuality::parse(&q).expect("quality")),
        width: flag("--width").map(|w| w.parse().unwrap()),
        views: flag("--views").map(|v| v.parse().unwrap()),
    };
    if args[0] == "synthetic" {
        let (packet, model) = synthetic(&cache);
        let start = Instant::now();
        let (cloud, stats) = reconstruct_dense_with(&packet, &model, &options).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        if args.iter().any(|a| a == "--ply") {
            write_ply(&out.join("dense.ply"), &cloud.points, &cloud.faces).unwrap();
        }
        let report = json!({
            "denseSeconds": seconds, "cpuSeconds": stats.cpu_seconds, "peakMemoryMb": stats.peak_memory.map(|b| b / (1 << 20)), "quality": stats.quality, "width": stats.width, "views": stats.views,
            "points": cloud.points.len(), "coverage": stats.coverage(),
            "matched": stats.matched as f64 / stats.pixels.max(1) as f64,
            "truth": truth_report(&cloud, &model), "stats": format!("{stats:?}"),
        });
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
        return;
    }
    let packet = sight::ingest::ingest_packet(&AutoArgs { input: Some(input), out: out.clone(), ..AutoArgs::default() }).unwrap();
    let full = sparse(&packet, &cache);
    let registered: Vec<usize> = (0..full.poses.len()).filter(|&i| full.poses[i].registered).collect();
    let held: Vec<usize> = registered.iter().copied().skip(4).step_by(9).collect();
    let mut model = full.clone();
    for &i in &held {
        model.poses[i].registered = false;
    }
    let start = Instant::now();
    let (cloud, stats) = reconstruct_dense_with(&packet, &model, &options).unwrap();
    let seconds = start.elapsed().as_secs_f64();
    if args.iter().any(|a| a == "--ply") {
        write_ply(&out.join("dense.ply"), &cloud.points, &cloud.faces).unwrap();
    }
    let mut report = json!({
        "registered": registered.len(),
        "heldOut": held.len(),
        "denseSeconds": seconds,
        "cpuSeconds": stats.cpu_seconds,
        "peakMemoryMb": stats.peak_memory.map(|b| b / (1 << 20)),
        "quality": stats.quality,
        "width": stats.width,
        "views": stats.views,
        "points": cloud.points.len(),
        "coverage": stats.coverage(),
        "matched": stats.matched as f64 / stats.pixels.max(1) as f64,
        "stats": format!("{stats:?}"),
    });
    let mut relative: Vec<f64> = Vec::new();
    for width in [480usize, 960] {
        let rows: Vec<Held> = held
            .iter()
            .map(|&i| {
                let pose = &full.poses[i];
                let photo = load(packet.frames[pose.frame_idx].path.to_str().unwrap()).unwrap();
                if width == 480 {
                    let center = pose.center();
                    relative.extend(cloud.points.iter().step_by(97).map(|p| {
                        let d: f64 = (0..3).map(|k| (f64::from(p.xyz[k]) - center[k]).powi(2)).sum();
                        f64::from(p.sigma_m) / d.sqrt()
                    }));
                }
                let shot = out.join(format!("held-{}-{width}.png", pose.id));
                held_out(&cloud, pose, &photo, &full.tracks, width, Some(&shot))
            })
            .collect();
        let n = rows.len().max(1) as f64;
        let mean = |f: &dyn Fn(&Held) -> f64| rows.iter().map(f).sum::<f64>() / n;
        report[format!("held{width}")] = json!({
            "cover": mean(&|h| h.cover),
            "colourL1": mean(&|h| h.colour),
            "tracks": rows.iter().map(|h| h.tracks).sum::<usize>(),
            "trackCover": mean(&|h| h.track_cover),
            "depthMedianRel": mean(&|h| h.depth_median),
            "depthOver2pct": mean(&|h| h.depth_bad),
            "depthInFront2pct": mean(&|h| h.depth_front),
        });
    }
    relative.sort_unstable_by(f64::total_cmp);
    report["sigmaOverRangeMedian"] = json!(relative.get(relative.len() / 2));
    report["sigmaOverRangeP90"] = json!(relative.get(relative.len() * 9 / 10));
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
