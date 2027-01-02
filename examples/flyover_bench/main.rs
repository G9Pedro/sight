//! Camera accuracy of `sight auto` on a rendered oblique flyover.
//!
//! Usage: cargo run --release --example flyover_bench -- <sight binary> <work dir> [run]
//!
//! Renders the frames once into `<work dir>/<run>/frames`, solves them with
//! `sight auto` and prints the check-point error in millimeters.

mod scene;
mod score;

use scene::{flyover, Cam, Scene};
use sight::image::Img;
use sight::json::Value;
use sight::scheduler::prelude::*;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

type Res<T> = Result<T, Box<dyn Error>>;

const WIDTH: usize = 1280;
const HEIGHT: usize = 720;
const NOISE: f64 = 0.01;
const HARD_K1: f64 = -0.05;
const USAGE: &str = "usage: flyover_bench <sight binary> <work dir> [a|b|c|d]";

#[derive(Clone, Copy)]
enum Codec {
    Jpeg(u8),
    /// libx264 at this constant rate factor.
    H264(u8),
}

struct Run {
    frames: usize,
    step_m: f64,
    yaw_deg: f64,
    seed: u64,
    codec: Codec,
}

fn run_named(name: &str) -> Option<Run> {
    let (frames, step_m, yaw_deg, seed, codec) = match name {
        "a" => (16, 10.0, 20.0, 11, Codec::Jpeg(80)),
        "b" => (48, 12.0, 15.0, 21, Codec::Jpeg(80)),
        "c" => (40, 10.0, 25.0, 31, Codec::H264(26)),
        "d" => (40, 12.0, 4.0, 51, Codec::H264(26)),
        _ => return None,
    };
    Some(Run { frames, step_m, yaw_deg, seed, codec })
}

fn frame_id(i: usize) -> String {
    format!("f{i:04}")
}

fn path_str(p: &Path) -> Res<&str> {
    p.to_str().ok_or_else(|| format!("{} is not UTF-8", p.display()).into())
}

fn ffmpeg(args: &[&str]) -> Res<()> {
    let status = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-y"])
        .args(args)
        .status()
        .map_err(|e| format!("this run needs ffmpeg with libx264: {e}"))?;
    if !status.success() {
        return Err(format!("ffmpeg {} failed ({status})", args.join(" ")).into());
    }
    Ok(())
}

fn h264(raw: &Path, frames: &Path, crf: u8) -> Res<()> {
    let video = raw.join("v.mp4");
    let (input, output, video) = (raw.join("f%04d.png"), frames.join("f%04d.png"), path_str(&video)?);
    let crf = crf.to_string();
    ffmpeg(&[
        "-framerate",
        "10",
        "-i",
        path_str(&input)?,
        "-c:v",
        "libx264",
        "-crf",
        &crf,
        "-pix_fmt",
        "yuv420p",
        video,
    ])?;
    ffmpeg(&["-i", video, "-start_number", "0", path_str(&output)?])
}

fn jpeg(img: &Img, quality: u8) -> Res<Img> {
    let (decoded, luma) = sight::codec::decode(&sight::codec::encode_jpeg(img, quality)?, true)?;
    let px = luma.iter().flat_map(|v| [(v * 255.0).round() as u8; 3]).collect();
    Ok(Img { px, ..decoded })
}

fn render(run: &Run, scene: &Scene, cams: &[Cam], dir: &Path) -> Res<PathBuf> {
    let (frames, done) = (dir.join("frames"), dir.join("rendered"));
    if done.is_file() {
        return Ok(frames);
    }
    let raw = dir.join("raw");
    let target = if matches!(run.codec, Codec::H264(_)) { &raw } else { &frames };
    fs::create_dir_all(&frames)?;
    fs::create_dir_all(target)?;
    let written: Vec<Result<(), String>> = cams
        .par_iter()
        .enumerate()
        .map(|(i, cam)| {
            let write = || -> Res<()> {
                let mut img = scene.render(cam, NOISE, i as u64 + 1);
                if let Codec::Jpeg(q) = run.codec {
                    img = jpeg(&img, q)?;
                }
                let path = target.join(format!("{}.png", frame_id(i)));
                Ok(sight::image::save_png(&img, path_str(&path)?)?)
            };
            write().map_err(|e| e.to_string())
        })
        .collect();
    written.into_iter().collect::<Result<(), String>>()?;
    if let Codec::H264(crf) = run.codec {
        h264(&raw, &frames, crf)?;
        fs::remove_dir_all(&raw)?;
    }
    fs::write(done, "")?;
    Ok(frames)
}

fn solve(binary: &Path, frames: &Path, out: &Path) -> Res<Value> {
    if out.exists() {
        fs::remove_dir_all(out)?;
    }
    fs::create_dir_all(out)?;
    let done = Command::new(binary)
        .args(["auto", "--quality", "draft", "--input"])
        .arg(frames)
        .arg("--out")
        .arg(out)
        .output()
        .map_err(|e| format!("{}: {e}", binary.display()))?;
    let log = out.join("engine.log");
    fs::write(&log, [&done.stdout[..], &done.stderr[..]].concat())?;
    let text = fs::read_to_string(out.join("result.json"))
        .map_err(|_| format!("sight auto wrote no result ({}), see {}", done.status, log.display()))?;
    Ok(sight::json::from_str(&text)?)
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(binary), Some(work)) = (args.first(), args.get(1)) else { return Err(USAGE.into()) };
    let (binary, work) = (PathBuf::from(binary), PathBuf::from(work));
    let name = args.get(2).map_or("c", String::as_str);
    let run = run_named(name).ok_or(USAGE)?;

    let mut scene = Scene::site(run.frames as f64 * run.step_m, run.seed);
    let mut cams = flyover(run.frames, run.step_m, WIDTH, HEIGHT, run.yaw_deg);
    if matches!(run.codec, Codec::H264(_)) {
        scene = scene.hard();
        cams.iter_mut().for_each(|c| c.k1 = HARD_K1);
    }
    let dir = work.join(name);
    let frames = render(&run, &scene, &cams, &dir)?;
    let result = solve(&binary, &frames, &dir.join("out"))?;
    let solved = score::read_solution(&result, run.frames)?;
    let s = score::score(&score::checks(&scene, &cams), &solved, &cams)?;

    println!("run {name}: {} frames, {} check points", run.frames, s.points);
    println!("median check error: {:.1} mm", s.median_mm);
    println!("p90 check error: {:.1} mm", s.p90_mm);
    println!("rms check error: {:.1} mm", s.rms_mm);
    println!("camera center rms error: {:.0} mm", s.camera_rms_mm);
    println!("focal length error: {:+.2}%", 100.0 * (solved[0].focal() / cams[0].f - 1.0));
    if let Some(t) = result["runtime"]["stageSeconds"]["ba"].as_f64() {
        println!("bundle adjustment: {t:.1} s");
    }
    Ok(())
}
