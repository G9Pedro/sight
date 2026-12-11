use crate::auto_types::*;
use crate::image::{load, save_png, Img};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

const IMAGE_EXTS: [&str; 3] = ["png", "jpg", "jpeg"];
const THUMB_W: usize = 64;
const VIDEO_EXTS: [&str; 7] = ["mp4", "mov", "m4v", "mkv", "webm", "avi", "mts"];
pub const DEFAULT_VIDEO_FRAMES: usize = 72;
pub const DEFAULT_VIDEO_HEIGHT: u32 = 1080;
// Two picks closer than this (parallax, as a fraction of the image width) are the same view.
const DUPLICATE_FLOOR: f64 = 0.0025;
const CUT_RESIDUAL: f64 = 0.45;
const CUT_RATIO: f64 = 3.0;
const MIN_TAKE_FRAMES: usize = 3;

#[derive(Clone, Debug, Default)]
struct FrameMeta {
    id: Option<String>,
    timestamp_s: Option<f64>,
    take: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Thumb {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

pub fn is_image(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).map_or(false, |e| IMAGE_EXTS.contains(&e.to_ascii_lowercase().as_str()))
}

fn read_json(path: &Path) -> Result<Option<Value>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(text.trim_start_matches('\u{feff}')).map(Some).map_err(|e| format!("{}: {e}", path.display()))
}

fn norm_key(p: &str) -> String {
    let s = p.replace('\\', "/");
    let s = s.trim_start_matches("./");
    s.to_string()
}

fn file_name_key(p: &str) -> String {
    norm_key(p).rsplit('/').next().unwrap_or_default().to_string()
}

fn stem_of(p: &str) -> String {
    let name = file_name_key(p);
    match name.rfind('.') {
        Some(i) if i > 0 => name[..i].to_string(),
        _ => name,
    }
}

fn str_field(v: &Value, k: &str) -> Option<String> {
    match v.get(k)? {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn num_field(v: &Value, k: &str) -> Option<f64> {
    match v.get(k)? {
        Value::Number(n) => n.as_f64().filter(|f| f.is_finite()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|f| f.is_finite()),
        _ => None,
    }
}

fn with_take_prefix(stem: &str, take: Option<&str>) -> String {
    match take {
        Some(t) if !t.is_empty() && !stem.starts_with(t) => format!("{t}-{stem}"),
        _ => stem.to_string(),
    }
}

fn frame_metadata(meta: Option<&Value>) -> HashMap<String, FrameMeta> {
    let mut out: HashMap<String, FrameMeta> = HashMap::new();
    let Some(meta) = meta else { return out };
    if let Some(clips) = meta.get("clips").and_then(Value::as_array) {
        for clip in clips {
            let take = str_field(clip, "take");
            let start = num_field(clip, "startS");
            let fps = num_field(clip, "sampleFramesPerSecond").filter(|f| *f > 0.0);
            let Some(frames) = clip.get("frames").and_then(Value::as_array) else { continue };
            for (k, f) in frames.iter().enumerate() {
                let (file, id, ts) = match f {
                    Value::String(s) => (s.clone(), None, None),
                    Value::Object(_) => match str_field(f, "file").or_else(|| str_field(f, "path")) {
                        Some(file) => (file, str_field(f, "id"), num_field(f, "timestampS")),
                        None => continue,
                    },
                    _ => continue,
                };
                let ts = ts.or_else(|| match (start, fps) {
                    (Some(s), Some(r)) => Some(s + k as f64 / r),
                    _ => None,
                });
                let id = id.unwrap_or_else(|| with_take_prefix(&stem_of(&file), take.as_deref()));
                out.insert(norm_key(&file), FrameMeta { id: Some(id), timestamp_s: ts, take: take.clone() });
            }
        }
    }
    if let Some(frames) = meta.get("frames").and_then(Value::as_array) {
        for f in frames {
            let (file, id, ts, take) = match f {
                Value::String(s) => (s.clone(), None, None, None),
                Value::Object(_) => match str_field(f, "file").or_else(|| str_field(f, "path")) {
                    Some(file) => (file, str_field(f, "id"), num_field(f, "timestampS").or_else(|| num_field(f, "timestamp")), str_field(f, "take")),
                    None => continue,
                },
                _ => continue,
            };
            let key = norm_key(&file);
            let prev = out.remove(&key).unwrap_or_default();
            let take = take.or(prev.take);
            let id = id.or(prev.id).unwrap_or_else(|| with_take_prefix(&stem_of(&file), take.as_deref()));
            out.insert(key, FrameMeta { id: Some(id), timestamp_s: ts.or(prev.timestamp_s), take });
        }
    }
    out
}

fn walk_images(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            walk_images(&p, out);
        } else if is_image(&p) {
            out.push(p);
        }
    }
}

fn rel_string(root: &Path, p: &Path) -> String {
    let r = p.strip_prefix(root).unwrap_or(p);
    norm_key(&r.to_string_lossy())
}

fn discover_frames(root: &Path, meta: &HashMap<String, FrameMeta>) -> Vec<(PathBuf, FrameMeta)> {
    let frames_dir = root.join("frames");
    let mut files = vec![];
    if frames_dir.is_dir() {
        walk_images(&frames_dir, &mut files);
    }
    let mut seen: HashSet<PathBuf> = files.iter().cloned().collect();
    let mut listed: Vec<&String> = meta.keys().collect();
    listed.sort();
    for key in listed {
        let p = root.join(key);
        if p.is_file() && is_image(&p) && seen.insert(p.clone()) {
            files.push(p);
        }
    }
    if files.is_empty() {
        if let Ok(rd) = std::fs::read_dir(root) {
            let mut top: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file() && is_image(p)).collect();
            top.sort();
            files = top;
        }
    }
    let by_name: HashMap<String, &FrameMeta> = meta.iter().map(|(k, v)| (file_name_key(k), v)).collect();
    let mut out: Vec<(PathBuf, FrameMeta)> = files
        .into_iter()
        .map(|p| {
            let rel = rel_string(root, &p);
            let m = meta.get(&rel).cloned().or_else(|| by_name.get(&file_name_key(&rel)).map(|m| (*m).clone())).unwrap_or_default();
            let id = m.id.clone().unwrap_or_else(|| {
                let inner = rel.strip_prefix("frames/").unwrap_or(&rel);
                let mut parts: Vec<&str> = inner.split('/').collect();
                let last = parts.pop().map(stem_of).unwrap_or_default();
                parts.push(&last);
                with_take_prefix(&parts.join("-"), m.take.as_deref())
            });
            (p, FrameMeta { id: Some(id), ..m })
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn gray_of(img: &Img) -> Vec<f32> {
    img.px.chunks_exact(3).map(|c| 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32).collect()
}

pub fn laplacian_variance(gray: &[f32], w: usize, h: usize) -> f64 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    let (sum, sum2, n) = (1..h - 1)
        .into_par_iter()
        .map(|y| {
            let mut s = 0.0f64;
            let mut s2 = 0.0f64;
            for x in 1..w - 1 {
                let i = y * w + x;
                let l = (gray[i - 1] + gray[i + 1] + gray[i - w] + gray[i + w] - 4.0 * gray[i]) as f64;
                s += l;
                s2 += l * l;
            }
            (s, s2, (w - 2) as f64)
        })
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    if n <= 0.0 {
        return 0.0;
    }
    let mean = sum / n;
    (sum2 / n - mean * mean).max(0.0)
}

pub fn thumbnail(gray: &[f32], w: usize, h: usize, tw: usize) -> Thumb {
    let tw = tw.min(w).max(1);
    let th = ((h as f64 * tw as f64 / w as f64).round() as usize).max(1);
    let mut v = vec![0f32; tw * th];
    for ty in 0..th {
        let y0 = ty * h / th;
        let y1 = ((ty + 1) * h / th).max(y0 + 1).min(h);
        for tx in 0..tw {
            let x0 = tx * w / tw;
            let x1 = ((tx + 1) * w / tw).max(x0 + 1).min(w);
            let mut s = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    s += gray[y * w + x];
                }
            }
            v[ty * tw + tx] = s / ((y1 - y0) * (x1 - x0)) as f32;
        }
    }
    let mean = v.iter().sum::<f32>() / v.len() as f32;
    let sd = (v.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / v.len() as f32).sqrt().max(1e-3);
    for a in &mut v {
        *a = (*a - mean) / sd;
    }
    Thumb { w: tw, h: th, v }
}

pub fn thumb_shift(a: &Thumb, b: &Thumb) -> (f64, f64, f64) {
    if a.w != b.w || a.h != b.h {
        return (0.0, 0.0, f64::INFINITY);
    }
    let (w, h) = (a.w as i64, a.h as i64);
    let (mx, my) = (w / 3, h / 3);
    let mut best = (0.0, 0.0, f64::INFINITY);
    for dy in -my..=my {
        for dx in -mx..=mx {
            let (x0, x1) = (0.max(-dx), w.min(w - dx));
            let (y0, y1) = (0.max(-dy), h.min(h - dy));
            if (x1 - x0) * (y1 - y0) * 2 < w * h {
                continue;
            }
            let mut s = 0.0f32;
            for y in y0..y1 {
                let ra = &a.v[(y * w) as usize..((y + 1) * w) as usize];
                let rb = &b.v[((y + dy) * w) as usize..((y + dy + 1) * w) as usize];
                for x in x0..x1 {
                    s += (ra[x as usize] - rb[(x + dx) as usize]).abs();
                }
            }
            let m = s as f64 / ((x1 - x0) * (y1 - y0)) as f64;
            if m < best.2 {
                best = (dx as f64, dy as f64, m);
            }
        }
    }
    best
}

pub fn parallax(a: &Thumb, b: &Thumb) -> f64 {
    let (dx, dy, res) = thumb_shift(a, b);
    if !res.is_finite() {
        return 0.0;
    }
    (dx.hypot(dy) / a.w.max(1) as f64) + 0.05 * res.min(2.0)
}

struct Loaded {
    width: u32,
    height: u32,
    sharpness: f64,
    thumb: Thumb,
}

fn analyse(path: &Path) -> Result<Loaded, String> {
    let img = load(&path.to_string_lossy())?;
    let g = gray_of(&img);
    Ok(Loaded { width: img.w as u32, height: img.h as u32, sharpness: laplacian_variance(&g, img.w, img.h), thumb: thumbnail(&g, img.w, img.h, THUMB_W) })
}

fn load_mask(path: &Path, w: u32, h: u32) -> Result<MaskImage, String> {
    let img = load(&path.to_string_lossy())?;
    let fg: Vec<u8> = img.px.chunks_exact(3).map(|c| u8::from(c[0] != 0 || c[1] != 0 || c[2] != 0)).collect();
    if img.w as u32 == w && img.h as u32 == h || w == 0 || h == 0 {
        return Ok(MaskImage { width: img.w as u32, height: img.h as u32, foreground: fg });
    }
    let mut out = vec![0u8; (w * h) as usize];
    for y in 0..h as usize {
        let sy = ((y as f64 + 0.5) * img.h as f64 / h as f64) as usize;
        for x in 0..w as usize {
            let sx = ((x as f64 + 0.5) * img.w as f64 / w as f64) as usize;
            out[y * w as usize + x] = fg[sy.min(img.h - 1) * img.w + sx.min(img.w - 1)];
        }
    }
    Ok(MaskImage { width: w, height: h, foreground: out })
}

pub fn parse_footprints(v: &Value) -> Vec<FootprintPolygon> {
    let features: Vec<&Value> = match v.get("type").and_then(Value::as_str) {
        Some("FeatureCollection") => v.get("features").and_then(Value::as_array).map(|a| a.iter().collect()).unwrap_or_default(),
        Some("Feature") => vec![v],
        _ => vec![],
    };
    let ring = |r: &Value| -> Option<Vec<[f64; 2]>> {
        let pts: Vec<[f64; 2]> = r.as_array()?.iter().filter_map(|p| Some([p.get(0)?.as_f64()?, p.get(1)?.as_f64()?])).filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
        (pts.len() >= 3).then_some(pts)
    };
    let polygon = |p: &Value| -> Option<Vec<Vec<[f64; 2]>>> {
        let rings: Vec<Vec<[f64; 2]>> = p.as_array()?.iter().filter_map(ring).collect();
        (!rings.is_empty()).then_some(rings)
    };
    let mut out = vec![];
    for (n, f) in features.iter().enumerate() {
        let props = f.get("properties").cloned().unwrap_or(Value::Null);
        let id = f.get("id").and_then(|i| match i {
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        });
        let id = id.or_else(|| str_field(&props, "@id")).or_else(|| str_field(&props, "id")).or_else(|| Some(format!("footprint-{n}")));
        let height = props
            .get("height")
            .and_then(|h| match h {
                Value::Number(n) => n.as_f64(),
                Value::String(s) => s.trim().trim_end_matches('m').trim().parse::<f64>().ok(),
                _ => None,
            })
            .or_else(|| num_field(&props, "building:levels").map(|l| l * 3.0))
            .filter(|h| h.is_finite() && *h > 0.0);
        let kind = str_field(&props, "buildingPart").map(|_| "building:part".to_string()).or_else(|| str_field(&props, "building:part").map(|_| "building:part".to_string())).or_else(|| str_field(&props, "building"));
        let Some(geom) = f.get("geometry") else { continue };
        let coords = geom.get("coordinates").cloned().unwrap_or(Value::Null);
        let parts: Vec<Vec<Vec<[f64; 2]>>> = match geom.get("type").and_then(Value::as_str) {
            Some("Polygon") => polygon(&coords).into_iter().collect(),
            Some("MultiPolygon") => coords.as_array().map(|a| a.iter().filter_map(polygon).collect()).unwrap_or_default(),
            _ => vec![],
        };
        let multi = parts.len() > 1;
        for (k, rings) in parts.into_iter().enumerate() {
            let id = id.as_ref().map(|i| if multi { format!("{i}#{k}") } else { i.clone() });
            out.push(FootprintPolygon { id, rings, height_m: height, kind: kind.clone() });
        }
    }
    out
}

fn requests_from(v: &Value) -> Vec<MeasurementRequest> {
    let arr = match v {
        Value::Array(a) => Some(a),
        _ => v.get("measurementRequests").and_then(Value::as_array),
    };
    arr.map(|a| {
        a.iter()
            .filter_map(|r| match r {
                Value::String(s) => Some(MeasurementRequest { id: s.clone(), definition: String::new() }),
                _ => Some(MeasurementRequest { id: str_field(r, "id")?, definition: str_field(r, "definition").unwrap_or_default() }),
            })
            .collect()
    })
    .unwrap_or_default()
}

fn scale_hints_from(v: &Value) -> Vec<ScaleHint> {
    v.get("scaleHints")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|h| {
                    let kind = str_field(h, "kind")?;
                    let value_m = num_field(h, "valueM").or_else(|| num_field(h, "value_m")).filter(|x| x.is_finite() && *x > 0.0)?;
                    let sigma_m = num_field(h, "sigmaM").or_else(|| num_field(h, "sigma_m")).filter(|x| x.is_finite() && *x >= 0.0).unwrap_or(0.0);
                    Some(ScaleHint { kind, value_m, sigma_m })
                })
                .collect()
        })
        .unwrap_or_default()
}

fn scale_intrinsics(k: &Intrinsics, w: u32, h: u32, warnings: &mut Vec<String>) -> Intrinsics {
    if k.width == w && k.height == h || w == 0 || h == 0 {
        return k.clone();
    }
    let sx = w as f64 / k.width as f64;
    let sy = h as f64 / k.height as f64;
    if (sx / sy - 1.0).abs() > 0.01 {
        warnings.push(format!("intrinsics size {}x{} does not match frames {w}x{h} and the aspect differs; using them unscaled", k.width, k.height));
        return k.clone();
    }
    warnings.push(format!("intrinsics size {}x{} rescaled to frames {w}x{h}", k.width, k.height));
    Intrinsics { width: w, height: h, focal: k.focal * sx, cx: (k.cx + 0.5) * sx - 0.5, cy: (k.cy + 0.5) * sy - 0.5, ..k.clone() }
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[v.len() / 2]
}

fn subsample<T: Clone>(v: &[T], n: usize) -> Vec<T> {
    if n == 0 || v.len() <= n {
        return v.to_vec();
    }
    (0..n).map(|k| v[((k as f64 + 0.5) * v.len() as f64 / n as f64) as usize].clone()).collect()
}

fn tool_available(tool: &str, flag: &str) -> bool {
    Command::new(tool).arg(flag).output().map(|o| o.status.success()).unwrap_or(false)
}

fn probe_duration(video: &Path) -> Option<f64> {
    let o = Command::new("ffprobe").args(["-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1"]).arg(video).output().ok()?;
    String::from_utf8_lossy(&o.stdout).trim().parse::<f64>().ok().filter(|d| d.is_finite() && *d > 0.0)
}

fn sanitize(s: &str) -> String {
    let t: String = s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect();
    if t.is_empty() {
        "video".into()
    } else {
        t
    }
}

pub fn is_video(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).map_or(false, |e| VIDEO_EXTS.contains(&e.to_ascii_lowercase().as_str()))
}

pub fn is_url(s: &str) -> bool {
    let l = s.to_ascii_lowercase();
    l.starts_with("http://") || l.starts_with("https://")
}

fn url_has_credentials(url: &str) -> bool {
    let rest = url.split_once("://").map_or(url, |x| x.1);
    let authority = rest.split(|c| c == '/' || c == '?' || c == '#').next().unwrap_or_default();
    authority.contains('@')
}

// yt-dlp gets the URL as its own argument after `--`, never through a shell, and runs without the
// user's config so no cookies or logins ride along.
pub fn ytdlp_args(url: &str, dir: &Path, max_height: u32) -> Vec<std::ffi::OsString> {
    let mut a: Vec<std::ffi::OsString> = ["--ignore-config", "--no-playlist", "--no-progress", "--restrict-filenames", "--no-simulate", "-f", "bv*/b", "-S"].iter().map(|s| s.into()).collect();
    a.push(format!("res:{max_height}").into());
    a.push("--print".into());
    a.push("after_move:filepath".into());
    a.push("-o".into());
    a.push(dir.join("%(id)s.%(ext)s").into_os_string());
    a.push("--".into());
    a.push(url.into());
    a
}

fn download_video(url: &str, dir: &Path, max_height: u32, warnings: &mut Vec<String>) -> Result<PathBuf, String> {
    if url_has_credentials(url) {
        return Err("ingest: the --video URL carries a user name or password; remove it and download private videos yourself".into());
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let before: HashSet<PathBuf> = std::fs::read_dir(dir).map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
    let o = match Command::new("yt-dlp").args(ytdlp_args(url, dir, max_height)).output() {
        Ok(o) => o,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err("ingest: --video <URL> needs yt-dlp on PATH to download it; install yt-dlp (https://github.com/yt-dlp/yt-dlp) or download the video yourself and pass the file".into())
        }
        Err(e) => return Err(format!("ingest: yt-dlp failed to start: {e}")),
    };
    if !o.status.success() {
        let err = String::from_utf8_lossy(&o.stderr);
        let tail: String = err.lines().filter(|l| !l.trim().is_empty()).rev().take(2).collect::<Vec<_>>().join(" | ");
        return Err(format!("ingest: yt-dlp could not download {url}: {tail}"));
    }
    let printed = String::from_utf8_lossy(&o.stdout).lines().rev().map(|l| PathBuf::from(l.trim())).find(|p| p.is_file());
    let file = printed.or_else(|| {
        let mut new: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file() && is_video(p)).collect();
        new.sort_by_key(|p| before.contains(p));
        new.into_iter().next()
    });
    let file = file.ok_or_else(|| format!("ingest: yt-dlp reported success but no video file appeared in {}", dir.display()))?;
    warnings.push(format!("video: downloaded {url} to {} (at most {max_height}p; raise with --video-height)", file.display()));
    Ok(file)
}

fn resolve_videos(sources: &[PathBuf], out: &Path, max_height: u32, warnings: &mut Vec<String>) -> Result<Vec<PathBuf>, String> {
    let mut videos = vec![];
    for src in sources {
        let text = src.to_string_lossy();
        if is_url(&text) {
            videos.push(download_video(&text, &out.join("video"), max_height, warnings)?);
        } else if src.is_dir() {
            let mut found: Vec<PathBuf> = std::fs::read_dir(src).map_err(|e| format!("{}: {e}", src.display()))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file() && is_video(p)).collect();
            found.sort();
            if found.is_empty() {
                return Err(format!("ingest: no video files ({}) in {}", VIDEO_EXTS.join(", "), src.display()));
            }
            videos.extend(found);
        } else if src.is_file() {
            videos.push(src.clone());
        } else {
            return Err(format!("ingest: video {} not found", src.display()));
        }
    }
    Ok(videos)
}

// Candidate indices where a new take starts. A hard cut is a frame-to-frame change that no image
// shift explains and that stands out from the motion around it, so a fast pan does not split.
pub fn detect_cuts(thumbs: &[Thumb]) -> Vec<usize> {
    let n = thumbs.len();
    if n < 4 {
        return vec![];
    }
    let res: Vec<f64> = (1..n).into_par_iter().map(|i| thumb_shift(&thumbs[i - 1], &thumbs[i]).2).collect();
    (0..res.len())
        .filter(|&k| {
            let lo = k.saturating_sub(8);
            let hi = (k + 9).min(res.len());
            let mut around: Vec<f64> = (lo..hi).filter(|&j| j != k).map(|j| res[j]).filter(|r| r.is_finite()).collect();
            if around.len() < 3 {
                return !res[k].is_finite();
            }
            // A neighbouring cut must not hide this one: compare with the lower half of the window.
            around.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let calm = around[around.len() / 4];
            !res[k].is_finite() || (res[k] > CUT_RESIDUAL && res[k] > CUT_RATIO * calm)
        })
        .map(|k| k + 1)
        .collect()
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TakeSelection {
    pub start: usize,
    pub end: usize,
    pub keys: Vec<usize>,
    pub blurred: usize,
    pub duplicates: usize,
    pub motion: f64,
}

fn sharp_enough(sharp: &[f64], start: usize, end: usize) -> Vec<bool> {
    (start..end)
        .map(|i| {
            let lo = i.saturating_sub(7).max(start);
            let hi = (i + 8).min(end);
            let mut win: Vec<f64> = sharp[lo..hi].to_vec();
            let m = median(&mut win);
            sharp[i] >= 0.45 * m
        })
        .collect()
}

struct TakeTrack {
    start: usize,
    end: usize,
    ok: Vec<bool>,
    // Distance travelled up to each candidate: image motion, plus a little time so a slow stretch still gets frames.
    path: Vec<f64>,
    motion: f64,
}

fn pick_take(t: &TakeTrack, slots: usize, sharp: &[f64], thumbs: &[Thumb]) -> TakeSelection {
    let blurred = t.ok.iter().filter(|o| !**o).count();
    let mut sel = TakeSelection { start: t.start, end: t.end, keys: vec![], blurred, duplicates: 0, motion: t.motion };
    let len = t.end - t.start;
    if slots == 0 || len == 0 {
        return sel;
    }
    let total = t.path[len - 1].max(1e-12);
    let mut best: Vec<Option<(usize, f64)>> = vec![None; slots];
    for k in 0..len {
        if !t.ok[k] {
            continue;
        }
        let pos = if len == 1 { 0.5 } else { t.path[k] / total * (slots as f64 - 1e-9) };
        let slot = (pos as usize).min(slots - 1);
        let off = (2.0 * (pos - slot as f64) - 1.0).abs().min(1.0);
        let score = sharp[t.start + k] * (1.0 - 0.4 * off);
        if best[slot].map_or(true, |b| score > b.1) {
            best[slot] = Some((t.start + k, score));
        }
    }
    for (i, _) in best.into_iter().flatten() {
        match sel.keys.last() {
            Some(&last) if parallax(&thumbs[last], &thumbs[i]) < DUPLICATE_FLOOR => sel.duplicates += 1,
            _ => sel.keys.push(i),
        }
    }
    sel
}

// Pick about `budget` keyframes from decoded candidates. Each take (the stretch between two cuts)
// gets a share of the budget by how far its picture travels, is split into that many slots of equal
// travel, and gives the sharpest candidate of each slot. The parallax rule is only a floor: a pick
// that barely differs from the one before it (hovering, a static shot) is dropped.
pub fn select_keyframes(sharp: &[f64], thumbs: &[Thumb], cuts: &[usize], budget: usize) -> Vec<TakeSelection> {
    let n = sharp.len().min(thumbs.len());
    if n == 0 {
        return vec![];
    }
    let mut bounds: Vec<usize> = cuts.iter().copied().filter(|&c| c > 0 && c < n).collect();
    bounds.sort_unstable();
    bounds.dedup();
    bounds.insert(0, 0);
    bounds.push(n);
    let steps: Vec<f64> = (0..n).into_par_iter().map(|i| if i == 0 || bounds.contains(&i) { 0.0 } else { parallax(&thumbs[i - 1], &thumbs[i]) }).collect();
    let moving: Vec<f64> = steps.iter().copied().filter(|s| *s > 0.0).collect();
    let tick = 0.25 * moving.iter().sum::<f64>() / moving.len().max(1) as f64;
    let tracks: Vec<TakeTrack> = bounds
        .windows(2)
        .map(|w| {
            let (start, end) = (w[0], w[1]);
            let mut acc = 0.0;
            let path: Vec<f64> = (start..end)
                .map(|i| {
                    acc += steps[i] + tick;
                    acc
                })
                .collect();
            TakeTrack { start, end, ok: sharp_enough(sharp, start, end), path, motion: (start..end).map(|i| steps[i]).sum() }
        })
        .collect();
    let select = |ask: usize| -> Vec<TakeSelection> {
        let weight: Vec<f64> = tracks.iter().map(|t| if t.end - t.start >= MIN_TAKE_FRAMES { t.motion + tick * (t.end - t.start) as f64 } else { 0.0 }).collect();
        let sum = weight.iter().sum::<f64>();
        let mut share: Vec<usize> = if sum > 0.0 { weight.iter().map(|w| (ask as f64 * w / sum) as usize).collect() } else { tracks.iter().map(|_| ask / tracks.len()).collect() };
        // Hand the rounding remainder to the takes that lost the most.
        let mut order: Vec<usize> = (0..tracks.len()).collect();
        let lost = |i: usize| if sum > 0.0 { ask as f64 * weight[i] / sum - share[i] as f64 } else { 0.0 };
        order.sort_by(|&a, &b| lost(b).partial_cmp(&lost(a)).unwrap_or(std::cmp::Ordering::Equal));
        let mut left = ask.saturating_sub(share.iter().sum());
        for &i in order.iter().cycle().take(tracks.len() * 2) {
            if left == 0 {
                break;
            }
            if weight[i] > 0.0 || sum <= 0.0 {
                share[i] += 1;
                left -= 1;
            }
        }
        tracks.iter().zip(&share).map(|(t, &s)| pick_take(t, s.min(4 * (t.end - t.start)), sharp, thumbs)).collect()
    };
    let count = |s: &[TakeSelection]| s.iter().map(|t| t.keys.len()).sum::<usize>();
    let budget = budget.max(1);
    let mut best = select(budget);
    // Dropped duplicates leave the budget short: ask for more slots, never ending above the budget.
    let (mut ask, mut over) = (budget, None);
    for _ in 0..8 {
        let got = count(&best);
        if got >= budget || got == 0 {
            break;
        }
        let next = match over {
            Some(o) => (ask + o) / 2,
            None => ((ask as f64 * budget as f64 / got as f64).ceil() as usize).max(ask + 1).min(4 * n),
        };
        if next <= ask {
            break;
        }
        let trial = select(next);
        if count(&trial) > budget {
            over = Some(next);
        } else if count(&trial) < got {
            break;
        } else {
            ask = next;
            best = trial;
        }
    }
    best
}

struct Candidate {
    file: PathBuf,
    pts: Option<f64>,
    loaded: Loaded,
}

fn decode_candidates(video: &Path, cand_dir: &Path, want: usize, max_width: u32) -> Result<(Vec<Candidate>, f64, usize), String> {
    let fps = match probe_duration(video) {
        Some(d) => (want as f64 / d).clamp(0.5, 30.0),
        None => 4.0,
    };
    let _ = std::fs::remove_dir_all(cand_dir);
    std::fs::create_dir_all(cand_dir).map_err(|e| format!("{}: {e}", cand_dir.display()))?;
    let filter = format!("fps={fps:.6},scale='min({max_width},iw)':-2,showinfo");
    let o = Command::new("ffmpeg")
        .args(["-hide_banner", "-nostdin", "-y", "-i"])
        .arg(video)
        .args(["-vf", &filter, "-f", "image2"])
        .arg(cand_dir.join("c-%05d.png"))
        .output()
        .map_err(|e| format!("ingest: ffmpeg failed to start: {e}"))?;
    if !o.status.success() {
        let err = String::from_utf8_lossy(&o.stderr);
        let tail: String = err.lines().rev().take(3).collect::<Vec<_>>().join(" | ");
        return Err(format!("ingest: ffmpeg could not decode {}: {tail}", video.display()));
    }
    let pts: Vec<f64> = String::from_utf8_lossy(&o.stderr)
        .lines()
        .filter(|l| l.contains("showinfo") && l.contains("pts_time:"))
        .filter_map(|l| l.split("pts_time:").nth(1)?.split_whitespace().next()?.parse::<f64>().ok())
        .collect();
    let mut files = vec![];
    walk_images(cand_dir, &mut files);
    if files.is_empty() {
        return Err(format!("ingest: ffmpeg produced no frames from {}", video.display()));
    }
    let loaded: Vec<Result<Loaded, String>> = files.par_iter().map(|p| analyse(p)).collect();
    let decoded = files.len();
    let cands: Vec<Candidate> = files.into_iter().zip(loaded).enumerate().filter_map(|(i, (file, l))| Some(Candidate { file, pts: pts.get(i).copied(), loaded: l.ok()? })).collect();
    Ok((cands, fps, decoded))
}

fn span_text(cands: &[Candidate], start: usize, end: usize) -> String {
    match (cands.get(start).and_then(|c| c.pts), end.checked_sub(1).and_then(|e| cands.get(e)).and_then(|c| c.pts)) {
        (Some(a), Some(b)) => format!("{a:.1}-{b:.1} s"),
        _ => format!("candidates {}-{}", start + 1, end),
    }
}

fn video_frames(sources: &[PathBuf], out: &Path, max_frames: Option<usize>, max_height: Option<u32>, warnings: &mut Vec<String>) -> Result<Vec<(PathBuf, FrameMeta, Loaded)>, String> {
    let cand_root = out.join("frames").join("candidates");
    let frames = keyframes_from_videos(sources, out, &cand_root, max_frames, max_height, warnings);
    // Candidates are full-size frames, several hundred megabytes: never leave them behind, even on failure.
    let _ = std::fs::remove_dir_all(&cand_root);
    frames
}

fn keyframes_from_videos(sources: &[PathBuf], out: &Path, cand_root: &Path, max_frames: Option<usize>, max_height: Option<u32>, warnings: &mut Vec<String>) -> Result<Vec<(PathBuf, FrameMeta, Loaded)>, String> {
    let max_height = max_height.unwrap_or(DEFAULT_VIDEO_HEIGHT).max(144);
    let videos = resolve_videos(sources, out, max_height, warnings)?;
    if videos.is_empty() {
        return Err("ingest: give --video <file, directory or URL>".into());
    }
    if !tool_available("ffmpeg", "-version") {
        return Err("ingest: --video needs ffmpeg on PATH to decode frames; install ffmpeg or pass extracted frames with --input".into());
    }
    let budget = max_frames.unwrap_or(DEFAULT_VIDEO_FRAMES).max(2);
    let max_width = ((max_height as u64 * 16 + 8) / 9) as u32;
    let durations: Vec<Option<f64>> = videos.iter().map(|v| probe_duration(v)).collect();
    let total: f64 = durations.iter().map(|d| d.unwrap_or(0.0)).sum();
    let frames_dir = out.join("frames");
    let mut stems: Vec<String> = vec![];
    let mut cands: Vec<Candidate> = vec![];
    // First candidate of each video, and which video each take start belongs to.
    let mut video_start: Vec<usize> = vec![];
    for (v, video) in videos.iter().enumerate() {
        let share = match durations[v] {
            Some(d) if total > 0.0 => budget as f64 * d / total,
            _ => budget as f64 / videos.len() as f64,
        };
        let want = ((share * 5.0).ceil() as usize).clamp(40, 400).max(2 * share.ceil() as usize);
        let (mut c, fps, decoded) = decode_candidates(video, &cand_root.join(format!("v{v:02}")), want, max_width)?;
        let base = sanitize(&video.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
        let mut stem = base.clone();
        let mut k = 2;
        while stems.contains(&stem) {
            stem = format!("{base}-{k}");
            k += 1;
        }
        warnings.push(format!("video {stem}: decoded {decoded} candidate frames at {fps:.2} fps from {}", video.display()));
        if decoded > c.len() {
            warnings.push(format!("video {stem}: {} candidate frames were unreadable", decoded - c.len()));
        }
        stems.push(stem);
        video_start.push(cands.len());
        cands.append(&mut c);
    }
    let sharp: Vec<f64> = cands.iter().map(|c| c.loaded.sharpness).collect();
    let thumbs: Vec<Thumb> = cands.iter().map(|c| c.loaded.thumb.clone()).collect();
    let video_of = |i: usize| video_start.iter().rposition(|&s| s <= i).unwrap_or(0);
    let mut cuts: Vec<usize> = video_start.iter().copied().filter(|&s| s > 0).collect();
    for v in 0..videos.len() {
        let (lo, hi) = (video_start[v], video_start.get(v + 1).copied().unwrap_or(cands.len()));
        cuts.extend(detect_cuts(&thumbs[lo..hi]).into_iter().map(|c| lo + c));
    }
    cuts.sort_unstable();
    cuts.dedup();
    let mut takes = select_keyframes(&sharp, &thumbs, &cuts, budget);
    let usable = takes.iter().filter(|t| t.keys.len() >= MIN_TAKE_FRAMES).count();
    let mut labels: Vec<String> = vec![];
    let mut per_video = vec![0usize; videos.len()];
    for t in &takes {
        per_video[video_of(t.start)] += 1;
    }
    let mut seen = vec![0usize; videos.len()];
    for t in &takes {
        let v = video_of(t.start);
        seen[v] += 1;
        labels.push(if per_video[v] > 1 { format!("{}-t{:02}", stems[v], seen[v]) } else { stems[v].clone() });
    }
    let (mut blurred, mut duplicates) = (0, 0);
    for (t, label) in takes.iter_mut().zip(&labels) {
        blurred += t.blurred;
        duplicates += t.duplicates;
        // A take too short to triangulate from only adds unregistered views, unless it is all there is.
        if usable > 0 && t.keys.len() < MIN_TAKE_FRAMES {
            let why = if t.end - t.start < MIN_TAKE_FRAMES { "too short" } else { "static or blurred" };
            warnings.push(format!("video: take {label} ({}) dropped: {why}, {} distinct frames", span_text(&cands, t.start, t.end), t.keys.len()));
            t.keys.clear();
        }
    }
    let mut kept: usize = takes.iter().map(|t| t.keys.len()).sum();
    if kept < 2 {
        warnings.push(format!("video: keyframe selection found {kept} distinct frames; falling back to an even spread of the candidates"));
        let all: Vec<usize> = subsample(&(0..cands.len()).collect::<Vec<_>>(), budget);
        for t in takes.iter_mut() {
            t.keys = all.iter().copied().filter(|i| *i >= t.start && *i < t.end).collect();
        }
        kept = all.len();
    }
    let live = takes.iter().filter(|t| !t.keys.is_empty()).count();
    let mut summary = format!("video: kept {kept} keyframes of a {budget}-frame budget in {live} take{}", if live == 1 { "" } else { "s" });
    if cuts.len() + 1 > videos.len() {
        summary.push_str(&format!(" ({} hard cut{} split)", cuts.len() + 1 - videos.len(), if cuts.len() + 1 - videos.len() == 1 { "" } else { "s" }));
    }
    summary.push_str(&format!("; skipped {blurred} blurred candidates, dropped {duplicates} near-duplicate picks (under {:.1}% of the width apart)", 100.0 * DUPLICATE_FLOOR));
    if kept < budget {
        summary.push_str("; the budget was not reached because the footage has no more distinct sharp frames");
    }
    warnings.push(summary);
    let mut out_frames = vec![];
    let mut slots: Vec<Option<Candidate>> = cands.into_iter().map(Some).collect();
    for (t, label) in takes.iter().zip(&labels) {
        for (k, &ci) in t.keys.iter().enumerate() {
            let Some(c) = slots[ci].take() else { continue };
            let id = format!("{label}-{:04}", k + 1);
            let dst = frames_dir.join(format!("{id}.png"));
            let _ = std::fs::remove_file(&dst);
            if std::fs::rename(&c.file, &dst).is_err() {
                let img = load(&c.file.to_string_lossy())?;
                save_png(&img, &dst.to_string_lossy())?;
            }
            out_frames.push((dst, FrameMeta { id: Some(id), timestamp_s: c.pts, take: Some(label.clone()) }, c.loaded));
        }
    }
    Ok(out_frames)
}

pub fn ingest_packet(args: &AutoArgs) -> Result<IngestedPacket, String> {
    let mut warnings: Vec<String> = vec![];
    let root = args.input.clone();
    let sources: Vec<PathBuf> = if args.videos.is_empty() { args.video.iter().cloned().collect() } else { args.videos.clone() };
    if let Some(r) = &root {
        if sources.is_empty() && !r.is_dir() {
            return Err(format!("ingest: input {} is not a directory", r.display()));
        }
    }
    let meta = match &root {
        Some(r) => read_json(&r.join("inputs.json"))?,
        None => None,
    };
    let raw: Vec<(PathBuf, FrameMeta, Loaded)> = if !sources.is_empty() {
        video_frames(&sources, &args.out, args.max_frames, args.video_height, &mut warnings)?
    } else {
        let r = root.as_ref().ok_or("ingest: give --input <dir>")?;
        let mut found = discover_frames(r, &frame_metadata(meta.as_ref()));
        if let Some(m) = args.max_frames {
            if found.len() > m {
                warnings.push(format!("--max-frames {m}: using an even subset of {} frames", found.len()));
                found = subsample(&found, m);
            }
        }
        let loaded: Vec<Result<Loaded, String>> = found.par_iter().map(|(p, _)| analyse(p)).collect();
        let mut out = vec![];
        for ((p, m), l) in found.into_iter().zip(loaded) {
            match l {
                Ok(l) => out.push((p, m, l)),
                Err(e) => warnings.push(format!("skipped unreadable frame: {e}")),
            }
        }
        out
    };
    let mut ids_seen: HashSet<String> = HashSet::new();
    let mut frames: Vec<FrameEntry> = vec![];
    let mut thumbs: Vec<Thumb> = vec![];
    for (path, m, l) in raw {
        let base = m.id.clone().filter(|s| !s.is_empty()).unwrap_or_else(|| stem_of(&path.to_string_lossy()));
        let mut id = base.clone();
        let mut k = 2;
        while !ids_seen.insert(id.clone()) {
            id = format!("{base}-{k}");
            k += 1;
        }
        frames.push(FrameEntry { id, path, timestamp_s: m.timestamp_s, take: m.take, width: l.width, height: l.height, sharpness: l.sharpness });
        thumbs.push(l.thumb);
    }
    let masks_dir = args.masks.clone().or_else(|| root.as_ref().map(|r| r.join("masks")).filter(|d| d.is_dir()));
    let masks: Vec<Option<MaskImage>> = match &masks_dir {
        Some(dir) => frames
            .par_iter()
            .map(|f| {
                mask_candidates(dir, &f.path).iter().find(|c| c.is_file()).and_then(|c| load_mask(c, f.width, f.height).ok())
            })
            .collect(),
        None => vec![None; frames.len()],
    };
    let mask_count = masks.iter().filter(|m| m.is_some()).count();
    let has_masks = mask_count > 0;
    if let Some(dir) = &masks_dir {
        if mask_count == 0 {
            warnings.push(format!("no masks matched the frames in {}", dir.display()));
        } else if mask_count < frames.len() {
            warnings.push(format!("masks missing for {} of {} frames", frames.len() - mask_count, frames.len()));
        }
    }
    let intr_path = args.intrinsics.clone().or_else(|| root.as_ref().map(|r| r.join("intrinsics.json")).filter(|p| p.is_file()));
    let mut intrinsics = match &intr_path {
        Some(p) => {
            let v = read_json(p)?.ok_or_else(|| format!("ingest: intrinsics {} not found", p.display()))?;
            Some(Intrinsics::from_contract_json(&v)?)
        }
        None => None,
    };
    if let (Some(k), Some(f)) = (&intrinsics, frames.first()) {
        intrinsics = Some(scale_intrinsics(k, f.width, f.height, &mut warnings));
    }
    if intrinsics.is_none() {
        warnings.push("no intrinsics supplied; focal length and lens distortion are self-calibrated".into());
    }
    let request_doc = match &args.requests {
        Some(p) => Some(read_json(p)?.ok_or_else(|| format!("ingest: requests {} not found", p.display()))?),
        None => None,
    };
    let mut scale_hints: Vec<ScaleHint> = meta.as_ref().map(scale_hints_from).unwrap_or_default();
    scale_hints.extend(request_doc.as_ref().map(scale_hints_from).unwrap_or_default());
    let requests = match &request_doc {
        Some(v) => requests_from(v),
        None => meta.as_ref().map(requests_from).unwrap_or_default(),
    };
    let loc_meta = meta.as_ref().and_then(|m| m.get("location")).filter(|l| l.is_object());
    let lng_lat = loc_meta.and_then(|l| l.get("lngLat")).and_then(Value::as_array).and_then(|a| Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])).filter(|p| p[0].is_finite() && p[1].is_finite());
    let fp_path = args
        .footprints
        .clone()
        .or_else(|| {
            let r = root.as_ref()?;
            loc_meta.and_then(|l| l.get("footprints")).and_then(Value::as_str).map(|s| r.join(s)).filter(|p| p.is_file())
        })
        .or_else(|| root.as_ref().map(|r| r.join("footprints.geojson")).filter(|p| p.is_file()));
    let footprints = match &fp_path {
        Some(p) => match read_json(p) {
            Ok(Some(v)) => parse_footprints(&v),
            Ok(None) => {
                warnings.push(format!("footprints {} not found", p.display()));
                vec![]
            }
            Err(e) => {
                warnings.push(format!("footprints unreadable: {e}"));
                vec![]
            }
        },
        None => vec![],
    };
    let ortho_path = root.as_ref().map(|r| r.join("orthoscene.jpg")).filter(|p| p.is_file());
    let ortho_meta = root.as_ref().and_then(|r| read_json(&r.join("orthoscene.json")).ok().flatten());
    let location = (lng_lat.is_some() || fp_path.is_some() || ortho_path.is_some() || ortho_meta.is_some()).then(|| GeoLocation { lng_lat, footprints_path: fp_path.clone(), ortho_path, ortho_meta });
    let n = frames.len();
    if n == 0 {
        warnings.push("no frames found".into());
    } else if n < 3 {
        warnings.push(format!("only {n} frames; at least 3 overlapping views are needed for a reconstruction"));
    } else if n < 8 {
        warnings.push(format!("few frames ({n}); camera registration may be incomplete"));
    }
    if n >= 2 {
        let mut sh: Vec<f64> = frames.iter().map(|f| f.sharpness).collect();
        let med = median(&mut sh);
        let blurred = frames.iter().filter(|f| f.sharpness < 0.3 * med).count();
        if blurred > 0 {
            warnings.push(format!("{blurred} of {n} frames look motion-blurred (Laplacian variance under 30% of the median)"));
        }
        let mut par: Vec<f64> = (1..n).into_par_iter().map(|i| parallax(&thumbs[i - 1], &thumbs[i])).collect();
        let mp = median(&mut par);
        if mp < 0.01 {
            warnings.push(format!("low parallax: consecutive frames move a median {:.2}% of the image width", 100.0 * mp));
        }
        let sizes: HashSet<(u32, u32)> = frames.iter().map(|f| (f.width, f.height)).collect();
        if sizes.len() > 1 {
            warnings.push(format!("frames come in {} different sizes", sizes.len()));
        }
    }
    let full_optical = n > 0 && intrinsics.is_some() && masks.iter().all(|m| m.is_some());
    Ok(IngestedPacket { frames, masks, intrinsics, location, footprints, requests, scale_hints, full_optical, has_masks, gsd_floor_m: None, warnings })
}

#[cfg(test)]
mod tests {
    use super::*;

    // A wide strip of blocky texture; a frame is a 128x72 window onto it, so sliding the window is camera motion.
    fn strip(seed: u64) -> Vec<f32> {
        let (w, h) = (6000usize, 72usize);
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 256) as f32
        };
        let blocks: Vec<f32> = (0..(w / 8) * (h / 8)).map(|_| next()).collect();
        (0..w * h).map(|i| blocks[(i / w / 8) * (w / 8) + (i % w) / 8]).collect()
    }

    fn frame(strip: &[f32], offset: usize) -> Thumb {
        let g: Vec<f32> = (0..72).flat_map(|y| strip[y * 6000 + offset..y * 6000 + offset + 128].iter().copied()).collect();
        thumbnail(&g, 128, 72, THUMB_W)
    }

    fn keys(takes: &[TakeSelection]) -> Vec<usize> {
        takes.iter().flat_map(|t| t.keys.iter().copied()).collect()
    }

    #[test]
    fn budget_is_the_keyframe_count() {
        let s = strip(1);
        let thumbs: Vec<Thumb> = (0..300).map(|i| frame(&s, 4 * i)).collect();
        let sharp: Vec<f64> = (0..300).map(|i| 100.0 + (i % 7) as f64).collect();
        for budget in [20, 72, 150] {
            let takes = select_keyframes(&sharp, &thumbs, &[], budget);
            let k = keys(&takes);
            assert_eq!(k.len(), budget, "budget {budget}");
            assert!(k.windows(2).all(|w| w[0] < w[1]));
            let widest = k.windows(2).map(|w| w[1] - w[0]).max().unwrap();
            assert!(widest <= 2 * 300 / budget + 1, "budget {budget} widest gap {widest}");
        }
        // More frames asked for than exist: every candidate, no more.
        assert_eq!(keys(&select_keyframes(&sharp[..30], &thumbs[..30], &[], 72)).len(), 30);
    }

    #[test]
    fn sharpest_frame_of_each_slot_wins_and_blur_is_skipped() {
        let s = strip(2);
        let thumbs: Vec<Thumb> = (0..200).map(|i| frame(&s, 4 * i)).collect();
        let sharp: Vec<f64> = (0..200).map(|i| if i % 10 == 7 { 300.0 } else if i % 10 == 5 { 5.0 } else { 100.0 }).collect();
        let takes = select_keyframes(&sharp, &thumbs, &[], 20);
        let k = keys(&takes);
        assert_eq!(k.len(), 20);
        assert!(k.iter().all(|i| i % 10 == 7), "{k:?}");
        assert_eq!(takes[0].blurred, 20);
        let k = keys(&select_keyframes(&sharp, &thumbs, &[], 200));
        assert!(k.iter().all(|i| i % 10 != 5) && k.len() == 180);
    }

    #[test]
    fn near_duplicate_frames_are_dropped() {
        let s = strip(3);
        // Fly, hover for 100 candidates, fly on.
        let offset = |i: usize| if i < 100 { 4 * i } else if i < 200 { 400 } else { 400 + 4 * (i - 200) };
        let thumbs: Vec<Thumb> = (0..300).map(|i| frame(&s, offset(i))).collect();
        let sharp = vec![100.0; 300];
        let takes = select_keyframes(&sharp, &thumbs, &[], 60);
        let k = keys(&takes);
        let hovering = k.iter().filter(|&&i| (101..200).contains(&i)).count();
        assert!(hovering <= 1, "{hovering} keyframes while hovering: {k:?}");
        assert!(k.len() > 54 && k.len() <= 60, "{}", k.len());
        assert!(takes[0].duplicates > 0 || hovering == 0);
        // A static shot is one frame however many are asked for.
        let still: Vec<Thumb> = (0..50).map(|_| frame(&s, 40)).collect();
        assert_eq!(keys(&select_keyframes(&sharp[..50], &still, &[], 20)).len(), 1);
    }

    #[test]
    fn hard_cuts_split_takes_and_a_fast_pan_does_not() {
        let (a, b, c) = (strip(4), strip(5), strip(6));
        let mut thumbs: Vec<Thumb> = (0..120).map(|i| frame(&a, 4 * i)).collect();
        thumbs.extend((0..80).map(|i| frame(&b, 4 * i)));
        thumbs.extend((0..4).map(|i| frame(&c, 4 * i)));
        let cuts = detect_cuts(&thumbs);
        assert_eq!(cuts, vec![120, 200]);
        let sharp = vec![100.0; thumbs.len()];
        let takes = select_keyframes(&sharp, &thumbs, &cuts, 50);
        assert_eq!(takes.iter().map(|t| (t.start, t.end)).collect::<Vec<_>>(), vec![(0, 120), (120, 200), (200, 204)]);
        for t in &takes {
            assert!(t.keys.iter().all(|&i| i >= t.start && i < t.end));
        }
        assert_eq!(keys(&takes).len(), 50);
        assert!((takes[0].keys.len() as i64 - 30).abs() <= 2 && (takes[1].keys.len() as i64 - 20).abs() <= 2, "{} {}", takes[0].keys.len(), takes[1].keys.len());
        let pan: Vec<Thumb> = (0..60).map(|i| frame(&a, if i < 30 { 4 * i } else { 120 + 24 * (i - 30) })).collect();
        assert!(detect_cuts(&pan).is_empty());
    }

    #[test]
    fn video_sources_and_download_arguments() {
        assert!(is_url("https://example.com/watch?v=abc") && is_url("HTTP://example.com/a.mp4"));
        assert!(!is_url("C:/clips/a.mp4") && !is_url("clips/https.mp4"));
        assert!(url_has_credentials("https://me:secret@example.com/a") && !url_has_credentials("https://example.com/a?mail=me@example.com"));
        assert!(is_video(Path::new("a/B.MP4")) && !is_video(Path::new("a/b.png")));
        let url = "https://example.com/watch?v=abc&t=1";
        let args = ytdlp_args(url, Path::new("out/video"), 720);
        assert_eq!(args[args.len() - 2], "--");
        assert_eq!(args[args.len() - 1], url);
        assert!(args.iter().any(|a| a == "res:720") && args.iter().any(|a| a == "--ignore-config") && args.iter().any(|a| a == "--no-playlist"));
        let mut warnings = vec![];
        assert!(download_video("https://me:secret@example.com/a", Path::new("unused"), 720, &mut warnings).unwrap_err().contains("password"));
        let dir = std::env::temp_dir().join(format!("sight-ingest-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("clips")).unwrap();
        for name in ["b.mp4", "a.MOV", "notes.txt"] {
            std::fs::write(dir.join("clips").join(name), b"x").unwrap();
        }
        let found = resolve_videos(&[dir.join("clips")], &dir, 1080, &mut warnings).unwrap();
        assert_eq!(found, vec![dir.join("clips").join("a.MOV"), dir.join("clips").join("b.mp4")]);
        assert!(resolve_videos(&[dir.join("missing.mp4")], &dir, 1080, &mut warnings).unwrap_err().contains("not found"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
