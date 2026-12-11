use crate::auto_types::*;
use crate::image::{load, save_png, Img};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

const IMAGE_EXTS: [&str; 3] = ["png", "jpg", "jpeg"];
const THUMB_W: usize = 64;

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

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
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

pub fn select_keyframes(sharp: &[f64], thumbs: &[Thumb], target: f64) -> Vec<usize> {
    let n = sharp.len();
    let ok: Vec<bool> = (0..n)
        .map(|i| {
            let lo = i.saturating_sub(7);
            let hi = (i + 8).min(n);
            let mut win: Vec<f64> = sharp[lo..hi].to_vec();
            let m = median(&mut win);
            sharp[i] >= 0.45 * m
        })
        .collect();
    let Some(first) = (0..n).find(|&i| ok[i]) else { return vec![] };
    let mut keys = vec![first];
    let mut window_start: Option<usize> = None;
    for i in first + 1..n {
        if !ok[i] {
            continue;
        }
        let last = *keys.last().unwrap_or(&first);
        let p = parallax(&thumbs[last], &thumbs[i]);
        if p >= 0.7 * target && window_start.is_none() {
            window_start = Some(i);
        }
        if p >= target {
            let s = window_start.unwrap_or(i);
            let best = (s..=i).filter(|&k| ok[k]).max_by(|&a, &b| sharp[a].partial_cmp(&sharp[b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(i);
            if best > last {
                keys.push(best);
            }
            window_start = None;
        }
    }
    keys
}

struct CandidateDir(PathBuf);

impl CandidateDir {
    fn create(parent: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        for attempt in 0..100 {
            let dir = parent.join(format!(".candidates-{}-{attempt}", std::process::id()));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("{}: {e}", dir.display())),
            }
        }
        Err(format!("could not allocate video scratch space in {}", parent.display()))
    }
}

impl Drop for CandidateDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn video_frames(video: &Path, out: &Path, max_frames: Option<usize>, warnings: &mut Vec<String>) -> Result<Vec<(PathBuf, FrameMeta, Loaded)>, String> {
    if !video.is_file() {
        return Err(format!("ingest: video {} not found", video.display()));
    }
    if !ffmpeg_available() {
        return Err("ingest: --video needs ffmpeg on PATH to decode frames; install ffmpeg or pass extracted frames with --input".into());
    }
    let max_frames = max_frames.unwrap_or(60).max(2);
    let duration = probe_duration(video);
    let candidates = max_frames.saturating_mul(5).clamp(40, 400) as f64;
    let fps = match duration {
        Some(d) => (candidates / d).clamp(0.5, 30.0),
        None => 4.0,
    };
    let frames_dir = out.join("frames");
    let scratch = CandidateDir::create(&frames_dir)?;
    let cand_dir = &scratch.0;
    let filter = format!("fps={fps:.6},scale='min(1920,iw)':-2,showinfo");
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
    let mut good: Vec<(usize, Loaded)> = vec![];
    for (i, l) in loaded.into_iter().enumerate() {
        if let Ok(l) = l {
            good.push((i, l));
        }
    }
    let sharp: Vec<f64> = good.iter().map(|g| g.1.sharpness).collect();
    let thumbs: Vec<Thumb> = good.iter().map(|g| g.1.thumb.clone()).collect();
    let want = max_frames.min(good.len());
    let mut target = 0.06;
    let mut keys = select_keyframes(&sharp, &thumbs, target);
    for _ in 0..4 {
        if keys.len() >= want.min(12) {
            break;
        }
        target *= 0.5;
        keys = select_keyframes(&sharp, &thumbs, target);
    }
    if keys.len() < 2 {
        keys = (0..good.len()).collect();
    }
    let unreadable = files.len() - good.len();
    let keys = subsample(&keys, max_frames);
    warnings.push(format!("video: decoded {} candidate frames at {fps:.2} fps, kept {} keyframes (parallax target {:.3} of width)", files.len(), keys.len(), target));
    if unreadable > 0 {
        warnings.push(format!("video: {unreadable} candidate frames were unreadable"));
    }
    let stem = sanitize(&video.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    let mut out_frames = vec![];
    let mut good_opt: Vec<Option<(usize, Loaded)>> = good.into_iter().map(Some).collect();
    for (k, &gi) in keys.iter().enumerate() {
        let Some((fi, l)) = good_opt[gi].take() else { continue };
        let id = format!("{stem}-{:04}", k + 1);
        let dst = frames_dir.join(format!("{id}.png"));
        let src = &files[fi];
        if std::fs::rename(src, &dst).is_err() {
            let img = load(&src.to_string_lossy())?;
            save_png(&img, &dst.to_string_lossy())?;
        }
        let ts = pts.get(fi).copied();
        out_frames.push((dst, FrameMeta { id: Some(id), timestamp_s: ts, take: Some(stem.clone()) }, l));
    }
    Ok(out_frames)
}

#[test]
fn video_scratch_only_cleans_up_its_own_directory() {
    let root = CandidateDir::create(&std::env::temp_dir()).unwrap();
    let existing = root.0.join("candidates");
    std::fs::create_dir(&existing).unwrap();
    let first = CandidateDir::create(&root.0).unwrap();
    let second = CandidateDir::create(&root.0).unwrap();
    let path = second.0.clone();
    std::fs::write(path.join("test.png"), b"test").unwrap();
    drop(second);
    assert!(!path.exists());
    assert!(first.0.is_dir() && existing.is_dir());
}

pub fn ingest_packet(args: &AutoArgs) -> Result<IngestedPacket, String> {
    let mut warnings: Vec<String> = vec![];
    let root = args.input.clone();
    if let Some(r) = &root {
        if args.video.is_none() && !r.is_dir() {
            return Err(format!("ingest: input {} is not a directory", r.display()));
        }
    }
    let meta = match &root {
        Some(r) => read_json(&r.join("inputs.json"))?,
        None => None,
    };
    let mut complete = true;
    let raw: Vec<(PathBuf, FrameMeta, Loaded)> = if let Some(video) = &args.video {
        video_frames(video, &args.out, args.max_frames, &mut warnings)?
    } else {
        let r = root.as_ref().ok_or("ingest: give --input <dir>")?;
        let mut found = discover_frames(r, &frame_metadata(meta.as_ref()));
        if let Some(m) = args.max_frames {
            if found.len() > m {
                complete = false;
                warnings.push(format!("--max-frames {m}: using an even subset of {} frames", found.len()));
                found = subsample(&found, m);
            }
        }
        let loaded: Vec<Result<Loaded, String>> = found.par_iter().map(|(p, _)| analyse(p)).collect();
        let mut out = vec![];
        for ((p, m), l) in found.into_iter().zip(loaded) {
            match l {
                Ok(l) => out.push((p, m, l)),
                Err(e) => {
                    complete = false;
                    warnings.push(format!("skipped unreadable frame: {e}"));
                }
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
    let full_optical = complete && n > 0 && intrinsics.is_some() && masks.iter().all(|m| m.is_some());
    Ok(IngestedPacket { frames, masks, intrinsics, location, footprints, requests, scale_hints, full_optical, has_masks, gsd_floor_m: None, warnings })
}
