//! Parse time ranges and extract individual video frames.

use super::*;

/// Parse a timestamp in seconds (`"125.5"`), `MM:SS` (`"2:05.5"`), or `HH:MM:SS` (`"1:02:05"`).
pub fn parse_timestamp_s(raw: &str) -> crate::error::Result<f64> {
    let s = raw.trim().trim_end_matches('s').trim();
    if s.is_empty() {
        return Err("empty timestamp".into());
    }
    let parts: Vec<&str> = s.split(':').collect();
    let val = match parts.as_slice() {
        [sec] => sec.parse::<f64>().map_err(|_| format!("invalid timestamp \"{raw}\""))?,
        [min, sec] => {
            let m = min.parse::<f64>().map_err(|_| format!("invalid timestamp \"{raw}\""))?;
            let sc = sec.parse::<f64>().map_err(|_| format!("invalid timestamp \"{raw}\""))?;
            m * 60.0 + sc
        }
        [hr, min, sec] => {
            let h = hr.parse::<f64>().map_err(|_| format!("invalid timestamp \"{raw}\""))?;
            let m = min.parse::<f64>().map_err(|_| format!("invalid timestamp \"{raw}\""))?;
            let sc = sec.parse::<f64>().map_err(|_| format!("invalid timestamp \"{raw}\""))?;
            h * 3600.0 + m * 60.0 + sc
        }
        _ => {
            return Err(crate::Error::InvalidInput(format!(
                "invalid timestamp \"{raw}\" (use seconds, MM:SS, or HH:MM:SS)"
            )))
        }
    };
    if !val.is_finite() || val < 0.0 {
        return Err(crate::Error::InvalidInput(format!("timestamp \"{raw}\" must be >= 0")));
    }
    Ok(val)
}

pub fn build_grab_timestamps(
    at: Option<&str>,
    start: Option<f64>,
    end: Option<f64>,
    every: f64,
    max_frames: usize,
) -> crate::error::Result<Vec<f64>> {
    let mut ts = vec![];
    if let Some(list) = at {
        for tok in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            ts.push(parse_timestamp_s(tok)?);
        }
    }
    if let (Some(a), Some(b)) = (start, end) {
        if b < a {
            return Err(crate::Error::InvalidInput(format!("--end ({b:.2}s) must be >= --start ({a:.2}s)")));
        }
        let step = every.max(0.1);
        let mut t = a;
        while t <= b + 1e-6 && ts.len() < max_frames {
            ts.push(t);
            t += step;
        }
    } else if ts.is_empty() {
        if let Some(a) = start {
            ts.push(a);
        } else {
            return Err("sight grab: give --at <ts1,ts2,...> or --start <ts> --end <ts> [--every S]".into());
        }
    }
    ts.truncate(max_frames.max(1));
    Ok(ts)
}

pub(super) fn parse_res_height(res: Option<&str>) -> crate::error::Result<Option<u32>> {
    match res.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("native") | Some("max") | Some("full") => Ok(None),
        Some("4k") | Some("2160") | Some("2160p") => Ok(Some(2160)),
        Some("1440") | Some("1440p") => Ok(Some(1440)),
        Some("1080") | Some("1080p") => Ok(Some(1080)),
        Some("720") | Some("720p") => Ok(Some(720)),
        Some(other) => Ok(other
            .trim_end_matches('p')
            .parse::<u32>()
            .map(Some)
            .map_err(|_| format!("--res \"{other}\" is not native, 4k, 1080, 720, or a pixel height"))?),
    }
}

/// Extract the closest frame and record its actual presentation timestamp.
pub fn run_grab_cli(
    source: &str,
    flags: &crate::json::IndexMap<String, Option<String>>,
) -> crate::error::Result<Value> {
    match flags.get("select").map(|v| v.as_deref()) {
        None | Some(Some("time")) => super::keyframes::reject_flags(flags)?,
        Some(Some("parallax")) => return super::keyframes::run_cli(source, flags),
        Some(other) => {
            return Err(format!("--select \"{}\" is not time or parallax", other.unwrap_or("")).into())
        }
    }
    let out_dir = flags
        .get("out")
        .and_then(|v| v.as_deref())
        .map(PathBuf::from)
        .ok_or("sight grab: give --out <dir>")?;
    let at = flags.get("at").and_then(|v| v.as_deref());
    let start = match flags.get("start").and_then(|v| v.as_deref()) {
        Some(s) => Some(parse_timestamp_s(s)?),
        None => None,
    };
    let end = match flags.get("end").and_then(|v| v.as_deref()) {
        Some(s) => Some(parse_timestamp_s(s)?),
        None => None,
    };
    let every = flags
        .get("every")
        .and_then(|v| v.as_deref())
        .map(|s| s.parse::<f64>().map_err(|_| format!("--every \"{s}\" is not a number")))
        .transpose()?
        .unwrap_or(5.0);
    let max_frames = flags
        .get("max-frames")
        .and_then(|v| v.as_deref())
        .map(|s| s.parse::<usize>().map_err(|_| format!("--max-frames \"{s}\" is not a count")))
        .transpose()?
        .unwrap_or(24);
    let max_height = parse_res_height(flags.get("res").and_then(|v| v.as_deref()))?;
    let prefix = sanitize(flags.get("prefix").and_then(|v| v.as_deref()).unwrap_or("frame"));
    let timestamps = build_grab_timestamps(at, start, end, every, max_frames)?;

    let remote = is_url(source);
    if remote {
        return Err(crate::Error::InvalidInput(remote_error(source)));
    }
    let mut movie = Movie::open(Path::new(source)).map_err(|e| format!("sight grab: {source}: {e}"))?;
    let samples = movie.select(0., movie.duration, usize::MAX)?;
    if samples.is_empty() {
        return Err("movie has no frames".into());
    }
    let frames_dir = out_dir.join("frames");
    std::fs::create_dir_all(&frames_dir).map_err(|e| crate::Error::io(&frames_dir, e))?;

    let mut grabbed = vec![];
    let mut warnings = vec![];
    for (idx, &ts) in timestamps.iter().enumerate() {
        let secs = ts.floor() as u64;
        let ms = ((ts - ts.floor()) * 1000.0).round() as u64;
        let id = format!("{prefix}-{:02}-t{:05}s{:03}", idx + 1, secs, ms);
        let final_path = frames_dir.join(format!("{id}.png"));
        let tmp_path = frames_dir.join(format!(".{id}.tmp.png"));
        let _ = std::fs::remove_file(&tmp_path);

        if ts >= movie.duration {
            warnings.push(format!("requested {ts:.3}s is beyond the movie"));
            continue;
        }
        let idx = samples.partition_point(|&i| movie.video.samples[i].pts < ts);
        let sample = samples[idx.saturating_sub(1)..=(idx.min(samples.len() - 1))]
            .iter()
            .copied()
            .min_by(|&a, &b| {
                (movie.video.samples[a].pts - ts).abs().total_cmp(&(movie.video.samples[b].pts - ts).abs())
            })
            .ok_or("empty video sample interval")?;
        let actual = movie.video.samples[sample].pts;
        if (actual - ts).abs() > 0.0005 {
            warnings.push(format!("requested {ts:.3}s, closest frame is at {actual:.3}s"));
        }
        let img = movie.decode(sample, max_height)?;
        let loaded = analyse_image(&img);
        save_png(&img, &tmp_path.to_string_lossy())?;
        std::fs::rename(&tmp_path, &final_path).map_err(|e| crate::Error::io(&final_path, e))?;

        grabbed.push(crate::json::json!({
            "id": id,
            "file": format!("frames/{id}.png"),
            "path": final_path.to_string_lossy(),
            "timestampS": actual,
            "requestedTimestampS": ts,
            "width": loaded.width,
            "height": loaded.height,
            "sharpness": (loaded.sharpness * 100.0).round() / 100.0,
        }));
    }

    if grabbed.is_empty() {
        return Err(crate::Error::InvalidInput(format!(
            "sight grab: no frames could be extracted from {source} ({})",
            warnings.join("; ")
        )));
    }

    let inputs_path = out_dir.join("inputs.json");
    let manifest = crate::json::json!({
        "source": source,
        "remote": remote,
        "resolutionMode": max_height.map(|h| format!("{h}p")).unwrap_or_else(|| "native".into()),
        "frames": grabbed,
    });
    std::fs::write(&inputs_path, crate::json::to_string_pretty(&manifest)?)
        .map_err(|e| format!("{}: {e}", inputs_path.display()))?;

    Ok(crate::json::json!({
        "ok": true,
        "source": source,
        "outDir": out_dir.to_string_lossy(),
        "inputsJson": inputs_path.to_string_lossy(),
        "frameCount": grabbed.len(),
        "resolutionMode": max_height.map(|h| format!("{h}p")).unwrap_or_else(|| "native".into()),
        "frames": grabbed,
        "warnings": warnings,
        "next": format!("sight auto --input {} --out {}-recon --cad --render", out_dir.display(), out_dir.display()),
    }))
}
