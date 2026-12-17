//! Stage video candidates, keeping unpacked frames within the decode budget.

pub(super) struct VideoSelection {
    pub(super) max_frames: Option<usize>,
    pub(super) max_height: Option<u32>,
    pub(super) start_s: Option<f64>,
    pub(super) end_s: Option<f64>,
}

use super::*;

enum Raster {
    Planar(crate::video::Yuv420),
    Packed(Img),
}

impl Raster {
    fn read(movie: &mut Movie<std::fs::File>, index: usize, height: u32) -> crate::error::Result<Self> {
        if matches!(&movie.video.codec, b"avc1" | b"avc3") {
            movie.decode_yuv(index).map(Self::Planar)
        } else {
            movie.decode(index, Some(height)).map(Self::Packed)
        }
    }

    fn analyse(&self, rotation: u16, height: u32) -> (Loaded, usize) {
        match self {
            Self::Packed(img) => (analyse_image(img), img.px.len()),
            Self::Planar(p) => {
                let (w, h) = (p.width, p.height);
                let (dw, dh) = if rotation % 180 == 0 { (w, h) } else { (h, w) };
                let oh = dh.min(height as usize);
                let ow = ((dw * oh + dh / 2) / dh).max(1);
                // Compare adjacent frames in sensor coordinates. No RGB conversion
                // or display resampling is needed to rank candidates in a take.
                let y = &p.planes[0];
                (
                    Loaded {
                        width: ow as u32,
                        height: oh as u32,
                        sharpness: laplacian_variance_of(y, w, h),
                        thumb: thumbnail_of(y, w, h, THUMB_W),
                    },
                    p.planes.iter().map(Vec::len).sum(),
                )
            }
        }
    }

    fn display(self, rotation: u16, height: u32) -> (Img, Option<crate::features::Gray>) {
        match self {
            Self::Packed(img) => (img, None),
            Self::Planar(p) => {
                let img = crate::video::display(p.rgb(), rotation, Some(height));
                let gray = crate::features::Gray { w: p.width, h: p.height, v: p.luma() };
                if rotation == 0 && img.h == p.height {
                    return (img, Some(gray));
                }
                let (w, h) = if rotation % 180 == 0 { (p.width, p.height) } else { (p.height, p.width) };
                let mut v = Vec::with_capacity(img.w * img.h);
                for y in 0..img.h {
                    for x in 0..img.w {
                        let u = (x as f32 + 0.5) * w as f32 / img.w as f32 - 0.5;
                        let t = (y as f32 + 0.5) * h as f32 / img.h as f32 - 0.5;
                        let (a, b) = ((p.width - 1) as f32, (p.height - 1) as f32);
                        let (sx, sy) = match rotation {
                            90 => (t, b - u),
                            180 => (a - u, b - t),
                            270 => (a - t, u),
                            _ => (u, t),
                        };
                        v.push(gray.sample_bilinear(sx, sy));
                    }
                }
                let g = crate::features::Gray { w: img.w, h: img.h, v };
                (img, Some(g))
            }
        }
    }
}

struct Candidate {
    sample: usize,
    image: Option<Raster>,
    pts: Option<f64>,
    loaded: Loaded,
}

pub(super) fn analyse_image(img: &Img) -> Loaded {
    let g = gray_of(img);
    Loaded {
        width: img.w as u32,
        height: img.h as u32,
        sharpness: laplacian_variance(&g, img.w, img.h),
        thumb: thumbnail(&g, img.w, img.h, THUMB_W),
    }
}

fn span_text(cands: &[Candidate], start: usize, end: usize) -> String {
    match (
        cands.get(start).and_then(|c| c.pts),
        end.checked_sub(1).and_then(|e| cands.get(e)).and_then(|c| c.pts),
    ) {
        (Some(a), Some(b)) => format!("{a:.1}-{b:.1} s"),
        _ => format!("candidates {}-{}", start + 1, end),
    }
}

pub(super) fn video_frames(
    sources: &[PathBuf],
    cache: &mut crate::features::FeatureCache,
    shutter: Option<&crate::shutter::Calibration>,
    VideoSelection { max_frames, max_height, start_s, end_s }: VideoSelection,
    warnings: &mut Vec<String>,
) -> crate::error::Result<Vec<(PathBuf, FrameMeta, Loaded)>> {
    let max_height = max_height.unwrap_or(DEFAULT_VIDEO_HEIGHT).max(144);
    let videos = resolve_videos(sources)?;
    if videos.is_empty() {
        return Err("ingest: give --video <local file or directory>".into());
    }
    let budget = max_frames.unwrap_or(DEFAULT_VIDEO_FRAMES).max(2);
    let mut movies = videos
        .iter()
        .map(|path| Movie::open(path).map_err(|e| format!("{}: {e}", path.display())))
        .collect::<Result<Vec<_>, _>>()?;
    let total: f64 = movies.iter().map(|m| m.duration).sum();
    // Cache a bounded amount of candidate data. On long clips re-decode only
    // winners beyond the cap, never stage discarded candidates on disk.
    let mut cache_bytes = 128usize << 20;
    let mut stems: Vec<String> = vec![];
    let mut cands: Vec<Candidate> = vec![];
    let mut sensors = Vec::new();
    let mut video_start: Vec<usize> = vec![];
    for (v, video) in videos.iter().enumerate() {
        let movie = &mut movies[v];
        let share = budget as f64 * movie.duration / total;
        let want =
            ((share * 5.0).ceil() as usize).clamp(40, 400).max((share.ceil() as usize).saturating_mul(2));
        let start = start_s.unwrap_or(0.);
        let end = end_s.unwrap_or(movie.duration);
        let sync_count =
            movie.video.samples.iter().filter(|s| s.sync && s.pts >= start && s.pts < end).count();
        // Prefer sync-only oversampling whenever it satisfies the actual budget.
        let want = if sync_count >= share.ceil() as usize { want.min(sync_count) } else { want };
        let selection =
            movie.select_motion(start, end, want).map_err(|e| format!("{}: {e}", video.display()))?;
        if let Some(reason) = selection.fallback {
            warnings.push(format!("video {}: timestamp selection ({reason})", video.display()));
        } else if selection.p_frames != 0 {
            warnings.push(format!(
                "video {}: motion selection sampled {} P pictures, skipped {} B pictures",
                video.display(),
                selection.p_frames,
                selection.b_frames
            ));
        }
        let indices = selection.indices;
        let mut c = Vec::with_capacity(indices.len());
        // Read once in sample order. IDR pictures have no reference dependency,
        // so reconstruction and scoring can overlap without sharing a seek cursor.
        // Probe the first frame serially to limit simultaneous large rasters.
        let sync_only = indices.iter().all(|&i| movie.video.samples[i].sync);
        let avc = sync_only && matches!(&movie.video.codec, b"avc1" | b"avc3");
        let mut batch_size = 1;
        let mut pending = indices.as_slice();
        while !pending.is_empty() {
            let (batch, rest) = pending.split_at(batch_size.min(pending.len()));
            pending = rest;
            let decoded = if batch.len() == 1 {
                let sample = batch[0];
                let img = Raster::read(movie, sample, max_height)
                    .map_err(|e| format!("{} sample {sample}: {e}", video.display()))?;
                let stats = img.analyse(movie.video.rotation, max_height);
                vec![Ok((img, stats))]
            } else {
                let mut packets = Vec::with_capacity(batch.len());
                for &index in batch {
                    let sample = movie.video.samples[index].clone();
                    if !sample.sync {
                        return Err("inter-frame decode unsupported".into());
                    }
                    packets.push(movie.sample_data(&sample)?);
                }
                let track = &movie.video;
                packets
                    .par_iter()
                    .map(|data| {
                        let img = Raster::Planar(crate::video::decode_idr(&track.config, data)?);
                        let stats = img.analyse(track.rotation, max_height);
                        Ok::<_, crate::Error>((img, stats))
                    })
                    .collect::<Vec<_>>()
            };
            for (&sample, result) in batch.iter().zip(decoded) {
                let (img, (loaded, bytes)) =
                    result.map_err(|e| format!("{} sample {sample}: {e}", video.display()))?;
                if avc {
                    batch_size = ((32usize << 20) / bytes.max(1))
                        .clamp(1, 6)
                        .min(crate::scheduler::current_num_threads());
                }
                let image = if bytes <= cache_bytes {
                    cache_bytes -= bytes;
                    Some(img)
                } else {
                    None
                };
                let pts = Some(movie.video.samples[sample].pts);
                c.push(Candidate { sample, image, pts, loaded });
            }
        }
        let base = sanitize(&video.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
        let mut stem = base.clone();
        let mut k = 2;
        while stems.contains(&stem) {
            stem = format!("{base}-{k}");
            k += 1;
        }
        warnings.push(format!(
            "video {stem}: decoded {} {} candidates from {} samples in {}",
            c.len(),
            if sync_only { "sync" } else { "presentation" },
            movie.video.samples.len(),
            video.display()
        ));
        if shutter.is_some() {
            if movie.video.rotation != 0 {
                return Err("rollingShutter requires unrotated sensor rows".into());
            }
            let data = movie.telemetry()?;
            if data.gyro.is_empty()
                || data.gyro.iter().any(|g| g.units != "rad/s" || g.orientation != data.gyro[0].orientation)
                || data.gyro.windows(2).any(|w| w[0].time >= w[1].time)
            {
                return Err(
                    "rollingShutter requires a single ordered rad/s gyro stream with consistent axes".into(),
                );
            }
            warnings.push(format!("video {stem}: calibrated rotational deskew using {} gyro values with packet-interpolated timing", data.gyro.len()));
            sensors.push(data.gyro);
        } else if !movie.metadata.is_empty() {
            match movie.telemetry() {
                Ok(data) => warnings.push(format!("video {stem}: {}", data.summary())),
                Err(e) => warnings.push(format!("video {stem}: metadata unavailable: {e}")),
            }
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
        labels.push(if per_video[v] > 1 {
            format!("{}-t{:02}", stems[v], seen[v])
        } else {
            stems[v].clone()
        });
    }
    let (mut blurred, mut duplicates) = (0, 0);
    for (t, label) in takes.iter_mut().zip(&labels) {
        blurred += t.blurred;
        duplicates += t.duplicates;
        if usable > 0 && t.keys.len() < MIN_TAKE_FRAMES {
            let why = if t.end - t.start < MIN_TAKE_FRAMES { "too short" } else { "static or blurred" };
            warnings.push(format!(
                "video: take {label} ({}) dropped: {why}, {} distinct frames",
                span_text(&cands, t.start, t.end),
                t.keys.len()
            ));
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
    let mut summary = format!(
        "video: kept {kept} keyframes of a {budget}-frame budget in {live} take{}",
        if live == 1 { "" } else { "s" }
    );
    if cuts.len() + 1 > videos.len() {
        summary.push_str(&format!(
            " ({} hard cut{} split)",
            cuts.len() + 1 - videos.len(),
            if cuts.len() + 1 - videos.len() == 1 { "" } else { "s" }
        ));
    }
    summary.push_str(&format!("; skipped {blurred} blurred candidates, dropped {duplicates} near-duplicate picks (under {:.1}% of the width apart)", 100.0 * DUPLICATE_FLOOR));
    if kept < budget {
        summary
            .push_str("; the budget was not reached because the footage has no more distinct sharp frames");
    }
    warnings.push(summary);
    let mut out_frames = vec![];
    let mut slots: Vec<Option<Candidate>> = cands.into_iter().map(Some).collect();
    for (t, label) in takes.iter().zip(&labels) {
        for (k, &ci) in t.keys.iter().enumerate() {
            let Some(c) = slots[ci].take() else { continue };
            let id = format!("{label}-{:04}", k + 1);
            let dst = PathBuf::from(format!("video/{ci}/{id}.png"));
            let movie = &mut movies[video_of(ci)];
            let raster = match c.image {
                Some(raster) => raster,
                None => Raster::read(movie, c.sample, max_height)?,
            };
            let (img, luma) = raster.display(movie.video.rotation, max_height);
            let (img, luma) = if let Some(calibration) = shutter {
                (
                    calibration.correct(
                        img,
                        &sensors[video_of(ci)],
                        c.pts.ok_or("missing frame timestamp")?,
                    )?,
                    None,
                )
            } else {
                (img, luma)
            };
            cache.insert_source(dst.clone(), img, luma);
            out_frames.push((
                dst,
                FrameMeta { id: Some(id), timestamp_s: c.pts, take: Some(label.clone()) },
                c.loaded,
            ));
        }
    }
    Ok(out_frames)
}
