//! Read analysis samples and full frames from a movie or a directory of frames.

use super::{invalid, AnalysisFrame, Sample};
use crate::error::Result;
use crate::image::{load, Img};
use crate::ingest::{discover_frames, frame_metadata, laplacian_variance_of, read_json};
use crate::scheduler::prelude::*;
use crate::video::Movie;
use std::path::{Path, PathBuf};

/// Most extra frames decoded across a gap where tracking failed.
const BRIDGE_FRAMES: usize = 7;

type Reader = Movie<std::fs::File>;

/// One frame the source can deliver.
#[derive(Clone, Debug)]
pub(super) struct Entry {
    /// Seconds into the original video.
    pub at: f64,
    /// Movie sample index or position in the frame list.
    index: usize,
}

enum Media {
    Movie { path: PathBuf, reader: Box<Reader> },
    Stills { files: Vec<PathBuf>, ids: Vec<Option<String>> },
}

pub(super) struct Source {
    media: Media,
    /// Every deliverable frame inside the window, in time order.
    pub entries: Vec<Entry>,
    /// Display size of the source frames.
    pub size: (usize, usize),
    pub warnings: Vec<String>,
}

fn sample_of(at: f64, frame: AnalysisFrame) -> Sample {
    Sample { at, sharpness: laplacian_variance_of(&frame.luma, frame.w, frame.h), frame }
}

fn still_frame(img: &Img) -> AnalysisFrame {
    AnalysisFrame::from_bytes(&img.px, img.w, img.h, 3, 0)
}

/// Decode one movie frame for analysis, with its display size.
fn movie_frame(reader: &mut Reader, index: usize) -> Result<(AnalysisFrame, (usize, usize))> {
    let context = |e: crate::Error| e.context(format!("video sample {index}"));
    if matches!(&reader.video.codec, b"avc1" | b"avc3" | b"hvc1" | b"hev1" | b"mp4v") {
        let p = reader.decode_yuv(index).map_err(context)?;
        let rot = reader.video.rotation;
        let size = if rot % 180 == 0 { (p.width, p.height) } else { (p.height, p.width) };
        let mut frame = AnalysisFrame::from_bytes(&p.planes[0], p.width, p.height, 1, rot);
        if !p.full_range {
            for v in &mut frame.luma {
                *v = (((*v as i32 - 16) * 255 + 109) / 219).clamp(0, 255) as u8;
            }
        }
        return Ok((frame, size));
    }
    let img = reader.decode(index, None).map_err(context)?;
    Ok((still_frame(&img), (img.w, img.h)))
}

fn open_movie(path: &Path) -> Result<Reader> {
    Movie::open(path).map_err(|e| e.context(path.display().to_string()))
}

/// Run `f` over movie samples in ascending order, splitting the work into runs that
/// each start at a sync sample and decode on their own handle.
fn decode_runs<T: Send>(
    path: &Path,
    reader: &mut Reader,
    indices: &[usize],
    f: impl Fn(&mut Reader, usize, usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let lanes = crate::scheduler::current_num_threads().max(1);
    let samples = &reader.video.samples;
    let mut runs: Vec<std::ops::Range<usize>> = vec![];
    let mut start = 0;
    for lane in 1..lanes {
        let goal = (indices.len() * lane / lanes).max(start + 1);
        let cut = (goal..indices.len()).find(|&k| (indices[k - 1] + 1..=indices[k]).any(|i| samples[i].sync));
        match cut {
            Some(k) => {
                runs.push(start..k);
                start = k;
            }
            None => break,
        }
    }
    runs.push(start..indices.len());
    let run = |r: &mut Reader, span: std::ops::Range<usize>| -> Result<Vec<T>> {
        span.map(|k| f(r, k, indices[k])).collect()
    };
    if runs.len() == 1 {
        return run(reader, 0..indices.len());
    }
    let parts: Vec<Result<Vec<T>>> =
        runs.into_par_iter().map(|span| run(&mut open_movie(path)?, span)).collect();
    let mut out = Vec::with_capacity(indices.len());
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

impl Source {
    /// Open a movie or frame directory. `offset` is the original time of the file's start.
    pub(super) fn open(path: &Path, offset: f64, from: Option<f64>, to: Option<f64>) -> Result<Self> {
        let mut src = if path.is_dir() { Self::stills(path, offset)? } else { Self::movie(path, offset)? };
        let (lo, hi) = (from.unwrap_or(f64::NEG_INFINITY), to.unwrap_or(f64::INFINITY));
        let span = (src.entries.first().map_or(0.0, |e| e.at), src.entries.last().map_or(0.0, |e| e.at));
        src.entries.retain(|e| e.at >= lo - 1e-6 && e.at <= hi + 1e-6);
        let Some(first) = src.entries.first().cloned() else {
            return Err(invalid(format!(
                "no frames between {lo:.3} and {hi:.3} s; {} covers {:.3}-{:.3} s",
                path.display(),
                span.0,
                span.1
            )));
        };
        src.size = match &mut src.media {
            Media::Movie { reader, .. } => movie_frame(reader, first.index)?.1,
            Media::Stills { files, .. } => {
                let img = load(&files[first.index].to_string_lossy())?;
                (img.w, img.h)
            }
        };
        Ok(src)
    }

    fn movie(path: &Path, offset: f64) -> Result<Self> {
        let reader = open_movie(path)?;
        let entries = reader
            .select(0.0, reader.duration, usize::MAX)?
            .into_iter()
            .map(|index| Entry { at: offset + reader.video.samples[index].pts, index })
            .collect();
        Ok(Self {
            media: Media::Movie { path: path.to_path_buf(), reader: Box::new(reader) },
            entries,
            size: (0, 0),
            warnings: vec![],
        })
    }

    fn stills(dir: &Path, offset: f64) -> Result<Self> {
        let meta = frame_metadata(read_json(&dir.join("inputs.json"))?.as_ref());
        let mut found = discover_frames(dir, &meta);
        if found.is_empty() {
            return Err(invalid(format!("no frames in {}", dir.display())));
        }
        let mut warnings = vec![];
        let timed = found.iter().all(|(_, m)| m.timestamp_s.is_some());
        if timed {
            found.sort_by(|a, b| a.1.timestamp_s.unwrap_or(0.0).total_cmp(&b.1.timestamp_s.unwrap_or(0.0)));
        } else {
            warnings.push("frames carry no timestamps; each frame's position stands in for seconds".into());
        }
        let entries = found
            .iter()
            .enumerate()
            .map(|(index, (_, m))| Entry {
                at: offset + if timed { m.timestamp_s.unwrap_or(0.0) } else { index as f64 },
                index,
            })
            .collect();
        let (files, ids) = found.into_iter().map(|(p, m)| (p, m.id)).unzip();
        Ok(Self { media: Media::Stills { files, ids }, entries, size: (0, 0), warnings })
    }

    pub(super) fn is_movie(&self) -> bool {
        matches!(self.media, Media::Movie { .. })
    }

    /// Id the source gave this frame.
    pub(super) fn given_id(&self, e: usize) -> Option<&str> {
        match &self.media {
            Media::Stills { ids, .. } => ids[self.entries[e].index].as_deref(),
            Media::Movie { .. } => None,
        }
    }

    pub(super) fn still(&self, e: usize) -> Option<&Path> {
        match &self.media {
            Media::Stills { files, .. } => Some(&files[self.entries[e].index]),
            Media::Movie { .. } => None,
        }
    }

    /// Entry nearest `at`, if `at` lies within the window.
    pub(super) fn nearest(&self, at: f64) -> Option<usize> {
        let n = self.entries.len();
        let (lo, hi) = (self.entries.first()?.at, self.entries.last()?.at);
        let slack = if n > 1 { (hi - lo) / (n - 1) as f64 } else { 0.0 } + 1e-6;
        if !(at >= lo - slack && at <= hi + slack) {
            return None;
        }
        let k = self.entries.partition_point(|e| e.at < at).min(n - 1);
        Some(if k > 0 && at - self.entries[k - 1].at < self.entries[k].at - at { k - 1 } else { k })
    }

    fn is_sync(&self, e: usize) -> bool {
        match &self.media {
            Media::Movie { reader, .. } => reader.video.samples[self.entries[e].index].sync,
            Media::Stills { .. } => true,
        }
    }

    /// Entries about `every` seconds apart. Sync frames alone serve when they are that dense.
    pub(super) fn schedule(&self, every: f64) -> Vec<usize> {
        let n = self.entries.len();
        let sync: Vec<usize> = (0..n).filter(|&e| self.is_sync(e)).collect();
        let dense = sync.len() >= 2
            && sync.windows(2).all(|w| self.entries[w[1]].at - self.entries[w[0]].at <= every * 1.05);
        let pool: Vec<usize> = if dense { sync } else { (0..n).collect() };
        let mut out: Vec<usize> = vec![];
        let mut next = f64::NEG_INFINITY;
        for (k, &e) in pool.iter().enumerate() {
            let at = self.entries[e].at;
            if at + 1e-6 < next {
                continue;
            }
            // Take whichever neighbour lies closer to the goal.
            let pick = match k.checked_sub(1).map(|j| pool[j]) {
                Some(p) if next.is_finite() && next - self.entries[p].at < at - next => p,
                _ => e,
            };
            if out.last() != Some(&pick) {
                out.push(pick);
            }
            next = if next.is_finite() && at - next < every { next + every } else { at + every };
        }
        if let Some(&last) = pool.last() {
            if out.last().is_some_and(|&e| self.entries[last].at - self.entries[e].at > 0.5 * every) {
                out.push(last);
            }
        }
        out
    }

    /// Entries strictly between `a` and `b`, thinned to about `count`.
    pub(super) fn between(&self, a: usize, b: usize, count: usize) -> Vec<usize> {
        let gap = b.saturating_sub(a + 1);
        let count = count.min(gap);
        (1..=count).map(|i| a + (i * (gap + 1) + count.div_ceil(2)) / (count + 1)).collect()
    }

    pub(super) fn bridge(&mut self, a: usize, b: usize) -> Vec<AnalysisFrame> {
        let extra = self.between(a, b, BRIDGE_FRAMES);
        self.samples(&extra).map(|s| s.into_iter().map(|s| s.frame).collect()).unwrap_or_default()
    }

    /// Decode the given entries, which must ascend, for analysis.
    pub(super) fn samples(&mut self, picks: &[usize]) -> Result<Vec<Sample>> {
        let entries = &self.entries;
        match &mut self.media {
            Media::Movie { path, reader } => {
                let indices: Vec<usize> = picks.iter().map(|&e| entries[e].index).collect();
                decode_runs(path, reader, &indices, |r, k, i| {
                    Ok(sample_of(entries[picks[k]].at, movie_frame(r, i)?.0))
                })
            }
            Media::Stills { files, .. } => picks
                .par_iter()
                .map(|&e| {
                    let img = load(&files[entries[e].index].to_string_lossy())?;
                    Ok(sample_of(entries[e].at, still_frame(&img)))
                })
                .collect::<Vec<Result<Sample>>>()
                .into_iter()
                .collect(),
        }
    }

    /// Decode full frames for the given ascending entries and hand each to `f`.
    pub(super) fn frames<T: Send>(
        &mut self,
        picks: &[usize],
        max_height: Option<u32>,
        f: impl Fn(usize, Img) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let entries = &self.entries;
        match &mut self.media {
            Media::Movie { path, reader } => {
                let indices: Vec<usize> = picks.iter().map(|&e| entries[e].index).collect();
                decode_runs(path, reader, &indices, |r, k, i| f(picks[k], r.decode(i, max_height)?))
            }
            Media::Stills { files, .. } => picks
                .par_iter()
                .map(|&e| {
                    let img = load(&files[entries[e].index].to_string_lossy())?;
                    f(e, crate::video::display(img, 0, max_height))
                })
                .collect::<Vec<Result<T>>>()
                .into_iter()
                .collect(),
        }
    }
}
