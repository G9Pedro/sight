//! Seekable ISO BMFF ingestion. Only the movie index and selected access units
//! need to reside in memory. Times are presentation seconds on the movie clock.
use crate::image::Img;
use std::{
    fs::File,
    io::{Cursor, Read, Seek, SeekFrom},
    path::Path,
};
mod avc;
mod batch;
mod external;
mod fragments;
mod headers;
mod hevc;
mod matroska;
mod mpeg4;
mod selection;
pub(crate) use external::handles as is_external;
pub use external::{enable_ffmpeg, ffmpeg_enabled};
pub use selection::{MotionSelection, PictureMotion};
/// Native sensor raster, before track rotation and resizing. The three planes
/// are tightly packed Y, Cb and Cr. Chroma dimensions are half the luma size.
#[derive(Clone)]
pub struct Yuv420 {
    pub width: usize,
    pub height: usize,
    pub planes: [Vec<u8>; 3],
    pub full_range: bool,
    pub matrix_coefficients: usize,
}
impl Yuv420 {
    /// Normalized encoded luma, without an RGB round trip or clamping headroom.
    pub fn luma(&self) -> Vec<f32> {
        let (black, range) = if self.full_range { (0., 255.) } else { (16., 219.) };
        self.planes[0].iter().map(|&v| (v as f32 - black) / range).collect()
    }
}
mod dji;
pub use dji::{AttitudePacket, Dji};
mod telemetry;
use crate::error::Result as R;
pub use telemetry::*;
const LIMIT: usize = 64 << 20;
const MAX_SAMPLES: usize = 2_000_000;
fn check(ok: bool, msg: &str) -> R<()> {
    if ok {
        Ok(())
    } else {
        Err(crate::Error::Format(msg.to_owned()))
    }
}
fn bytes<const N: usize>(s: &[u8], p: usize) -> R<[u8; N]> {
    s.get(p..).and_then(|s| s.first_chunk::<N>()).copied().ok_or("truncated movie field".into())
}
fn u16at(s: &[u8], p: usize) -> R<u16> {
    Ok(u16::from_be_bytes(bytes(s, p)?))
}
fn num(s: &[u8], p: usize) -> R<usize> {
    Ok(u32::from_be_bytes(bytes(s, p)?) as usize)
}
fn wide(s: &[u8], p: usize) -> R<u64> {
    Ok(u64::from_be_bytes(bytes(s, p)?))
}
fn header(s: &[u8], len: u64) -> R<([u8; 4], usize, u64)> {
    let (h, n) = match num(s, 0)? {
        0 => (8, len),
        1 => (16, wide(s, 8)?),
        v => (8, v as u64),
    };
    check(n >= h as u64 && n <= len, "invalid movie box size")?;
    Ok((bytes(s, 4)?, h, n))
}
fn boxes(mut s: &[u8]) -> R<Vec<([u8; 4], &[u8])>> {
    let mut out = vec![];
    while !s.is_empty() {
        check(out.len() < 65536, "too many boxes")?;
        let (k, h, n) = header(s, s.len() as u64)?;
        out.push((k, &s[h..n as usize]));
        s = &s[n as usize..];
    }
    Ok(out)
}
fn opt<'a>(s: &'a [u8], key: &[u8; 4]) -> R<Option<&'a [u8]>> {
    Ok(boxes(s)?.into_iter().find(|(k, _)| k == key).map(|x| x.1))
}
fn get<'a>(s: &'a [u8], key: &[u8; 4]) -> R<&'a [u8]> {
    Ok(opt(s, key)?.ok_or_else(|| format!("missing {} box", String::from_utf8_lossy(key)))?)
}
#[derive(Debug, Clone)]
pub struct Sample {
    pub offset: u64,
    pub size: usize,
    pub pts: f64,
    pub duration: f64,
    pub sync: bool,
}
#[derive(Debug)]
pub struct Track {
    pub codec: [u8; 4],
    pub samples: Vec<Sample>,
    pub config: Vec<u8>,
    pub rotation: u16,
}
enum Decoder {
    Avc(Box<avc::Decoder>),
    Hevc(Box<hevc::Decoder>),
    Mpeg4(Box<mpeg4::Decoder>),
}
impl Decoder {
    fn new(track: &Track) -> R<Self> {
        Ok(match &track.codec {
            b"avc1" | b"avc3" => Self::Avc(Box::new(avc::Decoder::new(&track.config)?)),
            b"hvc1" | b"hev1" => Self::Hevc(Box::new(hevc::Decoder::new(&track.config)?)),
            b"mp4v" => Self::Mpeg4(Box::new(mpeg4::Decoder::new(&track.config)?)),
            _ => return Err("unsupported predictive video codec".into()),
        })
    }
    fn decode(&mut self, data: &[u8], export: bool) -> R<Option<Yuv420>> {
        match self {
            Self::Avc(d) => d.decode(data, export, true),
            Self::Hevc(d) => d.decode(data, export),
            Self::Mpeg4(d) => d.decode(data, export),
        }
    }
}

// The container's sample order is decode order. Edits can hide reference
// pictures, and composition offsets can reorder them before presentation.
#[derive(Default)]
struct VideoSeek {
    decoder: Option<Decoder>,
    next: usize,
    pending: Vec<(usize, Yuv420)>,
}
pub struct Movie<T> {
    coded: Vec<Sample>,
    presentation: Vec<usize>,
    seek: VideoSeek,
    source: T,
    pub video: Track,
    pub metadata: Vec<Track>,
    pub duration: f64,
}
fn rows(s: &[u8], stride: usize) -> R<std::slice::ChunksExact<'_, u8>> {
    let n = num(s, 4)?;
    check(n <= MAX_SAMPLES && s.len() - 8 == n * stride, "invalid table length")?;
    Ok(s[8..].chunks_exact(stride))
}
fn scale(s: &[u8]) -> R<f64> {
    let v = bytes::<1>(s, 0)?[0];
    check(v <= 1, "unknown header version")?;
    let t = num(s, 12 + 8 * v as usize)?;
    check(t > 0, "zero timescale")?;
    Ok(t as f64)
}
fn edits(t: &[u8], movie: f64, media: f64) -> R<(f64, f64, f64)> {
    let Some(e) = opt(t, b"edts")? else {
        return Ok((0., 0., f64::INFINITY));
    };
    let e = get(e, b"elst")?;
    let v = bytes::<1>(e, 0)?[0];
    check(v <= 1, "unknown edit version")?;
    let mut delay = 0.;
    let mut edit = None;
    for r in rows(e, 12 + 8 * v as usize)? {
        check(
            edit.is_none() && num(r, r.len() - 4)? == 65536,
            "unsupported multiple or non-unit media edits",
        )?;
        let (len, start) = if v == 0 {
            (num(r, 0)? as f64, num(r, 4)? as i32 as i64)
        } else {
            (wide(r, 0)? as f64, wide(r, 8)? as i64)
        };
        if start == -1 {
            delay += len / movie
        } else {
            check(start >= 0, "negative edit")?;
            edit = Some((delay - start as f64 / media, delay, delay + len / movie))
        }
    }
    edit.ok_or("empty edit list".into())
}
fn rotation(t: &[u8]) -> R<u16> {
    let Some(s) = opt(t, b"tkhd")? else {
        return Ok(0);
    };
    let p = if bytes::<1>(s, 0)?[0] == 1 { 52 } else { 40 };
    match [num(s, p)? as i32, num(s, p + 4)? as i32, num(s, p + 12)? as i32, num(s, p + 16)? as i32] {
        [65536, 0, 0, 65536] => Ok(0),
        [0, 65536, -65536, 0] => Ok(90),
        [-65536, 0, 0, -65536] => Ok(180),
        [0, -65536, 65536, 0] => Ok(270),
        _ => Err("unsupported video display matrix".into()),
    }
}
struct IndexedTrack {
    video: bool,
    track: Track,
    start: f64,
    end: f64,
}
fn track(t: &[u8], movie: f64, ranges: &[(u64, u64)], remaining: &mut usize) -> R<Option<IndexedTrack>> {
    let m = get(t, b"mdia")?;
    let handler = bytes::<4>(get(m, b"hdlr")?, 8)?;
    let video = &handler == b"vide";
    if !video && !matches!(&handler, b"meta" | b"text" | b"sbtl" | b"subt" | b"mdta" | b"data" | b"gpmd") {
        return Ok(None);
    }
    let s = get(get(m, b"minf")?, b"stbl")?;
    let stsd = get(s, b"stsd")?;
    check(num(stsd, 4)? == 1, "unsupported sample description changes")?;
    let entries = boxes(&stsd[8..])?;
    check(entries.len() == 1, "invalid sample description count")?;
    let (codec, entry) = entries[0];
    let config = if matches!(&codec, b"avc1" | b"avc3") {
        get(entry.get(78..).ok_or("short video entry")?, b"avcC")?.to_vec()
    } else if matches!(&codec, b"hvc1" | b"hev1") {
        get(entry.get(78..).ok_or("short HEVC entry")?, b"hvcC")?.to_vec()
    } else if &codec == b"mp4v" {
        mpeg4::config(get(entry.get(78..).ok_or("short MPEG-4 entry")?, b"esds")?)?
    } else if !video {
        entry.to_vec()
    } else {
        external::config(&codec, entry)
    };
    let time = scale(get(m, b"mdhd")?)?;
    let (shift, start, end) = edits(t, movie, time)?;
    let (sz, fixed, bits) = if let Some(sz) = opt(s, b"stsz")? {
        (sz, num(sz, 4)?, 32)
    } else {
        let sz = get(s, b"stz2")?;
        let bits = num(sz, 4)?;
        check(matches!(bits, 4 | 8 | 16), "invalid compact sample size")?;
        (sz, 0, bits)
    };
    let n = num(sz, 8)?;
    check(
        n <= *remaining && sz.len() == 12 + if fixed == 0 { (n * bits).div_ceil(8) } else { 0 },
        "invalid or excessive sample count",
    )?;
    *remaining -= n;
    let mut samples = Vec::with_capacity(n);
    let mut tick = 0u64;
    let ss = opt(s, b"stss")?;
    for r in rows(get(s, b"stts")?, 8)? {
        let count = num(r, 0)?;
        let dt = num(r, 4)?;
        check(count <= n - samples.len(), "time count exceeds samples")?;
        for _ in 0..count {
            samples.push(Sample {
                offset: 0,
                size: 0,
                pts: tick as f64,
                duration: dt as f64 / time,
                sync: ss.is_none(),
            });
            tick += dt as u64;
        }
    }
    check(samples.len() == n, "incomplete decode times")?;
    if let Some(c) = opt(s, b"ctts")? {
        check(c.first().is_some_and(|&v| v <= 1), "unknown composition version")?;
        let mut i = 0;
        for r in rows(c, 8)? {
            let count = num(r, 0)?;
            check(count <= n - i, "composition count exceeds samples")?;
            let d = num(r, 4)?;
            let offset = if c[0] == 1 { d as i32 as f64 } else { d as f64 };
            for x in &mut samples[i..i + count] {
                x.pts += offset
            }
            i += count;
        }
        check(i == n, "incomplete composition times")?
    }
    if let Some(ss) = ss {
        for r in rows(ss, 4)? {
            let id = num(r, 0)?;
            check((1..=n).contains(&id), "invalid sync index")?;
            samples[id - 1].sync = true
        }
    }
    let (co, width) = if let Some(c) = opt(s, b"co64")? { (c, 8) } else { (get(s, b"stco")?, 4) };
    let chunks = rows(co, width)?;
    let mut runs = rows(get(s, b"stsc")?, 12)?.peekable();
    let mut per = 0;
    let mut i = 0;
    for (j, r) in chunks.enumerate() {
        if let Some(next) = runs.peek() {
            if num(next, 0)? == j + 1 {
                per = num(next, 4)?;
                check(num(next, 8)? == 1, "unsupported sample description")?;
                runs.next();
            }
        }
        check(per > 0 && per <= n - i, "invalid chunk mapping")?;
        let mut pos = if width == 8 { wide(r, 0)? } else { num(r, 0)? as u64 };
        let limit = ranges
            .get(ranges.partition_point(|&(_, end)| end <= pos))
            .filter(|&&(a, _)| a <= pos)
            .ok_or("chunk outside media data")?
            .1;
        for x in &mut samples[i..i + per] {
            x.offset = pos;
            x.size = if fixed > 0 {
                fixed
            } else {
                match bits {
                    4 => ((sz[12 + i / 2] >> (4 * (1 - i % 2))) & 15) as usize,
                    8 => sz[12 + i] as usize,
                    16 => u16at(sz, 12 + 2 * i)? as usize,
                    _ => num(sz, 12 + 4 * i)?,
                }
            };
            check(x.size as u64 <= limit - pos, "sample outside media data")?;
            pos += x.size as u64;
            i += 1;
        }
    }
    check(i == n && runs.next().is_none(), "incomplete chunk mapping")?;
    for sample in &mut samples {
        sample.pts = (sample.pts + shift * time) / time;
    }
    Ok(Some(IndexedTrack {
        video,
        start,
        end,
        track: Track { codec, config, samples, rotation: if video { rotation(t)? } else { 0 } },
    }))
}
impl Movie<File> {
    pub fn open(path: &Path) -> R<Self> {
        Self::read(File::open(path)?)
    }
}
impl<'a> Movie<Cursor<&'a [u8]>> {
    pub fn from_bytes(data: &'a [u8]) -> R<Self> {
        Self::read(Cursor::new(data))
    }
}
fn read_at<T: Read + Seek>(t: &mut T, p: u64, n: usize) -> R<Vec<u8>> {
    check(n <= LIMIT, "movie index or sample exceeds 64 MiB")?;
    let mut buf = vec![0; n];
    t.seek(SeekFrom::Start(p)).and_then(|_| t.read_exact(&mut buf))?;
    Ok(buf)
}
impl<T: Read + Seek> Movie<T> {
    pub fn read(mut source: T) -> R<Self> {
        let len = source.seek(SeekFrom::End(0))?;
        if matroska::sniff(&read_at(&mut source, 0, len.min(4) as usize)?) {
            let video = matroska::index(&mut source, len)?;
            return Self::assemble(source, (video, 0., f64::INFINITY), vec![]);
        }
        let mut p = 0;
        let mut moov = None;
        let mut ranges = vec![];
        let mut fragments = vec![];
        let mut fragment_bytes = 0u64;
        let mut count = 0;
        while p < len {
            count += 1;
            check(count <= 65536, "too many top-level boxes")?;
            let (k, h, n) = header(&read_at(&mut source, p, (len - p).min(16) as usize)?, len - p)?;
            match &k {
                b"moov" => {
                    check(moov.is_none() && n <= LIMIT as u64, "duplicate or excessive movie index")?;
                    moov = Some(read_at(&mut source, p + h as u64, n as usize - h)?)
                }
                b"mdat" => ranges.push((p + h as u64, p + n)),
                b"moof" => {
                    fragment_bytes += n;
                    check(fragment_bytes <= LIMIT as u64, "excessive fragment index")?;
                    fragments.push((p, h, n as usize - h));
                }
                _ => (),
            }
            p += n;
        }
        let moov = moov.ok_or("expected MP4/MOV movie index (moov)")?;
        let movie = scale(get(&moov, b"mvhd")?)?;
        let mut video = None;
        let mut metadata = vec![];
        let mut remaining = MAX_SAMPLES;
        let mut indexed = if fragments.is_empty() {
            None
        } else {
            Some(fragments::index(&mut source, &moov, movie, &fragments, &ranges, &mut remaining)?)
        };
        for (k, t) in boxes(&moov)? {
            if &k == b"trak" {
                if let Some(IndexedTrack { video: v, track: mut tr, start, end }) =
                    track(t, movie, &ranges, &mut remaining)?
                {
                    if let Some(index) = &mut indexed {
                        fragments::attach(t, &mut tr, index)?;
                    }
                    if !v {
                        tr.samples.retain(|s| s.pts + 1e-9 >= start && s.pts < end - 1e-9);
                        for sample in &mut tr.samples {
                            sample.pts = sample.pts.max(start);
                        }
                        tr.samples.sort_by(|a, b| a.pts.total_cmp(&b.pts));
                        metadata.push(tr)
                    } else if video.is_none() {
                        video = Some((tr, start, end))
                    }
                }
            }
        }
        Self::assemble(source, video.ok_or("no video track")?, metadata)
    }
    fn assemble(source: T, (mut video, start, end): (Track, f64, f64), metadata: Vec<Track>) -> R<Self> {
        let coded = std::mem::take(&mut video.samples);
        // Decode hidden preroll and postroll when visible samples reference them.
        let mut presentation: Vec<_> =
            (0..coded.len()).filter(|&i| coded[i].pts + 1e-9 >= start && coded[i].pts < end - 1e-9).collect();
        presentation.sort_by(|&a, &b| coded[a].pts.total_cmp(&coded[b].pts));
        video.samples = presentation
            .iter()
            .map(|&i| {
                let mut sample = coded[i].clone();
                sample.pts = sample.pts.max(start);
                sample.duration = sample.duration.min(end - sample.pts);
                sample
            })
            .collect();
        let duration = video.samples.iter().map(|x| x.pts + x.duration).fold(0., f64::max);
        check(duration > 0., "empty video track")?;
        Ok(Self { source, video, metadata, duration, coded, presentation, seek: VideoSeek::default() })
    }
    pub fn sample_data(&mut self, s: &Sample) -> R<Vec<u8>> {
        read_at(&mut self.source, s.offset, s.size)
    }
    pub fn select(&self, start: f64, end: f64, want: usize) -> R<Vec<usize>> {
        self.select_samples(start, end, want, true)
    }
    fn select_samples(&self, start: f64, end: f64, want: usize, inter: bool) -> R<Vec<usize>> {
        check(
            start.is_finite() && end.is_finite() && start >= 0. && start < end && want > 0,
            "invalid video interval or budget",
        )?;
        let samples = &self.video.samples;
        let mut ids: Vec<_> = samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.sync && s.pts >= start && s.pts < end)
            .map(|(i, _)| i)
            .collect();
        if inter && ids.len() < want && self.is_predictive() {
            ids = samples
                .iter()
                .enumerate()
                .filter(|(_, s)| s.pts >= start && s.pts < end)
                .map(|(i, _)| i)
                .collect();
        }
        check(!ids.is_empty() || !inter, "no video frames in interval")?;
        if ids.len() <= want {
            return Ok(ids);
        }
        // Anchor each time target to a distinct sample, preferring larger
        // access units only as a tie-breaker. Byte count is not a blur estimate.
        let mut out = Vec::with_capacity(want);
        let mut lo = 0;
        for i in 0..want {
            let target = if want == 1 {
                start
            } else {
                start + (end.min(self.duration) - start) * i as f64 / (want - 1) as f64
            };
            let hi = ids.len() - want + i;
            let j = (lo + ids[lo..=hi].partition_point(|&id| samples[id].pts < target)).min(hi);
            let best = (j.saturating_sub(1).max(lo)..=j)
                .min_by(|&a, &b| {
                    let a = &samples[ids[a]];
                    let b = &samples[ids[b]];
                    (a.pts - target).abs().total_cmp(&(b.pts - target).abs()).then(b.size.cmp(&a.size))
                })
                .ok_or("empty video sample interval")?;
            out.push(ids[best]);
            lo = best + 1;
        }
        Ok(out)
    }
    fn decode_range(&self, index: usize) -> R<std::ops::RangeInclusive<usize>> {
        let last = *self.presentation.get(index).ok_or("video sample index")?;
        // Leading pictures associated with a CRA can need the previous GOP.
        let first = self.coded[..=last]
            .iter()
            .rposition(|s| s.sync && s.pts <= self.coded[last].pts)
            .ok_or("no sync sample before requested picture")?;
        Ok(first..=last)
    }

    fn predictive_yuv(&mut self, index: usize) -> R<Yuv420> {
        let range = self.decode_range(index)?;
        let target = *range.end();
        if let Some(i) = self.seek.pending.iter().position(|(idx, _)| *idx == target) {
            return Ok(self.seek.pending.swap_remove(i).1);
        }
        // Take the cursor out until the whole seek succeeds. A failed access
        // unit must never leave partially reconstructed references in the DPB.
        let mut state = std::mem::take(&mut self.seek);
        if !range.contains(&state.next) || state.decoder.is_none() {
            state = VideoSeek {
                decoder: Some(Decoder::new(&self.video)?),
                next: *range.start(),
                pending: vec![],
            };
        }
        let decoder = state.decoder.as_mut().ok_or("missing video decoder")?;
        let pts = self.coded[target].pts;
        state.pending.retain(|(d, _)| self.coded[*d].pts > pts);
        // B pictures require future anchors. Save bounded reordered output
        // separately from the reference store to avoid replaying the GOP.
        let mut bytes: usize =
            state.pending.iter().map(|(_, p)| p.planes.iter().map(Vec::len).sum::<usize>()).sum();
        for d in state.next..=target {
            let sample = &self.coded[d];
            let data = read_at(&mut self.source, sample.offset, sample.size)?;
            let export = d == target || sample.pts > pts && state.pending.len() < 16 && bytes < LIMIT;
            if let Some(yuv) =
                decoder.decode(&data, export).map_err(|e| e.context(format!("coded sample {d}")))?
            {
                if d == target {
                    state.next = d + 1;
                    self.seek = state;
                    return Ok(yuv);
                }
                bytes += yuv.planes.iter().map(Vec::len).sum::<usize>();
                if bytes <= LIMIT {
                    state.pending.push((d, yuv));
                }
            }
        }
        Err("missing decoded picture".into())
    }

    pub fn decode_yuv(&mut self, index: usize) -> R<Yuv420> {
        if matches!(&self.video.codec, b"avc1" | b"avc3") {
            let target = *self.presentation.get(index).ok_or("video sample index")?;
            if self.coded[target].sync {
                let sample = &self.coded[target];
                return avc::decode(
                    &self.video.config,
                    &read_at(&mut self.source, sample.offset, sample.size)?,
                );
            }
            return self.predictive_yuv(index);
        }
        if matches!(&self.video.codec, b"hvc1" | b"hev1" | b"mp4v") {
            return self.predictive_yuv(index);
        }
        if is_external(&self.video.codec) {
            return self.external_yuv(index);
        }
        Err("expected AVC, HEVC, or MPEG-4 video".into())
    }
    pub fn decode(&mut self, index: usize, max_height: Option<u32>) -> R<Img> {
        let img = match &self.video.codec {
            b"avc1" | b"avc3" | b"hvc1" | b"hev1" | b"mp4v" | b"vp09" | b"av01" => {
                self.decode_yuv(index)?.rgb()
            }
            b"jpeg" | b"png " => {
                let s = self.video.samples.get(index).ok_or("video sample index")?.clone();
                check(s.sync, "inter-frame decode unsupported")?;
                crate::codec::decode(&self.sample_data(&s)?, false)?.0
            }
            other => {
                return Err(crate::Error::Format(format!(
                    "unsupported video codec {}",
                    String::from_utf8_lossy(other)
                )))
            }
        };
        Ok(display(img, self.video.rotation, max_height))
    }
}
pub(crate) fn display(img: Img, rot: u16, max_height: Option<u32>) -> Img {
    let (w, h) = if rot % 180 == 0 { (img.w, img.h) } else { (img.h, img.w) };
    let oh = h.min(max_height.unwrap_or(u32::MAX).max(1) as usize);
    if rot == 0 && oh == h {
        return img;
    }
    let ow = ((w as u64 * oh as u64 + h as u64 / 2) / h as u64).max(1) as usize;
    let mut out = Img::new(ow, oh, [0; 3]);
    for y in 0..oh {
        for x in 0..ow {
            let u = (x as f64 + 0.5) * w as f64 / ow as f64 - 0.5;
            let v = (y as f64 + 0.5) * h as f64 / oh as f64 - 0.5;
            let a = img.w as f64 - 1.;
            let b = img.h as f64 - 1.;
            let (x0, y0) = match rot {
                90 => (v, b - u),
                180 => (a - u, b - v),
                270 => (a - v, u),
                _ => (u, v),
            };
            out.set(x as i64, y as i64, img.sample(x0, y0));
        }
    }
    out
}
#[cfg(test)]
mod tests;
