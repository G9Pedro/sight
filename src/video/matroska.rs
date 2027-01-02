//! Index the first video track of a WebM or Matroska file. Only element
//! headers and block prefixes are read, so payloads stay on disk.
use super::{check, read_at, Sample, Track, LIMIT, MAX_SAMPLES, R};
use std::io::{Read, Seek};

const EBML: u32 = 0x1A45DFA3;
const SEGMENT: u32 = 0x18538067;
const INFO: u32 = 0x1549A966;
const TRACKS: u32 = 0x1654AE6B;
const CLUSTER: u32 = 0x1F43B675;

pub(super) fn sniff(head: &[u8]) -> bool {
    head.starts_with(&EBML.to_be_bytes())
}

/// Decode a variable-length integer. Returns value and encoded length.
fn vint(s: &[u8], keep_marker: bool) -> R<(u64, usize)> {
    let first = *s.first().ok_or("truncated EBML integer")?;
    let n = first.leading_zeros() as usize + 1;
    check(n <= if keep_marker { 4 } else { 8 }, "invalid EBML integer")?;
    let bytes = s.get(..n).ok_or("truncated EBML integer")?;
    let start = if keep_marker { first as u64 } else { first as u64 & (0xff >> n) };
    Ok((bytes[1..].iter().fold(start, |v, &x| v << 8 | x as u64), n))
}

struct Element {
    id: u32,
    head: usize,
    size: Option<u64>,
}

fn element(s: &[u8]) -> R<Element> {
    let (id, a) = vint(s, true)?;
    let (size, n) = vint(&s[a..], false)?;
    let unknown = size == (1u64 << (7 * n)) - 1;
    Ok(Element { id: id as u32, head: a + n, size: (!unknown).then_some(size) })
}

fn children(mut s: &[u8]) -> R<Vec<(u32, &[u8])>> {
    let mut out = vec![];
    while !s.is_empty() {
        let e = element(s)?;
        let size = e.size.ok_or("unexpected open-ended EBML element")?;
        let rest = &s[e.head..];
        check(size <= rest.len() as u64, "EBML element exceeds its parent")?;
        let (body, tail) = rest.split_at(size as usize);
        out.push((e.id, body));
        s = tail;
    }
    Ok(out)
}

fn find(s: &[u8], id: u32) -> R<Option<&[u8]>> {
    Ok(children(s)?.into_iter().find(|(k, _)| *k == id).map(|(_, v)| v))
}

fn uint(s: &[u8]) -> R<u64> {
    check(s.len() <= 8, "invalid EBML unsigned integer")?;
    Ok(s.iter().fold(0, |v, &x| v << 8 | x as u64))
}

fn uint_of(s: &[u8], id: u32) -> R<Option<u64>> {
    find(s, id)?.map(uint).transpose()
}

fn float(s: &[u8]) -> R<f64> {
    let v = match s.len() {
        0 => 0.,
        4 => f32::from_bits(uint(s)? as u32) as f64,
        8 => f64::from_bits(uint(s)?),
        _ => return Err("invalid EBML float".into()),
    };
    check(v.is_finite(), "invalid EBML float")?;
    Ok(v)
}

/// Small read-ahead window so that scanning headers costs few system calls.
struct Window<'a, T> {
    source: &'a mut T,
    len: u64,
    at: u64,
    buf: Vec<u8>,
}

impl<T: Read + Seek> Window<'_, T> {
    fn peek(&mut self, p: u64, n: usize) -> R<&[u8]> {
        let n = (self.len.saturating_sub(p)).min(n as u64) as usize;
        if p < self.at || p + n as u64 > self.at + self.buf.len() as u64 {
            let fill = (self.len - p).min(4096) as usize;
            self.buf = read_at(self.source, p, fill)?;
            self.at = p;
        }
        let o = (p - self.at) as usize;
        Ok(&self.buf[o..o + n])
    }
    fn element(&mut self, p: u64) -> R<Element> {
        element(self.peek(p, 12)?)
    }
    fn body(&mut self, p: u64, e: &Element, end: u64) -> R<Vec<u8>> {
        let size = bounded(p, e, end)?;
        check(size <= LIMIT as u64, "movie index or sample exceeds 64 MiB")?;
        read_at(self.source, p + e.head as u64, size as usize)
    }
}

fn bounded(p: u64, e: &Element, end: u64) -> R<u64> {
    let size = e.size.ok_or("unexpected open-ended EBML element")?;
    check(size <= end.saturating_sub(p + e.head as u64), "EBML element exceeds its parent")?;
    Ok(size)
}

struct Video {
    number: u64,
    track: Track,
    frame_ns: Option<u64>,
}

fn rotation(video: &[u8]) -> R<u16> {
    let Some(p) = find(video, 0x7670)? else { return Ok(0) };
    let roll = find(p, 0x7675)?.map(float).transpose()?.unwrap_or(0.);
    // Matroska roll is counter-clockwise; track rotation is clockwise.
    match (-roll).rem_euclid(360.).round() as u16 {
        r @ (0 | 90 | 180 | 270) => Ok(r),
        360 => Ok(0),
        _ => Err("unsupported video rotation".into()),
    }
}

fn video_track(tracks: &[u8]) -> R<Video> {
    for (id, entry) in children(tracks)? {
        if id != 0xAE || uint_of(entry, 0x83)? != Some(1) {
            continue;
        }
        let name = find(entry, 0x86)?.ok_or("missing Matroska codec id")?;
        let name = String::from_utf8_lossy(name);
        let codec = match name.trim_end_matches('\0') {
            "V_VP9" => *b"vp09",
            "V_AV1" => *b"av01",
            other => {
                return Err(crate::Error::Format(format!(
                    "unsupported Matroska video codec {other}; only VP9 and AV1 are read from WebM/MKV"
                )))
            }
        };
        check(find(entry, 0x6D80)?.is_none(), "compressed or encrypted Matroska tracks are unsupported")?;
        let video = find(entry, 0xE0)?.unwrap_or_default();
        return Ok(Video {
            number: uint_of(entry, 0xD7)?.ok_or("missing Matroska track number")?,
            frame_ns: uint_of(entry, 0x23E383)?.filter(|&n| n > 0),
            track: Track {
                codec,
                samples: vec![],
                config: find(entry, 0x63A2)?.unwrap_or_default().to_vec(),
                rotation: rotation(video)?,
            },
        });
    }
    Err("no video track".into())
}

struct Index {
    video: Video,
    tick: f64,
}

impl Index {
    /// Record one (Simple)Block whose body starts at `p`.
    fn block<T: Read + Seek>(
        &mut self,
        w: &mut Window<T>,
        (p, size): (u64, u64),
        cluster: u64,
        group: Option<(bool, Option<u64>)>,
    ) -> R<()> {
        let head = w.peek(p, size.min(12) as usize)?;
        let (number, n) = vint(head, false)?;
        if number != self.video.number {
            return Ok(());
        }
        let h = head.get(n..n + 3).ok_or("truncated Matroska block")?;
        check(h[2] & 6 == 0, "laced Matroska video blocks are unsupported")?;
        let rel = i16::from_be_bytes([h[0], h[1]]) as f64;
        let (sync, duration) = group.unwrap_or((h[2] & 0x80 != 0, None));
        let samples = &mut self.video.track.samples;
        check(samples.len() < MAX_SAMPLES, "invalid or excessive sample count")?;
        let skip = n as u64 + 3;
        samples.push(Sample {
            offset: p + skip,
            size: usize::try_from(size - skip).map_err(|_| "Matroska block too large")?,
            pts: (cluster as f64 + rel) * self.tick,
            duration: duration.map_or(0., |d| d as f64 * self.tick),
            sync,
        });
        Ok(())
    }

    fn group<T: Read + Seek>(&mut self, w: &mut Window<T>, mut p: u64, end: u64, cluster: u64) -> R<()> {
        let (mut block, mut sync, mut duration) = (None, true, None);
        while p < end {
            let e = w.element(p)?;
            let size = bounded(p, &e, end)?;
            let body = p + e.head as u64;
            match e.id {
                0xA1 => block = Some((body, size)),
                0xFB => sync = false,
                0x9B => {
                    check(size <= 8, "invalid EBML unsigned integer")?;
                    duration = Some(uint(w.peek(body, size as usize)?)?);
                }
                _ => (),
            }
            p = body + size;
        }
        match block {
            Some(b) => self.block(w, b, cluster, Some((sync, duration))),
            None => Ok(()),
        }
    }

    /// Scan one cluster and return where it ends. Live streams leave the
    /// cluster size open, so the next top-level element closes it.
    fn cluster<T: Read + Seek>(&mut self, w: &mut Window<T>, mut p: u64, end: u64) -> R<u64> {
        let mut time = 0;
        while p < end {
            let e = w.element(p)?;
            if matches!(
                e.id,
                CLUSTER | 0x1C53BB6B | 0x1254C367 | 0x114D9B74 | 0x1941A469 | 0x1043A770 | INFO | TRACKS
            ) {
                break;
            }
            let size = bounded(p, &e, end)?;
            let body = p + e.head as u64;
            match e.id {
                0xE7 => {
                    check(size <= 8, "invalid EBML unsigned integer")?;
                    time = uint(w.peek(body, size as usize)?)?;
                }
                0xA3 => self.block(w, (body, size), time, None)?,
                0xA0 => self.group(w, body, body + size, time)?,
                _ => (),
            }
            p = body + size;
        }
        Ok(p)
    }
}

/// Fill missing durations from the spacing of presentation times.
fn durations(samples: &mut [Sample], nominal: Option<f64>, total: Option<f64>) {
    let mut times: Vec<f64> = samples.iter().map(|s| s.pts).collect();
    times.sort_by(f64::total_cmp);
    let mut last = nominal;
    for s in samples.iter_mut() {
        let next = times.get(times.partition_point(|&t| t <= s.pts)).copied();
        if s.duration > 0. {
            last = Some(s.duration);
            continue;
        }
        s.duration = match next {
            Some(t) => t - s.pts,
            None => last.or(total.map(|t| t - s.pts).filter(|&d| d > 0.)).unwrap_or(0.04),
        };
        last = Some(s.duration);
    }
}

pub(super) fn index<T: Read + Seek>(source: &mut T, len: u64) -> R<Track> {
    let mut w = Window { source, len, at: 0, buf: vec![] };
    let e = w.element(0)?;
    let mut p = e.head as u64 + bounded(0, &e, len)?;
    let seg = loop {
        check(p < len, "missing Matroska segment")?;
        let e = w.element(p)?;
        if e.id == SEGMENT {
            break e;
        }
        p += e.head as u64 + bounded(p, &e, len)?;
    };
    p += seg.head as u64;
    // Recorders that stop early leave a segment longer than the file.
    let end = seg.size.map_or(len, |s| p.saturating_add(s).min(len));
    let (mut tick, mut total, mut index) = (1e-3, None, None::<Index>);
    while p < end {
        let e = w.element(p)?;
        let body = p + e.head as u64;
        if e.id == CLUSTER {
            let stop = match e.size {
                Some(_) => body + bounded(p, &e, end)?,
                None => end,
            };
            let index = index.as_mut().ok_or("Matroska cluster before track list")?;
            p = index.cluster(&mut w, body, stop)?;
            continue;
        }
        match e.id {
            INFO => {
                let info = w.body(p, &e, end)?;
                let ns = uint_of(&info, 0x2AD7B1)?.unwrap_or(1_000_000);
                check(ns > 0, "zero Matroska timestamp scale")?;
                tick = ns as f64 * 1e-9;
                total = find(&info, 0x4489)?.map(float).transpose()?;
            }
            TRACKS if index.is_none() => {
                index = Some(Index { video: video_track(&w.body(p, &e, end)?)?, tick })
            }
            _ => (),
        }
        p = body + bounded(p, &e, end)?;
    }
    let Index { mut video, tick } = index.ok_or("missing Matroska track list")?;
    // Keep the movie clock at zero when a recording starts later.
    let origin = video.track.samples.iter().map(|s| s.pts).fold(f64::INFINITY, f64::min);
    let nominal = video.frame_ns.map(|n| n as f64 * 1e-9);
    durations(&mut video.track.samples, nominal, total.map(|t| t * tick));
    for s in &mut video.track.samples {
        s.pts -= origin;
    }
    Ok(video.track)
}
