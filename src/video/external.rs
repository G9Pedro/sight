//! Opt-in VP9 and AV1 decoding through a separate FFmpeg process. Sight
//! keeps demuxing and timing: it hands FFmpeg exactly the access units from
//! a sync sample to the last wanted picture, wrapped as IVF on stdin, and
//! reads back only the wanted pictures as YUV4MPEG2 on stdout.
use super::headers::{self, Header};
use super::{check, opt, read_at, Movie, Track, Yuv420, LIMIT, R};
use std::ffi::OsStr;
use std::io::{BufRead, BufReader, Read, Seek, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);
const RATE: u32 = 25;
const MAX_PIXELS: usize = 100_000_000;

/// Allow VP9 and AV1 tracks to be decoded by an external FFmpeg process.
/// The executable is `ffmpeg` on PATH unless `SIGHT_FFMPEG` names another.
pub fn enable_ffmpeg() {
    ENABLED.store(true, Ordering::Relaxed);
}

fn configured(env: Option<&OsStr>, enabled: bool) -> Option<PathBuf> {
    let text = env.map(|v| v.to_string_lossy().trim().to_ascii_lowercase()).unwrap_or_default();
    match text.as_str() {
        "" | "0" | "off" | "false" | "no" => enabled.then(|| "ffmpeg".into()),
        "1" | "on" | "true" | "yes" => Some("ffmpeg".into()),
        _ => env.map(PathBuf::from),
    }
}

fn program() -> Option<PathBuf> {
    configured(std::env::var_os("SIGHT_FFMPEG").as_deref(), ENABLED.load(Ordering::Relaxed))
}

/// Whether external decoding has been enabled for this process.
pub fn ffmpeg_enabled() -> bool {
    program().is_some()
}

#[derive(Clone, Copy, PartialEq)]
enum Codec {
    Vp9,
    Av1,
}

impl Codec {
    fn of(fourcc: &[u8; 4]) -> Option<Self> {
        match fourcc {
            b"vp09" => Some(Self::Vp9),
            b"av01" => Some(Self::Av1),
            _ => None,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Vp9 => "VP9",
            Self::Av1 => "AV1",
        }
    }
}

/// Whether `codec` is one that only the external decoder handles.
pub(crate) fn handles(codec: &[u8; 4]) -> bool {
    Codec::of(codec).is_some()
}

/// Codec configuration from an ISO BMFF sample entry. Malformed optional
/// boxes are ignored so that such files can still be inspected.
pub(super) fn config(codec: &[u8; 4], entry: &[u8]) -> Vec<u8> {
    let key = match Codec::of(codec) {
        Some(Codec::Vp9) => b"vpcC",
        Some(Codec::Av1) => b"av1C",
        None => return vec![],
    };
    entry.get(78..).and_then(|s| opt(s, key).ok().flatten()).map(<[u8]>::to_vec).unwrap_or_default()
}

pub(super) struct External {
    program: PathBuf,
    codec: Codec,
    config: Vec<u8>,
}

impl External {
    pub(super) fn new(track: &Track) -> R<Self> {
        let codec = Codec::of(&track.codec).ok_or("unsupported external video codec")?;
        let program = program().ok_or_else(|| {
            crate::Error::Format(format!(
                "{} video needs an external decoder: pass --ffmpeg or set SIGHT_FFMPEG=1 to use FFmpeg",
                codec.name()
            ))
        })?;
        Ok(Self { program, codec, config: track.config.clone() })
    }

    /// Read the stream header and return any prefix the first unit needs.
    fn open(&self, first: &[u8]) -> R<(Header, &[u8])> {
        match self.codec {
            Codec::Vp9 => Ok((headers::vp9(first)?, &[])),
            Codec::Av1 => {
                if let Some(h) = headers::av1(first)? {
                    return Ok((h, &[]));
                }
                let obus = self.config.get(4..).unwrap_or_default();
                let h = headers::av1(obus)?.ok_or("AV1 stream has no sequence header")?;
                Ok((h, obus))
            }
        }
    }

    fn command(&self, h: Header, wanted: &[usize], threads: usize) -> Command {
        let mut cmd = Command::new(&self.program);
        cmd.args(["-hide_banner", "-loglevel", "error", "-protocol_whitelist", "pipe"])
            .args(["-threads", &threads.max(1).to_string(), "-f", "ivf", "-i", "pipe:0"])
            .args(["-an", "-sn", "-dn", "-vf", &filter(h, wanted)])
            .args(["-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", "pipe:1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }

    /// Decode consecutive access units starting at a sync sample and deliver
    /// the pictures at the ascending offsets in `wanted`.
    pub(super) fn decode(
        &self,
        mut units: Vec<Vec<u8>>,
        wanted: &[usize],
        threads: usize,
        mut emit: impl FnMut(usize, Yuv420) -> R<()>,
    ) -> R<()> {
        check(wanted.last().is_some_and(|&w| w < units.len()), "empty external decode request")?;
        let (h, prefix) = self.open(&units[0])?;
        let first = [prefix, &units[0]].concat();
        units[0] = first;
        let mut child = self.command(h, wanted, threads).spawn().map_err(|e| {
            crate::Error::Backend(format!(
                "cannot start {}: {e}. Install FFmpeg or set SIGHT_FFMPEG to its path",
                self.program.display()
            ))
        })?;
        let fourcc = if self.codec == Codec::Vp9 { b"VP90" } else { b"AV01" };
        let head = ivf_header(fourcc, h, units.len());
        let mut rejected = None;
        let result = run(
            &mut child,
            |out| {
                out.write_all(&head)?;
                for (i, unit) in units.into_iter().enumerate() {
                    write_unit(out, i, &unit)?;
                }
                Ok(())
            },
            |input| {
                read_frames(input, h, wanted, &mut |n, picture| {
                    emit(n, picture).map_err(|e| {
                        rejected = Some(e);
                        crate::Error::from("picture rejected")
                    })
                })
            },
        );
        if let Some(e) = rejected {
            return Err(e);
        }
        result.map_err(|e| e.context(format!("external {} decode", self.codec.name())))
    }
}

/// Keep the wanted pictures, pin the output range to the stream's own so
/// that FFmpeg does not rescale levels, and renumber timestamps so that no
/// picture is duplicated or dropped.
fn filter(h: Header, wanted: &[usize]) -> String {
    let terms: Vec<String> = wanted.iter().map(|n| format!("eq(n,{n})")).collect();
    let range = if h.full_range { "pc" } else { "tv" };
    format!("select='{}',settb=1/{RATE},setpts=N,scale=out_range={range}", balanced(&terms))
}

/// Sum terms as a balanced tree; FFmpeg limits expression nesting depth.
fn balanced(terms: &[String]) -> String {
    if terms.len() <= 16 {
        return terms.join("+");
    }
    let (a, b) = terms.split_at(terms.len() / 2);
    format!("({})+({})", balanced(a), balanced(b))
}

fn ivf_header(fourcc: &[u8; 4], h: Header, count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.extend(b"DKIF\0\0\x20\0");
    out.extend(fourcc);
    for v in [h.width, h.height] {
        out.extend((v.min(65535) as u16).to_le_bytes());
    }
    for v in [RATE, 1, count as u32, 0] {
        out.extend(v.to_le_bytes());
    }
    out
}

fn write_unit(out: &mut dyn Write, i: usize, data: &[u8]) -> R<()> {
    check(!data.is_empty(), "empty video sample")?;
    let mut head = [0u8; 12];
    head[..4].copy_from_slice(&(data.len() as u32).to_le_bytes());
    head[4..].copy_from_slice(&(i as u64).to_le_bytes());
    out.write_all(&head)?;
    out.write_all(data)?;
    Ok(())
}

/// Drive a child to completion. Input and diagnostics move on their own
/// threads so that full pipes cannot deadlock.
fn run(
    child: &mut Child,
    feed: impl FnOnce(&mut dyn Write) -> R<()> + Send,
    drain: impl FnOnce(&mut dyn BufRead) -> R<()>,
) -> R<()> {
    let pipes = (child.stdin.take(), child.stdout.take(), child.stderr.take());
    let (Some(mut stdin), Some(stdout), Some(mut stderr)) = pipes else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(crate::Error::Backend("FFmpeg pipes unavailable".into()));
    };
    let (fed, drained, log, status) = std::thread::scope(|s| {
        let feeder = s.spawn(move || feed(&mut stdin));
        let logger = s.spawn(move || {
            let mut log = Vec::new();
            let _ = (&mut stderr).take(4096).read_to_end(&mut log);
            let _ = std::io::copy(&mut stderr, &mut std::io::sink());
            String::from_utf8_lossy(&log).trim().to_owned()
        });
        let drained = drain(&mut BufReader::with_capacity(1 << 16, stdout));
        if drained.is_err() {
            let _ = child.kill();
        }
        let status = child.wait();
        let lost = || crate::Error::Backend("FFmpeg worker thread failed".into());
        (feeder.join().unwrap_or_else(|_| Err(lost())), drained, logger.join().unwrap_or_default(), status)
    });
    let status = status?;
    // A closed pipe only means FFmpeg stopped early; its own report says why.
    if let Err(e) = fed {
        if !matches!(e.root(), crate::Error::Io { .. }) {
            return Err(e);
        }
    }
    match drained {
        Err(_) if !log.is_empty() => Err(crate::Error::Backend(format!("FFmpeg: {log}"))),
        Err(e) => Err(e),
        Ok(()) if !status.success() => {
            Err(crate::Error::Backend(format!("FFmpeg exited with {status}: {log}")))
        }
        Ok(()) => Ok(()),
    }
}

fn line(input: &mut dyn BufRead) -> R<String> {
    let mut buf = Vec::new();
    input.take(1024).read_until(b'\n', &mut buf)?;
    check(buf.pop() == Some(b'\n'), "FFmpeg returned fewer pictures than requested")?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn stream_size(head: &str) -> R<(usize, usize)> {
    let mut fields = head.split(' ');
    check(fields.next() == Some("YUV4MPEG2"), "unexpected FFmpeg output")?;
    let (mut w, mut h) = (0usize, 0usize);
    for f in fields {
        let value = || f.get(1..).and_then(|v| v.parse().ok()).unwrap_or(0);
        match f.as_bytes().first() {
            Some(b'W') => w = value(),
            Some(b'H') => h = value(),
            Some(b'C') => {
                check(f.starts_with("C420") && !f.contains("p1"), "unexpected FFmpeg pixel format")?
            }
            _ => (),
        }
    }
    check(w >= 2 && h >= 2 && w.saturating_mul(h) <= MAX_PIXELS, "unsupported video dimensions")?;
    Ok((w, h))
}

/// Read one plane, dropping an odd last row or column because `Yuv420`
/// chroma planes are exactly half size.
fn plane(input: &mut dyn BufRead, (w, h): (usize, usize), (ow, oh): (usize, usize)) -> R<Vec<u8>> {
    let mut buf = vec![0; w * h];
    input.read_exact(&mut buf).map_err(|_| crate::Error::Backend("truncated FFmpeg output".into()))?;
    if (w, h) == (ow, oh) {
        return Ok(buf);
    }
    Ok(buf.chunks_exact(w).take(oh).flat_map(|r| &r[..ow]).copied().collect())
}

fn read_frames(
    input: &mut dyn BufRead,
    h: Header,
    wanted: &[usize],
    emit: &mut impl FnMut(usize, Yuv420) -> R<()>,
) -> R<()> {
    let (w, ht) = stream_size(&line(input)?)?;
    let (width, height) = (w & !1, ht & !1);
    let chroma = (w.div_ceil(2), ht.div_ceil(2));
    // Untagged high-definition web video is conventionally BT.709.
    let matrix = if h.matrix == 2 && (w >= 1280 || ht > 576) { 1 } else { h.matrix };
    for &n in wanted {
        check(line(input)?.starts_with("FRAME"), "unexpected FFmpeg output")?;
        let planes = [
            plane(input, (w, ht), (width, height))?,
            plane(input, chroma, (width / 2, height / 2))?,
            plane(input, chroma, (width / 2, height / 2))?,
        ];
        emit(n, Yuv420 { width, height, planes, full_range: h.full_range, matrix_coefficients: matrix })?;
    }
    Ok(())
}

/// Pictures decoded ahead of a single request, so that callers walking
/// forward through a group do not replay it for every picture.
const AHEAD: usize = 8;

impl<T: Read + Seek> Movie<T> {
    pub(super) fn external_yuv(&mut self, index: usize) -> R<Yuv420> {
        let range = self.decode_range(index)?;
        let (first, target) = (*range.start(), *range.end());
        let mut state = std::mem::take(&mut self.seek);
        if let Some(i) = state.pending.iter().position(|(d, _)| *d == target) {
            let picture = state.pending.swap_remove(i).1;
            state.pending.retain(|(d, _)| *d > target);
            self.seek = state;
            return Ok(picture);
        }
        let decoder = External::new(&self.video)?;
        let (coded, source) = (&self.coded, &mut self.source);
        let ahead = coded[target + 1..].iter().take(AHEAD).take_while(|s| !s.sync).count();
        let wanted: Vec<usize> = (target - first..=target - first + ahead).collect();
        let (mut found, mut bytes) = (None, 0);
        let mut pending = vec![];
        let units = coded[first..=target + ahead]
            .iter()
            .map(|s| read_at(source, s.offset, s.size))
            .collect::<R<Vec<_>>>()?;
        decoder.decode(units, &wanted, crate::scheduler::current_num_threads(), |n, picture| {
            bytes += picture.planes.iter().map(Vec::len).sum::<usize>();
            if first + n == target {
                found = Some(picture);
            } else if bytes <= LIMIT {
                pending.push((first + n, picture));
            }
            Ok(())
        })?;
        self.seek.pending = pending;
        found.ok_or("missing decoded picture".into())
    }
}

#[cfg(test)]
#[path = "external_tests.rs"]
mod tests;
