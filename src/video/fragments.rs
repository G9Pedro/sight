//! ISO-BMFF fragmented runs. Resolve defaults and decode timelines before
//! exposing any access unit. Payloads remain in the original seekable input.
use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
struct Defaults {
    description: usize,
    duration: usize,
    size: usize,
    flags: usize,
}

struct Timeline {
    defaults: Defaults,
    time: f64,
    edit: (f64, f64, f64),
    next: Option<u64>,
    samples: Vec<Sample>,
}

fn id(track: &[u8]) -> R<usize> {
    let h = get(track, b"tkhd")?;
    let version = bytes::<1>(h, 0)?[0];
    check(version <= 1, "unknown track version")?;
    num(h, 12 + 8 * version as usize)
}

struct Fields<'a>(&'a [u8]);
impl Fields<'_> {
    fn next(&mut self) -> R<usize> {
        let x = num(self.0, 0)?;
        self.0 = &self.0[4..];
        Ok(x)
    }
    fn optional(&mut self, flag: usize, fallback: usize) -> R<usize> {
        if flag == 0 {
            Ok(fallback)
        } else {
            self.next()
        }
    }
}

impl Timeline {
    fn append(
        &mut self,
        traf: &[u8],
        moof: u64,
        implicit: u64,
        ranges: &[(u64, u64)],
        remaining: &mut usize,
    ) -> R<u64> {
        let h = get(traf, b"tfhd")?;
        let flags = num(h, 0)?;
        check(flags & !0x03003b == 0, "unsupported fragment header flags")?;
        let mut f = Fields(&h[8..]); // track ID already read by caller
        let base = if flags & 1 != 0 {
            let offset = wide(f.0, 0)?;
            f.0 = &f.0[8..];
            offset
        } else if flags & 0x020000 != 0 {
            moof
        } else {
            implicit
        };
        let d = self.defaults;
        check(f.optional(flags & 2, d.description)? == 1, "fragment sample description change")?;
        let duration = f.optional(flags & 8, d.duration)?;
        let size = f.optional(flags & 16, d.size)?;
        let default_flags = f.optional(flags & 32, d.flags)?;
        check(f.0.is_empty(), "trailing track fragment fields")?;
        let mut tick = match opt(traf, b"tfdt")? {
            Some(t) => match num(t, 0)? {
                0 => num(t, 4)? as u64,
                0x01000000 => wide(t, 4)?,
                _ => return Err("unsupported fragment time version".into()),
            },
            None => self.next.unwrap_or(0),
        };
        check(self.next.is_none_or(|t| tick >= t), "overlapping fragment timeline")?;
        let mut at = base;
        for (kind, run) in boxes(traf)? {
            if &kind != b"trun" {
                continue;
            }
            let mut fields = Fields(run);
            let mask = fields.next()?;
            check(mask & !0x01000f05 == 0 && mask & 0x404 != 0x404, "invalid run flags")?;
            let count = fields.next()?;
            check(
                count <= *remaining && (flags & 0x010000 == 0 || count == 0),
                "invalid fragment sample count",
            )?;
            *remaining -= count;
            if mask & 1 != 0 {
                at = base
                    .checked_add_signed(fields.next()? as i32 as i64)
                    .ok_or("fragment offset overflow")?;
            }
            let first = fields.optional(mask & 4, default_flags)?;
            let (shift, start, end) = self.edit;
            for i in 0..count {
                let dt = fields.optional(mask & 0x100, duration)?;
                let bytes = fields.optional(mask & 0x200, size)?;
                let sf = fields.optional(mask & 0x400, if i == 0 { first } else { default_flags })?;
                let cts = fields.optional(mask & 0x800, 0)?;
                let offset = if mask >> 24 == 1 { cts as i32 as f64 } else { cts as f64 };
                let pts = (tick as f64 + offset) / self.time + shift;
                let limit = ranges
                    .get(ranges.partition_point(|&(_, hi)| hi <= at))
                    .filter(|&&(lo, _)| at >= lo)
                    .ok_or("fragment outside media data")?
                    .1;
                check(bytes as u64 <= limit - at && dt > 0, "invalid fragment size or duration")?;
                if pts + 1e-9 >= start && pts < end - 1e-9 {
                    self.samples.push(Sample {
                        offset: at,
                        size: bytes,
                        pts: pts.max(start),
                        duration: (dt as f64 / self.time).min(end - pts),
                        sync: sf & 0x10000 == 0 && (sf >> 24) & 3 != 1,
                    });
                }
                tick = tick.checked_add(dt as u64).ok_or("fragment timestamp overflow")?;
                at += bytes as u64;
            }
            check(fields.0.is_empty(), "trailing run fields")?;
        }
        self.next = Some(tick);
        Ok(at)
    }
}

pub(super) fn index<T: Read + Seek>(
    source: &mut T,
    moov: &[u8],
    movie: f64,
    fragments: &[(u64, usize, usize)],
    ranges: &[(u64, u64)],
    remaining: &mut usize,
) -> R<BTreeMap<usize, Vec<Sample>>> {
    let mut defaults = BTreeMap::new();
    for (kind, d) in boxes(get(moov, b"mvex")?)? {
        if &kind == b"trex" {
            let entry = Defaults {
                description: num(d, 8)?,
                duration: num(d, 12)?,
                size: num(d, 16)?,
                flags: num(d, 20)?,
            };
            check(defaults.insert(num(d, 4)?, entry).is_none(), "duplicate track defaults")?;
        }
    }
    let mut tracks = BTreeMap::new();
    for (kind, t) in boxes(moov)? {
        if &kind != b"trak" {
            continue;
        }
        let key = id(t)?;
        let Some(&defaults) = defaults.get(&key) else { continue };
        let time = scale(get(get(t, b"mdia")?, b"mdhd")?)?;
        let edit = edits(t, movie, time)?;
        let track = Timeline { defaults, time, edit, next: None, samples: Vec::new() };
        check(tracks.insert(key, track).is_none(), "duplicate fragment track")?;
    }
    for &(pos, header, len) in fragments {
        let data = read_at(source, pos + header as u64, len)?;
        let mut implicit = pos;
        for (kind, traf) in boxes(&data)? {
            if &kind != b"traf" {
                continue;
            }
            let key = num(get(traf, b"tfhd")?, 4)?;
            let track = tracks.get_mut(&key).ok_or("missing fragment track defaults")?;
            implicit = track.append(traf, pos, implicit, ranges, remaining)?;
        }
    }
    Ok(tracks.into_iter().map(|(k, t)| (k, t.samples)).collect())
}

pub(super) fn attach(t: &[u8], tr: &mut Track, indexed: &mut BTreeMap<usize, Vec<Sample>>) -> R<()> {
    if let Some(samples) = indexed.remove(&id(t)?) {
        check(
            tr.samples.is_empty() || samples.is_empty(),
            "mixed regular and fragmented tracks unsupported",
        )?;
        tr.samples.extend(samples);
        tr.samples.sort_by(|a, b| a.pts.total_cmp(&b.pts));
    }
    Ok(())
}
