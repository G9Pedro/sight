//! Colour signalling and dimensions from VP9 and AV1 key-frame headers.
//! FFmpeg reconstructs the samples; these fields say how to interpret them.
use super::{check, R};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Header {
    pub width: usize,
    pub height: usize,
    pub full_range: bool,
    /// ISO/IEC 23091-2 matrix coefficients, 2 when unspecified.
    pub matrix: usize,
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn f(&mut self, n: usize) -> R<usize> {
        let mut v = 0;
        for _ in 0..n {
            let byte = self.data.get(self.at / 8).ok_or("truncated video header")?;
            v = v << 1 | (byte >> (7 - self.at % 8) & 1) as usize;
            self.at += 1;
        }
        Ok(v)
    }
    fn flag(&mut self) -> R<bool> {
        Ok(self.f(1)? == 1)
    }
    fn skip(&mut self, n: usize) -> R<()> {
        self.at += n;
        check(self.at <= self.data.len() * 8, "truncated video header")
    }
    fn uvlc(&mut self) -> R<()> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
            check(zeros < 32, "invalid AV1 uvlc")?;
        }
        self.skip(zeros)
    }
}

/// VP9 uncompressed header (6.2) up to the frame size.
pub(super) fn vp9(data: &[u8]) -> R<Header> {
    let mut b = Bits { data, at: 0 };
    check(b.f(2)? == 2, "invalid VP9 frame marker")?;
    let low = b.f(1)?;
    let profile = b.f(1)? << 1 | low;
    if profile == 3 {
        b.skip(1)?;
    }
    check(b.f(2)? == 0, "VP9 sync sample is not a key frame")?;
    b.skip(2)?;
    check(b.f(24)? == 0x498342, "invalid VP9 sync code")?;
    if profile >= 2 {
        b.skip(1)?;
    }
    let space = b.f(3)?;
    let full_range = space == 7 || b.flag()?;
    if profile == 1 || profile == 3 {
        b.skip(if space == 7 { 1 } else { 3 })?;
    }
    let matrix = match space {
        1 | 3 => 6,
        2 => 1,
        4 => 7,
        5 => 9,
        _ => 2,
    };
    Ok(Header { width: b.f(16)? + 1, height: b.f(16)? + 1, full_range, matrix })
}

fn leb128(data: &[u8]) -> R<(usize, usize)> {
    let mut v = 0u64;
    for (i, &byte) in data.iter().take(8).enumerate() {
        v |= ((byte & 127) as u64) << (7 * i);
        if byte < 128 {
            return Ok((usize::try_from(v).map_err(|_| "AV1 size overflow")?, i + 1));
        }
    }
    Err("invalid AV1 leb128".into())
}

/// Find the sequence header OBU in a low-overhead OBU stream.
pub(super) fn av1(mut data: &[u8]) -> R<Option<Header>> {
    while let Some(&h) = data.first() {
        check(h < 128, "invalid AV1 OBU header")?;
        let start = 1 + (h >> 2 & 1) as usize;
        let rest = data.get(start..).ok_or("truncated AV1 OBU")?;
        let (size, used) = if h & 2 != 0 { leb128(rest)? } else { (rest.len(), 0) };
        let body = rest.get(used..).and_then(|r| r.get(..size)).ok_or("truncated AV1 OBU")?;
        if h >> 3 & 15 == 1 {
            return sequence(body).map(Some);
        }
        data = &rest[used + size..];
    }
    Ok(None)
}

/// Skip operating points (5.5.1) and report whether the header is reduced.
fn operating_points(b: &mut Bits) -> R<()> {
    let mut delay_bits = None;
    if b.flag()? {
        b.skip(64)?;
        if b.flag()? {
            b.uvlc()?;
        }
        if b.flag()? {
            delay_bits = Some(b.f(5)? + 1);
            b.skip(42)?;
        }
    }
    let display_delay = b.flag()?;
    for _ in 0..=b.f(5)? {
        b.skip(12)?;
        if b.f(5)? > 7 {
            b.skip(1)?;
        }
        if let Some(n) = delay_bits {
            if b.flag()? {
                b.skip(2 * n + 1)?;
            }
        }
        if display_delay && b.flag()? {
            b.skip(4)?;
        }
    }
    Ok(())
}

fn tools(b: &mut Bits) -> R<()> {
    b.skip(4)?;
    let order_hint = b.flag()?;
    if order_hint {
        b.skip(2)?;
    }
    let screen = if b.flag()? { 2 } else { b.f(1)? };
    if screen > 0 && !b.flag()? {
        b.skip(1)?;
    }
    if order_hint {
        b.skip(3)?;
    }
    Ok(())
}

fn sequence(data: &[u8]) -> R<Header> {
    let mut b = Bits { data, at: 0 };
    let profile = b.f(3)?;
    b.skip(1)?;
    let reduced = b.flag()?;
    if reduced {
        b.skip(5)?;
    } else {
        operating_points(&mut b)?;
    }
    let (wb, hb) = (b.f(4)? + 1, b.f(4)? + 1);
    let (width, height) = (b.f(wb)? + 1, b.f(hb)? + 1);
    if !reduced && b.flag()? {
        b.skip(7)?;
    }
    b.skip(3)?;
    if !reduced {
        tools(&mut b)?;
    }
    b.skip(3)?;
    let high = b.flag()?;
    if profile == 2 && high {
        b.skip(1)?;
    }
    let mono = profile != 1 && b.flag()?;
    let (primaries, transfer, matrix) = if b.flag()? { (b.f(8)?, b.f(8)?, b.f(8)?) } else { (2, 2, 2) };
    let srgb = !mono && (primaries, transfer, matrix) == (1, 13, 0);
    let full_range = srgb || b.flag()?;
    Ok(Header { width, height, full_range, matrix })
}
