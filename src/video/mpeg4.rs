//! ISO/IEC 14496-2 rectangular Simple / Advanced Simple video.
//! MP4 carries a single VOP per sample. Keep the last two I/P anchors and
//! their coded motion fields for interpolated and direct B prediction.
use super::{check, Yuv420, R};
use tables::*;
mod motion;
mod tables;
mod texture;
use motion::{Motion, Vector};
use texture::Prediction;

// ISO/IEC 14496-1 descriptors use up to four continuation bytes. In
// particular FFmpeg reserves all four even for very short payloads.
fn descriptor<'a>(input: &mut &'a [u8]) -> R<(u8, &'a [u8])> {
    let (&tag, mut rest) = input.split_first().ok_or("missing MPEG-4 descriptor")?;
    let mut size = 0usize;
    for _ in 0..4 {
        let (&b, tail) = rest.split_first().ok_or("short MPEG-4 descriptor length")?;
        rest = tail;
        size = (size << 7) | usize::from(b & 127);
        if b & 128 == 0 {
            let (payload, next) = rest.split_at_checked(size).ok_or("short MPEG-4 descriptor")?;
            *input = next;
            return Ok((tag, payload));
        }
    }
    Err("invalid MPEG-4 descriptor length".into())
}

pub(super) fn config(esds: &[u8]) -> R<Vec<u8>> {
    let mut desc = esds.get(4..).ok_or("truncated esds")?;
    let (tag, es) = descriptor(&mut desc)?;
    check(tag == 3 && es.len() >= 3, "invalid ES descriptor")?;
    let flags = es[2];
    let mut pos = 3 + 2 * usize::from(flags & 128 != 0);
    if flags & 64 != 0 {
        pos += 1 + usize::from(*es.get(pos).ok_or("missing ES URL length")?);
    }
    if flags & 32 != 0 {
        pos += 2;
    }
    let mut body = es.get(pos..).ok_or("invalid ES descriptor flags")?;
    let (tag, decoder) = descriptor(&mut body)?;
    check(tag == 4 && decoder.len() >= 13 && decoder[1] >> 2 == 4, "invalid visual decoder descriptor")?;
    let mut children = &decoder[13..];
    while !children.is_empty() {
        let (tag, payload) = descriptor(&mut children)?;
        if tag == 5 {
            return Ok(payload.to_vec());
        }
    }
    // A short-header stream or a stream carrying VOL in-band has no DSI.
    Ok(vec![])
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn left(&self) -> usize {
        self.data.len() * 8 - self.pos
    }
    fn skip(&mut self, n: usize) -> R<()> {
        check(n <= self.left(), "truncated MPEG-4 data")?;
        self.pos += n;
        Ok(())
    }
    // Up to 24 bits. Zero-extension is only for the VLC lookahead, which
    // must still consume its full code length through the checked skip.
    fn peek(&self, n: usize) -> u32 {
        let data = &self.data[self.pos / 8..];
        let word = if let Some(w) = data.first_chunk::<4>() {
            *w
        } else {
            let mut w = [0; 4];
            w[..data.len()].copy_from_slice(data);
            w
        };
        (u32::from_be_bytes(word) << (self.pos % 8)) >> (32 - n)
    }
    fn get(&mut self, n: usize) -> R<u32> {
        if n == 0 {
            return Ok(0);
        }
        check(n <= 24, "invalid MPEG-4 field width")?;
        let v = self.peek(n);
        self.skip(n)?;
        Ok(v)
    }
    fn flag(&mut self) -> R<bool> {
        Ok(self.get(1)? != 0)
    }
    fn marker(&mut self) -> R<()> {
        check(self.flag()?, "missing MPEG-4 marker")
    }
    fn signed(&mut self, n: usize) -> R<i32> {
        let x = self.get(n)? as i32;
        Ok((x << (32 - n)) >> (32 - n))
    }
    fn vlc(&mut self, table: &[Code]) -> R<u16> {
        let w = self.peek(16);
        for &(bits, n, value) in table {
            if w >> (16 - n) == u32::from(bits) {
                self.skip(n as usize)?;
                return Ok(value);
            }
        }
        Err("invalid MPEG-4 VLC".into())
    }
    fn quant(&mut self) -> R<i32> {
        let q = self.get(5)? as i32;
        check(q > 0, "zero MPEG-4 quantizer")?;
        Ok(q)
    }
}

fn log2(n: u32) -> usize {
    (32 - n.saturating_sub(1).leading_zeros()).max(1) as usize
}

#[derive(Default)]
struct Layer {
    width: usize,
    height: usize,
    resolution: u32,
    matrices: Option<[[u8; 64]; 2]>,
    resync: bool,
    short: bool,
}
impl Layer {
    fn parse(data: &[u8]) -> R<Self> {
        let mut b = Bits::new(data);
        b.skip(9)?;
        let version = if b.flag()? {
            let v = b.get(4)?;
            b.skip(3)?;
            v
        } else {
            1
        };
        if b.get(4)? == 15 {
            b.skip(16)?;
        }
        if b.flag()? {
            check(b.get(2)? == 1, "MPEG-4 needs 4:2:0")?;
            b.skip(1)?;
            if b.flag()? {
                b.skip(79)?;
            }
        }
        check(b.get(2)? == 0, "non-rectangular MPEG-4 layer")?;
        b.marker()?;
        let resolution = b.get(16)?;
        check(resolution != 0, "zero MPEG-4 clock")?;
        b.marker()?;
        if b.flag()? {
            b.skip(log2(resolution))?;
        }
        b.marker()?;
        let width = b.get(13)? as usize;
        b.marker()?;
        let height = b.get(13)? as usize;
        b.marker()?;
        check(
            width > 0 && height > 0 && (width | height) & 1 == 0 && width * height <= 35_651_584,
            "invalid MPEG-4 dimensions",
        )?;
        check(!b.flag()? && b.flag()?, "interlaced or overlapping MPEG-4 prediction")?;
        check(b.get(if version == 1 { 1 } else { 2 })? == 0, "MPEG-4 sprites unsupported")?;
        if b.flag()? {
            check(b.get(4)? == 5 && b.get(4)? == 8, "non-8-bit MPEG-4 layer")?;
        }
        let matrices = if b.flag()? {
            let mut m = [DEFAULT_INTRA_QUANT_MATRIX, DEFAULT_NONINTRA_QUANT_MATRIX];
            for mat in &mut m {
                if b.flag()? {
                    let mut last = 0;
                    let mut repeat = false;
                    for k in ZIGZAG {
                        if !repeat {
                            let v = b.get(8)? as u8;
                            if v == 0 {
                                check(last != 0, "empty MPEG-4 quantization matrix")?;
                                repeat = true;
                            } else {
                                last = v;
                            }
                        }
                        mat[k as usize] = last;
                    }
                }
            }
            Some(m)
        } else {
            None
        };
        check(version == 1 || !b.flag()?, "MPEG-4 quarter-sample prediction unsupported")?;
        check(b.flag()?, "MPEG-4 complexity estimation unsupported")?;
        let resync = !b.flag()?;
        check(!b.flag()?, "partitioned MPEG-4 video unsupported")?;
        check(version == 1 || b.get(2)? == 0, "MPEG-4 newpred or reduced resolution unsupported")?;
        check(!b.flag()?, "scalable MPEG-4 video unsupported")?;
        Ok(Self { width, height, resolution, matrices, resync, short: false })
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Kind {
    I,
    P,
    B,
}
struct Header {
    kind: Kind,
    time: i64,
    round: bool,
    dc_limit: i32,
    quant: i32,
    fcode: [u32; 2],
}

#[derive(Default)]
struct Clock {
    base: i64,
    previous: i64,
}
impl Clock {
    fn parse(&mut self, b: &mut Bits, layer: &Layer) -> R<Option<Header>> {
        let kind = match b.get(2)? {
            0 => Kind::I,
            1 => Kind::P,
            2 => Kind::B,
            _ => return Err("sprite VOP".into()),
        };
        let mut seconds = 0;
        while b.flag()? {
            seconds += 1;
            check(seconds < 65536, "excessive VOP time increment")?;
        }
        b.marker()?;
        let tick = b.get(log2(layer.resolution))?;
        check(tick < layer.resolution, "invalid MPEG-4 clock increment")?;
        b.marker()?;
        let base = if kind == Kind::B {
            self.previous + seconds
        } else {
            self.previous = self.base;
            self.base += seconds;
            self.base
        };
        if !b.flag()? {
            return Ok(None);
        }
        let time = base * i64::from(layer.resolution) + i64::from(tick);
        let round = kind == Kind::P && b.flag()?;
        let dc_limit = [32, 13, 15, 17, 19, 21, 23, 0][b.get(3)? as usize];
        let quant = b.quant()?;
        let mut fcode = [1; 2];
        if kind != Kind::I {
            fcode[0] = b.get(3)?;
        }
        if kind == Kind::B {
            fcode[1] = b.get(3)?;
        }
        check(!fcode.contains(&0), "zero MPEG-4 fcode")?;
        Ok(Some(Header { kind, time, round, dc_limit, quant, fcode }))
    }
}

fn short_header(b: &mut Bits) -> R<(Layer, Header)> {
    check(b.get(22)? == 32, "missing short video start code")?;
    let time = i64::from(b.get(8)?);
    check(b.get(2)? == 2, "invalid short video marker")?;
    b.skip(3)?;
    let (width, height) = match b.get(3)? {
        1 => (128, 96),
        2 => (176, 144),
        3 => (352, 288),
        4 => (704, 576),
        5 => (1408, 1152),
        _ => return Err("unsupported short video size".into()),
    };
    let kind = if b.flag()? { Kind::P } else { Kind::I };
    check(b.get(4)? == 0, "unsupported short video tools")?;
    let quant = b.quant()?;
    check(!b.flag()?, "invalid short video type")?;
    while b.flag()? {
        b.skip(8)?;
    }
    Ok((
        Layer { width, height, short: true, ..Layer::default() },
        Header { kind, time, round: false, dc_limit: 32, quant, fcode: [1, 1] },
    ))
}

struct Picture {
    time: i64,
    planes: [Vec<u8>; 3],
    motion: Vec<Motion>,
    stride: usize,
    rows: usize,
}
impl Picture {
    fn new(l: &Layer, time: i64) -> Self {
        let stride = l.width.next_multiple_of(16);
        let rows = l.height.next_multiple_of(16);
        let size = stride * rows;
        Self {
            time,
            planes: [vec![0; size], vec![0; size / 4], vec![0; size / 4]],
            motion: vec![Motion::default(); size / 256],
            stride,
            rows,
        }
    }
    fn raster(&self, l: &Layer) -> Yuv420 {
        let planes = std::array::from_fn(|c| {
            let shift = usize::from(c != 0);
            let w = l.width >> shift;
            self.planes[c]
                .chunks_exact(self.stride >> shift)
                .take(l.height >> shift)
                .flat_map(|line| line[..w].iter().copied())
                .collect()
        });
        Yuv420 { width: l.width, height: l.height, planes, full_range: false, matrix_coefficients: 2 }
    }
}

#[derive(Default)]
pub(super) struct Decoder {
    layer: Option<Layer>,
    clock: Clock,
    past: Option<Picture>,
    future: Option<Picture>,
}
impl Decoder {
    pub(super) fn new(config: &[u8]) -> R<Self> {
        let mut dec = Self::default();
        dec.headers(config)?;
        Ok(dec)
    }
    fn headers<'a>(&mut self, mut data: &'a [u8]) -> R<Option<&'a [u8]>> {
        while let Some(p) = data.windows(3).position(|w| w == [0, 0, 1]) {
            let (&code, rest) = data[p + 3..].split_first().ok_or("truncated MPEG-4 start code")?;
            match code {
                0x20..=0x2f => self.layer = Some(Layer::parse(rest)?),
                0xb6 => return Ok(Some(rest)),
                _ => (),
            }
            data = rest;
        }
        Ok(None)
    }
    pub(super) fn decode(&mut self, data: &[u8], export: bool) -> R<Option<Yuv420>> {
        let mut b = Bits::new(data);
        let short = b.left() >= 22 && b.peek(22) == 32;
        let h = if short {
            let (l, h) = short_header(&mut b)?;
            self.layer = Some(l);
            h
        } else {
            b = Bits::new(self.headers(data)?.ok_or("missing MPEG-4 VOP")?);
            let l = self.layer.as_ref().ok_or("missing MPEG-4 VOL")?;
            let Some(h) = self.clock.parse(&mut b, l)? else {
                let frame = self.future.as_ref().ok_or("uncoded initial MPEG-4 VOP")?;
                check(frame.stride >= l.width && frame.rows >= l.height, "inconsistent MPEG-4 layer")?;
                return Ok(export.then(|| frame.raster(l)));
            };
            h
        };
        let l = self.layer.as_ref().ok_or("missing MPEG-4 layer")?;
        // B-VOPs are never anchors. After seeking to an I-VOP in an open
        // GOP its leading B-VOPs may still reference the previous GOP. They
        // are outside the requested interval and have no bearing on the
        // following prediction chain.
        if h.kind == Kind::B && !export {
            return Ok(None);
        }
        let mut pic = Picture::new(l, h.time);
        let references = match h.kind {
            Kind::I => [None, None],
            Kind::P => [Some(self.future.as_ref().ok_or("missing MPEG-4 P reference")?), None],
            Kind::B => [
                Some(self.past.as_ref().ok_or("missing past MPEG-4 reference")?),
                Some(self.future.as_ref().ok_or("missing future MPEG-4 reference")?),
            ],
        };
        for r in references.iter().flatten() {
            check(pic.stride == r.stride && pic.rows == r.rows, "MPEG-4 reference size changed")?;
        }
        let mut state = Reconstruction::new(l, &h, &mut pic, references);
        for i in 0..state.pic.motion.len() {
            state.macroblock(&mut b, i).map_err(|e| e.context(format!("macroblock {i}, bit {}", b.pos)))?;
        }
        let output = export.then(|| pic.raster(l));
        if h.kind != Kind::B {
            self.past = self.future.replace(pic);
        }
        Ok(output)
    }
}

struct Reconstruction<'a> {
    layer: &'a Layer,
    h: &'a Header,
    pic: &'a mut Picture,
    refs: [Option<&'a Picture>; 2],
    pred: [Vec<Prediction>; 3],
    prev_mv: [Vector; 2],
    quant: i32,
    packet: usize,
}

impl<'a> Reconstruction<'a> {
    fn new(layer: &'a Layer, h: &'a Header, pic: &'a mut Picture, refs: [Option<&'a Picture>; 2]) -> Self {
        let pred = std::array::from_fn(|c| {
            vec![Prediction::default(); (pic.stride / 16) * if c == 0 { 8 } else { 2 }]
        });
        Self { layer, h, pic, refs, pred, prev_mv: [[0; 2]; 2], quant: h.quant, packet: 0 }
    }
    fn change_quant(&mut self, d: i32) {
        self.quant = (self.quant + d).clamp(1, 31);
    }
    fn packet_header(&mut self, b: &mut Bits, i: usize) -> R<()> {
        if i == 0 {
            return Ok(());
        }
        if self.layer.short {
            let pad = (8 - b.pos % 8) % 8;
            if b.left() >= 17 + pad && b.peek(17 + pad) == 1 {
                b.skip(17 + pad + 7)?;
                self.quant = b.quant()?;
                self.packet = i;
            }
        } else if self.layer.resync {
            let padding = 8 - b.pos % 8;
            let marker = 16
                + match self.h.kind {
                    Kind::I => 1,
                    Kind::P => self.h.fcode[0],
                    Kind::B => self.h.fcode[0].max(self.h.fcode[1]).max(2),
                } as usize;
            if b.peek(padding) == (1 << (padding - 1)) - 1 && b.left() >= padding + marker {
                let saved = b.pos;
                b.skip(padding)?;
                if b.peek(marker) == 1 {
                    b.skip(marker)?;
                    check(
                        b.get(log2(self.pic.motion.len() as u32))? as usize == i,
                        "invalid MPEG-4 video packet address",
                    )?;
                    self.quant = b.quant()?;
                    check(!b.flag()?, "extended MPEG-4 packet headers unsupported")?;
                    self.packet = i;
                    self.prev_mv = [[0; 2]; 2];
                    for p in &mut self.pred {
                        p.fill(Prediction::default());
                    }
                } else {
                    b.pos = saved;
                }
            }
        }
        Ok(())
    }

    fn macroblock(&mut self, b: &mut Bits, i: usize) -> R<()> {
        self.packet_header(b, i)?;
        if self.h.kind == Kind::B {
            return self.b_block(b, i);
        }
        let is_p = self.h.kind == Kind::P;
        let code = loop {
            if is_p && b.flag()? {
                self.pic.motion[i].skip = true;
                return self.compensate(i, [Some([[0; 2]; 4]), None]);
            }
            let c = b.vlc(if is_p { MCBPC_P } else { MCBPC_I })?;
            if c / 4 != 5 {
                break c;
            }
        };
        let mode = code / 4;
        let intra = mode >= 3;
        let ac = intra && !self.layer.short && b.flag()?;
        let cbpy = b.vlc(CBPY)? ^ if intra { 0 } else { 15 };
        let cbp = (cbpy << 2) | (code & 3);
        let prev_q = self.quant;
        if mode == 1 || mode == 4 {
            self.change_quant([-1, -2, 1, 2][b.get(2)? as usize]);
        }
        if !intra {
            let vectors = self.p_vectors(b, i, mode == 2)?;
            self.compensate(i, [Some(vectors), None])?;
        }
        let dc = intra && (if i == self.packet { self.quant } else { prev_q }) < self.h.dc_limit;
        self.blocks(b, i, cbp, intra, ac, dc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::Movie;

    // testsrc2=32x32:rate=5, 9 pictures, mpeg4 -g 5 -bf 2 -flags +mv4+aic.
    const CLIP: &[u8] = include_bytes!("mpeg4/seek.mp4");

    #[test]
    fn visual_specific_info_and_reordered_vops() -> R<()> {
        let mut m = Movie::from_bytes(CLIP)?;
        assert_eq!(m.video.codec, *b"mp4v");
        assert!(m.video.config.starts_with(&[0, 0, 1, 0xb0]));
        assert_eq!(m.presentation, [0, 2, 3, 1, 5, 6, 4, 8, 7]);
        assert_eq!(m.select(0.1, 0.7, 4)?, [1, 2, 3]);
        // ffmpeg -i seek.mp4 -pix_fmt yuv420p -f rawvideo seek.yuv
        // Verify every sample. The IDCT can round one level differently.
        let reference = include_bytes!("mpeg4/seek.yuv");
        // PTS 7 starts at the second I-VOP. PTS 5 is a leading picture
        // of that same GOP and needs the preceding I-VOP as well.
        assert_eq!(m.decode_range(7)?, 4..=8);
        assert_eq!(m.decode_range(5)?, 0..=6);
        for i in [7, 5, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 1] {
            let frame = m.decode_yuv(i)?;
            assert_eq!(m.video.samples[i].pts, i as f64 / 5.);
            let expected = &reference[i * 1536..(i + 1) * 1536];
            let decoded = frame.planes.iter().flatten();
            assert_eq!(decoded.clone().count(), expected.len());
            assert!(decoded.zip(expected).all(|(x, y)| x.abs_diff(*y) <= 1), "VOP {i}");
        }
        Ok(())
    }

    #[test]
    fn short_header_intra_then_predicted() -> R<()> {
        // Two 128x96 red pictures encoded by the H.263 baseline encoder.
        let (i, p) = include_bytes!("mpeg4/short.h263").split_at(325);
        let mut dec = Decoder::new(&[])?;
        for data in [i, p] {
            let frame = dec.decode(data, true)?.ok_or("missing short-header image")?;
            assert_eq!((frame.width, frame.height), (128, 96));
            for (plane, expected) in frame.planes.iter().zip([81, 90, 240]) {
                assert!(plane.iter().all(|&v| v == expected));
            }
        }
        Ok(())
    }

    #[test]
    fn malformed_descriptors_and_vops_fail() -> R<()> {
        for bytes in [&[][..], &[0, 0, 0, 0, 3, 0xff, 0xff, 0xff, 0xff], &[0, 0, 0, 0, 3, 3, 0, 0, 64]] {
            assert!(config(bytes).is_err());
        }
        let mut m = Movie::from_bytes(CLIP)?;
        let sample = m.sample_data(&m.video.samples[0].clone())?;
        for n in [0, 1, 3, 6, 9, sample.len() / 2] {
            assert!(Decoder::new(&m.video.config)?.decode(&sample[..n], true).is_err());
        }
        assert!(Decoder::new(&[0, 0, 1, 0x20, 1]).is_err());
        Ok(())
    }
}
