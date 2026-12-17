//! HEVC access units in ISO BMFF. Each sample owns a single picture, even
//! with multiple independent or dependent slice segments. Reconstruct it in
//! decode order and only materialize a cropped raster for the requested PTS.
//!
//! The block, parameter and slice routines in hevc/ (except dpb.rs) are
//! adapted under MIT from Rust Motion 1.3.0, crates/hevc/src, revision
//! 7277aabc44d51789ba3c1f5607fce4894dbb4668, https://github.com/sjkim1127/rust-motion.
//! See hevc/LICENSE-MIT. They use Sight's checked input, errors and synchronous
//! picture lifecycle, with no dependency on a bitstream crate or thread pool.

// Fixed-size matrix and transform loops use the indices from H.265.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]
use super::{bytes, check, u16at, Yuv420, R as Result};
use dpb::{Buffer, Set};
use params::{Layout, Pps, Sps, Vps};
use picture::{Frame, Sample};
use slice::{nal_type, NalHeader, SliceHeader};
use slicedec::{PicState, SliceDecoder, SliceJob};
use std::sync::Arc;

mod cabac;
mod dpb;
mod filter;
mod inter;
mod intra;
mod mvpred;
mod params;
mod picture;
mod slice;
mod slicedec;
#[rustfmt::skip]
mod spec_tables;
mod tables;
mod transform;

fn invalid<T>(message: impl std::fmt::Display) -> Result<T> {
    Err(crate::Error::Format(format!("HEVC: {message}")))
}

fn unsupported<T>(reason: impl std::fmt::Display) -> Result<T> {
    invalid(format!("unsupported {reason}"))
}

macro_rules! ensure {
    ($condition:expr, $($msg:tt)+) => {
        if !$condition {
            return Err(crate::Error::Format(format!("HEVC: {}", format_args!($($msg)+))));
        }
    };
}
use ensure;

struct BitReader<'a> {
    bytes: &'a [u8],
    bit: usize,
}
impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit: 0 }
    }
    fn position(&self) -> usize {
        self.bit
    }
    fn byte_align(&mut self) {
        self.bit = self.bit.next_multiple_of(8);
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        ensure!(n <= self.bytes.len() * 8 - self.bit, "truncated header");
        self.bit += n;
        Ok(())
    }
    fn read_flag(&mut self) -> Result<bool> {
        let b = self.bytes.get(self.bit / 8).ok_or("truncated HEVC header")?;
        self.bit += 1;
        Ok(b & (0x80 >> ((self.bit - 1) % 8)) != 0)
    }
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        ensure!(n <= 32, "invalid field width");
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.read_flag()?);
        }
        Ok(v)
    }
    fn read_ue(&mut self) -> Result<u32> {
        let mut n = 0;
        while !self.read_flag()? {
            n += 1;
            ensure!(n <= 28, "excessive Exp-Golomb prefix");
        }
        Ok((1 << n) - 1 + self.read_bits(n)?)
    }
    fn read_se(&mut self) -> Result<i32> {
        let x = self.read_ue()? as i32;
        Ok(if x & 1 == 0 { -(x >> 1) } else { (x + 1) >> 1 })
    }
}

fn rbsp(nal: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for (i, &b) in nal.iter().enumerate().skip(2) {
        if zeros >= 2 && b == 3 {
            ensure!(nal.get(i + 1).is_some_and(|&n| n <= 3), "invalid emulation prevention");
            zeros = 0;
            continue;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    Ok(out)
}

pub(super) struct Decoder {
    length: usize,
    vps: [Option<Vps>; 16],
    sps: [Option<Arc<Sps>>; 16],
    pps: [Option<Arc<Pps>>; 64],
    refs: Buffer,
    pictures: u32,
    skip_rasl: bool,
}

impl Decoder {
    pub(super) fn new(config: &[u8]) -> Result<Self> {
        ensure!(config.len() >= 23 && config[0] == 1, "invalid hvcC");
        let mut decoder = Self {
            length: usize::from(config[21] & 3) + 1,
            vps: std::array::from_fn(|_| None),
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
            refs: Buffer::default(),
            pictures: 0,
            skip_rasl: false,
        };
        ensure!(decoder.length != 3, "reserved NAL length size");
        let mut p = 23;
        for _ in 0..config[22] {
            let kind = bytes::<1>(config, p)?[0] & 63;
            let count = u16at(config, p + 1)?;
            p += 3;
            for _ in 0..count {
                let n = u16at(config, p)? as usize;
                p += 2;
                let nal = config.get(p..p + n).ok_or("truncated hvcC unit")?;
                let hdr = NalHeader::parse(nal)?;
                ensure!(!hdr.is_vcl() && hdr.nal_type == kind, "invalid hvcC array type");
                decoder.parameter(hdr, nal)?;
                p += n;
            }
        }
        ensure!(p == config.len(), "trailing hvcC data");
        Ok(decoder)
    }

    fn parameter(&mut self, hdr: NalHeader, nal: &[u8]) -> Result<()> {
        match hdr.nal_type {
            nal_type::VPS => {
                let vps = Vps::parse(&rbsp(nal)?)?;
                let id = vps.id as usize;
                self.vps[id] = Some(vps);
            }
            nal_type::SPS => {
                let sps = Sps::parse(&rbsp(nal)?)?;
                let id = sps.id as usize;
                self.sps[id] = Some(Arc::new(sps));
            }
            nal_type::PPS => {
                let pps = Pps::parse(&rbsp(nal)?)?;
                let id = pps.id as usize;
                self.pps[id] = Some(Arc::new(pps));
            }
            nal_type::EOS | nal_type::EOB => self.pictures = 0,
            _ => (),
        }
        Ok(())
    }

    fn lookup(&self, id: u32) -> Result<(Arc<Pps>, Arc<Sps>)> {
        let p = self.pps[id as usize].as_ref().ok_or("missing HEVC PPS")?;
        let s = self.sps[p.sps_id as usize].as_ref().ok_or("missing HEVC SPS")?;
        let v = self.vps[s.vps_id as usize].as_ref().ok_or("missing HEVC VPS")?;
        ensure!(s.max_sub_layers_minus1 <= v.max_sub_layers_minus1, "invalid temporal layers");
        s.check_supported()?;
        p.check_supported()?;
        ensure!(s.bit_depth_luma == s.bit_depth_chroma, "mixed bit depths");
        ensure!(p.diff_cu_qp_delta_depth <= s.log2_ctb - s.log2_min_cb, "invalid QP depth");
        let (_, _, w, h) = s.crop_rect();
        ensure!((w | h) & 1 == 0, "invalid 4:2:0 crop");
        Ok((p.clone(), s.clone()))
    }

    pub(super) fn decode(&mut self, mut data: &[u8], export: bool) -> Result<Option<Yuv420>> {
        let mut jobs: Vec<SliceJob> = Vec::new();
        let mut refs = Set::default();
        let mut poc = 0;
        let mut skipped = false;
        while !data.is_empty() {
            let prefix = data.get(..self.length).ok_or("truncated HEVC length")?;
            let len = prefix.iter().fold(0usize, |n, &b| n << 8 | b as usize);
            data = &data[self.length..];
            let nal = data.get(..len).ok_or("truncated HEVC NAL")?;
            data = &data[len..];
            let hdr = NalHeader::parse(nal)?;
            ensure!(hdr.layer_id == 0, "unsupported multilayer stream");
            if !hdr.is_vcl() {
                self.parameter(hdr, nal)?;
                continue;
            }
            ensure!(matches!(hdr.nal_type, 0..=9 | 16..=21), "reserved VCL NAL type");
            if hdr.is_rasl() && self.skip_rasl {
                skipped = true;
                continue;
            }
            let rbsp = rbsp(nal)?;
            let (sh, pps, sps) =
                SliceHeader::parse(&rbsp, hdr, |id| self.lookup(id), jobs.last().map(|j| &j.sh))?;
            ensure!(jobs.len() < 4096, "too many slices");
            if let Some(first) = jobs.first() {
                ensure!(
                    !sh.first_slice_segment_in_pic
                        && Arc::ptr_eq(&first.pps, &pps)
                        && Arc::ptr_eq(&first.sps, &sps)
                        && sh.poc_lsb == first.sh.poc_lsb
                        && sh.nal == first.sh.nal,
                    "inconsistent slices in access unit"
                );
            } else {
                ensure!(
                    sh.first_slice_segment_in_pic && (self.pictures > 0 || hdr.is_irap()),
                    "missing initial IRAP or slice"
                );
                if hdr.is_irap() {
                    self.skip_rasl = self.pictures == 0 || hdr.is_idr() || hdr.is_bla();
                }
                (poc, refs) = self.refs.start(&sh, sps.max_poc_lsb(), hdr.is_irap() && self.skip_rasl)?;
            }
            let lists = refs.lists(&sh)?;
            for reference in lists.iter().flatten() {
                let f = &reference.frame;
                ensure!(
                    f.width == sps.width as usize
                        && f.height == sps.height as usize
                        && f.bit_depth == sps.bit_depth_luma,
                    "incompatible reference picture"
                );
            }
            jobs.push(SliceJob { sh, pps, sps, rbsp, refs: lists });
        }
        if skipped && !export && jobs.is_empty() {
            return Ok(None);
        }
        let first = jobs.first().ok_or("HEVC sample has no decodable picture")?;
        let s = &first.sps;
        self.pictures += 1;
        let frame = Arc::new(Frame::new(
            self.pictures,
            poc,
            s.width as usize,
            s.height as usize,
            s.log2_ctb,
            s.bit_depth_luma,
            s.bit_depth_chroma,
        ));
        let out = if s.bit_depth_luma == 8 {
            reconstruct::<u8>(&frame, first, &jobs, export)?
        } else {
            reconstruct::<u16>(&frame, first, &jobs, export)?
        };
        if !first.sh.nal.is_sub_layer_non_ref() {
            self.refs.store(frame, s.max_dec_pic_buffering)?;
        }
        Ok(out)
    }
}

fn reconstruct<S: Sample>(
    frame: &Arc<Frame>,
    first: &SliceJob,
    jobs: &[SliceJob],
    export: bool,
) -> Result<Option<Yuv420>> {
    let (s, p) = (&first.sps, &first.pps);
    let layout = Arc::new(Layout::new(s, p)?);
    let scaling = if s.scaling_list_enabled {
        let list = p.scaling_list.as_ref().or(s.scaling_list.as_ref()).ok_or("missing HEVC scaling list")?;
        Some(Arc::new((0..24).map(|i| list.factor(i / 6, i % 6)).collect()))
    } else {
        None
    };
    let mut pic = PicState::<S>::new(frame.clone(), s.clone(), p.clone(), layout, scaling);
    for job in jobs {
        SliceDecoder::decode(&mut pic, job)?;
    }
    check(pic.rows_complete == pic.hctb, "incomplete HEVC picture")?;
    filter::finish(&mut pic);
    if !export {
        return Ok(None);
    }
    let (x, y, w, h) = s.crop_rect();
    let (width, height) = (w as usize, h as usize);
    let shift = s.bit_depth_luma - 8;
    let (luma, cb, cr) = frame.copy_cropped::<S, u8>((x as usize, y as usize, width, height), |v| {
        ((v.to_i32() + ((1 << shift) >> 1)) >> shift).min(255) as u8
    });
    ensure!(
        luma.len() == width * height && cb.len() == width * height / 4 && cr.len() == cb.len(),
        "incomplete HEVC raster"
    );
    Ok(Some(Yuv420 {
        width,
        height,
        planes: [luma, cb, cr],
        full_range: s.vui.as_ref().is_some_and(|v| v.full_range),
        matrix_coefficients: s.vui.as_ref().map_or(2, |v| v.matrix_coefficients as usize),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::Movie;

    // testsrc2=32x32:rate=5, 5 pictures, libx265 info=0:bframes=3:b-adapt=0.
    // Checksums cover all three planes of FFmpeg's raw yuv420p output.
    const CLIP: &[u8] = include_bytes!("hevc/seek.mp4");
    const HASH: [u64; 5] = [
        15664607154632278063,
        1078687668179341737,
        7425167075659828986,
        15510616428190822538,
        9395563557785237061,
    ];

    #[test]
    fn random_access_reorders_b_pictures() -> Result<()> {
        for tag in [*b"hvc1", *b"hev1"] {
            let mut movie = Movie::from_bytes(CLIP)?;
            assert_eq!(movie.video.codec, *b"hvc1");
            movie.video.codec = tag;
            assert_eq!(movie.presentation, [0, 3, 2, 4, 1]);
            assert_eq!(movie.select(0., 1., 5)?, [0, 1, 2, 3, 4]);
            for i in [1, 2, 3, 4, 0, 3, 1] {
                let sample = &movie.video.samples[i];
                assert_eq!(sample.pts, i as f64 / 5.);
                let frame = movie.decode_yuv(i)?;
                let hash = frame
                    .planes
                    .iter()
                    .flatten()
                    .fold(0u64, |a, &v| a.wrapping_mul(31).wrapping_add(u64::from(v)));
                assert_eq!(hash, HASH[i]);
            }
        }
        Ok(())
    }

    #[test]
    fn reject_truncation_and_missing_references() -> Result<()> {
        let mut movie = Movie::from_bytes(CLIP)?;
        let sync = movie.sample_data(&movie.video.samples[0].clone())?;
        let inter = movie.sample_data(&movie.video.samples[1].clone())?;
        let config = &movie.video.config;
        for end in 0..config.len() {
            assert!(Decoder::new(&config[..end]).is_err());
        }
        for end in [0, 1, 4, 6, sync.len() / 2, sync.len() - 1] {
            assert!(Decoder::new(config)?.decode(&sync[..end], true).is_err());
        }
        assert!(Decoder::new(config)?.decode(&inter, true).is_err());
        let mut bad = sync[..sync.len() / 2].to_vec();
        let len = (bad.len() - 4) as u32;
        bad[..4].copy_from_slice(&len.to_be_bytes());
        assert!(Decoder::new(config)?.decode(&bad, true).is_err());
        Ok(())
    }
}
