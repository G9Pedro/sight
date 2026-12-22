// Digests of the CABAC engine, the parameter sets and the slice headers, over the fixtures and
// over damaged copies of them.
use sight::video::hevc::{
    cabac::Cabac, params::*, rbsp, slice::*, Decoder,
};
use std::sync::Arc;
use std::panic::{catch_unwind, AssertUnwindSafe};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}
fn mix(h: u64, s: &str) -> u64 {
    s.bytes().fold(h, |h, b| (h ^ u64::from(b)).wrapping_mul(1099511628211))
}
fn damage(rng: &mut Rng, data: &[u8]) -> Vec<u8> {
    let mut d = data.to_vec();
    if rng.next() % 5 == 0 {
        let n = rng.next() as usize % (d.len() + 1);
        d.truncate(n);
    }
    if !d.is_empty() {
        for _ in 0..rng.next() % 4 + 1 {
            let at = rng.next() as usize % d.len();
            d[at] ^= 1 << (rng.next() % 8);
        }
    }
    d
}
fn bit(b: bool) -> u8 {
    u8::from(b)
}

fn list(s: &ScalingList) -> String {
    let mut h = 14695981039346656037u64;
    for i in 0..24 {
        for v in s.factor(i / 6, i % 6) {
            h = (h ^ u64::from(v)).wrapping_mul(1099511628211);
        }
    }
    format!("{h}")
}
fn rps(s: &StRps) -> String {
    let f = |v: &[(i32, bool)]| v.iter().map(|e| format!("{}:{}", e.0, bit(e.1))).collect::<Vec<_>>().join(",");
    format!("{}/{}", f(&s.s0), f(&s.s1))
}
fn vps(v: &Vps) -> String {
    format!("vps {} {}", v.id, v.max_sub_layers_minus1)
}
fn sps(s: &Sps) -> String {
    let mut o = format!(
        "sps {} {} {} {} {} {}x{} {},{},{},{} {}/{} {} {} {} {} {} {} {} {}",
        s.vps_id, s.max_sub_layers_minus1, s.id, s.chroma_format_idc, bit(s.separate_colour_plane),
        s.width, s.height, s.conf_win.0, s.conf_win.1, s.conf_win.2, s.conf_win.3,
        s.bit_depth_luma, s.bit_depth_chroma, s.log2_max_poc_lsb, s.max_dec_pic_buffering,
        s.log2_min_cb, s.log2_ctb, s.log2_min_tb, s.log2_max_tb, s.max_th_depth_inter, s.max_th_depth_intra,
    );
    o += &format!(
        " {} {} {}{}{} {} {} {} {} {}",
        bit(s.scaling_list_enabled), s.scaling_list.as_ref().map_or("-".into(), list), bit(s.amp), bit(s.sao), bit(s.pcm),
        s.pcm_bit_depth_luma, s.pcm_bit_depth_chroma, s.log2_min_pcm, s.log2_max_pcm, bit(s.pcm_loop_filter_disabled),
    );
    for r in &s.st_rps {
        o += &format!(" [{}]", rps(r));
    }
    o += &format!(" {}", bit(s.long_term_refs_present));
    for r in &s.lt_ref_pics {
        o += &format!(" {}:{}", r.0, bit(r.1));
    }
    o += &format!(" {} {}", bit(s.temporal_mvp), bit(s.strong_intra_smoothing));
    if let Some(v) = &s.vui {
        o += &format!(
            " vui {}:{} {} {} {} {} {}",
            v.sar.0, v.sar.1, bit(v.full_range), v.colour_primaries, v.transfer_characteristics,
            v.matrix_coefficients, bit(v.field_seq)
        );
        if let Some((a, b)) = v.timing {
            o += &format!(" {a}/{b}");
        }
    }
    let c = s.crop_rect();
    o += &format!(" {} {} crop {},{},{},{}", bit(s.range_extension), s.extension_flags, c.0, c.1, c.2, c.3);
    o
}
fn pps(p: &Pps) -> String {
    let mut o = format!(
        "pps {} {} {}{} {} {}{} {} {} {} {}{}{} {} {} {} {}{}{}{}{}{}",
        p.id, p.sps_id, bit(p.dependent_slice_segments_enabled), bit(p.output_flag_present),
        p.num_extra_slice_header_bits, bit(p.sign_data_hiding), bit(p.cabac_init_present),
        p.num_ref_idx_l0_default, p.num_ref_idx_l1_default, p.init_qp, bit(p.constrained_intra_pred),
        bit(p.transform_skip), bit(p.cu_qp_delta_enabled), p.diff_cu_qp_delta_depth, p.cb_qp_offset, p.cr_qp_offset,
        bit(p.slice_chroma_qp_offsets_present), bit(p.weighted_pred), bit(p.weighted_bipred),
        bit(p.transquant_bypass), bit(p.tiles_enabled), bit(p.entropy_coding_sync),
    );
    o += &format!(" {}x{} {}", p.num_tile_columns, p.num_tile_rows, bit(p.uniform_spacing));
    for v in &p.column_widths {
        o += &format!(" c{v}");
    }
    for v in &p.row_heights {
        o += &format!(" r{v}");
    }
    o += &format!(
        " {}{} {}{} {} {} {} {} {} {} {} {}",
        bit(p.loop_filter_across_tiles), bit(p.loop_filter_across_slices), bit(p.deblocking_override_enabled),
        bit(p.deblocking_disabled), p.beta_offset_div2, p.tc_offset_div2,
        p.scaling_list.as_ref().map_or("-".into(), list), bit(p.lists_modification_present),
        p.log2_parallel_merge_level, bit(p.slice_header_extension_present), bit(p.range_extension), p.extension_flags,
    );
    o
}
fn header(h: &SliceHeader) -> String {
    let mut o = format!(
        "sh {} {} {} {}{} {} {}{} {} {} {} {} {}",
        h.nal.nal_type, h.nal.layer_id, h.nal.temporal_id, bit(h.first_slice_segment_in_pic),
        bit(h.no_output_of_prior_pics), h.pps_id, bit(h.dependent), h.segment_address, h.slice_type as u8,
        bit(h.pic_output), h.poc_lsb, rps(&h.st_rps), h.st_rps_bits,
    );
    for e in &h.lt {
        o += &format!(" lt{},{},{},{}", e.0, bit(e.1), bit(e.2), e.3);
    }
    o += &format!(" {}{}{} {},{}", bit(h.temporal_mvp), bit(h.sao_luma), bit(h.sao_chroma), h.num_ref_idx[0], h.num_ref_idx[1]);
    for l in &h.list_entry {
        match l {
            Some(v) => o += &format!(" e{}", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")),
            None => o += " -",
        }
    }
    o += &format!(" {}{}{} {}", bit(h.mvd_l1_zero), bit(h.cabac_init_flag), bit(h.collocated_from_l0), h.collocated_ref_idx);
    if let Some(t) = &h.pwt {
        o += &format!(" w{},{}", t.luma_log2_denom, t.chroma_log2_denom);
        for l in &t.l {
            for e in l {
                o += &format!(
                    " {},{},{} {},{},{},{},{}",
                    e.luma.0, e.luma.1, bit(e.luma_flag), e.chroma[0].0, e.chroma[0].1, e.chroma[1].0, e.chroma[1].1, bit(e.chroma_flag)
                );
            }
            o += " ;";
        }
    }
    o += &format!(
        " {} {} {} {} {} {} {} {} {}",
        h.max_num_merge_cand, h.qp_delta, h.cb_qp_offset, h.cr_qp_offset, bit(h.deblocking_disabled),
        h.beta_offset_div2, h.tc_offset_div2, bit(h.loop_filter_across_slices), h.data_offset,
    );
    o
}
fn outcome<T>(f: impl FnOnce() -> sight::error::Result<T>, show: impl Fn(&T) -> String) -> String {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => show(&v),
        Ok(Err(e)) => e.to_string(),
        Err(_) => "panic".into(),
    }
}
fn parts(d: &[u8]) -> Vec<&[u8]> {
    let mut at = 4;
    let mut out = Vec::new();
    while at < d.len() {
        let n = u32::from_be_bytes(d[at..at + 4].try_into().unwrap()) as usize;
        out.push(&d[at + 4..at + 4 + n]);
        at += 4 + n;
    }
    out
}
fn nals(sample: &[u8], len: usize) -> Vec<&[u8]> {
    let mut at = 0;
    let mut out = Vec::new();
    while at < sample.len() {
        let n = sample[at..at + len].iter().fold(0usize, |n, &b| n << 8 | b as usize);
        out.push(&sample[at + len..at + len + n]);
        at += len + n;
    }
    out
}

fn cabac() {
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let data: Vec<u8> = (0..4000).map(|_| rng.next() as u8).collect();
    let mut h = 14695981039346656037u64;
    let mut inits = String::new();
    for round in 0..40 {
        let qp = (rng.next() % 70) as i32 - 10;
        let t = (rng.next() % 3) as usize;
        let pos = rng.next() as usize % 3990;
        let r = Cabac::new(&data, pos, qp, t);
        let mut c = match r {
            Ok(c) => c,
            Err(e) => {
                inits += &format!("{round}:{e};");
                continue;
            }
        };
        for _ in 0..600 {
            let v = match rng.next() % 8 {
                0 => c.decode_bypass(),
                1 => c.decode_bypass_bits((rng.next() % 17) as u32),
                2 => c.decode_terminate(),
                _ => c.decode_decision(rng.next() as usize % 256),
            };
            h = mix(h, &format!("{v},"));
        }
        h = mix(h, &format!("{} {};", c.bit_pos(), c.overrun()));
    }
    println!("cabac {h} {inits}");
}

// The decoder's private store and lookup, restated over the public parsers.
#[derive(Default)]
struct Store {
    vps: std::collections::HashMap<u32, Vps>,
    sps: std::collections::HashMap<u32, Arc<Sps>>,
    pps: std::collections::HashMap<u32, Arc<Pps>>,
}
impl Store {
    fn parameter(&mut self, hdr: NalHeader, nal: &[u8]) {
        let body = rbsp(nal).unwrap();
        match hdr.nal_type {
            32 => {
                let v = Vps::parse(&body).unwrap();
                self.vps.insert(u32::from(v.id), v);
            }
            33 => {
                let v = Sps::parse(&body).unwrap();
                self.sps.insert(v.id, Arc::new(v));
            }
            34 => {
                let v = Pps::parse(&body).unwrap();
                self.pps.insert(v.id, Arc::new(v));
            }
            _ => (),
        }
    }
    fn lookup(&self, id: u32) -> sight::error::Result<(Arc<Pps>, Arc<Sps>)> {
        let p = self.pps.get(&id).ok_or("missing HEVC PPS")?;
        let s = self.sps.get(&p.sps_id).ok_or("missing HEVC SPS")?;
        let v = self.vps.get(&u32::from(s.vps_id)).ok_or("missing HEVC VPS")?;
        let refuse = |m: &str| sight::error::Error::Format(format!("HEVC: {m}"));
        if s.max_sub_layers_minus1 > v.max_sub_layers_minus1 {
            return Err(refuse("invalid temporal layers"));
        }
        s.check_supported()?;
        p.check_supported()?;
        if s.bit_depth_luma != s.bit_depth_chroma {
            return Err(refuse("mixed bit depths"));
        }
        if p.diff_cu_qp_delta_depth > s.log2_ctb - s.log2_min_cb {
            return Err(refuse("invalid QP depth"));
        }
        let (_, _, w, h) = s.crop_rect();
        if (w | h) & 1 != 0 {
            return Err(refuse("invalid 4:2:0 crop"));
        }
        Ok((p.clone(), s.clone()))
    }
}

fn main() {
    cabac();
    let dir = std::env::args().nth(1).unwrap();
    std::panic::set_hook(Box::new(|_| {}));
    for name in ["seek", "bframes", "ten", "slices", "lossless", "lists", "fades", "intra", "full"] {
        let file = std::fs::read(format!("{dir}/{name}.bin")).unwrap();
        let all = parts(&file);
        let config = all[0];
        if let Err(e) = Decoder::new(config) {
            println!("{name} {e}");
            continue;
        }
        let mut d = Store::default();
        let len = (config[21] & 3) as usize + 1;
        // Every parameter set and slice header, in order.
        let mut text = String::new();
        let mut h = 14695981039346656037u64;
        let mut count = 0;
        let mut seen: Vec<SliceHeader> = Vec::new();
        let mut sets: Vec<Vec<u8>> = Vec::new();
        let mut slices: Vec<Vec<u8>> = Vec::new();
        let mut at = 23;
        for _ in 0..config[22] {
            let n = u16::from_be_bytes([config[at + 1], config[at + 2]]);
            at += 3;
            for _ in 0..n {
                let l = u16::from_be_bytes([config[at], config[at + 1]]) as usize;
                sets.push(config[at + 2..at + 2 + l].to_vec());
                at += 2 + l;
            }
        }
        for n in &sets {
            d.parameter(NalHeader::parse(n).unwrap(), n);
            let kind = (n[0] >> 1) & 63;
            let body = rbsp(n).unwrap();
            let s = match kind {
                32 => outcome(|| Vps::parse(&body), vps),
                33 => outcome(|| Sps::parse(&body), sps),
                _ => outcome(|| Pps::parse(&body), pps),
            };
            if name == "seek" || name == "ten" {
                text += &format!("{s}\n");
            }
            h = mix(h, &s);
        }
        for sample in &all[1..] {
            for n in nals(sample, len) {
                let hdr = NalHeader::parse(n).unwrap();
                if !hdr.is_vcl() {
                    d.parameter(hdr, n);
                    continue;
                }
                slices.push(n.to_vec());
                let body = rbsp(n).unwrap();
                match SliceHeader::parse(&body, hdr, |id| d.lookup(id), seen.last()) {
                    Ok((sh, _, _)) => {
                        let s = header(&sh);
                        if name == "seek" && count < 3 {
                            text += &format!("{s}\n");
                        }
                        h = mix(h, &s);
                        seen.push(sh);
                        count += 1;
                    }
                    Err(e) => h = mix(h, &e.to_string()),
                }
            }
        }
        // Damaged parameter sets and headers: the same fields or the same refusal.
        let mut rng = Rng(0x9e3779b97f4a7c15);
        let mut bad = 14695981039346656037u64;
        let mut panics = 0;
        for n in &sets {
            let kind = (n[0] >> 1) & 63;
            let body = rbsp(n).unwrap();
            for _ in 0..1500 {
                let b = damage(&mut rng, &body);
                let s = match kind {
                    32 => outcome(|| Vps::parse(&b), vps),
                    33 => outcome(|| Sps::parse(&b), sps),
                    _ => outcome(|| Pps::parse(&b), pps),
                };
                panics += u32::from(s == "panic");
                bad = mix(bad, &s);
            }
        }
        for n in slices.iter().take(8) {
            let hdr = NalHeader::parse(n).unwrap();
            let body = rbsp(n).unwrap();
            for _ in 0..600 {
                let b = damage(&mut rng, &body);
                let s = outcome(
                    || SliceHeader::parse(&b, hdr, |id| d.lookup(id), seen.first()).map(|x| x.0),
                    header,
                );
                panics += u32::from(s == "panic");
                bad = mix(bad, &s);
            }
        }
        for n in &sets {
            for _ in 0..200 {
                let b = damage(&mut rng, n);
                let s = outcome(|| rbsp(&b), |v| format!("{v:?}"));
                let t = outcome(|| NalHeader::parse(&b), |h| format!("{} {} {}", h.nal_type, h.layer_id, h.temporal_id));
                if b.len() >= 2 {
                    bad = mix(bad, &s);
                }
                bad = mix(bad, &t);
            }
        }
        print!("{text}");
        println!("{name} {count} {h} {bad} {panics}");
    }
}
