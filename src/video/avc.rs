//! Progressive 4:2:0 AVC access units. Keep reconstructed references at coded precision.
use super::{check, u16at, Img, Yuv420, R};
#[path = "entropy.rs"]
mod entropy;
#[path = "interp.rs"]
mod interp;
#[path = "pixels.rs"]
mod pixels;
#[path = "tables.rs"]
mod tables;
#[path = "vectors.rs"]
mod vectors;
use entropy::*;
use interp::Blend;
use pixels::*;
pub(super) use vectors::probe;
struct Bits<'a> {
    s: &'a [u8],
    pos: usize,
}
impl<'a> Bits<'a> {
    fn new(s: &'a [u8]) -> Self {
        Self { s, pos: 0 }
    }
    fn bit(&mut self) -> R<usize> {
        let x = self.s.get(self.pos / 8).ok_or("truncated AVC syntax")? >> (7 - self.pos % 8) & 1;
        self.pos += 1;
        Ok(x as usize)
    }
    fn read(&mut self, n: usize) -> R<usize> {
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bit()?
        }
        Ok(v)
    }
    fn prefix(&mut self) -> R<usize> {
        for i in 0..=23 {
            if self.bit()? != 0 {
                return Ok(i);
            }
        }
        Err("excessive Golomb prefix".into())
    }
    fn ue(&mut self) -> R<usize> {
        let n = self.prefix()?;
        Ok((1 << n) - 1 + self.read(n)?)
    }
    fn se(&mut self) -> R<i32> {
        let n = self.ue()? as i32;
        Ok(if n % 2 == 0 { -n / 2 } else { (n + 1) / 2 })
    }
    fn more(&self) -> bool {
        let i = self.pos / 8;
        self.s.get(i).is_some_and(|&x| i + 1 < self.s.len() || (x << (self.pos % 8)) != 128)
    }
}
fn rbsp(nal: &[u8]) -> R<Vec<u8>> {
    check(!nal.is_empty() && nal[0] < 128, "invalid AVC NAL header")?;
    let mut data = Vec::with_capacity(nal.len());
    let mut z = 0;
    for &x in &nal[1..] {
        if z == 2 && x == 3 {
            z = 0;
            continue;
        }
        z = if x == 0 { z + 1 } else { 0 };
        data.push(x)
    }
    Ok(data)
}
struct Sps {
    id: usize,
    w: usize,
    h: usize,
    crop: [usize; 4],
    frame: usize,
    poc: usize,
    depth: usize,
    max_refs: usize,
    direct8: bool,
    order: usize,
    cycle: Vec<i64>,
    non_ref: i64,
    top_bottom: i64,
    delta: bool,
    full: bool,
    matrix: usize,
}
fn sps(b: &mut Bits) -> R<Sps> {
    let profile = b.read(8)?;
    b.read(16)?;
    let id = b.ue()?;
    let mut depth = 8;
    match profile {
        66 | 77 | 88 => (),
        100 | 110 | 122 | 244 => {
            check(b.ue()? == 1, "expected AVC 4:2:0")?;
            depth += b.ue()?;
            check(depth <= 10 && b.ue()? == depth - 8, "unsupported AVC bit depth")?;
            check(b.read(2)? == 0, "unsupported AVC transform bypass or scaling lists")?;
        }
        _ => return Err(crate::Error::Format(format!("unsupported AVC profile {profile}"))),
    }
    let frame = b.ue()? + 4;
    let mut delta = false;
    let order = b.ue()?;
    let mut cycle = vec![];
    let (mut non_ref, mut top_bottom) = (0, 0);
    let poc = match order {
        0 => b.ue()? + 4,
        1 => {
            delta = b.bit()? == 0;
            non_ref = b.se()? as i64;
            top_bottom = b.se()? as i64;
            let n = b.ue()?;
            check(n <= 255, "invalid POC cycle")?;
            for _ in 0..n {
                cycle.push(b.se()? as i64);
            }
            0
        }
        2 => 0,
        _ => return Err("invalid POC".into()),
    };
    check(frame <= 16 && poc <= 16, "invalid AVC frame syntax")?;
    let max_refs = b.ue()?;
    check(max_refs <= 16, "invalid AVC DPB size")?;
    b.bit()?;
    let w = (b.ue()? + 1) * 16;
    let h = (b.ue()? + 1) * 16;
    check(w <= 16384 && h <= 16384 && w * h <= 36_000_000, "excessive AVC dimensions")?;
    check(b.bit()? == 1, "interlaced AVC unsupported")?;
    let direct8 = b.bit()? != 0;
    let mut crop = [0; 4];
    if b.bit()? != 0 {
        for x in &mut crop {
            *x = b.ue()? * 2
        }
    }
    check(crop[0] + crop[1] < w && crop[2] + crop[3] < h, "invalid AVC crop")?;
    let mut full = false;
    let mut matrix = 2;
    if b.bit()? != 0 {
        if b.bit()? != 0 && b.read(8)? == 255 {
            b.read(32)?;
        }
        if b.bit()? != 0 {
            b.bit()?;
        }
        if b.bit()? != 0 {
            b.read(3)?;
            full = b.bit()? != 0;
            if b.bit()? != 0 {
                b.read(16)?;
                matrix = b.read(8)?;
            }
        }
    }
    Ok(Sps {
        id,
        w,
        h,
        crop,
        frame,
        poc,
        delta,
        full,
        matrix,
        depth,
        max_refs,
        direct8,
        order,
        cycle,
        non_ref,
        top_bottom,
    })
}
struct Pps {
    id: usize,
    sps: usize,
    cabac: bool,
    refs: [usize; 2],
    bipred: usize,
    constrained: bool,
    weighted: bool,
    bottom: bool,
    qp: i32,
    chroma: [i32; 2],
    deblock: bool,
    redundant: bool,
    eight: bool,
}
fn pps(b: &mut Bits) -> R<Pps> {
    let id = b.ue()?;
    let sps = b.ue()?;
    let cabac = b.bit()? != 0;
    let bottom = b.bit()? != 0;
    check(b.ue()? == 0, "AVC slice groups unsupported")?;
    let refs = [b.ue()? + 1, b.ue()? + 1];
    let weighted = b.bit()? != 0;
    let bipred = b.read(2)?;
    check(bipred <= 2 && refs.iter().all(|&n| n <= 32), "invalid AVC predictor configuration")?;
    let qp = 26 + b.se()?;
    b.se()?;
    let mut chroma = [b.se()?; 2];
    let deblock = b.bit()? != 0;
    let constrained = b.bit()? != 0;
    let redundant = b.bit()? != 0;
    let mut eight = false;
    if b.more() {
        eight = b.bit()? != 0;
        check(b.bit()? == 0, "custom AVC scaling lists unsupported")?;
        chroma[1] = b.se()?;
    }
    Ok(Pps {
        id,
        sps,
        cabac,
        refs,
        bipred,
        constrained,
        weighted,
        bottom,
        qp,
        chroma,
        deblock,
        redundant,
        eight,
    })
}
fn config(cfg: &[u8]) -> R<(usize, Vec<Sps>, Vec<Pps>)> {
    check(cfg.len() >= 7 && cfg[0] == 1, "invalid avcC")?;
    let width = (cfg[4] & 3) as usize + 1;
    let mut at = 6;
    let mut sets = vec![];
    let mut pics = vec![];
    for kind in 0..2 {
        let count = if kind == 0 {
            cfg[5] & 31
        } else {
            let n = *cfg.get(at).ok_or("short avcC")?;
            at += 1;
            n
        };
        for _ in 0..count {
            let len = u16at(cfg, at)? as usize;
            at += 2;
            let nal = cfg.get(at..at + len).ok_or("short AVC parameter set")?;
            at += len;
            check(nal.first().is_some_and(|v| v & 31 == 7 + kind), "unexpected AVC parameter set type")?;
            let d = rbsp(nal)?;
            if kind == 0 {
                sets.push(sps(&mut Bits::new(&d))?)
            } else {
                pics.push(pps(&mut Bits::new(&d))?)
            }
        }
    }
    Ok((width, sets, pics))
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Kind {
    I,
    P,
    B,
}

#[derive(Clone, Copy, Default)]
struct Weight {
    factor: i32,
    offset: i32,
}

struct Slice {
    kind: Kind,
    num: usize,
    lsb: i64,
    delta: [i64; 2],
    spatial: bool,
    refs: [usize; 2],
    modifications: [Vec<(usize, usize)>; 2],
    weights: [Vec<[Weight; 3]>; 2],
    denom: [usize; 3],
    adaptive: bool,
    marking: Vec<(usize, usize, usize)>,
    init: usize,
    qp: i32,
    filter: usize,
    offsets: [i32; 2],
}
impl Slice {
    fn read(b: &mut Bits, kind: Kind, nal: u8, s: &Sps, p: &Pps) -> R<Self> {
        let idr = nal & 31 == 5;
        let num = b.read(s.frame)?;
        if idr {
            b.ue()?;
        }
        let lsb = b.read(s.poc)? as i64;
        let mut delta = [0; 2];
        if s.delta {
            delta[0] = b.se()? as i64;
        }
        if (s.poc > 0 || s.delta) && p.bottom {
            delta[1] = b.se()? as i64;
        }
        if p.redundant {
            check(b.ue()? == 0, "redundant AVC slice")?;
        }
        let spatial = kind == Kind::B && b.bit()? != 0;
        let lists = match kind {
            Kind::I => 0,
            Kind::P => 1,
            Kind::B => 2,
        };
        let mut refs = [0; 2];
        if lists != 0 {
            let explicit = b.bit()? != 0;
            for (j, n) in refs[..lists].iter_mut().enumerate() {
                *n = if explicit { b.ue()? + 1 } else { p.refs[j] };
                check(*n <= 32, "invalid AVC reference count")?;
            }
        }
        let mut modifications = [vec![], vec![]];
        for (j, list) in modifications[..lists].iter_mut().enumerate() {
            if b.bit()? != 0 {
                loop {
                    let op = b.ue()?;
                    if op == 3 {
                        break;
                    }
                    check(op < 3 && list.len() < refs[j], "invalid reference list modification")?;
                    list.push((op, b.ue()?));
                }
            }
        }
        let mut weights = [vec![], vec![]];
        let mut denom = [0; 3];
        if kind == Kind::P && p.weighted || kind == Kind::B && p.bipred == 1 {
            denom[0] = b.ue()?;
            denom[1..].fill(b.ue()?);
            check(denom.iter().all(|&x| x <= 7), "invalid weight denominator")?;
            for j in 0..lists {
                for _ in 0..refs[j] {
                    let mut w = denom.map(|d| Weight { factor: 1 << d, offset: 0 });
                    for range in [0..1, 1..3] {
                        if b.bit()? != 0 {
                            for item in &mut w[range] {
                                let (factor, offset) = (b.se()?, b.se()?);
                                check(
                                    (-128..=127).contains(&factor) && (-128..=127).contains(&offset),
                                    "invalid AVC prediction weight",
                                )?;
                                *item = Weight { factor, offset: offset << (s.depth - 8) };
                            }
                        }
                    }
                    weights[j].push(w);
                }
            }
        }
        let mut adaptive = false;
        let mut marking = vec![];
        if idr {
            b.bit()?;
            if b.bit()? != 0 {
                marking.push((6, 0, 0));
            }
        } else if nal & 96 != 0 && b.bit()? != 0 {
            adaptive = true;
            loop {
                let op = b.ue()?;
                if op == 0 {
                    break;
                }
                check(op <= 6 && marking.len() < 66, "invalid memory management operation")?;
                let x = if op == 5 { 0 } else { b.ue()? };
                let y = if op == 3 { b.ue()? } else { 0 };
                marking.push((op, x, y));
            }
        }
        let init = if p.cabac && lists > 0 { b.ue()? } else { 0 };
        let qp = p.qp + b.se()?;
        check(init < 3 && (-s.qp_offset()..=51).contains(&qp), "invalid AVC slice initialization")?;
        let filter = if p.deblock { b.ue()? } else { 0 };
        check(filter <= 2, "invalid AVC deblock mode")?;
        let mut offsets = [0; 2];
        if p.deblock && filter != 1 {
            for x in &mut offsets {
                *x = 2 * b.se()?;
                check(x.abs() <= 12, "invalid deblocking offset")?;
            }
        }
        Ok(Self {
            kind,
            num,
            lsb,
            delta,
            spatial,
            refs,
            modifications,
            weights,
            denom,
            adaptive,
            marking,
            init,
            qp,
            filter,
            offsets,
        })
    }
    fn entropy<'a>(&self, b: Bits<'a>, p: &Pps) -> R<Entropy<'a>> {
        if self.kind == Kind::I {
            Entropy::new(b, p.cabac, self.qp)
        } else {
            Entropy::init(b, p.cabac, self.qp, &tables::P_INIT[self.init])
        }
    }
}

impl Sps {
    fn qp_offset(&self) -> i32 {
        6 * (self.depth as i32 - 8)
    }
}

#[derive(Default, Clone, Copy, PartialEq)]
struct Order {
    frame: i64,
    msb: i64,
    top: i64,
    poc: i64,
}

impl Order {
    // 8.2.1. Reference POC and previous frame_num have different update rules.
    fn next(self, s: &Sps, h: &Slice, idr: bool, reference: bool) -> Self {
        let max = 1 << s.frame;
        let num = h.num as i64;
        let frame = if idr { 0 } else { self.frame + ((num - self.frame) & (max - 1)) };
        let (mut msb, mut top) = (0, 0);
        let bottom = match s.order {
            0 => {
                let wrap = 1 << s.poc;
                let prev = self.top - self.msb;
                msb = if idr {
                    0
                } else if prev - h.lsb >= wrap / 2 {
                    self.msb + wrap
                } else if h.lsb - prev > wrap / 2 {
                    self.msb - wrap
                } else {
                    self.msb
                };
                top = msb + h.lsb;
                top + h.delta[1]
            }
            1 => {
                let n = s.cycle.len() as i64;
                let abs = (frame - i64::from(!reference)).max(0);
                if n > 0 {
                    top = abs / n * s.cycle.iter().sum::<i64>()
                        + s.cycle[..(abs % n) as usize].iter().sum::<i64>();
                }
                if !reference {
                    top += s.non_ref;
                }
                top += h.delta[0];
                top + s.top_bottom + h.delta[1]
            }
            _ => {
                top = 2 * frame - i64::from(!reference);
                top
            }
        };
        Self { frame, msb, top, poc: top.min(bottom) }
    }
}

struct Picture {
    id: u32,
    num: usize,
    long: Option<usize>,
    poc: i64,
    planes: [Plane; 3],
    motion: Vec<vectors::Motion>,
}
struct Prediction<'a> {
    lists: [Vec<&'a Picture>; 2],
    header: &'a Slice,
    implicit: bool,
    direct8: bool,
    poc: i64,
}

impl<'a> Prediction<'a> {
    fn new(dpb: &'a [Picture], s: &Sps, p: &Pps, h: &'a Slice, poc: i64) -> R<Self> {
        let mut lists = [vec![], vec![]];
        let mask = (1 << s.frame) - 1;
        let age = |pic: &Picture| h.num.wrapping_sub(pic.num.wrapping_add(1)) & mask;
        for (j, list) in lists.iter_mut().enumerate() {
            if h.refs[j] == 0 {
                continue;
            }
            list.extend(dpb);
            list.sort_by_key(|pic| {
                if let Some(idx) = pic.long {
                    (2, idx as i64)
                } else if h.kind == Kind::P {
                    (0, age(pic) as i64)
                } else if pic.poc < poc {
                    (j, -pic.poc)
                } else {
                    (1 - j, pic.poc)
                }
            });
        }
        if lists[1].len() > 1 && lists[0].iter().map(|p| p.id).eq(lists[1].iter().map(|p| p.id)) {
            lists[1].swap(0, 1);
        }
        for (j, list) in lists.iter_mut().enumerate() {
            let mut pred = h.num;
            for (at, &(op, n)) in h.modifications[j].iter().enumerate() {
                if op != 2 {
                    pred = if op == 0 { pred.wrapping_sub(n + 1) } else { pred + n + 1 } & mask;
                }
                let pic = dpb
                    .iter()
                    .find(|r| if op == 2 { r.long == Some(n) } else { r.long.is_none() && r.num == pred })
                    .ok_or("missing modified AVC reference")?;
                list.insert(at, pic);
                if let Some(k) = list[at + 1..].iter().position(|r| r.id == pic.id) {
                    list.remove(at + 1 + k);
                }
            }
            list.truncate(h.refs[j]);
            check(
                list.iter().all(|pic| {
                    pic.planes[0].w == s.w
                        && pic.planes[0].p.len() == s.w * s.h
                        && pic.planes[0].depth == s.depth
                }),
                "AVC reference dimensions changed",
            )?;
        }
        Ok(Self { lists, header: h, implicit: h.kind == Kind::B && p.bipred == 2, direct8: s.direct8, poc })
    }
}

pub(super) struct Decoder {
    width: usize,
    sets: Vec<Sps>,
    pics: Vec<Pps>,
    dpb: Vec<Picture>,
    prev: Order,
    serial: u32,
}

pub(super) fn decode(cfg: &[u8], data: &[u8]) -> R<Yuv420> {
    Decoder::new(cfg)?.decode(data, true, false)?.ok_or("no AVC image".into())
}

impl Decoder {
    pub(super) fn new(cfg: &[u8]) -> R<Self> {
        let (width, sets, pics) = config(cfg)?;
        Ok(Self { width, sets, pics, dpb: vec![], prev: Order::default(), serial: 0 })
    }
    pub(super) fn decode(&mut self, mut rest: &[u8], export: bool, retain: bool) -> R<Option<Yuv420>> {
        let width = self.width;
        let mut frame: Option<Frame> = None;
        let mut count = 0;
        let mut active = None;
        let mut marking = None;
        while !rest.is_empty() {
            count += 1;
            check(count < 65536, "too many NAL units")?;
            let n = rest
                .get(..width)
                .ok_or("short NAL length")?
                .iter()
                .fold(0usize, |n, &x| n * 256 + x as usize);
            rest = &rest[width..];
            check(n > 0 && n <= rest.len(), "invalid AVC NAL length")?;
            let (nal, tail) = rest.split_at(n);
            rest = tail;
            check(nal[0] < 128, "invalid AVC NAL header")?;
            let ty = nal[0] & 31;
            if matches!(ty, 6 | 9..=12) {
                continue;
            }
            let d = rbsp(nal)?;
            let mut b = Bits::new(&d);
            match ty {
                7 | 8 => {
                    check(active.is_none(), "AVC parameter change within picture")?;
                    if ty == 7 {
                        let set = sps(&mut b)?;
                        self.sets.retain(|x| x.id != set.id);
                        self.sets.push(set);
                    } else {
                        let pic = pps(&mut b)?;
                        self.pics.retain(|x| x.id != pic.id);
                        self.pics.push(pic);
                    }
                    check(self.sets.len() + self.pics.len() <= 512, "too many AVC parameter sets")?;
                }
                1 | 5 => {
                    let first = b.ue()?;
                    let kind = match b.ue()? {
                        0 | 5 => Kind::P,
                        1 | 6 => Kind::B,
                        2 | 7 => Kind::I,
                        _ => return Err("unsupported AVC slice type".into()),
                    };
                    let id = b.ue()?;
                    let p = self.pics.iter().rev().find(|p| p.id == id).ok_or("missing AVC PPS")?;
                    let s = self.sets.iter().rev().find(|s| s.id == p.sps).ok_or("missing AVC SPS")?;
                    let reference = nal[0] & 96 != 0;
                    let idr = ty == 5;
                    check(!idr || reference && kind == Kind::I, "invalid IDR slice")?;
                    let h = Slice::read(&mut b, kind, nal[0], s, p)?;
                    let order = self.prev.next(s, &h, idr, reference);
                    let key = (id, idr, reference, h.num, order);
                    check(active.is_none_or(|k| k == key), "mixed AVC pictures")?;
                    active = Some(key);
                    if idr {
                        self.dpb.clear();
                    }
                    let pred = Prediction::new(&self.dpb, s, p, &h, order.poc)?;
                    let f = frame.get_or_insert_with(|| Frame::new(s));
                    check(f.next == first, "missing or out-of-order AVC slice")?;
                    f.slice(h.entropy(b, p)?, p, &pred)?;
                    if marking.is_none() {
                        marking = Some((h, s.max_refs, s.frame));
                    }
                }
                _ => return Err(crate::Error::Format(format!("unsupported AVC NAL type {ty}"))),
            }
        }
        let mut f = frame.ok_or("no AVC picture")?;
        check(f.next == f.mb.len(), "incomplete AVC picture")?;
        f.filter();
        let out = export.then(|| f.yuv());
        let (_, _, reference, num, order) = active.ok_or("no AVC slice")?;
        self.prev.frame = order.frame;
        if reference && retain {
            self.prev = order;
            let (h, limit, bits) = marking.ok_or("missing AVC reference marking")?;
            let mask = (1 << bits) - 1;
            let mut long = None;
            let mut num = num;
            for (op, x, y) in h.marking {
                match op {
                    1 | 3 => {
                        let target = num.wrapping_sub(x + 1) & mask;
                        if op == 3 {
                            self.dpb.retain(|pic| pic.long != Some(y));
                        }
                        let pos = self
                            .dpb
                            .iter()
                            .position(|pic| pic.long.is_none() && pic.num == target)
                            .ok_or("missing AVC short-term reference")?;
                        if op == 1 {
                            self.dpb.remove(pos);
                        } else {
                            self.dpb[pos].long = Some(y);
                        }
                    }
                    2 => self.dpb.retain(|pic| pic.long != Some(x)),
                    4 => self.dpb.retain(|pic| pic.long.is_none_or(|idx| idx < x)),
                    5 => {
                        self.dpb.clear();
                        num = 0;
                        self.prev = Order { top: order.top - order.poc, ..Order::default() };
                    }
                    _ => {
                        self.dpb.retain(|pic| pic.long != Some(x));
                        long = Some(x);
                    }
                }
            }
            if !h.adaptive && self.dpb.len() >= limit.max(1) {
                let (i, _) = self
                    .dpb
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.long.is_none())
                    .max_by_key(|(_, p)| num.wrapping_sub(p.num + 1) & mask)
                    .ok_or("AVC sliding window exhausted")?;
                self.dpb.remove(i);
            }
            check(self.dpb.len() < limit.max(1), "excess AVC references")?;
            self.serial += 1;
            for plane in &mut f.planes {
                plane.nz = vec![];
            }
            self.dpb.push(Picture {
                id: self.serial,
                num,
                long,
                poc: self.prev.poc,
                planes: f.planes,
                motion: f.motion,
            });
        }
        Ok(out)
    }
}
#[derive(Default, Clone, Copy)]
struct Mb {
    intra: bool,
    skip: bool,
    direct: bool,
    qp: [i32; 3],
    first: usize,
    filter: usize,
    offsets: [i32; 2],
    large: bool,
    eight: bool,
    chroma: usize,
    cbp: usize,
    dc: [bool; 3],
}
struct Frame {
    w: usize,
    h: usize,
    crop: [usize; 4],
    full: bool,
    matrix: usize,
    planes: [Plane; 3],
    next: usize,
    mb: Vec<Mb>,
    modes: Vec<u8>,
    motion: Vec<vectors::Motion>,
}
impl Frame {
    fn new(s: &Sps) -> Self {
        let (w, h) = (s.w, s.h);
        Self {
            w,
            h,
            crop: s.crop,
            full: s.full,
            matrix: s.matrix,
            planes: [
                Plane::new(w, h, s.depth),
                Plane::new(w / 2, h / 2, s.depth),
                Plane::new(w / 2, h / 2, s.depth),
            ],
            next: 0,
            mb: vec![Mb::default(); w * h / 256],
            motion: vec![],
            modes: vec![2; w * h / 16],
        }
    }
    fn slice(&mut self, mut e: Entropy, p: &Pps, pred: &Prediction) -> R<()> {
        let header = pred.header;
        let mut qp = header.qp;
        let depth = self.planes[0].depth;
        let offset = 6 * (depth as i32 - 8);
        let cq = |q: i32, off: i32| chroma_qp((q + off).clamp(-offset, 51));
        let mut run = None;
        let first = self.next;
        let stride = self.w / 16;
        let mut last_delta = false;
        loop {
            let i = self.next;
            check(i < self.mb.len(), "excess AVC macroblocks")?;
            let x = i % stride * 16;
            let y = i / stride * 16;
            let left = x > 0 && i > first;
            let top = i >= first + stride;
            let a = left.then(|| self.mb[i - 1]);
            let b = top.then(|| self.mb[i - stride]);
            let skip = if header.kind == Kind::I {
                false
            } else if e.cabac {
                let base = if header.kind == Kind::B { 24 } else { 11 };
                e.flag(base + a.is_some_and(|m| !m.skip) as usize + b.is_some_and(|m| !m.skip) as usize)? != 0
            } else {
                let n = match run {
                    Some(n) => n,
                    None => e.bits.ue()?,
                };
                check(n <= self.mb.len() - i, "invalid AVC skip run")?;
                run = n.checked_sub(1);
                n != 0
            };
            let (code, intra_base) = if skip {
                (0, 1)
            } else {
                match header.kind {
                    Kind::I => (e.kind(a, b)?, 0),
                    Kind::P => (e.p_kind()?, 5),
                    Kind::B => (e.b_kind(a, b)?, 23),
                }
            };
            let intra = code >= intra_base;
            let kind = code.saturating_sub(intra_base);
            check(kind <= 25, "invalid AVC macroblock")?;
            let mut mb = Mb {
                skip,
                intra,
                direct: header.kind == Kind::B && code == 0,
                large: kind != 0,
                ..Default::default()
            };
            let allow = if intra { false } else { self.inter(&mut e, pred, code, skip, first)? };
            let ctx = 399 + a.is_some_and(|m| m.eight) as usize + b.is_some_and(|m| m.eight) as usize;
            let l_pred = left && (!p.constrained || self.mb[i - 1].intra);
            let t_pred = top && (!p.constrained || self.mb[i - stride].intra);
            let tl_pred = x > 0 && i > first + stride && (!p.constrained || self.mb[i - stride - 1].intra);
            let tr_pred = x + 16 < self.w
                && i + 1 >= first + stride
                && (!p.constrained || self.mb[i + 1 - stride].intra);
            if skip {
                last_delta = false;
            } else if kind == 25 {
                check(!p.cabac, "CABAC I_PCM unsupported")?;
                while e.bits.pos % 8 != 0 {
                    check(e.bits.bit()? == 0, "PCM alignment")?
                }
                for (c, plane) in self.planes.iter_mut().enumerate() {
                    let n = if c == 0 { 16 } else { 8 };
                    let base = y * n / 16 * plane.w + x * n / 16;
                    for j in 0..n {
                        for k in 0..n {
                            plane.p[base + j * plane.w + k] = e.bits.read(depth)? as u16;
                            plane.nz[(base + j * plane.w + k) / plane.w / 4 * (plane.w / 4)
                                + (x * n / 16 + k) / 4] = 16;
                        }
                    }
                }
                mb.cbp = 47;
                mb.dc = [true; 3];
                last_delta = false;
            } else {
                if intra && kind == 0 {
                    mb.eight = p.eight && e.flag(ctx)? != 0;
                    let step = if mb.eight { 4 } else { 1 };
                    for k in (0..16).step_by(step) {
                        let (dx, dy) = xy(k);
                        let pos = (y + dy) / 4 * (self.w / 4) + (x + dx) / 4;
                        let pred = if dx == 0 && !l_pred || dy == 0 && !t_pred {
                            2
                        } else {
                            self.modes[pos - 1].min(self.modes[pos - self.w / 4]) as usize
                        };
                        let mode = if e.flag(68)? != 0 {
                            pred
                        } else {
                            let r = e.rem()?;
                            r + usize::from(r >= pred)
                        };
                        for j in k..k + step {
                            let (u, v) = xy(j);
                            self.modes[(y + v) / 4 * (self.w / 4) + (x + u) / 4] = mode as u8
                        }
                    }
                }
                if intra {
                    mb.chroma = e.chroma(a, b)?;
                }
                mb.cbp = if kind > 0 {
                    (kind - 1) / 12 * 15 + ((kind - 1) / 4 % 3) * 16
                } else {
                    if !intra && !e.cabac {
                        *vectors::INTER.get(e.bits.ue()?).ok_or("invalid inter CBP")?
                    } else {
                        e.pattern(a, b)?
                    }
                };
                if allow && p.eight && mb.cbp & 15 != 0 {
                    mb.eight = e.flag(ctx)? != 0;
                }
                if mb.cbp != 0 || mb.large {
                    let delta = e.delta(last_delta)?;
                    check((-26 - offset / 2..=25 + offset / 2).contains(&delta), "invalid AVC delta QP")?;
                    last_delta = delta != 0;
                    qp = (qp + delta + offset).rem_euclid(52 + offset) - offset
                } else {
                    last_delta = false
                }
                let mut dc = [[0i32; 16]; 3];
                if mb.large {
                    dc[0] = self.planes[0].block(
                        &mut e,
                        BlockContext { x, y, left, top, intra, category: 0, left_mb: a, top_mb: b },
                        0,
                    )?;
                    mb.dc[0] = dc[0].iter().any(|&v| v != 0);
                    hadamard(&mut dc[0], qp + offset, false);
                    self.planes[0].predict(
                        x,
                        y,
                        16,
                        (kind - 1) % 4,
                        PredictionNeighbors {
                            left: l_pred,
                            top: t_pred,
                            top_left: tl_pred,
                            top_right: false,
                        },
                        false,
                    )?;
                }
                for k in 0..16 {
                    let (dx, dy) = xy(k);
                    let (u, v) = (x + dx, y + dy);
                    let l = left || dx > 0;
                    let t = top || dy > 0;
                    let mode = self.modes[v / 4 * (self.w / 4) + u / 4] as usize;
                    let plane = &mut self.planes[0];
                    let coded = mb.cbp & (1 << (k / 4)) != 0;
                    if intra && !mb.large && (!mb.eight || k % 4 == 0) {
                        let n = if mb.eight { 8 } else { 4 };
                        let l = l_pred || dx > 0;
                        let t = t_pred || dy > 0;
                        let tl = if dx == 0 && dy == 0 { tl_pred } else { l && t };
                        let tr = if dy == 0 {
                            if dx + n == 16 {
                                tr_pred
                            } else {
                                t
                            }
                        } else {
                            dx + n < 16 && !matches!(k, 3 | 11)
                        };
                        plane.predict(
                            u,
                            v,
                            n,
                            mode,
                            PredictionNeighbors { left: l, top: t, top_left: tl, top_right: tr },
                            mb.eight,
                        )?;
                    }
                    if mb.eight && e.cabac {
                        if k % 4 == 0 && coded {
                            let coeff = e.residual(5, 0, 0)?;
                            plane.add8(u, v, &coeff, qp + offset);
                            let q = v / 4 * (plane.w / 4) + u / 4;
                            for d in [0, 1, plane.w / 4, plane.w / 4 + 1] {
                                plane.nz[q + d] = 1
                            }
                        }
                        continue;
                    }
                    let mut coeff = if coded {
                        plane.block(
                            &mut e,
                            BlockContext {
                                x: u,
                                y: v,
                                left: l,
                                top: t,
                                intra,
                                category: if mb.large { 1 } else { 2 },
                                left_mb: a,
                                top_mb: b,
                            },
                            0,
                        )?
                    } else {
                        [0; 16]
                    };
                    if mb.eight {
                        plane.cache[k % 4] = coeff;
                        if k % 4 == 3 && coded {
                            let mut all = [0; 64];
                            for (j, coefficient) in all[..64].iter_mut().enumerate() {
                                *coefficient = plane.cache[j % 4][j / 4]
                            }
                            plane.add8(u - 4, v - 4, &all, qp + offset)
                        }
                    } else {
                        if mb.large {
                            coeff[0] = dc[0][dy + dx / 4]
                        }
                        plane.add(u, v, coeff, qp + offset, mb.large);
                    }
                }
                let cq = p.chroma.map(|off| cq(qp, off) + offset);
                if mb.cbp >= 16 {
                    for c in 1..3 {
                        dc[c] = self.planes[c].block(
                            &mut e,
                            BlockContext {
                                x: x / 2,
                                y: y / 2,
                                left,
                                top,
                                intra,
                                category: 3,
                                left_mb: a,
                                top_mb: b,
                            },
                            c,
                        )?;
                        mb.dc[c] = dc[c].iter().any(|&v| v != 0);
                        hadamard(&mut dc[c], cq[c - 1], true);
                    }
                }
                for c in 1..3 {
                    let plane = &mut self.planes[c];
                    if intra {
                        plane.predict(
                            x / 2,
                            y / 2,
                            8,
                            [2, 1, 0, 3][mb.chroma],
                            PredictionNeighbors {
                                left: l_pred,
                                top: t_pred,
                                top_left: tl_pred,
                                top_right: false,
                            },
                            false,
                        )?;
                    }
                    // 4:2:0 chroma uses a 2×2 DC block in the shared 16-slot buffer.
                    for (j, &dc_value) in dc[c][..4].iter().enumerate() {
                        let u = x / 2 + j % 2 * 4;
                        let v = y / 2 + j / 2 * 4;
                        let mut coeff = if mb.cbp >= 32 {
                            plane.block(
                                &mut e,
                                BlockContext {
                                    x: u,
                                    y: v,
                                    left: left || j % 2 > 0,
                                    top: top || j >= 2,
                                    intra,
                                    category: 4,
                                    left_mb: a,
                                    top_mb: b,
                                },
                                c,
                            )?
                        } else {
                            [0; 16]
                        };
                        coeff[0] = dc_value;
                        plane.add(u, v, coeff, cq[c - 1], true);
                    }
                }
            }
            mb.first = first;
            mb.filter = header.filter;
            mb.offsets = header.offsets;
            let q = if kind == 25 { 0 } else { qp };
            mb.qp = [q, cq(q, p.chroma[0]), cq(q, p.chroma[1])];
            self.mb[i] = mb;
            self.next += 1;
            if !run.is_some_and(|n| n > 0) && e.done()? {
                break;
            }
        }
        Ok(())
    }
    fn filter(&mut self) {
        let stride = self.w / 16;
        for (i, m) in self.mb.iter().enumerate() {
            if m.filter == 1 {
                continue;
            }
            let (x, y) = (i % stride * 16, i / stride * 16);
            // Inner edges of an uncoded block with uniform motion have strength 0.
            let flat = !m.intra && m.cbp & 15 == 0 && vectors::uniform(&self.motion[i]);
            for vertical in [true, false] {
                let prev = if vertical { 1 } else { stride };
                for edge in (0..if flat { 1 } else { 16 }).step_by(if m.eight { 8 } else { 4 }) {
                    if edge == 0 && (if vertical { x } else { y }) == 0 {
                        continue;
                    }
                    let other = if edge == 0 { i - prev } else { i };
                    let a = &self.mb[other];
                    if m.filter == 2 && m.first != a.first {
                        continue;
                    }
                    let strengths = if m.intra || a.intra {
                        [if edge == 0 { 4 } else { 3 }; 4]
                    } else {
                        std::array::from_fn(|j| {
                            let (u, v) = if vertical { (edge / 4, j) } else { (j, edge / 4) };
                            let k = v * 4 + u;
                            let l = if vertical { v * 4 + (u + 3) % 4 } else { ((v + 3) % 4) * 4 + u };
                            let nz = |idx: usize, t: usize| {
                                let pos =
                                    (idx / stride * 4 + t / 4) * (stride * 4) + idx % stride * 4 + t % 4;
                                // CAVLC splits an 8x8 into four coefficient lists.
                                // Boundary strength uses the whole transformed block.
                                if self.mb[idx].eight {
                                    self.mb[idx].cbp & (1 << (t / 8 * 2 + t % 4 / 2)) != 0
                                } else {
                                    self.planes[0].nz[pos] != 0
                                }
                            };
                            if nz(i, k) || nz(other, l) {
                                2
                            } else {
                                vectors::different(&self.motion[i], k, &self.motion[other], l) as usize
                            }
                        })
                    };
                    if strengths == [0; 4] {
                        continue;
                    }
                    for (c, plane) in self.planes.iter_mut().enumerate() {
                        let scale = if c == 0 { 1 } else { 2 };
                        if edge % (scale * 4) != 0 {
                            continue;
                        }
                        let (step, along) = if vertical { (1, plane.w) } else { (plane.w, 1) };
                        let base = y / scale * plane.w + x / scale + edge / scale * step;
                        plane.edge(
                            EdgeSpan { base, stride: step, along, length: 16 / scale },
                            strengths,
                            (m.qp[c] + a.qp[c] + 1) >> 1,
                            m.offsets,
                        );
                    }
                }
            }
        }
    }
    fn yuv(&self) -> Yuv420 {
        let [l, r, t, b] = self.crop;
        let width = self.w - l - r;
        let height = self.h - t - b;
        let planes = std::array::from_fn(|c| {
            let p = &self.planes[c];
            let scale = self.w / p.w;
            let shift = p.depth - 8;
            let round = (1u16 << shift) >> 1;
            let mut out = Vec::with_capacity(width / scale * (height / scale));
            for y in 0..height / scale {
                let start = (y + t / scale) * p.w + l / scale;
                out.extend(
                    p.p[start..start + width / scale].iter().map(|&v| ((v + round) >> shift).min(255) as u8),
                );
            }
            out
        });
        Yuv420 { width, height, planes, full_range: self.full, matrix_coefficients: self.matrix }
    }
}
impl Yuv420 {
    pub(crate) fn rgb(&self) -> Img {
        let (w, h) = (self.width, self.height);
        let mut img = Img::new(w, h, [0; 3]);
        let coeff = match (self.full_range, self.matrix_coefficients) {
            (false, 1) => [298, 459, 55, 136, 541],
            (true, 1) => [256, 403, 48, 120, 475],
            (false, _) => [298, 409, 100, 208, 516],
            (true, _) => [256, 359, 88, 183, 454],
        };
        let [a, rv, gu, gv, bu] = coeff;
        for y in 0..h {
            for x in 0..w {
                let pos = y * w + x;
                let uv = y / 2 * (w / 2) + x / 2;
                let yy = (self.planes[0][pos] as i32 - if self.full_range { 0 } else { 16 }) * a + 128;
                let u = self.planes[1][uv] as i32 - 128;
                let v = self.planes[2][uv] as i32 - 128;
                img.set(
                    x as i64,
                    y as i64,
                    [yy + rv * v, yy - gu * u - gv * v, yy + bu * u].map(|z| (z >> 8).clamp(0, 255) as u8),
                );
            }
        }
        img
    }
}
fn xy(k: usize) -> (usize, usize) {
    ((k & 1) * 4 + (k & 4) * 2, (k & 2) * 2 + (k & 8))
}
