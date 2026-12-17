//! Progressive 8-bit 4:2:0 IDR access units, including intra deblocking.
use super::{check, u16at, Img, Yuv420, R};
#[path = "entropy.rs"]
mod entropy;
#[path = "pixels.rs"]
mod pixels;
#[path = "tables.rs"]
mod tables;
#[path = "vectors.rs"]
mod vectors;
use entropy::*;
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
    delta: bool,
    full: bool,
    matrix: usize,
}
fn sps(b: &mut Bits) -> R<Sps> {
    let profile = b.read(8)?;
    b.read(16)?;
    let id = b.ue()?;
    match profile {
        66 | 77 | 88 => (),
        100 | 110 | 122 | 244 => check(
            b.ue()? == 1 && b.ue()? == 0 && b.ue()? == 0 && b.read(2)? == 0,
            "unsupported AVC chroma, bit depth, bypass or scaling lists",
        )?,
        _ => return Err(crate::Error::Format(format!("unsupported AVC profile {profile}"))),
    }
    let frame = b.ue()? + 4;
    let mut delta = false;
    let poc = match b.ue()? {
        0 => b.ue()? + 4,
        1 => {
            delta = b.bit()? == 0;
            b.se()?;
            b.se()?;
            let n = b.ue()?;
            check(n <= 255, "invalid POC cycle")?;
            for _ in 0..n {
                b.se()?;
            }
            0
        }
        2 => 0,
        _ => return Err("invalid POC".into()),
    };
    check(frame <= 16 && poc <= 16, "invalid AVC frame syntax")?;
    b.ue()?;
    b.bit()?;
    let w = (b.ue()? + 1) * 16;
    let h = (b.ue()? + 1) * 16;
    check(w <= 16384 && h <= 16384 && w * h <= 36_000_000, "excessive AVC dimensions")?;
    check(b.bit()? == 1, "interlaced AVC unsupported")?;
    b.bit()?;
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
    Ok(Sps { id, w, h, crop, frame, poc, delta, full, matrix })
}
struct Pps {
    id: usize,
    sps: usize,
    cabac: bool,
    refs: usize,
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
    let refs = b.ue()? + 1;
    b.ue()?;
    let weighted = b.bit()? != 0;
    b.read(2)?;
    let qp = 26 + b.se()?;
    b.se()?;
    let mut chroma = [b.se()?; 2];
    let deblock = b.bit()? != 0;
    b.bit()?;
    let redundant = b.bit()? != 0;
    let mut eight = false;
    if b.more() {
        eight = b.bit()? != 0;
        check(b.bit()? == 0, "custom AVC scaling lists unsupported")?;
        chroma[1] = b.se()?;
    }
    Ok(Pps { id, sps, cabac, refs, weighted, bottom, qp, chroma, deblock, redundant, eight })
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
pub(crate) fn decode(cfg: &[u8], data: &[u8]) -> R<Yuv420> {
    let (width, mut sets, mut pics) = config(cfg)?;
    let mut rest = data;
    let mut frame: Option<Frame> = None;
    let mut count = 0;
    let mut active = None;
    while !rest.is_empty() {
        count += 1;
        check(count < 65536, "too many NAL units")?;
        let n =
            rest.get(..width).ok_or("short NAL length")?.iter().fold(0usize, |n, &x| n * 256 + x as usize);
        rest = &rest[width..];
        check(n > 0 && n <= rest.len(), "invalid AVC NAL length")?;
        let (nal, tail) = rest.split_at(n);
        rest = tail;
        check(nal[0] < 128, "invalid AVC NAL header")?;
        let ty = nal[0] & 31;
        if ty == 5 {
            check(nal[0] & 0x60 != 0, "invalid IDR reference indicator")?
        }
        if matches!(ty, 6 | 9..=12) {
            continue;
        }
        let d = rbsp(nal)?;
        let mut b = Bits::new(&d);
        match ty {
            7 | 8 => {
                check(sets.len() + pics.len() < 512, "too many AVC parameter sets")?;
                if ty == 7 {
                    sets.push(sps(&mut b)?)
                } else {
                    pics.push(pps(&mut b)?)
                }
            }
            5 => {
                let first = b.ue()?;
                check(matches!(b.ue()?, 2 | 7), "non-intra IDR")?;
                let id = b.ue()?;
                let p = pics.iter().rev().find(|p| p.id == id).ok_or("missing AVC PPS")?;
                let s = sets.iter().rev().find(|s| s.id == p.sps).ok_or("missing AVC SPS")?;
                let key = (sets.len(), pics.len(), id);
                check(active.is_none_or(|a| a == key), "parameter changes within frame")?;
                active = Some(key);
                b.read(s.frame)?;
                b.ue()?;
                if s.poc > 0 {
                    b.read(s.poc)?;
                    if p.bottom {
                        b.se()?;
                    }
                }
                if s.delta {
                    b.se()?;
                    if p.bottom {
                        b.se()?;
                    }
                }
                if p.redundant {
                    check(b.ue()? == 0, "redundant picture")?
                }
                b.read(2)?;
                let qp = p.qp + b.se()?;
                check((0..=51).contains(&qp), "invalid AVC QP")?;
                let filter = if p.deblock { b.ue()? } else { 0 };
                check(filter <= 2, "invalid deblocking mode")?;
                let mut offsets = [0; 2];
                if p.deblock && filter != 1 {
                    for v in &mut offsets {
                        *v = 2 * b.se()?;
                        check(v.abs() <= 12, "invalid deblocking offset")?
                    }
                }
                let f = frame.get_or_insert_with(|| Frame::new(s));
                check(f.next == first, "missing or out-of-order AVC slice")?;
                f.slice(b, p, qp, filter, offsets)?;
            }
            _ => return Err(crate::Error::Format(format!("unsupported AVC NAL type {ty}, need IDR"))),
        }
    }
    let mut f = frame.ok_or("no AVC IDR picture")?;
    check(f.next == f.w * f.h / 256, "incomplete IDR picture")?;
    f.filter();
    Ok(f.into_yuv())
}
#[derive(Default, Clone, Copy)]
struct Mb {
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
    modes: Vec<usize>,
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
            planes: [Plane::new(w, h), Plane::new(w / 2, h / 2), Plane::new(w / 2, h / 2)],
            next: 0,
            mb: vec![Mb::default(); w * h / 256],
            modes: vec![2; w * h / 16],
        }
    }
    fn slice(&mut self, b: Bits, p: &Pps, mut qp: i32, filter: usize, offsets: [i32; 2]) -> R<()> {
        let mut e = Entropy::new(b, p.cabac, qp)?;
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
            let kind = e.kind(a, b)?;
            check(kind <= 25, "invalid intra macroblock")?;
            let mut mb = Mb { large: kind != 0, ..Default::default() };
            if kind == 25 {
                check(!p.cabac, "CABAC I_PCM unsupported")?;
                while e.bits.pos % 8 != 0 {
                    check(e.bits.bit()? == 0, "PCM alignment")?
                }
                for (c, plane) in self.planes.iter_mut().enumerate() {
                    let n = if c == 0 { 16 } else { 8 };
                    let base = y * n / 16 * plane.w + x * n / 16;
                    for j in 0..n {
                        for k in 0..n {
                            plane.p[base + j * plane.w + k] = e.bits.read(8)? as u8;
                            plane.nz[(base + j * plane.w + k) / plane.w / 4 * (plane.w / 4)
                                + (x * n / 16 + k) / 4] = 16;
                        }
                    }
                }
                last_delta = false;
            } else {
                if kind == 0 {
                    mb.eight = p.eight
                        && e.flag(
                            399 + a.is_some_and(|m| m.eight) as usize + b.is_some_and(|m| m.eight) as usize,
                        )? != 0;
                    let step = if mb.eight { 4 } else { 1 };
                    for k in (0..16).step_by(step) {
                        let (dx, dy) = xy(k);
                        let pos = (y + dy) / 4 * (self.w / 4) + (x + dx) / 4;
                        let pred = if dx == 0 && !left || dy == 0 && !top {
                            2
                        } else {
                            self.modes[pos - 1].min(self.modes[pos - self.w / 4])
                        };
                        let mode = if e.flag(68)? != 0 {
                            pred
                        } else {
                            let r = e.rem()?;
                            r + usize::from(r >= pred)
                        };
                        for j in k..k + step {
                            let (u, v) = xy(j);
                            self.modes[(y + v) / 4 * (self.w / 4) + (x + u) / 4] = mode
                        }
                    }
                }
                mb.chroma = e.chroma(a, b)?;
                mb.cbp = if kind > 0 {
                    (kind - 1) / 12 * 15 + ((kind - 1) / 4 % 3) * 16
                } else {
                    e.pattern(a, b)?
                };
                if mb.cbp != 0 || mb.large {
                    let delta = e.delta(last_delta)?;
                    check((-26..=25).contains(&delta), "invalid AVC delta QP")?;
                    last_delta = delta != 0;
                    qp = (qp + delta + 52) % 52
                } else {
                    last_delta = false
                }
                let mut dc = [[0i32; 16]; 3];
                if mb.large {
                    dc[0] = self.planes[0].block(
                        &mut e,
                        BlockContext { x, y, left, top, category: 0, left_mb: a, top_mb: b },
                        0,
                    )?;
                    mb.dc[0] = dc[0].iter().any(|&v| v != 0);
                    hadamard(&mut dc[0], qp, false);
                    self.planes[0].predict(
                        x,
                        y,
                        16,
                        (kind - 1) % 4,
                        PredictionNeighbors {
                            left,
                            top,
                            top_left: i > first + stride && x > 0,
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
                    let mode = self.modes[v / 4 * (self.w / 4) + u / 4];
                    let plane = &mut self.planes[0];
                    let coded = mb.cbp & (1 << (k / 4)) != 0;
                    if !mb.large && (!mb.eight || k % 4 == 0) {
                        let n = if mb.eight { 8 } else { 4 };
                        let tl = if dx == 0 && dy == 0 { x > 0 && i > first + stride } else { l && t };
                        let tr =
                            if dy == 0 { t && u + n < self.w } else { dx + n < 16 && !matches!(k, 3 | 11) };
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
                            plane.add8(u, v, &coeff, qp);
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
                            plane.add8(u - 4, v - 4, &all, qp)
                        }
                    } else {
                        if mb.large {
                            coeff[0] = dc[0][dy + dx / 4]
                        }
                        plane.add(u, v, coeff, qp, mb.large);
                    }
                }
                let cq = p.chroma.map(|off| chroma_qp((qp + off).clamp(0, 51)));
                if mb.cbp >= 16 {
                    for c in 1..3 {
                        dc[c] = self.planes[c].block(
                            &mut e,
                            BlockContext {
                                x: x / 2,
                                y: y / 2,
                                left,
                                top,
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
                    plane.predict(
                        x / 2,
                        y / 2,
                        8,
                        [2, 1, 0, 3][mb.chroma],
                        PredictionNeighbors {
                            left,
                            top,
                            top_left: i > first + stride && x > 0,
                            top_right: false,
                        },
                        false,
                    )?;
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
            mb.filter = filter;
            mb.offsets = offsets;
            let q = if kind == 25 { 0 } else { qp };
            mb.qp = [q, chroma_qp((q + p.chroma[0]).clamp(0, 51)), chroma_qp((q + p.chroma[1]).clamp(0, 51))];
            self.mb[i] = mb;
            self.next += 1;
            if e.done()? {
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
            for (c, plane) in self.planes.iter_mut().enumerate() {
                let n = if c == 0 { 16 } else { 8 };
                let x = i % stride * n;
                let y = i / stride * n;
                for vertical in [true, false] {
                    let (step, along, prev) = if vertical { (1, plane.w, 1) } else { (plane.w, 1, stride) };
                    for edge in (0..n).step_by(if m.eight && c == 0 { 8 } else { 4 }) {
                        let mut q = m.qp[c];
                        if edge == 0 {
                            if (if vertical { x } else { y }) == 0 {
                                continue;
                            }
                            let a = &self.mb[i - prev];
                            if m.filter == 2 && m.first != a.first {
                                continue;
                            }
                            q = (q + a.qp[c] + 1) / 2;
                        }
                        plane.edge(
                            EdgeSpan { base: y * plane.w + x + edge * step, stride: step, along, length: n },
                            edge == 0,
                            q,
                            m.offsets,
                        )
                    }
                }
            }
        }
    }
    fn into_yuv(self) -> Yuv420 {
        let [l, r, t, b] = self.crop;
        let width = self.w - l - r;
        let height = self.h - t - b;
        let planes = self.planes.map(|mut p| {
            let scale = self.w / p.w;
            if self.crop != [0; 4] {
                let w = width / scale;
                let h = height / scale;
                for y in 0..h {
                    let start = (y + t / scale) * p.w + l / scale;
                    p.p.copy_within(start..start + w, y * w)
                }
                p.p.truncate(w * h);
            }
            p.p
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
