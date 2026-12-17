//! P-slice syntax only. Keep two rows of neighbours for prediction and
//! residual contexts. No reference pixels, inverse transforms or deblocking.
use super::super::PictureMotion;
use super::*;

pub(in crate::video) fn probe(cfg: &[u8], mut data: &[u8]) -> R<Option<PictureMotion>> {
    let (width, sets, pics) = config(cfg)?;
    let mut frame: Option<Field> = None;
    let mut key = None;
    let mut is_b = false;
    while !data.is_empty() {
        let len =
            data.get(..width).ok_or("short NAL length")?.iter().fold(0usize, |n, &v| n * 256 + v as usize);
        data = &data[width..];
        check(len > 0 && len <= data.len(), "invalid AVC NAL length")?;
        let (nal, tail) = data.split_at(len);
        data = tail;
        check(nal[0] < 128, "invalid NAL header")?;
        match nal[0] & 31 {
            6 | 9..=12 => continue,
            1 => (),
            _ => return Err("expected non-IDR AVC slice with fixed parameter sets".into()),
        }
        let bytes = rbsp(nal)?;
        let mut b = Bits::new(&bytes);
        let first = b.ue()?;
        let ty = b.ue()?;
        if matches!(ty, 1 | 6) && frame.is_none() {
            is_b = true;
            continue;
        }
        check(!is_b && matches!(ty, 0 | 5), "expected P picture")?;
        let id = b.ue()?;
        let p = pics.iter().rev().find(|p| p.id == id).ok_or("missing PPS")?;
        let s = sets.iter().rev().find(|s| s.id == p.sps).ok_or("missing SPS")?;
        let num = b.read(s.frame)?;
        let poc = b.read(s.poc)?;
        if s.poc > 0 && p.bottom {
            b.se()?;
        }
        if s.delta {
            b.se()?;
            if p.bottom {
                b.se()?;
            }
        }
        let k = (id, num, poc);
        check(key.is_none_or(|old| old == k), "mixed P pictures")?;
        key = Some(k);
        if p.redundant {
            check(b.ue()? == 0, "redundant slice")?;
        }
        let refs = if b.bit()? != 0 { b.ue()? + 1 } else { p.refs };
        check(refs <= 32, "invalid reference count")?;
        if b.bit()? != 0 {
            for i in 0..=refs {
                let op = b.ue()?;
                if op == 3 {
                    break;
                }
                check(i < refs && op < 3, "invalid list modification")?;
                b.ue()?;
            }
        }
        if p.weighted {
            check(b.ue()? <= 7 && b.ue()? <= 7, "invalid weight denominator")?;
            for _ in 0..refs {
                for n in [2, 4] {
                    if b.bit()? != 0 {
                        for _ in 0..n {
                            b.se()?;
                        }
                    }
                }
            }
        }
        if nal[0] & 96 != 0 && b.bit()? != 0 {
            for i in 0..=66 {
                let op = b.ue()?;
                if op == 0 {
                    break;
                }
                check(i < 66 && op <= 6, "invalid memory management operation")?;
                if op != 5 {
                    b.ue()?;
                }
                if op == 3 {
                    b.ue()?;
                }
            }
        }
        let init = if p.cabac { b.ue()? } else { 0 };
        let qp = p.qp + b.se()?;
        check(init < 3 && (0..=51).contains(&qp), "invalid P slice initialization")?;
        if p.deblock {
            let f = b.ue()?;
            check(f <= 2, "invalid filter")?;
            if f != 1 {
                b.se()?;
                b.se()?;
            }
        }
        let f = frame.get_or_insert_with(|| Field::new(s));
        check(f.next == first, "missing or out-of-order P slice")?;
        f.slice(Entropy::init(b, p.cabac, qp, &tables::P_INIT[init])?, refs, p.eight)?;
    }
    if is_b {
        return Ok(None);
    }
    let f = frame.ok_or("no P slice")?;
    check(f.next == f.total, "incomplete P picture")?;
    Ok(Some(f.stats))
}

// Reference tags distinguish unavailable (0), intra (1), and list index + 2.
#[derive(Clone, Copy, Default)]
struct Cell {
    tag: u8,
    mv: [i16; 2],
    diff: [u8; 2],
}
#[derive(Clone, Copy, Default)]
struct Block {
    mb: Mb,
    skip: bool,
    cells: [Cell; 16],
    nz: [u8; 24],
}
struct Field {
    stride: usize,
    total: usize,
    next: usize,
    row: Vec<Block>,
    stats: PictureMotion,
    crop: [usize; 4],
}
impl Field {
    fn new(s: &Sps) -> Self {
        Self {
            stride: s.w / 16,
            total: s.w * s.h / 256,
            next: 0,
            row: vec![Block::default(); s.w / 8],
            stats: PictureMotion::default(),
            crop: [s.crop[0], s.w - s.crop[1], s.crop[2], s.h - s.crop[3]],
        }
    }
    fn slice(&mut self, mut e: Entropy, refs: usize, eight: bool) -> R<()> {
        let first = self.next;
        let w = self.stride;
        let mut last = false;
        let mut run = None;
        loop {
            let i = self.next;
            check(i < self.total, "excess P macroblocks")?;
            let x = i % w;
            let at = |j: usize| &self.row[j % (2 * w)];
            let a = (x > 0 && i > first).then(|| at(i - 1));
            let b = (i >= first + w).then(|| at(i - w));
            let skip = if e.cabac {
                e.flag(11 + a.is_some_and(|m| !m.skip) as usize + b.is_some_and(|m| !m.skip) as usize)? != 0
            } else {
                let n = match run {
                    Some(n) => n,
                    None => e.bits.ue()?,
                };
                check(n <= self.total - i, "excess P skip run")?;
                run = n.checked_sub(1);
                n > 0
            };
            let mut block = Block { skip, ..Default::default() };
            let kind = if skip { 0 } else { e.p_kind()? };
            check(kind < 30, "invalid or PCM P macroblock")?;
            let mut allow = eight;
            if kind < 5 {
                // Local 4x4 lattice with one column on either side and one row above.
                let mut grid = [Cell::default(); 30];
                if let Some(l) = a {
                    for j in 0..4 {
                        grid[6 + j * 6] = l.cells[j * 4 + 3];
                    }
                }
                if let Some(t) = b {
                    grid[1..5].copy_from_slice(&t.cells[12..]);
                }
                if x > 0 && i > first + w {
                    grid[0] = at(i - w - 1).cells[15];
                }
                if x + 1 < w && i + 1 >= first + w {
                    grid[5] = at(i + 1 - w).cells[12];
                }
                allow &= predict(&mut e, &mut grid, kind, refs, skip)?;
                for j in 0..4 {
                    block.cells[4 * j..4 * j + 4].copy_from_slice(&grid[7 + 6 * j..11 + 6 * j]);
                }
            } else {
                block.cells.fill(Cell { tag: 1, ..Default::default() });
            }
            last = if skip { false } else { block.residual(&mut e, kind, allow, a, b, last)? };
            self.row[i % (2 * w)] = block;
            self.record(&block, x * 16, i / w * 16);
            self.next += 1;
            if !run.is_some_and(|r| r > 0) && e.done()? {
                break;
            }
        }
        Ok(())
    }
    fn record(&mut self, b: &Block, x: usize, y: usize) {
        let [l, r, t, d] = self.crop;
        for (i, c) in b.cells.iter().enumerate() {
            let u = x + i % 4 * 4;
            let v = y + i / 4 * 4;
            let area = (r.min(u + 4).saturating_sub(l.max(u)) * d.min(v + 4).saturating_sub(t.max(v))) as u32;
            if c.tag == 1 {
                self.stats.intra_pixels += area;
                continue;
            }
            self.stats.inter_pixels += area;
            if b.skip {
                self.stats.skip_pixels += area;
            }
            let [dx, dy] = c.mv.map(f64::from);
            self.stats.displacement_sum += (dx * dx + dy * dy).sqrt() * 0.25 * f64::from(area);
        }
    }
}
impl Entropy<'_> {
    fn p_kind(&mut self) -> R<usize> {
        if !self.cabac {
            return self.bits.ue();
        }
        if self.flag(14)? == 0 {
            return Ok(if self.flag(15)? == 0 { 3 * self.flag(16)? } else { 2 - self.flag(17)? });
        }
        if self.flag(17)? == 0 {
            return Ok(5);
        }
        check(!self.done()?, "unsupported P PCM")?;
        let mut k = 6 + 12 * self.flag(18)?;
        if self.flag(19)? != 0 {
            k += 4 + 4 * self.flag(19)?;
        }
        Ok(k + 2 * self.flag(20)? + self.flag(20)?)
    }
    fn reference(&mut self, n: usize, a: Cell, b: Cell) -> R<u8> {
        let r = if n == 1 {
            0
        } else if !self.cabac {
            if n == 2 {
                1 - self.bits.bit()?
            } else {
                self.bits.ue()?
            }
        } else {
            let mut ctx = (a.tag > 2) as usize + 2 * (b.tag > 2) as usize;
            let mut r = 0;
            while self.flag(54 + ctx)? != 0 {
                r += 1;
                check(r < n, "invalid reference")?;
                ctx = 4 + (r > 1) as usize;
            }
            r
        };
        check(r < n, "invalid reference")?;
        Ok(r as u8 + 2)
    }
    fn difference(&mut self, j: usize, a: Cell, b: Cell) -> R<i32> {
        if !self.cabac {
            return self.bits.se();
        }
        let ctx = 40 + j * 7;
        let sum = a.diff[j] + b.diff[j];
        if self.flag(ctx + (sum >= 3) as usize + (sum > 32) as usize)? == 0 {
            return Ok(0);
        }
        let mut v = 1;
        while v < 9 && self.flag(ctx + 2 + v.min(4))? != 0 {
            v += 1;
        }
        if v == 9 {
            let mut k = 3;
            while self.bypass()? != 0 {
                v += 1 << k;
                k += 1;
                check(k <= 16, "invalid MVD")?;
            }
            for bit in (0..k).rev() {
                v += self.bypass()? << bit;
            }
        }
        Ok(if self.bypass()? != 0 { -(v as i32) } else { v as i32 })
    }
}

fn predict(e: &mut Entropy, g: &mut [Cell; 30], kind: usize, refs: usize, skip: bool) -> R<bool> {
    let (w, h) = match kind {
        0 => (4, 4),
        1 => (4, 2),
        2 => (2, 4),
        _ => (2, 2),
    };
    let count = 16 / (w * h);
    let mut parts = [(w, h); 4];
    if kind >= 3 {
        for part in &mut parts {
            let code = if !e.cabac {
                e.bits.ue()?
            } else if e.flag(21)? != 0 {
                0
            } else if e.flag(22)? == 0 {
                1
            } else {
                3 - e.flag(23)?
            };
            *part = match code {
                0 => (2, 2),
                1 => (2, 1),
                2 => (1, 2),
                3 => (1, 1),
                _ => return Err("invalid subpartition".into()),
            };
        }
    }
    let base = |i: usize| 7 + i % (4 / w) * w + i / (4 / w) * h * 6;
    // ref_idx precedes all MVD syntax. Keep pending references out of
    // the predictor until their corresponding partition is available.
    let mut tags = [2; 4];
    if !skip && kind != 4 && refs > 1 {
        for i in 0..count {
            let k = base(i);
            let mut a = g[k - 1];
            let mut b = g[k - 6];
            if i % (4 / w) > 0 {
                a.tag = tags[i - 1];
            }
            if i >= 4 / w {
                b.tag = tags[i - 4 / w];
            }
            tags[i] = e.reference(refs, a, b)?;
        }
    }
    for i in 0..count {
        let (pw, ph) = parts[i];
        let tag = tags[i];
        for y in (0..h).step_by(ph) {
            for x in (0..w).step_by(pw) {
                let k = base(i) + x + 6 * y;
                let a = g[k - 1];
                let b = g[k - 6];
                let mut c = g[k - 6 + pw];
                if c.tag == 0 {
                    c = g[k - 7];
                }
                let zero = |n: Cell| n.tag == 0 || n.tag == 2 && n.mv == [0; 2];
                let mut cell = Cell { tag, ..Default::default() };
                if !(skip && (zero(a) || zero(b))) {
                    let preferred = match (kind, i) {
                        (1, 0) => b,
                        (1, 1) | (2, 0) => a,
                        (2, 1) => c,
                        _ => Cell::default(),
                    };
                    let matches = [a, b, c].map(|n| n.tag == tag);
                    for j in 0..2 {
                        let p = if preferred.tag == tag {
                            preferred.mv[j]
                        } else if b.tag == 0 && c.tag == 0 {
                            a.mv[j]
                        } else {
                            match matches {
                                [true, false, false] => a.mv[j],
                                [false, true, false] => b.mv[j],
                                [false, false, true] => c.mv[j],
                                _ => c.mv[j].clamp(a.mv[j].min(b.mv[j]), a.mv[j].max(b.mv[j])),
                            }
                        };
                        let delta = if skip { 0 } else { e.difference(j, a, b)? };
                        check(delta.unsigned_abs() <= 65535, "invalid motion difference")?;
                        cell.mv[j] = p.wrapping_add(delta as i16);
                        cell.diff[j] = delta.unsigned_abs().min(33) as u8;
                    }
                }
                for row in 0..ph {
                    g[k + row * 6..k + row * 6 + pw].fill(cell);
                }
            }
        }
    }
    Ok(parts.iter().all(|&(x, y)| x >= 2 && y >= 2))
}
impl Block {
    fn residual(
        &mut self,
        e: &mut Entropy,
        kind: usize,
        allow: bool,
        a: Option<&Block>,
        b: Option<&Block>,
        last: bool,
    ) -> R<bool> {
        const INTER: [usize; 48] = [
            0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34, 36,
            40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
        ];
        let intra = kind >= 5;
        let l = a.map(|m| m.mb);
        let t = b.map(|m| m.mb);
        let ctx = 399 + l.is_some_and(|m| m.eight) as usize + t.is_some_and(|m| m.eight) as usize;
        self.mb.large = kind > 5;
        if kind == 5 {
            self.mb.eight = allow && e.flag(ctx)? != 0;
            for _ in 0..if self.mb.eight { 4 } else { 16 } {
                if e.flag(68)? == 0 {
                    e.rem()?;
                }
            }
        }
        if intra {
            self.mb.chroma = e.chroma(l, t)?;
        }
        let cbp = if kind > 5 {
            (kind - 6) / 12 * 15 + ((kind - 6) / 4 % 3) * 16
        } else if !intra && !e.cabac {
            *INTER.get(e.bits.ue()?).ok_or("invalid inter CBP")?
        } else {
            e.pattern(l, t)?
        };
        self.mb.cbp = cbp;
        if !intra && allow && cbp & 15 != 0 {
            self.mb.eight = e.flag(ctx)? != 0;
        }
        if cbp == 0 && !self.mb.large {
            return Ok(false);
        }
        let delta = e.delta(last)?;
        check((-26..=25).contains(&delta), "invalid P delta QP")?;
        let cabac = e.cabac;
        let mut read = |cat: usize, c: usize, x: usize, y: usize, nz: &mut [u8; 24], mb: &mut Mb| -> R<()> {
            let w = if c == 0 { 4 } else { 2 };
            let pos = [0, 16, 20][c] + y * w + x;
            let u = if x == 0 { a.map(|m| m.nz[pos + w - 1]) } else { Some(nz[pos - 1]) };
            let v = if y == 0 { b.map(|m| m.nz[pos + w * (w - 1)]) } else { Some(nz[pos - w]) };
            let nc = match (u, v) {
                (Some(a), Some(b)) => (a + b).div_ceil(2),
                _ => u.or(v).unwrap_or(0),
            };
            let dc = cat == 0 || cat == 3;
            let (left, top) = if dc {
                (l.map_or(intra, |m| m.dc[c]), t.map_or(intra, |m| m.dc[c]))
            } else {
                (u.map_or(intra, |n| n != 0), v.map_or(intra, |n| n != 0))
            };
            let coeff = e.residual(cat, left as usize + 2 * top as usize, nc as usize)?;
            if dc {
                mb.dc[c] = coeff[..16].iter().any(|&v| v != 0);
            } else if cat == 5 {
                for i in [0, 1, 4, 5] {
                    nz[pos + i] = 1;
                }
            } else {
                nz[pos] = coeff[..16].iter().filter(|&&v| v != 0).count() as u8;
            }
            Ok(())
        };
        if self.mb.large {
            read(0, 0, 0, 0, &mut self.nz, &mut self.mb)?;
        }
        for i in 0..16 {
            if cbp & (1 << (i / 4)) == 0 {
                continue;
            }
            let cat = if self.mb.large {
                1
            } else if self.mb.eight && cabac {
                if i % 4 != 0 {
                    continue;
                }
                5
            } else {
                2
            };
            let (x, y) = xy(i);
            read(cat, 0, x / 4, y / 4, &mut self.nz, &mut self.mb)?;
        }
        if cbp >= 16 {
            for c in 1..3 {
                read(3, c, 0, 0, &mut self.nz, &mut self.mb)?;
            }
        }
        if cbp >= 32 {
            for c in 1..3 {
                for i in 0..4 {
                    read(4, c, i % 2, i / 2, &mut self.nz, &mut self.mb)?;
                }
            }
        }
        Ok(delta != 0)
    }
}
