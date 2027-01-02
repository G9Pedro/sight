//! Motion syntax and prediction shared by reconstruction and the two-row P probe.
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
        let h = Slice::read(&mut b, Kind::P, nal[0], s, p)?;
        let k = (id, h.num, h.lsb);
        check(key.is_none_or(|old| old == k), "mixed P pictures")?;
        key = Some(k);
        let f = frame.get_or_insert_with(|| Field::new(s));
        check(f.next == first, "missing or out-of-order P slice")?;
        f.slice(h.entropy(b, p)?, h.refs[0], p.eight)?;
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
pub(super) struct Cell {
    id: u32,
    direct: bool,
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
                let mut grid = [[Cell::default(); 30]; 2];
                if let Some(l) = a {
                    for j in 0..4 {
                        grid[0][6 + j * 6] = l.cells[j * 4 + 3];
                    }
                }
                if let Some(t) = b {
                    grid[0][1..5].copy_from_slice(&t.cells[12..]);
                }
                if x > 0 && i > first + w {
                    grid[0][0] = at(i - w - 1).cells[15];
                }
                if x + 1 < w && i + 1 >= first + w {
                    grid[0][5] = at(i + 1 - w).cells[12];
                }
                allow &= predict(&mut e, &mut grid, kind, [refs, 0], skip, None, i)?;
                for j in 0..4 {
                    block.cells[4 * j..4 * j + 4].copy_from_slice(&grid[0][7 + 6 * j..11 + 6 * j]);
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
    pub(super) fn p_kind(&mut self) -> R<usize> {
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
            let mut ctx = (a.tag > 2 && !a.direct) as usize + 2 * (b.tag > 2 && !b.direct) as usize;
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

pub(super) const INTER: [usize; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34, 36, 40, 39,
    43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];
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
        check((-32..=31).contains(&delta), "invalid P delta QP")?;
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

impl Entropy<'_> {
    pub(super) fn b_kind(&mut self, a: Option<Mb>, b: Option<Mb>) -> R<usize> {
        if !self.cabac {
            return self.bits.ue();
        }
        let ctx = 27 + a.is_some_and(|m| !m.direct) as usize + b.is_some_and(|m| !m.direct) as usize;
        if self.flag(ctx)? == 0 {
            return Ok(0);
        }
        if self.flag(30)? == 0 {
            return Ok(1 + self.flag(32)?);
        }
        let code = self.flag(31)? * 8 + self.flag(32)? * 4 + self.flag(32)? * 2 + self.flag(32)?;
        Ok(match code {
            0..=7 => 3 + code,
            13 => {
                if self.flag(32)? == 0 {
                    return Ok(23);
                }
                check(!self.done()?, "unsupported B PCM")?;
                let mut k = 24 + 12 * self.flag(33)?;
                if self.flag(34)? != 0 {
                    k += 4 + 4 * self.flag(34)?;
                }
                k + 2 * self.flag(35)? + self.flag(35)?
            }
            14 => 11,
            15 => 22,
            _ => 2 * code + self.flag(32)? - 4,
        })
    }
    fn sub(&mut self, b: bool) -> R<usize> {
        if !self.cabac {
            return self.bits.ue();
        }
        if b {
            if self.flag(36)? == 0 {
                return Ok(0);
            }
            if self.flag(37)? == 0 {
                return Ok(1 + self.flag(39)?);
            }
            let group = if self.flag(38)? == 0 {
                3
            } else if self.flag(39)? == 0 {
                7
            } else {
                return Ok(11 + self.flag(39)?);
            };
            Ok(group + 2 * self.flag(39)? + self.flag(39)?)
        } else if self.flag(21)? != 0 {
            Ok(0)
        } else if self.flag(22)? == 0 {
            Ok(1)
        } else {
            Ok(3 - self.flag(23)?)
        }
    }
}

pub(super) type Motion = [[Cell; 16]; 2];
type Grid = [[Cell; 30]; 2];

impl Frame {
    pub(super) fn inter(
        &mut self,
        e: &mut Entropy,
        pred: &Prediction,
        kind: usize,
        skip: bool,
        first: usize,
    ) -> R<bool> {
        let w = self.w / 16;
        let i = self.next;
        let x = i % w;
        if self.motion.is_empty() {
            self.motion.resize(self.mb.len(), Default::default());
        }
        let mut grid = Grid::default();
        for (j, g) in grid.iter_mut().enumerate() {
            let at = |index: usize, k: usize| {
                if self.mb[index].intra {
                    Cell { tag: 1, ..Default::default() }
                } else {
                    self.motion[index][j][k]
                }
            };
            if x > 0 && i > first {
                for y in 0..4 {
                    g[6 + 6 * y] = at(i - 1, y * 4 + 3);
                }
            }
            if i >= first + w {
                for u in 0..4 {
                    g[1 + u] = at(i - w, 12 + u);
                }
            }
            if x > 0 && i > first + w {
                g[0] = at(i - w - 1, 15);
            }
            if x + 1 < w && i + 1 >= first + w {
                g[5] = at(i + 1 - w, 12);
            }
        }
        let allow = predict(e, &mut grid, kind, pred.header.refs, skip, Some(pred), i)?;
        for (j, g) in grid.iter().enumerate() {
            for y in 0..4 {
                self.motion[i][j][4 * y..4 * y + 4].copy_from_slice(&g[7 + 6 * y..11 + 6 * y]);
            }
        }
        let motion = &self.motion[i];
        let key = |k: usize| {
            [0, 1].map(|j| {
                let c = motion[j][k];
                if c.tag >= 2 {
                    (c.tag, c.mv)
                } else {
                    (0, [0; 2])
                }
            })
        };
        let keys: [[(u8, [i16; 2]); 2]; 16] = std::array::from_fn(key);
        let mut done = 0u16;
        for k in 0..16 {
            if done & (1 << k) != 0 {
                continue;
            }
            let (cx, cy) = (k % 4, k / 4);
            let same = |u: usize, v: usize| keys[v * 4 + u] == keys[k] && done & (1 << (v * 4 + u)) == 0;
            let mut bw = 1;
            if cx % 2 == 0 && same(cx + 1, cy) {
                bw = if cx == 0 && same(2, cy) && same(3, cy) { 4 } else { 2 };
            }
            let mut bh = 1;
            while cy + bh < 4 && (cx..cx + bw).all(|u| same(u, cy + bh)) {
                bh += 1;
            }
            for v in cy..cy + bh {
                done |= ((1u16 << bw) - 1) << (v * 4 + cx);
            }
            let pair = [motion[0][k], motion[1][k]];
            let rect = (x * 16 + cx * 4, i / w * 16 + cy * 4, bw * 4, bh * 4);
            pred.compensate(&mut self.planes, pair, rect)?;
        }
        Ok(allow)
    }
}

fn neighbours(g: &[Cell; 30], k: usize, pw: usize) -> [Cell; 3] {
    let c = g[k - 6 + pw];
    [g[k - 1], g[k - 6], if c.tag == 0 { g[k - 7] } else { c }]
}

fn predictor([a, b, c]: [Cell; 3], tag: u8, preferred: Cell) -> [i16; 2] {
    if preferred.tag == tag {
        return preferred.mv;
    }
    if b.tag == 0 && c.tag == 0 {
        return a.mv;
    }
    match [a, b, c].map(|n| n.tag == tag) {
        [true, false, false] => a.mv,
        [false, true, false] => b.mv,
        [false, false, true] => c.mv,
        _ => std::array::from_fn(|j| c.mv[j].clamp(a.mv[j].min(b.mv[j]), a.mv[j].max(b.mv[j]))),
    }
}

fn distance_scale(poc: i64, past: i64, future: i64) -> Option<i32> {
    let td = (future - past).clamp(-128, 127) as i32;
    if td == 0 {
        return None;
    }
    let tb = (poc - past).clamp(-128, 127) as i32;
    let tx = (16384 + (td / 2).abs()) / td;
    Some(((tb * tx + 32) >> 6).clamp(-1024, 1023))
}

impl Prediction<'_> {
    fn direct(&self, g: &Grid, index: usize) -> R<Motion> {
        let future = self.lists[1].first().ok_or("missing direct AVC reference")?;
        let mut out = Motion::default();
        let mut spatial = [Cell::default(); 2];
        if self.header.spatial {
            for j in 0..2 {
                let n = neighbours(&g[j], 7, 4);
                let tag = n.iter().map(|x| x.tag).filter(|&x| x >= 2).min().unwrap_or(1);
                spatial[j].tag = tag;
                if tag >= 2 {
                    spatial[j].mv = predictor(n, tag, Cell::default());
                }
            }
            if spatial.iter().all(|c| c.tag == 1) {
                for c in &mut spatial {
                    c.tag = 2;
                }
            }
        }
        let [l0, l1] = &mut out;
        for (k, (a, b)) in l0.iter_mut().zip(l1).enumerate() {
            // direct_8x8_inference_flag selects the corner 4x4 of each 8x8.
            let u = if self.direct8 { (k / 8) * 12 + (k % 4 / 2) * 3 } else { k };
            let col = future
                .motion
                .get(index)
                .map(|m| if m[0][u].tag >= 2 { m[0][u] } else { m[1][u] })
                .unwrap_or_default();
            let mut pair = spatial;
            if self.header.spatial {
                if future.long.is_none() && col.tag == 2 && col.mv.iter().all(|x| x.unsigned_abs() <= 1) {
                    for c in &mut pair {
                        if c.tag == 2 {
                            c.mv = [0; 2];
                        }
                    }
                }
            } else {
                let idx = if col.tag < 2 {
                    0
                } else {
                    self.lists[0]
                        .iter()
                        .position(|r| r.id == col.id)
                        .ok_or("missing temporal AVC reference")?
                };
                let past = self.lists[0].get(idx).ok_or("missing past AVC picture")?;
                pair[0].tag = idx as u8 + 2;
                pair[1].tag = 2;
                let scale = if past.long.is_some() {
                    256
                } else {
                    distance_scale(self.poc, past.poc, future.poc).unwrap_or(256)
                };
                pair[0].mv = col.mv.map(|x| ((scale * x as i32 + 128) >> 8) as i16);
                pair[1].mv = std::array::from_fn(|j| pair[0].mv[j].wrapping_sub(col.mv[j]));
            }
            for (j, cell) in pair.iter_mut().enumerate() {
                cell.direct = true;
                if cell.tag >= 2 {
                    cell.id = self.reference(j, cell.tag)?.id;
                }
            }
            [*a, *b] = pair;
        }
        Ok(out)
    }
    fn reference(&self, j: usize, tag: u8) -> R<&Picture> {
        self.lists[j].get((tag - 2) as usize).copied().ok_or("unavailable AVC reference".into())
    }
    fn compensate(
        &self,
        planes: &mut [Plane; 3],
        pair: [Cell; 2],
        (x, y, w, h): (usize, usize, usize, usize),
    ) -> R<()> {
        let mut refs = [None; 2];
        for (j, c) in pair.iter().enumerate() {
            if c.tag >= 2 {
                refs[j] = Some(self.reference(j, c.tag)?);
            }
        }
        let both = refs.iter().all(Option::is_some);
        let implicit = if let [Some(a), Some(b)] = refs {
            if self.implicit && a.long.is_none() && b.long.is_none() {
                distance_scale(self.poc, a.poc, b.poc).map(|s| s >> 2).filter(|w| (-64..=128).contains(w))
            } else {
                None
            }
        } else {
            None
        };
        for (c, plane) in planes.iter_mut().enumerate() {
            let mut weights = [Weight { factor: 1, offset: 0 }; 2];
            let mut shift = self.header.denom[c];
            if let Some(w) = implicit {
                shift = 5;
                weights[0].factor = 64 - w;
                weights[1].factor = w;
            } else {
                for j in 0..2 {
                    if refs[j].is_some() && !self.header.weights[j].is_empty() {
                        weights[j] = self.header.weights[j][(pair[j].tag - 2) as usize][c];
                    }
                }
            }
            shift += both as usize;
            let offset = (weights[0].offset + weights[1].offset + both as i32) >> (both as i32);
            let div = if c == 0 { 1 } else { 2 };
            let rect = (x / div, y / div, w / div, h / div);
            let origin = (rect.0 as i32 * 4 * div as i32, rect.1 as i32 * 4 * div as i32);
            let source = |j: usize| {
                refs[j].map(|pic| {
                    let [dx, dy] = pair[j].mv.map(i32::from);
                    (&pic.planes[c], origin.0 + dx, origin.1 + dy)
                })
            };
            let (first, second, factor) = match (source(0), source(1)) {
                (Some(s0), s1) => (s0, s1, [weights[0].factor, weights[1].factor]),
                (None, Some(s1)) => (s1, None, [weights[1].factor, 0]),
                (None, None) => {
                    for r in 0..rect.3 {
                        plane.p[(rect.1 + r) * plane.w + rect.0..][..rect.2].fill(0);
                    }
                    continue;
                }
            };
            Blend { factor, shift, offset }.predict(plane, c > 0, rect, first, second);
        }
        Ok(())
    }
}

// Partition dimensions in units of 4x4. Mask bit j selects list j, zero means direct.
fn predict(
    e: &mut Entropy,
    g: &mut Grid,
    kind: usize,
    refs: [usize; 2],
    skip: bool,
    pred: Option<&Prediction>,
    index: usize,
) -> R<bool> {
    let b = refs[1] > 0;
    let sub = if b { kind == 22 } else { kind >= 3 };
    let (w, h) = if sub {
        (2, 2)
    } else if b && kind <= 3 || !b && kind == 0 {
        (4, 4)
    } else if kind % 2 == 1 && !b || kind % 2 == 0 && b {
        (4, 2)
    } else {
        (2, 4)
    };
    let count = 16 / (w * h);
    let mut parts = [(w, h, 1usize); 4];
    if sub {
        for part in &mut parts {
            let code = e.sub(b)?;
            *part = if b {
                match code {
                    0..=3 => (2, 2, code),
                    4 | 6 | 8 => (2, 1, (code - 2) / 2),
                    5 | 7 | 9 => (1, 2, (code - 3) / 2),
                    10..=12 => (1, 1, code - 9),
                    _ => return Err("invalid B subpartition".into()),
                }
            } else {
                match code {
                    0 => (2, 2, 1),
                    1 => (2, 1, 1),
                    2 => (1, 2, 1),
                    3 => (1, 1, 1),
                    _ => return Err("invalid P subpartition".into()),
                }
            };
        }
    } else if b {
        if kind <= 3 {
            parts[0].2 = kind;
        } else {
            let masks =
                [[1, 1], [2, 2], [1, 2], [2, 1], [1, 3], [2, 3], [3, 1], [3, 2], [3, 3]][(kind - 4) / 2];
            parts[0].2 = masks[0];
            parts[1].2 = masks[1];
        }
    }
    let direct = if parts[..count].iter().any(|p| p.2 == 0) {
        Some(pred.ok_or("missing AVC prediction context")?.direct(g, index)?)
    } else {
        None
    };
    let base = |i: usize| 7 + i % (4 / w) * w + i / (4 / w) * h * 6;
    let mut tags = [[1; 4]; 2];
    for j in 0..2 {
        for i in 0..count {
            if parts[i].2 & (1 << j) == 0 {
                continue;
            }
            let k = base(i);
            let mut a = g[j][k - 1];
            let mut t = g[j][k - 6];
            if i % (4 / w) > 0 {
                a = Cell { tag: tags[j][i - 1], ..Default::default() };
            }
            if i >= 4 / w {
                t = Cell { tag: tags[j][i - 4 / w], ..Default::default() };
            }
            tags[j][i] = if skip || !b && kind == 4 { 2 } else { e.reference(refs[j], a, t)? };
        }
    }
    for j in 0..2 {
        for i in 0..count {
            let (pw, ph, mask) = parts[i];
            let tag = tags[j][i];
            if mask == 0 {
                let direct = direct.as_ref().ok_or("missing AVC direct motion")?;
                for r in 0..h {
                    for t in 0..w {
                        let k = base(i) + 6 * r + t;
                        g[j][k] = direct[j][(k / 6 - 1) * 4 + k % 6 - 1];
                    }
                }
                continue;
            }
            for y in (0..h).step_by(ph) {
                for x in (0..w).step_by(pw) {
                    let k = base(i) + x + 6 * y;
                    let n = neighbours(&g[j], k, pw);
                    let [a, t, c] = n;
                    let zero = |n: Cell| n.tag == 0 || n.tag == 2 && n.mv == [0; 2];
                    let mut cell = Cell { tag, ..Default::default() };
                    if tag >= 2 {
                        if let Some(pred) = pred {
                            cell.id = pred.reference(j, tag)?.id;
                        }
                        if !(skip && (zero(a) || zero(t))) {
                            let preferred = match (w, h, i) {
                                (4, 2, 0) => t,
                                (4, 2, 1) | (2, 4, 0) => a,
                                (2, 4, 1) => c,
                                _ => Cell::default(),
                            };
                            cell.mv = predictor(n, tag, preferred);
                            if !skip {
                                for d in 0..2 {
                                    let delta = e.difference(d, a, t)?;
                                    check(delta.unsigned_abs() <= 65535, "invalid motion difference")?;
                                    cell.mv[d] = cell.mv[d].wrapping_add(delta as i16);
                                    cell.diff[d] = delta.unsigned_abs().min(33) as u8;
                                }
                            }
                        }
                    }
                    for r in 0..ph {
                        g[j][k + 6 * r..k + 6 * r + pw].fill(cell);
                    }
                }
            }
        }
    }
    Ok(parts[..count]
        .iter()
        .all(|&(x, y, m)| x >= 2 && y >= 2 && (m != 0 || pred.is_some_and(|p| p.direct8))))
}

pub(super) fn different(a: &Motion, i: usize, b: &Motion, j: usize) -> bool {
    let equal =
        |x: Cell, y: Cell| x.id == y.id && x.mv[0].abs_diff(y.mv[0]) < 4 && x.mv[1].abs_diff(y.mv[1]) < 4;
    !(equal(a[0][i], b[0][j]) && equal(a[1][i], b[1][j])
        || equal(a[0][i], b[1][j]) && equal(a[1][i], b[0][j]))
}

pub(super) fn uniform(a: &Motion) -> bool {
    a.iter().all(|list| list.iter().all(|c| c.id == list[0].id && c.mv == list[0].mv))
}
