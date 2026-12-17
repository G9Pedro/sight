use super::{check, tables::*, Bits, Mb, R};
// H.264 9.3.3.2, tables 9-44 and 9-45.
const LPS: [[usize; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];
const NEXT: [usize; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22,
    22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35,
    36, 36, 36, 37, 37, 37, 38, 38, 63,
];
pub(super) struct Entropy<'a> {
    pub bits: Bits<'a>,
    pub cabac: bool,
    range: usize,
    offset: usize,
    state: [(usize, usize); 460],
}
impl<'a> Entropy<'a> {
    pub fn new(bits: Bits<'a>, cabac: bool, qp: i32) -> R<Self> {
        Self::init(bits, cabac, qp, &INIT)
    }
    pub fn init(mut bits: Bits<'a>, cabac: bool, qp: i32, table: &[(i8, i8); 460]) -> R<Self> {
        let mut offset = 0;
        if cabac {
            while bits.pos % 8 != 0 {
                check(bits.bit()? == 1, "invalid CABAC alignment")?
            }
            offset = bits.read(9)?;
            check(offset < 510, "CABAC initial offset")?
        }
        let state = table.map(|(m, n)| {
            let v = (((m as i32 * qp.clamp(0, 51)) >> 4) + n as i32).clamp(1, 126) as usize;
            if v <= 63 {
                (63 - v, 0)
            } else {
                (v - 64, 1)
            }
        });
        Ok(Self { bits, cabac, range: 510, offset, state })
    }
    fn norm(&mut self) -> R<()> {
        while self.range < 256 {
            self.range *= 2;
            self.offset = self.offset * 2 + self.bits.bit()?
        }
        Ok(())
    }
    pub fn flag(&mut self, ctx: usize) -> R<usize> {
        if !self.cabac {
            return self.bits.bit();
        }
        let (s, m) = self.state[ctx];
        let l = LPS[s][(self.range >> 6) & 3];
        self.range -= l;
        let value = if self.offset >= self.range {
            self.offset -= self.range;
            self.range = l;
            self.state[ctx] = (NEXT[s], m ^ usize::from(s == 0));
            1 - m
        } else {
            self.state[ctx] = ((s + 1).min(62), m);
            m
        };
        self.norm()?;
        Ok(value)
    }
    pub fn bypass(&mut self) -> R<usize> {
        self.offset = self.offset * 2 + self.bits.bit()?;
        if self.offset >= self.range {
            self.offset -= self.range;
            Ok(1)
        } else {
            Ok(0)
        }
    }
    pub fn done(&mut self) -> R<bool> {
        if !self.cabac {
            check(self.bits.pos < self.bits.s.len() * 8, "missing CAVLC stop bit")?;
            return Ok(!self.bits.more());
        }
        self.range -= 2;
        if self.offset >= self.range {
            return Ok(true);
        }
        self.norm()?;
        Ok(false)
    }
    pub fn kind(&mut self, a: Option<Mb>, b: Option<Mb>) -> R<usize> {
        if !self.cabac {
            return self.bits.ue();
        }
        if self.flag(3 + a.is_some_and(|m| m.large) as usize + b.is_some_and(|m| m.large) as usize)? == 0 {
            return Ok(0);
        }
        if self.done()? {
            return Ok(25);
        }
        let mut k = 1 + 12 * self.flag(6)?;
        if self.flag(7)? != 0 {
            k += 4 + 4 * self.flag(8)?
        }
        Ok(k + 2 * self.flag(9)? + self.flag(10)?)
    }
    pub fn rem(&mut self) -> R<usize> {
        if self.cabac {
            Ok(self.flag(69)? + 2 * self.flag(69)? + 4 * self.flag(69)?)
        } else {
            self.bits.read(3)
        }
    }
    pub fn chroma(&mut self, a: Option<Mb>, b: Option<Mb>) -> R<usize> {
        if !self.cabac {
            let k = self.bits.ue()?;
            check(k < 4, "chroma prediction mode")?;
            return Ok(k);
        }
        if self
            .flag(64 + a.is_some_and(|m| m.chroma > 0) as usize + b.is_some_and(|m| m.chroma > 0) as usize)?
            == 0
        {
            return Ok(0);
        }
        if self.flag(67)? == 0 {
            return Ok(1);
        }
        Ok(2 + self.flag(67)?)
    }
    pub fn pattern(&mut self, a: Option<Mb>, b: Option<Mb>) -> R<usize> {
        const CBP: [usize; 48] = [
            47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
            35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
        ];
        if !self.cabac {
            return CBP.get(self.bits.ue()?).copied().ok_or("invalid coded block pattern".into());
        }
        let (l, t) = (a.map_or(15, |m| m.cbp), b.map_or(15, |m| m.cbp));
        let mut p = 0;
        for i in 0..4 {
            let x = if i % 2 == 0 { l >> (i + 1) } else { p >> (i - 1) };
            let y = if i < 2 { t >> (i + 2) } else { p >> (i - 2) };
            p |= self.flag(76 - (x & 1) - 2 * (y & 1))? << i;
        }
        if self.flag(77 + usize::from(l >= 16) + 2 * usize::from(t >= 16))? != 0 {
            p += 16 + 16 * self.flag(81 + usize::from(l >= 32) + 2 * usize::from(t >= 32))?
        }
        Ok(p)
    }
    pub fn delta(&mut self, last: bool) -> R<i32> {
        if !self.cabac {
            return self.bits.se();
        }
        if self.flag(60 + last as usize)? == 0 {
            return Ok(0);
        }
        let mut k = 1;
        while self.flag(if k == 1 { 62 } else { 63 })? != 0 {
            k += 1;
            check(k <= 64, "invalid QP code")?
        }
        Ok(if k % 2 == 0 { -k / 2 } else { (k + 1) / 2 })
    }
    pub fn residual(&mut self, cat: usize, ctx: usize, nc: usize) -> R<[i32; 64]> {
        let n = [16, 15, 16, 4, 15, 64][cat];
        let start = usize::from(n == 15);
        if !self.cabac {
            return self.cavlc(n, nc, start);
        }
        let mut v = [0; 64];
        if cat != 5 && self.flag([85, 89, 93, 97, 101][cat] + ctx)? == 0 {
            return Ok(v);
        }
        let mut sig = [0usize; 64];
        let mut count = 0;
        const SIG: [usize; 63] = [
            0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8, 7,
            7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12, 13,
            11, 14, 10, 12,
        ];
        for i in 0..n {
            if i == n - 1
                || self.flag(
                    [105, 120, 134, 149, 152, 402][cat]
                        + if cat == 5 { *SIG.get(i).ok_or("invalid significance index")? } else { i },
                )? != 0
            {
                sig[count] = i + start;
                count += 1;
                let last = if cat != 5 {
                    i
                } else {
                    match i {
                        0 => 0,
                        1..=15 => 1,
                        16..=31 => 2,
                        32..=39 => 3,
                        40..=47 => 4,
                        48..=51 => 5,
                        52..=55 => 6,
                        56..=59 => 7,
                        _ => 8,
                    }
                };
                if i == n - 1 || self.flag([166, 181, 195, 210, 213, 417][cat] + last)? != 0 {
                    break;
                }
            }
        }
        let base = [227, 237, 247, 257, 266, 426][cat];
        let mut ones = 0usize;
        let mut big = 0usize;
        for &i in sig[..count].iter().rev() {
            let mut level = 1i32;
            if self.flag(base + if big > 0 { 0 } else { (1 + ones).min(4) })? != 0 {
                level = 2;
                while level < 15 && self.flag(base + 5 + big.min(if cat == 3 { 3 } else { 4 }))? != 0 {
                    level += 1
                }
                if level == 15 {
                    let mut k = 0;
                    while self.bypass()? != 0 {
                        k += 1;
                        check(k <= 14, "excessive coefficient")?
                    }
                    let mut z = 1;
                    for _ in 0..k {
                        z = 2 * z + self.bypass()? as i32
                    }
                    level += z - 1
                }
                big += 1;
            } else {
                ones += 1
            }
            check(level <= 32768, "excessive AVC level")?;
            v[i] = if self.bypass()? == 0 { level } else { -level };
        }
        Ok(v)
    }
    fn vlc(&mut self, table: &[(u8, u8)]) -> R<usize> {
        let mut code = 0;
        for n in 1..=16 {
            code = code * 2 + self.bits.bit()?;
            if code > 255 {
                break;
            }
            if let Some(i) = table.iter().position(|&t| t == (n, code as u8)) {
                return Ok(i);
            }
        }
        Err("invalid CAVLC code".into())
    }
    fn cavlc(&mut self, n: usize, nc: usize, start: usize) -> R<[i32; 64]> {
        let mut v = [0; 64];
        let table = if n == 4 {
            4
        } else {
            match nc {
                0 | 1 => 0,
                2 | 3 => 1,
                4..=7 => 2,
                _ => 3,
            }
        };
        let code = self.vlc(TOKEN[table])?;
        let total = code / 4;
        let trailing = code % 4;
        check(total <= n && trailing <= total, "invalid coefficient token")?;
        if total == 0 {
            return Ok(v);
        }
        let mut levels = [0i32; 16];
        let mut suffix = usize::from(total > 10 && trailing < 3);
        for (i, x) in levels[..total].iter_mut().enumerate() {
            if i < trailing {
                *x = 1 - 2 * self.bits.bit()? as i32;
                continue;
            }
            let prefix = self.bits.prefix()?;
            let size = if prefix == 14 && suffix == 0 {
                4
            } else if prefix >= 15 {
                prefix - 3
            } else {
                suffix
            };
            let mut code = (prefix.min(15) << suffix) + self.bits.read(size)?;
            if prefix >= 15 && suffix == 0 {
                code += 15
            }
            if prefix >= 16 {
                code += (1 << (prefix - 3)) - 4096
            }
            if i == trailing && trailing < 3 {
                code += 2
            }
            check(code < 65536, "excessive coefficient")?;
            *x = (code / 2 + 1) as i32 * if code % 2 == 0 { 1 } else { -1 };
            suffix = suffix.max(1);
            if suffix < 6 && x.abs() > 3 << (suffix - 1) {
                suffix += 1
            }
        }
        let mut zeros = if total == n { 0 } else { self.vlc(ZERO[if n == 4 { 15 } else { 0 } + total - 1])? };
        check(total + zeros <= n, "CAVLC zero run")?;
        for (i, &x) in levels[..total].iter().enumerate() {
            v[start + total - 1 - i + zeros] = x;
            if zeros > 0 && i + 1 < total {
                let run = self.vlc(RUN[zeros.min(7) - 1])?;
                check(run <= zeros, "invalid CAVLC run")?;
                zeros -= run
            }
        }
        Ok(v)
    }
}
