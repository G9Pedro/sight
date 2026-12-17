//! MPEG-4 Visual DC/AC prediction, run-level decoding, inverse quantization
//! and separable inverse DCT. Coefficients and predictor edges are in
//! natural order. The scan changes with each intra block's DC predictor.
use super::*;
use std::sync::OnceLock;

#[derive(Clone, Copy)]
pub(super) struct Prediction {
    address: usize,
    dc: i32,
    q: i32,
    row: [i16; 7],
    col: [i16; 7],
}
impl Default for Prediction {
    fn default() -> Self {
        Self { address: usize::MAX, dc: 1024, q: 1, row: [0; 7], col: [0; 7] }
    }
}

struct RunLevels {
    symbols: [(u8, u16); 4096],
    max_level: [[i32; 64]; 2],
    max_run: [[usize; 64]; 2],
}
impl RunLevels {
    const fn new(table: &[Code]) -> Self {
        let mut t = Self { symbols: [(0, 0); 4096], max_level: [[0; 64]; 2], max_run: [[0; 64]; 2] };
        let mut i = 0;
        while i < table.len() {
            let (code, n, s) = table[i];
            let mut k = (code as usize) << (12 - n);
            let end = ((code as usize) + 1) << (12 - n);
            while k < end {
                t.symbols[k] = (n, s);
                k += 1;
            }
            let last = (s >> 12) as usize;
            let run = ((s >> 6) & 63) as usize;
            let level = (s & 63) as usize;
            if (level as i32) > t.max_level[last][run] {
                t.max_level[last][run] = level as i32;
            }
            if run > t.max_run[last][level] {
                t.max_run[last][level] = run;
            }
            i += 1;
        }
        t
    }
    fn symbol(&self, b: &mut Bits) -> R<u16> {
        let (n, v) = self.symbols[b.peek(12) as usize];
        check(n != 0, "invalid MPEG-4 TCOEF")?;
        b.skip(n as usize)?;
        Ok(v)
    }
    fn event(&self, b: &mut Bits, short: bool) -> R<(bool, usize, i32)> {
        let mut v = self.symbol(b)?;
        let mut escape = 0;
        if v == 0 {
            if short {
                let last = b.flag()?;
                let run = b.get(6)?;
                let val = b.signed(8)?;
                check(val != 0 && val != -128, "invalid short video escape")?;
                return Ok((last, run as usize, val));
            }
            if !b.flag()? {
                escape = 1;
            } else if !b.flag()? {
                escape = 2;
            } else {
                let last = b.flag()?;
                let run = b.get(6)?;
                b.marker()?;
                let val = b.signed(12)?;
                b.marker()?;
                check(val != 0 && val != -2048, "invalid MPEG-4 level")?;
                return Ok((last, run as usize, val));
            }
            v = self.symbol(b)?;
            check(v != 0, "recursive MPEG-4 escape")?;
        }
        let last = (v >> 12) as usize;
        let mut run = usize::from((v >> 6) & 63);
        let mut level = i32::from(v & 63);
        if escape == 1 {
            level += self.max_level[last][run];
        }
        if escape == 2 {
            run += 1 + self.max_run[last][level as usize];
        }
        Ok((last != 0, run, if b.flag()? { -level } else { level }))
    }
}

static INTRA_RL: RunLevels = RunLevels::new(INTRA);
static INTER_RL: RunLevels = RunLevels::new(INTER);

fn dc_diff(b: &mut Bits, chroma: bool) -> R<i32> {
    let size = b.vlc(if chroma { DC_C } else { DC_Y })? as usize;
    if size == 0 {
        return Ok(0);
    }
    let val = b.get(size)? as i32;
    if size > 8 {
        b.marker()?;
    }
    Ok(if val < 1 << (size - 1) { val + 1 - (1 << size) } else { val })
}

fn scale(q: i32, chroma: bool) -> i32 {
    match (chroma, q) {
        (_, 1..=4) => 8,
        (false, 5..=8) => q * 2,
        (false, 9..=24) => q + 8,
        (false, _) => q * 2 - 16,
        (true, 5..=24) => (q + 13) / 2,
        (true, _) => q - 6,
    }
}

fn idct(v: &[i32; 64]) -> [i32; 64] {
    if v[1..].iter().all(|&n| n == 0) {
        return [(v[0] + 4) >> 3; 64];
    }
    static BASIS: OnceLock<[[f64; 8]; 8]> = OnceLock::new();
    let matrix = BASIS.get_or_init(|| {
        std::array::from_fn(|x| {
            std::array::from_fn(|k| {
                if k == 0 {
                    std::f64::consts::FRAC_1_SQRT_2 * 0.5
                } else {
                    0.5 * (std::f64::consts::PI * ((2 * x + 1) * k) as f64 / 16.).cos()
                }
            })
        })
    });
    let mut rows = [[0.; 8]; 8];
    for (i, row) in v.chunks_exact(8).enumerate() {
        for (x, basis) in matrix.iter().enumerate() {
            rows[x][i] = row.iter().zip(basis).map(|(&r, &s)| f64::from(r) * s).sum();
        }
    }
    std::array::from_fn(|i| {
        let x = &rows[i % 8];
        (x.iter().zip(matrix[i / 8]).map(|(&v, s)| v * s).sum::<f64>() + 0.5).floor() as i32
    })
}

impl Reconstruction<'_> {
    pub(super) fn blocks(
        &mut self,
        b: &mut Bits,
        i: usize,
        cbp: u16,
        intra: bool,
        ac: bool,
        dc: bool,
    ) -> R<()> {
        let mw = self.pic.stride / 16;
        let (mx, my) = (i % mw, i / mw);
        for k in 0..6 {
            let c = if k < 4 { 0 } else { k - 3 };
            let (x, y) = if c == 0 { (mx * 2 + k % 2, my * 2 + k / 2) } else { (mx, my) };
            let stride = self.pic.stride >> usize::from(c != 0);
            let coded = cbp & (32 >> k) != 0;
            if !intra && !coded {
                continue;
            }
            let mut v = [0; 64];
            let width = stride / 8;
            let addr = y * width + x;
            let cache = &self.pred[c];
            let get = |a: usize| {
                let p = cache[a % cache.len()];
                if p.address == a {
                    p
                } else {
                    Prediction::default()
                }
            };
            let left = if x > 0 { get(addr - 1) } else { Prediction::default() };
            let top = if y > 0 { get(addr - width) } else { Prediction::default() };
            let corner = if x > 0 && y > 0 { get(addr - width - 1) } else { Prediction::default() };
            let vertical = (left.dc - corner.dc).abs() < (corner.dc - top.dc).abs();
            let pred = if vertical { top } else { left };
            let scan = if !ac {
                &ZIGZAG
            } else if vertical {
                &ALT_HORIZONTAL
            } else {
                &ALT_VERTICAL
            };
            let short = self.layer.short;
            if dc {
                v[0] = if short {
                    let d = b.get(8)? as i32;
                    check(d != 0 && d != 128, "invalid short video DC")?;
                    if d == 255 {
                        128
                    } else {
                        d
                    }
                } else {
                    dc_diff(b, c != 0)?
                };
            }
            if coded {
                let table = if intra && !short { &INTRA_RL } else { &INTER_RL };
                let mut j = usize::from(dc);
                loop {
                    let (last, run, val) = table.event(b, short)?;
                    j += run;
                    check(j < 64, "MPEG-4 coefficient run exceeds block")?;
                    v[scan[j] as usize] = val;
                    if last {
                        break;
                    }
                    j += 1;
                }
            }
            let q = self.quant;
            if intra && !short {
                let s = scale(q, c != 0);
                v[0] = ((v[0] + (pred.dc + s / 2) / s) * s).clamp(0, 2047);
                if ac {
                    let edge = if vertical { pred.row } else { pred.col };
                    let step = if vertical { 1 } else { 8 };
                    for (j, level) in edge.into_iter().enumerate() {
                        let a = i32::from(level) * pred.q;
                        v[(j + 1) * step] += (a + a.signum() * (q / 2)) / q;
                    }
                }
                let n = cache.len();
                self.pred[c][addr % n] = Prediction {
                    address: addr,
                    dc: v[0],
                    q,
                    row: std::array::from_fn(|j| v[1 + j].clamp(-2048, 2047) as i16),
                    col: std::array::from_fn(|j| v[8 + 8 * j].clamp(-2048, 2047) as i16),
                };
            } else if intra {
                v[0] *= 8;
            }
            let matrix = self.layer.matrices.as_ref().map(|m| &m[usize::from(!intra)]);
            for (j, val) in v.iter_mut().enumerate().skip(usize::from(intra)) {
                if *val == 0 {
                    continue;
                }
                let sign = val.signum();
                let a = if let Some(m) = matrix {
                    (2 * val.abs() + i32::from(!intra)) * q * i32::from(m[j]) / 16
                } else {
                    2 * val.abs() * q + ((q - 1) | 1)
                };
                *val = (sign * a).clamp(-2048, 2047);
            }
            if !intra && matrix.is_some() && v.iter().sum::<i32>() & 1 == 0 {
                v[63] ^= 1;
            }
            let pixels = idct(&v);
            for (j, row) in pixels.chunks_exact(8).enumerate() {
                let start = (y * 8 + j) * stride + x * 8;
                for (dst, &a) in self.pic.planes[c][start..start + 8].iter_mut().zip(row) {
                    *dst = (a + i32::from(*dst)).clamp(0, 255) as u8;
                }
            }
        }
        Ok(())
    }
}
