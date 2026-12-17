//! Eight-bit Huffman JPEG. Store coefficients in natural order for contiguous IDCT loads.
use super::*;
mod encode;
mod samples;
pub use encode::encode;
const ZZ: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7,
    14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39,
    46, 53, 60, 61, 54, 47, 55, 62, 63,
];
type Matrix = [[f32; 8]; 8];
fn basis() -> Matrix {
    std::array::from_fn(|k| {
        std::array::from_fn(|x| {
            if k == 0 {
                std::f32::consts::FRAC_1_SQRT_2 * 0.5
            } else {
                0.5 * ((2 * x + 1) as f32 * k as f32 * std::f32::consts::PI / 16.).cos()
            }
        })
    })
}
// Transpose while transforming so both passes use contiguous rows.
fn transform(src: &Matrix, b: &Matrix) -> Matrix {
    let mut dst = [[0.; 8]; 8];
    for i in 0..8 {
        // Independent contiguous lanes let LLVM vectorize without changing
        // the accumulation order of a single output coefficient.
        let mut sum = [0f32; 8];
        for j in 0..8 {
            for k in 0..8 {
                sum[k] += src[i][j] * b[j][k];
            }
        }
        for k in 0..8 {
            dst[k][i] = sum[k];
        }
    }
    dst
}
// The mirrored IDCT outputs share their even terms and negate their odd
// terms. Constants are cos(k*pi/16)/2, with the DC term scaled by 1/sqrt(2).
// Transpose on write so the same pass can be used for the second dimension.
#[inline(always)]
fn inverse(src: &Matrix) -> Matrix {
    let mut dst = [[0.; 8]; 8];
    let [a, b, c, d, e, f, g, h] = *src;
    for k in 0..8 {
        let ae = (a[k] + e[k]) * 0.35355338;
        let am = (a[k] - e[k]) * 0.35355338;
        let cg = c[k] * 0.46193975 + g[k] * 0.19134171;
        let cm = c[k] * 0.19134171 - g[k] * 0.46193975;
        let even = [ae + cg, am + cm, am - cm, ae - cg];
        let (p, q, r, t) = (0.49039263, 0.4157348, 0.27778512, 0.09754516);
        let (b, d, f, h) = (b[k], d[k], f[k], h[k]);
        let odd = [
            p * b + q * d + r * f + t * h,
            q * b - t * d - p * f - r * h,
            r * b - p * d + t * f + q * h,
            t * b - r * d + q * f - p * h,
        ];
        for i in 0..4 {
            dst[k][i] = even[i] + odd[i];
            dst[k][7 - i] = even[i] - odd[i];
        }
    }
    dst
}
fn idct(block: &[i16; 64], quant: &[f32; 64]) -> Matrix {
    if block[1..].iter().fold(0, |sum, &v| sum | v) == 0 {
        return [[block[0] as f32 * quant[0] * 0.125; 8]; 8];
    }
    let src = std::array::from_fn(|y| {
        std::array::from_fn(|x| {
            let i = y * 8 + x;
            block[i] as f32 * quant[i]
        })
    });
    let tmp = inverse(&src);
    inverse(&tmp)
}

#[derive(Clone, Copy)]
struct Bits<'a> {
    s: &'a [u8],
    bits: u64,
    n: usize,
}
impl Bits<'_> {
    #[inline(always)]
    fn fill(&mut self, n: usize) {
        debug_assert!(n <= 16);
        while self.n < n {
            // The largest request is 14 bits, leaving room for six bytes.
            // Test for a zero byte in the complement (FF in the stream).
            // Never read through a marker or its preceding padding.
            if let Some(bytes) = self.s.first_chunk::<8>() {
                let word = u64::from_be_bytes(*bytes) >> 16;
                if (!word).wrapping_sub(0x0101010101010101) & word & 0x8080808080808080 == 0 {
                    self.bits = self.bits << 48 | word;
                    self.n += 48;
                    self.s = &self.s[6..];
                    break;
                }
            }
            let Some((&x, rest)) = self.s.split_first() else {
                break;
            };
            if x == 255 {
                let Some(tail) = rest.strip_prefix(&[0]) else {
                    break;
                };
                self.s = tail;
            } else {
                self.s = rest
            }
            self.bits = self.bits << 8 | x as u64;
            self.n += 8
        }
    }
    fn read(&mut self, n: usize) -> Result<i32> {
        if self.n < n {
            self.fill(n);
            if self.n < n {
                return Err("short JPEG scan");
            }
        }
        self.n -= n;
        Ok(((self.bits >> self.n) & ((1 << n) - 1)) as i32)
    }
    fn signed(&mut self, n: usize) -> Result<i32> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.read(n)?;
        Ok(if v < 1 << (n - 1) { v + 1 - (1 << n) } else { v })
    }
}
const AC_BITS: usize = 11;
const AC_SIZE: usize = 1 << AC_BITS;
#[derive(Clone)]
struct Huff {
    // Sequential AC prefix -> (code + amplitude length, zeros, signed value).
    pairs: Vec<(u8, u8, i16)>,
    fast: [u16; 256],
    end: [usize; 17],
    offset: [isize; 17],
    values: Vec<u8>,
}
impl Huff {
    fn parse(s: &mut &[u8], ac: bool) -> Result<Self> {
        let counts = take(s, 16)?;
        let n = counts.iter().map(|&x| x as usize).sum();
        if n == 0 || n > 256 {
            return Err("invalid JPEG symbol count");
        }
        let mut h = Self {
            pairs: if ac { vec![(0, 0, 0); AC_SIZE] } else { Vec::new() },
            fast: [0; 256],
            end: [0; 17],
            offset: [0; 17],
            values: take(s, n)?.to_vec(),
        };
        let mut code = 0;
        let mut i = 0;
        for len in 1..=16 {
            code *= 2;
            let stop = code + counts[len - 1] as usize;
            if stop >= 1 << len {
                return Err("oversubscribed JPEG Huffman table");
            }
            h.end[len] = stop;
            h.offset[len] = i as isize - code as isize;
            while code < stop {
                if len <= 8 {
                    let span = 256 >> len;
                    h.fast[code * span..(code + 1) * span].fill((len as u16) << 8 | h.values[i] as u16)
                }
                let rs = h.values[i];
                let n = (rs & 15) as usize;
                if ac && len + n <= AC_BITS && (rs == 0 || (1..=10).contains(&n)) {
                    let span = AC_SIZE >> len;
                    for j in 0..span {
                        let value = (j >> (AC_BITS - len - n)) as i16;
                        let value = if n > 0 && value < 1 << (n - 1) { value + 1 - (1 << n) } else { value };
                        h.pairs[code * span + j] = ((len + n) as u8, rs >> 4, value);
                    }
                }
                code += 1;
                i += 1
            }
        }
        Ok(h)
    }
    #[inline(always)]
    fn symbol(&self, b: &mut Bits) -> Result<usize> {
        b.fill(8);
        let mut code = 0;
        let mut start = 1;
        if b.n >= 8 {
            code = ((b.bits >> (b.n - 8)) & 255) as usize;
            let v = self.fast[code];
            if v != 0 {
                b.n -= (v >> 8) as usize;
                return Ok((v & 255) as usize);
            }
            b.n -= 8;
            start = 9
        }
        for len in start..=16 {
            code = code * 2 + b.read(1)? as usize;
            if code < self.end[len] {
                return Ok(self.values[(code as isize + self.offset[len]) as usize] as usize);
            }
        }
        Err("invalid JPEG Huffman code")
    }
}
struct Component {
    id: u8,
    h: usize,
    v: usize,
    q: usize,
    stride: usize,
    blocks: Vec<[i16; 64]>,
    precision: [u8; 64],
    quant: Option<[u16; 64]>,
}
struct Scan<'a> {
    dc: Option<&'a Huff>,
    ac: Option<&'a Huff>,
    start: usize,
    end: usize,
    high: u8,
    low: u8,
    progressive: bool,
}
fn coefficient(v: i32) -> Result<i16> {
    v.try_into().map_err(|_| "JPEG coefficient overflow")
}
impl Scan<'_> {
    #[inline(always)]
    fn sequential_ac(&self, input: &mut Bits, block: &mut [i16; 64]) -> Result<()> {
        let ac = self.ac.ok_or("missing JPEG AC table")?;
        let pairs = ac.pairs.first_chunk::<AC_SIZE>().ok_or("missing JPEG AC prefixes")?;
        let mut k = 1;
        // Keep the bit reservoir local until the block is complete.
        let mut cursor = *input;
        let b = &mut cursor;
        while k < 64 {
            if b.n < AC_BITS {
                b.fill(AC_BITS);
            }
            // Fewer than AC_BITS remain before a marker: fall back to
            // the exact-length reader, which also handles long codes.
            if b.n >= AC_BITS {
                let (len, run, value) = pairs[(b.bits >> (b.n - AC_BITS)) as usize & (AC_SIZE - 1)];
                if len != 0 {
                    b.n -= len as usize;
                    if value == 0 {
                        break;
                    }
                    k += run as usize;
                    if k >= 64 {
                        return Err("invalid JPEG AC run");
                    }
                    block[ZZ[k]] = value;
                    k += 1;
                    continue;
                }
            }
            let rs = ac.symbol(b)?;
            if rs == 0 {
                break;
            }
            let n = rs & 15;
            k += rs >> 4;
            if k >= 64 || n > 10 || (n == 0 && rs != 240) {
                return Err("invalid JPEG AC run");
            }
            block[ZZ[k]] = b.signed(n)? as i16;
            k += 1;
        }
        *input = cursor;
        Ok(())
    }

    #[inline(always)]
    fn block(&self, b: &mut Bits, block: &mut [i16; 64], pred: &mut i32, eob: &mut usize) -> Result<()> {
        let step = 1i32 << self.low;
        if self.start == 0 {
            if self.high == 0 {
                let n = self.dc.ok_or("missing JPEG DC table")?.symbol(b)?;
                if n > 11 {
                    return Err("invalid JPEG DC length");
                }
                *pred += b.signed(n)?;
                block[0] = coefficient(*pred * step)?;
            } else {
                block[0] |= (b.read(1)? * step) as i16
            }
        }
        if !self.progressive {
            return self.sequential_ac(b, block);
        }
        if self.end == 0 {
            return Ok(());
        }
        let ac = self.ac.ok_or("missing JPEG AC table")?;
        let mut k = self.start.max(1);
        if self.high == 0 {
            if *eob != 0 {
                *eob -= 1;
                return Ok(());
            }
            while k <= self.end {
                let rs = ac.symbol(b)?;
                let (r, n) = (rs >> 4, rs & 15);
                if n == 0 {
                    if r == 15 {
                        k += 16;
                        if k > self.end + 1 {
                            return Err("invalid JPEG zero run");
                        }
                        continue;
                    }
                    *eob = (1 << r) + b.read(r)? as usize - 1;
                    break;
                }
                k += r;
                if k > self.end || n > 10 {
                    return Err("invalid JPEG AC run");
                }
                block[ZZ[k]] = coefficient(b.signed(n)? * step)?;
                k += 1
            }
            return Ok(());
        }
        // AC refinement counts only still-zero positions. Nonzeros consume
        // correction bits even within an end-of-band run.
        while k <= self.end {
            let mut zeros = 0;
            let mut new = 0;
            if *eob == 0 {
                let rs = ac.symbol(b)?;
                zeros = rs >> 4;
                match rs & 15 {
                    0 if zeros != 15 => {
                        *eob = (1 << zeros) + b.read(zeros)? as usize;
                        zeros = 0
                    }
                    0 => (),
                    1 => new = b.signed(1)? * step,
                    _ => return Err("invalid JPEG refinement"),
                }
            }
            let mut placed = false;
            while k <= self.end {
                let v = block[ZZ[k]] as i32;
                k += 1;
                if v != 0 {
                    if b.read(1)? != 0 && v.abs() & step == 0 {
                        block[ZZ[k - 1]] = coefficient(v + v.signum() * step)?
                    }
                } else if *eob == 0 {
                    if zeros == 0 {
                        block[ZZ[k - 1]] = new as i16;
                        placed = true;
                        break;
                    }
                    zeros -= 1
                }
            }
            if *eob != 0 {
                *eob -= 1;
                break;
            }
            if !placed {
                return Err("invalid JPEG refinement run");
            }
        }
        Ok(())
    }
}
fn marker(s: &mut &[u8]) -> Result<u8> {
    if byte(s)? != 255 {
        return Err("missing JPEG marker");
    }
    loop {
        let m = byte(s)?;
        if m != 255 {
            return Ok(m);
        }
    }
}
#[derive(Default)]
struct Frame {
    w: usize,
    h: usize,
    mh: usize,
    mv: usize,
    progressive: bool,
    rgb: bool,
    adobe_transform: Option<u8>,
    comps: Vec<Component>,
    restart: usize,
    tables: [Option<Huff>; 8],
    quant: [Option<[u16; 64]>; 4],
}
impl Frame {
    fn header(&mut self, mut s: &[u8]) -> Result<()> {
        if !self.comps.is_empty() || byte(&mut s)? != 8 {
            return Err("invalid or unsupported JPEG frame");
        }
        self.h = word(&mut s)?;
        self.w = word(&mut s)?;
        pixels(self.w, self.h)?;
        let count = byte(&mut s)?;
        if !matches!(count, 1 | 3 | 4) || s.len() != count as usize * 3 {
            return Err("unsupported JPEG components");
        }
        let mut units = 0;
        for c in s.chunks_exact(3) {
            let h = (c[1] >> 4) as usize;
            let v = (c[1] & 15) as usize;
            if !(1..=4).contains(&h)
                || !(1..=4).contains(&v)
                || c[2] > 3
                || self.comps.iter().any(|p| p.id == c[0])
            {
                return Err("invalid JPEG component");
            }
            self.mh = self.mh.max(h);
            self.mv = self.mv.max(v);
            units += h * v;
            self.comps.push(Component {
                id: c[0],
                h,
                v,
                q: c[2] as usize,
                stride: 0,
                blocks: Vec::new(),
                precision: [255; 64],
                quant: None,
            })
        }
        if units > 10 {
            return Err("invalid JPEG sampling");
        }
        self.rgb |= self.comps.iter().map(|c| c.id).eq(*b"RGB");
        let cols = self.w.div_ceil(8 * self.mh);
        let rows = self.h.div_ceil(8 * self.mv);
        if cols * rows * units > 4_800_000 {
            return Err("oversized JPEG coefficient buffer");
        }
        for c in &mut self.comps {
            c.stride = cols * c.h
        }
        Ok(())
    }
    fn scan(&mut self, mut hdr: &[u8], s: &mut &[u8]) -> Result<()> {
        let n = byte(&mut hdr)? as usize;
        if n == 0 || n > self.comps.len() || hdr.len() != n * 2 + 3 {
            return Err("invalid JPEG scan count");
        }
        let selectors = take(&mut hdr, n * 2)?;
        let (start, end, high, low) = (hdr[0] as usize, hdr[1] as usize, hdr[2] >> 4, hdr[2] & 15);
        if self.progressive {
            if end > 63
                || start > end
                || (start == 0 && end != 0)
                || (start != 0 && n != 1)
                || low > 13
                || (high != 0 && high != low + 1)
            {
                return Err("invalid progressive JPEG scan");
            }
        } else if (start, end, high, low) != (0, 63, 0, 0) {
            return Err("invalid sequential JPEG scan");
        }
        let (mut cols, mut rows) = (self.w.div_ceil(8 * self.mh), self.h.div_ceil(8 * self.mv));
        let mut scans = Vec::new();
        for sel in selectors.chunks_exact(2) {
            let i = self.comps.iter().position(|c| c.id == sel[0]).ok_or("unknown JPEG component")?;
            let c = &mut self.comps[i];
            let (dc, ac) = ((sel[1] >> 4) as usize, (sel[1] & 15) as usize);
            if dc > 3
                || ac > 3
                || (start != 0 && c.precision[0] == 255)
                || c.precision[start..=end].iter().any(|&p| p != if high == 0 { 255 } else { high })
            {
                return Err("invalid JPEG scan progression");
            }
            c.precision[start..=end].fill(low);
            if c.quant.is_none() {
                c.quant = Some(self.quant[c.q].ok_or("missing JPEG quantization table")?)
            }
            if n == 1 {
                cols = (self.w * c.h).div_ceil(8 * self.mh);
                rows = (self.h * c.v).div_ceil(8 * self.mv)
            }
            scans.push((
                i,
                Scan {
                    dc: self.tables[dc].as_ref(),
                    ac: self.tables[4 + ac].as_ref(),
                    start,
                    end,
                    high,
                    low,
                    progressive: self.progressive,
                },
            ))
        }
        for (i, _) in &scans {
            let c = &mut self.comps[*i];
            if c.blocks.is_empty() {
                c.blocks.reserve_exact((c.stride * rows * if n == 1 { 1 } else { c.v }).min(s.len()));
            }
        }
        let mut bits = Bits { s, bits: 0, n: 0 };
        let mut pred = [0; 4];
        let mut eob = 0;
        for m in 0..cols * rows {
            if m > 0 && self.restart != 0 && m % self.restart == 0 {
                if bits.n >= 8 || eob != 0 || marker(&mut bits.s)? != 208 + ((m / self.restart - 1) % 8) as u8
                {
                    return Err("invalid JPEG restart");
                }
                bits.n = 0;
                pred.fill(0)
            }
            for (i, scan) in &scans {
                let c = &mut self.comps[*i];
                let (nx, ny) = if n == 1 { (1, 1) } else { (c.h, c.v) };
                let base = (m / cols) * ny * c.stride + (m % cols) * nx;
                for dy in 0..ny {
                    for dx in 0..nx {
                        let idx = base + dy * c.stride + dx;
                        if idx >= c.blocks.len() {
                            c.blocks.resize(idx + 1, [0; 64])
                        }
                        scan.block(&mut bits, &mut c.blocks[idx], &mut pred[*i], &mut eob)?
                    }
                }
            }
        }
        if eob != 0 {
            return Err("JPEG EOB exceeds scan");
        }
        if bits.n >= 8 {
            return Err("extra JPEG scan data");
        }
        *s = bits.s;
        Ok(())
    }
}

// Two block rows cover the vertical interpolation footprint at every sampling ratio.
struct Rows {
    width: usize,
    height: usize,
    tag: [usize; 2],
    data: [Vec<f32>; 2],
    map: Vec<(usize, usize, f32)>,
}
fn coord(x: usize, size: usize, factor: usize, max: usize) -> (usize, usize, f32) {
    let v = ((x as f32 + 0.5) * factor as f32 / max as f32 - 0.5).max(0.);
    let i = v as usize;
    (i, (i + 1).min(size - 1), v - i as f32)
}
impl Rows {
    fn new(c: &Component, f: &Frame) -> Self {
        let width = (f.w * c.h).div_ceil(f.mh);
        let height = (f.h * c.v).div_ceil(f.mv);
        let map = if c.h == f.mh || c.h * 2 == f.mh {
            Vec::new()
        } else {
            (0..f.w).map(|x| coord(x, width, c.h, f.mh)).collect()
        };
        Self {
            width,
            height,
            tag: [usize::MAX; 2],
            data: std::array::from_fn(|_| vec![0.; width.next_multiple_of(8) * 8]),
            map,
        }
    }
    #[inline(always)]
    fn row(&mut self, c: &Component, f: &Frame, y: usize, dst: &mut [f32]) -> Result<()> {
        let (a, b, t) = coord(y, self.height, c.v, f.mv);
        for r in [a / 8, b / 8] {
            if self.tag[r % 2] == r {
                continue;
            }
            self.tag[r % 2] = r;
            for j in 0..self.width.div_ceil(8) {
                let block = c.blocks.get(r * c.stride + j).ok_or("incomplete JPEG component")?;
                let quant = c.quant.as_ref().ok_or("missing JPEG quantizer")?;
                let vals = if f.comps.len() == 3 && !f.rgb {
                    samples::idct(block, quant)
                } else {
                    idct(block, &quant.map(f32::from))
                };
                for (line, src) in self.data[r % 2].chunks_exact_mut(self.width.next_multiple_of(8)).zip(vals)
                {
                    line[j * 8..j * 8 + 8].copy_from_slice(&src)
                }
            }
        }
        let line = |i: usize| {
            &self.data[i / 8 % 2]
                [i % 8 * self.width.next_multiple_of(8)..i % 8 * self.width.next_multiple_of(8) + self.width]
        };
        let (u, v) = (line(a), line(b));
        if c.h * 2 == f.mh {
            // Centered 2:1 chroma. Reuse each vertically interpolated value
            // for its left and right output pixels.
            let fancy = c.v * 2 == f.mv && f.comps.len() == 3 && !f.rgb;
            let mut a = u[0] + t * (v[0] - u[0]);
            dst[0] = if fancy { (a + 0.5).floor() } else { a };
            for (pair, (&x, &y)) in dst[1..].chunks_exact_mut(2).zip(u[1..].iter().zip(&v[1..])) {
                let b = x + t * (y - x);
                let left = a * 0.75 + b * 0.25;
                let right = a * 0.25 + b * 0.75;
                // The 4:2:0 triangle filter has weights 9:3:3:1. Round
                // once, alternating the half-way tie as in fancy upsampling.
                pair[0] = if fancy { (left + 7. / 16.).floor() } else { left };
                pair[1] = if fancy { (right + 0.5).floor() } else { right };
                a = b
            }
            if dst.len() % 2 == 0 {
                dst[dst.len() - 1] = if fancy { (a + 7. / 16.).floor() } else { a };
            }
        } else if self.map.is_empty() && t == 0. {
            dst.copy_from_slice(u)
        } else if self.map.is_empty() {
            for i in 0..dst.len() {
                dst[i] = u[i] + t * (v[i] - u[i])
            }
        } else {
            for (p, &(i, j, s)) in dst.iter_mut().zip(&self.map) {
                let top = u[i] + s * (u[j] - u[i]);
                let bottom = v[i] + s * (v[j] - v[i]);
                *p = top + t * (bottom - top)
            }
        }
        Ok(())
    }
}
// Equivalent to (v + 0.5) as u8 for finite inputs. At 2^23 the f32
// spacing is exactly one. Undo rounding up to get truncation. This lets
// LLVM vectorize the three saturating conversions together on SSE2.
#[inline(always)]
fn channel(v: f32) -> u8 {
    const BASE: f32 = 8388608.;
    let x = (v + 0.5).clamp(0., 255.);
    let rounded = x + BASE;
    (rounded.to_bits() as u8).wrapping_sub((rounded - BASE > x) as u8)
}
// Adobe stores inverted CMYK. Its YCCK transform instead encodes ink
// amounts in the first three channels, with K still inverted. This is a
// device-space conversion only, without ICC color management.
fn render_ink(f: &Frame, with_luma: bool) -> Result<(Img, Vec<f32>)> {
    let ycck = match f.adobe_transform {
        Some(0) => false,
        Some(2) => true,
        _ => return Err("unknown four-channel JPEG color transform"),
    };
    let (w, h) = (f.w, f.h);
    let mut px = Vec::with_capacity(3 * w * h);
    let mut luma = Vec::with_capacity(if with_luma { w * h } else { 0 });
    let mut caches: Vec<_> = f.comps.iter().map(|c| Rows::new(c, f)).collect();
    let mut rows: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.; w]);
    for y in 0..h {
        for (i, c) in f.comps.iter().enumerate() {
            caches[i].row(c, f, y, &mut rows[i])?;
        }
        let [first, second, third, black] = &rows;
        for ((&a, &b), (&c, &ink)) in first.iter().zip(second).zip(third.iter().zip(black)) {
            let a = a + 128.;
            let k = (ink + 128.).clamp(0., 255.) / 255.;
            let light = if ycck {
                // Clamp IDCT ringing before the color transform, as a JPEG
                // component is bounded even when a coefficient overshoots.
                let (a, b, c) = (a.clamp(0., 255.), b.clamp(-128., 127.), c.clamp(-128., 127.));
                [255. - (a + 1.402 * c), 255. - (a - 0.344136 * b - 0.714136 * c), 255. - (a + 1.772 * b)]
            } else {
                [a, b + 128., c + 128.]
            };
            let rgb = light.map(|v| v.clamp(0., 255.) * k);
            px.extend(rgb.map(channel));
            if with_luma {
                luma.push(((0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.).clamp(0., 1.));
            }
        }
    }
    Ok((Img { w, h, px }, luma))
}

fn render(f: Frame, with_luma: bool) -> Result<(Img, Vec<f32>)> {
    if f.comps.is_empty() || f.comps.iter().any(|c| c.precision[0] == 255) {
        return Err("missing JPEG scan");
    }
    if f.comps.len() == 4 {
        return render_ink(&f, with_luma);
    }
    let (w, h) = (f.w, f.h);
    let mut px = vec![0; w * h * 3];
    let mut luma = if with_luma { vec![0.; w * h] } else { Vec::new() };
    let render_band = |first: usize, px: &mut [u8], luma: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2 and band slices are disjoint.
            return unsafe { render_avx2(&f, first, px, luma) };
        }
        render_rows(&f, first, px, luma)
    };
    if w * h >= 512 * 1024 && h >= 64 && crate::scheduler::current_num_threads() >= 2 {
        let mid = (h / 2).next_multiple_of(16);
        let (top, bottom) = px.split_at_mut(3 * mid * w);
        let (y0, y1) = luma.split_at_mut(if with_luma { mid * w } else { 0 });
        let (a, b) = crate::scheduler::join(|| render_band(0, top, y0), || render_band(mid, bottom, y1));
        a?;
        b?;
    } else {
        render_band(0, &mut px, &mut luma)?;
    }
    Ok((Img { w, h, px }, luma))
}

// Keep the scalar and vectorized implementations on the same arithmetic path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn render_avx2(f: &Frame, first: usize, px: &mut [u8], luma: &mut [f32]) -> Result<()> {
    render_rows(f, first, px, luma)
}

#[inline(always)]
fn render_rows(f: &Frame, first: usize, px: &mut [u8], luma: &mut [f32]) -> Result<()> {
    let w = f.w;
    let h = px.len() / (3 * w);
    let with_luma = !luma.is_empty();
    // Some cameras and encoders store monochrome pictures as YCbCr. A
    // component with no coefficients contributes zero at every sampling ratio.
    let mut caches: Vec<_> = f
        .comps
        .iter()
        .map(|c| c.blocks.iter().any(|block| *block != [0; 64]).then(|| Rows::new(c, f)))
        .collect();
    let mut rows: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; w]);
    let mut channels = vec![0u32; w];
    for y in 0..h {
        for (i, c) in f.comps.iter().enumerate() {
            if let Some(cache) = &mut caches[i] {
                cache.row(c, f, first + y, &mut rows[i])?;
            }
        }
        if !(f.rgb && f.comps.len() == 3) {
            let [a, b, c] = &rows;
            let out = &mut px[y * w * 3..(y + 1) * w * 3];
            if f.comps.len() == 1 {
                for (p, &v) in channels.iter_mut().zip(a) {
                    *p = u32::from(channel(v + 128.)) * 0x010101;
                }
                if with_luma {
                    for (l, &v) in luma[y * w..(y + 1) * w].iter_mut().zip(a) {
                        *l = (v + 128.).clamp(0., 255.) / 255.;
                    }
                }
            } else {
                let pixels = a.iter().zip(b).zip(c).map(|((&a, &b), &c)| samples::pixel(a, b, c));
                if with_luma {
                    for ((p, l), pixel) in channels.iter_mut().zip(&mut luma[y * w..(y + 1) * w]).zip(pixels)
                    {
                        (*p, *l) = pixel;
                    }
                } else {
                    for (p, (rgb, _)) in channels.iter_mut().zip(pixels) {
                        *p = rgb;
                    }
                }
            }
            // Pack four 24-bit pixels into three little-endian words.
            for (dst, p) in out.chunks_exact_mut(12).zip(channels.chunks_exact(4)) {
                dst[..4].copy_from_slice(&(p[0] | p[1] << 24).to_le_bytes());
                dst[4..8].copy_from_slice(&(p[1] >> 8 | p[2] << 16).to_le_bytes());
                dst[8..].copy_from_slice(&(p[2] >> 16 | p[3] << 8).to_le_bytes());
            }
            let tail = w / 4 * 4;
            for (p, &v) in out[3 * tail..].chunks_exact_mut(3).zip(&channels[tail..]) {
                p.copy_from_slice(&v.to_le_bytes()[..3]);
            }
            continue;
        }
        for (x, ((&red, &green), &blue)) in
            rows[0][..w].iter().zip(&rows[1][..w]).zip(&rows[2][..w]).enumerate()
        {
            let (a, b, c) = (red + 128., green, blue);
            let (r, g, b) = (a, b + 128., c + 128.);
            let l = 0.299 * r + 0.587 * g + 0.114 * b;
            let i = y * w + x;
            px[3 * i..3 * i + 3].copy_from_slice(&[(r + 0.5) as u8, (g + 0.5) as u8, (b + 0.5) as u8]);
            if with_luma {
                luma[i] = l.clamp(0., 255.) / 255.
            }
        }
    }
    Ok(())
}
pub(super) fn decode(mut s: &[u8], luma: bool) -> Result<(Img, Vec<f32>)> {
    let mut f = Frame::default();
    loop {
        let tag = marker(&mut s)?;
        if tag == 217 {
            return render(f, luma);
        }
        let len = word(&mut s)?.checked_sub(2).ok_or("invalid JPEG segment length")?;
        let mut d = take(&mut s, len)?;
        match tag {
            192..=194 => {
                f.progressive = tag == 194;
                f.header(d)?
            }
            196 => {
                while !d.is_empty() {
                    let id = byte(&mut d)? as usize;
                    if id & !0x13 != 0 {
                        return Err("invalid JPEG Huffman index");
                    }
                    f.tables[(id >> 4) * 4 + (id & 3)] =
                        Some(Huff::parse(&mut d, id >= 16 && !f.progressive)?)
                }
            }
            219 => {
                while !d.is_empty() {
                    let id = byte(&mut d)? as usize;
                    if id & !0x13 != 0 {
                        return Err("invalid JPEG quantization index");
                    }
                    let mut q = [0; 64];
                    for i in ZZ {
                        let v = &mut q[i];
                        *v = if id < 16 { byte(&mut d)? as u16 } else { word(&mut d)? as u16 };
                        if *v == 0 {
                            return Err("zero JPEG quantizer");
                        }
                    }
                    f.quant[id & 3] = Some(q)
                }
            }
            221 if len == 2 => f.restart = word(&mut d)?,
            218 => f.scan(d, &mut s)?,
            238 if d.starts_with(b"Adobe") && d.len() >= 12 => {
                f.adobe_transform = Some(d[11]);
                f.rgb = d[11] == 0;
            }
            224..=239 | 254 => (),
            _ => return Err("unsupported JPEG marker"),
        }
    }
}

#[cfg(test)]
mod tests;
