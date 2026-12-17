//! RFC 1950/1951. The image layout supplies an exact output bound.
use super::Result;
const LENGTH: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195,
    227, 258,
];
fn extra(i: usize) -> usize {
    if i == 28 {
        0
    } else {
        (i / 4).saturating_sub(1)
    }
}
fn distance(i: usize) -> (usize, usize) {
    if i < 4 {
        return (i + 1, 0);
    }
    let bits = i / 2 - 1;
    (1 + ((2 + i % 2) << bits), bits)
}
fn adler(data: &[u8]) -> u32 {
    update_adler(1, data)
}
pub(super) fn update_adler(state: u32, data: &[u8]) -> u32 {
    let (mut a, mut b) = (state & 65535, state >> 16);
    for block in data.chunks(5552) {
        // Sum 16 independent columns, then account for their positions in each row.
        let mut columns = [0u32; 16];
        let mut sums = [0u32; 16];
        let mut rows = block.chunks_exact(16);
        for row in &mut rows {
            for i in 0..16 {
                sums[i] += columns[i];
                columns[i] += row[i] as u32;
            }
        }
        b += (block.len() / 16 * 16) as u32 * a;
        for i in 0..16 {
            b += 16 * sums[i] + (16 - i as u32) * columns[i];
            a += columns[i];
        }
        for &x in rows.remainder() {
            a += x as u32;
            b += a
        }
        a %= 65521;
        b %= 65521
    }
    b << 16 | a
}
struct Bits<'a> {
    s: &'a [u8],
    pos: usize,
}
impl Bits<'_> {
    fn peek(&self) -> usize {
        let i = self.pos / 8;
        let val = if let Some(b) = self.s[i..].first_chunk::<4>() {
            u32::from_le_bytes(*b)
        } else {
            self.s[i..].iter().rev().fold(0, |a, &b| a << 8 | b as u32)
        };
        (val >> (self.pos % 8)) as usize
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        self.pos += n;
        if self.pos > self.s.len() * 8 {
            Err("truncated DEFLATE stream")
        } else {
            Ok(())
        }
    }
    fn read(&mut self, n: usize) -> Result<usize> {
        let v = self.peek() & ((1 << n) - 1);
        self.skip(n)?;
        Ok(v)
    }
}
fn length_entry(a: u32) -> u32 {
    let sym = a >> 4;
    if !(257..=285).contains(&sym) {
        return 0;
    }
    let i = sym as usize - 257;
    (LENGTH[i] as u32) << 12 | (extra(i) as u32) << 8 | (a & 15)
}
struct Huff(Vec<u16>);
impl Huff {
    fn new(lens: &[usize]) -> Result<Self> {
        let max = *lens.iter().max().unwrap_or(&0);
        let mut t = vec![0; 1 << max];
        let mut code = 0usize;
        for n in 1..=max {
            code *= 2;
            if n > 1 {
                let half = 1 << (n - 1);
                t.copy_within(..half, half);
            }
            for (sym, &len) in lens.iter().enumerate() {
                if len != n {
                    continue;
                }
                if code >= 1 << n {
                    return Err("oversubscribed DEFLATE tree");
                }
                let rev = code.reverse_bits() >> (usize::BITS - n as u32);
                t[rev] = (sym * 16 + n) as u16;
                code += 1
            }
        }
        if max > 1 && code != 1 << max {
            return Err("incomplete DEFLATE tree");
        }
        Ok(Self(t))
    }

    fn fast(&self) -> Vec<u32> {
        // Bits 0..4 count consumed bits. Bits 4..6 count literals in the
        // upper half. For matches instead, bit 6 flags a preceding literal
        // in the top byte, bits 8..12 give extra bits and 12..21 the base.
        // Zero defers long codes, invalid codes and end markers to the full table.
        let len = self.0.len().min(4096);
        self.0[..len]
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                let a = a as u32;
                let n = a & 15;
                if (1 << n) > len {
                    return 0;
                }
                if a == 0 || a >= 4096 {
                    return length_entry(a);
                }
                let b = self.0[i >> n] as u32;
                let total = n + (b & 15);
                if (1 << total) <= len && (257..=285).contains(&(b >> 4)) {
                    ((a >> 4) << 24) | 64 | (length_entry(b) + n)
                } else if b != 0 && b < 4096 && (1 << total) <= len {
                    ((b >> 4) << 24) | ((a >> 4) << 16) | 32 | total
                } else {
                    ((a >> 4) << 16) | 16 | n
                }
            })
            .collect()
    }
    fn symbol(&self, b: &mut Bits) -> Result<usize> {
        let packed = self.0[b.peek() & (self.0.len() - 1)] as usize;
        if packed == 0 {
            return Err("invalid DEFLATE code");
        }
        b.skip(packed & 15)?;
        Ok(packed >> 4)
    }
}
fn dynamic(b: &mut Bits) -> Result<(Huff, Huff)> {
    let nl = b.read(5)? + 257;
    let nd = b.read(5)? + 1;
    if nl > 286 || nd > 30 {
        return Err("invalid DEFLATE table size");
    }
    let mut sizes = [0; 19];
    for &i in [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15].iter().take(4 + b.read(4)?) {
        sizes[i] = b.read(3)?
    }
    let tree = Huff::new(&sizes)?;
    let mut lens = Vec::with_capacity(nl + nd);
    while lens.len() < nl + nd {
        let (len, count) = match tree.symbol(b)? {
            16 => (*lens.last().ok_or("missing previous length")?, 3 + b.read(2)?),
            17 => (0, 3 + b.read(3)?),
            18 => (0, 11 + b.read(7)?),
            x => (x, 1),
        };
        if lens.len() + count > nl + nd {
            return Err("DEFLATE length overrun");
        }
        lens.resize(lens.len() + count, len)
    }
    if lens[256] == 0 {
        return Err("missing DEFLATE end code");
    }
    Ok((Huff::new(&lens[..nl])?, Huff::new(&lens[nl..])?))
}
pub(super) fn inflate(s: &[u8], size: usize) -> Result<Vec<u8>> {
    inflate_batches(s, size, 0, |_| Ok(()))
}

// In streaming mode the receiver validates Adler while processing the batches.
// The returned vector then contains only the retained history and final tail.
pub(super) fn inflate_batches(
    s: &[u8],
    size: usize,
    batch: usize,
    mut emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<Vec<u8>> {
    let mut released = 0;
    let mut retained = 0;
    if s.len() < 6
        || s.len() > usize::MAX / 8
        || s[0] & 15 != 8
        || s[0] > 120
        || s[1] & 32 != 0
        || u16::from_be_bytes([s[0], s[1]]) % 31 != 0
    {
        return Err("invalid zlib header");
    }
    let mut b = Bits { s: &s[2..s.len() - 4], pos: 0 };
    let mut out = Vec::with_capacity(size.min(1 << 20));
    let mut fixed = None;
    // Retain only the 32 KiB history required by DEFLATE after batches leave.
    let mut flush = |out: &mut Vec<u8>, released: &mut usize| -> Result<()> {
        if batch != 0 && out.len() - retained >= batch {
            let end = retained + (out.len() - retained) / batch * batch;
            emit(&out[retained..end])?;
            let drop = end.saturating_sub(32768);
            out.copy_within(drop.., 0);
            out.truncate(out.len() - drop);
            *released += drop;
            retained = end - drop;
        }
        Ok(())
    };
    loop {
        let last = b.read(1)?;
        let kind = b.read(2)?;
        if kind == 0 {
            b.pos = b.pos.next_multiple_of(8);
            let n = b.read(16)?;
            if b.read(16)? != 65535 - n || n > size - released - out.len() {
                return Err("invalid stored block");
            }
            let i = b.pos / 8;
            b.skip(8 * n)?;
            out.extend_from_slice(&b.s[i..i + n])
        } else {
            let tables;
            let (lit, dist) = match kind {
                1 => {
                    if let Some(table) = &fixed {
                        table
                    } else {
                        let mut lens = [8; 288];
                        lens[144..256].fill(9);
                        lens[256..280].fill(7);
                        &*fixed.insert((Huff::new(&lens)?, Huff::new(&[5; 32])?))
                    }
                }
                2 => {
                    tables = dynamic(&mut b)?;
                    &tables
                }
                _ => return Err("reserved DEFLATE block"),
            };
            // Empty blocks need no scratch output or paired lookup table.
            if lit.0[b.peek() & (lit.0.len() - 1)] >> 4 == 256 {
                lit.symbol(&mut b)?;
                if last != 0 {
                    break;
                }
                continue;
            }
            let fast = lit.fast();

            loop {
                if b.pos / 8 + 8 <= b.s.len() && size - released - out.len() >= 261 {
                    // A 64-bit load leaves at least 57 bits. A complete
                    // length/distance pair uses at most 15 + 5 + 15 + 13.
                    let mut pos = out.len();
                    out.resize((size - released).min(pos + 131072), 0);
                    while b.pos / 8 + 8 <= b.s.len() && pos + 261 <= out.len() {
                        let i = b.pos / 8;
                        let mut window =
                            u64::from_le_bytes(*b.s[i..].first_chunk().ok_or("truncated DEFLATE block")?)
                                >> (b.pos % 8);
                        let mut entry = fast[window as usize & (fast.len() - 1)];
                        if entry & 48 != 0 {
                            out[pos..pos + 2].copy_from_slice(&((entry >> 16) as u16).to_le_bytes());
                            pos += ((entry >> 4) & 3) as usize;
                            b.pos += (entry & 15) as usize;
                            window >>= entry & 15;
                            entry = fast[window as usize & (fast.len() - 1)];
                            if entry & 48 != 0 {
                                out[pos..pos + 2].copy_from_slice(&((entry >> 16) as u16).to_le_bytes());
                                pos += ((entry >> 4) & 3) as usize;
                                b.pos += (entry & 15) as usize;
                                continue;
                            }
                            // A compact length code uses at most 12 bits, so
                            // even after a literal pair, 12+5+15+13 bits fit.
                            if entry == 0 {
                                continue;
                            }
                        }
                        if entry == 0 {
                            let code = lit.0[window as usize & (lit.0.len() - 1)];
                            if code != 0 && code < 4096 {
                                out[pos] = (code >> 4) as u8;
                                pos += 1;
                                b.pos += (code & 15) as usize;
                                continue;
                            }
                            entry = length_entry(code as u32);
                            if entry == 0 {
                                break;
                            }
                        }
                        out[pos] = (entry >> 24) as u8;
                        pos += ((entry >> 6) & 1) as usize;
                        window >>= entry & 15;
                        let e = ((entry >> 8) & 15) as usize;
                        let n = ((entry >> 12) & 511) as usize + (window as usize & ((1 << e) - 1));
                        window >>= e;
                        let code = dist.0[window as usize & (dist.0.len() - 1)] as usize;
                        if code == 0 || code >> 4 > 29 {
                            return Err("invalid DEFLATE distance");
                        }
                        // Decode the packed distance directly, keeping extra-bit
                        // count independent of the base computation.
                        let bits = (code >> 5).saturating_sub(1);
                        let base =
                            if code < 64 { 1 + (code >> 4) } else { 1 + ((2 + ((code >> 4) & 1)) << bits) };
                        let d = base + ((window as usize >> (code & 15)) & ((1 << bits) - 1));
                        b.pos += (entry & 15) as usize + e + (code & 15) + bits;
                        if d > pos {
                            return Err("invalid DEFLATE match");
                        }
                        if n <= 16 && d >= n {
                            out.copy_within(pos - d..pos - d + 16, pos);
                        } else if d >= n {
                            out.copy_within(pos - d..pos - d + n, pos);
                        } else if d == 1 {
                            let v = out[pos - 1];
                            out[pos..pos + n].fill(v);
                        } else {
                            for k in pos..pos + n {
                                out[k] = out[k - d];
                            }
                        }
                        pos += n;
                    }
                    out.truncate(pos);
                    flush(&mut out, &mut released)?;
                }
                match lit.symbol(&mut b)? {
                    x @ 0..=255 if released + out.len() < size => out.push(x as u8),
                    256 => break,
                    x @ 257..=285 => {
                        let i = x - 257;
                        let n = LENGTH[i] + b.read(extra(i))?;
                        let j = dist.symbol(&mut b)?;
                        if j > 29 {
                            return Err("invalid DEFLATE distance");
                        }
                        let (base, bits) = distance(j);
                        let d = base + b.read(bits)?;
                        if d > out.len() || n > size - released - out.len() {
                            return Err("invalid DEFLATE match");
                        }
                        if d == 1 {
                            out.resize(out.len() + n, out[out.len() - 1])
                        } else if d >= n {
                            let i = out.len() - d;
                            out.extend_from_within(i..i + n)
                        } else {
                            for _ in 0..n {
                                out.push(out[out.len() - d])
                            }
                        }
                    }
                    _ => return Err("invalid DEFLATE literal or output size"),
                }
            }
        }
        flush(&mut out, &mut released)?;
        if last != 0 {
            break;
        }
    }
    if b.pos.div_ceil(8) != b.s.len()
        || released + out.len() != size
        || (batch == 0 && adler(&out).to_be_bytes() != s[s.len() - 4..])
    {
        return Err("invalid zlib size or checksum");
    }
    if batch != 0 {
        emit(&out[retained..])?;
    }
    Ok(out)
}
struct Writer {
    data: Vec<u8>,
    bits: usize,
    n: usize,
}
impl Writer {
    fn put(&mut self, x: usize, n: usize) {
        self.bits |= x << self.n;
        self.n += n;
        while self.n >= 8 {
            self.data.push(self.bits as u8);
            self.n -= 8;
            self.bits >>= 8
        }
    }
    fn code(&mut self, x: usize, n: usize) {
        self.put(x.reverse_bits() >> (usize::BITS - n as u32), n)
    }
    fn lit(&mut self, x: usize) {
        match x {
            0..=143 => self.code(x + 48, 8),
            144..=255 => self.code(x + 256, 9),
            256..=279 => self.code(x - 256, 7),
            _ => self.code(x - 88, 8),
        }
    }
}
/// One hash probe per literal keeps encoding linear even on repetitive masks.
pub(super) fn compress(s: &[u8]) -> Vec<u8> {
    let mut w = Writer { data: vec![120, 1], bits: 0, n: 0 };
    w.put(3, 3);
    let mut prev = vec![usize::MAX; 65536];
    let mut i = 0;
    while i < s.len() {
        if i + 3 <= s.len() {
            let key = u32::from_le_bytes([s[i], s[i + 1], s[i + 2], 0]).wrapping_mul(2654435761) >> 16;
            let p = std::mem::replace(&mut prev[key as usize], i);
            if p < i && i - p <= 32768 {
                let mut n = 0;
                while n < (s.len() - i).min(258) && s[p + n] == s[i + n] {
                    n += 1
                }
                if n >= 3 {
                    let k = LENGTH.partition_point(|&v| v <= n) - 1;
                    w.lit(k + 257);
                    w.put(n - LENGTH[k], extra(k));
                    let d = i - p;
                    let j = if d <= 4 {
                        d - 1
                    } else {
                        let l = (d - 1).ilog2() as usize;
                        2 * l + (((d - 1) >> (l - 1)) & 1)
                    };
                    let (base, bits) = distance(j);
                    w.code(j, 5);
                    w.put(d - base, bits);
                    i += n;
                    continue;
                }
            }
        }
        w.lit(s[i] as usize);
        i += 1
    }
    w.lit(256);
    w.put(0, 7);
    w.data.extend(adler(s).to_be_bytes());
    w.data
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adler_block_edges_and_streaming() {
        let mut data = vec![255; 5552 * 3 + 17];
        for (i, x) in data[5552..].iter_mut().enumerate() {
            *x = i as u8;
        }
        let (mut a, mut b) = (1u32, 0u32);
        for &x in &data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        for n in [1, 15, 16, 17, 5551, 5552, 5553, data.len()] {
            assert_eq!(data.chunks(n).fold(1, update_adler), b << 16 | a);
        }
    }
}
