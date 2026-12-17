use super::*;
fn crc(data: &[u8]) -> u32 {
    // Slicing by eight removes the byte-to-byte dependency in the inner loop.
    static TABLE: std::sync::LazyLock<[[u32; 256]; 8]> = std::sync::LazyLock::new(|| {
        let mut t = [[0u32; 256]; 8];
        for i in 0..256 {
            let mut x = i as u32;
            for row in &mut t {
                for _ in 0..8 {
                    x = (x >> 1) ^ if x & 1 == 1 { 0xedb88320 } else { 0 };
                }
                row[i] = x;
            }
        }
        t
    });
    let t = &*TABLE;
    let mut v = !0u32;
    let mut blocks = data.chunks_exact(8);
    for b in &mut blocks {
        let a = (v ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]])).to_le_bytes();
        v = t[7][a[0] as usize]
            ^ t[6][a[1] as usize]
            ^ t[5][a[2] as usize]
            ^ t[4][a[3] as usize]
            ^ t[3][b[4] as usize]
            ^ t[2][b[5] as usize]
            ^ t[1][b[6] as usize]
            ^ t[0][b[7] as usize];
    }
    for &x in blocks.remainder() {
        v = t[0][(v as u8 ^ x) as usize] ^ (v >> 8);
    }
    !v
}
fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend((data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend(tag);
    out.extend(data);
    out.extend(crc(&out[start..]).to_be_bytes())
}
pub fn encode(px: &[u8], w: usize, h: usize, ch: usize) -> Result<Vec<u8>> {
    if !matches!(ch, 1 | 3) || pixels(w, h)? * ch != px.len() {
        return Err("invalid PNG input");
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = [0; 13];
    header[..4].copy_from_slice(&(w as u32).to_be_bytes());
    header[4..8].copy_from_slice(&(h as u32).to_be_bytes());
    header[8] = 8;
    header[9] = (ch - 1) as u8;
    chunk(&mut out, b"IHDR", &header);
    let mut data = Vec::with_capacity(px.len() + h);
    for row in px.chunks_exact(w * ch) {
        data.push(1);
        data.extend(&row[..ch]);
        data.extend(row[ch..].iter().zip(row).map(|(&a, &b)| a.wrapping_sub(b)))
    }
    chunk(&mut out, b"IDAT", &deflate::compress(&data));
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    // The nearest predictor switches at the two trisection points.
    let lo = a.min(b);
    let hi = a.max(b);
    let t = 3 * c as i32 - a as i32 - b as i32;
    if t <= lo as i32 {
        hi
    } else if t >= hi as i32 {
        lo
    } else {
        c
    }
}

fn rgb_filter<const FILTER: u8>(row: &mut [u8], prev: &[u8]) {
    let mut left = [0u8; 3];
    let mut corner = [0u8; 3];
    for (pixel, above) in row.chunks_exact_mut(3).zip(prev.chunks_exact(3)) {
        for i in 0..3 {
            let prediction = match FILTER {
                1 => left[i],
                3 => ((left[i] as u16 + above[i] as u16) >> 1) as u8,
                _ => paeth(left[i], above[i], corner[i]),
            };
            left[i] = pixel[i].wrapping_add(prediction);
            pixel[i] = left[i];
            corner[i] = above[i];
        }
    }
}
fn unfilter(row: &mut [u8], prev: &[u8], step: usize, filter: u8) -> Result<()> {
    if filter == 0 {
        return Ok(());
    }
    if step == 3 && matches!(filter, 1 | 3 | 4) {
        match filter {
            1 => rgb_filter::<1>(row, prev),
            3 => rgb_filter::<3>(row, prev),
            _ => rgb_filter::<4>(row, prev),
        }
        return Ok(());
    }
    if filter == 1 {
        for i in step..row.len() {
            row[i] = row[i].wrapping_add(row[i - step]);
        }
        return Ok(());
    }
    if filter == 2 {
        for (v, &b) in row.iter_mut().zip(prev) {
            *v = v.wrapping_add(b)
        }
        return Ok(());
    }
    if filter == 4 {
        for i in 0..step {
            row[i] = row[i].wrapping_add(prev[i])
        }
        for i in step..row.len() {
            row[i] = row[i].wrapping_add(paeth(row[i - step], prev[i], prev[i - step]))
        }
        return Ok(());
    }
    if filter != 3 {
        return Err("invalid PNG filter");
    }
    for i in 0..row.len() {
        let a = if i >= step { row[i - step] } else { 0 };
        let b = prev[i];
        row[i] = row[i].wrapping_add(((a as u16 + b as u16) / 2) as u8)
    }
    Ok(())
}
const ADAM7: [[usize; 4]; 7] =
    [[0, 0, 8, 8], [4, 0, 8, 8], [0, 4, 4, 8], [2, 0, 4, 4], [0, 2, 2, 4], [1, 0, 2, 2], [0, 1, 1, 2]];
fn check_idats(mut idats: &[u8]) -> Result<()> {
    while !idats.is_empty() {
        let n = long(&mut idats)?;
        if crc(take(&mut idats, n.checked_add(4).ok_or("PNG chunk overflow")?)?) as usize != long(&mut idats)?
        {
            return Err("PNG CRC mismatch");
        }
    }
    Ok(())
}

// Overlap inflation with validation and reconstruction for large RGB8 images.
// Only whole rows are sent, and the worker checks Adler before returning pixels.
fn rgb_pipeline(
    idats: &[u8],
    compressed: &[u8],
    w: usize,
    h: usize,
    with_luma: bool,
) -> Option<Result<(Img, Vec<f32>)>> {
    let stride = 3 * w + 1;
    let batch = (196608 / stride).max(1) * stride;
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4);
        let worker = std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                check_idats(idats)?;
                let mut px = Vec::with_capacity((3 * w * h).min(4 << 20));
                let mut luma = if with_luma { Vec::with_capacity((w * h).min(2 << 20)) } else { Vec::new() };
                let zero = vec![0; 3 * w];
                let mut checksum = 1;
                for mut bytes in rx {
                    checksum = deflate::update_adler(checksum, &bytes);
                    for raw in bytes.chunks_exact_mut(stride) {
                        let (filter, row) = raw.split_first_mut().ok_or("missing PNG row filter")?;
                        let prev = if px.is_empty() { &zero[..] } else { &px[px.len() - 3 * w..] };
                        unfilter(row, prev, 3, *filter)?;
                        px.extend_from_slice(row);
                        if with_luma {
                            luma.extend(row.chunks_exact(3).map(|c| {
                                (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.
                            }));
                        }
                    }
                }
                if px.len() != 3 * w * h || checksum.to_be_bytes() != compressed[compressed.len() - 4..] {
                    return Err("invalid zlib size or checksum");
                }
                Ok((Img { w, h, px }, luma))
            })
            .ok()?;
        let result = deflate::inflate_batches(compressed, stride * h, batch, |bytes| {
            tx.send(bytes.to_vec()).map_err(|_| "PNG filter failed")
        });
        drop(tx);
        let decoded = worker.join().unwrap_or(Err("PNG worker failed"));
        Some(result.and(decoded))
    })
}
pub(super) fn decode(mut s: &[u8], with_luma: bool) -> Result<(Img, Vec<f32>)> {
    let mut idats = &s[..0];
    let mut idat_start = s;
    let mut pal = None;
    let mut compressed = Vec::new();
    let mut header = None;
    let mut idat = false;
    let mut ended = false;
    loop {
        let chunk_start = s;
        let n = long(&mut s)?;
        let raw = take(&mut s, n.checked_add(4).ok_or("PNG chunk overflow")?)?;
        let expected = long(&mut s)?;
        if &raw[..4] != b"IDAT" && crc(raw) as usize != expected {
            return Err("PNG CRC mismatch");
        }
        let (tag, data) = raw.split_at(4);
        if header.is_none() && tag != b"IHDR" {
            return Err("missing PNG header");
        }
        if idat && tag != b"IDAT" {
            ended = true
        }
        match tag {
            b"IHDR" if header.is_none() && n == 13 => header = Some(data),
            b"PLTE" if !idat && pal.is_none() && n > 0 && n <= 768 && n % 3 == 0 => pal = Some(data),
            b"IDAT" if !ended => {
                if !idat {
                    idat_start = chunk_start;
                    compressed.reserve(chunk_start.len().min(4 << 20));
                }
                idats = &idat_start[..idat_start.len() - s.len()];
                idat = true;
                compressed.extend_from_slice(data)
            }
            b"IEND" if idat && n == 0 => break,
            _ if tag[0] & 32 != 0 => (),
            _ => return Err("invalid or unsupported PNG chunk"),
        }
    }
    let mut header = header.ok_or("missing PNG header")?;
    let (w, h) = (long(&mut header)?, long(&mut header)?);
    let count = pixels(w, h)?;
    let depth = header[0] as usize;
    let kind = header[1];
    let channels = match (kind, depth) {
        (0, 1 | 2 | 4 | 8 | 16) => 1,
        (2, 8 | 16) => 3,
        (3, 1 | 2 | 4 | 8) if pal.is_some() => 1,
        (4, 8 | 16) => 2,
        (6, 8 | 16) => 4,
        _ => return Err("invalid PNG color type or depth"),
    };
    if header[2] != 0 || header[3] != 0 || header[4] > 1 {
        return Err("unsupported PNG method");
    }
    let passes = if header[4] == 1 { &ADAM7[..] } else { &[[0, 0, 1, 1]][..] };
    let bpp = channels * depth;
    let mut size = 0;
    for &[x, y, dx, dy] in passes {
        if x < w && y < h {
            size += ((bpp * (w - x).div_ceil(dx)).div_ceil(8) + 1) * (h - y).div_ceil(dy)
        }
    }
    if size >= 1 << 20
        && kind == 2
        && depth == 8
        && header[4] == 0
        && crate::scheduler::current_num_threads() > 1
    {
        if let Some(result) = rgb_pipeline(idats, &compressed, w, h, with_luma) {
            return result;
        }
    }
    check_idats(idats)?;
    let raw = deflate::inflate(&compressed, size)?;
    drop(compressed);
    let mut data = raw.as_slice();
    let mut px = vec![0; count * 3];
    let mut luma = if with_luma { vec![0.; count] } else { Vec::new() };
    for &[x0, y0, dx, dy] in passes {
        if x0 >= w || y0 >= h {
            continue;
        }
        let len = (bpp * (w - x0).div_ceil(dx)).div_ceil(8);
        let mut prev = vec![0; len];
        let mut row = vec![0; len];
        for y in (y0..h).step_by(dy) {
            let filter = byte(&mut data)?;
            row.copy_from_slice(take(&mut data, len)?);
            unfilter(&mut row, &prev, bpp.div_ceil(8), filter)?;
            if depth == 8 && kind == 2 && dx == 1 && x0 == 0 {
                px[3 * y * w..3 * (y + 1) * w].copy_from_slice(&row);
                if with_luma {
                    for (out, c) in luma[y * w..(y + 1) * w].iter_mut().zip(row.chunks_exact(3)) {
                        *out = (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.;
                    }
                }
                std::mem::swap(&mut row, &mut prev);
                continue;
            }
            for (i, x) in (x0..w).step_by(dx).enumerate() {
                let dst = y * w + x;
                let rgb = &mut px[dst * 3..dst * 3 + 3];
                let bit = i * bpp;
                let v = &row[bit / 8..];
                let first =
                    if depth < 8 { (v[0] >> (8 - depth - bit % 8)) & ((1 << depth) - 1) } else { v[0] };
                if kind == 3 {
                    let j = first as usize * 3;
                    rgb.copy_from_slice(
                        pal.ok_or("indexed PNG requires a palette")?
                            .get(j..j + 3)
                            .ok_or("PNG palette index out of range")?,
                    )
                } else if channels < 3 {
                    rgb.fill(if depth < 8 { first * (255 / ((1 << depth) - 1)) } else { first })
                } else if depth == 8 {
                    rgb.copy_from_slice(&v[..3])
                } else {
                    rgb.copy_from_slice(&[v[0], v[2], v[4]])
                }
                if with_luma {
                    let sample = |k: usize| {
                        if depth == 16 {
                            let j = if channels < 3 { 0 } else { 2 * k };
                            u16::from_be_bytes([v[j], v[j + 1]]) as f32 / 65535.
                        } else {
                            rgb[k] as f32 / 255.
                        }
                    };
                    luma[dst] = 0.299 * sample(0) + 0.587 * sample(1) + 0.114 * sample(2)
                }
            }
            std::mem::swap(&mut row, &mut prev)
        }
    }
    Ok((Img { w, h, px }, luma))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_large_rgb_checks_pixels_luma_crc_and_adler() {
        let (w, h) = (701, 509);
        let pixels: Vec<u8> = (0..w * h * 3).map(|i| (i * 29 ^ (i / 17)) as u8).collect();
        let png = encode(&pixels, w, h, 3).unwrap();
        let mut stream = png[41..png.len() - 16].to_vec();
        let split = |data: &[u8]| {
            let mut out = png[8..33].to_vec();
            for part in data.chunks(421) {
                chunk(&mut out, b"IDAT", part);
            }
            chunk(&mut out, b"IEND", &[]);
            out
        };
        let mut input = split(&stream);
        let (img, y) = decode(&input, true).unwrap();
        assert_eq!(img.px, pixels);
        assert_eq!(y.len(), w * h);
        for (c, actual) in pixels.chunks_exact(3).zip(y) {
            let expected = (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.;
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        let (plain, none) = decode(&input, false).unwrap();
        assert_eq!(plain.px, pixels);
        assert!(none.is_empty());
        input[25 + 8 + 421] ^= 1;
        assert!(decode(&input, true).is_err());
        let last = stream.len() - 1;
        stream[last] ^= 1;
        assert!(decode(&split(&stream), true).is_err());
        assert!(decode(&split(&stream[..5]), true).is_err());
    }

    #[test]
    fn paeth_matches_reference_including_ties() {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                for c in 0..=255u8 {
                    let x = b as i32 - c as i32;
                    let y = a as i32 - c as i32;
                    let (pa, pb, pc) = (x.abs(), y.abs(), (x + y).abs());
                    let expected = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    assert_eq!(paeth(a, b, c), expected);
                }
            }
        }
    }
}
