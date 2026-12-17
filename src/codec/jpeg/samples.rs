//! Eight-bit component reconstruction for YCbCr. Use the same Q12 IDCT
//! rounding as the original decoder so the pixels used for stereo and the
//! RGB-derived feature pyramid agree down to the last bit.

type Block = [[i32; 8]; 8];

// Full-range BT.601 with the reference decoder's 16-bit coefficients.
// For byte samples the products are exact in f32 and none of the three
// offsets lands on a half-integer. At 2^23 one ULP is one channel level.
#[inline(always)]
pub(super) fn pixel(y: f32, cb: f32, cr: f32) -> (u32, f32) {
    const BASE: f32 = 8388608.;
    let byte = |x: f32| x.clamp(0., 255.) + BASE;
    let y = y + 128.;
    let r = byte(y + cr * (91881. / 65536.));
    let g = byte(y - (cb * (22554. / 65536.) + cr * (46802. / 65536.)));
    let b = byte(y + cb * (116130. / 65536.));
    let packed = (r.to_bits() & 255) | (g.to_bits() & 255) << 8 | (b.to_bits() & 255) << 16;
    let luma = (0.299 * (r - BASE) + 0.587 * (g - BASE) + 0.114 * (b - BASE)) / 255.;
    (packed, luma)
}

// Factor the Q12 cosine rotations into common terms. Transposing on write
// makes both passes operate on eight contiguous lanes at a time.
#[inline(always)]
fn pass<const ROUND: i32, const SHIFT: u32>(src: Block) -> Block {
    let [a, b, c, d, e, f, g, h] = src;
    let mut dst = [[0; 8]; 8];
    for k in 0..8 {
        let sum = ((a[k] + e[k]) << 12) + ROUND;
        let diff = ((a[k] - e[k]) << 12) + ROUND;
        let cg = 2217 * (c[k] + g[k]);
        let u = cg + 3135 * c[k];
        let v = cg - 7567 * g[k];
        let even = [sum + u, diff + v, diff - v, sum - u];
        let (b, d, f, h) = (b[k], d[k], f[k], h[k]);
        let common = 4816 * (b + d + f + h);
        let outer = common - 3685 * (b + h);
        let inner = common - 10497 * (d + f);
        let bf = 1597 * (b + f);
        let dh = 8034 * (d + h);
        let odd =
            [outer + 6149 * b - bf, inner + 12586 * d - dh, inner + 8410 * f - bf, outer + 1223 * h - dh];
        for i in 0..4 {
            dst[k][i] = (even[i] + odd[i]) >> SHIFT;
            dst[k][7 - i] = (even[i] - odd[i]) >> SHIFT;
        }
    }
    dst
}

#[inline(always)]
pub(super) fn idct(block: &[i16; 64], quant: &[u16; 64]) -> super::Matrix {
    if block[1..].iter().fold(0, |sum, &v| sum | v) == 0 {
        let dc = i32::from(block[0]) * i32::from(quant[0]);
        return [[((dc + 4) >> 3).clamp(-128, 127) as f32; 8]; 8];
    }
    let src: Block = std::array::from_fn(|y| {
        std::array::from_fn(|x| {
            let i = y * 8 + x;
            i32::from(block[i]) * i32::from(quant[i])
        })
    });
    // Each transform row has absolute weight < 30720. Bounding the first
    // pass inputs at 2048 keeps both sums in i32, even for corrupt streams.
    if src.as_flattened().iter().map(|v| v.abs()).max().unwrap_or(0) > 2048 {
        return super::idct(block, &quant.map(f32::from))
            .map(|row| row.map(|x| (x + 0.5).floor().clamp(-128., 127.)));
    }
    // Keep two fractional bits after the column pass. The legacy row
    // rounding includes a half unit at both the column and output scales.
    let cols = pass::<512, 10>(src);
    pass::<{ 65536 + 512 }, 17>(cols).map(|row| row.map(|x| x.clamp(-128, 127) as f32))
}
