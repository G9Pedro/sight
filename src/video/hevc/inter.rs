// Adapted from Rust Motion 1.3.0. See hevc.rs and hevc/LICENSE-MIT.
//! Fractional sample interpolation (8.5.3.3.3) and weighted sample prediction (8.5.3.3.4).

use super::picture::{Frame, Sample};
use super::spec_tables::{CHROMA_FILTER, LUMA_FILTER};

/// Max prediction block size + filter margin.
const WIN: usize = 64 + 7;

/// Reference windows and first-pass rows, reused between blocks (no per-block zeroing).
pub struct McScratch {
    win: Vec<i16>,
    tmp: Vec<i16>,
}

impl Default for McScratch {
    fn default() -> Self {
        McScratch { win: vec![0; WIN * WIN], tmp: vec![0; WIN * WIN] }
    }
}

/// A sample the interpolation filters read: reference samples (`u8` / `u16`) or 16-bit window
/// and first-pass values.
trait Px: Copy {
    fn w32(self) -> i32;
    fn w16(self) -> i16;
}

impl Px for i16 {
    #[inline(always)]
    fn w32(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn w16(self) -> i16 {
        self
    }
}

impl<S: Sample> Px for S {
    #[inline(always)]
    fn w32(self) -> i32 {
        self.to_i32()
    }
    #[inline(always)]
    fn w16(self) -> i16 {
        self.to_i16()
    }
}

/// `out[j] = (sum_k f[k] * tap(k)[j]) >> shift` for `W` outputs: taps outer, outputs inner, so
/// each tap is one vector multiply-add across the row (exact integer sums). `tap(k)` starts at
/// the samples under filter tap k: the row shifted by k (horizontal) or the k-th row (vertical);
/// a function rather than an array of slices so nothing goes through the stack.
#[inline(always)]
fn filt_w<'a, P: Px + 'a, const T: usize, const W: usize>(
    tap: impl Fn(usize) -> Option<&'a [P]>,
    f: &[i8; T],
    shift: u32,
    out: &mut [i16],
) {
    let mut acc = [0i32; W];
    for k in 0..T {
        let c = f[k] as i32;
        let Some(p) = tap(k).and_then(|s| s.first_chunk::<W>()) else {
            return;
        };
        for j in 0..W {
            acc[j] += c * p[j].w32();
        }
    }
    let Some(o) = out.first_chunk_mut::<W>() else {
        return;
    };
    for j in 0..W {
        o[j] = (acc[j] >> shift) as i16;
    }
}

/// [`filt_w`] in 16-bit lanes, for a first pass over 8-bit samples (`shift` = 0): the filtered
/// value is then at most 88 * 255 and at least -24 * 255 (the positive / negative taps of any
/// luma or chroma filter, 8.5.3.3.3.1 / 8.5.3.3.3.2), so it fits in an `i16`, and wrapping sums
/// are exact whenever the final value fits. Twice the lanes of [`filt_w`] per vector.
#[inline(always)]
fn filt16_w<'a, P: Px + 'a, const T: usize, const W: usize>(
    tap: impl Fn(usize) -> Option<&'a [P]>,
    f: &[i8; T],
    out: &mut [i16],
) {
    let mut acc = [0i16; W];
    for k in 0..T {
        let c = f[k] as i16;
        let Some(p) = tap(k).and_then(|s| s.first_chunk::<W>()) else {
            return;
        };
        for j in 0..W {
            acc[j] = acc[j].wrapping_add(c.wrapping_mul(p[j].w16()));
        }
    }
    if let Some(o) = out.first_chunk_mut::<W>() {
        *o = acc;
    }
}

/// [`filt_w`] for a run of `w` outputs (prediction block widths are fixed sizes); in 16-bit lanes
/// ([`filt16_w`]) when `narrow` (a first pass over 8-bit samples).
#[inline(always)]
fn filt<'a, P: Px + 'a, const T: usize>(
    tap: impl Fn(usize) -> Option<&'a [P]> + Copy,
    f: &[i8; T],
    shift: u32,
    out: &mut [i16],
    w: usize,
    narrow: bool,
) {
    if narrow {
        match w {
            4 => return filt16_w::<P, T, 4>(tap, f, out),
            8 => return filt16_w::<P, T, 8>(tap, f, out),
            12 => return filt16_w::<P, T, 12>(tap, f, out),
            16 => return filt16_w::<P, T, 16>(tap, f, out),
            24 => return filt16_w::<P, T, 24>(tap, f, out),
            32 => return filt16_w::<P, T, 32>(tap, f, out),
            48 => return filt16_w::<P, T, 48>(tap, f, out),
            64 => return filt16_w::<P, T, 64>(tap, f, out),
            _ => {}
        }
    }
    match w {
        2 => filt_w::<P, T, 2>(tap, f, shift, out),
        4 => filt_w::<P, T, 4>(tap, f, shift, out),
        6 => filt_w::<P, T, 6>(tap, f, shift, out),
        8 => filt_w::<P, T, 8>(tap, f, shift, out),
        12 => filt_w::<P, T, 12>(tap, f, shift, out),
        16 => filt_w::<P, T, 16>(tap, f, shift, out),
        24 => filt_w::<P, T, 24>(tap, f, shift, out),
        32 => filt_w::<P, T, 32>(tap, f, shift, out),
        48 => filt_w::<P, T, 48>(tap, f, shift, out),
        64 => filt_w::<P, T, 64>(tap, f, shift, out),
        _ => {
            for (j, o) in out.iter_mut().take(w).enumerate() {
                let s: i32 =
                    (0..T).map(|k| f[k] as i32 * tap(k).and_then(|s| s.get(j)).map_or(0, |p| p.w32())).sum();
                *o = (s >> shift) as i16;
            }
        }
    }
}

/// The taps of a horizontal filter along `row`: the row shifted by k samples.
#[inline(always)]
fn h_taps<'a, P>(row: &'a [P]) -> impl Fn(usize) -> Option<&'a [P]> + Copy {
    move |k| row.get(k..)
}

/// The taps of a vertical filter: row `r + k` from sample `x` on.
#[inline(always)]
fn v_taps<'a, P>(rows: &'a [&'a [P]], r: usize, x: usize) -> impl Fn(usize) -> Option<&'a [P]> + Copy {
    move |k| rows.get(r + k).and_then(|row| row.get(x..))
}

/// Separable sub-sample interpolation of a w x h block from the window `rows` (h + T - 1 rows of
/// at least w + T - 1 samples; the block's top-left sample at (m, m) for a T-tap filter with
/// m = T / 2 - 1). The window rows are the reference picture's own lines when the window lies
/// inside it horizontally, or lines of an edge-replicated copy.
#[allow(clippy::too_many_arguments)]
fn interpolate<P: Px, const T: usize>(
    rows: &[&[P]],
    tmp: &mut [i16],
    fx: usize,
    fy: usize,
    hf: &[i8; T],
    vf: &[i8; T],
    w: usize,
    h: usize,
    shift1: u32,
    shift3: u32,
    out: &mut [i16],
) {
    let m = T / 2 - 1;
    // 8-bit samples: first passes in 16-bit lanes (see filt16_w)
    let narrow = shift1 == 0 && shift3 == 6;
    let out_rows = out.chunks_mut(w).take(h);
    if fx == 0 && fy == 0 {
        for (r, o) in out_rows.enumerate() {
            let Some(src) = rows.get(r + m).and_then(|row| row.get(m..)) else {
                return;
            };
            for (o, &s) in o.iter_mut().zip(src) {
                *o = s.w16() << shift3;
            }
        }
    } else if fy == 0 {
        for (r, o) in out_rows.enumerate() {
            let Some(row) = rows.get(r + m) else { return };
            filt(h_taps(row), hf, shift1, o, w, narrow);
        }
    } else if fx == 0 {
        for (r, o) in out_rows.enumerate() {
            filt(v_taps(rows, r, m), vf, shift1, o, w, narrow);
        }
    } else {
        for (row, t) in rows.iter().take(h + T - 1).zip(tmp.chunks_mut(WIN)) {
            filt(h_taps(row), hf, shift1, t, w, narrow);
        }
        let mut trows: [&[i16]; WIN] = [&[]; WIN];
        for (t, row) in trows.iter_mut().zip(tmp.chunks(WIN)).take(h + T - 1) {
            *t = row;
        }
        for (r, o) in out_rows.enumerate() {
            filt(v_taps(&trows, r, 0), vf, 6, o, w, false);
        }
    }
}

/// Prediction samples of a w x h block of plane `c` whose filter window (`T`-tap filters) starts
/// at (x0, y0): read straight from the reference lines when the window is inside the picture
/// horizontally, else from an edge-replicated copy.
#[allow(clippy::too_many_arguments)]
fn predict_block<S: Sample, const T: usize>(
    f: &Frame,
    c: usize,
    (x0, y0): (i32, i32),
    (fx, fy): (usize, usize),
    filters: (&[i8; T], &[i8; T]),
    (w, h): (usize, usize),
    (shift1, shift3): (u32, u32),
    out: &mut [i16],
    sc: &mut McScratch,
) {
    let (ww, wh) = (w + T - 1, h + T - 1);
    let McScratch { win, tmp } = sc;
    let mut rows: [&[S]; WIN] = [&[]; WIN];
    if let Some(rows) = rows.get_mut(..wh) {
        if f.window_rows(c, x0, y0, ww, rows) {
            interpolate::<S, T>(rows, tmp, fx, fy, filters.0, filters.1, w, h, shift1, shift3, out);
            return;
        }
    }
    if c == 0 {
        f.luma_window::<S>(x0, y0, ww, wh, win, WIN);
    } else {
        f.chroma_window::<S>(c - 1, x0, y0, ww, wh, win, WIN);
    }
    let mut wrows: [&[i16]; WIN] = [&[]; WIN];
    for (r, row) in wrows.iter_mut().zip(win.chunks(WIN)).take(wh) {
        *r = row;
    }
    interpolate::<i16, T>(
        &wrows[..wh.min(WIN)],
        tmp,
        fx,
        fy,
        filters.0,
        filters.1,
        w,
        h,
        shift1,
        shift3,
        out,
    );
}

/// Luma prediction samples (14-bit intermediate precision) of a w x h block at (x, y) displaced by the
/// quarter-sample motion vector `mv`, into `out` (stride w).
#[allow(clippy::too_many_arguments)]
pub fn mc_luma<S: Sample>(
    f: &Frame,
    x: i32,
    y: i32,
    mv: [i16; 2],
    w: usize,
    h: usize,
    out: &mut [i16],
    sc: &mut McScratch,
) {
    let bd = f.bit_depth;
    let (fx, fy) = ((mv[0] & 3) as usize, (mv[1] & 3) as usize);
    let xi = x + (mv[0] as i32 >> 2);
    let yi = y + (mv[1] as i32 >> 2);
    let shift1 = bd.min(12) - 8;
    let shift3 = 14 - bd;
    predict_block::<S, 8>(
        f,
        0,
        (xi - 3, yi - 3),
        (fx, fy),
        (&LUMA_FILTER[fx], &LUMA_FILTER[fy]),
        (w, h),
        (shift1, shift3),
        out,
        sc,
    );
}

/// Chroma prediction samples of a w x h chroma block at chroma position (x, y) with a 1/8-sample
/// vector (4:2:0).
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma<S: Sample>(
    f: &Frame,
    c: usize,
    x: i32,
    y: i32,
    mv: [i16; 2],
    w: usize,
    h: usize,
    out: &mut [i16],
    sc: &mut McScratch,
) {
    let bd = f.bit_depth_c;
    let (fx, fy) = ((mv[0] & 7) as usize, (mv[1] & 7) as usize);
    let xi = x + (mv[0] as i32 >> 3);
    let yi = y + (mv[1] as i32 >> 3);
    let shift1 = bd.min(12) - 8;
    let shift3 = 14 - bd;
    predict_block::<S, 4>(
        f,
        c + 1,
        (xi - 1, yi - 1),
        (fx, fy),
        (&CHROMA_FILTER[fx], &CHROMA_FILTER[fy]),
        (w, h),
        (shift1, shift3),
        out,
        sc,
    );
}

/// Calls `$f::<_, W>(args)` with `W` the prediction block width `$w` as a constant (block widths are
/// fixed sizes; a constant width lets the row loops vectorise even for 4- and 8-sample rows), or
/// `$f::<0>` for any other width.
macro_rules! by_width {
    ($w:expr, $f:ident($($a:expr),*)) => {
        match $w {
            2 => $f::<_, 2>($($a),*),
            4 => $f::<_, 4>($($a),*),
            6 => $f::<_, 6>($($a),*),
            8 => $f::<_, 8>($($a),*),
            12 => $f::<_, 12>($($a),*),
            16 => $f::<_, 16>($($a),*),
            24 => $f::<_, 24>($($a),*),
            32 => $f::<_, 32>($($a),*),
            48 => $f::<_, 48>($($a),*),
            64 => $f::<_, 64>($($a),*),
            _ => $f::<_, 0>($($a),*),
        }
    };
}

/// Default weighted prediction, one list (8-262).
pub fn put_uni<S: Sample>(p: &[i16], w: usize, h: usize, bd: u32, dst: &mut [S], ds: usize) {
    by_width!(w, put_uni_w(p, w, h, bd, dst, ds))
}

/// [`put_uni`] for rows of `W` samples (`W` = 0: rows of `w`).
///
/// In 16-bit lanes: prediction samples are 14-bit values (8.5.3.3.3: at most about +/-27000 for any
/// bit depth, as the reference samples are within `0..2^bd`), so `s + off` and the clipped result fit
/// in an `i16` and the sums are exact. SSE2 clips 16-bit lanes in one instruction each, 32-bit lanes
/// in four.
#[inline(always)]
fn put_uni_w<S: Sample, const W: usize>(p: &[i16], w: usize, h: usize, bd: u32, dst: &mut [S], ds: usize) {
    let w = if W > 0 { W } else { w };
    let shift = 14 - bd;
    let off: i16 = if shift > 0 { 1 << (shift - 1) } else { 0 };
    let max = ((1i32 << bd) - 1) as i16;
    // Rows as slices and min / max clipping (`clamp` asserts its bounds) so the loop vectorises.
    for (d, s) in dst.chunks_mut(ds).zip(p[..w * h].chunks(w)) {
        for (d, &s) in d[..w].iter_mut().zip(s) {
            *d = S::from_i32((s.wrapping_add(off) >> shift).max(0).min(max) as i32);
        }
    }
}

/// Default weighted prediction, bi-prediction (8-263).
pub fn put_bi<S: Sample>(p0: &[i16], p1: &[i16], w: usize, h: usize, bd: u32, dst: &mut [S], ds: usize) {
    by_width!(w, put_bi_w(p0, p1, w, h, bd, dst, ds))
}

/// [`put_bi`] for rows of `W` samples (`W` = 0: rows of `w`).
///
/// In 16-bit lanes, exactly: with `off = 2^(shift - 1)` even, `(a + b + off) >> shift` equals
/// `((a >> 1) + (b >> 1) + (a & b & 1) + off / 2) >> (shift - 1)` (the two dropped low bits only
/// carry when both are set), and `(a >> 1) + (b >> 1)` fits in an `i16` (see [`put_uni_w`]).
#[inline(always)]
fn put_bi_w<S: Sample, const W: usize>(
    p0: &[i16],
    p1: &[i16],
    w: usize,
    h: usize,
    bd: u32,
    dst: &mut [S],
    ds: usize,
) {
    let w = if W > 0 { W } else { w };
    let shift = 15 - bd; // >= 3 (bd <= 12)
    let half_off: i16 = 1 << (shift - 2);
    let max = ((1i32 << bd) - 1) as i16;
    for ((d, a), b) in dst.chunks_mut(ds).zip(p0[..w * h].chunks(w)).zip(p1[..w * h].chunks(w)) {
        for ((d, &a), &b) in d[..w].iter_mut().zip(a).zip(b) {
            let v =
                (a >> 1).wrapping_add(b >> 1).wrapping_add(a & b & 1).wrapping_add(half_off) >> (shift - 1);
            *d = S::from_i32(v.max(0).min(max) as i32);
        }
    }
}

/// Explicit weighted prediction, one list (8-265). `o` is the offset already scaled to the bit depth.
pub fn put_weighted_uni<S: Sample>(
    p: &[i16],
    w: usize,
    h: usize,
    bd: u32,
    log2wd: u32,
    wt: i32,
    o: i32,
    dst: &mut [S],
    ds: usize,
) {
    let max = (1i32 << bd) - 1;
    for r in 0..h {
        for c in 0..w {
            let v = p[r * w + c] as i32 * wt;
            let v = if log2wd >= 1 { ((v + (1 << (log2wd - 1))) >> log2wd) + o } else { v + o };
            dst[r * ds + c] = S::from_i32(v.max(0).min(max));
        }
    }
}

/// Explicit weighted bi-prediction (8-266).
pub fn put_weighted_bi<S: Sample>(
    p0: &[i16],
    p1: &[i16],
    w: usize,
    h: usize,
    bd: u32,
    log2wd: u32,
    w0: i32,
    w1: i32,
    o0: i32,
    o1: i32,
    dst: &mut [S],
    ds: usize,
) {
    let max = (1i32 << bd) - 1;
    for r in 0..h {
        for c in 0..w {
            let i = r * w + c;
            let v = (p0[i] as i32 * w0 + p1[i] as i32 * w1 + ((o0 + o1 + 1) << log2wd)) >> (log2wd + 1);
            dst[r * ds + c] = S::from_i32(v.max(0).min(max));
        }
    }
}
