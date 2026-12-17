// Adapted from Rust Motion 1.3.0. See hevc.rs and hevc/LICENSE-MIT.
//! Decoded picture storage shared between decoding jobs: CTB rows are published once final (after
//! deblocking and SAO) together with the compressed motion field used for temporal motion vector
//! prediction.

use std::sync::{Arc, OnceLock};

/// Motion data of one 16x16 block of a decoded picture (8.5.3.2.9 uses the motion of the top-left
/// 4x4 block of each 16x16 block).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColMv {
    pub mv: [[i16; 2]; 2],
    /// POC of the referenced picture per list.
    pub ref_poc: [i32; 2],
    /// bit0/1: predFlagL0/L1, bit2/3: reference is long-term (L0/L1). 0 = intra / unavailable.
    pub flags: u8,
}

/// Storage type of decoded samples: `u8` for 8-bit pictures (half the memory and cache traffic
/// of 16-bit storage in prediction reads, filters and output), `u16` for higher bit depths.
/// Values are always within `0..1 << bit_depth`.
pub trait Sample: Copy + Default + PartialEq + std::fmt::Debug + Send + Sync + 'static {
    fn to_i32(self) -> i32;
    fn to_i16(self) -> i16;
    fn to_u16(self) -> u16;
    /// `v` (a sample value, already clipped to the bit depth) in the storage type.
    fn from_i32(v: i32) -> Self;
    /// `v` (a sample value, within the bit depth) in the storage type.
    fn from_u16(v: u16) -> Self;
    /// The rows of `f` if they are stored with this type.
    fn rows(f: &Frame) -> Option<&[OnceLock<FrameRow<Self>>]>;
    fn wrap_rows(rows: Box<[OnceLock<FrameRow<Self>>]>) -> Rows;
}

impl Sample for u8 {
    #[inline(always)]
    fn to_i32(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn to_i16(self) -> i16 {
        self as i16
    }
    #[inline(always)]
    fn to_u16(self) -> u16 {
        self as u16
    }
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v as u8
    }
    #[inline(always)]
    fn from_u16(v: u16) -> Self {
        v as u8
    }
    #[inline(always)]
    fn rows(f: &Frame) -> Option<&[OnceLock<FrameRow<u8>>]> {
        match &f.rows {
            Rows::U8(r) => Some(r),
            Rows::U16(_) => None,
        }
    }
    fn wrap_rows(rows: Box<[OnceLock<FrameRow<u8>>]>) -> Rows {
        Rows::U8(rows)
    }
}

impl Sample for u16 {
    #[inline(always)]
    fn to_i32(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn to_i16(self) -> i16 {
        self as i16
    }
    #[inline(always)]
    fn to_u16(self) -> u16 {
        self
    }
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v as u16
    }
    #[inline(always)]
    fn from_u16(v: u16) -> Self {
        v
    }
    #[inline(always)]
    fn rows(f: &Frame) -> Option<&[OnceLock<FrameRow<u16>>]> {
        match &f.rows {
            Rows::U16(r) => Some(r),
            Rows::U8(_) => None,
        }
    }
    fn wrap_rows(rows: Box<[OnceLock<FrameRow<u16>>]>) -> Rows {
        Rows::U16(rows)
    }
}

/// Whether pictures with these bit depths are stored as `u8` (both 8-bit), else as `u16`.
pub fn stores_u8(bit_depth: u32, bit_depth_c: u32) -> bool {
    bit_depth <= 8 && bit_depth_c <= 8
}

/// One published CTB row.
pub struct FrameRow<S> {
    /// Luma lines of the row (stride = picture width).
    pub y: Box<[S]>,
    pub cb: Box<[S]>,
    pub cr: Box<[S]>,
    /// Motion per 16x16 block: (width16 * rows16) entries, raster within the row.
    pub col: Box<[ColMv]>,
}

/// The CTB rows of a frame, in its storage type.
pub enum Rows {
    U8(Box<[OnceLock<FrameRow<u8>>]>),
    U16(Box<[OnceLock<FrameRow<u16>>]>),
}

/// A decoded (or in-progress) picture as stored in the DPB and referenced by later pictures.
pub struct Frame {
    pub id: u32,
    pub poc: i32,
    pub width: usize,
    pub height: usize,
    pub cwidth: usize,
    pub cheight: usize,
    pub log2_ctb: u32,
    pub bit_depth: u32,
    pub bit_depth_c: u32,
    rows: Rows,
}

impl Frame {
    pub fn new(
        id: u32,
        poc: i32,
        width: usize,
        height: usize,
        log2_ctb: u32,
        bit_depth: u32,
        bit_depth_c: u32,
    ) -> Self {
        let n = height.div_ceil(1 << log2_ctb);
        fn cells<S: Sample>(n: usize) -> Rows {
            S::wrap_rows((0..n).map(|_| OnceLock::new()).collect())
        }
        let rows = if stores_u8(bit_depth, bit_depth_c) { cells::<u8>(n) } else { cells::<u16>(n) };
        Frame {
            id,
            poc,
            width,
            height,
            cwidth: width / 2,
            cheight: height / 2,
            log2_ctb,
            bit_depth,
            bit_depth_c,
            rows,
        }
    }

    pub fn width16(&self) -> usize {
        self.width.div_ceil(16)
    }

    /// Publish CTB row `r` (ignored if already published, or not of the frame's sample type).
    pub fn publish<S: Sample>(&self, r: usize, row: FrameRow<S>) {
        if let Some(cell) = S::rows(self).and_then(|rows| rows.get(r)) {
            let _ = cell.set(row);
        }
    }

    /// CTB row `r` in sample type `S`, waiting until it has been published (None: no such row,
    /// or the frame stores another sample type).
    #[inline]
    pub fn row<S: Sample>(&self, r: usize) -> Option<&FrameRow<S>> {
        S::rows(self)?.get(r)?.get()
    }

    /// The motion of CTB row `r`, waiting until it has been published.
    #[inline]
    fn col_row(&self, r: usize) -> Option<&[ColMv]> {
        match &self.rows {
            Rows::U8(rows) => rows.get(r)?.get().map(|row| &*row.col),
            Rows::U16(rows) => rows.get(r)?.get().map(|row| &*row.col),
        }
    }

    /// Motion of the 16x16 block containing luma sample (x, y) (inside the picture).
    #[inline]
    pub fn col_mv(&self, x: usize, y: usize) -> ColMv {
        let r = y >> self.log2_ctb;
        let y16 = (y & ((1 << self.log2_ctb) - 1)) >> 4;
        self.col_row(r).and_then(|col| col.get(y16 * self.width16() + (x >> 4))).copied().unwrap_or_default()
    }

    /// Copy a w x h luma window at (x0, y0) with edge replication into `out` (stride `os`).
    pub fn luma_window<S: Sample>(&self, x0: i32, y0: i32, w: usize, h: usize, out: &mut [i16], os: usize) {
        let (width, height) = (self.width as i32, self.height as i32);
        let sh = self.log2_ctb;
        let mask = (1i32 << sh) - 1;
        for r in 0..h {
            let yy = (y0 + r as i32).clamp(0, height - 1);
            let Some(row) = self.row::<S>((yy >> sh) as usize) else {
                return;
            };
            let off = ((yy & mask) * width) as usize;
            copy_line(&row.y[off..off + width as usize], x0, &mut out[r * os..r * os + w]);
        }
    }

    /// Copy a w x h window of chroma component `c` (0 = Cb, 1 = Cr) with edge replication.
    pub fn chroma_window<S: Sample>(
        &self,
        c: usize,
        x0: i32,
        y0: i32,
        w: usize,
        h: usize,
        out: &mut [i16],
        os: usize,
    ) {
        let (cw, ch) = (self.cwidth as i32, self.cheight as i32);
        let sh = self.log2_ctb - 1;
        let mask = (1i32 << sh) - 1;
        for r in 0..h {
            let yy = (y0 + r as i32).clamp(0, ch - 1);
            let Some(row) = self.row::<S>((yy >> sh) as usize) else {
                return;
            };
            let plane = if c == 0 { &row.cb } else { &row.cr };
            let off = ((yy & mask) * cw) as usize;
            copy_line(&plane[off..off + cw as usize], x0, &mut out[r * os..r * os + w]);
        }
    }

    /// The w-sample runs at x0 of the h lines from y0 of plane `c` (0 = luma, 1 = Cb, 2 = Cr) into
    /// `rows` (h = `rows.len()`), lines outside the picture replicated from its top / bottom edge
    /// (8-228, 8-229): the reference window of a prediction block without copying it. False (and
    /// `rows` partly filled) when the runs are not inside the picture horizontally.
    pub fn window_rows<'f, S: Sample>(
        &'f self,
        c: usize,
        x0: i32,
        y0: i32,
        w: usize,
        rows: &mut [&'f [S]],
    ) -> bool {
        let (pw, ph, sh) = if c == 0 {
            (self.width, self.height, self.log2_ctb)
        } else {
            (self.cwidth, self.cheight, self.log2_ctb - 1)
        };
        let Some(x) = usize::try_from(x0).ok().filter(|&x| x.saturating_add(w) <= pw) else {
            return false;
        };
        let mask = (1usize << sh) - 1;
        let max_y = ph as i32 - 1;
        let mut cur: Option<(usize, &'f [S])> = None;
        for (r, slot) in rows.iter_mut().enumerate() {
            let yy = y0.saturating_add(r as i32).min(max_y).max(0) as usize;
            let plane = match cur {
                Some((i, p)) if i == yy >> sh => p,
                _ => {
                    let Some(row) = self.row::<S>(yy >> sh) else {
                        return false;
                    };
                    let p: &'f [S] = match c {
                        0 => &row.y,
                        1 => &row.cb,
                        _ => &row.cr,
                    };
                    cur = Some((yy >> sh, p));
                    p
                }
            };
            let off = (yy & mask) * pw + x;
            let Some(run) = plane.get(off..off + w) else {
                return false;
            };
            *slot = run;
        }
        true
    }

    /// Copy the w x h block at (x0, y0) of plane `c` (0 = luma, 1 = Cb, 2 = Cr) into `dst`
    /// (stride `ds`), samples outside the picture replicated from its edges (8-228, 8-229).
    #[allow(clippy::too_many_arguments)]
    pub fn copy_block<S: Sample>(
        &self,
        c: usize,
        x0: i32,
        y0: i32,
        w: usize,
        h: usize,
        dst: &mut [S],
        ds: usize,
    ) {
        let (pw, ph, sh) = if c == 0 {
            (self.width, self.height, self.log2_ctb)
        } else {
            (self.cwidth, self.cheight, self.log2_ctb - 1)
        };
        let inside = usize::try_from(x0).ok().filter(|&x| x.saturating_add(w) <= pw);
        for (r, d) in dst.chunks_mut(ds).take(h).enumerate() {
            let yy = y0.saturating_add(r as i32).min(ph as i32 - 1).max(0) as usize;
            let Some(row) = self.row::<S>(yy >> sh) else {
                return;
            };
            let plane = match c {
                0 => &row.y,
                1 => &row.cb,
                _ => &row.cr,
            };
            let off = (yy & ((1 << sh) - 1)) * pw;
            let Some(line) = plane.get(off..off + pw) else {
                return;
            };
            let Some(d) = d.get_mut(..w) else { return };
            match inside.and_then(|x| line.get(x..x + w)) {
                Some(s) => copy_run(s, d),
                None => {
                    let max = (pw as i32 - 1).max(0);
                    for (i, d) in d.iter_mut().enumerate() {
                        *d = line
                            .get(x0.saturating_add(i as i32).clamp(0, max) as usize)
                            .copied()
                            .unwrap_or_default();
                    }
                }
            }
        }
    }

    /// The cropped planes of the frame converted sample by sample with `conv` (a plain copy for
    /// the identity).
    pub fn copy_cropped<S: Sample, T>(
        &self,
        crop: (usize, usize, usize, usize),
        conv: impl Fn(S) -> T,
    ) -> (Vec<T>, Vec<T>, Vec<T>) {
        let (cx, cy, cw, ch) = crop;
        let ctb = 1usize << self.log2_ctb;
        let (mut y, mut u, mut v) = (Vec::new(), Vec::new(), Vec::new());
        let put = |o: &mut Vec<T>, plane: &[S], off: usize, n: usize| {
            if let Some(s) = plane.get(off..off.saturating_add(n)) {
                o.extend(s.iter().map(|&v| conv(v)));
            }
        };
        y.reserve_exact(cw.saturating_mul(ch));
        for r in cy..cy.saturating_add(ch) {
            let Some(row) = self.row::<S>(r / ctb) else {
                break;
            };
            put(&mut y, &row.y, (r % ctb) * self.width + cx, cw);
        }
        let (ccx, ccy, ccw, cch) = (cx / 2, cy / 2, cw.div_ceil(2), ch.div_ceil(2));
        let cctb = ctb / 2;
        u.reserve_exact(ccw.saturating_mul(cch));
        v.reserve_exact(ccw.saturating_mul(cch));
        for r in ccy..ccy.saturating_add(cch) {
            let Some(row) = self.row::<S>(r / cctb) else {
                break;
            };
            let o = (r % cctb) * self.cwidth + ccx;
            put(&mut u, &row.cb, o, ccw);
            put(&mut v, &row.cr, o, ccw);
        }
        (y, u, v)
    }
}

/// `dst.copy_from_slice(src)` for the run lengths of prediction blocks as fixed-size copies: a
/// libc `memcpy` call per short block line costs more than the copy.
#[inline(always)]
fn copy_run<S: Sample>(src: &[S], dst: &mut [S]) {
    #[inline(always)]
    fn fixed<S: Sample, const N: usize>(src: &[S], dst: &mut [S]) {
        if let (Some(s), Some(d)) = (src.first_chunk::<N>(), dst.first_chunk_mut::<N>()) {
            *d = *s;
        }
    }
    match dst.len() {
        2 => fixed::<S, 2>(src, dst),
        4 => fixed::<S, 4>(src, dst),
        6 => fixed::<S, 6>(src, dst),
        8 => fixed::<S, 8>(src, dst),
        12 => fixed::<S, 12>(src, dst),
        16 => fixed::<S, 16>(src, dst),
        24 => fixed::<S, 24>(src, dst),
        32 => fixed::<S, 32>(src, dst),
        48 => fixed::<S, 48>(src, dst),
        64 => fixed::<S, 64>(src, dst),
        n => {
            if let Some(s) = src.get(..n) {
                dst.copy_from_slice(s);
            }
        }
    }
}

/// Copy `out.len()` samples of `line` starting at x0, replicating edge samples outside the line.
#[inline(always)]
fn copy_line<S: Sample>(line: &[S], x0: i32, out: &mut [i16]) {
    let w = out.len();
    if x0 >= 0 && x0 as usize + w <= line.len() {
        let src = &line[x0 as usize..x0 as usize + w];
        // fixed-size copies for the window widths (block width + 7 luma, + 3 chroma): see copy_run
        #[inline(always)]
        fn fixed<S: Sample, const N: usize>(src: &[S], out: &mut [i16]) {
            if let (Some(s), Some(o)) = (src.first_chunk::<N>(), out.first_chunk_mut::<N>()) {
                for j in 0..N {
                    o[j] = s[j].to_i16();
                }
            }
        }
        match w {
            5 => fixed::<S, 5>(src, out),
            7 => fixed::<S, 7>(src, out),
            9 => fixed::<S, 9>(src, out),
            11 => fixed::<S, 11>(src, out),
            15 => fixed::<S, 15>(src, out),
            19 => fixed::<S, 19>(src, out),
            23 => fixed::<S, 23>(src, out),
            27 => fixed::<S, 27>(src, out),
            31 => fixed::<S, 31>(src, out),
            35 => fixed::<S, 35>(src, out),
            39 => fixed::<S, 39>(src, out),
            55 => fixed::<S, 55>(src, out),
            71 => fixed::<S, 71>(src, out),
            _ => {
                for (o, &s) in out.iter_mut().zip(src) {
                    *o = s.to_i16();
                }
            }
        }
    } else {
        // the window crosses the left and / or right picture edge: the edge samples repeated
        // outside, the samples inside copied as a run
        let (Some(&first), Some(&last)) = (line.first(), line.last()) else {
            return;
        };
        let n = line.len() as i64;
        let (x0, w) = (x0 as i64, w as i64);
        // out[i] is inside the line for i in lo..hi
        let lo = (-x0).clamp(0, w) as usize;
        let hi = (n - x0).clamp(0, w) as usize;
        let (left, rest) = out.split_at_mut(lo);
        left.fill(first.to_i16());
        let (mid, right) = rest.split_at_mut(hi.saturating_sub(lo));
        let start = (x0 + lo as i64).max(0) as usize;
        if let Some(src) = line.get(start..start + mid.len()) {
            for (o, &s) in mid.iter_mut().zip(src) {
                *o = s.to_i16();
            }
        }
        right.fill(last.to_i16());
    }
}

pub type FrameRef = Arc<Frame>;

/// An entry of RefPicList0/1 of the current slice.
pub type RefPic = crate::video::hevc::dpb::Reference;
