pub(super) struct EdgeSpan {
    pub(super) base: usize,
    pub(super) stride: usize,
    pub(super) along: usize,
    pub(super) length: usize,
}

pub(super) struct PredictionNeighbors {
    pub(super) left: bool,
    pub(super) top: bool,
    pub(super) top_left: bool,
    pub(super) top_right: bool,
}

pub(super) struct BlockContext {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) left: bool,
    pub(super) top: bool,
    pub(super) category: usize,
    pub(super) intra: bool,
    pub(super) left_mb: Option<Mb>,
    pub(super) top_mb: Option<Mb>,
}

use super::{check, Entropy, Mb, R};
pub(super) struct Plane {
    pub w: usize,
    pub p: Vec<u16>,
    pub depth: usize,
    pub nz: Vec<u8>,
    pub cache: [[i32; 16]; 4],
}
const SCAN: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const SCALE: [[i32; 3]; 6] =
    [[10, 13, 16], [11, 14, 18], [13, 16, 20], [14, 18, 23], [16, 20, 25], [18, 23, 29]];
pub(super) fn chroma_qp(q: i32) -> i32 {
    if q < 30 {
        q
    } else {
        [29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39]
            [q as usize - 30]
    }
}
fn transform<const N: usize>(a: &mut [i32], f: impl Fn([i32; N]) -> [i32; N]) {
    for r in a.chunks_exact_mut(N) {
        r.copy_from_slice(&f(std::array::from_fn(|j| r[j])))
    }
    for i in 0..N {
        let x = f(std::array::from_fn(|j| a[j * N + i]));
        for j in 0..N {
            a[j * N + i] = x[j]
        }
    }
}
// Bound hostile level/QP combinations before the two inverse transform
// passes. Legal 10-bit residuals are well inside this range.
fn scaled(value: i64) -> i32 {
    value.clamp(-(1 << 24), 1 << 24) as i32
}
pub(super) fn hadamard(v: &mut [i32; 16], q: i32, chroma: bool) {
    let scale = SCALE[q as usize % 6][0] << (q / 6);
    if chroma {
        transform(&mut v[..4], |[a, b]| [a + b, a - b]);
        for x in &mut v[..4] {
            *x = scaled((*x as i64 * scale as i64) >> 1)
        }
    } else {
        let z = *v;
        for i in 0..16 {
            v[SCAN[i]] = z[i]
        }
        transform(v, |[a, b, c, d]| [a + b + c + d, a + b - c - d, a - b - c + d, a - b + c - d]);
        for x in v {
            *x = scaled(((*x as i64 * scale as i64) + 2) >> 2)
        }
    }
}
impl Plane {
    pub fn new(w: usize, h: usize, depth: usize) -> Self {
        Self { w, depth, p: vec![0; w * h], nz: vec![0; w * h / 16], cache: [[0; 16]; 4] }
    }
    pub fn block(
        &mut self,
        e: &mut Entropy,
        BlockContext { x, y, left: l, top: t, category: cat, intra, left_mb: a, top_mb: b }: BlockContext,
        c: usize,
    ) -> R<[i32; 16]> {
        let pos = y / 4 * (self.w / 4) + x / 4;
        let left = l.then(|| self.nz[pos - 1]);
        let top = t.then(|| self.nz[pos - self.w / 4]);
        let nc = match (left, top) {
            (Some(u), Some(v)) => (u + v).div_ceil(2),
            _ => left.or(top).unwrap_or(0),
        };
        let dc = cat == 0 || cat == 3;
        let ctx = if dc {
            a.map_or(intra, |m| m.dc[c]) as usize + 2 * b.map_or(intra, |m| m.dc[c]) as usize
        } else {
            usize::from(left.map_or(intra, |v| v != 0)) + 2 * usize::from(top.map_or(intra, |v| v != 0))
        };
        let coeff = e.residual(cat, ctx, nc as usize)?;
        if !dc {
            self.nz[pos] = coeff.iter().filter(|&&v| v != 0).count() as u8
        }
        coeff.first_chunk::<16>().copied().ok_or("truncated residual block".into())
    }
    fn apply(&mut self, x: usize, y: usize, n: usize, v: &[i32]) {
        for (i, &d) in v.iter().enumerate() {
            let a = &mut self.p[(y + i / n) * self.w + x + i % n];
            *a = (*a as i32 + ((d + 32) >> 6)).clamp(0, (1 << self.depth) - 1) as u16
        }
    }
    pub fn add(&mut self, x: usize, y: usize, coeff: [i32; 16], qp: i32, dc: bool) {
        // With no AC terms the inverse transform adds one constant.
        // The largest 4x4 multiplier is 29 << 10, so even the decoder's
        // maximum coefficient magnitude (32768) fits an i32 product.
        if coeff[1..].iter().all(|&v| v == 0) {
            let d = if dc { coeff[0] } else { (coeff[0] * SCALE[qp as usize % 6][0]) << (qp / 6) };
            let delta = (d + 32) >> 6;
            if delta != 0 {
                let max = (1 << self.depth) - 1;
                for j in 0..4 {
                    let pos = (y + j) * self.w + x;
                    for p in &mut self.p[pos..pos + 4] {
                        *p = (*p as i32 + delta).clamp(0, max) as u16;
                    }
                }
            }
            return;
        }
        let levels = SCALE[qp as usize % 6].map(|x| x << (qp / 6));
        let mut v = [0; 16];
        for (i, &j) in SCAN.iter().enumerate() {
            let scale = levels[(j & 1) + ((j >> 2) & 1)];
            v[j] = if dc && i == 0 { coeff[0] } else { (coeff[i] * scale).clamp(-(1 << 24), 1 << 24) };
        }
        transform(&mut v, |[a, b, c, d]| {
            let (p, r, s, t) = (a + c, a - c, (b >> 1) - d, b + (d >> 1));
            [p + t, r + s, r - s, p - t]
        });
        self.apply(x, y, 4, &v)
    }
    pub fn add8(&mut self, x: usize, y: usize, coeff: &[i32; 64], qp: i32) {
        const ZZ: [usize; 64] = [
            0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
            13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52,
            45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
        ];
        const S: [[i32; 6]; 6] = [
            [20, 18, 32, 19, 25, 24],
            [22, 19, 35, 21, 28, 26],
            [26, 23, 42, 24, 33, 31],
            [28, 25, 45, 26, 35, 33],
            [32, 28, 51, 30, 40, 38],
            [36, 32, 58, 34, 46, 43],
        ];
        const IDX: [usize; 16] = [0, 3, 4, 3, 3, 1, 5, 1, 4, 5, 2, 5, 3, 1, 5, 1];
        let mut v = [0; 64];
        for (i, &j) in ZZ.iter().enumerate() {
            let scale = S[qp as usize % 6][IDX[j % 4 + 4 * ((j / 8) % 4)]];
            v[j] = scaled((((coeff[i] as i64 * scale as i64) << (qp / 6)) + 2) >> 2);
        }
        transform(&mut v, |[a, b, c, d, e, f, g, h]| {
            let (a0, a2, a4, a6) = (a + e, a - e, (c >> 1) - g, c + (g >> 1));
            let (a1, a3, a5, a7) =
                (-d + f - h - (h >> 1), b + h - d - (d >> 1), -b + h + f + (f >> 1), d + f + b + (b >> 1));
            let (b0, b2, b4, b6) = (a0 + a6, a2 + a4, a2 - a4, a0 - a6);
            let (b1, b3, b5, b7) = (a1 + (a7 >> 2), a3 + (a5 >> 2), (a3 >> 2) - a5, a7 - (a1 >> 2));
            [b0 + b7, b2 + b5, b4 + b3, b6 + b1, b6 - b1, b4 - b3, b2 - b5, b0 - b7]
        });
        self.apply(x, y, 8, &v)
    }
    pub fn predict(
        &mut self,
        x: usize,
        y: usize,
        n: usize,
        mode: usize,
        PredictionNeighbors { left: l, top: t, top_left: tl, top_right: tr }: PredictionNeighbors,
        eight: bool,
    ) -> R<()> {
        let big = n == 16 || n == 8 && !eight;
        check(
            match mode {
                0 | 7 => t,
                1 | 8 => l,
                2 => true,
                3 if !big => t,
                3..=6 => tl && t && l,
                _ => false,
            },
            "unavailable AVC prediction neighbour",
        )?;
        let base = y * self.w + x;
        // Unfiltered vertical and horizontal modes can copy their source
        // directly. Intra8x8 must still smooth its neighbours first.
        if !eight && mode <= 1 {
            for j in 0..n {
                let at = base + j * self.w;
                if mode == 0 {
                    self.p.copy_within(base - self.w..base - self.w + n, at);
                } else {
                    let value = self.p[at - 1];
                    self.p[at..at + n].fill(value);
                }
            }
            return Ok(());
        }
        let neutral = 1i32 << (self.depth - 1);
        let mut line = [neutral; 65];
        let mid = 24;
        if tl {
            line[mid] = self.p[base - self.w - 1] as i32
        }
        if l {
            for j in 0..n {
                line[mid - j - 1] = self.p[base + j * self.w - 1] as i32
            }
        }
        if t {
            for j in 0..2 * n {
                line[mid + j + 1] = self.p[base - self.w + if tr { j } else { j.min(n - 1) }] as i32
            }
        }
        if eight {
            let raw = line;
            for j in mid - n..=mid + 2 * n {
                let a =
                    if j == mid - n || j == mid + 1 && !tl || j == mid && !l { raw[j] } else { raw[j - 1] };
                let b = if j == mid + 2 * n || j == mid - 1 && !tl || j == mid && !t {
                    raw[j]
                } else {
                    raw[j + 1]
                };
                line[j] = (a + 2 * raw[j] + b + 2) >> 2;
            }
        }
        let at = |k: i32| line[(mid as i32 + k.clamp(-(n as i32), 2 * n as i32)) as usize];
        let half = |i, j| (at(i) + at(j) + 1) >> 1;
        let filt = |k: i32| (at(k - 1) + 2 * at(k) + at(k + 1) + 2) >> 2;
        let vertical = |x: i32, y: i32, sign: i32| {
            let z = 2 * x - y;
            if z < 0 {
                filt(sign * (z + 1))
            } else if z % 2 == 0 {
                half(sign * (z / 2), sign * (z / 2 + 1))
            } else {
                filt(sign * ((z + 1) / 2))
            }
        };
        let avg = |x: usize, y: usize| {
            let part = n == 8 && big;
            let len = if part { 4 } else { n };
            let mut sum = 0;
            let mut count = 0;
            if t && (!part || !l || y == 0 || x != 0) {
                for i in 0..len {
                    sum += line[mid + x + i + 1]
                }
                count += len
            }
            if l && (!part || !t || x == 0 || y != 0) {
                for i in 0..len {
                    sum += line[mid - y - i - 1]
                }
                count += len
            }
            if count > 0 {
                (sum + count as i32 / 2) / count as i32
            } else {
                neutral
            }
        };
        if mode == 2 && !(n == 8 && big) {
            let value = avg(0, 0) as u16;
            for j in 0..n {
                let at = base + j * self.w;
                self.p[at..at + n].fill(value);
            }
            return Ok(());
        }
        let mut dc = [avg(0, 0); 4];
        if n == 8 && big {
            dc = [dc[0], avg(4, 0), avg(0, 4), avg(4, 4)]
        }
        let m = n as i32 / 2;
        let grad = |sign: i32| {
            let v: i32 = (1..=m).map(|i| i * (at(sign * (m + i)) - at(sign * (m - i)))).sum();
            if n == 16 {
                (5 * v + 32) >> 6
            } else {
                (17 * v + 16) >> 5
            }
        };
        let (a, b, c) =
            if big && mode == 3 { (16 * (at(2 * m) + at(-2 * m)), grad(1), grad(-1)) } else { (0, 0, 0) };
        for j in 0..n {
            for i in 0..n {
                let (u, v) = (i as i32, j as i32);
                let value = match mode {
                    0 => at(u + 1),
                    1 => at(-v - 1),
                    2 => dc[if n == 8 && big { i / 4 + j / 4 * 2 } else { 0 }],
                    3 if big => (a + b * (u - m + 1) + c * (v - m + 1) + 16) >> 5,
                    3 => filt(u + v + 2),
                    4 => filt(u - v),
                    5 => vertical(u, v, 1),
                    6 => vertical(v, u, -1),
                    7 => {
                        if v % 2 == 0 {
                            half(u + v / 2 + 1, u + v / 2 + 2)
                        } else {
                            filt(u + v / 2 + 2)
                        }
                    }
                    _ => {
                        if u % 2 == 0 {
                            half(-v - u / 2 - 1, -v - u / 2 - 2)
                        } else {
                            filt(-v - u / 2 - 2)
                        }
                    }
                };
                self.p[base + j * self.w + i] = value.clamp(0, (1 << self.depth) - 1) as u16;
            }
        }
        Ok(())
    }
}

// Section 8.7. Intra edges have strength 4 across macroblocks and 3 inside.
impl Plane {
    pub fn edge(
        &mut self,
        EdgeSpan { base, stride: d, along, length: n }: EdgeSpan,
        strengths: [usize; 4],
        q: i32,
        off: [i32; 2],
    ) {
        const ALPHA: [i32; 52] = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20, 22,
            25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226, 255, 255,
        ];
        const BETA: [i32; 52] = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8,
            9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
        ];
        const CLIP: [[i32; 52]; 3] = [
            [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11, 13,
            ],
            [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 10, 11, 12, 13, 15, 17,
            ],
            [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2,
                3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 23, 25,
            ],
        ];
        let ia = (q + off[0]).clamp(0, 51) as usize;
        let scale = 1 << (self.depth - 8);
        let alpha = ALPHA[ia] * scale;
        let beta = BETA[(q + off[1]).clamp(0, 51) as usize] * scale;
        if alpha == 0 || beta == 0 {
            return;
        }
        for j in 0..n {
            let bs = strengths[j * 4 / n];
            if bs == 0 {
                continue;
            }
            let pos = base + j * along;
            let [p3, p2, p1, p0, q0, q1, q2, q3] =
                std::array::from_fn(|i| self.p[pos - 4 * d + i * d] as i32);
            let gap = (p0 - q0).abs();
            if gap >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
                continue;
            }
            let ap = n == 16 && (p2 - p0).abs() < beta;
            let aq = n == 16 && (q2 - q0).abs() < beta;
            if bs == 4 {
                let near = gap < (alpha >> 2) + 2;
                if near && ap {
                    self.p[pos - d] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u16;
                    self.p[pos - 2 * d] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u16;
                    self.p[pos - 3 * d] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u16;
                } else {
                    self.p[pos - d] = ((2 * p1 + p0 + q1 + 2) >> 2) as u16
                }
                if near && aq {
                    self.p[pos] = ((q2 + 2 * q1 + 2 * q0 + 2 * p0 + p1 + 4) >> 3) as u16;
                    self.p[pos + d] = ((q2 + q1 + q0 + p0 + 2) >> 2) as u16;
                    self.p[pos + 2 * d] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u16;
                } else {
                    self.p[pos] = ((2 * q1 + q0 + p1 + 2) >> 2) as u16
                }
            } else {
                let c = CLIP[bs - 1][ia] * scale;
                let tc = c + if n == 8 { 1 } else { ap as i32 + aq as i32 };
                let delta = ((4 * (q0 - p0) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
                self.p[pos - d] = (p0 + delta).clamp(0, (1 << self.depth) - 1) as u16;
                self.p[pos] = (q0 - delta).clamp(0, (1 << self.depth) - 1) as u16;
                let midpoint = (p0 + q0 + 1) >> 1;
                if ap {
                    self.p[pos - 2 * d] = (p1 + ((p2 + midpoint - 2 * p1) >> 1).clamp(-c, c)) as u16
                }
                if aq {
                    self.p[pos + d] = (q1 + ((q2 + midpoint - 2 * q1) >> 1).clamp(-c, c)) as u16
                }
            }
        }
    }
}

// 8.4.2.2. Edge extension is applied before the six-tap filter. Keep the
// intermediate horizontal results unrounded for the diagonal half sample.
impl Plane {
    #[inline]
    fn get(&self, x: i32, y: i32) -> i32 {
        let x = x.clamp(0, self.w as i32 - 1) as usize;
        let y = y.clamp(0, (self.p.len() / self.w) as i32 - 1) as usize;
        self.p[y * self.w + x] as i32
    }
    pub fn chroma(&self, a: i32, b: i32) -> i32 {
        let (x, y, dx, dy) = (a >> 3, b >> 3, a & 7, b & 7);
        let line = |y| (8 - dx) * self.get(x, y) + dx * self.get(x + 1, y);
        ((8 - dy) * line(y) + dy * line(y + 1) + 32) >> 6
    }
    pub fn qpel(&self, a: i32, b: i32) -> i32 {
        let (x, y, dx, dy) = (a >> 2, b >> 2, a & 3, b & 3);
        if dx == 0 && dy == 0 {
            return self.get(x, y);
        }
        let clip = |z: i32| z.clamp(0, (1 << self.depth) - 1);
        fn filter(f: impl Fn(i32) -> i32) -> i32 {
            f(-2) + f(3) - 5 * (f(-1) + f(2)) + 20 * (f(0) + f(1))
        }
        let row = |y| filter(|i| self.get(x + i, y));
        let h = || clip((row(y + (dy >> 1)) + 16) >> 5);
        let v = || clip((filter(|j| self.get(x + (dx >> 1), y + j)) + 16) >> 5);
        let d = || clip((filter(|j| row(y + j)) + 512) >> 10);
        let avg = |u, v| (u + v + 1) >> 1;
        match (dx, dy) {
            (2, 0) => h(),
            (0, 2) => v(),
            (2, 2) => d(),
            (_, 0) => avg(h(), self.get(x + (dx >> 1), y)),
            (0, _) => avg(v(), self.get(x, y + (dy >> 1))),
            (2, _) => avg(d(), h()),
            (_, 2) => avg(d(), v()),
            _ => avg(h(), v()),
        }
    }
}
