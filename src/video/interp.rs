//! Block motion compensation (8.4.2.2). Each rectangle is fetched once with
//! edge extension, filtered in fixed-width rows and blended into place.
use super::pixels::Plane;

/// Weighted combination of one or two predictions.
#[derive(Clone, Copy)]
pub(super) struct Blend {
    pub factor: [i32; 2],
    pub shift: usize,
    pub offset: i32,
}

/// One prediction source: a reference plane and a sub-sample origin.
pub(super) type Source<'a> = (&'a Plane, i32, i32);

#[inline(always)]
fn tap(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a + f - 5 * (b + e) + 20 * (c + d)
}

#[inline(always)]
fn map<const N: usize>(mut f: impl FnMut(usize) -> i32) -> [i32; N] {
    let mut out = [0; N];
    for (i, o) in out.iter_mut().enumerate() {
        *o = f(i);
    }
    out
}

#[inline(always)]
fn mix<const N: usize>(u: [i32; N], v: [i32; N]) -> [i32; N] {
    map(|i| (u[i] + v[i] + 1) >> 1)
}

/// Fill `out` with samples from (x, y), clamping to the plane edges.
#[inline(always)]
fn fetch<const S: usize>(p: &Plane, x: i32, y: i32, out: &mut [[i32; S]]) {
    let (w, h) = (p.w as i32, (p.p.len() / p.w) as i32);
    let inside = x >= 0 && x + S as i32 <= w;
    for (r, line) in out.iter_mut().enumerate() {
        let sy = (y + r as i32).clamp(0, h - 1) as usize;
        let src = &p.p[sy * p.w..(sy + 1) * p.w];
        if inside {
            let src = &src[x as usize..x as usize + S];
            for (o, &v) in line.iter_mut().zip(src) {
                *o = v as i32;
            }
        } else {
            *line = map(|i| src[(x + i as i32).clamp(0, w - 1) as usize] as i32);
        }
    }
}

type Rows<const N: usize> = [[i32; N]; 16];

#[inline(always)]
fn horizontal<const N: usize, const S: usize>(s: &[i32; S]) -> [i32; N] {
    map(|i| tap(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5]))
}

#[inline(always)]
fn vertical<const N: usize, const S: usize>(s: &[[i32; S]], r: usize, k: usize) -> [i32; N] {
    let s = &s[r..r + 6];
    map(|i| tap(s[0][k + i], s[1][k + i], s[2][k + i], s[3][k + i], s[4][k + i], s[5][k + i]))
}

fn luma<const N: usize, const S: usize>((p, a, b): Source, h: usize, out: &mut Rows<N>) {
    let (x, y, dx, dy) = (a >> 2, b >> 2, a & 3, b & 3);
    if dx == 0 && dy == 0 {
        fetch(p, x, y, &mut out[..h]);
        return;
    }
    let max = (1 << p.depth) - 1;
    let half = |v: [i32; N]| -> [i32; N] { map(|i| ((v[i] + 16) >> 5).clamp(0, max)) };
    let (ox, oy) = ((dx >> 1) as usize, (dy >> 1) as usize);
    let mut src = [[0i32; S]; 21];
    if dy == 0 {
        fetch(p, x - 2, y, &mut src[..h]);
        for r in 0..h {
            let v = half(horizontal(&src[r]));
            out[r] = if dx == 2 { v } else { mix(v, map(|i| src[r][2 + ox + i])) };
        }
        return;
    }
    if dx == 0 {
        let mut col = [[0i32; N]; 21];
        fetch(p, x, y - 2, &mut col[..h + 5]);
        for r in 0..h {
            let v = half(vertical(&col, r, 0));
            out[r] = if dy == 2 { v } else { mix(v, col[r + 2 + oy]) };
        }
        return;
    }
    fetch(p, x - 2, y - 2, &mut src[..h + 5]);
    if dx != 2 && dy != 2 {
        for r in 0..h {
            out[r] = mix(half(horizontal(&src[r + 2 + oy])), half(vertical(&src, r, 2 + ox)));
        }
        return;
    }
    let mut rows = [[0i32; N]; 21];
    for r in 0..h + 5 {
        rows[r] = horizontal(&src[r]);
    }
    for r in 0..h {
        let d: [i32; N] = vertical(&rows, r, 0);
        let d: [i32; N] = map(|i| ((d[i] + 512) >> 10).clamp(0, max));
        out[r] = match (dx, dy) {
            (2, 2) => d,
            (2, _) => mix(d, half(rows[r + 2 + oy])),
            _ => mix(d, half(vertical(&src, r, 2 + ox))),
        };
    }
}

fn chroma<const N: usize, const S: usize>((p, a, b): Source, h: usize, out: &mut Rows<N>) {
    let (x, y, dx, dy) = (a >> 3, b >> 3, a & 7, b & 7);
    if dx == 0 && dy == 0 {
        fetch(p, x, y, &mut out[..h]);
        return;
    }
    let mut src = [[0i32; S]; 17];
    fetch(p, x, y, &mut src[..h + 1]);
    let (wa, wb, wc, wd) = ((8 - dx) * (8 - dy), dx * (8 - dy), (8 - dx) * dy, dx * dy);
    for r in 0..h {
        let (t, u) = (&src[r], &src[r + 1]);
        out[r] = map(|i| (wa * t[i] + wb * t[i + 1] + wc * u[i] + wd * u[i + 1] + 32) >> 6);
    }
}

#[inline(always)]
fn store<const N: usize>(dst: &mut Plane, (x, y, h): (usize, usize, usize), f: impl Fn(usize, usize) -> i32) {
    let stride = dst.w;
    for r in 0..h {
        let line = &mut dst.p[(y + r) * stride + x..][..N];
        let row: [i32; N] = map(|i| f(r, i));
        for (o, v) in line.iter_mut().zip(row) {
            *o = v as u16;
        }
    }
}

fn predict<const N: usize>(
    blend: Blend,
    chroma_plane: bool,
    dst: &mut Plane,
    at: (usize, usize, usize),
    first: Source,
    second: Option<Source>,
    filter: impl Fn(Source, usize, &mut Rows<N>),
) {
    let max = (1 << dst.depth) - 1;
    let Blend { factor: [f0, f1], shift, offset } = blend;
    let round = (1 << shift) >> 1;
    let plain = (f0, shift, offset) == (1, 0, 0);
    let (src, a, b) = first;
    let bits = if chroma_plane { 3 } else { 2 };
    let mask = (1 << bits) - 1;
    if second.is_none() && plain && (a | b) & mask == 0 {
        let (x, y) = (a >> bits, b >> bits);
        let (w, rows) = (src.w as i32, (src.p.len() / src.w) as i32);
        if x >= 0 && y >= 0 && x + N as i32 <= w && y + at.2 as i32 <= rows {
            for r in 0..at.2 {
                let from = &src.p[(y as usize + r) * src.w + x as usize..][..N];
                dst.p[(at.1 + r) * dst.w + at.0..][..N].copy_from_slice(from);
            }
            return;
        }
    }
    let mut p: Rows<N> = [[0; N]; 16];
    filter(first, at.2, &mut p);
    let Some(second) = second else {
        if plain {
            store::<N>(dst, at, |r, i| p[r][i]);
        } else {
            store::<N>(dst, at, |r, i| (((round + p[r][i] * f0) >> shift) + offset).clamp(0, max));
        }
        return;
    };
    let mut q: Rows<N> = [[0; N]; 16];
    filter(second, at.2, &mut q);
    if (f0, f1, shift, offset) == (1, 1, 1, 0) {
        store::<N>(dst, at, |r, i| (p[r][i] + q[r][i] + 1) >> 1);
    } else {
        store::<N>(dst, at, |r, i| (((round + p[r][i] * f0 + q[r][i] * f1) >> shift) + offset).clamp(0, max));
    }
}

impl Blend {
    /// Write a `w`×`h` prediction at (x, y). Widths are 4, 8 or 16 for
    /// luma and 2, 4 or 8 for chroma; heights are at most 16.
    pub(super) fn predict(
        self,
        dst: &mut Plane,
        chroma_plane: bool,
        (x, y, w, h): (usize, usize, usize, usize),
        first: Source,
        second: Option<Source>,
    ) {
        let at = (x, y, h);
        match (chroma_plane, w) {
            (false, 4) => predict::<4>(self, chroma_plane, dst, at, first, second, luma::<4, 9>),
            (false, 8) => predict::<8>(self, chroma_plane, dst, at, first, second, luma::<8, 13>),
            (false, _) => predict::<16>(self, chroma_plane, dst, at, first, second, luma::<16, 21>),
            (true, 2) => predict::<2>(self, chroma_plane, dst, at, first, second, chroma::<2, 3>),
            (true, 4) => predict::<4>(self, chroma_plane, dst, at, first, second, chroma::<4, 5>),
            (true, _) => predict::<8>(self, chroma_plane, dst, at, first, second, chroma::<8, 9>),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 8.4.2.2. Edge extension is applied before the six-tap filter. Keep the
    // intermediate horizontal results unrounded for the diagonal half sample.
    impl Plane {
        #[inline]
        fn get(&self, x: i32, y: i32) -> i32 {
            let x = x.clamp(0, self.w as i32 - 1) as usize;
            let y = y.clamp(0, (self.p.len() / self.w) as i32 - 1) as usize;
            self.p[y * self.w + x] as i32
        }
        fn chroma(&self, a: i32, b: i32) -> i32 {
            let (x, y, dx, dy) = (a >> 3, b >> 3, a & 7, b & 7);
            let line = |y| (8 - dx) * self.get(x, y) + dx * self.get(x + 1, y);
            ((8 - dy) * line(y) + dy * line(y + 1) + 32) >> 6
        }
        fn qpel(&self, a: i32, b: i32) -> i32 {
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

    const COPY: Blend = Blend { factor: [1, 0], shift: 0, offset: 0 };

    #[test]
    fn blocks_match_per_sample_prediction() {
        for depth in [8, 10] {
            let mut plane = Plane::new(48, 32, depth);
            let mut seed = 12345u32;
            for v in &mut plane.p {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = ((seed >> 8) as usize & ((1 << depth) - 1)) as u16;
            }
            let mut out = Plane::new(32, 32, depth);
            for (w, h) in [(4, 4), (4, 12), (8, 8), (16, 16), (16, 4)] {
                for (x, y) in [(12, 8), (-3, 5), (40, 25), (-30, -30), (70, 60), (2, 1)] {
                    for phase in 0..16 {
                        let (a, b) = (x * 4 + phase % 4, y * 4 + phase / 4);
                        COPY.predict(&mut out, false, (4, 4, w, h), (&plane, a, b), None);
                        for (r, i) in (0..h).flat_map(|r| (0..w).map(move |i| (r, i))) {
                            let want = plane.qpel(a + 4 * i as i32, b + 4 * r as i32);
                            let got = out.p[(r + 4) * 32 + i + 4] as i32;
                            assert_eq!(got, want, "luma {a},{b} {w}x{h} at {i},{r}");
                        }
                    }
                    let (cw, ch) = (w / 2, h / 2);
                    for phase in (0..64).step_by(5) {
                        let (a, b) = (x * 8 + phase % 8, y * 8 + phase / 8);
                        COPY.predict(&mut out, true, (2, 2, cw, ch), (&plane, a, b), None);
                        for (r, i) in (0..ch).flat_map(|r| (0..cw).map(move |i| (r, i))) {
                            let want = plane.chroma(a + 8 * i as i32, b + 8 * r as i32);
                            assert_eq!(out.p[(r + 2) * 32 + i + 2] as i32, want);
                        }
                    }
                }
            }
            let max = (1 << depth) - 1;
            for (factor, shift, offset) in [([1, 1], 1, 0), ([40, 24], 6, 0), ([-20, 90], 6, 7)] {
                let blend = Blend { factor, shift, offset };
                blend.predict(&mut out, false, (0, 0, 8, 8), (&plane, 9, 6), Some((&plane, 30, 17)));
                for (r, i) in (0..8).flat_map(|r| (0..8).map(move |i| (r, i))) {
                    let (u, v) = (4 * i as i32, 4 * r as i32);
                    let sum = (1 << shift >> 1)
                        + plane.qpel(9 + u, 6 + v) * factor[0]
                        + plane.qpel(30 + u, 17 + v) * factor[1];
                    assert_eq!(out.p[r * 32 + i] as i32, ((sum >> shift) + offset).clamp(0, max));
                }
            }
        }
    }
}
