//! Dominant gradients and rotation-normalized 128-element descriptors.

use super::gray::Gray;

/// Compute polar gradients once where many descriptor windows overlap.
/// Sparse scales use the same formula directly, without allocating a plane.
pub(super) struct Gradients<'a> {
    image: &'a Gray,
    plane: Vec<(f32, f32)>,
}

impl<'a> Gradients<'a> {
    pub(super) fn new(image: &'a Gray, cache: bool) -> Self {
        let mut result = Self { image, plane: Vec::new() };
        if cache {
            let mut plane = vec![(0., 0.); image.v.len()];
            for y in 1..image.h.saturating_sub(1) {
                for x in 1..image.w.saturating_sub(1) {
                    let i = y * image.w + x;
                    plane[i] = result.compute(i);
                }
            }
            result.plane = plane;
        }
        result
    }

    #[inline]
    fn compute(&self, i: usize) -> (f32, f32) {
        let Gray { w, v, .. } = self.image;
        let gx = v[i + 1] - v[i - 1];
        let gy = v[i + w] - v[i - w];
        ((gx * gx + gy * gy).sqrt(), gy.atan2(gx))
    }

    #[inline]
    fn at(&self, x: isize, y: isize) -> (f32, f32) {
        let i = y as usize * self.image.w + x as usize;
        if self.plane.is_empty() {
            self.compute(i)
        } else {
            self.plane[i]
        }
    }
}

pub(super) fn orientations(field: &Gradients, x: f32, y: f32, sigma: f32) -> Vec<f32> {
    let g = field.image;
    const BINS: usize = 36;
    let sw = 1.5 * sigma;
    let rad = (3.0 * sw).round() as isize;
    let mut hist = [0f32; BINS];
    let (cx, cy) = (x.round() as isize, y.round() as isize);
    let (fx, fy) = (x - cx as f32, y - cy as f32);
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let (px, py) = (cx + dx, cy + dy);
            if px < 1 || py < 1 || px >= g.w as isize - 1 || py >= g.h as isize - 1 {
                continue;
            }
            let ox = dx as f32 - fx;
            let oy = dy as f32 - fy;
            let (mag, ang) = field.at(px, py);
            let wgt = (-(ox * ox + oy * oy) / (2.0 * sw * sw)).exp();
            let b =
                ((ang + std::f32::consts::PI) / (2.0 * std::f32::consts::PI) * BINS as f32).floor() as isize;
            hist[b.rem_euclid(BINS as isize) as usize] += wgt * mag;
        }
    }
    for _ in 0..2 {
        let h0 = hist;
        for i in 0..BINS {
            hist[i] = (h0[(i + BINS - 2) % BINS] + h0[(i + 2) % BINS]) / 16.0
                + 4.0 * (h0[(i + BINS - 1) % BINS] + h0[(i + 1) % BINS]) / 16.0
                + 6.0 * h0[i] / 16.0;
        }
    }
    let maxv = hist.iter().copied().fold(0f32, f32::max);
    if maxv.is_nan() || maxv <= 0.0 {
        return vec![0.0];
    }
    let mut peaks: Vec<(f32, f32)> = vec![];
    for i in 0..BINS {
        let l = hist[(i + BINS - 1) % BINS];
        let r = hist[(i + 1) % BINS];
        let c = hist[i];
        if c > l && c > r && c >= 0.8 * maxv {
            let denom = l - 2.0 * c + r;
            let off = if denom.abs() > 1e-12 { 0.5 * (l - r) / denom } else { 0.0 };
            let bin = i as f32 + 0.5 + off;
            let ang = bin / BINS as f32 * 2.0 * std::f32::consts::PI - std::f32::consts::PI;
            peaks.push((c, ang));
        }
    }
    peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    peaks.truncate(2);
    if peaks.is_empty() {
        vec![0.0]
    } else {
        peaks.into_iter().map(|p| p.1).collect()
    }
}

pub(crate) fn descriptor(g: &Gray, x: f32, y: f32, sigma: f32, angle: f32) -> [f32; 128] {
    describe(&Gradients::new(g, false), x, y, sigma, angle)
}

pub(super) fn describe(field: &Gradients, x: f32, y: f32, sigma: f32, angle: f32) -> [f32; 128] {
    let g = field.image;
    const D: usize = 4;
    const N: usize = 8;
    let hw = 3.0 * sigma;
    let rad = ((hw * std::f32::consts::SQRT_2 * (D as f32 + 1.0) * 0.5).round() as isize)
        .min(((g.w * g.w + g.h * g.h) as f32).sqrt() as isize);
    let (ca, sa) = (angle.cos(), angle.sin());
    let mut hist = [0f32; (D + 2) * (D + 2) * (N + 2)];
    let bins_per_rad = N as f32 / (2.0 * std::f32::consts::PI);
    let exp_scale = -1.0 / (D as f32 * D as f32 * 0.5);
    let (cx, cy) = (x.round() as isize, y.round() as isize);
    let (fx, fy) = (x - cx as f32, y - cy as f32);
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            let ox = dx as f32 - fx;
            let oy = dy as f32 - fy;
            let c_rot = (ca * ox + sa * oy) / hw;
            let r_rot = (-sa * ox + ca * oy) / hw;
            let rbin = r_rot + D as f32 / 2.0 - 0.5;
            let cbin = c_rot + D as f32 / 2.0 - 0.5;
            if rbin <= -1.0 || rbin >= D as f32 || cbin <= -1.0 || cbin >= D as f32 {
                continue;
            }
            let (px, py) = (cx + dx, cy + dy);
            if px < 1 || py < 1 || px >= g.w as isize - 1 || py >= g.h as isize - 1 {
                continue;
            }
            let (mag, direction) = field.at(px, py);
            let mag = mag * ((c_rot * c_rot + r_rot * r_rot) * exp_scale).exp();
            let mut ori = direction - angle;
            while ori < 0.0 {
                ori += 2.0 * std::f32::consts::PI;
            }
            while ori >= 2.0 * std::f32::consts::PI {
                ori -= 2.0 * std::f32::consts::PI;
            }
            let obin = ori * bins_per_rad;
            let (r0, c0, o0) = (rbin.floor(), cbin.floor(), obin.floor());
            let (dr, dc, dob) = (rbin - r0, cbin - c0, obin - o0);
            let (r0, c0, o0) = (r0 as isize, c0 as isize, o0 as isize);
            for (ri, wr) in [(r0, 1.0 - dr), (r0 + 1, dr)] {
                if ri < -1 || ri > D as isize {
                    continue;
                }
                for (ci, wc) in [(c0, 1.0 - dc), (c0 + 1, dc)] {
                    if ci < -1 || ci > D as isize {
                        continue;
                    }
                    for (oi, wo) in [(o0, 1.0 - dob), (o0 + 1, dob)] {
                        let oi = oi.rem_euclid(N as isize) as usize;
                        let idx = ((ri + 1) as usize * (D + 2) + (ci + 1) as usize) * (N + 2) + oi;
                        hist[idx] += mag * wr * wc * wo;
                    }
                }
            }
        }
    }
    let mut d = [0f32; 128];
    for r in 0..D {
        for c in 0..D {
            for o in 0..N {
                d[(r * D + c) * N + o] = hist[((r + 1) * (D + 2) + (c + 1)) * (N + 2) + o];
            }
        }
    }
    let n2: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    if n2 > 1e-12 {
        let clip = 0.2 * n2;
        for v in d.iter_mut() {
            *v = v.min(clip);
        }
    }
    let l1: f32 = d.iter().sum();
    if l1 > 1e-12 {
        for v in d.iter_mut() {
            *v = (*v / l1).sqrt();
        }
        let rn: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
        if rn > 1e-12 {
            for v in d.iter_mut() {
                *v /= rn;
            }
        }
    }
    d
}

#[test]
fn gradient_cache_is_bit_exact_at_edges_and_interior() {
    let g = Gray { w: 61, h: 47, v: (0..61 * 47).map(|i| (i * 103 % 257) as f32 / 256.).collect() };
    let field = Gradients::new(&g, true);
    let direct = Gradients::new(&g, false);
    for (x, y) in [(1.1, 0.2), (30., 20.8), (59.7, 45.5)] {
        let angles = orientations(&field, x, y, 1.9);
        assert_eq!(angles, orientations(&direct, x, y, 1.9));
        for a in angles {
            assert_eq!(describe(&field, x, y, 1.9, a), descriptor(&g, x, y, 1.9, a));
        }
    }
}
