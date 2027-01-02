//! Prefiltered image pyramid, normalized 13x13 patches and
//! inverse-compositional Lucas-Kanade alignment.

use crate::features::{blur, downsample, Gray};
use crate::geom::V2;

const RADIUS: usize = 6;
const SIDE: usize = 2 * RADIUS + 1;
const SAMPLES: usize = SIDE * SIDE;
/// Padded with zeros to whole SIMD lanes.
const LANES: usize = SAMPLES.next_multiple_of(8);
const INV_SAMPLES: f32 = 1.0 / SAMPLES as f32;
/// Pixels kept clear around a footprint for the four-tap bicubic kernel.
const MARGIN: f64 = 2.0;

const FINE_SIGMA: f32 = 0.6;
const COARSE_SIGMA: f32 = 1.0;
const MIN_STD: f32 = 1e-6;
/// Largest accepted `trace^2 / det` of the gradient Hessian. Higher values
/// describe a single edge, along which the patch slides.
const MAX_ANISOTROPY: f32 = 20.0;
const MIN_HESSIAN_DET: f32 = 1e-6;
/// Gain, bias and the two shift components.
const FITTED_PARAMS: usize = 4;

pub(super) type Warp = [f64; 4];
pub(super) const IDENTITY: Warp = [1.0, 0.0, 0.0, 1.0];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Level {
    Fine,
    Coarse,
}

impl Level {
    fn scale(self) -> f64 {
        match self {
            Level::Fine => 1.0,
            Level::Coarse => 2.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Filter {
    Bilinear,
    Bicubic,
}

/// Lightly smoothed full-resolution image and an antialiased half-resolution copy.
pub(super) struct Pyramid {
    fine: Gray,
    coarse: Gray,
}

impl Pyramid {
    pub(super) fn new(g: &Gray) -> Option<Pyramid> {
        let usable = g.w > 2 * SIDE && g.h > 2 * SIDE && g.w.checked_mul(g.h) == Some(g.v.len());
        if !usable {
            return None;
        }
        let fine = blur(g, FINE_SIGMA);
        let coarse = downsample(&blur(&fine, COARSE_SIGMA));
        Some(Pyramid { fine, coarse })
    }

    pub(super) fn size(&self) -> (usize, usize) {
        (self.fine.w, self.fine.h)
    }

    fn image(&self, level: Level) -> &Gray {
        match level {
            Level::Fine => &self.fine,
            Level::Coarse => &self.coarse,
        }
    }
}

/// Zero-mean, unit-variance patch samples.
#[derive(Clone, Copy)]
pub(super) struct Patch([f32; LANES]);

impl Default for Patch {
    fn default() -> Self {
        Patch([0.0; LANES])
    }
}

fn fold(acc: &[f32; 8]) -> f32 {
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

fn sum(v: &[f32; LANES]) -> f32 {
    let mut acc = [0f32; 8];
    for c in v.chunks_exact(8) {
        for i in 0..8 {
            acc[i] += c[i];
        }
    }
    fold(&acc)
}

/// Mean product over the patch: the normalized cross-correlation of two patches.
fn mean_product(a: &[f32; LANES], b: &[f32; LANES]) -> f32 {
    let mut acc = [0f32; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    fold(&acc) * INV_SAMPLES
}

impl Patch {
    pub(super) fn ncc(&self, other: &Patch) -> f64 {
        f64::from(mean_product(&self.0, &other.0))
    }

    pub(super) fn accumulate(&mut self, other: &Patch) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a += b;
        }
    }

    /// Returns the standard deviation before normalization.
    pub(super) fn normalize(&mut self) -> Option<f64> {
        let mean = sum(&self.0) * INV_SAMPLES;
        for v in &mut self.0[..SAMPLES] {
            *v -= mean;
        }
        let std = mean_product(&self.0, &self.0).sqrt();
        if !std.is_finite() || std <= MIN_STD {
            return None;
        }
        let inv = 1.0 / std;
        for v in &mut self.0[..SAMPLES] {
            *v *= inv;
        }
        Some(f64::from(std))
    }
}

#[inline(always)]
fn catmull_rom(f: f32) -> [f32; 4] {
    let f2 = f * f;
    let f3 = f2 * f;
    [-0.5 * f + f2 - 0.5 * f3, 1.0 - 2.5 * f2 + 1.5 * f3, 0.5 * f + 2.0 * f2 - 1.5 * f3, 0.5 * (f3 - f2)]
}

#[inline(always)]
fn bicubic(g: &Gray, x: f64, y: f64) -> f32 {
    let (xi, yi) = (x as usize, y as usize);
    let wx = catmull_rom((x - xi as f64) as f32);
    let wy = catmull_rom((y - yi as f64) as f32);
    let base = (yi - 1) * g.w + xi - 1;
    let mut acc = 0.0;
    for (j, w) in wy.iter().enumerate() {
        let r = &g.v[base + j * g.w..base + j * g.w + 4];
        acc += w * (wx[0] * r[0] + wx[1] * r[1] + wx[2] * r[2] + wx[3] * r[3]);
    }
    acc
}

#[inline(always)]
fn bilinear(g: &Gray, x: f64, y: f64) -> f32 {
    let (xi, yi) = (x as usize, y as usize);
    let (fx, fy) = ((x - xi as f64) as f32, (y - yi as f64) as f32);
    let base = yi * g.w + xi;
    let (r0, r1) = (&g.v[base..base + 2], &g.v[base + g.w..base + g.w + 2]);
    let top = r0[0] + fx * (r0[1] - r0[0]);
    let bottom = r1[0] + fx * (r1[1] - r1[0]);
    top + fy * (bottom - top)
}

fn gather<F: Fn(&Gray, f64, f64) -> f32>(g: &Gray, c: V2, a: &Warp, tap: F, out: &mut Patch) {
    let r = RADIUS as f64;
    for (j, row) in out.0[..SAMPLES].chunks_exact_mut(SIDE).enumerate() {
        let dy = j as f64 - r;
        let x0 = c[0] + a[1] * dy - a[0] * r;
        let y0 = c[1] + a[3] * dy - a[2] * r;
        for (i, v) in row.iter_mut().enumerate() {
            *v = tap(g, x0 + a[0] * i as f64, y0 + a[2] * i as f64);
        }
    }
}

/// Sample a normalized patch around full-resolution pixel `u`.
/// Returns the patch's standard deviation before normalization.
pub(super) fn sample(
    pyr: &Pyramid,
    level: Level,
    u: V2,
    a: &Warp,
    filter: Filter,
    out: &mut Patch,
) -> Option<f64> {
    let g = pyr.image(level);
    let s = level.scale();
    let c = [u[0] / s, u[1] / s];
    let rx = RADIUS as f64 * (a[0].abs() + a[1].abs()) + MARGIN;
    let ry = RADIUS as f64 * (a[2].abs() + a[3].abs()) + MARGIN;
    // Written so that NaN coordinates are rejected too.
    let inside = c[0] > rx && c[1] > ry && c[0] < g.w as f64 - 1.0 - rx && c[1] < g.h as f64 - 1.0 - ry;
    if !inside {
        return None;
    }
    match filter {
        Filter::Bilinear => gather(g, c, a, bilinear, out),
        Filter::Bicubic => gather(g, c, a, bicubic, out),
    }
    out.normalize()
}

/// Template with gradients orthogonal to gain and bias and the inverse Hessian.
pub(super) struct Template {
    pub(super) patch: Patch,
    gx: [f32; LANES],
    gy: [f32; LANES],
    /// Inverse of the mean gradient Hessian `[xx, xy, yy]`.
    inv: [f32; 3],
}

#[derive(Clone, Copy)]
pub(super) struct Search {
    pub(super) level: Level,
    pub(super) filter: Filter,
    pub(super) iters: usize,
    pub(super) tolerance: f64,
}

impl Template {
    pub(super) fn new(patch: Patch) -> Option<Template> {
        let t = &patch.0;
        let (mut gx, mut gy) = ([0f32; LANES], [0f32; LANES]);
        for j in 0..SIDE {
            let (j0, j1) = (j.saturating_sub(1), (j + 1).min(SIDE - 1));
            for i in 0..SIDE {
                let (i0, i1) = (i.saturating_sub(1), (i + 1).min(SIDE - 1));
                gx[j * SIDE + i] = (t[j * SIDE + i1] - t[j * SIDE + i0]) / (i1 - i0) as f32;
                gy[j * SIDE + i] = (t[j1 * SIDE + i] - t[j0 * SIDE + i]) / (j1 - j0) as f32;
            }
        }
        for g in [&mut gx, &mut gy] {
            let mean = sum(g) * INV_SAMPLES;
            let gain = mean_product(g, t);
            for (v, tv) in g[..SAMPLES].iter_mut().zip(t) {
                *v -= mean + gain * tv;
            }
        }
        let (a, b, c) = (mean_product(&gx, &gx), mean_product(&gx, &gy), mean_product(&gy, &gy));
        let det = a * c - b * b;
        let localizable = det >= MIN_HESSIAN_DET && (a + c) * (a + c) <= MAX_ANISOTROPY * det;
        if !localizable {
            return None;
        }
        Some(Template { patch, gx, gy, inv: [c / det, -b / det, a / det] })
    }

    /// Align the template to `pyr` starting at `u`. On success `out` holds the
    /// aligned samples and the result is the new centre and its correlation.
    pub(super) fn align(
        &self,
        pyr: &Pyramid,
        mut u: V2,
        a: &Warp,
        search: Search,
        out: &mut Patch,
    ) -> Option<(V2, f64)> {
        let s = search.level.scale();
        sample(pyr, search.level, u, a, search.filter, out)?;
        for _ in 0..search.iters {
            let bx = mean_product(&self.gx, &out.0);
            let by = mean_product(&self.gy, &out.0);
            let dx = f64::from(self.inv[0] * bx + self.inv[1] * by);
            let dy = f64::from(self.inv[1] * bx + self.inv[2] * by);
            let (mut ux, mut uy) = (a[0] * dx + a[1] * dy, a[2] * dx + a[3] * dy);
            let step = (ux * ux + uy * uy).sqrt();
            if step > 1.0 {
                ux /= step;
                uy /= step;
            }
            u = [u[0] - ux * s, u[1] - uy * s];
            sample(pyr, search.level, u, a, search.filter, out)?;
            if step < search.tolerance {
                break;
            }
        }
        Some((u, self.patch.ncc(out)))
    }

    /// Covariance `[xx, xy, yy]` in view pixels of an alignment with
    /// correlation `ncc`, assuming independent sample noise.
    pub(super) fn covariance(&self, ncc: f64, a: &Warp) -> [f64; 3] {
        let var = (2.0 * (1.0 - ncc)).max(0.0) / (SAMPLES - FITTED_PARAMS) as f64;
        let [xx, xy, yy] = self.inv.map(|v| f64::from(v) * var);
        let m0 = a[0] * xx + a[1] * xy;
        let m1 = a[0] * xy + a[1] * yy;
        let n0 = a[2] * xx + a[3] * xy;
        let n1 = a[2] * xy + a[3] * yy;
        [m0 * a[0] + m1 * a[1], m0 * a[2] + m1 * a[3], n0 * a[2] + n1 * a[3]]
    }
}
