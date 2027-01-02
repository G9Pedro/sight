//! Physically bounded lens coordinates for self-calibration.
//!
//! Stored parameters remain Brown–Conrady `[f, cx, cy, k1, k2, p1, p2]`. The
//! optimizer steps, regularizes and bounds them in image-referred coordinates:
//!
//! - `q[0]`: natural log of the focal length in pixels.
//! - `q[1]`, `q[2]`: principal-point offset from the image centre over the long side.
//! - `q[3]`, `q[4]`: fractional radial displacement at the image corner from k1
//!   and k2, that is `k1 s` and `k2 s²` with `s = (half diagonal / f)²`.
//! - `q[5]`, `q[6]`: tangential displacement at the corner over the half diagonal.
//!
//! Raw k1 and k2 scale with f² and f⁴, so one prior or bound on them cannot
//! serve both wide and telephoto lenses. Corner displacement means the same at
//! every focal length, and a focal step keeps the distortion seen in the image.

/// Admissible focal lengths over the long image side (110° to 7° of view).
pub const FOCAL_RANGE: [f64; 2] = [0.35, 8.0];
/// Largest principal-point offset over the long image side.
pub const CENTER_LIMIT: f64 = 0.05;
/// Corner displacement limits of the quadratic and quartic radial terms.
pub const K1_RANGE: [f64; 2] = [-0.25, 0.10];
pub const K2_LIMIT: f64 = 0.10;
pub const TANGENTIAL_LIMIT: f64 = 0.01;
/// Admissible pixel aspect ratio around one.
pub const ASPECT_LIMIT: f64 = 0.02;
/// Smallest slope of the radial map anywhere inside the image.
const MIN_SLOPE: f64 = 0.4;
/// Largest change of log focal length in one optimizer step.
const MAX_FOCAL_STEP: f64 = 0.3;

/// Typical spread of each coordinate over consumer and broadcast lenses.
pub const NOMINAL_SIGMA: [f64; 7] = [0.6, 0.01, 0.01, 0.04, 0.02, 0.002, 0.002];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalLens {
    pub width: f64,
    pub height: f64,
    /// Prior mean and sigma in physical coordinates. A zero sigma disables it.
    pub prior: [f64; 7],
    pub sigma: [f64; 7],
    /// Pixel noise variance in px², which puts priors in the units of the cost.
    pub noise_var: f64,
}

/// Smallest radial slope `d(r')/dr` for squared radii up to `reach` times the corner's.
fn min_slope(a: f64, b: f64, reach: f64) -> f64 {
    let slope = |u: f64| 1.0 + 3.0 * a * u + 5.0 * b * u * u;
    let mut least = slope(reach).min(1.0);
    if b > 0.0 {
        let vertex = -0.3 * a / b;
        if vertex > 0.0 && vertex < reach {
            least = least.min(slope(vertex));
        }
    }
    least
}

impl PhysicalLens {
    pub fn new(width: f64, height: f64) -> Self {
        let mut lens = Self {
            width: width.max(1.0),
            height: height.max(1.0),
            prior: [0.0; 7],
            sigma: [0.0; 7],
            noise_var: 1.0,
        };
        lens.prior[0] = (1.2 * lens.side()).ln();
        lens
    }

    pub fn side(&self) -> f64 {
        self.width.max(self.height)
    }

    pub fn center(&self) -> [f64; 2] {
        [(self.width - 1.0) / 2.0, (self.height - 1.0) / 2.0]
    }

    pub fn half_diagonal(&self) -> f64 {
        0.5 * self.width.hypot(self.height)
    }

    /// Squared normalized radius of the image corner.
    fn corner(&self, f: f64) -> f64 {
        (self.half_diagonal() / f).powi(2)
    }

    /// Tangential displacement at the corner per unit of p1 or p2.
    fn tangential(&self, f: f64) -> f64 {
        3.0 * self.half_diagonal() / f
    }

    pub fn focal_range(&self) -> [f64; 2] {
        FOCAL_RANGE.map(|k| k * self.side())
    }

    pub fn clamp_focal(&self, f: f64) -> f64 {
        let [lo, hi] = self.focal_range();
        if f.is_finite() {
            f.clamp(lo, hi)
        } else {
            1.2 * self.side()
        }
    }

    pub fn pinhole(&self, f: f64) -> [f64; 7] {
        let [cx, cy] = self.center();
        [self.clamp_focal(f), cx, cy, 0.0, 0.0, 0.0, 0.0]
    }

    pub fn encode(&self, p: &[f64; 7]) -> [f64; 7] {
        let [cx, cy] = self.center();
        let (d, s, t) = (self.side(), self.corner(p[0]), self.tangential(p[0]));
        [p[0].ln(), (p[1] - cx) / d, (p[2] - cy) / d, p[3] * s, p[4] * s * s, p[5] * t, p[6] * t]
    }

    pub fn decode(&self, q: &[f64; 7]) -> [f64; 7] {
        let [cx, cy] = self.center();
        let f = q[0].exp();
        let (d, s, t) = (self.side(), self.corner(f), self.tangential(f));
        [f, cx + q[1] * d, cy + q[2] * d, q[3] / s, q[4] / (s * s), q[5] / t, q[6] / t]
    }

    pub fn bounds(&self, k: usize) -> [f64; 2] {
        match k {
            0 => self.focal_range().map(f64::ln),
            1 | 2 => [-CENTER_LIMIT, CENTER_LIMIT],
            3 => K1_RANGE,
            4 => [-K2_LIMIT, K2_LIMIT],
            _ => [-TANGENTIAL_LIMIT, TANGENTIAL_LIMIT],
        }
    }

    /// Whether coordinate `k` rests within 1% of its range from a bound.
    pub fn at_bound(&self, q: &[f64; 7], k: usize) -> bool {
        let [lo, hi] = self.bounds(k);
        let tol = 0.01 * (hi - lo);
        q[k] <= lo + tol || q[k] >= hi - tol
    }

    /// True when the radial map keeps its slope out to the ray that lands on
    /// the image corner farthest from the principal point.
    pub fn fold_free(&self, q: &[f64; 7]) -> bool {
        let d = self.side();
        let far = (0.5 * self.width + q[1].abs() * d).hypot(0.5 * self.height + q[2].abs() * d)
            / self.half_diagonal();
        let (a, b) = (q[3], q[4]);
        let mut r = far;
        for _ in 0..12 {
            let u = r * r;
            let slope = 1.0 + 3.0 * a * u + 5.0 * b * u * u;
            if slope < 0.5 * MIN_SLOPE {
                return false;
            }
            r -= (r * (1.0 + a * u + b * u * u) - far) / slope;
        }
        min_slope(a, b, r * r) >= MIN_SLOPE - 1e-9
    }

    /// Nearest admissible lens. Distortion that would fold is scaled back.
    pub fn project(&self, mut q: [f64; 7]) -> [f64; 7] {
        for (k, v) in q.iter_mut().enumerate() {
            let [lo, hi] = self.bounds(k);
            *v = if v.is_finite() { v.clamp(lo, hi) } else { self.prior[k].clamp(lo, hi) };
        }
        let total = q[3] + q[4];
        let capped = total.clamp(K1_RANGE[0], K1_RANGE[1]);
        if capped != total {
            q[4] = (capped - q[3]).clamp(-K2_LIMIT, K2_LIMIT);
        }
        if !self.fold_free(&q) {
            let (a, b) = (q[3], q[4]);
            let scaled = |k: f64| {
                let mut r = q;
                r[3] = a * k;
                r[4] = b * k;
                r
            };
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if self.fold_free(&scaled(mid)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            q = scaled(lo);
        }
        q
    }

    /// The admissible lens nearest to `p`.
    pub fn admit(&self, p: &[f64; 7]) -> [f64; 7] {
        if !(p[0].is_finite() && p[0] > 0.0) {
            return self.pinhole(f64::NAN);
        }
        self.decode(&self.project(self.encode(p)))
    }

    /// Chain rule from raw lens columns to physical columns. A fixed
    /// distortion term keeps its raw value, so it adds nothing to the focal column.
    #[inline]
    pub(super) fn transform_jacobian(&self, p: &[f64; 7], free: &[bool; 7], j: &mut [f64; 8]) {
        let (d, s, t) = (self.side(), self.corner(p[0]), self.tangential(p[0]));
        let mut focal = p[0] * j[0];
        for (k, power) in [(3, 2.0), (4, 4.0), (5, 1.0), (6, 1.0)] {
            if free[k] {
                focal += power * p[k] * j[k];
            }
        }
        j[0] = focal;
        j[1] *= d;
        j[2] *= d;
        j[3] /= s;
        j[4] /= s * s;
        j[5] /= t;
        j[6] /= t;
    }

    /// One optimizer step in physical coordinates. Fixed terms keep their raw value.
    pub fn step(&self, p: &[f64; 7], free: &[bool; 7], delta: &[f64; 7]) -> [f64; 7] {
        let mut q = self.encode(p);
        for k in 0..7 {
            if free[k] {
                q[k] += if k == 0 { delta[k].clamp(-MAX_FOCAL_STEP, MAX_FOCAL_STEP) } else { delta[k] };
            }
        }
        let next = self.decode(&self.project(q));
        std::array::from_fn(|k| if free[k] { next[k] } else { p[k] })
    }

    /// Prior precision and residual in physical coordinates.
    pub(super) fn prior_term(&self, p: &[f64; 7], k: usize) -> Option<(f64, f64)> {
        let sigma = *self.sigma.get(k)?;
        if sigma <= 0.0 {
            return None;
        }
        Some((self.noise_var / (sigma * sigma), self.encode(p)[k] - self.prior[k]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinates_round_trip_and_ignore_focal_scale() {
        let lens = PhysicalLens::new(1920.0, 1080.0);
        for f in [900.0f64, 5000.0, 12000.0] {
            let q = [f.ln(), 0.01, -0.02, -0.03, 0.01, 0.001, -0.001];
            let p = lens.decode(&q);
            for (a, b) in lens.encode(&p).iter().zip(q) {
                assert!((a - b).abs() < 1e-12);
            }
            let r = lens.half_diagonal() / f;
            let [x, _] = crate::ba::distort(&[f, 0.0, 0.0, p[3], p[4], 0.0, 0.0], r, 0.0);
            assert!((x / r - 0.98).abs() < 1e-12);
        }
    }

    #[test]
    fn steps_stay_inside_bounds() {
        let lens = PhysicalLens::new(1920.0, 1080.0);
        let p = lens.step(&lens.pinhole(2000.0), &[true; 7], &[0.0, -1.0, 1.0, -5.0, 9.0, 1.0, -1.0]);
        let q = lens.encode(&p);
        for k in 0..7 {
            let [lo, hi] = lens.bounds(k);
            assert!(q[k] >= lo - 1e-12 && q[k] <= hi + 1e-12, "{k}: {}", q[k]);
        }
        let far = lens.admit(&[40000.0, 850.0, 2293.0, -2.8, 7.14, 0.0, 0.0]);
        assert!((far[0] - 8.0 * 1920.0).abs() < 1e-6);
        assert!(lens.fold_free(&lens.encode(&far)));
    }

    #[test]
    fn fold_guard_keeps_every_image_corner_invertible() {
        let lens = PhysicalLens::new(1920.0, 1080.0);
        for i in 0..=14 {
            for j in 0..=8 {
                for c in [0.0, CENTER_LIMIT] {
                    let q = lens.project([
                        1500f64.ln(),
                        c,
                        c,
                        -0.25 + 0.025 * i as f64,
                        -0.1 + 0.025 * j as f64,
                        0.0,
                        0.0,
                    ]);
                    let p = lens.decode(&q);
                    for px in [[0.0, 0.0], [1919.0, 0.0], [0.0, 1079.0], [1919.0, 1079.0]] {
                        let [x, y] = crate::ba::undistort(&p, px);
                        let [u, v] = crate::ba::distort(&p, x, y);
                        assert!((p[1] + p[0] * u - px[0]).hypot(p[2] + p[0] * v - px[1]) < 1e-6);
                    }
                }
            }
        }
    }
}
