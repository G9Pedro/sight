//! Pixel derivatives for both camera models. A local derivative is w.r.t.
//! camera XYZ. Only the pullback through R gives a world-space derivative.
use super::{cross, dot, Camera, CameraPoint, Pixel, WorldPoint, M3, V2, V3};

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct CameraJacobian(pub [V3; 2]);

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct WorldJacobian(pub [V3; 2]);

impl CameraJacobian {
    #[inline]
    pub fn world(self, rotation: &M3) -> WorldJacobian {
        WorldJacobian(self.0.map(|g| {
            std::array::from_fn(|k| g[0] * rotation[k] + g[1] * rotation[3 + k] + g[2] * rotation[6 + k])
        }))
    }

    /// Left increments exp([δ]×)v. Use v = R X for independently
    /// parameterized translation, or R X + t for a full camera twist.
    #[inline]
    pub fn left_rotation(self, v: CameraPoint) -> [V3; 2] {
        self.0.map(|g| cross(&v.0, &g))
    }

    /// Survey cameras store an absolute rotation vector about a local
    /// origin. Transport its increments through the SO(3) left Jacobian.
    #[inline]
    pub(crate) fn rotation_column(self, v: CameraPoint, left: &M3, column: usize) -> V2 {
        let axis = [left[column], left[3 + column], left[6 + column]];
        let delta = cross(&axis, &v.0);
        self.0.map(|g| dot(&g, &delta))
    }
}

/// The camera and lens terms needed for capture design. Log focal is
/// dimensionless. Radial is the inverse model's half-diagonal coefficient.
#[derive(Clone, Copy, Debug)]
pub struct ProjectedPoint {
    pub pixel: Pixel,
    pub camera: CameraJacobian,
    pub world: WorldJacobian,
    pub rotated: CameraPoint,
    pub position: CameraPoint,
    pub log_focal: V2,
    pub radial: V2,
}

impl Camera {
    /// Degrees per radian of the fitted rotation vector. At nadir the
    /// direction of the derivative is undefined, so omit the horizon action.
    pub(crate) fn tilt_gradient(&self, rotation_vector: &V3) -> Option<V3> {
        let left = super::so3_left_jac(rotation_vector);
        let [x, y] = [self.r[2], self.r[5]];
        let sin_tilt = x.hypot(y);
        if sin_tilt <= 1e-12 || !sin_tilt.is_finite() {
            return None;
        }
        Some(std::array::from_fn(|k| (left[k] * y - left[3 + k] * x) * super::RAD / sin_tilt))
    }

    /// Reject invisible or noninvertible predictions before crediting them
    /// with information in either the discrete or continuous view planner.
    pub fn linearize_visible(&self, point: WorldPoint, near: f64) -> Option<ProjectedPoint> {
        let rotated = self.extrinsics().rotate(point);
        let position = CameraPoint(std::array::from_fn(|i| rotated.0[i] + self.t[i]));
        let [x, y, depth] = position.0;
        if !(depth > near && near >= 0. && depth.is_finite() && self.f > 0.) {
            return None;
        }
        let ideal = [self.cx + self.f * x / depth, self.cy + self.f * y / depth];
        let (pixel, lens, radial) = self.distort_with_jac(&ideal);
        let recovered = self.undistort(&pixel);
        if !(0..2).all(|i| pixel[i].is_finite() && (ideal[i] - recovered[i]).abs() <= 1e-5) {
            return None;
        }
        let du = ideal[0] - self.cx;
        let dv = ideal[1] - self.cy;
        let log_focal = lens.map(|[a, b]| a * du + b * dv);
        let camera = CameraJacobian(std::array::from_fn(|k| {
            let [a, b] = lens[k];
            [a * self.f / depth, b * self.f / depth, -log_focal[k] / depth]
        }));
        let world = camera.world(&self.r);
        if !world.0.iter().flatten().chain(&radial).chain(&log_focal).all(|v| v.is_finite()) {
            return None;
        }
        Some(ProjectedPoint { pixel: Pixel(pixel), camera, world, rotated, position, log_focal, radial })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{mul3, rodrigues};

    #[test]
    fn independent_translation_and_rotation_columns_match_central_differences() {
        let camera = Camera {
            r: rodrigues(&[0.31, 0.1, -0.23]),
            t: [0.8, -0.3, 4.3],
            f: 909.,
            cx: 480.,
            cy: 300.,
            k1: 0.045,
        };
        let x = WorldPoint([0.44, -0.17, 0.32]);
        let j = camera.linearize_visible(x, 1e-6).unwrap();
        assert_eq!(j.pixel, camera.project_visible(x).unwrap());
        let rotation = j.camera.left_rotation(j.rotated);
        for column in 0..11 {
            let sample = |step: f64| {
                let mut cam = camera;
                let mut point = x;
                match column {
                    0..=2 => {
                        let mut axis = [0.; 3];
                        axis[column] = step;
                        cam.r = mul3(&rodrigues(&axis), &cam.r);
                    }
                    3..=5 => cam.t[column - 3] += step,
                    6 => cam.f *= step.exp(),
                    7 => cam.k1 += step,
                    _ => point.0[column - 8] += step,
                }
                cam.project(&point.0).0
            };
            let (hi, lo) = (sample(1e-6), sample(-1e-6));
            for k in 0..2 {
                let exact = match column {
                    0..=2 => rotation[k][column],
                    3..=5 => j.camera.0[k][column - 3],
                    6 => j.log_focal[k],
                    7 => j.radial[k],
                    _ => j.world.0[k][column - 8],
                };
                assert!((exact - (hi[k] - lo[k]) / 2e-6).abs() < 1e-5, "column {column}, pixel {k}");
            }
        }
        assert!(camera.linearize_visible(WorldPoint([0., 0., -8.]), 0.).is_none());
        assert!(camera.linearize_visible(WorldPoint([f64::NAN, 0., 0.]), 0.).is_none());
    }

    #[test]
    fn horizon_uses_fitted_rotation_vector_coordinates() {
        let base = Camera::look_at([4., -1., 3.], [0.; 3], 800., 320., 240.);
        let make = |w| Camera { r: mul3(&rodrigues(&w), &base.r), ..base };
        let w = [0.27, -0.19, 0.22];
        let gradient = make(w).tilt_gradient(&w).unwrap();
        for k in 0..3 {
            let mut hi = w;
            let mut lo = w;
            hi[k] += 1e-6;
            lo[k] -= 1e-6;
            let numeric = (make(hi).tilt_from_nadir_deg() - make(lo).tilt_from_nadir_deg()) / 2e-6;
            assert!((gradient[k] - numeric).abs() < 1e-6);
        }
        let vertical = Camera::look_at([0., 0., 3.], [0.; 3], 800., 320., 240.);
        assert!(vertical.tilt_gradient(&[0.; 3]).is_none());
    }
}
