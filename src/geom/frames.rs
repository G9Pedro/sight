//! Row-major world-to-camera transforms. +Z is forward and +Y is image down.
//! Distortion belongs to the lens, after perspective division.
use super::{mv3, M3, RAD, V2, V3};

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct WorldPoint(pub V3);
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct CameraPoint(pub V3);
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Pixel(pub V2);
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct NormalizedRay(pub V2);
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Degrees(pub f64);
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Radians(pub f64);

impl From<Degrees> for Radians {
    fn from(angle: Degrees) -> Self {
        Self(angle.0 / RAD)
    }
}

#[derive(Clone, Copy)]
pub struct WorldToCamera<'a> {
    pub rotation: &'a M3,
    pub translation: &'a V3,
}

impl WorldToCamera<'_> {
    /// Rotation-only coordinates also enter the left rotation Jacobian.
    #[inline]
    pub fn rotate(self, point: WorldPoint) -> CameraPoint {
        CameraPoint(mv3(self.rotation, &point.0))
    }

    #[inline]
    pub fn transform(self, point: WorldPoint) -> CameraPoint {
        let rotated = self.rotate(point);
        CameraPoint(std::array::from_fn(|i| rotated.0[i] + self.translation[i]))
    }
}

impl CameraPoint {
    #[inline]
    pub fn ray(self, near: f64) -> Option<NormalizedRay> {
        let [x, y, z] = self.0;
        if !(z > near && near >= 0. && z.is_finite()) {
            return None;
        }
        let ray = [x / z, y / z];
        ray.iter().all(|v| v.is_finite()).then_some(NormalizedRay(ray))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::geom::Camera;

    #[test]
    fn both_camera_paths_use_the_same_handedness() {
        let camera = Camera::look_at([3., -5., 2.], [0., 0., 0.], 1024., 640., 480.);
        let lens = [camera.f, camera.cx, camera.cy, 0., 0., 0., 0.];
        for point in [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]] {
            let pixel = camera.project_visible(WorldPoint(point)).unwrap();
            let auto = crate::ba::project_px(&camera.r, &camera.t, &lens, &point).unwrap();
            assert!(super::super::dist2(&pixel.0, &auto) < 1e-10);
        }
        let behind = [6., -10., 4.];
        assert_eq!(camera.project_visible(WorldPoint(behind)), None);
        assert_eq!(crate::ba::project_px(&camera.r, &camera.t, &lens, &behind), None);
    }
}
