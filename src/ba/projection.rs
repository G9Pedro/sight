//! Projection, lens distortion, analytic observation Jacobians and point refinement.
/// Positional compatibility input for callers of `refine_point_3d`.
pub type PointObservation = (M3, V3, [f64; 7], f64, V2);

use super::{damped_inv_sym3, BaCamera, BaLens, RobustLoss};
use crate::geom::{
    CameraJacobian, CameraPoint, NormalizedRay, Pixel, WorldJacobian, WorldPoint, WorldToCamera, M3, V2, V3,
};

/// A borrowed observation carries a pixel measurement, the camera transform
/// and its forward distortion parameters. Track refinement copies no matrices.
#[derive(Clone, Copy)]
pub struct TrackObservation<'a> {
    pose: WorldToCamera<'a>,
    lens: &'a [f64; 7],
    aspect: f64,
    pixel: Pixel,
}

impl BaCamera {
    pub fn extrinsics(&self) -> WorldToCamera<'_> {
        WorldToCamera { rotation: &self.r, translation: &self.t }
    }
}

impl<'a> TrackObservation<'a> {
    pub fn new(camera: &'a BaCamera, lens: &'a BaLens, pixel: Pixel) -> Self {
        Self { pose: camera.extrinsics(), lens: &lens.p, aspect: aspect_ratio(lens.aspect), pixel }
    }

    pub fn predict(self, point: WorldPoint) -> Option<Pixel> {
        let ray = self.pose.transform(point).ray(1e-9)?;
        to_pixel(self.lens, self.aspect, sample::<false>(self.lens, ray).distorted)
    }
}

impl<'a> From<&'a PointObservation> for TrackObservation<'a> {
    fn from((rotation, translation, lens, aspect, pixel): &'a PointObservation) -> Self {
        Self {
            pose: WorldToCamera { rotation, translation },
            lens,
            aspect: aspect_ratio(*aspect),
            pixel: Pixel(*pixel),
        }
    }
}

/// Forward Brown–Conrady map in normalized coordinates. This is distinct
/// from the one-coefficient inverse radial model used in survey scenes.
struct LensSample {
    distorted: V2,
    derivative: [V2; 2],
    r2: f64,
}

#[inline]
fn sample<const BA: bool>(l: &[f64; 7], NormalizedRay([x, y]): NormalizedRay) -> LensSample {
    let [_, _, _, k1, k2, p1, p2] = *l;
    let r2 = x * x + y * y;
    // Preserve the original evaluation order of each solver. Reassociating
    // these products changes rounding and can alter later inlier decisions.
    let radial4 = if BA { k2 * (r2 * r2) } else { k2 * r2 * r2 };
    let rad = 1.0 + k1 * r2 + radial4;
    let drad = k1 + 2.0 * k2 * r2;
    let a = rad + 2.0 * x * x * drad + 2.0 * p1 * y + 6.0 * p2 * x;
    let b = 2.0 * x * y * drad + 2.0 * p1 * x + 2.0 * p2 * y;
    let d = rad + 2.0 * y * y * drad + 6.0 * p1 * y + 2.0 * p2 * x;
    LensSample {
        distorted: [
            x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
        ],
        derivative: [[a, b], [b, d]],
        r2,
    }
}

#[inline]
pub fn distort(l: &[f64; 7], x: f64, y: f64) -> V2 {
    sample::<false>(l, NormalizedRay([x, y])).distorted
}

#[inline]
fn aspect_ratio(aspect: f64) -> f64 {
    if aspect > 0.0 && aspect.is_finite() {
        aspect
    } else {
        1.0
    }
}

#[inline]
fn to_pixel(l: &[f64; 7], aspect: f64, [x, y]: V2) -> Option<Pixel> {
    let px = [l[1] + l[0] * x, l[2] + l[0] * aspect * y];
    (l[0] > 0.0 && px.iter().all(|v| v.is_finite())).then_some(Pixel(px))
}

struct Projection {
    pixel: Pixel,
    camera: CameraJacobian,
    world: WorldJacobian,
    lens: [[f64; 8]; 2],
}

/// Compose perspective division, the calibrated lens and pose once. The
/// optimizer, photometric warp and track refiner consume different columns.
#[inline]
fn differential<const BA: bool>(
    r: &M3,
    point: CameraPoint,
    l: &[f64; 7],
    aspect: f64,
    near: f64,
) -> Option<Projection> {
    let [x, y, z] = point.0;
    if z <= near || !z.is_finite() {
        return None;
    }
    let iz = 1.0 / z;
    let xn = x * iz;
    let yn = y * iz;
    let LensSample { distorted, derivative, r2 } = sample::<BA>(l, NormalizedRay([xn, yn]));
    let pixel = to_pixel(l, aspect, distorted)?;
    let [dxp, dyp] = distorted;
    let fx = l[0];
    let fy = fx * aspect;
    let r4 = r2 * r2;
    let dn0 = [iz, 0., -xn * iz];
    let dn1 = [0., iz, -yn * iz];
    let camera: [V3; 2] = std::array::from_fn(|row| {
        let [a, b] = derivative[row];
        let f = [fx, fy][row];
        if BA {
            std::array::from_fn(|i| f * (a * dn0[i] + b * dn1[i]))
        } else {
            [f * a * iz, f * b * iz, -f * (a * xn + b * yn) * iz]
        }
    });
    let camera = CameraJacobian(camera);
    let world = camera.world(r);
    let lens = [
        [dxp, 1.0, 0.0, fx * xn * r2, fx * xn * r4, fx * 2.0 * xn * yn, fx * (r2 + 2.0 * xn * xn), 0.0],
        [
            aspect * dyp,
            0.0,
            1.0,
            fy * yn * r2,
            fy * yn * r4,
            fy * (r2 + 2.0 * yn * yn),
            fy * 2.0 * xn * yn,
            fx * dyp,
        ],
    ];
    if !world.0.iter().flatten().chain(lens.iter().flatten()).all(|v| v.is_finite()) {
        return None;
    }
    Some(Projection { pixel, camera, world, lens })
}

pub fn undistort_aspect(l: &[f64; 7], aspect: f64, px: [f64; 2]) -> [f64; 2] {
    let fx = l[0];
    let fy = fx * aspect_ratio(aspect);
    let xd = (px[0] - l[1]) / fx;
    let yd = (px[1] - l[2]) / fy;
    let (k1, k2, p1, p2) = (l[3], l[4], l[5], l[6]);
    if k1 == 0.0 && k2 == 0.0 && p1 == 0.0 && p2 == 0.0 {
        return [xd, yd];
    }
    let (mut x, mut y) = (xd, yd);
    for _ in 0..16 {
        let mapping = sample::<false>(l, NormalizedRay([x, y]));
        let fx_v = mapping.distorted[0] - xd;
        let fy_v = mapping.distorted[1] - yd;
        let [[j00, j01], [_, j11]] = mapping.derivative;
        let det = j00 * j11 - j01 * j01;
        if det.abs() < 1e-14 || !det.is_finite() {
            break;
        }
        let mut dx = (j11 * fx_v - j01 * fy_v) / det;
        let mut dy = (-j01 * fx_v + j00 * fy_v) / det;
        let step = dx.hypot(dy);
        if step > 0.5 {
            let s = 0.5 / step;
            dx *= s;
            dy *= s;
        }
        x -= dx;
        y -= dy;
        if step < 1e-13 {
            break;
        }
    }
    let r2_in = xd * xd + yd * yd;
    let r2_out = x * x + y * y;
    if x.is_finite() && y.is_finite() && r2_out <= 25.0 * (r2_in + 1.0) {
        [x, y]
    } else {
        [xd, yd]
    }
}

pub fn undistort(l: &[f64; 7], px: [f64; 2]) -> [f64; 2] {
    undistort_aspect(l, 1.0, px)
}

#[inline]
pub fn project_px_aspect(
    r: &[f64; 9],
    t: &[f64; 3],
    l: &[f64; 7],
    aspect: f64,
    x: &[f64; 3],
) -> Option<[f64; 2]> {
    let pose = WorldToCamera { rotation: r, translation: t };
    let ray = pose.transform(WorldPoint(*x)).ray(1e-9)?;
    to_pixel(l, aspect_ratio(aspect), sample::<false>(l, ray).distorted).map(|p| p.0)
}

#[inline]
pub fn project_px(r: &[f64; 9], t: &[f64; 3], l: &[f64; 7], x: &[f64; 3]) -> Option<[f64; 2]> {
    project_px_aspect(r, t, l, 1.0, x)
}

#[inline]
pub fn project_px_lens(r: &[f64; 9], t: &[f64; 3], l: &BaLens, x: &[f64; 3]) -> Option<[f64; 2]> {
    project_px_aspect(r, t, &l.p, l.aspect, x)
}

pub(super) struct ObservationJacobian {
    pub residual: [f64; 2],
    pub weight: f64,
    pub pose: [[f64; 6]; 2],
    pub lens: [[f64; 8]; 2],
    pub point: [[f64; 3]; 2],
}

#[inline]
pub(super) fn linearize_obs(
    cam: &BaCamera,
    lens: &BaLens,
    x: WorldPoint,
    Pixel(px): Pixel,
    loss: RobustLoss,
) -> Option<ObservationJacobian> {
    let r = &cam.r;
    let pose = cam.extrinsics();
    let rx = pose.rotate(x);
    let point = CameraPoint(std::array::from_fn(|i| rx.0[i] + cam.t[i]));
    let prediction = differential::<true>(r, point, &lens.p, lens.aspect, 1e-9)?;
    let res = [prediction.pixel.0[0] - px[0], prediction.pixel.0[1] - px[1]];
    let e2 = res[0] * res[0] + res[1] * res[1];
    if !e2.is_finite() {
        return None;
    }
    let rotation = prediction.camera.left_rotation(rx);
    let jc = std::array::from_fn(|i| {
        let [a, b, c] = rotation[i];
        let [tx, ty, tz] = prediction.camera.0[i];
        [a, b, c, tx, ty, tz]
    });
    let mut jl = prediction.lens;
    if let Some(physical) = &lens.physical {
        for row in &mut jl {
            physical.transform_jacobian(&lens.p, &lens.free, row);
        }
    }
    Some(ObservationJacobian {
        residual: res,
        weight: loss.weight(e2),
        pose: jc,
        lens: jl,
        point: prediction.world.0,
    })
}

pub fn refine_point_3d(obs: &[PointObservation], x: V3, iters: usize) -> Option<V3> {
    refine(obs.iter().map(TrackObservation::from), WorldPoint(x), iters).map(|point| point.0)
}

pub fn refine_track(obs: &[TrackObservation<'_>], initial: WorldPoint, iters: usize) -> Option<WorldPoint> {
    refine(obs.iter().copied(), initial, iters)
}

fn refine<'a>(
    obs: impl ExactSizeIterator<Item = TrackObservation<'a>> + Clone,
    WorldPoint(mut x): WorldPoint,
    iters: usize,
) -> Option<WorldPoint> {
    if obs.len() < 2 || !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    let eval = |pt: &[f64; 3]| -> Option<f64> {
        let mut s = 0.0;
        for observation in obs.clone() {
            let Pixel(q) = observation.predict(WorldPoint(*pt))?;
            let Pixel(px) = observation.pixel;
            let du = q[0] - px[0];
            let dv = q[1] - px[1];
            s += du * du + dv * dv;
        }
        s.is_finite().then_some(s)
    };
    let mut cur = eval(&x)?;
    let mut lam = 1e-4;
    for _ in 0..iters {
        let mut h = [0.0; 6];
        let mut g = [0.0; 3];
        for TrackObservation { pose, lens, aspect, pixel: Pixel(px) } in obs.clone() {
            let prediction =
                differential::<false>(pose.rotation, pose.transform(WorldPoint(x)), lens, aspect, 1e-9)?;
            let res = [prediction.pixel.0[0] - px[0], prediction.pixel.0[1] - px[1]];
            let [jp0, jp1] = prediction.world.0;
            h[0] += jp0[0] * jp0[0] + jp1[0] * jp1[0];
            h[1] += jp0[0] * jp0[1] + jp1[0] * jp1[1];
            h[2] += jp0[0] * jp0[2] + jp1[0] * jp1[2];
            h[3] += jp0[1] * jp0[1] + jp1[1] * jp1[1];
            h[4] += jp0[1] * jp0[2] + jp1[1] * jp1[2];
            h[5] += jp0[2] * jp0[2] + jp1[2] * jp1[2];
            for k in 0..3 {
                g[k] += jp0[k] * res[0] + jp1[k] * res[1];
            }
        }
        let mut accepted = false;
        for _ in 0..4 {
            let Some(vi) = damped_inv_sym3(&h, lam) else {
                lam *= 10.0;
                continue;
            };
            let dp = vi.apply(g).map(|component| -component);
            let nx = [x[0] + dp[0], x[1] + dp[1], x[2] + dp[2]];
            if let Some(c1) = eval(&nx) {
                if c1 < cur {
                    let rel = (cur - c1) / cur.max(1e-30);
                    x = nx;
                    cur = c1;
                    lam = (lam * 0.3).max(1e-9);
                    accepted = rel > 1e-10;
                    break;
                }
            }
            lam *= 10.0;
        }
        if !accepted {
            break;
        }
    }
    Some(WorldPoint(x))
}

pub(super) fn project_jac_point(
    cam: &BaCamera,
    lens: &BaLens,
    x: WorldPoint,
) -> Option<(Pixel, WorldJacobian)> {
    let pose = cam.extrinsics();
    let prediction = differential::<false>(pose.rotation, pose.transform(x), &lens.p, lens.aspect, 1e-6)?;
    Some((prediction.pixel, prediction.world))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{mul3, rodrigues};

    #[test]
    fn distorted_derivatives_predict_two_sided_pixel_motion() -> crate::error::Result<()> {
        let lens = BaLens::fixed_with_aspect([920., 480., 350., -0.08, 0.014, 0.003, -0.002], 1.07);
        let cam = BaCamera {
            r: rodrigues(&[0.15, -0.2, 0.1]),
            t: [0.3, -0.15, 4.],
            lens: 0,
            fixed: false,
            fixed_t: [false; 3],
        };
        let x = [1.1, -0.72, 0.6];
        let super::ObservationJacobian { residual: res, pose: jc, lens: jl, point: jp, .. } =
            linearize_obs(&cam, &lens, WorldPoint(x), Pixel([0., 0.]), RobustLoss::Huber(1.0))
                .ok_or("projection")?;
        let (Pixel(px), WorldJacobian(warp)) =
            project_jac_point(&cam, &lens, WorldPoint(x)).ok_or("photo projection")?;
        assert_eq!(res, px);
        for j in 0..17 {
            let sample = |d: f64| {
                let mut c = cam.clone();
                let mut l = lens.clone();
                let mut p = x;
                match j {
                    0..=2 => {
                        let mut axis = [0.; 3];
                        axis[j] = d;
                        c.r = mul3(&rodrigues(&axis), &c.r);
                    }
                    3..=5 => c.t[j - 3] += d,
                    6..=12 => l.p[j - 6] += d,
                    13 => l.aspect += d,
                    _ => p[j - 14] += d,
                }
                project_px_lens(&c.r, &c.t, &l, &p).ok_or("finite difference failed")
            };
            let hi = sample(1e-6)?;
            let lo = sample(-1e-6)?;
            for k in 0..2 {
                let numeric = (hi[k] - lo[k]) / 2e-6;
                let analytic = match j {
                    0..=5 => jc[k][j],
                    6..=13 => jl[k][j - 6],
                    _ => jp[k][j - 14],
                };
                assert!((numeric - analytic).abs() < 1e-5, "column {j}, pixel axis {k}");
                if j >= 14 {
                    assert!((numeric - warp[k][j - 14]).abs() < 1e-5);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_or_overflowing_lens_does_not_publish_a_pixel() {
        let r = crate::geom::rodrigues(&[0.; 3]);
        for f in [-1., 0., f64::INFINITY, f64::MAX] {
            assert!(project_px(&r, &[0.; 3], &[f, 0., 0., 0., 0., 0., 0.], &[2., 1., 1.]).is_none());
        }
    }
}
