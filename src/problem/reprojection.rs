//! The same camera parameterization drives the fit and its pixel uncertainty.
//! Whitening acts on the lens columns before the chain rule. A prediction
//! without an observed pick stays in pixel units.
use super::{Obs, Problem};
use crate::geom::{sub, Camera, CameraJacobian, Pixel, WorldPoint, M3, V2};

pub(crate) struct Reprojection {
    pub pixel: Pixel,
    pub rows: [Vec<(usize, f64)>; 2],
}

pub(crate) struct ProjectionFrame<'a> {
    pub camera: &'a Camera,
    pub rotation_jacobian: &'a M3,
    pub range: f64,
    pub view: usize,
}

impl ProjectionFrame<'_> {
    pub fn linearize(
        &self,
        problem: &Problem,
        p: &[f64],
        point: usize,
        observation: Option<&Obs>,
    ) -> Result<Reprojection, f64> {
        let v = self.view;
        let cam = self.camera;
        let whiten = |d: V2| observation.map_or(d, |pick| pick.whiten(d));
        let x = problem.at(p, point);
        let dx = sub(&x, &problem.t0[v]);
        let rotated = cam.extrinsics().rotate(WorldPoint(dx));
        let qv = rotated.0;
        let range = self.range;
        let xc = qv[0] + p[7 * v + 3];
        let yc = qv[1] + p[7 * v + 4];
        let zc = qv[2] + range;
        if zc <= 1e-4 || !zc.is_finite() {
            return Err(1e4 * (1.0 - zc.min(0.0)));
        }
        let ix = cam.f * xc / zc;
        let iy = cam.f * yc / zc;
        let ideal = [cam.cx + ix, cam.cy + iy];
        let (dist_pt, jd, dk1) = cam.distort_with_jac(&ideal);
        let [jx, jy] = whiten([jd[0][0], jd[1][0]]);
        let [kx, ky] = whiten([jd[0][1], jd[1][1]]);
        let jd = [[jx, kx], [jy, ky]];
        let j_xyz = [[cam.f / zc, 0.0, -ix / zc], [0.0, cam.f / zc, -iy / zc]];
        let mut m = [[0.0; 3]; 2];
        for row_i in 0..2 {
            for col_j in 0..3 {
                m[row_i][col_j] = jd[row_i][0] * j_xyz[0][col_j] + jd[row_i][1] * j_xyz[1][col_j];
            }
        }
        let camera = CameraJacobian(m);
        let mut ex = Vec::with_capacity(11);
        let mut ey = Vec::with_capacity(11);
        for k in 0..3 {
            let [du, dv] = camera.rotation_column(rotated, self.rotation_jacobian, k);
            ex.push((7 * v + k, du));
            ey.push((7 * v + k, dv));
        }
        ex.push((7 * v + 3, m[0][0]));
        ex.push((7 * v + 4, m[0][1]));
        ey.push((7 * v + 3, m[1][0]));
        ey.push((7 * v + 4, m[1][1]));
        let d5x = jd[0][0] * ix + jd[0][1] * iy;
        let d5y = jd[1][0] * ix + jd[1][1] * iy;
        ex.push((7 * v + 5, d5x));
        ey.push((7 * v + 5, d5y));
        ex.push((7 * v + 6, d5x + m[0][2] * range));
        ey.push((7 * v + 6, d5y + m[1][2] * range));
        if let Some(ki) = problem.kidx[v] {
            let dk = whiten(dk1);
            ex.push((ki, dk[0]));
            ey.push((ki, dk[1]));
        }
        let [du, dv] = camera.world(&cam.r).0;
        for k in 0..3 {
            ex.push((problem.xo + 3 * point + k, du[k]));
            ey.push((problem.xo + 3 * point + k, dv[k]));
        }
        Ok(Reprojection { pixel: Pixel(dist_pt), rows: [ex, ey] })
    }
}
