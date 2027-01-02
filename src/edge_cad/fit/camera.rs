//! Contract lenses and cameras, and projection through them.
use super::math::{dist, scale};
use crate::error::Result;
use crate::geom::{add, cross, dot, mv3, norm, row, sub, unit, M3, V2, V3};

/// Quaternion `[x, y, z, w]`.
pub type Quat = [f64; 4];

/// Brown-Conrady lens on normalized coordinates.
#[derive(Clone, Debug)]
pub struct Lens {
    pub id: String,
    pub width: usize,
    pub height: usize,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub k3: f64,
    pub p1: f64,
    pub p2: f64,
}
crate::json::record!(both Lens {
    id: "id" field always,
    width: "width" field always,
    height: "height" field always,
    fx: "fx" field always,
    fy: "fy" field always,
    cx: "cx" field always,
    cy: "cy" field always,
    k1: "k1" optional always,
    k2: "k2" optional always,
    k3: "k3" optional always,
    p1: "p1" optional always,
    p2: "p2" optional always,
});

impl Lens {
    pub fn pinhole(width: usize, height: usize, f: f64) -> Lens {
        Lens {
            id: "lens".into(),
            width,
            height,
            fx: f,
            fy: f,
            cx: (width as f64 - 1.0) / 2.0,
            cy: (height as f64 - 1.0) / 2.0,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    pub fn focal(&self) -> f64 {
        0.5 * (self.fx + self.fy)
    }

    fn distorted(&self) -> bool {
        [self.k1, self.k2, self.k3, self.p1, self.p2].iter().any(|k| *k != 0.0)
    }

    fn distort(&self, [u, v]: V2) -> V2 {
        let r2 = u * u + v * v;
        let k = 1.0 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3));
        [
            u * k + 2.0 * self.p1 * u * v + self.p2 * (r2 + 2.0 * u * u),
            v * k + self.p1 * (r2 + 2.0 * v * v) + 2.0 * self.p2 * u * v,
        ]
    }

    /// Pixel of an undistorted normalized point.
    pub fn pixel(&self, q: V2) -> V2 {
        let [u, v] = if self.distorted() { self.distort(q) } else { q };
        [self.fx * u + self.cx, self.fy * v + self.cy]
    }

    /// Undistorted normalized point of a pixel. A lens that folds inside the
    /// frame has no inverse there, so the distorted point is kept.
    pub fn normalized(&self, p: V2) -> V2 {
        let d = [(p[0] - self.cx) / self.fx, (p[1] - self.cy) / self.fy];
        if !self.distorted() {
            return d;
        }
        let mut q = d;
        for _ in 0..30 {
            let e = self.distort(q);
            q = [q[0] - (e[0] - d[0]), q[1] - (e[1] - d[1])];
        }
        let e = self.distort(q);
        if (e[0] - d[0]).hypot(e[1] - d[1]) < 1e-6 {
            q
        } else {
            d
        }
    }

    pub fn validate(&self) -> Result<()> {
        let numbers = [self.fx, self.fy, self.cx, self.cy, self.k1, self.k2, self.k3, self.p1, self.p2];
        if self.width == 0 || self.height == 0 || !numbers.iter().all(|v| v.is_finite()) {
            return Err(format!("lens {} needs a positive size and finite intrinsics", self.id).into());
        }
        if self.fx <= 0.0 || self.fy <= 0.0 {
            return Err(format!("lens {} needs positive focal lengths", self.id).into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub frame: String,
    /// Seconds into the original video.
    pub at: f64,
    pub lens: String,
    pub center: V3,
    /// Camera to world.
    pub quat: Quat,
    pub reproj_px: Option<f64>,
    /// Expected image shift from pose error.
    pub pose_sigma_px: Option<f64>,
    /// Row-major 6x6 covariance of `[rotation vector, center]`.
    pub cov: Option<Vec<f64>>,
}
crate::json::record!(both Camera {
    frame: "frame" field always,
    at: "at" optional always,
    lens: "lens" optional always,
    center: "center" field always,
    quat: "quat" field always,
    reproj_px: "reprojPx" optional some,
    pose_sigma_px: "poseSigmaPx" optional some,
    cov: "cov" optional some,
});

impl Camera {
    pub fn look_at(frame: &str, eye: V3, target: V3) -> Camera {
        let z = unit(&sub(&target, &eye));
        let mut x = cross(&z, &[0.0, 0.0, 1.0]);
        if norm(&x) < 1e-9 {
            x = [1.0, 0.0, 0.0];
        }
        let x = unit(&x);
        Camera {
            frame: frame.into(),
            at: 0.0,
            lens: "lens".into(),
            center: eye,
            quat: quat_from_axes(&[x, cross(&z, &x), z]),
            reproj_px: None,
            pose_sigma_px: None,
            cov: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |what: &str| Err(format!("camera {}: {what}", self.frame).into());
        if !self.center.iter().chain(&self.quat).all(|v| v.is_finite()) || !self.at.is_finite() {
            return bad("pose is not finite");
        }
        if !valid_quat(&self.quat) {
            return bad("quat must be a unit quaternion");
        }
        if self.pose_sigma_px.is_some_and(|s| !(s > 0.0 && s.is_finite())) {
            return bad("poseSigmaPx must be positive");
        }
        if self.reproj_px.is_some_and(|s| !(s >= 0.0 && s.is_finite())) {
            return bad("reprojPx must be nonnegative");
        }
        if self.cov.as_ref().is_some_and(|c| c.len() != 36) {
            return bad("cov must hold 36 values");
        }
        Ok(())
    }

    /// Metres per full-frame pixel at `p`.
    pub fn gsd(&self, lens: &Lens, p: &V3) -> f64 {
        dist(p, &self.center) / lens.focal()
    }
}

pub(super) fn valid_quat(q: &Quat) -> bool {
    (q.iter().map(|v| v * v).sum::<f64>().sqrt() - 1.0).abs() < 1e-3
}

/// The local axes of `q` in world coordinates.
pub(super) fn axes_of(q: &Quat) -> [V3; 3] {
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
    let [x, y, z, w] = q.map(|v| v / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)],
        [2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)],
        [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

pub(super) fn quat_from_axes(axes: &[V3; 3]) -> Quat {
    let m = |i: usize, j: usize| axes[j][i];
    let trace = m(0, 0) + m(1, 1) + m(2, 2);
    if trace > 0.0 {
        let s = 2.0 * (trace + 1.0).sqrt();
        return [(m(2, 1) - m(1, 2)) / s, (m(0, 2) - m(2, 0)) / s, (m(1, 0) - m(0, 1)) / s, 0.25 * s];
    }
    let i = if m(0, 0) > m(1, 1) && m(0, 0) > m(2, 2) {
        0
    } else if m(1, 1) > m(2, 2) {
        1
    } else {
        2
    };
    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
    let s = 2.0 * (1.0 + m(i, i) - m(j, j) - m(k, k)).sqrt();
    let mut q = [0.0; 4];
    q[i] = 0.25 * s;
    q[j] = (m(j, i) + m(i, j)) / s;
    q[k] = (m(k, i) + m(i, k)) / s;
    q[3] = (m(k, j) - m(j, k)) / s;
    q
}

#[derive(Clone, Debug)]
pub struct Projector {
    /// World to camera, one camera axis per row.
    r: M3,
    pub center: V3,
    pub lens: Lens,
}

impl Projector {
    pub fn new(camera: &Camera, lens: &Lens) -> Projector {
        let [a, b, c] = axes_of(&camera.quat);
        Projector {
            r: [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]],
            center: camera.center,
            lens: lens.clone(),
        }
    }

    pub fn to_camera(&self, p: &V3) -> V3 {
        mv3(&self.r, &sub(p, &self.center))
    }

    pub fn depth(&self, p: &V3) -> f64 {
        dot(&row(&self.r, 2), &sub(p, &self.center))
    }

    /// Full-frame pixel of `p`, or `None` behind the camera.
    pub fn project(&self, p: &V3) -> Option<V2> {
        let [x, y, z] = self.to_camera(p);
        (z > 1e-9).then(|| self.lens.pixel([x / z, y / z]))
    }

    /// Unit world direction through a full-frame pixel.
    pub fn ray(&self, p: V2) -> V3 {
        let [u, v] = self.lens.normalized(p);
        let d = add(&add(&scale(&row(&self.r, 0), u), &row(&self.r, 1), v), &row(&self.r, 2), 1.0);
        unit(&d)
    }

    /// Image shift per metre of world translation at `p`.
    pub(super) fn jacobian(&self, p: &V3, step: f64) -> [V3; 2] {
        let mut j = [[0.0; 3]; 2];
        for k in 0..3 {
            let (mut a, mut b) = (*p, *p);
            a[k] += step;
            b[k] -= step;
            if let (Some(a), Some(b)) = (self.project(&a), self.project(&b)) {
                j[0][k] = (a[0] - b[0]) / (2.0 * step);
                j[1][k] = (a[1] - b[1]) / (2.0 * step);
            }
        }
        j
    }
}
