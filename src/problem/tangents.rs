//! Geometry of straight image edges: each is the trace of a plane through the camera centre.
use super::factors::EdgeObs;
use crate::geom::*;
use crate::linalg::sym_eig;

pub(super) const INVALID: f64 = 1e4;

/// A sample's ray in camera coordinates, with the inverse lens Jacobian there.
struct Sample {
    ideal: V2,
    ray: V3,
    lens: [[f64; 2]; 2],
}

impl Sample {
    fn new(cam: &Camera, q: &V2) -> Self {
        let u = cam.undistort(q);
        let ideal = [u[0] - cam.cx, u[1] - cam.cy];
        let mut lens = [[1.0, 0.0], [0.0, 1.0]];
        if cam.k1 != 0.0 {
            let (_, j, _) = cam.distort_with_jac(&u);
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det.abs() > 1e-12 {
                lens = [[j[1][1] / det, -j[1][0] / det], [-j[0][1] / det, j[0][0] / det]];
            }
        }
        Self { ideal, ray: cam.ray(q), lens }
    }

    /// Signed distance in observed pixels from the sample to the trace of a plane.
    fn distance(&self, cam: &Camera, normal_cam: &V3) -> Option<f64> {
        let [nx, ny, nz] = *normal_cam;
        let gx = self.lens[0][0] * nx + self.lens[0][1] * ny;
        let gy = self.lens[1][0] * nx + self.lens[1][1] * ny;
        let g = gx.hypot(gy);
        let d = (nx * self.ideal[0] + ny * self.ideal[1] + cam.f * nz) / g;
        (g > 1e-12 && d.is_finite()).then_some(d)
    }
}

/// The plane through the camera centre that carries an observed edge.
#[derive(Clone, Copy, Debug)]
pub(super) struct ViewPlane {
    pub eye: V3,
    pub normal: V3,
    pub ray: V3,
}

impl ViewPlane {
    pub fn fit(cam: &Camera, obs: &EdgeObs) -> Option<Self> {
        obs.span()?;
        let mut m = vec![vec![0.0; 3]; 3];
        let mut mean = [0.0; 3];
        for q in &obs.px {
            let d = cam.ray(q);
            mean = add(&mean, &d, 1.0);
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] += d[i] * d[j];
                }
            }
        }
        let (_, vecs) = sym_eig(&m);
        let normal = unit(&[vecs[0][0], vecs[0][1], vecs[0][2]]);
        Some(Self { eye: cam.center(), normal, ray: unit(&mean) })
    }

    /// The plane through the camera centre, one sample and a known point on the edge.
    pub fn through(cam: &Camera, q: &V2, known: &V3) -> Option<Self> {
        let (eye, ray) = (cam.center(), cam.ray(q));
        let n = cross(&ray, &unit(&sub(known, &eye)));
        (norm(&n) > 1e-6).then(|| Self { eye, normal: unit(&n), ray })
    }

    pub fn offset(&self, x: &V3) -> f64 {
        dot(&self.normal, &sub(x, &self.eye))
    }
}

fn trace(cam: &Camera, obs: &EdgeObs, normal: &V3, toward: &V3) -> Vec<f64> {
    let nc = mv3(&cam.r, normal);
    obs.px
        .iter()
        .map(|q| {
            let s = Sample::new(cam, q);
            if dot(&s.ray, toward) <= 0.0 {
                return INVALID;
            }
            s.distance(cam, &nc).unwrap_or(INVALID)
        })
        .collect()
}

/// Distances in pixels from each sample to the image of the line through `a` and `b`.
pub(super) fn edge_distances(cam: &Camera, obs: &EdgeObs, a: &V3, b: &V3) -> Vec<f64> {
    let eye = cam.center();
    let (da, db) = (sub(a, &eye), sub(b, &eye));
    let n = cross(&da, &db);
    let area = norm(&n);
    if area.is_nan() || area <= 1e-9 * norm(&da) * norm(&db) {
        return vec![INVALID; obs.px.len()];
    }
    let toward = add(&unit(&da), &unit(&db), 1.0);
    trace(cam, obs, &n.map(|x| x / area), &toward)
}

/// A cylinder's cross-section as seen from one camera centre.
#[derive(Clone, Copy, Debug)]
pub(super) struct Section {
    toward: V3,
    across: V3,
    pub range: f64,
}

impl Section {
    pub fn new(eye: &V3, point: &V3, axis: &V3) -> Option<Self> {
        let e = sub(point, eye);
        let perp = add(&e, axis, -dot(&e, axis));
        let range = norm(&perp);
        if range.is_nan() || range <= 1e-9 {
            return None;
        }
        let toward = perp.map(|x| x / range);
        Some(Self { toward, across: cross(axis, &toward), range })
    }

    /// Inward normal and grazing direction of the tangent on side `sign`.
    fn tangent(&self, radius: f64, sign: f64) -> (V3, V3) {
        let s = (radius / self.range).clamp(0.0, 1.0 - 1e-12);
        let c = (1.0 - s * s).sqrt();
        let n = add(&self.toward.map(|x| x * s), &self.across, sign * c);
        let g = add(&self.toward.map(|x| x * c), &self.across, -sign * s);
        (n, g)
    }

    /// Distance from the axis to the vertical-to-section plane through a ray.
    pub fn clearance(&self, ray: &V3) -> Option<f64> {
        let (along, across) = (dot(ray, &self.toward), dot(ray, &self.across));
        let h = along.hypot(across);
        (h > 1e-9 && along > 0.0).then(|| self.range * across.abs() / h)
    }

    /// The side on which the axis lies inside the observed edge.
    pub fn side_of(&self, cam: &Camera, obs: &EdgeObs, inside: Option<V2>) -> f64 {
        let q = obs.midpoint();
        let ray = cam.ray(&q);
        let score = match inside {
            Some(d) => {
                let step = sub(&cam.ray(&[q[0] + 4.0 * d[0], q[1] + 4.0 * d[1]]), &ray);
                dot(&step, &self.across)
            }
            None => -dot(&ray, &self.across),
        };
        if score < 0.0 {
            -1.0
        } else {
            1.0
        }
    }
}

pub(super) struct Body {
    pub point: V3,
    pub axis: V3,
    pub radius: f64,
}

/// Distances in pixels from each sample to one tangent silhouette.
pub(super) fn silhouette_distances(cam: &Camera, obs: &EdgeObs, body: &Body, sign: f64) -> Vec<f64> {
    let penalty = |x: f64| vec![x; obs.px.len()];
    let r = body.radius;
    let Some(section) = Section::new(&cam.center(), &body.point, &body.axis) else {
        return penalty(INVALID);
    };
    if r.is_nan() || r <= 1e-6 || section.range <= r + 1e-6 {
        return penalty(INVALID * (1.0 + (r - section.range).max(0.0) + (1e-6 - r).max(0.0)));
    }
    let (n, g) = section.tangent(r, sign);
    trace(cam, obs, &n, &g)
}
