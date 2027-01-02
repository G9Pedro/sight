//! Solved cameras that control is registered through.
use super::math::{direction, finite3, mtv3, rot_of};
use super::read::Fields;
use crate::auto_types::{FrameKind, IngestedPacket, SparseModel};
use crate::error::{Error, Result};
use crate::geom::{mv3, norm, sub, tr3, unit, M3, V2, V3};
use crate::json::Value;
use std::collections::{HashMap, HashSet};

/// Brown-Conrady lens on normalized coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    pub width: f64,
    pub height: f64,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub k: [f64; 3],
    pub p: [f64; 2],
}

impl Lens {
    /// Distorted normalized point and its derivative.
    fn distort(&self, x: f64, y: f64) -> (V2, [V2; 2]) {
        let [k1, k2, k3] = self.k;
        let [p1, p2] = self.p;
        let r2 = x * x + y * y;
        let radial = 1. + r2 * (k1 + r2 * (k2 + r2 * k3));
        let slope = 2. * (k1 + r2 * (2. * k2 + r2 * 3. * k3));
        let d = [
            x * radial + 2. * p1 * x * y + p2 * (r2 + 2. * x * x),
            y * radial + p1 * (r2 + 2. * y * y) + 2. * p2 * x * y,
        ];
        let cross = slope * x * y + 2. * p1 * x + 2. * p2 * y;
        let j = [
            [radial + slope * x * x + 2. * p1 * y + 6. * p2 * x, cross],
            [cross, radial + slope * y * y + 6. * p1 * y + 2. * p2 * x],
        ];
        (d, j)
    }

    /// Pixel of a camera-frame point and d(pixel)/d(point).
    pub(crate) fn project(&self, c: &V3) -> Option<(V2, [V3; 2])> {
        if c[2] <= 1e-12 {
            return None;
        }
        let iz = 1. / c[2];
        let (x, y) = (c[0] * iz, c[1] * iz);
        let (d, j) = self.distort(x, y);
        let row = |i: usize, f: f64| {
            let (a, b) = (f * j[i][0] * iz, f * j[i][1] * iz);
            [a, b, -(a * x + b * y)]
        };
        let px = [self.cx + self.fx * d[0], self.cy + self.fy * d[1]];
        px.iter().all(|v| v.is_finite()).then(|| (px, [row(0, self.fx), row(1, self.fy)]))
    }

    /// Unit camera-frame ray through a pixel.
    pub(crate) fn ray(&self, px: &V2) -> Option<V3> {
        let target = [(px[0] - self.cx) / self.fx, (px[1] - self.cy) / self.fy];
        let mut q = target;
        for _ in 0..30 {
            let (d, j) = self.distort(q[0], q[1]);
            let e = [d[0] - target[0], d[1] - target[1]];
            if e[0].hypot(e[1]) < 1e-13 {
                return Some(unit(&[q[0], q[1], 1.]));
            }
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det.abs() < 1e-9 {
                return None;
            }
            q[0] -= (j[1][1] * e[0] - j[0][1] * e[1]) / det;
            q[1] -= (j[0][0] * e[1] - j[1][0] * e[0]) / det;
        }
        let (d, _) = self.distort(q[0], q[1]);
        ((d[0] - target[0]).hypot(d[1] - target[1]) * self.fx < 0.01).then(|| unit(&[q[0], q[1], 1.]))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct View {
    pub frame: String,
    pub at: Option<f64>,
    pub center: V3,
    /// World to camera.
    pub r_w2c: M3,
    pub lens: Lens,
    pub pose_sigma_px: Option<f64>,
}

impl View {
    pub(super) fn axis(&self) -> V3 {
        [self.r_w2c[6], self.r_w2c[7], self.r_w2c[8]]
    }
    pub(super) fn to_world(&self, d: &V3) -> V3 {
        mtv3(&self.r_w2c, d)
    }
    pub(super) fn project(&self, x: &V3) -> Option<(V2, [V3; 2])> {
        let (px, j) = self.lens.project(&mv3(&self.r_w2c, &sub(x, &self.center)))?;
        Some((px, [self.to_world(&j[0]), self.to_world(&j[1])]))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Arbitrary,
    Metric,
    Site,
}

#[derive(Clone, Debug)]
pub struct CameraModel {
    pub capture: Option<String>,
    pub space: Space,
    pub views: Vec<View>,
    pub reproj_px: f64,
    pub up: Option<V3>,
    pub focus: Option<V3>,
}

impl CameraModel {
    pub(crate) fn from_sparse(packet: &IngestedPacket, model: &SparseModel) -> CameraModel {
        let reproj_px = if model.mean_reproj_px.is_finite() { model.mean_reproj_px.max(0.) } else { 0. };
        let views = model
            .poses
            .iter()
            .filter(|p| p.registered && p.focal > 0. && finite3(&p.center()))
            .filter_map(|p| {
                let frame = packet.frames.get(p.frame_idx)?;
                Some(View {
                    frame: p.id.clone(),
                    at: frame.timestamp_s,
                    center: p.center(),
                    r_w2c: p.r_w2c,
                    lens: Lens {
                        width: frame.width as f64,
                        height: frame.height as f64,
                        fx: p.focal,
                        fy: p.fy(),
                        cx: p.cx,
                        cy: p.cy,
                        k: [p.k1, p.k2, 0.],
                        p: [p.p1, p.p2],
                    },
                    pose_sigma_px: None,
                })
            })
            .collect();
        let scene = crate::orient::scene_frame(model);
        CameraModel {
            capture: None,
            space: match model.frame {
                FrameKind::ArbitraryScale => Space::Arbitrary,
                FrameKind::Local => Space::Metric,
                FrameKind::Reference => Space::Site,
            },
            views,
            reproj_px,
            up: scene.as_ref().map(|s| s.up),
            focus: scene.map(|s| s.focus),
        }
    }

    /// Reads a camera solve: `lenses` and `cameras` in the contract's shape. Other fields are ignored.
    pub fn parse(v: &Value) -> Result<CameraModel> {
        let f = Fields::new(v, "model")?;
        let space = match f.or("space", "arbitrary".to_string())?.as_str() {
            "arbitrary" => Space::Arbitrary,
            "metric" => Space::Metric,
            "site" => Space::Site,
            other => return Err(f.error(&format!("unknown space `{other}`"))),
        };
        let mut lenses = HashMap::new();
        for (i, l) in f.nonempty("lenses")?.iter().enumerate() {
            let l = Fields::new(l, format!("model.lenses[{i}]"))?;
            let lens = Lens {
                width: l.positive("width")?,
                height: l.positive("height")?,
                fx: l.positive("fx")?,
                fy: l.positive("fy")?,
                cx: l.num("cx")?,
                cy: l.num("cy")?,
                k: [l.num_or("k1", 0.)?, l.num_or("k2", 0.)?, l.num_or("k3", 0.)?],
                p: [l.num_or("p1", 0.)?, l.num_or("p2", 0.)?],
            };
            lenses.insert(l.text("id")?, lens);
        }
        let mut views = Vec::new();
        let mut errors = Vec::new();
        let mut seen = HashSet::new();
        for (i, c) in f.nonempty("cameras")?.iter().enumerate() {
            let c = Fields::new(c, format!("model.cameras[{i}]"))?;
            let frame = c.text("frame")?;
            if !seen.insert(frame.clone()) {
                return Err(c.error(&format!("duplicate frame `{frame}`")));
            }
            let id = c.text("lens")?;
            let lens = *lenses.get(&id).ok_or_else(|| c.error(&format!("unknown lens `{id}`")))?;
            let q: [f64; 4] = c.vec("quat")?;
            if (q.iter().map(|x| x * x).sum::<f64>().sqrt() - 1.).abs() > 1e-3 {
                return Err(c.error("`quat` must have unit length"));
            }
            let own = c.non_negative_opt("reprojPx")?;
            errors.extend(own);
            views.push(View {
                frame,
                at: c.non_negative_opt("at")?,
                center: c.vec("center")?,
                r_w2c: tr3(&rot_of(&q)),
                lens,
                pose_sigma_px: c.positive_opt("poseSigmaPx")?,
            });
        }
        let fallback = if errors.is_empty() { 0. } else { errors.iter().sum::<f64>() / errors.len() as f64 };
        let vector = |key: &str| f.get(key).map(|_| f.vec::<3>(key)).transpose();
        let up = match vector("up")? {
            Some(u) if norm(&u) > 0. => direction(&u),
            Some(_) => return Err(Error::InvalidInput("model: `up` has no direction".into())),
            None => None,
        };
        Ok(CameraModel {
            capture: f.opt("capture")?,
            space,
            views,
            reproj_px: f.non_negative_opt("reprojPx")?.unwrap_or(fallback),
            up,
            focus: vector("focus")?,
        })
    }
}
