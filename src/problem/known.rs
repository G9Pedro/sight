//! Start a fit from cameras and points that are already known.
use super::{Compiled, Start, Wp, R};
use crate::geom::*;

/// Perspective rays, each anchored at the depth of what its camera sees.
pub(super) struct Rays<'a> {
    cams: &'a [Camera],
    depth: Vec<f64>,
    /// Leave the given frame as it is.
    pub keep_frame: bool,
}

impl Rays<'_> {
    pub fn ray(&self, v: usize, q: &V2) -> (V3, V3) {
        let d = self.cams[v].ray(q);
        (add(&self.cams[v].center(), &d, self.depth[v]), d)
    }

    /// The cameras after `scale * turn * (x - shift)`.
    pub fn placed(&self, shift: &V3, turn: &M3, scale: f64) -> Vec<Camera> {
        self.cams
            .iter()
            .map(|cam| {
                let r = mul3(&cam.r, &tr3(turn));
                let eye = mv3(turn, &sub(&cam.center(), shift)).map(|v| v * scale);
                Camera { r, t: mv3(&r, &eye).map(|v| -v), ..*cam }
            })
            .collect()
    }
}

fn mean(points: &[V3]) -> Option<V3> {
    (!points.is_empty()).then(|| points.iter().fold([0.0; 3], |s, p| add(&s, p, 1.0 / points.len() as f64)))
}

impl Compiled {
    /// Build a start from known cameras and triangulated points in an upright
    /// frame close to metres. Points left `None` are placed and classified by
    /// the same rules as a cold start. With `keep_frame` the given frame is
    /// final; otherwise it is rescaled and moved onto the origin.
    pub fn initialize_known(&self, cams: &[Camera], x: Vec<Option<V3>>, keep_frame: bool) -> R<Start> {
        if cams.len() != self.nv() || x.len() != self.n() {
            return Err("known start does not match the scene".into());
        }
        let all: Vec<V3> = x.iter().flatten().copied().collect();
        let mid = mean(&all).ok_or("no point is seen by two known cameras")?;
        let mut wps = Vec::with_capacity(cams.len());
        let mut depth = Vec::with_capacity(cams.len());
        for (v, cam) in cams.iter().enumerate() {
            let seen: Vec<V3> = self.seen[v].keys().filter_map(|&r| x[r]).collect();
            let target = mean(&seen).unwrap_or(mid);
            let z = (dot(&row(&cam.r, 2), &target) + cam.t[2]).max(1e-6);
            let s = cam.f / z;
            wps.push(Wp { r: cam.r, s, o: [cam.cx + s * cam.t[0], cam.cy + s * cam.t[1]] });
            depth.push(z);
        }
        let seed = self.seed_view(&self.hints());
        self.complete(seed, wps, x, Some(&Rays { cams, depth, keep_frame }))
    }
}
