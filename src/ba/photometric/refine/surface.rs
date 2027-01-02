//! Tangent-plane warps and normal priors from the sparse cloud.

use super::kernel::Warp;
use crate::geom::{add, cross, dot, norm, sub, unit, V2, V3};
use std::cmp::Ordering;

pub(super) type Jacobian = [V3; 2];

const MIN_AREA_RATIO: f64 = 0.3;
const MAX_AREA_RATIO: f64 = 3.3;
const MIN_PLANE_POINTS: usize = 6;
const MAX_PLANE_POINTS: usize = 20;
/// Largest ratio of the smallest to the middle eigenvalue.
const MAX_FLATNESS: f64 = 0.3;
/// Neighbourhood radius as a fraction of the longer image side.
const NEIGHBOUR_RADIUS: f64 = 0.06;
/// Largest relative depth difference of a neighbour.
const NEIGHBOUR_DEPTH: f64 = 0.12;

pub(super) fn basis(n: &V3) -> (V3, V3) {
    let a = if n[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let e1 = unit(&cross(n, &a));
    (e1, cross(n, &e1))
}

/// A tangent plane seen from the reference view.
pub(super) struct Plane {
    e1: V3,
    e2: V3,
    inv: Warp,
}

impl Plane {
    pub(super) fn new(reference: &Jacobian, n: &V3) -> Option<Plane> {
        let (e1, e2) = basis(n);
        let (a, b, c, d) = (
            dot(&reference[0], &e1),
            dot(&reference[0], &e2),
            dot(&reference[1], &e1),
            dot(&reference[1], &e2),
        );
        let det = a * d - b * c;
        let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
        let degenerate = det.abs().partial_cmp(&(1e-9 * scale * scale)) != Some(Ordering::Greater);
        if degenerate {
            return None;
        }
        Some(Plane { e1, e2, inv: [d / det, -b / det, -c / det, a / det] })
    }

    /// Affine map from reference pixels to the pixels of another view.
    pub(super) fn warp(&self, view: &Jacobian) -> Option<Warp> {
        let (a, b) = (dot(&view[0], &self.e1), dot(&view[0], &self.e2));
        let (c, d) = (dot(&view[1], &self.e1), dot(&view[1], &self.e2));
        let i = &self.inv;
        let w = [a * i[0] + b * i[2], a * i[1] + b * i[3], c * i[0] + d * i[2], c * i[1] + d * i[3]];
        let det = w[0] * w[3] - w[1] * w[2];
        (det > MIN_AREA_RATIO && det < MAX_AREA_RATIO).then_some(w)
    }
}

/// Normal of a plane through `points`, when they form one.
pub(super) fn plane_normal(points: impl Iterator<Item = V3> + Clone) -> Option<V3> {
    let (mut mean, mut n) = ([0.0; 3], 0usize);
    for p in points.clone() {
        mean = add(&mean, &p, 1.0);
        n += 1;
    }
    if n < MIN_PLANE_POINTS {
        return None;
    }
    let mean = mean.map(|v| v / n as f64);
    let mut c = [0.0; 9];
    for p in points {
        let d = sub(&p, &mean);
        for (k, v) in c.iter_mut().enumerate() {
            *v += d[k / 3] * d[k % 3];
        }
    }
    let (ev, vecs) = crate::sfm::sym_eig3(&c);
    (ev[1] > 0.0 && ev[2] < MAX_FLATNESS * ev[1]).then_some(vecs[2])
}

/// Sparse points observed in one view, bucketed on an image grid.
pub(super) struct Neighbourhood {
    radius: f64,
    cols: usize,
    rows: usize,
    cells: Vec<Vec<Neighbour>>,
}

#[derive(Clone, Copy)]
struct Neighbour {
    px: V2,
    x: V3,
    depth: f64,
}

impl Neighbourhood {
    pub(super) fn new((w, h): (usize, usize)) -> Neighbourhood {
        let radius = NEIGHBOUR_RADIUS * w.max(h) as f64;
        let cols = (w as f64 / radius) as usize + 1;
        let rows = (h as f64 / radius) as usize + 1;
        Neighbourhood { radius, cols, rows, cells: vec![Vec::new(); cols * rows] }
    }

    fn cell(&self, q: V2) -> (usize, usize) {
        let at = |v: f64, n: usize| ((v / self.radius).max(0.0) as usize).min(n - 1);
        (at(q[0], self.cols), at(q[1], self.rows))
    }

    pub(super) fn insert(&mut self, q: V2, x: V3, center: &V3) {
        let (i, j) = self.cell(q);
        let depth = norm(&sub(&x, center));
        if depth.is_finite() {
            self.cells[j * self.cols + i].push(Neighbour { px: q, x, depth });
        }
    }

    /// Plane through the nearest image-space neighbours at a similar depth.
    pub(super) fn normal(&self, q: V2, depth: f64) -> Option<V3> {
        let (ci, cj) = self.cell(q);
        let r2 = self.radius * self.radius;
        let mut near: Vec<(f64, V3)> = Vec::new();
        for j in cj.saturating_sub(1)..=(cj + 1).min(self.rows - 1) {
            for i in ci.saturating_sub(1)..=(ci + 1).min(self.cols - 1) {
                for &Neighbour { px: p, x, depth: d } in &self.cells[j * self.cols + i] {
                    let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
                    if d2 < r2 && (d - depth).abs() < NEIGHBOUR_DEPTH * depth {
                        near.push((d2, x));
                    }
                }
            }
        }
        if near.len() > MAX_PLANE_POINTS {
            near.select_nth_unstable_by(MAX_PLANE_POINTS - 1, |a, b| a.0.total_cmp(&b.0));
            near.truncate(MAX_PLANE_POINTS);
        }
        plane_normal(near.iter().map(|n| n.1))
    }
}
