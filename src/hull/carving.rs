//! Find reconstruction bounds and carve an adaptive occupancy grid.

use super::{camera_ray, percentile, CarveView, Carver, SurfaceCell, CORNERS};
use crate::geom::{add, mv3, sub, tr3, unit, V3};
use crate::linalg::solve_small;
use crate::scheduler::prelude::*;
use std::collections::HashMap;

const GRID: usize = 256;

const EDGES: [(usize, usize); 12] =
    [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)];

pub(super) fn reconstruction_bounds(views: &[CarveView<'_>]) -> Option<(V3, f64)> {
    let mut system = vec![vec![0.0; 3]; 3];
    let mut rhs = vec![0.0; 3];
    for view in views {
        let pose = &view.pose;
        let c = pose.center();
        let d = unit(&mv3(&tr3(&pose.r_w2c), &camera_ray(pose, view.outline.centroid)));
        for i in 0..3 {
            for j in 0..3 {
                let p = f64::from(u8::from(i == j)) - d[i] * d[j];
                system[i][j] += p;
                rhs[i] += p * c[j];
            }
        }
    }
    let c = solve_small(&system, &rhs)?;
    let center = [c[0], c[1], c[2]];
    let mut samples: Vec<_> = views
        .iter()
        .filter_map(|view| {
            let z = view.pose.to_camera(&center)[2];
            let [w, h] = view.outline.extent();
            (z > 1e-8).then_some(z * w.max(h) / (2.0 * view.pose.focal))
        })
        .collect();
    if samples.len() < 2 {
        return None;
    }
    let radius = percentile(&mut samples, 0.80);
    (radius.is_finite() && radius > 1e-9).then_some((center, radius * 1.48))
}

impl Carver<'_> {
    fn world(&self, grid: [usize; 3]) -> V3 {
        std::array::from_fn(|k| self.origin[k] + grid[k] as f64 * self.step)
    }

    pub(super) fn field(&self, point: &V3) -> f64 {
        let mut nearest = [f64::INFINITY; 6];
        for view in self.views {
            let distance = view.distance(point);
            if distance >= nearest[self.votes] {
                continue;
            }
            let slot = nearest[..self.votes].partition_point(|&v| v <= distance);
            nearest.copy_within(slot..self.votes, slot + 1);
            nearest[slot] = distance;
        }
        nearest[self.votes]
    }

    fn mixed(&self, point: &V3, radius: f64) -> bool {
        let mut outside = 0;
        let mut uncertain = 0;
        for view in self.views {
            let d = view.distance(point);
            if d < -radius {
                outside += 1;
                if outside > self.votes {
                    return false;
                }
            }
            uncertain += usize::from(d <= radius);
        }
        uncertain > self.votes
    }

    fn tighten(&self, center: V3, radius: f64) -> (V3, f64) {
        let resolution = 64usize;
        let spacing = 2.0 * radius / resolution as f64;
        let reach = 1.6 * spacing;
        let occupied: Vec<_> = (0..resolution * resolution * resolution)
            .into_par_iter()
            .filter_map(|i| {
                let coord = [i % resolution, i / resolution % resolution, i / resolution / resolution];
                let point = std::array::from_fn(|k| self.origin[k] + (coord[k] as f64 + 0.5) * spacing);
                let mut outside = 0;
                for view in self.views {
                    outside += usize::from(view.distance(&point) < -reach);
                    if outside > self.votes {
                        return None;
                    }
                }
                Some(point)
            })
            .collect();
        if occupied.len() < 8 {
            return (center, radius);
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for point in occupied {
            for k in 0..3 {
                lo[k] = lo[k].min(point[k]);
                hi[k] = hi[k].max(point[k]);
            }
        }
        let extent = sub(&hi, &lo).into_iter().fold(0.0, f64::max) * 0.5 + 0.85 * spacing;
        let middle = std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5);
        if extent < radius && self.covers(middle, extent) {
            (middle, extent)
        } else {
            (center, radius)
        }
    }

    fn covers(&self, center: V3, radius: f64) -> bool {
        let clipped = self
            .views
            .iter()
            .filter(|view| {
                let mut lo = [f64::INFINITY; 2];
                let mut hi = [f64::NEG_INFINITY; 2];
                for corner in CORNERS {
                    let point =
                        std::array::from_fn(|k| center[k] + if corner[k] == 0 { -radius } else { radius });
                    let Some(q) = view.pose.project(&point) else {
                        return true;
                    };
                    for k in 0..2 {
                        lo[k] = lo[k].min(q[k]);
                        hi[k] = hi[k].max(q[k]);
                    }
                }
                (0..2).any(|k| {
                    lo[k] > view.outline.min[k] as f64 - 1.0 || hi[k] < view.outline.max[k] as f64 + 1.0
                })
            })
            .count();
        clipped <= self.votes
    }
}

fn corner_index(grid: [usize; 3]) -> u32 {
    (grid[0] + (GRID + 1) * (grid[1] + (GRID + 1) * grid[2])) as u32
}

fn surface_cell(
    carver: &Carver<'_>,
    grid: [usize; 3],
    samples: &mut HashMap<u32, f64>,
) -> Option<SurfaceCell> {
    let corners = CORNERS.map(|s| std::array::from_fn(|k| grid[k] + s[k]));
    let world = corners.map(|q| carver.world(q));
    let values = std::array::from_fn::<_, 8, _>(|i| {
        *samples.entry(corner_index(corners[i])).or_insert_with(|| carver.field(&world[i]))
    });
    let inside = values.iter().enumerate().fold(0u8, |flags, (i, &v)| flags | (u8::from(v >= 0.0) << i));
    if inside == 0 || inside == 255 {
        return None;
    }
    let mut sum = [0.0; 3];
    let mut count = 0;
    for (a, b) in EDGES {
        if (values[a] >= 0.0) == (values[b] >= 0.0) {
            continue;
        }
        let axis = (a ^ b).trailing_zeros() as usize;
        let mut lo = 0.0;
        let mut hi = 1.0;
        let mut v0 = values[a];
        let mut v1 = values[b];
        let mut hit = world[a];
        for _ in 0..2 {
            let t = (lo + hi) * 0.5;
            hit[axis] = world[a][axis] + carver.step * t;
            let value = carver.field(&hit);
            if (value >= 0.0) == (v0 >= 0.0) {
                lo = t;
                v0 = value;
            } else {
                hi = t;
                v1 = value;
            }
        }
        let t = lo + (hi - lo) * v0 / (v0 - v1);
        hit[axis] = world[a][axis] + carver.step * t;
        sum = add(&sum, &hit, 1.0);
        count += 1;
    }
    let xyz = sum.map(|v| v / f64::from(count));
    let outward = std::array::from_fn(|k| {
        let bit = 1 << k;
        (0..8).filter(|i| i & bit == 0).map(|i| values[i] - values[i | bit]).sum()
    });
    Some(SurfaceCell { grid, xyz, normal: unit(&outward), inside })
}

fn refine_octree(
    carver: &Carver<'_>,
    grid: [usize; 3],
    step: usize,
    samples: &mut HashMap<u32, f64>,
    surface: &mut Vec<SurfaceCell>,
) {
    if step == 1 {
        if let Some(cell) = surface_cell(carver, grid, samples) {
            surface.push(cell);
        }
        return;
    }
    let half = step / 2;
    let center = carver.world(grid.map(|p| p + half));
    if !carver.mixed(&center, 2.45 * half as f64 * carver.step) {
        return;
    }
    for s in CORNERS {
        let child = std::array::from_fn(|k| grid[k] + s[k] * half);
        refine_octree(carver, child, half, samples, surface);
    }
}

pub(super) fn surface_faces(surface: &[SurfaceCell]) -> Vec<[u32; 3]> {
    let indices: HashMap<_, _> =
        surface.iter().enumerate().map(|(i, c)| (corner_index(c.grid), i as u32)).collect();
    let mut faces = Vec::with_capacity(surface.len() * 2);
    for (i, cell) in surface.iter().enumerate() {
        for axis in 0..3 {
            let inside = cell.inside & 1 != 0;
            if inside == (cell.inside & (1 << (1 << axis)) != 0) {
                continue;
            }
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            let mut p = cell.grid;
            if p[a] == 0 || p[b] == 0 {
                continue;
            }
            p[a] -= 1;
            let ia = indices.get(&corner_index(p));
            p[b] -= 1;
            let iab = indices.get(&corner_index(p));
            p[a] += 1;
            let ib = indices.get(&corner_index(p));
            if let (Some(&a), Some(&ab), Some(&b)) = (ia, iab, ib) {
                let i = i as u32;
                if inside {
                    faces.extend([[i, a, ab], [i, ab, b]]);
                } else {
                    faces.extend([[i, ab, a], [i, b, ab]]);
                }
            }
        }
    }
    faces
}

pub(super) fn carve(
    views: &[CarveView<'_>],
    center: V3,
    radius: f64,
    votes: usize,
) -> (V3, f64, Vec<SurfaceCell>) {
    let mut carver =
        Carver { views, origin: center.map(|v| v - radius), step: radius * 2.0 / GRID as f64, votes };
    let (carve_center, carve_radius) = carver.tighten(center, radius);
    carver.origin = carve_center.map(|v| v - carve_radius);
    carver.step = carve_radius * 2.0 / GRID as f64;
    let initial = 16;
    let step = GRID / initial;
    let surface = (0..initial * initial * initial)
        .into_par_iter()
        .flat_map_iter(|i| {
            let grid = [i % initial * step, i / initial % initial * step, i / initial / initial * step];
            let mut surface = Vec::new();
            refine_octree(&carver, grid, step, &mut HashMap::new(), &mut surface);
            surface
        })
        .collect();
    (carver.origin, carver.step, surface)
}
