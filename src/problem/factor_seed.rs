//! Starting values for cylinders seen through silhouettes and for points seen only on edges.
use super::factors::{split_pair, Silhouette};
use super::tangents::{Section, ViewPlane};
use super::{Compiled, Cyl, Problem};
use crate::geom::*;
use crate::linalg::{solve_small, sym_eig};

const UP: V3 = [0.0, 0.0, 1.0];

fn axis_between(a: &V3, b: &V3) -> V3 {
    let d = sub(b, a);
    let n = norm(&d);
    if n > 1e-9 {
        d.map(|x| x / n)
    } else {
        UP
    }
}

/// A tangent in plan: the axis lies `radius` along `inward` from the line through `eye`.
struct PlanTangent {
    eye: V2,
    along: V2,
    inward: V2,
}

impl PlanTangent {
    fn new(cam: &Camera, s: &Silhouette) -> Option<Self> {
        let q = s.obs.midpoint();
        let d = s.inside?;
        let (ray, step) = (cam.ray(&q), cam.ray(&[q[0] + 4.0 * d[0], q[1] + 4.0 * d[1]]));
        let h = ray[0].hypot(ray[1]);
        if h < 1e-6 {
            return None;
        }
        let along = [ray[0] / h, ray[1] / h];
        let mut inward = [-along[1], along[0]];
        if (step[0] - ray[0]) * inward[0] + (step[1] - ray[1]) * inward[1] < 0.0 {
            inward = [-inward[0], -inward[1]];
        }
        let eye = cam.center();
        Some(Self { eye: [eye[0], eye[1]], along, inward })
    }

    fn depth(&self, x: V2) -> f64 {
        (x[0] - self.eye[0]) * self.along[0] + (x[1] - self.eye[1]) * self.along[1]
    }
}

/// Least-squares centre and radius of an upright cylinder inside its tangents.
fn fit_plan(t: &[PlanTangent], known: Option<f64>) -> Option<(V2, f64)> {
    let n = if known.is_some() { 2 } else { 3 };
    let mut a = vec![vec![0.0; n]; n];
    let mut b = vec![0.0; n];
    for t in t {
        let row = [t.inward[0], t.inward[1], -1.0];
        let rhs = row[0] * t.eye[0] + row[1] * t.eye[1] + known.unwrap_or(0.0);
        for i in 0..n {
            b[i] += row[i] * rhs;
            for j in 0..n {
                a[i][j] += row[i] * row[j];
            }
        }
    }
    let (values, _) = sym_eig(&a);
    if values[0] <= 1e-8 * values[n - 1] {
        return None;
    }
    let x = solve_small(&a, &b)?;
    let centre = [x[0], x[1]];
    let radius = known.unwrap_or_else(|| x[2]);
    (radius > 0.0 && t.iter().all(|t| t.depth(centre) > radius)).then_some((centre, radius))
}

/// Fallback when the tangents do not intersect cleanly: beside the first, at scene depth.
fn beside(t: &PlanTangent, target: &V3, known: Option<f64>) -> (V2, f64) {
    let depth = t.depth([target[0], target[1]]).max(1.0);
    let r = known.unwrap_or(0.05 * depth);
    ([t.eye[0] + depth * t.along[0] + r * t.inward[0], t.eye[1] + depth * t.along[1] + r * t.inward[1]], r)
}

impl Problem {
    pub(super) fn cylinder_axis(&self, c: &Compiled, p: &[f64], i: usize) -> (V3, V3) {
        let cy = &c.cylinders[i];
        let k = self.cyl_xy_idx[i];
        match (cy.axis_point, cy.axis_end) {
            (Some(a), Some(b)) => (self.at(p, a), axis_between(&self.at(p, a), &self.at(p, b))),
            _ => ([p[k], p[k + 1], 0.0], UP),
        }
    }

    /// Seed cylinders that carry silhouettes and choose the side of each silhouette.
    pub(super) fn seed_silhouettes(&mut self, c: &Compiled, p: &mut [f64], cams: &[Camera]) {
        self.cyl_sides = vec![vec![]; c.cylinders.len()];
        for (i, cy) in c.cylinders.iter().enumerate() {
            if cy.silhouettes.is_empty() {
                continue;
            }
            let known = cy.diameter.map(|d| 0.5 * d);
            let ri = self.cyl_rad_idx[i];
            if cy.axis_point.is_some() {
                if known.is_none() && cy.limbs.is_empty() {
                    let (point, axis) = self.cylinder_axis(c, p, i);
                    p[ri] = anchored_radius(cy, cams, &point, &axis);
                }
            } else {
                let pairs = cy.limbs.iter().flat_map(|l| split_pair(l, c.click));
                let tangents: Vec<PlanTangent> = pairs
                    .chain(cy.silhouettes.iter().cloned())
                    .filter_map(|s| PlanTangent::new(&cams[s.obs.v], &s))
                    .collect();
                let fitted = fit_plan(&tangents, known).or_else(|| {
                    let first = tangents.first().filter(|_| cy.limbs.is_empty())?;
                    Some(beside(first, &self.t0[cy.silhouettes[0].obs.v], known))
                });
                if let Some((centre, r)) = fitted {
                    let k = self.cyl_xy_idx[i];
                    p[k] = centre[0];
                    p[k + 1] = centre[1];
                    p[ri] = r;
                }
            }
            let (point, axis) = self.cylinder_axis(c, p, i);
            self.cyl_sides[i] = cy
                .silhouettes
                .iter()
                .map(|s| {
                    let cam = &cams[s.obs.v];
                    Section::new(&cam.center(), &point, &axis)
                        .map_or(1.0, |sec| sec.side_of(cam, &s.obs, s.inside))
                })
                .collect();
        }
    }

    /// Place points that have no pick of their own where the planes of their edges meet.
    pub(super) fn seed_edge_points(&self, c: &Compiled, p: &mut [f64], cams: &[Camera]) {
        if c.factors.edges.is_empty() {
            return;
        }
        let mut planes: Vec<Vec<ViewPlane>> = vec![vec![]; c.n()];
        // Single pixels, as (endpoint to place, other endpoint, view, pixel).
        let mut singles: Vec<(usize, usize, usize, V2)> = vec![];
        let mut on_edge = vec![false; c.n()];
        for e in &c.factors.edges {
            on_edge[e.a] = true;
            on_edge[e.b] = true;
            for o in &e.seen {
                if let Some(plane) = ViewPlane::fit(&cams[o.v], o) {
                    planes[e.a].push(plane);
                    planes[e.b].push(plane);
                } else {
                    singles.extend([(e.a, e.b, o.v, o.px[0]), (e.b, e.a, o.v, o.px[0])]);
                }
            }
        }
        let supported = c.edge_supported();
        let free: Vec<usize> = (0..c.n())
            .filter(|&r| on_edge[r] && (c.unpicked.contains(&r) || supported.contains(&r)))
            .collect();
        let mut pending = vec![false; c.n()];
        free.iter().for_each(|&r| pending[r] = true);
        let mut patient = true;
        loop {
            let mut placed = false;
            for &r in &free {
                if !pending[r] {
                    continue;
                }
                let mine = singles.iter().filter(|s| s.0 == r);
                if patient && mine.clone().any(|s| pending[s.1]) {
                    continue;
                }
                let mut rows = planes[r].clone();
                for &(_, other, v, q) in mine {
                    if !pending[other] {
                        rows.extend(ViewPlane::through(&cams[v], &q, &self.at(p, other)));
                    }
                }
                if rows.is_empty() {
                    continue;
                }
                self.place_on_planes(c, p, r, &rows, &free);
                pending[r] = false;
                placed = true;
            }
            if !placed {
                if !patient {
                    return;
                }
                patient = false;
            } else {
                patient = true;
            }
        }
    }

    fn place_on_planes(&self, c: &Compiled, p: &mut [f64], r: usize, planes: &[ViewPlane], free: &[usize]) {
        let x = self.at(p, r);
        let off = planes.iter().map(|pl| pl.offset(&x).abs()).fold(0.0, f64::max);
        let reach = norm(&sub(&x, &planes[0].eye)).max(1.0);
        if off < 0.01 * reach {
            return;
        }
        let mut rows: Vec<(V3, f64)> =
            planes.iter().map(|pl| (pl.normal, dot(&pl.normal, &pl.eye))).collect();
        rows.extend(self.held_rows(c, p, r, free));
        let seed = nearest_on(&rows, &x);
        if planes.iter().all(|pl| dot(&sub(&seed, &pl.eye), &pl.ray) > 0.0) {
            p[self.xo + 3 * r..self.xo + 3 * r + 3].copy_from_slice(&seed);
        }
    }

    /// Coordinates of `r` that other evidence already fixes.
    fn held_rows(&self, c: &Compiled, p: &[f64], r: usize, free: &[usize]) -> Vec<(V3, f64)> {
        let mut rows = vec![];
        let fixed = |o: &usize| *o != r && !free.contains(o);
        for v in 0..c.nv() {
            if let Some(q) = c.seen[v].get(&r) {
                let cam = self.cam(c, p, v);
                let (eye, d) = (cam.center(), cam.ray(q));
                let side = unit(&cross(&d, if d[2].abs() < 0.9 { &UP } else { &[1.0, 0.0, 0.0] }));
                for n in [side, cross(&d, &side)] {
                    rows.push((n, dot(&n, &eye)));
                }
            }
        }
        for k in c.controls.iter().filter(|k| k.r == r) {
            if let Some([x, y]) = k.xy {
                rows.extend([([1.0, 0.0, 0.0], x), ([0.0, 1.0, 0.0], y)]);
            }
            rows.extend(k.z.map(|z| (UP, z)));
        }
        for l in c.levels.iter().filter(|l| l.refs.contains(&r)) {
            if let Some(&o) = l.refs.iter().find(|o| fixed(o)) {
                rows.push((UP, self.at(p, o)[2]));
            } else if let Some(z) = l.z {
                let datum = if c.abs_z { 0.0 } else { self.at(p, c.datum_ref)[2] };
                rows.push((UP, datum + z));
            }
        }
        for &(a, b, _) in &c.verticals {
            let o = if a == r {
                b
            } else if b == r {
                a
            } else {
                continue;
            };
            if fixed(&o) {
                let x = self.at(p, o);
                rows.extend([([1.0, 0.0, 0.0], x[0]), ([0.0, 1.0, 0.0], x[1])]);
            }
        }
        rows
    }
}

fn anchored_radius(cy: &Cyl, cams: &[Camera], point: &V3, axis: &V3) -> f64 {
    let mut sum = 0.0;
    let mut count = 0;
    let mut nearest = f64::INFINITY;
    for s in &cy.silhouettes {
        let obs = &s.obs;
        let cam = &cams[obs.v];
        let Some(section) = Section::new(&cam.center(), point, axis) else { continue };
        nearest = nearest.min(section.range);
        if let Some(r) = section.clearance(&cam.ray(&obs.midpoint())) {
            sum += r;
            count += 1;
        }
    }
    let nearest = if nearest.is_finite() { nearest } else { 1.0 };
    let r = if count > 0 { sum / count as f64 } else { 0.05 * nearest };
    r.clamp(1e-3 * nearest, 0.9 * nearest)
}

/// The point closest to `x` among those satisfying `n · x = d` in least squares.
fn nearest_on(rows: &[(V3, f64)], x: &V3) -> V3 {
    let mut a = vec![vec![0.0; 3]; 3];
    let mut b = [0.0; 3];
    for (n, d) in rows {
        let miss = d - dot(n, x);
        for i in 0..3 {
            b[i] += n[i] * miss;
            for j in 0..3 {
                a[i][j] += n[i] * n[j];
            }
        }
    }
    let (values, vecs) = sym_eig(&a);
    let mut out = *x;
    for (value, v) in values.iter().zip(&vecs) {
        if *value > 1e-4 * values[2] {
            let v = [v[0], v[1], v[2]];
            out = add(&out, &v, dot(&v, &b) / value);
        }
    }
    out
}
