//! Residual rows of edge, silhouette and bound factors, shared by both objective paths.
//! They sit immediately before the gauge rows, bounds last.
use super::factors::EdgeObs;
use super::tangents::{edge_distances, silhouette_distances, Body, Section};
use super::{Class, Compiled, Label, Problem};
use crate::geom::*;
use crate::linalg::SparseRow;

/// One image edge and the parameters its rows depend on.
struct Trace<'a> {
    obs: &'a EdgeObs,
    class: Class,
    name: &'a str,
    shape: Shape,
}

#[derive(Clone, Copy)]
enum Shape {
    Edge { a: usize, b: usize },
    Silhouette { cylinder: usize, side: f64 },
}

/// Pixel misfit of the silhouettes or edge samples of one object.
#[derive(Default)]
pub struct Misfit {
    pub sum_sq: f64,
    pub count: usize,
    pub ranges: Vec<(usize, f64)>,
}

impl Misfit {
    fn add(&mut self, d: &[f64]) {
        self.sum_sq += d.iter().map(|x| x * x).sum::<f64>();
        self.count += d.len();
    }

    pub fn rms(&self) -> f64 {
        (self.sum_sq / self.count.max(1) as f64).sqrt()
    }
}

impl Problem {
    fn traces<'a>(&self, c: &'a Compiled) -> Vec<Trace<'a>> {
        let mut out = vec![];
        for e in &c.factors.edges {
            let shape = Shape::Edge { a: e.a, b: e.b };
            out.extend(e.seen.iter().map(|obs| Trace { obs, class: Class::Edge, name: &e.name, shape }));
        }
        for (i, cy) in c.cylinders.iter().enumerate() {
            for (s, &side) in cy.silhouettes.iter().zip(&self.cyl_sides[i]) {
                let shape = Shape::Silhouette { cylinder: i, side };
                out.push(Trace { obs: &s.obs, class: Class::Cylinder, name: &cy.name, shape });
            }
        }
        out
    }

    fn distances(&self, c: &Compiled, p: &[f64], cam: &Camera, t: &Trace) -> Vec<f64> {
        match t.shape {
            Shape::Edge { a, b } => edge_distances(cam, t.obs, &self.at(p, a), &self.at(p, b)),
            Shape::Silhouette { cylinder, side } => {
                let (point, axis) = self.cylinder_axis(c, p, cylinder);
                let radius = p[self.cyl_rad_idx[cylinder]];
                silhouette_distances(cam, t.obs, &Body { point, axis, radius }, side)
            }
        }
    }

    fn columns(&self, c: &Compiled, t: &Trace) -> Vec<usize> {
        let v = t.obs.v;
        let mut cols: Vec<usize> = (7 * v..7 * v + 7).collect();
        cols.extend(self.kidx[v]);
        let point = |r: usize| self.xo + 3 * r..self.xo + 3 * r + 3;
        match t.shape {
            Shape::Edge { a, b } => cols.extend(point(a).chain(point(b))),
            Shape::Silhouette { cylinder, .. } => {
                let k = self.cyl_xy_idx[cylinder];
                match (c.cylinders[cylinder].axis_point, c.cylinders[cylinder].axis_end) {
                    (Some(a), Some(b)) => cols.extend(point(a).chain(point(b))),
                    _ => cols.extend([k, k + 1]),
                }
                cols.push(self.cyl_rad_idx[cylinder]);
            }
        }
        cols
    }

    pub(super) fn factor_residuals(
        &self,
        c: &Compiled,
        p: &[f64],
        cams: &[Camera],
        out: &mut Vec<f64>,
        mut labels: Option<&mut Vec<Label>>,
    ) {
        for t in self.traces(c) {
            let d = self.distances(c, p, &cams[t.obs.v], &t);
            out.extend(d.iter().map(|x| x * (1.0 / t.obs.sigma_px)));
            if let Some(l) = labels.as_deref_mut() {
                let item = format!("{}@{}", t.name, c.views[t.obs.v]);
                l.extend(d.iter().map(|_| Label { class: t.class, item: item.clone() }));
            }
        }
        for b in &c.factors.bounds {
            out.push(self.bound_residual(c, p, b));
            if let Some(l) = labels.as_deref_mut() {
                l.push(Label { class: Class::Bound, item: b.name.clone() });
            }
        }
    }

    pub(super) fn factor_rows(
        &self,
        c: &Compiled,
        p: &[f64],
        cams: &[Camera],
        push: &mut dyn FnMut(f64, Vec<(usize, f64)>, Class, String),
    ) {
        let traces = self.traces(c);
        let mut q = if traces.is_empty() { vec![] } else { p.to_vec() };
        for t in traces {
            let v = t.obs.v;
            let inv = 1.0 / t.obs.sigma_px;
            let base = self.distances(c, p, &cams[v], &t);
            let cols = self.columns(c, &t);
            let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(cols.len()); base.len()];
            for &k in &cols {
                let h = 1e-6 * p[k].abs().max(1.0);
                let mut at = |x: f64| {
                    q[k] = x;
                    let cam =
                        if k / 7 == v || self.kidx[v] == Some(k) { self.cam(c, &q, v) } else { cams[v] };
                    self.distances(c, &q, &cam, &t)
                };
                let (hi, lo) = (at(p[k] + h), at(p[k] - h));
                q[k] = p[k];
                for (row, (a, b)) in rows.iter_mut().zip(hi.iter().zip(&lo)) {
                    let d = (a - b) / (2.0 * h) * inv;
                    if d != 0.0 && d.is_finite() {
                        row.push((k, d));
                    }
                }
            }
            let item = format!("{}@{}", t.name, c.views[v]);
            for (d, row) in base.iter().zip(rows) {
                push(d * inv, row, t.class, item.clone());
            }
        }
        for b in &c.factors.bounds {
            let (res, g) = self.bound_row(c, p, b);
            push(res, g, Class::Bound, b.name.clone());
        }
    }

    /// Index of the first bound row, given the number of rows before the gauges.
    pub(crate) fn first_bound_row(&self, c: &Compiled, data_rows: usize) -> usize {
        data_rows - c.factors.bounds.len()
    }

    /// Remove bound rows: a limit is not a measurement, so it adds no evidence,
    /// no degree of freedom and no information to the covariance.
    pub(crate) fn take_bounds(
        &self,
        c: &Compiled,
        rows: &mut Vec<SparseRow>,
        labels: &mut Vec<Label>,
        data_rows: usize,
    ) -> usize {
        let first = self.first_bound_row(c, data_rows);
        rows.drain(first..data_rows);
        if labels.len() >= data_rows {
            labels.drain(first..data_rows);
        }
        first
    }

    pub fn silhouette_misfit(&self, c: &Compiled, p: &[f64], cams: &[Camera], i: usize) -> Misfit {
        let mut m = Misfit::default();
        let (point, axis) = self.cylinder_axis(c, p, i);
        for (s, &side) in c.cylinders[i].silhouettes.iter().zip(&self.cyl_sides[i]) {
            let cam = &cams[s.obs.v];
            let t = Trace {
                obs: &s.obs,
                class: Class::Cylinder,
                name: "",
                shape: Shape::Silhouette { cylinder: i, side },
            };
            m.add(&self.distances(c, p, cam, &t));
            if let Some(sec) = Section::new(&cam.center(), &point, &axis) {
                m.ranges.push((s.obs.v, sec.range));
            }
        }
        m
    }

    pub fn edge_misfit(&self, c: &Compiled, p: &[f64], cams: &[Camera], i: usize) -> Misfit {
        let e = &c.factors.edges[i];
        let mut m = Misfit::default();
        for o in &e.seen {
            m.add(&edge_distances(&cams[o.v], o, &self.at(p, e.a), &self.at(p, e.b)));
        }
        m
    }

    /// Re-seed silhouettes and choose their sides again from fitted cameras.
    pub(crate) fn reseed_silhouettes(&mut self, c: &Compiled, p: &[f64]) -> Vec<f64> {
        let cams: Vec<Camera> = (0..c.nv()).map(|v| self.cam(c, p, v)).collect();
        let mut q = p.to_vec();
        self.seed_silhouettes(c, &mut q, &cams);
        q
    }
}
