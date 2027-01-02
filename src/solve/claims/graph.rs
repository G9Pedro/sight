//! What the fit's own constraints determine, read from its linearized rows.
//! No constraint kind is interpreted here, so new kinds are covered once
//! their class is given a role.
use super::span::{dot, norm2, tidy, Row, Span};
use super::subject::{coordinate, Subject};
use crate::linalg::sym_eig;
use crate::problem::Class;
use crate::scene::Scene;
use crate::solve::Fit;
use std::collections::HashSet;

/// A quantity is fixed when constraints lock this share of its gradient.
const FIXED_SHARE: f64 = 0.5;
/// A direction is locked when less than this share of its motion survives.
/// The margin keeps the small share left to one spacing of a long free bay.
const LOCKED: f64 = 1e-12;
/// Two checks are coupled when the free parts of their gradients align this much.
const COUPLED_COSINE: f64 = 0.3;

/// Disjoint sets.
pub(super) struct Sets(Vec<usize>);

impl Sets {
    pub fn new(n: usize) -> Self {
        Self((0..n).collect())
    }
    pub fn root(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }
    pub fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a.max(b)] = a.min(b);
    }
}

/// Whether rows of this class state something about the geometry itself.
fn constrains(class: Class) -> bool {
    match class {
        // Picks in the images are what the checks test.
        Class::Click | Class::Rim | Class::Cylinder | Class::Edge => false,
        // These act on cameras and reach geometry only through picks.
        Class::Horizon | Class::Lens | Class::Tilt => false,
        // Gauge rows only choose where the frame sits.
        Class::Gauge => false,
        // Depth guesses hold a height that nothing measures.
        Class::Level
        | Class::Vertical
        | Class::Scale
        | Class::Rect
        | Class::Coplanar
        | Class::Angle
        | Class::Plane
        | Class::Parallel
        | Class::Equal
        | Class::Shadow
        | Class::Curve
        | Class::Bay
        | Class::Depth
        | Class::Bound
        | Class::Control
        | Class::Datum => true,
    }
}

fn constraint_rows(scene: &Scene, fit: &Fit) -> Option<Vec<Row>> {
    if fit.rows.len() != fit.labels.len() {
        return None;
    }
    let mut rows = vec![];
    for (row, label) in fit.rows.iter().zip(&fit.labels) {
        if !constrains(label.class) {
            continue;
        }
        if row.entries.iter().any(|&(k, v)| k >= fit.p.len() || !v.is_finite()) {
            return None;
        }
        let row = tidy(row.entries.clone());
        if !row.is_empty() {
            rows.push(row);
        }
    }
    // A bound that holds its quantity constrains it, though fits drop its row.
    for b in &fit.c.factors.bounds {
        let row = tidy(fit.prob.bound_row(&fit.c, &fit.p, b).1);
        if !row.is_empty() && row.iter().all(|e| e.1.is_finite()) {
            rows.push(row);
        }
    }
    let pin = |r: usize, axis: usize| vec![(fit.prob.xo + 3 * r + axis, 1.0)];
    // A control the fit rejected was still offered to it.
    let kept: HashSet<usize> = fit.c.controls.iter().map(|k| k.r).collect();
    for k in &scene.control {
        let Some(&r) = fit.c.ref_index.get(&k.point).filter(|r| !kept.contains(r)) else { continue };
        if k.xy.is_some() || k.lng_lat.is_some() {
            rows.extend([pin(r, 0), pin(r, 1)]);
        }
        if k.z.is_some() {
            rows.push(pin(r, 2));
        }
    }
    // Every height is read against the datum, so its own motion couples nothing.
    if !fit.c.abs_z && fit.c.datum_ref < fit.c.n() {
        rows.push(pin(fit.c.datum_ref, 2));
    }
    Some(rows)
}

/// Keep only the rows connected to some gradient.
fn connected(rows: Vec<Row>, gradients: &[Row], p: usize) -> Vec<Row> {
    let mut sets = Sets::new(p);
    for row in &rows {
        for e in &row[1..] {
            sets.join(row[0].0, e.0);
        }
    }
    let wanted: HashSet<usize> = gradients.iter().flatten().map(|e| sets.root(e.0)).collect();
    rows.into_iter().filter(|row| wanted.contains(&sets.root(row[0].0))).collect()
}

/// How one gradient relates to the constraints.
pub(super) struct Reach {
    /// Share of the gradient's squared norm that constraints lock.
    fixed: f64,
    /// Unit-length remainder.
    free: Row,
}

impl Reach {
    pub fn is_fixed(&self) -> bool {
        self.fixed.is_nan() || self.fixed >= FIXED_SHARE
    }

    pub fn params(&self) -> impl Iterator<Item = usize> + '_ {
        self.free.iter().map(|e| e.0)
    }

    pub fn couples(&self, other: &Reach) -> bool {
        dot(&self.free, &other.free).abs() >= COUPLED_COSINE
    }
}

pub(super) fn sparse(g: &[f64]) -> Row {
    g.iter().enumerate().filter(|e| *e.1 != 0.0).map(|(k, &v)| (k, v)).collect()
}

/// Share of `g` along directions of `axes` that the constraints lock. Only
/// fully locked directions count, so a length from a surveyed point to a free
/// one stays open.
fn locked_share(span: &Span, g: &[(usize, f64)], free: &[(usize, f64)], axes: &[Row]) -> f64 {
    let total = norm2(g);
    let left = norm2(free) / total;
    if !(total > 0.0 && left.is_finite()) {
        return f64::NAN;
    }
    if left <= LOCKED {
        return 1.0;
    }
    if axes.len() < 2 {
        return 0.0;
    }
    let moved: Vec<Row> = axes.iter().map(|a| span.free_part(a)).collect();
    let motion: Vec<Vec<f64>> = axes.iter().map(|a| moved.iter().map(|m| dot(a, m)).collect()).collect();
    if !motion.iter().flatten().all(|v| v.is_finite()) {
        return f64::NAN;
    }
    let (values, directions) = sym_eig(&motion);
    let along: Vec<f64> = axes.iter().map(|a| dot(a, g) / total.sqrt()).collect();
    values
        .iter()
        .zip(&directions)
        .filter(|(v, _)| **v <= LOCKED)
        .map(|(_, d)| d.iter().zip(&along).map(|(x, y)| x * y).sum::<f64>().powi(2))
        .sum()
}

/// Relate each check's gradient to the constraints. `None` when the rows
/// cannot be read or are too costly to analyze.
pub(super) fn reach(scene: &Scene, fit: &Fit, checks: &[(Subject, Row)]) -> Option<Vec<Reach>> {
    let axes: Vec<Vec<Row>> = checks.iter().map(|(s, _)| s.axes(fit)).collect();
    let touched: Vec<Row> =
        checks.iter().map(|c| c.1.clone()).chain(axes.iter().flatten().cloned()).collect();
    if touched.iter().flatten().any(|&(k, v)| k >= fit.p.len() || !v.is_finite()) {
        return None;
    }
    let rows = connected(constraint_rows(scene, fit)?, &touched, fit.p.len());
    let read: HashSet<usize> = touched.iter().flatten().map(|e| e.0).collect();
    let span = Span::new(&rows, |k| coordinate(fit, k).is_some() || read.contains(&k))?;
    Some(
        checks
            .iter()
            .zip(&axes)
            .map(|((_, g), axes)| {
                let mut free = span.free_part(g);
                let fixed = locked_share(&span, g, &free, axes);
                let scale = norm2(&free).sqrt();
                for e in &mut free {
                    e.1 /= scale;
                }
                free.retain(|e| e.1.abs() > 1e-9);
                Reach { fixed, free }
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Share locked of a length along `u` between points at columns 0 and 3.
    fn share(rows: &[Row], u: [f64; 3]) -> f64 {
        let span = Span::new(rows, |_| true).unwrap();
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let axes: Vec<Row> = (0..3).map(|k| vec![(k, h), (k + 3, -h)]).collect();
        let g = tidy((0..3).flat_map(|k| [(k, u[k]), (k + 3, -u[k])]).collect());
        locked_share(&span, &g, &span.free_part(&g), &axes)
    }

    #[test]
    fn only_locked_directions_count() {
        let pinned: Vec<Row> = (0..3).map(|k| vec![(k, 1.0)]).collect();
        assert!(share(&pinned, [0.6, 0.0, 0.8]) < 1e-9);
        let both: Vec<Row> = (0..6).map(|k| vec![(k, 1.0)]).collect();
        assert_eq!(share(&both, [0.6, 0.0, 0.8]), 1.0);
        // A bar at an angle locks that much of the plan distance.
        let bar = vec![vec![(0, 0.6), (2, 0.8), (3, -0.6), (5, -0.8)]];
        assert!((share(&bar, [1.0, 0.0, 0.0]) - 0.36).abs() < 1e-6);
        assert_eq!(share(&bar, [0.6, 0.0, 0.8]), 1.0);
        // An equal length elsewhere leaves the direction open.
        let equal = vec![vec![(0, 1.0), (3, -1.0), (6, -1.0), (9, 1.0)]];
        assert!(share(&equal, [1.0, 0.0, 0.0]) < 1e-9);
    }
}
