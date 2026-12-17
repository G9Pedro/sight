//! Assemble weighted sparse rows for the optimizer and covariance computation.
//! The scalar objective in residuals.rs is the independent derivative oracle.

use super::{
    catenary_term, eval_cylinder_limb, sun_basis, Class, Compiled, CurveKind, Label, Problem,
    ProjectionFrame, RectOrient, LOOSE_M, RIM_SPREAD, RING, TAU,
};
use crate::geom::*;
use crate::linalg::{sym_eig, SparseRow};
use std::collections::HashSet;

#[path = "linearize/geometry.rs"]
mod geometry;
#[path = "linearize/images.rs"]
mod images;
#[path = "linearize/priors.rs"]
mod priors;
#[path = "linearize/profiles.rs"]
mod profiles;

/// Values shared by every factor at a single optimizer iterate.
struct Evaluation<'a> {
    problem: &'a Problem,
    scene: &'a Compiled,
    parameters: &'a [f64],
    cameras: Vec<Camera>,
    rotation_jacobians: Vec<M3>,
    ranges: Vec<f64>,
    centers: Vec<V3>,
    datum: f64,
    datum_index: usize,
}

/// A row and its optional explanation always receive the same global index.
struct Assembly<'a> {
    weights: &'a [f64],
    rows: Vec<SparseRow>,
    labels: Option<Vec<Label>>,
}

impl Assembly<'_> {
    fn push(&mut self, res: f64, entries: Vec<(usize, f64)>, class: Class, item: impl FnOnce() -> String) {
        let weight = self.weights.get(self.rows.len()).copied().unwrap_or(1.);
        self.rows.push(SparseRow { res, weight, entries });
        if let Some(labels) = &mut self.labels {
            labels.push(Label { class, item: item() });
        }
    }
}

impl Problem {
    pub fn linearize_sparse(
        &self,
        c: &Compiled,
        p: &[f64],
        need_labels: bool,
    ) -> (Vec<SparseRow>, Vec<Label>, usize) {
        let nv = c.nv();
        let xo = self.xo;
        let cams: Vec<Camera> = (0..nv).map(|v| self.cam(c, p, v)).collect();
        let jl_cams: Vec<M3> =
            (0..nv).map(|v| so3_left_jac(&[p[7 * v], p[7 * v + 1], p[7 * v + 2]])).collect();
        let ranges: Vec<f64> = (0..nv).map(|v| p[7 * v + 6].exp()).collect();
        let centers: Vec<V3> = cams.iter().map(|k| k.center()).collect();
        let dz = if c.abs_z { 0.0 } else { p[xo + 3 * c.datum_ref + 2] };
        let dz_idx = xo + 3 * c.datum_ref + 2;

        let state = Evaluation {
            problem: self,
            scene: c,
            parameters: p,
            cameras: cams,
            rotation_jacobians: jl_cams,
            ranges,
            centers,
            datum: dz,
            datum_index: dz_idx,
        };
        let capacity = 2 * c.obs.len() + 64;
        let mut out = Assembly {
            weights: &self.weights,
            rows: Vec::with_capacity(capacity),
            labels: need_labels.then(|| Vec::with_capacity(capacity)),
        };

        // Match residuals.rs exactly. Robust weights are indexed by this order.
        state.observations(&mut out);
        state.rims(&mut out);
        state.levels_and_verticals(&mut out);
        state.distances_and_rectangles(&mut out);
        state.coplanarity_and_radii(&mut out);
        state.angles(&mut out);
        state.planes_and_parallelism(&mut out);
        state.equal_lengths(&mut out);
        state.shadows(&mut out);
        state.curves(&mut out);
        state.bays(&mut out);
        state.cylinders(&mut out);
        state.horizons(&mut out);
        state.camera_priors(&mut out);
        state.weak_depth_priors(&mut out);
        let data_rows = state.controls_and_gauges(&mut out);
        (out.rows, out.labels.unwrap_or_default(), data_rows)
    }
}
