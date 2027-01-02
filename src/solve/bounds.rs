//! Levenberg-Marquardt steps that foresee crossing a bound.
//!
//! A bound that is inactive at the current point has no gradient, so a plain step
//! can jump far past it and be rejected. Each step is therefore solved against an
//! active set: limits the step would cross join the linear model before it is taken,
//! and limits the step would leave drop out of it.
use super::*;

pub(super) struct ActiveSet {
    sides: Vec<BoundSide>,
    base: usize,
    /// Evidence and gauge rows followed by the limits active in the last step.
    model: Vec<SparseRow>,
}

impl ActiveSet {
    pub fn new(
        c: &Compiled,
        prob: &Problem,
        p: &[f64],
        rows: &[SparseRow],
        data_rows: usize,
    ) -> Option<Self> {
        if c.factors.bounds.is_empty() {
            return None;
        }
        let mut model = rows[..prob.first_bound_row(c, data_rows)].to_vec();
        model.extend_from_slice(&rows[data_rows..]);
        Some(Self { sides: prob.bound_sides(c, p), base: model.len(), model })
    }

    pub fn model(&self) -> &[SparseRow] {
        &self.model
    }

    pub fn step(
        &mut self,
        c: &Compiled,
        prob: &Problem,
        p: &[f64],
        lambda: f64,
        plan: &mut direct::Plan,
    ) -> Option<Vec<f64>> {
        let mut active: Vec<bool> = self.sides.iter().map(|s| s.row.res < 0.0).collect();
        // A limit joins at most once and then stays, which rules out cycling.
        let mut joined = vec![false; active.len()];
        loop {
            self.model.truncate(self.base);
            let chosen = self.sides.iter().zip(&active).filter(|(_, on)| **on);
            self.model.extend(chosen.map(|(s, _)| s.row.clone()));
            let d = direct::SparseSchur::assemble(&prob.partition, &self.model, plan).solve_damped(lambda)?;
            let q: Vec<f64> = p.iter().zip(&d).map(|(a, b)| a + b).collect();
            let mut settled = true;
            for (i, side) in self.sides.iter().enumerate() {
                let crossed = side.violated(c, prob, &q);
                if crossed != active[i] && !joined[i] {
                    active[i] = crossed;
                    joined[i] = crossed;
                    settled = false;
                }
            }
            if settled {
                return Some(d);
            }
        }
    }
}
