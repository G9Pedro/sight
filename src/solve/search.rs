//! Which initial guesses a fit optimizes, and how a fit from a model began.
use super::{cost_of, Cand};
use crate::problem::{Compiled, Problem, Start};

/// How a fit of a scene with a `model` was started.
#[derive(Clone, Debug, Default)]
pub struct StartReport {
    /// The model path as the scene gives it.
    pub model: String,
    /// Whether the result comes from the model's cameras.
    pub from_model: bool,
    /// Initial guesses optimized, over every attempt.
    pub starts: usize,
    /// Views whose camera came from the model.
    pub matched: usize,
    /// Views placed from their picks because the model lacks them.
    pub resected: Vec<String>,
    /// Why the multistart search ran.
    pub fallback: Option<String>,
}

#[derive(Default)]
pub(super) struct Search {
    seed: Option<Start>,
    seeded: bool,
    pub starts: usize,
}

impl Search {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn seeded(seed: Start) -> Self {
        Self { seed: Some(seed), seeded: true, starts: 0 }
    }

    pub fn seeded_only(&self) -> bool {
        self.seeded
    }

    /// The given guess, or the guesses `cold` proposes.
    pub fn candidates(
        &mut self,
        c: &Compiled,
        cold: impl FnOnce() -> (Vec<Cand>, String),
    ) -> (Vec<Cand>, String) {
        match self.seed.take() {
            Some(st) => {
                let prob = Problem::build(c, &st, None);
                let cost = cost_of(c, &prob, &prob.start);
                let cands = if cost.is_finite() { vec![Cand { st, prob, cost }] } else { vec![] };
                (cands, String::new())
            }
            None => cold(),
        }
    }
}
