//! Sparse direct solver for normal equations of any size.
//!
//! `SparseSym::normal` assembles JᵀJ, `Symbolic` analyzes its pattern once,
//! `Factor` solves, `SparseCov` applies the inverse and `spectrum` or
//! `normalized_rank` measure rank. `SparseSchur` adapts all of it to the
//! partitioned survey system.

mod covariance;
mod dense_eig;
mod factor;
mod inverse;
mod krylov;
mod matrix;
mod order;
mod query;
mod rank;
mod reduced;
mod symbolic;
#[cfg(test)]
mod tests;

pub use covariance::SparseCov;
pub use factor::Factor;
pub use inverse::SelectedInverse;
pub use matrix::SparseSym;
pub use rank::{normalized_rank, spectrum, Spectrum, DIAGNOSTIC_MODES};
pub use reduced::{Plan, SparseSchur};
pub use symbolic::Symbolic;
