//! Sparse counterpart of `SchurSystem`. Independent landmarks are
//! eliminated exactly as on the dense path, so the reduced dimension and
//! the degeneracy flags keep their meaning, and the reduced system stays
//! sparse.

use super::covariance::SparseCov;
use super::factor::Factor;
use super::matrix::{active, canonicalize, usable, Assembler, SparseSym, Terms};
use super::rank::normalized_rank_with;
use super::symbolic::Symbolic;
use crate::linalg::landmark::LandmarkInverse;
use crate::linalg::schur::pinv3_sym;
use crate::linalg::{inv3_sym, Mat, SchurBlock, SchurCov, SchurPartition, SchurSystem, Slot, SparseRow};
use std::cell::RefCell;
use std::sync::Arc;

/// Relative eigenvalue threshold shared with the dense rank check.
const RANK_TOLERANCE: f64 = 1e-8;

/// Symbolic analysis carried between iterations of one optimization.
#[derive(Default)]
pub struct Plan {
    symbolic: Option<Arc<Symbolic>>,
}

/// Normal equations of a partitioned problem with a sparse reduced system.
pub struct SparseSchur {
    part: SchurPartition,
    /// Unreduced global block over the pattern of the reduced one.
    base: SparseSym,
    g: Vec<f64>,
    blocks: Vec<SchurBlock>,
    /// Landmarks that touch the global block, in the order of `coupling`.
    coupled: Vec<usize>,
    coupling: RefCell<Terms<3>>,
    symbolic: Arc<Symbolic>,
}

fn damping(lambda: f64, d: f64) -> f64 {
    lambda * d.max(1e-12) + 1e-12
}

fn coupling_terms(n: usize, blocks: &mut [SchurBlock]) -> (Vec<usize>, Terms<3>) {
    let mut coupling = Terms::<3>::with_capacity(blocks.len(), blocks.iter().map(|b| b.w.len()).sum());
    let mut coupled = vec![];
    for (b, blk) in blocks.iter_mut().enumerate() {
        if !blk.w.is_empty() {
            blk.w.sort_by_key(|e| e.0);
            coupling.push(blk.w.iter().map(|&(i, _)| (i, [0.0; 3], [0.0; 3])));
            coupled.push(b);
        }
    }
    coupling.index(n);
    (coupled, coupling)
}

fn accumulate(blk: &mut SchurBlock, e: [f64; 3], r: f64, global: &[(usize, f64)]) {
    for c in 0..3 {
        blk.g[c] += e[c] * r;
        for d in 0..3 {
            blk.v[3 * c + d] += e[c] * e[d];
        }
    }
    let mut hint = 0;
    for &(i, v) in global {
        let found = if blk.w.get(hint).is_some_and(|e| e.0 == i) {
            Some(hint)
        } else {
            blk.w.iter().position(|(j, _)| *j == i)
        };
        let at = found.unwrap_or_else(|| {
            blk.w.push((i, [0.0; 3]));
            blk.w.len() - 1
        });
        hint = at + 1;
        for (w, ec) in blk.w[at].1.iter_mut().zip(e) {
            *w += v * ec;
        }
    }
}

impl SparseSchur {
    pub fn assemble(part: &SchurPartition, rows: &[SparseRow], plan: &mut Plan) -> SparseSchur {
        let n = part.n_a;
        let mut terms = Terms::<1>::with_capacity(rows.len(), 8 * rows.len());
        let mut g = vec![0.0; n];
        let mut blocks: Vec<SchurBlock> =
            (0..part.n_b).map(|_| SchurBlock { v: [0.0; 9], g: [0.0; 3], w: vec![] }).collect();
        let mut global: Vec<(usize, f64)> = Vec::with_capacity(16);
        let mut local: Vec<(usize, [f64; 3])> = Vec::with_capacity(2);
        for row in rows.iter().filter(|r| active(r)) {
            let w = row.weight;
            global.clear();
            local.clear();
            for &(k, v) in &row.entries {
                if !usable(v) {
                    continue;
                }
                match part.slots[k] {
                    Slot::Global(i) => global.push((i, w * v)),
                    Slot::Block { blk, comp } => {
                        let mut e = [0.0; 3];
                        e[comp] = w * v;
                        local.push((blk, e));
                    }
                }
            }
            canonicalize(&mut global, |a, b| *a += b);
            canonicalize(&mut local, |a, b| (0..3).for_each(|c| a[c] += b[c]));
            let r = w * row.res;
            for &(i, v) in &global {
                g[i] += v * r;
            }
            terms.push(global.iter().map(|&(i, v)| (i, [v], [v])));
            for &(b, e) in &local {
                accumulate(&mut blocks[b], e, r, &global);
            }
        }
        let (coupled, coupling) = coupling_terms(n, &mut blocks);
        terms.index(n);
        let base = Assembler::assemble(n, &[&terms, &coupling], plan.symbolic.as_ref().map(|s| &s.pattern));
        let symbolic = match &plan.symbolic {
            Some(s) if s.fits(&base) => s.clone(),
            _ => Arc::new(Symbolic::new(&base)),
        };
        plan.symbolic = Some(symbolic.clone());
        SparseSchur {
            part: part.clone(),
            base,
            g,
            blocks,
            coupled,
            coupling: RefCell::new(coupling),
            symbolic,
        }
    }

    /// Adopt an already assembled dense system.
    pub fn from_dense(sys: &SchurSystem) -> SparseSchur {
        let h = SparseSym::from_dense(&sys.h_aa);
        let mut blocks = sys.blocks.clone();
        let (coupled, coupling) = coupling_terms(h.dim(), &mut blocks);
        let extra = Assembler::assemble(h.dim(), &[&coupling], None);
        let mut triplets = vec![];
        for m in [&h, &extra] {
            for j in 0..m.dim() {
                let (idx, val) = m.column(j);
                triplets.extend(idx.iter().zip(val).map(|(&i, &v)| (i, j, v)));
            }
        }
        let base = SparseSym::from_triplets(h.dim(), &triplets);
        let symbolic = Arc::new(Symbolic::new(&base));
        SparseSchur {
            part: sys.part.clone(),
            base,
            g: sys.g_a.clone(),
            blocks,
            coupled,
            coupling: RefCell::new(coupling),
            symbolic,
        }
    }

    /// H − W V⁻¹ Wᵀ.
    fn reduce(&self, inverses: &[[f64; 9]]) -> SparseSym {
        if self.coupled.is_empty() {
            return self.base.clone();
        }
        let mut coupling = self.coupling.borrow_mut();
        for (t, &b) in self.coupled.iter().enumerate() {
            let inv = LandmarkInverse(inverses[b]);
            coupling.set_values(t, self.blocks[b].w.iter().map(|&(_, w)| (inv.weight(w).map(|x| -x), w)));
        }
        let mut s = self.base.clone();
        Assembler::add_into(&mut s, &[&*coupling]);
        s
    }

    /// Levenberg-Marquardt step with the damping of `SchurSystem`.
    pub fn solve_damped(&self, lambda: f64) -> Option<Vec<f64>> {
        let mut inverses = Vec::with_capacity(self.blocks.len());
        let mut rhs = self.g.clone();
        for blk in &self.blocks {
            let mut vd = blk.v;
            for c in 0..3 {
                vd[4 * c] += damping(lambda, vd[4 * c]);
            }
            let vi = inv3_sym(&vd)?;
            LandmarkInverse(vi).eliminate(blk.w.iter().copied(), blk.g, Some(&mut rhs), |_, _| {});
            inverses.push(vi);
        }
        let mut s = self.reduce(&inverses);
        for i in 0..self.part.n_a {
            s.add_diag(i, damping(lambda, self.base.diag(i)));
        }
        let f = Factor::with_symbolic(self.symbolic.clone(), &s)?;
        rhs.iter_mut().for_each(|x| *x = -*x);
        let step = f.solve(&rhs);
        let mut dx = vec![0.0; self.part.p];
        for (&k, &x) in self.part.global_of.iter().zip(&step) {
            dx[k] = x;
        }
        for ((blk, tri), &vi) in self.blocks.iter().zip(&self.part.block_of).zip(&inverses) {
            let x = LandmarkInverse(vi).recover(blk.g.map(|v| -v), blk.w.iter().copied(), &step);
            for (&k, v) in tri.iter().zip(x) {
                dx[k] = v;
            }
        }
        dx.iter().all(|x| x.is_finite()).then_some(dx)
    }

    /// Covariance operator and, on request, the rank of the reduced system.
    pub fn covariance(&self, compute_rank: bool) -> Option<SchurCov> {
        let mut v_invs = Vec::with_capacity(self.blocks.len());
        let mut degenerate_blocks = vec![];
        for (b, blk) in self.blocks.iter().enumerate() {
            let (vi, degenerate) = pinv3_sym(&blk.v, 1e-11);
            if degenerate {
                degenerate_blocks.push(b);
            }
            v_invs.push(vi);
        }
        let s = self.reduce(&v_invs);
        let rank_diag =
            if compute_rank { normalized_rank_with(&s, &self.symbolic, RANK_TOLERANCE) } else { None };
        let cov = SparseCov::with_symbolic(&s, &self.symbolic)?.with_landmarks(self.part.n_b);
        Some(SchurCov {
            part: self.part.clone(),
            sigma_aa: Mat::zeros(0),
            v_invs,
            w_blocks: self.blocks.iter().map(|b| b.w.clone()).collect(),
            degenerate_blocks,
            ridge: cov.ridge,
            rank_diag,
            sparse: Some(cov),
        })
    }
}
