//! Takahashi selected inversion: every entry of A⁻¹ inside the pattern of L,
//! at about the cost of one more factorization.

use super::factor::{axpy, Factor};
use super::symbolic::{Symbolic, NONE};
use crate::linalg::dot_slice;
use std::sync::Arc;

#[derive(Clone)]
pub struct SelectedInverse {
    sym: Arc<Symbolic>,
    z: Vec<f64>,
}

impl std::fmt::Debug for SelectedInverse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SelectedInverse(n={})", self.sym.n)
    }
}

impl Factor {
    pub fn selected_inverse(&self) -> SelectedInverse {
        let sym = &*self.sym;
        let mut z = vec![0.0; sym.size];
        let mut local = vec![NONE; sym.n];
        let mut block = vec![];
        let mut tmp = vec![];
        for s in (0..sym.nodes.len()).rev() {
            let node = &sym.nodes[s];
            let (w, h, m) = (node.width, node.height(), node.below.len());
            let l = self.panel(s);
            let (head, tail) = z.split_at_mut(node.offset + node.len());
            let out = &mut head[node.offset..];

            // Z22 over the rows below, both triangles.
            block.clear();
            block.resize(m * m, 0.0);
            for (r, &i) in node.below.iter().enumerate() {
                local[i] = r;
            }
            let mut c = 0;
            while c < m {
                let up = &sym.nodes[sym.node_of[node.below[c]]];
                let uh = up.height();
                let base = up.offset - (node.offset + node.len());
                let stop = c + node.below[c..].partition_point(|&i| i < up.end());
                for cc in c..stop {
                    let uc = node.below[cc] - up.start;
                    let col = &tail[base + uc * uh..base + (uc + 1) * uh];
                    for r in uc..up.width {
                        let rr = local[up.start + r];
                        if rr != NONE {
                            block[cc * m + rr] = col[r];
                            block[rr * m + cc] = col[r];
                        }
                    }
                    for (&i, &v) in up.below.iter().zip(&col[up.width..]) {
                        let rr = local[i];
                        if rr != NONE {
                            block[cc * m + rr] = v;
                            block[rr * m + cc] = v;
                        }
                    }
                }
                c = stop;
            }
            for &i in &node.below {
                local[i] = NONE;
            }

            // T = -Z22 L21 and G = D⁻¹ + L21ᵀ Z22 L21.
            tmp.clear();
            tmp.resize(w * w, 0.0);
            for c in 0..w {
                let lc = &l[c * h + w..(c + 1) * h];
                let zc = &mut out[c * h + w..(c + 1) * h];
                for (r, &v) in lc.iter().enumerate() {
                    if v != 0.0 {
                        axpy(zc, &block[r * m..(r + 1) * m], -v);
                    }
                }
                for r in c..w {
                    let v = -dot_slice(&l[r * h + w..(r + 1) * h], zc);
                    tmp[c * w + r] = v;
                    tmp[r * w + c] = v;
                }
                tmp[c * w + c] += self.inv_d[node.start + c];
            }
            // Z21 = T L11⁻¹: (Z21 L11)[:, c] = T[:, c].
            for c in (0..w).rev() {
                let (head, tail) = out.split_at_mut((c + 1) * h);
                let zc = &mut head[c * h + w..];
                for r in c + 1..w {
                    let v = l[c * h + r];
                    if v != 0.0 {
                        let at = (r - c - 1) * h + w;
                        axpy(zc, &tail[at..at + m], -v);
                    }
                }
            }
            // Z11 = L11⁻ᵀ G L11⁻¹, one transposed triangular solve per side.
            solve_transposed(l, h, w, &mut tmp);
            for c in 0..w {
                for r in c + 1..w {
                    tmp.swap(c * w + r, r * w + c);
                }
            }
            solve_transposed(l, h, w, &mut tmp);
            for c in 0..w {
                out[c * h + c..c * h + w].copy_from_slice(&tmp[c * w + c..(c + 1) * w]);
            }
        }
        SelectedInverse { sym: self.sym.clone(), z }
    }
}

/// Overwrite each column x of `x` with L11⁻ᵀ x.
fn solve_transposed(l: &[f64], h: usize, w: usize, x: &mut [f64]) {
    for col in x.chunks_exact_mut(w) {
        for c in (0..w).rev() {
            col[c] -= dot_slice(&l[c * h + c + 1..c * h + w], &col[c + 1..]);
        }
    }
}

impl SelectedInverse {
    /// Entry (i, j) of the inverse when the factor pattern holds it.
    pub fn get(&self, i: usize, j: usize) -> Option<f64> {
        let (a, b) = (*self.sym.inv.get(i)?, *self.sym.inv.get(j)?);
        let (lo, hi) = (a.min(b), a.max(b));
        let node = &self.sym.nodes[self.sym.node_of[lo]];
        node.row(hi).map(|r| self.z[node.offset + (lo - node.start) * node.height() + r])
    }

    /// Variance of parameter `i`.
    pub fn diag(&self, i: usize) -> f64 {
        self.get(i, i).unwrap_or(f64::NAN)
    }

    pub fn diagonal(&self) -> Vec<f64> {
        (0..self.sym.n).map(|i| self.diag(i)).collect()
    }

    /// gᵀ A⁻¹ g when every pair of entries lies in the pattern.
    pub(crate) fn quad_sparse(&self, g: &[(usize, f64)]) -> Option<f64> {
        if let [(i, v)] = g {
            return Some(v * v * self.diag(*i));
        }
        let mut order: Vec<(usize, f64)> = g.iter().map(|&(i, v)| (self.sym.inv[i], v)).collect();
        order.sort_unstable_by_key(|e| e.0);
        let mut total = 0.0;
        for (x, &(lo, a)) in order.iter().enumerate() {
            let node = &self.sym.nodes[self.sym.node_of[lo]];
            let (h, c) = (node.height(), lo - node.start);
            let col = &self.z[node.offset + c * h..node.offset + (c + 1) * h];
            let mut sum = 0.0;
            let mut r = 0;
            for &(hi, b) in &order[x + 1..] {
                let z = if hi < node.end() {
                    col[hi - node.start]
                } else {
                    while r < node.below.len() && node.below[r] < hi {
                        r += 1;
                    }
                    if node.below.get(r) != Some(&hi) {
                        return None;
                    }
                    col[node.width + r]
                };
                sum += z * b;
            }
            total += a * (col[c] * a + 2.0 * sum);
        }
        Some(total)
    }
}

impl SelectedInverse {
    /// Σ W over the columns of W, when the pattern covers every pair.
    pub(crate) fn cross(&self, w: &[(usize, [f64; 3])]) -> Option<Vec<[f64; 3]>> {
        let mut order: Vec<(usize, usize)> =
            w.iter().enumerate().map(|(x, e)| (self.sym.inv[e.0], x)).collect();
        order.sort_unstable();
        let mut out = vec![[0.0; 3]; w.len()];
        for (x, &(lo, a)) in order.iter().enumerate() {
            let node = &self.sym.nodes[self.sym.node_of[lo]];
            let (h, c) = (node.height(), lo - node.start);
            let col = &self.z[node.offset + c * h..node.offset + (c + 1) * h];
            let wa = w[a].1;
            for k in 0..3 {
                out[a][k] += col[c] * wa[k];
            }
            let mut r = 0;
            for &(hi, b) in &order[x + 1..] {
                let z = if hi < node.end() {
                    col[hi - node.start]
                } else {
                    while r < node.below.len() && node.below[r] < hi {
                        r += 1;
                    }
                    if node.below.get(r) != Some(&hi) {
                        return None;
                    }
                    col[node.width + r]
                };
                for k in 0..3 {
                    out[a][k] += z * w[b].1[k];
                    out[b][k] += z * wa[k];
                }
            }
        }
        Some(out)
    }
}
