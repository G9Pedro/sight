//! Left-looking supernodal LDLᵀ factorization and triangular solves.

use super::matrix::SparseSym;
use super::symbolic::{Supernode, Symbolic, NONE};
use crate::linalg::dot_slice;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

/// How the factorization treats each pivot.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Pivots {
    /// Fail on the first pivot that is not positive.
    Positive,
    /// Accept either sign, for counting negative eigenvalues. Fails when a
    /// pivot is too small to trust or entries grow past `limit`.
    Signed { floor: f64, limit: f64 },
    /// Remove columns whose pivot is at most `floor`, giving a
    /// generalized inverse over the remaining columns.
    Drop { floor: f64 },
}

/// LDLᵀ factor of a permuted symmetric matrix.
#[derive(Clone)]
pub struct Factor {
    pub(crate) sym: Arc<Symbolic>,
    /// Panels holding unit-lower L; the diagonal and above are unused.
    pub(crate) l: Vec<f64>,
    /// Reciprocal pivots in permuted order; zero for a dropped column.
    pub(crate) inv_d: Vec<f64>,
    pub(crate) negative: usize,
    pub(crate) dropped: usize,
}

impl std::fmt::Debug for Factor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Factor(n={}, stored={})", self.sym.n, self.sym.size)
    }
}

/// out[c][r] = sum_k a[k][r] * b[c][k] for r >= c (lower part), over
/// `depth` source columns of length `rows`. `b` is `cols` × `depth`,
/// stored per target column.
fn product(a: &[f64], rows: usize, depth: usize, b: &[f64], cols: usize, out: &mut [f64]) {
    out[..rows * cols].fill(0.0);
    let mut c = 0;
    while c + 4 <= cols {
        let r0 = c;
        let (b0, rest) = b[c * depth..].split_at(depth);
        let (b1, rest) = rest.split_at(depth);
        let (b2, rest) = rest.split_at(depth);
        let b3 = &rest[..depth];
        let (o0, rest) = out[c * rows..(c + 4) * rows].split_at_mut(rows);
        let (o1, rest) = rest.split_at_mut(rows);
        let (o2, o3) = rest.split_at_mut(rows);
        let (o0, o1, o2, o3) = (&mut o0[r0..], &mut o1[r0..], &mut o2[r0..], &mut o3[r0..]);
        let len = rows - r0;
        let mut k = 0;
        while k + 2 <= depth {
            let x = &a[k * rows + r0..(k + 1) * rows];
            let y = &a[(k + 1) * rows + r0..(k + 2) * rows];
            let (p0, p1, p2, p3) = (b0[k], b1[k], b2[k], b3[k]);
            let (q0, q1, q2, q3) = (b0[k + 1], b1[k + 1], b2[k + 1], b3[k + 1]);
            for r in 0..len {
                let (xr, yr) = (x[r], y[r]);
                o0[r] += xr * p0 + yr * q0;
                o1[r] += xr * p1 + yr * q1;
                o2[r] += xr * p2 + yr * q2;
                o3[r] += xr * p3 + yr * q3;
            }
            k += 2;
        }
        if k < depth {
            let x = &a[k * rows + r0..(k + 1) * rows];
            axpy(o0, x, b0[k]);
            axpy(o1, x, b1[k]);
            axpy(o2, x, b2[k]);
            axpy(o3, x, b3[k]);
        }
        c += 4;
    }
    while c < cols {
        let o = &mut out[c * rows + c..(c + 1) * rows];
        for k in 0..depth {
            axpy(o, &a[k * rows + c..(k + 1) * rows], b[c * depth + k]);
        }
        c += 1;
    }
}

#[inline]
pub(crate) fn axpy(y: &mut [f64], x: &[f64], a: f64) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

#[derive(Default)]
struct Scratch {
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    map: Vec<usize>,
}

fn grow(v: &mut Vec<f64>, len: usize) -> &mut [f64] {
    if v.len() < len {
        v.resize(len, 0.0);
    }
    &mut v[..len]
}

impl Factor {
    /// Factor a positive definite matrix. `None` when it is not.
    pub fn new(a: &SparseSym) -> Option<Factor> {
        Self::with_symbolic(Arc::new(Symbolic::new(a)), a)
    }

    /// Factor with an earlier analysis, redone if the pattern changed.
    pub fn with_symbolic(sym: Arc<Symbolic>, a: &SparseSym) -> Option<Factor> {
        let sym = if sym.fits(a) { sym } else { Arc::new(Symbolic::new(a)) };
        Self::build(sym, a, 0.0, Pivots::Positive)
    }

    /// Factor A + shift I.
    pub(crate) fn build(sym: Arc<Symbolic>, a: &SparseSym, shift: f64, mode: Pivots) -> Option<Factor> {
        let n = sym.n;
        let mut l = vec![0.0; sym.size];
        for (&t, &v) in sym.target.iter().zip(a.values()) {
            l[t] = v;
        }
        let mut d = vec![0.0; n];
        let mut f = Counts::default();
        let count = sym.nodes.len();
        // Descendants waiting to update each supernode: (node, first row).
        let mut pending: Vec<Vec<(usize, usize)>> = vec![vec![]; count];
        let mut local = vec![0usize; n];
        let mut scratch = Scratch::default();

        for s in 0..count {
            let node = &sym.nodes[s];
            let (done, rest) = l.split_at_mut(node.offset);
            let panel = &mut rest[..node.len()];
            let h = node.height();
            for c in 0..node.width {
                panel[c * h + c] += shift;
                local[node.start + c] = c;
            }
            for (r, &i) in node.below.iter().enumerate() {
                local[i] = node.width + r;
            }
            let list = std::mem::take(&mut pending[s]);
            for (child, first) in list {
                let src = &sym.nodes[child];
                let next = update(
                    src,
                    &done[src.offset..src.offset + src.len()],
                    &d,
                    first,
                    node,
                    panel,
                    &local,
                    &mut scratch,
                );
                if next < src.below.len() {
                    pending[sym.node_of[src.below[next]]].push((child, next));
                }
            }
            factor_panel(node, panel, &mut d[node.start..node.end()], mode, &mut f)?;
            if node.parent != NONE {
                pending[node.parent].push((s, 0));
            }
        }
        let inv_d = d.iter().map(|&v| if v == 0.0 { 0.0 } else { 1.0 / v }).collect();
        Some(Factor { sym, l, inv_d, negative: f.negative, dropped: f.dropped })
    }

    pub fn dim(&self) -> usize {
        self.sym.n
    }

    pub fn symbolic(&self) -> &Arc<Symbolic> {
        &self.sym
    }

    pub(crate) fn panel(&self, s: usize) -> &[f64] {
        let node = &self.sym.nodes[s];
        &self.l[node.offset..node.offset + node.len()]
    }

    /// Solve A x = b.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let mut x: Vec<f64> = self.sym.perm.iter().map(|&i| b[i]).collect();
        self.solve_permuted(&mut x);
        let mut out = vec![0.0; x.len()];
        for (k, &i) in self.sym.perm.iter().enumerate() {
            out[i] = x[k];
        }
        out
    }

    pub(crate) fn solve_permuted(&self, x: &mut [f64]) {
        for s in 0..self.sym.nodes.len() {
            self.forward(s, x);
        }
        for (v, &r) in x.iter_mut().zip(&self.inv_d) {
            *v *= r;
        }
        for s in (0..self.sym.nodes.len()).rev() {
            self.backward(s, x);
        }
    }

    fn forward(&self, s: usize, x: &mut [f64]) {
        let node = &self.sym.nodes[s];
        let (h, w) = (node.height(), node.width);
        let panel = self.panel(s);
        for c in 0..w {
            let xc = x[node.start + c];
            if xc == 0.0 {
                continue;
            }
            let col = &panel[c * h..(c + 1) * h];
            axpy(&mut x[node.start + c + 1..node.end()], &col[c + 1..w], -xc);
            for (&i, &v) in node.below.iter().zip(&col[w..]) {
                x[i] -= v * xc;
            }
        }
    }

    fn backward(&self, s: usize, x: &mut [f64]) {
        let node = &self.sym.nodes[s];
        let (h, w) = (node.height(), node.width);
        let panel = self.panel(s);
        for c in (0..w).rev() {
            let col = &panel[c * h..(c + 1) * h];
            let mut acc = dot_slice(&col[c + 1..w], &x[node.start + c + 1..node.end()]);
            for (&i, &v) in node.below.iter().zip(&col[w..]) {
                acc += v * x[i];
            }
            x[node.start + c] -= acc;
        }
    }

    /// Gᵀ A⁻¹ G for K sparse gradients over shared columns, visiting only
    /// the elimination paths above them. `work` must hold `K * dim()` zeros
    /// and is left zeroed. Also returns the number of entries visited.
    pub(crate) fn gram_sparse<const K: usize>(
        &self,
        g: &[(usize, [f64; K])],
        work: &mut [f64],
    ) -> ([[f64; K]; K], usize) {
        let sym = &*self.sym;
        let n = sym.n;
        let mut heap = BinaryHeap::with_capacity(g.len());
        for &(i, v) in g {
            let k = sym.inv[i];
            for (q, x) in v.into_iter().enumerate() {
                work[q * n + k] += x;
            }
            heap.push(Reverse(sym.node_of[k]));
        }
        let (mut total, mut visited) = ([[0.0; K]; K], 0);
        while let Some(Reverse(s)) = heap.pop() {
            while heap.peek() == Some(&Reverse(s)) {
                heap.pop();
            }
            let node = &sym.nodes[s];
            for q in 0..K {
                self.forward(s, &mut work[q * n..(q + 1) * n]);
            }
            visited += K * node.len();
            for k in node.start..node.end() {
                let x: [f64; K] = std::array::from_fn(|q| std::mem::take(&mut work[q * n + k]));
                for p in 0..K {
                    let scaled = x[p] * self.inv_d[k];
                    for q in 0..K {
                        total[p][q] += scaled * x[q];
                    }
                }
            }
            if node.parent != NONE {
                heap.push(Reverse(node.parent));
            }
        }
        (total, visited)
    }

    /// gᵀ A⁻¹ g.
    pub fn quad(&self, g: &[f64]) -> f64 {
        let mut x: Vec<f64> = self.sym.perm.iter().map(|&i| g[i]).collect();
        for s in 0..self.sym.nodes.len() {
            self.forward(s, &mut x);
        }
        x.iter().zip(&self.inv_d).map(|(v, r)| v * v * r).sum()
    }
}

#[derive(Default)]
struct Counts {
    negative: usize,
    dropped: usize,
}

/// Subtract the contribution of descendant `src` from `panel`. Returns the
/// first row of `src.below` past this supernode.
#[allow(clippy::too_many_arguments)]
fn update(
    src: &Supernode,
    from: &[f64],
    d: &[f64],
    first: usize,
    node: &Supernode,
    panel: &mut [f64],
    local: &[usize],
    scratch: &mut Scratch,
) -> usize {
    let tail = &src.below[first..];
    let cols = tail.partition_point(|&i| i < node.end());
    let rows = tail.len();
    let depth = src.width;
    let sh = src.height();
    let a = grow(&mut scratch.a, rows * depth);
    for k in 0..depth {
        let at = k * sh + src.width + first;
        a[k * rows..(k + 1) * rows].copy_from_slice(&from[at..at + rows]);
    }
    let b = grow(&mut scratch.b, cols * depth);
    for c in 0..cols {
        for k in 0..depth {
            b[c * depth + k] = a[k * rows + c] * d[src.start + k];
        }
    }
    let out = grow(&mut scratch.c, rows * cols);
    product(a, rows, depth, b, cols, out);
    scratch.map.clear();
    scratch.map.extend(tail.iter().map(|&i| local[i]));
    let h = node.height();
    let contiguous = scratch.map[rows - 1] - scratch.map[0] == rows - 1;
    for c in 0..cols {
        let col = &mut panel[scratch.map[c] * h..(scratch.map[c] + 1) * h];
        let o = &out[c * rows + c..(c + 1) * rows];
        if contiguous {
            let r0 = scratch.map[c];
            axpy(&mut col[r0..r0 + o.len()], o, -1.0);
        } else {
            for (&r, &v) in scratch.map[c..].iter().zip(o) {
                col[r] -= v;
            }
        }
    }
    first + cols
}

fn factor_panel(
    node: &Supernode,
    panel: &mut [f64],
    d: &mut [f64],
    mode: Pivots,
    f: &mut Counts,
) -> Option<()> {
    let (h, w) = (node.height(), node.width);
    for c in 0..w {
        let (head, tail) = panel.split_at_mut((c + 1) * h);
        let col = &mut head[c * h..];
        let mut pivot = col[c];
        if !pivot.is_finite() {
            return None;
        }
        match mode {
            Pivots::Positive => {
                if pivot <= 0.0 {
                    return None;
                }
            }
            Pivots::Signed { floor, limit } => {
                if pivot.abs() <= floor || pivot.abs() > limit {
                    return None;
                }
                if pivot < 0.0 {
                    f.negative += 1;
                }
            }
            Pivots::Drop { floor } => {
                if pivot <= floor {
                    f.dropped += 1;
                    pivot = 0.0;
                    col[c..].fill(0.0);
                }
            }
        }
        d[c] = pivot;
        col[..=c].fill(0.0);
        if pivot == 0.0 {
            continue;
        }
        let inv = 1.0 / pivot;
        let below = &mut col[c + 1..];
        // Scale in place after using the unscaled column for the update.
        let mut t = c + 1;
        let mut chunks = tail.chunks_exact_mut(h);
        while t < w {
            let Some(target) = chunks.next() else { break };
            let factor = -below[t - c - 1] * inv;
            if factor != 0.0 {
                axpy(&mut target[t..], &below[t - c - 1..], factor);
            }
            t += 1;
        }
        for v in below.iter_mut() {
            *v *= inv;
        }
    }
    Some(())
}
