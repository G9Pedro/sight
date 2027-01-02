//! Compressed symmetric storage and assembly of normal equations.

use crate::linalg::{Mat, SparseRow};

/// Symmetric matrix holding its lower triangle by column. Every column
/// starts with its diagonal entry, even when that entry is zero, and the
/// remaining rows ascend.
#[derive(Clone, Debug)]
pub struct SparseSym {
    n: usize,
    ptr: Vec<usize>,
    idx: Vec<usize>,
    val: Vec<f64>,
}

/// Whether a row contributes to the normal equations. Matches the dense
/// assembly in `SchurSystem::assemble`.
pub(crate) fn active(row: &SparseRow) -> bool {
    let w2 = row.weight * row.weight;
    w2 > 0.0 && w2.is_finite() && row.res.is_finite()
}

/// Exact zeros stay so that the pattern holds across iterations.
pub(crate) fn usable(value: f64) -> bool {
    value.is_finite()
}

/// Sort one term's columns and merge repeats.
pub(crate) fn canonicalize<T: Copy>(term: &mut Vec<(usize, T)>, merge: impl Fn(&mut T, T)) {
    if term.windows(2).all(|w| w[0].0 < w[1].0) {
        return;
    }
    term.sort_by_key(|e| e.0);
    term.dedup_by(|later, kept| {
        if later.0 == kept.0 {
            merge(&mut kept.1, later.1);
            true
        } else {
            false
        }
    });
}

/// Flat list of outer-product terms. Each term touches ascending, distinct
/// columns and adds `left[a] · right[b]` at every pair of them.
#[derive(Clone, Debug)]
pub(crate) struct Terms<const R: usize> {
    start: Vec<usize>,
    cols: Vec<usize>,
    left: Vec<[f64; R]>,
    right: Vec<[f64; R]>,
    incidence: Option<Incidence>,
}

type Incidence = (Vec<usize>, Vec<(usize, usize)>);

impl<const R: usize> Terms<R> {
    pub fn with_capacity(terms: usize, entries: usize) -> Self {
        let mut start = Vec::with_capacity(terms + 1);
        start.push(0);
        Terms {
            start,
            cols: Vec::with_capacity(entries),
            left: Vec::with_capacity(entries),
            right: Vec::with_capacity(entries),
            incidence: None,
        }
    }

    pub fn push(&mut self, entries: impl IntoIterator<Item = (usize, [f64; R], [f64; R])>) {
        let before = self.cols.len();
        for (c, l, r) in entries {
            self.cols.push(c);
            self.left.push(l);
            self.right.push(r);
        }
        if self.cols.len() > before {
            self.start.push(self.cols.len());
        }
        self.incidence = None;
    }

    pub fn set_values(&mut self, term: usize, values: impl IntoIterator<Item = ([f64; R], [f64; R])>) {
        for (k, (l, r)) in (self.start[term]..self.start[term + 1]).zip(values) {
            self.left[k] = l;
            self.right[k] = r;
        }
    }

    /// Index the entries by column once, before repeated assembly.
    pub fn index(&mut self, n: usize) {
        let mut ptr = vec![0usize; n + 1];
        for &c in &self.cols {
            ptr[c + 1] += 1;
        }
        for j in 0..n {
            ptr[j + 1] += ptr[j];
        }
        let mut next = ptr[..n].to_vec();
        let mut list = vec![(0, 0); self.cols.len()];
        for w in self.start.windows(2) {
            for (k, &c) in self.cols.iter().enumerate().take(w[1]).skip(w[0]) {
                list[next[c]] = (k, w[1]);
                next[c] += 1;
            }
        }
        self.incidence = Some((ptr, list));
    }
}

#[inline]
fn inner<const R: usize>(a: &[f64; R], b: &[f64; R]) -> f64 {
    let mut s = 0.0;
    for k in 0..R {
        s += a[k] * b[k];
    }
    s
}

/// Type-erased view so that term lists of different rank share one sweep.
pub(crate) trait TermSource {
    fn touching(&self, j: usize) -> &[(usize, usize)];
    fn columns(&self, from: usize, to: usize) -> &[usize];
    fn scatter(&self, from: usize, to: usize, acc: &mut [f64]);
}

impl<const R: usize> TermSource for Terms<R> {
    fn touching(&self, j: usize) -> &[(usize, usize)] {
        match &self.incidence {
            Some((ptr, list)) => &list[ptr[j]..ptr[j + 1]],
            None => &[],
        }
    }
    fn columns(&self, from: usize, to: usize) -> &[usize] {
        &self.cols[from..to]
    }
    fn scatter(&self, from: usize, to: usize, acc: &mut [f64]) {
        let l = self.left[from];
        for (&c, r) in self.cols[from..to].iter().zip(&self.right[from..to]) {
            acc[c] += inner(&l, r);
        }
    }
}

/// Column-by-column accumulation of indexed term lists into one matrix.
pub(crate) struct Assembler;

impl Assembler {
    /// Sum every source. `pattern` is reused when it covers all entries.
    pub fn assemble(n: usize, sources: &[&dyn TermSource], pattern: Option<&SparseSym>) -> SparseSym {
        if let Some(p) = pattern.filter(|p| p.n == n) {
            let mut a = SparseSym { n, ptr: p.ptr.clone(), idx: p.idx.clone(), val: vec![0.0; p.val.len()] };
            if Self::sweep(&mut a, sources, true) {
                return a;
            }
        }
        let mut a = SparseSym { n, ptr: Vec::with_capacity(n + 1), idx: vec![], val: vec![] };
        a.ptr.push(0);
        let mut acc = vec![0.0; n];
        let mut mark = vec![usize::MAX; n];
        let mut touched = vec![];
        for j in 0..n {
            touched.clear();
            mark[j] = j;
            touched.push(j);
            for source in sources {
                for &(from, to) in source.touching(j) {
                    for &i in source.columns(from, to) {
                        if mark[i] != j {
                            mark[i] = j;
                            touched.push(i);
                        }
                    }
                    source.scatter(from, to, &mut acc);
                }
            }
            touched.sort_unstable();
            for &i in &touched {
                a.idx.push(i);
                a.val.push(std::mem::take(&mut acc[i]));
            }
            a.ptr.push(a.idx.len());
        }
        a
    }

    /// Add every source into a matrix whose pattern covers them.
    pub fn add_into(target: &mut SparseSym, sources: &[&dyn TermSource]) {
        Self::sweep(target, sources, false);
    }

    fn sweep(a: &mut SparseSym, sources: &[&dyn TermSource], check: bool) -> bool {
        let n = a.n;
        let mut acc = vec![0.0; n];
        let mut mark = if check { vec![usize::MAX; n] } else { vec![] };
        for j in 0..n {
            let range = a.ptr[j]..a.ptr[j + 1];
            if check {
                for &i in &a.idx[range.clone()] {
                    mark[i] = j;
                }
            }
            for source in sources {
                for &(from, to) in source.touching(j) {
                    if check && source.columns(from, to).iter().any(|&i| mark[i] != j) {
                        return false;
                    }
                    source.scatter(from, to, &mut acc);
                }
            }
            for k in range {
                a.val[k] += std::mem::take(&mut acc[a.idx[k]]);
            }
        }
        true
    }
}

impl SparseSym {
    pub fn zeros(n: usize) -> SparseSym {
        SparseSym { n, ptr: (0..=n).collect(), idx: (0..n).collect(), val: vec![0.0; n] }
    }

    /// Weighted normal matrix JᵀJ and gradient Jᵀr. Repeated columns in a
    /// row are summed; rows with no weight or a non-finite residual and
    /// non-finite entries are ignored. Entries outside `0..n` are ignored.
    pub fn normal(n: usize, rows: &[SparseRow]) -> (SparseSym, Vec<f64>) {
        Self::normal_with(n, rows, None)
    }

    /// Like `normal`, reusing the pattern of an earlier matrix when it fits.
    pub fn normal_with(n: usize, rows: &[SparseRow], pattern: Option<&SparseSym>) -> (SparseSym, Vec<f64>) {
        let mut terms = Terms::<1>::with_capacity(rows.len(), rows.iter().map(|r| r.entries.len()).sum());
        let mut g = vec![0.0; n];

        let mut buf = vec![];
        for row in rows.iter().filter(|r| active(r)) {
            buf.clear();
            buf.extend(row.entries.iter().copied().filter(|&(k, v)| k < n && usable(v)));
            canonicalize(&mut buf, |a, b| *a += b);
            let w = row.weight;
            for (k, v) in &mut buf {
                *v *= w;
                g[*k] += *v * w * row.res;
            }
            terms.push(buf.iter().map(|&(k, v)| (k, [v], [v])));
        }
        terms.index(n);
        (Assembler::assemble(n, &[&terms], pattern), g)
    }

    /// Lower triangle of a dense matrix, dropping exact zeros.
    pub fn from_dense(m: &Mat) -> SparseSym {
        let n = m.n;
        let mut ptr = Vec::with_capacity(n + 1);
        let (mut idx, mut val) = (vec![], vec![]);
        ptr.push(0);
        for j in 0..n {
            idx.push(j);
            val.push(m.at(j, j));
            for i in j + 1..n {
                let v = m.at(i, j);
                if v != 0.0 {
                    idx.push(i);
                    val.push(v);
                }
            }
            ptr.push(idx.len());
        }
        SparseSym { n, ptr, idx, val }
    }

    /// Matrix from (row, column, value) triplets of either triangle.
    /// Repeats of the same unordered pair are summed.
    pub fn from_triplets(n: usize, triplets: &[(usize, usize, f64)]) -> SparseSym {
        let mut list: Vec<(usize, usize, f64)> = triplets
            .iter()
            .filter(|t| t.0 < n && t.1 < n)
            .map(|&(i, j, v)| (i.min(j), i.max(j), v))
            .chain((0..n).map(|j| (j, j, 0.0)))
            .collect();
        list.sort_by_key(|t| (t.0, t.1));
        let mut out = SparseSym { n, ptr: vec![0; n + 1], idx: vec![], val: vec![] };
        let mut last = (usize::MAX, usize::MAX);
        for (j, i, v) in list {
            if (j, i) == last {
                if let Some(x) = out.val.last_mut() {
                    *x += v;
                }
            } else {
                out.idx.push(i);
                out.val.push(v);
                out.ptr[j + 1] += 1;
                last = (j, i);
            }
        }
        for j in 0..n {
            out.ptr[j + 1] += out.ptr[j];
        }
        out
    }

    pub fn dim(&self) -> usize {
        self.n
    }

    /// Stored entries of the lower triangle, diagonal included.
    pub fn nnz(&self) -> usize {
        self.val.len()
    }

    pub fn diag(&self, j: usize) -> f64 {
        self.val[self.ptr[j]]
    }

    pub fn diagonal(&self) -> Vec<f64> {
        (0..self.n).map(|j| self.diag(j)).collect()
    }

    /// Add `v` to diagonal entry `j`, for damping or a prior.
    pub fn add_diag(&mut self, j: usize, v: f64) {
        self.val[self.ptr[j]] += v;
    }

    pub(crate) fn column(&self, j: usize) -> (&[usize], &[f64]) {
        let r = self.ptr[j]..self.ptr[j + 1];
        (&self.idx[r.clone()], &self.val[r])
    }

    pub(crate) fn same_pattern(&self, other: &SparseSym) -> bool {
        self.n == other.n && self.ptr == other.ptr && self.idx == other.idx
    }

    pub(crate) fn values(&self) -> &[f64] {
        &self.val
    }

    pub(crate) fn values_mut(&mut self) -> &mut [f64] {
        &mut self.val
    }

    pub fn is_finite(&self) -> bool {
        self.val.iter().all(|v| v.is_finite())
    }

    /// out = A x
    pub fn mul_into(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for j in 0..self.n {
            let (idx, val) = self.column(j);
            let xj = x[j];
            let mut s = val[0] * xj;
            for (&i, &v) in idx[1..].iter().zip(&val[1..]) {
                out[i] += v * xj;
                s += v * x[i];
            }
            out[j] += s;
        }
    }

    pub fn mul(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n];
        self.mul_into(x, &mut out);
        out
    }

    /// S A S + shift I over the same pattern.
    pub fn scaled(&self, scale: &[f64], shift: f64) -> SparseSym {
        let mut out = self.clone();
        for j in 0..self.n {
            let sj = scale[j];
            let r = self.ptr[j]..self.ptr[j + 1];
            for k in r.clone() {
                out.val[k] *= sj * scale[self.idx[k]];
            }
            out.val[r.start] += shift;
        }
        out
    }

    /// Principal submatrix over ascending indices `keep`.
    pub(crate) fn subset(&self, keep: &[usize]) -> SparseSym {
        let mut to = vec![usize::MAX; self.n];
        for (k, &i) in keep.iter().enumerate() {
            to[i] = k;
        }
        let mut out = SparseSym { n: keep.len(), ptr: vec![0], idx: vec![], val: vec![] };
        for &j in keep {
            let (idx, val) = self.column(j);
            for (&i, &v) in idx.iter().zip(val) {
                if to[i] != usize::MAX {
                    out.idx.push(to[i]);
                    out.val.push(v);
                }
            }
            out.ptr.push(out.idx.len());
        }
        out
    }

    pub fn to_dense(&self) -> Mat {
        let mut m = Mat::zeros(self.n);
        for j in 0..self.n {
            let (idx, val) = self.column(j);
            for (&i, &v) in idx.iter().zip(val) {
                m.set(i, j, v);
                m.set(j, i, v);
            }
        }
        m
    }
}
