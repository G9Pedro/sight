//! Elimination tree, postorder and supernode layout of a permuted factor.

use super::matrix::SparseSym;
use super::order::minimum_degree;

pub(crate) const NONE: usize = usize::MAX;
/// Widest panel. Bounds the dense update buffer and keeps panels in cache.
const MAX_WIDTH: usize = 48;

#[derive(Clone, Debug)]
pub(crate) struct Supernode {
    /// First permuted column.
    pub start: usize,
    pub width: usize,
    /// Permuted rows below the diagonal block, ascending.
    pub below: Vec<usize>,
    /// Offset of the column-major panel, `height() * width` values.
    pub offset: usize,
    pub parent: usize,
}

impl Supernode {
    pub fn height(&self) -> usize {
        self.width + self.below.len()
    }
    pub fn end(&self) -> usize {
        self.start + self.width
    }
    pub fn len(&self) -> usize {
        self.height() * self.width
    }
    /// Panel row of permuted row `i`, when the panel holds it.
    pub fn row(&self, i: usize) -> Option<usize> {
        if i < self.end() {
            i.checked_sub(self.start)
        } else {
            self.below.binary_search(&i).ok().map(|r| r + self.width)
        }
    }
}

/// Reusable analysis of a sparsity pattern.
#[derive(Clone, Debug)]
pub struct Symbolic {
    pub(crate) n: usize,
    pub(crate) perm: Vec<usize>,
    pub(crate) inv: Vec<usize>,
    pub(crate) nodes: Vec<Supernode>,
    pub(crate) node_of: Vec<usize>,
    pub(crate) size: usize,
    /// Pattern the analysis was built for, and where each entry lands.
    pub(crate) pattern: SparseSym,
    pub(crate) target: Vec<usize>,
}

/// Upper-triangle adjacency in permuted numbering: rows i < k per column k.
fn permuted_upper(a: &SparseSym, inv: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let n = a.dim();
    let mut ptr = vec![0usize; n + 1];
    let pairs = || {
        (0..n).flat_map(move |j| {
            a.column(j).0[1..].iter().map(move |&i| {
                let (x, y) = (inv[i], inv[j]);
                (x.min(y), x.max(y))
            })
        })
    };
    for (_, hi) in pairs() {
        ptr[hi + 1] += 1;
    }
    for k in 0..n {
        ptr[k + 1] += ptr[k];
    }
    let mut next = ptr[..n].to_vec();
    let mut idx = vec![0; ptr[n]];
    for (lo, hi) in pairs() {
        idx[next[hi]] = lo;
        next[hi] += 1;
    }
    (ptr, idx)
}

fn elimination_tree(n: usize, ptr: &[usize], idx: &[usize]) -> Vec<usize> {
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];
    for k in 0..n {
        for &i0 in &idx[ptr[k]..ptr[k + 1]] {
            let mut i = i0;
            while i != NONE && i < k {
                let next = ancestor[i];
                ancestor[i] = k;
                if next == NONE {
                    parent[i] = k;
                }
                i = next;
            }
        }
    }
    parent
}

fn postorder(parent: &[usize]) -> Vec<usize> {
    let n = parent.len();
    let mut head = vec![NONE; n];
    let mut next = vec![NONE; n];
    for k in (0..n).rev() {
        if parent[k] != NONE {
            next[k] = head[parent[k]];
            head[parent[k]] = k;
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut stack = vec![];
    for root in (0..n).filter(|&k| parent[k] == NONE) {
        stack.push(root);
        while let Some(&top) = stack.last() {
            let child = head[top];
            if child == NONE {
                stack.pop();
                out.push(top);
            } else {
                head[top] = next[child];
                stack.push(child);
            }
        }
    }
    out
}

/// Rows below the diagonal in each column of L.
fn column_patterns(n: usize, ptr: &[usize], idx: &[usize], parent: &[usize]) -> Vec<Vec<usize>> {
    let mut cols = vec![Vec::new(); n];
    let mut flag: Vec<usize> = vec![NONE; n];
    for k in 0..n {
        flag[k] = k;
        for &i0 in &idx[ptr[k]..ptr[k + 1]] {
            let mut i = i0;
            while flag[i] != k {
                flag[i] = k;
                cols[i].push(k);
                i = parent[i];
            }
        }
    }
    cols
}

/// Whether to fold a child panel into its parent despite explicit zeros.
fn worth_merging(child_w: usize, child_below: usize, parent_w: usize, parent_below: usize) -> bool {
    let width = child_w + parent_w;
    if width > MAX_WIDTH {
        return false;
    }
    let height = width + parent_below;
    let exact = child_w * (child_w + child_below) + parent_w * (parent_w + parent_below);
    let merged = width * height;
    let extra = merged.saturating_sub(exact);
    extra == 0 || width <= 4 || (width <= 16 && extra * 4 <= merged) || extra * 10 <= merged
}

impl Symbolic {
    /// Analyze with a fill-reducing order.
    pub fn new(a: &SparseSym) -> Symbolic {
        Self::with_order(a, &minimum_degree(a))
    }

    /// Analyze with a caller's elimination order. An order that is not a
    /// permutation of the columns falls back to the default.
    pub fn with_order(a: &SparseSym, order: &[usize]) -> Symbolic {
        let n = a.dim();
        let mut inv = vec![NONE; n];
        let valid = order.len() == n
            && order.iter().enumerate().all(|(k, &i)| i < n && std::mem::replace(&mut inv[i], k) == NONE);
        if !valid {
            return Self::new(a);
        }
        let (ptr, idx) = permuted_upper(a, &inv);
        let tree = elimination_tree(n, &ptr, &idx);
        let perm: Vec<usize> = postorder(&tree).into_iter().map(|k| order[k]).collect();
        for (k, &i) in perm.iter().enumerate() {
            inv[i] = k;
        }
        let (ptr, idx) = permuted_upper(a, &inv);
        let tree = elimination_tree(n, &ptr, &idx);
        let cols = column_patterns(n, &ptr, &idx, &tree);
        let nodes = supernodes(&cols, &tree);
        let mut node_of = vec![0; n];
        for (s, node) in nodes.iter().enumerate() {
            node_of[node.start..node.end()].fill(s);
        }
        let mut nodes = nodes;
        for node in &mut nodes {
            node.parent = node.below.first().map_or(NONE, |&i| node_of[i]);
        }
        let size = nodes.last().map_or(0, |s| s.offset + s.len());

        let mut target = Vec::with_capacity(a.nnz());
        for j in 0..n {
            for &i in a.column(j).0 {
                let (x, y) = (inv[i], inv[j]);
                let (lo, hi) = (x.min(y), x.max(y));
                let node = &nodes[node_of[lo]];
                let r = node.row(hi).unwrap_or(0);
                target.push(node.offset + (lo - node.start) * node.height() + r);
            }
        }
        let mut pattern = a.clone();
        pattern.values_mut().fill(0.0);
        Symbolic { n, perm, inv, nodes, node_of, size, pattern, target }
    }

    pub fn dim(&self) -> usize {
        self.n
    }

    /// Values stored by one factor.
    pub fn stored(&self) -> usize {
        self.size
    }

    /// Multiply-adds one numeric factorization performs.
    pub fn work(&self) -> f64 {
        self.nodes
            .iter()
            .map(|s| {
                let (w, m) = (s.width as f64, s.below.len() as f64);
                w * w * w / 6.0 + w * w * m / 2.0 + w * m * m / 2.0
            })
            .sum()
    }

    pub(crate) fn fits(&self, a: &SparseSym) -> bool {
        a.same_pattern(&self.pattern)
    }
}

fn supernodes(cols: &[Vec<usize>], tree: &[usize]) -> Vec<Supernode> {
    let n = cols.len();
    // Fundamental supernodes.
    let mut basic: Vec<(usize, usize)> = vec![];
    let mut k = 0;
    while k < n {
        let mut e = k + 1;
        while e < n && e - k < MAX_WIDTH && tree[e - 1] == e && cols[e - 1].len() == cols[e].len() + 1 {
            e += 1;
        }
        basic.push((k, e));
        k = e;
    }
    // Relaxed amalgamation, from the roots down so that a chain of small
    // children joins the panel it feeds.
    let mut merged: Vec<(usize, usize)> = vec![];
    for &(s, e) in basic.iter().rev() {
        if let Some(next) = merged.last_mut() {
            let child_below = &cols[e - 1];
            if child_below.first() == Some(&e)
                && worth_merging(e - s, child_below.len(), next.1 - next.0, cols[next.1 - 1].len())
            {
                next.0 = s;
                continue;
            }
        }
        merged.push((s, e));
    }
    merged.reverse();
    let mut offset = 0;
    merged
        .into_iter()
        .map(|(s, e)| {
            let node = Supernode { start: s, width: e - s, below: cols[e - 1].clone(), offset, parent: NONE };
            offset += node.len();
            node
        })
        .collect()
}
