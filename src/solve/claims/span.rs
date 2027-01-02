//! The part of a gradient that a set of linear constraints leaves free.
//! Constraints are rows over parameters. Latent parameters, such as the
//! origin of a bay, are eliminated first, so only what the rows imply about
//! the observed parameters counts.
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

pub(super) type Row = Vec<(usize, f64)>;

/// Rows left with less squared norm than this after latent elimination say nothing.
const DEPENDENT: f64 = 1e-10;
/// Ridge on the normal matrix of unit rows.
const RIDGE: f64 = 1e-8;
const PASSES: usize = 4;
/// Latent entries below this are rounding.
const LATENT_FLOOR: f64 = 1e-9;
/// Upper bound on elimination updates before the analysis gives up.
const BUDGET: usize = 200_000_000;

/// Merge repeated columns, drop zeros and sort by column.
pub(super) fn tidy(mut row: Row) -> Row {
    row.sort_unstable_by_key(|e| e.0);
    let mut out: Row = Vec::with_capacity(row.len());
    for (k, v) in row {
        match out.last_mut() {
            Some(last) if last.0 == k => last.1 += v,
            _ => out.push((k, v)),
        }
    }
    out.retain(|e| e.1 != 0.0);
    out
}

pub(super) fn dot(a: &[(usize, f64)], b: &[(usize, f64)]) -> f64 {
    let (mut i, mut j, mut s) = (0, 0, 0.0);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                s += a[i].1 * b[j].1;
                i += 1;
                j += 1;
            }
        }
    }
    s
}

pub(super) fn norm2(a: &[(usize, f64)]) -> f64 {
    a.iter().map(|e| e.1 * e.1).sum()
}

fn normalize(row: &mut [(usize, f64)]) {
    let n = norm2(row).sqrt();
    row.iter_mut().for_each(|e| e.1 /= n);
}

/// Cheap hash for column indices.
#[derive(Default)]
struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(b as usize);
        }
    }
    fn write_usize(&mut self, k: usize) {
        self.0 = (self.0 ^ k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(26);
    }
}

type Map<V> = HashMap<usize, V, BuildHasherDefault<Mix>>;

/// Symmetric sparse matrix under elimination.
struct Active {
    diag: Vec<f64>,
    off: Vec<Map<f64>>,
}

struct Pivot {
    node: usize,
    d: f64,
    below: Row,
}

impl Active {
    /// Sum of the outer products of `rows` over `n` columns.
    fn gram(n: usize, rows: &[Row], budget: &mut usize) -> Option<Self> {
        let mut m = Self { diag: vec![0.0; n], off: (0..n).map(|_| Map::default()).collect() };
        for row in rows {
            *budget = budget.checked_sub(row.len().saturating_mul(row.len()))?;
            for (a, &(i, u)) in row.iter().enumerate() {
                for &(j, v) in &row[a..] {
                    m.add(i, j, u * v);
                }
            }
        }
        Some(m)
    }

    fn add(&mut self, i: usize, j: usize, v: f64) {
        if i == j {
            self.diag[i] += v;
        } else {
            *self.off[i].entry(j).or_default() += v;
            *self.off[j].entry(i).or_default() += v;
        }
    }

    /// Factor the matrix, eliminating the nodes with fewest neighbors first.
    fn factor(mut self, nodes: &[usize], budget: &mut usize) -> Option<Vec<Pivot>> {
        let mut heap: BinaryHeap<Reverse<(usize, usize)>> =
            nodes.iter().map(|&i| Reverse((self.off[i].len(), i))).collect();
        let mut out = vec![];
        while let Some(Reverse((seen, i))) = heap.pop() {
            let degree = self.off[i].len();
            if degree > seen {
                heap.push(Reverse((degree, i)));
                continue;
            }
            let mut below: Row = std::mem::take(&mut self.off[i]).into_iter().collect();
            below.sort_unstable_by_key(|e| e.0);
            for &(j, _) in &below {
                self.off[j].remove(&i);
            }
            let d = self.diag[i];
            if !(d > 0.0 && d.is_finite()) {
                return None;
            }
            *budget = budget.checked_sub(degree * degree)?;
            for e in &mut below {
                e.1 /= d;
            }
            for (n, &(j, lj)) in below.iter().enumerate() {
                for &(k, lk) in &below[n..] {
                    self.add(j, k, -d * lj * lk);
                }
            }
            out.push(Pivot { node: i, d, below });
        }
        Some(out)
    }
}

/// Solve in place with a complete LDL factor.
fn solve(pivots: &[Pivot], x: &mut [f64]) {
    for p in pivots {
        let xi = x[p.node];
        for &(j, l) in &p.below {
            x[j] -= l * xi;
        }
    }
    for p in pivots.iter().rev() {
        let s: f64 = p.below.iter().map(|&(j, l)| l * x[j]).sum();
        x[p.node] = x[p.node] / p.d - s;
    }
}

/// Give each row unit norm over its observed columns, then each latent
/// column unit norm.
fn balance(rows: &mut [Row], seen: &[bool]) {
    let mut size = vec![0.0; seen.len()];
    for row in rows.iter_mut() {
        let own = row.iter().filter(|e| seen[e.0]).map(|e| e.1 * e.1).sum::<f64>().sqrt();
        let all = norm2(row).sqrt();
        let scale = if own > 1e-12 * all { own } else { all };
        for (i, v) in row.iter_mut() {
            *v /= scale;
            size[*i] += *v * *v;
        }
    }
    for (i, v) in rows.iter_mut().flatten() {
        if !seen[*i] {
            *v /= size[*i].sqrt();
        }
    }
}

/// `a - w * b` over sorted rows, without column `skip`.
fn subtract(a: &[(usize, f64)], b: &[(usize, f64)], w: f64, skip: usize) -> Row {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let ka = a.get(i).map_or(usize::MAX, |e| e.0);
        let kb = b.get(j).map_or(usize::MAX, |e| e.0);
        let k = ka.min(kb);
        let mut v = 0.0;
        if ka == k {
            v += a[i].1;
            i += 1;
        }
        if kb == k {
            v -= w * b[j].1;
            j += 1;
        }
        if k != skip && v != 0.0 {
            out.push((k, v));
        }
    }
    out
}

fn entry(row: &[(usize, f64)], k: usize) -> f64 {
    row.binary_search_by_key(&k, |e| e.0).map_or(0.0, |i| row[i].1)
}

/// Replace the rows by what they imply about observed columns alone. Working
/// on the rows keeps a group that shares one latent parameter sparse.
fn drop_latent(mut rows: Vec<Row>, seen: &[bool], budget: &mut usize) -> Option<Vec<Row>> {
    let mut users: Vec<Vec<usize>> = vec![vec![]; seen.len()];
    for (r, row) in rows.iter().enumerate() {
        for &(k, _) in row.iter().filter(|e| !seen[e.0]) {
            users[k].push(r);
        }
    }
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> =
        (0..seen.len()).filter(|&k| !seen[k]).map(|k| Reverse((users[k].len(), k))).collect();
    while let Some(Reverse((count, k))) = heap.pop() {
        if users[k].len() > count {
            heap.push(Reverse((users[k].len(), k)));
            continue;
        }
        let mut live = std::mem::take(&mut users[k]);
        live.sort_unstable();
        live.dedup();
        let live: Vec<(usize, f64)> =
            live.into_iter().map(|r| (r, entry(&rows[r], k))).filter(|e| e.1 != 0.0).collect();
        let top = live.iter().fold(0.0f64, |m, e| m.max(e.1.abs()));
        if top <= LATENT_FLOOR {
            for (r, _) in live {
                rows[r].retain(|e| e.0 != k);
            }
            continue;
        }
        // Prefer a short pivot row of sound size.
        let &(p, pv) =
            live.iter().filter(|e| e.1.abs() >= 0.1 * top).min_by_key(|e| (rows[e.0].len(), e.0))?;
        let pivot = std::mem::take(&mut rows[p]);
        for (r, v) in live.into_iter().filter(|e| e.0 != p) {
            *budget = budget.checked_sub(rows[r].len() + pivot.len())?;
            rows[r] = subtract(&rows[r], &pivot, v / pv, k);
            for &(other, _) in pivot.iter().filter(|e| !seen[e.0] && e.0 != k) {
                users[other].push(r);
            }
        }
    }
    Some(rows)
}

/// Projector off the span of a set of constraints.
pub(super) struct Span {
    slot: Map<usize>,
    param: Vec<usize>,
    held: Vec<bool>,
    factor: Vec<Pivot>,
}

impl Span {
    /// `None` when the constraints are too costly to analyze.
    pub fn new(rows: &[Row], observed: impl Fn(usize) -> bool) -> Option<Self> {
        let mut param: Vec<usize> = rows.iter().flatten().map(|e| e.0).collect();
        param.sort_unstable();
        param.dedup();
        let slot: Map<usize> = param.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let seen: Vec<bool> = param.iter().map(|&k| observed(k)).collect();
        let n = param.len();
        let mut local: Vec<Row> = rows
            .iter()
            .filter(|row| !row.is_empty())
            .map(|row| row.iter().map(|&(k, v)| (slot[&k], v)).collect())
            .collect();
        balance(&mut local, &seen);

        let mut budget = BUDGET;
        let mut local = drop_latent(local, &seen, &mut budget)?;
        local.retain(|row| norm2(row) > DEPENDENT);
        local.iter_mut().for_each(|row| normalize(row));
        let mut m = Active::gram(n, &local, &mut budget)?;
        let held: Vec<bool> = m.diag.iter().map(|&d| d > 0.0).collect();
        let kept: Vec<usize> = (0..n).filter(|&i| held[i]).collect();
        for &i in &kept {
            m.diag[i] += RIDGE;
        }
        let factor = m.factor(&kept, &mut budget)?;
        Some(Self { slot, param, held, factor })
    }

    /// `g` with its component in the span of the constraints removed.
    pub fn free_part(&self, g: &[(usize, f64)]) -> Row {
        let slot = |k: &usize| self.slot.get(k).copied().filter(|&i| self.held[i]);
        if !g.iter().any(|(k, _)| slot(k).is_some()) {
            return g.to_vec();
        }
        let mut out = vec![];
        let mut x = vec![0.0; self.param.len()];
        for &(k, v) in g {
            match slot(&k) {
                Some(i) => x[i] = v,
                None => out.push((k, v)),
            }
        }
        // Each pass scales a constrained mode of strength s by RIDGE / (s + RIDGE).
        for _ in 0..PASSES {
            solve(&self.factor, &mut x);
            x.iter_mut().for_each(|v| *v *= RIDGE);
        }
        out.extend(x.iter().enumerate().filter(|e| *e.1 != 0.0).map(|(i, &v)| (self.param[i], v)));
        out.sort_unstable_by_key(|e| e.0);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(span: &Span, g: &[(usize, f64)]) -> f64 {
        1.0 - norm2(&span.free_part(g)) / norm2(g)
    }

    #[test]
    fn chains_and_redundant_rows() {
        let rows = vec![
            vec![(0, 1.0), (1, -1.0)],
            vec![(1, 5.0), (2, -5.0)],
            vec![(0, 2.0), (2, -2.0)],
            vec![(2, 1.0), (3, -1.0)],
        ];
        let span = Span::new(&rows, |_| true).unwrap();
        assert!((held(&span, &[(0, 1.0), (3, -1.0)]) - 1.0).abs() < 1e-6);
        assert!(held(&span, &[(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]).abs() < 1e-6);
        assert!((held(&span, &[(0, 1.0), (9, -1.0)]) - 0.375).abs() < 1e-6);
    }

    #[test]
    fn long_chains_stay_fixed() {
        let rows: Vec<Row> = (0..2000).map(|i| vec![(i, 1.0), (i + 1, -1.0)]).collect();
        let span = Span::new(&rows, |_| true).unwrap();
        assert!(held(&span, &[(0, 1.0), (2000, -1.0)]) > 1.0 - 1e-6);
    }

    #[test]
    fn latent_parameters_are_eliminated() {
        for n in [3, 60] {
            // Points on a line with a latent origin and a latent pitch.
            let mut rows: Vec<Row> =
                (0..n).map(|i| tidy(vec![(i, 1.0), (n, -1.0), (n + 1, -1000.0 * i as f64)])).collect();
            let g = [(0, 1.0), (1, -1.0)];
            let free = norm2(&Span::new(&rows, |k| k < n).unwrap().free_part(&g));
            let want = 12.0 / (n * (n * n - 1)) as f64;
            assert!((free - want).abs() < 1e-4 * want, "{n}: {free}");
            rows.push(vec![(n + 1, 1.0)]);
            assert!((held(&Span::new(&rows, |k| k < n).unwrap(), &g) - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn oversized_systems_are_refused() {
        let row: Row = (0..20_000).map(|i| (i, 1.0)).collect();
        assert!(Span::new(&[row], |_| true).is_none());
    }
}
