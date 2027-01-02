//! Fill-reducing elimination order: approximate minimum degree on the
//! quotient graph of indistinguishable column groups (Amestoy, Davis, Duff).

use super::matrix::SparseSym;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const NONE: usize = usize::MAX;

/// Full adjacency without self loops.
fn adjacency(a: &SparseSym) -> Vec<Vec<usize>> {
    let n = a.dim();
    let mut adj = vec![Vec::new(); n];
    for j in 0..n {
        for &i in &a.column(j).0[1..] {
            adj[j].push(i);
            adj[i].push(j);
        }
    }
    adj
}

/// Group consecutive columns whose closed neighborhoods coincide, as the
/// coordinates of one point or the pose of one camera usually do.
fn groups(adj: &[Vec<usize>]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let n = adj.len();
    let mut of = vec![NONE; n];
    let mut members: Vec<Vec<usize>> = vec![];
    let mut mark = vec![NONE; n];
    let mut head = 0;
    for j in 0..n {
        let same = j > 0
            && adj[j].len() == adj[head].len()
            && mark[j] == head
            && adj[j].iter().all(|&i| i == head || mark[i] == head);
        if !same {
            head = j;
            for &i in &adj[j] {
                mark[i] = head;
            }
            members.push(vec![]);
        }
        of[j] = members.len() - 1;
        if let Some(g) = members.last_mut() {
            g.push(j);
        }
    }
    (of, members)
}

struct Quotient {
    weight: Vec<usize>,
    vars: Vec<Vec<usize>>,
    elems: Vec<Vec<usize>>,
    members: Vec<Vec<usize>>,
    /// Element contents, indexed by the pivot that created the element.
    clique: Vec<Vec<usize>>,
    live: Vec<bool>,
    degree: Vec<usize>,
}

impl Quotient {
    fn new(adj: &[Vec<usize>]) -> Quotient {
        let (of, members) = groups(adj);
        let m = members.len();
        let mut mark = vec![NONE; m];
        let mut vars = vec![Vec::new(); m];
        for (g, list) in members.iter().enumerate() {
            mark[g] = g;
            for &i in &adj[list[0]] {
                let h = of[i];
                if mark[h] != g {
                    mark[h] = g;
                    vars[g].push(h);
                }
            }
        }
        let weight: Vec<usize> = members.iter().map(Vec::len).collect();
        let degree = vars.iter().map(|v| v.iter().map(|&h| weight[h]).sum()).collect();
        Quotient {
            weight,
            vars,
            elems: vec![vec![]; m],
            members,
            clique: vec![vec![]; m],
            live: vec![true; m],
            degree,
        }
    }

    fn mass(&self, list: &[usize]) -> usize {
        list.iter().map(|&v| self.weight[v]).sum()
    }
}

/// Permutation `perm[k]` = original column eliminated k-th.
pub(crate) fn minimum_degree(a: &SparseSym) -> Vec<usize> {
    let n = a.dim();
    let adj = adjacency(a);
    let mut q = Quotient::new(&adj);
    drop(adj);
    let m = q.weight.len();

    // Hubs touched by most columns belong at the end; keeping them out of
    // the graph bounds the cost of every update.
    let dense = ((10.0 * (n as f64).sqrt()) as usize).max(64);
    let mut deferred = vec![];
    for g in 0..m {
        if q.degree[g] > dense && q.degree[g] + q.weight[g] >= n / 2 {
            q.live[g] = false;
            deferred.push(g);
        }
    }
    if !deferred.is_empty() {
        for g in 0..m {
            let live = &q.live;
            q.vars[g].retain(|&h| live[h]);
            q.degree[g] = q.mass(&q.vars[g]);
        }
    }

    let mut heap: BinaryHeap<Reverse<(usize, usize)>> =
        (0..m).filter(|&g| q.live[g]).map(|g| Reverse((q.degree[g], g))).collect();
    let mut order = Vec::with_capacity(n);
    let mut mark = vec![NONE; m];
    let mut outside = vec![(NONE, 0usize); m];
    let mut remaining: usize = (0..m).filter(|&g| q.live[g]).map(|g| q.weight[g]).sum();

    while let Some(Reverse((d, p))) = heap.pop() {
        if !q.live[p] || d != q.degree[p] {
            continue;
        }
        q.live[p] = false;
        remaining -= q.weight[p];
        order.extend_from_slice(&q.members[p]);

        mark[p] = p;
        let mut lp = vec![];
        let absorbed = std::mem::take(&mut q.elems[p]);
        let direct = std::mem::take(&mut q.vars[p]);
        let mut gather = |list: &[usize], q: &Quotient, mark: &mut [usize]| {
            for &v in list {
                if q.live[v] && mark[v] != p {
                    mark[v] = p;
                    lp.push(v);
                }
            }
        };
        gather(&direct, &q, &mut mark);
        for &e in &absorbed {
            let list = std::mem::take(&mut q.clique[e]);
            gather(&list, &q, &mut mark);
        }
        if lp.is_empty() {
            continue;
        }

        // |Le \ Lp| for every element that touches Lp.
        for &v in &lp {
            for &e in &q.elems[v] {
                if q.clique[e].is_empty() {
                    continue;
                }
                if outside[e].0 != p {
                    outside[e] = (p, q.clique[e].iter().filter(|&&u| q.live[u]).map(|&u| q.weight[u]).sum());
                }
                outside[e].1 = outside[e].1.saturating_sub(q.weight[v]);
            }
        }

        let total = q.mass(&lp);
        for &v in &lp {
            let live = &q.live;
            q.vars[v].retain(|&u| live[u] && mark[u] != p);
            let mut ext = 0;
            let mut elems = std::mem::take(&mut q.elems[v]);
            elems.retain(|&e| {
                if q.clique[e].is_empty() {
                    return false;
                }
                if outside[e].1 == 0 {
                    // Aggressive absorption: Le lies inside Lp.
                    q.clique[e] = vec![];
                    return false;
                }
                ext += outside[e].1;
                true
            });
            elems.push(p);
            q.elems[v] = elems;
            let own = q.weight[v];
            let approx = q.mass(&q.vars[v]) + ext + total - own;
            q.degree[v] = approx.min(remaining - own).min(q.degree[v] + total - own);
        }

        merge_indistinguishable(&mut q, &mut lp);
        for &v in &lp {
            heap.push(Reverse((q.degree[v], v)));
        }
        q.clique[p] = lp;
    }
    for g in deferred {
        order.extend_from_slice(&q.members[g]);
    }
    order
}

/// Fuse variables of one clique that now share their whole neighborhood.
fn merge_indistinguishable(q: &mut Quotient, lp: &mut Vec<usize>) {
    if lp.len() < 2 {
        return;
    }
    let mut seen: HashMap<u64, usize> = HashMap::with_capacity(lp.len());
    let mut kept = Vec::with_capacity(lp.len());
    for &v in lp.iter() {
        let hash = q.vars[v].iter().chain(&q.elems[v]).fold(q.vars[v].len() as u64, |h, &u| {
            h.wrapping_add((u as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        });
        if let Some(&u) = seen.get(&hash) {
            if same_set(&mut q.vars, u, v) && same_set(&mut q.elems, u, v) {
                let moved = std::mem::take(&mut q.members[v]);
                q.members[u].extend(moved);
                q.weight[u] += q.weight[v];
                q.degree[u] = q.degree[u].saturating_sub(q.weight[v]);
                q.weight[v] = 0;
                q.live[v] = false;
                q.vars[v] = vec![];
                q.elems[v] = vec![];
                continue;
            }
        } else {
            seen.insert(hash, v);
        }
        kept.push(v);
    }
    *lp = kept;
}

fn same_set(lists: &mut [Vec<usize>], a: usize, b: usize) -> bool {
    if lists[a].len() != lists[b].len() {
        return false;
    }
    lists[a].sort_unstable();
    lists[b].sort_unstable();
    lists[a] == lists[b]
}
