//! Split the points above ground into separate objects.
use super::sample::Sample;
use super::util::{extent, span2};
use std::collections::HashSet;

struct Plan {
    lo: [f64; 2],
    cell: f64,
    w: usize,
    h: usize,
}

impl Plan {
    fn new(s: &Sample, ids: &[usize], cell: f64) -> Plan {
        let (lo, hi) = span2(ids.iter().map(|i| [s.p[*i][0], s.p[*i][1]]), 0.);
        let cell = cell.max((hi[0] - lo[0]).max(hi[1] - lo[1]) / 2000.);
        let w = ((hi[0] - lo[0]) / cell) as usize + 1;
        let h = ((hi[1] - lo[1]) / cell) as usize + 1;
        Plan { lo, cell, w, h }
    }
    fn at(&self, p: &[f64; 3]) -> usize {
        let i = (((p[0] - self.lo[0]) / self.cell) as usize).min(self.w - 1);
        let j = (((p[1] - self.lo[1]) / self.cell) as usize).min(self.h - 1);
        j * self.w + i
    }
    fn around(&self, c: usize) -> impl Iterator<Item = usize> + '_ {
        let (i, j) = (c % self.w, c / self.w);
        (j.saturating_sub(1)..=(j + 1).min(self.h - 1))
            .flat_map(move |b| (i.saturating_sub(1)..=(i + 1).min(self.w - 1)).map(move |a| b * self.w + a))
    }
}

/// Connected plan components of the points above ground, largest first.
pub fn components(s: &Sample, above: &[usize], least: usize) -> Vec<Vec<usize>> {
    if above.len() < least {
        return vec![];
    }
    let cell = (2.5 * s.cell).max(extent(above.iter().map(|i| [s.p[*i][0], s.p[*i][1]])) / 300.);
    let g = Plan::new(s, above, cell);

    // Keep columns with support over several heights; this drops floating streaks.
    let mut layers: HashSet<(usize, i64)> = HashSet::new();
    let mut stack = vec![0u32; g.w * g.h];
    for i in above {
        let c = g.at(&s.p[*i]);
        let z = (s.p[*i][2] / (2. * s.cell)).floor() as i64;
        if layers.insert((c, z)) {
            stack[c] += 1;
        }
    }
    let tall: Vec<bool> = (0..stack.len()).map(|c| g.around(c).any(|q| stack[q] >= 3)).collect();
    let kept: Vec<(usize, usize)> =
        above.iter().map(|i| (*i, g.at(&s.p[*i]))).filter(|(_, c)| tall[*c]).collect();

    let mut count = vec![0u32; g.w * g.h];
    kept.iter().for_each(|(_, c)| count[*c] += 1);
    let mut label = vec![usize::MAX; g.w * g.h];
    let mut groups = 0;
    for &(_, c) in &kept {
        if count[c] < 2 || label[c] != usize::MAX {
            continue;
        }
        label[c] = groups;
        let mut queue = vec![c];
        while let Some(q) = queue.pop() {
            let (i, j) = ((q % g.w) as i64, (q / g.w) as i64);
            // A one-cell gap does not separate two parts.
            for b in (j - 2).max(0)..=(j + 2).min(g.h as i64 - 1) {
                for a in (i - 2).max(0)..=(i + 2).min(g.w as i64 - 1) {
                    let r = b as usize * g.w + a as usize;
                    if count[r] >= 2 && label[r] == usize::MAX {
                        label[r] = groups;
                        queue.push(r);
                    }
                }
            }
        }
        groups += 1;
    }
    let mut out = vec![vec![]; groups];
    for (i, c) in kept {
        if label[c] != usize::MAX {
            out[label[c]].push(i);
        }
    }
    out.retain(|c| c.len() >= least);
    out.sort_by_key(|c| std::cmp::Reverse(c.len()));
    out
}
