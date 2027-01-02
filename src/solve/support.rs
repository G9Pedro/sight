//! Release depth priors that the initializer attached only because its
//! weak-perspective rays grazed the plane that holds a point.
use super::leverage::Leverage;
use super::{cost_of, lm_sparse};
use crate::geom::{add, sub, Camera, V3};
use crate::linalg::{sym_eig, SchurCov};
use crate::problem::{Compiled, Problem, RectOrient, Start, LOOSE_M};

/// Sigma of the depth prior on an orphan point in `Problem::residuals`.
const ORPHAN_M: f64 = 50.0;

/// A declared relation that places a single-view point from other points.
enum Hold {
    Height(Vec<usize>),
    Plumb(usize, usize),
    Wall { through: usize, along: [usize; 2], refs: Vec<usize> },
}

fn holds(c: &Compiled) -> Vec<Hold> {
    let mut out: Vec<Hold> = c.levels.iter().map(|l| Hold::Height(l.refs.clone())).collect();
    for rc in &c.rects {
        let [p0, p1, p2, p3] = rc.pts;
        match rc.orient {
            RectOrient::Horizontal => out.push(Hold::Height(rc.pts.to_vec())),
            RectOrient::Vertical => out.extend([Hold::Plumb(p0, p3), Hold::Plumb(p1, p2)]),
            RectOrient::Any => {}
        }
    }
    out.extend(c.verticals.iter().map(|&(a, b, _)| Hold::Plumb(a, b)));
    out.extend(c.planes.iter().map(|pl| Hold::Wall {
        through: pl.through,
        along: [pl.u0, pl.u1],
        refs: pl.refs.clone(),
    }));
    out
}

impl Hold {
    /// Points this relation can place given those already placed.
    fn reach(&self, placed: &[bool]) -> Vec<usize> {
        match self {
            Hold::Height(refs) if refs.iter().any(|&r| placed[r]) => refs.clone(),
            Hold::Plumb(a, b) if placed[*a] || placed[*b] => vec![*a, *b],
            Hold::Wall { through, along, refs } if placed[*through] && along.iter().all(|&r| placed[r]) => {
                refs.clone()
            }
            _ => vec![],
        }
    }
}

fn views_of(c: &Compiled, r: usize) -> usize {
    c.seen.iter().filter(|s| s.contains_key(&r)).count()
}

/// Points the declared graph places, whatever angle the rays make.
fn structurally_placed(c: &Compiled, holds: &[Hold]) -> Vec<bool> {
    let mut placed: Vec<bool> = (0..c.n()).map(|r| views_of(c, r) >= 2).collect();
    if !c.abs_z && c.datum_ref < c.n() {
        placed[c.datum_ref] = true;
    }
    for l in &c.levels {
        if l.z.is_some() || Some(&l.name) == c.datum_name.as_ref() {
            l.refs.iter().for_each(|&r| placed[r] = true);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for h in holds {
            for r in h.reach(&placed) {
                changed |= !placed[r];
                placed[r] = true;
            }
        }
    }
    placed
}

/// Where the fitted perspective ray of a single-view point meets its hold.
fn reseed(c: &Compiled, prob: &Problem, p: &[f64], holds: &[Hold], r: usize) -> Option<V3> {
    let (v, q) = (0..c.nv()).find_map(|v| c.seen[v].get(&r).map(|q| (v, q)))?;
    let cam: Camera = prob.cam(c, p, v);
    let (o, d) = (cam.center(), cam.ray(q));
    let at = |i: usize| prob.at(p, i);
    let hit = |t: f64| (t.is_finite() && t > 0.0).then(|| add(&o, &d, t));
    let on_height = |z: f64| if d[2].abs() > 1e-6 { hit((z - o[2]) / d[2]) } else { None };
    let dz = if c.abs_z { 0.0 } else { at(c.datum_ref)[2] };
    let stated = c.levels.iter().filter(|l| l.refs.contains(&r)).find_map(|l| l.z.map(|z| dz + z));
    if let Some(x) = stated.and_then(on_height) {
        return Some(x);
    }
    holds.iter().find_map(|h| match h {
        Hold::Height(refs) if refs.contains(&r) && refs.len() > 1 => {
            let sum: f64 = refs.iter().filter(|&&i| i != r).map(|&i| at(i)[2]).sum();
            on_height(sum / (refs.len() - 1) as f64)
        }
        Hold::Plumb(a, b) if *a == r || *b == r => {
            let e = sub(&at(if *a == r { *b } else { *a }), &o);
            let dd = d[0] * d[0] + d[1] * d[1];
            if dd > 1e-6 {
                hit((e[0] * d[0] + e[1] * d[1]) / dd)
            } else {
                None
            }
        }
        Hold::Wall { through, along, refs } if refs.contains(&r) => {
            let u = sub(&at(along[1]), &at(along[0]));
            let n = [-u[1], u[0]];
            let e = sub(&at(*through), &o);
            let nd = n[0] * d[0] + n[1] * d[1];
            if nd.abs() > 1e-9 {
                hit((n[0] * e[0] + n[1] * e[1]) / nd)
            } else {
                None
            }
        }
        _ => None,
    })
}

fn without(c: &Compiled, prob: &Problem, freed: &[usize]) -> Problem {
    let mut out = prob.clone();
    out.orphans.retain(|r| !freed.contains(r));
    out.loose.retain(|r| !freed.contains(r));
    out.partition = Problem::make_partition(c, out.xo, out.p, out.yaw_ref, &out.orphans, &out.loose);
    out
}

fn covariance(c: &Compiled, prob: &Problem, p: &[f64], rank: bool) -> Option<SchurCov> {
    let (mut rows, mut labels, data_rows) = prob.linearize_sparse(c, p, false);
    prob.take_bounds(c, &mut rows, &mut labels, data_rows);
    SchurCov::from_rows(&prob.partition, &rows, rank)
}

fn missing_rank(cov: &SchurCov) -> usize {
    cov.degenerate_blocks.len() + cov.rank_diag.as_ref().map_or(0, |d| d.dim - d.rank)
}

/// Largest standard deviation of a point over its principal axes.
fn spread(cov: &SchurCov, k: usize) -> f64 {
    let lev = Leverage::new(cov);
    let axis = |i: usize| [(k + i, 1.0)];
    let [xx, xy, yy] = lev.two(&axis(0), &axis(1));
    let [_, xz, zz] = lev.two(&axis(0), &axis(2));
    let [_, yz, _] = lev.two(&axis(1), &axis(2));
    let m = vec![vec![xx, xy, xz], vec![xy, yy, yz], vec![xz, yz, zz]];
    if m.iter().flatten().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let (values, _) = sym_eig(&m);
    let top = values[2];
    if top > 0.0 {
        top.sqrt()
    } else {
        f64::INFINITY
    }
}

/// Refit without the priors on `freed`. Succeeds when the data alone holds
/// each of them tighter than the prior did and costs no rank.
fn try_release(
    c: &Compiled,
    prob: &Problem,
    p: &[f64],
    holds: &[Hold],
    freed: &[usize],
    rank: bool,
) -> Option<(Problem, Vec<f64>)> {
    let free = without(c, prob, freed);
    let mut seeded = p.to_vec();
    for &r in freed {
        if let Some(x) = reseed(c, prob, p, holds, r) {
            seeded[prob.xo + 3 * r..prob.xo + 3 * r + 3].copy_from_slice(&x);
        }
    }
    let (mut q, mut cost) = lm_sparse(c, &free, p, 80);
    if seeded != p && cost_of(c, &free, &seeded).is_finite() {
        let (alt, alt_cost) = lm_sparse(c, &free, &seeded, 80);
        if alt_cost < cost {
            (q, cost) = (alt, alt_cost);
        }
    }
    if !cost.is_finite() {
        return None;
    }
    let after = covariance(c, &free, &q, rank)?;
    let before = covariance(c, prob, p, rank)?;
    if after.ridge > 0.0 || missing_rank(&after) > missing_rank(&before) {
        return None;
    }
    let held = freed.iter().all(|&r| {
        let prior = if prob.loose.contains(&r) { LOOSE_M } else { ORPHAN_M };
        spread(&after, prob.xo + 3 * r) < prior
    });
    held.then_some((free, q))
}

fn note_prefix(c: &Compiled, prob: &Problem, r: usize) -> String {
    if prob.orphans.contains(&r) {
        return format!("\"{}\" is in one view and in no level group", c.refs[r]);
    }
    if let Some(l) = c.levels.iter().find(|l| l.refs.contains(&r)) {
        return format!("level group \"{}\" is tied to nothing else", l.name);
    }
    match c.circles.iter().find(|ci| ci.r == r) {
        Some(ci) => format!("circle \"{}\" is tied to nothing else", ci.name),
        None => String::new(),
    }
}

/// Drop the initializer's depth priors from single-view points that the
/// declared constraints and the fitted cameras determine on their own.
pub(super) fn release(c: &Compiled, st: &mut Start, prob: &mut Problem, p: &mut Vec<f64>, rank: bool) {
    if prob.loose.is_empty() && prob.orphans.is_empty() {
        return;
    }
    let holds = holds(c);
    let placed = structurally_placed(c, &holds);
    let candidates: Vec<usize> = prob
        .loose
        .iter()
        .chain(&prob.orphans)
        .copied()
        .filter(|&r| placed[r] && views_of(c, r) == 1)
        .collect();
    if candidates.is_empty() {
        return;
    }
    let mut freed = vec![];
    let mut current = (prob.clone(), p.clone());
    if let Some(next) = try_release(c, prob, p, &holds, &candidates, rank) {
        current = next;
        freed = candidates;
    } else if candidates.len() > 1 {
        for r in candidates {
            if let Some(next) = try_release(c, &current.0, &current.1, &holds, &[r], rank) {
                current = next;
                freed.push(r);
            }
        }
    }
    for r in freed {
        let prefix = note_prefix(c, prob, r);
        if !prefix.is_empty() {
            st.notes.retain(|n| !n.starts_with(&prefix));
        }
        st.loose.remove(&r);
        st.orphans.remove(&r);
    }
    (*prob, *p) = current;
}
