//! Leave-one-segment-out cross-validation over contiguous runs of views.
//!
//! Removing segment k moves the fit by `d_k = C_k J_k^T r_k`. When the noise
//! model holds, `d_k` has covariance `C_k - C`. Disagreement beyond that,
//! measured on spread-out distances and rises, scales up the variance.

use super::reduced::{subtract, Factored, Probe};
use super::stats::chi2_limit;
use super::{accumulate, CrossValidation, Linear};
use crate::geom::{norm, sub};
use crate::linalg::{SchurCov, SchurSystem, Slot, SparseRow};
use crate::problem::Class;
use crate::scheduler::prelude::*;
use std::collections::HashSet;

const MIN_SEGMENTS: usize = 3;
const MAX_SEGMENTS: usize = 6;
const PROBES: usize = 24;
const FALSE_ALARM: f64 = 0.01;
/// A fold that loosens a probe this much has lost its geometry.
const MAX_GROWTH: f64 = 50.0;
/// Probes that barely move when segments are held out say nothing.
const MIN_GROWTH: f64 = 1e-3;

pub(super) struct Outcome {
    pub summary: CrossValidation,
    pub excess: f64,
}

fn sparse_dot(g: &Probe, x: &[f64]) -> f64 {
    g.iter().map(|&(k, v)| v * x[k]).sum()
}

/// Covariance among the probes, row major.
fn probe_cov(cov: &SchurCov, probes: &[Probe], p: usize) -> Vec<f64> {
    let mut scratch = vec![0.0; p];
    let mut out = Vec::with_capacity(probes.len() * probes.len());
    for g in probes {
        for &(k, v) in g {
            scratch[k] = v;
        }
        let u = cov.mul_vec(&scratch);
        for &(k, _) in g {
            scratch[k] = 0.0;
        }
        out.extend(probes.iter().map(|h| sparse_dot(h, &u)));
    }
    out
}

/// Distances and rises between landmarks spread through the scene.
fn probes(lin: &Linear, support: &[usize]) -> Vec<Probe> {
    let fit = lin.fit;
    let ids: Vec<usize> = (0..fit.c.n()).filter(|&r| support[r] >= 3).collect();
    let n = ids.len();
    if n < 2 {
        return vec![];
    }
    let m = PROBES.min(n);
    let base = |r: usize| fit.prob.xo + 3 * r;
    let mut out = vec![];
    for i in 0..m {
        let first = i * n / m;
        let a = ids[first];
        let mut second = (first + (n / 2).max(1) + i % 3) % n;
        if second == first {
            second = (first + 1) % n;
        }
        let b = ids[second];
        let d = sub(&fit.at(b), &fit.at(a));
        let l = norm(&d);
        if l <= 1e-9 {
            continue;
        }
        let mut g = vec![];
        for (k, dk) in d.iter().enumerate() {
            g.push((base(b) + k, dk / l));
            g.push((base(a) + k, -dk / l));
        }
        out.push(g);
        if i % 3 == 0 {
            out.push(vec![(base(b) + 2, 1.0), (base(a) + 2, -1.0)]);
        }
    }
    out
}

struct Fold {
    /// Shift of each probe.
    moved: Vec<f64>,
    /// Covariance of `moved` under noise alone.
    grown: Vec<f64>,
}

struct Setup<'a> {
    lin: &'a Linear<'a>,
    segment: Vec<usize>,
    support: Vec<usize>,
    probes: Vec<Probe>,
    full: Vec<f64>,
    system: SchurSystem,
}

/// Rows of the segment to hold out.
fn held_rows(setup: &Setup, k: usize) -> Vec<usize> {
    let lin = setup.lin;
    let fit = lin.fit;
    let inside = |v: usize| setup.segment[v] == k;
    let mut held: HashSet<(usize, usize)> = HashSet::new();
    let mut count = vec![0usize; fit.c.n()];
    for s in lin.samples.iter().filter(|s| inside(s.view)) {
        if held.insert((s.point, s.view)) {
            count[s.point] += 1;
        }
    }
    let mut rows = vec![];
    let mut sampled = vec![false; lin.rows.len()];
    for s in &lin.samples {
        sampled[s.row] = true;
        sampled[s.row + 1] = true;
        // Landmarks that would lose their depth stay in every fold.
        if inside(s.view) && setup.support[s.point] - count[s.point] >= 2 {
            rows.extend([s.row, s.row + 1]);
        }
    }
    // Silhouettes, edges, horizons and rim spread of the same views go with them.
    let cameras = 7 * fit.c.nv();
    for (i, row) in lin.rows[..fit.data_rows].iter().enumerate() {
        let image =
            matches!(fit.labels[i].class, Class::Rim | Class::Cylinder | Class::Edge | Class::Horizon);
        if image && !sampled[i] && row.entries.iter().any(|&(j, _)| j < cameras && inside(j / 7)) {
            rows.push(i);
        }
    }
    rows
}

/// Pin cameras of the segment that lost all image evidence. Their own
/// priors say nothing about the scene once that evidence is gone.
fn pin_idle_cameras(setup: &Setup, k: usize, gone: &[bool], sys: &mut SchurSystem) {
    let fit = setup.lin.fit;
    let cameras = 7 * fit.c.nv();
    let mut used = vec![false; fit.c.nv()];
    for (i, (row, label)) in setup.lin.rows[..fit.data_rows].iter().zip(&fit.labels).enumerate() {
        if !gone[i] && row.weight > 0.0 && !matches!(label.class, Class::Lens | Class::Tilt) {
            for &(j, _) in row.entries.iter().filter(|(j, _)| *j < cameras) {
                used[j / 7] = true;
            }
        }
    }
    for v in (0..fit.c.nv()).filter(|&v| setup.segment[v] == k && !used[v]) {
        for i in (7 * v..7 * v + 7).chain(fit.prob.kidx[v]) {
            if let Slot::Global(a) = sys.part.slots[i] {
                sys.h_aa.add(a, a, 1.0);
            }
        }
    }
}

fn fold(setup: &Setup, k: usize) -> Option<Fold> {
    let lin = setup.lin;
    let fit = lin.fit;
    let held = held_rows(setup, k);
    if held.is_empty() {
        return None;
    }
    let mut gone = vec![false; lin.rows.len()];
    let mut pull = vec![0.0; fit.p.len()];
    let mut rows: Vec<SparseRow> = Vec::with_capacity(held.len());
    for i in held {
        accumulate(&lin.rows[i], lin.residual[i], &mut pull);
        gone[i] = true;
        rows.push(lin.rows[i].clone());
    }
    let removed = SchurSystem::assemble(fit.prob.partition.clone(), &rows);
    let mut sys = setup.system.clone();
    subtract(&mut sys, &removed);
    pin_idle_cameras(setup, k, &gone, &mut sys);
    let full = lin.cov();
    let factored = Factored::new(sys, |b| {
        let untouched = removed.blocks[b].w.is_empty();
        (untouched && full.degenerate_blocks.contains(&b)).then(|| full.v_invs[b])
    })?;
    let m = setup.probes.len();
    let (cov, moved) = factored.forms(&setup.probes, &pull);
    let grown: Vec<f64> = cov.iter().zip(&setup.full).map(|(a, b)| a - b).collect();
    let lost = (0..m).any(|i| {
        let g = grown[i * m + i];
        !g.is_finite() || g > MAX_GROWTH * setup.full[i * m + i]
    });
    (!lost).then_some(Fold { moved, grown })
}

/// Satterthwaite degrees of freedom of the pooled ratio under noise.
fn effective_dof(folds: &[Fold], live: &[(usize, f64)], m: usize) -> f64 {
    let mut spread = 0.0;
    for f in folds {
        for &(i, ei) in live {
            for &(j, ej) in live {
                spread += f.grown[i * m + j].powi(2) / (ei * ej);
            }
        }
    }
    // The shifts of all segments roughly cancel, which costs one of them.
    let k = folds.len() as f64;
    let n = live.len() as f64;
    (n * n / spread * (k - 1.0) / k).max(1.0)
}

/// Segment of each view, number of segments and views supporting each landmark.
fn segments(lin: &Linear, order: &[usize]) -> Option<(Vec<usize>, usize, Vec<usize>)> {
    let fit = lin.fit;
    let mut used = vec![false; fit.c.nv()];
    let mut support = vec![0usize; fit.c.n()];
    let mut seen = HashSet::new();
    for s in &lin.samples {
        used[s.view] = true;
        if seen.insert((s.point, s.view)) {
            support[s.point] += 1;
        }
    }
    let views: Vec<usize> = order.iter().copied().filter(|&v| used[v]).collect();
    let count = views.len().min(MAX_SEGMENTS);
    if count < MIN_SEGMENTS {
        return None;
    }
    let mut segment = vec![usize::MAX; fit.c.nv()];
    for (i, &v) in views.iter().enumerate() {
        segment[v] = i * count / views.len();
    }
    Some((segment, count, support))
}

pub(super) fn run(lin: &Linear, order: &[usize]) -> Option<Outcome> {
    let fit = lin.fit;
    let (segment, count, support) = segments(lin, order)?;
    let mut probes = probes(lin, &support);
    let mut full = probe_cov(lin.cov(), &probes, fit.p.len());
    let m = probes.len();
    let sound: Vec<usize> =
        (0..m).filter(|&i| full[i * m + i].is_finite() && full[i * m + i] > 0.0).collect();
    if sound.is_empty() {
        return None;
    }
    if sound.len() < m {
        full = sound.iter().flat_map(|&i| sound.iter().map(move |&j| i * m + j)).map(|x| full[x]).collect();
        probes = sound.iter().map(|&i| std::mem::take(&mut probes[i])).collect();
    }
    let m = probes.len();
    let system = SchurSystem::assemble(fit.prob.partition.clone(), &lin.rows);
    let setup = Setup { lin, segment, support, probes, full, system };
    let folds: Vec<Fold> = (0..count).into_par_iter().filter_map(|k| fold(&setup, k)).collect();
    if folds.len() < MIN_SEGMENTS {
        return None;
    }
    // Pool per-probe ratios so no single loose probe dominates.
    let (mut live, mut total) = (vec![], 0.0);
    for i in 0..m {
        let e: f64 = folds.iter().map(|f| f.grown[i * m + i].max(0.0)).sum();
        if e > MIN_GROWTH * setup.full[i * m + i] {
            let o: f64 = folds.iter().map(|f| f.moved[i].powi(2)).sum();
            total += o / (lin.noise * e);
            live.push((i, e));
        }
    }
    if live.is_empty() {
        return None;
    }
    let ratio = total / live.len() as f64;
    if !ratio.is_finite() {
        return None;
    }
    let dof = effective_dof(&folds, &live, m);
    let significant = ratio * dof > chi2_limit(dof, FALSE_ALARM);
    Some(Outcome {
        summary: CrossValidation { segments: folds.len(), ratio, significant },
        excess: if significant { ratio - 1.0 } else { 0.0 },
    })
}
