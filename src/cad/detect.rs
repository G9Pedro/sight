use super::cloud::{in_grid, morton, KeyMap, Work};
use super::fit::{cylinder_from, fit_plane, frame, plane_from, refit, sphere_from, Fit, Shape};
pub use super::reject::Rejected;
use super::reject::{Reason, SearchStop, StopReason};
use crate::geom::{dot, sub, Rng, V3};
use crate::scheduler::prelude::*;

mod footprint;
mod fragments;
pub(super) use footprint::footprints;
mod recovery;
mod undersized;

pub const KINDS: [&str; 3] = ["plane", "cylinder", "sphere"];

const MAX_RADIUS_SIGMA: f64 = 0.02;
const MAX_AXIS_SIGMA_DEG: f64 = 1.5;

const FACET_RATIO: f64 = 0.6;

const MAX_NORMAL_SPREAD_DEG: f64 = 18.;

const MAX_ROUNDS: usize = 240;
const MAX_STALLS: usize = 4;

#[derive(Clone, Copy)]
pub struct Params {
    pub tol: f64,
    pub min_inliers: usize,
    pub cos_strict: f64,
    pub cos_loose: f64,
    pub seed: u64,
}

pub struct Found {
    pub fit: Fit,
    pub idx: Vec<u32>,
    pub correlation: f64,
    pub inflation: f64,
    pub contrast: f64,
    pub coverage: f64,
    pub span: (f64, f64),
    pub normal_spread: f64,
}

/// A failed validation: class, prose, inliers and RMS.
type Failure = (Reason, String, usize, f64);

fn coarse(c: &[i32; 3]) -> [i32; 3] {
    [c[0] >> 1, c[1] >> 1, c[2] >> 1]
}

pub fn largest_component(w: &Work, idx: &[u32]) -> Vec<u32> {
    if idx.is_empty() {
        return vec![];
    }
    let mut cells: KeyMap<u32> = KeyMap::default();
    let mut coords: Vec<[i32; 3]> = vec![];
    let mut of_point = Vec::with_capacity(idx.len());
    for i in idx {
        let c = coarse(&w.ijk[*i as usize]);
        let next = coords.len() as u32;
        let id = *cells.entry(morton(c)).or_insert(next);
        if id == next {
            coords.push(c);
        }
        of_point.push(id);
    }
    let mut parent: Vec<u32> = (0..coords.len() as u32).collect();
    fn root(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    for (id, c) in coords.iter().enumerate() {
        for dx in -1i32..=1 {
            for dy in -1i32..=1 {
                for dz in -1i32..=1 {
                    if (dx, dy, dz) <= (0, 0, 0) {
                        continue;
                    }
                    let q = [c[0] + dx, c[1] + dy, c[2] + dz];
                    if !in_grid(q) {
                        continue;
                    }
                    if let Some(other) = cells.get(&morton(q)) {
                        let (a, b) = (root(&mut parent, id as u32), root(&mut parent, *other));
                        if a != b {
                            parent[a as usize] = b;
                        }
                    }
                }
            }
        }
    }
    let mut size = vec![0u32; coords.len()];
    let roots: Vec<u32> = of_point.iter().map(|id| root(&mut parent, *id)).collect();
    for r in &roots {
        size[*r as usize] += 1;
    }
    let best = (0..size.len()).max_by_key(|i| size[*i]).unwrap_or(0) as u32;
    idx.iter().zip(&roots).filter(|(_, r)| **r == best).map(|(i, _)| *i).collect()
}

fn positions(w: &Work, idx: &[u32]) -> Vec<V3> {
    idx.iter().map(|i| w.p[*i as usize]).collect()
}

fn inflation(rho: f64, n: usize) -> f64 {
    if rho.is_nan() || rho <= 0. {
        return 1.;
    }
    let rho = rho.min(0.985);
    let mut sum = 0.;
    for i in -60i32..=60 {
        for j in -60i32..=60 {
            sum += rho.powf(((i * i + j * j) as f64).sqrt());
        }
    }
    sum.min((n as f64 / 8.).max(1.)).sqrt()
}

fn lag_correlation(w: &Work, idx: &[u32], shape: &Shape) -> f64 {
    let mut res: KeyMap<f64> = KeyMap::default();
    let mut total = 0.;
    for i in idx {
        let r = shape.at(&w.p[*i as usize]).0;
        total += r * r;
        res.insert(w.key[*i as usize], r);
    }
    let (mut cross, mut pairs) = (0., 0usize);
    for i in idx {
        let c = w.ijk[*i as usize];
        let r = res[&w.key[*i as usize]];
        for d in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
            let q = [c[0] + d[0], c[1] + d[1], c[2] + d[2]];
            if !in_grid(q) {
                continue;
            }
            if let Some(other) = res.get(&morton(q)) {
                cross += r * other;
                pairs += 1;
            }
        }
    }
    if pairs < 20 || (total.is_nan() || total <= 0.) {
        return 0.;
    }
    ((cross / pairs as f64) / (total / idx.len() as f64)).clamp(-1., 1.)
}

fn contrast(w: &Work, idx: &[u32], shape: &Shape, tol: f64) -> f64 {
    let mut near: KeyMap<()> = KeyMap::default();
    for i in idx {
        let c = coarse(&w.ijk[*i as usize]);
        for dx in -1i32..=1 {
            for dy in -1i32..=1 {
                for dz in -1i32..=1 {
                    let q = [c[0] + dx, c[1] + dy, c[2] + dz];
                    if in_grid(q) {
                        near.insert(morton(q), ());
                    }
                }
            }
        }
    }
    let (inner, wide) = (0..w.len())
        .into_par_iter()
        .map(|i| {
            if !near.contains_key(&morton(coarse(&w.ijk[i]))) {
                return (0usize, 0usize);
            }
            let d = shape.at(&w.p[i]).0.abs();
            ((d <= tol) as usize, (d <= 3. * tol) as usize)
        })
        .sum_counts();
    if wide == 0 {
        0.
    } else {
        inner as f64 / wide as f64
    }
}

fn quadric_rms(w: &Work, idx: &[u32], fit: &Fit) -> Option<f64> {
    let Shape::Plane { n, .. } = fit.shape else { return None };
    let scale = fit.spread[0].max(1e-300);
    let mut ata = vec![vec![0.; 6]; 6];
    let mut atb = vec![0.; 6];
    let rows: Vec<([f64; 6], f64)> = idx
        .iter()
        .map(|i| {
            let d = sub(&w.p[*i as usize], &fit.center);
            let (u, v) = (dot(&d, &fit.axes[0]) / scale, dot(&d, &fit.axes[1]) / scale);
            ([1., u, v, u * u, u * v, v * v], dot(&d, &n))
        })
        .collect();
    for (row, h) in &rows {
        for a in 0..6 {
            atb[a] += row[a] * h;
            for b in 0..6 {
                ata[a][b] += row[a] * row[b];
            }
        }
    }
    let x = crate::linalg::solve_small(&ata, &atb)?;
    let sse: f64 = rows.iter().map(|(row, h)| (h - (0..6).map(|a| row[a] * x[a]).sum::<f64>()).powi(2)).sum();
    Some((sse / rows.len() as f64).sqrt())
}

fn validate(w: &Work, par: &Params, fit: Fit, idx: Vec<u32>) -> Result<Found, Failure> {
    let fail = |code: Reason, why: String| Err((code, why, idx.len(), fit.rms));
    if idx.len() < par.min_inliers {
        return fail(
            Reason::FewInliers,
            format!("{} inliers after refinement, fewer than the minimum {}", idx.len(), par.min_inliers),
        );
    }
    let limit = if fit.shape.kind() == 0 { 0.5 } else { 0.42 };
    if fit.rms > limit * par.tol {
        return fail(Reason::HighResidual, format!("RMS residual {:.4} is over {limit} of the tolerance {:.4}: the points fill the tolerance band instead of lying on a surface", fit.rms, par.tol));
    }
    let normal_spread = (idx
        .iter()
        .map(|i| dot(&fit.shape.at(&w.p[*i as usize]).1, &w.n[*i as usize]).abs().min(1.).acos().powi(2))
        .sum::<f64>()
        / idx.len() as f64)
        .sqrt()
        .to_degrees();
    if normal_spread > MAX_NORMAL_SPREAD_DEG {
        return fail(Reason::NormalSpread, format!("local normals scatter {normal_spread:.0} deg about the fitted surface (limit {MAX_NORMAL_SPREAD_DEG}): rough or lumpy, not this surface"));
    }
    let correlation = lag_correlation(w, &idx, &fit.shape);
    let inflation = inflation(correlation, idx.len());
    let mut coverage = 0.;
    let mut span = (0., 0.);
    match fit.shape {
        Shape::Plane { .. } => {
            if fit.spread[1] < 1.5 * w.cell {
                return fail(
                    Reason::Sliver,
                    format!("sliver: {:.4} wide, under 1.5 voxels", 2. * fit.spread[1]),
                );
            }
            if let Some(curved) = quadric_rms(w, &idx, &fit) {
                if curved < FACET_RATIO * fit.rms {
                    return fail(Reason::CurvedFacet, format!("facet of a curved surface: a quadric leaves {curved:.4} RMS where the plane leaves {:.4}", fit.rms));
                }
            }
        }
        Shape::Cylinder { c, a, r } => {
            let e = frame(&a);
            let mut bins = [0u32; 36];
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for i in &idx {
                let q = sub(&w.p[*i as usize], &c);
                let angle = dot(&q, &e.1).atan2(dot(&q, &e.0)).to_degrees() + 180.;
                bins[((angle / 10.) as usize).min(35)] += 1;
                let s = dot(&q, &a);
                lo = lo.min(s);
                hi = hi.max(s);
            }
            let floor = (idx.len() as u32 / 360).max(2);
            coverage = bins.iter().filter(|b| **b >= floor).count() as f64 * 10.;
            span = (lo, hi);
            if coverage < 100. {
                return fail(
                    Reason::ShortArc,
                    format!("covers {coverage:.0} deg of arc; 100 deg are needed to fix a radius"),
                );
            }
            if r * (1. - (coverage.to_radians() / 4.).cos()) < 2. * par.tol && coverage < 180. {
                return fail(
                    Reason::ShallowArc,
                    "arc is too shallow against the tolerance to tell a cylinder from a plane".into(),
                );
            }
            if hi - lo < 3. * w.cell {
                return fail(
                    Reason::ShortAxis,
                    format!("only {:.4} long along the axis, under 3 voxels", hi - lo),
                );
            }
            let (sigma_r, sigma_axis) =
                (fit.sigma_size * inflation, (fit.sigma_angle * inflation).to_degrees());
            if sigma_r > MAX_RADIUS_SIGMA * r || sigma_axis > MAX_AXIS_SIGMA_DEG {
                return fail(Reason::UncertainFit, format!("radius {r:.4} +- {sigma_r:.4} and axis +- {sigma_axis:.2} deg are not pinned down: a radius must be known to {:.0}% and an axis to {MAX_AXIS_SIGMA_DEG} deg", MAX_RADIUS_SIGMA * 100.));
            }
            if let Some(flat) = fit_plane(&positions(w, &idx)) {
                if flat.rms <= 1.5 * fit.rms {
                    return fail(Reason::PlaneExplains, "a plane explains the same points as well".into());
                }
            }
        }
        Shape::Sphere { c, r } => {
            let mut bins = [0u32; 128];
            for i in &idx {
                let q = sub(&w.p[*i as usize], &c);
                let z = ((q[2] / r).clamp(-1., 1.) + 1.) * 4.;
                let az = (q[1].atan2(q[0]).to_degrees() + 180.) / 22.5;
                bins[(z as usize).min(7) * 16 + (az as usize).min(15)] += 1;
            }
            coverage = bins.iter().filter(|b| **b >= 2).count() as f64 / 128.;
            if coverage < 0.12 {
                return fail(
                    Reason::LowCoverage,
                    format!("covers {:.0}% of the sphere; 12% is needed to fix a radius", coverage * 100.),
                );
            }
            let sigma_r = fit.sigma_size * inflation;
            if sigma_r > MAX_RADIUS_SIGMA * r {
                return fail(
                    Reason::UncertainFit,
                    format!(
                        "radius {r:.4} +- {sigma_r:.4} is not pinned down: a radius must be known to {:.0}%",
                        MAX_RADIUS_SIGMA * 100.
                    ),
                );
            }
        }
    }
    let contrast = contrast(w, &idx, &fit.shape, par.tol);
    if contrast < 0.6 {
        return fail(
            Reason::LowContrast,
            format!(
            "only {:.0}% of the nearby points within 3 tolerances lie within 1: rough ground, not a surface",
            contrast * 100.
        ),
        );
    }
    Ok(Found { fit, idx, correlation, inflation, contrast, coverage, span, normal_spread })
}

fn collect(w: &Work, pool: &[u32], banned: &[bool], shape: &Shape, tol: f64, cos_min: f64) -> Vec<u32> {
    pool.par_iter()
        .copied()
        .filter(|i| !banned[*i as usize] && shape.fits(&w.p[*i as usize], &w.n[*i as usize], tol, cos_min))
        .collect()
}

pub fn detect(w: &Work, par: &Params) -> (Vec<Found>, Vec<Rejected>) {
    let d = detect_inner(w, par, Tolerance::Explicit);
    (d.found, d.rejected)
}

pub(super) struct Detection {
    pub found: Vec<Found>,
    pub rejected: Vec<Rejected>,
    pub stop: SearchStop,
}

pub(super) fn search(w: &Work, par: &Params, automatic: bool) -> Detection {
    detect_inner(w, par, if automatic { Tolerance::Automatic } else { Tolerance::Explicit })
}

#[derive(Clone, Copy)]
enum Tolerance {
    Explicit,
    Automatic,
}

fn detect_inner(w: &Work, par: &Params, mode: Tolerance) -> Detection {
    let n = w.len();
    let mut active = vec![true; n];
    let mut banned = [vec![false; n], vec![false; n], vec![false; n]];
    let mut rng = Rng::new(par.seed);
    let levels = ((w.extent / w.cell).log2().ceil() as u32).clamp(2, 14);
    let radii = (2. * w.cell, 2. * w.extent);
    let mut found = vec![];
    let mut rejected: Vec<Rejected> = vec![];
    let mut small = undersized::Patches::new(n, par.min_inliers);
    let mut stall = 0;
    let (mut stop, mut rounds) = (StopReason::RoundLimit, 0);
    for _round in 0..MAX_ROUNDS {
        let pool: Vec<u32> = (0..n as u32).filter(|i| active[*i as usize]).collect();
        if pool.len() < par.min_inliers {
            stop = StopReason::Exhausted;
            break;
        }
        rounds += 1;
        let pick = |rng: &mut Rng, len: usize| ((rng.next_f64() * len as f64) as usize).min(len - 1);
        let sample: Vec<u32> = if pool.len() <= 12_000 {
            pool.clone()
        } else {
            (0..12_000).map(|_| pool[pick(&mut rng, pool.len())]).collect()
        };
        let scale = pool.len() as f64 / sample.len() as f64;
        let mut candidates: Vec<Shape> = vec![];
        for _ in 0..2500 * (1 + stall) {
            let i = pool[pick(&mut rng, pool.len())] as usize;
            let shift = 3 * (1 + pick(&mut rng, levels as usize) as u32);
            let prefix = w.key[i] >> shift;
            let lo = w.key.partition_point(|k| (*k >> shift) < prefix);
            let hi = w.key.partition_point(|k| (*k >> shift) <= prefix);
            let mut other = [i; 2];
            for slot in 0..2 {
                for _ in 0..6 {
                    let j = lo + pick(&mut rng, hi - lo);
                    if active[j] && j != i && j != other[0] {
                        other[slot] = j;
                        break;
                    }
                }
            }
            if other[0] == i || other[1] == i {
                continue;
            }
            let p = [&w.p[i], &w.p[other[0]], &w.p[other[1]]];
            let nr = [&w.n[i], &w.n[other[0]], &w.n[other[1]]];
            if !banned[0][i] {
                candidates.extend(plane_from(p, nr, par.cos_strict));
            }
            if !banned[1][i] {
                candidates.extend(cylinder_from(p, nr, par.tol, par.cos_strict, radii));
            }
            if !banned[2][i] {
                candidates.extend(sphere_from(p, nr, par.tol, par.cos_strict, radii));
            }
        }
        // Gather each random sample once per round instead of chasing two
        // indices and a ban mask for every hypothesis. Repeated draws retain
        // their weight. The original sample length still sets the threshold.
        let draws: [Vec<(V3, V3)>; 3] = std::array::from_fn(|kind| {
            if !candidates.iter().any(|shape| shape.kind() == kind) {
                return Vec::new();
            }
            sample
                .iter()
                .filter_map(|&id| {
                    let i = id as usize;
                    (!banned[kind][i]).then(|| (w.p[i], w.n[i]))
                })
                .collect()
        });
        let mut scored: Vec<(usize, usize)> = candidates
            .par_iter()
            .enumerate()
            .map(|(c, shape)| {
                let points = &draws[shape.kind()];
                let score = match shape {
                    Shape::Plane { n, d } => points
                        .iter()
                        .filter(|(p, normal)| {
                            ((dot(n, p) - d).abs() <= par.tol) & (dot(n, normal).abs() >= par.cos_strict)
                        })
                        .count(),
                    _ => points.iter().filter(|(p, n)| shape.fits(p, n, par.tol, par.cos_strict)).count(),
                };
                (score, c)
            })
            .filter(|(score, _)| *score as f64 * scale >= 0.4 * par.min_inliers as f64 && *score >= 6)
            .collect();
        scored.sort_unstable_by(|a, b| b.cmp(a));
        let mut shortlist = vec![];
        let mut taken = [0; 3];
        for (_, c) in &scored {
            let kind = candidates[*c].kind();
            if taken[kind] < 6 {
                taken[kind] += 1;
                shortlist.push(candidates[*c]);
            }
        }
        let patches: Vec<(usize, Shape, Vec<u32>)> = shortlist
            .par_iter()
            .map(|shape| {
                let ban = &banned[shape.kind()];
                let first = collect(w, &pool, ban, shape, par.tol, par.cos_strict);
                let better = refit(shape, &positions(w, &first)).map_or(*shape, |f| f.shape);
                let patch = largest_component(w, &collect(w, &pool, ban, &better, par.tol, par.cos_strict));
                (patch.len(), better, patch)
            })
            .collect();
        let (measured, undersized): (Vec<_>, Vec<_>) =
            patches.into_iter().partition(|m| m.0 >= par.min_inliers);
        let best_of = |kind: usize| measured.iter().filter(|m| m.1.kind() == kind).max_by_key(|m| m.0);
        let (plane, cylinder, sphere) = (best_of(0), best_of(1), best_of(2));
        let size = |m: Option<&(usize, Shape, Vec<u32>)>| m.map_or(0., |m| m.0 as f64);
        let curved = if size(sphere) > size(cylinder) { sphere } else { cylinder };
        let winner = if plane.is_some() && size(plane) >= 0.85 * size(curved) { plane } else { curved };
        let Some((_, shape, patch)) = winner else {
            small.record(w, undersized);
            stall += 1;
            if stall >= MAX_STALLS {
                stop = StopReason::Stalled;
                break;
            }
            continue;
        };
        stall = 0;
        let kind = shape.kind();
        let mut shape = *shape;
        let mut patch = patch.clone();
        let mut last = None;
        for _ in 0..4 {
            let Some(fit) = refit(&shape, &positions(w, &patch)) else { break };
            shape = fit.shape;
            let next =
                largest_component(w, &collect(w, &pool, &banned[kind], &shape, par.tol, par.cos_loose));
            if next.len() < 10 {
                break;
            }
            patch = next;
            last = refit(&shape, &positions(w, &patch));
            if let Some(f) = &last {
                shape = f.shape;
            }
        }
        let verdict = match last {
            Some(fit) => {
                let final_patch = largest_component(
                    w,
                    &collect(w, &pool, &banned[kind], &fit.shape, par.tol, par.cos_loose),
                );
                match refit(&fit.shape, &positions(w, &final_patch)) {
                    Some(f) => {
                        patch = final_patch;
                        recovery::validate_patch(mode, w, par, &pool, &banned[kind], f, &patch)
                    }
                    None => Err(refinement_failed(patch.len(), fit.rms)),
                }
            }
            None => Err(refinement_failed(patch.len(), 0.)),
        };
        match verdict {
            Ok(f) => {
                for i in &f.idx {
                    active[*i as usize] = false;
                }
                found.push(f);
            }
            Err((code, reason, inliers, rms)) => {
                for i in &patch {
                    banned[kind][*i as usize] = true;
                }
                rejected.push(Rejected { kind: KINDS[kind], code, reason, inliers, rms });
            }
        }
    }
    fragments::merge(w, par, &mut found);
    rejected.extend(small.into_rejected(&active));
    let remaining_points = active.iter().filter(|a| **a).count();
    Detection { found, rejected, stop: SearchStop { reason: stop, rounds, remaining_points } }
}

fn refinement_failed(inliers: usize, rms: f64) -> Failure {
    (Reason::RefinementFailed, "least-squares refinement failed".to_string(), inliers, rms)
}
