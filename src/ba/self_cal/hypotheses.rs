//! Compare reconstructions grown independently from different focal seeds or
//! initial pairs.
//!
//! Each reconstruction keeps the tracks that suit its own lens and poses, so
//! inlier counts and fitted residuals favour whichever start was most
//! permissive. Hypotheses are instead scored on one common set of raw tracks
//! that none of them saw. A track a hypothesis cannot predict costs the same
//! capped amount for all of them.
use super::fit::*;
use super::{FocalHypothesis, FocalPrior, LensCalibration};
use crate::ba::physical_lens::PhysicalLens;
use crate::ba::{fix_gauge, BaCamera, BaProblem, RobustLoss};
use crate::scheduler::prelude::*;

/// Seed spacing in log focal length. Neighbouring seeds overlap in reach.
const SEED_RATIO: f64 = 1.6;
const FIRST_SEED: f64 = 0.5;
const SEEDS: usize = 6;
const FIT_TRACKS: usize = 3000;
const SCORE_HUBER: f64 = 1.0;
const SCORE_CAP: f64 = 6.0;
/// Hypotheses this close in log focal length describe one basin.
const SAME_BASIN: f64 = 0.02;
const HOLD_EVERY: u64 = 5;
const MAX_HELD_OUT: usize = 3000;
const MIN_HELD_OUT: usize = 60;
/// Evidence a rival start needs to replace the first one.
const RIVAL_Z: f64 = 3.0;
const RIVAL_GAIN: f64 = 0.05;

/// Focal seeds over the long image side, spanning the admissible range.
/// A supplied prior confines them to its neighbourhood.
pub(crate) fn focal_seeds(extra: &[f64], prior: Option<(f64, f64)>) -> Vec<f64> {
    let ph = PhysicalLens::new(1.0, 1.0);
    if let Some((f, sigma)) = prior {
        let spread = (2.0 * sigma).min(0.4);
        let mut seeds = vec![ph.clamp_focal(f)];
        if spread > 0.05 {
            seeds.extend([ph.clamp_focal(f * (-spread).exp()), ph.clamp_focal(f * spread.exp())]);
        }
        return seeds;
    }
    let mut seeds: Vec<f64> = extra.iter().map(|&f| ph.clamp_focal(f)).collect();
    for i in 0..SEEDS {
        let f = FIRST_SEED * SEED_RATIO.powi(i as i32);
        if seeds.iter().all(|s| (s / f).ln().abs() > 0.2) {
            seeds.push(f);
        }
    }
    seeds.sort_by(f64::total_cmp);
    seeds.dedup_by(|a, b| (*a / *b).ln().abs() < 0.05);
    seeds
}

/// Which raw tracks to withhold from growth. Only tracks of three or more
/// views can be predicted. Empty when the capture is too sparse to spare any.
pub(crate) fn hold_out(lengths: &[usize]) -> Vec<bool> {
    let eligible = lengths.iter().filter(|&&n| n >= 3).count();
    let every = HOLD_EVERY.max(eligible.div_ceil(MAX_HELD_OUT) as u64);
    let mask: Vec<bool> = lengths.iter().enumerate().map(|(i, &n)| n >= 3 && mix(i) % every == 0).collect();
    if mask.iter().filter(|&&m| m).count() < MIN_HELD_OUT {
        return Vec::new();
    }
    mask
}

/// A raw track: frame index and pixel per observation.
pub(crate) type RawTrack = Vec<(usize, [f64; 2])>;

/// One grown reconstruction. `camera_of[frame]` indexes `problem.cameras`.
pub(crate) struct Grown {
    /// Seed over the long image side.
    pub seed: f64,
    pub problem: BaProblem,
    pub camera_of: Vec<Option<usize>>,
}

pub(crate) struct Comparison {
    pub winner: usize,
    pub problem: BaProblem,
    pub calibration: Vec<LensCalibration>,
}

/// How the lenses of grown reconstructions are treated.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Lenses {
    /// Supplied intrinsics stay as they are.
    Held,
    /// Unknown lenses are released, under an optional prior.
    Free(Option<FocalPrior>),
}

fn refine(g: &Grown, dims: &[(f64, f64)], lenses: Lenses) -> BaProblem {
    let mut p = sample(&g.problem, FIT_TRACKS);
    let mut views = vec![0usize; p.lenses.len()];
    for c in &p.cameras {
        views[c.lens] += 1;
    }
    if let Lenses::Free(prior) = lenses {
        for (i, l) in p.lenses.iter_mut().enumerate() {
            let ph = PhysicalLens::new(dims[i].0, dims[i].1);
            let mut free = [false; 7];
            free[0] = views[i] >= 3;
            free[3] = views[i] >= 3;
            *l = bounded_lens(&ph, ph.admit(&l.p), free, 1.0, prior);
        }
    }
    for c in &mut p.cameras {
        c.fixed = false;
        c.fixed_t = [false; 3];
    }
    fix_gauge(&mut p, 0);
    fit_with(&mut p, 20, RobustLoss::Huber(3.0));
    fit_with(&mut p, 30, RobustLoss::Cauchy(1.5));
    let mut q = gate(&p, 4.0);
    if q.points.len() * 2 > p.points.len() && per_camera(&q).iter().all(|&n| n >= 8) {
        let nv = noise_var(&q);
        for ph in q.lenses.iter_mut().filter_map(|l| l.physical.as_mut()) {
            ph.noise_var = nv;
        }
        settle(&mut q, 4);
        p = q;
    }
    p
}

/// Prediction cost and mean squared error of one raw track. Each scored
/// observation is predicted from the others. Unregistered frames and failed
/// fits cost the cap.
fn track_score(p: &BaProblem, camera_of: &[Option<usize>], track: &RawTrack) -> (f64, f64) {
    let n = track.len();
    let slots: Vec<usize> = if n <= 4 { (0..n).collect() } else { (0..4).map(|k| k * (n - 1) / 3).collect() };
    let ray = |i: usize| -> Option<Ray<'_>> {
        let c: &BaCamera = p.cameras.get((*camera_of.get(track[i].0)?)?)?;
        Some((c, &p.lenses[c.lens], track[i].1))
    };
    let rays: Vec<Option<Ray<'_>>> = (0..n).map(ray).collect();
    let (mut cost, mut sq) = (0.0, 0.0);
    for &skip in &slots {
        let e = rays[skip].map_or(f64::INFINITY, |target| {
            let rest: Vec<Ray<'_>> =
                rays.iter().enumerate().filter(|&(i, _)| i != skip).filter_map(|(_, r)| *r).collect();
            robust_point(&rest).map_or(f64::INFINITY, |x| pixel_error(target, &x))
        });
        cost += capped_cost(e, SCORE_HUBER, SCORE_CAP);
        sq += if e.is_nan() { SCORE_CAP } else { e.min(SCORE_CAP) }.powi(2);
    }
    let m = slots.len().max(1) as f64;
    (cost / m, sq / m)
}

/// Triangulate, discarding gross outliers of a raw track.
fn robust_point(rays: &[Ray<'_>]) -> Option<[f64; 3]> {
    let x = triangulate(rays)?;
    if rays.len() < 3 {
        return Some(x);
    }
    let kept: Vec<Ray<'_>> =
        rays.iter().copied().filter(|&r| pixel_error(r, &x) <= 2.0 * SCORE_CAP).collect();
    if kept.len() >= 2 && kept.len() < rays.len() {
        triangulate(&kept).or(Some(x))
    } else {
        Some(x)
    }
}

/// A refined hypothesis and its held-out scores.
struct Scored {
    problem: BaProblem,
    costs: Vec<f64>,
    cost: f64,
    rms_px: f64,
}

fn score_all(grown: &[Grown], held_out: &[RawTrack], dims: &[(f64, f64)], lenses: Lenses) -> Vec<Scored> {
    grown
        .par_iter()
        .map(|g| {
            let problem = refine(g, dims, lenses);
            let scores: Vec<(f64, f64)> =
                held_out.par_iter().map(|t| track_score(&problem, &g.camera_of, t)).collect();
            let (costs, sq): (Vec<f64>, Vec<f64>) = scores.into_iter().unzip();
            Scored { problem, cost: mean(&costs), rms_px: mean(&sq).sqrt(), costs }
        })
        .collect()
}

fn cheapest(scored: &[Scored]) -> Option<usize> {
    (0..scored.len()).min_by(|&a, &b| {
        scored[a]
            .cost
            .total_cmp(&scored[b].cost)
            .then(scored[b].problem.cameras.len().cmp(&scored[a].problem.cameras.len()))
    })
}

fn raw_clusters(held_out: &[RawTrack], ph: &PhysicalLens) -> Vec<usize> {
    held_out.iter().map(|t| t.get(t.len() / 2).map_or(0, |o| cluster_of(ph, o.1))).collect()
}

/// The choice among starts grown under one held lens.
pub(crate) struct StartChoice {
    pub winner: usize,
    pub problem: BaProblem,
    /// Held-out RMS prediction error of each start, in pixels.
    pub rms_px: Vec<f64>,
}

/// Compare starts grown under held lenses. The first start stands unless a
/// rival predicts the held-out tracks clearly better.
pub(crate) fn compare_starts(
    grown: &[Grown],
    held_out: &[RawTrack],
    dims: &[(f64, f64)],
) -> Option<StartChoice> {
    let mut scored = score_all(grown, held_out, dims, Lenses::Held);
    let best = cheapest(&scored)?;
    let (w, h) = *dims.first()?;
    let (gain, se) = clustered_gain(
        &scored[0].costs,
        &scored[best].costs,
        &raw_clusters(held_out, &PhysicalLens::new(w, h)),
    );
    let clear = gain > RIVAL_Z * se && gain > RIVAL_GAIN * scored[0].cost;
    let winner = if clear { best } else { 0 };
    let rms_px = scored.iter().map(|s| s.rms_px).collect();
    Some(StartChoice { winner, problem: scored.swap_remove(winner).problem, rms_px })
}

fn uses(p: &BaProblem, lens: usize) -> bool {
    p.cameras.iter().any(|c| c.lens == lens)
}

/// Focal disagreement with rivals that the held-out tracks cannot reject.
fn disagreement(scored: &[Scored], winner: usize, lens: usize, cluster: &[usize]) -> f64 {
    let best = &scored[winner];
    let mut out = 0.0f64;
    for (i, s) in scored.iter().enumerate() {
        if i == winner || !uses(&s.problem, lens) {
            continue;
        }
        let gap = (s.problem.lenses[lens].p[0] / best.problem.lenses[lens].p[0]).ln().abs();
        if gap < SAME_BASIN {
            continue;
        }
        // Two equally supported answers `gap` apart have a spread of gap / 2.
        // The rival's weight fades as the evidence against it grows.
        let (loss, se) = clustered_gain(&s.costs, &best.costs, cluster);
        let z = loss / se.max(1e-12);
        out = out.max(0.5 * gap * (-0.25 * z * z).exp());
    }
    out
}

/// Rank grown hypotheses. `dims` and the lenses of every problem follow
/// `sfm::lens_groups`.
pub(crate) fn compare(
    grown: &[Grown],
    held_out: &[RawTrack],
    dims: &[(f64, f64)],
    prior: Option<FocalPrior>,
) -> Option<Comparison> {
    let mut scored = score_all(grown, held_out, dims, Lenses::Free(prior));
    let winner = cheapest(&scored)?;
    let mut calibration = Vec::new();
    for (lens, &(w, h)) in dims.iter().enumerate() {
        if !uses(&scored[winner].problem, lens) {
            continue;
        }
        let ph = PhysicalLens::new(w, h);
        let mut hypotheses: Vec<FocalHypothesis> = grown
            .iter()
            .zip(&scored)
            .enumerate()
            .filter(|(_, (_, s))| uses(&s.problem, lens))
            .map(|(i, (g, s))| FocalHypothesis {
                seed_px: g.seed * ph.side(),
                focal_px: s.problem.lenses[lens].p[0],
                registered: g.problem.cameras.len(),
                held_out_px: (!held_out.is_empty()).then_some(s.rms_px),
                selected: i == winner,
            })
            .collect();
        hypotheses.sort_by(|a, b| a.seed_px.total_cmp(&b.seed_px));
        let mut c = LensCalibration::pending(lens, &ph, scored[winner].problem.lenses[lens].p[0], prior);
        c.parts.hypotheses = disagreement(&scored, winner, lens, &raw_clusters(held_out, &ph));
        c.hypotheses = hypotheses;
        calibration.push(c);
    }
    Some(Comparison { winner, problem: scored.swap_remove(winner).problem, calibration })
}
