//! Photometric fit of the one surface normal shared by all views of a track.

use super::kernel::{Filter, Level, Patch, Search};
use super::surface::{basis, Plane};
use super::{Context, Model, Sighting, MAX_SHIFT};
use crate::geom::{add, dist2, dot, sub, unit, V2, V3};

const MIN_FACING: f64 = 0.2;
const VIEWS: usize = 4;
const ROUNDS: usize = 4;
const FIRST_STEP: f64 = 0.3;
const SHRINK: f64 = 0.55;
/// Correlation gain another candidate needs to replace the current prior.
const SWITCH_GAIN: f64 = 0.005;
const SEARCH: Search = Search { level: Level::Fine, filter: Filter::Bilinear, iters: 6, tolerance: 0.03 };

#[derive(Clone, Copy)]
struct Candidate {
    score: f64,
    normal: V3,
    /// Where each scored view aligned, reused as the start of later trials.
    seeds: [V2; VIEWS],
}

/// Up to `VIEWS` sightings spread over the baseline, widest first.
fn spread<'s, 'a>(cx: &Context, m: &Model, others: &'s [Sighting<'a>]) -> Vec<&'s Sighting<'a>> {
    let mut wide: Vec<(f64, &Sighting)> =
        others.iter().map(|s| (dot(&unit(&sub(&cx.centers[s.cam], &m.x)), &m.toward_camera), s)).collect();
    wide.sort_by(|a, b| a.0.total_cmp(&b.0));
    let stride = (wide.len() / VIEWS).max(1);
    wide.iter().step_by(stride).take(VIEWS).map(|w| w.1).collect()
}

fn evaluate(
    m: &Model,
    views: &[&Sighting],
    normal: V3,
    mut seeds: [V2; VIEWS],
    scratch: &mut Patch,
) -> Candidate {
    let mut score = f64::NEG_INFINITY;
    if dot(&normal, &m.toward_camera) >= MIN_FACING {
        score = 0.0;
        if let Some(plane) = Plane::new(&m.reference, &normal) {
            for (s, seed) in views.iter().zip(&mut seeds) {
                let hit =
                    plane.warp(&s.jac).and_then(|w| m.fine.align(&s.view.pyr, *seed, &w, SEARCH, scratch));
                if let Some((q, ncc)) = hit.filter(|h| dist2(&h.0, &s.px) < MAX_SHIFT) {
                    score += ncc;
                    *seed = q;
                }
            }
            score /= views.len() as f64;
        }
    }
    Candidate { score, normal, seeds }
}

/// Pick the best of the current normal and `candidates`, then climb the mean
/// correlation with shrinking tilts.
pub(super) fn fit(cx: &Context, m: &mut Model, others: &[Sighting], candidates: &[V3]) {
    let views = spread(cx, m, others);
    if views.is_empty() {
        return;
    }
    let mut scratch = Patch::default();
    let mut seeds = [[0.0; 2]; VIEWS];
    for (seed, s) in seeds.iter_mut().zip(&views) {
        *seed = s.px;
    }
    let mut best = evaluate(m, &views, m.normal, seeds, &mut scratch);
    for &c in candidates {
        if dot(&c, &best.normal) > 1.0 - 1e-9 {
            continue;
        }
        let trial = evaluate(m, &views, c, best.seeds, &mut scratch);
        if trial.score > best.score + SWITCH_GAIN {
            best = trial;
        }
    }
    let mut step = FIRST_STEP;
    for _ in 0..ROUNDS {
        let base = best;
        let (e1, e2) = basis(&base.normal);
        for (e, k) in [(e1, step), (e1, -step), (e2, step), (e2, -step)] {
            let trial = evaluate(m, &views, unit(&add(&base.normal, &e, k)), base.seeds, &mut scratch);
            if trial.score > best.score {
                best = trial;
            }
        }
        step *= SHRINK;
    }
    m.normal = best.normal;
}
