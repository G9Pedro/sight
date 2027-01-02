//! Release distortion and centre terms only when the evidence supports them.
//!
//! Selection starts from a centred pinhole. A richer model is accepted when
//! its new term is determined by the data under cluster-robust covariance and
//! predicts whole held-out tracks better than the simpler model.
use super::fit::*;
use super::{FocalPrior, FOCAL_SIGMA_LIMIT};
use crate::ba::physical_lens::{PhysicalLens, NOMINAL_SIGMA};
use crate::ba::schur::{lens_covariance, LensCovariance};
use crate::ba::{BaLens, BaObs, BaProblem};
use crate::scheduler::prelude::*;

const FOLDS: usize = 3;
const SCORED: usize = 4;
const MIN_HELD_OUT: usize = 100;
/// A term is determined when its sigma is below this share of the nominal spread.
const DETERMINED: f64 = 0.25;
const MIN_Z: f64 = 2.5;
const MIN_GAIN: f64 = 0.002;

/// Candidate terms in trial order: (index in the lens, name).
const TERMS: [(usize, &str); 4] = [(3, "k1"), (1, "cx"), (2, "cy"), (4, "k2")];

/// The lens under selection and what stays fixed around it.
#[derive(Clone, Copy)]
pub(super) struct Subject {
    pub lens: usize,
    pub ph: PhysicalLens,
    pub noise_var: f64,
    pub prior: Option<FocalPrior>,
}

impl Subject {
    pub fn make(&self, p: [f64; 7], free: [bool; 7]) -> BaLens {
        bounded_lens(&self.ph, p, free, self.noise_var, self.prior)
    }

    pub fn covariance(&self, p: &BaProblem, cluster: &[usize]) -> Option<LensCovariance> {
        lens_covariance(p, self.lens, HUBER, cluster).filter(|c| c.formal[0] > 0.0 && c.robust[0].is_finite())
    }
}

#[derive(Clone)]
struct Fold {
    train: BaProblem,
    test: Vec<Vec<BaObs>>,
}

/// Folds over whole tracks long enough to carry redundancy.
fn make_folds(work: &BaProblem, lens: usize) -> Vec<Fold> {
    let tracks = tracks_of(work);
    (0..FOLDS)
        .map(|fold| {
            let mut support = per_camera(work);
            let mut mask = vec![true; tracks.len()];
            let mut test = Vec::new();
            for (i, t) in tracks.iter().enumerate() {
                if t.len() >= 3
                    && mix(i) % FOLDS as u64 == fold as u64
                    && t.iter().any(|o| work.cameras[o.cam].lens == lens)
                    && t.iter().all(|o| support[o.cam] > 30)
                {
                    for o in t {
                        support[o.cam] -= 1;
                    }
                    mask[i] = false;
                    test.push(t.clone());
                }
            }
            Fold { train: subset(work, &mask).0, test }
        })
        .collect()
}

/// Prediction cost of each held-out track: triangulate without one
/// observation and score that observation, for a few observations per track.
fn cross_validate(folds: &[Fold]) -> Vec<f64> {
    let mut out = Vec::new();
    for f in folds {
        let p = &f.train;
        let ray = |o: &BaObs| -> Ray<'_> {
            let c = &p.cameras[o.cam];
            (c, &p.lenses[c.lens], o.px)
        };
        let costs: Vec<f64> = (0..f.test.len())
            .into_par_iter()
            .map(|i| {
                let t = &f.test[i];
                let m = SCORED.min(t.len());
                let total: f64 = (0..m)
                    .map(|j| {
                        let skip = (i + j * t.len() / m) % t.len();
                        let rest: Vec<Ray<'_>> =
                            t.iter().enumerate().filter(|&(o, _)| o != skip).map(|(_, o)| ray(o)).collect();
                        let e = triangulate(&rest).map_or(f64::INFINITY, |x| pixel_error(ray(&t[skip]), &x));
                        capped_cost(e, HUBER, 6.0 * HUBER)
                    })
                    .sum();
                total / m as f64
            })
            .collect();
        out.extend(costs);
    }
    out
}

#[derive(Clone, Copy, PartialEq)]
enum Pass {
    /// Terms clearly nonzero that improve held-out prediction.
    Strict,
    /// Weak but determined terms, kept under their prior unless prediction worsens.
    Shrink,
}

struct State {
    work: BaProblem,
    cov: LensCovariance,
    folds: Vec<Fold>,
    score: Vec<f64>,
}

struct Trial {
    term: (usize, &'static str),
    gain: f64,
    state: State,
}

struct Selector<'a> {
    subject: Subject,
    cluster: &'a [usize],
}

impl Selector<'_> {
    fn supported(&self, pass: Pass, k: usize, q: &[f64; 7], c: &LensCovariance) -> bool {
        let ph = &self.subject.ph;
        let (v, s) = (q[k].abs(), c.robust[k]);
        if s >= DETERMINED * NOMINAL_SIGMA[k] || ph.at_bound(q, k) || c.robust[0] > FOCAL_SIGMA_LIMIT {
            return false;
        }
        match pass {
            Pass::Strict => v > 3.0 * s,
            Pass::Shrink => {
                let unit = if k <= 2 { ph.side() } else { ph.half_diagonal() };
                v > s && v <= 3.0 * s && v * unit > 1.0
            }
        }
    }

    fn trial(&self, from: &State, term: (usize, &'static str), pass: Pass) -> Option<Trial> {
        let (k, lens) = (term.0, self.subject.lens);
        let mut free = from.work.lenses[lens].free;
        free[k] = true;
        let mut work = from.work.clone();
        work.lenses[lens] = self.subject.make(work.lenses[lens].p, free);
        fit(&mut work, 30);
        let cov = self.subject.covariance(&work, self.cluster)?;
        if !self.supported(pass, k, &self.subject.ph.encode(&work.lenses[lens].p), &cov) {
            return None;
        }
        let mut folds = from.folds.clone();
        for f in &mut folds {
            f.train.lenses[lens] = self.subject.make(f.train.lenses[lens].p, free);
            fit(&mut f.train, 20);
        }
        let score = cross_validate(&folds);
        // The gain of a radial term concentrates at the image edge by
        // construction, so correlation enters through the design effect.
        let (gain, se) = paired_gain(&from.score, &score, cov.design(k).min(3.0));
        let z = gain / se.max(1e-12);
        let ok = match pass {
            Pass::Strict => z > MIN_Z && gain / mean(&from.score).max(1e-12) > MIN_GAIN,
            Pass::Shrink => z > -1.0,
        };
        ok.then_some(Trial { term, gain, state: State { work, cov, folds, score } })
    }
}

fn open_terms(free: [bool; 7]) -> Vec<(usize, &'static str)> {
    TERMS.iter().copied().filter(|&(k, _)| !free[k] && (k != 4 || free[3])).collect()
}

pub(super) struct Selected {
    pub work: BaProblem,
    pub cov: LensCovariance,
    pub model: String,
}

/// Greedily extend the fitted pinhole model in `work`.
pub(super) fn select(subject: Subject, work: BaProblem, cov: LensCovariance, cluster: &[usize]) -> Selected {
    let lens = subject.lens;
    let mut model = String::from("f");
    let mut folds = make_folds(&work, lens);
    if folds.iter().map(|f| f.test.len()).sum::<usize>() < MIN_HELD_OUT {
        return Selected { work, cov, model };
    }
    folds.par_iter_mut().for_each(|f| {
        fit(&mut f.train, 10);
    });
    let score = cross_validate(&folds);
    let mut state = State { work, cov, folds, score };
    let selector = Selector { subject, cluster };
    loop {
        let terms = open_terms(state.work.lenses[lens].free);
        let trials: Vec<Trial> =
            terms.par_iter().filter_map(|&t| selector.trial(&state, t, Pass::Strict)).collect();
        let Some(best) = trials.into_iter().reduce(|a, b| if b.gain > a.gain { b } else { a }) else {
            break;
        };
        model = format!("{model}+{}", best.term.1);
        state = best.state;
    }
    // Modes coupled to a global rotation, such as cy against pitch on one
    // orbit, barely move held-out residuals. When the data determine such a
    // term far better than its prior, the shrunk estimate beats zero.
    for term in TERMS {
        if !open_terms(state.work.lenses[lens].free).contains(&term) {
            continue;
        }
        if let Some(t) = selector.trial(&state, term, Pass::Shrink) {
            model = format!("{model}+{}", t.term.1);
            state = t.state;
        }
    }
    Selected { work: state.work, cov: state.cov, model }
}
