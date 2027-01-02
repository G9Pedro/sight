//! Start `sight solve` from the cameras of a `model.json` and skip the
//! multistart search when that start fits. See `docs/warm-start.md`.
#[path = "model_start/align.rs"]
mod align;
#[path = "model_start/seed.rs"]
mod seed;
#[path = "model_start/triangulate.rs"]
mod triangulate;
#[path = "model_start/up.rs"]
mod up;
#[path = "model_start/views.rs"]
mod views;

use super::search::Search;
use super::{fit_from, Fit, StartReport, R};
use crate::auto::export::{ModelDocument, MODEL_FILE};
use crate::error::Error;
use crate::json::{json, IndexMap, Value};
use crate::priors::Priors;
use crate::problem::{Compiled, Start};
use crate::scene::{ModelSpec, Scene, State};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Variance factor above which the solver tries further starts.
const MISFIT: f64 = 4.0;

/// The file a model path names: the path itself or `model.json` inside it.
pub fn model_file(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join(MODEL_FILE)
    } else {
        path.to_path_buf()
    }
}

pub fn load(path: &Path) -> R<ModelDocument> {
    ModelDocument::read(&model_file(path))
}

/// A start for `c` in the solver's frame, built from the model's cameras.
/// `frames` maps view names to model frames where names do not match.
pub fn start(c: &Compiled, doc: &ModelDocument, frames: &IndexMap<String, String>) -> R<Start> {
    let list = views::Views::of(c);
    let views = views::convert(&list, doc, &views::pair(&list, doc, frames)?)?;
    seed::build(c, doc, &views).map(|s| s.start).map_err(Error::Geometry)
}

/// Refuse a model that cannot serve the views of `sc`, before it is saved.
pub fn check(sc: &Scene, doc: &ModelDocument, sizes: &IndexMap<String, [f64; 2]>) -> R<()> {
    let mut list = views::Views { views: vec![], specs: vec![], sizes: vec![] };
    for (name, spec) in &sc.views {
        let size = sizes.get(name).ok_or_else(|| format!("view \"{name}\" has no size"))?;
        list.views.push(name);
        list.specs.push(spec);
        list.sizes.push(*size);
    }
    let frames = sc.model.as_ref().map(|m| m.frames.clone()).unwrap_or_default();
    let pairs = views::pair(&list, doc, &frames).map_err(|e| e.context("model"))?;
    views::convert(&list, doc, &pairs).map_err(|e| e.context("model"))?;
    Ok(())
}

pub(super) fn fit(
    sc: &Scene,
    spec: &ModelSpec,
    sizes: &IndexMap<String, [f64; 2]>,
    priors: &Priors,
    warm: Option<&State>,
) -> R<Fit> {
    let clock = Instant::now();
    let c = Compiled::new(sc, sizes, priors)?;
    let doc = load(&spec.resolved())?;
    Job { sc, sizes, priors, warm, clock }.run(&c, &doc, spec)
}

/// Fit `sc` from an in-memory model. `sc.model` may still map views to frames.
pub fn fit_from_model(
    sc: &Scene,
    doc: &ModelDocument,
    sizes: &IndexMap<String, [f64; 2]>,
    priors: &Priors,
) -> R<Fit> {
    let clock = Instant::now();
    let c = Compiled::new(sc, sizes, priors)?;
    let spec = sc.model.clone().unwrap_or_default();
    Job { sc, sizes, priors, warm: sc.state.as_ref(), clock }.run(&c, doc, &spec)
}

fn rejection(fit: &Fit) -> Option<String> {
    if fit.scov.is_none() {
        Some("the fit from the model is not held in every direction".into())
    } else if !fit.vf.is_finite() || fit.vf > MISFIT {
        Some(format!("the fit from the model disagrees with the picks (variance factor {:.1})", fit.vf))
    } else {
        None
    }
}

struct Job<'a> {
    sc: &'a Scene,
    sizes: &'a IndexMap<String, [f64; 2]>,
    priors: &'a Priors,
    warm: Option<&'a State>,
    clock: Instant,
}

impl Job<'_> {
    fn attempt(&self, warm: Option<&State>, search: &mut Search) -> R<Fit> {
        fit_from(self.sc, self.sizes, self.priors, false, warm, search)
    }

    fn finish(&self, mut fit: Fit, report: StartReport) -> Fit {
        fit.start = Some(report);
        fit.ms = self.clock.elapsed().as_secs_f64() * 1000.0;
        fit
    }

    fn run(&self, c: &Compiled, doc: &ModelDocument, spec: &ModelSpec) -> R<Fit> {
        let list = views::Views::of(c);
        let pairs = views::pair(&list, doc, &spec.frames).map_err(|e| e.context("model"))?;
        let views = views::convert(&list, doc, &pairs).map_err(|e| e.context("model"))?;
        let mut report = StartReport {
            model: spec.path.clone(),
            matched: pairs.iter().flatten().count(),
            ..Default::default()
        };
        let mut seeded: Option<Fit> = None;
        let reason = match seed::build(c, doc, &views) {
            Err(why) => why,
            Ok(s) => {
                report.resected = s.resected;
                let mut search = Search::seeded(s.start);
                let attempt = self.attempt(None, &mut search);
                report.starts += search.starts;
                match attempt {
                    Err(e) => format!("the fit from the model failed: {e}"),
                    Ok(fit) => match rejection(&fit) {
                        None => {
                            report.from_model = true;
                            return Ok(self.finish(fit, report));
                        }
                        Some(why) => {
                            seeded = Some(fit);
                            why
                        }
                    },
                }
            }
        };
        report.fallback = Some(reason);
        let mut search = Search::default();
        let cold = self.attempt(self.warm, &mut search);
        report.starts += search.starts;
        let fit = match (cold, seeded) {
            (Ok(cold), Some(s)) if better(&s, &cold) => {
                report.from_model = true;
                s
            }
            (Ok(cold), _) => cold,
            (Err(_), Some(s)) => {
                report.from_model = true;
                s
            }
            (Err(e), None) => return Err(e),
        };
        Ok(self.finish(fit, report))
    }
}

fn better(a: &Fit, b: &Fit) -> bool {
    match (a.scov.is_some(), b.scov.is_some()) {
        (true, false) => true,
        (false, true) => false,
        _ => a.chi2 < b.chi2,
    }
}

impl StartReport {
    pub fn json(&self) -> Value {
        let mut out = json!({
            "from": if self.from_model { "model" } else { "multistart" },
            "multistart": self.fallback.is_some(),
            "starts": self.starts,
            "model": self.model,
            "matchedViews": self.matched,
        });
        if !self.resected.is_empty() {
            out["resectedViews"] = json!(self.resected);
        }
        if let Some(why) = &self.fallback {
            out["fallback"] = json!(why);
        }
        out
    }
}
