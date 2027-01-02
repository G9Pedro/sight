//! A verdict for each measurement: `observed`, `prior-dominated` or
//! `unobservable`.
//!
//! The solver's own guesses are left out. A measurement is unobservable
//! when the remaining evidence leaves its error beyond a physical tolerance,
//! or when it reads a point whose depth only narrow triangulation supplies.
//! Otherwise it is prior-dominated when stated values supply most of its
//! information.

mod cameras;
mod depth;
mod frame;
mod output;
mod roles;
mod share;
mod system;

pub use cameras::CameraCheck;
pub use depth::MIN_ARC_DEG;

use super::measurement::{Subject, SubjectKind};
use super::Fit;
use crate::geom::RAD;
use crate::linalg::direct::Spectrum;
use crate::scene::MeasureSpec;
use depth::{Depth, Depths, Support};
use share::Comparison;
use system::{Gradient, System, Units};

/// Above this share of information from priors, a measurement is prior-dominated.
pub const PRIOR_SHARE: f64 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Observed,
    PriorDominated,
    Unobservable,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Status::Observed => "observed",
            Status::PriorDominated => "prior-dominated",
            Status::Unobservable => "unobservable",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Verdict {
    pub status: Status,
    /// Why the measurement is not plainly observed.
    pub reason: Option<String>,
    /// Share of the information that priors supply.
    pub prior_share: Option<f64>,
    /// The priors the measurement rests on.
    pub priors: Vec<String>,
    /// Narrowest crossing angle among the points read.
    pub arc_deg: Option<f64>,
    /// Largest tolerable error, in the measurement's unit.
    limit: f64,
}

impl Verdict {
    fn new(status: Status, reason: Option<String>) -> Verdict {
        Verdict { status, reason, prior_share: None, priors: vec![], arc_deg: None, limit: f64::INFINITY }
    }

    fn unobservable(reason: impl Into<String>) -> Verdict {
        Verdict::new(Status::Unobservable, Some(reason.into()))
    }

    /// Withdraw a verdict when the report itself withholds the value.
    pub(crate) fn withhold(&mut self, why: &str) {
        if self.status != Status::Unobservable {
            *self = Verdict { arc_deg: self.arc_deg, limit: self.limit, ..Verdict::unobservable(why) };
        }
    }

    /// Recheck against the error finally reported, which a lens scan may widen.
    pub(crate) fn recheck(&mut self, reported: f64) {
        if reported > self.limit {
            self.withhold(&format!("the reported error is beyond {:.3}", self.limit));
        }
    }

    /// Whether the measurement may back a precision claim.
    pub fn eligible(&self) -> bool {
        self.status == Status::Observed
    }
}

/// Verdicts for every measurement of one fit.
pub struct Verdicts {
    pub verdicts: Vec<Verdict>,
    pub cameras: Vec<CameraCheck>,
    /// Tolerable error of a position, in meters.
    pub tolerance_m: f64,
    rank: Option<Spectrum>,
    weak: Vec<Vec<String>>,
}

struct Reading {
    value: f64,
    widen: f64,
    /// Whether the report withholds a value whose error exceeds twice its size.
    sized: bool,
    gradient: Option<Gradient>,
    subject: Subject,
}

fn read(fit: &Fit, m: &MeasureSpec) -> Option<Reading> {
    let (f, _, widen) = fit.measure_fn(m).ok()?;
    Some(Reading {
        value: f(&fit.p),
        widen,
        sized: ["distance", "diameter", "rise", "height", "length"].contains(&m.kind.as_str()),
        gradient: fit.measurement_gradient(m).ok().map(|g| system::sparse(&g)),
        subject: fit.measurement_subject(m).ok()?,
    })
}

fn tolerance(r: &Reading, units: &Units) -> f64 {
    match r.subject.kind {
        SubjectKind::Angle => RAD,
        SubjectKind::Place => units.extent,
        SubjectKind::Size if r.sized => units.extent.min(2.0 * r.value.abs()),
        SubjectKind::Size => units.extent,
    }
}

fn depths_of<'a>(fit: &'a Fit, depths: &'a Depths, s: &'a Subject) -> Vec<(&'a str, &'a Depth)> {
    let points = s.points.iter().filter_map(|&p| Some((fit.c.refs.get(p)?.as_str(), depths.points.get(p)?)));
    let cylinder =
        s.cylinder.and_then(|i| Some((fit.c.cylinders.get(i)?.name.as_str(), depths.cylinders.get(i)?)));
    points.chain(cylinder).collect()
}

struct Judge<'a> {
    fit: &'a Fit,
    units: &'a Units,
    evidence: Option<System<'a>>,
    comparison: Option<Comparison<'a>>,
    has_priors: bool,
    depths: Depths,
}

impl Judge<'_> {
    fn judge(&self, r: &Reading) -> Verdict {
        let read = depths_of(self.fit, &self.depths, &r.subject);
        let mut verdict = self.decide(r, &read);
        verdict.arc_deg = read.iter().filter_map(|(_, d)| d.arc_deg).reduce(f64::min);
        verdict.limit = tolerance(r, self.units);
        verdict
    }

    fn decide(&self, r: &Reading, read: &[(&str, &Depth)]) -> Verdict {
        if let Some((name, d)) = read.iter().find(|(_, d)| d.support == Support::Free) {
            return Verdict::unobservable(format!(
                "free depth: \"{name}\" is seen over {:.1} deg of arc, under {MIN_ARC_DEG:.0} deg, and nothing else fixes its depth. Give it a plan position (xy control) or a view from further round",
                d.arc_deg.unwrap_or(0.0)
            ));
        }
        let Some(g) = r.gradient.as_ref().filter(|g| !g.is_empty() && r.value.is_finite()) else {
            return Verdict::unobservable("the measurement has no defined error here");
        };
        let Some(evidence) = &self.evidence else {
            return Verdict::unobservable("the evidence could not be analyzed");
        };
        let sigma = (self.fit.vf * evidence.variance(g)).sqrt() * r.widen;
        let limit = tolerance(r, self.units);
        if !(sigma.is_finite() && sigma <= limit) {
            let unit = if r.subject.kind == SubjectKind::Angle { "deg" } else { "m" };
            return Verdict::unobservable(format!(
                "without the solver's guesses the evidence leaves an error beyond {limit:.3} {unit}"
            ));
        }

        let share = match &self.comparison {
            Some(c) => c.share(g),
            None if self.has_priors => {
                return Verdict::unobservable("the share owed to priors could not be analyzed")
            }
            None => 0.0,
        };
        let mut held: Vec<String> = vec![];
        let mut held_arc = f64::INFINITY;
        for (_, d) in read {
            if let Support::Held(names) = &d.support {
                held_arc = held_arc.min(d.arc_deg.unwrap_or(0.0));
                for n in names {
                    if !held.contains(n) {
                        held.push(n.clone());
                    }
                }
            }
        }
        let mut verdict = if !held.is_empty() {
            let why = format!("seen over {held_arc:.1} deg of arc, so depth rests on {}", held.join(", "));
            Verdict { priors: held, ..Verdict::new(Status::PriorDominated, Some(why)) }
        } else if share > PRIOR_SHARE {
            let priors = self.comparison.as_ref().map(|c| c.sources(g, 3)).unwrap_or_default();
            let why =
                format!("priors supply {:.0}% of the information: {}", share * 100.0, priors.join(", "));
            Verdict { priors, ..Verdict::new(Status::PriorDominated, Some(why)) }
        } else {
            Verdict::new(Status::Observed, None)
        };
        verdict.prior_share = Some(share);
        verdict
    }
}

fn weak_names(fit: &Fit, spectrum: &Spectrum) -> Vec<Vec<String>> {
    spectrum
        .modes
        .iter()
        .take(3)
        .map(|(_, mode)| {
            let mut top: Vec<(usize, f64)> = mode.iter().map(|x| x.abs()).enumerate().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            top.into_iter().take(3).map(|(k, _)| fit.prob.param_label(&fit.c, k)).collect()
        })
        .collect()
}

impl Verdicts {
    pub fn of(fit: &Fit, measures: &[MeasureSpec]) -> Verdicts {
        let units = Units::of(fit);
        if measures.is_empty() && !cameras::any_flagged(fit) {
            return Verdicts {
                verdicts: vec![],
                cameras: cameras::check(fit, None),
                tolerance_m: units.extent,
                rank: None,
                weak: vec![],
            };
        }
        let roles = roles::classify(fit);
        let a = system::information(&roles::select(fit, &roles, &units, |_| true), &units);
        let rank = system::physical_rank(&a, &units, 3);
        let weak = rank.as_ref().map(|s| weak_names(fit, s)).unwrap_or_default();
        let evidence = System::from_information(&a, &units);

        let readings: Vec<Option<Reading>> = measures.iter().map(|m| read(fit, m)).collect();
        let subjects = || readings.iter().flatten().map(|r| &r.subject);
        let points: Vec<usize> = subjects().flat_map(|s| s.points.iter().copied()).collect();
        let cylinders: Vec<usize> = subjects().filter_map(|s| s.cylinder).collect();
        let has_priors = !measures.is_empty() && roles.iter().any(|r| r.is_prior());
        let judge = Judge {
            fit,
            units: &units,
            evidence,
            comparison: if has_priors { Comparison::new(fit, &roles, &units) } else { None },
            has_priors,
            depths: depth::survey(fit, &roles, &units, &points, &cylinders),
        };

        let mut checks = cameras::check(fit, judge.evidence.as_ref());
        let verdicts = readings
            .iter()
            .map(|r| {
                let Some(r) = r else { return Verdict::unobservable("unknown measurement") };
                let verdict = judge.judge(r);
                if let (Some(e), Some(g)) = (&judge.evidence, &r.gradient) {
                    if verdict.status != Status::Unobservable {
                        cameras::couple(&mut checks, e, g);
                    }
                }
                verdict
            })
            .collect();
        Verdicts { verdicts, cameras: checks, tolerance_m: units.extent, rank, weak }
    }

    /// Whether a flagged camera leaves the whole solve in doubt: it
    /// contradicts its stated range, its range is undetermined, a
    /// measurement hangs on it, or nothing was cleared.
    pub fn cameras_block(&self) -> bool {
        let mut flagged = self.cameras.iter().filter(|c| c.flag.is_some()).peekable();
        if flagged.peek().is_none() {
            return false;
        }
        self.verdicts.is_empty()
            || self.verdicts.iter().any(|v| v.status == Status::Unobservable)
            || flagged.any(|c| c.contradicts() || !c.determined() || c.coupling > PRIOR_SHARE)
    }
}

impl Fit {
    /// Judge each measurement on its own evidence.
    pub fn assess(&self, measures: &[MeasureSpec]) -> Verdicts {
        Verdicts::of(self, measures)
    }
}
