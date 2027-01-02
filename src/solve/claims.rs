//! Sub-inch claims. A small `errorM` describes the fit under its own model;
//! `subInchReady` also needs a passing group of independent held-out checks.
#[path = "claims/chi2.rs"]
mod chi2;
#[path = "claims/gate.rs"]
mod gate;
#[path = "claims/graph.rs"]
mod graph;
#[path = "claims/lineage.rs"]
mod lineage;
#[path = "claims/span.rs"]
mod span;
#[path = "claims/subject.rs"]
mod subject;

pub use gate::{Outcome, Verdict, CERTIFY_CHECKS, MAX_REFERENCE_RATIO, MIN_CHECKS};
pub use subject::Quantity;

use super::{evidence, Fit, R};
use crate::json::{json, Value};
use crate::scene::holdout::{CheckSpec, HoldoutSpec, Tier};
use crate::scene::Scene;
use gate::Sample;
use graph::{Reach, Sets};
use lineage::Lineage;
use std::collections::{BTreeMap, HashMap, HashSet};
use subject::{Classified, Subject};

/// One inch in metres: the RMSE a sub-inch claim must meet.
pub const SUB_INCH_M: f64 = 0.0254;
/// The longest check must span this share of a claimed length.
pub const MIN_SPAN_RATIO: f64 = 0.5;

struct Scored<'a> {
    spec: &'a CheckSpec,
    subject: Subject,
    measured: f64,
    sigma: f64,
    gradient: span::Row,
    reach: Option<Reach>,
    /// Why this check cannot serve as independent evidence.
    void: Option<String>,
}

struct Group {
    verdict: Verdict,
    longest: f64,
}

/// Verdicts for every quantity class of one solved scene.
pub struct Claims {
    groups: BTreeMap<Quantity, Group>,
    checks: Vec<Value>,
}

fn invalid(spec: &CheckSpec, why: &str) -> crate::Error {
    crate::Error::InvalidInput(format!("holdout check \"{}\": {why}", spec.what))
}

fn validate(holdout: &HoldoutSpec) -> R<()> {
    let named = |ids: &[String]| !ids.is_empty() && !ids.iter().any(|id| lineage::is_blank(id));
    if !holdout.checks.is_empty() && !named(&holdout.lineage) {
        return Err("holdout.lineage must name the sources behind the fit".into());
    }
    let mut ids = HashSet::new();
    for spec in &holdout.checks {
        if spec.what.trim().is_empty() || spec.cluster.trim().is_empty() {
            return Err(invalid(spec, "what and cluster must not be empty"));
        }
        if !named(&spec.lineage) {
            return Err(invalid(spec, "lineage must name the sources behind the reference"));
        }
        if !spec.expected_m.is_finite()
            || !spec.reference_sigma_m.is_finite()
            || spec.reference_sigma_m <= 0.0
        {
            return Err(invalid(spec, "expectedM must be finite and referenceSigmaM positive"));
        }
        if let Some(id) = &spec.holdout_id {
            if id.trim().is_empty() || !ids.insert(id.trim()) {
                return Err(invalid(spec, "holdoutId must be nonempty and unique"));
            }
        }
    }
    Ok(())
}

fn score<'a>(fit: &Fit, spec: &'a CheckSpec, used: &Lineage) -> R<Scored<'a>> {
    let m = spec.measure();
    let (f, unit, widen) = fit.measure_fn(&m).map_err(|e| e.context("holdout"))?;
    let subject = match Subject::of(fit, &m) {
        Classified::Metric(s) if unit == "m" => s,
        Classified::Unknown => return Err(invalid(spec, "this kind of measurement has no quantity class")),
        _ => return Err(invalid(spec, "only metric quantities can be checked")),
    };
    if spec.expected_m <= 0.0 && matches!(subject.quantity, Quantity::Length | Quantity::Diameter) {
        return Err(invalid(spec, "expectedM must be positive for a length or diameter"));
    }
    let measured = f(&fit.p);
    let g = fit.measurement_gradient(&m).ok();
    let sigma = match (&g, &fit.scov) {
        (Some(g), Some(cov)) => (fit.vf * cov.quad_form(g)).sqrt() * widen,
        _ => f64::NAN,
    };
    let void = used.shared(&spec.lineage).map(|id| format!("shares lineage \"{id}\" with the fit"));
    let gradient = g.map(|g| graph::sparse(&g)).unwrap_or_default();
    Ok(Scored { spec, subject, measured, sigma, gradient, reach: None, void })
}

/// Void checks that the fit's constraints determine or that it cannot express.
fn screen(scene: &Scene, fit: &Fit, checks: &mut [Scored]) {
    let gradients: Vec<_> = checks.iter_mut().map(|c| (c.subject, std::mem::take(&mut c.gradient))).collect();
    let mut reached = graph::reach(scene, fit, &gradients).map(Vec::into_iter);
    for c in checks {
        c.reach = reached.as_mut().and_then(Iterator::next);
        if c.void.is_some() {
            continue;
        }
        let resolved = evidence::resolved(c.measured, c.sigma, c.sigma);
        let why = match &c.reach {
            None => Some("the fit's constraints could not be read"),
            Some(r) if resolved && r.is_fixed() => {
                Some("the fit's own constraints already fix this quantity")
            }
            _ => c
                .subject
                .unsupported(&fit.c)
                .or((!resolved).then_some("the fit does not resolve this quantity")),
        };
        c.void = why.map(str::to_string);
    }
}

/// Assign one group to checks that share a cluster or a landmark, or that
/// the fit's constraints couple.
fn correlate(fit: &Fit, checks: &[&Scored]) -> Vec<usize> {
    let mut sets = Sets::new(checks.len());
    let mut by_cluster = HashMap::new();
    let mut by_landmark = HashMap::new();
    let mut by_param: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, check) in checks.iter().enumerate() {
        let cluster = check.spec.cluster.trim().to_lowercase();
        sets.join(i, *by_cluster.entry(cluster).or_insert(i));
        for r in check.subject.landmarks(fit) {
            sets.join(i, *by_landmark.entry(r).or_insert(i));
        }
        let Some(reach) = &check.reach else { continue };
        let mut near = HashSet::new();
        for k in reach.params() {
            let seen = by_param.entry(k).or_default();
            near.extend(seen.iter().copied());
            seen.push(i);
        }
        for j in near {
            if checks[j].reach.as_ref().is_some_and(|other| reach.couples(other)) {
                sets.join(i, j);
            }
        }
    }
    (0..checks.len()).map(|i| sets.root(i)).collect()
}

fn tier_limit(checks: &[&Scored], quantity: Quantity) -> Option<String> {
    checks.iter().find_map(|c| match c.spec.tier {
        Tier::A => None,
        Tier::B if !quantity.absolute() => None,
        Tier::B => Some(format!("\"{}\": a tier B reference supports relative quantities only", c.spec.what)),
        Tier::C | Tier::D => {
            Some(format!("\"{}\": tier C and D references cannot support sub-inch", c.spec.what))
        }
    })
}

fn voided(checks: &[&Scored]) -> Option<String> {
    let mut seen = HashSet::new();
    checks.iter().find_map(|c| {
        let why = match &c.void {
            Some(why) => why.as_str(),
            None if !seen.insert(c.subject.key()) => "repeats another check",
            None => return None,
        };
        Some(format!("\"{}\": {why}", c.spec.what))
    })
}

fn judge_group(fit: &Fit, quantity: Quantity, checks: &[&Scored]) -> Group {
    if let Some(why) = voided(checks) {
        return Group { verdict: Verdict::inconclusive(0, why), longest: 0.0 };
    }
    let samples: Vec<Sample> = checks
        .iter()
        .zip(correlate(fit, checks))
        .map(|(c, group)| Sample {
            residual: c.measured - c.spec.expected_m,
            sigma: c.sigma,
            reference: c.spec.reference_sigma_m,
            group,
        })
        .collect();
    Group {
        verdict: gate::judge(&samples, SUB_INCH_M, tier_limit(checks, quantity)),
        longest: checks.iter().map(|c| c.spec.expected_m.abs()).fold(0.0, f64::max),
    }
}

fn check_json(c: &Scored) -> Value {
    let mut out = json!({
        "what": c.spec.what,
        "quantity": c.subject.quantity.name(),
        "expectedM": c.spec.expected_m,
        "measuredM": c.measured,
        "sigmaM": c.sigma,
        "referenceSigmaM": c.spec.reference_sigma_m,
        "cluster": c.spec.cluster,
    });
    if let Some(id) = &c.spec.holdout_id {
        out["holdoutId"] = json!(id);
    }
    if let Some(why) = &c.void {
        out["void"] = json!(why);
    }
    out
}

impl Claims {
    /// Score the scene's held-out checks against a fit that never saw them.
    pub fn evaluate(scene: &Scene, fit: &Fit) -> R<Self> {
        let empty = HoldoutSpec::default();
        let holdout = scene.holdout.as_ref().unwrap_or(&empty);
        validate(holdout)?;
        let mut by_quantity: BTreeMap<Quantity, Vec<Scored>> = BTreeMap::new();
        let mut checks = vec![];
        if !holdout.checks.is_empty() {
            let used = Lineage::of_fit(scene, &fit.c, &holdout.lineage);
            let mut all = holdout.checks.iter().map(|spec| score(fit, spec, &used)).collect::<R<Vec<_>>>()?;
            screen(scene, fit, &mut all);
            for scored in all {
                checks.push(check_json(&scored));
                by_quantity.entry(scored.subject.quantity).or_default().push(scored);
            }
        }
        let mut groups = BTreeMap::new();
        let wanted = scene.measures.iter().filter_map(|m| Subject::metric(fit, m)).map(|s| s.quantity);
        for quantity in wanted.chain(by_quantity.keys().copied()) {
            groups.entry(quantity).or_insert_with(|| {
                let members: Vec<&Scored> = by_quantity.get(&quantity).into_iter().flatten().collect();
                judge_group(fit, quantity, &members)
            });
        }
        Ok(Self { groups, checks })
    }

    pub fn verdict(&self, quantity: Quantity) -> Option<&Verdict> {
        self.groups.get(&quantity).map(|g| &g.verdict)
    }

    /// Whether the held-out evidence covers a claim of `value` in `quantity`.
    fn support(&self, quantity: Quantity, value: f64) -> Result<Outcome, String> {
        let Some(group) = self.groups.get(&quantity) else {
            return Err(format!("no held-out {} checks", quantity.name()));
        };
        if !group.verdict.passes() {
            let why = group.verdict.reason.as_deref().unwrap_or("held-out checks do not pass");
            return Err(format!("{} checks: {why}", quantity.name()));
        }
        if !quantity.absolute() && group.longest < MIN_SPAN_RATIO * value.abs() {
            return Err(format!(
                "the longest {} check spans {:.3} m, under half of this measurement",
                quantity.name(),
                group.longest
            ));
        }
        Ok(group.verdict.outcome)
    }

    pub fn json(&self) -> Value {
        let groups: Vec<Value> = self
            .groups
            .iter()
            .map(|(q, g)| {
                let mut out = json!({ "quantity": q.name() });
                g.verdict.write(&mut out);
                out
            })
            .collect();
        json!({ "targetM": SUB_INCH_M, "minChecks": MIN_CHECKS, "groups": groups, "checks": self.checks })
    }
}

/// Decide `subInchReady` for each reported measurement. `eligible` holds the
/// fit's own conditions per measurement. Returns the holdout summary.
pub(super) fn apply(
    scene: &Scene,
    fit: &Fit,
    measures: &mut [Value],
    values: &[(String, f64, f64, &'static str)],
    eligible: &[bool],
    lens_scanned: bool,
) -> R<Value> {
    let claims = Claims::evaluate(scene, fit)?;
    for (((item, spec), (_, value, _, unit)), &ok) in
        measures.iter_mut().zip(&scene.measures).zip(values).zip(eligible)
    {
        let sigma = item["errorM"].as_f64().unwrap_or(f64::NAN);
        let subject = Subject::metric(fit, spec).filter(|_| *unit == "m");
        let decision = match subject {
            None if *unit == "m" => Err("this kind of measurement has no quantity class".to_string()),
            None => Err("only metric measurements can be sub-inch".to_string()),
            Some(_) if !ok => Err("the fit does not support a claim for this measurement".to_string()),
            Some(_) if !(sigma > 0.0 && sigma <= SUB_INCH_M) => {
                Err(format!("errorM is above {SUB_INCH_M} m"))
            }
            Some(_) if lens_scanned => {
                Err("fix the lens of a single view before claiming sub-inch".to_string())
            }
            Some(s) => match s.unsupported(&fit.c) {
                Some(why) => Err(why.to_string()),
                None => claims.support(s.quantity, *value),
            },
        };
        item["subInchReady"] = json!(decision.is_ok());
        if *unit == "m" {
            item["subInch"] = match decision {
                Ok(outcome) => json!({ "verdict": outcome.name() }),
                Err(why) => json!({ "withheld": why }),
            };
        }
    }
    Ok(claims.json())
}

/// Withdraw a claim whose variance cannot be attributed.
pub(super) fn withdraw(item: &mut Value) {
    item["subInchReady"] = json!(false);
    if item.get("subInch").is_some() {
        item["subInch"] = json!({ "withheld": "the variance of this measurement cannot be attributed" });
    }
}
