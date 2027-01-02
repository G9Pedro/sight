//! Finds the control items, or whole groups, that disagree with the rest.
use super::evidence::Item;
use super::fit::{descend, evaluate, Fit, Setup};
use super::input::Kind;
use super::lean::lean;
use super::math::*;
use super::score::{raw, Score, White};
use std::collections::HashMap;

/// Chance of rejecting any good item when many are tested.
const FAMILY_TAIL: f64 = 1e-3;
/// Fewest items among which an outlier can be told apart.
pub(super) const MIN_ITEMS: usize = 4;
/// Share of the limit a group must reach inside the fit before it is tried outside.
const SUSPECT: f64 = 0.6;

pub(super) struct Policy {
    pub limit: f64,
    pub kind: Kind,
    pub keep: usize,
}

pub(super) struct Cleaned {
    pub fit: Fit,
    pub dropped: Vec<(usize, String)>,
    /// Outliers that had to stay because the rest could not stand without them.
    pub kept: Vec<String>,
}

/// Typical size of the misses relative to their stated sigma, never below one.
pub(super) fn level(scores: &[Score]) -> f64 {
    median(scores.iter().map(Score::level).collect()).max(1.)
}

pub(super) fn threshold(limit: f64, tests: usize) -> f64 {
    limit.max(deviate_of_tail(FAMILY_TAIL / tests.max(1) as f64))
}

fn cauchy(blocks: &[White]) -> Vec<f64> {
    let scores: Vec<Score> = blocks.iter().map(raw).collect();
    let l = level(&scores);
    scores.iter().map(|s| 1. / (1. + (s.deviate(l) / 2.5).powi(2))).collect()
}

impl Policy {
    pub fn enough(&self, items: &[Item], used: &[usize]) -> bool {
        used.iter().filter(|&&i| items[i].kind == self.kind).count() >= self.keep
    }
}

pub(super) fn clean(
    items: &[Item],
    used: &[usize],
    start: Similarity,
    setup: &Setup,
    policy: &Policy,
) -> Result<Cleaned, String> {
    let budget = if used.len() >= MIN_ITEMS { used.len() / 3 } else { 0 };
    let limit = threshold(policy.limit, used.len());
    let mut fit = if budget > 0 {
        match screened(items, used, start, setup, policy, limit, budget) {
            Some(f) => f,
            None => Fit::run(items, used, start, setup)?,
        }
    } else {
        Fit::run(items, used, start, setup)?
    };
    let mut out: Vec<usize> = used.iter().copied().filter(|i| !fit.used.contains(i)).collect();
    let mut kept = vec![];
    if budget > 0 {
        fit = readmit(items, fit, &mut out, limit);
        fit = trim(items, fit, &mut out, policy, limit, budget, &mut kept);
        fit = readmit(items, fit, &mut out, limit);
    }
    let mut together = HashMap::new();
    if budget > 0 {
        fit = trim_groups(items, fit, &mut out, policy, budget, &mut together);
    }
    let dropped = out
        .into_iter()
        .map(|i| {
            let mut why = match fit.outside(&items[i]) {
                Some(s) => {
                    format!(
                        "outlier: misses the fit by {:.3} m ({:.1} sigma)",
                        s.residual_m.abs(),
                        s.deviate(1.)
                    )
                }
                None => "outlier".into(),
            };
            if let Some(d) = together.get(&i) {
                why = format!("outlier: group {} leans away from the fit by {d:.1} sigma", items[i].group);
            }
            (i, why)
        })
        .collect();
    Ok(Cleaned { fit, dropped, kept })
}

/// Whether fit `a` explains `items` better than `b`. Each item costs its squared deviate up to the
/// rejection limit, and items left out cost that limit, so a wrong fit that keeps everything cannot
/// beat a right one that drops an outlier.
pub(super) fn explains_better(items: &[Item], a: &Fit, b: &Fit, limit: f64) -> bool {
    let cap = threshold(limit, items.len());
    let l = level(&scores(a)).min(level(&scores(b)));
    let cost = |f: &Fit| -> f64 {
        let kept: f64 = scores(f).iter().map(|s| s.deviate(l).clamp(0., cap).powi(2)).sum();
        kept + (items.len() - f.used.len()) as f64 * cap * cap
    };
    let (x, y) = (cost(a), cost(b));
    x < y || (x == y && a.chi2 < b.chi2)
}

/// Robust warm-up, then a plain fit to the items that agree with it.
fn screened(
    items: &[Item],
    used: &[usize],
    start: Similarity,
    setup: &Setup,
    policy: &Policy,
    limit: f64,
    budget: usize,
) -> Option<Fit> {
    let (t, _) = descend(items, used, start, setup, Some(&cauchy), 60)?;
    let scores: Vec<Score> = used
        .iter()
        .map(|&i| evaluate(&items[i], &t, &setup.frame).map(|w| raw(&w)))
        .collect::<Option<_>>()?;
    let l = level(&scores);
    let inside: Vec<usize> =
        used.iter().zip(&scores).filter(|(_, s)| s.deviate(l) <= limit).map(|(i, _)| *i).collect();
    if inside.len() == used.len() {
        return Fit::run(items, used, t, setup).ok();
    }
    if used.len() - inside.len() > budget || !policy.enough(items, &inside) {
        return None;
    }
    Fit::run(items, &inside, t, setup).ok()
}

fn scores(fit: &Fit) -> Vec<Score> {
    (0..fit.used.len()).map(|k| fit.in_sample(k)).collect()
}

/// Takes back dropped items that agree with the current fit, best first.
fn readmit(items: &[Item], mut fit: Fit, out: &mut Vec<usize>, limit: f64) -> Fit {
    while !out.is_empty() {
        let l = level(&scores(&fit));
        let mut back: Vec<(f64, usize)> = out
            .iter()
            .filter_map(|&i| Some((fit.outside(&items[i])?.deviate(l), i)))
            .filter(|(d, _)| *d <= limit)
            .collect();
        if back.is_empty() {
            break;
        }
        back.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut used = fit.used.clone();
        used.extend(back.iter().map(|b| b.1));
        used.sort_unstable();
        match fit.refit(items, &used) {
            Ok(next) => fit = next,
            Err(_) => break,
        }
        out.retain(|i| !back.iter().any(|b| b.1 == *i));
    }
    fit
}

/// Drops the worst remaining item while it stands out.
fn trim(
    items: &[Item],
    mut fit: Fit,
    out: &mut Vec<usize>,
    policy: &Policy,
    limit: f64,
    budget: usize,
    kept: &mut Vec<String>,
) -> Fit {
    loop {
        let s = scores(&fit);
        let l = level(&s);
        let s: Vec<f64> = s.iter().map(|s| s.deviate(l)).collect();
        let Some(k) = (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])) else { break };
        if s[k] <= limit {
            break;
        }
        let worst = fit.used[k];
        let rest: Vec<usize> = fit.used.iter().copied().filter(|&i| i != worst).collect();
        let next = if out.len() < budget && policy.enough(items, &rest) {
            fit.refit(items, &rest).ok()
        } else {
            None
        };
        match next {
            Some(next) => {
                fit = next;
                out.push(worst);
            }
            None => {
                kept.push(format!(
                    "{} misses by {:.1} sigma but is needed to hold the fit",
                    items[worst].id, s[k]
                ));
                break;
            }
        }
    }
    fit
}

pub(super) fn groups<'a>(items: &'a [Item], used: &[usize]) -> Vec<(&'a str, Vec<usize>)> {
    let mut index = HashMap::new();
    let mut out: Vec<(&str, Vec<usize>)> = vec![];
    for &i in used {
        let g = items[i].group.as_str();
        let k = *index.entry(g).or_insert_with(|| {
            out.push((g, vec![]));
            out.len() - 1
        });
        out[k].1.push(i);
    }
    out
}

pub(super) fn pooled(s: &[Score]) -> (f64, usize) {
    s.iter().fold((0., 0), |(c, d), s| (c + s.chi2, d + s.dof))
}

/// How far a group stands out: the worse of a shared displacement and plain scatter.
fn group_deviate(fit: &Fit, blocks: &[White], scores: &[Score], inside: bool, l: f64) -> f64 {
    let (c, d) = pooled(scores);
    let (shared, k) = lean(fit, blocks, inside);
    let worst = deviate(c / (l * l), d).max(deviate(shared / (l * l), k));
    deviate_of_tail((2. * tail_of_deviate(worst)).min(1.))
}

/// Drops a whole group whose items lean together, even when none stands out alone. Members already
/// dropped one by one still count toward their group.
fn trim_groups(
    items: &[Item],
    mut fit: Fit,
    out: &mut Vec<usize>,
    policy: &Policy,
    budget: usize,
    together: &mut HashMap<usize, f64>,
) -> Fit {
    let mut tried: Vec<&str> = vec![];
    loop {
        let all = groups(items, &fit.used);
        if all.len() < MIN_ITEMS {
            return fit;
        }
        let s = scores(&fit);
        let l = level(&s);
        let limit = threshold(policy.limit, all.len());
        let candidate = all
            .iter()
            .filter(|(g, m)| m.len() > 1 && !tried.contains(g) && out.len() + m.len() <= budget)
            .map(|(g, m)| {
                let at: Vec<usize> = m.iter().filter_map(|i| fit.used.binary_search(i).ok()).collect();
                let blocks: Vec<White> = at.iter().map(|&k| fit.blocks[k].clone()).collect();
                let own: Vec<Score> = at.iter().map(|&k| s[k]).collect();
                (group_deviate(&fit, &blocks, &own, true, l), *g, m)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let Some((inside, name, members)) = candidate else { return fit };
        if inside < SUSPECT * limit {
            return fit;
        }
        tried.push(name);
        let rest: Vec<usize> = fit.used.iter().copied().filter(|i| !members.contains(i)).collect();
        if !policy.enough(items, &rest) {
            continue;
        }
        let Ok(next) = fit.refit(items, &rest) else { continue };
        let whole: Vec<usize> =
            members.iter().chain(out.iter().filter(|&&i| items[i].group == name)).copied().collect();
        let held: Option<(Vec<White>, Vec<Score>)> =
            whole.iter().map(|&i| Some((next.block(&items[i])?, next.predict(&items[i])?))).collect();
        let Some((blocks, held)) = held else { continue };
        let d = group_deviate(&next, &blocks, &held, false, level(&scores(&next)));
        if d <= limit {
            continue;
        }
        out.extend(members);
        together.extend(whole.iter().map(|&i| (i, d)));
        tried.clear();
        fit = next;
    }
}
