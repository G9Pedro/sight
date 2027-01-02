//! Outlier screening and group holdout inside the joint solve.
use super::super::fit::{Fit, Setup};
use super::super::holdout::{GroupCheck, Held};
use super::super::math::rms;
use super::super::robust::{groups, level, pooled, threshold, MIN_ITEMS};
use super::super::score::Score;
use super::build::{enable, Built};
use super::{active, Context};
use crate::graph::{Covariance, Graph, Outcome, Settings, State};
use crate::scheduler::striped_map;
use std::collections::HashMap;

pub(super) struct Solved {
    pub used: Vec<bool>,
    pub dropped: Vec<(usize, String)>,
    pub kept: Vec<String>,
    pub outcome: Outcome,
    pub cov: Covariance,
    pub scores: Vec<Option<Score>>,
}

const REFIT: Settings = Settings { max_iterations: 30, tolerance: 1e-6, settled: 0.02 };

fn run(ctx: &Context, g: &mut Graph, used: &[bool], set: &Settings) -> Result<Outcome, String> {
    g.gauge = ctx.gauge(&active(used));
    g.solve(set).map_err(|e| e.to_string())
}

fn covariance(g: &Graph) -> Result<Covariance, String> {
    g.covariance().map_err(|e| e.to_string())
}

fn scores(ctx: &Context, b: &Built, used: &[bool], cov: &Covariance) -> Vec<Option<Score>> {
    (0..used.len())
        .map(|k| {
            let (item, e, s) = (&ctx.items[k], &b.entries[k], &b.graph.state);
            if used[k] {
                super::score::inside(item, e, s, cov, &ctx.site)
            } else {
                super::score::outside(item, e, s, cov, &ctx.site)
            }
        })
        .collect()
}

fn inside(used: &[bool], s: &[Option<Score>]) -> Vec<Score> {
    (0..used.len()).filter(|&k| used[k]).filter_map(|k| s[k]).collect()
}

/// Solves, takes back items the rigid fit rejected that now agree, and drops items that stand out.
pub(super) fn solve(
    ctx: &Context,
    b: &mut Built,
    mut used: Vec<bool>,
    start: &State,
) -> Result<Solved, String> {
    let mut outcome = run(ctx, &mut b.graph, &used, &Settings::default())?;
    let mut cov = covariance(&b.graph)?;
    let mut s = scores(ctx, b, &used, &cov);
    let n = used.len();
    let budget = if n >= MIN_ITEMS { n / 3 } else { 0 };
    let limit = threshold(ctx.policy.limit, n);
    let mut kept = vec![];
    let mut tried = vec![false; n];
    for _ in 0..if budget > 0 { n } else { 0 } {
        let l = level(&inside(&used, &s));
        let dev = |k: usize| s[k].map_or(f64::INFINITY, |s| s.deviate(l));
        let back = (0..n)
            .filter(|&k| !used[k] && !tried[k] && dev(k) <= limit)
            .min_by(|&a, &c| dev(a).total_cmp(&dev(c)));
        let worst = (0..n)
            .filter(|&k| used[k] && !tried[k] && dev(k) > limit)
            .max_by(|&a, &c| dev(a).total_cmp(&dev(c)));
        let Some(k) = back.or(worst) else { break };
        tried[k] = true;
        let mut next = used.clone();
        next[k] = !used[k];
        if used[k] {
            let out = next.iter().filter(|u| !**u).count();
            if out > budget || ctx.stands(&active(&next)).is_err() {
                kept.push(format!(
                    "{} misses by {:.1} sigma but is needed to hold the fit",
                    ctx.items[k].id,
                    dev(k)
                ));
                continue;
            }
        }
        let before = b.graph.state.clone();
        b.enable(k, next[k]);
        if !next[k] {
            // Start again from the rigid placement so the dropped item leaves no mark.
            b.graph.state = start.clone();
        }
        let refit =
            run(ctx, &mut b.graph, &next, &Settings::default()).and_then(|o| Ok((o, covariance(&b.graph)?)));
        match refit {
            Ok((o, c)) => {
                (outcome, cov, used) = (o, c, next);
                s = scores(ctx, b, &used, &cov);
            }
            Err(_) => {
                b.enable(k, used[k]);
                b.graph.state = before;
                b.graph.gauge = ctx.gauge(&active(&used));
            }
        }
    }
    let dropped = (0..n)
        .filter(|&k| !used[k])
        .map(|k| {
            let why = match s[k] {
                Some(s) => format!(
                    "outlier: misses the fit by {:.3} m ({:.1} sigma)",
                    s.residual_m.abs(),
                    s.deviate(1.)
                ),
                None => "outlier".into(),
            };
            (k, why)
        })
        .collect();
    Ok(Solved { used, dropped, kept, outcome, cov, scores: s })
}

fn fold(ctx: &Context, b: &Built, used: &[bool], members: &[usize]) -> Result<Vec<(usize, Score)>, String> {
    let mut rest = used.to_vec();
    members.iter().for_each(|&k| rest[k] = false);
    if !rest.contains(&true) {
        return Err("it is the only group".into());
    }
    ctx.stands(&active(&rest))?;
    let mut g = b.graph.clone();
    members.iter().for_each(|&k| enable(&mut g, &b.entries[k], false));
    run(ctx, &mut g, &rest, &REFIT)?;
    let cov = covariance(&g)?;
    let out: Vec<(usize, Score)> = members
        .iter()
        .filter(|&&k| !measures_open(ctx, &rest, k))
        .filter_map(|&k| {
            Some((k, super::score::outside(&ctx.items[k], &b.entries[k], &g.state, &cov, &ctx.site)?))
        })
        .collect();
    if out.is_empty() {
        return Err("nothing else determines what it measures".into());
    }
    Ok(out)
}

fn measures_open(ctx: &Context, rest: &[bool], k: usize) -> bool {
    if ctx.rigid.mode == super::Mode::Absolute {
        return false;
    }
    let setup = Setup { frame: ctx.frame, hold: true };
    Fit::run(&ctx.items, &active(rest), ctx.rigid.transform, &setup)
        .map_or(true, |f| f.predict(&ctx.items[k]).is_none())
}

fn collect(ctx: &Context, used: &[bool], folds: Vec<Result<Vec<(usize, Score)>, String>>) -> Held {
    let mut held = Held { scores: HashMap::new(), checks: vec![], squares: vec![] };
    for ((group, members), result) in groups(&ctx.items, &active(used)).into_iter().zip(folds) {
        let outcome = result.map(|scores| {
            let list: Vec<Score> = scores.iter().map(|s| s.1).collect();
            let (chi2, dof) = pooled(&list);
            let ms = chi2 / dof.max(1) as f64;
            held.squares.push(ms);
            held.scores.extend(scores);
            (rms(list.iter().map(|s| s.residual_m)), ms.sqrt())
        });
        held.checks.push(GroupCheck {
            group: group.to_string(),
            items: members.iter().map(|&i| ctx.items[i].id.clone()).collect(),
            outcome,
        });
    }
    held
}

pub(super) fn hold_out(ctx: &Context, b: &Built, used: &[bool]) -> Held {
    let all = groups(&ctx.items, &active(used));
    let folds = striped_map(all.len(), 4, |g| fold(ctx, b, used, &all[g].1));
    collect(ctx, used, folds)
}

pub(super) fn unchecked(ctx: &Context, used: &[bool]) -> Held {
    let n = groups(&ctx.items, &active(used)).len();
    collect(ctx, used, (0..n).map(|_| Err("holdout was turned off".into())).collect())
}
