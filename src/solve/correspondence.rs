//! Judge the pre-fit correspondence hypotheses against the fitted geometry.
use super::leverage::Leverage;
use super::statistics::ResidualStatistics;
use super::{fit, lm_sparse, Fit};
use crate::connect::{validate_scene_correspondences, ValidationIssue};
use crate::geom::{add, dist2, dot, norm, sub, Camera, V2, V3};
use crate::json::IndexMap;
use crate::linalg::{solve_small, sym_eig};
use crate::priors::Priors;
use crate::problem::{Compiled, Obs, Problem, RectOrient};
use crate::scene::Scene;
use std::collections::{HashMap, HashSet};

/// Least chi-squared drop that confirms a remap, in units of the variance factor.
const MIN_DROP: f64 = 30.0;
/// A confirmed remap removes at least this share of the misfit of its points.
const MIN_LOCAL_SHARE: f64 = 0.5;
/// ...and this share of the misfit beyond what noise explains.
const MIN_EXCESS_SHARE: f64 = 0.1;
/// Variance factor above which the whole fit is in doubt.
const MAX_CONSISTENT_VF: f64 = 4.0;
/// Raw standardized miss that implicates a point in an inconsistent fit.
const IMPLICATED: f64 = 3.5;
/// Sine of the least angle between a sight line and a plane that settles a side.
const MIN_INCIDENCE: f64 = 0.05;
/// Off-plane relief, relative to the plane's extent, that tells the sides apart.
const MIN_RELIEF: f64 = 0.05;
const REFIT_STEPS: usize = 60;
/// Each hypothesis costs up to two refits.
const MAX_HYPOTHESES: usize = 6;
/// Hypotheses retried from a fresh start when the fit itself is broken.
const MAX_COLD_REFITS: usize = 2;
/// Outlying picks per view considered when proposing swaps.
const MAX_PROPOSERS: usize = 8;

/// (point, source): in the tested view, `point` takes the pick of `source`.
type Remap = Vec<(usize, usize)>;

struct Evidence<'a> {
    fit: &'a Fit,
    cams: Vec<Camera>,
    obs: HashMap<(usize, usize), usize>,
    by_point: Vec<Vec<usize>>,
    outlying: HashSet<usize>,
    stats: &'a ResidualStatistics,
}

impl<'a> Evidence<'a> {
    fn new(fit: &'a Fit, stats: &'a ResidualStatistics) -> Self {
        let mut by_point = vec![vec![]; fit.c.n()];
        for (i, o) in fit.c.obs.iter().enumerate() {
            by_point[o.r].push(i);
        }
        Self {
            fit,
            cams: (0..fit.c.nv()).map(|v| fit.cam(v)).collect(),
            obs: fit.c.obs.iter().enumerate().map(|(i, o)| ((o.v, o.r), i)).collect(),
            by_point,
            outlying: stats.outliers.iter().map(|o| o.obs).collect(),
            stats,
        }
    }

    fn consistent(&self) -> bool {
        self.fit.vf <= MAX_CONSISTENT_VF
    }

    fn raw(&self, i: usize) -> f64 {
        self.fit.rows[2 * i].res.hypot(self.fit.rows[2 * i + 1].res)
    }

    /// Whether the fit disagrees with any pick of these points.
    fn implicates(&self, points: &[usize]) -> bool {
        points
            .iter()
            .flat_map(|&r| &self.by_point[r])
            .any(|&i| self.outlying.contains(&i) || (!self.consistent() && self.raw(i) > IMPLICATED))
    }

    /// Whether the fit independently checks these points in the given views.
    fn checks(&self, points: &[usize], views: [usize; 2]) -> bool {
        points
            .iter()
            .any(|&r| views.iter().any(|&v| self.obs.get(&(v, r)).is_some_and(|&i| self.stats.checked(i))))
    }

    fn projected(&self, i: usize) -> V2 {
        let o = &self.fit.c.obs[i];
        self.cams[o.v].project(&self.fit.at(o.r)).0
    }
}

struct Referee<'a> {
    ev: Evidence<'a>,
    scene: Scene,
    sizes: &'a IndexMap<String, [f64; 2]>,
    priors: &'a Priors,
    scratch: Compiled,
    prob: Problem,
    baseline: Option<(Vec<f64>, f64)>,
    budget: usize,
    cold_budget: usize,
}

/// Chi-squared of the picks of the remapped points, and their row count.
fn local(c: &Compiled, prob: &Problem, p: &[f64], points: &HashSet<usize>) -> (f64, usize) {
    let cams: Vec<Camera> = (0..c.nv()).map(|v| prob.cam(c, p, v)).collect();
    let mut total = (0.0, 0);
    for o in c.obs.iter().filter(|o| points.contains(&o.r)) {
        let (q, depth) = cams[o.v].project(&prob.at(p, o.r));
        let [x, y] = o.residual(q);
        total.0 += if depth > 0.0 { x * x + y * y } else { f64::INFINITY };
        total.1 += 2;
    }
    total
}

struct Trial {
    base: f64,
    cost: f64,
    before: f64,
    after: f64,
    rows: usize,
}

impl Referee<'_> {
    fn refit(&self, start: &[f64]) -> (Vec<f64>, f64) {
        lm_sparse(&self.scratch, &self.prob, start, REFIT_STEPS)
    }

    fn baseline(&mut self) -> (Vec<f64>, f64) {
        if self.baseline.is_none() {
            self.baseline = Some(self.refit(&self.ev.fit.p));
        }
        self.baseline.clone().unwrap_or_default()
    }

    /// The drop when the remap explains the misfit it was proposed for.
    fn decisive(&self, t: &Trial) -> Option<f64> {
        let dof = self.ev.fit.dof.max(1) as f64;
        let drop = t.base - t.cost;
        let rest = ((t.cost - t.after) / (dof - t.rows as f64).max(1.0)).max(1.0);
        let needed = (MIN_DROP * rest).max(MIN_EXCESS_SHARE * (t.base - dof));
        let explained = t.after <= (1.0 - MIN_LOCAL_SHARE) * t.before
            && t.after <= MAX_CONSISTENT_VF * rest * t.rows as f64;
        (drop.is_finite() && drop >= needed && explained).then_some(drop)
    }

    fn warm_drop(&mut self, v: usize, remap: &Remap) -> Option<f64> {
        let moves: Vec<(usize, usize)> = remap
            .iter()
            .map(|&(to, from)| Some((*self.ev.obs.get(&(v, to))?, *self.ev.obs.get(&(v, from))?)))
            .collect::<Option<_>>()?;
        let points: HashSet<usize> = remap.iter().map(|m| m.0).collect();
        let (base_p, base) = self.baseline();
        let (before, rows) = local(&self.scratch, &self.prob, &base_p, &points);
        for &(to, from) in &moves {
            let src = &self.ev.fit.c.obs[from];
            let dst = &mut self.scratch.obs[to];
            dst.q = src.q;
            dst.whitening = src.whitening;
        }
        let mut best = self.refit(&self.ev.fit.p);
        let seeded = self.retriangulated(remap);
        if seeded != self.ev.fit.p {
            let alt = self.refit(&seeded);
            if alt.1 < best.1 {
                best = alt;
            }
        }
        let (after, _) = local(&self.scratch, &self.prob, &best.0, &points);
        for &(to, _) in &moves {
            self.scratch.obs[to] = self.ev.fit.c.obs[to].clone();
        }
        self.decisive(&Trial { base, cost: best.1, before, after, rows })
    }

    fn cold_drop(&mut self, v: usize, remap: &Remap) -> Option<f64> {
        let c = &self.ev.fit.c;
        let view = &c.views[v];
        let mut trial = self.scene.clone();
        for &(to, from) in remap {
            let pick = self.scene.points.get(&c.refs[from])?.get(view)?.clone();
            trial.points.get_mut(&c.refs[to])?.insert(view.clone(), pick);
        }
        let alt = fit(&trial, self.sizes, self.priors, true, None).ok()?;
        let mut prob = alt.prob.clone();
        prob.weights.clear();
        let cost: f64 = prob.residuals(&alt.c, &alt.p, None).iter().map(|x| x * x).sum();
        let points: HashSet<usize> = remap.iter().map(|m| m.0).collect();
        let (base_p, base) = self.baseline();
        let (before, rows) = local(&self.scratch, &self.prob, &base_p, &points);
        let (after, _) = local(&alt.c, &prob, &alt.p, &points);
        self.decisive(&Trial { base, cost, before, after, rows })
    }

    fn retriangulated(&self, remap: &Remap) -> Vec<f64> {
        let fit = self.ev.fit;
        let mut p = fit.p.clone();
        for &(r, _) in remap {
            let picks: Vec<&Obs> = self.ev.by_point[r].iter().map(|&i| &self.scratch.obs[i]).collect();
            if let Some(x) = triangulate(&self.ev.cams, &picks) {
                let k = fit.prob.xo + 3 * r;
                p[k..k + 3].copy_from_slice(&x);
            }
        }
        p
    }

    /// The view and chi-squared drop of the best decisive application.
    fn confirm(&mut self, views: &[usize], remap: &Remap, cold: bool) -> Option<(usize, f64)> {
        if self.budget == 0 || remap.len() < 2 {
            return None;
        }
        self.budget -= 1;
        let best = |a: &(usize, f64), b: &(usize, f64)| a.1.total_cmp(&b.1);
        let warm = views.iter().filter_map(|&v| Some((v, self.warm_drop(v, remap)?))).max_by(best);
        if warm.is_some() || !cold || self.ev.consistent() || self.cold_budget == 0 {
            return warm;
        }
        self.cold_budget -= 1;
        views.iter().filter_map(|&v| Some((v, self.cold_drop(v, remap)?))).max_by(best)
    }
}

fn triangulate(cams: &[Camera], picks: &[&Obs]) -> Option<V3> {
    if picks.len() < 2 {
        return None;
    }
    let mut a = vec![vec![0.0; 3]; 3];
    let mut b = vec![0.0; 3];
    for o in picks {
        let (c, d) = (cams[o.v].center(), cams[o.v].ray(&o.q));
        for i in 0..3 {
            for j in 0..3 {
                let m = if i == j { 1.0 } else { 0.0 } - d[i] * d[j];
                a[i][j] += m;
                b[i] += m * c[j];
            }
        }
    }
    let s = solve_small(&a, &b)?;
    let x = [s[0], s[1], s[2]];
    picks.iter().all(|o| cams[o.v].project(&x).1 > 0.0).then_some(x)
}

struct Plane {
    center: V3,
    normal: V3,
    extent: f64,
}

impl Plane {
    fn through(points: &[V3]) -> Option<Self> {
        let n = points.len() as f64;
        let center = points.iter().fold([0.0; 3], |s, p| add(&s, p, 1.0 / n));
        let mut m = vec![vec![0.0; 3]; 3];
        for p in points {
            let d = sub(p, &center);
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] += d[i] * d[j] / n;
                }
            }
        }
        let (values, vectors) = sym_eig(&m);
        let normal = [vectors[0][0], vectors[0][1], vectors[0][2]];
        (values[1] > 1e-12).then(|| Self { center, normal, extent: values[2].sqrt() })
    }

    fn offset(&self, x: &V3) -> f64 {
        dot(&self.normal, &sub(x, &self.center))
    }
}

/// Whether the cameras clearly see the plane from opposite sides, which
/// reverses its apparent handedness, and something else fixes those sides.
fn seen_from_opposite_sides(ev: &Evidence, points: &[usize], views: [usize; 2]) -> bool {
    let fit = ev.fit;
    let Some(cov) = &fit.scov else { return false };
    let xs: Vec<V3> = points.iter().map(|&r| fit.at(r)).collect();
    let Some(plane) = Plane::through(&xs) else { return false };
    let mut lev = Leverage::new(cov);
    let noise = points
        .iter()
        .map(|&r| {
            let k = fit.prob.xo + 3 * r;
            let g: Vec<(usize, f64)> = (0..3).map(|i| (k + i, plane.normal[i])).collect();
            (fit.vf * lev.one(&g)).sqrt()
        })
        .fold(0.0, f64::max);
    let sides = views.map(|v| {
        let eye = ev.cams[v].center();
        let h = plane.offset(&eye);
        let clear = h.abs() > 3.0 * noise && h.abs() > MIN_INCIDENCE * norm(&sub(&eye, &plane.center));
        clear.then_some(h.signum())
    });
    let [Some(a), Some(b)] = sides else { return false };
    a != b && sides_are_fixed(ev, &plane, points, views)
}

/// A mirrored picture of a flat scene fits exactly from the far side, so
/// relief shared by both views or their declared tilts must rule that out.
fn sides_are_fixed(ev: &Evidence, plane: &Plane, points: &[usize], views: [usize; 2]) -> bool {
    let c = &ev.fit.c;
    let group: HashSet<usize> = points.iter().copied().collect();
    if declared_level(c, &group) && views.iter().all(|&v| tilt_fixes_side(ev, v)) {
        return true;
    }
    c.seen[views[0]].keys().any(|r| {
        !group.contains(r)
            && c.seen[views[1]].contains_key(r)
            && plane.offset(&ev.fit.at(*r)).abs() > MIN_RELIEF * plane.extent
    })
}

/// Whether the scene itself holds these points level, so that the plane's
/// inclination does not rest on the cameras' tilts.
fn declared_level(c: &Compiled, group: &HashSet<usize>) -> bool {
    let covers = |refs: &[usize]| group.iter().all(|r| refs.contains(r));
    c.levels.iter().any(|l| covers(&l.refs))
        || c.rects.iter().any(|r| r.orient == RectOrient::Horizontal && covers(&r.pts))
}

/// Whether the view's held tilt rules out the same picture mirrored and seen
/// from the other side of a level plane. Across a wall that alternative keeps
/// the tilt, and a declared `up` survives a mirror about some image axis.
fn tilt_fixes_side(ev: &Evidence, v: usize) -> bool {
    let Some(&(_, tilt, sigma)) = ev.fit.c.held.iter().find(|h| h.0 == v) else { return false };
    let miss = |fwd: V3| {
        let d = (fwd[0].hypot(fwd[1]).atan2(-fwd[2]) - tilt) / sigma;
        d * d
    };
    let fwd = ev.cams[v].forward();
    miss([fwd[0], fwd[1], -fwd[2]]) - miss(fwd) >= MIN_DROP * ev.fit.vf.max(1.0)
}

fn resolve(c: &Compiled, issue: &ValidationIssue) -> Option<([usize; 2], Vec<usize>, Remap)> {
    let view = |name: &String| c.views.iter().position(|v| v == name);
    let point = |name: &String| c.ref_index.get(name).copied();
    let views = [view(&issue.views[0])?, view(&issue.views[1])?];
    let points = issue.points.iter().map(point).collect::<Option<Vec<_>>>()?;
    let remap =
        issue.suggested_remap.iter().map(|(a, b)| Some((point(a)?, point(b)?))).collect::<Option<_>>()?;
    Some((views, points, remap))
}

fn confirmed(c: &Compiled, head: &str, (v, drop): (usize, f64)) -> String {
    format!(
        "{head} (refitting with the picks exchanged in view \"{}\" lowers chi-squared by {drop:.0})",
        c.views[v]
    )
}

fn pair_key(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn judge(
    referee: &mut Referee,
    issue: &ValidationIssue,
    settled: &mut HashSet<(usize, usize)>,
) -> Option<String> {
    let c = &referee.ev.fit.c;
    let Some((views, points, remap)) = resolve(c, issue) else { return Some(issue.message.clone()) };
    let implicated = referee.ev.implicates(&points);
    let consistent = referee.ev.consistent();
    let keep = || Some(issue.message.clone());
    match issue.kind.as_str() {
        "swapped_tie_pair" | "mirror_order_inversion" => {
            if let [(a, _), (b, _)] = remap[..] {
                if settled.contains(&pair_key(a, b)) {
                    return None;
                }
            }
            if consistent && !implicated {
                return if referee.ev.checks(&points, views) { None } else { keep() };
            }
            if referee.budget == 0 {
                return keep();
            }
            let verdict = referee.confirm(&views, &remap, true)?;
            if let [(a, _), (b, _)] = remap[..] {
                settled.insert(pair_key(a, b));
            }
            let head = issue.message.split(" (").next().unwrap_or(&issue.message);
            Some(confirmed(c, head, verdict))
        }
        "handedness_flip" => {
            let explained =
                consistent && !implicated && seen_from_opposite_sides(&referee.ev, &points, views);
            if explained {
                None
            } else {
                keep()
            }
        }
        "epipolar_outlier" => {
            let unjudged = consistent && !referee.ev.checks(&points, views);
            if implicated || unjudged {
                keep()
            } else {
                None
            }
        }
        _ => keep(),
    }
}

/// Pairs of picks in one view that fit better exchanged, best first.
fn propose_swaps(ev: &Evidence) -> Vec<(usize, usize, usize)> {
    let c = &ev.fit.c;
    let mut outlying: Vec<_> = ev.stats.outliers.iter().collect();
    outlying.sort_by(|a, b| b.statistic.total_cmp(&a.statistic));
    let mut per_view: IndexMap<usize, Vec<usize>> = IndexMap::new();
    for o in outlying {
        let list = per_view.entry(c.obs[o.obs].v).or_default();
        if list.len() < MAX_PROPOSERS {
            list.push(o.obs);
        }
    }
    let mut found: Vec<(f64, usize, usize, usize)> = vec![];
    for (v, list) in per_view {
        let picks: Vec<(usize, V2)> =
            (0..c.obs.len()).filter(|&i| c.obs[i].v == v).map(|i| (i, ev.projected(i))).collect();
        for i in list {
            let (qi, pi) = (c.obs[i].q, ev.projected(i));
            let best = picks
                .iter()
                .filter(|(j, _)| *j != i)
                .filter_map(|&(j, pj)| {
                    let qj = c.obs[j].q;
                    let (now, then) = (dist2(&qi, &pi) + dist2(&qj, &pj), dist2(&qj, &pi) + dist2(&qi, &pj));
                    (then < 0.5 * now).then_some((now - then, j))
                })
                .max_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((gain, j)) = best {
                let (a, b) = pair_key(c.obs[i].r, c.obs[j].r);
                found.push((gain, v, a, b));
            }
        }
    }
    found.sort_by(|x, y| y.0.total_cmp(&x.0));
    found.into_iter().map(|(_, v, a, b)| (v, a, b)).collect()
}

/// Warnings for the correspondence hypotheses that survive the fit, plus
/// swaps that the fitted residuals reveal.
pub(super) fn adjudicate(
    sc: &Scene,
    sizes: &IndexMap<String, [f64; 2]>,
    priors: &Priors,
    rejected: &[(String, f64)],
    fit: &Fit,
    stats: &ResidualStatistics,
) -> Vec<String> {
    let issues = validate_scene_correspondences(sc).issues;
    if issues.is_empty() && stats.outliers.is_empty() {
        return vec![];
    }
    let original = || issues.iter().map(|i| i.message.clone()).collect();
    if fit.dof <= 0 || fit.scov.is_none() || !fit.chi2.is_finite() {
        return original();
    }
    let mut scene = sc.clone();
    scene.state = None;
    scene.control.retain(|k| !rejected.iter().any(|(name, _)| *name == k.point));
    let Ok(scratch) = Compiled::new(&scene, sizes, priors) else { return original() };
    let mut prob = fit.prob.clone();
    prob.weights.clear();
    let mut referee = Referee {
        ev: Evidence::new(fit, stats),
        scene,
        sizes,
        priors,
        scratch,
        prob,
        baseline: None,
        budget: MAX_HYPOTHESES,
        cold_budget: MAX_COLD_REFITS,
    };
    let mut found: Vec<((usize, usize), String)> = vec![];
    for (v, a, b) in propose_swaps(&referee.ev) {
        // Leave half the budget to the pre-fit hypotheses.
        if referee.budget <= MAX_HYPOTHESES / 2 {
            break;
        }
        if found.iter().any(|(k, _)| *k == (a, b)) {
            continue;
        }
        if let Some(verdict) = referee.confirm(&[v], &vec![(a, b), (b, a)], false) {
            let c = &fit.c;
            let head = format!(
                "SWAPPED TIES in view \"{}\": \"{}\" and \"{}\" appear swapped",
                c.views[v], c.refs[a], c.refs[b]
            );
            found.push(((a, b), confirmed(c, &head, verdict)));
        }
    }
    let mut settled: HashSet<(usize, usize)> = found.iter().map(|(k, _)| *k).collect();
    let mut out: Vec<String> = issues.iter().filter_map(|i| judge(&mut referee, i, &mut settled)).collect();
    out.extend(found.into_iter().map(|(_, m)| m));
    out
}
