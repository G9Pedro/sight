//! Starting alignments for control points known only by their rays: tries rotations and solves
//! translation and scale linearly from rays, located points and planes.
use super::evidence::Item;
use super::factor::{Factor, Seen};
use super::init::Anchor;
use super::math::*;
use crate::geom::{add, dot, mul3, mv3, rodrigues, sub, Rng, M3, V3};

/// Most items judged per rotation.
const MAX_ITEMS: usize = 48;
const HEADINGS: usize = 72;
const TILTS: usize = 60;
const TILTED_HEADINGS: usize = 24;
const WALKS: usize = 4;
const MAX_STEPS: usize = 40;
/// Fewest items among which some may be left out of the search.
const ROBUST_FROM: usize = 6;
const SUBSETS: usize = 6;
const SUBSET_SIZE: usize = 4;

const AXES: [V3; 3] = [[1., 0., 0.], [0., 1., 0.], UP];

/// One control item as constraints `n . (s R x + t - to) = 0`.
#[derive(Clone)]
enum Source {
    Point { x: V3, to: V3, plan: bool, sigma: f64 },
    Ray { o: V3, d: V3, to: V3, plan: bool, sigma: f64 },
    Plane { xs: Vec<V3>, to: V3, n: V3, sigma: f64 },
}

struct Line {
    n: V3,
    /// Rotated solve point relative to the focus.
    arm: V3,
    /// Site point relative to the target.
    to: V3,
    w: f64,
}

/// An item under one rotation.
struct Bound {
    lines: Vec<Line>,
    /// Rotated ray direction and whether only its plan counts.
    ahead: Option<(V3, bool)>,
}

/// Scale and the offset of the focus from the target.
type Placement = (f64, V3);

pub(super) fn has_rays(items: &[Item]) -> bool {
    items.iter().any(|i| matches!(i.factor, Factor::Point { seen: Seen::Rays(_), .. }))
}

fn sources(items: &[Item]) -> Vec<Source> {
    let iso = |c: &M3| ((c[0] + c[4] + c[8]) / 3.).max(0.).sqrt();
    let all: Vec<Source> = items
        .iter()
        .filter_map(|i| match &i.factor {
            Factor::Point { seen: Seen::At { point, .. }, at, cov, plan_only } => {
                Some(Source::Point { x: point.at, to: *at, plan: *plan_only, sigma: iso(cov) })
            }
            Factor::Point { seen: Seen::Rays(rays), at, cov, plan_only } => {
                let r = rays.first()?;
                Some(Source::Ray { o: r.origin, d: r.dir, to: *at, plan: *plan_only, sigma: iso(cov) })
            }
            Factor::Plane { samples, origin, normal, sigma, .. } => Some(Source::Plane {
                xs: spread(samples, 12).iter().map(|s| s.at).collect(),
                to: *origin,
                n: *normal,
                sigma: *sigma,
            }),
            _ => None,
        })
        .collect();
    spread(&all, MAX_ITEMS)
}

fn bind(src: &Source, rot: &M3, a: &Anchor) -> Bound {
    let line = |n: V3, x: &V3, to: &V3, w: f64| Line {
        n,
        arm: mv3(rot, &sub(x, &a.focus)),
        to: sub(to, &a.target),
        w,
    };
    match src {
        Source::Point { x, to, plan, sigma } => {
            let axes = if *plan { &AXES[..2] } else { &AXES[..] };
            let w = 1. / (sigma * sigma);
            Bound { lines: axes.iter().map(|n| line(*n, x, to, w)).collect(), ahead: None }
        }
        Source::Ray { o, d, to, plan, sigma } => {
            let d = mv3(rot, d);
            let w = 1. / (sigma * sigma);
            let h = d[0].hypot(d[1]);
            let axes = match *plan {
                false => tangents(&d).to_vec(),
                true if h >= 0.25 => vec![[-d[1] / h, d[0] / h, 0.]],
                true => vec![],
            };
            Bound { lines: axes.into_iter().map(|n| line(n, o, to, w)).collect(), ahead: Some((d, *plan)) }
        }
        Source::Plane { xs, to, n, sigma } => {
            let w = 1. / (sigma * sigma * xs.len().max(1) as f64);
            Bound { lines: xs.iter().map(|x| line(*n, x, to, w)).collect(), ahead: None }
        }
    }
}

/// Least-squares placement under a fixed rotation. Directions left open stay at the target.
fn place(bounds: &[Bound], weights: &[f64], fixed: Option<f64>) -> Option<Placement> {
    let n = if fixed.is_some() { 3 } else { 4 };
    let (mut m, mut b) = ([0.; 16], [0.; 4]);
    for (bound, k) in bounds.iter().zip(weights) {
        if *k <= 0. {
            continue;
        }
        for l in &bound.lines {
            let along = dot(&l.n, &l.arm);
            let row = [l.n[0], l.n[1], l.n[2], along];
            let rhs = dot(&l.n, &l.to) - fixed.unwrap_or(0.) * along;
            let w = k * l.w;
            for i in 0..n {
                b[i] += w * row[i] * rhs;
                for j in 0..n {
                    m[i * n + j] += w * row[i] * row[j];
                }
            }
        }
    }
    // Balance the unknowns so that any ratio of solve units to metres stays well conditioned.
    let diag = |i: usize| m[i * n + i];
    let top = (0..3).map(diag).fold(0., f64::max);
    if top <= 0. || (n == 4 && diag(3) <= 0.) {
        return None;
    }
    let unit: [f64; 4] =
        std::array::from_fn(
            |i| {
                if i < n && (i == 3 || diag(i) > 1e-9 * top) {
                    1. / diag(i).sqrt()
                } else {
                    0.
                }
            },
        );
    let balanced: Vec<f64> = (0..n * n).map(|k| m[k] * unit[k / n] * unit[k % n]).collect();
    let (values, vectors) = eig(&balanced, n);
    let mut x = [0.; 4];
    for (v, e) in values.iter().zip(&vectors) {
        if *v > 1e-8 {
            let g = (0..n).map(|i| e[i] * b[i] * unit[i]).sum::<f64>() / v;
            for i in 0..n {
                x[i] += g * e[i] * unit[i];
            }
        } else if n == 4 && e[3].abs() > 0.1 {
            return None;
        }
    }
    let s = fixed.unwrap_or(x[3]);
    (s > 0. && s.is_finite()).then_some((s, [x[0], x[1], x[2]]))
}

/// Squared miss of one item in sigmas; infinite when the item cannot be seen from there.
fn miss(bound: &Bound, (s, t): &Placement) -> f64 {
    if bound.lines.is_empty() {
        return f64::INFINITY;
    }
    let mut total = 0.;
    for l in &bound.lines {
        let d = sub(&l.to, &add(t, &l.arm, *s));
        if let Some((dir, plan)) = &bound.ahead {
            let depth = if *plan { d[0] * dir[0] + d[1] * dir[1] } else { dot(&d, dir) };
            if depth <= 0. {
                return f64::INFINITY;
            }
        }
        total += l.w * dot(&l.n, &d).powi(2);
    }
    total
}

fn misses(bounds: &[Bound], p: &Placement) -> Vec<f64> {
    bounds.iter().map(|b| miss(b, p)).collect()
}

/// Cost of the better two thirds, so that a few outliers cannot steer the search.
fn cost(mut m: Vec<f64>) -> f64 {
    m.sort_by(f64::total_cmp);
    let keep = if m.len() >= ROBUST_FROM { m.len() - m.len() / 3 } else { m.len() };
    let rest: f64 = m[keep..].iter().map(|v| v.min(25.)).sum();
    m[..keep].iter().sum::<f64>() + 0.01 * rest
}

struct Search<'a> {
    sources: Vec<Source>,
    subsets: Vec<Vec<f64>>,
    fixed: Option<f64>,
    anchor: &'a Anchor,
}

impl Search<'_> {
    fn reweighted(&self, bounds: &[Bound], mut p: Placement) -> Placement {
        for _ in 0..3 {
            let m = misses(bounds, &p);
            let typical = median(m.iter().copied().filter(|v| v.is_finite()).collect()).max(1.);
            let w: Vec<f64> = m.iter().map(|v| 1. / (1. + (v / (4. * typical)).powi(2))).collect();
            match place(bounds, &w, self.fixed) {
                Some(next) => p = next,
                None => break,
            }
        }
        p
    }

    fn placement(&self, bounds: &[Bound]) -> Option<(f64, Placement)> {
        let all = place(bounds, &vec![1.; bounds.len()], self.fixed);
        if self.subsets.is_empty() {
            return all.map(|p| (cost(misses(bounds, &p)), p));
        }
        let tries = all.into_iter().chain(self.subsets.iter().filter_map(|w| place(bounds, w, self.fixed)));
        tries
            .map(|p| self.reweighted(bounds, p))
            .map(|p| (cost(misses(bounds, &p)), p))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    fn at(&self, rot: M3) -> Option<(f64, Similarity)> {
        let bounds: Vec<Bound> = self.sources.iter().map(|s| bind(s, &rot, self.anchor)).collect();
        let (c, (scale, t)) = self.placement(&bounds)?;
        let offset = add(&add(&self.anchor.target, &t, 1.), &mv3(&rot, &self.anchor.focus), -scale);
        c.is_finite().then_some((c, Similarity { scale, rot, offset }))
    }

    fn best(&self, rotations: impl Iterator<Item = M3>) -> Option<(f64, Similarity)> {
        rotations.filter_map(|r| self.at(r)).min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Walks downhill over the rotation axes given.
    fn refine(&self, mut best: (f64, Similarity), axes: &[V3], mut step: f64) -> (f64, Similarity) {
        for _ in 0..MAX_STEPS {
            if step < 0.01 {
                break;
            }
            let rot = best.1.rot;
            let near =
                axes.iter().flat_map(|a| [1., -1.].map(|k| mul3(&rodrigues(&scale(a, k * step)), &rot)));
            match self.best(near) {
                Some(next) if next.0 < best.0 => best = next,
                _ => step /= 2.,
            }
        }
        best
    }
}

fn subsets(n: usize) -> Vec<Vec<f64>> {
    if n < ROBUST_FROM {
        return vec![];
    }
    let mut rng = Rng::new(31 + n as u64);
    (0..SUBSETS)
        .map(|_| {
            let mut w = vec![0.; n];
            let mut left = SUBSET_SIZE;
            while left > 0 {
                let i = (rng.next_f64() * n as f64) as usize % n;
                if w[i] == 0. {
                    w[i] = 1.;
                    left -= 1;
                }
            }
            w
        })
        .collect()
}

fn headings(level: M3, count: usize) -> impl Iterator<Item = M3> {
    (0..count).map(move |k| mul3(&yaw(std::f64::consts::TAU * k as f64 / count as f64), &level))
}

/// Directions spread evenly over the sphere.
fn sphere(count: usize) -> impl Iterator<Item = V3> {
    (0..count).map(move |k| {
        let z = 1. - (2. * k as f64 + 1.) / count as f64;
        let (r, a) = ((1. - z * z).max(0.).sqrt(), 2.399_963 * k as f64);
        [r * a.cos(), r * a.sin(), z]
    })
}

/// Best start over headings about `level`, and over every orientation when `level` is a guess.
pub(super) fn starts(
    items: &[Item],
    level: &M3,
    guessed: bool,
    fixed: Option<f64>,
    anchor: &Anchor,
) -> Vec<Similarity> {
    let sources = sources(items);
    let search = Search { subsets: subsets(sources.len()), sources, fixed, anchor };
    let mut out = vec![];
    if let Some(best) = search.best(headings(*level, HEADINGS)) {
        out.push(search.refine(best, &[UP], 0.05).1);
    }
    if guessed {
        // The coarse pass judges one hypothesis per rotation; walks down from the best few use all.
        let coarse = Search { subsets: vec![], sources: search.sources.clone(), fixed, anchor };
        let mut found: Vec<(f64, Similarity)> = sphere(TILTS)
            .filter_map(|up| coarse.best(headings(rotation_between(&up, &UP), TILTED_HEADINGS)))
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let walked = found
            .into_iter()
            .take(WALKS)
            .filter_map(|(_, t)| search.at(t.rot))
            .map(|f| search.refine(f, &AXES, 0.2));
        out.extend(walked.min_by(|a, b| a.0.total_cmp(&b.0)).map(|b| b.1));
    }
    out
}
