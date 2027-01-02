//! Robust fits of circles, lines and rectangles in plan.
use super::sample::Grid2;
use super::util::*;
use crate::geom::{Rng, V2};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// One vertical-surface sample in plan.
#[derive(Clone, Copy, Debug)]
pub struct Obs {
    pub x: V2,
    pub n: V2,
    pub z: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Circle {
    pub c: V2,
    pub r: f64,
}

impl Circle {
    pub fn res(&self, p: V2) -> f64 {
        dist(p, self.c) - self.r
    }
    pub fn facing(&self, o: &Obs) -> f64 {
        dot2(unit2(sub2(o.x, self.c)), o.n)
    }
    pub fn angle(&self, p: V2) -> f64 {
        (p[1] - self.c[1]).atan2(p[0] - self.c[0])
    }
}

/// Robust Gauss-Newton circle fit. Returns the circle and the normal equations.
pub fn fit_circle(pts: &[V2], start: Circle, s: f64) -> Option<(Circle, Normal)> {
    if pts.len() < 6 {
        return None;
    }
    let mut m = start;
    let mut last = Normal::new(3);
    for _ in 0..15 {
        let mut eq = Normal::new(3);
        for p in pts {
            let d = sub2(*p, m.c);
            let l = len2(d).max(1e-12);
            let r = l - m.r;
            eq.add(&[-d[0] / l, -d[1] / l, -1.], r, weight(r, s));
        }
        let st = eq.solve()?;
        // Damp wild steps on short arcs.
        let k = (0.5 * m.r / (st[0].hypot(st[1]) + st[2].abs()).max(1e-300)).min(1.);
        m.c = [m.c[0] + k * st[0], m.c[1] + k * st[1]];
        m.r += k * st[2];
        last = eq;
        if m.r.is_nan() || m.r <= 0. || !m.r.is_finite() {
            return None;
        }
        if st.iter().all(|x| x.abs() < 1e-3 * s) {
            break;
        }
    }
    Some((m, last))
}

/// Line `n . x = d`.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub n: V2,
    pub d: f64,
}

impl Line {
    pub fn res(&self, p: V2) -> f64 {
        dot2(self.n, p) - self.d
    }
    pub fn t(&self) -> V2 {
        perp(self.n)
    }
    pub fn along(&self, p: V2) -> f64 {
        dot2(self.t(), p)
    }
    pub fn point(&self, u: f64) -> V2 {
        add2([self.n[0] * self.d, self.n[1] * self.d], self.t(), u)
    }
    pub fn flipped(&self) -> Line {
        Line { n: [-self.n[0], -self.n[1]], d: -self.d }
    }
}

fn total_least_squares(pts: &[V2], w: &[f64]) -> Option<Line> {
    let total: f64 = w.iter().sum();
    if total <= 0. {
        return None;
    }
    let c = pts.iter().zip(w).fold([0., 0.], |c, (p, w)| add2(c, *p, w / total));
    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
    for (p, w) in pts.iter().zip(w) {
        let d = sub2(*p, c);
        xx += w * d[0] * d[0];
        xy += w * d[0] * d[1];
        yy += w * d[1] * d[1];
    }
    let n = perp(heading(0.5 * (2. * xy).atan2(xx - yy)));
    Some(Line { n, d: dot2(n, c) })
}

pub fn fit_line(pts: &[V2], start: Option<Line>, s: f64) -> Option<Line> {
    if pts.len() < 3 {
        return None;
    }
    let mut w = vec![1.; pts.len()];
    let mut m = match start {
        Some(m) => m,
        None => total_least_squares(pts, &w)?,
    };
    for _ in 0..6 {
        pts.iter().zip(w.iter_mut()).for_each(|(p, w)| *w = weight(m.res(*p), s));
        let next = total_least_squares(pts, &w)?;
        m = if dot2(next.n, m.n) < 0. { next.flipped() } else { next };
    }
    Some(m)
}

/// Rectangle in the frame turned by `theta`.
#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub theta: f64,
    pub lo: V2,
    pub hi: V2,
}

impl Rect {
    /// Signed distance, positive outside.
    pub fn res(&self, p: V2) -> f64 {
        let q = to_frame(p, self.theta);
        let e: V2 = std::array::from_fn(|k| {
            (q[k] - 0.5 * (self.lo[k] + self.hi[k])).abs() - 0.5 * (self.hi[k] - self.lo[k])
        });
        e[0].max(0.).hypot(e[1].max(0.)) + e[0].max(e[1]).min(0.)
    }
}

/// Yaw modulo 90 degrees that packs points into the sharpest peaks.
pub fn dominant_yaw(pts: &[V2], s: f64) -> f64 {
    let sample = thin(pts, 2000);
    let c = sample.iter().fold([0., 0.], |c, p| add2(c, *p, 1. / sample.len() as f64));
    let sample: Vec<V2> = sample.into_iter().map(|p| sub2(p, c)).collect();
    let reach = sample.iter().map(|p| len2(*p)).fold(0., f64::max);
    let b = (1.5 * s).max(reach / 500.);
    let bins = (2. * reach / b) as usize + 2;
    let score = |theta: f64| {
        let u = heading(theta);
        let mut total = 0.;
        for axis in [u, perp(u)] {
            let mut h = vec![0u32; bins];
            sample.iter().for_each(|p| h[(((dot2(*p, axis) + reach) / b) as usize).min(bins - 1)] += 1);
            total += h.iter().map(|c| (*c as f64).powi(2)).sum::<f64>();
        }
        total
    };
    let best = |from: f64, step: f64, n: usize| {
        (0..n)
            .map(|i| from + i as f64 * step)
            .map(|t| (score(t), t))
            .fold((f64::NEG_INFINITY, from), |a, b| if b.0 > a.0 { b } else { a })
            .1
    };
    let coarse = best(0., FRAC_PI_2 / 60., 60);
    best(coarse - FRAC_PI_2 / 60., FRAC_PI_2 / 600., 21)
}

/// Rectangle that best hugs a set of points, for model comparison.
pub fn fit_rect(pts: &[V2], s: f64) -> Rect {
    let theta = dominant_yaw(pts, s);
    let q: Vec<V2> = pts.iter().map(|p| to_frame(*p, theta)).collect();
    let (mut lo, mut hi) = span2(q.iter().copied(), 0.02);
    for k in 0..2 {
        let v: Vec<f64> = q.iter().map(|p| p[k]).collect();
        let reach = (4. * s).max(0.3 * (hi[k] - lo[k]));
        let modes: Vec<f64> =
            peaks(&v, s, 4).into_iter().filter(|m| m.1 * 12 >= v.len()).map(|m| m.0).collect();
        let first = modes.iter().copied().fold(f64::INFINITY, f64::min);
        let last = modes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if first - lo[k] < reach {
            lo[k] = first;
        }
        if hi[k] - last < reach {
            hi[k] = last;
        }
    }
    let mut rect = Rect { theta, lo, hi };
    for _ in 0..4 {
        for k in 0..2 {
            for side in 0..2 {
                let o = 1 - k;
                let at = if side == 0 { rect.lo[k] } else { rect.hi[k] };
                let mut near: Vec<f64> = q
                    .iter()
                    .filter(|p| (p[k] - at).abs() < 3. * s && p[o] > rect.lo[o] && p[o] < rect.hi[o])
                    .map(|p| p[k])
                    .collect();
                if near.len() > 10 {
                    let m = median(&mut near);
                    if side == 0 {
                        rect.lo[k] = m;
                    } else {
                        rect.hi[k] = m;
                    }
                }
            }
        }
    }
    rect
}

/// Description length in nats under a Gaussian plus uniform-outlier mixture.
pub fn cost(res: impl Iterator<Item = f64>, s: f64, params: f64, neff: f64, width: f64) -> f64 {
    let norm = 0.9 / (TAU.sqrt() * s);
    let nll = mean(res.map(|r| -(norm * (-0.5 * (r / s).powi(2)).exp() + 0.1 / width).ln()));
    nll * neff + 0.5 * params * neff.max(2.).ln()
}

pub const ARC_BINS: usize = 36;

pub fn arc_bin(c: &Circle, p: V2) -> usize {
    (((c.angle(p) + PI) / TAU * ARC_BINS as f64) as usize) % ARC_BINS
}

/// Longest contiguous run of occupied angle bins, in order, bridging single gaps.
pub fn arc_cover(pts: &[V2], c: &Circle) -> Vec<usize> {
    let mut h = [0usize; ARC_BINS];
    pts.iter().for_each(|p| h[arc_bin(c, *p)] += 1);
    let mut filled: Vec<f64> = h.iter().filter(|v| **v > 0).map(|v| *v as f64).collect();
    if filled.is_empty() {
        return vec![];
    }
    let floor = (0.2 * quantile(&mut filled, 0.75)).max(2.);
    let occ: [bool; ARC_BINS] = std::array::from_fn(|i| h[i] as f64 >= floor);
    let o: [bool; ARC_BINS] =
        std::array::from_fn(|i| occ[i] || (occ[(i + ARC_BINS - 1) % ARC_BINS] && occ[(i + 1) % ARC_BINS]));
    let Some(start) = o.iter().position(|v| !v) else { return (0..ARC_BINS).collect() };
    let (mut best, mut run): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
    for j in 1..=ARC_BINS {
        let i = (start + j) % ARC_BINS;
        if o[i] {
            run.push(i);
        } else {
            if run.len() > best.len() {
                best = std::mem::take(&mut run);
            }
            run.clear();
        }
    }
    best
}

pub fn arc_deg(run: &[usize]) -> f64 {
    run.len() as f64 * 360. / ARC_BINS as f64
}

/// Whether the surface turns steadily along the arc. A few straight chords fail.
pub fn turns_steadily(pts: &[V2], c: &Circle, run: &[usize]) -> bool {
    let mut bins: Vec<Vec<V2>> = vec![vec![]; ARC_BINS];
    pts.iter().for_each(|p| bins[arc_bin(c, *p)].push(*p));
    let centres: Vec<V2> = run
        .iter()
        .filter(|b| bins[**b].len() > 2)
        .map(|b| std::array::from_fn(|k| median_of(bins[*b].iter().map(|p| p[k]))))
        .collect();
    if centres.len() < 5 {
        return false;
    }
    let dir: Vec<f64> = centres.windows(3).map(|w| (w[2][1] - w[0][1]).atan2(w[2][0] - w[0][0])).collect();
    let turn: Vec<f64> = dir.windows(2).map(|w| wrap(w[1] - w[0])).collect();
    let total: f64 = turn.iter().sum();
    let sharpest = turn.windows(2).map(|w| w[0] + w[1]).fold(f64::NEG_INFINITY, f64::max);
    total > 0. && sharpest < (0.75 * total).max(60f64.to_radians())
}

fn through(a: V2, b: V2, c: V2) -> Option<Circle> {
    let (u, v) = (sub2(b, a), sub2(c, a));
    let det = 2. * (u[0] * v[1] - u[1] * v[0]);
    if det.abs() < 1e-12 * (dot2(u, u) + dot2(v, v)) {
        return None;
    }
    let (uu, vv) = (dot2(u, u), dot2(v, v));
    let o = [(v[1] * uu - u[1] * vv) / det, (u[0] * vv - v[0] * uu) / det];
    Some(Circle { c: add2(a, o, 1.), r: len2(o) })
}

/// A thinned set of samples with a neighbour index, for hypothesis search.
pub struct Search {
    pub obs: Vec<Obs>,
    grid: Grid2,
    pub oriented: bool,
}

impl Search {
    pub fn new(obs: &[Obs], cell: f64, oriented: bool) -> Self {
        let obs = thin(obs, 2500);
        let pts: Vec<V2> = obs.iter().map(|o| o.x).collect();
        Search { grid: Grid2::new(&pts, cell), obs, oriented }
    }

    fn face(&self, f: f64) -> f64 {
        if self.oriented {
            f
        } else {
            f.abs()
        }
    }

    /// Two other samples within `r` of a random seed.
    fn triple(&self, rng: &mut Rng, r: f64, buf: &mut Vec<usize>) -> Option<[usize; 3]> {
        let i = pick(rng, self.obs.len());
        let at = self.obs[i].x;
        buf.clear();
        self.grid.near(at, r, |j| {
            if j != i && dist(self.obs[j].x, at) < r {
                buf.push(j);
            }
        });
        (buf.len() >= 8).then(|| [i, buf[pick(rng, buf.len())], buf[pick(rng, buf.len())]])
    }

    /// Up to `top` distinct circle hypotheses, best first.
    pub fn circles(
        &self,
        rng: &mut Rng,
        tol: f64,
        rmin: f64,
        rmax: f64,
        tries: usize,
        top: usize,
    ) -> Vec<Circle> {
        if self.obs.len() < 20 || rmax <= rmin {
            return vec![];
        }
        let mut buf = vec![];
        let mut scored: Vec<(f64, Circle)> = vec![];
        let score_on = thin(&self.obs, 1200);
        for _ in 0..tries {
            let reach = rmax * [0.3, 0.6, 1.2][pick(rng, 3)];
            let Some(t) = self.triple(rng, reach, &mut buf) else { continue };
            let o = t.map(|i| self.obs[i]);
            let Some(c) = through(o[0].x, o[1].x, o[2].x) else { continue };
            if c.r <= rmin || c.r >= rmax || o.iter().any(|o| self.face(c.facing(o)) < 0.5) {
                continue;
            }
            let score: f64 = score_on
                .iter()
                .map(|o| {
                    let d = sub2(o.x, c.c);
                    let l = len2(d);
                    let e = (l - c.r) / tol;
                    if e.abs() < 1. && self.face(dot2(d, o.n) / l.max(1e-300)) > 0.5 {
                        1. - e * e
                    } else {
                        0.
                    }
                })
                .sum();
            if score >= 10. {
                scored.push((score, c));
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut out: Vec<Circle> = vec![];
        for (_, c) in scored {
            if out.len() == top {
                break;
            }
            if out.iter().all(|q| dist(q.c, c.c) > 0.5 * q.r.max(c.r)) {
                out.push(c);
            }
        }
        out
    }

    pub fn line(&self, rng: &mut Rng, tol: f64, reach: f64, tries: usize) -> Option<Line> {
        if self.obs.len() < 10 {
            return None;
        }
        let mut buf = vec![];
        let mut best: Option<(f64, Line)> = None;
        let score_on = thin(&self.obs, 1200);
        for _ in 0..tries {
            let Some(t) = self.triple(rng, reach, &mut buf) else { continue };
            let (a, b) = (self.obs[t[0]], self.obs[t[1]]);
            let d = sub2(b.x, a.x);
            if len2(d) < 3. * tol {
                continue;
            }
            let n = perp(unit2(d));
            if dot2(n, a.n).abs() < 0.6 {
                continue;
            }
            let l = Line { n, d: dot2(n, a.x) };
            let score: f64 = score_on
                .iter()
                .map(|o| {
                    let e = l.res(o.x) / tol;
                    if e.abs() < 1. && dot2(n, o.n).abs() > 0.6 {
                        1. - e * e
                    } else {
                        0.
                    }
                })
                .sum();
            if score > 0. && best.is_none_or(|(s, _)| score > s) {
                best = Some((score, l));
            }
        }
        best.map(|b| b.1)
    }
}
