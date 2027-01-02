//! Starting alignments from control points, vertical evidence, planes and scale bars.
use super::evidence::Item;
use super::factor::{Factor, Seen};
use super::math::*;
use super::model::{CameraModel, Space};
use super::search;
use crate::geom::{add, dot, mul3, mv3, norm, sub, unit, Rng, M3, V3};
use crate::linalg::chol_solve_lower;
use crate::orient;

const TRIALS: usize = 400;

#[derive(Clone, Copy)]
struct Pair {
    from: V3,
    to: V3,
    /// Combined sigma in meters once scale is known: control part and solve part.
    sigma: f64,
    sigma_solve: f64,
    plan: bool,
}

impl Pair {
    fn miss(&self, t: &Similarity) -> f64 {
        let mut d = sub(&t.apply(&self.from), &self.to);
        if self.plan {
            d[2] = 0.;
        }
        norm(&d) / self.sigma.hypot(self.sigma_solve * t.scale)
    }
}

fn iso(c: &M3) -> f64 {
    ((c[0] + c[4] + c[8]) / 3.).max(0.).sqrt()
}

fn pairs(items: &[Item]) -> Vec<Pair> {
    items
        .iter()
        .filter_map(|i| match &i.factor {
            Factor::Point { seen: Seen::At { point, .. }, at, cov, plan_only } => Some(Pair {
                from: point.at,
                to: *at,
                sigma: iso(cov),
                sigma_solve: iso(&point.cov),
                plan: *plan_only,
            }),
            _ => None,
        })
        .collect()
}

fn centroid(p: &[Pair], w: &[f64], of: impl Fn(&Pair) -> V3) -> V3 {
    let total: f64 = w.iter().sum();
    p.iter().zip(w).fold([0.; 3], |a, (p, w)| add(&a, &of(p), w / total))
}

/// Closed-form similarity (Horn) over 3D pairs.
fn horn(p: &[Pair], w: &[f64]) -> Option<Similarity> {
    let (ca, cb) = (centroid(p, w, |p| p.from), centroid(p, w, |p| p.to));
    let mut m = [0.; 9];
    let (mut saa, mut sbb) = (0., 0.);
    let mut scatter = [0.; 9];
    for (p, &w) in p.iter().zip(w) {
        let (a, b) = (sub(&p.from, &ca), sub(&p.to, &cb));
        saa += w * dot(&a, &a);
        sbb += w * dot(&b, &b);
        add_outer(&mut scatter, &b, w);
        for i in 0..3 {
            for j in 0..3 {
                m[3 * i + j] += w * a[i] * b[j];
            }
        }
    }
    let (ev, _) = eig3(&scatter);
    if saa <= 0. || ev[1] <= 1e-6 * ev[2] {
        return None;
    }
    let rot = best_rotation(&m)?;
    let mut num = 0.;
    for (p, &w) in p.iter().zip(w) {
        num += w * dot(&mv3(&rot, &sub(&p.from, &ca)), &sub(&p.to, &cb));
    }
    // Symmetric estimate stays unbiased when both sides are noisy.
    let scale = if num > 0. { (sbb / saa).sqrt() } else { return None };
    Some(Similarity { scale, rot, offset: add(&cb, &mv3(&rot, &ca), -scale) })
}

/// Rotation R that best maps a onto b, from M = sum a b^T.
pub(super) fn best_rotation(m: &M3) -> Option<M3> {
    let [xx, xy, xz, yx, yy, yz, zx, zy, zz] = *m;
    let n = [
        xx + yy + zz,
        yz - zy,
        zx - xz,
        xy - yx,
        yz - zy,
        xx - yy - zz,
        xy + yx,
        zx + xz,
        zx - xz,
        xy + yx,
        -xx + yy - zz,
        yz + zy,
        xy - yx,
        zx + xz,
        yz + zy,
        -xx - yy + zz,
    ];
    if n.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let (_, e) = eig(&n, 4);
    let q = &e[3];
    Some(rot_of(&[q[1], q[2], q[3], q[0]]))
}

/// Similarity in plan after leveling with `level`.
fn planar(p: &[Pair], w: &[f64], level: &M3, fixed: Option<f64>) -> Option<Similarity> {
    let from = |p: &Pair| mv3(level, &p.from);
    let (ca, cb) = (centroid(p, w, from), centroid(p, w, |p| p.to));
    let (mut c, mut s, mut saa, mut sbb) = (0., 0., 0., 0.);
    for (p, &w) in p.iter().zip(w) {
        let (a, b) = (sub(&from(p), &ca), sub(&p.to, &cb));
        c += w * (a[0] * b[0] + a[1] * b[1]);
        s += w * (a[0] * b[1] - a[1] * b[0]);
        saa += w * (a[0] * a[0] + a[1] * a[1]);
        sbb += w * (b[0] * b[0] + b[1] * b[1]);
    }
    if saa <= 0. || c.hypot(s) <= 0. {
        return None;
    }
    let scale = fixed.unwrap_or((sbb / saa).sqrt());
    let turn = yaw(s.atan2(c));
    Some(Similarity { scale, rot: mul3(&turn, level), offset: add(&cb, &mv3(&turn, &ca), -scale) })
}

fn weights(p: &[Pair], scale: f64) -> Vec<f64> {
    p.iter().map(|p| 1. / p.sigma.hypot(p.sigma_solve * scale).powi(2)).collect()
}

/// Consensus fit: the alignment from a minimal sample that most pairs agree with.
fn consensus(
    p: &[Pair],
    size: usize,
    fit: impl Fn(&[Pair], &[f64]) -> Option<Similarity>,
) -> Vec<Similarity> {
    if p.len() < size {
        return vec![];
    }
    let weighted = |p: &[Pair]| -> Option<Similarity> {
        let first = fit(p, &vec![1.; p.len()])?;
        fit(p, &weights(p, first.scale)).or(Some(first))
    };
    let mut out: Vec<Similarity> = weighted(p).into_iter().collect();
    if p.len() <= size + 1 {
        return out;
    }
    let judged = spread(p, 200);
    let score = |t: &Similarity| -> f64 {
        // Least trimmed cost: the better half decides, whatever the stated sigmas are worth.
        let mut m: Vec<f64> = judged.iter().map(|q| q.miss(t)).collect();
        m.sort_by(f64::total_cmp);
        m[..(judged.len() / 2 + 1).max(size)].iter().sum::<f64>()
            + 0.01 * m.iter().map(|v| v.min(5.)).sum::<f64>()
    };
    let mut rng = Rng::new(17 + p.len() as u64);
    let mut best: Option<(f64, Similarity)> = None;
    for _ in 0..TRIALS {
        let mut pick: Vec<usize> = vec![];
        while pick.len() < size {
            let i = (rng.next_f64() * p.len() as f64) as usize % p.len();
            if !pick.contains(&i) {
                pick.push(i);
            }
        }
        let sample: Vec<Pair> = pick.iter().map(|&i| p[i]).collect();
        if let Some(t) = fit(&sample, &vec![1.; size]) {
            let s = score(&t);
            if best.as_ref().is_none_or(|b| s < b.0) {
                best = Some((s, t));
            }
        }
    }
    if let Some((_, t)) = best {
        let level = median(p.iter().map(|q| q.miss(&t)).collect()).max(1.);
        let kept: Vec<Pair> = p.iter().copied().filter(|q| q.miss(&t) <= 4. * level).collect();
        out.insert(0, if kept.len() >= size { weighted(&kept).unwrap_or(t) } else { t });
    }
    out
}

/// Up in the solve frame from plumb lines, edges, horizon and planes, when they determine it.
fn evidence_up(items: &[Item], hint: &V3) -> Option<V3> {
    let mut a = [0.; 9];
    let mut signed = [0.; 3];
    for item in items {
        match &item.factor {
            Factor::Plumb { bottom, top, .. } => {
                let d = unit(&sub(&top.at, &bottom.at));
                // Prefer this direction: penalize both perpendiculars.
                for e in tangents(&d) {
                    add_outer(&mut a, &e, 1.);
                }
                signed = add(&signed, &d, 1.);
            }
            Factor::Edges { edges, .. } => {
                for e in edges {
                    add_outer(&mut a, &e.normal, 1. / edges.len() as f64);
                }
            }
            Factor::Horizon { rays, .. } => {
                for r in rays {
                    add_outer(&mut a, &r.dir, 1. / rays.len() as f64);
                }
            }
            Factor::Plane { samples, normal, .. } => {
                if let Some(n) = fitted_normal(&samples.iter().map(|s| s.at).collect::<Vec<_>>()) {
                    // A plane tilted by theta bounds up to a cone; near-level planes pin it.
                    if normal[2].abs() > 0.95 {
                        for e in tangents(&n) {
                            add_outer(&mut a, &e, 1.);
                        }
                    } else if normal[2].abs() < 0.2 {
                        add_outer(&mut a, &n, 1.);
                    }
                }
            }
            _ => {}
        }
    }
    let (ev, e) = eig3(&a);
    if ev[2] <= 0. || ev[1] <= 0.02 * ev[2] {
        return None;
    }
    let side = if norm(&signed) > 0. { signed } else { *hint };
    Some(if dot(&e[0], &side) < 0. { scale(&e[0], -1.) } else { e[0] })
}

fn fitted_normal(p: &[V3]) -> Option<V3> {
    if p.len() < 3 {
        return None;
    }
    let c = mean(p);
    let mut a = [0.; 9];
    for x in p {
        add_outer(&mut a, &sub(x, &c), 1.);
    }
    let (ev, e) = eig3(&a);
    (ev[1] > 1e-3 * ev[2] && ev[0] < 0.1 * ev[1]).then_some(e[0])
}

/// Approximate up: the model's own, else from the cameras.
fn hint_up(model: &CameraModel) -> V3 {
    if let Some(u) = model.up {
        return u;
    }
    let views: Vec<_> =
        model.views.iter().map(|v| orient::View { r_w2c: v.r_w2c, center: v.center }).collect();
    orient::estimate(&views, &[]).and_then(|s| direction(&s.up)).unwrap_or(UP)
}

fn bar_scale(items: &[Item]) -> Option<f64> {
    let s: Vec<f64> = items
        .iter()
        .filter_map(|i| match &i.factor {
            Factor::Bar { a, b, length, .. } => Some(length / dist(&a.at, &b.at)),
            _ => None,
        })
        .collect();
    (!s.is_empty()).then(|| median(s))
}

/// Shifts `t` so that height-bearing points and planes agree, holding rotation and scale.
fn settle(items: &[Item], mut t: Similarity, axes: [bool; 3]) -> Similarity {
    let mut a = [0.; 9];
    let mut b = [0.; 3];
    let mut push = |n: &V3, miss: f64, w: f64| {
        let n: V3 = std::array::from_fn(|k| if axes[k] { n[k] } else { 0. });
        add_outer(&mut a, &n, w);
        b = add(&b, &n, -w * miss);
    };
    for item in items {
        match &item.factor {
            Factor::Point { seen: Seen::At { point, .. }, at, cov, plan_only } => {
                let d = sub(&t.apply(&point.at), at);
                let w = 1. / iso(cov).powi(2);
                push(&[1., 0., 0.], d[0], w);
                push(&[0., 1., 0.], d[1], w);
                if !plan_only {
                    push(&UP, d[2], w);
                }
            }
            Factor::Plane { samples, origin, normal, sigma, .. } => {
                let miss =
                    median(samples.iter().map(|s| dot(normal, &sub(&t.apply(&s.at), origin))).collect());
                push(normal, miss, 1. / (sigma * sigma));
            }
            _ => {}
        }
    }
    let (ev, e) = eig3(&a);
    for (v, d) in ev.iter().zip(&e) {
        if *v > 1e-6 * ev[2] && *v > 0. {
            t.offset = add(&t.offset, d, dot(d, &b) / v);
        }
    }
    t
}

pub(super) struct Anchor {
    pub focus: V3,
    pub target: V3,
    /// Counterclockwise rotation about up.
    pub turn: f64,
}

fn placed(scale: f64, rot: M3, a: &Anchor) -> Similarity {
    Similarity { scale, rot, offset: add(&a.target, &mv3(&rot, &a.focus), -scale) }
}

/// Candidate starts for an absolute fit, most promising first.
pub(super) fn absolute_starts(model: &CameraModel, items: &[Item], a: &Anchor) -> Vec<Similarity> {
    let all = pairs(items);
    let solid: Vec<Pair> = all.iter().copied().filter(|p| !p.plan).collect();
    let mut out = vec![];
    if model.space == Space::Site {
        out.push(Similarity::IDENTITY);
    }
    out.extend(consensus(&solid, 3, horn));
    let hint = hint_up(model);
    let measured = evidence_up(items, &hint);
    let up = measured.unwrap_or(hint);
    let level = rotation_between(&up, &UP);
    let bars = bar_scale(items);
    if all.len() > solid.len() || solid.len() < 3 || measured.is_some() {
        for t in consensus(&all, 2, |p, w| planar(p, w, &level, None)) {
            out.push(settle(items, t, [false, false, true]));
        }
    }
    let scale = bars.or((model.space != Space::Arbitrary).then_some(1.));
    if solid.len() < 3 && search::has_rays(items) {
        out.extend(search::starts(items, &level, measured.is_none(), scale, a));
    } else if all.len() < 2 {
        out.extend(plane_starts(items, &level, scale, a));
    }
    out.retain(|t| t.scale.is_finite() && t.scale > 0. && finite3(&t.offset));
    out
}

/// Starts for control made mostly of planes: try headings and keep the one the planes agree with.
fn plane_starts(items: &[Item], level: &M3, scale: Option<f64>, a: &Anchor) -> Vec<Similarity> {
    let planes: Vec<(Vec<V3>, V3, V3, f64)> = items
        .iter()
        .filter_map(|i| match &i.factor {
            Factor::Plane { samples, origin, normal, sigma, .. } => {
                Some((spread(samples, 12).iter().map(|s| s.at).collect(), *origin, *normal, *sigma))
            }
            _ => None,
        })
        .collect();
    if planes.len() < 3 {
        return vec![];
    }
    let mut best: Option<(f64, Similarity)> = None;
    for k in 0..72 {
        let rot = mul3(&yaw(k as f64 * 5f64.to_radians()), level);
        let Some(t) = solve_placed(&planes, rot, scale, a) else { continue };
        let t = settle(items, t, [true; 3]);
        let cost: f64 = planes
            .iter()
            .map(|(p, o, n, s)| rms(p.iter().map(|x| dot(n, &sub(&t.apply(x), o)))) / s)
            .map(|m| m * m)
            .sum();
        if best.as_ref().is_none_or(|b| cost < b.0) {
            best = Some((cost, t));
        }
    }
    best.map(|b| b.1).into_iter().collect()
}

/// Linear solve for translation, and scale when unknown, under a fixed rotation.
fn solve_placed(
    planes: &[(Vec<V3>, V3, V3, f64)],
    rot: M3,
    scale: Option<f64>,
    a: &Anchor,
) -> Option<Similarity> {
    let n = if scale.is_some() { 3 } else { 4 };
    let mut m = vec![0.; n * n];
    let mut b = vec![0.; n];
    for (p, o, normal, sigma) in planes {
        let w = 1. / (sigma * sigma * p.len() as f64);
        for x in p {
            let arm = dot(normal, &mv3(&rot, &sub(x, &a.focus)));
            let (row, rhs) = match scale {
                Some(s) => ([normal[0], normal[1], normal[2], 0.], dot(normal, o) - s * arm),
                None => ([normal[0], normal[1], normal[2], arm], dot(normal, o)),
            };
            for i in 0..n {
                b[i] += w * row[i] * rhs;
                for j in 0..n {
                    m[i * n + j] += w * row[i] * row[j];
                }
            }
        }
    }
    let x = chol_solve_lower(n, &cholesky(&m, n)?, &b);
    let s = scale.unwrap_or_else(|| x[3]);
    (s > 0.).then(|| placed(s, rot, &Anchor { focus: a.focus, target: [x[0], x[1], x[2]], turn: 0. }))
}

/// Start for a relative fit.
pub(super) fn relative_start(model: &CameraModel, items: &[Item], a: &Anchor) -> Option<Similarity> {
    let s = bar_scale(items)?;
    let hint = hint_up(model);
    let level = rotation_between(&evidence_up(items, &hint).unwrap_or(hint), &UP);
    let all = pairs(items);
    let t = if all.len() >= 2 { planar(&all, &weights(&all, s), &level, Some(s)) } else { None };
    let t = t.unwrap_or_else(|| placed(s, mul3(&yaw(a.turn), &level), a));
    Some(settle(items, t, [true; 3]))
}

/// Where to put the middle of the evidence before fitting.
pub(super) fn target(items: &[Item]) -> V3 {
    let (mut xy, mut z) = (vec![], vec![]);
    for item in items {
        match &item.factor {
            Factor::Point { at, plan_only, .. } => {
                xy.push(*at);
                if !plan_only {
                    z.push(at[2]);
                }
            }
            Factor::Plane { origin, polygon, .. } => {
                if !polygon.is_empty() {
                    xy.push(mean(&polygon.iter().map(|p| [p[0], p[1], origin[2]]).collect::<Vec<_>>()));
                }
                z.push(origin[2]);
            }
            _ => {}
        }
    }
    let c = mean(&xy);
    [c[0], c[1], median(z)]
}
