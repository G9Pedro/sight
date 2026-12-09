use crate::auto_types::{
    AutoDimension, AutoElement, DenseCloud, FrameKind, IngestedPacket, MeasurementRequest, SparseModel,
};
use crate::geom::{add, cross, dist2, dot, mv3, norm, row, sub, unit, Rng, V2, V3};
use crate::linalg::{solve_small, sym_eig};
use std::collections::{HashMap, HashSet};

pub(crate) const UP: V3 = [0., 0., 1.];

pub(crate) fn sample(points: &[V3], limit: usize) -> Vec<V3> {
    let mut out = Vec::with_capacity(points.len().min(limit));
    let mut rng = Rng::new(37);
    for (i, p) in points.iter().filter(|p| p.iter().all(|x| x.is_finite())).enumerate() {
        if i < limit {
            out.push(*p);
        } else {
            let j = (rng.next_f64() * (i + 1) as f64) as usize;
            if j < limit {
                out[j] = *p;
            }
        }
    }
    out
}

pub(crate) fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.;
    }
    let index = (sorted.len() - 1) as f64 * q;
    let lo = index as usize;
    sorted[lo] + index.fract() * (sorted[index.ceil() as usize] - sorted[lo])
}

pub(crate) fn median(mut values: Vec<f64>) -> f64 {
    values.retain(|v| v.is_finite());
    values.sort_unstable_by(f64::total_cmp);
    quantile(&values, 0.5)
}

pub(crate) fn basis(up: &V3) -> (V3, V3) {
    let axis = if up[0].abs() < 0.8 { [1., 0., 0.] } else { [0., 1., 0.] };
    let first = unit(&add(&axis, up, -dot(up, &axis)));
    (first, cross(up, &first))
}

pub(crate) fn principal(points: &[V3]) -> (V3, [V3; 3], V3) {
    let mut center = [0.; 3];
    for (i, p) in points.iter().enumerate() {
        center = add(&center, &sub(p, &center), 1. / (i + 1) as f64);
    }
    let mut cov = vec![vec![0.; 3]; 3];
    for p in points {
        let d = sub(p, &center);
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
    }
    let (vals, vecs) = sym_eig(&cov);
    (
        center,
        std::array::from_fn(|i| [vecs[i][0], vecs[i][1], vecs[i][2]]),
        [vals[0], vals[1], vals[2]],
    )
}

pub(crate) fn tolerance(points: &[V3], sigma: f64) -> f64 {
    let mut extent: f64 = 0.;
    for k in 0..3 {
        let mut axis: Vec<_> = points.iter().map(|p| p[k]).collect();
        axis.sort_unstable_by(f64::total_cmp);
        extent = extent.max(quantile(&axis, 0.98) - quantile(&axis, 0.02));
    }
    (extent * 0.001).max((2.8 * sigma).min(extent * 0.015)).max(1e-10)
}

#[derive(Clone)]
pub(crate) struct Plane {
    pub(crate) normal: V3,
    pub(crate) center: V3,
    pub(crate) points: Vec<V3>,
    pub(crate) residual: f64,
}

pub(crate) fn planes(points: &[V3], tol: f64) -> Vec<Plane> {
    let mut remaining = points.to_vec();
    let mut fitted = Vec::new();
    let mut rng = Rng::new(71);
    let minimum = (points.len() / 36).max(9);
    for _ in 0..12 {
        if remaining.len() < minimum {
            break;
        }
        let mut best = None;
        let mut best_score = minimum as f64 * 0.75;
        for _ in 0..240 {
            let mut pick = || remaining[(rng.next_f64() * remaining.len() as f64) as usize];
            let a = pick();
            let n = unit(&cross(&sub(&pick(), &a), &sub(&pick(), &a)));
            if norm(&n) < 0.99 {
                continue;
            }
            let d = dot(&a, &n);
            let score = remaining
                .iter()
                .map(|p| {
                    let r = (dot(p, &n) - d) / tol;
                    (1. - r * r).max(0.)
                })
                .sum();
            if score > best_score {
                best_score = score;
                best = Some((n, d));
            }
        }
        let Some((mut n, mut d)) = best else { break };
        let mut inliers = Vec::new();
        let mut spread = [0.; 3];
        let mut tangent = [[0.; 3]; 2];
        let mut center = [0.; 3];
        for _ in 0..3 {
            inliers = remaining
                .iter()
                .copied()
                .filter(|p| (dot(p, &n) - d).abs() <= tol)
                .collect();
            if inliers.len() < minimum {
                break;
            }
            let (c, axes, values) = principal(&inliers);
            center = c;
            spread = values;
            tangent = [axes[1], axes[2]];
            n = axes[0];
            d = dot(&n, &center);
        }
        if inliers.len() < minimum {
            break;
        }
        remaining.retain(|p| (dot(p, &n) - d).abs() > tol);
        if spread[1] < inliers.len() as f64 * (2. * tol).powi(2) || spread[0] > 0.02 * spread[1] {
            continue;
        }
        let inner = inliers
            .iter()
            .filter(|p| {
                let d = sub(p, &center);
                tangent
                    .iter()
                    .enumerate()
                    .all(|(k, axis)| dot(&d, axis).powi(2) * (inliers.len() as f64) < 0.75 * spread[k + 1])
            })
            .count();
        if inner < (inliers.len() / 30).max(1) {
            continue;
        }
        let residual = (inliers.iter().map(|p| (dot(&n, p) - d).powi(2)).sum::<f64>() / inliers.len() as f64).sqrt();
        fitted.push(Plane {
            normal: n,
            center,
            points: inliers,
            residual,
        });
    }
    fitted
}

fn turn(a: V2, b: V2, c: V2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

pub(crate) fn convex_hull(mut pts: Vec<V2>) -> Vec<V2> {
    pts.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let mut hull = Vec::new();
    for sequence in [false, true] {
        let start = hull.len();
        for i in 0..pts.len() {
            let p = pts[if sequence { pts.len() - 1 - i } else { i }];
            while hull.len() >= start + 2 && turn(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0. {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

#[derive(Clone, Copy)]
struct Extent {
    length: f64,
    axis: V2,
}

fn horizontal_extents(hull: &[V2]) -> Option<(Extent, Extent)> {
    if hull.len() < 3 {
        return None;
    }
    let n = hull.len();
    let mut opposite = 1;
    let mut span = Extent {
        length: 0.,
        axis: [1., 0.],
    };
    let mut width = Extent {
        length: f64::INFINITY,
        axis: [0., 1.],
    };
    for i in 0..n {
        let a = hull[i];
        let b = hull[(i + 1) % n];
        let area = |k: usize| turn(a, b, hull[k % n]);
        while opposite + 1 < i + n && area(opposite + 1) > area(opposite) {
            opposite += 1;
        }
        let edge = dist2(&a, &b);
        let separation = area(opposite) / edge;
        if separation < width.length {
            width = Extent {
                length: separation,
                axis: [(a[1] - b[1]) / edge, (b[0] - a[0]) / edge],
            };
        }
        for k in [opposite, opposite + 1] {
            let p = hull[k % n];
            for q in [a, b] {
                let d = dist2(&p, &q);
                if d > span.length {
                    span = Extent {
                        length: d,
                        axis: [(p[0] - q[0]) / d, (p[1] - q[1]) / d],
                    };
                }
            }
        }
    }
    Some((span, width))
}

pub(crate) fn calipers(hull: &[V2]) -> Option<(f64, f64)> {
    horizontal_extents(hull).map(|(span, width)| (span.length, width.length))
}

pub(crate) fn rig_up(model: &SparseModel) -> Option<V3> {
    let cameras: Vec<_> = model
        .poses
        .iter()
        .filter(|p| p.registered && norm(&row(&p.r_w2c, 1)) > 0.9)
        .collect();
    let mut up = [0.; 3];
    for cam in &cameras {
        up = add(&up, &row(&cam.r_w2c, 1), -1.);
    }
    if norm(&up) < cameras.len() as f64 * 0.15 || cameras.is_empty() {
        return None;
    }
    let mean = unit(&up);
    let mut horizon = vec![vec![0.; 3]; 3];
    for cam in &cameras {
        let right = row(&cam.r_w2c, 0);
        for i in 0..3 {
            for j in 0..3 {
                horizon[i][j] += right[i] * right[j];
            }
        }
    }
    let (values, axes) = sym_eig(&horizon);
    let mut vertical = [axes[0][0], axes[0][1], axes[0][2]];
    if dot(&vertical, &mean) < 0. {
        vertical = vertical.map(|x| -x);
    }
    if values[1] > 0.03 * values[2] && values[0] < 0.03 * values[1] && dot(&vertical, &mean) > 0.8 {
        Some(vertical)
    } else {
        Some(mean)
    }
}

pub(crate) fn architectural_up(fits: &[Plane], prior: Option<V3>) -> Option<V3> {
    let mut candidates = Vec::new();
    for (i, a) in fits.iter().enumerate() {
        if prior.is_some() {
            candidates.push((a.normal, 1));
        }
        for b in &fits[..i] {
            let axis = cross(&a.normal, &b.normal);
            if norm(&axis) > 0.45 {
                candidates.push((unit(&axis), 2));
            }
        }
    }
    let mut best = None;
    let mut high = 0.;
    for (mut axis, families) in candidates {
        let sign_ref = prior.unwrap_or(UP);
        if dot(&axis, &sign_ref) < 0. {
            axis = axis.map(|v| -v);
        }
        let align = dot(&axis, &sign_ref);
        if prior.is_some() && align < 0.74 {
            continue;
        }
        let mut wall_weight = 0.;
        let mut level_weight = 0.;
        for plane in fits {
            let cosine = dot(&axis, &plane.normal).abs();
            if cosine < 0.06 {
                wall_weight += plane.points.len() as f64 * (1. - (cosine / 0.06).powi(2));
            }
            if cosine > 0.998 {
                level_weight += plane.points.len() as f64;
            }
        }
        let score = if prior.is_some() {
            (wall_weight + level_weight) * align.powi(6)
        } else {
            wall_weight * (1. + 0.05 * align)
        };
        if score > high && (families == 2 || prior.is_some()) {
            high = score;
            best = Some(axis);
        }
    }
    best.or(prior)
}

#[derive(Clone, Copy)]
struct Cylinder {
    axis: V3,
    center: V3,
    radius: f64,
    support: usize,
    residual: f64,
}

fn circle_three(a: V2, b: V2, c: V2) -> Option<(V2, f64)> {
    let x = [b[0] - a[0], b[1] - a[1]];
    let y = [c[0] - a[0], c[1] - a[1]];
    let det = 2. * (x[0] * y[1] - x[1] * y[0]);
    let xx = x[0] * x[0] + x[1] * x[1];
    let yy = y[0] * y[0] + y[1] * y[1];
    if det.abs() < 1e-8 * (xx + yy) {
        return None;
    }
    let center = [
        a[0] + (xx * y[1] - yy * x[1]) / det,
        a[1] + (yy * x[0] - xx * y[0]) / det,
    ];
    Some((center, dist2(&a, &center)))
}

fn cylinder(points: &[V3], up: V3, tol: f64) -> Option<Cylinder> {
    if points.len() < 24 {
        return None;
    }
    let (centroid, axes, _) = principal(points);
    let mut best: Option<Cylinder> = None;
    let mut rng = Rng::new(103);
    for axis in [up, axes[0], axes[1], axes[2]] {
        let (u, v) = basis(&axis);
        let proj: Vec<_> = points.iter().map(|p| [dot(p, &u), dot(p, &v)]).collect();
        let min_support = (points.len() / 5).max(20);
        let mut count = min_support;
        let mut fit = None;
        for _ in 0..110 {
            let mut pick = || proj[(rng.next_f64() * proj.len() as f64) as usize];
            let Some((c, r)) = circle_three(pick(), pick(), pick()) else {
                continue;
            };
            if r < 8. * tol {
                continue;
            }
            let n = proj.iter().filter(|p| (dist2(p, &c) - r).abs() <= 5. * tol).count();
            if n > count {
                fit = Some((c, r));
                count = n;
            }
        }
        let Some((seed, mut r)) = fit else { continue };
        let mut axis = axis;
        let mut center = add(&add(&axis.map(|x| x * dot(&centroid, &axis)), &u, seed[0]), &v, seed[1]);
        for gate in [6., 4., 2., 1., 1.] {
            let (u, v) = basis(&axis);
            let mut h = vec![vec![0.; 5]; 5];
            let mut rhs = [0.; 5];
            for p in points {
                let delta = sub(p, &center);
                let z = dot(&delta, &axis);
                let x = dot(&delta, &u);
                let y = dot(&delta, &v);
                let d = x.hypot(y);
                if (d - r).abs() > gate * tol || d <= 0. {
                    continue;
                }
                let j = [x / d, y / d, z * x / d, z * y / d, 1.];
                for i in 0..5 {
                    rhs[i] += j[i] * (d - r);
                    for k in 0..5 {
                        h[i][k] += j[i] * j[k];
                    }
                }
            }
            let Some(delta) = solve_small(&h, &rhs) else { break };
            if delta[2].hypot(delta[3]) > 0.25 || delta[4].abs() > 0.5 * r {
                break;
            }
            center = add(&add(&center, &u, delta[0]), &v, delta[1]);
            axis = unit(&add(&add(&axis, &u, delta[2]), &v, delta[3]));
            r += delta[4];
        }
        let (u, v) = basis(&axis);
        let c = [dot(&center, &u), dot(&center, &v)];
        let proj: Vec<_> = points.iter().map(|p| [dot(p, &u), dot(p, &v)]).collect();
        let inliers: Vec<_> = proj
            .iter()
            .enumerate()
            .filter(|(_, p)| (dist2(p, &c) - r).abs() <= tol)
            .collect();
        if inliers.len() < min_support {
            continue;
        }
        let mut heights: Vec<_> = inliers.iter().map(|(i, _)| dot(&points[*i], &axis)).collect();
        heights.sort_unstable_by(f64::total_cmp);
        let (lo, hi) = (quantile(&heights, 0.001), quantile(&heights, 0.999));
        if hi - lo < 8. * tol {
            continue;
        }
        let mut coverage = [[false; 20]; 3];
        for (i, p) in &inliers {
            let az = (p[1] - c[1]).atan2(p[0] - c[0]).rem_euclid(std::f64::consts::TAU);
            let z = ((dot(&points[*i], &axis) - lo) / (hi - lo) * 3.).clamp(0., 2.) as usize;
            coverage[z][(20. * az / std::f64::consts::TAU) as usize % 20] = true;
        }
        if coverage.iter().any(|bins| bins.iter().filter(|v| **v).count() < 14) {
            continue;
        }
        let residual =
            (inliers.iter().map(|(_, p)| (dist2(p, &c) - r).powi(2)).sum::<f64>() / inliers.len() as f64).sqrt();
        if best
            .is_none_or(|old| inliers.len() > old.support || (inliers.len() == old.support && residual < old.residual))
        {
            let center = add(&add(&axis.map(|x| x * (lo + hi) * 0.5), &u, c[0]), &v, c[1]);
            best = Some(Cylinder {
                axis,
                center,
                radius: r,
                support: inliers.len(),
                residual,
            });
        }
    }
    best
}

fn radial(p: &V3, fit: &Cylinder) -> f64 {
    let d = sub(p, &fit.center);
    norm(&add(&d, &fit.axis, -dot(&d, &fit.axis)))
}

fn box_center(fits: &[Plane], up: &V3) -> Option<V3> {
    struct Pair<'a> {
        sides: [&'a Plane; 2],
        axis: V3,
        mid: f64,
        half: f64,
    }
    fn supported(pair: &Pair, across: &Pair) -> bool {
        pair.sides.iter().all(|side| {
            let mut extent: Vec<_> = side.points.iter().map(|p| dot(p, &across.axis) - across.mid).collect();
            extent.sort_unstable_by(f64::total_cmp);
            quantile(&extent, 0.02) < -0.65 * across.half && quantile(&extent, 0.98) > 0.65 * across.half
        })
    }
    let walls: Vec<_> = fits.iter().filter(|p| dot(&p.normal, up).abs() < 0.08).collect();
    let mut pairs = Vec::new();
    for (i, &a) in walls.iter().enumerate() {
        for &b in &walls[..i] {
            if dot(&a.normal, &b.normal).abs() > 0.998 {
                let axis = unit(&add(&a.normal, up, -dot(&a.normal, up)));
                let (x, y) = (dot(&axis, &a.center), dot(&axis, &b.center));
                pairs.push(Pair {
                    sides: [a, b],
                    axis,
                    mid: 0.5 * (x + y),
                    half: 0.5 * (x - y).abs(),
                });
            }
        }
    }
    for (i, a) in pairs.iter().enumerate() {
        for b in &pairs[..i] {
            let angle = dot(&a.axis, &b.axis);
            if angle.abs() > 0.03 || !supported(a, b) || !supported(b, a) {
                continue;
            }
            let mut centers = Vec::new();
            let mut lower = f64::NEG_INFINITY;
            let mut upper = f64::INFINITY;
            for face in a.sides.iter().chain(&b.sides) {
                let mut heights: Vec<_> = face.points.iter().map(|p| dot(up, p)).collect();
                heights.sort_unstable_by(f64::total_cmp);
                let (z0, z1) = (quantile(&heights, 0.001), quantile(&heights, 0.999));
                lower = lower.max(z0);
                upper = upper.min(z1);
                centers.push(0.5 * (z0 + z1));
            }
            if lower >= upper {
                continue;
            }
            let z = median(centers);
            let mid = add(&up.map(|q| q * z), &a.axis, a.mid);
            return Some(add(
                &mid,
                &add(&b.axis, &a.axis, -angle),
                (b.mid - a.mid * angle) / (1. - angle * angle),
            ));
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Quantity {
    Height,
    Span,
    Width,
    Diameter,
}

fn request_type(request: &MeasurementRequest) -> Option<(Quantity, Option<u32>)> {
    let id = request.id.to_ascii_lowercase();
    let def = request.definition.to_ascii_lowercase();
    let parse = |s: &str| {
        if s.contains("width") || s.contains("parallel tangents") {
            Some(Quantity::Width)
        } else if s.contains("diameter") {
            Some(Quantity::Diameter)
        } else if s.contains("longest") || s.contains("maximum separation") || s.contains("horizontal span") {
            Some(Quantity::Span)
        } else if s.contains("height") || s.contains("rise") || s.contains("vertical span") {
            Some(Quantity::Height)
        } else if s.contains("span") {
            Some(Quantity::Span)
        } else {
            None
        }
    };
    let section = if let Some(rest) = id.strip_prefix("section-") {
        Some(rest.split('-').next()?.parse::<f64>().ok()?)
    } else if let Some((before, _)) = def.split_once('%') {
        Some(
            before
                .trim_end()
                .rsplit(|c: char| !c.is_ascii_digit() && c != '.')
                .next()?
                .parse()
                .ok()?,
        )
    } else {
        None
    };
    if section.is_some_and(|s| !(0.0..=100.).contains(&s)) {
        return None;
    }
    Some((
        parse(&id).or_else(|| parse(&def))?,
        section.map(|s| (s * 1000.).round() as u32),
    ))
}

pub fn measure_model(
    packet: &IngestedPacket,
    model: &SparseModel,
    cloud: &DenseCloud,
) -> Result<(Vec<AutoElement>, Vec<AutoDimension>), String> {
    let points: Vec<_> = cloud
        .points
        .iter()
        .map(|p| p.xyz.map(f64::from))
        .filter(|p| p.iter().all(|x| x.is_finite()))
        .collect();
    let sampled = sample(&points, 3072);
    if sampled.len() < 3 {
        return Ok((vec![], vec![]));
    }
    let sigma = median(
        cloud
            .points
            .iter()
            .map(|p| p.sigma_m as f64)
            .filter(|s| *s >= 0.)
            .collect(),
    );
    let tol = tolerance(&sampled, sigma);
    let original = planes(&sampled, tol);
    let metric = model.frame != FrameKind::ArbitraryScale;
    let up = if metric {
        UP
    } else {
        architectural_up(&original, rig_up(model)).unwrap_or_else(|| principal(&sampled).1[0])
    };
    let (u, v) = basis(&up);
    let vertical_bounds = |pts: &[V3]| {
        let mut heights: Vec<_> = pts.iter().map(|p| dot(p, &up)).collect();
        heights.sort_unstable_by(f64::total_cmp);
        (quantile(&heights, 0.001), quantile(&heights, 0.999))
    };
    let (lo, hi) = vertical_bounds(&points);
    let tube = cylinder(&sampled, up, tol);
    let fits = if let Some(c) = tube {
        planes(
            &sampled
                .iter()
                .copied()
                .filter(|p| (radial(p, &c) - c.radius).abs() > tol)
                .collect::<Vec<_>>(),
            tol,
        )
    } else {
        original
    };
    let mut elements = Vec::new();
    let mut emit = |kind: &str, center: V3| {
        elements.push(AutoElement {
            id: format!("{}-{}", kind, elements.len() + 1),
            kind: kind.into(),
            center_m: center,
        });
    };
    let grade = fits
        .iter()
        .filter(|p| dot(&p.normal, &up).abs() > 0.97 && dot(&p.center, &up) <= lo + 0.1 * (hi - lo) + 2. * tol)
        .min_by(|a, b| dot(&a.center, &up).total_cmp(&dot(&b.center, &up)));
    for fit in &fits {
        let kind = if grade.is_some_and(|g| std::ptr::eq(g, fit)) {
            "ground"
        } else if dot(&fit.normal, &up).abs() < 0.12 {
            "wall"
        } else {
            "plane"
        };
        let (a, b) = if kind == "wall" {
            let a = unit(&cross(&up, &fit.normal));
            (a, cross(&fit.normal, &a))
        } else {
            basis(&fit.normal)
        };
        let trim = if kind == "wall" { 0.02 } else { 0.001 };
        let mut mid = fit.center;
        for axis in [a, b] {
            let mut vals: Vec<_> = sampled
                .iter()
                .filter(|p| dot(&fit.normal, &sub(p, &fit.center)).abs() <= tol)
                .map(|p| dot(&axis, p))
                .collect();
            vals.sort_unstable_by(f64::total_cmp);
            mid = add(
                &mid,
                &axis,
                (quantile(&vals, trim) + quantile(&vals, 1. - trim)) * 0.5 - dot(&axis, &mid),
            );
        }
        emit(kind, mid);
    }
    if let Some(c) = tube {
        emit("cylinder", c.center);
    }
    let box_mid = box_center(&fits, &up);
    if let Some(center) = box_mid {
        emit("box", center);
    }

    let factor = if metric {
        Some((1., crate::fusion::relative_scale_sigma(model).unwrap_or(0.)))
    } else {
        crate::fusion::hint_factor(packet, model, &points, &up, &fits)
    };
    let Some((scale, relative_sigma)) = factor else {
        return Ok((elements, vec![]));
    };
    let pose_variance = |dir: &V3| {
        median(
            model
                .poses
                .iter()
                .filter(|p| p.registered)
                .map(|p| dot(dir, &mv3(&p.cov_center, dir)).max(0.))
                .collect(),
        )
    };
    let residual = median(
        fits.iter()
            .map(|p| p.residual)
            .chain(tube.iter().map(|c| c.residual))
            .collect(),
    );
    let point_sigma = sigma.max(residual);
    let closed_box = box_mid.is_some()
        && fits.len() == 6
        && fits.iter().filter(|p| dot(&p.normal, &up).abs() > 0.995).count() == 2
        && fits.iter().map(|p| p.points.len()).sum::<usize>() >= sampled.len() * 9 / 10;
    let surface_points = if closed_box && sigma > 0. {
        points
            .iter()
            .map(|p| {
                let mut q = *p;
                for plane in &fits {
                    let d = dot(&plane.normal, &sub(p, &plane.center));
                    if d.abs() < 4.5 * sigma {
                        q = add(&q, &plane.normal, -d);
                    }
                }
                q
            })
            .collect()
    } else {
        points
    };
    let (lo, hi) = vertical_bounds(&surface_points);
    let support_leverage = if closed_box && sigma > 0. {
        Some((7. / fits.iter().map(|p| p.points.len()).min().unwrap_or(1) as f64).sqrt())
    } else {
        None
    };
    let gsd = packet.gsd_floor_m.unwrap_or(0.).max(0.);
    let mut dimensions = Vec::new();
    let mut seen = HashSet::new();
    let mut sections = HashMap::new();
    for request in &packet.requests {
        let Some((quantity, section)) = request_type(request) else {
            continue;
        };
        if request.id.trim().is_empty() || !seen.insert(&request.id) {
            continue;
        }
        if quantity == Quantity::Diameter && section.is_none() {
            if let Some(c) = tube.filter(|c| c.support > sampled.len() / 2) {
                let value_m = 2. * c.radius * scale;
                let (a, b) = basis(&c.axis);
                let error = (scale
                    * (pose_variance(&a) + pose_variance(&b) + 4. * point_sigma.powi(2) / c.support as f64).sqrt())
                .hypot(value_m * relative_sigma)
                .max(gsd);
                dimensions.push(AutoDimension {
                    id: request.id.clone(),
                    value_m,
                    error_m: Some(error),
                });
                continue;
            }
        }
        let mut leverage = 1.;
        let (value, direction) = if quantity == Quantity::Height && section.is_none() {
            (hi - lo, up)
        } else {
            let bounds = sections.entry(section).or_insert_with(|| {
                let level = section.map(|s| lo + (hi - lo) * s as f64 / 100000.);
                let band = if cloud.kind == "sparse SfM" { 0.005 } else { 0.002 } / scale;
                let xy: Vec<_> = surface_points
                    .iter()
                    .filter(|p| level.is_none_or(|h| (dot(p, &up) - h).abs() <= band))
                    .map(|p| [dot(p, &u), dot(p, &v)])
                    .collect();
                if level.is_some() && xy.len() < 8 {
                    return None;
                }
                let count = xy.len();
                horizontal_extents(&convex_hull(xy)).map(|(span, width)| (span, width, count))
            });
            let Some((span, width, count)) = *bounds else { continue };
            leverage = (2. * (count as f64).ln()).sqrt().max(1.);
            let e = match quantity {
                Quantity::Width => width,
                Quantity::Height => continue,
                Quantity::Diameter | Quantity::Span => span,
            };
            (e.length, add(&u.map(|x| x * e.axis[0]), &v, e.axis[1]))
        };
        let value_m = value * scale;
        let sampling_error = point_sigma * support_leverage.unwrap_or(leverage);
        let error = (scale * (2. * (pose_variance(&direction) + sampling_error * sampling_error)).sqrt())
            .hypot(value_m * relative_sigma)
            .max(gsd);
        if value_m.is_finite() && value_m >= 0. && error.is_finite() {
            dimensions.push(AutoDimension {
                id: request.id.clone(),
                value_m,
                error_m: Some(error),
            });
        }
    }
    Ok((elements, dimensions))
}
