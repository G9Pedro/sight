use super::fit::frame;
use super::outline::simplify_open;
use super::{BoxPrim, CylinderPrim, PlanePrim, Polyline, Primitive, Section, SpherePrim};
use crate::auto_types::DensePoint;
use crate::geom::{add, cross, dot, norm, sub, unit, V2, V3};
use crate::scheduler::prelude::*;
use std::collections::HashMap;

pub struct Cut {
    pub label: String,
    pub point: V3,
    pub normal: V3,
}

pub fn parse_cut(spec: &str, up: Option<(&V3, &V3)>) -> crate::error::Result<Cut> {
    let (axis, value) =
        spec.split_once('=').ok_or_else(|| format!("--section \"{spec}\": write axis=value, e.g. z=1.5"))?;
    let numbers: Result<Vec<f64>, _> = value.split(',').map(|v| v.trim().parse::<f64>()).collect();
    let numbers = numbers.map_err(|_| format!("--section \"{spec}\": \"{value}\" is not a number"))?;
    let one = || {
        if numbers.len() == 1 && numbers[0].is_finite() {
            Ok(numbers[0])
        } else {
            Err(format!("--section \"{spec}\": give one value"))
        }
    };
    let label = spec.to_string();
    match axis.trim() {
        "x" => Ok(Cut { label, point: [one()?, 0., 0.], normal: [1., 0., 0.] }),
        "y" => Ok(Cut { label, point: [0., one()?, 0.], normal: [0., 1., 0.] }),
        "z" => Ok(Cut { label, point: [0., 0., one()?], normal: [0., 0., 1.] }),
        "up" => {
            let (origin, normal) = up.ok_or_else(|| format!("--section \"{spec}\": no dominant plane was fitted to measure \"up\" from; use x=, y=, z= or n="))?;
            Ok(Cut { label, point: add(origin, normal, one()?), normal: *normal })
        }
        "n" => {
            if numbers.len() != 4
                || numbers.iter().any(|v| !v.is_finite())
                || norm(&[numbers[0], numbers[1], numbers[2]]) < 1e-9
            {
                return Err(crate::Error::InvalidInput(format!("--section \"{spec}\": give n=nx,ny,nz,d")));
            }
            let len = norm(&[numbers[0], numbers[1], numbers[2]]);
            let normal = [numbers[0] / len, numbers[1] / len, numbers[2] / len];
            Ok(Cut { label, point: add(&[0.; 3], &normal, numbers[3] / len), normal })
        }
        other => Err(crate::Error::InvalidInput(format!(
            "--section \"{spec}\": unknown axis \"{other}\" (x, y, z, up or n)"
        ))),
    }
}

fn cell_of(p: &V2, cell: f64) -> (i64, i64) {
    ((p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64)
}

fn bin(points: &[V2], cell: f64) -> HashMap<(i64, i64), Vec<u32>> {
    let mut grid: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
    for (i, p) in points.iter().enumerate() {
        grid.entry(cell_of(p, cell)).or_default().push(i as u32);
    }
    grid
}

fn centroids(points: &[V2], cell: f64, min_count: usize) -> Vec<V2> {
    let mut sums: HashMap<(i64, i64), (f64, f64, usize)> = HashMap::new();
    for p in points {
        let e = sums.entry(cell_of(p, cell)).or_insert((0., 0., 0));
        e.0 += p[0];
        e.1 += p[1];
        e.2 += 1;
    }
    let mut keys: Vec<_> = sums.iter().filter(|(_, v)| v.2 >= min_count).map(|(k, _)| *k).collect();
    keys.sort_unstable();
    keys.iter().map(|k| [sums[k].0 / sums[k].2 as f64, sums[k].1 / sums[k].2 as f64]).collect()
}

fn near<'a>(
    grid: &'a HashMap<(i64, i64), Vec<u32>>,
    p: &V2,
    cell: f64,
    reach: i64,
) -> impl Iterator<Item = u32> + 'a {
    let c = cell_of(p, cell);
    (-reach..=reach)
        .flat_map(move |dx| (-reach..=reach).filter_map(move |dy| grid.get(&(c.0 + dx, c.1 + dy))))
        .flatten()
        .copied()
}

fn thin(points: &[V2], cell: f64) -> Vec<V2> {
    let grid = bin(points, cell);
    let radius = 2.5 * cell;
    points
        .iter()
        .map(|p| {
            let (mut sx, mut sy, mut m) = (0., 0., 0.);
            let mut local = vec![];
            for j in near(&grid, p, cell, 3) {
                let q = points[j as usize];
                if (q[0] - p[0]).hypot(q[1] - p[1]) <= radius {
                    sx += q[0];
                    sy += q[1];
                    m += 1.;
                    local.push(q);
                }
            }
            if local.len() < 3 {
                return *p;
            }
            let mean = [sx / m, sy / m];
            let (mut xx, mut xy, mut yy) = (0., 0., 0.);
            for q in &local {
                let d = [q[0] - mean[0], q[1] - mean[1]];
                xx += d[0] * d[0];
                xy += d[0] * d[1];
                yy += d[1] * d[1];
            }
            let angle = 0.5 * (2. * xy).atan2(xx - yy);
            let dir = [angle.cos(), angle.sin()];
            let major = xx * dir[0] * dir[0] + 2. * xy * dir[0] * dir[1] + yy * dir[1] * dir[1];
            if xx + yy - major > 0.4 * major {
                return *p;
            }
            let t = (p[0] - mean[0]) * dir[0] + (p[1] - mean[1]) * dir[1];
            [mean[0] + t * dir[0], mean[1] + t * dir[1]]
        })
        .collect()
}

fn chain(nodes: &[V2], cell: f64) -> Vec<(Vec<V2>, bool)> {
    let grid = bin(nodes, cell);
    let reach = 2.3 * cell;
    let mut used = vec![false; nodes.len()];
    let degree: Vec<usize> = nodes
        .iter()
        .map(|p| {
            near(&grid, p, cell, 3)
                .filter(|j| (nodes[*j as usize][0] - p[0]).hypot(nodes[*j as usize][1] - p[1]) <= reach)
                .count()
        })
        .collect();
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by_key(|i| degree[*i]);
    let step = |from: usize, dir: Option<V2>, used: &[bool]| -> Option<usize> {
        let p = nodes[from];
        let mut best: Option<(f64, usize)> = None;
        for j in near(&grid, &p, cell, 3) {
            let j = j as usize;
            if used[j] || j == from {
                continue;
            }
            let d = [nodes[j][0] - p[0], nodes[j][1] - p[1]];
            let len = d[0].hypot(d[1]);
            if len > reach || len < 1e-12 {
                continue;
            }
            let turn = dir.map_or(1., |v| (d[0] * v[0] + d[1] * v[1]) / len);
            if turn < 0.2 {
                continue;
            }
            let cost = len / cell + 1.5 * (1. - turn);
            if best.is_none_or(|b| cost < b.0) {
                best = Some((cost, j));
            }
        }
        best.map(|b| b.1)
    };
    let absorb = |at: usize, used: &mut [bool]| {
        let p = nodes[at];
        for j in near(&grid, &p, cell, 1) {
            if (nodes[j as usize][0] - p[0]).hypot(nodes[j as usize][1] - p[1]) <= 0.8 * cell {
                used[j as usize] = true;
            }
        }
        used[at] = true;
    };
    let mut lines = vec![];
    for start in order {
        if used[start] {
            continue;
        }
        absorb(start, &mut used);
        let mut line = vec![start];
        for pass in 0..2 {
            loop {
                let last = line[line.len() - 1];
                let dir = (line.len() > 1).then(|| {
                    let back = line[line.len() - (line.len().min(4))];
                    let d = [nodes[last][0] - nodes[back][0], nodes[last][1] - nodes[back][1]];
                    let len = d[0].hypot(d[1]).max(1e-300);
                    [d[0] / len, d[1] / len]
                });
                let Some(next) = step(last, dir, &used) else { break };
                absorb(next, &mut used);
                line.push(next);
            }
            if pass == 0 {
                line.reverse();
            }
        }
        if line.len() < 5 {
            continue;
        }
        let pts: Vec<V2> = line.iter().map(|i| nodes[*i]).collect();
        let length: f64 = pts.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum();
        if length < 8. * cell {
            continue;
        }
        let gap = (pts[0][0] - pts[pts.len() - 1][0]).hypot(pts[0][1] - pts[pts.len() - 1][1]);
        let closed = gap <= 2.5 * cell && length > 12. * cell;
        lines.push((simplify_open(&pts, 0.4 * cell), closed));
    }
    lines
}

pub fn cut_cloud(
    points: &[DensePoint],
    cut: &Cut,
    u: &V3,
    v: &V3,
    cell: f64,
    half_thickness: f64,
) -> Vec<(Vec<V2>, bool)> {
    let flat: Vec<V2> = points
        .par_iter()
        .filter_map(|p| {
            let q = [p.xyz[0] as f64, p.xyz[1] as f64, p.xyz[2] as f64];
            if !q.iter().all(|x| x.is_finite()) {
                return None;
            }
            let d = sub(&q, &cut.point);
            (dot(&d, &cut.normal).abs() <= half_thickness).then(|| [dot(&d, u), dot(&d, v)])
        })
        .collect();
    let mut nodes = centroids(&flat, cell, 2);
    let grid = bin(&nodes, cell);
    nodes = nodes.iter().filter(|p| near(&grid, p, cell, 2).count() >= 3).copied().collect();
    for _ in 0..3 {
        nodes = thin(&nodes, cell);
    }
    chain(&centroids(&nodes, 0.7 * cell, 1), cell)
}

fn lift(cut: &Cut, u: &V3, v: &V3, p: &V2) -> V3 {
    add(&add(&cut.point, u, p[0]), v, p[1])
}

fn plane_cut(pl: &PlanePrim, cut: &Cut) -> Vec<(Vec<V3>, bool)> {
    let dir = cross(&pl.normal, &cut.normal);
    if norm(&dir) < 1e-6 {
        return vec![];
    }
    let dir = unit(&dir);
    let m = [pl.normal.to_vec(), cut.normal.to_vec(), dir.to_vec()];
    let rhs = [pl.offset, dot(&cut.normal, &cut.point), dot(&dir, &pl.point)];
    let Some(x) = crate::linalg::solve_small(&m, &rhs) else { return vec![] };
    let origin = [x[0], x[1], x[2]];
    let to_uv = |p: &V3| -> V2 {
        let d = sub(p, &pl.point);
        [dot(&d, &pl.u), dot(&d, &pl.v)]
    };
    let (o, t) = (to_uv(&origin), [dot(&dir, &pl.u), dot(&dir, &pl.v)]);
    let mut hits: Vec<f64> = vec![];
    for ring in std::iter::once(&pl.outline.outer).chain(pl.outline.holes.iter()) {
        for i in 0..ring.len() {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            let side = |p: &V2| (p[0] - o[0]) * t[1] - (p[1] - o[1]) * t[0];
            let (sa, sb) = (side(&a), side(&b));
            if (sa > 0.) != (sb > 0.) {
                let f = sa / (sa - sb);
                let p = [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])];
                hits.push((p[0] - o[0]) * t[0] + (p[1] - o[1]) * t[1]);
            }
        }
    }
    hits.sort_unstable_by(f64::total_cmp);
    hits.chunks_exact(2)
        .filter(|c| c[1] - c[0] > 1e-9)
        .map(|c| (vec![add(&origin, &dir, c[0]), add(&origin, &dir, c[1])], false))
        .collect()
}

fn cylinder_cut(c: &CylinderPrim, cut: &Cut) -> Vec<(Vec<V3>, bool)> {
    let (e1, e2) = frame(&c.axis);
    let along = dot(&cut.normal, &c.axis);
    let offset = dot(&cut.normal, &cut.point);
    if along.abs() < 1e-6 {
        let delta = dot(&cut.normal, &c.base) - offset;
        if delta.abs() >= c.radius {
            return vec![];
        }
        let phase = dot(&cut.normal, &e2).atan2(dot(&cut.normal, &e1));
        let open = (-delta / c.radius).acos();
        let foot = |angle: f64| add(&add(&c.base, &e1, c.radius * angle.cos()), &e2, c.radius * angle.sin());
        let (a, b) = (foot(phase + open), foot(phase - open));
        let (a2, b2) = (add(&a, &c.axis, c.height), add(&b, &c.axis, c.height));
        return if c.solid {
            vec![(vec![a, a2, b2, b], true)]
        } else {
            vec![(vec![a, a2], false), (vec![b, b2], false)]
        };
    }
    let steps = 144;
    let height_at = |i: usize| {
        let angle = i as f64 / steps as f64 * std::f64::consts::TAU;
        let g = add(&add(&c.base, &e1, c.radius * angle.cos()), &e2, c.radius * angle.sin());
        (g, (offset - dot(&cut.normal, &g)) / along)
    };
    let ok = |t: f64| t >= 0. && t <= c.height;
    let samples: Vec<(V3, f64)> = (0..steps).map(height_at).collect();
    if samples.iter().all(|s| ok(s.1)) {
        return vec![(samples.iter().map(|(g, t)| add(g, &c.axis, *t)).collect(), true)];
    }
    let Some(first) = (0..steps).find(|i| !ok(samples[*i].1)) else { return vec![] };
    let mut arcs: Vec<Vec<V3>> = vec![];
    let mut current: Vec<V3> = vec![];
    for k in 1..=steps {
        let (i, prev) = ((first + k) % steps, (first + k - 1) % steps);
        let ((g, t), (gp, tp)) = (samples[i], samples[prev]);
        if ok(t) != ok(tp) {
            let bound = if (if ok(t) { tp } else { t }) < 0. { 0. } else { c.height };
            let f = (bound - tp) / (t - tp);
            let edge = add(&add(&gp, &sub(&g, &gp), f), &c.axis, bound);
            current.push(edge);
            if !ok(t) {
                arcs.push(std::mem::take(&mut current));
            }
        }
        if ok(t) {
            current.push(add(&g, &c.axis, t));
        }
    }
    arcs.retain(|a| a.len() >= 2);
    if c.solid && !arcs.is_empty() {
        vec![(arcs.concat(), true)]
    } else {
        arcs.into_iter().map(|a| (a, false)).collect()
    }
}

fn sphere_cut(s: &SpherePrim, cut: &Cut, u: &V3, v: &V3) -> Vec<(Vec<V3>, bool)> {
    let delta = dot(&cut.normal, &sub(&s.center, &cut.point));
    if delta.abs() >= s.radius {
        return vec![];
    }
    let r = (s.radius * s.radius - delta * delta).sqrt();
    let centre = add(&s.center, &cut.normal, -delta);
    vec![(
        (0..96)
            .map(|i| i as f64 / 96. * std::f64::consts::TAU)
            .map(|a| add(&add(&centre, u, r * a.cos()), v, r * a.sin()))
            .collect(),
        true,
    )]
}

fn box_cut(b: &BoxPrim, cut: &Cut, u: &V3, v: &V3) -> Vec<(Vec<V3>, bool)> {
    let corner = |bits: usize| {
        let mut p = b.center;
        for m in 0..3 {
            p = add(&p, &b.axes[m], if bits >> m & 1 == 1 { b.size[m] / 2. } else { -b.size[m] / 2. });
        }
        p
    };
    let mut hits: Vec<V3> = vec![];
    for a in 0..8usize {
        for m in 0..3 {
            if a >> m & 1 == 1 {
                continue;
            }
            let (p, q) = (corner(a), corner(a | 1 << m));
            let (sp, sq) = (dot(&cut.normal, &sub(&p, &cut.point)), dot(&cut.normal, &sub(&q, &cut.point)));
            if (sp > 0.) != (sq > 0.) {
                hits.push(add(&p, &sub(&q, &p), sp / (sp - sq)));
            }
        }
    }
    if hits.len() < 3 {
        return vec![];
    }
    let mut mid = [0.; 3];
    for h in &hits {
        mid = add(&mid, h, 1. / hits.len() as f64);
    }
    let angle = |p: &V3| dot(&sub(p, &mid), v).atan2(dot(&sub(p, &mid), u));
    hits.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
    vec![(hits, true)]
}

pub fn section(
    index: usize,
    cut: &Cut,
    points: &[DensePoint],
    primitives: &[Primitive],
    cell: f64,
    half_thickness: f64,
) -> Section {
    let (u, v) = frame(&cut.normal);
    let mut polylines = vec![];
    for (line, closed) in cut_cloud(points, cut, &u, &v, cell, half_thickness) {
        polylines.push(Polyline {
            source: "cloud".into(),
            primitive: None,
            closed,
            points: line.iter().map(|p| lift(cut, &u, &v, p)).collect(),
            uv: line,
        });
    }
    for prim in primitives {
        let (id, lines) = match prim {
            Primitive::Plane(p) if p.part_of.is_none() => (&p.id, plane_cut(p, cut)),
            Primitive::Plane(p) => (&p.id, vec![]),
            Primitive::Cylinder(c) => (&c.id, cylinder_cut(c, cut)),
            Primitive::Sphere(s) => (&s.id, sphere_cut(s, cut, &u, &v)),
            Primitive::Box(b) => (&b.id, box_cut(b, cut, &u, &v)),
        };
        for (line, closed) in lines {
            let uv =
                line.iter().map(|p| [dot(&sub(p, &cut.point), &u), dot(&sub(p, &cut.point), &v)]).collect();
            polylines.push(Polyline {
                source: "model".into(),
                primitive: Some(id.clone()),
                closed,
                points: line,
                uv,
            });
        }
    }
    Section {
        id: format!("section-{}", index + 1),
        label: cut.label.clone(),
        point: cut.point,
        normal: cut.normal,
        u,
        v,
        thickness: 2. * half_thickness,
        polylines,
    }
}
