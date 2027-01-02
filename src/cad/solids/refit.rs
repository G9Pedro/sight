//! Refit detected solids on the raw points and keep the linearized residuals.
use super::fit2d::{Circle, Rect};
use super::noise::{Row, K};
use super::shape::*;
use super::util::*;
use super::Context;
use crate::geom::{V2, V3};
use std::f64::consts::TAU;

/// Raw points per solid that a refit reads.
const MOST: usize = 40_000;

/// A refitted solid. `latent` holds the fitted and derived coordinates from which the reported
/// parameters follow: [x, y, radius, top, base] for a cylinder and
/// [yaw, -x, +x, -y, +y, top, base] for a box, offsets measured from `pivot`.
pub struct Fit {
    pub solid: Solid,
    pub rows: Vec<Row>,
    /// Latent index of each fitted column.
    pub columns: Vec<usize>,
    pub latent: Vec<f64>,
    pub pivot: V2,
    /// Disagreement of two halves, as a one-sigma error of their mean, per latent coordinate.
    pub split: Vec<f64>,
    /// Share of the observed surface that holds points.
    pub coverage: f64,
}

impl Fit {
    /// Spread of the residuals as a share of the band. A truncated Gaussian nears 0.58.
    pub fn fill(&self) -> f64 {
        rms(self.rows.iter().map(|r| r.r)) / band(&self.solid)
    }

    /// Residuals of each surface on its own, with its own tilt, for estimating noise.
    pub fn surfaces(&self) -> Vec<(Vec<Row>, usize)> {
        let mut out = vec![];
        let mut first = 0;
        if let Body::Cylinder(_) = self.solid.body {
            out.push((self.rows.iter().filter(|r| r.group == 0).copied().collect(), 3));
            first = 4;
        }
        out.extend((first..5).filter_map(|g| {
            let own: Vec<&Row> = self.rows.iter().filter(|r| r.group == g).collect();
            if own.len() < 30 {
                return None;
            }
            let n = own.len() as f64;
            let mu = own.iter().fold([0., 0.], |m, r| add2(m, r.uv, 1. / n));
            let mut eq = Normal::new(3);
            let jac = |r: &Row| [1., r.uv[0] - mu[0], r.uv[1] - mu[1]];
            own.iter().for_each(|r| eq.add(&jac(r), r.r, 1.));
            let x = eq.solve()?;
            let rows = own
                .iter()
                .map(|r| {
                    let a = jac(r);
                    let mut j = [0.; K];
                    j[..3].copy_from_slice(&a);
                    Row { j, r: r.r + a[0] * x[0] + a[1] * x[1] + a[2] * x[2], ..**r }
                })
                .collect();
            Some((rows, 3))
        }));
        out
    }
}

fn xy(p: &V3) -> V2 {
    [p[0], p[1]]
}

/// Band of raw residuals a refit accepts.
pub fn band(s: &Solid) -> f64 {
    4. * s.s
}

/// `pool` holds raw points around the solid. `widen` is the least band the noise model asks for.
pub fn refit(solid: &Solid, pool: &[V3], widen: f64, cx: &Context) -> Fit {
    let pool = thin(pool, MOST);
    let b = band(solid).max(widen.min(3. * band(solid)));
    let mut fit = match &solid.body {
        Body::Cylinder(c) => cylinder(solid, c, &pool, b),
        Body::Box(k) => block(solid, k, &pool, b, false),
        Body::Panel(k) => block(solid, k, &pool, b, true),
    };
    fit.coverage = coverage(&fit, cx);
    fit
}

fn solve(rows: &[Row], k: usize) -> Option<Vec<f64>> {
    if k == 0 || rows.len() < 10 * k {
        return None;
    }
    let mut eq = Normal::new(k);
    rows.iter().for_each(|r| eq.add(&r.j, r.r, 1.));
    eq.solve()
}

/// Half the difference between fits to the lower and upper halves of the walls.
fn split(rows: &[Row], columns: &[usize], size: usize) -> Vec<f64> {
    let mut out = vec![0.; size];
    let walls: Vec<&Row> = rows.iter().filter(|r| r.group < 4).collect();
    let mid = median_of(walls.iter().map(|r| r.p[2]));
    // The top column has no wall rows, so fit only the columns the walls constrain.
    let k = columns.len();
    let wall_cols: Vec<usize> = (0..k).filter(|c| walls.iter().any(|r| r.j[*c] != 0.)).collect();
    let pick = |upper: bool| -> Vec<Row> {
        walls
            .iter()
            .filter(|r| (r.p[2] >= mid) == upper)
            .map(|r| {
                let mut j = [0.; K];
                wall_cols.iter().enumerate().for_each(|(i, c)| j[i] = r.j[*c]);
                Row { j, ..**r }
            })
            .collect()
    };
    if let (Some(a), Some(b)) = (solve(&pick(false), wall_cols.len()), solve(&pick(true), wall_cols.len())) {
        for (i, c) in wall_cols.iter().enumerate() {
            out[columns[*c]] = 0.5 * (a[i] - b[i]).abs();
        }
    }
    let roof: Vec<&Row> = rows.iter().filter(|r| r.group == 4).collect();
    if roof.len() >= 40 {
        if let Some(c) = (0..k).find(|c| roof[0].j[*c] != 0.) {
            let mid = median_of(roof.iter().map(|r| r.uv[0]));
            let half = |upper: bool| mean(roof.iter().filter(|r| (r.uv[0] >= mid) == upper).map(|r| r.r));
            out[columns[c]] = 0.5 * (half(true) - half(false)).abs();
        }
    }
    out
}

fn margin(len: f64, b: f64) -> f64 {
    (1.5 * b).min(0.15 * len)
}

fn roof_points(s: &Solid, pool: &[V3], b: f64) -> Vec<V3> {
    if !s.top.observed() {
        return vec![];
    }
    let inset = margin(2. * s.reach(), b);
    pool.iter().copied().filter(|p| (p[2] - s.z1).abs() < b && s.inside(xy(p), inset)).collect()
}

fn cylinder(solid: &Solid, cyl: &Cylinder, pool: &[V3], b: f64) -> Fit {
    let mut s = solid.clone();
    let b = b.min(0.4 * cyl.circle.r);
    let (z0, z1) = s.seen;
    let m = margin(z1 - z0, b);
    let (start, len) = cyl.arc;
    let full = len >= 300f64.to_radians();
    let cut = if full { 0. } else { 10f64.to_radians().min(0.1 * len) };
    let along = |c: &Circle, p: V2| (c.angle(p) - start).rem_euclid(TAU);
    let mut c = cyl.circle;
    let select = |c: &Circle| -> Vec<V3> {
        pool.iter()
            .copied()
            .filter(|p| {
                p[2] > z0 + m
                    && p[2] < z1 - m
                    && c.res(xy(p)).abs() < b
                    && (full || (cut..len - cut).contains(&along(c, xy(p))))
            })
            .collect()
    };
    let row = |c: &Circle, p: V3| {
        let d = sub2(xy(&p), c.c);
        let l = len2(d).max(1e-300);
        Row {
            p,
            r: l - c.r,
            j: [-d[0] / l, -d[1] / l, -1., 0., 0., 0.],
            group: 0,
            uv: [p[2], c.r * along(c, xy(&p))],
        }
    };
    let mut rows: Vec<Row> = vec![];
    for _ in 0..3 {
        let pts = select(&c);
        for _ in 0..8 {
            rows = pts.iter().map(|p| row(&c, *p)).collect();
            let Some(x) = solve(&rows, 3) else { break };
            let next = Circle { c: [c.c[0] + x[0], c.c[1] + x[1]], r: c.r + x[2] };
            // A refit that runs away from the detection has caught something else.
            if dist(next.c, cyl.circle.c) > 0.3 * cyl.circle.r
                || (next.r - cyl.circle.r).abs() > 0.3 * cyl.circle.r
            {
                c = cyl.circle;
                break;
            }
            c = next;
            if x.iter().all(|v| v.abs() < 1e-4 * s.s) {
                break;
            }
        }
    }
    rows = select(&c).into_iter().map(|p| row(&c, p)).collect();
    if rows.len() < 30 {
        c = cyl.circle;
        rows = s.support.iter().map(|o| row(&c, [o.x[0], o.x[1], o.z])).collect();
    }
    let mut columns = vec![0, 1, 2];
    s.body = Body::Cylinder(Cylinder { circle: c, ..cyl.clone() });
    let mut roof = roof_points(&s, pool, b);
    if roof.len() >= 20 {
        for _ in 0..2 {
            s.z1 = mean(roof.iter().map(|p| p[2]));
            roof = roof_points(&s, pool, b);
        }
    }
    if roof.len() >= 20 {
        s.z1 = mean(roof.iter().map(|p| p[2]));
        columns.push(3);
        let top = s.z1;
        rows.extend(roof.iter().map(|p| Row {
            p: *p,
            r: p[2] - top,
            j: [0., 0., 0., -1., 0., 0.],
            group: 4,
            uv: sub2(xy(p), c.c),
        }));
    } else {
        s.top = Basis::Extent;
    }
    let latent = vec![c.c[0], c.c[1], c.r, s.z1, s.z0];
    let split = split(&rows, &columns, latent.len());
    Fit { solid: s, rows, columns, latent, pivot: c.c, split, coverage: 0. }
}

/// Joint least squares of yaw, side offsets and top height.
fn block(solid: &Solid, blk: &Block, pool: &[V3], b: f64, panel: bool) -> Fit {
    let mut s = solid.clone();
    let pivot = rect_centre(&blk.rect);
    let size = rect_size(&blk.rect);
    let mut yaw = blk.rect.theta;
    // Offsets in the rotated frame about the pivot: -x, +x, -y, +y, top.
    let mut off = [-0.5 * size[0], 0.5 * size[0], -0.5 * size[1], 0.5 * size[1], s.z1];
    let mut seen = [false; 5];
    for f in 0..4 {
        seen[f] = blk.sides[f].observed();
    }
    if panel {
        (off[2], off[3], seen[3]) = (0., 0., false);
    }
    seen[4] = s.top.observed() && !panel;
    let first = off;
    let (z0, z1) = s.seen;
    let mz = margin(z1 - z0, b);
    let limit = |f: usize| if panel { b } else { b.min(0.3 * size[f / 2]) };

    let gather = |yaw: f64, off: &[f64; 5], seen: &[bool; 5]| -> Vec<(usize, V3)> {
        let mut out = vec![];
        for p in pool {
            let q = to_frame(sub2(xy(p), pivot), yaw);
            let within = |k: usize| {
                let m = margin(off[2 * k + 1] - off[2 * k], b);
                q[k] > off[2 * k] + m && q[k] < off[2 * k + 1] - m
            };
            if seen[4] && (p[2] - off[4]).abs() < b && within(0) && within(1) {
                out.push((4, *p));
                continue;
            }
            if p[2] <= z0 + mz || p[2] >= z1 - mz {
                continue;
            }
            for f in 0..4 {
                if seen[f] && (q[f / 2] - off[f]).abs() < limit(f) && within(1 - f / 2) {
                    out.push((f, *p));
                    break;
                }
            }
        }
        out
    };
    let mut pts = gather(yaw, &off, &seen);
    for (f, on) in seen.iter_mut().enumerate() {
        if *on && pts.iter().filter(|(g, _)| *g == f).count() < 20 {
            *on = false;
        }
    }
    let mut columns = vec![];
    let mut col = [0usize; 5];
    if seen[..4].iter().any(|v| *v) {
        columns.push(0);
    }
    for f in 0..5 {
        if seen[f] {
            col[f] = columns.len();
            columns.push(f + 1);
        }
    }
    let k = columns.len();
    let row = |f: usize, p: V3, yaw: f64, off: &[f64; 5]| {
        let q = to_frame(sub2(xy(&p), pivot), yaw);
        let mut j = [0.; K];
        if f == 4 {
            j[col[4]] = -1.;
            return Row { p, r: p[2] - off[4], j, group: 4, uv: q };
        }
        let a = f / 2;
        let sign = if f % 2 == 0 { -1. } else { 1. };
        // Turning the frame by +d moves q by d * (q1, -q0).
        j[0] = sign * if a == 0 { q[1] } else { -q[0] };
        j[col[f]] = -sign;
        Row { p, r: sign * (q[a] - off[f]), j, group: f, uv: [q[1 - a], p[2]] }
    };
    let mut rows: Vec<Row> = vec![];
    if k > 0 {
        for _ in 0..3 {
            pts = gather(yaw, &off, &seen);
            for _ in 0..8 {
                rows = pts.iter().map(|(f, p)| row(*f, *p, yaw, &off)).collect();
                let Some(x) = solve(&rows, k) else { break };
                let (mut ny, mut no) = (yaw, off);
                for (c, l) in columns.iter().enumerate() {
                    if *l == 0 {
                        ny += x[c];
                    } else {
                        no[l - 1] += x[c];
                    }
                }
                if (ny - blk.rect.theta).abs() > 0.1 || (0..5).any(|f| (no[f] - first[f]).abs() > 2. * b) {
                    (yaw, off) = (blk.rect.theta, first);
                    break;
                }
                (yaw, off) = (ny, no);
                if x.iter().skip(1).all(|v| v.abs() < 1e-4 * s.s) && x[0].abs() < 1e-6 {
                    break;
                }
            }
        }
        rows = gather(yaw, &off, &seen).into_iter().map(|(f, p)| row(f, p, yaw, &off)).collect();
    }
    let mut sides = blk.sides;
    for f in 0..4 {
        if sides[f].observed() && !seen[f] && !(panel && f == 3) {
            sides[f] = Basis::WallEnd;
        }
    }
    if !seen[4] {
        s.top = Basis::Extent;
    }
    s.z1 = off[4];
    let c = to_frame(pivot, yaw);
    let half = if panel { 0.5 * size[1] } else { 0. };
    if panel {
        (off[2], off[3]) = (off[2] - half, off[2] + half);
    }
    let rect = Rect { theta: yaw, lo: [c[0] + off[0], c[1] + off[2]], hi: [c[0] + off[1], c[1] + off[3]] };
    let body = Block { rect, sides };
    s.body = if panel { Body::Panel(body) } else { Body::Box(body) };
    let latent = vec![yaw, off[0], off[1], off[2], off[3], s.z1, s.z0];
    let split = split(&rows, &columns, latent.len());
    Fit { solid: s, rows, columns, latent, pivot, split, coverage: 0. }
}

/// Share of cells on the fitted surfaces that hold points.
fn coverage(f: &Fit, cx: &Context) -> f64 {
    let (mut filled, mut total) = (0usize, 0usize);
    for g in 0..5 {
        let uv: Vec<V2> = f.rows.iter().filter(|r| r.group == g).map(|r| r.uv).collect();
        if uv.is_empty() {
            continue;
        }
        let (lo, hi) = span2(uv.iter().copied(), 0.);
        let n = |k: usize| (((hi[k] - lo[k]) / (4. * cx.cell)) as usize).clamp(1, 8);
        let (w, h) = (n(0), n(1));
        let mut grid = vec![false; w * h];
        for q in &uv {
            let i = (((q[0] - lo[0]) / (hi[0] - lo[0]).max(1e-300) * w as f64) as usize).min(w - 1);
            let j = (((q[1] - lo[1]) / (hi[1] - lo[1]).max(1e-300) * h as f64) as usize).min(h - 1);
            grid[j * w + i] = true;
        }
        filled += grid.iter().filter(|c| **c).count();
        total += w * h;
    }
    filled as f64 / total.max(1) as f64
}
