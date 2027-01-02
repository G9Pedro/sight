//! Vertical walls and the boxes they enclose.
use super::fit2d::*;
use super::shape::*;
use super::util::*;
use super::{Context, Level};
use crate::cad::reject::{Reason, Rejected};
use crate::geom::{Rng, V2};

#[derive(Clone, Debug)]
pub struct Wall {
    /// Normal points outward.
    pub line: Line,
    pub u: (f64, f64),
    pub z: (f64, f64),
    pub s: f64,
    pub obs: Vec<Obs>,
}

impl Wall {
    pub fn len(&self) -> f64 {
        self.u.1 - self.u.0
    }
    pub fn height(&self) -> f64 {
        self.z.1 - self.z.0
    }
    pub fn ends(&self) -> [V2; 2] {
        [self.line.point(self.u.0), self.line.point(self.u.1)]
    }
    pub fn mid(&self) -> V2 {
        self.line.point(0.5 * (self.u.0 + self.u.1))
    }
    /// Distance from a point to this wall's segment.
    pub fn gap(&self, p: V2) -> f64 {
        dist(p, self.line.point(self.line.along(p).clamp(self.u.0, self.u.1.max(self.u.0))))
    }
    pub fn gap_to(&self, o: &Wall) -> f64 {
        let [a, b] = self.ends();
        let [c, d] = o.ends();
        o.gap(a).min(o.gap(b)).min(self.gap(c)).min(self.gap(d))
    }
    pub fn angle(&self) -> f64 {
        self.line.n[1].atan2(self.line.n[0])
    }
}

pub fn drop_reason(kind: &'static str, code: Reason, reason: String, inliers: usize, rms: f64) -> Rejected {
    Rejected { kind, code, reason, inliers, rms }
}

pub fn extract(
    obs: &[Obs],
    s0: f64,
    least: usize,
    extent: f64,
    cx: &Context,
    rng: &mut Rng,
    log: &mut Vec<Rejected>,
) -> Vec<Wall> {
    let mut free: Vec<Obs> = obs.to_vec();
    let mut walls = vec![];
    let mut fails = 0;
    while free.len() >= least && fails < 4 && walls.len() < 40 {
        let search = Search::new(&free, (0.25 * extent).max(4. * cx.cell), cx.oriented);
        let Some(mut line) = search.line(rng, 2.5 * s0, 0.5 * extent, 300) else { break };
        let mut s = s0;
        for _ in 0..4 {
            let pts: Vec<V2> = free.iter().map(|o| o.x).filter(|p| line.res(*p).abs() < 3. * s).collect();
            if pts.len() < least {
                break;
            }
            let Some(next) = fit_line(&pts, Some(line), s) else { break };
            line = next;
            let r: Vec<f64> = free.iter().map(|o| line.res(o.x)).filter(|r| r.abs() < 5. * s).collect();
            s = robust_sigma(&r).clamp(0.6 * s0, 2. * s0);
        }
        let kept: Vec<Obs> = free
            .iter()
            .copied()
            .filter(|o| line.res(o.x).abs() < 2.5 * s && dot2(line.n, o.n).abs() > 0.6)
            .collect();
        if kept.len() < least {
            free.retain(|o| line.res(o.x).abs() >= 2.5 * s);
            fails += 1;
            continue;
        }
        let step = (3. * cx.cell).max(4. * s);
        let us: Vec<f64> = kept.iter().map(|o| line.along(o.x)).collect();
        let (a, b) = main_run(&us, step, 0.1, 2);
        let seg: Vec<Obs> =
            kept.into_iter().zip(us).filter(|(_, u)| (a..=b).contains(u)).map(|(o, _)| o).collect();
        free.retain(|o| !(line.res(o.x).abs() < 2.5 * s && (a..=b).contains(&line.along(o.x))));
        if seg.len() < least {
            fails += 1;
            continue;
        }
        match wall(seg, line, s, cx) {
            Ok(w) => {
                let (l, (u0, u1)) = (w.line, w.u);
                free.retain(|o| {
                    let u = l.along(o.x);
                    !(l.res(o.x).abs() < 4. * s && u > u0 - step && u < u1 + step)
                });
                walls.push(w);
                fails = 0;
            }
            Err(r) => {
                log.push(r);
                fails += 1;
            }
        }
    }
    walls
}

fn wall(seg: Vec<Obs>, start: Line, s: f64, cx: &Context) -> Result<Wall, Rejected> {
    let pts: Vec<V2> = seg.iter().map(|o| o.x).collect();
    let mut line = fit_line(&pts, Some(start), s).unwrap_or(start);
    if mean(seg.iter().map(|o| dot2(o.n, line.n))) < 0. {
        line = line.flipped();
    }
    let zs: Vec<f64> = seg.iter().map(|o| o.z).collect();
    let (lo, hi) = main_run(&zs, 4. * cx.cell.max(s), 0.15, 2);
    let seg: Vec<Obs> = seg.into_iter().filter(|o| (lo..=hi).contains(&o.z)).collect();
    let mut zs: Vec<f64> = seg.iter().map(|o| o.z).collect();
    let z = (quantile(&mut zs, 0.005), quantile(&mut zs, 0.995));
    let us: Vec<f64> = seg.iter().map(|o| line.along(o.x)).collect();
    let u = dense_span(&us, (2. * cx.cell).max(3. * s), 0.35);
    let w = Wall { line, u, z, s, obs: seg };
    let (len, h, n) = (w.len(), w.height(), w.obs.len());
    let least = (6. * s).max(5. * cx.cell);
    if len < least || h < least {
        return Err(drop_reason("panel", Reason::UndersizedPatch, format!("wall {len:.3} by {h:.3}"), n, s));
    }
    if len > 8. * h {
        return Err(drop_reason(
            "panel",
            Reason::Sliver,
            format!("wall {len:.3} long and {h:.3} tall"),
            n,
            s,
        ));
    }
    let mut grid = [0u32; 24];
    for o in &w.obs {
        let i = (((line.along(o.x) - u.0) / len * 6.).max(0.) as usize).min(5);
        let j = (((o.z - z.0) / h * 4.).max(0.) as usize).min(3);
        grid[i * 4 + j] += 1;
    }
    let filled = grid.iter().filter(|c| **c >= 2).count() as f64 / 24.;
    if filled < 0.5 {
        return Err(drop_reason(
            "panel",
            Reason::LowCoverage,
            format!("{:.0}% of the wall is covered", 100. * filled),
            n,
            s,
        ));
    }
    Ok(w)
}

/// Whether two walls can bound the same convex solid.
fn joins(v: &Wall, w: &Wall, oriented: bool) -> bool {
    let s = v.s.max(w.s);
    let gap = (8. * s).max(0.25 * v.len().min(w.len()));
    let overlap = v.z.1.min(w.z.1) - v.z.0.max(w.z.0);
    if overlap < 0.3 * v.height().min(w.height()) || v.gap_to(w) > gap {
        return false;
    }
    let parallel = dot2(v.line.n, w.line.n).abs() > 0.7;
    if parallel && v.line.res(w.mid()).abs() < 4. * s {
        return false;
    }
    !oriented || (v.line.res(w.mid()) <= 4. * s && w.line.res(v.mid()) <= 4. * s)
}

pub fn assemble(walls: Vec<Wall>, roof: &[Level], cx: &Context, log: &mut Vec<Rejected>) -> Vec<Solid> {
    let mut order: Vec<usize> = (0..walls.len()).collect();
    order.sort_by_key(|i| std::cmp::Reverse(walls[*i].obs.len()));
    let mut used = vec![false; walls.len()];
    let mut out = vec![];
    for &i in &order {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut group = vec![i];
        let mut grew = true;
        while grew {
            grew = false;
            for &j in &order {
                if used[j] || fold90(walls[j].angle() - walls[i].angle()).abs() > 15f64.to_radians() {
                    continue;
                }
                if group.iter().any(|g| joins(&walls[*g], &walls[j], cx.oriented)) {
                    group.push(j);
                    used[j] = true;
                    grew = true;
                }
            }
        }
        let members: Vec<&Wall> = group.iter().map(|g| &walls[*g]).collect();
        match block(&members, roof, cx) {
            Ok(b) => out.push(b),
            Err(r) => {
                // A lone wall is a panel by design; only a failed group is a dropped box.
                if group.len() > 1 {
                    log.push(r);
                }
                group[1..].iter().for_each(|g| used[*g] = false);
                out.push(panel(&walls[i]));
            }
        }
    }
    out
}

fn panel(w: &Wall) -> Solid {
    let theta = w.angle() + std::f64::consts::FRAC_PI_2;
    let c = to_frame(w.mid(), theta);
    let rect = Rect { theta, lo: [c[0] - 0.5 * w.len(), c[1] - w.s], hi: [c[0] + 0.5 * w.len(), c[1] + w.s] };
    Solid {
        body: Body::Panel(Block {
            rect,
            sides: [Basis::WallEnd, Basis::WallEnd, Basis::Surface, Basis::Surface],
        }),
        z0: w.z.0,
        z1: w.z.1,
        seen: w.z,
        base: Basis::Extent,
        top: Basis::Extent,
        s: w.s,
        support: w.obs.clone(),
        alternatives: vec![],
    }
}

/// Level points near height `z` inside a window.
pub fn roof_level(zs: &[f64], s: f64) -> Option<f64> {
    if zs.len() < 15 {
        return None;
    }
    peaks(zs, s, 1).first().filter(|p| p.1 >= 12).map(|p| p.0)
}

fn block(group: &[&Wall], roof: &[Level], cx: &Context) -> Result<Solid, Rejected> {
    let total: usize = group.iter().map(|w| w.obs.len()).sum();
    let s = median_of(group.iter().map(|w| w.s));
    let (sx, sy) = group.iter().fold((0., 0.), |(x, y), w| {
        let k = w.obs.len() as f64 * w.len();
        (x + k * (4. * w.angle()).cos(), y + k * (4. * w.angle()).sin())
    });
    let theta = sy.atan2(sx) / 4.;
    let ends: Vec<[V2; 2]> = group.iter().map(|w| w.ends().map(|e| to_frame(e, theta))).collect();
    let (lo, hi) = span2(ends.iter().flatten().copied(), 0.);
    let mut rect = Rect { theta, lo, hi };
    let centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
    let mut sides = [Basis::WallEnd; 4];
    let mut best = [0usize; 4];
    let mut reach: [Vec<f64>; 2] = [vec![], vec![]];
    let mut axis_of = vec![];
    for (w, e) in group.iter().zip(&ends) {
        let n = to_frame(w.line.n, theta);
        let k = usize::from(n[1].abs() > n[0].abs());
        let at = 0.5 * (e[0][k] + e[1][k]);
        let upper = if cx.oriented { n[k] > 0. } else { at > centre[k] };
        let f = 2 * k + usize::from(upper);
        axis_of.push(f);
        reach[1 - k].extend([e[0][1 - k], e[1][1 - k]]);
        if w.obs.len() > best[f] {
            best[f] = w.obs.len();
            set_side(&mut rect, f, at);
            sides[f] = Basis::Surface;
        }
    }
    for k in 0..2 {
        if reach[k].is_empty() {
            continue;
        }
        let (a, b) =
            reach[k].iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(*x), b.max(*x)));
        if !sides[2 * k].observed() {
            rect.lo[k] = a;
        }
        if !sides[2 * k + 1].observed() {
            rect.hi[k] = b;
        }
    }
    let heaviest = group.iter().map(|w| w.obs.len()).max().unwrap_or(0);
    let z0 = group.iter().map(|w| w.z.0).fold(f64::INFINITY, f64::min);
    let z1 =
        group.iter().filter(|w| w.obs.len() * 4 > heaviest).map(|w| w.z.1).fold(f64::NEG_INFINITY, f64::max);
    let support: Vec<Obs> = group.iter().flat_map(|w| w.obs.iter().copied()).collect();
    for (w, f) in group.iter().zip(&axis_of) {
        if w.obs.len() < best[*f] {
            continue;
        }
        let k = f / 2;
        let v: Vec<f64> = w.obs.iter().map(|o| to_frame(o.x, theta)[k]).collect();
        for _ in 0..3 {
            let at = side_at(&rect, *f);
            let mut near: Vec<f64> = v.iter().copied().filter(|x| (x - at).abs() < 2.5 * s).collect();
            if near.len() > 10 {
                set_side(&mut rect, *f, median(&mut near));
            }
        }
    }

    let top = close_with_roof(&mut rect, &mut sides, roof, (z0, z1), s, cx);
    let seen = sides.iter().filter(|b| b.observed()).count();
    let size = rect_size(&rect);
    let (short, long) = (size[0].min(size[1]), size[0].max(size[1]));
    let both_axes =
        (sides[0].observed() || sides[1].observed()) && (sides[2].observed() || sides[3].observed());
    if seen < 2 && top.is_none() {
        return Err(drop_reason("box", Reason::TooFewFaces, "one wall and no roof".into(), total, s));
    }
    if short < (4. * s).max(3. * cx.cell) {
        return Err(drop_reason("box", Reason::BoxTooThin, format!("depth {short:.3}"), total, s));
    }
    if !both_axes && top.is_none() && short > 0.25 * long {
        return Err(drop_reason("box", Reason::NoMeetingFaces, "only parallel walls".into(), total, s));
    }
    Ok(Solid {
        body: Body::Box(Block { rect, sides }),
        z0,
        z1: top.unwrap_or(z1),
        seen: (z0, z1),
        base: Basis::Extent,
        top: if top.is_some() { Basis::Surface } else { Basis::Extent },
        s,
        support,
        alternatives: vec![],
    })
}

/// Find the roof over a footprint and move unseen sides out to its edge.
fn close_with_roof(
    rect: &mut Rect,
    sides: &mut [Basis; 4],
    roof: &[Level],
    z: (f64, f64),
    s: f64,
    cx: &Context,
) -> Option<f64> {
    let window = (6. * s).max(0.15 * (z.1 - z.0));
    let theta = rect.theta;
    let near: Vec<(V2, f64)> =
        roof.iter().filter(|l| (l.z - z.1).abs() < window).map(|l| (to_frame(l.x, theta), l.z)).collect();
    let size = rect_size(rect);
    // Look behind a lone wall for a roof that gives the depth.
    let mut probe = *rect;
    for f in 0..4 {
        if !sides[f].observed() && sides[f ^ 1].observed() && size[f / 2] < 6. * s {
            let push = 0.5 * size[1 - f / 2];
            set_side(&mut probe, f, side_at(rect, f) + if f % 2 == 0 { -push } else { push });
        }
    }
    let inset = 2. * s;
    let inside = |q: V2, r: &Rect| (0..2).all(|k| q[k] > r.lo[k] + inset && q[k] < r.hi[k] - inset);
    let zs: Vec<f64> = near.iter().filter(|(q, _)| inside(*q, &probe)).map(|(_, z)| *z).collect();
    let level = roof_level(&zs, s)?;
    let on: Vec<V2> = near.iter().filter(|(_, z)| (z - level).abs() < 3. * s).map(|(q, _)| *q).collect();
    let step = (2. * cx.cell).max(2. * s);
    for f in 0..4 {
        if sides[f].observed() {
            continue;
        }
        let (k, o) = (f / 2, 1 - f / 2);
        let sign = if f % 2 == 0 { -1. } else { 1. };
        let from = side_at(rect, f ^ 1);
        let limit = 2. * size[k].max(size[o]);
        let mut d: Vec<f64> = on
            .iter()
            .filter(|q| q[o] > rect.lo[o] + inset && q[o] < rect.hi[o] - inset)
            .map(|q| sign * (q[k] - from))
            .filter(|d| *d > 0. && *d < limit)
            .collect();
        if d.len() < 15 {
            continue;
        }
        d.sort_by(f64::total_cmp);
        // Follow contiguous roof outward from the opposite side.
        let mut end = d[0];
        if end > (4. * step).max(0.3 * size[k]) {
            continue;
        }
        for x in &d {
            if x - end > 3. * step {
                break;
            }
            end = *x;
        }
        let kept: Vec<f64> = d.into_iter().filter(|x| *x <= end).collect();
        let edge = dense_span(&kept, step, 0.3).1;
        let current = sign * (side_at(rect, f) - from);
        if edge > current - 2. * s || !sides[f ^ 1].observed() && edge > 0.5 * current {
            set_side(rect, f, from + sign * edge.max(if sides[f ^ 1].observed() { current } else { 0. }));
            sides[f] = Basis::RoofEdge;
        }
    }
    Some(level)
}
