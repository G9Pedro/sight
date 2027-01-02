//! Choose the shapes that explain one component.
use super::cylinder::{evaluate, Verdict};
use super::fit2d::*;
use super::sample::Grid2;
use super::shape::*;
use super::util::*;
use super::walls::{self, Wall};
use super::{Context, Level};
use crate::cad::reject::{Reason, Rejected};
use crate::geom::{Rng, V2};

/// Surface thickness at object scale: spread about local line fits over about 16 cells.
fn thickness(obs: &[Obs], cx: &Context, rng: &mut Rng) -> f64 {
    let floor = 0.3 * cx.cell;
    let pts: Vec<V2> = obs.iter().map(|o| o.x).collect();
    let reach = 8. * cx.cell;
    let grid = Grid2::new(&pts, reach);
    let mut out = vec![];
    for _ in 0..obs.len().min(150) {
        let seed = obs[pick(rng, obs.len())];
        let mut near = vec![];
        let mut n = [0., 0.];
        grid.near(seed.x, reach, |j| {
            let o = &obs[j];
            let agree = dot2(o.n, seed.n);
            let agree = if cx.oriented { agree } else { agree.abs() };
            if agree > 0.7 && (o.z - seed.z).abs() < 30. * cx.cell && dist(o.x, seed.x) < reach {
                near.push(o.x);
                n = add2(n, o.n, if dot2(o.n, seed.n) < 0. { -1. } else { 1. });
            }
        });
        if near.len() >= 20 {
            let n = unit2(n);
            out.push(robust_sigma(&near.iter().map(|p| dot2(*p, n)).collect::<Vec<_>>()));
        }
    }
    if out.is_empty() {
        floor.max(cx.noise)
    } else {
        median(&mut out).max(floor)
    }
}

/// Compare a cylinder with the walls that the same points would otherwise form.
/// Returns the margin in nats by which the cylinder wins.
fn against_walls(c: &Solid, circle: &Circle, free: &[Obs], rivals: &[Wall]) -> Option<f64> {
    let s = c.s;
    let width = (5. * s).max(0.45 * circle.r);
    let touching: Vec<&Wall> = rivals
        .iter()
        .filter(|w| w.obs.iter().filter(|o| circle.res(o.x).abs() < width).count() * 4 > w.obs.len())
        .collect();
    if touching.is_empty() {
        return None;
    }
    // Points on the cylinder's band, plus the parts of rival walls just beyond it.
    let shared: Vec<V2> = free
        .iter()
        .filter(|o| o.z >= c.seen.0 && o.z <= c.seen.1)
        .map(|o| o.x)
        .filter(|p| {
            let r = circle.res(*p);
            r.abs() < width
                || (r > 0. && r < width + 0.5 * circle.r && touching.iter().any(|w| w.gap(*p) < 2.5 * s))
        })
        .collect();
    if shared.len() < 30 {
        return None;
    }
    let Body::Cylinder(cyl) = &c.body else { return None };
    let slices = ((c.seen.1 - c.seen.0) / circle.r).clamp(1., 6.);
    let neff = (cyl.arc.1.to_degrees() / 20. * slices).max(8.);
    let own = cost(shared.iter().map(|p| circle.res(*p)), s, 3., neff, 2. * width);
    let other = cost(
        shared.iter().map(|p| touching.iter().map(|w| w.gap(*p)).fold(f64::INFINITY, f64::min)),
        s,
        3. * touching.len() as f64,
        neff,
        2. * width,
    );
    Some(other - own)
}

fn same(a: &Circle, b: &Circle) -> bool {
    dist(a.c, b.c) < 0.3 * a.r.max(b.r) && (a.r - b.r).abs() < 0.3 * a.r.max(b.r)
}

/// Dropped cylinders of one component, each place logged once.
#[derive(Default)]
struct Drops {
    at: Vec<Circle>,
    log: Vec<Rejected>,
}

impl Drops {
    fn add(&mut self, c: Circle, r: Rejected) {
        if !self.at.iter().any(|q| same(q, &c)) {
            self.at.push(c);
            self.log.push(r);
        }
    }
}

fn proposals(free: &[Obs], s: f64, extent: f64, rmax: f64, cx: &Context, rng: &mut Rng) -> Vec<Circle> {
    let search = Search::new(free, (0.2 * extent).max(4. * cx.cell), cx.oriented);
    let mut hyps: Vec<Circle> = vec![];
    // Propose per scale band so that small cylinders are not outvoted.
    for f in [1., 0.4, 0.16] {
        if f * rmax > 8. * s {
            for h in search.circles(rng, 2.5 * s, 6. * s, f * rmax, 300, 3) {
                if !hyps.iter().any(|q| same(q, &h)) {
                    hyps.push(h);
                }
            }
        }
    }
    hyps
}

fn circle_of(c: &Solid) -> Option<Circle> {
    match &c.body {
        Body::Cylinder(cyl) => Some(cyl.circle),
        Body::Box(_) | Body::Panel(_) => None,
    }
}

/// Whether a leftover wall is the smear that stereo leaves past a cylinder's silhouette: a short
/// piece that leaves the surface near one end of a partial arc.
fn is_smear(w: &Wall, q: &Solid) -> bool {
    let Body::Cylinder(cyl) = &q.body else { return false };
    let (c, (start, len)) = (cyl.circle, cyl.arc);
    if len > 300f64.to_radians() || w.len() > 2. * c.r || w.z.0 > q.z1 {
        return false;
    }
    let touch = (6. * q.s).max(0.25 * c.r);
    let near_end = |p: V2| {
        let a = c.angle(p);
        wrap(a - start).abs().min(wrap(a - start - len).abs()) < 60f64.to_radians()
    };
    w.ends().iter().any(|e| c.res(*e) < touch && near_end(*e))
}

fn walls_seen(b: &Solid) -> usize {
    match &b.body {
        Body::Box(k) => k.sides.iter().filter(|s| s.observed()).count(),
        Body::Panel(_) => 1,
        Body::Cylinder(_) => 0,
    }
}

/// Whether a lone wall, with or without a roof, hugs an accepted solid as its skin or smear.
fn hugs(b: &Solid, q: &Solid) -> bool {
    if matches!(q.body, Body::Panel(_)) || walls_seen(b) != 1 {
        return false;
    }
    let (Body::Box(k) | Body::Panel(k)) = &b.body else { return false };
    let size = rect_size(&k.rect);
    let mid = 0.5 * (b.z0 + b.z1);
    let gap = q.plan(b.centre()).min(q.distance(b.centre(), mid));
    b.z0 < q.z1 && gap < (6. * q.s).max(0.3 * size[0].max(size[1]))
}

pub fn explain(obs: &[Obs], roof: &[Level], cx: &Context, seed: u64) -> (Vec<Solid>, Vec<Rejected>) {
    let mut rng = Rng::new(seed);
    let mut drops = Drops::default();
    let mut solids: Vec<Solid> = vec![];
    if obs.len() < cx.min_points {
        return (solids, vec![]);
    }
    let extent = extent(obs.iter().map(|o| o.x));
    let s = thickness(obs, cx, &mut rng);
    let least = cx.min_points.max(obs.len() / 60);
    let rmax = 0.75 * extent;

    // Both families are proposed before either is committed.
    let mut rivals: Option<(Vec<Wall>, Vec<Rejected>)> = None;
    let mut free: Vec<Obs> = obs.to_vec();
    while free.len() >= 2 * cx.min_points && rmax >= 6. * s {
        let mut found: Vec<(Solid, Circle)> = vec![];
        for h in proposals(&free, s, extent, rmax, cx, &mut rng) {
            match evaluate(h, &free, s, rmax, cx) {
                Verdict::Found(c) => {
                    if let Some(circle) = circle_of(&c) {
                        found.push((*c, circle));
                    }
                }
                Verdict::Dropped(c, r) => drops.add(c, r),
                Verdict::Gone => {}
            }
        }
        found.sort_by_key(|(c, _)| std::cmp::Reverse(c.support.len()));
        let mut chosen = None;
        for (mut c, circle) in found {
            let (walls, _) = rivals.get_or_insert_with(|| {
                let mut log = vec![];
                (walls::extract(obs, s, least, extent, cx, &mut rng, &mut log), log)
            });
            if let Some(margin) = against_walls(&c, &circle, &free, walls) {
                if margin < 0. {
                    let why = format!(
                        "r {:.3}: adjoining walls explain it better by {:.1} nats",
                        circle.r, -margin
                    );
                    drops.add(
                        circle,
                        walls::drop_reason("cylinder", Reason::OtherShape, why, c.support.len(), c.s),
                    );
                    continue;
                }
                c.alternatives.push(Alternative { kind: "walls", margin });
            }
            chosen = Some((c, circle));
            break;
        }
        let Some((c, circle)) = chosen else { break };
        let (reach, top) = (circle.r + 4. * c.s, c.z1 + 4. * c.s);
        free.retain(|o| !(dist(o.x, circle.c) < reach && o.z < top));
        solids.push(c);
    }

    let mut log = drops.log;
    if free.len() >= cx.min_points {
        let mut found = match rivals {
            Some((w, l)) if solids.is_empty() => {
                log.extend(l);
                w
            }
            _ => walls::extract(&free, s, least, extent, cx, &mut rng, &mut log),
        };
        found.retain(|w| {
            let owner = solids.iter().find(|q| {
                is_smear(w, q)
                    || w.obs.iter().filter(|o| q.distance(o.x, o.z) < 6. * q.s).count() * 2 > w.obs.len()
            });
            if let Some(q) = owner {
                let why = format!("lies on the skin of a {}", q.kind());
                log.push(walls::drop_reason("panel", Reason::ResidualLayer, why, w.obs.len(), w.s));
            }
            owner.is_none()
        });
        // Roofs over accepted cylinders belong to them.
        let open: Vec<Level> = roof
            .iter()
            .copied()
            .filter(|l| {
                !solids
                    .iter()
                    .any(|q| q.plan(l.x) < 4. * q.s && l.z < q.z1 + (6. * q.s).max(0.15 * (q.z1 - q.z0)))
            })
            .collect();
        for b in walls::assemble(found, &open, cx, &mut log) {
            if let Some(q) = solids.iter().find(|q| hugs(&b, q)) {
                let why = format!("hugs an accepted {}", q.kind());
                log.push(walls::drop_reason(b.kind(), Reason::ResidualLayer, why, b.support.len(), b.s));
                continue;
            }
            solids.push(b);
        }
    }
    (solids, log)
}
