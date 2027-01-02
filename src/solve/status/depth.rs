//! Whether depth at a point rests on triangulation over a narrow arc.

use super::roles::Role;
use super::share::strongest;
use super::system::{row, Gradient, System, Units};
use crate::geom::{add, dot, norm, sub, RAD, V3};
use crate::linalg::SparseRow;
use crate::problem::{Cyl, RectOrient};
use crate::solve::Fit;

/// Below this crossing angle, triangulated depth is not trusted.
pub const MIN_ARC_DEG: f64 = 15.0;

/// Stiffness of a frame row, in tolerable deviations.
const FRAME_STIFFNESS: f64 = 1e4;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Support {
    /// Rays cross widely enough, or constraints alone fix the point.
    Wide,
    /// Narrow, and the scene's own geometry fixes depth.
    Constrained,
    /// Narrow, and stated positions fix depth.
    Held(Vec<String>),
    /// Narrow, and nothing but triangulation fixes depth.
    Free,
}

#[derive(Clone, Debug)]
pub(super) struct Depth {
    pub arc_deg: Option<f64>,
    pub support: Support,
    /// Motion of one meter along the line of sight.
    pub along: Gradient,
}

/// Something whose depth is judged: a point or a cylinder's axis.
struct Target {
    /// First parameter and number of coordinates.
    at: usize,
    dims: usize,
    position: V3,
    views: Vec<usize>,
}

pub(super) struct Depths {
    pub points: Vec<Depth>,
    pub cylinders: Vec<Depth>,
}

/// Crossing angle of two lines of sight. Opposite views cross at 0.
fn crossing(a: &V3, b: &V3) -> f64 {
    dot(a, b).abs().min(1.0).acos() * RAD
}

fn widest(rays: &[V3]) -> f64 {
    let mut best: f64 = 0.0;
    for (i, a) in rays.iter().enumerate() {
        for b in &rays[i + 1..] {
            best = best.max(crossing(a, b));
        }
    }
    best
}

fn mean_direction(rays: &[V3]) -> V3 {
    let Some(first) = rays.first() else { return [0.0; 3] };
    let sum = rays.iter().fold([0.0; 3], |s, r| add(&s, r, if dot(r, first) < 0.0 { -1.0 } else { 1.0 }));
    let n = norm(&sum);
    if n > 1e-12 {
        sum.map(|x| x / n)
    } else {
        *first
    }
}

fn rays(eyes: &[V3], views: &[usize], at: &V3) -> Vec<V3> {
    views
        .iter()
        .filter_map(|&v| {
            let d = sub(at, &eyes[v]);
            let n = norm(&d);
            (n > 1e-12 && n.is_finite()).then(|| d.map(|x| x / n))
        })
        .collect()
}

fn root(parent: &mut [usize], mut r: usize) -> usize {
    while parent[r] != r {
        parent[r] = parent[parent[r]];
        r = parent[r];
    }
    r
}

/// Group of each point: points on one plumb line share their depth.
fn plumb_groups(fit: &Fit) -> Vec<usize> {
    let c = &fit.c;
    let mut parent: Vec<usize> = (0..c.n()).collect();
    let mut join = |a: usize, b: usize| {
        let (a, b) = (root(&mut parent, a), root(&mut parent, b));
        parent[a.max(b)] = a.min(b);
    };
    c.verticals.iter().for_each(|&(a, b, _)| join(a, b));
    for rect in c.rects.iter().filter(|r| r.orient == RectOrient::Vertical) {
        join(rect.pts[0], rect.pts[3]);
        join(rect.pts[1], rect.pts[2]);
    }
    (0..c.n()).map(|r| root(&mut parent, r)).collect()
}

fn targets(fit: &Fit, eyes: &[V3]) -> (Vec<Target>, Vec<Target>) {
    let c = &fit.c;
    let mut points: Vec<Target> = (0..c.n())
        .map(|r| Target { at: fit.prob.xo + 3 * r, dims: 3, position: fit.at(r), views: vec![] })
        .collect();
    for o in &c.obs {
        points[o.r].views.push(o.v);
    }
    for circle in &c.circles {
        points[circle.r].views.extend(circle.rims.iter().map(|rim| rim.v));
    }
    for e in &c.factors.edges {
        for r in [e.a, e.b] {
            points[r].views.extend(e.seen.iter().map(|o| o.v));
        }
    }
    let seen = |cy: &Cyl| -> Vec<usize> {
        cy.limbs.iter().map(|l| l.v).chain(cy.silhouettes.iter().map(|s| s.obs.v)).collect()
    };
    for cy in &c.cylinders {
        for r in cy.axis_point.into_iter().chain(cy.axis_end) {
            points[r].views.extend(seen(cy));
        }
    }
    let cylinders = c
        .cylinders
        .iter()
        .zip(&fit.prob.cyl_xy_idx)
        .map(|(cy, &at)| {
            let views = seen(cy);
            let z = views.iter().map(|&v| eyes[v][2]).sum::<f64>() / views.len().max(1) as f64;
            Target { at, dims: 2, position: [fit.p[at], fit.p[at + 1], z], views }
        })
        .collect();
    (points, cylinders)
}

fn along(t: &Target, d: &V3) -> Gradient {
    let n = d[..t.dims].iter().map(|x| x * x).sum::<f64>().sqrt();
    if n <= 1e-12 {
        return vec![];
    }
    (0..t.dims).map(|k| (t.at + k, d[k] / n)).filter(|e| e.1 != 0.0).collect()
}

/// Remove what a pick says about motion of its point along `d`.
fn without_depth(r: &SparseRow, at: usize, d: &V3) -> SparseRow {
    let mut j = [0.0; 3];
    let mut entries: Gradient = Vec::with_capacity(r.entries.len() + 3);
    for &(k, v) in &r.entries {
        if (at..at + 3).contains(&k) {
            j[k - at] += v;
        } else {
            entries.push((k, v));
        }
    }
    let kept = add(&j, d, -dot(&j, d));
    entries.extend((0..3).map(|k| (at + k, kept[k])));
    SparseRow { res: 0.0, weight: r.weight, entries }
}

struct Survey<'a> {
    fit: &'a Fit,
    roles: &'a [Role],
    units: &'a Units,
    points: Vec<Target>,
    cylinders: Vec<Target>,
    group: Vec<usize>,
    /// Line of sight of each target whose triangulation is set aside.
    point_dir: Vec<Option<V3>>,
    cylinder_dir: Vec<Option<V3>>,
}

impl Survey<'_> {
    /// Rows with the triangulation of narrow targets removed.
    fn untriangulated(&self, keep: impl Fn(Role) -> bool) -> Vec<SparseRow> {
        let mut out = Vec::with_capacity(self.fit.rows.len());
        for (r, &role) in self.fit.rows.iter().zip(self.roles) {
            if matches!(role, Role::Guess | Role::Gauge) || !keep(role) {
                continue;
            }
            match role {
                Role::Pick { r: p, .. } => match &self.point_dir[p] {
                    Some(d) => out.push(without_depth(r, self.points[p].at, d)),
                    None => out.push(r.clone()),
                },
                // One view of an outline keeps the depth its shape shows.
                Role::Rim { v, i } => {
                    let p = self.fit.c.circles[i].r;
                    if self.point_dir[p].is_none() || self.points[p].views.first() == Some(&v) {
                        out.push(r.clone());
                    }
                }
                Role::Edge { i } => {
                    let e = &self.fit.c.factors.edges[i];
                    let mut kept = r.clone();
                    for p in [e.a, e.b] {
                        if let Some(d) = &self.point_dir[p] {
                            kept = without_depth(&kept, self.points[p].at, d);
                        }
                    }
                    out.push(kept);
                }
                Role::Limb { v, i } => {
                    let keep = match self.fit.c.cylinders[i].axis_point {
                        Some(p) => self.point_dir[p].is_none() || self.points[p].views.first() == Some(&v),
                        None => self.cylinder_dir[i].is_none() || self.cylinders[i].views.first() == Some(&v),
                    };
                    if keep {
                        out.push(r.clone());
                    }
                }
                _ => out.push(r.clone()),
            }
        }
        out
    }

    /// Hold the best-connected camera. Depth is then judged relative to the
    /// cameras, and no point gains support from carrying the frame.
    fn frame(&self) -> Vec<SparseRow> {
        let mut seen = vec![0usize; self.fit.c.nv()];
        for t in self.points.iter().chain(&self.cylinders) {
            t.views.iter().for_each(|&v| seen[v] += 1);
        }
        let Some(v) = (0..seen.len()).max_by_key(|&v| (seen[v], std::cmp::Reverse(v))) else {
            return vec![];
        };
        (7 * v..7 * v + 7).map(|k| row(vec![(k, FRAME_STIFFNESS / self.units.scale[k])])).collect()
    }

    fn determined(&self, system: &System, g: &[(usize, f64)]) -> bool {
        let var = system.variance(g) * self.fit.vf;
        var.is_finite() && var < self.units.extent * self.units.extent
    }

    /// Stated positions on the plumb line of point `p`.
    fn holds(&self, p: usize) -> Vec<String> {
        let c = &self.fit.c;
        let mine = |r: usize| self.group[r] == self.group[p];
        let here = || c.controls.iter().filter(|k| mine(k.r));
        let plan: Vec<String> =
            here().filter(|k| k.xy.is_some()).map(|k| format!("plan position: {}", c.refs[k.r])).collect();
        if !plan.is_empty() {
            return plan;
        }
        let mut out: Vec<String> = here().map(|k| format!("height: {}", c.refs[k.r])).collect();
        for l in c.levels.iter().filter(|l| l.z.is_some() && l.refs.iter().any(|&r| mine(r))) {
            if c.abs_z || Some(&l.name) != c.datum_name.as_ref() {
                out.push(format!("height: {}", l.name));
            }
        }
        out
    }

    /// Stated positions elsewhere that reach the target through constraints.
    fn any_hold(&self, system: &System, g: &[(usize, f64)]) -> Vec<String> {
        let places = (0..self.roles.len()).filter(|&i| self.roles[i] == Role::PlacePrior);
        strongest(self.fit, places, &system.apply(g), 2)
    }
}

fn dedup(mut v: Vec<usize>) -> Vec<usize> {
    v.sort_unstable();
    v.dedup();
    v
}

/// Judge depth at every point and cylinder. `wanted` limits the costly
/// test to the points and cylinders that measurements use.
pub(super) fn survey(
    fit: &Fit,
    roles: &[Role],
    units: &Units,
    wanted: &[usize],
    wanted_cylinders: &[usize],
) -> Depths {
    let eyes: Vec<V3> = (0..fit.c.nv()).map(|v| fit.cam(v).center()).collect();
    let (points, cylinders) = targets(fit, &eyes);
    let group = plumb_groups(fit);

    let mut members: Vec<Vec<usize>> = vec![vec![]; points.len()];
    group.iter().enumerate().for_each(|(r, &g)| members[g].push(r));
    let mut group_rays: Vec<Vec<V3>> = vec![vec![]; points.len()];
    for (g, list) in members.iter().enumerate().filter(|(_, l)| !l.is_empty()) {
        let n = list.len() as f64;
        let center = list.iter().fold([0.0; 3], |s, &r| add(&s, &points[r].position, 1.0 / n));
        let views = dedup(list.iter().flat_map(|&r| points[r].views.iter().copied()).collect());
        group_rays[g] = rays(&eyes, &views, &center);
    }
    let describe = |t: &Target, seen: &[V3]| {
        let arc = (!seen.is_empty()).then(|| widest(seen));
        let d = mean_direction(seen);
        let dir = arc.is_some_and(|a| a < MIN_ARC_DEG).then_some(d);
        (Depth { arc_deg: arc, support: Support::Wide, along: along(t, &d) }, dir)
    };
    // Members of a plumb line slide together, so they share one direction.
    let (mut out_points, point_dir): (Vec<Depth>, Vec<Option<V3>>) =
        points.iter().zip(&group).map(|(t, &g)| describe(t, &group_rays[g])).unzip();
    let (mut out_cylinders, cylinder_dir): (Vec<Depth>, Vec<Option<V3>>) =
        cylinders.iter().map(|t| describe(t, &rays(&eyes, &dedup(t.views.clone()), &t.position))).unzip();

    let axes: Vec<Option<usize>> = fit.c.cylinders.iter().map(|cy| cy.axis_point).collect();
    let wanted_axes =
        wanted_cylinders.iter().flat_map(|&i| axes[i].into_iter().chain(fit.c.cylinders[i].axis_end));
    let asked: Vec<usize> = dedup(wanted.iter().copied().chain(wanted_axes).collect())
        .into_iter()
        .filter(|&p| point_dir[p].is_some())
        .collect();
    let asked_cyl: Vec<usize> = dedup(wanted_cylinders.to_vec())
        .into_iter()
        .filter(|&i| axes[i].is_none() && cylinder_dir[i].is_some())
        .collect();
    // A cylinder on an axis point shares that point's depth.
    let finish = |points: Vec<Depth>, mut cylinders: Vec<Depth>| {
        for (d, axis) in cylinders.iter_mut().zip(&axes) {
            if let Some(p) = axis {
                *d = points[*p].clone();
            }
        }
        Depths { points, cylinders }
    };
    if asked.is_empty() && asked_cyl.is_empty() {
        return finish(out_points, out_cylinders);
    }

    let s = Survey { fit, roles, units, points, cylinders, group, point_dir, cylinder_dir };
    let frame = s.frame();
    let build = |keep: &dyn Fn(Role) -> bool| {
        let mut rows = s.untriangulated(keep);
        rows.extend(frame.iter().cloned());
        System::new(&rows, units)
    };
    let full = build(&|_| true);
    let has_places = roles.contains(&Role::PlacePrior);
    let bare = if has_places { build(&|r| r != Role::PlacePrior) } else { None };

    let judge = |g: &[(usize, f64)], holds: &dyn Fn() -> Vec<String>| -> Support {
        let Some(full) = full.as_ref().filter(|_| !g.is_empty()) else { return Support::Free };
        if !s.determined(full, g) {
            return Support::Free;
        }
        if !has_places || bare.as_ref().is_some_and(|b| s.determined(b, g)) {
            return Support::Constrained;
        }
        let mut names = holds();
        if names.is_empty() {
            names = s.any_hold(full, g);
        }
        if names.is_empty() {
            names.push("stated positions".into());
        }
        Support::Held(names)
    };
    for p in asked {
        out_points[p].support = judge(&out_points[p].along, &|| s.holds(p));
    }
    for i in asked_cyl {
        out_cylinders[i].support = judge(&out_cylinders[i].along, &Vec::new);
    }
    finish(out_points, out_cylinders)
}
