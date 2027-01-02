//! Compile single-observation edge factors and one-sided bounds.
use super::{bounds::Bound, Circ, Compiled, Cyl, CylLimb, R};
use crate::geom::*;
use crate::scene::factors::Samples;
use crate::scene::{CylinderSpec, Scene};
use std::collections::{HashMap, HashSet};

/// Pixels on one image edge in one view, each worth one residual row.
#[derive(Clone, Debug)]
pub struct EdgeObs {
    pub v: usize,
    pub px: Vec<V2>,
    pub sigma_px: f64,
}

#[derive(Clone, Debug)]
pub struct Edge {
    pub name: String,
    pub a: usize,
    pub b: usize,
    pub seen: Vec<EdgeObs>,
    pub source: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Silhouette {
    pub obs: EdgeObs,
    /// Unit image direction toward the body of the cylinder, when stated.
    pub inside: Option<V2>,
    pub source: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Factors {
    pub edges: Vec<Edge>,
    pub bounds: Vec<Bound>,
}

pub(super) fn invalid<T>(message: String) -> R<T> {
    Err(crate::Error::InvalidInput(message))
}

pub(super) struct Names<'a> {
    pub views: &'a HashMap<&'a str, usize>,
    pub point: &'a dyn Fn(&str, &str) -> R<usize>,
    pub click: f64,
}

impl Names<'_> {
    fn obs(&self, what: &str, view: &str, px: &Samples, sigma: Option<f64>) -> R<EdgeObs> {
        let Some(&v) = self.views.get(view) else {
            return invalid(format!("{what}: no view named \"{view}\""));
        };
        if px.0.is_empty() {
            return invalid(format!("{what} in view \"{view}\": give at least one pixel in \"px\""));
        }
        if px.0.iter().flatten().any(|x| !x.is_finite()) {
            return invalid(format!("{what} in view \"{view}\": pixels must be finite"));
        }
        let sigma_px = sigma.unwrap_or(self.click);
        if !(sigma_px > 0.0 && sigma_px.is_finite()) {
            return invalid(format!("{what} in view \"{view}\": sigmaPx must be positive"));
        }
        Ok(EdgeObs { v, px: px.0.clone(), sigma_px })
    }
}

fn midpoint(px: &[V2]) -> V2 {
    let n = px.len().max(1) as f64;
    px.iter().fold([0.0; 2], |m, q| [m[0] + q[0] / n, m[1] + q[1] / n])
}

fn unit2(d: V2) -> Option<V2> {
    let n = d[0].hypot(d[1]);
    (n > 1e-9 && n.is_finite()).then(|| [d[0] / n, d[1] / n])
}

impl EdgeObs {
    pub fn midpoint(&self) -> V2 {
        midpoint(&self.px)
    }

    /// The two samples furthest apart along the edge, when they span a direction.
    pub fn span(&self) -> Option<[V2; 2]> {
        let first = *self.px.first()?;
        let furthest =
            |from: V2| {
                self.px.iter().copied().fold(from, |best, q| {
                    if dist2(&q, &from) > dist2(&best, &from) {
                        q
                    } else {
                        best
                    }
                })
            };
        let a = furthest(first);
        let b = furthest(a);
        (dist2(&a, &b) > 1.0).then_some([a, b])
    }
}

impl Cyl {
    /// Whether this cylinder is upright, as every cylinder without `axisEnds` is.
    pub fn upright(&self) -> bool {
        self.axis_end.is_none()
    }

    pub fn seen_in(&self, v: usize) -> bool {
        self.limbs.iter().any(|l| l.v == v) || self.silhouettes.iter().any(|s| s.obs.v == v)
    }
}

/// Attach silhouettes and a free axis to a cylinder compiled from `spec`.
pub(super) fn compile_silhouettes(cy: &mut Cyl, spec: &CylinderSpec, names: &Names) -> R<()> {
    let what = format!("cylinder \"{}\"", cy.name);
    if let Some([a, b]) = &spec.axis_ends {
        if spec.axis_point.is_some() {
            return invalid(format!("{what}: give axisPoint or axisEnds, not both"));
        }
        let (a, b) = ((names.point)(a, &what)?, (names.point)(b, &what)?);
        if a == b {
            return invalid(format!("{what}: axisEnds needs two different points"));
        }
        cy.axis_point = Some(a);
        cy.axis_end = Some(b);
        // The paired-limb residual assumes an upright axis.
        for limb in std::mem::take(&mut cy.limbs) {
            cy.silhouettes.extend(split_pair(&limb, names.click));
        }
    }
    for (view, list) in &spec.silhouettes {
        for s in list {
            let obs = names.obs(&what, view, &s.px, s.sigma_px)?;
            let inside = match s.inside {
                Some(d) => Some(unit2(d).ok_or_else(|| {
                    crate::Error::InvalidInput(format!(
                        "{what} in view \"{view}\": \"inside\" needs a direction"
                    ))
                })?),
                None => None,
            };
            cy.silhouettes.push(Silhouette { obs, inside, source: s.source.clone() });
        }
    }
    if cy.axis_point.is_none() && !cy.silhouettes.is_empty() {
        check_free_axis(cy, &what)?;
    }
    Ok(())
}

pub(super) fn split_pair(limb: &CylLimb, click: f64) -> [Silhouette; 2] {
    let (l, r) = (midpoint(&limb.left), midpoint(&limb.right));
    let side = |px: [V2; 2], from: V2, to: V2| Silhouette {
        obs: EdgeObs { v: limb.v, px: px.to_vec(), sigma_px: click },
        inside: unit2([to[0] - from[0], to[1] - from[1]]),
        source: None,
    };
    [side(limb.left, l, r), side(limb.right, r, l)]
}

/// An unanchored upright cylinder has three unknowns: x, y and radius.
/// One view shows at most two distinct tangents.
fn check_free_axis(cy: &Cyl, what: &str) -> R<()> {
    if cy.limbs.is_empty() && cy.silhouettes.iter().any(|s| s.inside.is_none()) {
        return invalid(format!(
            "{what}: without axisPoint each silhouette needs \"inside\", the image direction toward the cylinder"
        ));
    }
    let mut per_view: HashMap<usize, Vec<V2>> = HashMap::new();
    for s in &cy.silhouettes {
        let sides = per_view.entry(s.obs.v).or_default();
        let d = s.inside.unwrap_or([0.0; 2]);
        if sides.len() < 2 && sides.iter().all(|o| o[0] * d[0] + o[1] * d[1] <= 0.0) {
            sides.push(d);
        }
    }
    for limb in &cy.limbs {
        per_view.insert(limb.v, vec![[0.0; 2]; 2]);
    }
    let known = per_view.values().map(Vec::len).sum::<usize>() + usize::from(cy.diameter.is_some());
    if known < 3 {
        return invalid(format!(
            "{what}: too few silhouettes to fix its position and radius. Add axisPoint, a silhouette from another view, or a diameter"
        ));
    }
    Ok(())
}

impl Factors {
    pub(super) fn compile(sc: &Scene, names: &Names, circles: &[Circ], cylinders: &[Cyl]) -> R<Self> {
        let mut edges = Vec::with_capacity(sc.edges.len());
        for e in &sc.edges {
            let name = e.name.clone().unwrap_or_else(|| format!("{}-{}", e.a, e.b));
            let what = format!("edge \"{name}\"");
            let (a, b) = ((names.point)(&e.a, &what)?, (names.point)(&e.b, &what)?);
            if a == b {
                return invalid(format!("{what}: needs two different points"));
            }
            if e.seen.is_empty() {
                return invalid(format!("{what}: give pixels in at least one view"));
            }
            let seen = e
                .seen
                .iter()
                .map(|(view, s)| names.obs(&what, view, &s.px, s.sigma_px))
                .collect::<R<Vec<_>>>()?;
            edges.push(Edge { name, a, b, seen, source: e.source.clone() });
        }
        let bounds =
            sc.bounds.iter().map(|b| Bound::compile(b, names, circles, cylinders)).collect::<R<Vec<_>>>()?;
        Ok(Self { edges, bounds })
    }
}

impl Compiled {
    /// Points that share a residual row with another point or a cylinder.
    pub(super) fn factor_points(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self.factors.edges.iter().flat_map(|e| [e.a, e.b]).collect();
        out.extend(self.factors.bounds.iter().flat_map(|b| b.quantity.points()));
        out.extend(self.cylinders.iter().filter_map(|c| c.axis_end));
        out
    }

    /// Image directions of upright silhouettes in view `v`, pointing up the image.
    pub(super) fn silhouette_up(&self, v: usize) -> V2 {
        let mut sum = [0.0; 2];
        for cy in self.cylinders.iter().filter(|c| c.upright()) {
            for s in cy.silhouettes.iter().filter(|s| s.obs.v == v) {
                if let Some([a, b]) = s.obs.span().filter(|[a, b]| dist2(a, b) > 8.0) {
                    let k = if b[1] > a[1] { -1.0 } else { 1.0 };
                    sum = [sum[0] + k * (b[0] - a[0]), sum[1] + k * (b[1] - a[1])];
                }
            }
        }
        sum
    }

    /// Scale ratios from known diameters seen only through single silhouettes.
    pub(super) fn silhouette_scale(&self, wps: &[super::Wp]) -> Vec<f64> {
        let mut out = vec![];
        for cy in &self.cylinders {
            let Some(diam) = cy.diameter else { continue };
            for (i, s) in cy.silhouettes.iter().enumerate() {
                let v = s.obs.v;
                let Some([a, b]) = s.obs.span() else { continue };
                let Some(t) = unit2([b[0] - a[0], b[1] - a[1]]) else { continue };
                let across = |q: V2| ((q[0] - a[0]) * t[1] - (q[1] - a[1]) * t[0]).abs();
                let width = match cy.axis_point.and_then(|r| self.seen[v].get(&r)) {
                    Some(&q) => 2.0 * across(q),
                    None => cy.silhouettes[i + 1..]
                        .iter()
                        .find(|o| o.obs.v == v)
                        .map_or(0.0, |o| across(o.obs.midpoint())),
                };
                if width > 1e-6 && wps[v].s > 1e-12 {
                    out.push(diam / (width / wps[v].s));
                }
            }
        }
        out
    }

    /// Points picked in one view only whose depth comes from edges seen in other views.
    /// A spanned edge fixes depth by itself. A single pixel does so once the other
    /// endpoint is located, so support spreads along chains of edges.
    pub(super) fn edge_supported(&self) -> HashSet<usize> {
        let mut supported = HashSet::new();
        if self.factors.edges.is_empty() {
            return supported;
        }
        let mut picks: Vec<Vec<usize>> = vec![vec![]; self.n()];
        for (v, seen) in self.seen.iter().enumerate() {
            for &r in seen.keys() {
                picks[r].push(v);
            }
        }
        let mut located: Vec<bool> =
            (0..self.n()).map(|r| picks[r].len() > 1 || self.held_by_constraints(r)).collect();
        loop {
            let mut grew = false;
            for e in &self.factors.edges {
                for (r, other) in [(e.a, e.b), (e.b, e.a)] {
                    if located[r] {
                        continue;
                    }
                    let helps = e
                        .seen
                        .iter()
                        .any(|o| !picks[r].contains(&o.v) && (located[other] || o.span().is_some()));
                    if helps {
                        located[r] = true;
                        grew = true;
                        if picks[r].len() == 1 {
                            supported.insert(r);
                        }
                    }
                }
            }
            if !grew {
                return supported;
            }
        }
    }

    fn held_by_constraints(&self, r: usize) -> bool {
        self.levels.iter().any(|l| l.refs.contains(&r))
            || self.verticals.iter().any(|&(a, b, _)| a == r || b == r)
            || self.rects.iter().any(|rc| rc.pts.contains(&r))
    }
}
