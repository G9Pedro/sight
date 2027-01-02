//! One linearization: lay out samples, find their edges in the images and
//! differentiate their projections.
use super::camera::Projector;
use super::math::{mad_sigma, median};
use super::probe::{margin, Hit, Prober, Query};
use super::shape::Occluders;
use super::{EdgeKind, EdgeLayout, EdgeModel, EdgeSample, EdgeView};
use crate::error::Result;
use crate::geom::{add, norm, V2, V3};
use std::collections::HashMap;

#[derive(Clone)]
pub(super) struct ViewState<'a> {
    pub view: &'a EdgeView,
    pub proj: Projector,
    /// Prior sigma of the view offset, full-frame pixels.
    pub pose_sigma: f64,
    /// Full-frame pixel shift added to projections to reach the observed edge.
    pub offset: V2,
}

pub(super) struct FreeParams {
    pub index: Vec<usize>,
    pub step: Vec<f64>,
}

pub(super) struct Context<'a> {
    pub model: &'a dyn EdgeModel,
    pub free: FreeParams,
    pub occluders: Occluders,
    pub gsd: f64,
}

#[derive(Clone, Copy)]
pub(super) struct Search {
    pub range: f64,
    pub prior: f64,
}

pub(super) struct Edge {
    pub group: i32,
    pub kind: EdgeKind,
    pub count: usize,
    pub mean: f64,
    pub weight: f64,
    /// Weight per unit sample weight, set once the noise scale is known.
    pub scale: f64,
}

/// Observations of one view. Pixel quantities are full-frame pixels.
pub(super) struct ViewObs<'a> {
    pub index: usize,
    pub layout: Box<dyn EdgeLayout + 'a>,
    /// Samples expected to be visible, per group.
    pub expected: Vec<(i32, usize)>,
    /// Residual along the normal: observed minus predicted.
    pub r: Vec<f64>,
    pub nrm: Vec<V2>,
    pub pts: Vec<V3>,
    /// Row-major Jacobian of the predicted position along the normal.
    pub jac: Vec<f64>,
    pub edge: Vec<usize>,
    pub w: Vec<f64>,
    pub edges: Vec<Edge>,
}

impl ViewObs<'_> {
    pub(super) fn live(&self) -> bool {
        self.edges.iter().any(|e| e.weight > 0.0)
    }

    pub(super) fn row(&self, k: usize, p: usize) -> &[f64] {
        &self.jac[k * p..(k + 1) * p]
    }

    /// Weighted samples as (index, weight).
    pub(super) fn weighted(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        (0..self.r.len()).map(|k| (k, self.w[k] * self.edges[self.edge[k]].scale)).filter(|(_, w)| *w > 0.0)
    }
}

struct Probe {
    index: usize,
    uv: V2,
    local: V2,
    nrm: V2,
    hit: Option<Hit>,
}

/// Pixel and image normal of a sample. The normal points inside, along
/// `cross(tangent, view_dir)`.
fn project(proj: &Projector, s: &EdgeSample, lever: f64) -> Option<(V2, V2)> {
    let uv = proj.project(&s.point)?;
    let tl = norm(&s.tangent);
    if tl.is_nan() || tl <= 0.0 {
        return None;
    }
    let tip = proj.project(&add(&s.point, &s.tangent, lever / tl))?;
    let (dx, dy) = (tip[0] - uv[0], tip[1] - uv[1]);
    let l = dx.hypot(dy);
    // Image y points down, so the left of (dx, dy) on screen is (dy, -dx).
    (l > 1e-9).then_some((uv, [dy / l, -dx / l]))
}

fn query(p: &Probe, search: Search, scale: f64, sign: i8, ridge: bool) -> Query {
    Query {
        at: p.local,
        normal: p.nrm,
        range: search.range * scale,
        prior: search.prior * scale,
        sign: f64::from(sign),
        ridge,
    }
}

fn find(prober: &mut Prober, q: &Query, scale: f64) -> Option<Hit> {
    prober.probe(q).map(|h| Hit { offset: h.offset / scale, contrast: h.contrast })
}

/// Markings are often thin lines, whose two sides would pull a step detector
/// apart. A marking that states its polarity names one side of a step.
fn probe_markings(prober: &mut Prober, probes: &mut [Probe], members: &[usize], search: Search, scale: f64) {
    let ridges: Vec<Option<Hit>> =
        members.iter().map(|&i| find(prober, &query(&probes[i], search, scale, 0, true), scale)).collect();
    let found = ridges.iter().flatten().count() as f64;
    let steps = members.iter().filter(|&&i| probes[i].hit.is_some()).count() as f64;
    if found >= 0.6 * members.len() as f64 && found >= 0.8 * steps {
        for (&i, hit) in members.iter().zip(ridges) {
            probes[i].hit = hit;
        }
    }
}

/// Keeps samples agreeing with their edge's majority polarity and offset.
fn cohere(probes: &mut [Probe], members: &[usize], slack: f64) -> usize {
    let vote: f64 = members.iter().filter_map(|&i| probes[i].hit).map(|h| h.contrast).sum();
    let sign = if vote >= 0.0 { 1.0 } else { -1.0 };
    let mut vals: Vec<f64> = members
        .iter()
        .filter_map(|&i| probes[i].hit)
        .filter(|h| h.contrast * sign > 0.0)
        .map(|h| h.offset)
        .collect();
    let mut kept = 0;
    if !vals.is_empty() {
        let med = median(&mut vals);
        let lim = slack.max(3.0 * mad_sigma(&vals, med));
        for &i in members {
            probes[i].hit = probes[i].hit.filter(|h| h.contrast * sign > 0.0 && (h.offset - med).abs() < lim);
            kept += usize::from(probes[i].hit.is_some());
        }
    }
    let need = (members.len().min(4) as f64).max(0.4 * members.len() as f64);
    if (kept as f64) < need {
        for &i in members {
            probes[i].hit = None;
        }
        return 0;
    }
    kept
}

pub(super) fn observe<'a>(
    ctx: &Context<'a>,
    vs: &ViewState,
    index: usize,
    x: &[f64],
    search: Search,
    with_jacobian: bool,
) -> Result<ViewObs<'a>> {
    let layout = ctx.model.layout(x, vs.view);
    let mut samples = Vec::new();
    layout.evaluate(x, &mut samples);
    let img = &vs.view.image;
    let mut prober = Prober::new(img);
    let reach = margin(search.range * img.scale);
    let (w, h) = (img.width as f64, img.height as f64);

    let mut probes = Vec::with_capacity(samples.len());
    let mut groups: Vec<(i32, Vec<usize>)> = Vec::new();
    let mut slot: HashMap<i32, usize> = HashMap::new();
    for (i, s) in samples.iter().enumerate() {
        let Some((uv, nrm)) = project(&vs.proj, s, ctx.gsd.max(1e-4)) else { continue };
        let local = img.local([uv[0] + vs.offset[0], uv[1] + vs.offset[1]]);
        if local[0] < reach || local[1] < reach || local[0] > w - reach || local[1] > h - reach {
            continue;
        }
        if ctx.occluders.hides(&vs.proj.center, &s.point, 0.5 * ctx.gsd) {
            continue;
        }
        let mut p = Probe { index: i, uv, local, nrm, hit: None };
        p.hit = find(
            &mut prober,
            &query(&p, search, img.scale, s.polarity, s.kind == EdgeKind::Ridge),
            img.scale,
        );
        let g = *slot.entry(s.group).or_insert_with(|| {
            groups.push((s.group, Vec::new()));
            groups.len() - 1
        });
        groups[g].1.push(probes.len());
        probes.push(p);
    }

    let mut out = ViewObs {
        index,
        layout,
        expected: groups.iter().map(|(g, m)| (*g, m.len())).collect(),
        r: Vec::new(),
        nrm: Vec::new(),
        pts: Vec::new(),
        jac: Vec::new(),
        edge: Vec::new(),
        w: Vec::new(),
        edges: Vec::new(),
    };
    let slack = (1.5 / img.scale).max(0.25 * search.range);
    let mut kept = Vec::new();
    for (group, members) in &groups {
        let kind = samples[probes[members[0]].index].kind;
        if kind == EdgeKind::Marking && members.iter().all(|&i| samples[probes[i].index].polarity == 0) {
            probe_markings(&mut prober, &mut probes, members, search, img.scale);
        }
        let count = cohere(&mut probes, members, slack);
        if count == 0 {
            continue;
        }
        for &i in members {
            let p = &probes[i];
            if let Some(hit) = p.hit {
                out.r.push(hit.offset);
                out.nrm.push(p.nrm);
                out.pts.push(samples[p.index].point);
                out.edge.push(out.edges.len());
                kept.push((p.index, p.uv));
            }
        }
        out.edges.push(Edge { group: *group, kind, count, mean: 0.0, weight: 0.0, scale: 0.0 });
    }
    out.w = vec![1.0; out.r.len()];
    if with_jacobian && !kept.is_empty() {
        let n = samples.len();
        differentiate(ctx, vs, x, &kept, n, &mut samples, &mut out)?;
    }
    Ok(out)
}

/// Evaluates a layout again and checks that its topology held.
pub(super) fn reevaluate(
    layout: &dyn EdgeLayout,
    x: &[f64],
    n: usize,
    buf: &mut Vec<EdgeSample>,
) -> Result<()> {
    buf.clear();
    layout.evaluate(x, buf);
    if buf.len() != n {
        return Err("edge layout changed its sample count".into());
    }
    Ok(())
}

fn differentiate(
    ctx: &Context,
    vs: &ViewState,
    x: &[f64],
    kept: &[(usize, V2)],
    n: usize,
    buf: &mut Vec<EdgeSample>,
    out: &mut ViewObs,
) -> Result<()> {
    let p = ctx.free.index.len();
    out.jac = vec![0.0; kept.len() * p];
    let mut xp = x.to_vec();
    for (col, (&idx, &h)) in ctx.free.index.iter().zip(&ctx.free.step).enumerate() {
        let moves: Vec<bool> =
            out.edges.iter().map(|e| out.layout.affects(e.group).is_none_or(|a| a.contains(&idx))).collect();
        if !moves.contains(&true) {
            continue;
        }
        xp[idx] = x[idx] + h;
        reevaluate(out.layout.as_ref(), &xp, n, buf)?;
        xp[idx] = x[idx];
        for (k, &(i, uv)) in kept.iter().enumerate() {
            if !moves[out.edge[k]] {
                continue;
            }
            if let Some(q) = vs.proj.project(&buf[i].point) {
                let d = ((q[0] - uv[0]) * out.nrm[k][0] + (q[1] - uv[1]) * out.nrm[k][1]) / h;
                if d.is_finite() {
                    out.jac[k * p + col] = d;
                }
            }
        }
    }
    Ok(())
}
