//! Scores control against an adjusted solve, in the same terms as the rigid fit.
use super::super::evidence::Item;
use super::super::factor::{edge_of, Block, Factor as Control, Frame, Seen as Seen3};
use super::super::math::*;
use super::super::observe::{Located, Sighting};
use super::super::score::{raw, Score, White, Whitener};
use super::build::Entry;
use crate::geom::add;
use crate::graph::{total_offset, Covariance, Gradient, Node, State};

/// Least share of variance an in-sample residual keeps.
const MIN_KEPT: f64 = 0.1;

fn now(s: &State, q: &Sighting) -> Option<Sighting> {
    let lens = s.camera_lens(q.view);
    Some(Sighting {
        origin: s.cameras[q.view].center,
        dir: s.ray(q.view, &q.px)?,
        sigma_px: q.pick_px,
        sigma_rad: q.pick_px / (lens.fx * lens.fy).sqrt(),
        ..*q
    })
}

/// The item's control factor as seen through the adjusted state.
fn seen_through(item: &Item, e: &Entry, s: &State) -> Option<Control> {
    let shift = total_offset(s, &e.offsets);
    let at = |k: usize| Located { at: add(&s.points[e.points[k]], &shift, 1.), cov: [0.; 9] };
    let rays = |r: &[Sighting]| r.iter().map(|q| now(s, q)).collect::<Option<Vec<_>>>();
    let shifted = |r: &[Sighting]| {
        let mut r = rays(r)?;
        r.iter_mut().for_each(|q| q.origin = add(&q.origin, &shift, 1.));
        Some(r)
    };
    Some(match &item.factor {
        Control::Point { seen, at: target, cov, plan_only } => Control::Point {
            seen: match seen {
                Seen3::At { dir, range, .. } => Seen3::At { point: at(0), dir: *dir, range: *range },
                Seen3::Rays(r) => Seen3::Rays(shifted(r)?),
            },
            at: *target,
            cov: *cov,
            plan_only: *plan_only,
        },
        Control::Plane { origin, normal, sigma, polygon, .. } => Control::Plane {
            samples: (0..e.points.len()).map(at).collect(),
            origin: *origin,
            normal: *normal,
            sigma: *sigma,
            polygon: polygon.clone(),
        },
        Control::Bar { length, sigma, .. } => {
            Control::Bar { a: at(0), b: at(1), length: *length, sigma: *sigma }
        }
        Control::Plumb { sigma, .. } => Control::Plumb { bottom: at(0), top: at(1), sigma: *sigma },
        Control::Edges { edges, sigma } => Control::Edges {
            edges: edges
                .iter()
                .map(|e| edge_of(&now(s, &e.ends[0])?, &now(s, &e.ends[1])?))
                .collect::<Option<_>>()?,
            sigma: *sigma,
        },
        Control::Horizon { rays: r, level_z, sigma } => {
            Control::Horizon { rays: rays(r)?, level_z: *level_z, sigma: *sigma }
        }
    })
}

fn block(item: &Item, e: &Entry, s: &State, f: &Frame) -> Option<Block> {
    seen_through(item, e, s)?.evaluate(&Similarity::IDENTITY, f)
}

fn nodes(item: &Item, e: &Entry) -> Vec<Node> {
    let mut n: Vec<Node> = e.points.iter().map(|&p| Node::Point(p)).collect();
    n.extend(e.offsets.iter().map(|&o| Node::Var(o)));
    match &item.factor {
        Control::Point { seen: Seen3::Rays(r), .. } | Control::Horizon { rays: r, .. } => {
            n.extend(r.iter().map(|q| Node::Camera(q.view)))
        }
        Control::Edges { edges, .. } => n.extend(edges.iter().map(|e| Node::Camera(e.ends[0].view))),
        _ => {}
    }
    n
}

/// Whiten every column of a symmetric matrix.
fn whiten(w: &Whitener, c: &[f64], n: usize) -> Vec<f64> {
    let mut out = c.to_vec();
    for _ in 0..2 {
        let mut next = vec![0.; n * n];
        let mut col = vec![0.; n];
        for j in 0..n {
            (0..n).for_each(|i| col[i] = out[i * n + j]);
            w.apply(&mut col);
            next[j * n..(j + 1) * n].copy_from_slice(&col);
        }
        out = next;
    }
    out
}

/// Score of an item with the solve's share of variance rescaled along each principal direction.
fn rescaled(
    item: &Item,
    e: &Entry,
    s: &State,
    cov: &Covariance,
    f: &Frame,
    gain: impl Fn(f64) -> f64,
) -> Option<Score> {
    let b = block(item, e, s, f)?;
    let (w, mut white) = White::of(&b)?;
    let n = b.r.len();
    let gs: Vec<Gradient> = cov.gradients(&nodes(item, e), n, &|s| {
        let r = block(item, e, s, f)?.r;
        (r.len() == n).then_some(r)
    })?;
    let (values, vectors) = eig(&whiten(&w, &cov.gram(&gs), n), n);
    for (v, d) in values.iter().zip(&vectors) {
        let c: f64 = d.iter().zip(&white.r).map(|(a, b)| a * b).sum::<f64>() * (gain(v.max(0.)) - 1.);
        white.r.iter_mut().zip(d).for_each(|(r, d)| *r += c * d);
    }
    let score = raw(&white);
    score.chi2.is_finite().then_some(score)
}

/// Score of an item left out of the solve: the solve's own uncertainty is added.
pub(super) fn outside(item: &Item, e: &Entry, s: &State, cov: &Covariance, f: &Frame) -> Option<Score> {
    rescaled(item, e, s, cov, f, |l| 1. / (1. + l).sqrt())
}

/// Score of an item inside the solve: what the solve absorbed of its error is taken out.
pub(super) fn inside(item: &Item, e: &Entry, s: &State, cov: &Covariance, f: &Frame) -> Option<Score> {
    rescaled(item, e, s, cov, f, |l| 1. / (1. - l).max(MIN_KEPT).sqrt())
}
