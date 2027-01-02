//! Explain why pairs of adjoining faces did not become boxes.
//! One candidate is one pair of faces that meet along an edge. It is reported with the
//! furthest stage any three-face corner through that pair reached.
use super::{angle_deg, PERPENDICULAR_DEG};
use crate::cad::outline::{distance_to_loop, inside};
use crate::cad::reject::{Reason, Rejected};
use crate::cad::PlanePrim;
use crate::geom::{add, cross, dot, sub, unit, V3};
use std::collections::HashMap;

/// Pairs further off square than this are not read as box edges.
const NEAR_SQUARE_DEG: f64 = 20.;
/// Share of an edge, beyond the reach, that must run along both faces.
const MIN_OVERLAP: f64 = 0.3;
const SAMPLES: usize = 24;

#[derive(Clone, Debug)]
struct Outcome {
    code: Reason,
    third: usize,
    detail: String,
}

#[derive(Default)]
pub(super) struct Missed {
    best: HashMap<(usize, usize), Outcome>,
}

impl Missed {
    pub(super) fn note(&mut self, faces: [usize; 3], code: Reason, detail: impl Fn() -> String) {
        for (a, b, third) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
            let key = (faces[a].min(faces[b]), faces[a].max(faces[b]));
            if self.best.get(&key).is_none_or(|o| o.code < code) {
                self.best.insert(key, Outcome { code, third: faces[third], detail: detail() });
            }
        }
    }

    pub(super) fn into_rejected(self, planes: &[PlanePrim], cell: f64, assembled: usize) -> Vec<Rejected> {
        if planes.len() < 3 {
            return vec![entry(
                &planes.iter().collect::<Vec<_>>(),
                Reason::TooFewFaces,
                format!("{} plane(s) fitted; a box needs three that meet at a corner", planes.len()),
            )];
        }
        let mut out = vec![];
        for (i, a) in planes.iter().enumerate() {
            for (j, b) in planes.iter().enumerate().skip(i + 1) {
                if a.part_of.is_some() || b.part_of.is_some() {
                    continue;
                }
                let skew = (90. - angle_deg(&a.normal, &b.normal)).abs();
                if skew > NEAR_SQUARE_DEG || !meet(a, b, cell) {
                    continue;
                }
                let pair = format!("{} and {}", a.id, b.id);
                if skew > PERPENDICULAR_DEG {
                    let why =
                        format!("{pair} meet {skew:.1} deg off square; the limit is {PERPENDICULAR_DEG}");
                    out.push(entry(&[a, b], Reason::OffSquare, why));
                    continue;
                }
                match self.best.get(&(i, j)) {
                    Some(Outcome { code, third: k, detail }) => {
                        let c = &planes[*k];
                        out.push(entry(&[a, b, c], *code, format!("{pair} with {}: {detail}", c.id)));
                    }
                    None => out.push(entry(
                        &[a, b],
                        Reason::MissingThirdFace,
                        format!("{pair} meet at a right angle, but no third plane is square to both"),
                    )),
                }
            }
        }
        if out.is_empty() && assembled == 0 {
            out.push(entry(
                &planes.iter().collect::<Vec<_>>(),
                Reason::NoMeetingFaces,
                format!(
                    "none of the {} planes meet another within {NEAR_SQUARE_DEG} deg of square",
                    planes.len()
                ),
            ));
        }
        out
    }
}

fn entry(faces: &[&PlanePrim], code: Reason, reason: String) -> Rejected {
    let inliers: usize = faces.iter().map(|p| p.inliers).sum();
    let sse: f64 = faces.iter().map(|p| p.rms * p.rms * p.inliers as f64).sum();
    Rejected { kind: "box", code, reason, inliers, rms: (sse / inliers.max(1) as f64).sqrt() }
}

fn reach(p: &PlanePrim, cell: f64) -> f64 {
    (4. * cell).max(0.15 * p.size[1])
}

fn touches(p: &PlanePrim, x: &V3, reach: f64) -> bool {
    let d = sub(x, &p.point);
    let uv = [dot(&d, &p.u), dot(&d, &p.v)];
    inside(&p.outline.outer, &uv) || distance_to_loop(&p.outline.outer, &uv) <= reach
}

fn span(p: &PlanePrim, axis: &V3) -> (f64, f64) {
    p.outline3d.outer.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), q| {
        let s = dot(q, axis);
        (lo.min(s), hi.max(s))
    })
}

/// Whether the line where two planes cross runs along both outlines.
fn meet(a: &PlanePrim, b: &PlanePrim, cell: f64) -> bool {
    let axis = cross(&a.normal, &b.normal);
    let s2 = dot(&axis, &axis);
    if s2 < 1e-9 {
        return false;
    }
    // Point on both planes nearest the origin.
    let on_line =
        add(&add(&[0.; 3], &cross(&b.normal, &axis), a.offset / s2), &cross(&axis, &a.normal), b.offset / s2);
    let axis = unit(&axis);
    let ((a0, a1), (b0, b1)) = (span(a, &axis), span(b, &axis));
    let (lo, hi) = (a0.max(b0), a1.min(b1));
    let shorter = (a1 - a0).min(b1 - b0);
    if hi - lo < MIN_OVERLAP * shorter {
        return false;
    }
    let (ra, rb) = (reach(a, cell), reach(b, cell));
    let shared = (0..SAMPLES)
        .filter(|k| {
            let x = add(&on_line, &axis, lo + (hi - lo) * (*k as f64 + 0.5) / SAMPLES as f64);
            touches(a, &x, ra) && touches(b, &x, rb)
        })
        .count();
    shared as f64 * (hi - lo) / SAMPLES as f64 >= MIN_OVERLAP * shorter
}
