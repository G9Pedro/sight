//! Carry the model's frame into the solver's upright metric frame.
use crate::bench::metrics::umeyama;
use crate::geom::*;
use crate::problem::{Compiled, Ctl};

/// `scale * r * x + t`
#[derive(Clone, Copy, Debug)]
pub(super) struct Similarity {
    pub scale: f64,
    pub r: M3,
    pub t: V3,
}

pub(super) const IDENTITY: M3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

impl Similarity {
    pub fn apply(&self, x: &V3) -> V3 {
        add(&self.t, &mv3(&self.r, x), self.scale)
    }

    pub fn then(&self, next: &Similarity) -> Similarity {
        Similarity { scale: self.scale * next.scale, r: mul3(&next.r, &self.r), t: next.apply(&self.t) }
    }

    pub fn camera(&self, cam: &Camera) -> Camera {
        let r = mul3(&cam.r, &tr3(&self.r));
        let eye = self.apply(&cam.center());
        Camera { r, t: mv3(&r, &eye).map(|v| -v), ..*cam }
    }
}

pub(super) fn median(mut v: Vec<f64>) -> Option<f64> {
    v.retain(|x| x.is_finite());
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied()
}

/// Known lengths between two points: `(a, b, metres, sigma)`.
fn lengths(c: &Compiled) -> Vec<(usize, usize, f64, f64)> {
    let mut out: Vec<_> = c.bars.iter().map(|b| (b.a, b.b, b.l, b.sigma)).collect();
    for rc in &c.rects {
        let [p0, p1, p2, p3] = rc.pts;
        out.extend([(p0, p1, rc.w, rc.w_sigma), (p3, p2, rc.w, rc.w_sigma)]);
        out.extend([(p1, p2, rc.h, rc.h_sigma), (p0, p3, rc.h, rc.h_sigma)]);
    }
    for bay in &c.bays {
        let (Some(pitch), Some(&a), Some(&b)) = (bay.pitch, bay.refs.first(), bay.refs.last()) else {
            continue;
        };
        let steps = (bay.indices[bay.indices.len() - 1] - bay.indices[0]).abs();
        if steps > 0.0 {
            out.push((a, b, pitch * steps, bay.pitch_sigma * steps));
        }
    }
    out
}

fn measured(c: &Compiled, x: &[Option<V3>]) -> Vec<(f64, f64, f64)> {
    lengths(c)
        .into_iter()
        .filter_map(|(a, b, l, s)| Some((norm(&sub(&x[a]?, &x[b]?)), l, s)))
        .filter(|(d, l, _)| *d > 0.0 && *l > 0.0)
        .collect()
}

/// Metres per unit from stated dimensions.
pub(super) fn dimension_scale(c: &Compiled, x: &[Option<V3>], cams: &[Option<Camera>]) -> Option<f64> {
    let mut ratios: Vec<f64> = measured(c, x).iter().map(|(d, l, _)| l / d).collect();
    for ci in &c.circles {
        let (Some(diam), Some(at)) = (ci.diameter, x[ci.r]) else { continue };
        for rim in &ci.rims {
            if let (Some(cam), Some(e)) = (cams[rim.v], rim.ellipse) {
                let depth = cam.project_ideal(&at).1;
                if depth > 0.0 && e.a > 0.0 {
                    ratios.push(diam / (2.0 * e.a * depth / cam.f));
                }
            }
        }
    }
    for cy in &c.cylinders {
        let Some(diam) = cy.diameter else { continue };
        let Some(at) = cy.axis_point.and_then(|r| x[r]).or_else(|| centroid(x)) else { continue };
        for limb in &cy.limbs {
            let Some(cam) = cams[limb.v] else { continue };
            let mid = |e: [V2; 2]| [(e[0][0] + e[1][0]) / 2.0, (e[0][1] + e[1][1]) / 2.0];
            let width = dist2(&mid(limb.left), &mid(limb.right));
            let depth = cam.project_ideal(&at).1;
            if depth > 0.0 && width > 0.0 {
                ratios.push(diam / (width * depth / cam.f));
            }
        }
    }
    median(ratios).filter(|k| *k > 0.0)
}

/// Metres per unit from stated camera ranges.
pub(super) fn range_scale(c: &Compiled, x: &[Option<V3>], cams: &[Option<Camera>]) -> Option<f64> {
    let ratios = (0..c.nv())
        .filter_map(|v| {
            let (range, cam) = (c.specs[v].range_m?, cams[v]?);
            let seen: Vec<Option<V3>> = c.seen[v].keys().map(|&r| x[r]).collect();
            let depth = cam.project_ideal(&centroid(&seen)?).1;
            (depth > 0.0 && range > 0.0).then_some(range / depth)
        })
        .collect();
    median(ratios)
}

pub(super) fn centroid(x: &[Option<V3>]) -> Option<V3> {
    let n = x.iter().flatten().count();
    (n > 0).then(|| x.iter().flatten().fold([0.0; 3], |s, p| add(&s, p, 1.0 / n as f64)))
}

/// Metres per unit from differences in stated height, in an upright frame.
pub(super) fn height_scale(c: &Compiled, x: &[Option<V3>]) -> Option<f64> {
    let pairs: Vec<(f64, f64)> = c.controls.iter().filter_map(|k| Some((x[k.r]?[2], k.z?))).collect();
    let n = pairs.len() as f64;
    if pairs.len() < 2 {
        return None;
    }
    let (ma, mb) = pairs.iter().fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
    let num: f64 = pairs.iter().map(|p| (p.0 - ma) * (p.1 - mb)).sum();
    let den: f64 = pairs.iter().map(|p| (p.0 - ma).powi(2)).sum();
    (den > 0.0 && num > 0.0).then_some(num / den)
}

/// Plan similarity `(scale, yaw radians, shift)` from controls in an upright
/// frame. With `fixed` the scale is kept.
pub(super) fn plan(c: &Compiled, x: &[Option<V3>], fixed: Option<f64>) -> Option<Similarity> {
    let pairs: Vec<(V2, V2, f64)> = c
        .controls
        .iter()
        .filter_map(|k| {
            let p = x[k.r]?;
            Some(([p[0], p[1]], k.xy?, 1.0 / k.sigma.max(1e-6).powi(2)))
        })
        .collect();
    let total: f64 = pairs.iter().map(|p| p.2).sum();
    if pairs.is_empty() || total <= 0.0 {
        return None;
    }
    let mean = |f: &dyn Fn(&(V2, V2, f64)) -> V2| -> V2 {
        pairs.iter().fold([0.0; 2], |s, p| [s[0] + f(p)[0] * p.2 / total, s[1] + f(p)[1] * p.2 / total])
    };
    let (ma, mb) = (mean(&|p| p.0), mean(&|p| p.1));
    let (mut cs, mut sn, mut den) = (0.0, 0.0, 0.0);
    for (a, b, w) in &pairs {
        let (a, b) = ([a[0] - ma[0], a[1] - ma[1]], [b[0] - mb[0], b[1] - mb[1]]);
        cs += w * (a[0] * b[0] + a[1] * b[1]);
        sn += w * (a[0] * b[1] - a[1] * b[0]);
        den += w * (a[0] * a[0] + a[1] * a[1]);
    }
    let scale = match fixed {
        Some(k) => k,
        None if den > 0.0 && cs.hypot(sn) > 0.0 => cs.hypot(sn) / den,
        None => return None,
    };
    let r = rz(sn.atan2(cs) * RAD);
    let moved = mv3(&r, &[ma[0], ma[1], 0.0]);
    Some(Similarity { scale, r, t: [mb[0] - scale * moved[0], mb[1] - scale * moved[1], 0.0] })
}

/// Full similarity from three or more controls with both plan and height.
pub(super) fn full(c: &Compiled, x: &[Option<V3>]) -> Option<Similarity> {
    let (src, dst): (Vec<V3>, Vec<V3>) = c
        .controls
        .iter()
        .filter_map(|k| {
            let xy = k.xy?;
            Some((x[k.r]?, [xy[0], xy[1], k.z?]))
        })
        .unzip();
    let sim = umeyama(&src, &dst)?;
    (sim.s > 0.0 && sim.s.is_finite()).then_some(Similarity { scale: sim.s, r: sim.r, t: sim.t })
}

fn huber(e: f64) -> f64 {
    const K: f64 = 3.0;
    if e.abs() <= K {
        e
    } else {
        e.signum() * (K * (2.0 * e.abs() - K)).sqrt()
    }
}

fn control_rows(k: &Ctl, p: &V3, out: &mut Vec<f64>) {
    if let Some(xy) = k.xy {
        out.push(huber((p[0] - xy[0]) / k.sigma.max(1e-6)));
        out.push(huber((p[1] - xy[1]) / k.sigma.max(1e-6)));
    }
    if let Some(z) = k.z {
        out.push(huber((p[2] - z) / k.z_sigma.max(1e-6)));
    }
}

/// Rows that hold the frame upright.
fn upright_rows(c: &Compiled, at: &dyn Fn(usize) -> Option<V3>, out: &mut Vec<f64>) {
    for l in &c.levels {
        let pts: Vec<V3> = l.refs.iter().filter_map(|&r| at(r)).collect();
        for p in pts.iter().skip(1) {
            out.push(huber((p[2] - pts[0][2]) / l.sigma.max(1e-6)));
        }
    }
    for &(a, b, s) in &c.verticals {
        if let (Some(a), Some(b)) = (at(a), at(b)) {
            out.push(huber((b[0] - a[0]) / s.max(1e-6)));
            out.push(huber((b[1] - a[1]) / s.max(1e-6)));
        }
    }
}

/// Refine a similarity onto the controls, weighing dimensions and upright
/// constraints with them.
pub(super) fn refine(c: &Compiled, x: &[Option<V3>], start: Similarity) -> Similarity {
    let Some(mid) = centroid(x) else { return start };
    let pivot = start.apply(&mid);
    let extent = x.iter().flatten().map(|p| norm(&sub(p, &mid))).fold(0.0, f64::max) * start.scale;
    if extent <= 0.0 {
        return start;
    }
    let dims = measured(c, x);
    let make = |q: &[f64]| -> Similarity {
        let turn = Similarity { scale: q[3].exp(), r: rodrigues(&[q[0], q[1], q[2]]), t: [0.0; 3] };
        let back = turn.apply(&pivot);
        let t = [
            pivot[0] - back[0] + q[4] * extent,
            pivot[1] - back[1] + q[5] * extent,
            pivot[2] - back[2] + q[6] * extent,
        ];
        start.then(&Similarity { t, ..turn })
    };
    let res = |q: &[f64]| -> Vec<f64> {
        let sim = make(q);
        let at = |r: usize| x[r].map(|p| sim.apply(&p));
        let mut out = vec![];
        for k in &c.controls {
            if let Some(p) = at(k.r) {
                control_rows(k, &p, &mut out);
            }
        }
        for (d, l, s) in &dims {
            out.push(huber((d * sim.scale - l) / s.max(1e-6)));
        }
        upright_rows(c, &at, &mut out);
        // Directions nothing observes stay where they began.
        out.extend(q.iter().map(|v| 1e-2 * v));
        out
    };
    let (q, cost) = lm_small(&[0.0; 7], &res, 60);
    if cost.is_finite() {
        make(&q)
    } else {
        start
    }
}
