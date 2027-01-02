//! Score the solids that `sight cad` recovers against a rendered scene.
use super::engine::EngineRun;
use super::metrics::{self, Sim, Truth};
use super::render::{Scene, Shape};
use super::{eth3d, put, Metrics};
use crate::geom::{mv3, V2, V3};
use crate::json::{json, Value};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
use std::path::Path;

/// Score rows: key, label, direction (1 higher is better), and whether the value is a share.
pub(super) const ROWS: [(&str, &str, i8, bool); 8] = [
    ("solids.truth", "solids in the scene", 0, false),
    ("solids.found", "solids found", 1, false),
    ("solids.recall", "solids found (%)", 1, true),
    ("solids.extra", "extra solids reported", -1, false),
    ("solids.unseenSides", "unseen sides of all solids", 0, false),
    ("solids.flaggedSides", "unseen sides flagged", 1, false),
    ("solids.flaggedShare", "unseen sides flagged (%)", 1, true),
    ("solids.errMedianM", "solid dimension error, median (m)", -1, false),
];

const DETAIL: &str = "solids.detail.";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Round(f64),
    /// Full width and length, and the heading of the width axis.
    Rect {
        size: V2,
        yaw: f64,
    },
    Panel,
}

#[derive(Clone, Debug)]
struct Solid {
    form: Form,
    c: V2,
    base: f64,
    top: f64,
    /// Sectors flagged as unseen: centre heading and half width, in radians.
    flagged: Vec<(f64, f64)>,
}

fn heading(v: V3) -> f64 {
    v[1].atan2(v[0])
}

fn apart(a: f64, b: f64) -> f64 {
    ((a - b + PI).rem_euclid(TAU) - PI).abs()
}

fn plan_gap(a: V2, b: V2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

fn v3(v: &Value) -> Option<V3> {
    crate::json::from_value(v.clone()).ok()
}

/// An upright box from its three axes and sizes.
fn upright(c: V3, axes: [V3; 3], size: V3) -> Solid {
    let k = (0..3).max_by(|a, b| axes[*a][2].abs().total_cmp(&axes[*b][2].abs())).unwrap_or(2);
    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
    Solid {
        form: Form::Rect { size: [size[i], size[j]], yaw: heading(axes[i]) },
        c: [c[0], c[1]],
        base: c[2] - 0.5 * size[k],
        top: c[2] + 0.5 * size[k],
        flagged: vec![],
    }
}

fn round(a: V3, b: V3, r: f64) -> Solid {
    Solid {
        form: Form::Round(r),
        c: [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])],
        base: a[2].min(b[2]),
        top: a[2].max(b[2]),
        flagged: vec![],
    }
}

/// One entry of `solids.candidates`.
fn candidate(v: &Value, sim: &Sim) -> Option<Solid> {
    let at = |x: &Value| v3(x).map(|p| sim.apply(&p));
    let dir = |x: &Value| v3(x).map(|d| mv3(&sim.r, &d));
    let shape = &v["shape"];
    let mut s = match shape["type"].as_str()? {
        "cylinder" => round(at(&shape["from"])?, at(&shape["to"])?, sim.s * shape["radius"].as_f64()?),
        "box" => {
            let q: [f64; 4] = crate::json::from_value(shape["quat"].clone()).unwrap_or([0., 0., 0., 1.]);
            let r = eth3d::quat_to_rot([q[3], q[0], q[1], q[2]]);
            let axes = [0, 1, 2].map(|i| mv3(&sim.r, &[r[i], r[3 + i], r[6 + i]]));
            upright(at(&shape["center"])?, axes, v3(&shape["size"])?.map(|x| sim.s * x))
        }
        _ => {
            let p = list(&v["faces"]).iter().find_map(|f| at(&f["center"])).unwrap_or([0.; 3]);
            return Some(Solid {
                form: Form::Panel,
                c: [p[0], p[1]],
                base: p[2],
                top: p[2],
                flagged: vec![],
            });
        }
    };
    for f in list(&v["faces"]).iter().filter(|f| f["status"].as_str() == Some("derived")) {
        let Some(n) = dir(&f["normal"]).filter(|n| n[2].abs() < 0.5) else { continue };
        let half = f["arcDeg"].as_f64().map_or(FRAC_PI_4, |a| 0.5 * a.to_radians());
        s.flagged.push((heading(n), half));
    }
    Some(s)
}

/// One entry of `primitives`, for engines that write no candidates.
fn primitive(v: &Value, sim: &Sim) -> Option<Solid> {
    let at = |x: &Value| v3(x).map(|p| sim.apply(&p));
    match v["type"].as_str()? {
        "cylinder" => Some(round(at(&v["base"])?, at(&v["top"])?, sim.s * v["radius"].as_f64()?)),
        "box" => {
            let axes: [V3; 3] = crate::json::from_value(v["axes"].clone()).ok()?;
            let axes = axes.map(|a| mv3(&sim.r, &a));
            let mut s = upright(at(&v["center"])?, axes, v3(&v["size"])?.map(|x| sim.s * x));
            for (a, ends) in axes.iter().zip(list(&v["bounds"])).filter(|(a, _)| a[2].abs() < 0.5) {
                for (end, turn) in list(ends).iter().zip([PI, 0.]) {
                    if end.as_str() == Some("extent") {
                        s.flagged.push((heading(*a) + turn, FRAC_PI_4));
                    }
                }
            }
            Some(s)
        }
        _ => None,
    }
}

fn reported(cad: &Value, sim: &Sim) -> Vec<Solid> {
    match cad["solids"]["candidates"].as_array() {
        Some(all) => all.iter().filter_map(|c| candidate(c, sim)).collect(),
        None => list(&cad["primitives"]).iter().filter_map(|p| primitive(p, sim)).collect(),
    }
}

/// Whether at least two cameras see the surface of `s` in direction `a`.
fn seen(scene: &Scene, s: &Solid, a: f64, reach: f64) -> bool {
    let n = [a.cos(), a.sin(), 0.];
    [0.25, 0.5, 0.75].iter().any(|f| {
        let p = [s.c[0] + reach * n[0], s.c[1] + reach * n[1], s.base + f * (s.top - s.base)];
        scene.views_seeing(&p, &n) >= 2
    })
}

/// Headings of the sides no pair of cameras sees. A cylinder has at most one: the middle of its
/// longest hidden stretch.
fn unseen(scene: &Scene, s: &Solid) -> Vec<f64> {
    match s.form {
        Form::Rect { size, yaw } => (0..4)
            .map(|i| (yaw + i as f64 * FRAC_PI_2, 0.5 * size[i % 2]))
            .filter(|(a, reach)| !seen(scene, s, *a, *reach))
            .map(|(a, _)| a)
            .collect(),
        Form::Round(r) => {
            const N: usize = 36;
            let a = |i: usize| i as f64 * TAU / N as f64;
            let vis: Vec<bool> = (0..N).map(|i| seen(scene, s, a(i), r)).collect();
            let Some(first) = vis.iter().position(|v| *v) else { return vec![] };
            let (mut best, mut run) = ((0, 0), 0);
            for j in 1..=N {
                if vis[(first + j) % N] {
                    if run > best.1 {
                        best = (first + j - run, run);
                    }
                    run = 0;
                } else {
                    run += 1;
                }
            }
            if best.1 < 3 {
                return vec![];
            }
            vec![(best.0 as f64 + 0.5 * (best.1 - 1) as f64) * TAU / N as f64]
        }
        Form::Panel => vec![],
    }
}

struct Expected {
    solid: Solid,
    unseen: Vec<f64>,
}

fn expected(scene: &Scene) -> Vec<Expected> {
    let mut out: Vec<Solid> = vec![];
    for p in scene.prims.iter().filter(|p| !p.thin) {
        let s = match p.shape {
            Shape::Ground => continue,
            Shape::Cyl { base, r, h } => round(base, [base[0], base[1], base[2] + h], r),
            Shape::Box { c, half, cos, sin } => Solid {
                form: Form::Rect { size: [2. * half[0], 2. * half[1]], yaw: sin.atan2(cos) },
                c: [c[0], c[1]],
                base: c[2] - half[2],
                top: c[2] + half[2],
                flagged: vec![],
            },
        };
        // A roof slab stacked on the solid before it belongs to that solid.
        match out.last_mut() {
            Some(prev) if plan_gap(prev.c, s.c) < 1e-6 => prev.top = prev.top.max(s.top),
            _ => out.push(s),
        }
    }
    out.into_iter().map(|solid| Expected { unseen: unseen(scene, &solid), solid }).collect()
}

/// Absolute dimension errors when `d` can stand for `g`.
fn errors(g: &Solid, d: &Solid) -> Option<Vec<f64>> {
    let mut pairs: Vec<(f64, f64)> = match (g.form, d.form) {
        (Form::Round(a), Form::Round(b)) if plan_gap(g.c, d.c) < a => vec![(a, b)],
        (Form::Rect { size: a, yaw: ya }, Form::Rect { size: b, yaw: yb })
            if plan_gap(g.c, d.c) < 0.5 * a[0].max(a[1]) =>
        {
            let turn = (yb - ya).rem_euclid(PI);
            let b = if (turn - FRAC_PI_2).abs() < FRAC_PI_4 { [b[1], b[0]] } else { b };
            vec![(a[0], b[0]), (a[1], b[1])]
        }
        _ => return None,
    };
    pairs.push((g.top - g.base, d.top - d.base));
    pairs
        .iter()
        .all(|(a, b)| (0.5..=2.).contains(&(b / a)))
        .then(|| pairs.iter().map(|(a, b)| (b - a).abs()).collect())
}

fn name(s: &Solid) -> String {
    let h = s.top - s.base;
    match s.form {
        Form::Round(r) => format!("cylinder r {r:.1} m, h {h:.1} m"),
        Form::Rect { size, .. } => format!("box {:.1} x {:.1} m, h {h:.1} m", size[0], size[1]),
        Form::Panel => "panel".into(),
    }
}

fn tally(truth: &[Expected], found: &[Solid], m: &mut Metrics) {
    // Closest pairs first, each solid used once.
    let mut pairs = vec![];
    for (i, g) in truth.iter().enumerate() {
        for (j, d) in found.iter().enumerate() {
            if let Some(e) = errors(&g.solid, d) {
                pairs.push((plan_gap(g.solid.c, d.c), i, j, e));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut hit: Vec<Option<(usize, Vec<f64>)>> = vec![None; truth.len()];
    let mut used = vec![false; found.len()];
    for (_, i, j, e) in pairs {
        if hit[i].is_none() && !used[j] {
            used[j] = true;
            hit[i] = Some((j, e));
        }
    }
    let (mut all, mut flagged, mut errs) = (0, 0, vec![]);
    for (i, (g, h)) in truth.iter().zip(&hit).enumerate() {
        all += g.unseen.len();
        let mut line = format!("{}: missed", name(&g.solid));
        if let Some((j, e)) = h {
            let n = g
                .unseen
                .iter()
                .filter(|a| found[*j].flagged.iter().any(|(c, w)| apart(**a, *c) <= *w))
                .count();
            flagged += n;
            errs.extend(e);
            let worst = e.iter().copied().fold(0., f64::max);
            line = format!(
                "{}: found, worst error {worst:.2} m, {n} of {} unseen sides flagged",
                name(&g.solid),
                g.unseen.len()
            );
        }
        m.insert(format!("{DETAIL}{:03}", i + 1), json!(line));
    }
    let got = hit.iter().flatten().count();
    put(m, "solids.truth", truth.len() as f64);
    put(m, "solids.found", got as f64);
    put(m, "solids.recall", got as f64 / truth.len().max(1) as f64);
    put(m, "solids.extra", (found.len() - got) as f64);
    put(m, "solids.unseenSides", all as f64);
    put(m, "solids.flaggedSides", flagged as f64);
    put(m, "solids.flaggedShare", flagged as f64 / all.max(1) as f64);
    if !errs.is_empty() {
        errs.sort_by(f64::total_cmp);
        let n = errs.len();
        put(m, "solids.errMedianM", 0.5 * (errs[(n - 1) / 2] + errs[n / 2]));
    }
}

/// Per-solid lines that [`score`] left in a run's metrics.
pub(super) fn details(m: &Metrics) -> Vec<&str> {
    let mut d: Vec<(&String, &str)> =
        m.iter().filter(|(k, _)| k.starts_with(DETAIL)).filter_map(|(k, v)| Some((k, v.as_str()?))).collect();
    d.sort();
    d.into_iter().map(|(_, v)| v).collect()
}

/// Add solid scores to `run` from the `cad.json` in `out`.
pub(super) fn score(scene: &Scene, truth: &Truth, out: &Path, run: &mut EngineRun) {
    let Some(sim) = metrics::score_cameras(truth, &run.cams, &mut Metrics::new()) else { return };
    let cad = std::fs::read_to_string(out.join("cad.json"))
        .map_err(|e| e.to_string())
        .and_then(|t| crate::json::from_str::<Value>(&t).map_err(|e| e.to_string()));
    let found = match cad {
        Ok(v) => reported(&v, &sim),
        Err(e) => {
            run.m.insert("solidsProblem".into(), json!(format!("cad.json: {e}")));
            vec![]
        }
    };
    tally(&expected(scene), &found, &mut run.m);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::{get, render};

    fn scene() -> Scene {
        render::build(render::TANKS, 7, 640, 30).unwrap()
    }

    #[test]
    fn every_solid_hides_a_side_from_the_cameras() {
        let sc = scene();
        let truth = expected(&sc);
        assert_eq!(truth.len(), 10);
        let cam = sc.cams[15].center;
        for g in &truth {
            assert!(!g.unseen.is_empty(), "{}", name(&g.solid));
            let toward = (cam[1] - g.solid.c[1]).atan2(cam[0] - g.solid.c[0]);
            assert!(g.unseen.iter().all(|a| apart(*a, toward) > FRAC_PI_4), "{}", name(&g.solid));
        }
    }

    #[test]
    fn counts_found_solids_extras_and_flagged_sides() {
        let truth = expected(&scene());
        let sides: usize = truth.iter().map(|g| g.unseen.len()).sum();
        let mut found: Vec<Solid> = truth
            .iter()
            .map(|g| Solid { flagged: g.unseen.iter().map(|a| (*a, FRAC_PI_4)).collect(), ..g.solid.clone() })
            .collect();
        let mut m = Metrics::new();
        tally(&truth, &found, &mut m);
        assert_eq!(get(&m, "solids.recall"), Some(1.));
        assert_eq!(get(&m, "solids.flaggedSides"), Some(sides as f64));
        assert_eq!(details(&m).len(), 10);

        // A duplicate, a fragment in place of a solid, and flags on the wrong side.
        found.push(found[0].clone());
        found[1].form = Form::Round(0.5);
        found[3].flagged.iter_mut().for_each(|f| f.0 += PI);
        let mut m = Metrics::new();
        tally(&truth, &found, &mut m);
        assert_eq!(get(&m, "solids.found"), Some(9.));
        assert_eq!(get(&m, "solids.extra"), Some(2.));
        let lost = truth[1].unseen.len() + truth[3].unseen.len();
        assert_eq!(get(&m, "solids.flaggedSides"), Some((sides - lost) as f64));
    }

    #[test]
    fn reads_candidates_through_the_alignment_and_falls_back_to_primitives() {
        // The engine frame is half size and turned a quarter turn.
        let sim = Sim { s: 2., r: crate::geom::rz(90.), t: [1., 0., 0.] };
        let cad = json!({ "solids": { "candidates": [
            { "shape": { "type": "box", "center": [1., 0., 1.], "size": [2., 3., 2.], "quat": [0., 0., 0., 1.] },
              "faces": [
                { "status": "derived", "normal": [1., 0., 0.] },
                { "status": "derived", "normal": [0., 0., -1.] },
                { "status": "observed", "normal": [0., 1., 0.] } ] },
            { "shape": { "type": "cylinder", "from": [0., 0., 0.], "to": [0., 0., 3.], "radius": 1. },
              "faces": [{ "status": "derived", "normal": [1., 0., 0.], "arcDeg": 120. }] }
        ] } });
        let got = reported(&cad, &sim);
        assert_eq!(got.len(), 2);
        assert!(plan_gap(got[0].c, [1., 2.]) < 1e-9);
        assert_eq!(got[0].flagged.len(), 1);
        assert!(apart(got[0].flagged[0].0, FRAC_PI_2) < 1e-9);
        assert_eq!(got[1].form, Form::Round(2.));
        assert!((got[1].flagged[0].1 - 60f64.to_radians()).abs() < 1e-9);

        let old = json!({ "primitives": [
            { "type": "plane" },
            { "type": "box", "center": [0., 0., 1.], "axes": [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]],
              "size": [2., 4., 6.], "bounds": [["support:p", "p1"], ["p2", "extent"], ["p3", "p4"]] }
        ] });
        let got = reported(&old, &Sim::IDENTITY);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].form, Form::Rect { size: [4., 6.], yaw: 0. });
        assert_eq!(got[0].flagged, [(0., FRAC_PI_4)]);
    }
}
