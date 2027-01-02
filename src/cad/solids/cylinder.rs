//! Upright cylinders from partial arcs.
use super::fit2d::*;
use super::shape::{Alternative, Basis, Body, Cylinder, Solid};
use super::util::*;
use super::Context;
use crate::cad::reject::{Reason, Rejected};
use crate::geom::V2;
use std::f64::consts::{PI, TAU};

const MIN_ARC_DEG: f64 = 70.;
const FULL_ARC_DEG: f64 = 300.;

pub enum Verdict {
    Found(Box<Solid>),
    /// Where the hypothesis settled, and why it was dropped.
    Dropped(Circle, Rejected),
    /// The hypothesis dissolved while refining.
    Gone,
}

fn xs(obs: &[Obs]) -> Vec<V2> {
    obs.iter().map(|o| o.x).collect()
}

fn near(obs: &[Obs], c: &Circle, band: f64) -> Vec<V2> {
    obs.iter().map(|o| o.x).filter(|p| c.res(*p).abs() < band).collect()
}

fn spread(obs: &[Obs], c: &Circle, s: f64, s0: f64) -> Option<f64> {
    let band = (5. * s).min(0.4 * c.r);
    let r: Vec<f64> = obs.iter().map(|o| c.res(o.x)).filter(|r| r.abs() < band).collect();
    (r.len() >= 30).then(|| robust_sigma(&r).clamp(0.6 * s0, 2. * s0))
}

macro_rules! need {
    ($e:expr) => {
        match $e {
            Some(v) => v,
            None => return Verdict::Gone,
        }
    };
}

pub fn evaluate(start: Circle, obs: &[Obs], s0: f64, rmax: f64, cx: &Context) -> Verdict {
    let (mut c, mut s) = (start, s0);
    for g in [4., 3., 2.5, 2.5, 2.5] {
        let pts = near(obs, &c, g * s);
        if pts.len() < 30 {
            return Verdict::Gone;
        }
        c = need!(fit_circle(&pts, c, s)).0;
        if c.r < 5. * s0 || c.r > 1.2 * rmax {
            return Verdict::Gone;
        }
        s = need!(spread(obs, &c, s, s0));
    }
    let faces = |o: &Obs, c: &Circle| {
        let f = c.facing(o);
        (if cx.oriented { f } else { f.abs() }) > 0.3
    };
    let mut kept: Vec<Obs> =
        obs.iter().copied().filter(|o| c.res(o.x).abs() < 2.5 * s && faces(o, &c)).collect();
    if kept.len() < cx.min_points {
        return Verdict::Gone;
    }
    let zs: Vec<f64> = kept.iter().map(|o| o.z).collect();
    let (mut z0, mut z1) = main_run(&zs, 4. * cx.cell.max(s), 0.15, 2);
    {
        let mut inside: Vec<f64> = zs.into_iter().filter(|z| (z0..=z1).contains(z)).collect();
        (z0, z1) = (quantile(&mut inside, 0.005), quantile(&mut inside, 0.995));
    }
    let column: Vec<Obs> = obs.iter().copied().filter(|o| o.z >= z0 - s && o.z <= z1 + s).collect();
    kept.retain(|o| o.z >= z0 - s && o.z <= z1 + s);
    let mut run = arc_cover(&xs(&kept), &c);
    let arc = arc_deg(&run);
    let full_run = run.clone();
    let dropped = |code: Reason, why: String, c: &Circle, n: usize, s: f64| {
        Verdict::Dropped(
            *c,
            Rejected {
                kind: "cylinder",
                code,
                reason: format!("r {:.3}, arc {arc:.0} deg: {why}", c.r),
                inliers: n,
                rms: s,
            },
        )
    };
    if arc < MIN_ARC_DEG {
        return dropped(Reason::ShortArc, format!("needs {MIN_ARC_DEG} deg"), &c, kept.len(), s);
    }
    let seed = c;
    let mut mask = [false; ARC_BINS];
    run.iter().for_each(|b| mask[*b] = true);
    if arc < FULL_ARC_DEG {
        // Stereo smears silhouettes outward, so the ends of a partial arc are left out of the fit.
        let cut = if run.len() >= 12 { 1 } else { 0 };
        run = run[cut..run.len() - cut].to_vec();
        mask = [false; ARC_BINS];
        run.iter().for_each(|b| mask[*b] = true);
    }
    let sector: Vec<Obs> = column.iter().copied().filter(|o| mask[arc_bin(&seed, o.x)]).collect();
    for _ in 0..3 {
        let pts = near(&sector, &c, 2.5 * s);
        if pts.len() < 30 {
            return Verdict::Gone;
        }
        c = need!(fit_circle(&pts, c, s)).0;
        s = need!(spread(&sector, &c, s, s0));
    }
    if c.r > 1.2 * rmax {
        return Verdict::Gone;
    }
    kept = sector.iter().copied().filter(|o| c.res(o.x).abs() < 2.5 * s).collect();
    let n = kept.len();
    if n < cx.min_points.min(60) {
        return dropped(Reason::FewInliers, format!("{n} points"), &c, n, s);
    }
    let r = c.r;
    let sagitta = r * (1. - (arc.min(180.).to_radians() / 2.).cos());
    if r < 6. * s || sagitta < 4. * s {
        return dropped(
            Reason::ShallowArc,
            format!("sagitta {sagitta:.3} against thickness {s:.3}"),
            &c,
            n,
            s,
        );
    }
    if z1 - z0 < (0.6 * r).max(8. * s) {
        return dropped(Reason::ShortAxis, format!("height {:.3}", z1 - z0), &c, n, s);
    }

    // Systematic shape error: median residual per angle bin.
    let mut bins: Vec<Vec<f64>> = vec![vec![]; ARC_BINS];
    for o in &sector {
        let e = c.res(o.x);
        if e.abs() < 4. * s {
            bins[arc_bin(&seed, o.x)].push(e);
        }
    }
    let meds: Vec<f64> = bins.iter_mut().filter(|b| b.len() > 3).map(|b| median(b)).collect();
    let bias = rms(meds.iter().copied());
    if meds.len() < 5 || bias > s {
        return dropped(Reason::HighResidual, format!("residual pattern {bias:.4} against {s:.4}"), &c, n, s);
    }

    let zm = median_of(kept.iter().map(|o| o.z));
    let half = |upper: bool| {
        let pts: Vec<V2> = kept.iter().filter(|o| (o.z >= zm) == upper).map(|o| o.x).collect();
        fit_circle(&pts, c, s).map(|f| f.0)
    };
    let (a, b) = (need!(half(false)), need!(half(true)));
    let drift = dist(a.c, b.c);
    if drift > (0.3 * r).max(4. * s) {
        return dropped(Reason::AxisDrift, format!("halves disagree by {drift:.3}"), &c, n, s);
    }

    // Shared support wide enough to expose the corners of a box.
    let width = (5. * s).max(0.45 * r);
    let shared = near(&sector, &c, width);
    let core = column.iter().filter(|o| dist(o.x, c.c) < r - width).count();
    if core as f64 > 0.2 * shared.len() as f64 {
        return dropped(Reason::FilledInterior, format!("{core} points inside"), &c, n, s);
    }
    // Stereo error is correlated over about 20 degrees of arc and one radius of height.
    let slices = (((z1 - z0) / r) as usize).clamp(1, 6);
    let neff = (run.len() as f64 / 2. * slices as f64).max(8.);
    let score = |f: &dyn Fn(V2) -> f64, k: f64| cost(shared.iter().map(|p| f(*p)), s, k, neff, 2. * width);
    let own = score(&|p| c.res(p), 3.);
    let line = need!(fit_line(&shared, None, s));
    let rect = fit_rect(&shared, s);
    let alternatives = vec![
        Alternative { kind: "panel", margin: score(&|p| line.res(p), 2.) - own },
        Alternative { kind: "box", margin: score(&|p| rect.res(p), 5.) - own },
    ];
    if let Some(rival) = alternatives.iter().find(|a| a.margin < 3.) {
        return dropped(
            Reason::OtherShape,
            format!("{} explains it as well (margin {:.1} nats)", rival.kind, rival.margin),
            &c,
            n,
            s,
        );
    }
    let pts = xs(&kept);
    if !turns_steadily(&pts, &c, &run) {
        return dropped(Reason::AbruptTurn, "surface turns at a corner".into(), &c, n, s);
    }

    let (_, eq) = need!(fit_circle(&pts, c, s));
    let cov = need!(eq.inverse());
    let parts = slices.max(3);
    let radii: Vec<f64> = (0..parts)
        .filter_map(|i| {
            let (lo, hi) =
                (z0 + (z1 - z0) * i as f64 / parts as f64, z0 + (z1 - z0) * (i + 1) as f64 / parts as f64);
            let q: Vec<V2> = kept.iter().filter(|o| o.z >= lo && o.z < hi).map(|o| o.x).collect();
            (q.len() > 30).then(|| fit_circle(&q, c, s)).flatten().map(|f| f.0.r)
        })
        .collect();
    let slice_sigma = if radii.len() > 1 {
        let m = mean(radii.iter().copied());
        rms(radii.iter().map(|x| x - m)) / (radii.len() as f64).sqrt()
    } else {
        0.
    };
    let sigma = (s * (cov[8] * n as f64 / neff).sqrt()).max(slice_sigma);
    if sigma > 0.15 * r {
        return dropped(Reason::UncertainFit, format!("radius sigma {sigma:.3}"), &c, n, s);
    }

    let step = TAU / ARC_BINS as f64;
    let cut = if arc < FULL_ARC_DEG && full_run.len() >= 12 { 1. } else { 0. };
    let start = -PI + (run[0] as f64 - cut) * step;
    Verdict::Found(Box::new(Solid {
        body: Body::Cylinder(Cylinder { circle: c, arc: (start, arc.to_radians()), slice_sigma }),
        z0,
        z1,
        seen: (z0, z1),
        base: Basis::Extent,
        top: Basis::Extent,
        s,
        support: kept,
        alternatives,
    }))
}
