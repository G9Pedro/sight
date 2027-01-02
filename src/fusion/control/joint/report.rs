//! Turns a solved graph back into a registration, and says what the adjustment changed.
use super::super::factor::{Factor as Control, Seen as Seen3};
use super::super::fit::{system, Fit, Setup, Spectrum};
use super::super::holdout::Held;
use super::super::math::*;
use super::super::robust::pooled;
use super::super::score::{dot7, Score};
use super::super::{CameraModel, Depth, Mode, Registration, Rejection, Residual, Space, MAX_NORMALIZED_RMS};
use super::build::{best_fit, Built};
use super::check::Solved;
use super::{active, views, Context, Joint, TiedModel};
use crate::geom::{add, mv3, V3};
use crate::graph::{terms_name, Covariance, LensTerm, Outcome, State};

/// What the adjustment did to one lens.
#[derive(Clone, Debug, PartialEq)]
pub struct LensReport {
    pub lens: String,
    pub model: String,
    /// Relative change of the focal length.
    pub focal_change: f64,
    pub focal_sigma: Option<f64>,
    /// Change and sigma of each free term, in the graph's image-referred units.
    pub terms: Vec<(&'static str, f64, f64)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub outcome: Outcome,
    pub tracks: usize,
    pub reproj_px: f64,
    /// Weight of the tracks relative to their stated sigma, from their residuals.
    pub track_scale: f64,
    /// Further factor on track sigma from disagreement between clusters of tracks.
    pub cluster_scale: f64,
    /// RMS distance of the adjusted tracks from the best rigid fit.
    pub bend_m: f64,
    /// RMS error of the camera centres once the error of the whole placement is taken out.
    pub relative_m: Option<f64>,
    pub lenses: Vec<LensReport>,
    /// Offset estimated for each source with a shared sigma.
    pub shared: Vec<(String, V3)>,
    /// RMS held-out miss of the rigid fit and of the joint solve over the items both held out.
    pub held_out: Option<(f64, f64)>,
}

/// Tracks over which placement is judged. Their own noise averages out in the fit.
const PROBES: usize = 1000;

fn variance(cov: &[f64], row: &Row) -> f64 {
    (0..DOF).map(|i| row[i] * dot7(&cov[i * DOF..(i + 1) * DOF], row)).sum::<f64>().max(0.)
}

fn inflation(held: &Held, inside: &[Score], rank: usize) -> f64 {
    let (chi2, rows) = pooled(inside);
    let ms = if !held.squares.is_empty() {
        held.squares.iter().sum::<f64>() / held.squares.len() as f64
    } else if rows > rank {
        chi2 / (rows - rank) as f64
    } else {
        1.
    };
    ms.max(1.).sqrt()
}

/// Placement covariance over the evidence. Directions the control leaves open carry none.
fn placement(cov: &Covariance, probes: &[usize], pivot: &V3, held: &[Row]) -> Option<Vec<f64>> {
    let mut c = cov.placement(probes, pivot)?;
    for d in held {
        let n = dot7(d, d);
        let cd: Row = std::array::from_fn(|i| dot7(&c[i * DOF..(i + 1) * DOF], d) / n);
        let q = dot7(d, &cd) / n;
        for i in 0..DOF {
            for j in 0..DOF {
                c[i * DOF + j] += q * d[i] * d[j] - cd[i] * d[j] - d[i] * cd[j];
            }
        }
    }
    c.iter().all(|v| v.is_finite()).then_some(c)
}

/// How far cameras may be off once the error of the whole placement is taken out.
fn relative(cams: &[Option<Vec<f64>>], s: &State, placement: &[f64], pivot: &V3) -> Option<f64> {
    let each: Vec<f64> = cams
        .iter()
        .zip(&s.cameras)
        .filter_map(|(c, pose)| {
            let c = c.as_ref()?;
            Some(
                (0..3)
                    .map(|k| {
                        let mut axis = [0.; 3];
                        axis[k] = 1.;
                        (c[7 * (k + 3)] - variance(placement, &point_row(&axis, &pose.center, pivot))).max(0.)
                    })
                    .sum::<f64>(),
            )
        })
        .collect();
    let r = (each.iter().sum::<f64>() / each.len().max(1) as f64).sqrt();
    (r > 0. && r.is_finite()).then_some(r)
}

/// Tracks seen at least as often as most, spread over the scene.
fn probes(b: &Built) -> Vec<usize> {
    let count: Vec<usize> = b.graph.tracks()[..b.ties.len()].iter().map(|t| b.graph.seen(t).len()).collect();
    let typical = median(count.iter().map(|&c| c as f64).collect());
    let good: Vec<usize> = (0..count.len()).filter(|&i| count[i] as f64 >= typical).collect();
    spread(&good, PROBES)
}

fn lenses(m: &TiedModel, b: &Built, cov: &Covariance) -> Vec<LensReport> {
    m.lenses
        .iter()
        .zip(&b.group_of)
        .map(|((id, _), &g)| {
            let group = &b.graph.state.groups[g];
            let sigmas = cov.lens(g);
            LensReport {
                lens: id.clone(),
                model: terms_name(&group.free),
                focal_change: group.offset[0].exp_m1(),
                focal_sigma: sigmas.iter().find(|s| s.0 == 0).map(|s| s.1).filter(|s| *s > 0.),
                terms: sigmas.iter().map(|&(k, s)| (LensTerm::ALL[k].name(), group.offset[k], s)).collect(),
            }
        })
        .collect()
}

fn depth(ctx: &Context, b: &Built, used: &[usize], cov: &Covariance) -> Depth {
    let t = &ctx.rigid.transform;
    let seen: Vec<(V3, f64, f64)> = used
        .iter()
        .filter_map(|&k| match &ctx.items[k].factor {
            Control::Point { seen: Seen3::At { dir, range, .. }, .. } => {
                let d = t.direction(dir);
                Some((d, range * t.scale, var_along(&cov.point(b.entries[k].points[0]), &d).max(0.).sqrt()))
            }
            _ => None,
        })
        .collect();
    let sum = seen.iter().fold([0.; 3], |a, s| add(&a, &s.0, 1.));
    let along = direction(&sum).and_then(|d| {
        let (range, sigma) =
            (median(seen.iter().map(|s| s.1).collect()), median(seen.iter().map(|s| s.2).collect()));
        (range > 0. && sigma > 0.).then_some((d, range, sigma))
    });
    Depth { parallax_deg: ctx.rigid.depth.parallax_deg, along }
}

fn compared(rigid: &Registration, now: &[Residual]) -> Option<(f64, f64)> {
    let pairs: Vec<(f64, f64)> = now
        .iter()
        .filter_map(|r| {
            let before = rigid.residuals.iter().find(|o| o.control == r.control)?.held_out?;
            Some((before.residual_m, r.held_out?.residual_m))
        })
        .collect();
    (!pairs.is_empty()).then(|| (rms(pairs.iter().map(|p| p.0)), rms(pairs.iter().map(|p| p.1))))
}

pub(super) fn finish(
    m: &TiedModel,
    ctx: &Context,
    b: Built,
    solved: Solved,
    held: Held,
    cluster: f64,
) -> Result<Joint, String> {
    let Solved { used, dropped, kept, outcome, mut cov, scores } = solved;
    let rigid = ctx.rigid;
    let on = active(&used);
    let s = &b.graph.state;
    let pivot = ctx.frame.pivot;
    let spectrum = Spectrum::new(&system(&ctx.items, &on, &rigid.transform, &ctx.frame).h, ctx.frame.extent);
    let relative_mode = rigid.mode == Mode::Relative;
    let assumed = if relative_mode { spectrum.open() } else { vec![] };

    let inside: Vec<Score> = on.iter().filter_map(|&k| scores[k]).collect();
    let k = inflation(&held, &inside, spectrum.rank());
    cov.inflation = k * k;

    let probes = probes(&b);
    let open = if relative_mode { spectrum.open_directions() } else { vec![] };
    let place = placement(&cov, &probes, &pivot, &open).ok_or("placement has no covariance")?;
    let over = |axis: V3| {
        probes.iter().map(|&p| variance(&place, &point_row(&axis, &s.points[p], &pivot))).sum::<f64>()
            / probes.len() as f64
    };
    let (mut h, mut v) = ((0.5 * (over([1., 0., 0.]) + over([0., 1., 0.]))).sqrt(), over(UP).sqrt());
    let settings = &ctx.control.settings;
    let fallback = settings.placement.sigma_m.unwrap_or(ctx.frame.extent);
    if !assumed.is_empty() {
        if spectrum.leaves_open(0) || spectrum.leaves_open(1) {
            h = h.max(fallback);
        }
        if spectrum.leaves_open(2) {
            v = v.max(fallback);
        }
    }
    let sd = |i: usize| place[i * (DOF + 1)].max(0.).sqrt();
    let rotation = (3..6).filter(|&i| !(relative_mode && spectrum.leaves_open(i))).map(sd).reduce(f64::max);

    let from: Vec<V3> = b.ties.iter().map(|&i| m.ties[i].at).collect();
    let to = &s.points[..b.ties.len()];
    let transform = best_fit(&from, to).unwrap_or(rigid.transform);
    let bend_m = rms(from.iter().zip(to).map(|(a, c)| dist(&transform.apply(a), c)));

    let mut residuals = vec![];
    let mut placed = vec![];
    for &i in &on {
        let item = &ctx.items[i];
        let score = scores[i].ok_or_else(|| format!("{} cannot be scored after adjustment", item.id))?;
        residuals.push(Residual {
            control: item.id.clone(),
            kind: item.kind,
            score,
            held_out: held.scores.get(&i).copied(),
            used: true,
        });
        if matches!(item.factor, Control::Point { seen: Seen3::At { .. }, .. }) {
            placed.push((item.id.clone(), s.points[b.entries[i].points[0]]));
        }
    }
    let mut rejected: Vec<Rejection> =
        rigid.rejected.iter().filter(|r| r.code != "outlier").cloned().collect();
    let mut cautions: Vec<String> =
        rigid.cautions.iter().filter(|c| c.starts_with("registered without")).cloned().collect();
    if !assumed.is_empty() {
        let source = if settings.placement.sigma_m.is_some() {
            "given"
        } else {
            "taken as the extent of the evidence"
        };
        cautions.push(format!(
            "relative placement: {} assumed; placement sigma {fallback:.3} m {source}",
            assumed.join(", ")
        ));
    }
    if !dropped.is_empty() {
        cautions.push(format!("{} control item(s) rejected as outliers", dropped.len()));
    }
    for (i, why) in dropped {
        let item = &ctx.items[i];
        if let Some(score) = scores[i] {
            residuals.push(Residual {
                control: item.id.clone(),
                kind: item.kind,
                score,
                held_out: None,
                used: false,
            });
        }
        rejected.push(Rejection::of(&item.id, item.kind, &item.group, "outlier", why));
    }
    let mut review = relative_mode;
    let mut flag = |text: String| {
        review = true;
        cautions.push(text);
    };
    kept.into_iter().for_each(&mut flag);
    if !outcome.converged {
        flag("the joint solve stopped before converging".into());
    }
    let setup = Setup { frame: ctx.frame, hold: relative_mode };
    if Fit::run(&ctx.items, &on, rigid.transform, &setup).is_ok_and(|f| f.dof == 0) {
        flag("control leaves no redundancy to check the fit".into());
    } else if held.squares.is_empty() {
        flag("no group could be held out to check the fit".into());
    }
    if k > MAX_NORMALIZED_RMS {
        flag(format!("misses are {k:.1} times their stated sigma"));
    }
    if rigid.depth.parallax_deg < settings.min_parallax_deg {
        flag(format!(
            "{:.1} degrees of parallax is below {}: depth and its sigma may be optimistic",
            rigid.depth.parallax_deg, settings.min_parallax_deg
        ));
    }

    let (reproj, reproj_px) = b.graph.reprojection(&[0]);
    let mut adjusted = vec![None; m.ties.len()];
    b.ties.iter().zip(to).for_each(|(&i, x)| adjusted[i] = Some(*x));
    let camera_cov: Vec<Option<Vec<f64>>> = (0..s.cameras.len()).map(|c| cov.camera(c)).collect();
    let summary = Summary {
        outcome,
        tracks: b.ties.len(),
        reproj_px,
        track_scale: b.graph.classes[0].scale / cluster.sqrt(),
        cluster_scale: cluster.sqrt(),
        bend_m,
        relative_m: relative(&camera_cov, s, &place, &pivot),
        lenses: lenses(m, &b, &cov),
        shared: b
            .shared
            .iter()
            .map(|(name, i)| {
                let o = &s.vars[*i].value;
                (name.clone(), [o[0], o[1], o[2]])
            })
            .collect(),
        held_out: compared(rigid, &residuals),
    };
    let registration = Registration {
        mode: rigid.mode,
        transform,
        sigma_h: h.max(1e-6),
        sigma_v: v.max(1e-6),
        scale_sigma: sd(6),
        rotation_sigma: rotation,
        points: on.iter().filter(|&&i| ctx.items[i].kind == ctx.policy.kind).count(),
        inflation: k,
        pivot,
        covariance: assumed.is_empty().then_some(place),
        assumed,
        residuals,
        groups: held.checks,
        rejected,
        ignored: rigid.ignored.clone(),
        depth: depth(ctx, &b, &on, &cov),
        review,
        cautions,
        placed,
    };
    let cameras = CameraModel {
        capture: m.cameras.capture.clone(),
        space: if relative_mode { Space::Metric } else { Space::Site },
        views: views(&m.cameras, s),
        reproj_px,
        up: m.cameras.up.map(|u| mv3(&transform.rot, &u)),
        focus: m.cameras.focus.map(|f| transform.apply(&f)),
    };
    Ok(Joint { rigid: rigid.clone(), registration, cameras, camera_cov, ties: adjusted, reproj, summary })
}
