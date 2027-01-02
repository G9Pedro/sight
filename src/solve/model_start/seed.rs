//! Assemble a solver start from a model.
use super::align::{self, Similarity, IDENTITY};
use super::triangulate::{triangulate, Ray};
use super::up::{self, Sight};
use super::views::{valid_pose, ModelView};
use crate::auto::export::ModelDocument;
use crate::auto_types::qxyzw_to_rot_c2w;
use crate::geom::*;
use crate::orient;
use crate::problem::{Compiled, Start};
use crate::solve::initialize::pnp;

/// A pick this many sigmas off the others is left out of triangulation.
const STRAY_SIGMAS: f64 = 10.0;
/// Largest reprojection error, in sigmas, of a resected view.
const RESECT_SIGMAS: f64 = 10.0;
/// Median miss, in sigmas, of picks from the points the model's cameras give.
/// Optimizing from cameras this far off is slow and rarely recovers.
const MISFIT_SIGMAS: f64 = 30.0;

pub(super) struct Seed {
    pub start: Start,
    pub resected: Vec<String>,
}

type Outcome<T> = Result<T, String>;

fn rays_of(c: &Compiled) -> Vec<Vec<(usize, V2)>> {
    let mut out = vec![vec![]; c.n()];
    for (v, seen) in c.seen.iter().enumerate() {
        for (&r, &q) in seen {
            out[r].push((v, q));
        }
    }
    out
}

fn stray_angle(c: &Compiled, f: f64) -> f64 {
    STRAY_SIGMAS * c.click.max(0.5) / f
}

fn prior_up(doc: &ModelDocument, views: &[Option<ModelView>]) -> V3 {
    if let Some(u) = doc.up.filter(|u| norm(u).is_finite() && norm(u) > 0.0) {
        return unit(&u);
    }
    let poses: Vec<orient::View> = doc
        .cameras
        .iter()
        .filter(|k| valid_pose(k))
        .map(|k| orient::View { r_w2c: tr3(&qxyzw_to_rot_c2w(&k.quat)), center: k.center })
        .collect();
    let points: Vec<V3> =
        doc.tracks.iter().map(|t| t.at).filter(|p| p.iter().all(|v| v.is_finite())).collect();
    if let Some(frame) = orient::estimate(&poses, &points) {
        return frame.up;
    }
    let sum = views.iter().flatten().fold([0.0; 3], |s, v| add(&s, &row(&v.r, 1), -1.0));
    if norm(&sum) > 1e-9 {
        unit(&sum)
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn moved(x: &[Option<V3>], sim: &Similarity) -> Vec<Option<V3>> {
    x.iter().map(|p| p.map(|p| sim.apply(&p))).collect()
}

/// Similarity from the model frame to an upright metric frame.
fn to_world(
    c: &Compiled,
    doc: &ModelDocument,
    views: &[Option<ModelView>],
    cams: &[Option<Camera>],
    x: &[Option<V3>],
) -> Outcome<Similarity> {
    let sight = Sight {
        poses: views.iter().map(|v| v.as_ref().map(|v| v.r)).collect(),
        ray: &|v, q| views[v].as_ref().map_or([0.0, 0.0, 1.0], |m| m.ray(q)),
    };
    let surveyed = align::full(c, x);
    let prior = surveyed.map_or_else(|| prior_up(doc, views), |s| row(&s.r, 2));
    let zenith = up::estimate(c, x, &sight, prior);
    let right = views.iter().flatten().next().map_or([1.0, 0.0, 0.0], |v| row(&v.r, 0));
    let mid = align::centroid(x).ok_or("no point is seen by two of the model's cameras")?;
    let r = up::upright(&zenith, &right);
    let level = Similarity { scale: 1.0, r, t: mv3(&r, &mid).map(|v| -v) };
    let flat = moved(x, &level);

    let dims = align::dimension_scale(c, x, cams);
    let scale = dims
        .or_else(|| align::plan(c, &flat, None).map(|s| s.scale))
        .or_else(|| align::height_scale(c, &flat))
        .or_else(|| rough_scale(c, &flat))
        .or_else(|| align::range_scale(c, x, cams))
        .ok_or("no scale anchor joins two points seen by two of the model's cameras")?;
    let mut sim = level.then(&Similarity { scale, r: IDENTITY, t: [0.0; 3] });

    let metric = moved(x, &sim);
    let ground = metric[c.datum_ref].map_or_else(|| lowest(&metric), |p| p[2]);
    let mut shift = Similarity { scale: 1.0, r: IDENTITY, t: [0.0, 0.0, -ground] };
    if let Some(p) = align::plan(c, &metric, Some(1.0)) {
        shift.r = p.r;
        shift.t = [p.t[0], p.t[1], -ground];
    }
    let lifts: Vec<f64> = c.controls.iter().filter_map(|k| Some(k.z? - metric[k.r]?[2])).collect();
    if let Some(lift) = align::median(lifts) {
        shift.t[2] = lift;
    }
    sim = sim.then(&shift);
    Ok(if c.controls.is_empty() { sim } else { align::refine(c, x, sim) })
}

fn lowest(x: &[Option<V3>]) -> f64 {
    x.iter().flatten().map(|p| p[2]).fold(f64::INFINITY, f64::min)
}

/// Scale for anchors the initializer resolves later from single-view points.
fn rough_scale(c: &Compiled, x: &[Option<V3>]) -> Option<f64> {
    let known = c
        .bars
        .first()
        .map(|b| b.l)
        .or_else(|| c.rects.first().map(|r| r.w))
        .or_else(|| c.circles.iter().find_map(|k| k.diameter))
        .or_else(|| c.cylinders.iter().find_map(|k| k.diameter))
        .or_else(|| c.bays.iter().find_map(|b| b.pitch))?;
    let mid = align::centroid(x)?;
    let span = 2.0 * x.iter().flatten().map(|p| norm(&sub(p, &mid))).fold(0.0, f64::max);
    (span > 0.0).then_some(known / span)
}

/// Place views the model lacks from points the others fixed.
fn resect(
    c: &Compiled,
    cams: &mut [Option<Camera>],
    x: &mut [Option<V3>],
    seen: &[Vec<(usize, V2)>],
) -> Outcome<Vec<String>> {
    let mut left: Vec<usize> = (0..c.nv()).filter(|&v| cams[v].is_none()).collect();
    let mut done = vec![];
    let support = |v: usize, x: &[Option<V3>]| c.seen[v].keys().filter(|&&r| x[r].is_some()).count();
    while !left.is_empty() {
        left.sort_by_key(|&v| support(v, x));
        let Some(v) = left.pop() else { break };
        let (world, image): (Vec<V3>, Vec<V2>) =
            c.seen[v].iter().filter_map(|(&r, &q)| Some((x[r]?, q))).unzip();
        let name = &c.views[v];
        if world.len() < 4 {
            return Err(format!(
                "view \"{name}\" has no camera in the model and shares under 4 points with views that do"
            ));
        }
        let [w, h] = c.sizes[v];
        let fov = c.specs[v].firm_fov().or_else(|| shared_fov(c, cams, v));
        let (rms, mut cam) = *pnp(&world, &image, w, h, fov)
            .first()
            .ok_or_else(|| format!("view \"{name}\" has no camera in the model and none fits its picks"))?;
        if rms > RESECT_SIGMAS * c.click.max(0.5) {
            return Err(format!(
                "view \"{name}\" has no camera in the model and its picks miss by {rms:.1} px"
            ));
        }
        cam.k1 = c.k1_fixed[v];
        cams[v] = Some(cam);
        done.push(name.clone());
        for &r in c.seen[v].keys() {
            if x[r].is_none() {
                let rays: Vec<Ray> = seen[r]
                    .iter()
                    .filter_map(|(u, q)| cams[*u].map(|k| Ray { o: k.center(), d: k.ray(q) }))
                    .collect();
                x[r] = triangulate(&rays, stray_angle(c, cam.f));
            }
        }
    }
    Ok(done)
}

fn shared_fov(c: &Compiled, cams: &[Option<Camera>], v: usize) -> Option<f64> {
    c.same_lens.iter().find_map(|&(a, b, _)| {
        let other = if a == v {
            b
        } else if b == v {
            a
        } else {
            return None;
        };
        Some(cams[other]?.hfov_deg(c.sizes[other][0]))
    })
}

/// Fit horizontal circles to where their rims meet the ground plane.
fn seat_circles(c: &Compiled, start: &mut Start, cams: &[Camera]) {
    for (i, ci) in c.circles.iter().enumerate() {
        if let Some(d) = ci.diameter {
            start.radii[i] = d / 2.0;
        }
        if ci.vertical {
            continue;
        }
        let z = start.x[ci.r][2];
        let mut hits = vec![];
        for rim in &ci.rims {
            let (o, cam) = (cams[rim.v].center(), &cams[rim.v]);
            for q in &rim.pts {
                let d = cam.ray(q);
                let t = (z - o[2]) / d[2];
                if d[2].abs() > 1e-6 && t > 0.0 {
                    hits.push(add(&o, &d, t));
                }
            }
        }
        if hits.len() < 3 {
            continue;
        }
        let m = hits.iter().fold([0.0; 3], |s, h| add(&s, h, 1.0 / hits.len() as f64));
        let rad = hits.iter().map(|h| (h[0] - m[0]).hypot(h[1] - m[1])).sum::<f64>() / hits.len() as f64;
        if rad.is_finite() && rad > 0.0 {
            start.x[ci.r] = [m[0], m[1], z];
            if ci.diameter.is_none() {
                start.radii[i] = rad;
            }
        }
    }
}

/// Move points placed behind their camera back in front of it.
fn keep_in_front(c: &Compiled, start: &mut Start, cams: &[Camera], seen: &[Vec<(usize, V2)>]) {
    for (r, obs) in seen.iter().enumerate() {
        let Some(&(v, q)) = obs.first() else { continue };
        if obs.iter().all(|&(u, _)| cams[u].project_ideal(&start.x[r]).1 > 1e-3) {
            continue;
        }
        let depths = c.seen[v].keys().map(|&k| cams[v].project_ideal(&start.x[k]).1).filter(|d| *d > 1e-3);
        let depth = align::median(depths.collect()).unwrap_or(10.0);
        let d = cams[v].ray(&q);
        start.x[r] = add(&cams[v].center(), &d, depth / dot(&d, &cams[v].forward()).max(0.1));
    }
}

pub(super) fn build(c: &Compiled, doc: &ModelDocument, views: &[Option<ModelView>]) -> Outcome<Seed> {
    let seen = rays_of(c);
    let mut cams: Vec<Option<Camera>> =
        views.iter().enumerate().map(|(v, m)| m.as_ref().map(|m| m.camera(c, v))).collect();
    let focal = cams.iter().flatten().map(|k| k.f).next().ok_or("no view has a camera in the model")?;
    let mut misses = vec![];
    let x: Vec<Option<V3>> = seen
        .iter()
        .map(|obs| {
            let rays: Vec<Ray> = obs
                .iter()
                .filter_map(|(v, q)| views[*v].as_ref().map(|m| Ray { o: m.center, d: m.ray(q) }))
                .collect();
            let at = triangulate(&rays, stray_angle(c, focal))?;
            misses.extend(rays.iter().map(|r| r.miss(&at) * focal));
            Some(at)
        })
        .collect();
    if let Some(miss) = align::median(misses).filter(|m| *m > MISFIT_SIGMAS * c.click.max(0.5)) {
        return Err(format!("the model's cameras disagree with the picks by a median {miss:.0} px"));
    }
    if x.iter().flatten().count() < 2 {
        return Err("fewer than two points are seen by two of the model's cameras".into());
    }
    let sim = to_world(c, doc, views, &cams, &x)?;
    let mut x = moved(&x, &sim);
    for cam in cams.iter_mut().flatten() {
        *cam = sim.camera(cam);
    }
    let resected = resect(c, &mut cams, &mut x, &seen)?;
    let cams: Vec<Camera> = cams.into_iter().flatten().collect();

    let anchored = c.controls.iter().any(|k| x[k.r].is_some());
    let mut start = c.initialize_known(&cams, x, anchored).map_err(|e| e.to_string())?;
    let placed = start.cams.take().ok_or("the start has no cameras")?;
    keep_in_front(c, &mut start, &placed, &seen);
    seat_circles(c, &mut start, &placed);
    if start.x.iter().flatten().any(|v| !v.is_finite()) {
        return Err("the model's cameras give no finite start".into());
    }
    start.cams = Some(placed);
    Ok(Seed { start, resected })
}
