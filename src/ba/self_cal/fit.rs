//! Problem subsets, bounded fits and held-out prediction shared by self-calibration.
use super::FocalPrior;
use crate::auto_types::camera_center_from_w2c;
use crate::ba::physical_lens::{PhysicalLens, NOMINAL_SIGMA};
use crate::ba::schur::MAX_UNKNOWNS;
use crate::ba::{
    fix_gauge, obs_errors, project_px_lens, refine_track, solve_robust, undistort_aspect, BaCamera, BaLens,
    BaObs, BaOptions, BaProblem, RobustLoss, TrackObservation,
};
use crate::geom::{mv3, Pixel, WorldPoint};
use crate::scheduler::prelude::*;

pub(super) const HUBER: f64 = 0.5;
pub(super) const ONLY_FOCAL: [bool; 7] = [true, false, false, false, false, false, false];
/// Relative focal change below which a fit has settled.
const SETTLED: f64 = 5e-4;
const GRID: [usize; 2] = [8, 6];

pub(super) fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q) as usize]
}

pub(super) fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// Deterministic, well-mixed hash of an index.
pub(super) fn mix(i: usize) -> u64 {
    let mut z = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(super) fn tracks_of(p: &BaProblem) -> Vec<Vec<BaObs>> {
    let mut t = vec![Vec::new(); p.points.len()];
    for o in &p.obs {
        t[o.point].push(*o);
    }
    t
}

pub(super) fn per_camera(p: &BaProblem) -> Vec<usize> {
    let mut n = vec![0; p.cameras.len()];
    for o in &p.obs {
        n[o.cam] += 1;
    }
    n
}

/// The tracks marked in `keep`, with their original indices.
pub(super) fn subset(p: &BaProblem, keep: &[bool]) -> (BaProblem, Vec<usize>) {
    let mut map = vec![usize::MAX; p.points.len()];
    let mut out = BaProblem { cameras: p.cameras.clone(), lenses: p.lenses.clone(), ..Default::default() };
    let mut ids = Vec::new();
    for (i, &k) in keep.iter().enumerate() {
        if k {
            map[i] = out.points.len();
            out.points.push(p.points[i]);
            ids.push(i);
        }
    }
    out.obs = p.obs.iter().filter(|o| keep[o.point]).map(|o| BaObs { point: map[o.point], ..*o }).collect();
    (out, ids)
}

/// An even sample of about `cap` tracks that leaves every camera supported.
pub(super) fn sample(p: &BaProblem, cap: usize) -> BaProblem {
    let n = p.points.len();
    if n <= cap {
        return p.clone();
    }
    let mut keep: Vec<bool> = (0..n).map(|i| (i + 1) * cap / n > i * cap / n).collect();
    let mut support = vec![0usize; p.cameras.len()];
    for o in p.obs.iter().filter(|o| keep[o.point]) {
        support[o.cam] += 1;
    }
    for (i, t) in tracks_of(p).iter().enumerate() {
        if !keep[i] && t.iter().any(|o| support[o.cam] < 60) {
            keep[i] = true;
            for o in t {
                support[o.cam] += 1;
            }
        }
    }
    subset(p, &keep).0
}

/// Keep only the cameras in `cams` and the tracks at least two of them see.
pub(super) fn camera_subset(p: &BaProblem, cams: &[usize]) -> BaProblem {
    let mut map = vec![usize::MAX; p.cameras.len()];
    for (k, &c) in cams.iter().enumerate() {
        map[c] = k;
    }
    let mut q = BaProblem {
        cameras: cams
            .iter()
            .map(|&c| BaCamera { fixed: false, fixed_t: [false; 3], ..p.cameras[c].clone() })
            .collect(),
        lenses: p.lenses.clone(),
        ..Default::default()
    };
    for (t, x) in tracks_of(p).iter().zip(&p.points) {
        let kept: Vec<BaObs> = t.iter().filter(|o| map[o.cam] != usize::MAX).copied().collect();
        if kept.len() < 2 {
            continue;
        }
        let point = q.points.len();
        q.points.push(*x);
        q.obs.extend(kept.iter().map(|o| BaObs { cam: map[o.cam], point, ..*o }));
    }
    fix_gauge(&mut q, 0);
    q
}

/// Thin the cameras evenly until the reduced system can be factored.
/// Thinning keeps the full extent of the capture, which carries the focal evidence.
pub(super) fn factorable(p: BaProblem) -> BaProblem {
    let limit = (MAX_UNKNOWNS - 8 * p.lenses.len().min(100)) / 6;
    let n = p.cameras.len();
    if n <= limit {
        return p;
    }
    let cams: Vec<usize> = (0..limit).map(|i| i * (n - 1) / (limit - 1)).collect();
    camera_subset(&p, &cams)
}

/// Drop observations beyond `gate` and tracks left with fewer than two.
pub(super) fn gate(p: &BaProblem, gate_px: f64) -> BaProblem {
    let errs = obs_errors(p);
    let mut q = p.clone();
    let mut count = vec![0usize; p.points.len()];
    let mut i = 0;
    q.obs.retain(|o| {
        let ok = errs[i] <= gate_px;
        i += 1;
        count[o.point] += usize::from(ok);
        ok
    });
    q.obs.retain(|o| count[o.point] >= 2);
    subset(&q, &count.iter().map(|&c| c >= 2).collect::<Vec<_>>()).0
}

/// Spatial cluster of a track: the image cell of its middle observation.
pub(super) fn cluster_of(ph: &PhysicalLens, px: [f64; 2]) -> usize {
    let cx = ((px[0] / ph.width * GRID[0] as f64) as usize).min(GRID[0] - 1);
    let cy = ((px[1] / ph.height * GRID[1] as f64) as usize).min(GRID[1] - 1);
    cy * GRID[0] + cx
}

pub(super) fn clusters(p: &BaProblem, ph: &PhysicalLens) -> Vec<usize> {
    tracks_of(p).iter().map(|t| t.get(t.len() / 2).map_or(0, |o| cluster_of(ph, o.px))).collect()
}

/// Median and 90th percentile of the triangulation angle of tracks seen by `lens`, in degrees.
pub(super) fn parallax(p: &BaProblem, lens: usize) -> (f64, f64) {
    let c: Vec<[f64; 3]> = p.cameras.iter().map(|c| camera_center_from_w2c(&c.r, &c.t)).collect();
    let mut angles: Vec<f64> = tracks_of(p)
        .iter()
        .zip(&p.points)
        .filter(|(t, _)| t.len() >= 2 && t.iter().any(|o| p.cameras[o.cam].lens == lens))
        .map(|(t, x)| {
            let widest = |from: usize| {
                t.iter()
                    .map(|o| (o.cam, crate::sfm::ray_angle(&c[from], &c[o.cam], x)))
                    .fold((from, 0.0), |a, b| if b.1 > a.1 { b } else { a })
            };
            widest(widest(t[0].cam).0).1.to_degrees()
        })
        .collect();
    (quantile(&mut angles, 0.5), quantile(&mut angles, 0.9))
}

pub(super) fn fit_with(p: &mut BaProblem, iters: usize, loss: RobustLoss) -> f64 {
    let huber_px = loss.scale();
    solve_robust(p, &BaOptions { max_iters: iters, huber_px, rel_tol: 1e-7 }, loss).final_cost
}

pub(super) fn fit(p: &mut BaProblem, iters: usize) -> f64 {
    fit_with(p, iters, RobustLoss::Huber(HUBER))
}

/// Continue until the focal lengths settle. Along a shallow focal valley the
/// cost tolerance alone can stop early.
pub(super) fn settle(p: &mut BaProblem, rounds: usize) {
    for _ in 0..rounds {
        let before: Vec<f64> = p.lenses.iter().map(|l| l.p[0]).collect();
        fit(p, 20);
        if p.lenses.iter().zip(&before).all(|(l, f)| (l.p[0] / f - 1.0).abs() < SETTLED) {
            break;
        }
    }
}

pub(super) fn noise_var(p: &BaProblem) -> f64 {
    let mut e: Vec<f64> = obs_errors(p).into_iter().filter(|e| e.is_finite()).collect();
    (quantile(&mut e, 0.5) / 1.17741).max(0.1).powi(2)
}

/// A bounded lens whose free distortion and centre terms carry nominal priors.
pub(super) fn bounded_lens(
    ph: &PhysicalLens,
    p: [f64; 7],
    free: [bool; 7],
    noise_var: f64,
    prior: Option<FocalPrior>,
) -> BaLens {
    let mut ph = *ph;
    ph.noise_var = noise_var;
    ph.sigma = std::array::from_fn(|k| if k > 0 && free[k] { NOMINAL_SIGMA[k] } else { 0.0 });
    if let Some(prior) = prior {
        ph.prior[0] = ph.clamp_focal(prior.focal_px).ln();
        ph.sigma[0] = prior.sigma_rel;
    }
    let mut l = BaLens::fixed(p);
    l.free = free;
    l.physical = Some(ph);
    l
}

/// Move one lens to another focal length along the dolly-zoom valley.
pub(super) fn refocus(p: &mut BaProblem, lens: usize, f: f64) {
    let ratio = f / p.lenses[lens].p[0];
    let mut depth = vec![Vec::new(); p.cameras.len()];
    for o in &p.obs {
        let c = &p.cameras[o.cam];
        depth[o.cam].push(mv3(&c.r, &p.points[o.point])[2] + c.t[2]);
    }
    for (c, d) in p.cameras.iter_mut().zip(&mut depth) {
        if c.lens == lens {
            c.t[2] += (ratio - 1.0) * quantile(d, 0.5);
        }
    }
    let l = &mut p.lenses[lens];
    l.p = match l.physical {
        Some(ph) => {
            let mut q = ph.encode(&l.p);
            q[0] = f.ln();
            ph.decode(&q)
        }
        None => {
            let mut raw = l.p;
            raw[0] = f;
            raw
        }
    };
    retriangulate(p);
}

pub(super) fn retriangulate(p: &mut BaProblem) {
    let tracks = tracks_of(p);
    let (cams, lenses, points) = (&p.cameras, &p.lenses, &p.points);
    p.points = (0..points.len())
        .into_par_iter()
        .map(|i| {
            let rays: Vec<_> =
                tracks[i].iter().map(|o| (&cams[o.cam], &lenses[cams[o.cam].lens], o.px)).collect();
            triangulate(&rays).unwrap_or(points[i])
        })
        .collect();
}

pub(super) type Ray<'a> = (&'a BaCamera, &'a BaLens, [f64; 2]);

pub(super) fn triangulate(rays: &[Ray<'_>]) -> Option<[f64; 3]> {
    let dlt: Vec<_> =
        rays.iter().map(|(c, l, px)| (c.r, c.t, undistort_aspect(&l.p, l.aspect, *px))).collect();
    let seed = crate::sfm::triangulate(&dlt).filter(|x| x.iter().all(|v| v.is_finite()))?;
    let obs: Vec<_> = rays.iter().map(|(c, l, px)| TrackObservation::new(c, l, Pixel(*px))).collect();
    refine_track(&obs, WorldPoint(seed), 15).map(|x| x.0)
}

pub(super) fn pixel_error((c, l, px): Ray<'_>, x: &[f64; 3]) -> f64 {
    project_px_lens(&c.r, &c.t, l, x).map_or(f64::INFINITY, |q| (q[0] - px[0]).hypot(q[1] - px[1]))
}

/// Huber cost of an error capped at `cap`.
pub(super) fn capped_cost(e: f64, huber: f64, cap: f64) -> f64 {
    let e = if e.is_nan() { cap } else { e.min(cap) };
    RobustLoss::Huber(huber).rho(e * e)
}

/// Mean paired improvement of `after` over `before` and its standard error.
pub(super) fn paired_gain(before: &[f64], after: &[f64], design: f64) -> (f64, f64) {
    let n = before.len().max(2) as f64;
    let d: Vec<f64> = before.iter().zip(after).map(|(a, b)| a - b).collect();
    let m = d.iter().sum::<f64>() / n;
    let var = d.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0);
    (m, design * (var / n).sqrt())
}

/// Standard error of the mean paired improvement with tracks grouped by cluster.
pub(super) fn clustered_gain(before: &[f64], after: &[f64], cluster: &[usize]) -> (f64, f64) {
    let (m, se) = paired_gain(before, after, 1.0);
    let groups = cluster.iter().copied().max().map_or(0, |g| g + 1);
    let mut sums = vec![0.0; groups];
    let mut used = vec![false; groups];
    for ((a, b), &g) in before.iter().zip(after).zip(cluster) {
        sums[g] += a - b - m;
        used[g] = true;
    }
    let k = used.iter().filter(|&&u| u).count().max(2) as f64;
    let n = before.len().max(1) as f64;
    let clustered = (sums.iter().map(|s| s * s).sum::<f64>() * k / (k - 1.0)).sqrt() / n;
    (m, clustered.max(se))
}
