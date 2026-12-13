//! Geometry scoring for `sight bench`: similarity alignment (Umeyama / Horn), nearest-neighbour
//! search, trimmed ICP and the accuracy / completeness numbers built on them.

use super::render::{GtSample, Region, Scene};
use crate::geom::{mul3, mv3, tr3, M3, V3};
use rayon::prelude::*;
use serde_json::{json, Map, Value};

/// x -> s R x + t.
#[derive(Clone, Copy, Debug)]
pub struct Sim {
    pub s: f64,
    pub r: M3,
    pub t: V3,
}

impl Sim {
    pub const IDENTITY: Sim = Sim { s: 1.0, r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], t: [0.0; 3] };
    pub fn apply(&self, p: &V3) -> V3 {
        let q = mv3(&self.r, p);
        [self.s * q[0] + self.t[0], self.s * q[1] + self.t[1], self.s * q[2] + self.t[2]]
    }
    pub fn apply32(&self, p: &[f32; 3]) -> [f32; 3] {
        let q = self.apply(&[p[0] as f64, p[1] as f64, p[2] as f64]);
        [q[0] as f32, q[1] as f32, q[2] as f32]
    }
    /// The transform that applies `self` first and `after` second.
    pub fn then(&self, after: &Sim) -> Sim {
        Sim { s: after.s * self.s, r: mul3(&after.r, &self.r), t: after.apply(&self.t) }
    }
}

/// Least-squares similarity taking `src` onto `dst` (Umeyama's problem, solved with Horn's
/// quaternion method, so the rotation is always proper). None when the points do not fix it.
pub fn umeyama(src: &[V3], dst: &[V3]) -> Option<Sim> {
    let n = src.len().min(dst.len());
    if n < 3 {
        return None;
    }
    let mean = |v: &[V3]| -> V3 { std::array::from_fn(|k| v[..n].iter().map(|p| p[k]).sum::<f64>() / n as f64) };
    let (ms, md) = (mean(src), mean(dst));
    let mut m = [[0.0f64; 3]; 3];
    let mut var = 0.0;
    for i in 0..n {
        let a: V3 = std::array::from_fn(|k| src[i][k] - ms[k]);
        let b: V3 = std::array::from_fn(|k| dst[i][k] - md[k]);
        var += a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] += a[r] * b[c];
            }
        }
    }
    if !(var > 0.0) || !var.is_finite() {
        return None;
    }
    let (sxx, sxy, sxz, syx, syy, syz, szx, szy, szz) = (m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]);
    let nm = vec![
        vec![sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        vec![syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        vec![szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        vec![sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let (vals, vecs) = crate::linalg::sym_eig(&nm);
    if vals.len() == 4 && !(vals[3] - vals[2] > 1e-12 * vals[3].abs().max(1e-300)) {
        return None;
    }
    let q = &vecs[3];
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let r: M3 = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ];
    let mut cov = 0.0;
    for i in 0..n {
        let a: V3 = std::array::from_fn(|k| src[i][k] - ms[k]);
        let ra = mv3(&r, &a);
        cov += (0..3).map(|k| ra[k] * (dst[i][k] - md[k])).sum::<f64>();
    }
    let s = cov / var;
    if !(s > 0.0) || !s.is_finite() {
        return None;
    }
    let rm = mv3(&r, &ms);
    Some(Sim { s, r, t: [md[0] - s * rm[0], md[1] - s * rm[1], md[2] - s * rm[2]] })
}

/// A static k-d tree over 3D points for exact nearest-neighbour queries.
pub struct KdTree {
    pts: Vec<([f32; 3], u32)>,
    axis: Vec<u8>,
}

const LEAF: usize = 12;

fn kd_build(pts: &mut [([f32; 3], u32)], axis: &mut [u8]) {
    if pts.len() <= LEAF {
        return;
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for (p, _) in pts.iter() {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let ax = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap_or(0);
    let mid = pts.len() / 2;
    pts.select_nth_unstable_by(mid, |a, b| a.0[ax].total_cmp(&b.0[ax]));
    axis[mid] = ax as u8;
    let (pl, pr) = pts.split_at_mut(mid);
    let (al, ar) = axis.split_at_mut(mid);
    if pl.len() > 20_000 {
        rayon::join(|| kd_build(pl, al), || kd_build(&mut pr[1..], &mut ar[1..]));
    } else {
        kd_build(pl, al);
        kd_build(&mut pr[1..], &mut ar[1..]);
    }
}

impl KdTree {
    /// Points that are not finite are left out; ids are positions in the list given.
    pub fn new(pts: &[[f32; 3]]) -> KdTree {
        let mut pts: Vec<([f32; 3], u32)> = pts.iter().enumerate().filter(|(_, p)| p.iter().all(|v| v.is_finite())).map(|(i, p)| (*p, i as u32)).collect();
        let mut axis = vec![0u8; pts.len()];
        kd_build(&mut pts, &mut axis);
        KdTree { pts, axis }
    }
    pub fn len(&self) -> usize {
        self.pts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pts.is_empty()
    }
    fn search(&self, q: &[f32; 3], lo: usize, hi: usize, best: &mut (f32, usize)) {
        let d2 = |p: &[f32; 3]| (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
        if hi - lo <= LEAF {
            for i in lo..hi {
                let d = d2(&self.pts[i].0);
                if d < best.0 {
                    *best = (d, i);
                }
            }
            return;
        }
        let mid = lo + (hi - lo) / 2;
        let d = d2(&self.pts[mid].0);
        if d < best.0 {
            *best = (d, mid);
        }
        let ax = self.axis[mid] as usize;
        let delta = q[ax] - self.pts[mid].0[ax];
        let (near, far) = if delta < 0.0 { ((lo, mid), (mid + 1, hi)) } else { ((mid + 1, hi), (lo, mid)) };
        self.search(q, near.0, near.1, best);
        if delta * delta < best.0 {
            self.search(q, far.0, far.1, best);
        }
    }
    /// Distance to the nearest point, that point and its id; None for an empty tree.
    pub fn nearest(&self, q: &[f32; 3]) -> Option<(f64, [f32; 3], usize)> {
        if self.pts.is_empty() || !q.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut best = (f32::INFINITY, 0);
        self.search(q, 0, self.pts.len(), &mut best);
        Some(((best.0 as f64).sqrt(), self.pts[best.1].0, self.pts[best.1].1 as usize))
    }
    pub fn distances(&self, queries: &[[f32; 3]]) -> Vec<f64> {
        queries.par_iter().map(|q| self.nearest(q).map_or(f64::INFINITY, |r| r.0)).collect()
    }
}

/// Mean, median and 90th percentile of a list (NaN when it is empty).
pub fn spread_stats(v: &[f64]) -> [f64; 3] {
    if v.is_empty() {
        return [f64::NAN; 3];
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    [s.iter().sum::<f64>() / s.len() as f64, quantile_sorted(&s, 0.5), quantile_sorted(&s, 0.9)]
}

pub fn quantile_sorted(s: &[f64], q: f64) -> f64 {
    if s.is_empty() {
        return f64::NAN;
    }
    let x = q.clamp(0.0, 1.0) * (s.len() - 1) as f64;
    let (i, f) = (x.floor() as usize, x - x.floor());
    s[i] + (s[(i + 1).min(s.len() - 1)] - s[i]) * f
}

/// An even subset of at most `n` items.
pub fn thin<T: Copy>(v: &[T], n: usize) -> Vec<T> {
    if v.len() <= n {
        return v.to_vec();
    }
    (0..n).map(|i| v[i * v.len() / n]).collect()
}

/// Trimmed point-to-point ICP: refines `init` so `src` lands on the cloud in `dst`. Each round
/// pairs every point with its nearest neighbour, keeps the closest `keep` share and re-solves the
/// similarity. Returns the refined transform.
pub fn icp(src: &[[f32; 3]], dst: &KdTree, init: Sim, keep: f64, rounds: usize) -> Sim {
    let mut sim = init;
    let src = thin(src, 40_000);
    if src.len() < 10 || dst.is_empty() {
        return sim;
    }
    for _ in 0..rounds {
        let mut pairs: Vec<(f64, V3, V3)> = src
            .par_iter()
            .filter_map(|p| {
                let q = sim.apply32(p);
                let (d, hit, _) = dst.nearest(&q)?;
                Some((d, [q[0] as f64, q[1] as f64, q[2] as f64], [hit[0] as f64, hit[1] as f64, hit[2] as f64]))
            })
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        pairs.truncate(((pairs.len() as f64 * keep) as usize).max(10));
        let (a, b): (Vec<V3>, Vec<V3>) = pairs.iter().map(|p| (p.1, p.2)).unzip();
        let Some(step) = umeyama(&a, &b) else { break };
        sim = sim.then(&step);
        let turn = ((step.r[0] + step.r[4] + step.r[8] - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
        if (step.s - 1.0).abs() < 1e-7 && turn < 1e-7 {
            break;
        }
    }
    sim
}

pub fn rotation_angle_deg(a: &M3, b: &M3) -> f64 {
    let d = mul3(a, &tr3(b));
    ((d[0] + d[4] + d[8] - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees()
}

/// A camera with a pose: the engine's estimate, or the reference it is compared with.
#[derive(Clone, Debug)]
pub struct PosedCam {
    pub id: String,
    pub center: V3,
    pub r_c2w: Option<M3>,
}

/// Anything that can say how far a point is from the true surface, in metres.
pub trait Surface: Sync {
    fn distance(&self, p: &V3) -> f64;
}

impl Surface for Scene {
    fn distance(&self, p: &V3) -> f64 {
        Scene::distance(self, p)
    }
}

/// A laser scan: the distance to its nearest point.
impl Surface for KdTree {
    fn distance(&self, p: &V3) -> f64 {
        self.nearest(&[p[0] as f32, p[1] as f32, p[2] as f32]).map_or(f64::INFINITY, |r| r.0)
    }
}

pub const INCH_MM: f64 = 25.4;
/// Completeness thresholds in millimetres; the third is one inch.
pub const MM_THRESHOLDS: [f64; 4] = [5.0, 10.0, 25.4, 50.0];

/// Ground truth, in metres, and how to score against it.
pub struct Truth<'a> {
    pub surface: &'a dyn Surface,
    /// Points on the true surface that the photos see: what completeness is counted over.
    pub samples: &'a [[f32; 3]],
    /// The kind of surface each sample is on, when known.
    pub regions: Option<&'a [Region]>,
    pub cams: &'a [PosedCam],
    /// One pixel's footprint on the subject at the scene's native resolution, in metres.
    pub px_m: f64,
    /// Extra thresholds in those pixels (the second one gets the per-region breakdown).
    pub thresholds_px: &'a [f64],
    /// Points farther than this from the surface are outliers.
    pub outlier_m: f64,
    /// Whether a point away from the surface lies where the ground truth could have seen a
    /// surface. Points that are neither near the surface nor in observed space are not scored.
    pub observed: Option<&'a (dyn Fn(&V3) -> bool + Sync)>,
}

/// The samples and cameras of a synthetic scene in the shape `Truth` wants.
pub struct SceneTruth {
    pub pts: Vec<[f32; 3]>,
    pub regions: Vec<Region>,
    pub cams: Vec<PosedCam>,
}

impl SceneTruth {
    pub fn new(scene: &Scene, samples: &[GtSample]) -> SceneTruth {
        SceneTruth {
            pts: samples.iter().map(|s| s.p).collect(),
            regions: samples.iter().map(|s| s.region).collect(),
            cams: scene.cams.iter().map(|c| PosedCam { id: c.id.clone(), center: c.center, r_c2w: Some(tr3(&c.r_w2c)) }).collect(),
        }
    }
    pub fn truth<'a>(&'a self, scene: &'a Scene, px_m: f64, thresholds_px: &'a [f64]) -> Truth<'a> {
        Truth { surface: scene, samples: &self.pts, regions: Some(&self.regions), cams: &self.cams, px_m, thresholds_px, outlier_m: 20.0 * px_m, observed: None }
    }
}

fn put(m: &mut Map<String, Value>, k: &str, v: f64) {
    m.insert(k.into(), if v.is_finite() { json!(v) } else { Value::Null });
}

fn path_radius(cams: &[PosedCam]) -> f64 {
    let n = cams.len().max(1) as f64;
    let m: V3 = std::array::from_fn(|k| cams.iter().map(|c| c.center[k]).sum::<f64>() / n);
    (cams.iter().map(|c| (0..3).map(|k| (c.center[k] - m[k]).powi(2)).sum::<f64>()).sum::<f64>() / n).sqrt()
}

/// Camera errors after aligning the estimated centres to the reference ones with a similarity
/// (the engine's frame and scale are arbitrary). Also returns that alignment.
pub fn score_cameras(truth: &Truth, cams: &[PosedCam], out: &mut Map<String, Value>) -> Option<Sim> {
    let pairs: Vec<(&PosedCam, &PosedCam)> = cams.iter().filter_map(|e| truth.cams.iter().find(|g| g.id == e.id).map(|g| (e, g))).collect();
    put(out, "viewsRegistered", pairs.len() as f64);
    put(out, "viewsRegisteredShare", pairs.len() as f64 / truth.cams.len().max(1) as f64);
    let src: Vec<V3> = pairs.iter().map(|p| p.0.center).collect();
    let dst: Vec<V3> = pairs.iter().map(|p| p.1.center).collect();
    let sim = umeyama(&src, &dst)?;
    let pos: Vec<f64> = pairs.iter().map(|(e, g)| crate::geom::norm(&crate::geom::sub(&sim.apply(&e.center), &g.center))).collect();
    let [mean, med, _] = spread_stats(&pos);
    let max = pos.iter().cloned().fold(0.0, f64::max);
    let radius = path_radius(truth.cams);
    put(out, "camPosMeanMm", 1000.0 * mean);
    put(out, "camPosMedianMm", 1000.0 * med);
    put(out, "camPosMaxMm", 1000.0 * max);
    put(out, "camPosMeanPermille", 1000.0 * mean / radius);
    put(out, "camPosMaxPermille", 1000.0 * max / radius);
    put(out, "camPosMeanPx", mean / truth.px_m);
    let rot: Vec<f64> = pairs.iter().filter_map(|(e, g)| Some(rotation_angle_deg(&mul3(&sim.r, &e.r_c2w?), &g.r_c2w?))).collect();
    let [rmean, rmed, _] = spread_stats(&rot);
    put(out, "camRotMeanDeg", rmean);
    put(out, "camRotMedianDeg", rmed);
    put(out, "camRotMaxDeg", rot.iter().cloned().fold(f64::NAN, f64::max));
    put(out, "alignScale", sim.s);
    Some(sim)
}

fn share(v: &[f64], below: f64) -> f64 {
    if v.is_empty() { f64::NAN } else { v.iter().filter(|d| **d <= below).count() as f64 / v.len() as f64 }
}

fn fscore(precision: f64, recall: f64) -> f64 {
    if precision + recall > 0.0 { 2.0 * precision * recall / (precision + recall) } else { precision + recall }
}

fn mm_key(t: f64) -> String {
    format!("{t}mm")
}

/// Scores a cloud that is already in the truth's frame. `pre` prefixes the keys; with `full`
/// the pixel-unit and per-region numbers are written too. Returns each point's distance to the
/// surface in metres (infinite for points that are not scored).
fn cloud_core(truth: &Truth, cloud: &[[f32; 3]], sample_tree: &KdTree, pre: &str, full: bool, out: &mut Map<String, Value>) -> Vec<f64> {
    let raw: Vec<f64> = cloud
        .par_iter()
        .map(|p| {
            let q = [p[0] as f64, p[1] as f64, p[2] as f64];
            let d = truth.surface.distance(&q);
            match truth.observed {
                Some(seen) if !(d <= truth.outlier_m) && !seen(&q) => f64::INFINITY,
                _ => d,
            }
        })
        .collect();
    let dist: Vec<f64> = raw.iter().cloned().filter(|d| d.is_finite()).collect();
    let mm: Vec<f64> = dist.iter().map(|d| 1000.0 * d).collect();
    let mut sorted = mm.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    put(out, &format!("{pre}accMeanMm"), spread_stats(&mm)[0]);
    put(out, &format!("{pre}accMedianMm"), quantile_sorted(&sorted, 0.5));
    put(out, &format!("{pre}accP90Mm"), quantile_sorted(&sorted, 0.9));
    put(out, &format!("{pre}accP95Mm"), quantile_sorted(&sorted, 0.95));
    put(out, &format!("{pre}within25.4mm"), share(&mm, INCH_MM));
    put(out, &format!("{pre}within12.7mm"), share(&mm, 0.5 * INCH_MM));
    let tree = KdTree::new(cloud);
    let near: Vec<f64> = tree.distances(truth.samples);
    for t in MM_THRESHOLDS {
        put(out, &format!("{pre}completeness@{}", mm_key(t)), share(&near, t / 1000.0));
    }
    put(out, &format!("{pre}fscore@25.4mm"), fscore(share(&mm, INCH_MM), share(&near, INCH_MM / 1000.0)));
    if !full {
        return raw;
    }
    put(out, "points", cloud.len() as f64);
    put(out, "pointsScored", dist.len() as f64);
    put(out, "pointsUnobserved", (cloud.len() - dist.len()) as f64);
    put(out, "truthSamples", truth.samples.len() as f64);
    put(out, "outlierRate", if dist.is_empty() { f64::NAN } else { 1.0 - share(&dist, truth.outlier_m) });
    put(out, "outlierThresholdMm", 1000.0 * truth.outlier_m);
    let px = truth.px_m;
    put(out, "accMeanPx", spread_stats(&mm)[0] / (1000.0 * px));
    put(out, "accMedianPx", quantile_sorted(&sorted, 0.5) / (1000.0 * px));
    put(out, "accP90Px", quantile_sorted(&sorted, 0.9) / (1000.0 * px));
    put(out, "accMedianPermille", quantile_sorted(&sorted, 0.5) / path_radius(truth.cams));
    for t in truth.thresholds_px {
        let (precision, recall) = (share(&dist, t * px), share(&near, t * px));
        put(out, &format!("precision@{t}px"), precision);
        put(out, &format!("completeness@{t}px"), recall);
        put(out, &format!("fscore@{t}px"), fscore(precision, recall));
    }
    if let Some(regions) = truth.regions {
        // A reconstructed point belongs to the region of the true surface sample nearest to it.
        let owner: Vec<Option<Region>> = cloud.par_iter().zip(&raw).map(|(p, d)| if d.is_finite() { sample_tree.nearest(p).map(|r| regions[r.2]) } else { None }).collect();
        for region in Region::ALL {
            let d: Vec<f64> = regions.iter().zip(&near).filter(|(r, _)| **r == region).map(|(_, d)| *d).collect();
            put(out, &format!("truthSamples.{}", region.key()), d.len() as f64);
            put(out, &format!("completeness@25.4mm.{}", region.key()), share(&d, INCH_MM / 1000.0));
            if let Some(t) = truth.thresholds_px.get(1) {
                put(out, &format!("completeness@{t}px.{}", region.key()), share(&d, t * px));
            }
            let mut e: Vec<f64> = owner.iter().zip(&raw).filter(|(o, _)| **o == Some(region)).map(|(_, d)| 1000.0 * d).collect();
            e.sort_by(|a, b| a.total_cmp(b));
            put(out, &format!("points.{}", region.key()), e.len() as f64);
            put(out, &format!("within25.4mm.{}", region.key()), share(&e, INCH_MM));
            put(out, &format!("accMedianMm.{}", region.key()), quantile_sorted(&e, 0.5));
            put(out, &format!("accP90Mm.{}", region.key()), quantile_sorted(&e, 0.9));
        }
    }
    raw
}

/// Cloud accuracy, completeness, F-score and outliers for a cloud already aligned to the truth
/// by its cameras, then the headline numbers again (keys under `icp.`) after a trimmed-ICP
/// similarity re-fit of the cloud onto the surface samples: the gap between the two is the error
/// that comes from a global pose or scale bias (what a wrong focal length causes), the rest is
/// local noise.
pub fn score_cloud(truth: &Truth, cloud: &[[f32; 3]], out: &mut Map<String, Value>) {
    let sample_tree = KdTree::new(truth.samples);
    cloud_core(truth, cloud, &sample_tree, "", true, out);
    // Only points beside a truth sample take part: the cloud usually reaches past the scored
    // region, and pairing those points with the region's edge would shrink the fit.
    let inliers: Vec<[f32; 3]> = thin(cloud, 400_000).into_par_iter().filter(|p| sample_tree.nearest(p).is_some_and(|r| r.0 <= 0.5 * truth.outlier_m)).collect();
    if inliers.len() < 100 {
        return;
    }
    let refit = icp(&inliers, &sample_tree, Sim::IDENTITY, 0.8, 30);
    if (refit.s - 1.0).abs() > 0.05 {
        out.insert("icpProblem".into(), json!(format!("the re-fit ran away (scale {:.3}) and is not reported", refit.s)));
        return;
    }
    let moved: Vec<[f32; 3]> = cloud.iter().map(|p| refit.apply32(p)).collect();
    cloud_core(truth, &moved, &sample_tree, "icp.", false, out);
    put(out, "cloudScaleBiasPct", 100.0 * (refit.s - 1.0));
    let shift: Vec<f64> = thin(&inliers, 20_000).iter().map(|p| {
        let q = refit.apply32(p);
        1000.0 * ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2)).sqrt() as f64
    }).collect();
    put(out, "icpShiftMedianMm", spread_stats(&shift)[1]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::render;
    use crate::geom::{rodrigues, Rng};

    #[test]
    fn umeyama_recovers_a_known_similarity() {
        let mut rng = Rng::new(5);
        let truth = Sim { s: 3.7, r: rodrigues(&[0.4, -1.1, 0.7]), t: [12.0, -5.0, 2.5] };
        let src: Vec<V3> = (0..40).map(|_| [rng.range(-3.0, 3.0), rng.range(-2.0, 5.0), rng.range(0.0, 1.0)]).collect();
        let dst: Vec<V3> = src.iter().map(|p| truth.apply(p)).collect();
        let got = umeyama(&src, &dst).unwrap();
        assert!((got.s - truth.s).abs() < 1e-9);
        assert!(rotation_angle_deg(&got.r, &truth.r) < 1e-5);
        for k in 0..3 {
            assert!((got.t[k] - truth.t[k]).abs() < 1e-8);
        }
        // With noise the fit stays close and never mirrors.
        let noisy: Vec<V3> = dst.iter().map(|p| [p[0] + 0.02 * rng.gauss(), p[1] + 0.02 * rng.gauss(), p[2] + 0.02 * rng.gauss()]).collect();
        let got = umeyama(&src, &noisy).unwrap();
        assert!((got.s - truth.s).abs() < 0.02 && rotation_angle_deg(&got.r, &truth.r) < 0.5);
        let mirrored: Vec<V3> = src.iter().map(|p| [-p[0], p[1], p[2]]).collect();
        let m = umeyama(&src, &mirrored).unwrap();
        let det = m.r[0] * (m.r[4] * m.r[8] - m.r[5] * m.r[7]) - m.r[1] * (m.r[3] * m.r[8] - m.r[5] * m.r[6]) + m.r[2] * (m.r[3] * m.r[7] - m.r[4] * m.r[6]);
        assert!((det - 1.0).abs() < 1e-9);
        assert!(umeyama(&src[..2], &dst[..2]).is_none());
    }

    #[test]
    fn kd_tree_matches_brute_force() {
        let mut rng = Rng::new(9);
        let pts: Vec<[f32; 3]> = (0..5000).map(|_| [rng.range(-5.0, 5.0) as f32, rng.range(-5.0, 5.0) as f32, rng.range(-1.0, 1.0) as f32]).collect();
        let tree = KdTree::new(&pts);
        for _ in 0..300 {
            let q = [rng.range(-6.0, 6.0) as f32, rng.range(-6.0, 6.0) as f32, rng.range(-2.0, 2.0) as f32];
            let brute = pts.iter().map(|p| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()).fold(f32::INFINITY, f32::min);
            assert!((tree.nearest(&q).unwrap().0 - brute as f64).abs() < 1e-5);
        }
    }

    #[test]
    fn icp_undoes_a_small_misalignment() {
        let sc = render::build("tower", 3, 320, 12).unwrap();
        let samples = sc.surface_samples(0.25);
        let pts: Vec<[f32; 3]> = samples.iter().map(|s| s.p).collect();
        let tree = KdTree::new(&pts);
        let off = Sim { s: 1.01, r: rodrigues(&[0.004, -0.003, 0.006]), t: [0.15, -0.1, 0.08] };
        let moved: Vec<[f32; 3]> = pts.iter().map(|p| off.apply32(p)).collect();
        let fix = icp(&moved, &tree, Sim::IDENTITY, 0.9, 60);
        let total = off.then(&fix);
        assert!((total.s - 1.0).abs() < 2e-3, "scale {}", total.s);
        let resid = spread_stats(&tree.distances(&thin(&moved, 5000).iter().map(|p| fix.apply32(p)).collect::<Vec<_>>()));
        assert!(resid[1] < 0.02, "median residual {}", resid[1]);
    }

    const PX: [f64; 3] = [1.0, 2.0, 5.0];

    fn get(m: &Map<String, Value>, k: &str) -> f64 {
        m.get(k).and_then(Value::as_f64).unwrap_or_else(|| panic!("no metric {k}: {:?}", m.get(k)))
    }

    #[test]
    fn perfect_cloud_and_cameras_score_zero_error() {
        let sc = render::build("tower", 3, 320, 12).unwrap();
        let samples = sc.surface_samples(0.05);
        let st = SceneTruth::new(&sc, &samples);
        let truth = st.truth(&sc, 0.05, &PX);
        // The engine's frame is arbitrary: hand the scorer everything moved by a similarity.
        let world = Sim { s: 0.31, r: rodrigues(&[0.3, 0.2, -1.4]), t: [4.0, 9.0, -2.0] };
        let cams: Vec<PosedCam> = sc.cams.iter().map(|c| PosedCam { id: c.id.clone(), center: world.apply(&c.center), r_c2w: Some(mul3(&world.r, &tr3(&c.r_w2c))) }).collect();
        let mut m = Map::new();
        let sim = score_cameras(&truth, &cams, &mut m).unwrap();
        assert_eq!(get(&m, "viewsRegistered"), 12.0);
        assert!(get(&m, "camPosMaxPermille") < 1e-6 && get(&m, "camRotMaxDeg") < 1e-4);
        assert!((sim.s - 1.0 / 0.31).abs() < 1e-9);
        let cloud: Vec<[f32; 3]> = samples.iter().map(|s| sim.apply32(&world.apply32(&s.p))).collect();
        score_cloud(&truth, &cloud, &mut m);
        assert!(get(&m, "accMeanPx") < 1e-3 && get(&m, "accP90Px") < 1e-3, "{m:?}");
        assert!(get(&m, "accMeanMm") < 0.05 && get(&m, "accP95Mm") < 0.05 && get(&m, "icp.accP90Mm") < 0.05);
        assert_eq!(get(&m, "outlierRate"), 0.0);
        for k in ["within25.4mm", "within12.7mm", "completeness@5mm", "completeness@25.4mm", "fscore@25.4mm", "within25.4mm.thin", "completeness@25.4mm.shadowed", "icp.within25.4mm"] {
            assert_eq!(get(&m, k), 1.0, "{k}");
        }
        for k in ["completeness@1px", "precision@1px", "fscore@1px", "completeness@2px.thin", "completeness@2px.lowTexture", "completeness@2px.shadowed", "completeness@2px.textured", "completeness@2px.repeated"] {
            assert!((get(&m, k) - 1.0).abs() < 1e-9, "{k} = {}", get(&m, k));
        }
        assert!(get(&m, "cloudScaleBiasPct").abs() < 0.05);
    }

    #[test]
    fn injected_noise_shift_outliers_and_holes_give_the_expected_scores() {
        let sc = render::build("tower", 3, 320, 12).unwrap();
        let samples = sc.surface_samples(0.05);
        let st = SceneTruth::new(&sc, &samples);
        let truth = st.truth(&sc, 0.05, &PX);
        let ground: Vec<&GtSample> = samples.iter().filter(|s| s.p[2] == 0.0).collect();
        let mut rng = Rng::new(11);
        // Ground points lifted by Gaussian noise of sigma 2 px (0.1 m): |N(0, sigma)| has mean
        // 0.798 sigma, median 0.674 sigma, 90th percentile 1.645 sigma.
        let noisy: Vec<[f32; 3]> = ground.iter().map(|s| [s.p[0], s.p[1], (0.1 * rng.gauss()) as f32]).collect();
        let mut m = Map::new();
        score_cloud(&truth, &noisy, &mut m);
        assert!((get(&m, "accMeanPx") - 1.596).abs() < 0.03, "mean {}", get(&m, "accMeanPx"));
        assert!((get(&m, "accMedianPx") - 1.349).abs() < 0.03, "median {}", get(&m, "accMedianPx"));
        assert!((get(&m, "accP90Px") - 3.290).abs() < 0.06, "p90 {}", get(&m, "accP90Px"));
        assert!((get(&m, "precision@2px") - 0.6827).abs() < 0.01, "precision {}", get(&m, "precision@2px"));
        // The same in real units: sigma is 100 mm, so one inch is 0.254 sigma and holds 20.05% of the points.
        assert!((get(&m, "accMedianMm") - 67.45).abs() < 1.5 && (get(&m, "accP95Mm") - 196.0).abs() < 4.0, "{m:?}");
        assert!((get(&m, "within25.4mm") - 0.2005).abs() < 0.01, "within an inch {}", get(&m, "within25.4mm"));
        assert!((get(&m, "within12.7mm") - 0.1011).abs() < 0.01, "within half an inch {}", get(&m, "within12.7mm"));
        assert!((get(&m, "within25.4mm.lowTexture") - 0.2005).abs() < 0.03);
        // A rigid 3 px lift of the ground reads as exactly 3 px everywhere.
        let lifted: Vec<[f32; 3]> = ground.iter().map(|s| [s.p[0], s.p[1], 0.15]).collect();
        let mut m = Map::new();
        score_cloud(&truth, &lifted, &mut m);
        for k in ["accMedianPx", "accP90Px"] {
            assert!((get(&m, k) - 3.0).abs() < 1e-4, "{k} = {}", get(&m, k));
        }
        // (A lifted point right beside a wall is nearer the wall than the ground, hence the slack.)
        assert!((get(&m, "accMeanPx") - 3.0).abs() < 0.05, "mean {}", get(&m, "accMeanPx"));
        assert!(get(&m, "precision@2px") < 0.03);
        assert_eq!(get(&m, "precision@5px"), 1.0);
        assert!(get(&m, "within25.4mm") < 0.03 && (get(&m, "accP90Mm") - 150.0).abs() < 0.01);
        assert_eq!(get(&m, "completeness@25.4mm.lowTexture"), 0.0);
        assert_eq!(get(&m, "completeness@2px.lowTexture"), 0.0);
        // The ICP re-fit sees through the rigid lift: the bias goes, which is what it is for.
        assert!(get(&m, "icp.accMedianMm") < 15.0 && get(&m, "icpShiftMedianMm") > 120.0, "{m:?}");
        let ground_share = ground.len() as f64 / samples.len() as f64;
        assert!(get(&m, "completeness@5px") >= ground_share && get(&m, "completeness@5px") < ground_share + 0.05);
        // One point in ten thrown 5 m above the ground is one outlier in ten, and leaves the rest exact.
        let mut cloud: Vec<[f32; 3]> = samples.iter().map(|s| s.p).collect();
        let n = cloud.len();
        cloud.extend((0..n / 9).map(|i| [-20.0 + 0.01 * (i % 1000) as f32, 20.0, 5.0]));
        let mut m = Map::new();
        score_cloud(&truth, &cloud, &mut m);
        assert!((get(&m, "outlierRate") - 0.1).abs() < 1e-3);
        assert!(get(&m, "accMedianPx") < 1e-3 && get(&m, "completeness@1px") == 1.0);
        assert!((get(&m, "precision@5px") - 0.9).abs() < 1e-3);
        assert!((get(&m, "within25.4mm") - 0.9).abs() < 1e-3 && get(&m, "accP90Mm") < 1.0 && get(&m, "accP95Mm") > 2000.0);
        assert!(get(&m, "accMeanPx") > 4.0 && get(&m, "accMeanPx") < 10.01, "mean {}", get(&m, "accMeanPx"));
        // Dropping the lawn takes completeness down by exactly the lawn's share and zeroes its region.
        let holes: Vec<[f32; 3]> = samples.iter().filter(|s| s.region != Region::LowTexture).map(|s| s.p).collect();
        let lawn = samples.len() - holes.len();
        assert!(lawn > 1000);
        let mut m = Map::new();
        score_cloud(&truth, &holes, &mut m);
        assert!(get(&m, "completeness@2px.lowTexture") < 0.08, "lawn {}", get(&m, "completeness@2px.lowTexture"));
        assert_eq!(get(&m, "completeness@2px.textured"), 1.0);
        assert!((get(&m, "completeness@1px") - (1.0 - lawn as f64 / samples.len() as f64)).abs() < 0.02);
    }

    #[test]
    fn camera_errors_are_measured_after_alignment() {
        let sc = render::build("yard", 3, 320, 16).unwrap();
        let st = SceneTruth::new(&sc, &[]);
        let truth = st.truth(&sc, 0.05, &PX);
        let turn = rodrigues(&[0.0, 0.0, 2.0f64.to_radians()]);
        let mut cams: Vec<PosedCam> = sc.cams.iter().map(|c| PosedCam { id: c.id.clone(), center: c.center, r_c2w: Some(mul3(&tr3(&c.r_w2c), &turn)) }).collect();
        cams.truncate(13);
        cams[4].center[2] += 1.0;
        let mut m = Map::new();
        score_cameras(&truth, &cams, &mut m).unwrap();
        assert_eq!(get(&m, "viewsRegistered"), 13.0);
        assert!((get(&m, "camRotMedianDeg") - 2.0).abs() < 0.2, "rot {}", get(&m, "camRotMedianDeg"));
        // One camera 1 m off: the fit absorbs a little, the rest stays on that camera.
        let worst = get(&m, "camPosMaxPermille") * sc.path_radius() / 1000.0;
        assert!(worst > 0.6 && worst < 1.0, "worst {worst}");
    }
}

#[cfg(test)]
mod observed_tests {
    use super::*;

    #[test]
    fn points_outside_observed_space_are_not_scored() {
        // A scanned floor patch; the scanner saw everything above it and nothing below.
        let floor: Vec<[f32; 3]> = (0..10_000).map(|i| [(i % 100) as f32 * 0.01, (i / 100) as f32 * 0.01, 0.0]).collect();
        let scan = KdTree::new(&floor);
        let above = |p: &V3| p[2] > 0.0;
        let truth = Truth { surface: &scan, samples: &floor, regions: None, cams: &[], px_m: 0.001, thresholds_px: &[], outlier_m: 0.1, observed: Some(&above) };
        let mut cloud = floor.clone();
        cloud.extend((0..2500).map(|i| [(i % 50) as f32 * 0.02, (i / 50) as f32 * 0.02, 0.5]));
        cloud.extend((0..2500).map(|i| [(i % 50) as f32 * 0.02, (i / 50) as f32 * 0.02, -0.5]));
        let mut m = Map::new();
        score_cloud(&truth, &cloud, &mut m);
        let get = |k: &str| m[k].as_f64().unwrap();
        assert_eq!(get("points"), 15_000.0);
        assert_eq!(get("pointsUnobserved"), 2500.0);
        assert!((get("within25.4mm") - 0.8).abs() < 1e-9 && (get("outlierRate") - 0.2).abs() < 1e-9);
        assert!((get("accP95Mm") - 500.0).abs() < 1.0 && get("completeness@5mm") == 1.0);
    }
}
