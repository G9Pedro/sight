//! Region of interest, gravity frame and the working sample of the cloud.
use super::util::{median, quantile, thin};
use crate::auto_types::DensePoint;
use crate::cad::cloud::{morton, pca, KeyMap};
use crate::cad::fit;
use crate::geom::{add, dot, mv3, norm, sub, unit, V2, V3};
use crate::orient::View;
use crate::scheduler::prelude::*;

/// Working points kept for detection. Refits read the raw points.
const BUDGET: usize = 200_000;

pub fn xyz(p: &DensePoint) -> V3 {
    p.xyz.map(f64::from)
}

/// Gravity-aligned frame: `axes[2]` is up.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub origin: V3,
    pub axes: [V3; 3],
}

impl Frame {
    pub fn new(origin: V3, up: V3) -> Self {
        let up = unit(&up);
        let (x, y) = fit::frame(&up);
        Frame { origin, axes: [x, y, up] }
    }
    pub fn dir_in(self, d: &V3) -> V3 {
        self.axes.map(|a| dot(&a, d))
    }
    pub fn to_local(self, p: &V3) -> V3 {
        self.dir_in(&sub(p, &self.origin))
    }
    pub fn dir_out(self, d: &V3) -> V3 {
        let mut o = [0.; 3];
        for (a, k) in self.axes.iter().zip(d) {
            o = add(&o, a, *k);
        }
        o
    }
    pub fn to_world(self, p: &V3) -> V3 {
        add(&self.origin, &self.dir_out(p), 1.)
    }
    pub fn world_at(self, p: V2, z: f64) -> V3 {
        self.to_world(&[p[0], p[1], z])
    }
}

/// Where the fitter looks.
#[derive(Clone, Debug)]
pub enum Region {
    All,
    Given { min: V3, max: V3 },
    Cameras { centre: V3, radius: f64, bands: Vec<(V3, V3, f64)> },
}

impl Region {
    pub fn holds(&self, p: &V3) -> bool {
        match self {
            Region::All => true,
            Region::Given { min, max } => (0..3).all(|k| p[k] >= min[k] && p[k] <= max[k]),
            Region::Cameras { centre, radius, bands } => {
                let d = sub(p, centre);
                dot(&d, &d) < radius * radius && in_bands(p, bands)
            }
        }
    }
}

fn in_bands(p: &V3, bands: &[(V3, V3, f64)]) -> bool {
    let seen = bands
        .iter()
        .filter(|(c, f, d)| {
            let z = dot(&sub(p, c), f);
            z > 0.3 * d && z < 1.6 * d
        })
        .count();
    seen as f64 >= 0.6 * bands.len() as f64
}

fn median_point(pts: &[V3]) -> V3 {
    std::array::from_fn(|k| median(&mut pts.iter().map(|p| p[k]).collect::<Vec<_>>()))
}

/// Keep what most cameras see near the depth of their subject. The subject depth of a view is the
/// 20th percentile of depths near the image centre. Without a lens record the field of view is
/// read from the points themselves.
pub fn camera_region(points: &[V3], views: &[View], half_view: Option<f64>, focus: Option<V3>) -> Region {
    if views.len() < 3 || points.len() < 500 {
        return Region::All;
    }
    let sample = thin(points, 20_000);
    let chosen = thin(views, 16);
    let mut bands = vec![];
    let mut widths = vec![];
    for v in &chosen {
        let limit = half_view.unwrap_or(1.5);
        let seen: Vec<V3> = sample
            .iter()
            .map(|p| mv3(&v.r_w2c, &sub(p, &v.center)))
            .filter(|q| q[2] > 0.)
            .map(|q| [q[0] / q[2], q[1] / q[2], q[2]])
            .filter(|q| q[0].abs() < limit && q[1].abs() < limit)
            .collect();
        if seen.len() < 200 {
            continue;
        }
        let half = half_view.unwrap_or_else(|| {
            quantile(&mut seen.iter().map(|q| q[0].abs()).collect::<Vec<_>>(), 0.9).clamp(0.08, 1.)
        });
        let mut core: Vec<f64> = seen
            .iter()
            .filter(|q| q[0].abs() < 0.5 * half && q[1].abs() < 0.4 * half)
            .map(|q| q[2])
            .collect();
        if core.len() < 50 {
            continue;
        }
        let d = quantile(&mut core, 0.2);
        bands.push((v.center, [v.r_w2c[6], v.r_w2c[7], v.r_w2c[8]], d));
        widths.push(d * half);
    }
    if bands.len() < 3 {
        return Region::All;
    }
    let kept: Vec<V3> = sample.iter().copied().filter(|p| in_bands(p, &bands)).collect();
    // A walk-through has no shared subject depth; keep everything then.
    if kept.len() < 500 || kept.len() * 8 < sample.len() {
        return Region::All;
    }
    let centre = median_point(&kept);
    // Axes that meet far behind the subject do not mark it.
    let reach = focus.filter(|f| in_bands(f, &bands)).map_or(0., |f| 1.5 * norm(&sub(&centre, &f)));
    let radius = (1.2 * median(&mut widths)).max(reach);
    let region = Region::Cameras { centre, radius, bands };
    let inside = sample.iter().filter(|p| region.holds(p)).count();
    if inside < 500 || inside * 10 > sample.len() * 9 {
        return Region::All;
    }
    region
}

/// Voxel means in the local frame, each owning the raw points behind it.
pub struct Sample {
    pub p: Vec<V3>,
    pub n: Vec<V3>,
    pub cell: f64,
    pub noise: f64,
    pub oriented: bool,
    pub raw: Vec<V3>,
    /// Raw points of voxel `i` are `raw[start[i]..start[i + 1]]`.
    start: Vec<u32>,
}

impl Sample {
    pub fn raw_of(&self, i: usize) -> &[V3] {
        &self.raw[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

fn key(p: &V3, lo: &V3, cell: f64) -> [i32; 3] {
    std::array::from_fn(|k| (((p[k] - lo[k]) / cell) as i32).clamp(0, (1 << 20) - 8) + 4)
}

fn group(pts: &[(V3, V3)], lo: &V3, cell: f64) -> Vec<(u64, u32)> {
    let mut keyed: Vec<(u64, u32)> =
        pts.par_iter().enumerate().map(|(i, (p, _))| (morton(key(p, lo, cell)), i as u32)).collect();
    keyed.par_sort_unstable();
    keyed
}

fn occupied(keyed: &[(u64, u32)]) -> usize {
    keyed.windows(2).filter(|w| w[0].0 != w[1].0).count() + usize::from(!keyed.is_empty())
}

/// Spacing of the raw points, estimated from how occupancy grows as voxels shrink.
fn spacing(pts: &[(V3, V3)], lo: &V3, extent: f64) -> f64 {
    let mut cell = extent / 64.;
    let mut n = occupied(&group(pts, lo, cell)).max(1);
    for _ in 0..8 {
        let fill = pts.len() as f64 / n as f64;
        if fill < 3. {
            return cell / fill.max(1.).sqrt();
        }
        let next = cell / (fill / 1.5).sqrt().min(4.);
        let m = occupied(&group(pts, lo, next)).max(1);
        if m as f64 > 0.6 * pts.len() as f64 {
            // Occupancy saturates near the spacing; solve for the area per point.
            return (next * (m as f64 / pts.len() as f64).sqrt()).max(extent * 1e-5);
        }
        (cell, n) = (next, m);
    }
    cell
}

pub fn build(input: Vec<(V3, V3)>) -> Option<Sample> {
    if input.len() < 200 {
        return None;
    }
    let probe: Vec<V3> = thin(&input, 50_000).into_iter().map(|q| q.0).collect();
    let (mut lo, mut hi) = ([0.; 3], [0.; 3]);
    for k in 0..3 {
        let mut v: Vec<f64> = probe.iter().map(|p| p[k]).collect();
        lo[k] = quantile(&mut v, 0.002);
        hi[k] = quantile(&mut v, 0.998);
    }
    let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0., f64::max);
    if extent.is_nan() || extent <= 0. {
        return None;
    }
    let pad = 0.25 * extent;
    let (lo, hi) = (lo.map(|x| x - pad), hi.map(|x| x + pad));
    let pts: Vec<(V3, V3)> =
        input.into_iter().filter(|(p, _)| (0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k])).collect();
    let stride = (pts.len() / 5000).max(1);
    let signed = pts.iter().step_by(stride).filter(|(_, n)| norm(n) > 0.5).count();
    let oriented = 2 * signed > pts.len().div_ceil(stride);

    let floor = extent / 1500.;
    let mut cell = spacing(&pts, &lo, extent).max(floor);
    let mut keyed = group(&pts, &lo, cell);
    let mut n = occupied(&keyed);
    // Grow until each voxel averages a few points and the sample fits the budget.
    for _ in 0..6 {
        let target = (BUDGET as f64).min(0.5 * pts.len() as f64).max(2000.);
        if n as f64 <= target * 1.1 {
            break;
        }
        cell *= (n as f64 / target).sqrt().max(1.1);
        keyed = group(&pts, &lo, cell);
        n = occupied(&keyed);
    }
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut s = 0;
    for i in 1..=keyed.len() {
        if i == keyed.len() || keyed[i].0 != keyed[s].0 {
            runs.push((s, i));
            s = i;
        }
    }
    let means: Vec<(V3, V3)> = runs
        .par_iter()
        .map(|&(a, b)| {
            let (mut p, mut q) = ([0.; 3], [0.; 3]);
            for (_, i) in &keyed[a..b] {
                let (x, y) = &pts[*i as usize];
                p = add(&p, x, 1.);
                q = add(&q, y, 1.);
            }
            (p.map(|v| v / (b - a) as f64), q)
        })
        .collect();
    let cells: Vec<[i32; 3]> =
        runs.iter().map(|&(a, _)| key(&pts[keyed[a].1 as usize].0, &lo, cell)).collect();
    let index: KeyMap<u32> = runs.iter().enumerate().map(|(i, &(a, _))| (keyed[a].0, i as u32)).collect();
    let locals: Vec<Option<(V3, f64)>> = (0..runs.len())
        .into_par_iter()
        .map(|i| {
            let c = cells[i];
            let mut near: Vec<u32> = Vec::with_capacity(40);
            for reach in [2i32, 3] {
                near.clear();
                for dx in -reach..=reach {
                    for dy in -reach..=reach {
                        for dz in -reach..=reach {
                            if let Some(j) = index.get(&morton([c[0] + dx, c[1] + dy, c[2] + dz])) {
                                near.push(*j);
                            }
                        }
                    }
                }
                if near.len() >= 10 {
                    break;
                }
            }
            if near.len() < 8 {
                return None;
            }
            let (_, axes, vals, m) = pca(near.iter().map(|j| means[*j as usize].0));
            let mut normal = axes[0];
            if oriented {
                let hint = near.iter().fold([0.; 3], |h, j| add(&h, &means[*j as usize].1, 1.));
                if dot(&hint, &normal) < 0. {
                    normal = normal.map(|x| -x);
                }
            }
            Some((normal, (vals[0].max(0.) / m as f64).sqrt()))
        })
        .collect();
    let mut out = Sample {
        p: vec![],
        n: vec![],
        cell,
        noise: 0.,
        oriented,
        raw: Vec::with_capacity(keyed.len()),
        start: vec![0],
    };
    let mut rough = vec![];
    for (i, local) in locals.iter().enumerate() {
        let Some((normal, r)) = local else { continue };
        out.p.push(means[i].0);
        out.n.push(*normal);
        rough.push(*r);
        let (a, b) = runs[i];
        out.raw.extend(keyed[a..b].iter().map(|(_, j)| pts[*j as usize].0));
        out.start.push(out.raw.len() as u32);
    }
    if out.p.len() < 100 {
        return None;
    }
    out.noise = median(&mut rough);
    Some(out)
}

/// Uniform hash grid over plan coordinates.
pub struct Grid2 {
    cell: f64,
    lo: V2,
    w: usize,
    h: usize,
    start: Vec<u32>,
    items: Vec<u32>,
}

impl Grid2 {
    pub fn new(pts: &[V2], cell: f64) -> Self {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for p in pts {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        if pts.is_empty() {
            (lo, hi) = ([0.; 2], [0.; 2]);
        }
        let cell = cell.max((hi[0] - lo[0]).max(hi[1] - lo[1]) / 512.).max(1e-12);
        let w = ((hi[0] - lo[0]) / cell) as usize + 1;
        let h = ((hi[1] - lo[1]) / cell) as usize + 1;
        let at = |p: &V2| ((p[1] - lo[1]) / cell) as usize * w + ((p[0] - lo[0]) / cell) as usize;
        let mut start = vec![0u32; w * h + 1];
        pts.iter().for_each(|p| start[at(p) + 1] += 1);
        for i in 0..w * h {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut items = vec![0u32; pts.len()];
        for (i, p) in pts.iter().enumerate() {
            let c = at(p);
            items[fill[c] as usize] = i as u32;
            fill[c] += 1;
        }
        Grid2 { cell, lo, w, h, start, items }
    }

    /// Visit items in cells overlapping the square of half-width `r` around `p`.
    pub fn near(&self, p: V2, r: f64, mut f: impl FnMut(usize)) {
        let ix =
            |x: f64, k: usize, n: usize| (((x - self.lo[k]) / self.cell).floor().max(0.) as usize).min(n - 1);
        let (x0, x1) = (ix(p[0] - r, 0, self.w), ix(p[0] + r, 0, self.w));
        let (y0, y1) = (ix(p[1] - r, 1, self.h), ix(p[1] + r, 1, self.h));
        for y in y0..=y1 {
            let (a, b) = (self.start[y * self.w + x0] as usize, self.start[y * self.w + x1 + 1] as usize);
            self.items[a..b].iter().for_each(|i| f(*i as usize));
        }
    }
}
