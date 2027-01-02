//! Ground under the solids: a robust plane plus a coarse grid that follows gentle relief.
use super::util::{mean, median, quantile, robust_sigma, thin, Normal};
use crate::geom::{V2, V3};

pub struct Ground {
    /// z = a x + b y + c.
    pub plane: [f64; 3],
    pub centre: V2,
    /// Spread of ground points about the model.
    pub sigma: f64,
    pub lo: V2,
    pub step: f64,
    pub w: usize,
    pub h: usize,
    /// Height offset from the plane at each grid node.
    pub offset: Vec<f64>,
    pub inliers: Vec<usize>,
}

fn on_plane(c: &[f64; 3], p: V2) -> f64 {
    c[0] * p[0] + c[1] * p[1] + c[2]
}

fn fit_plane(pts: &[V3]) -> Option<[f64; 3]> {
    let mut m = Normal::new(3);
    pts.iter().for_each(|p| m.add(&[p[0], p[1], 1.], -p[2], 1.));
    let x = m.solve()?;
    Some([x[0], x[1], x[2]])
}

/// Lowest strong level among near-horizontal points.
fn lowest_level(z: &[f64], s: f64) -> Option<(f64, f64)> {
    let mut v = z.to_vec();
    let (lo, hi) = (quantile(&mut v, 0.002), quantile(&mut v, 0.998));
    let b = (2. * s).max((hi - lo) / 400.);
    let n = ((hi - lo) / b) as usize + 1;
    let mut raw = vec![0f64; n];
    v.iter().filter(|x| (lo..=hi).contains(*x)).for_each(|x| raw[((x - lo) / b) as usize] += 1.);
    let h: Vec<f64> = (0..n)
        .map(|i| 2. * raw[i] + if i > 0 { raw[i - 1] } else { 0. } + raw.get(i + 1).copied().unwrap_or(0.))
        .collect();
    let top = h.iter().copied().fold(0., f64::max);
    let mut i = h.iter().position(|c| *c >= 0.4 * top)?;
    while i + 1 < n && h[i + 1] > h[i] {
        i += 1;
    }
    Some((lo + (i as f64 + 0.5) * b, b))
}

impl Ground {
    pub fn at(&self, p: V2) -> f64 {
        on_plane(&self.plane, p) + self.offset_at(p)
    }

    fn offset_at(&self, p: V2) -> f64 {
        let f = |k: usize, n: usize| {
            let t = ((p[k] - self.lo[k]) / self.step - 0.5).clamp(0., (n - 1) as f64);
            let i = (t as usize).min(n - 2);
            (i, t - i as f64)
        };
        let ((i, u), (j, v)) = (f(0, self.w), f(1, self.h));
        let g = |a: usize, b: usize| self.offset[b * self.w + a];
        (g(i, j) * (1. - u) + g(i + 1, j) * u) * (1. - v) + (g(i, j + 1) * (1. - u) + g(i + 1, j + 1) * u) * v
    }

    pub fn node(&self, i: usize, j: usize) -> V3 {
        let p = [self.lo[0] + (i as f64 + 0.5) * self.step, self.lo[1] + (j as f64 + 0.5) * self.step];
        [p[0], p[1], self.at(p)]
    }
}

pub fn fit(p: &[V3], n: &[V3], s: f64, cell: f64) -> Option<Ground> {
    let level: Vec<usize> = (0..p.len()).filter(|i| n[*i][2].abs() > 0.85).collect();
    if level.len() < 100 || level.len() * 10 < p.len() {
        return None;
    }
    let probe: Vec<V3> = thin(&level, 30_000).into_iter().map(|i| p[i]).collect();
    let z: Vec<f64> = probe.iter().map(|q| q[2]).collect();
    let (z0, b) = lowest_level(&z, s)?;
    let (mut lo, mut hi) = ([0.; 2], [0.; 2]);
    for k in 0..2 {
        let mut v: Vec<f64> = probe.iter().map(|q| q[k]).collect();
        (lo[k], hi[k]) = (quantile(&mut v, 0.), quantile(&mut v, 1.));
    }
    let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]);
    let step = (extent / 32.).max(8. * cell);
    let w = (((hi[0] - lo[0]) / step) as usize + 1).max(2);
    let h = (((hi[1] - lo[1]) / step) as usize + 1).max(2);
    let node = |q: &V3| {
        let i = (((q[0] - lo[0]) / step).max(0.) as usize).min(w - 1);
        let j = (((q[1] - lo[1]) / step).max(0.) as usize).min(h - 1);
        j * w + i
    };

    // The low envelope of each node follows slopes and relief.
    let mut per: Vec<Vec<f64>> = vec![vec![]; w * h];
    level.iter().for_each(|i| per[node(&p[*i])].push(p[*i][2]));
    let low: Vec<Option<f64>> = per
        .iter_mut()
        .map(|v| {
            if v.len() < 4 {
                return None;
            }
            let base = quantile(v, 0.1);
            let mut near: Vec<f64> = v.iter().copied().filter(|x| *x < base + 4. * s.max(b)).collect();
            Some(median(&mut near))
        })
        .collect();
    let centre_of = |c: usize| [lo[0] + ((c % w) as f64 + 0.5) * step, lo[1] + ((c / w) as f64 + 0.5) * step];

    let mut plane = [0., 0., z0];
    let mut band = (8. * s.max(b)).max(0.01 * extent);
    for _ in 0..6 {
        let kept: Vec<V3> =
            probe.iter().copied().filter(|q| (q[2] - on_plane(&plane, [q[0], q[1]])).abs() < band).collect();
        if kept.len() < 50 {
            return None;
        }
        let mut next = fit_plane(&kept)?;
        if next[0].hypot(next[1]) > 0.2 {
            next = [0., 0., median(&mut kept.iter().map(|q| q[2]).collect::<Vec<_>>())];
        }
        plane = next;
        let r: Vec<f64> = kept.iter().map(|q| q[2] - on_plane(&plane, [q[0], q[1]])).collect();
        band = (3. * robust_sigma(&r)).max(3. * s).max(0.5 * band.min(0.02 * extent));
    }

    // Nodes whose low surface sits near the plane carry the relief; roofs and clutter do not.
    let reach = band.max(0.03 * extent);
    let mut off: Vec<Option<f64>> = (0..w * h)
        .map(|c| low[c].map(|z| z - on_plane(&plane, centre_of(c))).filter(|d| d.abs() < reach))
        .collect();
    let known: Vec<bool> = off.iter().map(Option::is_some).collect();
    if known.iter().filter(|k| **k).count() < 3 {
        off = vec![Some(0.); w * h];
    } else {
        // Reject single nodes that jump away from their neighbours.
        let before = off.clone();
        for c in 0..w * h {
            let Some(d) = before[c] else { continue };
            let mut around: Vec<f64> = neighbours(c, w, h, 2).filter_map(|q| before[q]).collect();
            let m = median(&mut around);
            if (d - m).abs() > (0.08 * 2. * step).max(6. * s) {
                off[c] = None;
            }
        }
    }
    let mut g = Ground {
        plane,
        centre: [0.; 2],
        sigma: s,
        lo,
        step,
        w,
        h,
        offset: fill(off.clone(), w, h),
        inliers: vec![],
    };
    // Refine each node on the points near the model.
    let mut gate = (6. * s).max(0.5 * band);
    for _ in 0..3 {
        let mut acc = vec![(0., 0usize); w * h];
        for i in &level {
            let q = &p[*i];
            let r = q[2] - g.at([q[0], q[1]]);
            if r.abs() < gate {
                let c = node(q);
                acc[c].0 += q[2] - on_plane(&plane, [q[0], q[1]]);
                acc[c].1 += 1;
            }
        }
        off = acc.iter().map(|(sum, k)| (*k >= 4).then(|| sum / *k as f64)).collect();
        if off.iter().all(Option::is_none) {
            return None;
        }
        g.offset = fill(off.clone(), w, h);
        let r: Vec<f64> =
            probe.iter().map(|q| q[2] - g.at([q[0], q[1]])).filter(|r| r.abs() < gate).collect();
        g.sigma = robust_sigma(&r).max(0.3 * s);
        gate = (3.5 * g.sigma).max(2. * s);
    }
    g.inliers = level.into_iter().filter(|i| (p[*i][2] - g.at([p[*i][0], p[*i][1]])).abs() < gate).collect();
    if g.inliers.len() < 100 {
        return None;
    }
    // Re-centre the plane on the accepted ground and keep the offsets relative to it.
    let kept: Vec<V3> = thin(&g.inliers, 30_000).into_iter().map(|i| p[i]).collect();
    let k = kept.len() as f64;
    g.centre = [kept.iter().map(|q| q[0]).sum::<f64>() / k, kept.iter().map(|q| q[1]).sum::<f64>() / k];
    if let Some(next) = fit_plane(&kept).filter(|c| c[0].hypot(c[1]) <= 0.2) {
        for (c, off) in g.offset.iter_mut().enumerate() {
            *off += on_plane(&plane, centre_of(c)) - on_plane(&next, centre_of(c));
        }
        g.plane = next;
    }
    Some(g)
}

fn neighbours(c: usize, w: usize, h: usize, r: usize) -> impl Iterator<Item = usize> {
    let (i, j) = (c % w, c / w);
    (j.saturating_sub(r)..=(j + r).min(h - 1))
        .flat_map(move |b| (i.saturating_sub(r)..=(i + r).min(w - 1)).map(move |a| b * w + a))
}

/// Diffuse known values into holes, then relax the filled ones.
fn fill(mut v: Vec<Option<f64>>, w: usize, h: usize) -> Vec<f64> {
    let known: Vec<bool> = v.iter().map(Option::is_some).collect();
    if !known.contains(&true) {
        return vec![0.; v.len()];
    }
    while v.contains(&None) {
        let next: Vec<Option<f64>> = (0..v.len())
            .map(|c| {
                v[c].or_else(|| {
                    let (s, k) =
                        neighbours(c, w, h, 1).filter_map(|q| v[q]).fold((0., 0), |(s, k), x| (s + x, k + 1));
                    (k > 0).then_some(s / k as f64)
                })
            })
            .collect();
        v = next;
    }
    let mut out: Vec<f64> = v.into_iter().map(|x| x.unwrap_or(0.)).collect();
    for _ in 0..20 {
        let prev = out.clone();
        for c in (0..out.len()).filter(|c| !known[*c]) {
            out[c] = mean(neighbours(c, w, h, 1).map(|q| prev[q]));
        }
    }
    out
}
