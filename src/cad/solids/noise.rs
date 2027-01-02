//! White plus spatially correlated noise, estimated by restricted maximum likelihood on
//! residuals binned over each surface, and the sandwich covariance it implies.
use super::util::{inverse, matmul, median, rms, Normal};
use crate::geom::{add, dot, sub, V3};
use crate::linalg::{chol_solve_lower, cholesky_lower_inplace};
use crate::scheduler::prelude::*;

pub const K: usize = 6;

/// One residual with its Jacobian row and its place on the surface.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub p: V3,
    pub r: f64,
    pub j: [f64; K],
    pub group: usize,
    pub uv: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
struct Bin {
    p: V3,
    r: f64,
    w: f64,
    j: [f64; K],
}

/// Binned observations of one fit.
#[derive(Clone, Debug)]
pub struct Binned {
    pub k: usize,
    bins: Vec<Bin>,
    pub rms: f64,
    pub count: usize,
    within: (f64, f64),
    span: f64,
}

/// Bin in surface coordinates. Bins cut along the normal would sort points by their own noise.
pub fn bin(rows: &[Row], k: usize, target: usize) -> Binned {
    let groups = rows.iter().map(|r| r.group + 1).max().unwrap_or(0);
    let mut lo = vec![[f64::INFINITY; 2]; groups];
    let mut hi = vec![[f64::NEG_INFINITY; 2]; groups];
    for r in rows {
        for a in 0..2 {
            lo[r.group][a] = lo[r.group][a].min(r.uv[a]);
            hi[r.group][a] = hi[r.group][a].max(r.uv[a]);
        }
    }
    let (mut area, mut longest) = (0f64, 0f64);
    for g in (0..groups).filter(|g| hi[*g][0] >= lo[*g][0]) {
        let (a, b) = (hi[g][0] - lo[g][0], hi[g][1] - lo[g][1]);
        area += a * b;
        longest = longest.max(a).max(b);
    }
    let cell = (area / target as f64).sqrt().max(longest / target as f64).max(1e-12);
    let mut keyed: Vec<(u64, usize)> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let u = ((r.uv[0] - lo[r.group][0]) / cell) as u64;
            let v = ((r.uv[1] - lo[r.group][1]) / cell) as u64;
            ((r.group as u64) << 48 | u << 24 | v, i)
        })
        .collect();
    keyed.sort_unstable();
    let mut bins = vec![];
    for run in keyed.chunk_by(|a, b| a.0 == b.0) {
        let mut b = Bin { p: [0.; 3], r: 0., w: run.len() as f64, j: [0.; K] };
        for (_, i) in run {
            let r = &rows[*i];
            b.p = add(&b.p, &r.p, 1. / b.w);
            b.r += r.r / b.w;
            for t in 0..k {
                b.j[t] += r.j[t] / b.w;
            }
        }
        bins.push(b);
    }
    let total: f64 = rows.iter().map(|r| r.r * r.r).sum();
    let between: f64 = bins.iter().map(|b| b.w * b.r * b.r).sum();
    let within = if rows.len() > bins.len() + 10 {
        ((total - between).max(0.), (rows.len() - bins.len()) as f64)
    } else {
        (0., 0.)
    };
    Binned { k, bins, rms: rms(rows.iter().map(|r| r.r)), count: rows.len(), within, span: longest }
}

impl Binned {
    fn white(&self) -> Option<f64> {
        (self.within.1 > 0.).then_some(self.within.0 / self.within.1)
    }

    /// Bins at a border hold a few stray points whose means say little about the field.
    fn without_sparse_bins(mut self) -> Self {
        let least = 0.25 * median(&mut self.bins.iter().map(|b| b.w).collect::<Vec<_>>());
        self.bins.retain(|b| b.w >= least);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    White,
    Gaussian,
    Matern,
}

impl Kernel {
    pub fn name(self) -> &'static str {
        match self {
            Kernel::White => "white",
            Kernel::Gaussian => "gaussian",
            Kernel::Matern => "matern32",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Noise {
    /// Variance per point.
    pub white: f64,
    /// Variance of the correlated part.
    pub corr: f64,
    pub len: f64,
    pub kernel: Kernel,
}

impl Noise {
    fn cov(&self, d2: f64) -> f64 {
        match self.kernel {
            Kernel::White => 0.,
            Kernel::Gaussian => self.corr * (-d2 / (2. * self.len * self.len)).exp(),
            Kernel::Matern => {
                let a = (3. * d2).sqrt() / self.len;
                self.corr * (1. + a) * (-a).exp()
            }
        }
    }
    pub fn total(&self) -> f64 {
        self.white + self.corr
    }
    /// Never below what one fit's own residuals show.
    pub fn at_least(&self, own: f64) -> Noise {
        let f = (own / self.total()).max(1.);
        Noise { white: self.white * f, corr: self.corr * f, ..*self }
    }
}

fn distances(o: &Binned) -> Vec<f64> {
    let m = o.bins.len();
    let mut d = vec![0.; m * m];
    for i in 0..m {
        for j in 0..i {
            let v = sub(&o.bins[i].p, &o.bins[j].p);
            d[i * m + j] = dot(&v, &v);
        }
    }
    d
}

/// Negative restricted log likelihood.
fn reml(o: &Binned, n: &Noise, d: &[f64], jitter: f64) -> f64 {
    let (m, k) = (o.bins.len(), o.k);
    let mut c = vec![0.; m * m];
    for i in 0..m {
        for j in 0..i {
            c[i * m + j] = n.cov(d[i * m + j]);
        }
        c[i * m + i] = n.cov(0.) + n.white / o.bins[i].w + jitter;
    }
    if !cholesky_lower_inplace(m, &mut c) {
        return f64::INFINITY;
    }
    let mut ll: f64 = (0..m).map(|i| 2. * c[i * m + i].ln()).sum();
    let r: Vec<f64> = o.bins.iter().map(|b| b.r).collect();
    let cr = chol_solve_lower(m, &c, &r);
    let cj: Vec<Vec<f64>> =
        (0..k).map(|t| chol_solve_lower(m, &c, &o.bins.iter().map(|b| b.j[t]).collect::<Vec<_>>())).collect();
    let cross = |t: usize, v: &[f64]| -> f64 { o.bins.iter().zip(v).map(|(b, x)| b.j[t] * x).sum() };
    let g: Vec<f64> = (0..k).map(|t| cross(t, &cr)).collect();
    let mut a = vec![0.; k * k];
    for s in 0..k {
        for t in 0..=s {
            a[s * k + t] = cross(s, &cj[t]);
        }
    }
    if !cholesky_lower_inplace(k, &mut a) {
        return f64::INFINITY;
    }
    ll += (0..k).map(|i| 2. * a[i * k + i].ln()).sum::<f64>();
    let x = chol_solve_lower(k, &a, &g);
    let q: f64 = r.iter().zip(&cr).map(|(a, b)| a * b).sum::<f64>()
        - x.iter().zip(&g).map(|(a, b)| a * b).sum::<f64>();
    0.5 * (ll + q)
}

/// One surface that informs the pooled model.
struct Evidence {
    o: Binned,
    d: Vec<f64>,
    white: f64,
}

/// Largest correlated variance, relative to the observed one. Beyond it the amplitude is an
/// extrapolation of power that the surfaces are too small to show.
const MOST_HIDDEN: f64 = 6.;

/// The best supported surfaces of typical roughness. A surface far rougher than the rest has
/// usually caught clutter; its own covariance is raised later by `Noise::at_least`.
fn evidence(fits: &[(&[Row], usize)], tiny: f64) -> Vec<Evidence> {
    let mut order: Vec<usize> = (0..fits.len()).filter(|i| fits[*i].0.len() >= 200).collect();
    order.sort_by_key(|i| std::cmp::Reverse(fits[*i].0.len()));
    order.truncate(12);
    let small: Vec<Binned> =
        order.par_iter_min(1).map(|i| bin(fits[*i].0, fits[*i].1, 50).without_sparse_bins()).collect();
    let mut small: Vec<Binned> = small.into_iter().filter(|o| o.bins.len() >= o.k + 8).collect();
    let typical = median(&mut small.iter().map(|o| o.rms).collect::<Vec<_>>());
    small.retain(|o| o.rms <= 2. * typical);
    small
        .into_iter()
        .map(|o| Evidence { d: distances(&o), white: o.white().unwrap_or(o.rms * o.rms).max(tiny), o })
        .collect()
}

/// Pooled noise model over the best supported fits. `floor` is the smallest credible sigma.
pub fn estimate(fits: &[(&[Row], usize)], floor: f64) -> Noise {
    let small = evidence(fits, floor * floor);
    let tiny = floor * floor;
    if small.is_empty() {
        let own = rms(fits.iter().flat_map(|f| f.0.iter().map(|r| r.r)));
        return Noise { white: (own * own).max(tiny), corr: 0., len: 0., kernel: Kernel::White };
    }
    let total = (small.iter().map(|e| e.o.rms * e.o.rms).sum::<f64>() / small.len() as f64).max(tiny);
    let (ss, dof) = small.iter().fold((0., 0.), |(a, b), e| (a + e.o.within.0, b + e.o.within.1));
    let white = if dof > 0. { ss / dof } else { total }.max(tiny);
    let base = Noise { white, corr: 0., len: 0., kernel: Kernel::White };
    let jitter = 1e-6 * total;
    let eval = |grid: &[Noise]| -> Vec<f64> {
        grid.par_iter_min(2)
            .map(|n| small.iter().map(|e| reml(&e.o, &Noise { white: e.white, ..*n }, &e.d, jitter)).sum())
            .collect()
    };
    let argmin = |v: &[f64]| (0..v.len()).min_by(|a, b| v[*a].total_cmp(&v[*b])).unwrap_or(0);
    let span = median(&mut small.iter().map(|e| e.o.span).collect::<Vec<_>>());
    let count: usize = small.iter().map(|e| e.o.bins.len()).sum();
    let (shortest, longest) = (0.04 * span, 0.04 * span * 1.5f64.powi(9));
    let most = MOST_HIDDEN * total;
    // A penalty in the spirit of BIC for the two extra parameters.
    let mut best = eval(&[base])[0] - (count.max(10) as f64).ln() - 3.;
    let mut chosen = base;
    for kernel in [Kernel::Gaussian, Kernel::Matern] {
        let mut grid = vec![];
        for i in 0..10 {
            let len = shortest * 1.5f64.powi(i);
            for j in 0..10 {
                grid.push(Noise { white, corr: (total * 0.05 * 1.7f64.powi(j)).min(most), len, kernel });
            }
        }
        let ll = eval(&grid);
        let g = argmin(&ll);
        let (mut m, mut l) = (grid[g], ll[g]);
        for st in [1.25, 1.1] {
            for _ in 0..3 {
                let mut around = vec![];
                for a in [1. / st, 1., st] {
                    for b in [1. / st, 1., st] {
                        if a != 1. || b != 1. {
                            let corr = (m.corr * a * a).min(most);
                            around.push(Noise { corr, len: (m.len * b).clamp(shortest, longest), ..m });
                        }
                    }
                }
                let v = eval(&around);
                let h = argmin(&v);
                if v[h] >= l {
                    break;
                }
                (m, l) = (around[h], v[h]);
            }
        }
        if l < best {
            (best, chosen) = (l, m);
        }
    }
    chosen
}

/// Sandwich covariance (J'WJ)^-1 J'WCWJ (J'WJ)^-1 of the least-squares fit.
pub fn sandwich(o: &Binned, n: &Noise) -> Option<Vec<f64>> {
    let k = o.k;
    let mut eq = Normal::new(k);
    o.bins.iter().for_each(|b| eq.add(&b.j, 0., b.w));
    for t in 0..k {
        eq.a[t * k + t] = eq.a[t * k + t] * (1. + 1e-10) + 1e-12;
    }
    let mut a = eq.a.clone();
    if !cholesky_lower_inplace(k, &mut a) {
        return None;
    }
    let inv = inverse(k, &a)?;
    let mut meat = vec![0.; k * k];
    for (i, bi) in o.bins.iter().enumerate() {
        let mut acc = [0.; K];
        for t in 0..k {
            acc[t] = n.white * bi.w * bi.j[t];
        }
        if n.corr > 0. {
            for (j, bj) in o.bins.iter().enumerate() {
                let v = sub(&bi.p, &bj.p);
                let c = n.cov(if i == j { 0. } else { dot(&v, &v) }) * bi.w * bj.w;
                for t in 0..k {
                    acc[t] += c * bj.j[t];
                }
            }
        }
        for s in 0..k {
            for t in 0..k {
                meat[s * k + t] += bi.j[s] * acc[t];
            }
        }
    }
    Some(matmul(k, &matmul(k, &inv, &meat), &inv))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Rng;
    use std::f64::consts::TAU;

    fn surface(rng: &mut Rng, scale: f64) -> Vec<Row> {
        let waves: Vec<[f64; 3]> =
            (0..48).map(|_| [rng.gauss() / 2., rng.gauss() / 2., rng.range(0., TAU)]).collect();
        (0..2000)
            .map(|_| {
                let (u, v) = (rng.range(-5., 5.), rng.range(-5., 5.));
                let field: f64 = waves.iter().map(|w| (w[0] * u + w[1] * v + w[2]).cos()).sum();
                let r = scale * (0.01 * rng.gauss() + 0.03 * field / 24f64.sqrt());
                Row { p: [u, v, 0.], r, j: [1., u, v, 0., 0., 0.], group: 0, uv: [u, v] }
            })
            .collect()
    }

    #[test]
    fn one_rough_surface_leaves_the_pooled_model_alone() {
        let mut rng = Rng::new(5);
        let mut all: Vec<Vec<Row>> = (0..8).map(|_| surface(&mut rng, 1.)).collect();
        let pooled =
            |all: &[Vec<Row>]| estimate(&all.iter().map(|r| (r.as_slice(), 3)).collect::<Vec<_>>(), 1e-4);
        let clean = pooled(&all);
        assert!((0.015..0.06).contains(&clean.corr.sqrt()), "{clean:?}");
        all.push(surface(&mut rng, 10.));
        let mixed = pooled(&all);
        assert!((mixed.corr / clean.corr - 1.).abs() < 1e-9, "{mixed:?}");
    }
}
