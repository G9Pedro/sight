//! Normal equations for shared parameters and one 2D offset per view. Offsets
//! are eliminated per view, so cost grows linearly with the number of views.
use super::math::{dot2, mat3, pinv, scale_sym, spd_inverse, spd_solve, Sym2};
use super::observe::{ViewObs, ViewState};
use crate::geom::{dot, V2, V3};
use crate::linalg::{mat_sym_eig, Mat};

const GAUGE_SHARE: f64 = 0.8;

pub(super) struct Block<'s, 'a> {
    pub obs: &'s ViewObs<'a>,
    /// Information of the offset.
    pub info: Sym2,
    cross: Vec<V2>,
    rhs: V2,
    /// Map from world translation at the center to image shift.
    pub gauge: [V3; 2],
    pub lambda: f64,
    offset: V2,
}

pub(super) struct System<'s, 'a> {
    pub p: usize,
    /// Data information on parameters.
    pub h: Mat,
    b: Vec<f64>,
    pub blocks: Vec<Block<'s, 'a>>,
}

pub(super) fn accumulate<'s, 'a>(
    p: usize,
    views: &[ViewState],
    obs: &'s [ViewObs<'a>],
    gauges: &[[V3; 2]],
) -> System<'s, 'a> {
    let mut h = Mat::zeros(p);
    let mut b = vec![0.0; p];
    let mut blocks = Vec::new();
    for o in obs.iter().filter(|o| o.live()) {
        let vs = &views[o.index];
        let (mut info, mut cross, mut rhs) = ([0.0; 3], vec![[0.0; 2]; p], [0.0; 2]);
        for (k, w) in o.weighted() {
            let ([nx, ny], r) = (o.nrm[k], o.r[k]);
            info[0] += w * nx * nx;
            info[1] += w * nx * ny;
            info[2] += w * ny * ny;
            rhs[0] += w * nx * r;
            rhs[1] += w * ny * r;
            let row = o.row(k, p);
            for (i, &ji) in row.iter().enumerate() {
                if ji == 0.0 {
                    continue;
                }
                let wj = w * ji;
                b[i] += wj * r;
                cross[i][0] += wj * nx;
                cross[i][1] += wj * ny;
                for (acc, jj) in h.a[i * p..=i * p + i].iter_mut().zip(row) {
                    *acc += wj * jj;
                }
            }
        }
        blocks.push(Block {
            obs: o,
            info: Sym2(info),
            cross,
            rhs,
            gauge: gauges[o.index],
            lambda: 1.0 / (vs.pose_sigma * vs.pose_sigma),
            offset: vs.offset,
        });
    }
    for i in 0..p {
        for j in i + 1..p {
            h.a[i * p + j] = h.a[j * p + i];
        }
    }
    System { p, h, b, blocks }
}

impl System<'_, '_> {
    /// Inflation of the pose prior when the fitted offsets exceed it.
    pub(super) fn pose_scale(&self) -> f64 {
        let (mut chi, mut dof) = (0.0, 0usize);
        for bl in &self.blocks {
            // Only directions the edges determine say anything about pose error.
            for (info, off) in [bl.info.0[0], bl.info.0[2]].into_iter().zip(bl.offset) {
                let share = info / (info + bl.lambda);
                if share >= 0.5 {
                    chi += off * off * bl.lambda / share;
                    dof += 1;
                }
            }
        }
        if dof >= 6 {
            (chi / (dof - 3) as f64).sqrt().max(1.0)
        } else {
            1.0
        }
    }

    pub(super) fn widen_pose(&mut self, s: f64) {
        for bl in &mut self.blocks {
            bl.lambda /= s * s;
        }
    }
}

pub(super) struct Eliminated {
    inv: Sym2,
    /// Offset step before the parameter step.
    free: V2,
    /// Per parameter, cross term times `inv`.
    pub w: Vec<V2>,
}

pub(super) struct Reduced {
    /// Marginal information on parameters, priors excluded.
    pub s: Mat,
    rhs: Vec<f64>,
    pub blocks: Vec<Eliminated>,
}

pub(super) fn reduce(sys: &System) -> Reduced {
    let p = sys.p;
    let (mut s, mut rhs) = (sys.h.clone(), sys.b.clone());
    let mut blocks = Vec::with_capacity(sys.blocks.len());
    for bl in &sys.blocks {
        let inv = bl.info.inverse(bl.lambda);
        let e = [bl.rhs[0] - bl.lambda * bl.offset[0], bl.rhs[1] - bl.lambda * bl.offset[1]];
        let w: Vec<V2> = bl.cross.iter().map(|c| inv.apply(*c)).collect();
        for i in 0..p {
            if bl.cross[i] == [0.0; 2] {
                continue;
            }
            rhs[i] -= dot2(w[i], e);
            for (acc, c) in s.a[i * p..(i + 1) * p].iter_mut().zip(&bl.cross) {
                *acc -= dot2(w[i], *c);
            }
        }
        blocks.push(Eliminated { inv, free: inv.apply(e), w });
    }
    Reduced { s, rhs, blocks }
}

impl Block<'_, '_> {
    /// Constraint column of this view for one gauge direction.
    pub(super) fn gauge_col(&self, dir: &V3) -> V2 {
        [dot(&self.gauge[0], dir), dot(&self.gauge[1], dir)]
    }
}

pub(super) struct Solved {
    pub dx: Vec<f64>,
    pub doff: Vec<V2>,
    /// Covariance of parameters conditional on the gauge, when requested.
    pub cov: Option<Mat>,
}

pub(super) struct Prior<'p> {
    pub precision: &'p [f64],
    pub rhs: &'p [f64],
}

/// Solves the reduced system with priors and the inner constraint that the
/// offsets carry no net translation along `gauge`. The constraint is enforced
/// through its Schur complement on the Lagrange multipliers.
pub(super) fn solve_reduced(
    sys: &System,
    red: &Reduced,
    prior: &Prior,
    gauge: &[V3],
    damping: f64,
    want_cov: bool,
) -> Option<Solved> {
    let (p, g) = (sys.p, gauge.len());
    let (mut m, mut rhs) = (red.s.clone(), red.rhs.clone());
    for (i, r) in rhs.iter_mut().enumerate() {
        let d = m.at(i, i) + prior.precision[i];
        m.set(i, i, d + damping * d.max(1e-12) + 1e-12);
        *r += prior.rhs[i];
    }
    let cols: Vec<Vec<V2>> =
        sys.blocks.iter().map(|bl| gauge.iter().map(|d| bl.gauge_col(d)).collect()).collect();
    let mut q = Mat::zeros(g);
    let mut coupling = vec![0.0; p * g];
    let mut c0 = vec![0.0; g];
    for ((bl, el), c) in sys.blocks.iter().zip(&red.blocks).zip(&cols) {
        let at = [bl.offset[0] + el.free[0], bl.offset[1] + el.free[1]];
        for a in 0..g {
            c0[a] += dot2(c[a], at);
            for (b, cb) in c.iter().enumerate() {
                q.add(a, b, dot2(c[a], el.inv.apply(*cb)));
            }
            for (i, w) in el.w.iter().enumerate() {
                coupling[i * g + a] += dot2(*w, c[a]);
            }
        }
    }
    // doff = free - W^T dx - inv C mu, with mu = Q^-1 (c0 - R^T dx).
    let qi = pinv(&q, 1e-10);
    if g > 0 {
        let scaled: Vec<Vec<f64>> = coupling.chunks_exact(g).map(|r| qi.mul_vec(r)).collect();
        for (i, ri) in scaled.iter().enumerate() {
            rhs[i] += ri.iter().zip(&c0).map(|(a, b)| a * b).sum::<f64>();
            for (j, rj) in coupling.chunks_exact(g).enumerate() {
                m.add(i, j, ri.iter().zip(rj).map(|(a, b)| a * b).sum());
            }
        }
    }
    let (dx, cov) = if want_cov {
        let cov = spd_inverse(&m)?;
        (cov.mul_vec(&rhs), Some(cov))
    } else {
        (spd_solve(&m, &rhs)?, None)
    };
    for (i, d) in dx.iter().enumerate() {
        for a in 0..g {
            c0[a] -= coupling[i * g + a] * d;
        }
    }
    let mu = qi.mul_vec(&c0);
    let doff = red
        .blocks
        .iter()
        .zip(&cols)
        .map(|(el, c)| {
            let mut d = el.free;
            for (w, s) in el.w.iter().zip(&dx) {
                d[0] -= w[0] * s;
                d[1] -= w[1] * s;
            }
            let mut pull = [0.0; 2];
            for (ca, ma) in c.iter().zip(&mu) {
                pull[0] += ca[0] * ma;
                pull[1] += ca[1] * ma;
            }
            let pull = el.inv.apply(pull);
            [d[0] - pull[0], d[1] - pull[1]]
        })
        .collect();
    Some(Solved { dx, doff, cov })
}

pub(super) struct Response {
    /// Parameter change that absorbs a world translation of the target.
    pub map: Vec<V3>,
    /// Directions along which the free parameters can stand in for the offsets.
    pub gauge: Vec<V3>,
}

pub(super) fn translation_response(sys: &System) -> Response {
    let p = sys.p;
    let mut x = vec![[0.0; 3]; p];
    let mut gram = [0.0; 9];
    for bl in &sys.blocks {
        let o = bl.obs;
        for (k, w) in o.weighted() {
            let t: V3 = std::array::from_fn(|a| o.nrm[k][0] * bl.gauge[0][a] + o.nrm[k][1] * bl.gauge[1][a]);
            for a in 0..3 {
                for b in 0..3 {
                    gram[3 * a + b] += w * t[a] * t[b];
                }
            }
            for (xi, j) in x.iter_mut().zip(o.row(k, p)) {
                let wj = w * j;
                for a in 0..3 {
                    xi[a] += wj * t[a];
                }
            }
        }
    }
    // Equilibrated pseudo-inverse so mixed units do not matter.
    let d: Vec<f64> =
        (0..p).map(|i| sys.h.at(i, i)).map(|v| if v > 0.0 { 1.0 / v.sqrt() } else { 0.0 }).collect();
    let inv = pinv(&scale_sym(&sys.h, &d), 1e-9);
    let mut map = vec![[0.0; 3]; p];
    for a in 0..3 {
        let col: Vec<f64> = x.iter().zip(&d).map(|(xi, d)| xi[a] * d).collect();
        for (i, v) in inv.mul_vec(&col).into_iter().enumerate() {
            map[i][a] = v * d[i];
        }
    }
    let mut fit = [0.0; 9];
    for (xi, mi) in x.iter().zip(&map) {
        for a in 0..3 {
            for b in 0..3 {
                fit[3 * a + b] += xi[a] * mi[b];
            }
        }
    }
    Response { map, gauge: choose_gauge(&gram, &fit) }
}

/// A direction the model pins itself, such as height over a fixed base, is
/// left to the data.
fn choose_gauge(gram: &[f64; 9], fit: &[f64; 9]) -> Vec<V3> {
    let (values, vectors) = mat_sym_eig(&mat3(gram));
    let max = values.last().copied().unwrap_or(0.0);
    // Whitening transform of the observable translation subspace.
    let white: Vec<V3> = values
        .iter()
        .zip(&vectors)
        .filter(|(v, _)| max > 0.0 && **v > 1e-6 * max)
        .map(|(v, u)| std::array::from_fn(|a| u[a] / v.sqrt()))
        .collect();
    let fit = mat3(fit);
    let mut share = Mat::zeros(white.len());
    for (j, t) in white.iter().enumerate() {
        let ft = fit.mul_vec(t);
        let ft = [ft[0], ft[1], ft[2]];
        for (i, s) in white.iter().enumerate() {
            share.set(i, j, dot(s, &ft));
        }
    }
    let (values, vectors) = mat_sym_eig(&share);
    values
        .iter()
        .zip(&vectors)
        .filter(|(v, _)| **v > GAUGE_SHARE)
        .map(|(_, u)| std::array::from_fn(|a| white.iter().zip(u).map(|(t, c)| t[a] * c).sum()))
        .collect()
}
