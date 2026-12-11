use crate::auto_types::{IngestedPacket, SparseModel};
use crate::geom::{mul3, rodrigues};
use crate::linalg::{chol_inverse, chol_solve, chol_solve_lower, cholesky_lower_inplace, cholesky_ridged, Mat, SparseBlockSym};
use rayon::prelude::*;

pub const LENS_PARAMS: usize = 7;
const LENS_FULL: usize = 8;
const BEHIND_PENALTY: f64 = 1e4;

#[derive(Clone, Debug)]
pub struct BaCamera {
    pub r: [f64; 9],
    pub t: [f64; 3],
    pub lens: usize,
    pub fixed: bool,
    pub fixed_t: [bool; 3],
}

#[derive(Clone, Debug)]
pub struct BaLens {
    pub p: [f64; 7],
    pub free: [bool; 7],
    pub prior: [f64; 7],
    pub sigma: [f64; 7],
    pub aspect: f64,
    pub aspect_free: bool,
    pub aspect_prior: f64,
    pub aspect_sigma: f64,
}

impl BaLens {
    pub fn fixed(p: [f64; 7]) -> BaLens {
        BaLens {
            p,
            free: [false; 7],
            prior: p,
            sigma: [0.0; 7],
            aspect: 1.0,
            aspect_free: false,
            aspect_prior: 1.0,
            aspect_sigma: 0.0,
        }
    }

    pub fn fixed_with_aspect(p: [f64; 7], aspect: f64) -> BaLens {
        let a = if aspect > 0.0 && aspect.is_finite() { aspect } else { 1.0 };
        BaLens {
            p,
            free: [false; 7],
            prior: p,
            sigma: [0.0; 7],
            aspect: a,
            aspect_free: false,
            aspect_prior: a,
            aspect_sigma: 0.0,
        }
    }

    #[inline]
    pub fn fy(&self) -> f64 {
        self.p[0] * self.aspect
    }

    #[inline]
    pub fn param(&self, k: usize) -> f64 {
        if k < 7 { self.p[k] } else { self.aspect }
    }

    #[inline]
    pub fn is_free(&self, k: usize) -> bool {
        if k < 7 { self.free[k] } else { self.aspect_free }
    }

    #[inline]
    pub fn prior_at(&self, k: usize) -> f64 {
        if k < 7 { self.prior[k] } else { self.aspect_prior }
    }

    #[inline]
    pub fn sigma_at(&self, k: usize) -> f64 {
        if k < 7 { self.sigma[k] } else { self.aspect_sigma }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BaObs {
    pub cam: usize,
    pub point: usize,
    pub px: [f64; 2],
}

#[derive(Clone, Debug, Default)]
pub struct BaProblem {
    pub cameras: Vec<BaCamera>,
    pub lenses: Vec<BaLens>,
    pub points: Vec<[f64; 3]>,
    pub obs: Vec<BaObs>,
}

#[derive(Clone, Copy, Debug)]
pub struct BaOptions {
    pub max_iters: usize,
    pub huber_px: f64,
    pub rel_tol: f64,
}

impl Default for BaOptions {
    fn default() -> BaOptions {
        BaOptions { max_iters: 30, huber_px: 2.0, rel_tol: 1e-7 }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum RobustLoss {
    Huber(f64),
    Cauchy(f64),
}

impl RobustLoss {
    #[inline]
    fn scale(self) -> f64 {
        match self {
            RobustLoss::Huber(h) | RobustLoss::Cauchy(h) => h.max(1e-6),
        }
    }

    #[inline]
    fn rho(self, e2: f64) -> f64 {
        match self {
            RobustLoss::Huber(h) => {
                let h = h.max(1e-6);
                let h2 = h * h;
                if e2 <= h2 {
                    e2
                } else {
                    2.0 * h * e2.sqrt() - h2
                }
            }
            RobustLoss::Cauchy(c) => {
                let c2 = (c * c).max(1e-12);
                c2 * (1.0 + e2 / c2).ln()
            }
        }
    }

    #[inline]
    fn weight(self, e2: f64) -> f64 {
        match self {
            RobustLoss::Huber(h) => {
                let h = h.max(1e-6);
                let h2 = h * h;
                if e2 <= h2 {
                    1.0
                } else {
                    h / e2.sqrt()
                }
            }
            RobustLoss::Cauchy(c) => {
                let c2 = (c * c).max(1e-12);
                1.0 / (1.0 + e2 / c2)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BaSummary {
    pub initial_rms_px: f64,
    pub final_rms_px: f64,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub iterations: usize,
}

#[inline]
pub fn distort(l: &[f64; 7], x: f64, y: f64) -> [f64; 2] {
    let r2 = x * x + y * y;
    let rad = 1.0 + l[3] * r2 + l[4] * r2 * r2;
    [
        x * rad + 2.0 * l[5] * x * y + l[6] * (r2 + 2.0 * x * x),
        y * rad + l[5] * (r2 + 2.0 * y * y) + 2.0 * l[6] * x * y,
    ]
}

pub fn undistort_aspect(l: &[f64; 7], aspect: f64, px: [f64; 2]) -> [f64; 2] {
    let fx = l[0];
    let fy = fx * if aspect > 0.0 && aspect.is_finite() { aspect } else { 1.0 };
    let xd = (px[0] - l[1]) / fx;
    let yd = (px[1] - l[2]) / fy;
    let (k1, k2, p1, p2) = (l[3], l[4], l[5], l[6]);
    if k1 == 0.0 && k2 == 0.0 && p1 == 0.0 && p2 == 0.0 {
        return [xd, yd];
    }
    let (mut x, mut y) = (xd, yd);
    for _ in 0..16 {
        let r2 = x * x + y * y;
        let rad = 1.0 + k1 * r2 + k2 * r2 * r2;
        let drad = k1 + 2.0 * k2 * r2;
        let fx_v = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd;
        let fy_v = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd;
        let j00 = rad + 2.0 * x * x * drad + 2.0 * p1 * y + 6.0 * p2 * x;
        let j01 = 2.0 * x * y * drad + 2.0 * p1 * x + 2.0 * p2 * y;
        let j11 = rad + 2.0 * y * y * drad + 6.0 * p1 * y + 2.0 * p2 * x;
        let det = j00 * j11 - j01 * j01;
        if det.abs() < 1e-14 || !det.is_finite() {
            break;
        }
        let mut dx = (j11 * fx_v - j01 * fy_v) / det;
        let mut dy = (-j01 * fx_v + j00 * fy_v) / det;
        let step = dx.hypot(dy);
        if step > 0.5 {
            let s = 0.5 / step;
            dx *= s;
            dy *= s;
        }
        x -= dx;
        y -= dy;
        if step < 1e-13 {
            break;
        }
    }
    let r2_in = xd * xd + yd * yd;
    let r2_out = x * x + y * y;
    if x.is_finite() && y.is_finite() && r2_out <= 25.0 * (r2_in + 1.0) {
        [x, y]
    } else {
        [xd, yd]
    }
}

pub fn undistort(l: &[f64; 7], px: [f64; 2]) -> [f64; 2] {
    undistort_aspect(l, 1.0, px)
}

#[inline]
pub fn project_px_aspect(r: &[f64; 9], t: &[f64; 3], l: &[f64; 7], aspect: f64, x: &[f64; 3]) -> Option<[f64; 2]> {
    let xc = [
        r[0] * x[0] + r[1] * x[1] + r[2] * x[2] + t[0],
        r[3] * x[0] + r[4] * x[1] + r[5] * x[2] + t[1],
        r[6] * x[0] + r[7] * x[1] + r[8] * x[2] + t[2],
    ];
    if !(xc[2] > 1e-9) {
        return None;
    }
    let d = distort(l, xc[0] / xc[2], xc[1] / xc[2]);
    let fy = l[0] * if aspect > 0.0 && aspect.is_finite() { aspect } else { 1.0 };
    Some([l[1] + l[0] * d[0], l[2] + fy * d[1]])
}

#[inline]
pub fn project_px(r: &[f64; 9], t: &[f64; 3], l: &[f64; 7], x: &[f64; 3]) -> Option<[f64; 2]> {
    project_px_aspect(r, t, l, 1.0, x)
}

#[inline]
pub fn project_px_lens(r: &[f64; 9], t: &[f64; 3], l: &BaLens, x: &[f64; 3]) -> Option<[f64; 2]> {
    project_px_aspect(r, t, &l.p, l.aspect, x)
}

#[inline]
fn linearize_obs(
    cam: &BaCamera,
    lens: &BaLens,
    x: &[f64; 3],
    px: &[f64; 2],
    loss: RobustLoss,
) -> Option<([f64; 2], f64, [[f64; 6]; 2], [[f64; 8]; 2], [[f64; 3]; 2])> {
    let r = &cam.r;
    let rx = [
        r[0] * x[0] + r[1] * x[1] + r[2] * x[2],
        r[3] * x[0] + r[4] * x[1] + r[5] * x[2],
        r[6] * x[0] + r[7] * x[1] + r[8] * x[2],
    ];
    let xc = [rx[0] + cam.t[0], rx[1] + cam.t[1], rx[2] + cam.t[2]];
    if !(xc[2] > 1e-9) {
        return None;
    }
    let iz = 1.0 / xc[2];
    let xn = xc[0] * iz;
    let yn = xc[1] * iz;
    let l = &lens.p;
    let fx = l[0];
    let asp = lens.aspect;
    let fy = fx * asp;
    let (k1, k2, p1, p2) = (l[3], l[4], l[5], l[6]);
    let r2 = xn * xn + yn * yn;
    let r4 = r2 * r2;
    let rad = 1.0 + k1 * r2 + k2 * r4;
    let drad = k1 + 2.0 * k2 * r2;
    let dxp = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
    let dyp = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
    let res = [l[1] + fx * dxp - px[0], l[2] + fy * dyp - px[1]];
    if !res[0].is_finite() || !res[1].is_finite() {
        return None;
    }
    let e2 = res[0] * res[0] + res[1] * res[1];
    let w = loss.weight(e2);
    let a = rad + 2.0 * xn * xn * drad + 2.0 * p1 * yn + 6.0 * p2 * xn;
    let b = 2.0 * xn * yn * drad + 2.0 * p1 * xn + 2.0 * p2 * yn;
    let d = rad + 2.0 * yn * yn * drad + 6.0 * p1 * yn + 2.0 * p2 * xn;
    let dn0 = [iz, 0.0, -xn * iz];
    let dn1 = [0.0, iz, -yn * iz];
    let duc0 = [
        fx * (a * dn0[0] + b * dn1[0]),
        fx * (a * dn0[1] + b * dn1[1]),
        fx * (a * dn0[2] + b * dn1[2]),
    ];
    let duc1 = [
        fy * (b * dn0[0] + d * dn1[0]),
        fy * (b * dn0[1] + d * dn1[1]),
        fy * (b * dn0[2] + d * dn1[2]),
    ];
    let mut jc = [[0.0; 6]; 2];
    let mut jp = [[0.0; 3]; 2];
    for (row, g) in [duc0, duc1].iter().enumerate() {
        jc[row][0] = g[2] * rx[1] - g[1] * rx[2];
        jc[row][1] = g[0] * rx[2] - g[2] * rx[0];
        jc[row][2] = g[1] * rx[0] - g[0] * rx[1];
        jc[row][3] = g[0];
        jc[row][4] = g[1];
        jc[row][5] = g[2];
        for k in 0..3 {
            jp[row][k] = g[0] * r[k] + g[1] * r[3 + k] + g[2] * r[6 + k];
        }
    }
    let jl = [
        [dxp, 1.0, 0.0, fx * xn * r2, fx * xn * r4, fx * 2.0 * xn * yn, fx * (r2 + 2.0 * xn * xn), 0.0],
        [asp * dyp, 0.0, 1.0, fy * yn * r2, fy * yn * r4, fy * (r2 + 2.0 * yn * yn), fy * 2.0 * xn * yn, fx * dyp],
    ];
    Some((res, w, jc, jl, jp))
}

pub fn refine_point_3d(
    obs: &[([f64; 9], [f64; 3], [f64; 7], f64, [f64; 2])],
    mut x: [f64; 3],
    iters: usize,
) -> Option<[f64; 3]> {
    if obs.len() < 2 || !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    let eval = |pt: &[f64; 3]| -> Option<f64> {
        let mut s = 0.0;
        for (r, t, l, asp, px) in obs {
            let q = project_px_aspect(r, t, l, *asp, pt)?;
            let du = q[0] - px[0];
            let dv = q[1] - px[1];
            s += du * du + dv * dv;
        }
        s.is_finite().then_some(s)
    };
    let mut cur = eval(&x)?;
    let mut lam = 1e-4;
    for _ in 0..iters {
        let mut h = [0.0; 6];
        let mut g = [0.0; 3];
        for (r, t, l, asp, px) in obs {
            let xc = [
                r[0] * x[0] + r[1] * x[1] + r[2] * x[2] + t[0],
                r[3] * x[0] + r[4] * x[1] + r[5] * x[2] + t[1],
                r[6] * x[0] + r[7] * x[1] + r[8] * x[2] + t[2],
            ];
            if !(xc[2] > 1e-9) {
                return Some(x);
            }
            let iz = 1.0 / xc[2];
            let xn = xc[0] * iz;
            let yn = xc[1] * iz;
            let fx = l[0];
            let fy = fx * if *asp > 0.0 { *asp } else { 1.0 };
            let (k1, k2, p1, p2) = (l[3], l[4], l[5], l[6]);
            let r2 = xn * xn + yn * yn;
            let rad = 1.0 + k1 * r2 + k2 * r2 * r2;
            let drad = k1 + 2.0 * k2 * r2;
            let dxp = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
            let dyp = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
            let res = [l[1] + fx * dxp - px[0], l[2] + fy * dyp - px[1]];
            let a = rad + 2.0 * xn * xn * drad + 2.0 * p1 * yn + 6.0 * p2 * xn;
            let b = 2.0 * xn * yn * drad + 2.0 * p1 * xn + 2.0 * p2 * yn;
            let d = rad + 2.0 * yn * yn * drad + 6.0 * p1 * yn + 2.0 * p2 * xn;
            let g0 = [fx * a * iz, fx * b * iz, -fx * (a * xn + b * yn) * iz];
            let g1 = [fy * b * iz, fy * d * iz, -fy * (b * xn + d * yn) * iz];
            let jp0 = [
                g0[0] * r[0] + g0[1] * r[3] + g0[2] * r[6],
                g0[0] * r[1] + g0[1] * r[4] + g0[2] * r[7],
                g0[0] * r[2] + g0[1] * r[5] + g0[2] * r[8],
            ];
            let jp1 = [
                g1[0] * r[0] + g1[1] * r[3] + g1[2] * r[6],
                g1[0] * r[1] + g1[1] * r[4] + g1[2] * r[7],
                g1[0] * r[2] + g1[1] * r[5] + g1[2] * r[8],
            ];
            h[0] += jp0[0] * jp0[0] + jp1[0] * jp1[0];
            h[1] += jp0[0] * jp0[1] + jp1[0] * jp1[1];
            h[2] += jp0[0] * jp0[2] + jp1[0] * jp1[2];
            h[3] += jp0[1] * jp0[1] + jp1[1] * jp1[1];
            h[4] += jp0[1] * jp0[2] + jp1[1] * jp1[2];
            h[5] += jp0[2] * jp0[2] + jp1[2] * jp1[2];
            for k in 0..3 {
                g[k] += jp0[k] * res[0] + jp1[k] * res[1];
            }
        }
        let mut accepted = false;
        for _ in 0..4 {
            let Some(vi) = damped_inv_sym3(&h, lam) else {
                lam *= 10.0;
                continue;
            };
            let dp = [
                -(vi[0] * g[0] + vi[1] * g[1] + vi[2] * g[2]),
                -(vi[1] * g[0] + vi[3] * g[1] + vi[4] * g[2]),
                -(vi[2] * g[0] + vi[4] * g[1] + vi[5] * g[2]),
            ];
            let nx = [x[0] + dp[0], x[1] + dp[1], x[2] + dp[2]];
            if let Some(c1) = eval(&nx) {
                if c1 < cur {
                    let rel = (cur - c1) / cur.max(1e-30);
                    x = nx;
                    cur = c1;
                    lam = (lam * 0.3).max(1e-9);
                    accepted = rel > 1e-10;
                    break;
                }
            }
            lam *= 10.0;
        }
        if !accepted {
            break;
        }
    }
    Some(x)
}

pub fn obs_errors(p: &BaProblem) -> Vec<f64> {
    p.obs
        .par_iter()
        .map(|o| {
            let c = &p.cameras[o.cam];
            match project_px_lens(&c.r, &c.t, &p.lenses[c.lens], &p.points[o.point]) {
                Some(q) => (q[0] - o.px[0]).hypot(q[1] - o.px[1]),
                None => f64::INFINITY,
            }
        })
        .collect()
}

fn prior_cost(p: &BaProblem) -> f64 {
    let mut s = 0.0;
    for l in &p.lenses {
        for k in 0..LENS_FULL {
            let sig = l.sigma_at(k);
            if l.is_free(k) && sig > 0.0 {
                let d = (l.param(k) - l.prior_at(k)) / sig;
                s += d * d;
            }
        }
    }
    s
}

fn total_cost_weighted(p: &BaProblem, loss: RobustLoss, weights: Option<&[f64]>) -> (f64, f64) {
    let s2 = loss.scale() * loss.scale();
    let (c, sq, n) = p
        .obs
        .par_iter()
        .enumerate()
        .map(|(oi, o)| {
            let ow = weights.and_then(|ws| ws.get(oi).copied()).unwrap_or(1.0);
            let cam = &p.cameras[o.cam];
            match project_px_lens(&cam.r, &cam.t, &p.lenses[cam.lens], &p.points[o.point]) {
                Some(q) => {
                    let e2 = (q[0] - o.px[0]).powi(2) + (q[1] - o.px[1]).powi(2);
                    if e2.is_finite() {
                        (ow * loss.rho(e2), e2, 1.0)
                    } else {
                        (ow * BEHIND_PENALTY * s2, 0.0, 0.0)
                    }
                }
                None => (ow * BEHIND_PENALTY * s2, 0.0, 0.0),
            }
        })
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    (c + prior_cost(p), if n > 0.0 { (sq / n).sqrt() } else { 0.0 })
}

struct CompactLayout {
    n_free: usize,
    cam_col: Vec<[usize; 6]>,
    lens_col: Vec<[usize; LENS_FULL]>,
    block_of_col: Vec<usize>,
    block_dims: Vec<usize>,
    col_in_block: Vec<usize>,
}

fn compact_layout(p: &BaProblem) -> CompactLayout {
    let nc = p.cameras.len();
    let nl = p.lenses.len();
    let mut cam_col = vec![[usize::MAX; 6]; nc];
    let mut lens_col = vec![[usize::MAX; LENS_FULL]; nl];
    let mut block_dims = Vec::with_capacity(nc + nl);
    let mut block_of_col = Vec::new();
    let mut col_in_block = Vec::new();
    let mut cur = 0usize;
    for (ci, c) in p.cameras.iter().enumerate() {
        if c.fixed {
            continue;
        }
        let bi = block_dims.len();
        let mut d = 0usize;
        for k in 0..6 {
            let ok = k < 3 || !c.fixed_t[k - 3];
            if ok {
                cam_col[ci][k] = cur;
                block_of_col.push(bi);
                col_in_block.push(d);
                cur += 1;
                d += 1;
            }
        }
        if d > 0 {
            block_dims.push(d);
        }
    }
    for (li, l) in p.lenses.iter().enumerate() {
        let bi = block_dims.len();
        let mut d = 0usize;
        for k in 0..LENS_FULL {
            if l.is_free(k) {
                lens_col[li][k] = cur;
                block_of_col.push(bi);
                col_in_block.push(d);
                cur += 1;
                d += 1;
            }
        }
        if d > 0 {
            block_dims.push(d);
        }
    }
    CompactLayout {
        n_free: cur,
        cam_col,
        lens_col,
        block_of_col,
        block_dims,
        col_in_block,
    }
}

struct PointCsr {
    off: Vec<usize>,
    obs: Vec<usize>,
}

fn build_point_csr(p: &BaProblem) -> PointCsr {
    let np = p.points.len();
    let mut counts = vec![0usize; np];
    for o in &p.obs {
        counts[o.point] += 1;
    }
    let mut off = vec![0usize; np + 1];
    for i in 0..np {
        off[i + 1] = off[i] + counts[i];
    }
    let mut obs = vec![0usize; p.obs.len()];
    let mut cursor = off[..np].to_vec();
    for (oi, o) in p.obs.iter().enumerate() {
        let dst = cursor[o.point];
        obs[dst] = oi;
        cursor[o.point] += 1;
    }
    PointCsr { off, obs }
}

#[inline]
fn damped_inv_sym3(v: &[f64; 6], lambda: f64) -> Option<[f64; 6]> {
    let scale = (v[0] + v[3] + v[5]).abs().max(1e-12);
    let d00 = v[0] + lambda * v[0].max(1e-9) + 1e-11 * scale;
    let d01 = v[1];
    let d02 = v[2];
    let d11 = v[3] + lambda * v[3].max(1e-9) + 1e-11 * scale;
    let d12 = v[4];
    let d22 = v[5] + lambda * v[5].max(1e-9) + 1e-11 * scale;
    let c00 = d11 * d22 - d12 * d12;
    let c01 = d02 * d12 - d01 * d22;
    let c02 = d01 * d12 - d02 * d11;
    let det = d00 * c00 + d01 * c01 + d02 * c02;
    if !(det.abs() > 1e-300) || !det.is_finite() {
        return None;
    }
    let id = 1.0 / det;
    let c11 = d00 * d22 - d02 * d02;
    let c12 = d01 * d02 - d00 * d12;
    let c22 = d00 * d11 - d01 * d01;
    Some([c00 * id, c01 * id, c02 * id, c11 * id, c12 * id, c22 * id])
}

struct PointLin {
    v: [f64; 6],
    g: [f64; 3],
    cols: Vec<usize>,
    w: Vec<[f64; 3]>,
}

struct LinearizedSystem {
    u_cc: Vec<[f64; 36]>,
    u_cl: Vec<[f64; 6 * LENS_FULL]>,
    u_ll: Vec<[f64; LENS_FULL * LENS_FULL]>,
    g_c: Vec<f64>,
    diag_c: Vec<f64>,
    points: Vec<PointLin>,
    valid_obs: usize,
    weighted_sq: f64,
}

fn linearize_system(
    p: &BaProblem,
    lay: &CompactLayout,
    csr: &PointCsr,
    loss: RobustLoss,
    weights: Option<&[f64]>,
) -> LinearizedSystem {
    let nc = p.cameras.len();
    let nl = p.lenses.len();
    let np = p.points.len();
    let nf = lay.n_free;
    let threads = rayon::current_num_threads().max(1);
    let chunk = np.div_ceil(threads).max(1);

    struct ChunkOut {
        start: usize,
        u_cc: Vec<[f64; 36]>,
        u_cl: Vec<[f64; 6 * LENS_FULL]>,
        u_ll: Vec<[f64; LENS_FULL * LENS_FULL]>,
        g_c: Vec<f64>,
        points: Vec<PointLin>,
        valid_obs: usize,
        weighted_sq: f64,
    }

    let chunks: Vec<ChunkOut> = (0..np)
        .step_by(chunk)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|start| {
            let end = (start + chunk).min(np);
            let mut u_cc = vec![[0.0; 36]; nc];
            let mut u_cl = vec![[0.0; 6 * LENS_FULL]; nc];
            let mut u_ll = vec![[0.0; LENS_FULL * LENS_FULL]; nl];
            let mut g_c = vec![0.0; nf];
            let mut points = Vec::with_capacity(end - start);
            let mut valid_obs = 0usize;
            let mut weighted_sq = 0.0;

            for pt_idx in start..end {
                let s_off = csr.off[pt_idx];
                let e_off = csr.off[pt_idx + 1];
                let mut v = [0.0; 6];
                let mut g = [0.0; 3];
                let mut cols: Vec<usize> = Vec::with_capacity((e_off - s_off) * 6 + LENS_FULL);
                let mut wloc: Vec<[f64; 3]> = Vec::with_capacity(cols.capacity());
                let x = &p.points[pt_idx];

                for &oi in &csr.obs[s_off..e_off] {
                    let o = &p.obs[oi];
                    let cam = &p.cameras[o.cam];
                    let lens = &p.lenses[cam.lens];
                    let Some((res, w_rob, jc, jl, jp)) = linearize_obs(cam, lens, x, &o.px, loss) else {
                        continue;
                    };
                    let ow = weights.and_then(|ws| ws.get(oi).copied()).unwrap_or(1.0);
                    let w = ow * w_rob;
                    valid_obs += 1;
                    weighted_sq += w * (res[0] * res[0] + res[1] * res[1]);

                    v[0] += w * (jp[0][0] * jp[0][0] + jp[1][0] * jp[1][0]);
                    v[1] += w * (jp[0][0] * jp[0][1] + jp[1][0] * jp[1][1]);
                    v[2] += w * (jp[0][0] * jp[0][2] + jp[1][0] * jp[1][2]);
                    v[3] += w * (jp[0][1] * jp[0][1] + jp[1][1] * jp[1][1]);
                    v[4] += w * (jp[0][1] * jp[0][2] + jp[1][1] * jp[1][2]);
                    v[5] += w * (jp[0][2] * jp[0][2] + jp[1][2] * jp[1][2]);
                    for a in 0..3 {
                        g[a] += w * (jp[0][a] * res[0] + jp[1][a] * res[1]);
                    }

                    let cc = &lay.cam_col[o.cam];
                    let lc = &lay.lens_col[cam.lens];
                    let ucc = &mut u_cc[o.cam];
                    let ucl = &mut u_cl[o.cam];
                    let ull = &mut u_ll[cam.lens];

                    for a in 0..6 {
                        let ga = cc[a];
                        if ga == usize::MAX {
                            continue;
                        }
                        let j0a = jc[0][a];
                        let j1a = jc[1][a];
                        g_c[ga] += w * (j0a * res[0] + j1a * res[1]);
                        for b in a..6 {
                            if cc[b] != usize::MAX {
                                let val = w * (j0a * jc[0][b] + j1a * jc[1][b]);
                                ucc[a * 6 + b] += val;
                                if a != b {
                                    ucc[b * 6 + a] += val;
                                }
                            }
                        }
                        for b in 0..LENS_FULL {
                            if lc[b] != usize::MAX {
                                ucl[a * LENS_FULL + b] += w * (j0a * jl[0][b] + j1a * jl[1][b]);
                            }
                        }
                        let wrow = [
                            w * (j0a * jp[0][0] + j1a * jp[1][0]),
                            w * (j0a * jp[0][1] + j1a * jp[1][1]),
                            w * (j0a * jp[0][2] + j1a * jp[1][2]),
                        ];
                        if let Some(pos) = cols.iter().position(|&c| c == ga) {
                            wloc[pos][0] += wrow[0];
                            wloc[pos][1] += wrow[1];
                            wloc[pos][2] += wrow[2];
                        } else {
                            cols.push(ga);
                            wloc.push(wrow);
                        }
                    }

                    for a in 0..LENS_FULL {
                        let ga = lc[a];
                        if ga == usize::MAX {
                            continue;
                        }
                        let j0a = jl[0][a];
                        let j1a = jl[1][a];
                        g_c[ga] += w * (j0a * res[0] + j1a * res[1]);
                        for b in a..LENS_FULL {
                            if lc[b] != usize::MAX {
                                let val = w * (j0a * jl[0][b] + j1a * jl[1][b]);
                                ull[a * LENS_FULL + b] += val;
                                if a != b {
                                    ull[b * LENS_FULL + a] += val;
                                }
                            }
                        }
                        let wrow = [
                            w * (j0a * jp[0][0] + j1a * jp[1][0]),
                            w * (j0a * jp[0][1] + j1a * jp[1][1]),
                            w * (j0a * jp[0][2] + j1a * jp[1][2]),
                        ];
                        if let Some(pos) = cols.iter().position(|&c| c == ga) {
                            wloc[pos][0] += wrow[0];
                            wloc[pos][1] += wrow[1];
                            wloc[pos][2] += wrow[2];
                        } else {
                            cols.push(ga);
                            wloc.push(wrow);
                        }
                    }
                }
                points.push(PointLin { v, g, cols, w: wloc });
            }

            ChunkOut { start, u_cc, u_cl, u_ll, g_c, points, valid_obs, weighted_sq }
        })
        .collect();

    let mut u_cc = vec![[0.0; 36]; nc];
    let mut u_cl = vec![[0.0; 6 * LENS_FULL]; nc];
    let mut u_ll = vec![[0.0; LENS_FULL * LENS_FULL]; nl];
    let mut g_c = vec![0.0; nf];
    let mut points = Vec::with_capacity(np);
    let mut valid_obs = 0usize;
    let mut weighted_sq = 0.0;

    let mut ordered = chunks;
    ordered.sort_by_key(|c| c.start);
    for ch in ordered {
        for i in 0..nc {
            for k in 0..36 {
                u_cc[i][k] += ch.u_cc[i][k];
            }
            for k in 0..6 * LENS_FULL {
                u_cl[i][k] += ch.u_cl[i][k];
            }
        }
        for i in 0..nl {
            for k in 0..LENS_FULL * LENS_FULL {
                u_ll[i][k] += ch.u_ll[i][k];
            }
        }
        for i in 0..nf {
            g_c[i] += ch.g_c[i];
        }
        valid_obs += ch.valid_obs;
        weighted_sq += ch.weighted_sq;
        points.extend(ch.points);
    }

    for (li, lens) in p.lenses.iter().enumerate() {
        for k in 0..LENS_FULL {
            let ga = lay.lens_col[li][k];
            let sig = lens.sigma_at(k);
            if ga != usize::MAX && sig > 0.0 {
                let w = 1.0 / (sig * sig);
                u_ll[li][k * LENS_FULL + k] += w;
                g_c[ga] += w * (lens.param(k) - lens.prior_at(k));
            }
        }
    }

    let mut diag_c = vec![0.0; nf];
    for ci in 0..nc {
        for a in 0..6 {
            let ga = lay.cam_col[ci][a];
            if ga != usize::MAX {
                diag_c[ga] = u_cc[ci][a * 6 + a];
            }
        }
    }
    for li in 0..nl {
        for a in 0..LENS_FULL {
            let ga = lay.lens_col[li][a];
            if ga != usize::MAX {
                diag_c[ga] = u_ll[li][a * LENS_FULL + a];
            }
        }
    }

    LinearizedSystem { u_cc, u_cl, u_ll, g_c, diag_c, points, valid_obs, weighted_sq }
}

fn build_dense_schur(p: &BaProblem, lay: &CompactLayout, lin: &LinearizedSystem, lambda: f64) -> (Vec<f64>, Vec<f64>) {
    let nf = lay.n_free;
    let np = lin.points.len();
    let threads = rayon::current_num_threads().max(1);
    let chunk = np.div_ceil(threads).max(1);

    let parts: Vec<(Vec<f64>, Vec<f64>)> = lin
        .points
        .par_chunks(chunk)
        .map(|pts| {
            let mut s = vec![0.0; nf * nf];
            let mut b = vec![0.0; nf];
            let mut wv: Vec<[f64; 3]> = Vec::new();
            for pt in pts {
                if pt.cols.is_empty() {
                    continue;
                }
                let Some(vi) = damped_inv_sym3(&pt.v, lambda) else { continue };
                let m = pt.cols.len();
                wv.clear();
                for i in 0..m {
                    let wi = pt.w[i];
                    wv.push([
                        wi[0] * vi[0] + wi[1] * vi[1] + wi[2] * vi[2],
                        wi[0] * vi[1] + wi[1] * vi[3] + wi[2] * vi[4],
                        wi[0] * vi[2] + wi[1] * vi[4] + wi[2] * vi[5],
                    ]);
                }
                for i in 0..m {
                    let gi = pt.cols[i];
                    let wvi = wv[i];
                    b[gi] -= wvi[0] * pt.g[0] + wvi[1] * pt.g[1] + wvi[2] * pt.g[2];
                    let row = gi * nf;
                    for j in 0..=i {
                        let gj = pt.cols[j];
                        let v_sub = wvi[0] * pt.w[j][0] + wvi[1] * pt.w[j][1] + wvi[2] * pt.w[j][2];
                        if gi >= gj {
                            s[row + gj] -= v_sub;
                        } else {
                            s[gj * nf + gi] -= v_sub;
                        }
                    }
                }
            }
            (s, b)
        })
        .collect();

    let mut s = vec![0.0; nf * nf];
    let mut b = lin.g_c.clone();

    for ci in 0..p.cameras.len() {
        let cc = &lay.cam_col[ci];
        let lc = &lay.lens_col[p.cameras[ci].lens];
        for a in 0..6 {
            let ga = cc[a];
            if ga == usize::MAX {
                continue;
            }
            for bb in 0..=a {
                let gb = cc[bb];
                if gb != usize::MAX {
                    let (r, c) = if ga >= gb { (ga, gb) } else { (gb, ga) };
                    s[r * nf + c] += lin.u_cc[ci][a * 6 + bb];
                }
            }
            for bb in 0..LENS_FULL {
                let gb = lc[bb];
                if gb != usize::MAX {
                    let (r, c) = if ga >= gb { (ga, gb) } else { (gb, ga) };
                    s[r * nf + c] += lin.u_cl[ci][a * LENS_FULL + bb];
                }
            }
        }
    }
    for li in 0..p.lenses.len() {
        let lc = &lay.lens_col[li];
        for a in 0..LENS_FULL {
            let ga = lc[a];
            if ga == usize::MAX {
                continue;
            }
            for bb in 0..=a {
                let gb = lc[bb];
                if gb != usize::MAX {
                    let (r, c) = if ga >= gb { (ga, gb) } else { (gb, ga) };
                    s[r * nf + c] += lin.u_ll[li][a * LENS_FULL + bb];
                }
            }
        }
    }

    for (ps, pb) in parts {
        for i in 0..nf {
            b[i] += pb[i];
            let base = i * nf;
            for j in 0..=i {
                s[base + j] += ps[base + j];
            }
        }
    }

    for i in 0..nf {
        let d = lin.diag_c[i].max(1e-12);
        s[i * nf + i] += lambda * d + 1e-12;
        for j in 0..i {
            s[j * nf + i] = s[i * nf + j];
        }
    }
    (s, b)
}

fn solve_sparse_schur_pcg(p: &BaProblem, lay: &CompactLayout, lin: &LinearizedSystem, lambda: f64) -> Option<Vec<f64>> {
    let nf = lay.n_free;
    let mut sp = SparseBlockSym::new(&lay.block_dims);
    let mut b = lin.g_c.clone();

    for ci in 0..p.cameras.len() {
        let cc = &lay.cam_col[ci];
        let lc = &lay.lens_col[p.cameras[ci].lens];
        let mut bi_opt = None;
        for a in 0..6 {
            if cc[a] != usize::MAX {
                bi_opt = Some(lay.block_of_col[cc[a]]);
                break;
            }
        }
        if let Some(bi) = bi_opt {
            let di = lay.block_dims[bi];
            let mut blk = vec![0.0; di * di];
            for a in 0..6 {
                let ga = cc[a];
                if ga == usize::MAX {
                    continue;
                }
                let ra = lay.col_in_block[ga];
                for bb in 0..6 {
                    let gb = cc[bb];
                    if gb != usize::MAX {
                        blk[ra * di + lay.col_in_block[gb]] += lin.u_cc[ci][a * 6 + bb];
                    }
                }
            }
            sp.add_block(bi, bi, &blk);

            let mut bl_opt = None;
            for a in 0..LENS_FULL {
                if lc[a] != usize::MAX {
                    bl_opt = Some(lay.block_of_col[lc[a]]);
                    break;
                }
            }
            if let Some(bl) = bl_opt {
                let dl = lay.block_dims[bl];
                let mut blk_cl = vec![0.0; di * dl];
                for a in 0..6 {
                    let ga = cc[a];
                    if ga == usize::MAX {
                        continue;
                    }
                    let ra = lay.col_in_block[ga];
                    for bb in 0..LENS_FULL {
                        let gb = lc[bb];
                        if gb != usize::MAX {
                            blk_cl[ra * dl + lay.col_in_block[gb]] += lin.u_cl[ci][a * LENS_FULL + bb];
                        }
                    }
                }
                sp.add_block(bi, bl, &blk_cl);
            }
        }
    }
    for li in 0..p.lenses.len() {
        let lc = &lay.lens_col[li];
        let mut bl_opt = None;
        for a in 0..LENS_FULL {
            if lc[a] != usize::MAX {
                bl_opt = Some(lay.block_of_col[lc[a]]);
                break;
            }
        }
        if let Some(bl) = bl_opt {
            let dl = lay.block_dims[bl];
            let mut blk = vec![0.0; dl * dl];
            for a in 0..LENS_FULL {
                let ga = lc[a];
                if ga == usize::MAX {
                    continue;
                }
                let ra = lay.col_in_block[ga];
                for bb in 0..LENS_FULL {
                    let gb = lc[bb];
                    if gb != usize::MAX {
                        blk[ra * dl + lay.col_in_block[gb]] += lin.u_ll[li][a * LENS_FULL + bb];
                    }
                }
            }
            sp.add_block(bl, bl, &blk);
        }
    }

    for pt in &lin.points {
        if pt.cols.is_empty() {
            continue;
        }
        let Some(vi) = damped_inv_sym3(&pt.v, lambda) else { continue };
        let m = pt.cols.len();
        let mut wv: Vec<[f64; 3]> = Vec::with_capacity(m);
        for i in 0..m {
            let wi = pt.w[i];
            wv.push([
                wi[0] * vi[0] + wi[1] * vi[1] + wi[2] * vi[2],
                wi[0] * vi[1] + wi[1] * vi[3] + wi[2] * vi[4],
                wi[0] * vi[2] + wi[1] * vi[4] + wi[2] * vi[5],
            ]);
        }
        for i in 0..m {
            let gi = pt.cols[i];
            let bi = lay.block_of_col[gi];
            let ri = lay.col_in_block[gi];
            let di = lay.block_dims[bi];
            b[gi] -= wv[i][0] * pt.g[0] + wv[i][1] * pt.g[1] + wv[i][2] * pt.g[2];
            for j in 0..m {
                let gj = pt.cols[j];
                let bj = lay.block_of_col[gj];
                if bi > bj {
                    continue;
                }
                let cj = lay.col_in_block[gj];
                let dj = lay.block_dims[bj];
                let v_sub = wv[i][0] * pt.w[j][0] + wv[i][1] * pt.w[j][1] + wv[i][2] * pt.w[j][2];
                let entry = sp.blocks.entry((bi, bj)).or_insert_with(|| vec![0.0; di * dj]);
                entry[ri * dj + cj] -= v_sub;
            }
        }
    }

    for i in 0..nf {
        let bi = lay.block_of_col[i];
        let ri = lay.col_in_block[i];
        let di = lay.block_dims[bi];
        let d = lin.diag_c[i].max(1e-12);
        let entry = sp.blocks.entry((bi, bi)).or_insert_with(|| vec![0.0; di * di]);
        entry[ri * di + ri] += lambda * d + 1e-12;
    }

    let neg_b: Vec<f64> = b.iter().map(|v| -v).collect();
    sp.pcg_solve(&neg_b, 350, 1e-8)
}

fn solve_step(p: &BaProblem, lay: &CompactLayout, lin: &LinearizedSystem, lambda: f64) -> Option<Vec<f64>> {
    let nf = lay.n_free;
    if nf == 0 {
        return Some(vec![]);
    }
    if nf > 640 {
        return solve_sparse_schur_pcg(p, lay, lin, lambda);
    }
    let (mut s, b) = build_dense_schur(p, lay, lin, lambda);
    let neg_b: Vec<f64> = b.iter().map(|v| -v).collect();
    if cholesky_lower_inplace(nf, &mut s) {
        let dc = chol_solve_lower(nf, &s, &neg_b);
        return dc.iter().all(|v| v.is_finite()).then_some(dc);
    }
    let (s2, _) = build_dense_schur(p, lay, lin, lambda);
    let (l, _) = cholesky_ridged(&Mat { n: nf, a: s2 })?;
    let dc = chol_solve(&l, &neg_b);
    dc.iter().all(|v| v.is_finite()).then_some(dc)
}

fn apply_compact_step(
    p: &BaProblem,
    lay: &CompactLayout,
    lin: &LinearizedSystem,
    dc: &[f64],
    lambda: f64,
) -> (BaProblem, f64) {
    let mut q = p.clone();
    for (ci, c) in q.cameras.iter_mut().enumerate() {
        if c.fixed {
            continue;
        }
        let cc = &lay.cam_col[ci];
        let w = [
            if cc[0] != usize::MAX { dc[cc[0]] } else { 0.0 },
            if cc[1] != usize::MAX { dc[cc[1]] } else { 0.0 },
            if cc[2] != usize::MAX { dc[cc[2]] } else { 0.0 },
        ];
        c.r = mul3(&rodrigues(&w), &c.r);
        for k in 0..3 {
            if cc[3 + k] != usize::MAX {
                c.t[k] += dc[cc[3 + k]];
            }
        }
    }
    for (li, lens) in q.lenses.iter_mut().enumerate() {
        let lc = &lay.lens_col[li];
        for k in 0..7 {
            if lc[k] != usize::MAX {
                lens.p[k] += dc[lc[k]];
            }
        }
        if lc[7] != usize::MAX {
            lens.aspect = (lens.aspect + dc[lc[7]]).clamp(0.5, 2.0);
        }
        if !(lens.p[0] > 1.0) {
            lens.p[0] = p.lenses[li].p[0];
        }
    }

    let mut pred_c = 0.0;
    for i in 0..lay.n_free {
        let d = lin.diag_c[i].max(1e-12);
        pred_c += dc[i] * ((lambda * d + 1e-12) * dc[i] - lin.g_c[i]);
    }

    let pt_out: Vec<(Option<[f64; 3]>, f64)> = lin
        .points
        .par_iter()
        .map(|pt| {
            let Some(vi) = damped_inv_sym3(&pt.v, lambda) else {
                return (None, 0.0);
            };
            let mut rhs = [-pt.g[0], -pt.g[1], -pt.g[2]];
            for (i, &gi) in pt.cols.iter().enumerate() {
                let dci = dc[gi];
                rhs[0] -= pt.w[i][0] * dci;
                rhs[1] -= pt.w[i][1] * dci;
                rhs[2] -= pt.w[i][2] * dci;
            }
            let dp = [
                vi[0] * rhs[0] + vi[1] * rhs[1] + vi[2] * rhs[2],
                vi[1] * rhs[0] + vi[3] * rhs[1] + vi[4] * rhs[2],
                vi[2] * rhs[0] + vi[4] * rhs[1] + vi[5] * rhs[2],
            ];
            if !dp.iter().all(|v| v.is_finite()) {
                return (None, 0.0);
            }
            let scale = (pt.v[0] + pt.v[3] + pt.v[5]).abs().max(1e-12);
            let d0 = lambda * pt.v[0].max(1e-9) + 1e-11 * scale;
            let d1 = lambda * pt.v[3].max(1e-9) + 1e-11 * scale;
            let d2 = lambda * pt.v[5].max(1e-9) + 1e-11 * scale;
            let pred_p = dp[0] * (d0 * dp[0] - pt.g[0]) + dp[1] * (d1 * dp[1] - pt.g[1]) + dp[2] * (d2 * dp[2] - pt.g[2]);
            (Some(dp), pred_p)
        })
        .collect();

    let mut pred = pred_c;
    for (pt, (dp, pp)) in q.points.iter_mut().zip(pt_out) {
        if let Some(d) = dp {
            pt[0] += d[0];
            pt[1] += d[1];
            pt[2] += d[2];
            pred += pp;
        }
    }
    (q, pred)
}

pub fn solve_robust_weighted(
    p: &mut BaProblem,
    o: &BaOptions,
    loss: RobustLoss,
    weights: Option<&[f64]>,
) -> BaSummary {
    let (c0, rms0) = total_cost_weighted(p, loss, weights);
    let mut summary = BaSummary {
        initial_rms_px: rms0,
        final_rms_px: rms0,
        initial_cost: c0,
        final_cost: c0,
        iterations: 0,
    };
    if p.obs.is_empty() || p.points.is_empty() {
        return summary;
    }
    let lay = compact_layout(p);
    let csr = build_point_csr(p);
    let mut lambda = 1e-4_f64;
    let mut nu = 2.0_f64;
    let mut cost = c0;
    for it in 0..o.max_iters {
        summary.iterations = it + 1;
        let lin = linearize_system(p, &lay, &csr, loss, weights);
        let mut improved = false;
        for _ in 0..10 {
            let Some(dc) = solve_step(p, &lay, &lin, lambda) else {
                lambda = (lambda * nu).min(1e10);
                nu = (nu * 2.0).min(64.0);
                continue;
            };
            let (q, pred) = apply_compact_step(p, &lay, &lin, &dc, lambda);
            let (c1, _) = total_cost_weighted(&q, loss, weights);
            if c1.is_finite() && c1 < cost {
                let gain = cost - c1;
                let rel = gain / cost.max(1e-300);
                let rho_tr = if pred > 1e-30 { gain / pred } else { 1.0 };
                *p = q;
                cost = c1;
                let fac = (1.0 / 3.0_f64).max(1.0 - (2.0 * rho_tr - 1.0).powi(3));
                lambda = (lambda * fac).clamp(1e-10, 1e10);
                nu = 2.0;
                improved = true;
                if rel < o.rel_tol {
                    let (c, rms) = total_cost_weighted(p, loss, weights);
                    summary.final_cost = c;
                    summary.final_rms_px = rms;
                    return summary;
                }
                break;
            }
            lambda = (lambda * nu).min(1e10);
            nu = (nu * 2.0).min(64.0);
        }
        if !improved {
            break;
        }
    }
    let (c, rms) = total_cost_weighted(p, loss, weights);
    summary.final_cost = c;
    summary.final_rms_px = rms;
    summary
}

pub fn solve_robust(p: &mut BaProblem, o: &BaOptions, loss: RobustLoss) -> BaSummary {
    solve_robust_weighted(p, o, loss, None)
}

pub fn solve(p: &mut BaProblem, o: &BaOptions) -> BaSummary {
    solve_robust(p, o, RobustLoss::Huber(o.huber_px))
}

pub fn fix_gauge(p: &mut BaProblem, anchor: usize) {
    if p.cameras.is_empty() {
        return;
    }
    let anchor = anchor.min(p.cameras.len() - 1);
    p.cameras[anchor].fixed = true;
    let fixed_count = p.cameras.iter().filter(|c| c.fixed).count();
    if fixed_count >= 2 {
        return;
    }
    let ca = crate::auto_types::camera_center_from_w2c(&p.cameras[anchor].r, &p.cameras[anchor].t);
    let mut best: Option<(usize, f64)> = None;
    for (i, c) in p.cameras.iter().enumerate() {
        if c.fixed {
            continue;
        }
        let cc = crate::auto_types::camera_center_from_w2c(&c.r, &c.t);
        let d = ((cc[0] - ca[0]).powi(2) + (cc[1] - ca[1]).powi(2) + (cc[2] - ca[2]).powi(2)).sqrt();
        if best.map_or(true, |b| d > b.1) {
            best = Some((i, d));
        }
    }
    if let Some((i, _)) = best {
        let c = &p.cameras[i];
        let cc = crate::auto_types::camera_center_from_w2c(&c.r, &c.t);
        let d = [cc[0] - ca[0], cc[1] - ca[1], cc[2] - ca[2]];
        let rd = crate::geom::mv3(&c.r, &d);
        let k = (0..3)
            .max_by(|&a, &b| rd[a].abs().partial_cmp(&rd[b].abs()).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0);
        p.cameras[i].fixed_t = [false; 3];
        p.cameras[i].fixed_t[k] = true;
    }
}

pub struct Covariances {
    pub centers: Vec<[f64; 9]>,
    pub points: Vec<[f64; 9]>,
    pub sigma2: f64,
}

pub fn covariances(p: &BaProblem, huber: f64) -> Option<Covariances> {
    if p.obs.is_empty() {
        return None;
    }
    let lay = compact_layout(p);
    let nf = lay.n_free;
    if nf > 1500 {
        return None;
    }
    let csr = build_point_csr(p);
    let lin = linearize_system(p, &lay, &csr, RobustLoss::Huber(huber), None);
    let (s, _) = build_dense_schur(p, &lay, &lin, 0.0);
    let inv = if nf > 0 {
        let (l, _) = cholesky_ridged(&Mat { n: nf, a: s })?;
        chol_inverse(&l)
    } else {
        Mat::zeros(0)
    };
    let nfree = nf + 3 * p.points.len();
    let dof = (2 * lin.valid_obs).saturating_sub(nfree).max(1);
    let sigma2 = lin.weighted_sq / dof as f64;
    let centers = p
        .cameras
        .iter()
        .enumerate()
        .map(|(ci, c)| {
            if c.fixed {
                return [0.0; 9];
            }
            let r = &c.r;
            let t = &c.t;
            let rt = [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]];
            let tx = [0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0];
            let a = mul3(&rt, &tx);
            let mut j = [[0.0; 6]; 3];
            for i in 0..3 {
                for k in 0..3 {
                    j[i][k] = -a[3 * i + k];
                    j[i][3 + k] = -rt[3 * i + k];
                }
            }
            let cc = &lay.cam_col[ci];
            let mut out = [0.0; 9];
            for a1 in 0..3 {
                for b1 in 0..3 {
                    let mut sum = 0.0;
                    for u in 0..6 {
                        let gu = cc[u];
                        if gu == usize::MAX {
                            continue;
                        }
                        for v in 0..6 {
                            let gv = cc[v];
                            if gv != usize::MAX {
                                sum += j[a1][u] * inv.a[gu * nf + gv] * j[b1][v];
                            }
                        }
                    }
                    out[3 * a1 + b1] = sigma2 * sum;
                }
            }
            out
        })
        .collect();

    let points = lin
        .points
        .par_iter()
        .map(|pt| {
            let Some(vi) = damped_inv_sym3(&pt.v, 0.0) else {
                return [0.0; 9];
            };
            let m = pt.cols.len();
            let mut wv = vec![[0.0; 3]; m];
            for i in 0..m {
                let wi = pt.w[i];
                wv[i] = [
                    wi[0] * vi[0] + wi[1] * vi[1] + wi[2] * vi[2],
                    wi[0] * vi[1] + wi[1] * vi[3] + wi[2] * vi[4],
                    wi[0] * vi[2] + wi[1] * vi[4] + wi[2] * vi[5],
                ];
            }
            let mut out = [vi[0], vi[1], vi[2], vi[1], vi[3], vi[4], vi[2], vi[4], vi[5]];
            for a in 0..3 {
                for b in 0..3 {
                    let mut sum = 0.0;
                    for i in 0..m {
                        if wv[i][a] == 0.0 {
                            continue;
                        }
                        let gi = pt.cols[i];
                        for j in 0..m {
                            sum += wv[i][a] * inv.a[gi * nf + pt.cols[j]] * wv[j][b];
                        }
                    }
                    out[3 * a + b] += sum;
                }
            }
            out.map(|v| v * sigma2)
        })
        .collect();
    Some(Covariances { centers, points, sigma2 })
}

pub fn lens_params(pose: &crate::auto_types::CameraPose) -> [f64; 7] {
    [pose.focal, pose.cx, pose.cy, pose.k1, pose.k2, pose.p1, pose.p2]
}

pub fn lens_aspect(pose: &crate::auto_types::CameraPose) -> f64 {
    if pose.focal > 0.0 && pose.focal.is_finite() {
        pose.fy() / pose.focal
    } else {
        1.0
    }
}

fn sym3_eigenvalues_and_min_vec(m: [f64; 6]) -> ([f64; 3], [f64; 3]) {
    let mut a = [[m[0], m[1], m[2]], [m[1], m[3], m[4]], [m[2], m[4], m[5]]];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..18 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-18 {
            break;
        }
        let diff = a[q][q] - a[p][p];
        let t = if diff.abs() < 1e-30 {
            1.0
        } else {
            let phi = diff / (2.0 * a[p][q]);
            let s = if phi >= 0.0 { 1.0 } else { -1.0 };
            s / (phi.abs() + (1.0 + phi * phi).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let tau = s / (1.0 + c);
        let apq = a[p][q];
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        a[p][p] -= t * apq;
        a[q][q] += t * apq;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = arp - s * (arq + tau * arp);
                a[p][r] = a[r][p];
                a[r][q] = arq + s * (arp - tau * arq);
                a[q][r] = a[r][q];
            }
        }
        for r in 0..3 {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = vrp - s * (vrq + tau * vrp);
            v[r][q] = vrq + s * (vrp - tau * vrq);
        }
    }
    let mut ord = [(a[0][0], 0usize), (a[1][1], 1usize), (a[2][2], 2usize)];
    ord.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    let k = ord[0].1;
    let nv = [v[0][k], v[1][k], v[2][k]];
    let nl = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt().max(1e-12);
    ([ord[0].0.max(0.0), ord[1].0.max(0.0), ord[2].0.max(0.0)], [nv[0] / nl, nv[1] / nl, nv[2] / nl])
}

pub fn point_cloud_thickness(points: &[[f64; 3]]) -> f64 {
    if points.len() < 12 {
        return 0.0;
    }
    let mut xs: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[0]).collect();
    let mut ys: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[1]).collect();
    let mut zs: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[2]).collect();
    if xs.len() < 12 {
        return 0.0;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = [xs[xs.len() / 2], ys[ys.len() / 2], zs[zs.len() / 2]];
    let mut dists: Vec<f64> = points
        .iter()
        .filter(|p| p.iter().all(|v| v.is_finite()))
        .map(|p| ((p[0] - med[0]).powi(2) + (p[1] - med[1]).powi(2) + (p[2] - med[2]).powi(2)).sqrt())
        .collect();
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let cut = dists[(dists.len() * 65) / 100].max(1e-9);
    let mut mean = [0.0; 3];
    let mut core: Vec<[f64; 3]> = Vec::new();
    for &p in points {
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let d = ((p[0] - med[0]).powi(2) + (p[1] - med[1]).powi(2) + (p[2] - med[2]).powi(2)).sqrt();
        if d <= cut {
            mean[0] += p[0];
            mean[1] += p[1];
            mean[2] += p[2];
            core.push(p);
        }
    }
    if core.len() < 12 {
        return 0.0;
    }
    let cnt = core.len() as f64;
    mean[0] /= cnt;
    mean[1] /= cnt;
    mean[2] /= cnt;
    let mut cov = [0.0; 6];
    for p in &core {
        let dx = p[0] - mean[0];
        let dy = p[1] - mean[1];
        let dz = p[2] - mean[2];
        cov[0] += dx * dx;
        cov[1] += dx * dy;
        cov[2] += dx * dz;
        cov[3] += dy * dy;
        cov[4] += dy * dz;
        cov[5] += dz * dz;
    }
    let (evals, nvec) = sym3_eigenvalues_and_min_vec(cov);
    if !(evals[2] > 1e-18) {
        return 0.0;
    }
    let mut n_abs: Vec<f64> = core
        .iter()
        .map(|p| ((p[0] - mean[0]) * nvec[0] + (p[1] - mean[1]) * nvec[1] + (p[2] - mean[2]) * nvec[2]).abs())
        .collect();
    let mut r_abs: Vec<f64> = core
        .iter()
        .map(|p| ((p[0] - mean[0]).powi(2) + (p[1] - mean[1]).powi(2) + (p[2] - mean[2]).powi(2)).sqrt())
        .collect();
    n_abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    r_abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad_n = n_abs[n_abs.len() / 2];
    let mad_r = r_abs[r_abs.len() / 2].max(1e-9);
    (mad_n / mad_r).min((evals[0] / evals[2]).sqrt())
}

pub fn roll_span_rad(rots: &[[f64; 9]]) -> f64 {
    if rots.len() < 2 {
        return 0.0;
    }
    let mut best = 0.0f64;
    for i in 0..rots.len() {
        let r0 = rots[i];
        for r in &rots[i + 1..] {
            let r00 = r[0] * r0[0] + r[1] * r0[1] + r[2] * r0[2];
            let r01 = r[0] * r0[3] + r[1] * r0[4] + r[2] * r0[5];
            let r10 = r[3] * r0[0] + r[4] * r0[1] + r[5] * r0[2];
            let r11 = r[3] * r0[3] + r[4] * r0[4] + r[5] * r0[5];
            let a = (r10 - r01).atan2(r00 + r11).abs();
            if a > best {
                best = a;
            }
        }
    }
    best
}

pub fn self_calibration_lens_with_geometry(
    mut p: [f64; 7],
    width: f64,
    height: f64,
    registered: usize,
    rot_span: f64,
    roll_span: f64,
    thickness: f64,
    n_obs: usize,
) -> BaLens {
    let d = width.max(height).max(1.0);
    let high_rot = rot_span >= 12f64.to_radians();
    let full_3d = rot_span >= 18f64.to_radians() && roll_span >= 22f64.to_radians() && thickness >= 0.08;
    if !high_rot {
        p[1] = (width - 1.0) / 2.0;
        p[2] = (height - 1.0) / 2.0;
        p[4] = 0.0;
    }
    if !full_3d {
        p[5] = 0.0;
        p[6] = 0.0;
    }
    let obs_scale = ((n_obs as f64 / 4000.0).max(1.0)).sqrt();
    let c_sigma = 0.03 * d / obs_scale.sqrt();
    let k2_sigma = if full_3d { 0.8 } else { 0.5 / obs_scale.sqrt() };
    let mut l = BaLens {
        p,
        free: [false; 7],
        prior: [p[0], (width - 1.0) / 2.0, (height - 1.0) / 2.0, 0.0, 0.0, 0.0, 0.0],
        sigma: [
            0.35 * p[0],
            c_sigma,
            c_sigma,
            if high_rot { 0.5 } else { 0.15 },
            k2_sigma,
            0.0022 / obs_scale,
            0.0022 / obs_scale,
        ],
        aspect: 1.0,
        aspect_free: false,
        aspect_prior: 1.0,
        aspect_sigma: 0.0035 / obs_scale,
    };
    if registered >= 3 {
        l.free[0] = true;
        l.free[3] = true;
        l.free[4] = high_rot;
    }
    if high_rot && (registered >= 10 || (full_3d && registered >= 6)) {
        l.free[1] = true;
        l.free[2] = true;
    }
    if registered >= 8 && full_3d {
        l.free[5] = true;
        l.free[6] = true;
        l.aspect_free = true;
    }
    l
}

pub fn self_calibration_lens_with_diversity(p: [f64; 7], width: f64, height: f64, registered: usize, rot_span: f64) -> BaLens {
    self_calibration_lens_with_geometry(p, width, height, registered, rot_span, rot_span, 0.5, 4000)
}

pub fn self_calibration_lens(p: [f64; 7], width: f64, height: f64, registered: usize) -> BaLens {
    self_calibration_lens_with_diversity(p, width, height, registered, 1.0)
}

fn rot_span_rad(rots: &[[f64; 9]]) -> f64 {
    if rots.len() < 2 {
        return 0.0;
    }
    let mut best = 0.0f64;
    for i in 0..rots.len() {
        let r0 = rots[i];
        for r in &rots[i + 1..] {
            let tr = r[0] * r0[0] + r[1] * r0[1] + r[2] * r0[2]
                + r[3] * r0[3] + r[4] * r0[4] + r[5] * r0[5]
                + r[6] * r0[6] + r[7] * r0[7] + r[8] * r0[8];
            let a = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
            if a > best {
                best = a;
            }
        }
    }
    best
}

fn project_jac_point(cam: &BaCamera, lens: &BaLens, x: &[f64; 3]) -> Option<([f64; 2], [[f64; 3]; 2])> {
    let r = &cam.r;
    let xc = [
        r[0] * x[0] + r[1] * x[1] + r[2] * x[2] + cam.t[0],
        r[3] * x[0] + r[4] * x[1] + r[5] * x[2] + cam.t[1],
        r[6] * x[0] + r[7] * x[1] + r[8] * x[2] + cam.t[2],
    ];
    if !(xc[2] > 1e-6) {
        return None;
    }
    let iz = 1.0 / xc[2];
    let xn = xc[0] * iz;
    let yn = xc[1] * iz;
    let l = &lens.p;
    let fx = l[0];
    let fy = fx * lens.aspect;
    let (k1, k2, p1, p2) = (l[3], l[4], l[5], l[6]);
    let r2 = xn * xn + yn * yn;
    let rad = 1.0 + k1 * r2 + k2 * r2 * r2;
    let drad = k1 + 2.0 * k2 * r2;
    let dxp = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
    let dyp = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
    let px = [l[1] + fx * dxp, l[2] + fy * dyp];
    if !px[0].is_finite() || !px[1].is_finite() {
        return None;
    }
    let a = rad + 2.0 * xn * xn * drad + 2.0 * p1 * yn + 6.0 * p2 * xn;
    let b = 2.0 * xn * yn * drad + 2.0 * p1 * xn + 2.0 * p2 * yn;
    let d = rad + 2.0 * yn * yn * drad + 6.0 * p1 * yn + 2.0 * p2 * xn;
    let g0 = [fx * a * iz, fx * b * iz, -fx * (a * xn + b * yn) * iz];
    let g1 = [fy * b * iz, fy * d * iz, -fy * (b * xn + d * yn) * iz];
    let jp = [
        [
            g0[0] * r[0] + g0[1] * r[3] + g0[2] * r[6],
            g0[0] * r[1] + g0[1] * r[4] + g0[2] * r[7],
            g0[0] * r[2] + g0[1] * r[5] + g0[2] * r[8],
        ],
        [
            g1[0] * r[0] + g1[1] * r[3] + g1[2] * r[6],
            g1[0] * r[1] + g1[1] * r[4] + g1[2] * r[7],
            g1[0] * r[2] + g1[1] * r[5] + g1[2] * r[8],
        ],
    ];
    Some((px, jp))
}

#[inline]
fn tangent_basis(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let a = if n[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let e1 = crate::geom::unit(&crate::geom::cross(&n, &a));
    let e2 = crate::geom::cross(&n, &e1);
    (e1, e2)
}

#[inline]
fn local_affine_warp(jr: &[[f64; 3]; 2], jv: &[[f64; 3]; 2], e1: &[f64; 3], e2: &[f64; 3]) -> Option<[f64; 4]> {
    let dot3 = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mr00 = dot3(&jr[0], e1);
    let mr01 = dot3(&jr[0], e2);
    let mr10 = dot3(&jr[1], e1);
    let mr11 = dot3(&jr[1], e2);
    let det_r = mr00 * mr11 - mr01 * mr10;
    if !(det_r.abs() > 1e-12) || !det_r.is_finite() {
        return None;
    }
    let id = 1.0 / det_r;
    let ir00 = mr11 * id;
    let ir01 = -mr01 * id;
    let ir10 = -mr10 * id;
    let ir11 = mr00 * id;
    let mv00 = dot3(&jv[0], e1);
    let mv01 = dot3(&jv[0], e2);
    let mv10 = dot3(&jv[1], e1);
    let mv11 = dot3(&jv[1], e2);
    let a00 = mv00 * ir00 + mv01 * ir10;
    let a01 = mv00 * ir01 + mv01 * ir11;
    let a10 = mv10 * ir00 + mv11 * ir10;
    let a11 = mv10 * ir01 + mv11 * ir11;
    let det_a = (a00 * a11 - a01 * a10).abs();
    let s2 = a00 * a00 + a01 * a01 + a10 * a10 + a11 * a11;
    let disc = (s2 * s2 - 4.0 * det_a * det_a).max(0.0).sqrt();
    let sv_max = (0.5 * (s2 + disc)).sqrt();
    let sv_min = (0.5 * (s2 - disc).max(0.0)).sqrt();
    if !sv_max.is_finite() || sv_min < 0.42 || sv_max > 2.4 || det_a < 0.18 {
        return None;
    }
    Some([a00, a01, a10, a11])
}

const PATCH_R: isize = 3;
const PATCH_N: usize = 49;

fn patch_weights() -> [f64; PATCH_N] {
    let mut w = [0.0; PATCH_N];
    let mut sum = 0.0;
    let mut k = 0usize;
    for dy in -PATCH_R..=PATCH_R {
        for dx in -PATCH_R..=PATCH_R {
            let v = (-((dx * dx + dy * dy) as f64) / (2.0 * 2.0 * 2.0)).exp();
            w[k] = v;
            sum += v;
            k += 1;
        }
    }
    for v in &mut w {
        *v /= sum;
    }
    w
}

fn project_template_grads(
    tmpl: &[f64; PATCH_N],
    gx_in: &[f64; PATCH_N],
    gy_in: &[f64; PATCH_N],
    w: &[f64; PATCH_N],
) -> Option<([f64; PATCH_N], [f64; PATCH_N], [f64; 3])> {
    let (mut mgx, mut mgy, mut tgx, mut tgy) = (0.0, 0.0, 0.0, 0.0);
    for k in 0..PATCH_N {
        mgx += w[k] * gx_in[k];
        mgy += w[k] * gy_in[k];
        tgx += w[k] * gx_in[k] * tmpl[k];
        tgy += w[k] * gy_in[k] * tmpl[k];
    }
    let mut gx = [0.0; PATCH_N];
    let mut gy = [0.0; PATCH_N];
    let (mut h00, mut h01, mut h11) = (0.0, 0.0, 0.0);
    for k in 0..PATCH_N {
        let vx = gx_in[k] - mgx - tgx * tmpl[k];
        let vy = gy_in[k] - mgy - tgy * tmpl[k];
        gx[k] = vx;
        gy[k] = vy;
        h00 += w[k] * vx * vx;
        h01 += w[k] * vx * vy;
        h11 += w[k] * vy * vy;
    }
    let det = h00 * h11 - h01 * h01;
    let tr = h00 + h11;
    if !(det > 1e-5) || !det.is_finite() || tr * tr > 18.0 * det {
        return None;
    }
    Some((gx, gy, [h11 / det, -h01 / det, h00 / det]))
}

fn extract_patch_template_stride(
    g: &crate::features::Gray,
    u: [f64; 2],
    stride: f64,
    w: &[f64; PATCH_N],
) -> Option<([f64; PATCH_N], [f64; PATCH_N], [f64; PATCH_N], [f64; 3])> {
    let margin = PATCH_R as f64 * stride + 2.0;
    if u[0] < margin || u[1] < margin || u[0] > g.w as f64 - 1.0 - margin || u[1] > g.h as f64 - 1.0 - margin {
        return None;
    }
    let mut vals = [0.0; PATCH_N];
    let mut raw_gx = [0.0; PATCH_N];
    let mut raw_gy = [0.0; PATCH_N];
    let mut mu = 0.0;
    let mut k = 0usize;
    for dy in -PATCH_R..=PATCH_R {
        for dx in -PATCH_R..=PATCH_R {
            let (v, gx, gy) = g.sample_bicubic_with_grad(u[0] + dx as f64 * stride, u[1] + dy as f64 * stride);
            vals[k] = v;
            raw_gx[k] = gx;
            raw_gy[k] = gy;
            mu += w[k] * v;
            k += 1;
        }
    }
    let mut var = 0.0;
    for k in 0..PATCH_N {
        let d = vals[k] - mu;
        vals[k] = d;
        var += w[k] * d * d;
    }
    let std = var.sqrt();
    if !(std >= 0.012) || !std.is_finite() {
        return None;
    }
    let inv_s = 1.0 / std;
    let mut tmpl = [0.0; PATCH_N];
    for k in 0..PATCH_N {
        tmpl[k] = vals[k] * inv_s;
        raw_gx[k] *= inv_s;
        raw_gy[k] *= inv_s;
    }
    let (mut mgx, mut mgy, mut tgx, mut tgy) = (0.0, 0.0, 0.0, 0.0);
    for k in 0..PATCH_N {
        mgx += w[k] * raw_gx[k];
        mgy += w[k] * raw_gy[k];
        tgx += w[k] * raw_gx[k] * tmpl[k];
        tgy += w[k] * raw_gy[k] * tmpl[k];
    }
    let mut gx = [0.0; PATCH_N];
    let mut gy = [0.0; PATCH_N];
    let (mut h00, mut h01, mut h11) = (0.0, 0.0, 0.0);
    for k in 0..PATCH_N {
        let vx = raw_gx[k] - mgx - tgx * tmpl[k];
        let vy = raw_gy[k] - mgy - tgy * tmpl[k];
        gx[k] = vx;
        gy[k] = vy;
        h00 += w[k] * vx * vx;
        h01 += w[k] * vx * vy;
        h11 += w[k] * vy * vy;
    }
    let det = h00 * h11 - h01 * h01;
    let tr = h00 + h11;
    let aniso = if stride <= 1.1 { 16.0 } else { 22.0 };
    if !(det > 1e-5) || !det.is_finite() || tr * tr > aniso * det {
        return None;
    }
    Some((tmpl, gx, gy, [h11 / det, -h01 / det, h00 / det]))
}

fn sample_warped_patch_norm(
    g: &crate::features::Gray,
    u: [f64; 2],
    a: [f64; 4],
    stride: f64,
    w: &[f64; PATCH_N],
) -> Option<[f64; PATCH_N]> {
    let rx = PATCH_R as f64 * stride * (a[0].abs() + a[1].abs()) + 2.0;
    let ry = PATCH_R as f64 * stride * (a[2].abs() + a[3].abs()) + 2.0;
    if u[0] < rx || u[1] < ry || u[0] > g.w as f64 - 1.0 - rx || u[1] > g.h as f64 - 1.0 - ry {
        return None;
    }
    let mut s = [0.0; PATCH_N];
    let mut mu = 0.0;
    let mut k = 0usize;
    for dy in -PATCH_R..=PATCH_R {
        let dfy = dy as f64 * stride;
        for dx in -PATCH_R..=PATCH_R {
            let dfx = dx as f64 * stride;
            let v = g.sample_bicubic(u[0] + a[0] * dfx + a[1] * dfy, u[1] + a[2] * dfx + a[3] * dfy);
            s[k] = v;
            mu += w[k] * v;
            k += 1;
        }
    }
    let mut var = 0.0;
    for k in 0..PATCH_N {
        let d = s[k] - mu;
        s[k] = d;
        var += w[k] * d * d;
    }
    let std = var.sqrt();
    if !(std >= 0.010) || !std.is_finite() {
        return None;
    }
    let inv_s = 1.0 / std;
    for v in &mut s {
        *v *= inv_s;
    }
    Some(s)
}

pub fn align_patch_iclk(
    g: &crate::features::Gray,
    u_anchor: [f64; 2],
    u_init: [f64; 2],
    a: [f64; 4],
    stride: f64,
    tmpl: &[f64; PATCH_N],
    gx: &[f64; PATCH_N],
    gy: &[f64; PATCH_N],
    inv_h: [f64; 3],
    w: &[f64; PATCH_N],
    max_shift: f64,
    min_zncc0: f64,
    min_zncc_final: f64,
    iters: usize,
    check_peak: bool,
) -> Option<([f64; 2], [f64; PATCH_N], f64)> {
    let mut cur_s = sample_warped_patch_norm(g, u_init, a, stride, w)?;
    let mut cur_z = 0.0;
    for k in 0..PATCH_N {
        cur_z += w[k] * tmpl[k] * cur_s[k];
    }
    if cur_z < min_zncc0 {
        return None;
    }
    let z0 = cur_z;
    let mut u = u_init;
    for _ in 0..iters {
        let (mut bx, mut by) = (0.0, 0.0);
        for k in 0..PATCH_N {
            let r = cur_s[k] - tmpl[k];
            bx += w[k] * gx[k] * r;
            by += w[k] * gy[k] * r;
        }
        let dpr0 = inv_h[0] * bx + inv_h[1] * by;
        let dpr1 = inv_h[1] * bx + inv_h[2] * by;
        let mut du0 = a[0] * dpr0 + a[1] * dpr1;
        let mut du1 = a[2] * dpr0 + a[3] * dpr1;
        let step = du0.hypot(du1);
        if !step.is_finite() || step < 5e-4 {
            break;
        }
        if step > 0.5 * stride {
            let sc = 0.5 * stride / step;
            du0 *= sc;
            du1 *= sc;
        }
        let mut improved = false;
        for alpha in [1.0, 0.5, 0.25] {
            let cand = [u[0] - alpha * du0, u[1] - alpha * du1];
            if (cand[0] - u_anchor[0]).hypot(cand[1] - u_anchor[1]) > max_shift {
                continue;
            }
            if let Some(ns) = sample_warped_patch_norm(g, cand, a, stride, w) {
                let mut nz = 0.0;
                for k in 0..PATCH_N {
                    nz += w[k] * tmpl[k] * ns[k];
                }
                if nz > cur_z + 1e-7 {
                    u = cand;
                    cur_s = ns;
                    cur_z = nz;
                    improved = true;
                    break;
                }
            }
        }
        if !improved {
            break;
        }
    }
    if cur_z < min_zncc_final || cur_z < z0 - 1e-6 {
        return None;
    }
    if check_peak {
        let probe = 1.5 * stride;
        let mut max_nbr = f64::NEG_INFINITY;
        for off in [[probe, 0.0], [-probe, 0.0], [0.0, probe], [0.0, -probe]] {
            let Some(ns) = sample_warped_patch_norm(g, [u[0] + off[0], u[1] + off[1]], a, stride, w) else {
                return None;
            };
            let mut nz = 0.0;
            for k in 0..PATCH_N {
                nz += w[k] * tmpl[k] * ns[k];
            }
            if nz > max_nbr {
                max_nbr = nz;
            }
        }
        if cur_z - max_nbr < 0.022 {
            return None;
        }
    }
    Some((u, cur_s, cur_z))
}

fn estimate_point_normals(points: &[[f64; 3]]) -> Vec<Option<[f64; 3]>> {
    let np = points.len();
    if np < 12 {
        return vec![None; np];
    }
    let mut xs: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[0]).collect();
    let mut ys: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[1]).collect();
    let mut zs: Vec<f64> = points.iter().filter(|p| p.iter().all(|v| v.is_finite())).map(|p| p[2]).collect();
    if xs.len() < 12 {
        return vec![None; np];
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let span_x = xs[(xs.len() * 85) / 100] - xs[(xs.len() * 15) / 100];
    let span_y = ys[(ys.len() * 85) / 100] - ys[(ys.len() * 15) / 100];
    let span_z = zs[(zs.len() * 85) / 100] - zs[(zs.len() * 15) / 100];
    let diag = (span_x * span_x + span_y * span_y + span_z * span_z).sqrt().max(1e-6);
    let cell = (diag / (np as f64).powf(0.38).max(4.0)).max(1e-5);
    let inv_c = 1.0 / cell;
    let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<usize>> = std::collections::HashMap::new();
    for (i, p) in points.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let key = (
            (p[0] * inv_c).floor().clamp(-1e7, 1e7) as i32,
            (p[1] * inv_c).floor().clamp(-1e7, 1e7) as i32,
            (p[2] * inv_c).floor().clamp(-1e7, 1e7) as i32,
        );
        grid.entry(key).or_default().push(i);
    }
    (0..np)
        .into_par_iter()
        .map(|i| {
            let p = points[i];
            if !p.iter().all(|v| v.is_finite()) {
                return None;
            }
            let gx = (p[0] * inv_c).floor().clamp(-1e7, 1e7) as i32;
            let gy = (p[1] * inv_c).floor().clamp(-1e7, 1e7) as i32;
            let gz = (p[2] * inv_c).floor().clamp(-1e7, 1e7) as i32;
            let mut nbrs: Vec<(f64, usize)> = Vec::with_capacity(32);
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                            for &j in bucket {
                                if j == i {
                                    continue;
                                }
                                let q = points[j];
                                let d2 = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2);
                                nbrs.push((d2, j));
                            }
                        }
                    }
                }
            }
            if nbrs.len() < 6 {
                return None;
            }
            if nbrs.len() > 16 {
                nbrs.select_nth_unstable_by(15, |a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                nbrs.truncate(16);
            }
            let mut mean = p;
            for &(_, j) in &nbrs {
                mean[0] += points[j][0];
                mean[1] += points[j][1];
                mean[2] += points[j][2];
            }
            let cnt = (nbrs.len() + 1) as f64;
            mean[0] /= cnt;
            mean[1] /= cnt;
            mean[2] /= cnt;
            let mut cov = [0.0; 6];
            for idx in std::iter::once(i).chain(nbrs.iter().map(|x| x.1)) {
                let dx = points[idx][0] - mean[0];
                let dy = points[idx][1] - mean[1];
                let dz = points[idx][2] - mean[2];
                cov[0] += dx * dx;
                cov[1] += dx * dy;
                cov[2] += dx * dz;
                cov[3] += dy * dy;
                cov[4] += dy * dz;
                cov[5] += dz * dz;
            }
            let (evals, nvec) = sym3_eigenvalues_and_min_vec(cov);
            if evals[1] > 1e-18 && evals[0] / evals[1] < 0.25 {
                Some(nvec)
            } else {
                None
            }
        })
        .collect()
}

pub fn polish_problem_photometric(
    prob: &mut BaProblem,
    grays: &[Option<std::sync::Arc<crate::features::Gray>>],
) -> (usize, f64) {
    let (n, med, _) = polish_problem_photometric_detailed(prob, grays);
    (n, med)
}

pub(crate) fn polish_problem_photometric_detailed(
    prob: &mut BaProblem,
    grays: &[Option<std::sync::Arc<crate::features::Gray>>],
) -> (usize, f64, Vec<bool>) {
    let anchors: Vec<[f64; 2]> = prob.obs.iter().map(|o| o.px).collect();
    polish_problem_photometric_anchored(prob, &anchors, grays)
}

fn polish_problem_photometric_anchored(
    prob: &mut BaProblem,
    anchors: &[[f64; 2]],
    grays: &[Option<std::sync::Arc<crate::features::Gray>>],
) -> (usize, f64, Vec<bool>) {
    let mut polished_mask = vec![false; prob.obs.len()];
    if prob.points.is_empty() || prob.obs.is_empty() || grays.iter().all(|g| g.is_none()) {
        return (0, 0.0, polished_mask);
    }
    let csr = build_point_csr(prob);
    let w = patch_weights();
    let centers: Vec<[f64; 3]> = prob
        .cameras
        .iter()
        .map(|c| crate::auto_types::camera_center_from_w2c(&c.r, &c.t))
        .collect();
    let local_normals = estimate_point_normals(&prob.points);
    let cams = &prob.cameras;
    let lenses = &prob.lenses;
    let points = &prob.points;
    let obs = &prob.obs;

    let updates: Vec<Vec<(usize, [f64; 2], f64)>> = (0..points.len())
        .into_par_iter()
        .map(|pi| {
            let slice = &csr.obs[csr.off[pi]..csr.off[pi + 1]];
            if slice.len() < 2 {
                return Vec::new();
            }
            let x = &points[pi];
            let mut n_acc = [0.0; 3];
            let mut valid_dirs = 0usize;
            for &oi in slice {
                let c = &centers[obs[oi].cam];
                let d = crate::geom::sub(c, x);
                let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if l > 1e-9 {
                    n_acc[0] += d[0] / l;
                    n_acc[1] += d[1] / l;
                    n_acc[2] += d[2] / l;
                    valid_dirs += 1;
                }
            }
            if valid_dirs < 2 {
                return Vec::new();
            }
            let n_norm = (n_acc[0] * n_acc[0] + n_acc[1] * n_acc[1] + n_acc[2] * n_acc[2]).sqrt();
            if !(n_norm > 1e-6) {
                return Vec::new();
            }
            let n_view = [n_acc[0] / n_norm, n_acc[1] / n_norm, n_acc[2] / n_norm];
            let n_hat = match local_normals[pi] {
                Some(mut np) => {
                    let dp = np[0] * n_view[0] + np[1] * n_view[1] + np[2] * n_view[2];
                    if dp < 0.0 {
                        np = [-np[0], -np[1], -np[2]];
                    }
                    if dp.abs() >= 0.25 { np } else { n_view }
                }
                None => n_view,
            };
            let (e1, e2) = tangent_basis(n_hat);

            let mut ref_cands: Vec<(usize, f64, [[f64; 3]; 2])> = Vec::with_capacity(slice.len());
            let mut obs_jacs: Vec<Option<([f64; 2], [[f64; 3]; 2])>> = Vec::with_capacity(slice.len());
            for (idx, &oi) in slice.iter().enumerate() {
                let o = &obs[oi];
                let Some(g) = grays.get(o.cam).and_then(|gg| gg.as_ref()) else {
                    obs_jacs.push(None);
                    continue;
                };
                if o.px[0] < 6.0 || o.px[1] < 6.0 || o.px[0] > g.w as f64 - 7.0 || o.px[1] > g.h as f64 - 7.0 {
                    obs_jacs.push(None);
                    continue;
                }
                let cam = &cams[o.cam];
                let lens = &lenses[cam.lens];
                let Some((proj_uv, jp)) = project_jac_point(cam, lens, x) else {
                    obs_jacs.push(None);
                    continue;
                };
                obs_jacs.push(Some((proj_uv, jp)));
                let z = cam.r[6] * x[0] + cam.r[7] * x[1] + cam.r[8] * x[2] + cam.t[2];
                let d = crate::geom::unit(&crate::geom::sub(&centers[o.cam], x));
                let cos_a = (d[0] * n_view[0] + d[1] * n_view[1] + d[2] * n_view[2]).clamp(0.15, 1.0);
                let scale_score = z / (lens.p[0].max(1.0) * cos_a * cos_a);
                ref_cands.push((idx, scale_score, jp));
            }
            if ref_cands.is_empty() {
                return Vec::new();
            }
            ref_cands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            for &(r_idx, _, jr) in ref_cands.iter().take(2) {
                let r_oi = slice[r_idx];
                let r_o = &obs[r_oi];
                let Some(g_r) = grays[r_o.cam].as_ref() else {
                    continue;
                };
                let t10 = extract_patch_template_stride(g_r, r_o.px, 1.0, &w);
                let t15 = extract_patch_template_stride(g_r, r_o.px, 1.5, &w);
                let t20 = extract_patch_template_stride(g_r, r_o.px, 2.0, &w);
                let t25 = extract_patch_template_stride(g_r, r_o.px, 2.5, &w);
                let levels: [(f64, Option<([f64; PATCH_N], [f64; PATCH_N], [f64; PATCH_N], [f64; 3])>); 4] =
                    [(1.0, t10), (1.5, t15), (2.0, t20), (2.5, t25)];
                let Some(primary_li) = levels.iter().position(|lv| lv.1.is_some()) else {
                    continue;
                };
                let (p_stride, (p_tmpl, p_gx, p_gy, _)) = (levels[primary_li].0, levels[primary_li].1.unwrap());

                let mut warps: Vec<Option<[f64; 4]>> = vec![None; slice.len()];
                let mut aligned: Vec<Option<([f64; 2], [f64; PATCH_N], f64, usize)>> = vec![None; slice.len()];
                warps[r_idx] = Some([1.0, 0.0, 0.0, 1.0]);
                aligned[r_idx] = Some((r_o.px, p_tmpl, 1.0, primary_li));
                let mut other_aligned = 0usize;
                let mut good_consensus = 1usize;

                for (idx, &oi) in slice.iter().enumerate() {
                    if idx == r_idx {
                        continue;
                    }
                    let Some((proj_uv, jv)) = obs_jacs[idx] else { continue };
                    let Some(a) = local_affine_warp(&jr, &jv, &e1, &e2) else { continue };
                    let o = &obs[oi];
                    let anc = anchors[oi];
                    let Some(g_v) = grays[o.cam].as_ref() else { continue };
                    warps[idx] = Some(a);

                    let use_proj_seed = (proj_uv[0] - anc[0]).hypot(proj_uv[1] - anc[1]) <= 1.85;
                    let mut u_coarse = o.px;
                    if let Some((ct, cgx, cgy, cinv_h)) = &levels[2].1 {
                        let seed0 = if use_proj_seed {
                            let z_o = sample_warped_patch_norm(g_v, o.px, a, 2.0, &w)
                                .map(|s| (0..PATCH_N).map(|k| w[k] * ct[k] * s[k]).sum::<f64>())
                                .unwrap_or(-2.0);
                            let z_p = sample_warped_patch_norm(g_v, proj_uv, a, 2.0, &w)
                                .map(|s| (0..PATCH_N).map(|k| w[k] * ct[k] * s[k]).sum::<f64>())
                                .unwrap_or(-2.0);
                            if z_p > z_o + 0.02 { proj_uv } else { o.px }
                        } else {
                            o.px
                        };
                        if let Some((uc, _, _)) = align_patch_iclk(
                            g_v, anc, seed0, a, 2.0, ct, cgx, cgy, *cinv_h, &w, 2.1, 0.40, 0.62, 6, false,
                        ) {
                            u_coarse = uc;
                        }
                    }

                    let mut best_hit: Option<([f64; 2], [f64; PATCH_N], f64, usize)> = None;
                    for li in primary_li..4 {
                        let Some((lt, lgx, lgy, linv_h)) = &levels[li].1 else { continue };
                        let st = levels[li].0;
                        let mut seed = u_coarse;
                        if use_proj_seed {
                            let z_c = sample_warped_patch_norm(g_v, u_coarse, a, st, &w)
                                .map(|s| (0..PATCH_N).map(|k| w[k] * lt[k] * s[k]).sum::<f64>())
                                .unwrap_or(-2.0);
                            let z_p = sample_warped_patch_norm(g_v, proj_uv, a, st, &w)
                                .map(|s| (0..PATCH_N).map(|k| w[k] * lt[k] * s[k]).sum::<f64>())
                                .unwrap_or(-2.0);
                            if z_p > z_c + 0.02 {
                                seed = proj_uv;
                            }
                        }
                        let min_zf = if li == 0 { 0.76 } else if li == 1 { 0.78 } else if li == 2 { 0.80 } else { 0.82 };
                        if let Some((u_new, s_new, z)) = align_patch_iclk(
                            g_v, anc, seed, a, st, lt, lgx, lgy, *linv_h, &w, 2.1, 0.42, min_zf, 12, true,
                        ) {
                            best_hit = Some((u_new, s_new, z, li));
                            break;
                        }
                    }
                    if let Some((u_new, s_new, z, li)) = best_hit {
                        other_aligned += 1;
                        if li == primary_li && z >= 0.80 {
                            good_consensus += 1;
                        }
                        aligned[idx] = Some((u_new, s_new, z, li));
                    }
                }
                if other_aligned == 0 {
                    continue;
                }

                if good_consensus >= 3 {
                    let mut mean_t = [0.0; PATCH_N];
                    let mut cnt = 0.0;
                    for item in &aligned {
                        if let Some((_, s, z, li)) = item {
                            if *li == primary_li && *z >= 0.80 {
                                for k in 0..PATCH_N {
                                    mean_t[k] += s[k];
                                }
                                cnt += 1.0;
                            }
                        }
                    }
                    if cnt >= 3.0 {
                        let mut mu = 0.0;
                        for k in 0..PATCH_N {
                            mean_t[k] /= cnt;
                            mu += w[k] * mean_t[k];
                        }
                        let mut var = 0.0;
                        for k in 0..PATCH_N {
                            mean_t[k] -= mu;
                            var += w[k] * mean_t[k] * mean_t[k];
                        }
                        let std = var.sqrt();
                        if std > 0.25 && std.is_finite() {
                            for v in &mut mean_t {
                                *v /= std;
                            }
                            if let Some((mgx, mgy, minv_h)) = project_template_grads(&mean_t, &p_gx, &p_gy, &w) {
                                for (idx, &oi) in slice.iter().enumerate() {
                                    let Some(a) = warps[idx] else { continue };
                                    let Some((u_prev, _, _, li)) = aligned[idx] else { continue };
                                    if li != primary_li {
                                        continue;
                                    }
                                    let o = &obs[oi];
                                    let anc = anchors[oi];
                                    let Some(g_v) = grays[o.cam].as_ref() else { continue };
                                    if let Some((u2, s2, z2)) = align_patch_iclk(
                                        g_v, anc, u_prev, a, p_stride, &mean_t, &mgx, &mgy, minv_h, &w, 2.1, 0.72, 0.80, 6, true,
                                    ) {
                                        aligned[idx] = Some((u2, s2, z2, li));
                                    }
                                }
                            }
                        }
                    }
                }

                let mut gn_obs = Vec::with_capacity(slice.len());
                let mut old_errs = Vec::with_capacity(slice.len());
                for (idx, &oi) in slice.iter().enumerate() {
                    let o = &obs[oi];
                    let cam = &cams[o.cam];
                    let lens = &lenses[cam.lens];
                    let uv = aligned[idx].map(|v| v.0).unwrap_or(o.px);
                    let eo = obs_jacs[idx]
                        .map(|(q, _)| (q[0] - o.px[0]).hypot(q[1] - o.px[1]))
                        .unwrap_or(f64::INFINITY);
                    old_errs.push(eo);
                    gn_obs.push((cam.r, cam.t, lens.p, lens.aspect, uv));
                }
                let x_check = refine_point_3d(&gn_obs, *x, 4).unwrap_or(*x);

                let mut out = Vec::new();
                let mut accepted_non_ref = 0usize;
                for (idx, &oi) in slice.iter().enumerate() {
                    let Some((u_new, _, _, _)) = aligned[idx] else { continue };
                    let o = &obs[oi];
                    let anc = anchors[oi];
                    let shift = (u_new[0] - anc[0]).hypot(u_new[1] - anc[1]);
                    if shift > 2.1 {
                        continue;
                    }
                    let cam = &cams[o.cam];
                    let lens = &lenses[cam.lens];
                    let en = match project_px_lens(&cam.r, &cam.t, lens, &x_check) {
                        Some(q) => (q[0] - u_new[0]).hypot(q[1] - u_new[1]),
                        None => f64::INFINITY,
                    };
                    if idx != r_idx && en > 0.55 && en > old_errs[idx] + 0.18 {
                        continue;
                    }
                    if idx != r_idx {
                        accepted_non_ref += 1;
                    }
                    out.push((oi, u_new, (u_new[0] - o.px[0]).hypot(u_new[1] - o.px[1])));
                }
                if accepted_non_ref > 0 {
                    return out;
                }
            }
            Vec::new()
        })
        .collect();

    let mut shifts = Vec::new();
    for chunk in updates {
        for (oi, u_new, shift) in chunk {
            prob.obs[oi].px = u_new;
            polished_mask[oi] = true;
            if shift > 1e-6 {
                shifts.push(shift);
            }
        }
    }
    if shifts.is_empty() {
        return (0, 0.0, polished_mask);
    }
    shifts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = shifts[shifts.len() / 2];
    (shifts.len(), med, polished_mask)
}

fn retriangulate_problem_points(p: &mut BaProblem, thr: f64) {
    let csr = build_point_csr(p);
    let cams = &p.cameras;
    let lenses = &p.lenses;
    let obs = &p.obs;
    let updated: Vec<[f64; 3]> = (0..p.points.len())
        .into_par_iter()
        .map(|pi| {
            let slice = &csr.obs[csr.off[pi]..csr.off[pi + 1]];
            if slice.len() < 2 {
                return p.points[pi];
            }
            let cur = p.points[pi];
            let mut max_e = 0.0f64;
            let mut dlt_obs = Vec::with_capacity(slice.len());
            let mut gn_obs = Vec::with_capacity(slice.len());
            for &oi in slice {
                let o = &obs[oi];
                let c = &cams[o.cam];
                let l = &lenses[c.lens];
                let e = match project_px_lens(&c.r, &c.t, l, &cur) {
                    Some(q) => (q[0] - o.px[0]).hypot(q[1] - o.px[1]),
                    None => f64::INFINITY,
                };
                if e > max_e {
                    max_e = e;
                }
                let n = undistort_aspect(&l.p, l.aspect, o.px);
                dlt_obs.push((c.r, c.t, n));
                gn_obs.push((c.r, c.t, l.p, l.aspect, o.px));
            }
            if max_e <= 0.6 * thr && max_e.is_finite() {
                return cur;
            }
            let seed = if max_e.is_finite() && max_e <= 3.0 * thr {
                cur
            } else {
                match crate::sfm::triangulate(&dlt_obs) {
                    Some(x) => x,
                    None => cur,
                }
            };
            let Some(cand) = refine_point_3d(&gn_obs, seed, 6) else {
                return cur;
            };
            let err_sum = |pt: &[f64; 3]| -> f64 {
                let mut s = 0.0;
                for (r, t, l, asp, px) in &gn_obs {
                    match project_px_aspect(r, t, l, *asp, pt) {
                        Some(q) => s += (q[0] - px[0]).powi(2) + (q[1] - px[1]).powi(2),
                        None => return f64::INFINITY,
                    }
                }
                s
            };
            if err_sum(&cand) < err_sum(&cur) {
                cand
            } else {
                cur
            }
        })
        .collect();
    p.points = updated;
}

pub fn bundle_adjust(packet: &IngestedPacket, model: &mut SparseModel) -> Result<(), String> {
    let reg: Vec<usize> = (0..model.poses.len()).filter(|&i| model.poses[i].registered).collect();
    if reg.len() < 2 {
        return Err(format!("only {} registered cameras", reg.len()));
    }
    let mut cam_of = vec![usize::MAX; model.poses.len()];
    let lens_ids = crate::sfm::lens_groups(packet);
    let mut lens_of_group: Vec<(usize, usize)> = vec![];
    let mut prob = BaProblem::default();
    let track_pts: Vec<[f64; 3]> = model.tracks.iter().map(|t| t.xyz).collect();
    let thickness = point_cloud_thickness(&track_pts);
    let total_raw_obs: usize = model.tracks.iter().map(|t| t.obs.len()).sum();
    for &i in &reg {
        let pose = &model.poses[i];
        let g = lens_ids.get(pose.frame_idx).copied().unwrap_or(0);
        let li = match lens_of_group.iter().find(|(gg, _)| *gg == g) {
            Some((_, li)) => *li,
            None => {
                let f = &packet.frames.get(pose.frame_idx).cloned().unwrap_or_default();
                let rots: Vec<[f64; 9]> = reg
                    .iter()
                    .filter(|&&j| lens_ids.get(model.poses[j].frame_idx).copied().unwrap_or(0) == g)
                    .map(|&j| model.poses[j].r_w2c)
                    .collect();
                let span = rot_span_rad(&rots);
                let roll = roll_span_rad(&rots);
                let lens = match &packet.intrinsics {
                    Some(k) if k.fixed => BaLens::fixed_with_aspect(lens_params(pose), lens_aspect(pose)),
                    _ => {
                        let mut l = self_calibration_lens_with_geometry(
                            lens_params(pose),
                            f.width.max(1) as f64,
                            f.height.max(1) as f64,
                            rots.len(),
                            span,
                            roll,
                            thickness,
                            total_raw_obs,
                        );
                        if l.aspect_free {
                            l.aspect = lens_aspect(pose);
                        }
                        if span < 12f64.to_radians() {
                            let d = f.width.max(f.height).max(1) as f64;
                            l.prior[0] = d;
                            l.sigma[0] = 0.30 * d;
                        }
                        l
                    }
                };
                prob.lenses.push(lens);
                lens_of_group.push((g, prob.lenses.len() - 1));
                prob.lenses.len() - 1
            }
        };
        cam_of[i] = prob.cameras.len();
        prob.cameras.push(BaCamera {
            r: pose.r_w2c,
            t: pose.t_w2c,
            lens: li,
            fixed: false,
            fixed_t: [false; 3],
        });
    }
    let pose_of_frame: std::collections::HashMap<usize, usize> =
        model.poses.iter().enumerate().map(|(i, p)| (p.frame_idx, i)).collect();
    let mut samples: std::collections::HashMap<usize, std::sync::Arc<crate::features::FrameSamples>> =
        std::collections::HashMap::new();
    let mut track_of_point = vec![];
    for (ti, t) in model.tracks.iter().enumerate() {
        let mut obs = vec![];
        for &(frame, kp) in &t.obs {
            let Some(&pi) = pose_of_frame.get(&frame) else { continue };
            if cam_of[pi] == usize::MAX {
                continue;
            }
            if !samples.contains_key(&frame) {
                samples.insert(frame, crate::features::frame_samples(packet, frame)?);
            }
            let Some(xy) = samples[&frame].xy.get(kp) else { continue };
            obs.push(BaObs {
                cam: cam_of[pi],
                point: prob.points.len(),
                px: [xy[0] as f64, xy[1] as f64],
            });
        }
        if obs.len() >= 2 && t.xyz.iter().all(|v| v.is_finite()) {
            prob.obs.extend(obs);
            prob.points.push(t.xyz);
            track_of_point.push(ti);
        }
    }
    if prob.points.is_empty() {
        return Err("no tracks with two registered observations".into());
    }
    let anchor = (0..prob.cameras.len()).min_by_key(|&c| reg[c]).unwrap_or(0);
    fix_gauge(&mut prob, anchor);
    let first = solve_robust(
        &mut prob,
        &BaOptions { max_iters: 45, huber_px: 1.5, rel_tol: 1e-8 },
        RobustLoss::Cauchy(1.5),
    );
    let errs = obs_errors(&prob);
    let mut sorted: Vec<f64> = errs.iter().copied().filter(|e| e.is_finite()).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = sorted.get(sorted.len() / 2).copied().unwrap_or(1.0);
    let thr = (3.5 * 1.4826 * med).clamp(1.8, 3.8);
    let keep: Vec<bool> = errs.iter().map(|e| e.is_finite() && *e <= thr).collect();
    let mut counts = vec![0usize; prob.points.len()];
    for (o, k) in prob.obs.iter().zip(&keep) {
        if *k {
            counts[o.point] += 1;
        }
    }
    let mut remap = vec![usize::MAX; prob.points.len()];
    let mut new_points = vec![];
    let mut new_tracks = vec![];
    for (i, &c) in counts.iter().enumerate() {
        if c >= 2 {
            remap[i] = new_points.len();
            new_points.push(prob.points[i]);
            new_tracks.push(track_of_point[i]);
        }
    }
    prob.obs = prob
        .obs
        .iter()
        .zip(&keep)
        .filter(|(o, k)| **k && remap[o.point] != usize::MAX)
        .map(|(o, _)| BaObs { point: remap[o.point], ..*o })
        .collect();
    prob.points = new_points;
    let track_of_point = new_tracks;
    retriangulate_problem_points(&mut prob, thr);
    let grays: Vec<Option<std::sync::Arc<crate::features::Gray>>> = reg
        .iter()
        .map(|&pi| {
            let frame = packet.frames.get(model.poses[pi].frame_idx)?;
            if let Some(g) = crate::features::cached_gray(&frame.path) {
                return Some(g);
            }
            if frame.path.exists() {
                crate::features::load_gray(&frame.path)
                    .ok()
                    .map(|(_, g)| crate::features::remember_gray(&frame.path, g))
            } else {
                None
            }
        })
        .collect();
    let raw_anchors: Vec<[f64; 2]> = prob.obs.iter().map(|o| o.px).collect();
    let (mut polished_n, mut polished_med, mut polished_mask) =
        polish_problem_photometric_anchored(&mut prob, &raw_anchors, &grays);
    let obs_weights1: Option<Vec<f64>> = if polished_n > 0 {
        retriangulate_problem_points(&mut prob, thr);
        Some(polished_mask.iter().map(|&pm| if pm { 1.0 } else { 0.30 }).collect())
    } else {
        None
    };
    let _mid = solve_robust_weighted(
        &mut prob,
        &BaOptions { max_iters: 45, huber_px: 0.55, rel_tol: 1e-10 },
        RobustLoss::Huber(0.55),
        obs_weights1.as_deref(),
    );
    if polished_n > 0 {
        let (pn2, pm2, mask2) = polish_problem_photometric_anchored(&mut prob, &raw_anchors, &grays);
        if pn2 > 0 {
            polished_n = pn2;
            polished_med = pm2;
            for (m, &m2) in polished_mask.iter_mut().zip(&mask2) {
                *m |= m2;
            }
            retriangulate_problem_points(&mut prob, thr);
        }
    }
    let mut track_of_point = track_of_point;
    if prob.obs.len() >= 200 {
        let errs2 = obs_errors(&prob);
        let mut s2: Vec<f64> = errs2.iter().copied().filter(|e| e.is_finite()).collect();
        s2.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med2 = s2.get(s2.len() / 2).copied().unwrap_or(0.5);
        let thr2 = (2.8 * 1.4826 * med2).clamp(0.95, 1.65);
        let p92 = s2.get((s2.len() * 92) / 100).copied().unwrap_or(thr2);
        let gate2 = thr2.max(p92);
        let keep2: Vec<bool> = errs2.iter().map(|e| e.is_finite() && *e <= gate2).collect();
        let mut cnt2 = vec![0usize; prob.points.len()];
        for (o, &k) in prob.obs.iter().zip(&keep2) {
            if k {
                cnt2[o.point] += 1;
            }
        }
        let kept_obs2 = prob
            .obs
            .iter()
            .zip(&keep2)
            .filter(|(o, &k)| k && cnt2[o.point] >= 2)
            .count();
        if kept_obs2 * 100 >= prob.obs.len() * 90 && kept_obs2 < prob.obs.len() {
            let mut remap2 = vec![usize::MAX; prob.points.len()];
            let mut pts2 = Vec::with_capacity(prob.points.len());
            let mut trk2 = Vec::with_capacity(track_of_point.len());
            for (i, &c) in cnt2.iter().enumerate() {
                if c >= 2 {
                    remap2[i] = pts2.len();
                    pts2.push(prob.points[i]);
                    trk2.push(track_of_point[i]);
                }
            }
            let mut new_obs2 = Vec::with_capacity(kept_obs2);
            let mut new_pm2 = Vec::with_capacity(kept_obs2);
            for ((o, &k), &pm) in prob.obs.iter().zip(&keep2).zip(&polished_mask) {
                if k && remap2[o.point] != usize::MAX {
                    new_obs2.push(BaObs { point: remap2[o.point], ..*o });
                    new_pm2.push(pm);
                }
            }
            prob.obs = new_obs2;
            prob.points = pts2;
            track_of_point = trk2;
            polished_mask = new_pm2;
        }
    }
    let obs_weights2: Option<Vec<f64>> = if polished_n > 0 {
        Some(polished_mask.iter().map(|&pm| if pm { 1.0 } else { 0.25 }).collect())
    } else {
        None
    };
    let second = solve_robust_weighted(
        &mut prob,
        &BaOptions { max_iters: 35, huber_px: 0.5, rel_tol: 1e-10 },
        RobustLoss::Huber(0.5),
        obs_weights2.as_deref(),
    );
    let cov = covariances(&prob, 0.5);
    let errs = obs_errors(&prob);
    let (mut pol_sum, mut pol_cnt, mut unpol_sum, mut unpol_cnt) = (0.0, 0usize, 0.0, 0usize);
    for (&e, &pm) in errs.iter().zip(&polished_mask) {
        if !e.is_finite() {
            continue;
        }
        if pm {
            pol_sum += e;
            pol_cnt += 1;
        } else {
            unpol_sum += e;
            unpol_cnt += 1;
        }
    }
    let pol_mean = if pol_cnt > 0 { pol_sum / pol_cnt as f64 } else { 0.0 };
    let unpol_mean = if unpol_cnt > 0 { unpol_sum / unpol_cnt as f64 } else { 0.0 };
    for (&i, cam) in reg.iter().zip(&prob.cameras) {
        let lens = &prob.lenses[cam.lens];
        let l = &lens.p;
        let pose = &mut model.poses[i];
        pose.r_w2c = cam.r;
        pose.t_w2c = cam.t;
        pose.focal = l[0];
        pose.focal_y = lens.fy();
        pose.cx = l[1];
        pose.cy = l[2];
        pose.k1 = l[3];
        pose.k2 = l[4];
        pose.p1 = l[5];
        pose.p2 = l[6];
    }
    if let Some(c) = &cov {
        for (k, &i) in reg.iter().enumerate() {
            model.poses[i].cov_center = c.centers[k];
        }
    }
    let mut per_point: Vec<Vec<(usize, f64)>> = vec![vec![]; prob.points.len()];
    let frame_of_cam: Vec<usize> = reg.iter().map(|&i| model.poses[i].frame_idx).collect();
    let kp_lookup: std::collections::HashMap<(usize, usize), usize> = track_of_point
        .iter()
        .enumerate()
        .flat_map(|(pi, &ti)| model.tracks[ti].obs.iter().map(move |&(f, k)| ((pi, f), k)))
        .collect();
    for (o, e) in prob.obs.iter().zip(&errs) {
        per_point[o.point].push((o.cam, *e));
    }
    let mut tracks = vec![];
    let mut sum = 0.0;
    let mut count = 0usize;
    for (pi, &ti) in track_of_point.iter().enumerate() {
        let old = &model.tracks[ti];
        let obs: Vec<(usize, usize)> = per_point[pi]
            .iter()
            .filter_map(|&(c, _)| kp_lookup.get(&(pi, frame_of_cam[c])).map(|&k| (frame_of_cam[c], k)))
            .collect();
        let e: Vec<f64> = per_point[pi].iter().map(|x| x.1).filter(|e| e.is_finite()).collect();
        let mean = if e.is_empty() { f64::NAN } else { e.iter().sum::<f64>() / e.len() as f64 };
        sum += e.iter().sum::<f64>();
        count += e.len();
        tracks.push(crate::auto_types::Track3D {
            xyz: prob.points[pi],
            rgb: old.rgb,
            cov: cov.as_ref().map(|c| c.points[pi]).unwrap_or([0.0; 9]),
            reproj_err_px: mean,
            obs,
        });
    }
    model.tracks = tracks;
    model.inlier_tracks = model.tracks.len();
    model.mean_reproj_px = if count > 0 { sum / count as f64 } else { f64::NAN };
    let l0 = &prob.lenses[0];
    model.notes.push(format!(
        "bundle adjustment: rms {:.3} -> {:.3} px, outlier gate {:.2} px, polished {} obs (med {:.3} px, pol {:.3} over {} / unpol {:.3} over {}), thickness {:.3}, mean reprojection {:.3} px over {} observations, focal {:.1}/{:.1} px, k1 {:.4}, k2 {:.4}, p1 {:.5}, p2 {:.5}",
        first.initial_rms_px, second.final_rms_px, thr, polished_n, polished_med, pol_mean, pol_cnt, unpol_mean, unpol_cnt, thickness, model.mean_reproj_px, count, l0.p[0], l0.fy(), l0.p[3], l0.p[4], l0.p[5], l0.p[6]
    ));
    Ok(())
}
