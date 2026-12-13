use crate::auto_types::{IngestedPacket, SparseModel};
use crate::geom::{mul3, rodrigues};
use crate::linalg::{chol_inverse, chol_solve, cholesky_ridged, Mat};
use rayon::prelude::*;

pub const LENS_PARAMS: usize = 7;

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
}

impl BaLens {
    pub fn fixed(p: [f64; 7]) -> BaLens {
        BaLens { p, free: [false; 7], prior: p, sigma: [0.0; 7] }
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

#[derive(Clone, Copy, Debug, Default)]
pub struct BaSummary {
    pub initial_rms_px: f64,
    pub final_rms_px: f64,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub iterations: usize,
}

pub fn distort(l: &[f64; 7], x: f64, y: f64) -> [f64; 2] {
    let r2 = x * x + y * y;
    let rad = 1.0 + l[3] * r2 + l[4] * r2 * r2;
    [x * rad + 2.0 * l[5] * x * y + l[6] * (r2 + 2.0 * x * x), y * rad + l[5] * (r2 + 2.0 * y * y) + 2.0 * l[6] * x * y]
}

pub fn undistort(l: &[f64; 7], px: [f64; 2]) -> [f64; 2] {
    let xd = (px[0] - l[1]) / l[0];
    let yd = (px[1] - l[2]) / l[0];
    if l[3] == 0.0 && l[4] == 0.0 && l[5] == 0.0 && l[6] == 0.0 {
        return [xd, yd];
    }
    let (mut x, mut y) = (xd, yd);
    for _ in 0..30 {
        let r2 = x * x + y * y;
        let rad = 1.0 + l[3] * r2 + l[4] * r2 * r2;
        if !(rad > 0.1) {
            break;
        }
        let dx = 2.0 * l[5] * x * y + l[6] * (r2 + 2.0 * x * x);
        let dy = l[5] * (r2 + 2.0 * y * y) + 2.0 * l[6] * x * y;
        let nx = (xd - dx) / rad;
        let ny = (yd - dy) / rad;
        let step = (nx - x).abs() + (ny - y).abs();
        x = nx;
        y = ny;
        if step < 1e-12 {
            break;
        }
    }
    if x.is_finite() && y.is_finite() {
        [x, y]
    } else {
        [xd, yd]
    }
}

pub fn project_px(r: &[f64; 9], t: &[f64; 3], l: &[f64; 7], x: &[f64; 3]) -> Option<[f64; 2]> {
    let xc = [r[0] * x[0] + r[1] * x[1] + r[2] * x[2] + t[0], r[3] * x[0] + r[4] * x[1] + r[5] * x[2] + t[1], r[6] * x[0] + r[7] * x[1] + r[8] * x[2] + t[2]];
    if !(xc[2] > 1e-9) {
        return None;
    }
    let d = distort(l, xc[0] / xc[2], xc[1] / xc[2]);
    Some([l[1] + l[0] * d[0], l[2] + l[0] * d[1]])
}

#[derive(Clone, Copy)]
struct Lin {
    res: [f64; 2],
    w: f64,
    jc: [[f64; 6]; 2],
    jl: [[f64; 7]; 2],
    jp: [[f64; 3]; 2],
    valid: bool,
}

#[derive(Clone, Copy)]
enum Loss {
    Huber(f64),
    Cauchy(f64),
}

impl Loss {
    fn rho(self, e2: f64) -> f64 {
        match self {
            Loss::Huber(h) => {
                let h2 = h * h;
                if e2 <= h2 {
                    e2
                } else {
                    2.0 * h * e2.sqrt() - h2
                }
            }
            Loss::Cauchy(c) => {
                let c2 = c * c;
                c2 * (1.0 + e2 / c2).ln()
            }
        }
    }

    fn weight(self, e2: f64) -> f64 {
        match self {
            Loss::Huber(h) => {
                let h2 = h * h;
                if e2 <= h2 {
                    1.0
                } else {
                    h / e2.sqrt()
                }
            }
            Loss::Cauchy(c) => {
                let c2 = c * c;
                1.0 / (1.0 + e2 / c2)
            }
        }
    }

    fn scale(self) -> f64 {
        match self {
            Loss::Huber(h) | Loss::Cauchy(h) => h,
        }
    }
}

fn linearize(cam: &BaCamera, l: &[f64; 7], x: &[f64; 3], px: &[f64; 2], loss: Loss) -> Lin {
    let r = &cam.r;
    let rx = [r[0] * x[0] + r[1] * x[1] + r[2] * x[2], r[3] * x[0] + r[4] * x[1] + r[5] * x[2], r[6] * x[0] + r[7] * x[1] + r[8] * x[2]];
    let xc = [rx[0] + cam.t[0], rx[1] + cam.t[1], rx[2] + cam.t[2]];
    let mut lin = Lin { res: [0.0; 2], w: 0.0, jc: [[0.0; 6]; 2], jl: [[0.0; 7]; 2], jp: [[0.0; 3]; 2], valid: false };
    if !(xc[2] > 1e-9) {
        return lin;
    }
    let z = xc[2];
    let xn = xc[0] / z;
    let yn = xc[1] / z;
    let (f, k1, k2, p1, p2) = (l[0], l[3], l[4], l[5], l[6]);
    let r2 = xn * xn + yn * yn;
    let rad = 1.0 + k1 * r2 + k2 * r2 * r2;
    let drad = k1 + 2.0 * k2 * r2;
    let dxp = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
    let dyp = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
    let a = rad + 2.0 * xn * xn * drad + 2.0 * p1 * yn + 6.0 * p2 * xn;
    let b = 2.0 * xn * yn * drad + 2.0 * p1 * xn + 2.0 * p2 * yn;
    let c = b;
    let d = rad + 2.0 * yn * yn * drad + 6.0 * p1 * yn + 2.0 * p2 * xn;
    let dn = [[1.0 / z, 0.0, -xn / z], [0.0, 1.0 / z, -yn / z]];
    let mut duc = [[0.0; 3]; 2];
    for k in 0..3 {
        duc[0][k] = f * (a * dn[0][k] + b * dn[1][k]);
        duc[1][k] = f * (c * dn[0][k] + d * dn[1][k]);
    }
    for row in 0..2 {
        let g = duc[row];
        lin.jc[row][0] = g[2] * rx[1] - g[1] * rx[2];
        lin.jc[row][1] = g[0] * rx[2] - g[2] * rx[0];
        lin.jc[row][2] = g[1] * rx[0] - g[0] * rx[1];
        lin.jc[row][3] = g[0];
        lin.jc[row][4] = g[1];
        lin.jc[row][5] = g[2];
        for k in 0..3 {
            lin.jp[row][k] = g[0] * r[k] + g[1] * r[3 + k] + g[2] * r[6 + k];
        }
    }
    lin.jl[0] = [dxp, 1.0, 0.0, f * xn * r2, f * xn * r2 * r2, f * 2.0 * xn * yn, f * (r2 + 2.0 * xn * xn)];
    lin.jl[1] = [dyp, 0.0, 1.0, f * yn * r2, f * yn * r2 * r2, f * (r2 + 2.0 * yn * yn), f * 2.0 * xn * yn];
    lin.res = [l[1] + f * dxp - px[0], l[2] + f * dyp - px[1]];
    let e2 = lin.res[0] * lin.res[0] + lin.res[1] * lin.res[1];
    lin.w = loss.weight(e2);
    lin.valid = lin.res[0].is_finite() && lin.res[1].is_finite();
    lin
}

const BEHIND_PENALTY: f64 = 1e4;

pub fn obs_errors(p: &BaProblem) -> Vec<f64> {
    p.obs
        .par_iter()
        .map(|o| {
            let c = &p.cameras[o.cam];
            match project_px(&c.r, &c.t, &p.lenses[c.lens].p, &p.points[o.point]) {
                Some(q) => (q[0] - o.px[0]).hypot(q[1] - o.px[1]),
                None => f64::INFINITY,
            }
        })
        .collect()
}

fn prior_cost(p: &BaProblem) -> f64 {
    let mut s = 0.0;
    for l in &p.lenses {
        for k in 0..LENS_PARAMS {
            if l.free[k] && l.sigma[k] > 0.0 {
                let d = (l.p[k] - l.prior[k]) / l.sigma[k];
                s += d * d;
            }
        }
    }
    s
}

fn total_cost(p: &BaProblem, loss: Loss) -> (f64, f64) {
    let pen = BEHIND_PENALTY * loss.scale() * loss.scale();
    let (c, sq, n) = p
        .obs
        .par_iter()
        .map(|o| {
            let cam = &p.cameras[o.cam];
            match project_px(&cam.r, &cam.t, &p.lenses[cam.lens].p, &p.points[o.point]) {
                Some(q) => {
                    let e2 = (q[0] - o.px[0]).powi(2) + (q[1] - o.px[1]).powi(2);
                    if e2.is_finite() {
                        (loss.rho(e2), e2, 1.0)
                    } else {
                        (pen, 0.0, 0.0)
                    }
                }
                None => (pen, 0.0, 0.0),
            }
        })
        .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    (c + prior_cost(p), if n > 0.0 { (sq / n).sqrt() } else { 0.0 })
}

struct Layout {
    n: usize,
    free: Vec<bool>,
    lens_off: usize,
}

fn layout(p: &BaProblem) -> Layout {
    let nc = p.cameras.len();
    let n = 6 * nc + LENS_PARAMS * p.lenses.len();
    let mut free = vec![false; n];
    for (i, c) in p.cameras.iter().enumerate() {
        if c.fixed {
            continue;
        }
        for k in 0..3 {
            free[6 * i + k] = true;
            free[6 * i + 3 + k] = !c.fixed_t[k];
        }
    }
    for (l, lens) in p.lenses.iter().enumerate() {
        for k in 0..LENS_PARAMS {
            free[6 * nc + LENS_PARAMS * l + k] = lens.free[k];
        }
    }
    Layout { n, free, lens_off: 6 * nc }
}

fn point_groups(p: &BaProblem) -> Vec<Vec<usize>> {
    let mut g = vec![vec![]; p.points.len()];
    for (i, o) in p.obs.iter().enumerate() {
        g[o.point].push(i);
    }
    g
}

fn inv3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if !(det.abs() > 1e-300) || !det.is_finite() {
        return None;
    }
    let id = 1.0 / det;
    Some([
        (m[4] * m[8] - m[5] * m[7]) * id,
        (m[2] * m[7] - m[1] * m[8]) * id,
        (m[1] * m[5] - m[2] * m[4]) * id,
        (m[5] * m[6] - m[3] * m[8]) * id,
        (m[0] * m[8] - m[2] * m[6]) * id,
        (m[2] * m[3] - m[0] * m[5]) * id,
        (m[3] * m[7] - m[4] * m[6]) * id,
        (m[1] * m[6] - m[0] * m[7]) * id,
        (m[0] * m[4] - m[1] * m[3]) * id,
    ])
}

struct PointBlock {
    idx: Vec<usize>,
    w: Vec<[f64; 3]>,
    v: [f64; 9],
    g: [f64; 3],
}

fn point_block(p: &BaProblem, lay: &Layout, lins: &[Lin], group: &[usize], u_acc: Option<(&mut [f64], &mut [f64], &mut [f64])>) -> PointBlock {
    let mut idx: Vec<usize> = Vec::with_capacity(group.len() * 6 + LENS_PARAMS);
    let mut wloc: Vec<[f64; 3]> = Vec::with_capacity(idx.capacity());
    let mut v = [0.0; 9];
    let mut g = [0.0; 3];
    let mut u_acc = u_acc;
    for &oi in group {
        let lin = &lins[oi];
        if !lin.valid {
            continue;
        }
        let o = &p.obs[oi];
        let cam = &p.cameras[o.cam];
        let w = lin.w;
        for a in 0..3 {
            for b in 0..3 {
                v[3 * a + b] += w * (lin.jp[0][a] * lin.jp[0][b] + lin.jp[1][a] * lin.jp[1][b]);
            }
            g[a] += w * (lin.jp[0][a] * lin.res[0] + lin.jp[1][a] * lin.res[1]);
        }
        let mut cols: [(usize, [f64; 2]); 13] = [(usize::MAX, [0.0; 2]); 13];
        let mut nc = 0;
        for k in 0..6 {
            let gi = 6 * o.cam + k;
            if lay.free[gi] {
                cols[nc] = (gi, [lin.jc[0][k], lin.jc[1][k]]);
                nc += 1;
            }
        }
        for k in 0..LENS_PARAMS {
            let gi = lay.lens_off + LENS_PARAMS * cam.lens + k;
            if lay.free[gi] {
                cols[nc] = (gi, [lin.jl[0][k], lin.jl[1][k]]);
                nc += 1;
            }
        }
        if let Some((s, b, diag)) = u_acc.as_mut() {
            let n = lay.n;
            for i in 0..nc {
                let (gi, ji) = cols[i];
                b[gi] += w * (ji[0] * lin.res[0] + ji[1] * lin.res[1]);
                for j in 0..nc {
                    let (gj, jj) = cols[j];
                    let val = w * (ji[0] * jj[0] + ji[1] * jj[1]);
                    s[gi * n + gj] += val;
                    if gi == gj {
                        diag[gi] += val;
                    }
                }
            }
        }
        for i in 0..nc {
            let (gi, ji) = cols[i];
            let pos = match idx.iter().position(|&x| x == gi) {
                Some(k) => k,
                None => {
                    idx.push(gi);
                    wloc.push([0.0; 3]);
                    idx.len() - 1
                }
            };
            for a in 0..3 {
                wloc[pos][a] += w * (ji[0] * lin.jp[0][a] + ji[1] * lin.jp[1][a]);
            }
        }
    }
    PointBlock { idx, w: wloc, v, g }
}

fn damped_inv(v: &[f64; 9], lambda: f64) -> Option<[f64; 9]> {
    let mut d = *v;
    let scale = (v[0] + v[4] + v[8]).abs().max(1e-12);
    for k in 0..3 {
        d[4 * k] += lambda * v[4 * k] + 1e-9 * scale;
    }
    inv3(&d)
}

struct System {
    s: Vec<f64>,
    b: Vec<f64>,
    diag: Vec<f64>,
}

fn build_system(p: &BaProblem, lay: &Layout, lins: &[Lin], groups: &[Vec<usize>], lambda: f64) -> System {
    let n = lay.n;
    let threads = rayon::current_num_threads().max(1);
    let chunk = groups.len().div_ceil(threads).max(1);
    let parts: Vec<System> = groups
        .par_chunks(chunk)
        .map(|gs| {
            let mut s = vec![0.0; n * n];
            let mut b = vec![0.0; n];
            let mut diag = vec![0.0; n];
            for group in gs {
                let pb = point_block(p, lay, lins, group, Some((&mut s, &mut b, &mut diag)));
                if pb.idx.is_empty() {
                    continue;
                }
                let Some(vi) = damped_inv(&pb.v, lambda) else { continue };
                let m = pb.idx.len();
                let mut wv = vec![[0.0; 3]; m];
                for i in 0..m {
                    for a in 0..3 {
                        wv[i][a] = pb.w[i][0] * vi[a] + pb.w[i][1] * vi[3 + a] + pb.w[i][2] * vi[6 + a];
                    }
                }
                for i in 0..m {
                    let gi = pb.idx[i];
                    b[gi] -= wv[i][0] * pb.g[0] + wv[i][1] * pb.g[1] + wv[i][2] * pb.g[2];
                    let row = gi * n;
                    for j in 0..m {
                        let gj = pb.idx[j];
                        s[row + gj] -= wv[i][0] * pb.w[j][0] + wv[i][1] * pb.w[j][1] + wv[i][2] * pb.w[j][2];
                    }
                }
            }
            System { s, b, diag }
        })
        .collect();
    let mut sys = System { s: vec![0.0; n * n], b: vec![0.0; n], diag: vec![0.0; n] };
    for part in parts {
        sys.s.par_iter_mut().zip(part.s.par_iter()).for_each(|(a, b)| *a += b);
        for i in 0..n {
            sys.b[i] += part.b[i];
            sys.diag[i] += part.diag[i];
        }
    }
    let nc = p.cameras.len();
    for (l, lens) in p.lenses.iter().enumerate() {
        for k in 0..LENS_PARAMS {
            let gi = 6 * nc + LENS_PARAMS * l + k;
            if lens.free[k] && lens.sigma[k] > 0.0 {
                let w = 1.0 / (lens.sigma[k] * lens.sigma[k]);
                sys.s[gi * n + gi] += w;
                sys.diag[gi] += w;
                sys.b[gi] += w * (lens.p[k] - lens.prior[k]);
            }
        }
    }
    for i in 0..n {
        if !lay.free[i] {
            for j in 0..n {
                sys.s[i * n + j] = 0.0;
                sys.s[j * n + i] = 0.0;
            }
            sys.s[i * n + i] = 1.0;
            sys.b[i] = 0.0;
        } else {
            let d = sys.diag[i].max(1e-12);
            sys.s[i * n + i] += lambda * d + 1e-12;
        }
    }
    sys
}

fn apply_step(p: &BaProblem, lay: &Layout, lins: &[Lin], groups: &[Vec<usize>], dc: &[f64], lambda: f64) -> BaProblem {
    let mut q = p.clone();
    for (i, c) in q.cameras.iter_mut().enumerate() {
        if c.fixed {
            continue;
        }
        let w = [dc[6 * i], dc[6 * i + 1], dc[6 * i + 2]];
        c.r = mul3(&rodrigues(&w), &c.r);
        for k in 0..3 {
            c.t[k] += dc[6 * i + 3 + k];
        }
    }
    for (l, lens) in q.lenses.iter_mut().enumerate() {
        for k in 0..LENS_PARAMS {
            if lens.free[k] {
                lens.p[k] += dc[lay.lens_off + LENS_PARAMS * l + k];
            }
        }
        if !(lens.p[0] > 1.0) {
            lens.p[0] = p.lenses[l].p[0];
        }
    }
    let deltas: Vec<Option<[f64; 3]>> = groups
        .par_iter()
        .map(|group| {
            let pb = point_block(p, lay, lins, group, None);
            if group.is_empty() {
                return None;
            }
            let vi = damped_inv(&pb.v, lambda)?;
            let mut rhs = [-pb.g[0], -pb.g[1], -pb.g[2]];
            for (i, &gi) in pb.idx.iter().enumerate() {
                for a in 0..3 {
                    rhs[a] -= pb.w[i][a] * dc[gi];
                }
            }
            Some([vi[0] * rhs[0] + vi[1] * rhs[1] + vi[2] * rhs[2], vi[3] * rhs[0] + vi[4] * rhs[1] + vi[5] * rhs[2], vi[6] * rhs[0] + vi[7] * rhs[1] + vi[8] * rhs[2]])
        })
        .collect();
    for (pt, d) in q.points.iter_mut().zip(deltas) {
        if let Some(d) = d {
            if d.iter().all(|v| v.is_finite()) {
                for k in 0..3 {
                    pt[k] += d[k];
                }
            }
        }
    }
    q
}

fn linearize_all(p: &BaProblem, loss: Loss) -> Vec<Lin> {
    p.obs
        .par_iter()
        .map(|o| {
            let c = &p.cameras[o.cam];
            linearize(c, &p.lenses[c.lens].p, &p.points[o.point], &o.px, loss)
        })
        .collect()
}

pub fn solve(p: &mut BaProblem, o: &BaOptions) -> BaSummary {
    solve_with_loss(p, o, Loss::Huber(o.huber_px))
}

fn solve_with_loss(p: &mut BaProblem, o: &BaOptions, loss: Loss) -> BaSummary {
    let (c0, rms0) = total_cost(p, loss);
    let mut summary = BaSummary { initial_rms_px: rms0, final_rms_px: rms0, initial_cost: c0, final_cost: c0, iterations: 0 };
    if p.obs.is_empty() || p.points.is_empty() {
        return summary;
    }
    let lay = layout(p);
    let groups = point_groups(p);
    let mut lambda = 1e-4;
    let mut cost = c0;
    for it in 0..o.max_iters {
        summary.iterations = it + 1;
        let lins = linearize_all(p, loss);
        let mut improved = false;
        for _ in 0..8 {
            let sys = build_system(p, &lay, &lins, &groups, lambda);
            let n = lay.n;
            let mut sc = vec![1.0; n];
            for i in 0..n {
                if lay.free[i] {
                    sc[i] = 1.0 / sys.s[i * n + i].max(1e-12).sqrt();
                }
            }
            let mut sa = sys.s;
            for i in 0..n {
                let si = sc[i];
                for j in 0..n {
                    sa[i * n + j] *= si * sc[j];
                }
            }
            let sb: Vec<f64> = sys.b.iter().zip(&sc).map(|(b, s)| b * s).collect();
            let mat = Mat { n, a: sa };
            let Some((l, _)) = cholesky_ridged(&mat) else {
                lambda *= 10.0;
                continue;
            };
            let sol = chol_solve(&l, &sb);
            let dc: Vec<f64> = sol.iter().zip(&sc).map(|(v, s)| -v * s).collect();
            if !dc.iter().all(|v| v.is_finite()) {
                lambda *= 10.0;
                continue;
            }
            let q = apply_step(p, &lay, &lins, &groups, &dc, lambda);
            let (c1, _) = total_cost(&q, loss);
            if c1.is_finite() && c1 < cost {
                let rel = (cost - c1) / cost.max(1e-300);
                *p = q;
                cost = c1;
                lambda = (lambda * 0.3).max(1e-9);
                improved = true;
                if rel < o.rel_tol {
                    let (c, rms) = total_cost(p, loss);
                    summary.final_cost = c;
                    summary.final_rms_px = rms;
                    return summary;
                }
                break;
            }
            lambda *= 8.0;
        }
        if !improved {
            break;
        }
    }
    let (c, rms) = total_cost(p, loss);
    summary.final_cost = c;
    summary.final_rms_px = rms;
    summary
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
        let k = (0..3).max_by(|&a, &b| rd[a].abs().partial_cmp(&rd[b].abs()).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0);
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
    let lay = layout(p);
    if lay.n > 1500 {
        return None;
    }
    let groups = point_groups(p);
    let lins = linearize_all(p, Loss::Huber(huber));
    let sys = build_system(p, &lay, &lins, &groups, 0.0);
    let (l, _) = cholesky_ridged(&Mat { n: lay.n, a: sys.s })?;
    let mut inv = chol_inverse(&l);
    for i in 0..lay.n {
        if !lay.free[i] {
            for j in 0..lay.n {
                inv.a[i * lay.n + j] = 0.0;
                inv.a[j * lay.n + i] = 0.0;
            }
        }
    }
    let (wsq, nvalid) = lins.iter().filter(|l| l.valid).fold((0.0, 0usize), |a, l| (a.0 + l.w * (l.res[0] * l.res[0] + l.res[1] * l.res[1]), a.1 + 1));
    let nfree = lay.free.iter().filter(|f| **f).count() + 3 * p.points.len();
    let dof = (2 * nvalid).saturating_sub(nfree).max(1);
    let sigma2 = wsq / dof as f64;
    let n = lay.n;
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
            let mut out = [0.0; 9];
            for a1 in 0..3 {
                for b1 in 0..3 {
                    let mut s = 0.0;
                    for u in 0..6 {
                        for v in 0..6 {
                            s += j[a1][u] * inv.a[(6 * ci + u) * n + 6 * ci + v] * j[b1][v];
                        }
                    }
                    out[3 * a1 + b1] = sigma2 * s;
                }
            }
            out
        })
        .collect();
    let points = groups
        .par_iter()
        .map(|group| {
            let pb = point_block(p, &lay, &lins, group, None);
            let Some(vi) = damped_inv(&pb.v, 0.0) else { return [0.0; 9] };
            let m = pb.idx.len();
            let mut wv = vec![[0.0; 3]; m];
            for i in 0..m {
                for a in 0..3 {
                    wv[i][a] = pb.w[i][0] * vi[a] + pb.w[i][1] * vi[3 + a] + pb.w[i][2] * vi[6 + a];
                }
            }
            let mut out = vi;
            for a in 0..3 {
                for b in 0..3 {
                    let mut s = 0.0;
                    for i in 0..m {
                        if wv[i][a] == 0.0 {
                            continue;
                        }
                        for j in 0..m {
                            s += wv[i][a] * inv.a[pb.idx[i] * n + pb.idx[j]] * wv[j][b];
                        }
                    }
                    out[3 * a + b] += s;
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

pub fn self_calibration_lens_with_diversity(mut p: [f64; 7], width: f64, height: f64, registered: usize, rot_span: f64) -> BaLens {
    let d = width.max(height).max(1.0);
    let high_rot = rot_span >= 12f64.to_radians();
    if !high_rot {
        p[1] = (width - 1.0) / 2.0;
        p[2] = (height - 1.0) / 2.0;
        p[4] = 0.0;
        p[5] = 0.0;
        p[6] = 0.0;
    }
    let mut l = BaLens {
        p,
        free: [false; 7],
        prior: [p[0], (width - 1.0) / 2.0, (height - 1.0) / 2.0, 0.0, 0.0, 0.0, 0.0],
        sigma: [
            0.35 * p[0],
            0.03 * d,
            0.03 * d,
            if high_rot { 0.4 } else { 0.15 },
            0.8,
            0.002,
            0.002,
        ],
    };
    if registered >= 3 {
        l.free[0] = true;
        l.free[3] = true;
        l.free[4] = high_rot;
    }
    if registered >= 6 && high_rot {
        l.free[1] = true;
        l.free[2] = true;
        l.free[5] = true;
        l.free[6] = true;
    }
    l
}

pub fn self_calibration_lens(p: [f64; 7], width: f64, height: f64, registered: usize) -> BaLens {
    self_calibration_lens_with_diversity(p, width, height, registered, 1.0)
}

fn rot_span_rad(rots: &[[f64; 9]]) -> f64 {
    if rots.len() < 2 {
        return 0.0;
    }
    let r0 = rots[0];
    let mut best = 0.0f64;
    for r in &rots[1..] {
        let tr = r[0] * r0[0] + r[1] * r0[1] + r[2] * r0[2]
            + r[3] * r0[3] + r[4] * r0[4] + r[5] * r0[5]
            + r[6] * r0[6] + r[7] * r0[7] + r[8] * r0[8];
        let a = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
        if a > best {
            best = a;
        }
    }
    best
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
                let lens = match &packet.intrinsics {
                    Some(k) if k.fixed => BaLens::fixed(lens_params(pose)),
                    _ => {
                        let mut l = self_calibration_lens_with_diversity(lens_params(pose), f.width.max(1) as f64, f.height.max(1) as f64, rots.len(), span);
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
        prob.cameras.push(BaCamera { r: pose.r_w2c, t: pose.t_w2c, lens: li, fixed: false, fixed_t: [false; 3] });
    }
    let pose_of_frame: std::collections::HashMap<usize, usize> = model.poses.iter().enumerate().map(|(i, p)| (p.frame_idx, i)).collect();
    let mut samples: std::collections::HashMap<usize, std::sync::Arc<crate::features::FrameSamples>> = std::collections::HashMap::new();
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
            obs.push(BaObs { cam: cam_of[pi], point: prob.points.len(), px: [xy[0] as f64, xy[1] as f64] });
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
    let prune_pass = |prob: &mut BaProblem, track_of_point: &mut Vec<usize>, mult: f64, lo: f64, hi: f64, max_drop_frac: f64| -> f64 {
        let errs = obs_errors(prob);
        let mut sorted: Vec<f64> = errs.iter().copied().filter(|e| e.is_finite()).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = sorted.get(sorted.len() / 2).copied().unwrap_or(1.0);
        let mut thr = (mult * 1.4826 * med).clamp(lo, hi);
        if !sorted.is_empty() && max_drop_frac > 0.0 && max_drop_frac < 1.0 {
            let floor_idx = (((1.0 - max_drop_frac) * sorted.len() as f64).floor() as usize).min(sorted.len() - 1);
            thr = thr.max(sorted[floor_idx]);
        }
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
        if new_points.is_empty() {
            return thr;
        }
        prob.obs = prob.obs.iter().zip(&keep).filter(|(o, k)| **k && remap[o.point] != usize::MAX).map(|(o, _)| BaObs { point: remap[o.point], ..*o }).collect();
        prob.points = new_points;
        *track_of_point = new_tracks;
        thr
    };
    let huber = 1.0;
    let first = solve_with_loss(&mut prob, &BaOptions { max_iters: 40, huber_px: huber, rel_tol: 1e-6 }, Loss::Cauchy(0.9));
    prune_pass(&mut prob, &mut track_of_point, 3.5, 1.7, 3.5, 0.08);
    solve_with_loss(&mut prob, &BaOptions { max_iters: 35, huber_px: 0.7, rel_tol: 1e-6 }, Loss::Cauchy(0.65));
    let thr = prune_pass(&mut prob, &mut track_of_point, 3.0, 1.45, 2.6, 0.06);
    let second = solve_with_loss(&mut prob, &BaOptions { max_iters: 30, huber_px: huber, rel_tol: 1e-7 }, Loss::Huber(0.85));
    let cov = covariances(&prob, huber);
    let errs = obs_errors(&prob);
    for (&i, cam) in reg.iter().zip(&prob.cameras) {
        let l = &prob.lenses[cam.lens].p;
        let pose = &mut model.poses[i];
        pose.r_w2c = cam.r;
        pose.t_w2c = cam.t;
        pose.focal = l[0];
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
        let obs: Vec<(usize, usize)> = per_point[pi].iter().filter_map(|&(c, _)| kp_lookup.get(&(pi, frame_of_cam[c])).map(|&k| (frame_of_cam[c], k))).collect();
        let e: Vec<f64> = per_point[pi].iter().map(|x| x.1).filter(|e| e.is_finite()).collect();
        let mean = if e.is_empty() { f64::NAN } else { e.iter().sum::<f64>() / e.len() as f64 };
        sum += e.iter().sum::<f64>();
        count += e.len();
        tracks.push(crate::auto_types::Track3D { xyz: prob.points[pi], rgb: old.rgb, cov: cov.as_ref().map(|c| c.points[pi]).unwrap_or([0.0; 9]), reproj_err_px: mean, obs });
    }
    model.tracks = tracks;
    model.inlier_tracks = model.tracks.len();
    model.mean_reproj_px = if count > 0 { sum / count as f64 } else { f64::NAN };
    let l0 = &prob.lenses[0].p;
    model.notes.push(format!(
        "bundle adjustment: rms {:.3} -> {:.3} px, outlier gate {:.2} px, mean reprojection {:.3} px over {} observations, focal {:.1} px, k1 {:.4}, k2 {:.4}",
        first.initial_rms_px, second.final_rms_px, thr, model.mean_reproj_px, count, l0[0], l0[3], l0[4]
    ));
    Ok(())
}
