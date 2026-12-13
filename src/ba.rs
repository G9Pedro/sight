use crate::auto_types::{IngestedPacket, SparseModel};
use crate::geom::{mul3, rodrigues};
use crate::linalg::{chol_inverse, Mat};
use rayon::prelude::*;

pub const LENS_PARAMS: usize = 7;

pub(crate) mod prof {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    fn table() -> Option<&'static Mutex<BTreeMap<&'static str, (f64, usize)>>> {
        static T: OnceLock<Option<Mutex<BTreeMap<&'static str, (f64, usize)>>>> = OnceLock::new();
        T.get_or_init(|| std::env::var_os("SIGHT_PROFILE").map(|_| Mutex::new(BTreeMap::new()))).as_ref()
    }

    pub fn add(label: &'static str, t0: Instant) {
        if let Some(Ok(mut m)) = table().map(|t| t.lock()) {
            let e = m.entry(label).or_insert((0.0, 0));
            e.0 += t0.elapsed().as_secs_f64();
            e.1 += 1;
        }
    }

    pub fn time<T>(label: &'static str, f: impl FnOnce() -> T) -> T {
        let t0 = Instant::now();
        let r = f();
        add(label, t0);
        r
    }

    pub fn on() -> bool {
        table().is_some()
    }

    pub fn dump(stage: &str) {
        if let Some(Ok(mut m)) = table().map(|t| t.lock()) {
            for (k, (s, n)) in m.iter() {
                eprintln!("[prof] {stage:<8} {k:<28} {s:9.3} s  x{n}");
            }
            m.clear();
        }
    }
}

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

fn linearize(cam: &BaCamera, l: &[f64; 7], x: &[f64; 3], px: &[f64; 2], huber: f64) -> Lin {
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
    let e = lin.res[0].hypot(lin.res[1]);
    lin.w = if e <= huber { 1.0 } else { huber / e };
    lin.valid = lin.res[0].is_finite() && lin.res[1].is_finite();
    lin
}

fn rho(e2: f64, huber: f64) -> f64 {
    let h2 = huber * huber;
    if e2 <= h2 {
        e2
    } else {
        2.0 * huber * e2.sqrt() - h2
    }
}

const BEHIND_PENALTY: f64 = 1e4;

const SERIAL_OBS: usize = 8192;

fn obs_error(p: &BaProblem, o: &BaObs) -> f64 {
    let c = &p.cameras[o.cam];
    match project_px(&c.r, &c.t, &p.lenses[c.lens].p, &p.points[o.point]) {
        Some(q) => (q[0] - o.px[0]).hypot(q[1] - o.px[1]),
        None => f64::INFINITY,
    }
}

pub fn obs_errors(p: &BaProblem) -> Vec<f64> {
    if p.obs.len() < SERIAL_OBS {
        return p.obs.iter().map(|o| obs_error(p, o)).collect();
    }
    p.obs.par_iter().map(|o| obs_error(p, o)).collect()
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

fn total_cost(p: &BaProblem, huber: f64) -> (f64, f64) {
    let term = |o: &BaObs| -> (f64, f64, f64) {
        let cam = &p.cameras[o.cam];
        match project_px(&cam.r, &cam.t, &p.lenses[cam.lens].p, &p.points[o.point]) {
            Some(q) => {
                let e2 = (q[0] - o.px[0]).powi(2) + (q[1] - o.px[1]).powi(2);
                if e2.is_finite() {
                    (rho(e2, huber), e2, 1.0)
                } else {
                    (BEHIND_PENALTY * huber * huber, 0.0, 0.0)
                }
            }
            None => (BEHIND_PENALTY * huber * huber, 0.0, 0.0),
        }
    };
    let add = |a: (f64, f64, f64), b: (f64, f64, f64)| (a.0 + b.0, a.1 + b.1, a.2 + b.2);
    // Fixed-size blocks keep the summation order, and so the accepted steps, independent of the thread count.
    let block = |os: &[BaObs]| os.iter().map(term).fold((0.0, 0.0, 0.0), add);
    let (c, sq, n) = if p.obs.len() < SERIAL_OBS { p.obs.chunks(1024).map(block).fold((0.0, 0.0, 0.0), add) } else { p.obs.par_chunks(1024).map(block).collect::<Vec<_>>().into_iter().fold((0.0, 0.0, 0.0), add) };
    (c + prior_cost(p), if n > 0.0 { (sq / n).sqrt() } else { 0.0 })
}

const FIXED: u32 = u32::MAX;

struct Layout {
    n: usize,
    cam_cols: Vec<[u32; 6]>,
    lens_cols: Vec<[u32; LENS_PARAMS]>,
}

fn layout(p: &BaProblem) -> Layout {
    let mut n = 0u32;
    let mut next = |free: bool| -> u32 {
        if free {
            n += 1;
            n - 1
        } else {
            FIXED
        }
    };
    let cam_cols: Vec<[u32; 6]> = p.cameras.iter().map(|c| std::array::from_fn(|k| next(!c.fixed && (k < 3 || !c.fixed_t[k - 3])))).collect();
    let lens_cols: Vec<[u32; LENS_PARAMS]> = p.lenses.iter().map(|l| std::array::from_fn(|k| next(l.free[k]))).collect();
    Layout { n: n as usize, cam_cols, lens_cols }
}

struct Groups {
    start: Vec<u32>,
    obs: Vec<u32>,
}

impl Groups {
    fn get(&self, point: usize) -> &[u32] {
        &self.obs[self.start[point] as usize..self.start[point + 1] as usize]
    }
}

fn point_groups(p: &BaProblem) -> Groups {
    let np = p.points.len();
    let mut start = vec![0u32; np + 1];
    for o in &p.obs {
        start[o.point + 1] += 1;
    }
    for i in 0..np {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut obs = vec![0u32; p.obs.len()];
    for (i, o) in p.obs.iter().enumerate() {
        obs[fill[o.point] as usize] = i as u32;
        fill[o.point] += 1;
    }
    for i in 0..np {
        obs[start[i] as usize..start[i + 1] as usize].sort_unstable_by_key(|&oi| p.obs[oi as usize].cam);
    }
    Groups { start, obs }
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

fn damped_inv(v: &[f64; 9], lambda: f64) -> Option<[f64; 9]> {
    let mut d = *v;
    let scale = (v[0] + v[4] + v[8]).abs().max(1e-12);
    for k in 0..3 {
        d[4 * k] += lambda * v[4 * k] + 1e-9 * scale;
    }
    inv3(&d)
}

#[derive(Default)]
struct Scratch {
    idx: Vec<u32>,
    w: Vec<[f64; 3]>,
    wv: Vec<[f64; 3]>,
    lens: Vec<(usize, [[f64; 3]; LENS_PARAMS])>,
}

struct System {
    s: Vec<f64>,
    b: Vec<f64>,
    diag: Vec<f64>,
}

impl System {
    fn zeros(n: usize) -> System {
        System { s: vec![0.0; n * n], b: vec![0.0; n], diag: vec![0.0; n] }
    }

    fn clear(&mut self) {
        self.s.fill(0.0);
        self.b.fill(0.0);
        self.diag.fill(0.0);
    }
}

struct PointNormal {
    v: [f64; 9],
    g: [f64; 3],
}

fn point_normal(p: &BaProblem, lay: &Layout, group: &[u32], huber: f64, sc: &mut Scratch, mut acc: Option<&mut System>) -> PointNormal {
    let n = lay.n;
    let mut v = [0.0; 9];
    let mut g = [0.0; 3];
    sc.idx.clear();
    sc.w.clear();
    sc.lens.clear();
    let mut last_cam = usize::MAX;
    let mut last_start = 0;
    for &oi in group {
        let o = &p.obs[oi as usize];
        let cam = &p.cameras[o.cam];
        let lin = linearize(cam, &p.lenses[cam.lens].p, &p.points[o.point], &o.px, huber);
        if !lin.valid {
            continue;
        }
        let w = lin.w;
        for a in 0..3 {
            for b in 0..3 {
                v[3 * a + b] += w * (lin.jp[0][a] * lin.jp[0][b] + lin.jp[1][a] * lin.jp[1][b]);
            }
            g[a] += w * (lin.jp[0][a] * lin.res[0] + lin.jp[1][a] * lin.res[1]);
        }
        let mut cols: [(u32, [f64; 2]); 6 + LENS_PARAMS] = [(FIXED, [0.0; 2]); 6 + LENS_PARAMS];
        let mut nc = 0;
        for (k, &gi) in lay.cam_cols[o.cam].iter().enumerate() {
            if gi != FIXED {
                cols[nc] = (gi, [lin.jc[0][k], lin.jc[1][k]]);
                nc += 1;
            }
        }
        let ncam = nc;
        let lens_cols = &lay.lens_cols[cam.lens];
        for (k, &gi) in lens_cols.iter().enumerate() {
            if gi != FIXED {
                cols[nc] = (gi, [lin.jl[0][k], lin.jl[1][k]]);
                nc += 1;
            }
        }
        if nc == 0 {
            continue;
        }
        if let Some(sys) = acc.as_deref_mut() {
            for i in 0..nc {
                let (gi, ji) = cols[i];
                let gi = gi as usize;
                sys.b[gi] += w * (ji[0] * lin.res[0] + ji[1] * lin.res[1]);
                let row = &mut sys.s[gi * n..(gi + 1) * n];
                for &(gj, jj) in &cols[i..nc] {
                    row[gj as usize] += w * (ji[0] * jj[0] + ji[1] * jj[1]);
                }
                sys.diag[gi] += w * (ji[0] * ji[0] + ji[1] * ji[1]);
            }
        }
        if ncam > 0 {
            if o.cam != last_cam {
                last_cam = o.cam;
                last_start = sc.idx.len();
                for &(gi, _) in &cols[..ncam] {
                    sc.idx.push(gi);
                    sc.w.push([0.0; 3]);
                }
            }
            for (i, &(_, ji)) in cols[..ncam].iter().enumerate() {
                for a in 0..3 {
                    sc.w[last_start + i][a] += w * (ji[0] * lin.jp[0][a] + ji[1] * lin.jp[1][a]);
                }
            }
        }
        if nc > ncam {
            let slot = match sc.lens.iter().position(|s| s.0 >= cam.lens) {
                Some(k) if sc.lens[k].0 == cam.lens => k,
                Some(k) => {
                    sc.lens.insert(k, (cam.lens, [[0.0; 3]; LENS_PARAMS]));
                    k
                }
                None => {
                    sc.lens.push((cam.lens, [[0.0; 3]; LENS_PARAMS]));
                    sc.lens.len() - 1
                }
            };
            let wl = &mut sc.lens[slot].1;
            for k in 0..LENS_PARAMS {
                if lens_cols[k] != FIXED {
                    for a in 0..3 {
                        wl[k][a] += w * (lin.jl[0][k] * lin.jp[0][a] + lin.jl[1][k] * lin.jp[1][a]);
                    }
                }
            }
        }
    }
    for (l, wl) in &sc.lens {
        for k in 0..LENS_PARAMS {
            let gi = lay.lens_cols[*l][k];
            if gi != FIXED {
                sc.idx.push(gi);
                sc.w.push(wl[k]);
            }
        }
    }
    PointNormal { v, g }
}

fn schur_point(n: usize, pn: &PointNormal, lambda: f64, sc: &mut Scratch, sys: &mut System) {
    if sc.idx.is_empty() {
        return;
    }
    let Some(vi) = damped_inv(&pn.v, lambda) else { return };
    let m = sc.idx.len();
    sc.wv.clear();
    for w in &sc.w {
        sc.wv.push([w[0] * vi[0] + w[1] * vi[3] + w[2] * vi[6], w[0] * vi[1] + w[1] * vi[4] + w[2] * vi[7], w[0] * vi[2] + w[1] * vi[5] + w[2] * vi[8]]);
    }
    for i in 0..m {
        let gi = sc.idx[i] as usize;
        let wv = sc.wv[i];
        sys.b[gi] -= wv[0] * pn.g[0] + wv[1] * pn.g[1] + wv[2] * pn.g[2];
        let row = &mut sys.s[gi * n..(gi + 1) * n];
        for j in i..m {
            let wj = &sc.w[j];
            row[sc.idx[j] as usize] -= wv[0] * wj[0] + wv[1] * wj[1] + wv[2] * wj[2];
        }
    }
}

struct Work {
    parts: Vec<System>,
    sys: System,
}

fn part_count(p: &BaProblem, n: usize) -> usize {
    let by_work = p.obs.len() / SERIAL_OBS + 1;
    let by_size = if n > 0 { (p.obs.len() * 64 / (n * n)).max(1) } else { 1 };
    by_work.min(by_size).min(rayon::current_num_threads().max(1)).min(p.points.len().max(1))
}

fn build_system(p: &BaProblem, lay: &Layout, groups: &Groups, huber: f64, lambda: f64, work: &mut Work) {
    let n = lay.n;
    let np = p.points.len();
    let parts = work.parts.len().max(1);
    let chunk = np.div_ceil(parts).max(1);
    let fill = |(c, sys): (usize, &mut System)| {
        sys.clear();
        let mut sc = Scratch::default();
        for point in (c * chunk).min(np)..((c + 1) * chunk).min(np) {
            let pn = point_normal(p, lay, groups.get(point), huber, &mut sc, Some(&mut *sys));
            schur_point(n, &pn, lambda, &mut sc, sys);
        }
    };
    if parts == 1 {
        work.parts.iter_mut().enumerate().for_each(fill);
    } else {
        work.parts.par_iter_mut().enumerate().for_each(fill);
    }
    let sys = &mut work.sys;
    let parts = &work.parts;
    let add = |i0: usize, rows: &mut [f64]| {
        let i1 = i0 + rows.len();
        rows.copy_from_slice(&parts[0].s[i0..i1]);
        for part in &parts[1..] {
            for (a, b) in rows.iter_mut().zip(&part.s[i0..i1]) {
                *a += b;
            }
        }
    };
    if n * n * parts.len() > 1 << 18 {
        sys.s.par_chunks_mut(n * 8).enumerate().for_each(|(c, rows)| add(c * n * 8, rows));
    } else {
        add(0, &mut sys.s);
    }
    sys.b.fill(0.0);
    sys.diag.fill(0.0);
    for part in parts {
        for i in 0..n {
            sys.b[i] += part.b[i];
            sys.diag[i] += part.diag[i];
        }
    }
    for (l, lens) in p.lenses.iter().enumerate() {
        for k in 0..LENS_PARAMS {
            let gi = lay.lens_cols[l][k];
            if gi != FIXED && lens.sigma[k] > 0.0 {
                let gi = gi as usize;
                let w = 1.0 / (lens.sigma[k] * lens.sigma[k]);
                sys.s[gi * n + gi] += w;
                sys.diag[gi] += w;
                sys.b[gi] += w * (lens.p[k] - lens.prior[k]);
            }
        }
    }
    for i in 0..n {
        sys.s[i * n + i] += lambda * sys.diag[i].max(1e-12) + 1e-12;
    }
}

#[inline]
fn dot_sub(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0f64; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

fn cholesky_upper_to_lower(a: &mut [f64], n: usize) -> bool {
    for i in 0..n {
        let (head, tail) = a.split_at_mut(i * n);
        let row = &mut tail[..=i];
        for j in 0..i {
            let rj = &head[j * n..j * n + j + 1];
            row[j] = (head[j * n + i] - dot_sub(&row[..j], &rj[..j])) / rj[j];
        }
        let d = tail[i] - dot_sub(&tail[..i], &tail[..i]);
        if !(d > 0.0) || !d.is_finite() {
            return false;
        }
        tail[i] = d.sqrt();
    }
    true
}

pub(crate) fn factor(upper: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = upper.to_vec();
    if cholesky_upper_to_lower(&mut l, n) {
        return Some(l);
    }
    let base = (0..n).map(|i| upper[i * n + i].abs()).fold(0.0, f64::max).max(1e-300);
    let mut ridge = 1e-12 * base;
    for _ in 0..12 {
        l.copy_from_slice(upper);
        for i in 0..n {
            l[i * n + i] += ridge;
        }
        if cholesky_upper_to_lower(&mut l, n) {
            return Some(l);
        }
        ridge *= 10.0;
    }
    None
}

pub(crate) fn factor_solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut y = b.to_vec();
    for i in 0..n {
        let row = &l[i * n..i * n + i + 1];
        y[i] = (y[i] - dot_sub(&row[..i], &y[..i])) / row[i];
    }
    for i in (0..n).rev() {
        let yi = y[i] / l[i * n + i];
        y[i] = yi;
        let row = &l[i * n..i * n + i];
        for (v, r) in y[..i].iter_mut().zip(row) {
            *v -= r * yi;
        }
    }
    y
}

struct Step {
    cameras: Vec<BaCamera>,
    lenses: Vec<BaLens>,
    points: Vec<[f64; 3]>,
}

fn apply_step(p: &BaProblem, lay: &Layout, groups: &Groups, dc: &[f64], huber: f64, lambda: f64) -> Step {
    let mut cameras = p.cameras.clone();
    for (i, c) in cameras.iter_mut().enumerate() {
        if c.fixed {
            continue;
        }
        let d = lay.cam_cols[i].map(|gi| if gi == FIXED { 0.0 } else { dc[gi as usize] });
        c.r = mul3(&rodrigues(&[d[0], d[1], d[2]]), &c.r);
        for k in 0..3 {
            c.t[k] += d[3 + k];
        }
    }
    let mut lenses = p.lenses.clone();
    for (l, lens) in lenses.iter_mut().enumerate() {
        for k in 0..LENS_PARAMS {
            let gi = lay.lens_cols[l][k];
            if gi != FIXED {
                lens.p[k] += dc[gi as usize];
            }
        }
        if !(lens.p[0] > 1.0) {
            lens.p[0] = p.lenses[l].p[0];
        }
    }
    let delta = |point: usize| -> [f64; 3] {
        let mut v = [0.0; 9];
        let mut rhs = [0.0; 3];
        let group = groups.get(point);
        for &oi in group {
            let o = &p.obs[oi as usize];
            let cam = &p.cameras[o.cam];
            let lin = linearize(cam, &p.lenses[cam.lens].p, &p.points[o.point], &o.px, huber);
            if !lin.valid {
                continue;
            }
            let mut e = lin.res;
            for (k, &gi) in lay.cam_cols[o.cam].iter().enumerate() {
                if gi != FIXED {
                    e[0] += lin.jc[0][k] * dc[gi as usize];
                    e[1] += lin.jc[1][k] * dc[gi as usize];
                }
            }
            for (k, &gi) in lay.lens_cols[cam.lens].iter().enumerate() {
                if gi != FIXED {
                    e[0] += lin.jl[0][k] * dc[gi as usize];
                    e[1] += lin.jl[1][k] * dc[gi as usize];
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    v[3 * a + b] += lin.w * (lin.jp[0][a] * lin.jp[0][b] + lin.jp[1][a] * lin.jp[1][b]);
                }
                rhs[a] -= lin.w * (lin.jp[0][a] * e[0] + lin.jp[1][a] * e[1]);
            }
        }
        let Some(vi) = damped_inv(&v, lambda).filter(|_| !group.is_empty()) else { return [0.0; 3] };
        let d = [vi[0] * rhs[0] + vi[1] * rhs[1] + vi[2] * rhs[2], vi[3] * rhs[0] + vi[4] * rhs[1] + vi[5] * rhs[2], vi[6] * rhs[0] + vi[7] * rhs[1] + vi[8] * rhs[2]];
        if d.iter().all(|x| x.is_finite()) {
            d
        } else {
            [0.0; 3]
        }
    };
    let moved = |(i, x): (usize, &[f64; 3])| -> [f64; 3] {
        let d = delta(i);
        [x[0] + d[0], x[1] + d[1], x[2] + d[2]]
    };
    let points = if p.obs.len() >= SERIAL_OBS { p.points.par_iter().enumerate().with_min_len(256).map(moved).collect() } else { p.points.iter().enumerate().map(moved).collect() };
    Step { cameras, lenses, points }
}

fn swap_state(p: &mut BaProblem, s: &mut Step) {
    std::mem::swap(&mut p.cameras, &mut s.cameras);
    std::mem::swap(&mut p.lenses, &mut s.lenses);
    std::mem::swap(&mut p.points, &mut s.points);
}

pub fn solve(p: &mut BaProblem, o: &BaOptions) -> BaSummary {
    let (c0, rms0) = total_cost(p, o.huber_px);
    let mut summary = BaSummary { initial_rms_px: rms0, final_rms_px: rms0, initial_cost: c0, final_cost: c0, iterations: 0 };
    if p.obs.is_empty() || p.points.is_empty() {
        return summary;
    }
    let lay = layout(p);
    let groups = point_groups(p);
    let mut work = Work { parts: (0..part_count(p, lay.n)).map(|_| System::zeros(lay.n)).collect(), sys: System::zeros(lay.n) };
    let mut lambda = 1e-4;
    let mut cost = c0;
    let mut rms = rms0;
    let mut trace: Vec<f64> = vec![];
    for it in 0..o.max_iters {
        summary.iterations = it + 1;
        let mut improved = false;
        let mut done = false;
        for _ in 0..8 {
            prof::time("ba.build_system", || build_system(p, &lay, &groups, o.huber_px, lambda, &mut work));
            let Some(l) = prof::time("ba.cholesky", || factor(&work.sys.s, lay.n)) else {
                lambda *= 10.0;
                continue;
            };
            let mut dc = factor_solve(&l, lay.n, &work.sys.b);
            for v in dc.iter_mut() {
                *v = -*v;
            }
            if !dc.iter().all(|v| v.is_finite()) {
                lambda *= 10.0;
                continue;
            }
            let mut step = prof::time("ba.apply_step", || apply_step(p, &lay, &groups, &dc, o.huber_px, lambda));
            swap_state(p, &mut step);
            let (c1, r1) = prof::time("ba.cost", || total_cost(p, o.huber_px));
            if c1.is_finite() && c1 < cost {
                let rel = (cost - c1) / cost.max(1e-300);
                if prof::on() {
                    trace.push(rel);
                }
                cost = c1;
                rms = r1;
                lambda = (lambda * 0.3).max(1e-9);
                improved = true;
                done = rel < o.rel_tol;
                break;
            }
            swap_state(p, &mut step);
            lambda *= 8.0;
        }
        if !improved || done {
            break;
        }
    }
    summary.final_cost = cost;
    summary.final_rms_px = rms;
    if prof::on() && lay.n > 60 {
        eprintln!("[ba] n={} obs={} iters={}/{} cost {:.8e} -> {:.8e} rms {:.4} -> {:.4} lambda {:.1e} trace {}", lay.n, p.obs.len(), summary.iterations, o.max_iters, c0, cost, rms0, rms, lambda, trace.iter().map(|r| format!("{r:.0e}")).collect::<Vec<_>>().join(" "));
    }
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
    let n = lay.n;
    let mut work = Work { parts: (0..part_count(p, n)).map(|_| System::zeros(n)).collect(), sys: System::zeros(n) };
    build_system(p, &lay, &groups, huber, 0.0, &mut work);
    let mut l = factor(&work.sys.s, n)?;
    for i in 0..n {
        for j in i + 1..n {
            l[i * n + j] = 0.0;
        }
    }
    let inv = chol_inverse(&Mat { n, a: l });
    let (wsq, nvalid) = p
        .obs
        .par_iter()
        .map(|o| {
            let c = &p.cameras[o.cam];
            let lin = linearize(c, &p.lenses[c.lens].p, &p.points[o.point], &o.px, huber);
            if lin.valid {
                (lin.w * (lin.res[0] * lin.res[0] + lin.res[1] * lin.res[1]), 1usize)
            } else {
                (0.0, 0)
            }
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let nfree = n + 3 * p.points.len();
    let dof = (2 * nvalid).saturating_sub(nfree).max(1);
    let sigma2 = wsq / dof as f64;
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
            let cols = &lay.cam_cols[ci];
            let mut out = [0.0; 9];
            for a1 in 0..3 {
                for b1 in 0..3 {
                    let mut s = 0.0;
                    for u in 0..6 {
                        for v in 0..6 {
                            if cols[u] != FIXED && cols[v] != FIXED {
                                s += j[a1][u] * inv.a[cols[u] as usize * n + cols[v] as usize] * j[b1][v];
                            }
                        }
                    }
                    out[3 * a1 + b1] = sigma2 * s;
                }
            }
            out
        })
        .collect();
    let points = (0..p.points.len())
        .into_par_iter()
        .map_init(Scratch::default, |sc, point| {
            let pn = point_normal(p, &lay, groups.get(point), huber, sc, None);
            let Some(vi) = damped_inv(&pn.v, 0.0) else { return [0.0; 9] };
            let m = sc.idx.len();
            let mut wv = vec![[0.0; 3]; m];
            for i in 0..m {
                for a in 0..3 {
                    wv[i][a] = sc.w[i][0] * vi[a] + sc.w[i][1] * vi[3 + a] + sc.w[i][2] * vi[6 + a];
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
                            s += wv[i][a] * inv.a[sc.idx[i] as usize * n + sc.idx[j] as usize] * wv[j][b];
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

pub fn self_calibration_lens(p: [f64; 7], width: f64, height: f64, registered: usize) -> BaLens {
    let d = width.max(height).max(1.0);
    let mut l = BaLens { p, free: [false; 7], prior: [p[0], (width - 1.0) / 2.0, (height - 1.0) / 2.0, 0.0, 0.0, 0.0, 0.0], sigma: [0.35 * p[0], 0.03 * d, 0.03 * d, 0.4, 0.8, 0.005, 0.005] };
    if registered >= 3 {
        l.free[0] = true;
        l.free[3] = true;
        l.free[4] = true;
    }
    if registered >= 6 {
        l.free[1] = true;
        l.free[2] = true;
        l.free[5] = true;
        l.free[6] = true;
    }
    l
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
                let count = reg.iter().filter(|&&j| lens_ids.get(model.poses[j].frame_idx).copied().unwrap_or(0) == g).count();
                let lens = match &packet.intrinsics {
                    Some(k) if k.fixed => BaLens::fixed(lens_params(pose)),
                    _ => self_calibration_lens(lens_params(pose), f.width.max(1) as f64, f.height.max(1) as f64, count),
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
    let huber = 1.0;
    let first = prof::time("final.solve1", || solve(&mut prob, &BaOptions { max_iters: 40, huber_px: huber, rel_tol: 1e-8 }));
    let errs = obs_errors(&prob);
    let mut sorted: Vec<f64> = errs.iter().copied().filter(|e| e.is_finite()).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = sorted.get(sorted.len() / 2).copied().unwrap_or(1.0);
    let thr = (3.0 * 1.4826 * med).clamp(2.0, 4.0);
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
    prob.obs = prob.obs.iter().zip(&keep).filter(|(o, k)| **k && remap[o.point] != usize::MAX).map(|(o, _)| BaObs { point: remap[o.point], ..*o }).collect();
    prob.points = new_points;
    let track_of_point = new_tracks;
    let second = prof::time("final.solve2", || solve(&mut prob, &BaOptions { max_iters: 40, huber_px: huber, rel_tol: 1e-9 }));
    let cov = prof::time("final.covariances", || covariances(&prob, huber));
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
    model.notes.push(format!("bundle adjustment iterations: {} + {}", first.iterations, second.iterations));
    prof::dump("ba");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f64 / (1u64 << 31) as f64) - 0.5
    }

    fn ring(cams: usize, pts: usize) -> BaProblem {
        let mut seed = 7u64;
        let lens = [900.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0];
        let mut p = BaProblem { lenses: vec![BaLens::fixed(lens)], ..Default::default() };
        for c in 0..cams {
            let a = 0.25 * (c as f64 - 0.5 * (cams - 1) as f64);
            let (s, co) = a.sin_cos();
            let r = [co, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, co];
            let center = [6.0 * s, 0.1 * c as f64, -6.0 * co];
            let t = [-(r[0] * center[0] + r[1] * center[1] + r[2] * center[2]), -(r[3] * center[0] + r[4] * center[1] + r[5] * center[2]), -(r[6] * center[0] + r[7] * center[1] + r[8] * center[2])];
            p.cameras.push(BaCamera { r, t, lens: 0, fixed: false, fixed_t: [false; 3] });
        }
        for _ in 0..pts {
            p.points.push([2.0 * noise(&mut seed), 2.0 * noise(&mut seed), 2.0 * noise(&mut seed)]);
        }
        for (pi, x) in p.points.iter().enumerate() {
            for (ci, c) in p.cameras.iter().enumerate() {
                if (pi + ci) % 5 != 0 {
                    p.obs.push(BaObs { cam: ci, point: pi, px: project_px(&c.r, &c.t, &lens, x).unwrap() });
                }
            }
        }
        p
    }

    #[test]
    fn solver_restores_a_perturbed_scene_and_leaves_fixed_cameras_alone() {
        let truth = ring(7, 80);
        let mut p = truth.clone();
        let mut seed = 99u64;
        p.cameras[0].fixed = true;
        p.cameras[3].fixed = true;
        for (i, c) in p.cameras.iter_mut().enumerate() {
            if !c.fixed {
                for k in 0..3 {
                    c.t[k] += 0.05 * noise(&mut seed) * (1 + i % 2) as f64;
                }
            }
        }
        for x in p.points.iter_mut() {
            for k in 0..3 {
                x[k] += 0.05 * noise(&mut seed);
            }
        }
        let s = solve(&mut p, &BaOptions { max_iters: 50, huber_px: 2.0, rel_tol: 1e-14 });
        assert!(s.initial_rms_px > 1.0, "perturbation too small: {}", s.initial_rms_px);
        assert!(s.final_rms_px < 1e-6, "rms {}", s.final_rms_px);
        for i in [0, 3] {
            assert_eq!(p.cameras[i].t, truth.cameras[i].t);
            assert_eq!(p.cameras[i].r, truth.cameras[i].r);
        }
        for (c, t) in p.cameras.iter().zip(&truth.cameras) {
            for k in 0..3 {
                assert!((c.t[k] - t.t[k]).abs() < 1e-6, "camera drifted: {:?} vs {:?}", c.t, t.t);
            }
        }
        for (x, t) in p.points.iter().zip(&truth.points) {
            for k in 0..3 {
                assert!((x[k] - t[k]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn self_calibration_recovers_focal_and_radial_terms() {
        let mut truth = ring(9, 150);
        let lens = [900.0, 320.0, 240.0, -0.08, 0.02, 0.0, 0.0];
        truth.lenses[0] = BaLens::fixed(lens);
        for o in truth.obs.iter_mut() {
            let c = &truth.cameras[o.cam];
            o.px = project_px(&c.r, &c.t, &lens, &truth.points[o.point]).unwrap();
        }
        let mut p = truth.clone();
        p.lenses[0] = self_calibration_lens([820.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0], 640.0, 480.0, 9);
        fix_gauge(&mut p, 0);
        let s = solve(&mut p, &BaOptions { max_iters: 100, huber_px: 2.0, rel_tol: 1e-13 });
        assert!(s.final_rms_px < 0.02, "rms {}", s.final_rms_px);
        assert!((p.lenses[0].p[0] - 900.0).abs() < 2.0, "focal {}", p.lenses[0].p[0]);
        assert!((p.lenses[0].p[3] + 0.08).abs() < 0.01, "k1 {}", p.lenses[0].p[3]);
    }

    #[test]
    fn factor_reads_only_the_upper_triangle() {
        let n = 37;
        let mut seed = 5u64;
        let g: Vec<f64> = (0..n * n).map(|_| noise(&mut seed)).collect();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                a[i * n + j] = (0..n).map(|k| g[k * n + i] * g[k * n + j]).sum::<f64>() + if i == j { 0.5 } else { 0.0 };
            }
        }
        let full = |i: usize, j: usize| if i <= j { a[i * n + j] } else { a[j * n + i] };
        let x: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.25).collect();
        let b: Vec<f64> = (0..n).map(|i| (0..n).map(|j| full(i, j) * x[j]).sum()).collect();
        let mut upper = a.clone();
        for i in 0..n {
            for j in 0..i {
                upper[i * n + j] = f64::NAN;
            }
        }
        let l = factor(&upper, n).expect("positive definite");
        let got = factor_solve(&l, n, &b);
        for i in 0..n {
            assert!((got[i] - x[i]).abs() < 1e-8, "x[{i}] = {} want {}", got[i], x[i]);
        }
    }
}
