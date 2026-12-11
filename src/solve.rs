use crate::geom::*;
use crate::linalg::*;
use crate::priors::Priors;
use crate::problem::*;
use crate::scene::*;
use indexmap::IndexMap;
use rayon::prelude::*;
use serde_json::{json, Value};

type R<T> = Result<T, String>;
pub type Func<'a> = Box<dyn Fn(&[f64]) -> f64 + Sync + 'a>;

pub fn jac_cols(f: &(dyn Fn(&[f64]) -> Vec<f64> + Sync), p: &[f64], r0: &[f64], central: bool) -> Vec<Vec<f64>> {
    (0..p.len())
        .into_par_iter()
        .map(|k| {
            let mut q = p.to_vec();
            if central {
                let h = 1e-5 * p[k].abs().max(1.0);
                q[k] = p[k] + h;
                let a = f(&q);
                q[k] = p[k] - h;
                let b = f(&q);
                a.iter().zip(&b).map(|(x, y)| (x - y) / (2.0 * h)).collect()
            } else {
                let h = 1e-7 * p[k].abs().max(1.0);
                q[k] = p[k] + h;
                let a = f(&q);
                a.iter().zip(r0).map(|(x, y)| (x - y) / h).collect()
            }
        })
        .collect()
}

pub fn normal(cols: &[Vec<f64>]) -> Mat {
    let p = cols.len();
    let nz: Vec<Vec<(usize, f64)>> = cols.par_iter().map(|c| c.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(i, v)| (i, *v)).collect()).collect();
    let rows: Vec<Vec<f64>> = (0..p)
        .into_par_iter()
        .map(|i| {
            let mut out = vec![0.0; p];
            for j in i..p {
                let (a, b) = (&nz[i], &nz[j]);
                if a.is_empty() || b.is_empty() || a[a.len() - 1].0 < b[0].0 || b[b.len() - 1].0 < a[0].0 {
                    continue;
                }
                let col = &cols[j];
                let mut s = 0.0;
                for &(r, v) in a {
                    s += v * col[r];
                }
                out[j] = s;
            }
            out
        })
        .collect();
    let mut m = Mat::zeros(p);
    for i in 0..p {
        for j in i..p {
            m.a[i * p + j] = rows[i][j];
            m.a[j * p + i] = rows[i][j];
        }
    }
    m
}

pub fn lm(f: &(dyn Fn(&[f64]) -> Vec<f64> + Sync), start: &[f64], iters: usize) -> (Vec<f64>, f64) {
    let mut p = start.to_vec();
    let mut r = f(&p);
    let mut cost: f64 = r.iter().map(|x| x * x).sum();
    if !cost.is_finite() {
        return (p, f64::INFINITY);
    }
    let mut lambda = 1e-3;
    let n = p.len();
    for _ in 0..iters {
        let cols = jac_cols(f, &p, &r, false);
        let jtj = normal(&cols);
        let g: Vec<f64> = cols.par_iter().map(|c| c.iter().zip(&r).map(|(a, b)| a * b).sum()).collect();
        let mut improved = false;
        for _ in 0..12 {
            let mut a = jtj.clone();
            for i in 0..n {
                a.a[i * n + i] += lambda * jtj.a[i * n + i].max(1e-12) + 1e-12;
            }
            let Some(l) = cholesky(&a) else {
                lambda *= 10.0;
                continue;
            };
            let d = chol_solve(&l, &g.iter().map(|x| -x).collect::<Vec<_>>());
            let q: Vec<f64> = p.iter().zip(&d).map(|(a, b)| a + b).collect();
            let rq = f(&q);
            let cq: f64 = rq.iter().map(|x| x * x).sum();
            if cq.is_finite() && cq < cost {
                let rel = (cost - cq) / cost.max(1e-300);
                p = q;
                r = rq;
                cost = cq;
                lambda = (lambda / 3.0).max(1e-12);
                improved = true;
                if rel < 1e-12 {
                    return (p, cost);
                }
                break;
            }
            lambda *= 4.0;
        }
        if !improved {
            break;
        }
    }
    (p, cost)
}

pub fn lm_sparse(c: &Compiled, prob: &Problem, start: &[f64], iters: usize) -> (Vec<f64>, f64) {
    let mut p = start.to_vec();
    let mut cost = cost_of(c, prob, &p);
    if !cost.is_finite() {
        return (p, f64::INFINITY);
    }
    let mut lambda = 1e-3;
    let mut nu = 2.0;
    for _ in 0..iters {
        let (rows, _, _) = prob.linearize_sparse(c, &p, false);
        let sys = SchurSystem::assemble(prob.partition.clone(), &rows);
        let mut improved = false;
        for _ in 0..14 {
            let Some(d) = sys.solve_damped(lambda) else {
                lambda = (lambda * 8.0).min(1e12);
                continue;
            };
            let q: Vec<f64> = p.iter().zip(&d).map(|(a, b)| a + b).collect();
            let cq = cost_of(c, prob, &q);
            if cq.is_finite() && cq < cost {
                let mut lin_gain = 0.0;
                for row in &rows {
                    let w2 = row.weight * row.weight;
                    if !(w2 > 0.0) {
                        continue;
                    }
                    let jd: f64 = row.entries.iter().map(|&(k, v)| v * d[k]).sum();
                    lin_gain += w2 * (-2.0 * row.res * jd - jd * jd);
                }
                let rho = if lin_gain > 1e-18 { (cost - cq) / lin_gain } else { 0.5 };
                let rel = (cost - cq) / cost.max(1e-300);
                p = q;
                cost = cq;
                let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                lambda = (lambda * factor).clamp(1e-12, 1e10);
                nu = 2.0;
                improved = true;
                if rel < 1e-13 {
                    return (p, cost);
                }
                break;
            }
            lambda = (lambda * nu).min(1e12);
            nu = (nu * 2.0).min(64.0);
        }
        if !improved {
            break;
        }
    }
    (p, cost)
}

pub struct Fit {
    pub c: Compiled,
    pub prob: Problem,
    pub p: Vec<f64>,
    pub notes: Vec<String>,
    pub chi2: f64,
    pub dof: i64,
    pub vf: f64,
    pub cov: Option<Mat>,
    pub scov: Option<SchurCov>,
    pub rows: Vec<SparseRow>,
    pub cols: Vec<Vec<f64>>,
    pub labels: Vec<Label>,
    pub data_rows: usize,
    pub ms: f64,
}

struct Cand {
    st: Start,
    prob: Problem,
    cost: f64,
}

fn cost_of(c: &Compiled, prob: &Problem, p: &[f64]) -> f64 {
    prob.residuals(c, p, None).iter().map(|x| x * x).sum()
}

fn one_view_start(sc: &Scene, c: &Compiled, sizes: &IndexMap<String, [f64; 2]>, priors: &Priors, seed: usize, like: &Start) -> Option<(Start, f64)> {
    let n = c.n();
    let picked_n = n - c.unpicked.len();
    let whole: Vec<usize> = (0..c.nv()).filter(|v| c.seen[*v].len() == picked_n).collect();
    let v0 = if whole.contains(&seed) { seed } else { *whole.first()? };
    let name = &c.views[v0];
    let mut view = sc.views[name].clone();
    view.lens = None;
    view.lens_sigma = None;
    let mut sub = sc.clone();
    sub.state = None;
    sub.measures = vec![];
    sub.views = IndexMap::from([(name.clone(), view)]);
    for spec in sub.points.values_mut() {
        spec.retain(|k, _| k == name || k == "sigmaPx");
    }
    for circ in sub.circles.values_mut() {
        circ.rim.retain(|k, _| k == name);
    }
    sub.shadows.retain(|s| s.view == *name);
    for cy in sub.cylinders.values_mut() {
        cy.limbs.retain(|k, _| k == name);
    }
    sub.cylinders.retain(|_, cy| !cy.limbs.is_empty());
    let one = fit(&sub, sizes, priors, true, None).ok()?;
    let cam0 = one.prob.cam(&one.c, &one.p, 0);
    let x: Vec<V3> = c.refs.iter().map(|nm| one.c.ref_index.get(nm).map(|r| one.prob.at(&one.p, *r))).collect::<Option<Vec<_>>>()?;
    let mut cams = vec![];
    for v in 0..c.nv() {
        if v == v0 {
            cams.push(cam0);
            continue;
        }
        let pairs: Vec<(usize, V2)> = c.seen[v].iter().map(|(r, q)| (*r, *q)).collect();
        if pairs.len() < 4 {
            return None;
        }
        let world: Vec<V3> = pairs.iter().map(|(r, _)| x[*r]).collect();
        let image: Vec<V2> = pairs.iter().map(|(_, q)| *q).collect();
        let mid = world.iter().fold([0.0; 3], |s, p| add(&s, p, 1.0 / world.len() as f64));
        let [w, h] = c.sizes[v];
        let f = c.specs[v].fov_deg.map(|fd| w / 2.0 / (fd / 2.0 / RAD).tan()).unwrap_or(cam0.f * w / c.sizes[v0][0]);
        let mut best: Option<(f64, Camera)> = None;
        for k in 0..24 {
            let az = 15.0 * k as f64;
            let back = rz(-az);
            let r = mul3(&cam0.r, &back);
            let t = add(&mv3(&cam0.r, &crate::geom::sub(&mid, &mv3(&back, &mid))), &cam0.t, 1.0);
            let cam = refine_camera(&Camera { f, cx: w / 2.0, cy: h / 2.0, r, t, k1: 0.0 }, &world, &image, true);
            let rms = (world.iter().zip(&image).map(|(p, q)| dist2(&cam.project(p).0, q).powi(2)).sum::<f64>() / world.len() as f64).sqrt();
            if rms.is_finite() && best.map_or(true, |b| rms < b.0) && world.iter().all(|p| cam.project(p).1 > 0.0) {
                best = Some((rms, cam));
            }
        }
        cams.push(best?.1);
    }
    let radii: Vec<f64> = c.circles.iter().map(|ci| one.c.circles.iter().position(|x| x.name == ci.name).map(|i| one.p[one.prob.ro + i]).unwrap_or(0.0)).collect();
    if radii.iter().any(|r| !(*r > 0.0)) {
        return None;
    }
    let fov = 2.0 * (c.sizes[v0][0] / 2.0 / cam0.f).atan() * RAD;
    Some((Start { wps: vec![], x, radii, orphans: like.orphans.clone(), loose: like.loose.clone(), notes: like.notes.clone(), ranges: None, cams: Some(cams) }, fov))
}

fn pnp(world: &[V3], image: &[V2], w: f64, h: f64, fov: Option<f64>) -> Vec<(f64, Camera)> {
    let n = world.len() as f64;
    let cen = [world.iter().map(|p| p[0]).sum::<f64>() / n, world.iter().map(|p| p[1]).sum::<f64>() / n, world.iter().map(|p| p[2]).sum::<f64>() / n];
    let spread = world.iter().map(|p| (p[0] - cen[0]).hypot(p[1] - cen[1])).fold(5.0, f64::max);
    let fs: Vec<f64> = match fov {
        Some(fd) => vec![w / 2.0 / (fd / 2.0 / RAD).tan()],
        None => [25.0, 45.0, 65.0, 85.0].iter().map(|fd: &f64| w / 2.0 / (fd / 2.0 / RAD).tan()).collect(),
    };
    let mut starts = vec![];
    for &f in &fs {
        for el in [8.0, 20.0, 35.0, 50.0, 65.0, 80.0, 89.0] {
            for k in 0..12 {
                for fix in [true, fov.is_none()] {
                    starts.push((f, el, 30.0 * k as f64, fix));
                }
            }
        }
    }
    starts.dedup();
    let rms = |cam: &Camera| (world.iter().zip(image).map(|(p, q)| dist2(&cam.project(p).0, q).powi(2)).sum::<f64>() / n).sqrt();
    let found: Vec<((f64, bool), f64, Camera)> = starts
        .par_iter()
        .filter_map(|&(f, el, az, fix)| {
            let range = spread * f / (0.3 * w);
            let (sa, ca, se, ce) = ((az / RAD).sin(), (az / RAD).cos(), (el / RAD).sin(), (el / RAD).cos());
            let eye = [cen[0] - range * sa * ce, cen[1] - range * ca * ce, cen[2] + range * se];
            let cam = Camera::look_at(eye, cen, f, w / 2.0, h / 2.0);
            let cam = refine_camera(&cam, world, image, fix);
            let e = rms(&cam);
            (e.is_finite() && cam.f > 0.0 && world.iter().all(|p| cam.project(p).1 > 0.0)).then_some(((f, fix), e, cam))
        })
        .collect();
    let keys: Vec<(f64, bool)> = fs.iter().flat_map(|&f| [(f, true), (f, false)]).collect();
    let mut best: Vec<(f64, Camera)> = keys
        .iter()
        .filter_map(|k0| found.iter().filter(|(k, ..)| k == k0).min_by(|a, b| a.1.total_cmp(&b.1)).map(|(_, e, cam)| (*e, *cam)))
        .collect();
    best.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut kept: Vec<(f64, Camera)> = vec![];
    for (e, cam) in best {
        if kept.iter().all(|(_, k)| (k.f / cam.f - 1.0).abs() > 0.05 || norm(&sub(&k.center(), &cam.center())) > 0.02 * norm(&sub(&k.center(), &cen))) {
            kept.push((e, cam));
        }
    }
    kept
}

fn control_starts(c: &Compiled, like: &Start) -> Vec<Start> {
    let placed: Vec<&Ctl> = c.controls.iter().filter(|k| k.xy.is_some()).collect();
    if placed.len() < 3 {
        return vec![];
    }
    let mut per_view = vec![];
    for v in 0..c.nv() {
        let (mut world, mut image) = (vec![], vec![]);
        for k in &placed {
            if let Some(q) = c.seen[v].get(&k.r) {
                let xy = k.xy.unwrap();
                world.push([xy[0], xy[1], k.z.unwrap_or(0.0)]);
                image.push(*q);
            }
        }
        let fov = c.specs[v].firm_fov();
        if world.len() < 4 && !(world.len() >= 3 && fov.is_some()) {
            return vec![];
        }
        let [w, h] = c.sizes[v];
        let cams = pnp(&world, &image, w, h, fov);
        if cams.is_empty() {
            return vec![];
        }
        per_view.push(cams);
    }
    let most = per_view.iter().map(|v| v.len()).max().unwrap_or(0);
    (0..most)
        .filter_map(|i| {
            let mut state = State::default();
            for (v, cams) in per_view.iter().enumerate() {
                state.cameras.insert(c.views[v].clone(), cams[i.min(cams.len() - 1)].1);
            }
            for k in &placed {
                let xy = k.xy.unwrap();
                state.positions.insert(c.refs[k.r].clone(), [xy[0], xy[1], k.z.unwrap_or(0.0)]);
            }
            warm_start(c, &state, like)
        })
        .collect()
}

fn reseed_circles(c: &Compiled, prob: &Problem, p: &[f64]) -> Vec<f64> {
    let mut q = p.to_vec();
    let cams: Vec<Camera> = (0..c.nv()).map(|v| prob.cam(c, p, v)).collect();
    for (i, ci) in c.circles.iter().enumerate() {
        if ci.vertical {
            continue;
        }
        let z = p[prob.xo + 3 * ci.r + 2];
        let hits: Vec<V3> = ci
            .rims
            .iter()
            .flat_map(|rim| {
                let cam = cams[rim.v];
                let o = cam.center();
                rim.pts.iter().filter_map(move |pt| {
                    let d = cam.ray(pt);
                    let t = (z - o[2]) / d[2];
                    (d[2].abs() > 1e-9 && t > 0.0).then(|| add(&o, &d, t))
                })
            })
            .collect();
        if hits.len() < 3 {
            continue;
        }
        let m = hits.iter().fold([0.0; 3], |a, h| add(&a, h, 1.0 / hits.len() as f64));
        let rad = hits.iter().map(|h| (h[0] - m[0]).hypot(h[1] - m[1])).sum::<f64>() / hits.len() as f64;
        if rad.is_finite() && rad > 0.0 {
            q[prob.xo + 3 * ci.r] = m[0];
            q[prob.xo + 3 * ci.r + 1] = m[1];
            q[prob.ro + i] = rad;
        }
    }
    q
}

fn warm_start(c: &Compiled, state: &State, like: &Start) -> Option<Start> {
    let cams: Vec<Camera> = c.views.iter().map(|v| state.cameras.get(v).copied()).collect::<Option<Vec<_>>>()?;
    let dz = if c.abs_z { 0.0 } else { state.positions.get(&c.refs[c.datum_ref]).map(|p| p[2]).unwrap_or(0.0) };
    let mut x_opt: Vec<Option<V3>> = Vec::with_capacity(c.n());
    for (r, nm) in c.refs.iter().enumerate() {
        if let Some(p) = state.positions.get(nm) {
            x_opt.push(Some(*p));
            continue;
        }
        if c.unpicked.contains(&r) {
            x_opt.push(None);
            continue;
        }
        let vs: Vec<(usize, V2)> = (0..c.nv()).filter_map(|v| c.seen[v].get(&r).map(|q| (v, *q))).collect();
        let rays: Vec<(V3, V3)> = vs.iter().map(|(v, q)| (cams[*v].center(), cams[*v].ray(q))).collect();
        let p = if rays.len() >= 2 {
            let mut a = vec![vec![0.0; 3]; 3];
            let mut b = vec![0.0; 3];
            for (o, d) in &rays {
                for i in 0..3 {
                    for j in 0..3 {
                        let m = if i == j { 1.0 } else { 0.0 } - d[i] * d[j];
                        a[i][j] += m;
                        b[i] += m * o[j];
                    }
                }
            }
            solve_small(&a, &b).map(|s| [s[0], s[1], s[2]])
        } else {
            None
        };
        let zt = dz + c.levels.iter().find(|l| l.refs.contains(&r)).and_then(|l| l.z).unwrap_or(0.0);
        let p = p.or_else(|| {
            let (o, d) = rays.first()?;
            if d[2].abs() < 1e-6 {
                return None;
            }
            Some(add(o, d, (zt - o[2]) / d[2]))
        })?;
        x_opt.push(Some(p));
    }
    c.seed_unpicked_metric(&mut x_opt);
    let mut x: Vec<V3> = x_opt.into_iter().map(|p| p.unwrap_or([0.0; 3])).collect();
    let mut radii: Vec<f64> = c.circles.iter().enumerate().map(|(i, ci)| state.radii.get(&ci.name).copied().unwrap_or(like.radii.get(i).copied().unwrap_or(1.0))).collect();
    for (i, ci) in c.circles.iter().enumerate() {
        if ci.vertical || state.radii.contains_key(&ci.name) || state.positions.contains_key(&c.refs[ci.r]) {
            continue;
        }
        let z = x[ci.r][2];
        let hits: Vec<V3> = ci
            .rims
            .iter()
            .flat_map(|rim| {
                let cam = cams[rim.v];
                let o = cam.center();
                rim.pts.iter().filter_map(move |q| {
                    let d = cam.ray(q);
                    let t = (z - o[2]) / d[2];
                    (d[2].abs() > 1e-9 && t > 0.0).then(|| add(&o, &d, t))
                })
            })
            .collect();
        if hits.len() < 3 {
            continue;
        }
        let m = hits.iter().fold([0.0; 3], |a, h| add(&a, h, 1.0 / hits.len() as f64));
        let rad = hits.iter().map(|h| (h[0] - m[0]).hypot(h[1] - m[1])).sum::<f64>() / hits.len() as f64;
        if rad.is_finite() && rad > 0.0 {
            x[ci.r] = [m[0], m[1], z];
            radii[i] = rad;
        }
    }
    Some(Start { wps: vec![], x, radii, orphans: like.orphans.clone(), loose: like.loose.clone(), notes: like.notes.clone(), ranges: None, cams: Some(cams) })
}

fn irls_weights(c: &Compiled, prob: &Problem, p: &[f64], tukey: bool) -> (Vec<f64>, bool) {
    let r = {
        let mut p_unw = prob.clone();
        p_unw.weights.clear();
        p_unw.residuals(c, p, None)
    };
    let mut w = vec![1.0; r.len()];
    let mut any = false;
    let mut pt_views = vec![0usize; c.n()];
    let mut vw_pts = vec![0usize; c.nv()];
    for o in &c.obs {
        pt_views[o.r] += 1;
        vw_pts[o.v] += 1;
    }
    let k_huber = 2.8;
    let c_tukey = 4.685;
    for (i, o) in c.obs.iter().enumerate() {
        let e = r[2 * i].hypot(r[2 * i + 1]);
        if !e.is_finite() {
            w[2 * i] = 1e-3;
            w[2 * i + 1] = 1e-3;
            any = true;
            continue;
        }
        let can_zero = tukey && pt_views[o.r] >= 3 && vw_pts[o.v] >= 6;
        let wi = if can_zero {
            if e >= c_tukey {
                1e-3
            } else if e > 1.5 {
                let u = e / c_tukey;
                (1.0 - u * u).max(1e-3)
            } else {
                1.0
            }
        } else if e > k_huber {
            (k_huber / e).sqrt()
        } else {
            1.0
        };
        if wi < 1.0 {
            w[2 * i] = wi;
            w[2 * i + 1] = wi;
            any = true;
        }
    }
    let mut row_off = 2 * c.obs.len();
    for circ in &c.circles {
        for rim in &circ.rims {
            for _ in &rim.pts {
                let e = r[row_off].hypot(r[row_off + 1]);
                if e > k_huber {
                    let wi = if tukey && rim.pts.len() >= 10 && e >= c_tukey { 1e-3 } else { (k_huber / e).sqrt() };
                    w[row_off] = wi;
                    w[row_off + 1] = wi;
                    any = true;
                }
                row_off += 2;
            }
            if rim.arc >= 200.0 {
                row_off += 1;
            }
        }
    }
    (w, any)
}

pub fn fit(sc: &Scene, sizes: &IndexMap<String, [f64; 2]>, priors: &Priors, inner: bool, warm: Option<&State>) -> R<Fit> {
    let t_start = std::time::Instant::now();
    let c = Compiled::new(sc, sizes, priors)?;
    let hints = c.hints();
    let seed = c.seed_view(&hints);
    let h0 = &hints[seed];
    let seed_tilts: Vec<f64> = match h0.tilt {
        Some(t) => vec![t],
        None if !c.horizons.is_empty() => vec![45.0, 60.0, 70.0, 78.0, 85.0],
        None => vec![15.0, 30.0, 45.0, 60.0, 75.0],
    };
    let unknown_lens = c.specs.iter().any(|s| s.firm_fov().is_none() && s.range_m.is_none());
    let fovs: Vec<Option<f64>> = if unknown_lens { vec![None, Some(20.0), Some(45.0), Some(75.0)] } else { vec![None] };
    let seed_rolls: Vec<f64> = if h0.has_ellipse && !h0.sure { vec![h0.rolls[0]] } else { h0.rolls.clone() };
    let inits: Vec<(f64, f64)> = seed_tilts.iter().flat_map(|t| seed_rolls.iter().map(move |r| (*t, *r))).collect();
    let make = |inits: &[(f64, f64)]| -> (Vec<Cand>, String) {
        let res: Vec<R<Start>> = inits.par_iter().map(|(t, r)| c.initialize(&hints, seed, *t, *r)).collect();
        let mut cands = vec![];
        let mut err = String::new();
        for st in res {
            match st {
                Err(e) => err = e,
                Ok(st) => {
                    for fov in &fovs {
                        let prob = Problem::build(&c, &st, *fov);
                        let cost = cost_of(&c, &prob, &prob.start);
                        if cost.is_finite() {
                            cands.push(Cand { st: st.clone(), prob, cost });
                        }
                    }
                }
            }
        }
        cands.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        (cands, err)
    };
    let (mut cands, err) = make(&inits);
    let bare = Start { wps: vec![], x: vec![[0.0; 3]; c.n()], radii: vec![1.0; c.circles.len()], orphans: Default::default(), loose: Default::default(), notes: vec![], ranges: None, cams: None };
    let like = cands.first().map(|cd| cd.st.clone()).unwrap_or(bare);
    for (i, st) in control_starts(&c, &like).into_iter().enumerate() {
        let prob = Problem::build(&c, &st, None);
        let cost = cost_of(&c, &prob, &prob.start);
        if cost.is_finite() {
            cands.insert(i.min(cands.len()), Cand { st, prob, cost });
        }
    }
    if cands.is_empty() {
        return Err(if err.is_empty() { "no starting cameras: check the views and points".into() } else { err });
    }
    let spare: Vec<Cand> = if cands.len() > 4 { cands.split_off(4) } else { vec![] };
    if !inner && c.nv() > 1 && fovs.len() > 1 {
        if let Some((st, fov)) = one_view_start(sc, &c, sizes, priors, seed, &like) {
            let prob = Problem::build(&c, &st, Some(fov));
            let cost = cost_of(&c, &prob, &prob.start);
            if cost.is_finite() {
                cands.push(Cand { st, prob, cost });
            }
        }
    }
    if let Some(state) = warm {
        if let Some(st) = warm_start(&c, state, &like) {
            let prob = Problem::build(&c, &st, None);
            let cost = cost_of(&c, &prob, &prob.start);
            if cost.is_finite() {
                cands.push(Cand { st, prob, cost });
            }
        }
    }
    let run = |cands: Vec<Cand>| -> Option<(Start, Problem, Vec<f64>, f64)> {
        let fits: Vec<(Start, Problem, Vec<f64>, f64)> = cands
            .into_par_iter()
            .map(|cd| {
                let (p, cost) = lm_sparse(&c, &cd.prob, &cd.prob.start, 160);
                (cd.st, cd.prob, p, cost)
            })
            .collect();
        fits.into_iter().filter(|f| f.3.is_finite()).min_by(|a, b| a.3.total_cmp(&b.3))
    };
    let mut best = run(cands).ok_or("no start converged: check the views and points")?;
    if !c.circles.is_empty() {
        let q = reseed_circles(&c, &best.1, &best.2);
        let (q, cost) = lm_sparse(&c, &best.1, &q, 160);
        if cost < best.3 {
            best.2 = q;
            best.3 = cost;
        }
    }
    let misfit = |prob: &Problem, p: &[f64]| -> f64 {
        let mut labels = vec![];
        let r = prob.residuals(&c, p, Some(&mut labels));
        let m = labels.iter().filter(|l| l.class != Class::Gauge).count();
        let g = r.len() - m;
        r[..m].iter().map(|x| x * x).sum::<f64>() / ((m as f64) - (prob.p as f64 - g as f64)).max(1.0)
    };
    if !spare.is_empty() && misfit(&best.1, &best.2) > 4.0 {
        if let Some(b) = run(spare.into_iter().take(12).collect()) {
            if b.3 < best.3 {
                best = b;
            }
        }
    }
    if h0.has_ellipse && c.specs[seed].tilt_deg.is_none() && misfit(&best.1, &best.2) > 4.0 {
        let mut rolls = vec![h0.rolls[0]];
        if !h0.sure {
            rolls.extend([0.0, -8.0, 8.0]);
        }
        let again: Vec<(f64, f64)> = [15.0, 30.0, 45.0, 60.0, 75.0].iter().flat_map(|t| rolls.iter().map(move |r| (*t, *r))).collect();
        let (mut more, _) = make(&again);
        more.truncate(6);
        if let Some(b) = run(more) {
            if b.3 < best.3 {
                best = b;
            }
        }
    }
    let (st, mut prob, mut p, _) = best;
    if c.robust && !c.obs.is_empty() {
        for _ in 0..5 {
            let (w, any) = irls_weights(&c, &prob, &p, false);
            let changed = prob.weights.is_empty() != !any || prob.weights.iter().zip(&w).any(|(a, b)| (a - b).abs() > 1e-3);
            prob.weights = if any { w } else { vec![] };
            if !changed {
                break;
            }
            p = lm_sparse(&c, &prob, &p, 80).0;
        }
        if matches!(c.robust_mode, RobustMode::Tukey | RobustMode::Auto) {
            for _ in 0..4 {
                let (w, any) = irls_weights(&c, &prob, &p, true);
                let changed = prob.weights.is_empty() != !any || prob.weights.iter().zip(&w).any(|(a, b)| (a - b).abs() > 1e-3);
                prob.weights = if any { w } else { vec![] };
                if !changed {
                    break;
                }
                p = lm_sparse(&c, &prob, &p, 80).0;
            }
        }
    }
    let (rows, labels, data_rows) = prob.linearize_sparse(&c, &p, true);
    let gauge = rows.len() - data_rows;
    let chi2: f64 = rows[..data_rows].iter().map(|r| (r.res * r.weight).powi(2)).sum();
    let dof = data_rows as i64 - (prob.p as i64 - gauge as i64);
    let vf = if dof > 0 { (chi2 / dof as f64).max(1.0) } else { 1.0 };
    let sys = SchurSystem::assemble(prob.partition.clone(), &rows);
    let scov = SchurCov::build(&sys, !inner);
    let cov = if prob.p <= 400 { scov.as_ref().map(|sc| sc.to_dense()) } else { None };
    let cols = if prob.p <= 400 {
        let mut cs = vec![vec![0.0; rows.len()]; prob.p];
        for (ri, row) in rows.iter().enumerate() {
            for &(k, v) in &row.entries {
                cs[k][ri] = v * row.weight;
            }
        }
        cs
    } else {
        vec![]
    };
    let ms = t_start.elapsed().as_secs_f64() * 1000.0;
    Ok(Fit { notes: st.notes.clone(), c, prob, p, chi2, dof, vf, cov, scov, rows, cols, labels, data_rows, ms })
}

impl Fit {
    pub fn grad(&self, f: &dyn Fn(&[f64]) -> f64) -> Vec<f64> {
        let mut q = self.p.clone();
        (0..self.p.len())
            .map(|k| {
                let h = 1e-6 * self.p[k].abs().max(1.0);
                let v = q[k];
                q[k] = v + h;
                let a = f(&q);
                q[k] = v - h;
                let b = f(&q);
                q[k] = v;
                let d = (a - b) / (2.0 * h);
                if d.is_finite() { d } else { 0.0 }
            })
            .collect()
    }

    pub fn cov_mul(&self, g: &[f64]) -> Option<Vec<f64>> {
        if let Some(sc) = &self.scov {
            return Some(sc.mul_vec(g));
        }
        self.cov.as_ref().map(|m| m.mul_vec(g))
    }

    pub fn error(&self, f: &dyn Fn(&[f64]) -> f64) -> f64 {
        let g = self.grad(f);
        let Some(cg) = self.cov_mul(&g) else { return f64::NAN };
        (self.vf * g.iter().zip(&cg).map(|(a, b)| a * b).sum::<f64>()).max(0.0).sqrt()
    }

    pub fn reproj_sigma_px(&self, v: usize, r: usize) -> Option<[f64; 2]> {
        let sc = self.scov.as_ref()?;
        let cam = self.cam(v);
        let x = self.at(r);
        let dx = sub(&x, &self.prob.t0[v]);
        let qv = mv3(&cam.r, &dx);
        let range = self.p[7 * v + 6].exp();
        let xc = qv[0] + self.p[7 * v + 3];
        let yc = qv[1] + self.p[7 * v + 4];
        let zc = qv[2] + range;
        if !(zc > 1e-4) {
            return None;
        }
        let ix = cam.f * xc / zc;
        let iy = cam.f * yc / zc;
        let ideal = [cam.cx + ix, cam.cy + iy];
        let (_, jd, dk1) = cam.distort_with_jac(&ideal);
        let j_xyz = [[cam.f / zc, 0.0, -ix / zc], [0.0, cam.f / zc, -iy / zc]];
        let mut m = [[0.0; 3]; 2];
        for row_i in 0..2 {
            for col_j in 0..3 {
                m[row_i][col_j] = jd[row_i][0] * j_xyz[0][col_j] + jd[row_i][1] * j_xyz[1][col_j];
            }
        }
        let jl = so3_left_jac(&[self.p[7 * v], self.p[7 * v + 1], self.p[7 * v + 2]]);
        let mut gx = vec![0.0; self.p.len()];
        let mut gy = vec![0.0; self.p.len()];
        for k in 0..3 {
            let jk = [jl[k], jl[3 + k], jl[6 + k]];
            let dqv = cross(&jk, &qv);
            gx[7 * v + k] = m[0][0] * dqv[0] + m[0][1] * dqv[1] + m[0][2] * dqv[2];
            gy[7 * v + k] = m[1][0] * dqv[0] + m[1][1] * dqv[1] + m[1][2] * dqv[2];
        }
        gx[7 * v + 3] = m[0][0];
        gx[7 * v + 4] = m[0][1];
        gy[7 * v + 3] = m[1][0];
        gy[7 * v + 4] = m[1][1];
        let d5x = jd[0][0] * ix + jd[0][1] * iy;
        let d5y = jd[1][0] * ix + jd[1][1] * iy;
        gx[7 * v + 5] = d5x;
        gy[7 * v + 5] = d5y;
        gx[7 * v + 6] = d5x + m[0][2] * range;
        gy[7 * v + 6] = d5y + m[1][2] * range;
        if let Some(ki) = self.prob.kidx[v] {
            gx[ki] = dk1[0];
            gy[ki] = dk1[1];
        }
        let xo = self.prob.xo;
        for k in 0..3 {
            gx[xo + 3 * r + k] = m[0][0] * cam.r[k] + m[0][1] * cam.r[3 + k] + m[0][2] * cam.r[6 + k];
            gy[xo + 3 * r + k] = m[1][0] * cam.r[k] + m[1][1] * cam.r[3 + k] + m[1][2] * cam.r[6 + k];
        }
        let sx = (self.vf * sc.quad_form(&gx)).max(0.0).sqrt();
        let sy = (self.vf * sc.quad_form(&gy)).max(0.0).sqrt();
        (sx.is_finite() && sy.is_finite()).then_some([sx, sy])
    }

    pub fn cam(&self, v: usize) -> Camera {
        self.prob.cam(&self.c, &self.p, v)
    }
    pub fn at(&self, r: usize) -> V3 {
        self.prob.at(&self.p, r)
    }

    pub fn measure_fn<'a>(&'a self, m: &MeasureSpec) -> R<(Func<'a>, &'static str, f64)> {
        let c = &self.c;
        let prob = &self.prob;
        let rf = |n: &str| c.ref_index.get(n).copied().ok_or_else(|| format!("measure {}: no point or circle named \"{n}\"", m.label()));
        let xo = prob.xo;
        let need = |o: &Option<String>, what: &str| o.clone().ok_or_else(|| format!("measure {}: \"{}\" needs {what}", m.label(), m.kind));
        let dr = c.datum_ref;
        let f: Func = match m.kind.as_str() {
            "diameter" => {
                if let Some(ci) = c.circles.iter().position(|x| x.name == m.a) {
                    let widen = if c.circles[ci].diameter.is_none() { arc_widening(c.circles[ci].rims.iter().map(|r| r.arc).fold(0.0, f64::max)) } else { 1.0 };
                    let ro = prob.ro;
                    return Ok((Box::new(move |p: &[f64]| 2.0 * p[ro + ci]), "m", widen));
                }
                if let Some(cyi) = c.cylinders.iter().position(|x| x.name == m.a) {
                    let ri = prob.cyl_rad_idx[cyi];
                    return Ok((Box::new(move |p: &[f64]| 2.0 * p[ri]), "m", 1.0));
                }
                return Err(format!("measure {}: no circle or cylinder named \"{}\"", m.label(), m.a));
            }
            "z" | "height" if m.b.is_none() => {
                let a = rf(&m.a)?;
                let az = c.abs_z;
                Box::new(move |p: &[f64]| p[xo + 3 * a + 2] - if az { 0.0 } else { p[xo + 3 * dr + 2] })
            }
            "x" | "y" => {
                let a = rf(&m.a)?;
                let k = if m.kind == "x" { 0 } else { 1 };
                Box::new(move |p: &[f64]| p[xo + 3 * a + k])
            }
            "distance" | "length" => {
                let (a, b) = (rf(&m.a)?, rf(&need(&m.b, "b")?)?);
                Box::new(move |p: &[f64]| norm(&sub(&prob.at(p, a), &prob.at(p, b))))
            }
            "plan" => {
                let (a, b) = (rf(&m.a)?, rf(&need(&m.b, "b")?)?);
                Box::new(move |p: &[f64]| (p[xo + 3 * a] - p[xo + 3 * b]).hypot(p[xo + 3 * a + 1] - p[xo + 3 * b + 1]))
            }
            "rise" | "height" => {
                let (a, b) = (rf(&m.a)?, rf(&need(&m.b, "b")?)?);
                Box::new(move |p: &[f64]| p[xo + 3 * b + 2] - p[xo + 3 * a + 2])
            }
            "angle" => {
                let (a, b, cc) = (rf(&m.a)?, rf(&need(&m.b, "b")?)?, rf(&need(&m.c, "c (the angle is at b)")?)?);
                let f = move |p: &[f64]| {
                    let u = [p[xo + 3 * a] - p[xo + 3 * b], p[xo + 3 * a + 1] - p[xo + 3 * b + 1]];
                    let w = [p[xo + 3 * cc] - p[xo + 3 * b], p[xo + 3 * cc + 1] - p[xo + 3 * b + 1]];
                    ((u[0] * w[0] + u[1] * w[1]) / (u[0].hypot(u[1]) * w[0].hypot(w[1])).max(1e-9)).clamp(-1.0, 1.0).acos() * RAD
                };
                return Ok((Box::new(f), "deg", 1.0));
            }
            "angle3d" => {
                let (a, b, cc) = (rf(&m.a)?, rf(&need(&m.b, "b")?)?, rf(&need(&m.c, "c (the angle is at b)")?)?);
                let f = move |p: &[f64]| {
                    let u = sub(&prob.at(p, a), &prob.at(p, b));
                    let w = sub(&prob.at(p, cc), &prob.at(p, b));
                    (dot(&u, &w) / (norm(&u) * norm(&w)).max(1e-9)).clamp(-1.0, 1.0).acos() * RAD
                };
                return Ok((Box::new(f), "deg", 1.0));
            }
            k => return Err(format!("measure kind \"{k}\": use distance, plan, rise, z, x, y, diameter, angle or angle3d")),
        };
        Ok((f, "m", 1.0))
    }

    pub fn contributions(&self, f: &dyn Fn(&[f64]) -> f64) -> Option<(f64, Vec<f64>)> {
        let g = self.grad(f);
        let u = self.cov_mul(&g)?;
        let mut parts = Vec::with_capacity(self.rows.len());
        let mut total = 0.0;
        for row in &self.rows {
            let s: f64 = row.entries.iter().map(|&(k, v)| v * u[k]).sum();
            let v = (s * row.weight).powi(2) * self.vf;
            total += v;
            parts.push(v);
        }
        Some((total, parts))
    }

    pub fn dominant(&self, f: &dyn Fn(&[f64]) -> f64, top: usize) -> Vec<(String, String, f64)> {
        let Some((total, parts)) = self.contributions(f) else { return vec![] };
        if !(total > 0.0) {
            return vec![];
        }
        let mut by: IndexMap<(Class, String), f64> = IndexMap::new();
        for (l, v) in self.labels.iter().zip(&parts) {
            let item = match l.class {
                Class::Click => format!("clicks in view {}", l.item.rsplit_once('@').map(|x| x.1).unwrap_or(&l.item)),
                _ => l.item.clone(),
            };
            *by.entry((l.class, item)).or_insert(0.0) += v;
        }
        let mut v: Vec<(String, String, f64)> = by.into_iter().map(|((c, i), x)| (c.name().to_string(), i, x / total)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v.truncate(top);
        v
    }

    pub fn tilt_error(&self, v: usize) -> f64 {
        self.error(&|p: &[f64]| (-row(&self.prob.cam(&self.c, p, v).r, 2)[2]).clamp(-1.0, 1.0).acos() * RAD)
    }

    pub fn geometry_diagnostics(&self) -> (Vec<String>, Value) {
        let mut msgs = vec![];
        let mut rank_info = Value::Null;
        if let Some(sc) = &self.scov {
            if !sc.degenerate_blocks.is_empty() {
                let names: Vec<String> = sc
                    .degenerate_blocks
                    .iter()
                    .take(5)
                    .map(|&b| {
                        let k = sc.part.block_of[b][0];
                        let r = (k - self.prob.xo) / 3;
                        self.c.refs[r].clone()
                    })
                    .collect();
                msgs.push(format!("RANK DEFICIENCY (points): {} has poorly constrained 3D depth (parallel rays or single view)", names.join(", ")));
            }
            if let Some(rd) = &sc.rank_diag {
                let deficient = rd.rank < rd.dim;
                let mut modes = vec![];
                for (ev, vec) in rd.null_modes.iter().take(3) {
                    let mut top: Vec<(usize, f64)> = vec.iter().enumerate().map(|(ia, v)| (sc.part.global_of[ia], v.abs())).collect();
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let names: Vec<String> = top.iter().take(3).filter(|x| x.1 > 0.15).map(|(k, _)| self.prob.param_label(&self.c, *k)).collect();
                    modes.push(json!({ "relEig": *ev, "params": names }));
                }
                if deficient && !modes.is_empty() {
                    let top_p: Vec<String> = modes[0]["params"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
                    if !top_p.is_empty() {
                        msgs.push(format!("RANK DEFICIENCY: reduced system rank {}/{} (cond {:.2e}); weakly constrained mode involves {}", rd.rank, rd.dim, rd.cond_norm, top_p.join(", ")));
                    }
                }
                rank_info = json!({
                    "rank": rd.rank,
                    "dim": rd.dim,
                    "schurBlocks": sc.part.n_b,
                    "condNorm": if rd.cond_norm.is_finite() { json!(rd.cond_norm) } else { Value::Null },
                    "ridge": sc.ridge,
                    "weakModes": modes,
                });
            }
        }
        let n = self.c.n();
        if n >= 3 {
            let pts: Vec<V3> = (0..n).map(|r| self.at(r)).collect();
            let mu = pts.iter().fold([0.0; 3], |a, p| add(&a, p, 1.0 / n as f64));
            let mut cov2 = vec![vec![0.0; 2]; 2];
            let mut cov3 = vec![vec![0.0; 3]; 3];
            for p in &pts {
                let d = sub(p, &mu);
                for i in 0..2 {
                    for j in 0..2 {
                        cov2[i][j] += d[i] * d[j];
                    }
                }
                for i in 0..3 {
                    for j in 0..3 {
                        cov3[i][j] += d[i] * d[j];
                    }
                }
            }
            let (v2, _) = sym_eig(&cov2);
            if v2[1] > 1e-6 && v2[0] / v2[1] < 1e-4 {
                msgs.push("COLLINEARITY WARNING: scene points are nearly collinear in plan; cross-axis angles, tilt, and lateral scale may be poorly constrained".into());
            }
            let (v3, _) = sym_eig(&cov3);
            if self.c.nv() >= 2 && n >= 6 && v3[2] > 1e-6 && v3[0] / v3[2] < 1e-5 && self.c.specs.iter().all(|s| s.firm_fov().is_none()) {
                msgs.push("COPLANARITY NOTE: all 3D points are nearly coplanar with unfixed lenses; focal length may be coupled with range unless a known --fov, horizon, or out-of-plane point is added".into());
            }
        }
        let cams: Vec<Camera> = (0..self.c.nv()).map(|v| self.cam(v)).collect();
        let mut weak_pts = vec![];
        for r in 0..n {
            let vs: Vec<usize> = (0..self.c.nv()).filter(|&v| self.c.seen[v].contains_key(&r)).collect();
            if vs.len() < 2 {
                continue;
            }
            let x = self.at(r);
            let mut max_ang = 0.0f64;
            for i in 0..vs.len() {
                let di = unit(&sub(&x, &cams[vs[i]].center()));
                for j in i + 1..vs.len() {
                    let dj = unit(&sub(&x, &cams[vs[j]].center()));
                    let ang = dot(&di, &dj).clamp(-1.0, 1.0).acos() * RAD;
                    max_ang = max_ang.max(ang);
                }
            }
            if max_ang < 3.0 {
                weak_pts.push(format!("{} ({:.1} deg)", self.c.refs[r], max_ang));
            }
        }
        if !weak_pts.is_empty() {
            let shown: Vec<String> = weak_pts.into_iter().take(4).collect();
            msgs.push(format!("WEAK TRIANGULATION ANGLE: {} seen under < 3 deg parallax; add a wider-baseline view for sub-inch depth", shown.join(", ")));
        }
        (msgs, rank_info)
    }

    pub fn scale_fusion_json(&self) -> Value {
        let mut anchors = vec![];
        let mut chi2 = 0.0;
        let mut w_rel_sum = 0.0;
        for b in &self.c.bars {
            let fitted = norm(&sub(&self.at(b.a), &self.at(b.b)));
            let miss = fitted - b.l;
            let z = miss / b.sigma;
            chi2 += z * z;
            let rel_s = b.sigma / b.l.max(1e-9);
            w_rel_sum += 1.0 / (rel_s * rel_s);
            anchors.push(json!({ "kind": "bar", "name": b.name, "knownM": r3(b.l), "fittedM": r3(fitted), "missM": r3(miss), "sigmaM": r3(b.sigma), "z": r3(z), "source": b.source }));
        }
        for rc in &self.c.rects {
            let w_fit = 0.5 * (norm(&sub(&self.at(rc.pts[1]), &self.at(rc.pts[0]))) + norm(&sub(&self.at(rc.pts[2]), &self.at(rc.pts[3]))));
            let h_fit = 0.5 * (norm(&sub(&self.at(rc.pts[2]), &self.at(rc.pts[1]))) + norm(&sub(&self.at(rc.pts[3]), &self.at(rc.pts[0]))));
            let zw = (w_fit - rc.w) / rc.w_sigma;
            let zh = (h_fit - rc.h) / rc.h_sigma;
            chi2 += zw * zw + zh * zh;
            let rel_w = rc.w_sigma / rc.w.max(1e-9);
            let rel_h = rc.h_sigma / rc.h.max(1e-9);
            w_rel_sum += 2.0 / (rel_w * rel_w) + 2.0 / (rel_h * rel_h);
            anchors.push(json!({ "kind": "rect", "name": rc.name, "knownW": r3(rc.w), "fittedW": r3(w_fit), "knownH": r3(rc.h), "fittedH": r3(h_fit), "zW": r3(zw), "zH": r3(zh), "source": rc.source }));
        }
        for (i, ci) in self.c.circles.iter().enumerate() {
            if let Some(d) = ci.diameter {
                let fitted = 2.0 * self.p[self.prob.ro + i];
                let miss = fitted - d;
                let z = miss / ci.sigma;
                chi2 += z * z;
                let rel_s = ci.sigma / d.max(1e-9);
                w_rel_sum += 1.0 / (rel_s * rel_s);
                anchors.push(json!({ "kind": "circle", "name": ci.name, "knownM": r3(d), "fittedM": r3(fitted), "missM": r3(miss), "sigmaM": r3(ci.sigma), "z": r3(z), "source": ci.source }));
            }
        }
        for (i, cy) in self.c.cylinders.iter().enumerate() {
            if let Some(d) = cy.diameter {
                let fitted = 2.0 * self.p[self.prob.cyl_rad_idx[i]];
                let miss = fitted - d;
                let z = miss / cy.sigma;
                chi2 += z * z;
                let rel_s = cy.sigma / d.max(1e-9);
                w_rel_sum += 1.0 / (rel_s * rel_s);
                anchors.push(json!({ "kind": "cylinder", "name": cy.name, "knownM": r3(d), "fittedM": r3(fitted), "missM": r3(miss), "sigmaM": r3(cy.sigma), "z": r3(z), "source": cy.source }));
            }
        }
        for (bi, bay) in self.c.bays.iter().enumerate() {
            if let Some(pk) = bay.pitch {
                let fitted = self.p[self.prob.bayo + 6 * bi + 5];
                let miss = fitted - pk;
                let z = miss / bay.pitch_sigma;
                chi2 += z * z;
                let rel_s = bay.pitch_sigma / pk.max(1e-9);
                w_rel_sum += 1.0 / (rel_s * rel_s);
                anchors.push(json!({ "kind": "bay", "name": bay.name, "knownM": r3(pk), "fittedM": r3(fitted), "missM": r3(miss), "sigmaM": r3(bay.pitch_sigma), "z": r3(z), "source": bay.source }));
            }
        }
        let fused_rel = if w_rel_sum > 0.0 { (1.0 / w_rel_sum).sqrt() } else { f64::NAN };
        json!({ "anchors": anchors, "anchorCount": anchors.len(), "anchorChi2": r3(chi2), "fusedScaleRelSigma": r3(fused_rel) })
    }
}

pub struct Report {
    pub json: Value,
    pub state: State,
}

fn r3(x: f64) -> Value {
    if x.is_finite() {
        json!((x * 1000.0).round() / 1000.0)
    } else {
        Value::Null
    }
}

fn control_drops(fit: &Fit) -> Vec<(String, f64)> {
    let Some(sc) = &fit.scov else { return vec![] };
    let mut rows: IndexMap<&str, Vec<usize>> = IndexMap::new();
    for (i, l) in fit.labels.iter().enumerate() {
        if l.class == Class::Control {
            rows.entry(l.item.as_str()).or_default().push(i);
        }
    }
    let np = fit.prob.p;
    rows.into_iter()
        .map(|(name, ix)| {
            let m = ix.len();
            let jr: Vec<Vec<f64>> = ix
                .iter()
                .map(|&i| {
                    let mut v = vec![0.0; np];
                    let w = fit.rows[i].weight;
                    for &(k, val) in &fit.rows[i].entries {
                        v[k] = val * w;
                    }
                    v
                })
                .collect();
            let cj: Vec<Vec<f64>> = jr.iter().map(|row| sc.mul_vec(row)).collect();
            let mut a = Mat::zeros(m);
            for u in 0..m {
                for v in 0..m {
                    a.add(u, v, if u == v { 1.0 + 1e-9 } else { 0.0 } - dot_n(&jr[u], &cj[v]));
                }
            }
            let rk: Vec<f64> = ix.iter().map(|&i| fit.rows[i].res * fit.rows[i].weight).collect();
            let drop = match cholesky(&a) {
                Some(l) => {
                    let ai = chol_inverse(&l);
                    let q = ai.mul_vec(&rk);
                    dot_n(&rk, &q)
                }
                None => 0.0,
            };
            (name.to_string(), drop)
        })
        .collect()
}

fn dot_n(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn state_of(fit: &Fit) -> State {
    let c = &fit.c;
    let mut st = State::default();
    for v in 0..c.nv() {
        st.cameras.insert(c.views[v].clone(), fit.cam(v));
    }
    for r in 0..c.n() {
        st.positions.insert(c.refs[r].clone(), fit.at(r));
    }
    for (i, ci) in c.circles.iter().enumerate() {
        st.radii.insert(ci.name.clone(), fit.p[fit.prob.ro + i]);
        if let Some(ai) = fit.prob.azidx[i] {
            st.circle_azimuths.insert(ci.name.clone(), fit.p[ai]);
        }
    }
    if fit.scov.is_some() && c.n() <= 200 && c.nv() <= 40 {
        for v in 0..c.nv() {
            let mut per_pt = IndexMap::new();
            for r in 0..c.n() {
                if let Some(sig) = fit.reproj_sigma_px(v, r) {
                    per_pt.insert(c.refs[r].clone(), sig);
                }
            }
            if !per_pt.is_empty() {
                st.reproj_sigma_px.insert(c.views[v].clone(), per_pt);
            }
        }
    }
    st
}

pub fn fit_rejecting(sc: &Scene, sizes: &IndexMap<String, [f64; 2]>, priors: &Priors, warm: Option<&State>) -> R<(Fit, Vec<(String, f64)>)> {
    let mut f = fit(sc, sizes, priors, false, warm)?;
    let placed = |s: &Scene| s.control.iter().filter(|k| k.xy.is_some() || k.lng_lat.is_some()).count();
    let n0 = placed(sc);
    if sc.reject == Some(false) || n0 < 7 {
        return Ok((f, vec![]));
    }
    let limit = (n0 / 5).max(1);
    let mut cur = sc.clone();
    let mut gone = vec![];
    while gone.len() < limit && placed(&cur) > 6 {
        let mut drops = control_drops(&f);
        drops.sort_by(|a, b| b.1.total_cmp(&a.1));
        let Some((name, d)) = drops.into_iter().next() else { break };
        if d < 30.0 {
            break;
        }
        let mut trial = cur.clone();
        trial.control.retain(|k| k.point != name);
        let held = state_of(&f);
        let Ok(g) = fit(&trial, sizes, priors, false, Some(&held)) else { break };
        let real = f.chi2 - g.chi2;
        if real < 30.0 || real < 0.2 * f.chi2 || g.dof <= 0 {
            break;
        }
        gone.push((name, real));
        cur = trial;
        f = g;
    }
    Ok((f, gone))
}

pub fn report(sc: &Scene, sizes: &IndexMap<String, [f64; 2]>, priors: &Priors, full: bool) -> R<Report> {
    let val_rep = crate::connect::validate_scene_correspondences(sc);
    let warm = sc.state.as_ref();
    let (fit, gone) = fit_rejecting(sc, sizes, priors, warm)?;
    let c = &fit.c;
    let nv = c.nv();
    let mut warnings: Vec<String> = val_rep.issues.iter().map(|i| i.message.clone()).collect();
    warnings.extend(fit.notes.clone());
    for (name, d) in &gone {
        warnings.push(format!("set aside the map position of \"{name}\": the rest disagree with it (chi-squared drops {d:.0} without it). It is probably matched to a look-alike corner, or the corner moved: zoom on it in the frame and on the map, fix its match, or give \"reject\": false to keep it"));
    }
    if fit.dof <= 0 {
        warnings.push("no redundancy (as many unknowns as readings): nothing checks the picks; errors come from the stated sigmas alone. Add points seen in more views, or more constraints".into());
    }
    if fit.scov.is_none() {
        warnings.push("the fit is not held in every direction (a camera, a point or a group has nothing fixing it): no errors could be worked out".into());
    }
    let (diag_msgs, rank_info) = fit.geometry_diagnostics();
    warnings.extend(diag_msgs);
    let cams: Vec<Camera> = (0..nv).map(|v| fit.cam(v)).collect();
    let sigma_limit = 3.0 * fit.vf.sqrt();
    let mut worst: Vec<(f64, String)> = vec![];
    for o in &c.obs {
        let q = cams[o.v].project(&fit.at(o.r)).0;
        let px = dist2(&q, &o.q);
        worst.push((px, format!("{}@{}", c.refs[o.r], c.views[o.v])));
        let [rx, ry] = o.residual(q);
        if rx.hypot(ry) > sigma_limit.max(3.5) && px > 3.0 {
            warnings.push(format!("\"{}\" in view \"{}\" is {:.1} px from where the fit puts it ({:.0}, {:.0}): re-pick it, or it is not the same feature as in the other views", c.refs[o.r], c.views[o.v], px, q[0], q[1]));
        }
    }
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    if fit.vf > 4.0 {
        warnings.push(format!("the picks and constraints disagree by {:.1} times their stated sigmas; every error is widened by that. Look at the largest residuals first", fit.vf.sqrt()));
    }
    for &(a, b, _) in &c.verticals {
        if fit.at(b)[2] - fit.at(a)[2] < 0.0 {
            warnings.push(format!("\"{}\" was given as straight above \"{}\" but comes out below it: the fit may be upside down (give a view's `up`), or the pair is the wrong way round", c.refs[b], c.refs[a]));
        }
    }
    if nv > 1 {
        for a in 0..nv {
            let mut widest: f64 = 0.0;
            for b in 0..nv {
                if a != b {
                    widest = widest.max(dot(&row(&cams[a].r, 2), &row(&cams[b].r, 2)).abs().min(1.0).acos() * RAD);
                }
            }
            if widest < 10.0 {
                warnings.push(format!("view \"{}\" looks from within {:.0} degrees of every other view: it adds little depth. Heights and depths need views 15 degrees or more apart", c.views[a], widest));
            }
        }
    }
    for circ in &c.circles {
        for rim in &circ.rims {
            if rim.arc < 200.0 {
                warnings.push(format!("rim of circle \"{}\" in view \"{}\" goes round {:.0} degrees: under half a circle gives no tilt and a loose diameter. Pick it out to its widest points on both sides", circ.name, c.views[rim.v], rim.arc));
            }
        }
    }
    let tilt_err: Vec<f64> = (0..nv).map(|v| fit.tilt_error(v)).collect();
    if nv == 1 {
        let sp = &c.specs[0];
        let barred = |a: usize, b: usize| c.bars.iter().any(|x| (x.a == a && x.b == b) || (x.a == b && x.b == a));
        let rect = c.angles.iter().any(|[a, b, cc]| barred(*a, *b) && barred(*b, *cc)) || !c.rects.is_empty();
        let full_rim = c.circles.iter().any(|ci| !ci.vertical && ci.rims.iter().any(|r| r.arc >= 200.0));
        let upright = |x: &Bar| c.verticals.iter().any(|v| (v.0 == x.a && v.1 == x.b) || (v.0 == x.b && v.1 == x.a));
        let mast = c.bars.iter().any(|b| upright(b)) && c.bars.iter().any(|b| !upright(b));
        if !rect && !full_rim && !mast && c.horizons.is_empty() && sp.tilt_sigma_deg.is_none() {
            warnings.push("TILT NOT FIXED: one view, and nothing says how steeply the camera looks down, so a length along the view can be off by tens of percent. Add one: a level circle picked round more than half (`sight circle`); a known rectangle (`sight rect`); a rectangle with both sides as bars and a right angle (`sight right`); a vertical pair of known height next to a level bar; the horizon (`sight horizon`); or `--tilt D --tilt-sigma S` on the view. `sight next` ranks them".into());
        }
    } else {
        let loose: Vec<String> = (0..nv).filter(|v| tilt_err[*v] > 5.0).map(|v| format!("\"{}\" ({:.0} +- {:.0} deg)", c.views[v], cams[v].tilt_from_nadir_deg(), tilt_err[v])).collect();
        if !loose.is_empty() && c.has_up() {
            warnings.push(format!("TILT NOT FIXED: view {}. Long-lens views from two directions leave the tilt open, and every height and length along a view with it. Add a view from a third direction, a vertical pair of known rise, a known rectangle (`sight rect`), or `--tilt 0 --tilt-sigma 2` on a straight-down frame", loose.join(", ")));
        }
    }
    for b in &c.bars {
        let only: Vec<usize> = (0..nv).filter(|v| c.seen[*v].contains_key(&b.a) || c.seen[*v].contains_key(&b.b)).collect();
        if only.len() != 1 || !c.seen[only[0]].contains_key(&b.a) || !c.seen[only[0]].contains_key(&b.b) {
            continue;
        }
        let stated = |r: usize| c.levels.iter().position(|l| l.refs.contains(&r) && l.z.is_some());
        if let (Some(x), Some(y)) = (stated(b.a), stated(b.b)) {
            if x != y {
                continue;
            }
        }
        if c.angles.iter().any(|t| t.contains(&b.a) && t.contains(&b.b)) {
            continue;
        }
        let fwd = row(&cams[only[0]].r, 2);
        let fh = fwd[0].hypot(fwd[1]);
        let (pa, pb) = (fit.at(b.a), fit.at(b.b));
        let plan = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
        if fh < 1e-6 || plan < 1e-6 {
            continue;
        }
        let along = (((pb[0] - pa[0]) * fwd[0] + (pb[1] - pa[1]) * fwd[1]) / (plan * fh)).abs();
        let per_m = fh / fwd[2].abs().max(0.05) * along;
        if per_m > 0.4 {
            warnings.push(format!("BAR ALONG THE VIEW: bar \"{}\" is in view \"{}\" alone and runs along it: every 0.1 m its ends differ in height changes it by {:.2} m ({:.1}%), and every length scaled from it. Pick both ends at one height (tyres on the ground, both ends of a roof), put each end in a level group with its z, or take the scale from an object across the view", b.name, c.views[only[0]], per_m * 0.1, per_m * 10.0 / b.l));
        }
    }
    for b in &c.bars {
        let fitted = norm(&sub(&fit.at(b.a), &fit.at(b.b)));
        if (fitted - b.l).abs() > 3.0 * b.sigma {
            warnings.push(format!("bar \"{}\" is {} m but the fit makes it {:.2} m: the scale objects disagree, or this one is not what it was taken for", b.name, b.l, fitted));
        }
    }

    let mut measures = vec![];
    let mut mstate: IndexMap<String, MeasureState> = IndexMap::new();
    let prev = sc.state.as_ref();
    let solves = prev.map(|s| s.solves).unwrap_or(0) + 1;
    let mut values = vec![];
    for m in &sc.measures {
        let (f, unit, widen) = fit.measure_fn(m)?;
        let value = f(&fit.p);
        let err = fit.error(&*f) * widen;
        values.push((m.label(), value, err, unit));
        let dom = fit.dominant(&*f, 3);
        let label = m.label();
        let mut o = json!({ "name": label, "value": r3(value), "errorM": r3(err), "unit": unit });
        if unit == "deg" {
            o.as_object_mut().unwrap().remove("errorM");
            o["errorDeg"] = r3(err);
        }
        if let Some((cls, item, share)) = dom.first() {
            o["limitedBy"] = json!(format!("{cls}: {item} ({:.0}%)", share * 100.0));
        }
        if unit == "m" && ["distance", "diameter", "rise", "height", "length"].contains(&m.kind.as_str()) && !(err <= 2.0 * value.abs()) {
            o["value"] = Value::Null;
            o["cannotTell"] = json!(format!("the fit puts it at {:.3} +- {:.3} m, an error over twice the size: this is a diagnostic, not a measurement. Follow limitedBy and next", value, err));
        }
        if let Some(t) = m.truth {
            o["truth"] = json!(t);
            o["miss"] = r3(value - t);
        }
        let mut hist = prev.and_then(|s| s.measures.get(&label)).map(|s| s.history.clone()).unwrap_or_default();
        if let Some(old) = prev.and_then(|s| s.measures.get(&label)) {
            let moved = value - old.value;
            if moved.abs() > 1e-4 || (err - old.error_m).abs() > 1e-4 {
                o["was"] = json!(format!("{:.3} +- {:.3}", old.value, old.error_m));
            }
        }
        if hist.last().map_or(true, |h| (h[1] - value).abs() > 1e-6 || (h[2] - err).abs() > 1e-6) {
            hist.push([solves as f64, value, err]);
        }
        mstate.insert(label, MeasureState { value, error_m: err, history: hist });
        measures.push(o);
    }

    let mut lens_scan = Value::Null;
    if nv == 1 && c.specs[0].fov_deg.is_none() && !sc.measures.is_empty() {
        let name = &c.views[0];
        let fov0 = cams[0].hfov_deg(c.sizes[0][0]);
        let ks = [0.5, 0.63, 0.8, 1.25, 1.6, 2.0];
        let rows: Vec<Option<(f64, f64, Vec<f64>)>> = ks
            .par_iter()
            .map(|k| {
                let fov = fov0 * k;
                if fov > 130.0 {
                    return None;
                }
                let mut alt = sc.clone();
                alt.state = None;
                let v = alt.views.get_mut(name).unwrap();
                v.fov_deg = Some(fov);
                v.fov_sigma_deg = Some(fov * 0.005);
                v.range_m = None;
                let f2 = crate::solve::fit(&alt, sizes, priors, true, None).ok()?;
                let vals: Vec<f64> = sc.measures.iter().map(|m| f2.measure_fn(m).map(|(f, _, _)| f(&f2.p)).unwrap_or(f64::NAN)).collect();
                Some((fov, f2.chi2, vals))
            })
            .collect();
        let rows: Vec<(f64, f64, Vec<f64>)> = rows.into_iter().flatten().collect();
        let weight = |c2: f64| (-(c2 - fit.chi2).max(0.0) / (2.0 * fit.vf)).exp();
        let near: Vec<&(f64, f64, Vec<f64>)> = rows.iter().filter(|r| weight(r.1) > (-1.35f64).exp()).collect();
        let mut widened: Option<(String, f64, f64)> = None;
        for (i, (label, value, _, unit)) in values.iter().enumerate() {
            let (mut sw, mut s2) = (1.0, 0.0);
            for r in &rows {
                let w = weight(r.1);
                if r.2[i].is_finite() {
                    sw += w;
                    s2 += w * (r.2[i] - value).powi(2);
                }
            }
            let spread = (s2 / sw).sqrt();
            let key = if *unit == "deg" { "errorDeg" } else { "errorM" };
            let cur = measures[i][key].as_f64().unwrap_or(f64::NAN);
            if spread > cur || !cur.is_finite() {
                measures[i][key] = r3(spread);
                measures[i]["limitedBy"] = json!("lens: the picks fit a range of lens widths (see lensScan)");
                if let Some(s) = mstate.get_mut(label) {
                    s.error_m = spread;
                }
            }
            if *unit != "m" {
                continue;
            }
            let lo = near.iter().map(|r| r.2[i]).fold(*value, f64::min);
            let hi = near.iter().map(|r| r.2[i]).fold(*value, f64::max);
            if (hi - lo) / value.abs().max(1e-6) > 0.1 && hi - lo > 0.5 && widened.as_ref().map_or(true, |w| hi - lo > w.2 - w.1) {
                widened = Some((label.clone(), lo, hi));
            }
        }
        if let Some((nm, lo, hi)) = widened {
            let fs: Vec<f64> = near.iter().map(|r| r.0).chain([fov0]).collect();
            warnings.push(format!("LENS NOT FIXED: the picks agree about as well with a lens {:.0} to {:.0} degrees wide, and \"{nm}\" runs {lo:.1} to {hi:.1} m between them (the error covers it). Fix the lens: `--fov D` on the view when the camera is known; the horizon plus a level circle seen whole; the horizon plus a large rectangle with both sides as bars; or a second view", fs.iter().cloned().fold(f64::INFINITY, f64::min), fs.iter().cloned().fold(0.0, f64::max)));
        }
        let mut all: Vec<Value> = rows.iter().map(|r| json!({ "hfovDeg": r3(r.0), "chi2": r3(r.1), "values": r.2.iter().map(|x| r3(*x)).collect::<Vec<_>>() })).collect();
        all.push(json!({ "hfovDeg": r3(fov0), "chi2": r3(fit.chi2), "values": values.iter().map(|v| r3(v.1)).collect::<Vec<_>>(), "best": true }));
        all.sort_by(|a, b| a["hfovDeg"].as_f64().unwrap_or(0.0).total_cmp(&b["hfovDeg"].as_f64().unwrap_or(0.0)));
        lens_scan = json!(all);
    }

    let views: Vec<Value> = (0..nv)
        .map(|v| {
            let cam = &cams[v];
            let mine: Vec<f64> = c.obs.iter().filter(|o| o.v == v).map(|o| dist2(&cam.project(&fit.at(o.r)).0, &o.q)).collect();
            json!({
                "name": c.views[v],
                "points": mine.len(),
                "rmsPx": r3((mine.iter().map(|x| x * x).sum::<f64>() / mine.len().max(1) as f64).sqrt()),
                "tiltDeg": if c.has_up() { r3(cam.tilt_from_nadir_deg()) } else { Value::Null },
                "tiltErrorDeg": if c.has_up() { r3(tilt_err[v]) } else { Value::Null },
                "azimuthDeg": r3(cam.look_azimuth_deg()),
                "rangeM": r3(norm(&sub(&cam.center(), &fit.at(c.origin_ref)))),
                "hfovDeg": r3(cam.hfov_deg(c.sizes[v][0])),
            })
        })
        .collect();

    let mut out = json!({
        "ok": true,
        "solve": solves,
        "ms": r3(fit.ms),
        "measures": measures,
        "fit": { "chi2": r3(fit.chi2), "dof": fit.dof, "varianceFactor": r3(fit.vf) },
        "views": views,
        "worstPx": worst.iter().take(3).map(|(px, n)| json!([n, r3(*px)])).collect::<Vec<_>>(),
        "scaleFusion": fit.scale_fusion_json(),
        "warnings": warnings,
    });
    if !rank_info.is_null() {
        out["diagnostics"] = rank_info;
    }
    if !gone.is_empty() {
        out["rejected"] = json!(gone.iter().map(|(n, d)| json!({ "point": n, "chi2Drop": r3(*d) })).collect::<Vec<_>>());
    }
    if !lens_scan.is_null() {
        out["lensScan"] = lens_scan;
    }
    let circle_refs: Vec<usize> = c.circles.iter().map(|x| x.r).collect();
    let project_point_views = |r: usize| -> IndexMap<String, Value> {
        let pt = fit.at(r);
        let mut bp = IndexMap::new();
        for v in 0..nv {
            let (q, depth) = cams[v].project(&pt);
            if depth > 0.0 && q[0].is_finite() && q[1].is_finite() {
                bp.insert(c.views[v].clone(), json!([r3(q[0]), r3(q[1])]));
            }
        }
        bp
    };
    if !c.unpicked.is_empty() {
        let mut bps: IndexMap<String, Value> = IndexMap::new();
        let mut occ: IndexMap<String, Value> = IndexMap::new();
        for r in 0..c.n() {
            if !c.unpicked.contains(&r) {
                continue;
            }
            let bp = project_point_views(r);
            let e: Vec<Value> = (0..3).map(|k| r3(fit.error(&|p: &[f64]| p[fit.prob.xo + 3 * r + k]))).collect();
            bps.insert(c.refs[r].clone(), json!(bp));
            occ.insert(
                c.refs[r].clone(),
                json!({
                    "xyz": fit.at(r).iter().map(|x| r3(*x)).collect::<Vec<_>>(),
                    "errorM": e,
                    "backprojections": bp,
                }),
            );
        }
        out["backprojections"] = json!(bps);
        out["occluded"] = json!(occ);
    }
    if full {
        let pts: IndexMap<String, Value> = (0..c.n())
            .filter(|r| !circle_refs.contains(r))
            .map(|r| {
                let e: Vec<Value> = (0..3).map(|k| r3(fit.error(&|p: &[f64]| p[fit.prob.xo + 3 * r + k]))).collect();
                let mut o = json!({ "xyz": fit.at(r).iter().map(|x| r3(*x)).collect::<Vec<_>>(), "errorM": e });
                if c.unpicked.contains(&r) {
                    o["occluded"] = json!(true);
                    o["backprojections"] = json!(project_point_views(r));
                }
                (c.refs[r].clone(), o)
            })
            .collect();
        out["points"] = json!(pts);
        out["bars"] = json!(c.bars.iter().map(|b| json!({ "name": b.name, "known": b.l, "fitted": r3(norm(&sub(&fit.at(b.a), &fit.at(b.b)))), "source": b.source })).collect::<Vec<_>>());
    }
    if !c.circles.is_empty() {
        out["circles"] = json!(c
            .circles
            .iter()
            .enumerate()
            .map(|(i, ci)| {
                let w = if ci.diameter.is_none() { arc_widening(ci.rims.iter().map(|r| r.arc).fold(0.0, f64::max)) } else { 1.0 };
                let ro = fit.prob.ro;
                json!({ "name": ci.name, "orientation": if ci.vertical { "vertical" } else { "level" }, "diameterM": r3(2.0 * fit.p[ro + i]), "errorM": r3(2.0 * fit.error(&|p: &[f64]| p[ro + i]) * w) })
            })
            .collect::<Vec<_>>());
    }
    if !c.shadows.is_empty() {
        let suno = fit.prob.suno;
        let mut sun_map: IndexMap<String, Value> = IndexMap::new();
        for (g, gname) in c.sun_groups.iter().enumerate() {
            let az = fit.p[suno + 2 * g];
            let el = fit.p[suno + 2 * g + 1];
            let sv = sun_vec(az, el);
            let az_deg = (sv[1].atan2(sv[0]) * RAD + 360.0) % 360.0;
            let el_deg = sv[2].clamp(-1.0, 1.0).asin() * RAD;
            let az_err = fit.error(&|p: &[f64]| p[suno + 2 * g] * RAD);
            let el_err = fit.error(&|p: &[f64]| p[suno + 2 * g + 1] * RAD);
            let sh_list: Vec<Value> = c
                .shadows
                .iter()
                .filter(|sh| sh.group == g)
                .map(|sh| {
                    let d = sub(&fit.at(sh.top), &fit.at(sh.tip));
                    let dh = unit(&d);
                    let ang = dot(&dh, &sv).clamp(-1.0, 1.0).acos() * RAD;
                    json!({ "top": c.refs[sh.top], "tip": c.refs[sh.tip], "view": c.views[sh.view], "angleErrDeg": r3(ang) })
                })
                .collect();
            sun_map.insert(
                gname.clone(),
                json!({
                    "azimuthDeg": r3(az_deg),
                    "elevationDeg": r3(el_deg),
                    "elevationErrorDeg": r3(el_err),
                    "azimuthErrorDeg": r3(az_err),
                    "shadows": sh_list,
                }),
            );
        }
        out["sun"] = json!(sun_map);
    }
    if !c.curves.is_empty() {
        let dz = if c.abs_z { 0.0 } else { fit.at(c.datum_ref)[2] };
        let cv_out: Vec<Value> = c
            .curves
            .iter()
            .enumerate()
            .map(|(ci, cv)| {
                let (orig, tang, norm2, d_pl) = fit.prob.curve_plane_basis(c, &fit.p, ci);
                let poff = fit.prob.curve_profile_off(c, ci);
                let (p0, p1, p2) = (fit.p[poff], fit.p[poff + 1], fit.p[poff + 2]);
                let mut u_min = f64::INFINITY;
                let mut u_max = f64::NEG_INFINITY;
                let mut sum_z = 0.0;
                let mut ss = 0.0;
                for &r in &cv.refs {
                    let pt = fit.at(r);
                    let ex = pt[0] - orig[0];
                    let ey = pt[1] - orig[1];
                    let u = tang[0] * ex + tang[1] * ey;
                    let v = norm2[0] * ex + norm2[1] * ey;
                    u_min = u_min.min(u);
                    u_max = u_max.max(u);
                    sum_z += pt[2];
                    let pe = match cv.kind {
                        CurveKind::Parabola => pt[2] - (p0 + p1 * u + p2 * u * u),
                        CurveKind::Circle => (u - p0).hypot(pt[2] - p1) - p2,
                        CurveKind::Catenary => pt[2] - (p1 + catenary_term(p2, u - p0).0),
                    };
                    ss += (v - d_pl).powi(2) + pe * pe;
                }
                let span_m = (u_max - u_min).max(0.0);
                let rms_m = (ss / cv.refs.len().max(1) as f64).sqrt();
                let (apex_abs, sag_m, radius_m) = match cv.kind {
                    CurveKind::Parabola => {
                        let z_at = |u: f64| p0 + p1 * u + p2 * u * u;
                        let u_mid = 0.5 * (u_min + u_max);
                        let z_ends = 0.5 * (z_at(u_min) + z_at(u_max));
                        let (apex_abs, sag) = if p2.abs() > 1e-9 {
                            let uv = -p1 / (2.0 * p2);
                            if uv >= u_min - span_m && uv <= u_max + span_m {
                                let zv = z_at(uv);
                                (zv, (zv - z_ends).abs())
                            } else {
                                (z_at(u_mid), (z_at(u_mid) - z_ends).abs())
                            }
                        } else {
                            (z_at(u_mid), (z_at(u_mid) - z_ends).abs())
                        };
                        let rad = if p2.abs() > 1e-9 { 1.0 / (2.0 * p2.abs()) } else { f64::NAN };
                        (apex_abs, sag, rad)
                    }
                    CurveKind::Circle => {
                        let rad = p2.abs();
                        let mean_z = sum_z / cv.refs.len().max(1) as f64;
                        let sgn = if mean_z >= p1 { 1.0 } else { -1.0 };
                        let apex_abs = p1 + sgn * rad;
                        let z_at = |u: f64| p1 + sgn * (rad * rad - (u - p0).powi(2)).max(0.0).sqrt();
                        let z_ends = 0.5 * (z_at(u_min) + z_at(u_max));
                        (apex_abs, (apex_abs - z_ends).abs(), rad)
                    }
                    CurveKind::Catenary => {
                        let z_at = |u: f64| p1 + catenary_term(p2, u - p0).0;
                        let z_ends = 0.5 * (z_at(u_min) + z_at(u_max));
                        let rad = if p2.abs() > 1e-9 { 1.0 / p2.abs() } else { f64::NAN };
                        (p1, (p1 - z_ends).abs(), rad)
                    }
                };
                json!({
                    "name": cv.name,
                    "kind": cv.kind.as_str(),
                    "spanM": r3(span_m),
                    "sagM": r3(sag_m),
                    "apexZ": r3(apex_abs - dz),
                    "radiusM": r3(radius_m),
                    "rmsM": r3(rms_m),
                })
            })
            .collect();
        out["curves"] = json!(cv_out);
    }
    if !c.bays.is_empty() {
        let bay_out: Vec<Value> = c
            .bays
            .iter()
            .enumerate()
            .map(|(bi, bay)| {
                let bo = fit.prob.bayo + 6 * bi;
                let orig = [fit.p[bo], fit.p[bo + 1], fit.p[bo + 2]];
                let dir = sun_vec(fit.p[bo + 3], fit.p[bo + 4]);
                let pitch = fit.p[bo + 5];
                let pitch_err = fit.error(&|p: &[f64]| p[bo + 5]);
                let i_min = bay.indices.iter().cloned().fold(f64::INFINITY, f64::min);
                let i_max = bay.indices.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ss: f64 = bay
                    .refs
                    .iter()
                    .zip(&bay.indices)
                    .map(|(&r, &ik)| {
                        let d = sub(&fit.at(r), &add(&orig, &dir, ik * pitch));
                        dot(&d, &d)
                    })
                    .sum();
                let rms_m = (ss / bay.refs.len().max(1) as f64).sqrt();
                json!({
                    "name": bay.name,
                    "pitchM": r3(pitch),
                    "pitchErrorM": r3(pitch_err),
                    "totalSpanM": r3(pitch.abs() * (i_max - i_min)),
                    "count": bay.refs.len(),
                    "rmsM": r3(rms_m),
                })
            })
            .collect();
        out["bays"] = json!(bay_out);
    }
    if !c.cylinders.is_empty() {
        let cyl_out: Vec<Value> = c
            .cylinders
            .iter()
            .enumerate()
            .map(|(cyi, cy)| {
                let [cx, cy_y] = fit.prob.cyl_center_xy(c, &fit.p, cyi);
                let ri = fit.prob.cyl_rad_idx[cyi];
                let rad = fit.p[ri];
                let diam_err = 2.0 * fit.error(&|p: &[f64]| p[ri]);
                let mut ss_px = 0.0;
                let mut n_px = 0usize;
                let mut ranges: IndexMap<String, Value> = IndexMap::new();
                for (li, limb) in cy.limbs.iter().enumerate() {
                    let es = eval_cylinder_limb(&cams[limb.v], cx, cy_y, rad, limb, fit.prob.cyl_limb_flip[cyi][li], 1.0);
                    for e in es {
                        ss_px += e * e;
                        n_px += 1;
                    }
                    let eye = cams[limb.v].center();
                    ranges.insert(c.views[limb.v].clone(), r3((cx - eye[0]).hypot(cy_y - eye[1])));
                }
                let rms_px = (ss_px / n_px.max(1) as f64).sqrt();
                json!({
                    "name": cy.name,
                    "cx": r3(cx),
                    "cy": r3(cy_y),
                    "diameterM": r3(2.0 * rad),
                    "errorM": r3(diam_err),
                    "rmsPx": r3(rms_px),
                    "rangeM": ranges,
                })
            })
            .collect();
        out["cylinders"] = json!(cyl_out);
    }
    let state = State { solves, measures: mstate, journal: prev.map(|s| s.journal.clone()).unwrap_or_default(), ..state_of(&fit) };
    Ok(Report { json: out, state })
}

pub fn explain(sc: &Scene, sizes: &IndexMap<String, [f64; 2]>, priors: &Priors, which: Option<&str>) -> R<Value> {
    let fit = fit(sc, sizes, priors, false, sc.state.as_ref())?;
    let list: Vec<&MeasureSpec> = sc.measures.iter().filter(|m| which.map_or(true, |w| m.label() == w || m.name.as_deref() == Some(w))).collect();
    if list.is_empty() {
        return Err(match which {
            Some(w) => format!("no measure named \"{w}\" (measures: {})", sc.measures.iter().map(|m| m.label()).collect::<Vec<_>>().join(", ")),
            None => "no measures: add one with `sight measure <scene> distance A B`".into(),
        });
    }
    let (diag_msgs, rank_info) = fit.geometry_diagnostics();
    let mut out = vec![];
    for m in list {
        let (f, unit, widen) = fit.measure_fn(m)?;
        let value = f(&fit.p);
        let Some((total, parts)) = fit.contributions(&*f) else {
            out.push(json!({ "name": m.label(), "error": "no covariance: the fit is not held in every direction" }));
            continue;
        };
        let err = total.sqrt() * widen;
        let mut by_class: IndexMap<Class, f64> = IndexMap::new();
        let mut by_item: IndexMap<(Class, String), f64> = IndexMap::new();
        for (l, v) in fit.labels.iter().zip(&parts) {
            *by_class.entry(l.class).or_insert(0.0) += v;
            let item = match l.class {
                Class::Click => format!("clicks in view {}", l.item.rsplit_once('@').map(|x| x.1).unwrap_or(&l.item)),
                _ => l.item.clone(),
            };
            *by_item.entry((l.class, item)).or_insert(0.0) += v;
        }
        let mut classes: Vec<(Class, f64)> = by_class.into_iter().collect();
        classes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut items: Vec<((Class, String), f64)> = by_item.into_iter().collect();
        items.sort_by(|a, b| b.1.total_cmp(&a.1));
        let chain: Vec<Value> = items
            .iter()
            .take(6)
            .filter(|(_, v)| *v / total > 0.01)
            .map(|((cl, it), v)| {
                let halved = ((total - 0.75 * v).max(0.0)).sqrt() * widen;
                json!({ "source": format!("{}: {}", cl.name(), it), "share": r3(v / total), "ifHalved": r3(halved) })
            })
            .collect();
        let scale: Vec<Value> = fit
            .c
            .bars
            .iter()
            .map(|b| json!(format!("{} = {} m +- {} ({})", b.name, b.l, b.sigma, b.source)))
            .chain(fit.c.rects.iter().map(|rc| json!(format!("rect {} = {}x{} m +- {} ({})", rc.name, rc.w, rc.h, rc.w_sigma, rc.source))))
            .chain(fit.c.circles.iter().filter_map(|ci| ci.diameter.map(|d| json!(format!("{} diameter = {} m +- {} ({})", ci.name, d, ci.sigma, ci.source.clone().unwrap_or_default())))))
            .chain(fit.c.cylinders.iter().filter_map(|cy| cy.diameter.map(|d| json!(format!("{} cylinder diameter = {} m +- {} ({})", cy.name, d, cy.sigma, cy.source.clone().unwrap_or_default())))))
            .chain(fit.c.bays.iter().filter_map(|b| b.pitch.map(|pk| json!(format!("{} bay pitch = {} m +- {} ({})", b.name, pk, b.pitch_sigma, b.source.clone().unwrap_or_default())))))
            .collect();
        let mut o = json!({
            "name": m.label(),
            "value": r3(value),
            "errorM": r3(err),
            "unit": unit,
            "subInchReady": unit == "m" && err.is_finite() && err < 0.025,
            "byClass": classes.iter().filter(|(_, v)| *v / total > 0.005).map(|(c, v)| json!([c.name(), r3(v / total)])).collect::<Vec<_>>(),
            "chain": chain,
            "scaleFrom": scale,
        });
        if widen > 1.0 {
            o["note"] = json!(format!("widened {:.1}x for a rim picked round less than half", widen));
        }
        out.push(o);
    }
    Ok(json!({ "ok": true, "explain": out, "varianceFactor": r3(fit.vf), "scaleFusion": fit.scale_fusion_json(), "diagnostics": rank_info, "warnings": diag_msgs }))
}

struct Action {
    what: String,
    cmd: String,
    rows: Vec<Vec<(usize, f64)>>,
    extra: Option<Box<dyn Fn(&Fit, &[Vec<f64>]) -> Option<Vec<f64>> + Sync>>,
}

fn gain(scov: &SchurCov, vf: f64, us: &[Vec<f64>], rows: &[Vec<(usize, f64)>]) -> Vec<f64> {
    let k = rows.len();
    let p = scov.part.p;
    let ca: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| {
            let mut v = vec![0.0; p];
            for &(j, val) in r {
                v[j] = val;
            }
            scov.mul_vec(&v)
        })
        .collect();
    let dot_sparse = |r: &Vec<(usize, f64)>, x: &[f64]| r.iter().map(|(j, v)| v * x[*j]).sum::<f64>();
    let mut s = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            s[i][j] = dot_sparse(&rows[i], &ca[j]) + if i == j { 1.0 } else { 0.0 };
        }
    }
    us.iter()
        .map(|u| {
            let au: Vec<f64> = rows.iter().map(|r| dot_sparse(r, u)).collect();
            match solve_small(&s, &au) {
                Some(x) => vf * au.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>(),
                None => 0.0,
            }
        })
        .collect()
}

pub fn next(sc: &Scene, sizes: &IndexMap<String, [f64; 2]>, priors: &Priors, which: Option<&str>, scene_path: &str, top: usize) -> R<Value> {
    let fit = fit(sc, sizes, priors, false, sc.state.as_ref())?;
    let c = &fit.c;
    let Some(scov) = fit.scov.as_ref() else { return Err("no covariance: the fit is not held in every direction; read the warnings of `sight solve` first".into()) };
    let targets: Vec<&MeasureSpec> = sc.measures.iter().filter(|m| which.map_or(true, |w| m.label() == w || m.name.as_deref() == Some(w))).collect();
    if targets.is_empty() {
        return Err("no measures to improve: add one with `sight measure`".into());
    }
    let funcs: Vec<(Func, f64)> = targets.iter().map(|m| fit.measure_fn(m).map(|(f, _, w)| (f, w))).collect::<R<Vec<_>>>()?;
    let gs: Vec<Vec<f64>> = funcs.iter().map(|(f, _)| fit.grad(&**f)).collect();
    let us: Vec<Vec<f64>> = gs.iter().map(|g| scov.mul_vec(g)).collect();
    let var0: Vec<f64> = gs.iter().zip(&us).map(|(g, u)| fit.vf * g.iter().zip(u).map(|(a, b)| a * b).sum::<f64>()).collect();
    let cams: Vec<Camera> = (0..c.nv()).map(|v| fit.cam(v)).collect();
    let p = &fit.p;
    let mut acts: Vec<Action> = vec![];
    let sparse_row = |idx: &[usize], f: &dyn Fn(&[f64]) -> f64| -> Vec<(usize, f64)> {
        let mut q = p.clone();
        idx.iter()
            .map(|&k| {
                let h = 1e-6 * p[k].abs().max(1.0);
                q[k] = p[k] + h;
                let a = f(&q);
                q[k] = p[k] - h;
                let b = f(&q);
                q[k] = p[k];
                (k, (a - b) / (2.0 * h))
            })
            .collect()
    };
    let cam_idx = |v: usize| (7 * v..7 * v + 7).collect::<Vec<usize>>();
    let pt_idx = |r: usize| (fit.prob.xo + 3 * r..fit.prob.xo + 3 * r + 3).collect::<Vec<usize>>();
    for v in 0..c.nv() {
        let [w, h] = c.sizes[v];
        for r in 0..c.n() {
            if c.seen[v].contains_key(&r) || c.circles.iter().any(|ci| ci.r == r) {
                continue;
            }
            let (q, depth) = cams[v].project(&fit.at(r));
            if depth <= 0.0 || q[0] < 0.0 || q[1] < 0.0 || q[0] > w || q[1] > h {
                continue;
            }
            let idx: Vec<usize> = cam_idx(v).into_iter().chain(pt_idx(r)).collect();
            let prob = &fit.prob;
            let rows: Vec<Vec<(usize, f64)>> = (0..2)
                .map(|k| {
                    let f = |pp: &[f64]| prob.cam(c, pp, v).project(&prob.at(pp, r)).0[k] / c.click;
                    sparse_row(&idx, &f)
                })
                .collect();
            let [sx, sy] = fit.reproj_sigma_px(v, r).unwrap_or([0.0, 0.0]);
            acts.push(Action {
                what: format!("pick \"{}\" in view \"{}\": the fit puts it at ({:.1}, {:.1}) +- {:.1} px", c.refs[r], c.views[v], q[0], q[1], 2.0 * sx.hypot(sy)),
                cmd: format!("sight pick {scene_path} {}@{}={:.1},{:.1}", c.refs[r], c.views[v], q[0], q[1]),
                rows,
                extra: None,
            });
        }
    }
    for v in 0..c.nv() {
        if c.specs[v].firm_fov().is_some() {
            continue;
        }
        let f = |pp: &[f64]| (pp[7 * v + 5] + pp[7 * v + 6]) / 0.01;
        acts.push(Action { what: format!("give the lens of view \"{}\" (horizontal field of view to 1%, from the camera model and zoom)", c.views[v]), cmd: format!("sight view {scene_path} {} --fov <deg>", c.views[v]), rows: vec![sparse_row(&[7 * v + 5, 7 * v + 6], &f)], extra: None });
    }
    for b in &c.bars {
        if b.sigma / b.l > 0.005 {
            let tight = (b.l * 0.002).max(0.005);
            let idx: Vec<usize> = pt_idx(b.a).into_iter().chain(pt_idx(b.b)).collect();
            let prob = &fit.prob;
            let f = |pp: &[f64]| norm(&sub(&prob.at(pp, b.a), &prob.at(pp, b.b))) / tight;
            acts.push(Action {
                what: format!("tighten scale bar \"{}\" (currently +- {:.3} m) or add a tighter known object (ISO container, pallet, wheel rim, license plate)", b.name, b.sigma),
                cmd: format!("sight bar {scene_path} {} {} <known> --sigma {:.3}", c.refs[b.a], c.refs[b.b], tight),
                rows: vec![sparse_row(&idx, &f)],
                extra: None,
            });
        }
    }
    for v in 0..c.nv() {
        if c.horizons.iter().any(|h| h.0 == v) {
            continue;
        }
        let prob = &fit.prob;
        let f = |pp: &[f64]| (-row(&prob.cam(c, pp, v).r, 2)[2]).clamp(-1.0, 1.0).acos() / (0.3 / RAD);
        let tilt = cams[v].tilt_from_nadir_deg();
        let vfov = 2.0 * (c.sizes[v][1] / 2.0 / cams[v].f).atan() * RAD;
        let row_t = sparse_row(&cam_idx(v), &f);
        if 90.0 - tilt < vfov / 2.0 {
            acts.push(Action { what: format!("pick the horizon in view \"{}\" (it should be in the frame, near y = {:.0})", c.views[v], c.sizes[v][1] / 2.0 - cams[v].f * ((90.0 - tilt) / RAD).tan()), cmd: format!("sight horizon {scene_path} {} X1,Y1 X2,Y2", c.views[v]), rows: vec![row_t.clone(), row_t], extra: None });
        }
    }
    for r in 0..c.n() {
        if c.levels.iter().any(|l| l.refs.contains(&r)) || r == c.datum_ref {
            continue;
        }
        let xo = fit.prob.xo;
        let dr = c.datum_ref;
        let f = |pp: &[f64]| (pp[xo + 3 * r + 2] - pp[xo + 3 * dr + 2]) / 0.03;
        let gname = c.datum_name.clone().unwrap_or("ground".into());
        acts.push(Action {
            what: format!("if \"{}\" is at the height of \"{}\" (both on the ground, say), say so", c.refs[r], c.refs[dr]),
            cmd: format!("sight level {scene_path} {gname} {} {}", c.refs[dr], c.refs[r]),
            rows: vec![sparse_row(&[xo + 3 * r + 2, xo + 3 * dr + 2], &f)],
            extra: None,
        });
    }
    let mid = (0..c.n()).fold([0.0; 3], |s, r| add(&s, &fit.at(r), 1.0 / c.n() as f64));
    let base = &cams[0];
    let eye = base.center();
    let rel = sub(&eye, &mid);
    let horiz = rel[0].hypot(rel[1]);
    for (label, turn, steeper) in [
        ("45 degrees to the side", 45.0f64, 0.0f64),
        ("90 degrees to the side", 90.0, 0.0),
        ("45 degrees other side", -45.0, 0.0),
        ("30 degrees steeper", 0.0, 30.0),
        ("45 degrees aside and 25 degrees steeper", 45.0, 25.0),
    ] {
        let az = rel[1].atan2(rel[0]) + turn / RAD;
        let elev = (rel[2].atan2(horiz) + steeper / RAD).min(89.0 / RAD);
        let dist = norm(&rel);
        let e2 = [mid[0] + dist * elev.cos() * az.cos(), mid[1] + dist * elev.cos() * az.sin(), mid[2] + dist * elev.sin()];
        let cam = Camera::look_at(e2, mid, base.f, base.cx, base.cy);
        let label = label.to_string();
        acts.push(Action {
            what: format!("add a frame from {label} of view \"{}\", showing the same points", c.views[0]),
            cmd: format!("sight view {scene_path} <name> --frame <png>, then `sight connect {scene_path} --apply` or pick the same points"),
            rows: vec![],
            extra: Some(Box::new(move |fit: &Fit, gs: &[Vec<f64>]| new_view_variance(fit, &cam, gs))),
        });
    }

    let scored: Vec<(f64, Vec<f64>, usize)> = acts
        .par_iter()
        .enumerate()
        .map(|(i, a)| {
            let new: Vec<f64> = match &a.extra {
                Some(f) => f(&fit, &gs).unwrap_or_else(|| var0.clone()),
                None => gain(scov, fit.vf, &us, &a.rows).iter().zip(&var0).map(|(g, v)| (v - g).max(0.0)).collect(),
            };
            let score: f64 = new.iter().zip(&var0).map(|(n, v)| if *v > 0.0 { 1.0 - (n / v).sqrt() } else { 0.0 }).sum();
            (score, new, i)
        })
        .collect();
    let mut scored = scored;
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let list: Vec<Value> = scored
        .iter()
        .take(top)
        .filter(|s| s.0 > 1e-3)
        .map(|(score, new, i)| {
            let a = &acts[*i];
            let after: Vec<Value> = targets.iter().zip(new).zip(&funcs).zip(&var0).map(|(((m, n), (_, w)), v0)| json!([m.label(), r3(v0.sqrt() * w), r3(n.sqrt() * w)])).collect();
            json!({ "do": a.what, "cmd": a.cmd, "gain": r3(*score), "errorM": after })
        })
        .collect();
    Ok(json!({ "ok": true, "next": list, "note": "errorM lists [measure, now, after]. Gains assume the new picks are as good as the old ones; a new view assumes every point is visible in it" }))
}

fn new_view_variance(fit: &Fit, cam: &Camera, gs: &[Vec<f64>]) -> Option<Vec<f64>> {
    let c = &fit.c;
    let p0 = fit.p.len();
    let pn = p0 + 7;
    if pn > 420 {
        return None;
    }
    let sys0 = SchurSystem::assemble(fit.prob.partition.clone(), &fit.rows);
    let info = sys0.to_dense_normal();
    let mut big = Mat::zeros(pn);
    for i in 0..p0 {
        for j in 0..p0 {
            big.a[i * pn + j] = info.a[i * p0 + j];
        }
    }
    let r0 = cam.r;
    let mk = |q: &[f64]| -> Camera {
        let r = mul3(&rodrigues(&[q[0], q[1], q[2]]), &r0);
        Camera { f: cam.f * q[6].exp(), cx: cam.cx, cy: cam.cy, r, t: [cam.t[0] + q[3], cam.t[1] + q[4], cam.t[2] + q[5]], k1: 0.0 }
    };
    let xo = fit.prob.xo;
    for r in 0..c.n() {
        let x = fit.at(r);
        let (q, depth) = cam.project(&x);
        if depth <= 0.0 || q[0] < 0.0 || q[1] < 0.0 || q[0] > c.sizes[0][0] || q[1] > c.sizes[0][1] {
            continue;
        }
        for k in 0..2 {
            let mut row = vec![(0usize, 0.0f64); 10];
            let base = [0.0; 7];
            for j in 0..7 {
                let h = 1e-6;
                let mut a = base;
                a[j] = h;
                let mut b = base;
                b[j] = -h;
                row[j] = (p0 + j, (mk(&a).project(&x).0[k] - mk(&b).project(&x).0[k]) / (2.0 * h) / c.click);
            }
            for j in 0..3 {
                let h = 1e-6 * x[j].abs().max(1.0);
                let mut xa = x;
                xa[j] += h;
                let mut xb = x;
                xb[j] -= h;
                row[7 + j] = (xo + 3 * r + j, (cam.project(&xa).0[k] - cam.project(&xb).0[k]) / (2.0 * h) / c.click);
            }
            for &(i, a) in &row {
                for &(j, b) in &row {
                    big.a[i * pn + j] += a * b;
                }
            }
        }
    }
    for j in 0..7 {
        big.a[(p0 + j) * pn + p0 + j] += 1e-6;
    }
    let (lb, _) = cholesky_ridged(&big)?;
    Some(
        gs.iter()
            .map(|g| {
                let mut gg = g.clone();
                gg.resize(pn, 0.0);
                let x = chol_solve(&lb, &gg);
                fit.vf * gg.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>()
            })
            .collect(),
    )
}
