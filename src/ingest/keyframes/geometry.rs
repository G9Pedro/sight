//! Image-plane fits and two-view parallax over tracked points.

use crate::geom::{cross, dist2, dot, mul3, mv3, norm, rodrigues, tr3, unit, Rng, M3, V2, V3};
use crate::linalg::{chol_solve_lower, cholesky_lower_inplace};

pub(super) const IDENTITY: M3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

pub(super) fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let k = (((v.len() - 1) as f64) * q).round() as usize;
    *v.select_nth_unstable_by(k, f64::total_cmp).1
}

pub(super) fn apply(h: &M3, p: &V2) -> V2 {
    let w = h[6] * p[0] + h[7] * p[1] + h[8];
    [(h[0] * p[0] + h[1] * p[1] + h[2]) / w, (h[3] * p[0] + h[4] * p[1] + h[5]) / w]
}

fn solve<const N: usize>(mut a: [f64; N], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        a[i * n + i] += 1e-9 * a[i * n + i].abs() + 1e-12;
    }
    cholesky_lower_inplace(n, &mut a).then(|| chol_solve_lower(n, &a, b))
}

fn accumulate(a: &mut [f64], b: &mut [f64], row: &[f64], r: f64, w: f64) {
    let n = b.len();
    for i in 0..n {
        b[i] += w * row[i] * r;
        for j in 0..=i {
            a[i * n + j] += w * row[i] * row[j];
        }
    }
}

/// Least-squares similarity [a, -b, tx; b, a, ty] mapping `p` onto `q`.
pub(super) fn similarity(p: &[V2], q: &[V2], keep: &[bool]) -> Option<M3> {
    let (mut n, mut mp, mut mq) = (0.0, [0.0; 2], [0.0; 2]);
    for i in (0..p.len()).filter(|&i| keep[i]) {
        n += 1.0;
        for k in 0..2 {
            mp[k] += p[i][k];
            mq[k] += q[i][k];
        }
    }
    if n < 2.0 {
        return None;
    }
    let (mp, mq) = (mp.map(|v| v / n), mq.map(|v| v / n));
    let (mut sc, mut ss, mut den) = (0.0, 0.0, 0.0);
    for i in (0..p.len()).filter(|&i| keep[i]) {
        let (x, y, u, v) = (p[i][0] - mp[0], p[i][1] - mp[1], q[i][0] - mq[0], q[i][1] - mq[1]);
        sc += x * u + y * v;
        ss += x * v - y * u;
        den += x * x + y * y;
    }
    if den < 1e-9 {
        return None;
    }
    let (a, b) = (sc / den, ss / den);
    Some([a, -b, mq[0] - a * mp[0] + b * mp[1], b, a, mq[1] - b * mp[0] - a * mp[1], 0.0, 0.0, 1.0])
}

/// Consensus similarity and which points lie within `thr` pixels of it.
pub(super) fn robust_similarity(p: &[V2], q: &[V2], thr: f64) -> Option<(M3, Vec<bool>)> {
    let n = p.len();
    if n < 3 {
        return None;
    }
    let mut rng = Rng::new(0x51a7 + n as u64);
    let mask = |h: &M3| -> Vec<bool> { p.iter().zip(q).map(|(a, b)| dist2(&apply(h, a), b) < thr).collect() };
    let mut best: Option<(usize, Vec<bool>)> = None;
    for _ in 0..80 {
        let i = ((rng.next_f64() * n as f64) as usize).min(n - 1);
        let j = ((rng.next_f64() * n as f64) as usize).min(n - 1);
        if dist2(&p[i], &p[j]) < 8.0 {
            continue;
        }
        let Some(h) = similarity(&[p[i], p[j]], &[q[i], q[j]], &[true, true]) else { continue };
        let m = mask(&h);
        let c = m.iter().filter(|&&k| k).count();
        if best.as_ref().is_none_or(|b| c > b.0) {
            best = Some((c, m));
        }
    }
    let (_, mut m) = best?;
    let mut h = similarity(p, q, &m)?;
    for _ in 0..2 {
        m = mask(&h);
        h = similarity(p, q, &m).unwrap_or(h);
    }
    Some((h, mask(&h)))
}

/// Pinhole camera on the analysis raster.
#[derive(Clone, Copy, Debug)]
pub(super) struct Lens {
    pub f: f64,
    pub c: V2,
}

impl Lens {
    pub(super) fn centred(f: f64, size: (usize, usize)) -> Self {
        Self { f, c: [(size.0 as f64 - 1.0) / 2.0, (size.1 as f64 - 1.0) / 2.0] }
    }
    fn ray(&self, p: &V2) -> V3 {
        [(p[0] - self.c[0]) / self.f, (p[1] - self.c[1]) / self.f, 1.0]
    }
    fn project(&self, r: &V3) -> V2 {
        [self.f * r[0] / r[2] + self.c[0], self.f * r[1] / r[2] + self.c[1]]
    }
}

fn huber(r: f64, s: f64) -> f64 {
    if r <= s {
        1.0
    } else {
        s / r
    }
}

/// Rotation that best maps rays `a` onto rays `b`.
fn fit_rotation(a: &[V3], b: &[V3], f: f64) -> M3 {
    let mut r = IDENTITY;
    for _ in 0..10 {
        let res: Vec<f64> = a.iter().zip(b).map(|(u, v)| f * norm(&cross(&mv3(&r, u), v))).collect();
        let s = (1.5 * quantile(&mut res.clone(), 0.5)).max(0.5);
        let (mut ata, mut atb) = ([0.0; 9], [0.0; 3]);
        for i in 0..a.len() {
            let u = mv3(&r, &a[i]);
            let e = [b[i][0] - u[0], b[i][1] - u[1], b[i][2] - u[2]];
            let w = huber(res[i], s);
            // d(u)/dw = -[u]x
            accumulate(&mut ata, &mut atb, &[0.0, u[2], -u[1]], e[0], w);
            accumulate(&mut ata, &mut atb, &[-u[2], 0.0, u[1]], e[1], w);
            accumulate(&mut ata, &mut atb, &[u[1], -u[0], 0.0], e[2], w);
        }
        let Some(d) = solve(ata, &atb) else { break };
        r = mul3(&rodrigues(&[d[0], d[1], d[2]]), &r);
    }
    r
}

fn skew(t: &V3) -> M3 {
    [0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0]
}

/// Signed Sampson distance in normalized units.
fn sampson(e: &M3, a: &V3, b: &V3) -> f64 {
    let ea = mv3(e, a);
    let eb = mv3(&tr3(e), b);
    let den = (ea[0] * ea[0] + ea[1] * ea[1] + eb[0] * eb[0] + eb[1] * eb[1]).sqrt();
    if den < 1e-15 {
        0.0
    } else {
        dot(b, &ea) / den
    }
}

fn tangent(t: &V3) -> (V3, V3) {
    let axis = if t[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = unit(&cross(t, &axis));
    (u, cross(t, &u))
}

fn perturb(r: &M3, t: &V3, d: &[f64]) -> (M3, V3) {
    let (u, v) = tangent(t);
    let nt = unit(&[0, 1, 2].map(|k| t[k] + d[3] * u[k] + d[4] * v[k]));
    (mul3(&rodrigues(&[d[0], d[1], d[2]]), r), nt)
}

/// Levenberg-Marquardt refinement of a relative pose on the Sampson distance.
fn refine_pose(a: &[V3], b: &[V3], f: f64, mut r: M3, mut t: V3) -> (M3, V3, f64) {
    let cost = |r: &M3, t: &V3| -> f64 {
        let e = mul3(&skew(t), r);
        a.iter()
            .zip(b)
            .map(|(u, v)| {
                let x = (f * sampson(&e, u, v)).abs();
                if x < 1.0 {
                    0.5 * x * x
                } else {
                    x - 0.5
                }
            })
            .sum()
    };
    let mut c = cost(&r, &t);
    let mut lambda = 1e-3;
    const EPS: f64 = 1e-6;
    for _ in 0..25 {
        let e = mul3(&skew(&t), &r);
        let jac: Vec<M3> = (0..5)
            .map(|k| {
                let mut d = [0.0; 5];
                d[k] = EPS;
                let (r2, t2) = perturb(&r, &t, &d);
                mul3(&skew(&t2), &r2)
            })
            .collect();
        let (mut ata, mut atb) = ([0.0; 25], [0.0; 5]);
        for (u, v) in a.iter().zip(b) {
            let x = f * sampson(&e, u, v);
            let row: [f64; 5] = std::array::from_fn(|k| (f * sampson(&jac[k], u, v) - x) / EPS);
            accumulate(&mut ata, &mut atb, &row, -x, huber(x.abs(), 1.0));
        }
        let mut improved = false;
        for _ in 0..6 {
            let mut m = ata;
            for k in 0..5 {
                m[k * 6] = m[k * 6] * (1.0 + lambda) + 1e-9;
            }
            if let Some(d) = solve(m, &atb) {
                let (r2, t2) = perturb(&r, &t, &d);
                let c2 = cost(&r2, &t2);
                if c2 < c {
                    improved = c - c2 > 1e-6 * c;
                    (r, t, c) = (r2, t2, c2);
                    lambda = (lambda * 0.3).max(1e-7);
                    break;
                }
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    (r, t, c)
}

/// Angle in radians between the two rays to one point, with rotation removed.
/// Negative when the point would lie behind the cameras.
fn signed_parallax(r: &M3, t: &V3, a: &V3, b: &V3) -> f64 {
    // X2 = R X1 + t. The ray from camera 2 is b; seen from camera 1 it is R a.
    let ra = unit(&mv3(r, a));
    let rb = unit(b);
    let n = cross(t, &ra);
    let nn = norm(&n);
    if nn < 1e-9 {
        return 0.0;
    }
    // Positive depth moves ra toward t.
    let along = cross(&ra, &unit(&n));
    let d = [rb[0] - ra[0], rb[1] - ra[1], rb[2] - ra[2]];
    dot(&d, &along).clamp(-1.0, 1.0).asin()
}

/// Fit a relative pose and return each point's parallax in radians, None for outliers.
/// A pure rotation gives zeros. `seed` is the translation direction of an earlier pair.
pub(super) fn two_view(p: &[V2], q: &[V2], lens: &Lens, seed: &mut Option<V3>) -> Vec<Option<f64>> {
    let a: Vec<V3> = p.iter().map(|v| unit(&lens.ray(v))).collect();
    let b: Vec<V3> = q.iter().map(|v| unit(&lens.ray(v))).collect();
    let r0 = fit_rotation(&a, &b, lens.f);
    let mut rot_res: Vec<f64> = a.iter().zip(q).map(|(u, v)| dist2(&lens.project(&mv3(&r0, u)), v)).collect();
    let rot_med = quantile(&mut rot_res.clone(), 0.5);
    let rot_hi = quantile(&mut rot_res, 0.9);
    let still = vec![Some(0.0); p.len()];
    if p.len() < 12 || rot_hi < 0.6 {
        return still;
    }
    let mut starts: Vec<V3> = seed.iter().copied().collect();
    for d in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.7, 0.0, 0.7],
        [-0.7, 0.0, 0.7],
        [0.0, 0.7, 0.7],
        [0.0, -0.7, 0.7],
    ] {
        starts.push(unit(&d));
    }
    // Thin the points for the search; the final angles use all of them.
    let stride = (a.len() / 160).max(1);
    let sa: Vec<V3> = a.iter().step_by(stride).copied().collect();
    let sb: Vec<V3> = b.iter().step_by(stride).copied().collect();
    let Some((r, mut t, _)) =
        starts.into_iter().map(|t| refine_pose(&sa, &sb, lens.f, r0, t)).min_by(|x, y| x.2.total_cmp(&y.2))
    else {
        return still;
    };
    let e = mul3(&skew(&t), &r);
    let res: Vec<f64> = a.iter().zip(&b).map(|(u, v)| (lens.f * sampson(&e, u, v)).abs()).collect();
    let med = quantile(&mut res.clone(), 0.5);
    if med > 0.7 * rot_med && rot_med < 1.0 {
        return still;
    }
    let gate = (4.0 * med).max(1.5);
    let mut angles: Vec<Option<f64>> =
        (0..a.len()).map(|i| (res[i] < gate).then(|| signed_parallax(&r, &t, &a[i], &b[i]))).collect();
    let mut kept: Vec<f64> = angles.iter().flatten().copied().collect();
    if quantile(&mut kept, 0.5) < 0.0 {
        t = t.map(|v| -v);
        angles.iter_mut().flatten().for_each(|v| *v = -*v);
    }
    *seed = Some(t);
    angles.iter_mut().flatten().for_each(|v| *v = v.max(0.0));
    angles
}

/// Parallax angle of one point seen from two camera centres.
pub(super) fn angle_at(c1: &V3, c2: &V3, x: &V3) -> f64 {
    let u = unit(&[x[0] - c1[0], x[1] - c1[1], x[2] - c1[2]]);
    let v = unit(&[x[0] - c2[0], x[1] - c2[1], x[2] - c2[2]]);
    norm(&cross(&u, &v)).atan2(dot(&u, &v))
}
