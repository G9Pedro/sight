//! Polynomial roots, absolute orientation, P3P and robust pose refinement.

pub struct PoseRefinement {
    pub f: f64,
    pub huber_px: f64,
    pub iters: usize,
}

use super::{scale3, svd3, M3, V2, V3};
use crate::geom::{dot, mul3, mv3, norm, rodrigues, sub, tr3, unit};
use crate::linalg::solve_small;

fn poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

fn poly_add(a: &[f64], b: &[f64], kb: f64) -> Vec<f64> {
    let n = a.len().max(b.len());
    (0..n).map(|i| a.get(i).copied().unwrap_or(0.0) + kb * b.get(i).copied().unwrap_or(0.0)).collect()
}

fn poly_eval(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &k| acc * x + k)
}

pub fn real_roots(c: &[f64]) -> Vec<f64> {
    let maxc = c.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if maxc <= 0.0 || !maxc.is_finite() {
        return vec![];
    }
    let mut deg = c.len() - 1;
    while deg > 0 && c[deg].abs() <= 1e-13 * maxc {
        deg -= 1;
    }
    match deg {
        0 => return vec![],
        1 => return vec![-c[0] / c[1]],
        2 => {
            let (a, b, cc) = (c[2], c[1], c[0]);
            let disc = b * b - 4.0 * a * cc;
            if disc < 0.0 {
                return vec![];
            }
            let s = disc.sqrt();
            let q = -0.5 * (b + b.signum() * s);
            let mut out = vec![];
            if q != 0.0 {
                out.push(cc / q);
            }
            if a != 0.0 {
                out.push(q / a);
            }
            return out;
        }
        _ => {}
    }
    let a: Vec<f64> = c[..=deg].iter().map(|x| x / c[deg]).collect();
    let mut z: Vec<(f64, f64)> = (0..deg)
        .map(|k| {
            let ang = 0.4 + 2.0 * std::f64::consts::PI * k as f64 / deg as f64;
            let rad = 1.0 + a.iter().take(deg).map(|x| x.abs()).fold(0.0, f64::max);
            (rad.sqrt() * ang.cos(), rad.sqrt() * ang.sin())
        })
        .collect();
    let cmul = |x: (f64, f64), y: (f64, f64)| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
    let cdiv = |x: (f64, f64), y: (f64, f64)| {
        let d = y.0 * y.0 + y.1 * y.1;
        ((x.0 * y.0 + x.1 * y.1) / d, (x.1 * y.0 - x.0 * y.1) / d)
    };
    for _ in 0..500 {
        let mut change: f64 = 0.0;
        for k in 0..deg {
            let mut p = (1.0, 0.0);
            for i in (0..deg).rev() {
                p = cmul(p, z[k]);
                p.0 += a[i];
            }
            let mut q = (1.0, 0.0);
            for j in 0..deg {
                if j != k {
                    q = cmul(q, (z[k].0 - z[j].0, z[k].1 - z[j].1));
                }
            }
            if q.0 == 0.0 && q.1 == 0.0 {
                q = (1e-12, 0.0);
            }
            let d = cdiv(p, q);
            z[k] = (z[k].0 - d.0, z[k].1 - d.1);
            change = change.max(d.0.abs() + d.1.abs());
        }
        if change < 1e-15 {
            break;
        }
    }
    let dc: Vec<f64> = (1..=deg).map(|i| i as f64 * c[i]).collect();
    z.iter()
        .filter(|r| r.1.abs() < 1e-6 * (1.0 + r.0.abs()))
        .map(|r| {
            let mut x = r.0;
            for _ in 0..4 {
                let d = poly_eval(&dc, x);
                if d.abs() < 1e-300 {
                    break;
                }
                x -= poly_eval(&c[..=deg], x) / d;
            }
            x
        })
        .filter(|x| x.is_finite())
        .collect()
}

pub fn kabsch(world: &[V3], cam: &[V3]) -> (M3, V3) {
    let n = world.len().max(1) as f64;
    let mut pw = [0.0; 3];
    let mut pc = [0.0; 3];
    for (a, b) in world.iter().zip(cam) {
        for k in 0..3 {
            pw[k] += a[k] / n;
            pc[k] += b[k] / n;
        }
    }
    let mut h = [0.0; 9];
    for (a, b) in world.iter().zip(cam) {
        let da = sub(a, &pw);
        let db = sub(b, &pc);
        for i in 0..3 {
            for j in 0..3 {
                h[3 * i + j] += da[i] * db[j];
            }
        }
    }
    let (u, _, v) = svd3(&h);
    let r = mul3(&v, &tr3(&u));
    let t = sub(&pc, &mv3(&r, &pw));
    (r, t)
}

pub fn p3p(bear: &[V3; 3], world: &[V3; 3]) -> Vec<(M3, V3)> {
    let j = [unit(&bear[0]), unit(&bear[1]), unit(&bear[2])];
    let a = norm(&sub(&world[1], &world[2]));
    let b = norm(&sub(&world[0], &world[2]));
    let c = norm(&sub(&world[0], &world[1]));
    if a < 1e-12 || b < 1e-12 || c < 1e-12 {
        return vec![];
    }
    let ca = dot(&j[1], &j[2]);
    let cb = dot(&j[0], &j[2]);
    let cg = dot(&j[0], &j[1]);
    let b2 = b * b;
    let k = (a * a - c * c) / b2;
    let q = c * c / b2;
    let nn = [1.0 + k, -2.0 * k * cb, k - 1.0];
    let dd = [2.0 * cg, -2.0 * ca];
    let qq = [q, -2.0 * q * cb, q];
    let d2 = poly_mul(&dd, &dd);
    let n2 = poly_mul(&nn, &nn);
    let nd = poly_mul(&nn, &dd);
    let qd2 = poly_mul(&qq, &d2);
    let poly = poly_add(&poly_add(&poly_add(&d2, &n2, 1.0), &nd, -2.0 * cg), &qd2, -1.0);
    let mut out = vec![];
    for v in real_roots(&poly) {
        if v.is_nan() || v <= 0.0 {
            continue;
        }
        let den_u = 2.0 * (cg - v * ca);
        if den_u.abs() < 1e-12 {
            continue;
        }
        let u = poly_eval(&nn, v) / den_u;
        let den = 1.0 + v * v - 2.0 * v * cb;
        if (den.is_nan() || den <= 0.0) || (u.is_nan() || u <= 0.0) {
            continue;
        }
        let s1 = b / den.sqrt();
        let s = [s1, u * s1, v * s1];
        let pc = [scale3(&j[0], s[0]), scale3(&j[1], s[1]), scale3(&j[2], s[2])];
        let err = (norm(&sub(&pc[1], &pc[2])) - a).abs()
            + (norm(&sub(&pc[0], &pc[2])) - b).abs()
            + (norm(&sub(&pc[0], &pc[1])) - c).abs();
        if !(err).lt(&(1e-4 * (a + b + c))) {
            continue;
        }
        let (r, t) = kabsch(world, &pc);
        if r.iter().chain(t.iter()).all(|x| x.is_finite()) {
            out.push((r, t));
        }
    }
    out
}

pub(super) fn reproj_norm(r: &M3, t: &V3, x: &V3, obs: &V2) -> Option<f64> {
    let c = [
        r[0] * x[0] + r[1] * x[1] + r[2] * x[2] + t[0],
        r[3] * x[0] + r[4] * x[1] + r[5] * x[2] + t[1],
        r[6] * x[0] + r[7] * x[1] + r[8] * x[2] + t[2],
    ];
    if c[2].is_nan() || c[2] <= 1e-12 {
        return None;
    }
    Some((c[0] / c[2] - obs[0]).hypot(c[1] / c[2] - obs[1]))
}

pub fn refine_pose_with_weights(
    r: &mut M3,
    t: &mut V3,
    pts: &[V3],
    obs: &[V2],
    weights: &[f64],
    PoseRefinement { f, huber_px, iters }: PoseRefinement,
) {
    let cost = |r: &M3, t: &V3| -> f64 {
        pts.iter()
            .zip(obs)
            .zip(weights)
            .map(|((x, o), &pw)| match reproj_norm(r, t, x, o) {
                Some(e) => {
                    let e = e * f;
                    pw * if e <= huber_px { e * e } else { 2.0 * huber_px * e - huber_px * huber_px }
                }
                None => pw * 1e3 * huber_px * huber_px,
            })
            .sum()
    };
    let mut cur = cost(r, t);
    let mut lambda = 1e-3;
    for _ in 0..iters {
        let mut h = vec![vec![0.0; 6]; 6];
        let mut g = [0.0; 6];
        for ((x, o), &pw) in pts.iter().zip(obs).zip(weights) {
            let rx = mv3(r, x);
            let c = [rx[0] + t[0], rx[1] + t[1], rx[2] + t[2]];
            if c[2].is_nan() || c[2] <= 1e-12 {
                continue;
            }
            let z = c[2];
            let res = [f * (c[0] / z - o[0]), f * (c[1] / z - o[1])];
            let e = res[0].hypot(res[1]);
            let w = pw * if e <= huber_px { 1.0 } else { huber_px / e };
            let dn = [[f / z, 0.0, -f * c[0] / (z * z)], [0.0, f / z, -f * c[1] / (z * z)]];
            let mut j = [[0.0; 6]; 2];
            for row in 0..2 {
                let gg = dn[row];
                j[row][0] = gg[2] * rx[1] - gg[1] * rx[2];
                j[row][1] = gg[0] * rx[2] - gg[2] * rx[0];
                j[row][2] = gg[1] * rx[0] - gg[0] * rx[1];
                j[row][3] = gg[0];
                j[row][4] = gg[1];
                j[row][5] = gg[2];
            }
            for a in 0..6 {
                g[a] += w * (j[0][a] * res[0] + j[1][a] * res[1]);
                for b in 0..6 {
                    h[a][b] += w * (j[0][a] * j[0][b] + j[1][a] * j[1][b]);
                }
            }
        }
        let mut accepted = false;
        for _ in 0..6 {
            let mut hd = h.clone();
            for a in 0..6 {
                hd[a][a] += lambda * h[a][a].max(1e-9);
            }
            let ng: Vec<f64> = g.iter().map(|v| -v).collect();
            let Some(d) = solve_small(&hd, &ng) else {
                lambda *= 10.0;
                continue;
            };
            let nr = mul3(&rodrigues(&[d[0], d[1], d[2]]), r);
            let nt = [t[0] + d[3], t[1] + d[4], t[2] + d[5]];
            let c = cost(&nr, &nt);
            if c < cur {
                let rel = (cur - c) / cur.max(1e-300);
                *r = nr;
                *t = nt;
                cur = c;
                lambda = (lambda * 0.3).max(1e-9);
                accepted = rel > 1e-10;
                break;
            }
            lambda *= 10.0;
        }
        if !accepted {
            break;
        }
    }
}

pub fn refine_pose(r: &mut M3, t: &mut V3, pts: &[V3], obs: &[V2], f: f64, huber_px: f64, iters: usize) {
    let w = vec![1.0; pts.len()];
    refine_pose_with_weights(r, t, pts, obs, &w, crate::sfm::PoseRefinement { f, huber_px, iters });
}

/// Compatibility entry point for existing callers. New code should use [refine_pose_with_weights].
#[expect(clippy::too_many_arguments, reason = "Keep the public positional API source-compatible")]
pub fn refine_pose_weighted(
    r: &mut M3,
    t: &mut V3,
    pts: &[V3],
    obs: &[V2],
    weights: &[f64],
    f: f64,
    huber_px: f64,
    iters: usize,
) {
    refine_pose_with_weights(r, t, pts, obs, weights, PoseRefinement { f, huber_px, iters })
}
