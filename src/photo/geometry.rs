//! Silhouette support, camera geometry and two-view reprojection scores.

pub(super) struct ObjectBounds<'a> {
    pub(super) obj_center: &'a V3,
    pub(super) hull_radius: f64,
    pub(super) min_depth: f64,
}

use super::{percentile, SUPPORT_DIRS};
use crate::auto_types::{CameraPose, MaskImage};
use crate::ba;
use crate::geom::{add, cross, dot, mul3, mv3, norm, rodrigues, sub, tr3, unit, M3, V2, V3};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

pub(super) fn support_dirs() -> [V2; SUPPORT_DIRS] {
    std::array::from_fn(|k| {
        let (s, c) = (k as f64 * TAU / SUPPORT_DIRS as f64).sin_cos();
        [c, s]
    })
}

pub(super) fn mask_support(mask: &MaskImage, dirs: &[V2; SUPPORT_DIRS]) -> [f64; SUPPORT_DIRS] {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let mut sup = [f64::NEG_INFINITY; SUPPORT_DIRS];
    for y in 0..h {
        let row = &mask.foreground[y * w..(y + 1) * w];
        let mut left = w;
        let mut right = 0;
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                if left == w {
                    left = x;
                }
                right = x;
            }
        }
        if left <= right {
            let fy = y as f64;
            let pts = [[left as f64, fy], [right as f64, fy]];
            for p in pts {
                for (k, d) in dirs.iter().enumerate() {
                    let s = p[0] * d[0] + p[1] * d[1];
                    if s > sup[k] {
                        sup[k] = s;
                    }
                }
            }
        }
    }
    sup
}

pub(super) fn outer_envelope(surface: &[(V3, V3)], center: V3) -> Vec<V3> {
    let n_dirs = 600usize;
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    let mut best_idx = Vec::with_capacity(n_dirs);
    for k in 0..n_dirs {
        let y = 1.0 - 2.0 * (k as f64 + 0.5) / n_dirs as f64;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let th = golden * k as f64;
        let d = [th.cos() * r, y, th.sin() * r];
        let mut best_s = f64::NEG_INFINITY;
        let mut best_i = 0;
        for (i, (p, _)) in surface.iter().enumerate() {
            let s = (p[0] - center[0]) * d[0] + (p[1] - center[1]) * d[1] + (p[2] - center[2]) * d[2];
            if s > best_s {
                best_s = s;
                best_i = i;
            }
        }
        best_idx.push(best_i);
    }
    best_idx.sort_unstable();
    best_idx.dedup();
    best_idx.into_iter().map(|i| surface[i].0).collect()
}

pub(super) fn hull_symmetry(surface: &[(V3, V3)], center: V3, up: V3) -> f64 {
    let ax = if up[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let u = unit(&add(&ax, &up, -dot(&ax, &up)));
    let v = cross(&up, &u);
    let mut bins: [Vec<f64>; 16] = std::array::from_fn(|_| Vec::new());
    for (p, _) in surface {
        let rel = sub(p, &center);
        let h = add(&rel, &up, -dot(&rel, &up));
        let r = norm(&h);
        if r < 1e-12 {
            continue;
        }
        let ang = dot(&h, &v).atan2(dot(&h, &u));
        let bin = (((ang + PI) / TAU) * 16.0).floor().clamp(0.0, 15.0) as usize;
        bins[bin].push(r);
    }
    let mut r_lo = f64::INFINITY;
    let mut r_hi = 0.0_f64;
    for b in &mut bins {
        if b.len() < 4 {
            continue;
        }
        let r98 = percentile(b, 0.98);
        r_lo = r_lo.min(r98);
        r_hi = r_hi.max(r98);
    }
    if r_hi > 1e-9 && r_lo.is_finite() {
        r_lo / r_hi
    } else {
        0.0
    }
}

fn skew(t: &V3) -> M3 {
    [0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0]
}

#[inline]
pub(super) fn pose_ray_world(pose: &CameraPose, rc2w: &M3, uv: V2) -> V3 {
    let l = ba::lens_params(pose);
    let asp = ba::lens_aspect(pose);
    let n = ba::undistort_aspect(&l, asp, uv);
    unit(&mv3(rc2w, &[n[0], n[1], 1.0]))
}

fn fundamental(pa: &CameraPose, pb: &CameraPose) -> M3 {
    let r_rel = mul3(&pb.r_w2c, &tr3(&pa.r_w2c));
    let t_rel = sub(&pb.t_w2c, &mv3(&r_rel, &pa.t_w2c));
    let e = mul3(&skew(&t_rel), &r_rel);
    let fya = pa.fy();
    let fyb = pb.fy();
    let ka_inv = [1.0 / pa.focal, 0.0, -pa.cx / pa.focal, 0.0, 1.0 / fya, -pa.cy / fya, 0.0, 0.0, 1.0];
    let kb_inv = [1.0 / pb.focal, 0.0, -pb.cx / pb.focal, 0.0, 1.0 / fyb, -pb.cy / fyb, 0.0, 0.0, 1.0];
    mul3(&mul3(&tr3(&kb_inv), &e), &ka_inv)
}

#[inline]
fn sampson_px(f: &M3, a: V2, b: V2) -> f64 {
    let fa0 = f[0] * a[0] + f[1] * a[1] + f[2];
    let fa1 = f[3] * a[0] + f[4] * a[1] + f[5];
    let fa2 = f[6] * a[0] + f[7] * a[1] + f[8];
    let ftb0 = f[0] * b[0] + f[3] * b[1] + f[6];
    let ftb1 = f[1] * b[0] + f[4] * b[1] + f[7];
    let num = b[0] * fa0 + b[1] * fa1 + fa2;
    let den = (fa0 * fa0 + fa1 * fa1 + ftb0 * ftb0 + ftb1 * ftb1).max(1e-24);
    num.abs() / den.sqrt()
}

#[inline]
fn midpoint_triangulate(
    pa: &CameraPose,
    ca: &V3,
    pb: &CameraPose,
    cb: &V3,
    a: V2,
    b: V2,
    min_depth: f64,
) -> Option<(V3, f64, f64)> {
    let d1 = pose_ray_world(pa, &tr3(&pa.r_w2c), a);
    let d2 = pose_ray_world(pb, &tr3(&pb.r_w2c), b);
    let b_dot = dot(&d1, &d2);
    let denom = 1.0 - b_dot * b_dot;
    if denom <= 0.002 {
        return None;
    }
    let w0 = sub(ca, cb);
    let d = dot(&d1, &w0);
    let e = dot(&d2, &w0);
    let t1 = (-d + b_dot * e) / denom;
    let t2 = (e - b_dot * d) / denom;
    if t1 <= min_depth || t2 <= min_depth {
        return None;
    }
    let x1 = add(ca, &d1, t1);
    let x2 = add(cb, &d2, t2);
    Some(([0.5 * (x1[0] + x2[0]), 0.5 * (x1[1] + x2[1]), 0.5 * (x1[2] + x2[2])], t1, t2))
}

pub(super) fn rotate_pose_around(base: &CameraPose, center: &V3, axis: &V3, angle_rad: f64) -> CameraPose {
    let w = [axis[0] * angle_rad, axis[1] * angle_rad, axis[2] * angle_rad];
    let dr = rodrigues(&w);
    let c0 = base.center();
    let c1 = add(center, &mv3(&dr, &sub(&c0, center)), 1.0);
    let mut pose = base.clone();
    pose.r_w2c = mul3(&base.r_w2c, &tr3(&dr));
    pose.t_w2c = mv3(&pose.r_w2c, &c1).map(|v| -v);
    pose
}

pub(super) fn pair_msac_score(
    pa: &CameraPose,
    ca: &V3,
    pb: &CameraPose,
    cb: &V3,
    matches: &[(V2, V2)],
    ObjectBounds { obj_center, hull_radius, min_depth }: ObjectBounds<'_>,
    thr_px: f64,
) -> f64 {
    let f = fundamental(pa, pb);
    let inv_thr2 = 1.0 / (thr_px * thr_px);
    let mut score = 0.0;
    for &(a, b) in matches {
        let s = sampson_px(&f, a, b);
        if s >= thr_px {
            continue;
        }
        if let Some((xm, _, _)) = midpoint_triangulate(pa, ca, pb, cb, a, b, min_depth) {
            if norm(&sub(&xm, obj_center)) < hull_radius {
                score += 1.0 - s * s * inv_thr2;
            }
        }
    }
    score
}

pub(super) fn feature_reproj_stats(
    poses: &[CameraPose],
    raw_pairs: &BTreeMap<(usize, usize), Vec<(V2, V2)>>,
    obj_center: &V3,
    hull_radius: f64,
    min_depth: f64,
) -> (f64, f64, usize) {
    let centers: Vec<V3> = poses.iter().map(CameraPose::center).collect();
    let mut errs = Vec::new();
    for (&(a, b), matches) in raw_pairs {
        let pa = &poses[a];
        let pb = &poses[b];
        let ca = &centers[a];
        let cb = &centers[b];
        for &(ua, ub) in matches {
            let Some((xm, _, _)) = midpoint_triangulate(pa, ca, pb, cb, ua, ub, min_depth) else {
                continue;
            };
            if norm(&sub(&xm, obj_center)) >= hull_radius {
                continue;
            }
            let (Some(qa), Some(qb)) = (pa.project(&xm), pb.project(&xm)) else {
                continue;
            };
            let ea = (qa[0] - ua[0]).hypot(qa[1] - ua[1]);
            let eb = (qb[0] - ub[0]).hypot(qb[1] - ub[1]);
            let e = 0.5 * (ea + eb);
            if e < 8.0 && e.is_finite() {
                errs.push(e);
            }
        }
    }
    if errs.is_empty() {
        return (f64::NAN, f64::NAN, 0);
    }
    let count = errs.len();
    let mean = errs.iter().sum::<f64>() / count as f64;
    let med = percentile(&mut errs, 0.5);
    (med, mean, count)
}
