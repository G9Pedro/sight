//! Fit and validate similarity transforms before merging sparse components.

mod candidates;

use super::rotations::rot_angle_between;
use super::two_view::sample_distinct;
use super::{scale3, svd3, Recon, M3, V3};
use crate::auto_types::{FeatureSet, MatchPair};
use crate::ba;
use crate::geom::{dot, mul3, mv3, rodrigues, sub, tr3, Rng};
use crate::linalg::solve_small;
use candidates::{
    boundary_sim3_candidates, closest_temporal_boundary, epipolar_bridge_sim3_candidates,
    inter_take_continuity_ok, median_recon_speed, shared_view_sim3_candidates, temporal_continuation_sim3,
};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Sim3 {
    s: f64,
    r: M3,
    t: V3,
}

impl Sim3 {
    fn point(&self, x: &V3) -> V3 {
        let rx = mv3(&self.r, x);
        [self.s * rx[0] + self.t[0], self.s * rx[1] + self.t[1], self.s * rx[2] + self.t[2]]
    }

    fn pose(&self, r_b: &M3, t_b: &V3) -> (M3, V3) {
        let r_a = mul3(r_b, &tr3(&self.r));
        let rt = mv3(&r_a, &self.t);
        let t_a = [self.s * t_b[0] - rt[0], self.s * t_b[1] - rt[1], self.s * t_b[2] - rt[2]];
        (r_a, t_a)
    }

    fn inverse(&self) -> Sim3 {
        let inv_s = 1.0 / self.s;
        let rt = tr3(&self.r);
        let t = scale3(&mv3(&rt, &self.t), -inv_s);
        Sim3 { s: inv_s, r: rt, t }
    }
}

fn sim3_from_3pts(src: &[V3; 3], dst: &[V3; 3]) -> Option<Sim3> {
    let mut ms = [0.0; 3];
    let mut md = [0.0; 3];
    for k in 0..3 {
        for j in 0..3 {
            ms[j] += src[k][j] / 3.0;
            md[j] += dst[k][j] / 3.0;
        }
    }
    let mut cov = [0.0; 9];
    let mut var = 0.0;
    for k in 0..3 {
        let a = sub(&src[k], &ms);
        let b = sub(&dst[k], &md);
        var += dot(&a, &a) / 3.0;
        for i in 0..3 {
            for j in 0..3 {
                cov[3 * i + j] += b[i] * a[j] / 3.0;
            }
        }
    }
    if var.is_nan() || var <= 1e-12 {
        return None;
    }
    let (u, s, v) = svd3(&cov);
    let r = mul3(&u, &tr3(&v));
    let scale = (s[0] + s[1] + s[2]) / var;
    if !(scale.is_finite() && scale > 1e-5 && scale < 1e5) {
        return None;
    }
    let rm = mv3(&r, &ms);
    let t = [md[0] - scale * rm[0], md[1] - scale * rm[1], md[2] - scale * rm[2]];
    let out = Sim3 { s: scale, r, t };
    (out.r.iter().chain(out.t.iter()).all(|x| x.is_finite())).then_some(out)
}

fn scale_from_ray(w: &V3, u: &V3, d: &V3) -> Option<f64> {
    let ud = dot(u, d);
    let wd = dot(w, d);
    let up = sub(u, &scale3(d, ud));
    let wp = sub(w, &scale3(d, wd));
    let den = dot(&up, &up);
    if den.is_nan() || den <= 1e-10 {
        return None;
    }
    let s = -dot(&wp, &up) / den;
    if !(s.is_finite() && s > 1e-4 && s < 1e4) {
        return None;
    }
    let depth = wd + s * ud;
    (depth > 1e-6).then_some(s)
}

struct BridgeObs {
    obs_a_in_b: Vec<(usize, usize, usize, V3, f64)>,
    obs_b_in_a: Vec<(usize, usize, usize, V3, f64)>,
}

fn eval_sim3(sim: &Sim3, main: &Recon, other: &Recon, bridge: &BridgeObs) -> (f64, usize) {
    let thr = main.thr_px;
    let thr2 = thr * thr;
    let mut score = 0.0;
    let mut tracks: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for &(v_b, kp_b, ti, x_a, w) in &bridge.obs_a_in_b {
        let (r_a, t_a) = sim.pose(&other.views[v_b].r, &other.views[v_b].t);
        let lens = &other.lenses[other.views[v_b].lens];
        let asp = other.lens_aspects[other.views[v_b].lens];
        let e = match ba::project_px_aspect(&r_a, &t_a, lens, asp, &x_a) {
            Some(q) => (q[0] - other.views[v_b].px[kp_b][0]).hypot(q[1] - other.views[v_b].px[kp_b][1]),
            None => f64::INFINITY,
        };
        if e < thr {
            score += w * e * e;
            tracks.insert(ti);
        } else {
            score += w * thr2;
        }
    }
    for &(v_a, kp_a, ti, x_b, w) in &bridge.obs_b_in_a {
        let x_a = sim.point(&x_b);
        let e = main.err_px(v_a, kp_a, &x_a);
        if e < thr {
            score += w * e * e;
            tracks.insert(ti);
        } else {
            score += w * thr2;
        }
    }
    (score, tracks.len())
}

fn refine_sim3(sim: &mut Sim3, main: &Recon, other: &Recon, bridge: &BridgeObs, huber_px: f64, iters: usize) {
    let perturb = |base: &Sim3, d: &[f64; 7]| -> Sim3 {
        let s = base.s * d[0].exp();
        let r = mul3(&rodrigues(&[d[1], d[2], d[3]]), &base.r);
        let t = [base.t[0] + d[4], base.t[1] + d[5], base.t[2] + d[6]];
        Sim3 { s, r, t }
    };
    let residuals = |cur: &Sim3| -> Vec<(f64, f64, f64)> {
        let mut out = Vec::with_capacity(bridge.obs_a_in_b.len() + bridge.obs_b_in_a.len());
        for &(v_b, kp_b, _, x_a, w) in &bridge.obs_a_in_b {
            let (r_a, t_a) = cur.pose(&other.views[v_b].r, &other.views[v_b].t);
            let lens = &other.lenses[other.views[v_b].lens];
            let asp = other.lens_aspects[other.views[v_b].lens];
            match ba::project_px_aspect(&r_a, &t_a, lens, asp, &x_a) {
                Some(q) => {
                    out.push((q[0] - other.views[v_b].px[kp_b][0], q[1] - other.views[v_b].px[kp_b][1], w))
                }
                None => out.push((1e3 * huber_px, 1e3 * huber_px, w)),
            }
        }
        for &(v_a, kp_a, _, x_b, w) in &bridge.obs_b_in_a {
            let x_a = cur.point(&x_b);
            let v = &main.views[v_a];
            match ba::project_px_aspect(&v.r, &v.t, &main.lenses[v.lens], main.lens_aspects[v.lens], &x_a) {
                Some(q) => out.push((q[0] - v.px[kp_a][0], q[1] - v.px[kp_a][1], w)),
                None => out.push((1e3 * huber_px, 1e3 * huber_px, w)),
            }
        }
        out
    };
    let cost_of = |cur: &Sim3| -> f64 {
        residuals(cur)
            .into_iter()
            .map(|(rx, ry, pw)| {
                let e = rx.hypot(ry);
                pw * if e <= huber_px { e * e } else { 2.0 * huber_px * e - huber_px * huber_px }
            })
            .sum()
    };
    let mut cur_cost = cost_of(sim);
    let mut lambda = 1e-3;
    let eps = 1e-6;
    for iter in 0..iters {
        let r0 = residuals(sim);
        let gate = if iter < iters / 2 { 8.0 * main.thr_px } else { 4.0 * main.thr_px };
        let mut cols = vec![vec![(0.0, 0.0); r0.len()]; 7];
        for p in 0..7 {
            let mut d = [0.0; 7];
            d[p] = eps;
            let rp = residuals(&perturb(sim, &d));
            for i in 0..r0.len() {
                cols[p][i] = ((rp[i].0 - r0[i].0) / eps, (rp[i].1 - r0[i].1) / eps);
            }
        }
        let mut h = vec![vec![0.0; 7]; 7];
        let mut g = [0.0; 7];
        for i in 0..r0.len() {
            let (rx, ry, pw) = r0[i];
            let e = rx.hypot(ry);
            if e > gate {
                continue;
            }
            let w = pw * if e <= huber_px { 1.0 } else { huber_px / e };
            for a in 0..7 {
                let (jax, jay) = cols[a][i];
                g[a] += w * (jax * rx + jay * ry);
                for b in a..7 {
                    let (jbx, jby) = cols[b][i];
                    let val = w * (jax * jbx + jay * jby);
                    h[a][b] += val;
                    if a != b {
                        h[b][a] += val;
                    }
                }
            }
        }
        let mut accepted = false;
        for _ in 0..6 {
            let mut hd = h.clone();
            for a in 0..7 {
                hd[a][a] += lambda * h[a][a].max(1e-6);
            }
            let ng: Vec<f64> = g.iter().map(|v| -v).collect();
            let Some(step) = solve_small(&hd, &ng) else {
                lambda *= 10.0;
                continue;
            };
            if step.iter().any(|x| !x.is_finite()) || step[0].abs() > 2.0 {
                lambda *= 10.0;
                continue;
            }
            let d = [step[0], step[1], step[2], step[3], step[4], step[5], step[6]];
            let cand = perturb(sim, &d);
            if !(cand.s.is_finite() && cand.s > 1e-4 && cand.s < 1e4) {
                lambda *= 10.0;
                continue;
            }
            let c = cost_of(&cand);
            if c < cur_cost {
                let rel = (cur_cost - c) / cur_cost.max(1e-300);
                *sim = cand;
                cur_cost = c;
                lambda = (lambda * 0.3).max(1e-9);
                accepted = rel > 1e-9;
                break;
            }
            lambda *= 10.0;
        }
        if !accepted {
            break;
        }
    }
}

fn guided_bridge_obs(
    sim: &Sim3,
    main: &Recon,
    other: &Recon,
    features: &[FeatureSet],
    rad_px: f64,
    min_cos: f32,
) -> BridgeObs {
    let mut by_frame = vec![&[][..]; main.views.len()];
    for fs in features {
        if let Some(slot) = by_frame.get_mut(fs.frame_idx) {
            *slot = fs.keypoints.as_slice();
        }
    }
    let bnd = closest_temporal_boundary(main, other);
    let mut main_views: Vec<usize> =
        (0..main.views.len()).filter(|&v| main.views[v].reg && !other.views[v].reg).collect();
    let mut other_views: Vec<usize> =
        (0..other.views.len()).filter(|&v| other.views[v].reg && !main.views[v].reg).collect();
    let other_pts: Vec<V3> = other
        .tracks
        .iter()
        .filter(|t| t.has && t.angle >= other.min_angle)
        .step_by((other.tracks.len() / 400).max(1))
        .map(|t| sim.point(&t.xyz))
        .collect();
    let main_pts: Vec<V3> = main
        .tracks
        .iter()
        .filter(|t| t.has && t.angle >= main.min_angle)
        .step_by((main.tracks.len() / 400).max(1))
        .map(|t| t.xyz)
        .collect();
    let covis_score = |r: &M3, t: &V3, l: &[f64; 7], asp: f64, dim: (f64, f64), pts: &[V3]| -> usize {
        pts.iter()
            .filter(|x| {
                ba::project_px_aspect(r, t, l, asp, x)
                    .is_some_and(|q| q[0] >= 0.0 && q[0] < dim.0 && q[1] >= 0.0 && q[1] < dim.1)
            })
            .count()
    };
    let mut main_ranked: Vec<(usize, usize)> = main_views
        .iter()
        .map(|&v| {
            let vw = &main.views[v];
            let s = covis_score(
                &vw.r,
                &vw.t,
                &main.lenses[vw.lens],
                main.lens_aspects[vw.lens],
                main.lens_dims[vw.lens],
                &other_pts,
            );
            (v, s)
        })
        .collect();
    main_ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut other_ranked: Vec<(usize, usize)> = other_views
        .iter()
        .map(|&v| {
            let vw = &other.views[v];
            let (ra, ta) = sim.pose(&vw.r, &vw.t);
            let s = covis_score(
                &ra,
                &ta,
                &other.lenses[vw.lens],
                other.lens_aspects[vw.lens],
                other.lens_dims[vw.lens],
                &main_pts,
            );
            (v, s)
        })
        .collect();
    other_ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    main_views = main_ranked.into_iter().take(6).map(|x| x.0).collect();
    other_views = other_ranked.into_iter().take(6).map(|x| x.0).collect();
    if let Some((u0, v0, _)) = bnd {
        if !main_views.contains(&u0) && main.views[u0].reg && !other.views[u0].reg {
            main_views.push(u0);
        }
        if !other_views.contains(&v0) && other.views[v0].reg && !main.views[v0].reg {
            other_views.push(v0);
        }
    }
    let rad2 = rad_px * rad_px;
    let cell_sz = rad_px.max(4.0);
    let ang_tol = 30f32.to_radians();
    let wrap_diff = |a: f32, b: f32| -> f32 {
        let mut d = a - b;
        while d > std::f32::consts::PI {
            d -= 2.0 * std::f32::consts::PI;
        }
        while d < -std::f32::consts::PI {
            d += 2.0 * std::f32::consts::PI;
        }
        d.abs()
    };
    let match_side = |src: &Recon,
                      dst: &Recon,
                      dst_views: &[usize],
                      xform: &dyn Fn(&V3) -> V3,
                      pose_fn: &dyn Fn(usize) -> (M3, V3, [f64; 7], f64)|
     -> Vec<(usize, usize, usize, V3, f64)> {
        let mut out = vec![];
        for &vd in dst_views {
            let kps_d = by_frame[vd];
            if kps_d.is_empty() {
                continue;
            }
            let (rd, td, ld, ad) = pose_fn(vd);
            let (w_img, h_img) = dst.lens_dims[dst.views[vd].lens];
            let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (k, kp) in kps_d.iter().enumerate() {
                grid.entry(((kp.x as f64 / cell_sz).floor() as i32, (kp.y as f64 / cell_sz).floor() as i32))
                    .or_default()
                    .push(k);
            }
            let mut cands: Vec<(f32, usize, usize, V3, f64)> = vec![];
            for (ti, t) in src.tracks.iter().enumerate() {
                if !t.has || t.angle < src.min_angle {
                    continue;
                }
                let xw = xform(&t.xyz);
                let Some(q) = ba::project_px_aspect(&rd, &td, &ld, ad, &xw) else { continue };
                if !(q[0] >= 0.0 && q[0] < w_img && q[1] >= 0.0 && q[1] < h_img) {
                    continue;
                }
                let (gx, gy) = ((q[0] / cell_sz).floor() as i32, (q[1] / cell_sz).floor() as i32);
                let mut best: Option<(f32, f32, usize)> = None;
                for yy in gy - 1..=gy + 1 {
                    for xx in gx - 1..=gx + 1 {
                        let Some(keys) = grid.get(&(xx, yy)) else { continue };
                        for &kd in keys {
                            let dx = kps_d[kd].x as f64 - q[0];
                            let dy = kps_d[kd].y as f64 - q[1];
                            if dx * dx + dy * dy > rad2 {
                                continue;
                            }
                            let mut c_max = -2.0f32;
                            for (&(fs_v, fs_k), &act) in t.obs.iter().zip(&t.active) {
                                if !act {
                                    continue;
                                }
                                let ks = &by_frame[fs_v as usize][fs_k as usize];
                                if wrap_diff(ks.angle, kps_d[kd].angle) > ang_tol {
                                    continue;
                                }
                                let dot = crate::features::dot128(&ks.descriptor, &kps_d[kd].descriptor);
                                if dot > c_max {
                                    c_max = dot;
                                }
                            }
                            if c_max >= min_cos {
                                match best {
                                    None => best = Some((c_max, -2.0, kd)),
                                    Some((b1, b2, bk)) => {
                                        if c_max > b1 {
                                            best = Some((c_max, b1, kd));
                                        } else if c_max > b2 {
                                            best = Some((b1, c_max, bk));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some((b1, b2, kd)) = best {
                    let d1 = (2.0 - 2.0 * b1).max(0.0);
                    let d2 = (2.0 - 2.0 * b2).max(1e-6);
                    if b2 < 0.0 || d1 < 0.85 * 0.85 * d2 || b1 >= 0.92 {
                        let aw = (t.angle / 3.0f64.to_radians()).clamp(0.15, 1.0);
                        cands.push((b1, kd, ti, t.xyz, aw * aw));
                    }
                }
            }
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
            let mut used = vec![false; kps_d.len()];
            for (_, kd, ti, xyz, w) in cands {
                if !used[kd] {
                    used[kd] = true;
                    out.push((vd, kd, ti, xyz, w));
                }
            }
        }
        out
    };
    let obs_a_in_b = match_side(main, other, &other_views, &|x| *x, &|vb| {
        let (ra, ta) = sim.pose(&other.views[vb].r, &other.views[vb].t);
        let lidx = other.views[vb].lens;
        (ra, ta, other.lenses[lidx], other.lens_aspects[lidx])
    });
    let obs_b_in_a = match_side(other, main, &main_views, &|x| sim.point(x), &|va| {
        let lidx = main.views[va].lens;
        (main.views[va].r, main.views[va].t, main.lenses[lidx], main.lens_aspects[lidx])
    });
    BridgeObs { obs_a_in_b, obs_b_in_a }
}

pub(super) fn try_merge_component(
    main: &Recon,
    other: &Recon,
    features: &[FeatureSet],
    matches: &[MatchPair],
    lens_free: bool,
    log: &mut Vec<String>,
) -> Option<(Recon, usize, f64)> {
    let mut pairs_3d: Vec<(V3, V3)> = vec![];
    let mut obs_a_in_b = vec![];
    let mut obs_b_in_a = vec![];
    for ti in 0..main.tracks.len() {
        let ta = &main.tracks[ti];
        let tb = &other.tracks[ti];
        let both = ta.has && tb.has;
        if both {
            pairs_3d.push((tb.xyz, ta.xyz));
        }
        if ta.has {
            let aw = (main.track_angle(ti) / 3.0f64.to_radians()).clamp(0.15, 1.0);
            let w = aw * aw * if both { 2.0 } else { 1.0 };
            let from_main_only =
                ta.obs.iter().zip(&ta.active).any(|(o, &a)| a && !other.views[o.0 as usize].reg);
            for &(f, kp) in &ta.obs {
                let v = f as usize;
                if other.views[v].reg && (both || !main.views[v].reg || from_main_only) {
                    obs_a_in_b.push((v, kp as usize, ti, ta.xyz, w));
                }
            }
        }
        if tb.has {
            let aw = (other.track_angle(ti) / 3.0f64.to_radians()).clamp(0.15, 1.0);
            let w = aw * aw * if both { 2.0 } else { 1.0 };
            let from_other_only =
                tb.obs.iter().zip(&tb.active).any(|(o, &a)| a && !main.views[o.0 as usize].reg);
            for &(f, kp) in &tb.obs {
                let v = f as usize;
                if main.views[v].reg && (both || !other.views[v].reg || from_other_only) {
                    obs_b_in_a.push((v, kp as usize, ti, tb.xyz, w));
                }
            }
        }
    }
    let shared_views = (0..main.views.len()).filter(|&v| main.views[v].reg && other.views[v].reg).count();
    let base_bridge = BridgeObs { obs_a_in_b, obs_b_in_a };
    let mut cands = shared_view_sim3_candidates(main, other, &pairs_3d, &base_bridge);
    if pairs_3d.len() >= 3 {
        let mut rng = Rng::new(main.seed ^ 0x51a3 ^ (pairs_3d.len() as u64));
        let mut sample = Vec::with_capacity(3);
        let iters = (pairs_3d.len() * pairs_3d.len()).clamp(50, 600);
        for _ in 0..iters {
            sample_distinct(&mut rng, pairs_3d.len(), 3, &mut sample);
            let src = [pairs_3d[sample[0]].0, pairs_3d[sample[1]].0, pairs_3d[sample[2]].0];
            let dst = [pairs_3d[sample[0]].1, pairs_3d[sample[1]].1, pairs_3d[sample[2]].1];
            if let Some(sim) = sim3_from_3pts(&src, &dst) {
                cands.push(sim);
            }
        }
    }
    cands.extend(boundary_sim3_candidates(other, main, &base_bridge, false));
    cands.extend(boundary_sim3_candidates(main, other, &base_bridge, true));
    cands.extend(epipolar_bridge_sim3_candidates(main, other, matches, &base_bridge));
    let temp_seeds = temporal_continuation_sim3(main, other);
    let mut best_temp: Option<(Sim3, usize)> = None;
    for seed in temp_seeds {
        let gb = guided_bridge_obs(&seed, main, other, features, 24.0, 0.87);
        let tot = gb.obs_a_in_b.len() + gb.obs_b_in_a.len();
        if best_temp.as_ref().is_none_or(|b| tot > b.1) {
            best_temp = Some((seed, tot));
        }
    }
    let mut guided_cands: Vec<(Sim3, BridgeObs)> = vec![];
    if let Some((mut sim, tot)) = best_temp {
        if tot >= 12 {
            for &(rad, min_c) in &[(24.0, 0.87f32), (10.0, 0.86f32), (5.0, 0.85f32)] {
                let mut gb = guided_bridge_obs(&sim, main, other, features, rad, min_c);
                gb.obs_a_in_b.extend(base_bridge.obs_a_in_b.iter().copied());
                gb.obs_b_in_a.extend(base_bridge.obs_b_in_a.iter().copied());
                if gb.obs_a_in_b.len() + gb.obs_b_in_a.len() >= 12 {
                    refine_sim3(&mut sim, main, other, &gb, 0.5 * main.thr_px, 20);
                }
            }
            let mut gb_final = guided_bridge_obs(&sim, main, other, features, 2.0 * main.thr_px, 0.86);
            gb_final.obs_a_in_b.extend(base_bridge.obs_a_in_b.iter().copied());
            gb_final.obs_b_in_a.extend(base_bridge.obs_b_in_a.iter().copied());
            guided_cands.push((sim, gb_final));
        }
    }
    if !cands.is_empty() {
        let use_base = base_bridge.obs_a_in_b.len() + base_bridge.obs_b_in_a.len() >= 6;
        let mut chosen_geoms: Vec<Sim3> = vec![];
        if use_base {
            let mut scored_cands: Vec<(Sim3, f64, usize)> = cands
                .into_iter()
                .map(|sim| {
                    let (sc, ntr) = eval_sim3(&sim, main, other, &base_bridge);
                    (sim, sc, ntr)
                })
                .collect();
            scored_cands.sort_by(|a, b| a.1.total_cmp(&b.1).then(b.2.cmp(&a.2)));
            for (sim, _, _) in scored_cands {
                if chosen_geoms.len() >= 2 {
                    break;
                }
                if chosen_geoms.iter().all(|g| {
                    rot_angle_between(&g.r, &sim.r) > 5.0_f64.to_radians()
                        || (g.s / sim.s).max(sim.s / g.s) > 1.25
                }) {
                    chosen_geoms.push(sim);
                }
            }
        } else {
            let mut dedup_cands: Vec<Sim3> = vec![];
            for sim in cands {
                if dedup_cands.len() >= 8 {
                    break;
                }
                if dedup_cands.iter().all(|g| {
                    rot_angle_between(&g.r, &sim.r) > 4.0_f64.to_radians()
                        || (g.s / sim.s).max(sim.s / g.s) > 1.2
                }) {
                    dedup_cands.push(sim);
                }
            }
            let mut scored_guided: Vec<(Sim3, usize)> = dedup_cands
                .into_iter()
                .map(|sim| {
                    let gb = guided_bridge_obs(&sim, main, other, features, 18.0, 0.86);
                    let tot = gb.obs_a_in_b.len() + gb.obs_b_in_a.len();
                    (sim, tot)
                })
                .filter(|&(_, tot)| tot >= 12)
                .collect();
            scored_guided.sort_by_key(|b| std::cmp::Reverse(b.1));
            for (sim, _) in scored_guided.into_iter().take(2) {
                chosen_geoms.push(sim);
            }
        }
        for mut sim in chosen_geoms {
            if use_base {
                refine_sim3(&mut sim, main, other, &base_bridge, 0.5 * main.thr_px, 25);
            }
            for &(rad, min_c) in &[(14.0, 0.86f32), (6.0, 0.85f32)] {
                let mut gb_step = guided_bridge_obs(&sim, main, other, features, rad, min_c);
                gb_step.obs_a_in_b.extend(base_bridge.obs_a_in_b.iter().copied());
                gb_step.obs_b_in_a.extend(base_bridge.obs_b_in_a.iter().copied());
                if gb_step.obs_a_in_b.len() + gb_step.obs_b_in_a.len() >= 12 {
                    refine_sim3(&mut sim, main, other, &gb_step, 0.5 * main.thr_px, 20);
                }
            }
            let mut gb = guided_bridge_obs(&sim, main, other, features, 2.0 * main.thr_px, 0.86);
            gb.obs_a_in_b.extend(base_bridge.obs_a_in_b.iter().copied());
            gb.obs_b_in_a.extend(base_bridge.obs_b_in_a.iter().copied());
            guided_cands.push((sim, gb));
        }
    }
    if guided_cands.is_empty() {
        log.push(format!(
            "merge skip: no hypotheses ({}+{} obs, {shared_views} shared)",
            base_bridge.obs_a_in_b.len(),
            base_bridge.obs_b_in_a.len()
        ));
        return None;
    }
    let mut best_merged: Option<(Recon, usize, f64)> = None;
    for (sim, bridge) in guided_cands {
        let (_, pre_tracks) = eval_sim3(&sim, main, other, &bridge);
        if pre_tracks < 12 || !(sim.s.is_finite() && sim.s > 1e-4 && sim.s < 1e4) {
            log.push(format!("merge cand reject pre-BA: {pre_tracks} tracks, scale {:.3}", sim.s));
            continue;
        }
        if let (Some(sp_m), Some(sp_o)) = (median_recon_speed(main), median_recon_speed(other)) {
            let ratio = (sim.s * sp_o) / sp_m;
            if !(0.15..=6.5).contains(&ratio) {
                log.push(format!("merge cand reject speed ratio {ratio:.2} (scale {:.3})", sim.s));
                continue;
            }
        }
        let mut merged = main.clone();
        merged.adopt_lenses(other);
        let mut main_mask = vec![false; merged.views.len()];
        for (v, in_main) in main_mask[..merged.views.len()].iter_mut().enumerate() {
            *in_main = merged.views[v].reg;
        }
        for &v in &other.order {
            if merged.views[v].reg {
                continue;
            }
            let (r_a, t_a) = sim.pose(&other.views[v].r, &other.views[v].t);
            merged.views[v].r = r_a;
            merged.views[v].t = t_a;
            merged.views[v].reg = true;
            merged.views[v].fail_count = 0;
            merged.order.push(v);
        }
        let (cont_pre, cont_msg) = inter_take_continuity_ok(&merged, &main_mask);
        if !cont_pre && pre_tracks < 45 {
            log.push(format!(
                "merge cand reject pre-BA continuity: {cont_msg} (pre={pre_tracks}, scale {:.3})",
                sim.s
            ));
            continue;
        }
        let init_gate = 1.5 * merged.thr_px;
        for ti in 0..merged.tracks.len() {
            let tb = &other.tracks[ti];
            if !merged.tracks[ti].has && tb.has {
                let x = sim.point(&tb.xyz);
                let nobs = merged.tracks[ti].obs.len();
                let mut active = vec![false; nobs];
                let mut cnt = 0usize;
                for (k, enabled) in active[..nobs].iter_mut().enumerate() {
                    let o = merged.tracks[ti].obs[k];
                    let v = o.0 as usize;
                    if merged.views[v].reg && merged.err_px(v, o.1 as usize, &x) < init_gate {
                        *enabled = true;
                        cnt += 1;
                    }
                }
                if cnt >= 2 {
                    merged.tracks[ti].xyz = x;
                    merged.tracks[ti].has = true;
                    merged.tracks[ti].active = active;
                }
            } else if merged.tracks[ti].has {
                let x = merged.tracks[ti].xyz;
                let nobs = merged.tracks[ti].obs.len();
                for k in 0..nobs {
                    let o = merged.tracks[ti].obs[k];
                    let v = o.0 as usize;
                    if merged.views[v].reg
                        && !merged.tracks[ti].active[k]
                        && merged.err_px(v, o.1 as usize, &x) < init_gate
                    {
                        merged.tracks[ti].active[k] = true;
                    }
                }
            }
        }
        let mut claimed: Vec<Vec<bool>> = merged.views.iter().map(|v| vec![false; v.px.len()]).collect();
        for t in merged.tracks.iter().filter(|t| t.has) {
            for (&(f, k), &act) in t.obs.iter().zip(&t.active) {
                if act {
                    claimed[f as usize][k as usize] = true;
                }
            }
        }
        for &(v_b, kp_b, ti, x_a, _) in &bridge.obs_a_in_b {
            if !merged.tracks[ti].has || claimed[v_b][kp_b] {
                continue;
            }
            if merged.err_px(v_b, kp_b, &x_a) < init_gate
                && !merged.tracks[ti].obs.iter().any(|o| o.0 as usize == v_b)
            {
                merged.tracks[ti].obs.push((v_b as u32, kp_b as u32));
                merged.tracks[ti].active.push(true);
                claimed[v_b][kp_b] = true;
            }
        }
        for &(v_a, kp_a, ti, _, _) in &bridge.obs_b_in_a {
            if !merged.tracks[ti].has || claimed[v_a][kp_a] {
                continue;
            }
            let x = merged.tracks[ti].xyz;
            if merged.err_px(v_a, kp_a, &x) < init_gate
                && !merged.tracks[ti].obs.iter().any(|o| o.0 as usize == v_a)
            {
                merged.tracks[ti].obs.push((v_a as u32, kp_a as u32));
                merged.tracks[ti].active.push(true);
                claimed[v_a][kp_a] = true;
            }
        }
        merged.retriangulate();
        merged.run_ba(true, None, lens_free, 20);
        merged.filter();
        merged.complete_tracks(features);
        merged.run_ba(true, None, lens_free, 25);
        merged.filter();
        let err_a = main.mean_error();
        let err_b = other.mean_error();
        let err_m = merged.mean_error();
        let max_err = (1.35 * err_a.max(err_b) + 0.35).min(1.4);
        if !err_m.is_finite() || err_m > max_err {
            log.push(format!("merge reject post-BA reproj {err_m:.3} > {max_err:.3}"));
            continue;
        }
        let jump = merged.max_take_jump_ratio();
        if jump > 4.0 {
            log.push(format!("merge reject post-BA jump ratio {jump:.2}"));
            continue;
        }
        let bridge_tracks = merged
            .tracks
            .iter()
            .filter(|t| {
                t.has
                    && t.obs.iter().zip(&t.active).any(|(o, &a)| a && main_mask[o.0 as usize])
                    && t.obs.iter().zip(&t.active).any(|(o, &a)| a && !main_mask[o.0 as usize])
            })
            .count();
        let (cont_post, post_msg) = inter_take_continuity_ok(&merged, &main_mask);
        if !cont_post && !(bridge_tracks >= 55 && err_m < 0.8) {
            log.push(format!("merge reject post-BA continuity: {post_msg} (reproj={err_m:.3})"));
            continue;
        }
        if bridge_tracks < 20 {
            log.push(format!("merge reject post-BA bridge tracks {bridge_tracks} < 20 (pre={pre_tracks}, reproj={err_m:.3}, {post_msg})"));
            continue;
        }
        if best_merged.as_ref().is_none_or(|b| bridge_tracks > b.1) {
            best_merged = Some((merged, bridge_tracks, sim.s));
        }
    }
    best_merged
}
