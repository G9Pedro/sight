//! Propose component alignments from shared views, temporal boundaries and epipolar matches.

use super::super::rotations::rot_angle_between;
use super::super::two_view::{pose_from_essential, ransac_epipolar, sample_distinct};
use super::super::{scale3, Recon, M3, NONE, V2, V3};
use super::{eval_sim3, scale_from_ray, BridgeObs, Sim3};
use crate::auto_types::{camera_center_from_w2c, MatchPair};
use crate::geom::{dot, mul3, mv3, norm, sub, tr3, unit, Rng};
use crate::linalg::solve_small;

pub(super) fn boundary_sim3_candidates(
    src: &Recon,
    dst: &Recon,
    bridge: &BridgeObs,
    invert: bool,
) -> Vec<Sim3> {
    let mut counts: Vec<(usize, usize)> = (0..src.views.len())
        .filter(|&v| src.views[v].reg && !dst.views[v].reg)
        .map(|v| (v, src.views[v].track.iter().filter(|&&t| t != NONE && dst.tracks[t as usize].has).count()))
        .filter(|&(_, c)| c >= 6)
        .collect();
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut out = vec![];
    for &(v, _) in counts.iter().take(4) {
        let Some((r_va, t_va, _, _)) = dst.resect_pose_only(v, 6) else { continue };
        let c_va = camera_center_from_w2c(&r_va, &t_va);
        let r_vb = src.views[v].r;
        let c_vb = src.center(v);
        let r_ba = mul3(&tr3(&r_va), &r_vb);
        let mut scales = vec![];
        for (ti, t) in src.tracks.iter().enumerate() {
            if t.has && dst.tracks[ti].has {
                let da = norm(&sub(&dst.tracks[ti].xyz, &c_va));
                let db = norm(&sub(&t.xyz, &c_vb));
                if db > 1e-6 && da > 1e-6 {
                    scales.push(da / db);
                }
            }
        }
        for (v_dst, kp_dst, _, x_src, _) in if invert { &bridge.obs_a_in_b } else { &bridge.obs_b_in_a } {
            let u = mv3(&r_ba, &sub(x_src, &c_vb));
            let c_a = dst.center(*v_dst);
            let n = dst.views[*v_dst].norm[*kp_dst];
            let d = mv3(&tr3(&dst.views[*v_dst].r), &unit(&[n[0], n[1], 1.0]));
            let w = sub(&c_va, &c_a);
            if let Some(s) = scale_from_ray(&w, &u, &d) {
                scales.push(s);
            }
        }
        for (v_src, kp_src, _, x_dst, _) in if invert { &bridge.obs_b_in_a } else { &bridge.obs_a_in_b } {
            if *v_src == v {
                continue;
            }
            let b_vec = mv3(&r_ba, &sub(&src.center(*v_src), &c_vb));
            let n = src.views[*v_src].norm[*kp_src];
            let d = mv3(&r_ba, &mv3(&tr3(&src.views[*v_src].r), &unit(&[n[0], n[1], 1.0])));
            let w = sub(x_dst, &c_va);
            if let Some(s) = scale_from_ray(&w, &scale3(&b_vec, -1.0), &d) {
                scales.push(s);
            }
        }
        if scales.is_empty() {
            continue;
        }
        scales.sort_by(|a, b| a.total_cmp(b));
        let k = scales.len();
        let step = (k / 24).max(1);
        for idx in (0..k).step_by(step) {
            let s = scales[idx];
            let t = sub(&c_va, &scale3(&mv3(&r_ba, &c_vb), s));
            let sim = Sim3 { s, r: r_ba, t };
            out.push(if invert { sim.inverse() } else { sim });
        }
    }
    out
}

pub(super) fn median_recon_speed(rc: &Recon) -> Option<f64> {
    let ntakes = rc.take_id.iter().copied().max().map_or(0, |m| m + 1);
    let mut speeds = vec![];
    for tid in 0..ntakes {
        let (sp, _, cnt) = rc.take_step_stats(tid);
        if cnt >= 2 && sp > 1e-9 {
            speeds.push(sp);
        }
    }
    if speeds.is_empty() {
        return None;
    }
    speeds.sort_by(|a, b| a.total_cmp(b));
    Some(speeds[speeds.len() / 2])
}

pub(super) fn shared_view_sim3_candidates(
    main: &Recon,
    other: &Recon,
    pairs_3d: &[(V3, V3)],
    bridge: &BridgeObs,
) -> Vec<Sim3> {
    let shared: Vec<usize> =
        (0..main.views.len()).filter(|&v| main.views[v].reg && other.views[v].reg).collect();
    let mut out = vec![];
    for &v in &shared {
        let r_va = main.views[v].r;
        let c_va = main.center(v);
        let r_vb = other.views[v].r;
        let c_vb = other.center(v);
        let r_ba = mul3(&tr3(&r_va), &r_vb);
        let mut scales = vec![];
        for &u in &shared {
            if u != v {
                let da = norm(&sub(&main.center(u), &c_va));
                let db = norm(&sub(&other.center(u), &c_vb));
                if da > 1e-6 && db > 1e-6 {
                    scales.push(da / db);
                }
            }
        }
        for &(xb, xa) in pairs_3d {
            let da = norm(&sub(&xa, &c_va));
            let db = norm(&sub(&xb, &c_vb));
            if da > 1e-6 && db > 1e-6 {
                scales.push(da / db);
            }
        }
        for &(v_a, kp_a, _, x_b, _) in &bridge.obs_b_in_a {
            if v_a == v {
                continue;
            }
            let u = mv3(&r_ba, &sub(&x_b, &c_vb));
            let c_a = main.center(v_a);
            let n = main.views[v_a].norm[kp_a];
            let d = mv3(&tr3(&main.views[v_a].r), &unit(&[n[0], n[1], 1.0]));
            let w = sub(&c_va, &c_a);
            if let Some(s) = scale_from_ray(&w, &u, &d) {
                scales.push(s);
            }
        }
        for &(v_b, kp_b, _, x_a, _) in &bridge.obs_a_in_b {
            if v_b == v {
                continue;
            }
            let b_vec = mv3(&r_ba, &sub(&other.center(v_b), &c_vb));
            let n = other.views[v_b].norm[kp_b];
            let d = mv3(&r_ba, &mv3(&tr3(&other.views[v_b].r), &unit(&[n[0], n[1], 1.0])));
            let w = sub(&x_a, &c_va);
            if let Some(s) = scale_from_ray(&w, &scale3(&b_vec, -1.0), &d) {
                scales.push(s);
            }
        }
        if let (Some(sp_m), Some(sp_o)) = (median_recon_speed(main), median_recon_speed(other)) {
            let s0 = sp_m / sp_o;
            if s0.is_finite() && s0 > 1e-4 && s0 < 1e4 {
                scales.push(s0);
            }
        }
        if scales.is_empty() {
            continue;
        }
        scales.sort_by(|a, b| a.total_cmp(b));
        let k = scales.len();
        let step = (k / 32).max(1);
        for idx in (0..k).step_by(step) {
            let s = scales[idx];
            let t = sub(&c_va, &scale3(&mv3(&r_ba, &c_vb), s));
            out.push(Sim3 { s, r: r_ba, t });
        }
    }
    out
}

fn take_boundary_vel(rc: &Recon, v: usize) -> Option<(V3, f64, f64)> {
    let vs = rc.take_registered(rc.take_id[v]);
    if vs.len() < 2 {
        return None;
    }
    let pos = vs.iter().position(|&x| x == v)?;
    let (a, b) = if pos == 0 {
        (vs[0], vs[1])
    } else if pos + 1 == vs.len() {
        (vs[pos - 1], vs[pos])
    } else {
        (vs[pos - 1], vs[pos + 1])
    };
    let dt = (rc.time_key[b] - rc.time_key[a]).abs();
    if dt <= 1e-6 {
        return None;
    }
    let sign = if rc.time_key[b] >= rc.time_key[a] { 1.0 } else { -1.0 };
    let vel = scale3(&sub(&rc.center(b), &rc.center(a)), sign / dt);
    let mut dts = vec![];
    let mut min_cos = 1.0f64;
    let vecs: Vec<V3> = vs.windows(2).map(|w| sub(&rc.center(w[1]), &rc.center(w[0]))).collect();
    for w in vs.windows(2) {
        dts.push((rc.time_key[w[1]] - rc.time_key[w[0]]).abs());
    }
    for w in vecs.windows(2) {
        let na = norm(&w[0]);
        let nb = norm(&w[1]);
        if na > 1e-9 && nb > 1e-9 {
            min_cos = min_cos.min(dot(&w[0], &w[1]) / (na * nb));
        }
    }
    dts.sort_by(|a, b| a.total_cmp(b));
    let med_dt = dts[dts.len() / 2].max(1e-3);
    Some((vel, med_dt, min_cos))
}

pub(super) fn closest_temporal_boundary(main: &Recon, other: &Recon) -> Option<(usize, usize, f64)> {
    let mut best: Option<(usize, usize, f64)> = None;
    for u in 0..main.views.len() {
        if !main.views[u].reg || !main.has_time[u] {
            continue;
        }
        for v in 0..other.views.len() {
            if !other.views[v].reg || !other.has_time[v] || main.views[v].reg {
                continue;
            }
            let dt = (other.time_key[v] - main.time_key[u]).abs();
            if dt > 1e-6 && best.is_none_or(|b| dt < b.2) {
                best = Some((u, v, dt));
            }
        }
    }
    best
}

pub(super) fn inter_take_continuity_ok(rc: &Recon, main_mask: &[bool]) -> (bool, String) {
    let mut best: Option<(usize, usize, f64)> = None;
    for u in 0..rc.views.len() {
        if !rc.views[u].reg || !main_mask[u] || !rc.has_time[u] {
            continue;
        }
        for (v, &in_main) in main_mask[..rc.views.len()].iter().enumerate() {
            if !rc.views[v].reg || in_main || !rc.has_time[v] {
                continue;
            }
            let dt = (rc.time_key[v] - rc.time_key[u]).abs();
            if dt > 1e-6 && best.is_none_or(|b| dt < b.2) {
                best = Some((u, v, dt));
            }
        }
    }
    let Some((u, v, dt)) = best else { return (true, String::new()) };
    let (sp_u, ang_u, nu) = rc.take_step_stats(rc.take_id[u]);
    let (sp_v, ang_v, nv) = rc.take_step_stats(rc.take_id[v]);
    if nu < 2 || nv < 2 || sp_u <= 1e-9 || sp_v <= 1e-9 {
        return (true, String::new());
    }
    let Some((vel_u, dt_u, cos_u)) = take_boundary_vel(rc, u) else { return (true, String::new()) };
    let Some((vel_v, dt_v, cos_v)) = take_boundary_vel(rc, v) else { return (true, String::new()) };
    let med_dt = 0.5 * (dt_u + dt_v);
    if dt > 12.0 * med_dt {
        return (true, String::new());
    }
    let rot = rot_angle_between(&rc.views[u].r, &rc.views[v].r);
    let max_rot = (12f64.to_radians()).max(6.0 * ang_u.max(ang_v) * dt);
    if rot > max_rot {
        return (
            false,
            format!("inter-take rot {:.1}deg > {:.1}deg", rot.to_degrees(), max_rot.to_degrees()),
        );
    }
    let gap = sub(&rc.center(v), &rc.center(u));
    let sp_gap = norm(&gap) / dt;
    if sp_gap < 0.25 * sp_u.min(sp_v) || sp_gap > 3.5 * sp_u.max(sp_v) {
        return (
            false,
            format!("inter-take speed {:.3} vs [{:.3}, {:.3}]", sp_gap, sp_u.min(sp_v), sp_u.max(sp_v)),
        );
    }
    if cos_u >= 0.85 && cos_v >= 0.85 {
        let sign = if rc.time_key[v] >= rc.time_key[u] { 1.0 } else { -1.0 };
        let pred_dir = unit(&scale3(&vel_u, sign));
        let act_dir = unit(&gap);
        let dir_cos = dot(&act_dir, &pred_dir);
        let vel_cos = dot(&unit(&vel_u), &unit(&vel_v));
        if dir_cos < 0.3 || vel_cos < 0.5 {
            return (false, format!("inter-take dir_cos={dir_cos:.2} vel_cos={vel_cos:.2}"));
        }
    }
    (true, format!("rot={:.2}deg sp_gap={:.3}", rot.to_degrees(), sp_gap))
}

pub(super) fn temporal_continuation_sim3(main: &Recon, other: &Recon) -> Vec<Sim3> {
    let Some((u, v, dt)) = closest_temporal_boundary(main, other) else { return vec![] };
    let Some((vel_m, dt_m, _)) = take_boundary_vel(main, u) else { return vec![] };
    let Some((vel_o, dt_o, _)) = take_boundary_vel(other, v) else { return vec![] };
    let med_dt = 0.5 * (dt_m + dt_o);
    if dt > 12.0 * med_dt {
        return vec![];
    }
    let sp_m = norm(&vel_m);
    let sp_o = norm(&vel_o);
    if sp_m <= 1e-9 || sp_o <= 1e-9 {
        return vec![];
    }
    let r_ba = mul3(&tr3(&main.views[u].r), &other.views[v].r);
    let c_u = main.center(u);
    let c_v_o = other.center(v);
    let dt_signed = other.time_key[v] - main.time_key[u];
    let s0 = sp_m / sp_o;
    let mut out = vec![];
    for &sk in &[0.65, 0.8, 0.95, 1.1, 1.3] {
        let s = s0 * sk;
        for &dk in &[0.65, 0.85, 1.0, 1.15] {
            let c_v_pred = [
                c_u[0] + dk * dt_signed * vel_m[0],
                c_u[1] + dk * dt_signed * vel_m[1],
                c_u[2] + dk * dt_signed * vel_m[2],
            ];
            let t = sub(&c_v_pred, &scale3(&mv3(&r_ba, &c_v_o), s));
            out.push(Sim3 { s, r: r_ba, t });
        }
    }
    out
}

pub(super) fn epipolar_bridge_sim3_candidates(
    main: &Recon,
    other: &Recon,
    matches: &[MatchPair],
    bridge: &BridgeObs,
) -> Vec<Sim3> {
    let mut pairs: Vec<(usize, usize, &MatchPair, bool)> = vec![];
    for m in matches {
        if m.correspondences.len() < 15 {
            continue;
        }
        let a_in_m = main.views[m.i].reg && !other.views[m.i].reg;
        let b_in_o = other.views[m.j].reg && !main.views[m.j].reg;
        let b_in_m = main.views[m.j].reg && !other.views[m.j].reg;
        let a_in_o = other.views[m.i].reg && !main.views[m.i].reg;
        if a_in_m && b_in_o {
            pairs.push((m.i, m.j, m, false));
        } else if b_in_m && a_in_o {
            pairs.push((m.j, m.i, m, true));
        }
    }
    pairs.sort_by_key(|b| std::cmp::Reverse(b.2.correspondences.len()));
    pairs.truncate(10);
    if pairs.is_empty() || bridge.obs_a_in_b.len() + bridge.obs_b_in_a.len() < 4 {
        return vec![];
    }

    let mut eqs: Vec<([f64; 4], f64, [f64; 4], f64)> = Vec::new();
    let mut rots: Vec<M3> = Vec::new();
    for (va, vb, m, flip) in pairs {
        let p1: Vec<V2> = m
            .correspondences
            .iter()
            .map(|c| {
                let ka = if flip { c[1] as usize } else { c[0] as usize };
                main.views[va].norm[ka]
            })
            .collect();
        let p2: Vec<V2> = m
            .correspondences
            .iter()
            .map(|c| {
                let kb = if flip { c[0] as usize } else { c[1] as usize };
                other.views[vb].norm[kb]
            })
            .collect();
        let f = 0.5 * (main.focal(va) + other.focal(vb));
        let thr = main.thr_px / f;
        let seed = main.seed ^ ((va as u64) << 24) ^ (vb as u64) ^ 0xbeef;
        let Some(rs) = ransac_epipolar(&p1, &p2, thr, seed, true, 1200) else {
            continue;
        };
        if rs.count < 15 {
            continue;
        }
        let Some((r_ab, _, _)) = pose_from_essential(&rs.model, &p1, &p2, &rs.inliers) else {
            continue;
        };
        let r_sim = mul3(&tr3(&main.views[va].r), &mul3(&tr3(&r_ab), &other.views[vb].r));
        if rots.iter().all(|r0| rot_angle_between(r0, &r_sim) > 3.0_f64.to_radians()) {
            rots.push(r_sim);
        }
    }
    let mut out = vec![];
    let mut rng = Rng::new(main.seed ^ 0x7711);
    for r_sim in rots.into_iter().take(6) {
        eqs.clear();
        let r_sim_t = tr3(&r_sim);
        for &(v_a, kp_a, _, x_b, _) in &bridge.obs_b_in_a {
            let va = &main.views[v_a];
            let n = va.norm[kp_a];
            let p = mv3(&va.r, &mv3(&r_sim, &x_b));
            let r = &va.r;
            let t = &va.t;
            let e0 = [p[0] - n[0] * p[2], r[0] - n[0] * r[6], r[1] - n[0] * r[7], r[2] - n[0] * r[8]];
            let b0 = n[0] * t[2] - t[0];
            let e1 = [p[1] - n[1] * p[2], r[3] - n[1] * r[6], r[4] - n[1] * r[7], r[5] - n[1] * r[8]];
            let b1 = n[1] * t[2] - t[1];
            eqs.push((e0, b0, e1, b1));
        }
        for &(v_b, kp_b, _, x_a, _) in &bridge.obs_a_in_b {
            let vb = &other.views[v_b];
            let n = vb.norm[kp_b];
            let ra = mul3(&vb.r, &r_sim_t);
            let q = mv3(&ra, &x_a);
            let tb = &vb.t;
            let e0 = [
                tb[0] - n[0] * tb[2],
                -(ra[0] - n[0] * ra[6]),
                -(ra[1] - n[0] * ra[7]),
                -(ra[2] - n[0] * ra[8]),
            ];
            let b0 = n[0] * q[2] - q[0];
            let e1 = [
                tb[1] - n[1] * tb[2],
                -(ra[3] - n[1] * ra[6]),
                -(ra[4] - n[1] * ra[7]),
                -(ra[5] - n[1] * ra[8]),
            ];
            let b1 = n[1] * q[2] - q[1];
            eqs.push((e0, b0, e1, b1));
        }
        let ne = eqs.len();
        if ne < 3 {
            continue;
        }
        let mut best_for_r: Option<(Sim3, f64)> = None;
        let trials = (ne * ne).clamp(24, 90);
        let mut sample = Vec::with_capacity(2);
        for _ in 0..trials {
            sample_distinct(&mut rng, ne, 2, &mut sample);
            let (e0, b0, e1, b1) = eqs[sample[0]];
            let (e2, b2, e3, b3) = eqs[sample[1]];
            let a_mat = vec![e0.to_vec(), e1.to_vec(), e2.to_vec(), e3.to_vec()];
            let rhs = vec![b0, b1, b2, b3];
            let Some(sol) = solve_small(&a_mat, &rhs) else {
                continue;
            };
            let s = sol[0];
            if !(s.is_finite() && s > 1e-4 && s < 1e4) {
                continue;
            }
            let sim = Sim3 { s, r: r_sim, t: [sol[1], sol[2], sol[3]] };
            let (sc, _) = eval_sim3(&sim, main, other, bridge);
            if best_for_r.is_none_or(|b| sc < b.1) {
                best_for_r = Some((sim, sc));
            }
        }
        if let Some((sim, _)) = best_for_r {
            out.push(sim);
        }
    }
    out
}
