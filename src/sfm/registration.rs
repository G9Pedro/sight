//! Temporal pose seeds, motion consistency checks and camera registration.

use super::pose::{p3p, refine_pose_with_weights, reproj_norm};
use super::rotations::rot_angle_between;
use super::two_view::{
    midpoint_depths, pose_from_essential, ransac_epipolar, ransac_iters, ray_angle, sample_distinct,
};
use super::{scale3, Recon, IDENTITY, M3, NONE, V2, V3};
use crate::auto_types::{camera_center_from_w2c, MatchPair};
use crate::geom::{mv3, norm, sub, tr3, unit, Rng};

impl Recon {
    pub(super) fn take_registered(&self, tid: usize) -> Vec<usize> {
        let mut vs: Vec<usize> =
            (0..self.views.len()).filter(|&v| self.views[v].reg && self.take_id[v] == tid).collect();
        vs.sort_by(|&a, &b| self.time_key[a].total_cmp(&self.time_key[b]).then(a.cmp(&b)));
        vs
    }

    pub(super) fn take_step_stats(&self, tid: usize) -> (f64, f64, usize) {
        let vs = self.take_registered(tid);
        if vs.len() < 2 {
            return (0.0, 0.0, 0);
        }
        let mut speeds = vec![];
        let mut ang_rates = vec![];
        for w in vs.windows(2) {
            let dt = (self.time_key[w[1]] - self.time_key[w[0]]).abs().max(1e-3);
            let d = norm(&sub(&self.center(w[1]), &self.center(w[0])));
            let a = rot_angle_between(&self.views[w[0]].r, &self.views[w[1]].r);
            speeds.push(d / dt);
            ang_rates.push(a / dt);
        }
        speeds.sort_by(|a, b| a.total_cmp(b));
        ang_rates.sort_by(|a, b| a.total_cmp(b));
        (speeds[speeds.len() / 2], ang_rates[ang_rates.len() / 2], speeds.len())
    }

    fn temporal_neighbors(&self, v: usize) -> (Option<usize>, Option<usize>) {
        let tid = self.take_id[v];
        let tv = self.time_key[v];
        let mut prev: Option<(f64, usize)> = None;
        let mut next: Option<(f64, usize)> = None;
        for u in 0..self.views.len() {
            if !self.views[u].reg || u == v || self.take_id[u] != tid {
                continue;
            }
            let tu = self.time_key[u];
            if tu < tv || (tu == tv && u < v) {
                let gap = (tv - tu).abs();
                if prev.is_none_or(|p| gap < p.0) {
                    prev = Some((gap, u));
                }
            } else {
                let gap = (tu - tv).abs();
                if next.is_none_or(|n| gap < n.0) {
                    next = Some((gap, u));
                }
            }
        }
        (prev.map(|x| x.1), next.map(|x| x.1))
    }

    fn neighbor_pose_seed(&self, v: usize) -> Option<(M3, V3)> {
        if !self.has_time[v] {
            return None;
        }
        let (prev, next) = self.temporal_neighbors(v);
        match (prev, next) {
            (Some(a), Some(b)) => {
                let ta = self.time_key[a];
                let tb = self.time_key[b];
                let tv = self.time_key[v];
                let alpha =
                    if (tb - ta).abs() > 1e-6 { ((tv - ta) / (tb - ta)).clamp(0.0, 1.0) } else { 0.5 };
                let ca = self.center(a);
                let cb = self.center(b);
                let c = [
                    ca[0] + alpha * (cb[0] - ca[0]),
                    ca[1] + alpha * (cb[1] - ca[1]),
                    ca[2] + alpha * (cb[2] - ca[2]),
                ];
                let r = if alpha <= 0.5 { self.views[a].r } else { self.views[b].r };
                let t = mv3(&r, &c).map(|x| -x);
                Some((r, t))
            }
            (Some(a), None) => {
                let vs = self.take_registered(self.take_id[v]);
                if vs.len() >= 2 {
                    let b = vs[vs.len() - 2];
                    let dt0 = (self.time_key[a] - self.time_key[b]).abs();
                    let dt1 = (self.time_key[v] - self.time_key[a]).abs();
                    if dt0 > 1e-6 && dt1 <= 3.0 * dt0 {
                        let k = dt1 / dt0;
                        let ca = self.center(a);
                        let cb = self.center(b);
                        let c = [
                            ca[0] + k * (ca[0] - cb[0]),
                            ca[1] + k * (ca[1] - cb[1]),
                            ca[2] + k * (ca[2] - cb[2]),
                        ];
                        let r = self.views[a].r;
                        return Some((r, mv3(&r, &c).map(|x| -x)));
                    }
                }
                Some((self.views[a].r, self.views[a].t))
            }
            (None, Some(b)) => {
                let vs = self.take_registered(self.take_id[v]);
                if vs.len() >= 2 {
                    let a = vs[1];
                    let dt0 = (self.time_key[a] - self.time_key[b]).abs();
                    let dt1 = (self.time_key[b] - self.time_key[v]).abs();
                    if dt0 > 1e-6 && dt1 <= 3.0 * dt0 {
                        let k = dt1 / dt0;
                        let ca = self.center(a);
                        let cb = self.center(b);
                        let c = [
                            cb[0] + k * (cb[0] - ca[0]),
                            cb[1] + k * (cb[1] - ca[1]),
                            cb[2] + k * (cb[2] - ca[2]),
                        ];
                        let r = self.views[b].r;
                        return Some((r, mv3(&r, &c).map(|x| -x)));
                    }
                }
                Some((self.views[b].r, self.views[b].t))
            }
            (None, None) => None,
        }
    }

    fn pose_smooth_ok(&self, v: usize, r: &M3, t: &V3) -> bool {
        if !self.has_time[v] {
            return true;
        }
        let tid = self.take_id[v];
        let (med_speed, med_ang, nsteps) = self.take_step_stats(tid);
        if nsteps < 3 || med_speed <= 1e-9 {
            return true;
        }
        let c = camera_center_from_w2c(r, t);
        let (prev, next) = self.temporal_neighbors(v);
        for nb in [prev, next].into_iter().flatten() {
            let dt = (self.time_key[v] - self.time_key[nb]).abs().max(1e-3);
            let d = norm(&sub(&c, &self.center(nb)));
            if d / dt > 4.0 * med_speed {
                return false;
            }
            let ang = rot_angle_between(r, &self.views[nb].r);
            if ang > 75f64.to_radians() && ang / dt > 6.0 * med_ang.max(10f64.to_radians()) {
                return false;
            }
        }
        true
    }

    pub(super) fn max_take_jump_ratio(&self) -> f64 {
        let ntakes = self.take_id.iter().copied().max().map_or(0, |m| m + 1);
        let mut worst = 0.0f64;
        for tid in 0..ntakes {
            let vs = self.take_registered(tid);
            if vs.len() < 3 || !self.has_time[vs[0]] {
                continue;
            }
            let mut steps = vec![];
            for w in vs.windows(2) {
                steps.push(norm(&sub(&self.center(w[1]), &self.center(w[0]))));
            }
            let mut s = steps.clone();
            s.sort_by(|a, b| a.total_cmp(b));
            let med = s[s.len() / 2];
            if med > 1e-12 {
                let mx = steps.iter().copied().fold(0.0, f64::max);
                worst = worst.max(mx / med);
            }
        }
        worst
    }

    pub(super) fn evaluate_pair(&self, m: &MatchPair) -> Option<(f64, M3, V3)> {
        let (i, j) = (m.i, m.j);
        if self.views[i].norm.is_empty() || self.views[j].norm.is_empty() {
            return None;
        }
        let p1: Vec<V2> = m.correspondences.iter().map(|c| self.views[i].norm[c[0] as usize]).collect();
        let p2: Vec<V2> = m.correspondences.iter().map(|c| self.views[j].norm[c[1] as usize]).collect();
        let f = 0.5 * (self.focal(i) + self.focal(j));
        let thr = self.thr_px / f;
        let rs = ransac_epipolar(&p1, &p2, thr, self.seed ^ ((i as u64) << 32 | j as u64), true, 2000)?;
        let (r, t, _) = pose_from_essential(&rs.model, &p1, &p2, &rs.inliers)?;
        let mut angles = vec![];
        let c2 = scale3(&mv3(&tr3(&r), &t), -1.0);
        for k in 0..p1.len() {
            if !rs.inliers[k] {
                continue;
            }
            let (l1, l2, x) = midpoint_depths(&r, &t, &p1[k], &p2[k]);
            if l1 > 0.0 && l2 > 0.0 {
                angles.push(ray_angle(&[0.0; 3], &c2, &x));
            }
        }
        let min_support = if self.lens_known { 20 } else { 30 };
        if angles.len() < min_support || angles.len() * 100 < rs.count * 60 {
            return None;
        }
        let good = angles.iter().filter(|&&a| a >= self.min_angle).count();
        if good < min_support {
            return None;
        }
        angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = angles[angles.len() / 2];
        let near_med = angles[angles.len() - good + good / 2];
        let ok =
            med >= 0.75 * self.min_angle || (good >= min_support.max(40) && near_med >= 1.5 * self.min_angle);
        if !ok {
            return None;
        }
        let eff = med.max(0.75 * near_med);
        let score = good as f64 * (eff / 4f64.to_radians()).min(1.0);
        Some((score, r, t))
    }

    pub(super) fn init_from(&mut self, i: usize, j: usize, r: M3, t: V3) -> bool {
        let tn = unit(&t);
        self.views[i].reg = true;
        self.views[i].r = IDENTITY;
        self.views[i].t = [0.0; 3];
        self.views[j].reg = true;
        self.views[j].r = r;
        self.views[j].t = tn;
        self.order = vec![i, j];
        let tids: Vec<u32> = self.views[i].track.iter().copied().filter(|&t| t != NONE).collect();
        for ti in tids {
            self.triangulate_track(ti as usize);
        }
        if self.point_count() < 20 {
            return false;
        }
        self.run_ba(true, None, false, 20);
        self.filter();
        self.point_count() >= 20
    }

    fn point_count(&self) -> usize {
        self.tracks.iter().filter(|t| t.has).count()
    }

    pub(super) fn resect_pose_only(&self, v: usize, min_inliers: usize) -> Option<(M3, V3, usize, f64)> {
        let mut pts: Vec<V3> = vec![];
        let mut obs: Vec<V2> = vec![];
        let mut weights: Vec<f64> = vec![];
        let mut angles: Vec<f64> = vec![];
        for (k, &ti) in self.views[v].track.iter().enumerate() {
            if ti != NONE && self.tracks[ti as usize].has {
                let (ang, w) = self.track_pnp_weight(ti as usize);
                pts.push(self.tracks[ti as usize].xyz);
                obs.push(self.views[v].norm[k]);
                weights.push(w);
                angles.push(ang);
            }
        }
        let n = pts.len();
        if n < min_inliers.max(6) {
            return None;
        }
        let f = self.focal(v);
        let thr = self.thr_px / f;
        let bear: Vec<V3> = obs.iter().map(|o| unit(&[o[0], o[1], 1.0])).collect();
        let strong: Vec<usize> = (0..n).filter(|&i| angles[i] >= self.min_angle).collect();
        let mut rng = Rng::new(self.seed ^ (v as u64).wrapping_mul(7919) ^ (n as u64) << 20);
        let mut best: Option<(M3, V3, f64, usize)> = None;
        let mut needed = 3000usize;
        let mut it = 0;
        let mut sample = Vec::with_capacity(3);
        let score = |r: &M3, t: &V3| -> (f64, usize) {
            let mut s = 0.0;
            let mut c = 0;
            for ((x, o), &w) in pts.iter().zip(&obs).zip(&weights) {
                match reproj_norm(r, t, x, o) {
                    Some(e) if e < thr => {
                        s += w * e * e;
                        c += 1;
                    }
                    _ => s += w * thr * thr,
                }
            }
            (s, c)
        };
        while it < needed.clamp(50, 3000) {
            it += 1;
            let use_strong = strong.len() >= min_inliers.max(12) && (it % 5 != 0);
            let (i0, i1, i2) = if use_strong {
                sample_distinct(&mut rng, strong.len(), 3, &mut sample);
                (strong[sample[0]], strong[sample[1]], strong[sample[2]])
            } else {
                sample_distinct(&mut rng, n, 3, &mut sample);
                (sample[0], sample[1], sample[2])
            };
            let b = [bear[i0], bear[i1], bear[i2]];
            let w = [pts[i0], pts[i1], pts[i2]];
            for (r, t) in p3p(&b, &w) {
                let (s, c) = score(&r, &t);
                if best.as_ref().is_none_or(|bb| s < bb.2) {
                    best = Some((r, t, s, c));
                    needed = ransac_iters(c as f64 / n as f64, 3, 0.9999, 3000);
                }
            }
        }
        let refine_cand = |mut r: M3, mut t: V3, init_mult: f64| -> Option<(M3, V3, usize, f64)> {
            for step in 0..2 {
                let gate = if step == 0 { init_mult * thr } else { thr };
                let mask: Vec<bool> = pts
                    .iter()
                    .zip(&obs)
                    .map(|(x, o)| reproj_norm(&r, &t, x, o).is_some_and(|e| e < gate))
                    .collect();
                let ip: Vec<V3> = (0..n).filter(|&i| mask[i]).map(|i| pts[i]).collect();
                let io: Vec<V2> = (0..n).filter(|&i| mask[i]).map(|i| obs[i]).collect();
                let iw: Vec<f64> = (0..n).filter(|&i| mask[i]).map(|i| weights[i]).collect();
                if ip.len() < 6 {
                    return None;
                }
                refine_pose_with_weights(
                    &mut r,
                    &mut t,
                    &ip,
                    &io,
                    &iw,
                    crate::sfm::PoseRefinement { f, huber_px: 0.5 * self.thr_px, iters: 20 },
                );
            }
            let (s, count) = score(&r, &t);
            if count < min_inliers || (count as f64) < 0.15 * n as f64 {
                return None;
            }
            let strong_inl = (0..n)
                .filter(|&i| {
                    angles[i] >= 0.75 * self.min_angle
                        && reproj_norm(&r, &t, &pts[i], &obs[i]).is_some_and(|e| e < thr)
                })
                .count();
            if strong.len() >= min_inliers.min(8) && strong_inl < (strong.len() / 3).min(4) {
                return None;
            }
            Some((r, t, count, s))
        };
        let p3p_cand = best.and_then(|(r, t, _, _)| refine_cand(r, t, 1.0));
        let nb_cand = self.neighbor_pose_seed(v).and_then(|(r, t)| refine_cand(r, t, 3.0));
        match (p3p_cand, nb_cand) {
            (Some(a), Some(b)) => {
                let a_ok = self.pose_smooth_ok(v, &a.0, &a.1);
                let b_ok = self.pose_smooth_ok(v, &b.0, &b.1);
                if b_ok && (!a_ok || b.3 <= a.3 * 1.15) {
                    Some(b)
                } else {
                    Some(a)
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn resect(&mut self, v: usize, min_inliers: usize) -> bool {
        let Some((r, t, _, _)) = self.resect_pose_only(v, min_inliers) else { return false };
        if !self.pose_smooth_ok(v, &r, &t) {
            return false;
        }
        let view = &mut self.views[v];
        view.r = r;
        view.t = t;
        view.reg = true;
        self.order.push(v);
        self.add_view_points(v);
        true
    }

    pub(super) fn register_next_masked(
        &mut self,
        min_inliers: usize,
        allowed: Option<&[bool]>,
    ) -> Option<usize> {
        let mut cands: Vec<(usize, usize, f64)> = (0..self.views.len())
            .filter(|&v| !self.views[v].reg && !self.views[v].px.is_empty() && allowed.is_none_or(|m| m[v]))
            .map(|v| {
                let mut count = 0usize;
                let mut wsum = 0.0f64;
                for &t in &self.views[v].track {
                    if t != NONE && self.tracks[t as usize].has {
                        count += 1;
                        wsum += self.track_pnp_weight(t as usize).1;
                    }
                }
                let (p, nx) = self.temporal_neighbors(v);
                if p.is_some() || nx.is_some() {
                    wsum *= 1.35;
                }
                (v, count, wsum)
            })
            .filter(|&(v, c, _)| c >= min_inliers && c >= self.views[v].fail_count + 8)
            .collect();
        cands.sort_by(|a, b| b.2.total_cmp(&a.2).then(b.1.cmp(&a.1)).then(a.0.cmp(&b.0)));
        for &(v, c, _) in cands.iter().take(6) {
            if self.resect(v, min_inliers) {
                return Some(v);
            }
            self.views[v].fail_count = c;
        }
        None
    }
}
