//! Build feature tracks, triangulate them and recover missing observations.

type TrackMember = (usize, usize, usize);

use super::two_view::{ray_angle, triangulate};
use super::{Recon, Track, M3, NONE, V2, V3};
use crate::auto_types::{FeatureSet, MatchPair};
use crate::ba;
use crate::scheduler::prelude::*;
use std::collections::HashMap;

pub(super) fn build_tracks(nframes: usize, kp_counts: &[usize], matches: &[MatchPair]) -> Vec<Track> {
    let mut off = vec![0usize; nframes + 1];
    for i in 0..nframes {
        off[i + 1] = off[i] + kp_counts[i];
    }
    let total = off[nframes];
    let mut parent: Vec<u32> = (0..total as u32).collect();
    let mut linked = vec![false; total];
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            let gp = p[p[x as usize] as usize];
            p[x as usize] = gp;
            x = gp;
        }
        x
    }
    let words = nframes / 64 + 1;
    let mut sets: HashMap<u32, Vec<u64>> = HashMap::new();
    let mut frame_of = vec![0u32; total];
    for f in 0..nframes {
        for owner in &mut frame_of[off[f]..off[f + 1]] {
            *owner = f as u32;
        }
    }
    let single = |f: u32| -> Vec<u64> {
        let mut v = vec![0u64; words];
        v[f as usize / 64] |= 1u64 << (f % 64);
        v
    };
    let mut order: Vec<usize> = (0..matches.len()).collect();
    order.sort_by(|&a, &b| {
        matches[b].correspondences.len().cmp(&matches[a].correspondences.len()).then(a.cmp(&b))
    });
    for &mi in &order {
        let m = &matches[mi];
        if m.i >= nframes || m.j >= nframes || m.i == m.j {
            continue;
        }
        for c in &m.correspondences {
            if c[0] as usize >= kp_counts[m.i] || c[1] as usize >= kp_counts[m.j] {
                continue;
            }
            let a = (off[m.i] + c[0] as usize) as u32;
            let b = (off[m.j] + c[1] as usize) as u32;
            let ra = find(&mut parent, a);
            let rb = find(&mut parent, b);
            if ra == rb {
                continue;
            }
            let sa = sets.remove(&ra).unwrap_or_else(|| single(frame_of[ra as usize]));
            let sb = sets.remove(&rb).unwrap_or_else(|| single(frame_of[rb as usize]));
            if sa.iter().zip(&sb).any(|(x, y)| x & y != 0) {
                sets.insert(ra, sa);
                sets.insert(rb, sb);
                continue;
            }
            let merged: Vec<u64> = sa.iter().zip(&sb).map(|(x, y)| x | y).collect();
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            parent[hi as usize] = lo;
            sets.insert(lo, merged);
            linked[a as usize] = true;
            linked[b as usize] = true;
        }
    }
    let mut groups: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for node in 0..total {
        if !linked[node] {
            continue;
        }
        let r = find(&mut parent, node as u32);
        groups.entry(r).or_default().push((frame_of[node], (node - off[frame_of[node] as usize]) as u32));
    }
    let mut roots: Vec<u32> = groups.keys().copied().collect();
    roots.sort_unstable();
    let mut tracks = vec![];
    for r in roots {
        let mut obs = groups.remove(&r).unwrap_or_default();
        obs.sort_unstable();
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for o in &obs {
            *counts.entry(o.0).or_default() += 1;
        }
        obs.retain(|o| counts[&o.0] == 1);
        if obs.len() >= 2 {
            let n = obs.len();
            tracks.push(Track {
                obs,
                xyz: [0.0; 3],
                has: false,
                active: vec![false; n],
                tried_with: 0,
                angle: 0.0,
                pnp_weight: 0.01,
            });
        }
    }
    tracks
}

impl Recon {
    pub(super) fn triangulate_track(&mut self, ti: usize) -> bool {
        let reg: Vec<TrackMember> = self.tracks[ti]
            .obs
            .iter()
            .enumerate()
            .filter(|(_, o)| self.views[o.0 as usize].reg)
            .map(|(k, o)| (k, o.0 as usize, o.1 as usize))
            .collect();
        self.tracks[ti].tried_with = reg.len() as u32;
        if reg.len() < 2 {
            return false;
        }
        let tri = |sel: &[TrackMember]| -> Option<V3> {
            let obs: Vec<(M3, V3, V2)> = sel
                .iter()
                .map(|&(_, v, k)| (self.views[v].r, self.views[v].t, self.views[v].norm[k]))
                .collect();
            triangulate(&obs)
        };
        let inliers_of = |x: &V3| -> Vec<TrackMember> {
            reg.iter().copied().filter(|&(_, v, k)| self.err_px(v, k, x) < self.thr_px).collect()
        };
        let mut best: Option<(V3, Vec<TrackMember>)> = None;
        if let Some(x) = tri(&reg) {
            let inl = inliers_of(&x);
            if inl.len() >= 2 {
                best = Some((x, inl));
            }
        }
        if best.as_ref().is_none_or(|b| b.1.len() < reg.len()) {
            let mut tried = 0;
            'outer: for a in 0..reg.len() {
                for b in a + 1..reg.len() {
                    tried += 1;
                    if tried > 40 {
                        break 'outer;
                    }
                    let Some(x) = tri(&[reg[a], reg[b]]) else { continue };
                    let inl = inliers_of(&x);
                    if inl.len() >= 2 && best.as_ref().is_none_or(|bb| inl.len() > bb.1.len()) {
                        best = Some((x, inl));
                    }
                }
            }
        }
        let Some((mut x, mut inl)) = best else { return false };
        if inl.len() < reg.len() {
            if let Some(y) = tri(&inl) {
                let inl2 = inliers_of(&y);
                if inl2.len() >= inl.len() {
                    x = y;
                    inl = inl2;
                }
            }
        }
        if inl.len() < 2 {
            return false;
        }
        let gn_obs: Vec<_> = inl
            .iter()
            .map(|&(_, v, k)| {
                let vw = &self.views[v];
                (vw.r, vw.t, self.lenses[vw.lens], self.lens_aspects[vw.lens], vw.px[k])
            })
            .collect();
        if let Some(xr) = ba::refine_point_3d(&gn_obs, x, 5) {
            let inl_r = inliers_of(&xr);
            if inl_r.len() >= inl.len() {
                x = xr;
                inl = inl_r;
            }
        }
        let vs: Vec<usize> = inl.iter().map(|o| o.1).collect();
        let ang = self.max_angle(&x, &vs);
        if ang < self.min_angle {
            return false;
        }
        let aw = (ang / 3.0f64.to_radians()).clamp(0.10, 1.0);
        let ow = if vs.len() >= 3 { 1.25 } else { 1.0 };
        let t = &mut self.tracks[ti];
        t.xyz = x;
        t.has = true;
        t.angle = ang;
        t.pnp_weight = aw * aw * ow;
        for a in t.active.iter_mut() {
            *a = false;
        }
        for o in inl {
            t.active[o.0] = true;
        }
        true
    }

    fn extend_track(&mut self, ti: usize, v: usize) {
        let x = self.tracks[ti].xyz;
        let Some(k) = self.tracks[ti].obs.iter().position(|o| o.0 as usize == v) else { return };
        let kp = self.tracks[ti].obs[k].1 as usize;
        if self.err_px(v, kp, &x) < self.thr_px {
            self.tracks[ti].active[k] = true;
            let cv = self.center(v);
            let mut best = self.tracks[ti].angle;
            let mut nobs = 0usize;
            for (idx, o) in self.tracks[ti].obs.iter().enumerate() {
                if self.tracks[ti].active[idx] {
                    nobs += 1;
                    let u = o.0 as usize;
                    if u != v {
                        best = best.max(ray_angle(&cv, &self.center(u), &x));
                    }
                }
            }
            let aw = (best / 3.0f64.to_radians()).clamp(0.10, 1.0);
            let ow = if nobs >= 3 { 1.25 } else { 1.0 };
            self.tracks[ti].angle = best;
            self.tracks[ti].pnp_weight = aw * aw * ow;
        }
    }

    pub(super) fn add_view_points(&mut self, v: usize) {
        let tids: Vec<u32> = self.views[v].track.iter().copied().filter(|&t| t != NONE).collect();
        for t in tids {
            let t = t as usize;
            if self.tracks[t].has {
                self.extend_track(t, v);
            } else {
                self.triangulate_track(t);
            }
        }
    }

    pub(super) fn track_angle(&self, ti: usize) -> f64 {
        self.tracks[ti].angle
    }

    pub(super) fn track_pnp_weight(&self, ti: usize) -> (f64, f64) {
        let t = &self.tracks[ti];
        (t.angle, t.pnp_weight)
    }

    pub(super) fn complete_tracks(&mut self, features: &[FeatureSet]) -> (usize, usize) {
        let mut by_frame = vec![&[][..]; self.views.len()];
        for fs in features {
            if let Some(slot) = by_frame.get_mut(fs.frame_idx) {
                *slot = fs.keypoints.as_slice();
            }
        }
        let mut occupied: Vec<Vec<bool>> = by_frame.iter().map(|kps| vec![false; kps.len()]).collect();
        for t in self.tracks.iter().filter(|t| t.has) {
            for (&(f, k), &active) in t.obs.iter().zip(&t.active) {
                if active {
                    occupied[f as usize][k as usize] = true;
                }
            }
        }
        let proposals: Vec<_> = self
            .order
            .par_iter()
            .map(|&f| {
                let view = &self.views[f];
                let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
                let cell = |x: f64| (x / 4.0).floor() as i32;
                for (k, xy) in view.px.iter().enumerate() {
                    if !occupied[f][k] {
                        grid.entry((cell(xy[0]), cell(xy[1]))).or_default().push(k);
                    }
                }
                let mut candidates = Vec::new();
                let mut within_radius = 0;
                for (ti, t) in self.tracks.iter().enumerate().filter(|(_, t)| t.has) {
                    if t.obs.iter().zip(&t.active).any(|(o, &active)| active && o.0 as usize == f) {
                        continue;
                    }
                    let Some(q) = ba::project_px_aspect(
                        &view.r,
                        &view.t,
                        &self.lenses[view.lens],
                        self.lens_aspects[view.lens],
                        &t.xyz,
                    ) else {
                        continue;
                    };
                    let (w, h) = self.lens_dims[view.lens];
                    if !(q[0] >= -3.0 && q[0] < w + 3.0 && q[1] >= -3.0 && q[1] < h + 3.0) {
                        continue;
                    }
                    let (gx, gy) = (cell(q[0]), cell(q[1]));
                    let mut best = None;
                    let mut nearby = false;
                    for y in gy - 1..=gy + 1 {
                        for x in gx - 1..=gx + 1 {
                            let Some(keys) = grid.get(&(x, y)) else { continue };
                            for &k in keys {
                                let px = view.px[k];
                                let d2 = (px[0] - q[0]).powi(2) + (px[1] - q[1]).powi(2);
                                if d2 > 9.0 {
                                    continue;
                                }
                                nearby = true;
                                let descriptor = &by_frame[f][k].descriptor;
                                let mut cosine = 0.0f32;
                                let mut second = 0.0f32;
                                for (&(v, j), &active) in t.obs.iter().zip(&t.active) {
                                    if active {
                                        let dot = crate::features::dot128(
                                            descriptor,
                                            &by_frame[v as usize][j as usize].descriptor,
                                        );
                                        second = second.max(cosine.min(dot));
                                        cosine = cosine.max(dot);
                                    }
                                }
                                if cosine >= 0.88 || (d2 <= 2.25 && cosine >= 0.84 && second >= 0.82) {
                                    let score = cosine - 0.025 * (d2 / 9.0) as f32;
                                    if best.is_none_or(|(s, _)| score > s) {
                                        best = Some((score, k));
                                    }
                                }
                            }
                        }
                    }
                    within_radius += usize::from(nearby);
                    if let Some((score, k)) = best {
                        candidates.push((score, ti, k));
                    }
                }
                candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut claimed = vec![false; view.px.len()];
                let assigned = candidates
                    .into_iter()
                    .filter_map(|(_, ti, k)| {
                        (!std::mem::replace(&mut claimed[k], true)).then_some((ti, f, k))
                    })
                    .collect::<Vec<_>>();
                (assigned, within_radius)
            })
            .collect();
        let within_radius = proposals.iter().map(|p| p.1).sum();
        let mut additions = vec![Vec::new(); self.tracks.len()];
        for (ti, f, k) in proposals.into_iter().flat_map(|p| p.0) {
            additions[ti].push((f as u32, k as u32));
        }
        let mut added = 0;
        for (ti, new) in additions.into_iter().enumerate().filter(|(_, v)| !v.is_empty()) {
            let t = &self.tracks[ti];
            let old: Vec<_> =
                t.obs.iter().zip(&t.active).filter_map(|(&o, &active)| active.then_some(o)).collect();
            let rays: Vec<_> = old
                .iter()
                .chain(&new)
                .map(|&(f, k)| {
                    let v = &self.views[f as usize];
                    (v.r, v.t, v.norm[k as usize])
                })
                .collect();
            let Some(mut x) = triangulate(&rays) else { continue };
            let gn_obs: Vec<_> = old
                .iter()
                .chain(&new)
                .map(|&(f, k)| {
                    let v = &self.views[f as usize];
                    (v.r, v.t, self.lenses[v.lens], self.lens_aspects[v.lens], v.px[k as usize])
                })
                .collect();
            if let Some(xr) = ba::refine_point_3d(&gn_obs, x, 5) {
                x = xr;
            }
            if old.iter().any(|&(f, k)| self.err_px(f as usize, k as usize, &x) > self.thr_px.max(3.0))
                || new.iter().any(|&(f, k)| self.err_px(f as usize, k as usize, &x) > 3.0)
            {
                continue;
            }
            added += new.len();
            let t = &mut self.tracks[ti];
            t.xyz = x;
            t.obs = old;
            t.obs.extend(new);
            t.active = vec![true; t.obs.len()];
        }
        (added, within_radius)
    }
}
