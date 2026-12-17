//! Local and global bundle adjustment, filtering and incremental growth.

use super::rotations::rot_angle_between;
use super::{Recon, NONE};
use crate::ba::{self, BaCamera, BaLens, BaObs, BaOptions, BaProblem};
use std::collections::HashMap;

impl Recon {
    fn covisible_window(&self, v: usize, size: usize) -> Vec<usize> {
        let mut shared: HashMap<usize, usize> = HashMap::new();
        for &ti in &self.views[v].track {
            if ti == NONE {
                continue;
            }
            let t = &self.tracks[ti as usize];
            if !t.has {
                continue;
            }
            for (k, o) in t.obs.iter().enumerate() {
                if t.active[k] && o.0 as usize != v {
                    *shared.entry(o.0 as usize).or_default() += 1;
                }
            }
        }
        let mut s: Vec<(usize, usize)> = shared.into_iter().collect();
        s.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut w = vec![v];
        w.extend(s.into_iter().take(size).map(|x| x.0));
        w
    }

    pub(super) fn run_ba(&mut self, global: bool, window: Option<&[usize]>, lens_free: bool, iters: usize) {
        self.run_ba_with_huber(global, window, lens_free, iters, 0.5 * self.thr_px);
    }

    pub(super) fn run_ba_with_huber(
        &mut self,
        global: bool,
        window: Option<&[usize]>,
        lens_free: bool,
        iters: usize,
        huber_px: f64,
    ) {
        let in_window: Vec<bool> = match window {
            Some(w) => {
                let mut m = vec![false; self.views.len()];
                for &v in w {
                    m[v] = true;
                }
                m
            }
            None => self.views.iter().map(|v| v.reg).collect(),
        };
        let mut prob = BaProblem::default();
        let mut cam_of = vec![usize::MAX; self.views.len()];
        let mut lens_of = vec![usize::MAX; self.lenses.len()];
        let mut point_track = vec![];
        let mut lens_counts = vec![0usize; self.lenses.len()];
        let active_pts: Vec<[f64; 3]> = self.tracks.iter().filter(|t| t.has).map(|t| t.xyz).collect();
        let thickness = ba::point_cloud_thickness(&active_pts);
        let active_obs: usize =
            self.tracks.iter().filter(|t| t.has).map(|t| t.active.iter().filter(|&&a| a).count()).sum();
        let mut lens_rots: Vec<Vec<[f64; 9]>> = vec![vec![]; self.lenses.len()];
        let mut lens_rot_span = vec![0.0f64; self.lenses.len()];
        for v in &self.views {
            if v.reg {
                lens_counts[v.lens] += 1;
                if let Some(r0) = lens_rots[v.lens].first() {
                    let a = rot_angle_between(r0, &v.r);
                    if a > lens_rot_span[v.lens] {
                        lens_rot_span[v.lens] = a;
                    }
                }
                lens_rots[v.lens].push(v.r);
            }
        }
        for (ti, t) in self.tracks.iter().enumerate() {
            if !t.has {
                continue;
            }
            let touches = global || t.obs.iter().zip(&t.active).any(|(o, &a)| a && in_window[o.0 as usize]);
            if !touches {
                continue;
            }
            let pi = prob.points.len();
            let mut any = 0;
            for (o, &a) in t.obs.iter().zip(&t.active) {
                if !a {
                    continue;
                }
                let v = o.0 as usize;
                if cam_of[v] == usize::MAX {
                    let view = &self.views[v];
                    let l = view.lens;
                    if lens_of[l] == usize::MAX {
                        lens_of[l] = prob.lenses.len();
                        let (w, h) = self.lens_dims[l];
                        let span = lens_rot_span[l];
                        prob.lenses.push(if lens_free && !self.lens_known {
                            let roll = ba::roll_span_rad(&lens_rots[l]);
                            let mut lens = ba::calibrate_lens(
                                self.lenses[l],
                                w,
                                h,
                                crate::ba::CalibrationEvidence {
                                    registered: lens_counts[l],
                                    rot_span: span,
                                    roll_span: roll,
                                    thickness,
                                    n_obs: active_obs,
                                },
                            );
                            if lens.aspect_free {
                                lens.aspect = self.lens_aspects[l];
                            }
                            if span < 12f64.to_radians() {
                                let dim = w.max(h).max(1.0);
                                lens.prior[0] = dim;
                                lens.sigma[0] = 0.30 * dim;
                            } else {
                                lens.prior[0] = self.focal_priors[l];
                                lens.sigma[0] = 0.35 * lens.prior[0];
                            }
                            lens
                        } else {
                            BaLens::fixed_with_aspect(self.lenses[l], self.lens_aspects[l])
                        });
                    }
                    cam_of[v] = prob.cameras.len();
                    prob.cameras.push(BaCamera {
                        r: view.r,
                        t: view.t,
                        lens: lens_of[l],
                        fixed: !global && !in_window[v],
                        fixed_t: [false; 3],
                    });
                }
                prob.obs.push(BaObs { cam: cam_of[v], point: pi, px: self.views[v].px[o.1 as usize] });
                any += 1;
            }
            if any >= 2 {
                prob.points.push(t.xyz);
                point_track.push(ti);
            } else {
                prob.obs.truncate(prob.obs.len() - any);
            }
        }
        if prob.points.is_empty() || prob.cameras.len() < 2 {
            return;
        }
        let anchor_view = self.order[0];
        let anchor = if cam_of[anchor_view] != usize::MAX
            && (global || prob.cameras[cam_of[anchor_view]].fixed)
        {
            cam_of[anchor_view]
        } else {
            prob.cameras.iter().position(|c| c.fixed).unwrap_or_else(|| {
                (0..prob.cameras.len())
                    .min_by_key(|&c| self.order.iter().position(|&v| cam_of[v] == c).unwrap_or(usize::MAX))
                    .unwrap_or(0)
            })
        };
        ba::fix_gauge(&mut prob, anchor);
        ba::solve(&mut prob, &BaOptions { max_iters: iters, huber_px, rel_tol: 1e-6 });
        for (v, &c) in cam_of.iter().enumerate() {
            if c != usize::MAX {
                self.views[v].r = prob.cameras[c].r;
                self.views[v].t = prob.cameras[c].t;
            }
        }
        let mut lens_changed = false;
        for (l, &pl) in lens_of.iter().enumerate() {
            if pl != usize::MAX
                && (prob.lenses[pl].p != self.lenses[l]
                    || (prob.lenses[pl].aspect - self.lens_aspects[l]).abs() > 1e-12)
            {
                self.lenses[l] = prob.lenses[pl].p;
                self.lens_aspects[l] = prob.lenses[pl].aspect;
                lens_changed = true;
            }
        }
        for (pi, &ti) in point_track.iter().enumerate() {
            self.tracks[ti].xyz = prob.points[pi];
        }
        if lens_changed {
            self.update_norm();
        }
    }

    pub(super) fn filter(&mut self) -> usize {
        let mut removed = 0;
        for ti in 0..self.tracks.len() {
            if !self.tracks[ti].has {
                continue;
            }
            let x = self.tracks[ti].xyz;
            let mut active_views = vec![];
            for k in 0..self.tracks[ti].obs.len() {
                if !self.tracks[ti].active[k] {
                    continue;
                }
                let (v, kp) = (self.tracks[ti].obs[k].0 as usize, self.tracks[ti].obs[k].1 as usize);
                if self.err_px(v, kp, &x) > self.thr_px {
                    self.tracks[ti].active[k] = false;
                    removed += 1;
                } else {
                    active_views.push(v);
                }
            }
            let ang = if active_views.len() >= 2 { self.max_angle(&x, &active_views) } else { 0.0 };
            if active_views.len() < 2 || ang < 0.5 * self.min_angle {
                let t = &mut self.tracks[ti];
                t.has = false;
                t.tried_with = 0;
                t.angle = 0.0;
                t.pnp_weight = 0.01;
                for a in t.active.iter_mut() {
                    *a = false;
                }
            } else {
                let aw = (ang / 3.0f64.to_radians()).clamp(0.10, 1.0);
                let ow = if active_views.len() >= 3 { 1.25 } else { 1.0 };
                let t = &mut self.tracks[ti];
                t.angle = ang;
                t.pnp_weight = aw * aw * ow;
            }
        }
        removed
    }

    pub(super) fn retriangulate(&mut self) {
        for ti in 0..self.tracks.len() {
            if self.tracks[ti].has {
                continue;
            }
            let nreg = self.tracks[ti].obs.iter().filter(|o| self.views[o.0 as usize].reg).count() as u32;
            if nreg >= 2 && nreg > self.tracks[ti].tried_with {
                self.triangulate_track(ti);
            }
        }
    }

    pub(super) fn grow(&mut self, max_views: usize, lens_free: bool, min_inliers: usize) {
        self.grow_masked(max_views, lens_free, min_inliers, None);
    }

    pub(super) fn grow_masked(
        &mut self,
        max_views: usize,
        lens_free: bool,
        min_inliers: usize,
        allowed: Option<&[bool]>,
    ) {
        while self.registered() < max_views {
            let Some(v) = self.register_next_masked(min_inliers, allowed) else { break };
            let nreg = self.registered();
            if nreg <= 8 || nreg as f64 >= 1.3 * self.last_global as f64 {
                self.run_ba(true, None, lens_free && nreg >= 3, 15);
                self.last_global = nreg;
            } else {
                let w = self.covisible_window(v, 8);
                self.run_ba(false, Some(&w), false, 10);
            }
            self.filter();
            self.retriangulate();
        }
    }

    pub(super) fn polish(&mut self, lens_free: bool) {
        for _ in 0..2 {
            self.run_ba(true, None, lens_free, 30);
            self.filter();
            self.retriangulate();
        }
        self.run_ba(true, None, lens_free, 20);
        self.filter();
    }
}
