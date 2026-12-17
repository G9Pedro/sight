//! Image observations, projected silhouettes and the horizon.
use super::*;

impl Evaluation<'_> {
    pub(super) fn observations(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let cameras = &self.cameras;
        let rotation_jacobians = &self.rotation_jacobians;
        let ranges = &self.ranges;
        for o in &scene.obs {
            let v = o.v;
            let frame = ProjectionFrame {
                camera: &cameras[v],
                rotation_jacobian: &rotation_jacobians[v],
                range: ranges[v],
                view: v,
            };
            let item = || format!("{}@{}", scene.refs[o.r], scene.views[v]);
            match frame.linearize(self.problem, params, o.r, Some(o)) {
                Ok(projected) => {
                    let [rx, ry] = o.residual(projected.pixel.0);
                    let [ex, ey] = projected.rows;
                    out.push(rx, ex, Class::Click, item);
                    out.push(ry, ey, Class::Click, item);
                }
                Err(penalty) => {
                    out.push(penalty, vec![], Class::Click, item);
                    out.push(penalty, vec![], Class::Click, item);
                }
            }
        }
    }
    pub(super) fn rims(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        for (ci, circ) in scene.circles.iter().enumerate() {
            for rim in &circ.rims {
                let v = rim.v;
                let mut local_idx: Vec<usize> = (7 * v..7 * v + 7).collect();
                local_idx.extend([
                    point_offset + 3 * circ.r,
                    point_offset + 3 * circ.r + 1,
                    point_offset + 3 * circ.r + 2,
                    self.problem.ro + ci,
                ]);
                if let Some(ki) = self.problem.kidx[v] {
                    local_idx.push(ki);
                }
                if let Some(ai) = self.problem.azidx[ci] {
                    local_idx.push(ai);
                }
                let eval_rim = |pp: &[f64]| -> (Vec<V2>, f64) {
                    let cam = self.problem.cam(scene, pp, v);
                    let ctr_l = self.problem.at(pp, circ.r);
                    let rad_l = pp[self.problem.ro + ci];
                    let ring: Vec<V2> = (0..RING)
                        .map(|k| {
                            cam.project(&self.problem.circle_point(
                                pp,
                                ci,
                                &ctr_l,
                                rad_l,
                                k as f64 * TAU / RING as f64,
                            ))
                            .0
                        })
                        .collect();
                    let mut around = [0.0, 0.0];
                    let mut pts_out = Vec::with_capacity(rim.pts.len());
                    for q in &rim.pts {
                        let (proj, t) = self.problem.eval_rim_point(
                            &cam,
                            pp,
                            crate::problem::RimGeometry { circle: ci, center: &ctr_l, radius: rad_l },
                            q,
                            &ring,
                        );
                        around[0] += t.cos() / rim.pts.len() as f64;
                        around[1] += t.sin() / rim.pts.len() as f64;
                        pts_out.push([(proj[0] - q[0]) / scene.click, (proj[1] - q[1]) / scene.click]);
                    }
                    let spread = if rim.arc >= 200.0 {
                        let h = rim.arc / RAD / 2.0;
                        (around[0].hypot(around[1]) - h.sin() / h - RIM_SPREAD).max(0.0) / 0.05
                    } else {
                        0.0
                    };
                    (pts_out, spread)
                };
                let (base_pts, base_spread) = eval_rim(params);
                let mut pt_rows_x: Vec<Vec<(usize, f64)>> =
                    vec![Vec::with_capacity(local_idx.len()); rim.pts.len()];
                let mut pt_rows_y: Vec<Vec<(usize, f64)>> =
                    vec![Vec::with_capacity(local_idx.len()); rim.pts.len()];
                let mut spread_row: Vec<(usize, f64)> = Vec::with_capacity(local_idx.len());
                let mut q_buf = params.to_vec();
                for &idx in &local_idx {
                    let h = 1e-6 * params[idx].abs().max(1.0);
                    q_buf[idx] = params[idx] + h;
                    let (a_pts, a_sp) = eval_rim(&q_buf);
                    q_buf[idx] = params[idx] - h;
                    let (b_pts, b_sp) = eval_rim(&q_buf);
                    q_buf[idx] = params[idx];
                    for m in 0..rim.pts.len() {
                        let dx = (a_pts[m][0] - b_pts[m][0]) / (2.0 * h);
                        let dy = (a_pts[m][1] - b_pts[m][1]) / (2.0 * h);
                        if dx != 0.0 {
                            pt_rows_x[m].push((idx, dx));
                        }
                        if dy != 0.0 {
                            pt_rows_y[m].push((idx, dy));
                        }
                    }
                    if rim.arc >= 200.0 {
                        let ds = (a_sp - b_sp) / (2.0 * h);
                        if ds != 0.0 {
                            spread_row.push((idx, ds));
                        }
                    }
                }
                for m in 0..rim.pts.len() {
                    out.push(base_pts[m][0], std::mem::take(&mut pt_rows_x[m]), Class::Rim, || {
                        format!("{}@{}", circ.name, scene.views[v])
                    });
                    out.push(base_pts[m][1], std::mem::take(&mut pt_rows_y[m]), Class::Rim, || {
                        format!("{}@{}", circ.name, scene.views[v])
                    });
                }
                if rim.arc >= 200.0 {
                    out.push(base_spread, spread_row, Class::Rim, || {
                        format!("{} picked all round@{}", circ.name, scene.views[v])
                    });
                }
            }
        }
    }
    pub(super) fn cylinders(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let cameras = &self.cameras;
        for (cyi, cy) in scene.cylinders.iter().enumerate() {
            let rad_idx = self.problem.cyl_rad_idx[cyi];
            let cxi = self.problem.cyl_xy_idx[cyi];
            let cyi_idx = cxi + 1;
            let [cx, cy_y] = [params[cxi], params[cyi_idx]];
            let rad = params[rad_idx];
            for (li, limb) in cy.limbs.iter().enumerate() {
                let v = limb.v;
                let flip = self.problem.cyl_limb_flip[cyi][li];
                let mut local_idx: Vec<usize> = (7 * v..7 * v + 7).collect();
                if let Some(ki) = self.problem.kidx[v] {
                    local_idx.push(ki);
                }
                local_idx.extend([cxi, cyi_idx, rad_idx]);
                let base = eval_cylinder_limb(&cameras[v], cx, cy_y, rad, limb, flip, scene.click);
                let mut rows_e: [Vec<(usize, f64)>; 4] =
                    std::array::from_fn(|_| Vec::with_capacity(local_idx.len()));
                let mut q_buf = params.to_vec();
                for &idx in &local_idx {
                    let h = 1e-6 * params[idx].abs().max(1.0);
                    q_buf[idx] = params[idx] + h;
                    let ca = self.problem.cam(scene, &q_buf, v);
                    let ea = eval_cylinder_limb(
                        &ca,
                        q_buf[cxi],
                        q_buf[cyi_idx],
                        q_buf[rad_idx],
                        limb,
                        flip,
                        scene.click,
                    );
                    q_buf[idx] = params[idx] - h;
                    let cb = self.problem.cam(scene, &q_buf, v);
                    let eb = eval_cylinder_limb(
                        &cb,
                        q_buf[cxi],
                        q_buf[cyi_idx],
                        q_buf[rad_idx],
                        limb,
                        flip,
                        scene.click,
                    );
                    q_buf[idx] = params[idx];
                    for m in 0..4 {
                        let d = (ea[m] - eb[m]) / (2.0 * h);
                        if d != 0.0 && d.is_finite() {
                            rows_e[m].push((idx, d));
                        }
                    }
                }
                for m in 0..4 {
                    out.push(base[m], std::mem::take(&mut rows_e[m]), Class::Cylinder, || {
                        format!("{}@{}", cy.name, scene.views[v])
                    });
                }
            }
            if let Some(diam) = cy.diameter {
                let inv_s = 1.0 / cy.sigma;
                out.push((2.0 * rad - diam) * inv_s, vec![(rad_idx, 2.0 * inv_s)], Class::Scale, || {
                    format!("diameter {}", cy.name)
                });
            }
        }
    }
    pub(super) fn horizons(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let dz = self.datum;
        let dz_idx = self.datum_index;
        let cameras = &self.cameras;
        let rotation_jacobians = &self.rotation_jacobians;
        let ranges = &self.ranges;
        let centers = &self.centers;
        for (v, pts, sigma) in &scene.horizons {
            let cam = &cameras[*v];
            let rt = tr3(&cam.r);
            let h_cam = centers[*v][2] - dz;
            let dip = ((2.0 * h_cam.max(1.0)) / 6.371e6).sqrt() * 0.93;
            let ddip_dh = if h_cam > 1.0 { 0.93 / (2.0 * h_cam * 6.371e6).sqrt() } else { 0.0 };
            let jl = &rotation_jacobians[*v];
            let range = ranges[*v];
            let inv_s = 1.0 / sigma;
            let ct = [params[7 * v + 3], params[7 * v + 4], range];
            let mut dc_z_dp = [0.0f64; 7];
            for k in 0..3 {
                let jk = [jl[k], jl[3 + k], jl[6 + k]];
                let d_rt_ct = mv3(&rt, &cross(&jk, &ct));
                dc_z_dp[k] = d_rt_ct[2];
            }
            dc_z_dp[3] = -rt[6];
            dc_z_dp[4] = -rt[7];
            dc_z_dp[6] = -rt[8] * range;
            for q in pts {
                let dc = [(q[0] - cam.cx) / cam.f, (q[1] - cam.cy) / cam.f, 1.0];
                let nd = norm(&dc);
                let dw = mv3(&rt, &dc);
                let s_el = (dw[2] / nd).clamp(-1.0 + 1e-12, 1.0 - 1e-12);
                let el = s_el.asin();
                let d_asin = 1.0 / (1.0 - s_el * s_el).sqrt();
                let mut ent = Vec::with_capacity(8);
                for k in 0..3 {
                    let jk = [jl[k], jl[3 + k], jl[6 + k]];
                    let ddw = mv3(&rt, &cross(&jk, &dc));
                    let d_el = d_asin * (-ddw[2]) / nd;
                    ent.push((7 * v + k, (d_el + ddip_dh * dc_z_dp[k]) * inv_s));
                }
                if ddip_dh != 0.0 {
                    ent.push((7 * v + 3, ddip_dh * dc_z_dp[3] * inv_s));
                    ent.push((7 * v + 4, ddip_dh * dc_z_dp[4] * inv_s));
                }
                let ddc_dlf = [-dc[0], -dc[1], 0.0];
                let ddw_dlf = mv3(&rt, &ddc_dlf);
                let dnd_dlf = (dc[0] * ddc_dlf[0] + dc[1] * ddc_dlf[1]) / nd;
                let d_el_dlf = d_asin * (ddw_dlf[2] * nd - dw[2] * dnd_dlf) / (nd * nd);
                ent.push((7 * v + 5, d_el_dlf * inv_s));
                ent.push((7 * v + 6, (d_el_dlf + ddip_dh * dc_z_dp[6]) * inv_s));
                if !scene.abs_z && ddip_dh != 0.0 {
                    ent.push((dz_idx, -ddip_dh * inv_s));
                }
                out.push((el + dip) * inv_s, ent, Class::Horizon, || scene.views[*v].clone());
            }
        }
    }
}
