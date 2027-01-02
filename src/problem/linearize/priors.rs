//! Camera priors, survey controls and gauge fixing.
use super::*;

impl Evaluation<'_> {
    pub(super) fn camera_priors(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let cameras = &self.cameras;
        let rotation_jacobians = &self.rotation_jacobians;
        for (v, pr) in self.problem.prior.iter().enumerate() {
            match pr.lf {
                Some(lf) => {
                    let inv_s = 1.0 / pr.f_sigma;
                    out.push(
                        (params[7 * v + 5] + params[7 * v + 6] - lf) * inv_s,
                        vec![(7 * v + 5, inv_s), (7 * v + 6, inv_s)],
                        Class::Lens,
                        || format!("fov {}", scene.views[v]),
                    );
                    if pr.has_explicit_range {
                        let inv_r = 1.0 / pr.sigma;
                        out.push(
                            (params[7 * v + 6] - pr.lr) * inv_r,
                            vec![(7 * v + 6, inv_r)],
                            Class::Lens,
                            || format!("range {}", scene.views[v]),
                        );
                    }
                }
                None => {
                    let inv_s = 1.0 / pr.sigma;
                    out.push(
                        (params[7 * v + 6] - pr.lr) * inv_s,
                        vec![(7 * v + 6, inv_s)],
                        Class::Lens,
                        || format!("range guess {}", scene.views[v]),
                    );
                }
            }
        }
        for &(v, u, s) in &scene.same_lens {
            let inv_s = 1.0 / s;
            out.push(
                (params[7 * v + 5] + params[7 * v + 6] - params[7 * u + 5] - params[7 * u + 6]) * inv_s,
                vec![(7 * v + 5, inv_s), (7 * v + 6, inv_s), (7 * u + 5, -inv_s), (7 * u + 6, -inv_s)],
                Class::Lens,
                || format!("same lens {}={}", scene.views[v], scene.views[u]),
            );
        }
        for &(v, tilt, s) in &scene.held {
            let cam = &cameras[v];
            let fwd = row(&cam.r, 2);
            let jl = &rotation_jacobians[v];
            let dfwd: [V3; 3] = std::array::from_fn(|k| {
                let jk = [jl[k], jl[3 + k], jl[6 + k]];
                let r0 = row(&cam.r, 0);
                let r1 = row(&cam.r, 1);
                [
                    -jk[1] * r0[0] + jk[0] * r1[0],
                    -jk[1] * r0[1] + jk[0] * r1[1],
                    -jk[1] * r0[2] + jk[0] * r1[2],
                ]
            });
            if tilt < s {
                let inv_s = 1.0 / s.sin();
                out.push(
                    fwd[0] * inv_s,
                    vec![
                        (7 * v, dfwd[0][0] * inv_s),
                        (7 * v + 1, dfwd[1][0] * inv_s),
                        (7 * v + 2, dfwd[2][0] * inv_s),
                    ],
                    Class::Tilt,
                    || scene.views[v].clone(),
                );
                out.push(
                    fwd[1] * inv_s,
                    vec![
                        (7 * v, dfwd[0][1] * inv_s),
                        (7 * v + 1, dfwd[1][1] * inv_s),
                        (7 * v + 2, dfwd[2][1] * inv_s),
                    ],
                    Class::Tilt,
                    || scene.views[v].clone(),
                );
            } else {
                let fh = fwd[0].hypot(fwd[1]).max(1e-12);
                let den = fh * fh + fwd[2] * fwd[2];
                let inv_s = 1.0 / s;
                let mut ent = Vec::with_capacity(3);
                for (k, derivative) in dfwd.iter().enumerate() {
                    let dfh = (fwd[0] * derivative[0] + fwd[1] * derivative[1]) / fh;
                    let dt = (-fwd[2] * dfh + fh * derivative[2]) / den;
                    ent.push((7 * v + k, dt * inv_s));
                }
                out.push((fwd[0].hypot(fwd[1]).atan2(-fwd[2]) - tilt) * inv_s, ent, Class::Tilt, || {
                    scene.views[v].clone()
                });
            }
        }
    }
    pub(super) fn weak_depth_priors(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        let dz = self.datum;
        let dz_idx = self.datum_index;
        for &r in &self.problem.orphans {
            let ir = point_offset + 3 * r + 2;
            let ent = if scene.abs_z {
                vec![(ir, 1.0 / 50.0)]
            } else if ir == dz_idx {
                vec![]
            } else {
                vec![(ir, 1.0 / 50.0), (dz_idx, -1.0 / 50.0)]
            };
            out.push((params[ir] - dz) / 50.0, ent, Class::Depth, || scene.refs[r].clone());
        }
        for &r in &self.problem.loose {
            let ir = point_offset + 3 * r + 2;
            let inv_l = 1.0 / LOOSE_M;
            let ent = if scene.abs_z {
                vec![(ir, inv_l)]
            } else if ir == dz_idx {
                vec![]
            } else {
                vec![(ir, inv_l), (dz_idx, -inv_l)]
            };
            out.push((params[ir] - dz) * inv_l, ent, Class::Depth, || scene.refs[r].clone());
        }
    }
    pub(super) fn controls_and_gauges(&self, out: &mut Assembly<'_>) -> usize {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        let dz = self.datum;
        let dz_idx = self.datum_index;
        let mut held_xy = HashSet::new();
        let mut held_z = false;
        for k in &scene.controls {
            let x = self.problem.at(params, k.r);
            if let Some(xy) = k.xy {
                let inv_s = 1.0 / k.sigma;
                let s = k
                    .datum
                    .map(|d| [params[self.problem.dto + 2 * d], params[self.problem.dto + 2 * d + 1]])
                    .unwrap_or([0.0, 0.0]);
                let mut ex = vec![(point_offset + 3 * k.r, inv_s)];
                let mut ey = vec![(point_offset + 3 * k.r + 1, inv_s)];
                if let Some(d) = k.datum {
                    ex.push((self.problem.dto + 2 * d, -inv_s));
                    ey.push((self.problem.dto + 2 * d + 1, -inv_s));
                }
                out.push((x[0] - xy[0] - s[0]) * inv_s, ex, Class::Control, || scene.refs[k.r].clone());
                out.push((x[1] - xy[1] - s[1]) * inv_s, ey, Class::Control, || scene.refs[k.r].clone());
                held_xy.insert(k.r);
            }
            if let Some(z) = k.z {
                let inv_zs = 1.0 / k.z_sigma;
                out.push(
                    (x[2] - z) * inv_zs,
                    vec![(point_offset + 3 * k.r + 2, inv_zs)],
                    Class::Control,
                    || scene.refs[k.r].clone(),
                );
                held_z = true;
            }
        }
        for (d, (name, s)) in scene.datums.iter().enumerate() {
            let inv_s = 1.0 / s;
            out.push(
                params[self.problem.dto + 2 * d] * inv_s,
                vec![(self.problem.dto + 2 * d, inv_s)],
                Class::Datum,
                || name.clone(),
            );
            out.push(
                params[self.problem.dto + 2 * d + 1] * inv_s,
                vec![(self.problem.dto + 2 * d + 1, inv_s)],
                Class::Datum,
                || name.clone(),
            );
        }
        for (v, k) in scene.k1.iter().enumerate() {
            if let (Some(s), Some(i)) = (k, self.problem.kidx[v]) {
                let inv_s = 1.0 / s;
                out.push((params[i] - scene.k1_fixed[v]) * inv_s, vec![(i, inv_s)], Class::Lens, || {
                    format!("distortion {}", scene.views[v])
                });
            }
        }
        self.problem.factor_rows(scene, params, &self.cameras, &mut |res, e, class, item| {
            out.push(res, e, class, || item)
        });
        let data_rows = out.rows.len();
        let mut push_gauge =
            |res, entries, name: &str| out.push(res, entries, Class::Gauge, || name.to_owned());
        if held_xy.is_empty() {
            push_gauge(
                params[point_offset + 3 * scene.origin_ref] / 1e-3,
                vec![(point_offset + 3 * scene.origin_ref, 1e3)],
                "origin",
            );
            push_gauge(
                params[point_offset + 3 * scene.origin_ref + 1] / 1e-3,
                vec![(point_offset + 3 * scene.origin_ref + 1, 1e3)],
                "origin",
            );
        }
        if !held_z {
            let ent = if scene.abs_z { vec![] } else { vec![(dz_idx, 1e3)] };
            push_gauge(dz / 1e-3, ent, "datum");
        }
        if let Some(y) = self.problem.yaw_ref.filter(|y| *y != scene.origin_ref && held_xy.len() < 2) {
            push_gauge(
                (-self.problem.yaw0.sin() * params[point_offset + 3 * y]
                    + self.problem.yaw0.cos() * params[point_offset + 3 * y + 1])
                    / 1e-3,
                vec![
                    (point_offset + 3 * y, -self.problem.yaw0.sin() * 1e3),
                    (point_offset + 3 * y + 1, self.problem.yaw0.cos() * 1e3),
                ],
                "yaw",
            );
        }
        data_rows
    }
}
