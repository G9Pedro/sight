//! Shadow, curve and repeated bay constraints.
use super::*;

impl Evaluation<'_> {
    pub(super) fn shadows(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        for sh in &scene.shadows {
            let d = sub(&self.problem.at(params, sh.top), &self.problem.at(params, sh.tip));
            let l = norm(&d);
            let az = params[self.problem.suno + 2 * sh.group];
            let el = params[self.problem.suno + 2 * sh.group + 1];
            let (s, e1, e2) = sun_basis(az, el);
            let inv_s = 1.0 / sh.sigma;
            if l > 1e-12 {
                let dh = [d[0] / l, d[1] / l, d[2] / l];
                let c1 = dot(&dh, &e1);
                let c2 = dot(&dh, &e2);
                let de1_daz = [-az.cos(), -az.sin(), 0.0];
                let se = el.sin();
                let de2_daz = [-se * e1[0], -se * e1[1], 0.0];
                let de2_del = [-s[0], -s[1], -s[2]];
                let mut ent1 = Vec::with_capacity(8);
                let mut ent2 = Vec::with_capacity(8);
                for k in 0..3 {
                    let g1 = (e1[k] - c1 * dh[k]) / l * inv_s;
                    let g2 = (e2[k] - c2 * dh[k]) / l * inv_s;
                    add_ent(&mut ent1, point_offset + 3 * sh.top + k, g1);
                    add_ent(&mut ent1, point_offset + 3 * sh.tip + k, -g1);
                    add_ent(&mut ent2, point_offset + 3 * sh.top + k, g2);
                    add_ent(&mut ent2, point_offset + 3 * sh.tip + k, -g2);
                }
                add_ent(&mut ent1, self.problem.suno + 2 * sh.group, dot(&dh, &de1_daz) * inv_s);
                add_ent(&mut ent2, self.problem.suno + 2 * sh.group, dot(&dh, &de2_daz) * inv_s);
                add_ent(&mut ent2, self.problem.suno + 2 * sh.group + 1, dot(&dh, &de2_del) * inv_s);
                out.push(c1 * inv_s, ent1, Class::Shadow, || {
                    format!("{}-{}@{}", scene.refs[sh.top], scene.refs[sh.tip], scene.sun_groups[sh.group])
                });
                out.push(c2 * inv_s, ent2, Class::Shadow, || {
                    format!("{}-{}@{}", scene.refs[sh.top], scene.refs[sh.tip], scene.sun_groups[sh.group])
                });
            } else {
                out.push(0.0, vec![], Class::Shadow, || {
                    format!("{}-{}@{}", scene.refs[sh.top], scene.refs[sh.tip], scene.sun_groups[sh.group])
                });
                out.push(0.0, vec![], Class::Shadow, || {
                    format!("{}-{}@{}", scene.refs[sh.top], scene.refs[sh.tip], scene.sun_groups[sh.group])
                });
            }
        }
    }
    pub(super) fn curves(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        for (ci, cv) in scene.curves.iter().enumerate() {
            let (orig, tang, norm2, d_pl) = self.problem.curve_plane_basis(scene, params, ci);
            let poff = self.problem.curve_profile_off(scene, ci);
            let (p0, p1, p2) = (params[poff], params[poff + 1], params[poff + 2]);
            let inv_s = 1.0 / cv.sigma;
            let pl_len = cv.plane.map(|[_, u0, u1]| {
                let q0 = self.problem.at(params, u0);
                let q1 = self.problem.at(params, u1);
                (q1[0] - q0[0]).hypot(q1[1] - q0[1])
            });
            for &r in &cv.refs {
                let pt = self.problem.at(params, r);
                let ex = pt[0] - orig[0];
                let ey = pt[1] - orig[1];
                let u = tang[0] * ex + tang[1] * ey;
                let v = norm2[0] * ex + norm2[1] * ey;
                let mut e_pl = Vec::with_capacity(8);
                if let (Some([th, u0, u1]), Some(l)) = (cv.plane, pl_len) {
                    if l > 1e-9 {
                        let ul = u / l;
                        add_ent(&mut e_pl, point_offset + 3 * r, norm2[0] * inv_s);
                        add_ent(&mut e_pl, point_offset + 3 * r + 1, norm2[1] * inv_s);
                        add_ent(&mut e_pl, point_offset + 3 * th, -norm2[0] * inv_s);
                        add_ent(&mut e_pl, point_offset + 3 * th + 1, -norm2[1] * inv_s);
                        add_ent(&mut e_pl, point_offset + 3 * u1, -ul * norm2[0] * inv_s);
                        add_ent(&mut e_pl, point_offset + 3 * u1 + 1, -ul * norm2[1] * inv_s);
                        add_ent(&mut e_pl, point_offset + 3 * u0, ul * norm2[0] * inv_s);
                        add_ent(&mut e_pl, point_offset + 3 * u0 + 1, ul * norm2[1] * inv_s);
                    }
                } else {
                    let off = self.problem.curve_off[ci];
                    add_ent(&mut e_pl, point_offset + 3 * r, norm2[0] * inv_s);
                    add_ent(&mut e_pl, point_offset + 3 * r + 1, norm2[1] * inv_s);
                    add_ent(&mut e_pl, off, -u * inv_s);
                    add_ent(&mut e_pl, off + 1, -inv_s);
                }
                out.push((v - d_pl) * inv_s, e_pl, Class::Curve, || cv.name.clone());
                let (rp, dr_du, dr_dz, dp0, dp1, dp2) = match cv.kind {
                    CurveKind::Parabola => (
                        (pt[2] - (p0 + p1 * u + p2 * u * u)) * inv_s,
                        -(p1 + 2.0 * p2 * u) * inv_s,
                        inv_s,
                        -inv_s,
                        -u * inv_s,
                        -(u * u) * inv_s,
                    ),
                    CurveKind::Circle => {
                        let du = u - p0;
                        let dzc = pt[2] - p1;
                        let rho = du.hypot(dzc);
                        if rho > 1e-12 {
                            (
                                (rho - p2) * inv_s,
                                (du / rho) * inv_s,
                                (dzc / rho) * inv_s,
                                -(du / rho) * inv_s,
                                -(dzc / rho) * inv_s,
                                -inv_s,
                            )
                        } else {
                            ((rho - p2) * inv_s, 0.0, 0.0, 0.0, 0.0, -inv_s)
                        }
                    }
                    CurveKind::Catenary => {
                        let (cf, df_ddu, df_dk) = catenary_term(p2, u - p0);
                        (
                            (pt[2] - (p1 + cf)) * inv_s,
                            -df_ddu * inv_s,
                            inv_s,
                            df_ddu * inv_s,
                            -inv_s,
                            -df_dk * inv_s,
                        )
                    }
                };
                let mut e_pr = Vec::with_capacity(11);
                if let (Some([th, u0, u1]), Some(l)) = (cv.plane, pl_len) {
                    if l > 1e-9 {
                        let vl = v / l;
                        add_ent(&mut e_pr, point_offset + 3 * r, dr_du * tang[0]);
                        add_ent(&mut e_pr, point_offset + 3 * r + 1, dr_du * tang[1]);
                        add_ent(&mut e_pr, point_offset + 3 * th, -dr_du * tang[0]);
                        add_ent(&mut e_pr, point_offset + 3 * th + 1, -dr_du * tang[1]);
                        add_ent(&mut e_pr, point_offset + 3 * u1, dr_du * vl * norm2[0]);
                        add_ent(&mut e_pr, point_offset + 3 * u1 + 1, dr_du * vl * norm2[1]);
                        add_ent(&mut e_pr, point_offset + 3 * u0, -dr_du * vl * norm2[0]);
                        add_ent(&mut e_pr, point_offset + 3 * u0 + 1, -dr_du * vl * norm2[1]);
                    }
                } else {
                    let off = self.problem.curve_off[ci];
                    add_ent(&mut e_pr, point_offset + 3 * r, dr_du * tang[0]);
                    add_ent(&mut e_pr, point_offset + 3 * r + 1, dr_du * tang[1]);
                    add_ent(&mut e_pr, off, dr_du * v);
                }
                add_ent(&mut e_pr, point_offset + 3 * r + 2, dr_dz);
                add_ent(&mut e_pr, poff, dp0);
                add_ent(&mut e_pr, poff + 1, dp1);
                add_ent(&mut e_pr, poff + 2, dp2);
                out.push(rp, e_pr, Class::Curve, || cv.name.clone());
            }
        }
    }
    pub(super) fn bays(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        for (bi, bay) in scene.bays.iter().enumerate() {
            let bo = self.problem.bayo + 6 * bi;
            let orig = [params[bo], params[bo + 1], params[bo + 2]];
            let (sa, ca) = params[bo + 3].sin_cos();
            let (se, ce) = params[bo + 4].sin_cos();
            let dir = [ce * ca, ce * sa, se];
            let dd_daz = [-ce * sa, ce * ca, 0.0];
            let dd_del = [-se * ca, -se * sa, ce];
            let pitch = params[bo + 5];
            let inv_s = 1.0 / bay.sigma;
            for (&r, &ik) in bay.refs.iter().zip(&bay.indices) {
                let pt = self.problem.at(params, r);
                let q = add(&orig, &dir, ik * pitch);
                for k in 0..3 {
                    let mut ent = Vec::with_capacity(5);
                    add_ent(&mut ent, point_offset + 3 * r + k, inv_s);
                    add_ent(&mut ent, bo + k, -inv_s);
                    add_ent(&mut ent, bo + 3, -ik * pitch * dd_daz[k] * inv_s);
                    add_ent(&mut ent, bo + 4, -ik * pitch * dd_del[k] * inv_s);
                    add_ent(&mut ent, bo + 5, -ik * dir[k] * inv_s);
                    out.push((pt[k] - q[k]) * inv_s, ent, Class::Bay, || bay.name.clone());
                }
            }
            if let Some(pk) = bay.pitch {
                let inv_ps = 1.0 / bay.pitch_sigma;
                out.push((pitch - pk) * inv_ps, vec![(bo + 5, inv_ps)], Class::Scale, || {
                    format!("bay pitch {}", bay.name)
                });
            }
        }
    }
}
fn add_ent(ent: &mut Vec<(usize, f64)>, idx: usize, val: f64) {
    if val == 0.0 {
        return;
    }
    if let Some(e) = ent.iter_mut().find(|(k, _)| *k == idx) {
        e.1 += val;
    } else {
        ent.push((idx, val));
    }
}
