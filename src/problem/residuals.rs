//! Evaluate the objective without building a Jacobian.
//! Keep factor ordering and whitening aligned with linearize.rs.

use super::{
    catenary_term, eval_cylinder_limb, plane_normal, sun_basis, sun_vec, Class, Compiled, CurveKind, Label,
    Problem, RectOrient, LOOSE_M, RIM_SPREAD, RING, TAU,
};
use crate::geom::*;
use crate::linalg::sym_eig;

impl Problem {
    pub fn residuals(&self, c: &Compiled, p: &[f64], mut labels: Option<&mut Vec<Label>>) -> Vec<f64> {
        let mut out: Vec<f64> = Vec::with_capacity(2 * c.obs.len() + 64);
        let lab = |l: &mut Option<&mut Vec<Label>>, k: usize, class: Class, item: &dyn Fn() -> String| {
            if let Some(l) = l.as_deref_mut() {
                let s = item();
                for _ in 0..k {
                    l.push(Label { class, item: s.clone() });
                }
            }
        };
        let cams: Vec<Camera> = (0..c.nv()).map(|v| self.cam(c, p, v)).collect();
        let centers: Vec<V3> = cams.iter().map(|k| k.center()).collect();
        let xo = self.xo;
        for o in &c.obs {
            let (q, z) = cams[o.v].project(&self.at(p, o.r));
            if (z.is_nan() || z <= 1e-4) || !q[0].is_finite() || !q[1].is_finite() {
                let pen = 1e4 * (1.0 - z.min(0.0));
                out.push(pen);
                out.push(pen);
            } else {
                out.extend(o.residual(q));
            }
            lab(&mut labels, 2, Class::Click, &|| format!("{}@{}", c.refs[o.r], c.views[o.v]));
        }
        for (ci, circ) in c.circles.iter().enumerate() {
            let rad = p[self.ro + ci];
            let ctr = self.at(p, circ.r);
            for rim in &circ.rims {
                let cam = &cams[rim.v];
                let ring: Vec<V2> = (0..RING)
                    .map(|k| {
                        cam.project(&self.circle_point(p, ci, &ctr, rad, k as f64 * TAU / RING as f64)).0
                    })
                    .collect();
                let mut around = [0.0, 0.0];
                for q in &rim.pts {
                    let (pp, t) = self.eval_rim_point(
                        cam,
                        p,
                        crate::problem::RimGeometry { circle: ci, center: &ctr, radius: rad },
                        q,
                        &ring,
                    );
                    around[0] += t.cos() / rim.pts.len() as f64;
                    around[1] += t.sin() / rim.pts.len() as f64;
                    out.push((pp[0] - q[0]) / c.click);
                    out.push((pp[1] - q[1]) / c.click);
                }
                lab(&mut labels, 2 * rim.pts.len(), Class::Rim, &|| {
                    format!("{}@{}", circ.name, c.views[rim.v])
                });
                if rim.arc >= 200.0 {
                    let h = rim.arc / RAD / 2.0;
                    out.push((around[0].hypot(around[1]) - h.sin() / h - RIM_SPREAD).max(0.0) / 0.05);
                    lab(&mut labels, 1, Class::Rim, &|| {
                        format!("{} picked all round@{}", circ.name, c.views[rim.v])
                    });
                }
            }
        }
        let dz = if c.abs_z { 0.0 } else { p[xo + 3 * c.datum_ref + 2] };
        for l in &c.levels {
            let z0 = p[xo + 3 * l.refs[0] + 2];
            for r in &l.refs[1..] {
                out.push((p[xo + 3 * r + 2] - z0) / l.sigma);
            }
            lab(&mut labels, l.refs.len() - 1, Class::Level, &|| l.name.clone());
            if let Some(z) = l.z {
                if c.abs_z || Some(&l.name) != c.datum_name.as_ref() {
                    out.push((z0 - dz - z) / l.z_sigma);
                    lab(&mut labels, 1, Class::Level, &|| format!("{} z", l.name));
                }
            }
        }
        for &(a, b, s) in &c.verticals {
            out.push((p[xo + 3 * a] - p[xo + 3 * b]) / s);
            out.push((p[xo + 3 * a + 1] - p[xo + 3 * b + 1]) / s);
            lab(&mut labels, 2, Class::Vertical, &|| format!("{}-{}", c.refs[a], c.refs[b]));
        }
        for b in &c.bars {
            out.push((norm(&sub(&self.at(p, b.a), &self.at(p, b.b))) - b.l) / b.sigma);
            lab(&mut labels, 1, Class::Scale, &|| format!("bar {}", b.name));
        }
        for rc in &c.rects {
            let [p0, p1, p2, p3] = rc.pts;
            let diag = rc.w.hypot(rc.h);
            let sd = rc.w_sigma.hypot(rc.h_sigma);
            out.push((norm(&sub(&self.at(p, p1), &self.at(p, p0))) - rc.w) / rc.w_sigma);
            out.push((norm(&sub(&self.at(p, p2), &self.at(p, p3))) - rc.w) / rc.w_sigma);
            out.push((norm(&sub(&self.at(p, p2), &self.at(p, p1))) - rc.h) / rc.h_sigma);
            out.push((norm(&sub(&self.at(p, p3), &self.at(p, p0))) - rc.h) / rc.h_sigma);
            out.push((norm(&sub(&self.at(p, p2), &self.at(p, p0))) - diag) / sd);
            out.push((norm(&sub(&self.at(p, p3), &self.at(p, p1))) - diag) / sd);
            lab(&mut labels, 6, Class::Rect, &|| format!("rect {}", rc.name));
            let so = rc.w_sigma.min(rc.h_sigma).max(0.005);
            match rc.orient {
                RectOrient::Horizontal => {
                    let z0 = p[xo + 3 * p0 + 2];
                    for r in [p1, p2, p3] {
                        out.push((p[xo + 3 * r + 2] - z0) / so);
                    }
                    lab(&mut labels, 3, Class::Rect, &|| format!("rect {} level", rc.name));
                }
                RectOrient::Vertical => {
                    out.push((p[xo + 3 * p3] - p[xo + 3 * p0]) / so);
                    out.push((p[xo + 3 * p3 + 1] - p[xo + 3 * p0 + 1]) / so);
                    out.push((p[xo + 3 * p2] - p[xo + 3 * p1]) / so);
                    out.push((p[xo + 3 * p2 + 1] - p[xo + 3 * p1 + 1]) / so);
                    out.push((p[xo + 3 * p1 + 2] - p[xo + 3 * p0 + 2]) / so);
                    out.push((p[xo + 3 * p2 + 2] - p[xo + 3 * p3 + 2]) / so);
                    lab(&mut labels, 6, Class::Rect, &|| format!("rect {} vertical", rc.name));
                }
                RectOrient::Any => {}
            }
        }
        for cp in &c.coplanar {
            let k = cp.refs.len();
            let pts: Vec<V3> = cp.refs.iter().map(|&r| self.at(p, r)).collect();
            let mu = pts.iter().fold([0.0; 3], |s, q| add(&s, q, 1.0 / k as f64));
            let mut cov = vec![vec![0.0; 3]; 3];
            for q in &pts {
                let d = sub(q, &mu);
                for i in 0..3 {
                    for j in 0..3 {
                        cov[i][j] += d[i] * d[j];
                    }
                }
            }
            let (_, vecs) = sym_eig(&cov);
            let mut n = [vecs[0][0], vecs[0][1], vecs[0][2]];
            if n[2] < 0.0 || (n[2] == 0.0 && (n[1] < 0.0 || (n[1] == 0.0 && n[0] < 0.0))) {
                n = [-n[0], -n[1], -n[2]];
            }
            for q in &pts {
                out.push(dot(&n, &sub(q, &mu)) / cp.sigma);
            }
            lab(&mut labels, k, Class::Coplanar, &|| cp.name.clone());
        }
        for (i, circ) in c.circles.iter().enumerate() {
            if let Some(d) = circ.diameter {
                out.push((2.0 * p[self.ro + i] - d) / circ.sigma);
                lab(&mut labels, 1, Class::Scale, &|| format!("diameter {}", circ.name));
            }
        }
        let plan = |a: usize, b: usize| -> V2 {
            [p[xo + 3 * a] - p[xo + 3 * b], p[xo + 3 * a + 1] - p[xo + 3 * b + 1]]
        };
        for &[a, b, cc] in &c.angles {
            let u = plan(a, b);
            let w = plan(cc, b);
            out.push(
                (u[0] * w[0] + u[1] * w[1]) / (u[0].hypot(u[1]) * w[0].hypot(w[1])).max(1e-9) / c.angle_sigma,
            );
            lab(&mut labels, 1, Class::Angle, &|| format!("{}-{}-{}", c.refs[a], c.refs[b], c.refs[cc]));
        }
        for &[a, b, cc] in &c.angles_3d {
            let u = sub(&self.at(p, a), &self.at(p, b));
            let w = sub(&self.at(p, cc), &self.at(p, b));
            out.push(dot(&u, &w) / (norm(&u) * norm(&w)).max(1e-9) / c.angle_sigma);
            lab(&mut labels, 1, Class::Angle, &|| format!("3d {}-{}-{}", c.refs[a], c.refs[b], c.refs[cc]));
        }
        for pl in &c.planes {
            let nn = plane_normal(&self.at(p, pl.u0), &self.at(p, pl.u1)).unwrap_or([0.0, 0.0]);
            let a = self.at(p, pl.through);
            for r in &pl.refs {
                out.push((nn[0] * (p[xo + 3 * r] - a[0]) + nn[1] * (p[xo + 3 * r + 1] - a[1])) / pl.sigma);
            }
            lab(&mut labels, pl.refs.len(), Class::Plane, &|| pl.name.clone());
        }
        for pr in &c.parallel {
            let u = plan(pr.a[1], pr.a[0]);
            let w = plan(pr.b[1], pr.b[0]);
            let cr = (u[0] * w[1] - u[1] * w[0]) / (u[0].hypot(u[1]) * w[0].hypot(w[1])).max(1e-9);
            out.push(cr / (pr.sigma / RAD));
            lab(&mut labels, 1, Class::Parallel, &|| pr.name.clone());
        }
        for pr in &c.equal {
            let la = norm(&sub(&self.at(p, pr.a[0]), &self.at(p, pr.a[1])));
            let lb = norm(&sub(&self.at(p, pr.b[0]), &self.at(p, pr.b[1])));
            out.push((la - lb) / pr.sigma);
            lab(&mut labels, 1, Class::Equal, &|| pr.name.clone());
        }
        for sh in &c.shadows {
            let d = sub(&self.at(p, sh.top), &self.at(p, sh.tip));
            let l = norm(&d);
            let (_, e1, e2) = sun_basis(p[self.suno + 2 * sh.group], p[self.suno + 2 * sh.group + 1]);
            if l > 1e-12 {
                let dh = [d[0] / l, d[1] / l, d[2] / l];
                out.push(dot(&dh, &e1) / sh.sigma);
                out.push(dot(&dh, &e2) / sh.sigma);
            } else {
                out.push(0.0);
                out.push(0.0);
            }
            lab(&mut labels, 2, Class::Shadow, &|| {
                format!("{}-{}@{}", c.refs[sh.top], c.refs[sh.tip], c.sun_groups[sh.group])
            });
        }
        for (ci, cv) in c.curves.iter().enumerate() {
            let (orig, tang, norm2, d_pl) = self.curve_plane_basis(c, p, ci);
            let poff = self.curve_profile_off(c, ci);
            let (p0, p1, p2) = (p[poff], p[poff + 1], p[poff + 2]);
            let inv_s = 1.0 / cv.sigma;
            for &r in &cv.refs {
                let pt = self.at(p, r);
                let ex = pt[0] - orig[0];
                let ey = pt[1] - orig[1];
                let u = tang[0] * ex + tang[1] * ey;
                let v = norm2[0] * ex + norm2[1] * ey;
                out.push((v - d_pl) * inv_s);
                let rp = match cv.kind {
                    CurveKind::Parabola => (pt[2] - (p0 + p1 * u + p2 * u * u)) * inv_s,
                    CurveKind::Circle => ((u - p0).hypot(pt[2] - p1) - p2) * inv_s,
                    CurveKind::Catenary => (pt[2] - (p1 + catenary_term(p2, u - p0).0)) * inv_s,
                };
                out.push(rp);
            }
            lab(&mut labels, 2 * cv.refs.len(), Class::Curve, &|| cv.name.clone());
        }
        for (bi, bay) in c.bays.iter().enumerate() {
            let bo = self.bayo + 6 * bi;
            let orig = [p[bo], p[bo + 1], p[bo + 2]];
            let dir = sun_vec(p[bo + 3], p[bo + 4]);
            let pitch = p[bo + 5];
            let inv_s = 1.0 / bay.sigma;
            for (&r, &ik) in bay.refs.iter().zip(&bay.indices) {
                let pt = self.at(p, r);
                let q = add(&orig, &dir, ik * pitch);
                out.push((pt[0] - q[0]) * inv_s);
                out.push((pt[1] - q[1]) * inv_s);
                out.push((pt[2] - q[2]) * inv_s);
            }
            lab(&mut labels, 3 * bay.refs.len(), Class::Bay, &|| bay.name.clone());
            if let Some(pk) = bay.pitch {
                out.push((pitch - pk) / bay.pitch_sigma);
                lab(&mut labels, 1, Class::Scale, &|| format!("bay pitch {}", bay.name));
            }
        }
        for (cyi, cy) in c.cylinders.iter().enumerate() {
            let [cx, cy_y] = self.cyl_center_xy(c, p, cyi);
            let rad = p[self.cyl_rad_idx[cyi]];
            for (li, limb) in cy.limbs.iter().enumerate() {
                let es = eval_cylinder_limb(
                    &cams[limb.v],
                    cx,
                    cy_y,
                    rad,
                    limb,
                    self.cyl_limb_flip[cyi][li],
                    c.click,
                );
                out.extend_from_slice(&es);
                lab(&mut labels, 4, Class::Cylinder, &|| format!("{}@{}", cy.name, c.views[limb.v]));
            }
            if let Some(diam) = cy.diameter {
                out.push((2.0 * rad - diam) / cy.sigma);
                lab(&mut labels, 1, Class::Scale, &|| format!("diameter {}", cy.name));
            }
        }
        for (v, pts, sigma) in &c.horizons {
            let cam = &cams[*v];
            let dip = ((2.0 * (centers[*v][2] - dz).max(1.0)) / 6.371e6).sqrt() * 0.93;
            let rt = tr3(&cam.r);
            for q in pts {
                let d = mv3(&rt, &[(q[0] - cam.cx) / cam.f, (q[1] - cam.cy) / cam.f, 1.0]);
                out.push(((d[2] / norm(&d)).clamp(-1.0, 1.0).asin() + dip) / sigma);
            }
            lab(&mut labels, pts.len(), Class::Horizon, &|| c.views[*v].clone());
        }
        for (v, pr) in self.prior.iter().enumerate() {
            match pr.lf {
                Some(lf) => {
                    out.push((p[7 * v + 5] + p[7 * v + 6] - lf) / pr.f_sigma);
                    lab(&mut labels, 1, Class::Lens, &|| format!("fov {}", c.views[v]));
                    if pr.has_explicit_range {
                        out.push((p[7 * v + 6] - pr.lr) / pr.sigma);
                        lab(&mut labels, 1, Class::Lens, &|| format!("range {}", c.views[v]));
                    }
                }
                None => {
                    out.push((p[7 * v + 6] - pr.lr) / pr.sigma);
                    lab(&mut labels, 1, Class::Lens, &|| format!("range guess {}", c.views[v]));
                }
            }
        }
        for &(v, u, s) in &c.same_lens {
            out.push((p[7 * v + 5] + p[7 * v + 6] - p[7 * u + 5] - p[7 * u + 6]) / s);
            lab(&mut labels, 1, Class::Lens, &|| format!("same lens {}={}", c.views[v], c.views[u]));
        }
        for &(v, tilt, s) in &c.held {
            let fwd = row(&cams[v].r, 2);
            if tilt < s {
                out.push(fwd[0] / s.sin());
                out.push(fwd[1] / s.sin());
                lab(&mut labels, 2, Class::Tilt, &|| c.views[v].clone());
            } else {
                out.push((fwd[0].hypot(fwd[1]).atan2(-fwd[2]) - tilt) / s);
                lab(&mut labels, 1, Class::Tilt, &|| c.views[v].clone());
            }
        }
        for &r in &self.orphans {
            out.push((p[xo + 3 * r + 2] - dz) / 50.0);
            lab(&mut labels, 1, Class::Depth, &|| c.refs[r].clone());
        }
        for &r in &self.loose {
            out.push((p[xo + 3 * r + 2] - dz) / LOOSE_M);
            lab(&mut labels, 1, Class::Depth, &|| c.refs[r].clone());
        }
        let mut held_xy = std::collections::HashSet::new();
        let mut held_z = false;
        for k in &c.controls {
            let x = self.at(p, k.r);
            if let Some(xy) = k.xy {
                let s = k.datum.map(|d| [p[self.dto + 2 * d], p[self.dto + 2 * d + 1]]).unwrap_or([0.0, 0.0]);
                out.push((x[0] - xy[0] - s[0]) / k.sigma);
                out.push((x[1] - xy[1] - s[1]) / k.sigma);
                lab(&mut labels, 2, Class::Control, &|| c.refs[k.r].clone());
                held_xy.insert(k.r);
            }
            if let Some(z) = k.z {
                out.push((x[2] - z) / k.z_sigma);
                lab(&mut labels, 1, Class::Control, &|| c.refs[k.r].clone());
                held_z = true;
            }
        }
        for (d, (name, s)) in c.datums.iter().enumerate() {
            out.push(p[self.dto + 2 * d] / s);
            out.push(p[self.dto + 2 * d + 1] / s);
            lab(&mut labels, 2, Class::Datum, &|| name.clone());
        }
        for (v, k) in c.k1.iter().enumerate() {
            if let (Some(s), Some(i)) = (k, self.kidx[v]) {
                out.push((p[i] - c.k1_fixed[v]) / s);
                lab(&mut labels, 1, Class::Lens, &|| format!("distortion {}", c.views[v]));
            }
        }
        self.factor_residuals(c, p, &cams, &mut out, labels.as_deref_mut());
        if held_xy.is_empty() {
            out.push(p[xo + 3 * c.origin_ref] / 1e-3);
            out.push(p[xo + 3 * c.origin_ref + 1] / 1e-3);
            lab(&mut labels, 2, Class::Gauge, &|| "origin".into());
        }
        if !held_z {
            out.push(dz / 1e-3);
            lab(&mut labels, 1, Class::Gauge, &|| "datum".into());
        }
        if let Some(y) = self.yaw_ref.filter(|y| *y != c.origin_ref && held_xy.len() < 2) {
            out.push((-self.yaw0.sin() * p[xo + 3 * y] + self.yaw0.cos() * p[xo + 3 * y + 1]) / 1e-3);
            lab(&mut labels, 1, Class::Gauge, &|| "yaw".into());
        }
        if !self.weights.is_empty() {
            for (r, w) in out.iter_mut().zip(&self.weights) {
                *r *= w;
            }
        }
        out
    }
}
