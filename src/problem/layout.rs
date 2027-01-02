//! Allocate parameter blocks, seed their values and determine Schur coupling.

use super::{catenary_term, eval_cylinder_limb, wp_project, Compiled, CurveKind, Problem, Start, ViewPrior};
use crate::geom::*;
use crate::linalg::{solve_small, sym_eig, SchurPartition};

impl Problem {
    pub fn build(c: &Compiled, st: &Start, fov_guess: Option<f64>) -> Problem {
        let nv = c.nv();
        let n = c.n();
        let xo = 7 * nv;
        let ro = xo + 3 * n;
        let dto = ro + c.circles.len();
        let ko = dto + 2 * c.datums.len();
        let mut kidx = vec![];
        let mut kn = 0;
        for k in &c.k1 {
            kidx.push(k.map(|_| {
                kn += 1;
                ko + kn - 1
            }));
        }
        let ao = ko + kn;
        let mut azidx = vec![];
        let mut an = 0;
        for ci in &c.circles {
            if ci.vertical {
                azidx.push(Some(ao + an));
                an += 1;
            } else {
                azidx.push(None);
            }
        }
        let suno = ao + an;
        let mut cur = suno + 2 * c.sun_groups.len();
        let mut curve_off = Vec::with_capacity(c.curves.len());
        let mut curve_ref_xy = Vec::with_capacity(c.curves.len());
        for cv in &c.curves {
            curve_off.push(cur);
            cur += if cv.plane.is_some() { 3 } else { 5 };
            let m = cv.refs.len().max(1) as f64;
            let mx = cv.refs.iter().map(|&r| st.x[r][0]).sum::<f64>() / m;
            let my = cv.refs.iter().map(|&r| st.x[r][1]).sum::<f64>() / m;
            curve_ref_xy.push([mx, my]);
        }
        let bayo = cur;
        cur += 6 * c.bays.len();
        let mut cyl_xy_idx = Vec::with_capacity(c.cylinders.len());
        let mut cyl_rad_idx = Vec::with_capacity(c.cylinders.len());
        for cy in &c.cylinders {
            if let Some(point) = cy.axis_point {
                cyl_xy_idx.push(xo + 3 * point);
                cyl_rad_idx.push(cur);
                cur += 1;
            } else {
                cyl_xy_idx.push(cur);
                cyl_rad_idx.push(cur + 2);
                cur += 3;
            }
        }
        let p = cur;
        let scene_mid = if st.x.is_empty() {
            [0.0; 3]
        } else {
            st.x.iter().fold([0.0; 3], |s, pt| add(&s, pt, 1.0 / st.x.len() as f64))
        };
        let t0: Vec<V3> = (0..nv)
            .map(|v| {
                let rs: Vec<usize> = c.seen[v].keys().copied().collect();
                if rs.is_empty() {
                    scene_mid
                } else {
                    rs.iter().fold([0.0; 3], |s, r| add(&s, &st.x[*r], 1.0 / rs.len() as f64))
                }
            })
            .collect();
        let mut r0 = vec![];
        let mut start = vec![0.0; p];
        let mut prior = vec![];
        for v in 0..nv {
            let sp = &c.specs[v];
            let [w, h] = c.sizes[v];
            let f0 = sp.fov_deg.map(|fov| w / 2.0 / (fov / 2.0 / RAD).tan());
            if let Some(cams) = &st.cams {
                let cam = &cams[v];
                let rt = mv3(&cam.r, &t0[v]);
                let range = cam.t[2] + rt[2];
                r0.push(cam.r);
                start[7 * v + 3] = cam.t[0] + rt[0] - (cam.cx - w / 2.0) * range / cam.f;
                start[7 * v + 4] = cam.t[1] + rt[1] - (cam.cy - h / 2.0) * range / cam.f;
                start[7 * v + 5] = (cam.f / range.max(1e-6)).ln();
                start[7 * v + 6] = range.max(1e-6).ln();
                prior.push(ViewPrior {
                    lr: sp.range_m.unwrap_or(range).ln(),
                    sigma: sp.range_sigma.unwrap_or(0.5),
                    lf: f0.map(|f| f.ln()),
                    f_sigma: sp.fov_deg.map(|fd| sp.fov_sigma_deg.unwrap_or(fd * 0.05) / fd).unwrap_or(1.0),
                    has_explicit_range: sp.range_m.is_some(),
                });
                continue;
            }
            let wp = &st.wps[v];
            let firm = sp.firm_fov().map(|fov| w / 2.0 / (fov / 2.0 / RAD).tan());
            let guess = if firm.is_none() && sp.range_m.is_none() {
                fov_guess.or(sp.fov_deg).map(|g| w / 2.0 / (g / 2.0 / RAD).tan() / wp.s)
            } else {
                None
            };
            let range = st
                .ranges
                .as_ref()
                .map(|r| r[v])
                .unwrap_or_else(|| firm.map(|f| f / wp.s).or(guess).or(sp.range_m).unwrap_or(600.0));
            let pt = wp_project(wp, &t0[v]);
            r0.push(wp.r);
            start[7 * v + 3] = (pt[0] - w / 2.0) / wp.s;
            start[7 * v + 4] = (pt[1] - h / 2.0) / wp.s;
            start[7 * v + 5] = wp.s.ln();
            start[7 * v + 6] = range.ln();
            let lr = sp.range_m.unwrap_or(range);
            prior.push(ViewPrior {
                lr: lr.ln(),
                sigma: sp.range_sigma.unwrap_or(0.5),
                lf: f0.map(|f| f.ln()),
                f_sigma: sp.fov_deg.map(|fd| sp.fov_sigma_deg.unwrap_or(fd * 0.05) / fd).unwrap_or(1.0),
                has_explicit_range: sp.range_m.is_some(),
            });
        }
        for (r, pt) in st.x.iter().enumerate() {
            start[xo + 3 * r..xo + 3 * r + 3].copy_from_slice(pt);
        }
        for (i, rad) in st.radii.iter().enumerate() {
            start[ro + i] = *rad;
        }
        let mut yaw_ref = c.x_axis;
        if yaw_ref.is_none() {
            let o = st.x[c.origin_ref];
            let mut far = 0.0;
            for (r, pt) in st.x.iter().enumerate() {
                let d = (pt[0] - o[0]).hypot(pt[1] - o[1]);
                if d > far {
                    far = d;
                    yaw_ref = Some(r);
                }
            }
        }
        let yaw0 = yaw_ref.map(|r| st.x[r][1].atan2(st.x[r][0])).unwrap_or(0.0);
        let mut orphans: Vec<usize> = st.orphans.iter().copied().collect();
        orphans.sort();
        let mut loose: Vec<usize> = st.loose.iter().copied().collect();
        loose.sort();
        for (v, k) in kidx.iter().enumerate() {
            if let Some(i) = k {
                start[*i] =
                    st.cams.as_ref().map(|cs| cs[v].k1).filter(|x| *x != 0.0).unwrap_or(c.k1_fixed[v]);
            }
        }
        for (ci, az_opt) in azidx.iter().enumerate() {
            if let Some(i) = az_opt {
                let v0 = c.circles[ci].rims.first().map(|r| r.v).unwrap_or(0);
                let fwd = row(&r0[v0], 2);
                start[*i] = (-fwd[0]).atan2(fwd[1]);
            }
        }
        for g in 0..c.sun_groups.len() {
            let mut acc = [0.0; 3];
            let mut cnt = 0usize;
            for sh in &c.shadows {
                if sh.group != g {
                    continue;
                }
                let d = sub(&st.x[sh.top], &st.x[sh.tip]);
                let l = norm(&d);
                if l > 1e-6 {
                    acc = add(&acc, &d, 1.0 / l);
                    cnt += 1;
                }
            }
            if cnt > 0 && norm(&acc) > 1e-6 {
                let sv = unit(&acc);
                start[suno + 2 * g] = sv[1].atan2(sv[0]);
                let el = sv[2].clamp(-1.0, 1.0).asin();
                start[suno + 2 * g + 1] = if el > 1e-3 { el } else { 45.0 / RAD };
            } else {
                start[suno + 2 * g] = 0.0;
                start[suno + 2 * g + 1] = 45.0 / RAD;
            }
        }
        let fit_parabola_uz = |uz: &[V2]| -> [f64; 3] {
            let mut a = vec![vec![0.0; 3]; 3];
            let mut b = vec![0.0; 3];
            for &[u, z] in uz {
                let r = [1.0, u, u * u];
                for i in 0..3 {
                    b[i] += r[i] * z;
                    for j in 0..3 {
                        a[i][j] += r[i] * r[j];
                    }
                }
            }
            solve_small(&a, &b)
                .map(|s| [s[0], s[1], s[2]])
                .unwrap_or_else(|| [uz.iter().map(|q| q[1]).sum::<f64>() / uz.len().max(1) as f64, 0.0, 0.0])
        };
        for (ci, cv) in c.curves.iter().enumerate() {
            let pts: Vec<V3> = cv.refs.iter().map(|&r| st.x[r]).collect();
            let off = curve_off[ci];
            let (orig, tang) = if let Some([th, u0, u1]) = cv.plane {
                let pt = st.x[th];
                let dx = st.x[u1][0] - st.x[u0][0];
                let dy = st.x[u1][1] - st.x[u0][1];
                let l = dx.hypot(dy).max(1e-9);
                ([pt[0], pt[1]], [dx / l, dy / l])
            } else {
                let rxy = curve_ref_xy[ci];
                let mut cov2 = vec![vec![0.0; 2]; 2];
                for pt in &pts {
                    let dx = pt[0] - rxy[0];
                    let dy = pt[1] - rxy[1];
                    cov2[0][0] += dx * dx;
                    cov2[0][1] += dx * dy;
                    cov2[1][0] += dx * dy;
                    cov2[1][1] += dy * dy;
                }
                let (_, vecs) = sym_eig(&cov2);
                let mut t = [vecs[1][0], vecs[1][1]];
                let tn = t[0].hypot(t[1]);
                if tn > 1e-12 {
                    t = [t[0] / tn, t[1] / tn];
                } else {
                    t = [1.0, 0.0];
                }
                if t[0] < 0.0 || (t[0] == 0.0 && t[1] < 0.0) {
                    t = [-t[0], -t[1]];
                }
                start[off] = t[1].atan2(t[0]);
                start[off + 1] = 0.0;
                (rxy, t)
            };
            let uz: Vec<V2> = pts
                .iter()
                .map(|pt| [tang[0] * (pt[0] - orig[0]) + tang[1] * (pt[1] - orig[1]), pt[2]])
                .collect();
            let poff = off + if cv.plane.is_some() { 0 } else { 2 };
            let par = fit_parabola_uz(&uz);
            match cv.kind {
                CurveKind::Parabola => {
                    start[poff] = par[0];
                    start[poff + 1] = par[1];
                    start[poff + 2] = par[2];
                }
                CurveKind::Circle => {
                    let mut a = vec![vec![0.0; 3]; 3];
                    let mut b = vec![0.0; 3];
                    for &[u, z] in &uz {
                        let r = [2.0 * u, 2.0 * z, 1.0];
                        let rhs = u * u + z * z;
                        for i in 0..3 {
                            b[i] += r[i] * rhs;
                            for j in 0..3 {
                                a[i][j] += r[i] * r[j];
                            }
                        }
                    }
                    let mut init = if let Some(s) = solve_small(&a, &b) {
                        let r2 = s[0] * s[0] + s[1] * s[1] + s[2];
                        if r2 > 1e-6 && r2.is_finite() {
                            [s[0], s[1], r2.sqrt()]
                        } else {
                            let mu = uz.iter().map(|q| q[0]).sum::<f64>() / uz.len().max(1) as f64;
                            let mz = uz.iter().map(|q| q[1]).sum::<f64>() / uz.len().max(1) as f64;
                            [mu, mz - 10.0, 10.0]
                        }
                    } else if par[2].abs() > 1e-6 {
                        let u0 = -par[1] / (2.0 * par[2]);
                        let z_v = par[0] - par[1] * par[1] / (4.0 * par[2]);
                        let rad = 1.0 / (2.0 * par[2].abs());
                        let z0 = z_v + if par[2] < 0.0 { -rad } else { rad };
                        [u0, z0, rad]
                    } else {
                        let mu = uz.iter().map(|q| q[0]).sum::<f64>() / uz.len().max(1) as f64;
                        let mz = uz.iter().map(|q| q[1]).sum::<f64>() / uz.len().max(1) as f64;
                        [mu, mz - 10.0, 10.0]
                    };
                    let (ref_p, _) = lm_small(
                        &init,
                        &|q: &[f64]| {
                            uz.iter().map(|&[u, z]| (u - q[0]).hypot(z - q[1]) - q[2].abs()).collect()
                        },
                        30,
                    );
                    init = [ref_p[0], ref_p[1], ref_p[2].abs().max(0.05)];
                    start[poff] = init[0];
                    start[poff + 1] = init[1];
                    start[poff + 2] = init[2];
                }
                CurveKind::Catenary => {
                    let mu = uz.iter().map(|q| q[0]).sum::<f64>() / uz.len().max(1) as f64;
                    let mz = uz.iter().map(|q| q[1]).sum::<f64>() / uz.len().max(1) as f64;
                    let init = if par[2].abs() > 1e-6 {
                        let u0 = -par[1] / (2.0 * par[2]);
                        let z_v = par[0] - par[1] * par[1] / (4.0 * par[2]);
                        [u0, z_v, 2.0 * par[2]]
                    } else {
                        [mu, mz, 0.0]
                    };
                    let (ref_p, _) = lm_small(
                        &init,
                        &|q: &[f64]| {
                            uz.iter().map(|&[u, z]| z - (q[1] + catenary_term(q[2], u - q[0]).0)).collect()
                        },
                        30,
                    );
                    start[poff] = ref_p[0];
                    start[poff + 1] = ref_p[1];
                    start[poff + 2] = ref_p[2];
                }
            }
        }
        for (bi, bay) in c.bays.iter().enumerate() {
            let m = bay.refs.len() as f64;
            let im = bay.indices.iter().sum::<f64>() / m;
            let pm = bay.refs.iter().fold([0.0; 3], |s, &r| add(&s, &st.x[r], 1.0 / m));
            let den: f64 = bay.indices.iter().map(|&i| (i - im).powi(2)).sum();
            let mut v = [0.0; 3];
            if den > 1e-9 {
                for (&r, &idx) in bay.refs.iter().zip(&bay.indices) {
                    let pt = st.x[r];
                    for k in 0..3 {
                        v[k] += (idx - im) * (pt[k] - pm[k]) / den;
                    }
                }
            }
            let o = add(&pm, &v, -im);
            let vn = norm(&v);
            let (pitch0, dir) = if vn > 1e-6 {
                (vn, [v[0] / vn, v[1] / vn, v[2] / vn])
            } else {
                (bay.pitch.unwrap_or(1.0), [1.0, 0.0, 0.0])
            };
            let bo = bayo + 6 * bi;
            start[bo] = o[0];
            start[bo + 1] = o[1];
            start[bo + 2] = o[2];
            start[bo + 3] = dir[1].atan2(dir[0]);
            start[bo + 4] = dir[2].clamp(-1.0, 1.0).asin();
            start[bo + 5] = pitch0;
        }
        let cams_init: Vec<Camera> = (0..nv)
            .map(|v| {
                let r = r0[v];
                let range = start[7 * v + 6].exp();
                let rt = mv3(&r, &t0[v]);
                let [w, h] = c.sizes[v];
                Camera {
                    f: start[7 * v + 5].exp() * range,
                    cx: w / 2.0,
                    cy: h / 2.0,
                    r,
                    t: [start[7 * v + 3] - rt[0], start[7 * v + 4] - rt[1], range - rt[2]],
                    k1: kidx[v].map(|i| start[i]).unwrap_or(c.k1_fixed[v]),
                }
            })
            .collect();
        let mut cyl_limb_flip = Vec::with_capacity(c.cylinders.len());
        for (cyi, cy) in c.cylinders.iter().enumerate() {
            if cy.limbs.is_empty() {
                // seed_silhouettes places this cylinder once the problem exists.
                start[cyl_rad_idx[cyi]] = cy.diameter.map_or(1.0, |d| 0.5 * d);
                cyl_limb_flip.push(vec![]);
                continue;
            }
            let mut limb_rays: Vec<(V3, V2, f64, usize)> = vec![];
            for limb in &cy.limbs {
                let cam = &cams_init[limb.v];
                let eye = cam.center();
                let lm =
                    [0.5 * (limb.left[0][0] + limb.left[1][0]), 0.5 * (limb.left[0][1] + limb.left[1][1])];
                let rm = [
                    0.5 * (limb.right[0][0] + limb.right[1][0]),
                    0.5 * (limb.right[0][1] + limb.right[1][1]),
                ];
                let dl = cam.ray(&lm);
                let dr = cam.ray(&rm);
                let nlh = dl[0].hypot(dl[1]).max(1e-9);
                let nrh = dr[0].hypot(dr[1]).max(1e-9);
                let hl = [dl[0] / nlh, dl[1] / nlh];
                let hr = [dr[0] / nrh, dr[1] / nrh];
                let cos2 = (hl[0] * hr[0] + hl[1] * hr[1]).clamp(-1.0, 1.0);
                let theta = 0.5 * cos2.acos();
                let su = [hl[0] + hr[0], hl[1] + hr[1]];
                let sn = su[0].hypot(su[1]).max(1e-9);
                limb_rays.push((eye, [su[0] / sn, su[1] / sn], theta.sin().max(1e-4), limb.v));
            }
            let (cx, cy_y, rad) = if let Some(ar) = cy.axis_point {
                let cx = st.x[ar][0];
                let cy_y = st.x[ar][1];
                let rad = cy.diameter.map(|d| 0.5 * d).unwrap_or_else(|| {
                    let rs: Vec<f64> = limb_rays
                        .iter()
                        .map(|(eye, _, sth, _)| (cx - eye[0]).hypot(cy_y - eye[1]) * sth)
                        .collect();
                    (rs.iter().sum::<f64>() / rs.len().max(1) as f64).max(0.05)
                });
                (cx, cy_y, rad)
            } else {
                let mut tri: Option<V2> = None;
                if limb_rays.len() >= 2 {
                    let (mut a00, mut a01, mut a11, mut b0, mut b1) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    for (eye, u, _, _) in &limb_rays {
                        let nx = -u[1];
                        let ny = u[0];
                        let rhs = nx * eye[0] + ny * eye[1];
                        a00 += nx * nx;
                        a01 += nx * ny;
                        a11 += ny * ny;
                        b0 += nx * rhs;
                        b1 += ny * rhs;
                    }
                    let det = a00 * a11 - a01 * a01;
                    if det > 1e-4 {
                        let q = [(a11 * b0 - a01 * b1) / det, (a00 * b1 - a01 * b0) / det];
                        if limb_rays
                            .iter()
                            .all(|(eye, u, _, _)| (q[0] - eye[0]) * u[0] + (q[1] - eye[1]) * u[1] > 0.0)
                        {
                            tri = Some(q);
                        }
                    }
                }
                if let Some(q) = tri {
                    let rad = cy.diameter.map(|d| 0.5 * d).unwrap_or_else(|| {
                        let rs: Vec<f64> = limb_rays
                            .iter()
                            .map(|(eye, _, sth, _)| (q[0] - eye[0]).hypot(q[1] - eye[1]) * sth)
                            .collect();
                        (rs.iter().sum::<f64>() / rs.len().max(1) as f64).max(0.05)
                    });
                    (q[0], q[1], rad)
                } else {
                    let (eye, u, sth, v0) = limb_rays[0];
                    if let Some(d) = cy.diameter {
                        let rad = 0.5 * d;
                        let dist = rad / sth;
                        (eye[0] + dist * u[0], eye[1] + dist * u[1], rad)
                    } else {
                        let dist = (t0[v0][0] - eye[0]).hypot(t0[v0][1] - eye[1]).max(1.0);
                        (eye[0] + dist * u[0], eye[1] + dist * u[1], (dist * sth).max(0.05))
                    }
                }
            };
            if cy.axis_point.is_none() {
                let xyi = cyl_xy_idx[cyi];
                start[xyi] = cx;
                start[xyi + 1] = cy_y;
            }
            start[cyl_rad_idx[cyi]] = rad.max(0.01);
            let mut flips = Vec::with_capacity(cy.limbs.len());
            for limb in &cy.limbs {
                let e0 = eval_cylinder_limb(&cams_init[limb.v], cx, cy_y, rad, limb, false, c.click);
                let e1 = eval_cylinder_limb(&cams_init[limb.v], cx, cy_y, rad, limb, true, c.click);
                let s0: f64 = e0.iter().map(|x| x * x).sum();
                let s1: f64 = e1.iter().map(|x| x * x).sum();
                flips.push(s1 < s0);
            }
            cyl_limb_flip.push(flips);
        }
        let partition = Self::make_partition(c, xo, p, yaw_ref, &orphans, &loose);
        let mut prob = Problem {
            r0,
            t0,
            start,
            prior,
            orphans,
            loose,
            yaw_ref,
            yaw0,
            xo,
            ro,
            dto,
            kidx,
            azidx,
            suno,
            curve_off,
            curve_ref_xy,
            bayo,
            cyl_xy_idx,
            cyl_rad_idx,
            cyl_limb_flip,
            cyl_sides: vec![],
            p,
            weights: vec![],
            partition,
        };
        let mut start = std::mem::take(&mut prob.start);
        prob.seed_edge_points(c, &mut start, &cams_init);
        prob.seed_silhouettes(c, &mut start, &cams_init);
        prob.start = start;
        prob
    }

    pub(crate) fn make_partition(
        c: &Compiled,
        xo: usize,
        p: usize,
        yaw_ref: Option<usize>,
        orphans: &[usize],
        loose: &[usize],
    ) -> SchurPartition {
        let mut coupled = vec![false; c.n()];
        let mut mark = |r: usize| {
            if r < coupled.len() {
                coupled[r] = true;
            }
        };
        mark(c.origin_ref);
        mark(c.datum_ref);
        if let Some(y) = yaw_ref {
            mark(y);
        }
        for ci in &c.circles {
            mark(ci.r);
        }
        for lv in &c.levels {
            for &r in &lv.refs {
                mark(r);
            }
        }
        for &(a, b, _) in &c.verticals {
            mark(a);
            mark(b);
        }
        for b in &c.bars {
            mark(b.a);
            mark(b.b);
        }
        for rc in &c.rects {
            for &r in &rc.pts {
                mark(r);
            }
        }
        for cp in &c.coplanar {
            for &r in &cp.refs {
                mark(r);
            }
        }
        for &[a, b, cc] in &c.angles {
            mark(a);
            mark(b);
            mark(cc);
        }
        for &[a, b, cc] in &c.angles_3d {
            mark(a);
            mark(b);
            mark(cc);
        }
        for pl in &c.planes {
            mark(pl.through);
            mark(pl.u0);
            mark(pl.u1);
            for &r in &pl.refs {
                mark(r);
            }
        }
        for pr in &c.parallel {
            mark(pr.a[0]);
            mark(pr.a[1]);
            mark(pr.b[0]);
            mark(pr.b[1]);
        }
        for pr in &c.equal {
            mark(pr.a[0]);
            mark(pr.a[1]);
            mark(pr.b[0]);
            mark(pr.b[1]);
        }
        for &r in &c.unpicked {
            mark(r);
        }
        for sh in &c.shadows {
            mark(sh.top);
            mark(sh.tip);
        }
        for cv in &c.curves {
            for &r in &cv.refs {
                mark(r);
            }
            if let Some([th, u0, u1]) = cv.plane {
                mark(th);
                mark(u0);
                mark(u1);
            }
        }
        for bay in &c.bays {
            for &r in &bay.refs {
                mark(r);
            }
        }
        for cy in &c.cylinders {
            if let Some(ar) = cy.axis_point {
                mark(ar);
            }
        }
        for r in c.factor_points() {
            mark(r);
        }
        if !c.abs_z {
            for &r in orphans {
                mark(r);
            }
            for &r in loose {
                mark(r);
            }
        }
        let ind: Vec<[usize; 3]> = (0..c.n())
            .filter(|&r| !coupled[r])
            .map(|r| [xo + 3 * r, xo + 3 * r + 1, xo + 3 * r + 2])
            .collect();
        SchurPartition::new(p, &ind)
    }

    pub fn param_label(&self, c: &Compiled, k: usize) -> String {
        let nv = c.nv();
        if k < self.xo {
            let v = k / 7;
            let comp = ["rx", "ry", "rz", "tx", "ty", "logScale", "logRange"][k % 7];
            return format!("cam {}:{}", c.views[v], comp);
        }
        if k < self.ro {
            let d = k - self.xo;
            let r = d / 3;
            let comp = ["x", "y", "z"][d % 3];
            return format!("pt {}.{}", c.refs[r], comp);
        }
        if k < self.dto {
            return format!("circle {}.r", c.circles[k - self.ro].name);
        }
        let d_end = self.dto + 2 * c.datums.len();
        if k < d_end {
            let d = (k - self.dto) / 2;
            let comp = if (k - self.dto) % 2 == 0 { "dx" } else { "dy" };
            return format!("datum {}.{}", c.datums[d].0, comp);
        }
        for v in 0..nv {
            if self.kidx[v] == Some(k) {
                return format!("cam {}:k1", c.views[v]);
            }
        }
        for (ci, a) in self.azidx.iter().enumerate() {
            if *a == Some(k) {
                return format!("circle {}.az", c.circles[ci].name);
            }
        }
        let sun_end = self.suno + 2 * c.sun_groups.len();
        if k >= self.suno && k < sun_end {
            let g = (k - self.suno) / 2;
            let comp = if (k - self.suno) % 2 == 0 { "az" } else { "el" };
            return format!("sun {}.{}", c.sun_groups[g], comp);
        }
        for (ci, cv) in c.curves.iter().enumerate() {
            let off = self.curve_off[ci];
            let sz = if cv.plane.is_some() { 3 } else { 5 };
            if k >= off && k < off + sz {
                let d = k - off;
                let comp = if cv.plane.is_none() && d < 2 {
                    ["phi", "d"][d]
                } else {
                    let pd = if cv.plane.is_some() { d } else { d - 2 };
                    match cv.kind {
                        CurveKind::Parabola => ["a", "b", "c"][pd],
                        CurveKind::Circle => ["u0", "z0", "r"][pd],
                        CurveKind::Catenary => ["u0", "zApex", "k"][pd],
                    }
                };
                return format!("curve {}.{}", cv.name, comp);
            }
        }
        let bay_end = self.bayo + 6 * c.bays.len();
        if k >= self.bayo && k < bay_end {
            let bi = (k - self.bayo) / 6;
            let comp = ["ox", "oy", "oz", "az", "el", "pitch"][(k - self.bayo) % 6];
            return format!("bay {}.{}", c.bays[bi].name, comp);
        }
        for (cyi, cy) in c.cylinders.iter().enumerate() {
            if cy.axis_point.is_none() {
                let xyi = self.cyl_xy_idx[cyi];
                if k == xyi {
                    return format!("cylinder {}.cx", cy.name);
                }
                if k == xyi + 1 {
                    return format!("cylinder {}.cy", cy.name);
                }
            }
            if k == self.cyl_rad_idx[cyi] {
                return format!("cylinder {}.r", cy.name);
            }
        }
        format!("p[{k}]")
    }

    pub fn as_start(&self, c: &Compiled, p: &[f64], notes: &[String]) -> Start {
        let cams: Vec<Camera> = (0..c.nv()).map(|v| self.cam(c, p, v)).collect();
        Start {
            wps: vec![],
            x: (0..c.n()).map(|r| self.at(p, r)).collect(),
            radii: (0..c.circles.len()).map(|i| p[self.ro + i]).collect(),
            orphans: self.orphans.iter().copied().collect(),
            loose: self.loose.iter().copied().collect(),
            notes: notes.to_vec(),
            ranges: None,
            cams: Some(cams),
        }
    }
}
