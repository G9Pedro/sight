//! Metric constraints and relationships between world points.
use super::*;

impl Evaluation<'_> {
    fn plan_delta(&self, a: usize, b: usize) -> V2 {
        let params = self.parameters;
        let point_offset = self.problem.xo;
        [
            params[point_offset + 3 * a] - params[point_offset + 3 * b],
            params[point_offset + 3 * a + 1] - params[point_offset + 3 * b + 1],
        ]
    }

    fn distance_entries(&self, a: usize, b: usize, inv_s: f64) -> (f64, Vec<(usize, f64)>) {
        let params = self.parameters;
        let point_offset = self.problem.xo;
        let d = sub(&self.problem.at(params, a), &self.problem.at(params, b));
        let len = norm(&d);
        if len > 1e-12 {
            let u = [d[0] / len * inv_s, d[1] / len * inv_s, d[2] / len * inv_s];
            (
                len,
                vec![
                    (point_offset + 3 * a, u[0]),
                    (point_offset + 3 * a + 1, u[1]),
                    (point_offset + 3 * a + 2, u[2]),
                    (point_offset + 3 * b, -u[0]),
                    (point_offset + 3 * b + 1, -u[1]),
                    (point_offset + 3 * b + 2, -u[2]),
                ],
            )
        } else {
            (len, vec![])
        }
    }
    pub(super) fn levels_and_verticals(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        let dz = self.datum;
        let dz_idx = self.datum_index;
        for l in &scene.levels {
            let i0 = point_offset + 3 * l.refs[0] + 2;
            let z0 = params[i0];
            let inv_s = 1.0 / l.sigma;
            for &r in &l.refs[1..] {
                let ir = point_offset + 3 * r + 2;
                out.push((params[ir] - z0) * inv_s, vec![(ir, inv_s), (i0, -inv_s)], Class::Level, || {
                    l.name.clone()
                });
            }
            if let Some(z) = l.z {
                if scene.abs_z || Some(&l.name) != scene.datum_name.as_ref() {
                    let inv_zs = 1.0 / l.z_sigma;
                    let entries = if scene.abs_z {
                        vec![(i0, inv_zs)]
                    } else if i0 == dz_idx {
                        vec![]
                    } else {
                        vec![(i0, inv_zs), (dz_idx, -inv_zs)]
                    };
                    out.push((z0 - dz - z) * inv_zs, entries, Class::Level, || format!("{} z", l.name));
                }
            }
        }
        for &(a, b, s) in &scene.verticals {
            let inv_s = 1.0 / s;
            out.push(
                (params[point_offset + 3 * a] - params[point_offset + 3 * b]) * inv_s,
                vec![(point_offset + 3 * a, inv_s), (point_offset + 3 * b, -inv_s)],
                Class::Vertical,
                || format!("{}-{}", scene.refs[a], scene.refs[b]),
            );
            out.push(
                (params[point_offset + 3 * a + 1] - params[point_offset + 3 * b + 1]) * inv_s,
                vec![(point_offset + 3 * a + 1, inv_s), (point_offset + 3 * b + 1, -inv_s)],
                Class::Vertical,
                || format!("{}-{}", scene.refs[a], scene.refs[b]),
            );
        }
    }
    pub(super) fn distances_and_rectangles(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        for b in &scene.bars {
            let inv_s = 1.0 / b.sigma;
            let (len, ent) = self.distance_entries(b.a, b.b, inv_s);
            out.push((len - b.l) * inv_s, ent, Class::Scale, || format!("bar {}", b.name));
        }
        for rc in &scene.rects {
            let [p0, p1, p2, p3] = rc.pts;
            let diag = rc.w.hypot(rc.h);
            let sd = rc.w_sigma.hypot(rc.h_sigma);
            for &(a, b, target, sig) in &[
                (p1, p0, rc.w, rc.w_sigma),
                (p2, p3, rc.w, rc.w_sigma),
                (p2, p1, rc.h, rc.h_sigma),
                (p3, p0, rc.h, rc.h_sigma),
                (p2, p0, diag, sd),
                (p3, p1, diag, sd),
            ] {
                let inv_s = 1.0 / sig;
                let (len, ent) = self.distance_entries(a, b, inv_s);
                out.push((len - target) * inv_s, ent, Class::Rect, || format!("rect {}", rc.name));
            }
            let so = rc.w_sigma.min(rc.h_sigma).max(0.005);
            let inv_so = 1.0 / so;
            match rc.orient {
                RectOrient::Horizontal => {
                    let i0 = point_offset + 3 * p0 + 2;
                    for r in [p1, p2, p3] {
                        let ir = point_offset + 3 * r + 2;
                        out.push(
                            (params[ir] - params[i0]) * inv_so,
                            vec![(ir, inv_so), (i0, -inv_so)],
                            Class::Rect,
                            || format!("rect {} level", rc.name),
                        );
                    }
                }
                RectOrient::Vertical => {
                    for &(a, b, k) in
                        &[(p3, p0, 0), (p3, p0, 1), (p2, p1, 0), (p2, p1, 1), (p1, p0, 2), (p2, p3, 2)]
                    {
                        let ia = point_offset + 3 * a + k;
                        let ib = point_offset + 3 * b + k;
                        out.push(
                            (params[ia] - params[ib]) * inv_so,
                            vec![(ia, inv_so), (ib, -inv_so)],
                            Class::Rect,
                            || format!("rect {} vertical", rc.name),
                        );
                    }
                }
                RectOrient::Any => {}
            }
        }
    }
    pub(super) fn coplanarity_and_radii(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        for cp in &scene.coplanar {
            let k = cp.refs.len();
            let pts: Vec<V3> = cp.refs.iter().map(|&r| self.problem.at(params, r)).collect();
            let mu = pts.iter().fold([0.0; 3], |s, q| add(&s, q, 1.0 / k as f64));
            let ds: Vec<V3> = pts.iter().map(|q| sub(q, &mu)).collect();
            let mut cov = vec![vec![0.0; 3]; 3];
            for d in &ds {
                for i in 0..3 {
                    for j in 0..3 {
                        cov[i][j] += d[i] * d[j];
                    }
                }
            }
            let (vals, vecs) = sym_eig(&cov);
            let mut e0 = [vecs[0][0], vecs[0][1], vecs[0][2]];
            if e0[2] < 0.0 || (e0[2] == 0.0 && (e0[1] < 0.0 || (e0[1] == 0.0 && e0[0] < 0.0))) {
                e0 = [-e0[0], -e0[1], -e0[2]];
            }
            let e1 = [vecs[1][0], vecs[1][1], vecs[1][2]];
            let e2 = [vecs[2][0], vecs[2][1], vecs[2][2]];
            let inv_s = 1.0 / cp.sigma;
            let inv_k = 1.0 / k as f64;
            let zs: Vec<f64> = ds.iter().map(|d| dot(&e0, d)).collect();
            let u1s: Vec<f64> = ds.iter().map(|d| dot(&e1, d)).collect();
            let u2s: Vec<f64> = ds.iter().map(|d| dot(&e2, d)).collect();
            let d1 = vals[0] - vals[1];
            let d2 = vals[0] - vals[2];
            for i in 0..k {
                let mut ent = Vec::with_capacity(3 * k);
                for j in 0..k {
                    let base = if i == j { 1.0 - inv_k } else { -inv_k };
                    let mut g = [base * e0[0], base * e0[1], base * e0[2]];
                    if d1.abs() > 1e-12 {
                        let f1 = u1s[i] / d1;
                        for c_k in 0..3 {
                            g[c_k] += f1 * (u1s[j] * e0[c_k] + zs[j] * e1[c_k]);
                        }
                    }
                    if d2.abs() > 1e-12 {
                        let f2 = u2s[i] / d2;
                        for c_k in 0..3 {
                            g[c_k] += f2 * (u2s[j] * e0[c_k] + zs[j] * e2[c_k]);
                        }
                    }
                    let rj = cp.refs[j];
                    for (c_k, &gradient) in g.iter().enumerate() {
                        ent.push((point_offset + 3 * rj + c_k, gradient * inv_s));
                    }
                }
                out.push(zs[i] * inv_s, ent, Class::Coplanar, || cp.name.clone());
            }
        }
        for (i, circ) in scene.circles.iter().enumerate() {
            if let Some(d) = circ.diameter {
                let inv_s = 1.0 / circ.sigma;
                out.push(
                    (2.0 * params[self.problem.ro + i] - d) * inv_s,
                    vec![(self.problem.ro + i, 2.0 * inv_s)],
                    Class::Scale,
                    || format!("diameter {}", circ.name),
                );
            }
        }
    }
    pub(super) fn angles(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        let inv_as = 1.0 / scene.angle_sigma;
        for &[a, b, cc] in &scene.angles {
            let u = self.plan_delta(a, b);
            let w = self.plan_delta(cc, b);
            let lu = u[0].hypot(u[1]);
            let lw = w[0].hypot(w[1]);
            let den = (lu * lw).max(1e-9);
            let cos_t = (u[0] * w[0] + u[1] * w[1]) / den;
            let mut ent = Vec::with_capacity(6);
            if lu > 1e-9 && lw > 1e-9 {
                let uh = [u[0] / lu, u[1] / lu];
                let wh = [w[0] / lw, w[1] / lw];
                let du = [(wh[0] - cos_t * uh[0]) / lu * inv_as, (wh[1] - cos_t * uh[1]) / lu * inv_as];
                let dw = [(uh[0] - cos_t * wh[0]) / lw * inv_as, (uh[1] - cos_t * wh[1]) / lw * inv_as];
                ent.extend([
                    (point_offset + 3 * a, du[0]),
                    (point_offset + 3 * a + 1, du[1]),
                    (point_offset + 3 * cc, dw[0]),
                    (point_offset + 3 * cc + 1, dw[1]),
                    (point_offset + 3 * b, -(du[0] + dw[0])),
                    (point_offset + 3 * b + 1, -(du[1] + dw[1])),
                ]);
            }
            out.push(cos_t * inv_as, ent, Class::Angle, || {
                format!("{}-{}-{}", scene.refs[a], scene.refs[b], scene.refs[cc])
            });
        }
        for &[a, b, cc] in &scene.angles_3d {
            let u = sub(&self.problem.at(params, a), &self.problem.at(params, b));
            let w = sub(&self.problem.at(params, cc), &self.problem.at(params, b));
            let lu = norm(&u);
            let lw = norm(&w);
            let den = (lu * lw).max(1e-9);
            let cos_t = dot(&u, &w) / den;
            let mut ent = Vec::with_capacity(9);
            if lu > 1e-9 && lw > 1e-9 {
                let uh = [u[0] / lu, u[1] / lu, u[2] / lu];
                let wh = [w[0] / lw, w[1] / lw, w[2] / lw];
                for k in 0..3 {
                    let duk = (wh[k] - cos_t * uh[k]) / lu * inv_as;
                    let dwk = (uh[k] - cos_t * wh[k]) / lw * inv_as;
                    ent.push((point_offset + 3 * a + k, duk));
                    ent.push((point_offset + 3 * cc + k, dwk));
                    ent.push((point_offset + 3 * b + k, -(duk + dwk)));
                }
            }
            out.push(cos_t * inv_as, ent, Class::Angle, || {
                format!("3d {}-{}-{}", scene.refs[a], scene.refs[b], scene.refs[cc])
            });
        }
    }
    pub(super) fn planes_and_parallelism(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        let params = self.parameters;
        let point_offset = self.problem.xo;
        for pl in &scene.planes {
            let pu0 = self.problem.at(params, pl.u0);
            let pu1 = self.problem.at(params, pl.u1);
            let dx = pu1[0] - pu0[0];
            let dy = pu1[1] - pu0[1];
            let l = dx.hypot(dy);
            let (nn, tt) =
                if l > 1e-9 { ([-dy / l, dx / l], [dx / l, dy / l]) } else { ([0.0, 0.0], [0.0, 0.0]) };
            let a = self.problem.at(params, pl.through);
            let inv_s = 1.0 / pl.sigma;
            for &r in &pl.refs {
                let ex = params[point_offset + 3 * r] - a[0];
                let ey = params[point_offset + 3 * r + 1] - a[1];
                let res = (nn[0] * ex + nn[1] * ey) * inv_s;
                let mut ent = Vec::with_capacity(8);
                if l > 1e-9 {
                    let te = (tt[0] * ex + tt[1] * ey) / l;
                    let add_ent = |ent: &mut Vec<(usize, f64)>, idx: usize, val: f64| {
                        if let Some(e) = ent.iter_mut().find(|(k, _)| *k == idx) {
                            e.1 += val;
                        } else {
                            ent.push((idx, val));
                        }
                    };
                    add_ent(&mut ent, point_offset + 3 * r, nn[0] * inv_s);
                    add_ent(&mut ent, point_offset + 3 * r + 1, nn[1] * inv_s);
                    add_ent(&mut ent, point_offset + 3 * pl.through, -nn[0] * inv_s);
                    add_ent(&mut ent, point_offset + 3 * pl.through + 1, -nn[1] * inv_s);
                    add_ent(&mut ent, point_offset + 3 * pl.u1, -te * nn[0] * inv_s);
                    add_ent(&mut ent, point_offset + 3 * pl.u1 + 1, -te * nn[1] * inv_s);
                    add_ent(&mut ent, point_offset + 3 * pl.u0, te * nn[0] * inv_s);
                    add_ent(&mut ent, point_offset + 3 * pl.u0 + 1, te * nn[1] * inv_s);
                }
                out.push(res, ent, Class::Plane, || pl.name.clone());
            }
        }
        for pr in &scene.parallel {
            let u = self.plan_delta(pr.a[1], pr.a[0]);
            let w = self.plan_delta(pr.b[1], pr.b[0]);
            let lu = u[0].hypot(u[1]);
            let lw = w[0].hypot(w[1]);
            let inv_s = RAD / pr.sigma;
            let cr = (u[0] * w[1] - u[1] * w[0]) / (lu * lw).max(1e-9);
            let mut ent = Vec::with_capacity(8);
            if lu > 1e-9 && lw > 1e-9 {
                let uh = [u[0] / lu, u[1] / lu];
                let wh = [w[0] / lw, w[1] / lw];
                let du = [(wh[1] - cr * uh[0]) / lu * inv_s, (-wh[0] - cr * uh[1]) / lu * inv_s];
                let dw = [(-uh[1] - cr * wh[0]) / lw * inv_s, (uh[0] - cr * wh[1]) / lw * inv_s];
                let mut acc = |idx: usize, val: f64| {
                    if let Some(e) = ent.iter_mut().find(|(k, _)| *k == idx) {
                        e.1 += val;
                    } else {
                        ent.push((idx, val));
                    }
                };
                acc(point_offset + 3 * pr.a[1], du[0]);
                acc(point_offset + 3 * pr.a[1] + 1, du[1]);
                acc(point_offset + 3 * pr.a[0], -du[0]);
                acc(point_offset + 3 * pr.a[0] + 1, -du[1]);
                acc(point_offset + 3 * pr.b[1], dw[0]);
                acc(point_offset + 3 * pr.b[1] + 1, dw[1]);
                acc(point_offset + 3 * pr.b[0], -dw[0]);
                acc(point_offset + 3 * pr.b[0] + 1, -dw[1]);
            }
            out.push(cr * inv_s, ent, Class::Parallel, || pr.name.clone());
        }
    }
    pub(super) fn equal_lengths(&self, out: &mut Assembly<'_>) {
        let scene = self.scene;
        for pr in &scene.equal {
            let inv_s = 1.0 / pr.sigma;
            let (la, ea) = self.distance_entries(pr.a[0], pr.a[1], inv_s);
            let (lb, eb) = self.distance_entries(pr.b[0], pr.b[1], -inv_s);
            let mut ent = ea;
            for (k, v) in eb {
                if let Some(e) = ent.iter_mut().find(|(idx, _)| *idx == k) {
                    e.1 += v;
                } else {
                    ent.push((k, v));
                }
            }
            out.push((la - lb) * inv_s, ent, Class::Equal, || pr.name.clone());
        }
    }
}
