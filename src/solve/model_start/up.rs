//! Find which way is up in the model's frame from the scene's constraints.
use crate::geom::*;
use crate::linalg::sym_eig;
use crate::problem::{Compiled, RectOrient};

/// Weight of the model's own up estimate beside one scene constraint.
const PRIOR: f64 = 0.02;

#[derive(Default)]
struct Evidence {
    a: [[f64; 3]; 3],
    /// Sum of directions known to point up.
    signed: V3,
    any: bool,
}

impl Evidence {
    fn outer(&mut self, d: &V3, w: f64, diag: f64) {
        for i in 0..3 {
            self.a[i][i] += diag;
            for j in 0..3 {
                self.a[i][j] += w * d[i] * d[j];
            }
        }
    }

    fn along(&mut self, d: &V3, w: f64) {
        self.outer(d, -w, w);
    }

    fn across(&mut self, d: &V3, w: f64) {
        self.outer(d, w, 0.0);
        self.any = true;
    }

    fn plumb(&mut self, d: V3, signed: bool) {
        if norm(&d) <= 0.0 {
            return;
        }
        let u = unit(&d);
        self.along(&u, 1.0);
        self.any = true;
        if signed {
            self.signed = add(&self.signed, &u, 1.0);
        }
    }

    fn level(&mut self, pts: &[V3]) {
        let Some((mid, _)) = spread(pts) else { return };
        let total: f64 = pts.iter().map(|p| dot(&sub(p, &mid), &sub(p, &mid))).sum();
        if total <= 0.0 {
            return;
        }
        for p in pts {
            self.across(&sub(p, &mid), 1.0 / total);
        }
    }

    /// Up lies in the plane through `pts`.
    fn wall(&mut self, pts: &[V3]) {
        let Some((_, (vals, vecs))) = spread(pts) else { return };
        if pts.len() >= 3 && vals[1] > 1e-3 * vals[2] && vals[0] < 0.1 * vals[1] {
            self.across(&vecs[0], 1.0);
        }
    }

    fn solve(&self, prior: &V3) -> V3 {
        let mut e = Evidence { a: self.a, ..Default::default() };
        e.along(prior, PRIOR);
        let m: Vec<Vec<f64>> = e.a.iter().map(|r| r.to_vec()).collect();
        let (_, vecs) = sym_eig(&m);
        let u = unit(&[vecs[0][0], vecs[0][1], vecs[0][2]]);
        let sign = if dot(&self.signed, &u).abs() > 0.3 { dot(&self.signed, &u) } else { dot(prior, &u) };
        if sign < 0.0 {
            u.map(|v| -v)
        } else {
            u
        }
    }
}

type Axes = (Vec<f64>, Vec<V3>);

/// Centroid and principal axes, smallest spread first.
pub(super) fn spread(pts: &[V3]) -> Option<(V3, Axes)> {
    if pts.len() < 2 {
        return None;
    }
    let mid = pts.iter().fold([0.0; 3], |s, p| add(&s, p, 1.0 / pts.len() as f64));
    let mut m = vec![vec![0.0; 3]; 3];
    for p in pts {
        let d = sub(p, &mid);
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += d[i] * d[j];
            }
        }
    }
    let (vals, vecs) = sym_eig(&m);
    Some((mid, (vals, vecs.iter().map(|v| [v[0], v[1], v[2]]).collect())))
}

fn known(x: &[Option<V3>], refs: &[usize]) -> Vec<V3> {
    refs.iter().filter_map(|&r| x[r]).collect()
}

fn structural(c: &Compiled, x: &[Option<V3>], e: &mut Evidence) {
    let delta = |a: usize, b: usize| Some(sub(&x[b]?, &x[a]?));
    for l in &c.levels {
        e.level(&known(x, &l.refs));
    }
    for &(a, b, _) in &c.verticals {
        if let Some(d) = delta(a, b) {
            e.plumb(d, true);
        }
    }
    for rc in &c.rects {
        let [p0, p1, p2, p3] = rc.pts;
        match rc.orient {
            RectOrient::Horizontal => e.level(&known(x, &rc.pts)),
            RectOrient::Vertical => {
                for (a, b) in [(p0, p3), (p1, p2)] {
                    if let Some(d) = delta(a, b) {
                        e.plumb(d, false);
                    }
                }
                e.level(&known(x, &[p0, p1]));
                e.level(&known(x, &[p3, p2]));
            }
            RectOrient::Any => {}
        }
    }
    for pl in &c.planes {
        let mut refs = vec![pl.through, pl.u0, pl.u1];
        refs.extend(pl.refs.iter().filter(|r| ![pl.through, pl.u0, pl.u1].contains(r)));
        e.wall(&known(x, &refs));
    }
    for cv in &c.curves {
        e.wall(&known(x, &cv.refs));
    }
}

/// Direction of rising height from points with stated heights.
fn rising(c: &Compiled, x: &[Option<V3>]) -> Option<V3> {
    let mut samples: Vec<(V3, f64)> = c.controls.iter().filter_map(|k| Some((x[k.r]?, k.z?))).collect();
    if samples.len() < 2 {
        samples.clear();
        for l in &c.levels {
            let z = l.z.or((Some(&l.name) == c.datum_name.as_ref()).then_some(0.0));
            if let Some(z) = z {
                samples.extend(known(x, &l.refs).into_iter().map(|p| (p, z)));
            }
        }
    }
    let pts: Vec<V3> = samples.iter().map(|s| s.0).collect();
    let (mid, _) = spread(&pts)?;
    let mz = samples.iter().map(|s| s.1).sum::<f64>() / samples.len() as f64;
    let g = samples.iter().fold([0.0; 3], |g, (p, z)| add(&g, &sub(p, &mid), z - mz));
    (norm(&g) > 0.0).then(|| unit(&g))
}

/// Two normals a circle may have, from the ellipse it projects to.
fn circle_normals(ray: &dyn Fn(&V2) -> V3, e: &Ellipse) -> [V3; 2] {
    let d = ray(&e.center);
    let tip = ray(&[e.center[0] + e.a * e.major[0], e.center[1] + e.a * e.major[1]]);
    let major = unit(&add(&tip, &d, -dot(&tip, &d)));
    let minor = cross(&d, &major);
    let cos = (e.b / e.a.max(1e-9)).clamp(0.0, 1.0);
    let sin = (1.0 - cos * cos).sqrt();
    let toward = d.map(|v| -v * cos);
    [unit(&add(&toward, &minor, sin)), unit(&add(&toward, &minor, -sin))]
}

pub(super) struct Sight<'a> {
    /// World-to-camera rotation of each known view.
    pub poses: Vec<Option<M3>>,
    pub ray: &'a dyn Fn(usize, &V2) -> V3,
}

fn imaged(c: &Compiled, s: &Sight, e: &mut Evidence) {
    for (v, pts, _) in &c.horizons {
        if s.poses[*v].is_some() {
            for q in pts {
                e.across(&(s.ray)(*v, q), 1.0 / pts.len() as f64);
            }
        }
    }
    for cy in &c.cylinders {
        for limb in cy.limbs.iter().filter(|l| s.poses[l.v].is_some()) {
            for edge in [limb.left, limb.right] {
                let n = cross(&(s.ray)(limb.v, &edge[0]), &(s.ray)(limb.v, &edge[1]));
                if norm(&n) > 1e-9 {
                    e.across(&unit(&n), 0.5);
                }
            }
        }
    }
    for (v, spec) in c.specs.iter().enumerate() {
        if let (Some([a, b]), Some(_)) = (spec.up, s.poses[v]) {
            let (ra, rb) = ((s.ray)(v, &a), (s.ray)(v, &b));
            let n = cross(&ra, &rb);
            if norm(&n) > 1e-9 {
                e.across(&unit(&n), 0.5);
                e.signed = add(&e.signed, &unit(&sub(&rb, &ra)), 1.0);
            }
        }
    }
}

fn circles(c: &Compiled, s: &Sight, e: &mut Evidence, guess: &V3) {
    for ci in c.circles.iter().filter(|ci| !ci.vertical) {
        for rim in ci.rims.iter().filter(|r| r.arc >= 200.0 && s.poses[r.v].is_some()) {
            if let Some(el) = &rim.ellipse {
                let [n0, n1] = circle_normals(&|q| (s.ray)(rim.v, q), el);
                e.plumb(if dot(&n0, guess) >= dot(&n1, guess) { n0 } else { n1 }, false);
            }
        }
    }
}

/// Bend `up` toward the stated camera tilts.
fn tilted(c: &Compiled, s: &Sight, up: V3) -> V3 {
    let tilts: Vec<(V3, f64)> =
        (0..c.nv()).filter_map(|v| Some((row(&s.poses[v]?, 2), c.specs[v].tilt_deg? / RAD))).collect();
    if tilts.is_empty() {
        return up;
    }
    let res = |p: &[f64]| -> Vec<f64> {
        let u = unit(&[p[0], p[1], p[2]]);
        let mut out: Vec<f64> = tilts.iter().map(|(f, t)| -dot(f, &u) - t.cos()).collect();
        out.extend((0..3).map(|i| 0.1 * (u[i] - up[i])));
        out.push(norm(&[p[0], p[1], p[2]]) - 1.0);
        out
    };
    let (p, _) = lm_small(&up, &res, 50);
    unit(&[p[0], p[1], p[2]])
}

/// Up in the frame of `x` and `s`. `prior` breaks ties and fills gaps.
pub(super) fn estimate(c: &Compiled, x: &[Option<V3>], s: &Sight, prior: V3) -> V3 {
    let mut e = Evidence::default();
    structural(c, x, &mut e);
    imaged(c, s, &mut e);
    if let Some(g) = rising(c, x) {
        e.signed = add(&e.signed, &g, 1.0);
    }
    for sh in &c.shadows {
        if let (Some(top), Some(tip)) = (x[sh.top], x[sh.tip]) {
            e.signed = add(&e.signed, &unit(&sub(&top, &tip)), 0.5);
        }
    }
    let guess = tilted(c, s, e.solve(&prior));
    circles(c, s, &mut e, &guess);
    let up = e.solve(&guess);
    if e.any && c.held.is_empty() {
        up
    } else {
        tilted(c, s, up)
    }
}

/// Rotation taking `up` to +z, keeping `right` near +x.
pub(super) fn upright(up: &V3, right: &V3) -> M3 {
    let z = unit(up);
    let mut ex = add(right, &z, -dot(right, &z));
    if norm(&ex) < 1e-6 {
        let other = if z[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        ex = add(&other, &z, -dot(&other, &z));
    }
    let ex = unit(&ex);
    let ey = cross(&z, &ex);
    [ex[0], ex[1], ex[2], ey[0], ey[1], ey[2], z[0], z[1], z[2]]
}
