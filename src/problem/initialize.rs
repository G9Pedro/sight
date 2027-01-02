//! Estimate weak-perspective cameras, triangulate initial points and recover scale.

type OrientationScore<'a> = dyn Fn(&M3) -> Option<(f64, f64, V2)> + 'a;

use super::{
    limb_pixel_width, plane_normal, wp_project, wp_ray, Compiled, Hint, RectOrient, Start, Wp, LOOSE_M, R,
};
use crate::geom::*;
use crate::linalg::solve_small;
use std::collections::HashSet;

impl Compiled {
    pub fn hints(&self) -> Vec<Hint> {
        (0..self.nv())
            .map(|v| {
                let sp = &self.specs[v];
                let mut up: Option<V2> = None;
                if let Some([a, b]) = sp.up {
                    let d = dist2(&a, &b);
                    if d > 0.0 {
                        up = Some([(b[0] - a[0]) / d, (b[1] - a[1]) / d]);
                    }
                } else {
                    let (mut sx, mut sy) = (0.0, 0.0);
                    for &(a, b, _) in &self.verticals {
                        if let (Some(pa), Some(pb)) = (self.seen[v].get(&a), self.seen[v].get(&b)) {
                            if dist2(pa, pb) > 8.0 {
                                sx += pb[0] - pa[0];
                                sy += pb[1] - pa[1];
                            }
                        }
                    }
                    for rc in &self.rects {
                        if rc.orient == RectOrient::Vertical {
                            for (a, b) in [(rc.pts[0], rc.pts[3]), (rc.pts[1], rc.pts[2])] {
                                if let (Some(pa), Some(pb)) = (self.seen[v].get(&a), self.seen[v].get(&b)) {
                                    if dist2(pa, pb) > 8.0 {
                                        sx += pb[0] - pa[0];
                                        sy += pb[1] - pa[1];
                                    }
                                }
                            }
                        }
                    }
                    let h0 = sx.hypot(sy);
                    if h0 == 0.0 {
                        for cy in &self.cylinders {
                            for limb in &cy.limbs {
                                if limb.v == v {
                                    for edge in [limb.left, limb.right] {
                                        if dist2(&edge[0], &edge[1]) > 8.0 {
                                            let mut dx = edge[1][0] - edge[0][0];
                                            let mut dy = edge[1][1] - edge[0][1];
                                            if dy > 0.0 {
                                                dx = -dx;
                                                dy = -dy;
                                            }
                                            sx += dx;
                                            sy += dy;
                                        }
                                    }
                                }
                            }
                        }
                        let [ex, ey] = self.silhouette_up(v);
                        sx += ex;
                        sy += ey;
                    }
                    let h = sx.hypot(sy);
                    if h > 0.0 {
                        up = Some([sx / h, sy / h]);
                    }
                }
                if up.is_none() {
                    if let Some(hz) = &sp.horizon {
                        if hz.len() >= 2 {
                            let mut hz = hz.clone();
                            hz.sort_by(|a, b| a[0].total_cmp(&b[0]));
                            let (a, b) = (hz[0], hz[hz.len() - 1]);
                            let d = dist2(&a, &b);
                            if d > 0.0 {
                                up = Some([(b[1] - a[1]) / d, -(b[0] - a[0]) / d]);
                            }
                        }
                    }
                }
                let mut ell: Option<Ellipse> = None;
                for c in &self.circles {
                    if c.vertical {
                        continue;
                    }
                    for rim in &c.rims {
                        if rim.v == v && rim.arc >= 200.0 {
                            if let Some(e) = rim.ellipse {
                                if ell.is_none_or(|x| e.a > x.a) {
                                    ell = Some(e);
                                }
                            }
                        }
                    }
                }
                let mut tilt = sp.tilt_deg;
                if tilt.is_none() {
                    if let (Some(hz), Some(fov)) = (&sp.horizon, sp.fov_deg) {
                        if !hz.is_empty() {
                            let [w, h] = self.sizes[v];
                            let f = w / 2.0 / (fov / 2.0 / RAD).tan();
                            let hy = hz.iter().map(|q| q[1]).sum::<f64>() / hz.len() as f64;
                            tilt = Some((90.0 - ((h / 2.0 - hy) / f).atan() * RAD).clamp(5.0, 89.0));
                        }
                    }
                }
                let mut roll_free = false;
                let rolls;
                if let Some(e) = ell {
                    tilt = Some((e.b / e.a).min(1.0).acos() * RAD);
                    let mut far: V2 = [-e.major[1], e.major[0]];
                    let g = up.unwrap_or([0.0, -1.0]);
                    if far[0] * g[0] + far[1] * g[1] < 0.0 {
                        far = [-far[0], -far[1]];
                    }
                    let roll = far[0].atan2(-far[1]) * RAD;
                    rolls = if up.is_some() { vec![roll] } else { vec![roll, roll + 180.0] };
                } else if let Some(u) = up {
                    rolls = vec![u[0].atan2(-u[1]) * RAD];
                } else {
                    rolls = vec![0.0, -8.0, 8.0];
                    roll_free = true;
                }
                Hint { tilt, rolls, sure: up.is_some(), has_ellipse: ell.is_some(), roll_free }
            })
            .collect()
    }

    pub fn seed_view(&self, hints: &[Hint]) -> usize {
        let score = |v: usize| (if hints[v].tilt.is_some() { 1000 } else { 0 }) + self.seen[v].len();
        let mut best = 0;
        for v in 1..self.nv() {
            if score(v) > score(best) {
                best = v;
            }
        }
        best
    }

    pub fn initialize(&self, hints: &[Hint], seed: usize, seed_tilt: f64, seed_roll: f64) -> R<Start> {
        let nv = self.nv();
        let n = self.n();
        let mut wps: Vec<Option<Wp>> = vec![None; nv];
        let sp: Vec<V2> = self.seen[seed].values().copied().collect();
        let mean = |p: &[V2]| -> V2 {
            if p.is_empty() {
                [self.sizes[seed][0] / 2.0, self.sizes[seed][1] / 2.0]
            } else {
                [
                    p.iter().map(|x| x[0]).sum::<f64>() / p.len() as f64,
                    p.iter().map(|x| x[1]).sum::<f64>() / p.len() as f64,
                ]
            }
        };
        wps[seed] = Some(Wp { r: rot_of(seed_roll, seed_tilt, 0.0), s: 1.0, o: mean(&sp) });
        let mut done: Vec<usize> = vec![seed];

        let triangulate_all = |wps: &Vec<Option<Wp>>, done: &Vec<usize>| -> Vec<Option<V3>> {
            (0..n)
                .map(|r| {
                    let vs: Vec<usize> =
                        done.iter().copied().filter(|&v| self.seen[v].contains_key(&r)).collect();
                    if vs.len() < 2 {
                        return None;
                    }
                    let mut spread: f64 = 0.0;
                    for &a in &vs {
                        for &b in &vs {
                            let c = dot(&row(&wps[a]?.r, 2), &row(&wps[b]?.r, 2)).abs().min(1.0);
                            spread = spread.max(c.acos() * RAD);
                        }
                    }
                    if spread < 3.0 {
                        return None;
                    }
                    let mut a = vec![vec![0.0; 3]; 3];
                    let mut b = vec![0.0; 3];
                    for &v in &vs {
                        let c = wps[v]?;
                        let q = self.seen[v][&r];
                        for (k, &observed) in q.iter().enumerate() {
                            let p = row(&c.r, k).map(|x| x * c.s);
                            let rhs = observed - c.o[k];
                            for i in 0..3 {
                                b[i] += p[i] * rhs;
                                for j in 0..3 {
                                    a[i][j] += p[i] * p[j];
                                }
                            }
                        }
                    }
                    let x = solve_small(&a, &b)?;
                    if x.iter().all(|v| v.is_finite()) {
                        Some([x[0], x[1], x[2]])
                    } else {
                        None
                    }
                })
                .collect()
        };

        let scan = |v: usize, score: &OrientationScore<'_>| -> Option<Wp> {
            let h = &hints[v];
            let tilts: Vec<f64> = match h.tilt {
                Some(t) => vec![t],
                None => (1..=17).map(|i| 5.0 * i as f64).collect(),
            };
            let mut best: Option<(f64, f64, f64, f64)> = None;
            for &roll in &h.rolls {
                for &tilt in &tilts {
                    for az in 0..360 {
                        if let Some((cost, _, _)) = score(&rot_of(roll, tilt, az as f64)) {
                            if best.is_none_or(|b| cost < b.0) {
                                best = Some((cost, roll, tilt, az as f64));
                            }
                        }
                    }
                }
            }
            let (_, best_roll, best_tilt, best_azimuth) = best?;
            let make = |x: &[f64]| {
                rot_of(
                    if h.roll_free { x[2] } else { best_roll },
                    if h.tilt.is_none() { x[1].clamp(0.0, 89.0) } else { best_tilt },
                    x[0],
                )
            };
            let (x, _) = nelder_mead(
                &|x: &[f64]| score(&make(x)).map(|s| s.0).unwrap_or(1e9),
                &[best_azimuth, best_tilt, best_roll],
                &[0.7, if h.tilt.is_none() { 2.0 } else { 0.0 }, if h.roll_free { 2.0 } else { 0.0 }],
                300,
                1e-9,
            );
            let r = make(&x);
            let (_, s, o) = score(&r)?;
            Some(Wp { r, s, o })
        };

        let mut x = triangulate_all(&wps, &done);
        while done.len() < nv {
            let mut pick: Option<(usize, usize, Option<usize>)> = None;
            for (v, hint) in hints[..nv].iter().enumerate() {
                if done.contains(&v) {
                    continue;
                }
                let known = self.seen[v].keys().filter(|r| x[**r].is_some()).count();
                if known >= 4 || (known >= 3 && done.len() >= 2) {
                    if pick.is_none_or(|p| known + 100 > p.1) {
                        pick = Some((v, known + 100, None));
                    }
                    continue;
                }
                for &a in &done {
                    let k = self.seen[v].keys().filter(|r| self.seen[a].contains_key(*r)).count();
                    let rank = k + if hint.tilt.is_some() { 50 } else { 0 };
                    if k >= 4 && pick.is_none_or(|p| rank > p.1) {
                        pick = Some((v, rank, Some(a)));
                    }
                }
            }
            let Some((v, _, refv)) = pick else {
                let left: Vec<String> =
                    (0..nv).filter(|v| !done.contains(v)).map(|v| format!("\"{}\"", self.views[v])).collect();
                return Err(crate::Error::Geometry(format!("view {} shares too few points with the others: a view needs 4 points (a circle's middle counts) that another view also has", left.join(", "))));
            };
            let wp = match refv {
                None => {
                    let known: Vec<(V3, V2)> =
                        self.seen[v].iter().filter_map(|(r, q)| x[*r].map(|p| (p, *q))).collect();
                    let k = known.len() as f64;
                    let xm = known.iter().fold([0.0; 3], |s, (p, _)| add(&s, p, 1.0 / k));
                    let qm = [
                        known.iter().map(|(_, q)| q[0]).sum::<f64>() / k,
                        known.iter().map(|(_, q)| q[1]).sum::<f64>() / k,
                    ];
                    scan(v, &|r: &M3| {
                        let (mut num, mut den) = (0.0, 0.0);
                        let pr: Vec<(V2, V2)> = known
                            .iter()
                            .map(|(p, q)| {
                                let d = sub(p, &xm);
                                let pp = [dot(&row(r, 0), &d), dot(&row(r, 1), &d)];
                                let qq = [q[0] - qm[0], q[1] - qm[1]];
                                num += qq[0] * pp[0] + qq[1] * pp[1];
                                den += qq[0] * qq[0] + qq[1] * qq[1];
                                (pp, qq)
                            })
                            .collect();
                        let kk = num / den;
                        if kk.is_nan() || kk <= 0.0 {
                            return None;
                        }
                        let cost = (pr
                            .iter()
                            .map(|(p, q)| (kk * q[0] - p[0]).powi(2) + (kk * q[1] - p[1]).powi(2))
                            .sum::<f64>()
                            / pr.len() as f64)
                            .sqrt()
                            / kk;
                        let s = 1.0 / kk;
                        Some((cost, s, [qm[0] - s * dot(&row(r, 0), &xm), qm[1] - s * dot(&row(r, 1), &xm)]))
                    })
                }
                Some(a) => {
                    let wa = wps[a].ok_or("uninitialized reference view")?;
                    let shared: Vec<(V2, V2)> = self.seen[v]
                        .iter()
                        .filter_map(|(r, q)| self.seen[a].get(r).map(|qa| (*qa, *q)))
                        .collect();
                    let k = shared.len() as f64;
                    let am = [
                        shared.iter().map(|s| s.0[0]).sum::<f64>() / k,
                        shared.iter().map(|s| s.0[1]).sum::<f64>() / k,
                    ];
                    let bm = [
                        shared.iter().map(|s| s.1[0]).sum::<f64>() / k,
                        shared.iter().map(|s| s.1[1]).sum::<f64>() / k,
                    ];
                    let da = row(&wa.r, 2);
                    let a0 = wp_ray(&wa, &am).0;
                    let rays: Vec<V3> = shared.iter().map(|s| sub(&wp_ray(&wa, &s.0).0, &a0)).collect();
                    scan(v, &|r: &M3| {
                        let e = [dot(&row(r, 0), &da), dot(&row(r, 1), &da)];
                        let en = e[0].hypot(e[1]);
                        if en < 0.08 {
                            return None;
                        }
                        let nn = [-e[1] / en, e[0] / en];
                        let (mut num, mut den) = (0.0, 0.0);
                        let uw: Vec<(f64, f64)> = shared
                            .iter()
                            .zip(&rays)
                            .map(|(s, ray)| {
                                let u = nn[0] * (s.1[0] - bm[0]) + nn[1] * (s.1[1] - bm[1]);
                                let w = nn[0] * dot(&row(r, 0), ray) + nn[1] * dot(&row(r, 1), ray);
                                num += u * w;
                                den += u * u;
                                (u, w)
                            })
                            .collect();
                        let kk = num / den;
                        if kk.is_nan() || kk <= 0.0 {
                            return None;
                        }
                        let cost = (uw.iter().map(|(u, w)| (kk * u - w).powi(2)).sum::<f64>()
                            / uw.len() as f64)
                            .sqrt()
                            / kk;
                        let s = 1.0 / kk;
                        Some((cost, s, [bm[0] - s * dot(&row(r, 0), &a0), bm[1] - s * dot(&row(r, 1), &a0)]))
                    })
                }
            };
            let Some(wp) = wp else {
                return Err(crate::Error::Geometry(format!("no camera for view \"{}\" agrees with the others: check that its points are the same features", self.views[v])));
            };
            wps[v] = Some(wp);
            done.push(v);
            x = triangulate_all(&wps, &done);
        }
        let wps = wps.into_iter().collect::<Option<Vec<_>>>().ok_or("incomplete camera initialization")?;
        self.complete(seed, wps, x, None)
    }

    /// Place the remaining points, classify the unsupported ones and bring
    /// the guess to metres about the origin. `rays` replaces the parallel
    /// rays of `wps` when the cameras are known in perspective.
    pub(super) fn complete(
        &self,
        seed: usize,
        wps: Vec<Wp>,
        mut x: Vec<Option<V3>>,
        rays: Option<&super::known::Rays>,
    ) -> R<Start> {
        let (nv, n) = (self.nv(), self.n());
        let mut notes = vec![];
        let view_of = |r: usize| (0..nv).find(|&v| self.seen[v].contains_key(&r));
        let ray_of = |r: usize| {
            let v = view_of(r)?;
            let q = self.seen[v].get(&r)?;
            Some(rays.map_or_else(|| wp_ray(&wps[v], q), |known| known.ray(v, q)))
        };
        let on_plane = |r: usize, z: f64| -> Option<V3> {
            let (a, d) = ray_of(r)?;
            if d[2].abs() < 0.03 {
                return None;
            }
            Some(add(&a, &d, (z - a[2]) / d[2]))
        };
        let mut orphans = HashSet::new();
        let edge_supported = self.edge_supported();
        let mut loose = HashSet::new();
        for _round in 0..(4 * n + 8) {
            let mut progress = false;
            for r in 0..n {
                if x[r].is_some() {
                    continue;
                }
                if view_of(r).is_none() {
                    let vxy = self.verticals.iter().find_map(|&(a, b, _)| {
                        if a == r {
                            x[b].map(|p| [p[0], p[1]])
                        } else if b == r {
                            x[a].map(|p| [p[0], p[1]])
                        } else {
                            None
                        }
                    });
                    let lz = self.levels.iter().find_map(|lv| {
                        if !lv.refs.contains(&r) {
                            return None;
                        }
                        let zs: Vec<f64> = lv.refs.iter().filter_map(|o| x[*o].map(|p| p[2])).collect();
                        (!zs.is_empty()).then(|| zs.iter().sum::<f64>() / zs.len() as f64)
                    });
                    if let (Some(xy), Some(z)) = (vxy, lz) {
                        x[r] = Some([xy[0], xy[1], z]);
                        progress = true;
                    }
                    continue;
                }
                if let Some(lv) =
                    self.levels.iter().find(|l| l.refs.contains(&r) && l.refs.iter().any(|o| x[*o].is_some()))
                {
                    let zs: Vec<f64> = lv.refs.iter().filter_map(|o| x[*o].map(|p| p[2])).collect();
                    if let Some(p) = on_plane(r, zs.iter().sum::<f64>() / zs.len() as f64) {
                        x[r] = Some(p);
                        progress = true;
                        continue;
                    }
                }
                if let Some(rc) = self.rects.iter().find(|q| {
                    q.orient == RectOrient::Horizontal
                        && q.pts.contains(&r)
                        && q.pts.iter().any(|o| x[*o].is_some())
                }) {
                    let zs: Vec<f64> = rc.pts.iter().filter_map(|o| x[*o].map(|p| p[2])).collect();
                    if let Some(p) = on_plane(r, zs.iter().sum::<f64>() / zs.len() as f64) {
                        x[r] = Some(p);
                        progress = true;
                        continue;
                    }
                }
                if let Some((pa, u0, u1)) = self
                    .planes
                    .iter()
                    .filter(|q| q.refs.contains(&r))
                    .find_map(|q| Some((x[q.through]?, x[q.u0]?, x[q.u1]?)))
                {
                    let nn = plane_normal(&u0, &u1);
                    let (a, d) = ray_of(r).ok_or("missing initialization ray")?;
                    if let Some(nn) = nn {
                        let nd = nn[0] * d[0] + nn[1] * d[1];
                        if nd.abs() > 0.03 {
                            x[r] = Some(add(&a, &d, (nn[0] * (pa[0] - a[0]) + nn[1] * (pa[1] - a[1])) / nd));
                            progress = true;
                            continue;
                        }
                    }
                }
                if let Some(other) = self.verticals.iter().find_map(|&(a, b, _)| {
                    if a == r {
                        x[b]
                    } else if b == r {
                        x[a]
                    } else {
                        None
                    }
                }) {
                    let (a, d) = ray_of(r).ok_or("missing initialization ray")?;
                    let dd = d[0] * d[0] + d[1] * d[1];
                    if dd > 1e-4 {
                        x[r] = Some(add(&a, &d, ((other[0] - a[0]) * d[0] + (other[1] - a[1]) * d[1]) / dd));
                        progress = true;
                        continue;
                    }
                }
                let vert_rect_other =
                    self.rects.iter().filter(|rc| rc.orient == RectOrient::Vertical).find_map(|rc| {
                        for (a, b) in [(rc.pts[0], rc.pts[3]), (rc.pts[1], rc.pts[2])] {
                            if a == r && x[b].is_some() {
                                return x[b];
                            }
                            if b == r && x[a].is_some() {
                                return x[a];
                            }
                        }
                        None
                    });
                if let Some(other) = vert_rect_other {
                    let (a, d) = ray_of(r).ok_or("missing initialization ray")?;
                    let dd = d[0] * d[0] + d[1] * d[1];
                    if dd > 1e-4 {
                        x[r] = Some(add(&a, &d, ((other[0] - a[0]) * d[0] + (other[1] - a[1]) * d[1]) / dd));
                        progress = true;
                        continue;
                    }
                }
            }
            if progress {
                continue;
            }
            let left: Vec<usize> = (0..n).filter(|r| x[*r].is_none() && view_of(*r).is_some()).collect();
            if left.is_empty() {
                break;
            }
            let dz = if self.abs_z { 0.0 } else { x[self.datum_ref].map(|p| p[2]).unwrap_or(0.0) };
            let stated = stated_level(&left, &self.levels);
            let r = stated
                .map(|(r, _)| r)
                .or_else(|| left.iter().copied().find(|x| *x == self.datum_ref))
                .or_else(|| left.iter().copied().find(|x| self.levels.iter().any(|l| l.refs.contains(x))))
                .unwrap_or(left[0]);
            let lv = self.levels.iter().find(|l| l.refs.contains(&r));
            let z = dz + stated.map_or(0.0, |(_, height)| height);
            x[r] = Some(on_plane(r, z).or_else(|| ray_of(r).map(|ray| ray.0)).ok_or("missing datum ray")?);
            if stated.is_none() && r != self.datum_ref {
                let circle = self.circles.iter().find(|c| c.r == r);
                let in_rect = self.rects.iter().any(|rc| rc.pts.contains(&r));
                if let Some(lv) = lv.filter(|l| Some(&l.name) != self.datum_name.as_ref()) {
                    loose.insert(r);
                    notes.push(format!("level group \"{}\" is tied to nothing else (no point of it is in two views, straight above or below a known point, or given a z): its height above the datum is taken as 0 +- {LOOSE_M} m. Give it `z` and `zSigma` to narrow lengths measured in it", lv.name));
                } else if let Some(circle) = circle.filter(|_| lv.is_none()) {
                    loose.insert(r);
                    let cname = &circle.name;
                    notes.push(format!("circle \"{cname}\" is tied to nothing else: its height above the datum is taken as 0 +- {LOOSE_M} m. Put \"{cname}.center\" (or \"{cname}\") in a level group"));
                } else if lv.is_none() && !in_rect && !edge_supported.contains(&r) {
                    orphans.insert(r);
                    notes.push(format!("\"{}\" is in one view and in no level group or vertical pair: it has no depth. Its position is where its ray meets the datum's plane, and its z is not measured", self.refs[r]));
                }
            }
        }
        let radii: Vec<f64> = self
            .circles
            .iter()
            .map(|c| {
                let each: Vec<f64> =
                    c.rims.iter().filter_map(|rim| rim.ellipse.map(|e| e.a / wps[rim.v].s)).collect();
                each.iter().sum::<f64>() / each.len().max(1) as f64
            })
            .collect();
        let mut ratios = vec![];
        for b in &self.bars {
            if !self.unpicked.contains(&b.a) && !self.unpicked.contains(&b.b) {
                if let (Some(pa), Some(pb)) = (x[b.a], x[b.b]) {
                    let d = norm(&sub(&pa, &pb));
                    if d > 1e-9 {
                        ratios.push(b.l / d);
                    }
                }
            }
        }
        for rc in &self.rects {
            for &(a, b, len) in &[
                (rc.pts[0], rc.pts[1], rc.w),
                (rc.pts[2], rc.pts[3], rc.w),
                (rc.pts[1], rc.pts[2], rc.h),
                (rc.pts[3], rc.pts[0], rc.h),
            ] {
                if !self.unpicked.contains(&a) && !self.unpicked.contains(&b) {
                    if let (Some(pa), Some(pb)) = (x[a], x[b]) {
                        let d = norm(&sub(&pa, &pb));
                        if d > 1e-9 {
                            ratios.push(len / d);
                        }
                    }
                }
            }
        }
        for (i, c) in self.circles.iter().enumerate() {
            if let Some(d) = c.diameter {
                if radii[i] > 1e-9 {
                    ratios.push(d / (2.0 * radii[i]));
                }
            }
        }
        for cy in &self.cylinders {
            if let Some(diam) = cy.diameter {
                for limb in &cy.limbs {
                    let w_px = limb_pixel_width(limb);
                    if w_px > 1e-6 && wps[limb.v].s > 1e-12 {
                        ratios.push(diam / (w_px / wps[limb.v].s));
                    }
                }
            }
        }
        ratios.extend(self.silhouette_scale(&wps));
        for bay in &self.bays {
            if let Some(pitch) = bay.pitch {
                for i in 0..bay.refs.len() {
                    for j in i + 1..bay.refs.len() {
                        let (a, b) = (bay.refs[i], bay.refs[j]);
                        let di = (bay.indices[j] - bay.indices[i]).abs();
                        if di > 1e-6 && !self.unpicked.contains(&a) && !self.unpicked.contains(&b) {
                            if let (Some(pa), Some(pb)) = (x[a], x[b]) {
                                let d = norm(&sub(&pa, &pb));
                                if d > 1e-9 {
                                    ratios.push(pitch * di / d);
                                }
                            }
                        }
                    }
                }
            }
        }
        if ratios.is_empty() {
            let ctls: Vec<_> = self.controls.iter().filter_map(|k| Some((k.xy?, x[k.r]?))).collect();
            for i in 0..ctls.len() {
                for j in i + 1..ctls.len() {
                    let d_m = dist2(&ctls[i].0, &ctls[j].0);
                    let d_wp = (ctls[i].1[0] - ctls[j].1[0]).hypot(ctls[i].1[1] - ctls[j].1[1]);
                    if d_m > 1e-6 && d_wp > 1e-9 {
                        ratios.push(d_m / d_wp);
                    }
                }
            }
        }
        if ratios.is_empty() {
            if let (Some(rm), Some(fov)) = (self.specs[seed].range_m, self.specs[seed].fov_deg) {
                let f = self.sizes[seed][0] / 2.0 / (fov / 2.0 / RAD).tan();
                if f > 1e-9 && rm > 1e-9 {
                    ratios.push(rm / f * wps[seed].s);
                }
            }
        }
        if ratios.is_empty() {
            for b in &self.bars {
                for sh in &self.shadows {
                    let base = if sh.top == b.a {
                        Some(b.b)
                    } else if sh.top == b.b {
                        Some(b.a)
                    } else {
                        None
                    };
                    if let Some(br) = base {
                        if let (Some(pb), Some(pt)) = (x[br], x[sh.tip]) {
                            let d = norm(&sub(&pb, &pt));
                            if d > 1e-9 {
                                ratios.push(b.l / d);
                            }
                        }
                    }
                }
            }
        }
        if ratios.is_empty() {
            for b in &self.bars {
                if let (Some(pa), Some(pb)) = (x[b.a], x[b.b]) {
                    let d = norm(&sub(&pa, &pb));
                    if d > 1e-9 {
                        ratios.push(b.l / d);
                    }
                }
            }
        }
        if ratios.is_empty() && !self.bars.is_empty() {
            let known: Vec<V3> = x.iter().filter_map(|p| *p).collect();
            let mut span = 0.0f64;
            for i in 0..known.len() {
                for j in i + 1..known.len() {
                    span = span.max(norm(&sub(&known[i], &known[j])));
                }
            }
            if span > 1e-9 {
                ratios.push(self.bars[0].l / span);
            }
        }
        ratios.sort_by(|a, b| a.total_cmp(b));
        let keep = rays.is_some_and(|known| known.keep_frame);
        let k = if keep { 1.0 } else { ratios.get(ratios.len() / 2).copied().unwrap_or(f64::NAN) };
        if !(k > 0.0 && k.is_finite()) {
            return Err("the bars or scale anchors have no length in the first guess: their end points fall on each other".into());
        }
        let fallback_pt = x.iter().filter_map(|p| *p).next().unwrap_or([0.0; 3]);
        let o = x[self.origin_ref].unwrap_or(fallback_pt);
        let shift = [o[0], o[1], x[self.datum_ref].unwrap_or(o)[2]];
        let turn = match self.x_axis.and_then(|xa| x[xa]) {
            Some(px) => (px[1] - o[1]).atan2(px[0] - o[0]) * RAD,
            None => 0.0,
        };
        let rw = rz(-turn);
        let (shift, rw) = if keep { ([0.0; 3], rz(0.0)) } else { (shift, rw) };
        let mut out_opt: Vec<Option<V3>> = (0..n)
            .map(|r| {
                if self.unpicked.contains(&r) {
                    None
                } else {
                    x[r].map(|p| mv3(&rw, &sub(&p, &shift)).map(|v| v * k))
                }
            })
            .collect();
        self.seed_unpicked_metric(&mut out_opt);
        let out: Vec<V3> = out_opt.into_iter().map(|p| p.unwrap_or([0.0; 3])).collect();
        let cams: Vec<Wp> = wps
            .iter()
            .map(|c| Wp { r: mul3(&c.r, &tr3(&rw)), s: c.s / k, o: wp_project(c, &shift) })
            .collect();
        let placed = rays.map(|known| known.placed(&shift, &rw, k));
        Ok(Start {
            wps: cams,
            x: out,
            radii: radii.iter().map(|r| r * k).collect(),
            orphans,
            loose,
            notes,
            ranges: None,
            cams: placed,
        })
    }
}

/// Keep the point paired with the actual height-bearing constraint. A point
/// may also belong to a preceding level with no specified elevation.
fn stated_level(points: &[usize], levels: &[super::Level]) -> Option<(usize, f64)> {
    points.iter().find_map(|&r| {
        levels.iter().filter(|level| level.refs.contains(&r)).find_map(|level| Some((r, level.z?)))
    })
}

#[test]
fn overlapping_levels_retain_the_stated_elevation() {
    let level = |z| super::Level { name: String::new(), refs: vec![2], sigma: 0.01, z, z_sigma: 0.02 };
    assert_eq!(stated_level(&[0, 2], &[level(None), level(Some(1.2))]), Some((2, 1.2)));
}
