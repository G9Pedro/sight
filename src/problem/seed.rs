//! Propagate metric constraints to landmarks without direct pixel picks.

use super::{Compiled, RectOrient};
use crate::geom::*;
use crate::linalg::sym_eig;

impl Compiled {
    pub fn seed_unpicked_metric(&self, x: &mut [Option<V3>]) {
        let n = self.n();
        let mut xy: Vec<Option<V2>> = x.iter().map(|p| p.map(|q| [q[0], q[1]])).collect();
        let mut z: Vec<Option<f64>> = x.iter().map(|p| p.map(|q| q[2])).collect();
        let sync = |xy: &[Option<V2>], z: &[Option<f64>], x: &mut [Option<V3>]| {
            for r in 0..n {
                if x[r].is_none() {
                    if let (Some(q), Some(zr)) = (xy[r], z[r]) {
                        x[r] = Some([q[0], q[1], zr]);
                    }
                }
            }
        };
        let collect_lines = |r: usize, xy: &[Option<V2>]| -> Vec<[f64; 3]> {
            let mut lines = vec![];
            for pl in &self.planes {
                if pl.refs.contains(&r) {
                    if let (Some(pt), Some(u0), Some(u1)) = (xy[pl.through], xy[pl.u0], xy[pl.u1]) {
                        let d = (u1[0] - u0[0]).hypot(u1[1] - u0[1]);
                        if d > 1e-9 {
                            let nx = -(u1[1] - u0[1]) / d;
                            let ny = (u1[0] - u0[0]) / d;
                            lines.push([nx, ny, nx * pt[0] + ny * pt[1]]);
                        }
                    }
                }
            }
            for &[a, b, cc] in &self.angles {
                if a == r {
                    if let (Some(pb), Some(pc)) = (xy[b], xy[cc]) {
                        let d = (pc[0] - pb[0]).hypot(pc[1] - pb[1]);
                        if d > 1e-9 {
                            let wx = (pc[0] - pb[0]) / d;
                            let wy = (pc[1] - pb[1]) / d;
                            lines.push([wx, wy, wx * pb[0] + wy * pb[1]]);
                        }
                    }
                } else if cc == r {
                    if let (Some(pb), Some(pa)) = (xy[b], xy[a]) {
                        let d = (pa[0] - pb[0]).hypot(pa[1] - pb[1]);
                        if d > 1e-9 {
                            let ux = (pa[0] - pb[0]) / d;
                            let uy = (pa[1] - pb[1]) / d;
                            lines.push([ux, uy, ux * pb[0] + uy * pb[1]]);
                        }
                    }
                }
            }
            for pr in &self.parallel {
                let pairs_opt = [
                    (pr.a[0], pr.a[1], pr.b[0], pr.b[1]),
                    (pr.a[1], pr.a[0], pr.b[0], pr.b[1]),
                    (pr.b[0], pr.b[1], pr.a[0], pr.a[1]),
                    (pr.b[1], pr.b[0], pr.a[0], pr.a[1]),
                ];
                for (target, partner, o0, o1) in pairs_opt {
                    if target == r {
                        if let (Some(pp), Some(q0), Some(q1)) = (xy[partner], xy[o0], xy[o1]) {
                            let d = (q1[0] - q0[0]).hypot(q1[1] - q0[1]);
                            if d > 1e-9 {
                                let nx = -(q1[1] - q0[1]) / d;
                                let ny = (q1[0] - q0[0]) / d;
                                lines.push([nx, ny, nx * pp[0] + ny * pp[1]]);
                            }
                        }
                    }
                }
            }
            lines
        };
        let neighbors_of = |r: usize| -> Vec<usize> {
            let mut nb = vec![];
            for &(a, b, _) in &self.verticals {
                if a == r {
                    nb.push(b);
                } else if b == r {
                    nb.push(a);
                }
            }
            for b in &self.bars {
                if b.a == r {
                    nb.push(b.b);
                } else if b.b == r {
                    nb.push(b.a);
                }
            }
            for lv in &self.levels {
                if lv.refs.contains(&r) {
                    for &o in &lv.refs {
                        if o != r {
                            nb.push(o);
                        }
                    }
                }
            }
            for pl in &self.planes {
                if pl.refs.contains(&r) || pl.through == r || pl.u0 == r || pl.u1 == r {
                    nb.push(pl.through);
                    nb.push(pl.u0);
                    nb.push(pl.u1);
                    nb.extend(pl.refs.iter().copied());
                }
            }
            for rc in &self.rects {
                if rc.pts.contains(&r) {
                    nb.extend(rc.pts.iter().copied());
                }
            }
            for cp in &self.coplanar {
                if cp.refs.contains(&r) {
                    nb.extend(cp.refs.iter().copied());
                }
            }
            for t in self.angles.iter().chain(&self.angles_3d) {
                if t.contains(&r) {
                    nb.extend(t.iter().copied());
                }
            }
            for pr in self.parallel.iter().chain(&self.equal) {
                if pr.a.contains(&r) || pr.b.contains(&r) {
                    nb.extend(pr.a.iter().copied());
                    nb.extend(pr.b.iter().copied());
                }
            }
            for sh in &self.shadows {
                if sh.top == r {
                    nb.push(sh.tip);
                } else if sh.tip == r {
                    nb.push(sh.top);
                }
            }
            for cv in &self.curves {
                if cv.refs.contains(&r) {
                    nb.extend(cv.refs.iter().copied());
                }
            }
            for bay in &self.bays {
                if bay.refs.contains(&r) {
                    nb.extend(bay.refs.iter().copied());
                }
            }
            nb.retain(|&o| o != r);
            nb
        };
        for _outer in 0..(2 * n + 8) {
            for _round in 0..(4 * n + 12) {
                sync(&xy, &z, x);
                let mut progress = false;
                let sun_dirs: Vec<Option<V3>> = (0..self.sun_groups.len())
                    .map(|g| {
                        let mut acc = [0.0; 3];
                        let mut cnt = 0usize;
                        for sh in &self.shadows {
                            if sh.group != g {
                                continue;
                            }
                            if let (Some(pt), Some(ps)) = (x[sh.top], x[sh.tip]) {
                                let d = sub(&pt, &ps);
                                let l = norm(&d);
                                if l > 1e-6 {
                                    acc = add(&acc, &d, 1.0 / l);
                                    cnt += 1;
                                }
                            }
                        }
                        if cnt > 0 && norm(&acc) > 1e-6 {
                            Some(unit(&acc))
                        } else {
                            None
                        }
                    })
                    .collect();
                for r in 0..n {
                    if xy[r].is_some() && z[r].is_some() {
                        continue;
                    }
                    for ctl in &self.controls {
                        if ctl.r == r {
                            if xy[r].is_none() {
                                if let Some(q) = ctl.xy {
                                    xy[r] = Some(q);
                                    progress = true;
                                }
                            }
                            if z[r].is_none() {
                                if let Some(cz) = ctl.z {
                                    z[r] = Some(cz);
                                    progress = true;
                                }
                            }
                        }
                    }
                    if xy[r].is_none() {
                        for &(a, b, _) in &self.verticals {
                            if a == r && xy[b].is_some() {
                                xy[r] = xy[b];
                                progress = true;
                                break;
                            }
                            if b == r && xy[a].is_some() {
                                xy[r] = xy[a];
                                progress = true;
                                break;
                            }
                        }
                    }
                    for rc in &self.rects {
                        if !rc.pts.contains(&r) {
                            continue;
                        }
                        match rc.orient {
                            RectOrient::Vertical => {
                                for (a, b) in [(rc.pts[0], rc.pts[3]), (rc.pts[1], rc.pts[2])] {
                                    if xy[r].is_none() {
                                        if a == r && xy[b].is_some() {
                                            xy[r] = xy[b];
                                            progress = true;
                                        } else if b == r && xy[a].is_some() {
                                            xy[r] = xy[a];
                                            progress = true;
                                        }
                                    }
                                    if z[r].is_none() {
                                        if a == r && z[b].is_some() {
                                            z[r] = z[b].map(|height| height - rc.h);
                                            progress = true;
                                        } else if b == r && z[a].is_some() {
                                            z[r] = z[a].map(|height| height + rc.h);
                                            progress = true;
                                        }
                                    }
                                }
                                if z[r].is_none() {
                                    for (a, b) in [(rc.pts[0], rc.pts[1]), (rc.pts[3], rc.pts[2])] {
                                        if a == r && z[b].is_some() {
                                            z[r] = z[b];
                                            progress = true;
                                        } else if b == r && z[a].is_some() {
                                            z[r] = z[a];
                                            progress = true;
                                        }
                                    }
                                }
                            }
                            RectOrient::Horizontal => {
                                if z[r].is_none() {
                                    let zs: Vec<f64> = rc.pts.iter().filter_map(|&o| z[o]).collect();
                                    if !zs.is_empty() {
                                        z[r] = Some(zs.iter().sum::<f64>() / zs.len() as f64);
                                        progress = true;
                                    }
                                }
                            }
                            RectOrient::Any => {}
                        }
                        if xy[r].is_none() || z[r].is_none() {
                            let [p0, p1, p2, p3] = rc.pts;
                            let quads =
                                [(p0, p1, p3, p2), (p1, p0, p2, p3), (p2, p1, p3, p0), (p3, p0, p2, p1)];
                            for (t, a, b, opp) in quads {
                                if t == r {
                                    if xy[r].is_none() {
                                        if let (Some(qa), Some(qb), Some(qo)) = (xy[a], xy[b], xy[opp]) {
                                            xy[r] = Some([qa[0] + qb[0] - qo[0], qa[1] + qb[1] - qo[1]]);
                                            progress = true;
                                        }
                                    }
                                    if z[r].is_none() {
                                        if let (Some(za), Some(zb), Some(zo)) = (z[a], z[b], z[opp]) {
                                            z[r] = Some(za + zb - zo);
                                            progress = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if z[r].is_none() {
                        for lv in &self.levels {
                            if !lv.refs.contains(&r) {
                                continue;
                            }
                            let zs: Vec<f64> = lv.refs.iter().filter_map(|&o| z[o]).collect();
                            if !zs.is_empty() {
                                z[r] = Some(zs.iter().sum::<f64>() / zs.len() as f64);
                                progress = true;
                                break;
                            }
                            if let Some(lz) = lv.z {
                                let dz = if self.abs_z { Some(0.0) } else { z[self.datum_ref] };
                                if let Some(dz0) = dz {
                                    z[r] = Some(dz0 + lz);
                                    progress = true;
                                    break;
                                }
                            }
                        }
                    }
                    if let (Some(q), None) = (xy[r], z[r]) {
                        for b in &self.bars {
                            let other = if b.a == r {
                                Some(b.b)
                            } else if b.b == r {
                                Some(b.a)
                            } else {
                                None
                            };
                            if let Some(o) = other {
                                if let Some(po) = x[o] {
                                    let h = (q[0] - po[0]).hypot(q[1] - po[1]);
                                    if b.l >= h - 1e-6 {
                                        let dz_mag = (b.l * b.l - h * h).max(0.0).sqrt();
                                        let sign =
                                            if self.verticals.iter().any(|&(va, vb, _)| va == r && vb == o) {
                                                -1.0
                                            } else {
                                                1.0
                                            };
                                        z[r] = Some(po[2] + sign * dz_mag);
                                        progress = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if xy[r].is_none() || z[r].is_none() {
                        for bay in &self.bays {
                            if let Some(pos) = bay.refs.iter().position(|&o| o == r) {
                                let known: Vec<(f64, V3)> = bay
                                    .refs
                                    .iter()
                                    .zip(&bay.indices)
                                    .filter_map(|(&o, &idx)| x[o].map(|p| (idx, p)))
                                    .collect();
                                if known.len() >= 2 {
                                    let im = known.iter().map(|(i, _)| *i).sum::<f64>() / known.len() as f64;
                                    let pm = known
                                        .iter()
                                        .fold([0.0; 3], |s, (_, p)| add(&s, p, 1.0 / known.len() as f64));
                                    let den: f64 = known.iter().map(|(i, _)| (i - im).powi(2)).sum();
                                    if den > 1e-9 {
                                        let mut v = [0.0; 3];
                                        for (i, p) in &known {
                                            for k in 0..3 {
                                                v[k] += (i - im) * (p[k] - pm[k]) / den;
                                            }
                                        }
                                        let est = add(&pm, &v, bay.indices[pos] - im);
                                        if xy[r].is_none() {
                                            xy[r] = Some([est[0], est[1]]);
                                            progress = true;
                                        }
                                        if z[r].is_none() {
                                            z[r] = Some(est[2]);
                                            progress = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if xy[r].is_none() {
                        let lines = collect_lines(r, &xy);
                        if lines.len() >= 2 {
                            let (mut a00, mut a01, mut a11, mut b0, mut b1) = (0.0, 0.0, 0.0, 0.0, 0.0);
                            for l in &lines {
                                a00 += l[0] * l[0];
                                a01 += l[0] * l[1];
                                a11 += l[1] * l[1];
                                b0 += l[0] * l[2];
                                b1 += l[1] * l[2];
                            }
                            let det = a00 * a11 - a01 * a01;
                            if det > 0.01 {
                                xy[r] = Some([(a11 * b0 - a01 * b1) / det, (a00 * b1 - a01 * b0) / det]);
                                progress = true;
                            }
                        }
                    }
                    if xy[r].is_none() {
                        if let Some(zr) = z[r] {
                            let lines = collect_lines(r, &xy);
                            if !lines.is_empty() {
                                let l = lines[0];
                                for b in &self.bars {
                                    let other = if b.a == r {
                                        Some(b.b)
                                    } else if b.b == r {
                                        Some(b.a)
                                    } else {
                                        None
                                    };
                                    if let Some(o) = other {
                                        if let Some(po) = x[o] {
                                            let rh2 = b.l * b.l - (zr - po[2]).powi(2);
                                            if rh2 >= 0.0 {
                                                let d_perp = l[0] * po[0] + l[1] * po[1] - l[2];
                                                let t2 = rh2 - d_perp * d_perp;
                                                if t2 >= 0.0 {
                                                    let foot = [po[0] - d_perp * l[0], po[1] - d_perp * l[1]];
                                                    let t = t2.sqrt();
                                                    xy[r] = Some([foot[0] - l[1] * t, foot[1] + l[0] * t]);
                                                    progress = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for sh in &self.shadows {
                        let Some(sv) = sun_dirs[sh.group] else { continue };
                        let sh_h = sv[0].hypot(sv[1]);
                        if sh.top == r {
                            if let Some(ptip) = x[sh.tip] {
                                if let Some(q) = xy[r] {
                                    if z[r].is_none() && sh_h > 1e-4 && sv[2] > 1e-4 {
                                        let h = (q[0] - ptip[0]).hypot(q[1] - ptip[1]);
                                        z[r] = Some(ptip[2] + h * sv[2] / sh_h);
                                        progress = true;
                                    }
                                } else if let Some(zr) = z[r] {
                                    if sv[2].abs() > 1e-4 {
                                        let t = (zr - ptip[2]) / sv[2];
                                        xy[r] = Some([ptip[0] + t * sv[0], ptip[1] + t * sv[1]]);
                                        progress = true;
                                    }
                                }
                            }
                        } else if sh.tip == r {
                            if let Some(ptop) = x[sh.top] {
                                if let Some(q) = xy[r] {
                                    if z[r].is_none() && sh_h > 1e-4 && sv[2] > 1e-4 {
                                        let h = (ptop[0] - q[0]).hypot(ptop[1] - q[1]);
                                        z[r] = Some(ptop[2] - h * sv[2] / sh_h);
                                        progress = true;
                                    }
                                } else if let Some(zr) = z[r] {
                                    if sv[2].abs() > 1e-4 {
                                        let t = (ptop[2] - zr) / sv[2];
                                        xy[r] = Some([ptop[0] - t * sv[0], ptop[1] - t * sv[1]]);
                                        progress = true;
                                    }
                                }
                            }
                        }
                    }
                    if let (Some(q), None) = (xy[r], z[r]) {
                        for cp in &self.coplanar {
                            if !cp.refs.contains(&r) {
                                continue;
                            }
                            let known: Vec<V3> = cp.refs.iter().filter_map(|&o| x[o]).collect();
                            if known.len() >= 3 {
                                let mu =
                                    known.iter().fold([0.0; 3], |s, p| add(&s, p, 1.0 / known.len() as f64));
                                let mut cov = vec![vec![0.0; 3]; 3];
                                for p in &known {
                                    let d = sub(p, &mu);
                                    for i in 0..3 {
                                        for j in 0..3 {
                                            cov[i][j] += d[i] * d[j];
                                        }
                                    }
                                }
                                let (_, vecs) = sym_eig(&cov);
                                let nv = [vecs[0][0], vecs[0][1], vecs[0][2]];
                                if nv[2].abs() > 0.1 {
                                    z[r] = Some(
                                        mu[2] - (nv[0] * (q[0] - mu[0]) + nv[1] * (q[1] - mu[1])) / nv[2],
                                    );
                                    progress = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if !progress {
                    break;
                }
            }
            sync(&xy, &z, x);
            let mut unresolved = None;
            for r in 0..n {
                if xy[r].is_none() || z[r].is_none() {
                    unresolved = Some(r);
                    break;
                }
            }
            let Some(r) = unresolved else {
                break;
            };
            let mut used_shadow_default = false;
            for sh in &self.shadows {
                if sh.top == r && z[r].is_none() {
                    if let (Some(ptip), Some(q)) = (x[sh.tip], xy[r]) {
                        let h = (q[0] - ptip[0]).hypot(q[1] - ptip[1]);
                        z[r] = Some(ptip[2] + h.max(1.0));
                        used_shadow_default = true;
                        break;
                    }
                }
            }
            if used_shadow_default {
                continue;
            }
            let nbs = neighbors_of(r);
            let nb_xy: Vec<V2> = nbs.iter().filter_map(|&o| xy[o]).collect();
            let all_xy: Vec<V2> = xy.iter().filter_map(|q| *q).collect();
            if xy[r].is_none() {
                let mut q = if !nb_xy.is_empty() {
                    [
                        nb_xy.iter().map(|p| p[0]).sum::<f64>() / nb_xy.len() as f64,
                        nb_xy.iter().map(|p| p[1]).sum::<f64>() / nb_xy.len() as f64,
                    ]
                } else if !all_xy.is_empty() {
                    [
                        all_xy.iter().map(|p| p[0]).sum::<f64>() / all_xy.len() as f64,
                        all_xy.iter().map(|p| p[1]).sum::<f64>() / all_xy.len() as f64,
                    ]
                } else {
                    [0.0, 0.0]
                };
                let lines = collect_lines(r, &xy);
                if let Some(l) = lines.first() {
                    let d = l[0] * q[0] + l[1] * q[1] - l[2];
                    q = [q[0] - d * l[0], q[1] - d * l[1]];
                }
                for b in &self.bars {
                    let other = if b.a == r {
                        Some(b.b)
                    } else if b.b == r {
                        Some(b.a)
                    } else {
                        None
                    };
                    if let Some(o) = other {
                        if let Some(qo) = xy[o] {
                            if (q[0] - qo[0]).hypot(q[1] - qo[1]) < 1e-4 {
                                let dir = lines.first().map(|l| [-l[1], l[0]]).unwrap_or([1.0, 0.0]);
                                q = [qo[0] + dir[0] * b.l, qo[1] + dir[1] * b.l];
                            }
                        }
                    }
                }
                xy[r] = Some(q);
            }
            if z[r].is_none() {
                let vert_low = self.verticals.iter().find_map(|&(a, b, _)| (b == r).then(|| z[a]).flatten());
                let vert_hi = self.verticals.iter().find_map(|&(a, b, _)| (a == r).then(|| z[b]).flatten());
                let nb_z: Vec<f64> = nbs.iter().filter_map(|&o| z[o]).collect();
                let dz0 = if self.abs_z { 0.0 } else { z[self.datum_ref].unwrap_or(0.0) };
                z[r] = Some(if let Some(zl) = vert_low {
                    zl + 1.0
                } else if let Some(zh) = vert_hi {
                    zh - 1.0
                } else if !nb_z.is_empty() {
                    nb_z.iter().sum::<f64>() / nb_z.len() as f64
                } else {
                    dz0
                });
            }
        }
        sync(&xy, &z, x);
    }
}
