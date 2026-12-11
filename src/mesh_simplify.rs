//! Quadric-error-metric mesh decimation (Garland-Heckbert quadrics, collapsed in threshold passes).
//!
//! Edges are collapsed in rounds of rising error threshold rather than from a global heap, which
//! keeps the work linear in the triangle count. Open boundaries are held by constraint quadrics
//! and only collapse along themselves; collapses that would flip a face or pinch the surface into
//! a non-manifold edge are refused.

use crate::mesh::Mesh;

type Sym = [f64; 10];

fn plane_quadric(a: f64, b: f64, c: f64, d: f64, w: f64) -> Sym {
    [w * a * a, w * a * b, w * a * c, w * a * d, w * b * b, w * b * c, w * b * d, w * c * c, w * c * d, w * d * d]
}

fn add(a: &Sym, b: &Sym) -> Sym {
    std::array::from_fn(|k| a[k] + b[k])
}

#[allow(clippy::too_many_arguments)]
fn det(q: &Sym, a11: usize, a12: usize, a13: usize, a21: usize, a22: usize, a23: usize, a31: usize, a32: usize, a33: usize) -> f64 {
    q[a11] * q[a22] * q[a33] + q[a13] * q[a21] * q[a32] + q[a12] * q[a23] * q[a31] - q[a13] * q[a22] * q[a31] - q[a11] * q[a23] * q[a32] - q[a12] * q[a21] * q[a33]
}

fn quadric_error(q: &Sym, p: &[f64; 3]) -> f64 {
    let (x, y, z) = (p[0], p[1], p[2]);
    q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y + q[7] * z * z + 2.0 * q[8] * z + q[9]
}

fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: &[f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt();
    if l > 0.0 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0; 3]
    }
}

#[derive(Clone)]
struct Tri {
    v: [u32; 3],
    err: [f64; 4],
    n: [f64; 3],
    deleted: bool,
    dirty: bool,
}

#[derive(Clone)]
struct Vert {
    p: [f64; 3],
    q: Sym,
    color: [f32; 3],
    normal: [f32; 3],
    tstart: u32,
    tcount: u32,
    border: bool,
}

#[derive(Clone, Copy)]
struct Ref {
    tid: u32,
    tvertex: u8,
}

struct Simplifier {
    tris: Vec<Tri>,
    verts: Vec<Vert>,
    refs: Vec<Ref>,
    stamp: Vec<u32>,
    epoch: u32,
}

impl Simplifier {
    /// Error of collapsing edge (i0, i1) and the position that attains it.
    fn edge_error(&self, i0: u32, i1: u32) -> (f64, [f64; 3]) {
        let (a, b) = (&self.verts[i0 as usize], &self.verts[i1 as usize]);
        let q = add(&a.q, &b.q);
        let border = a.border && b.border;
        let d = det(&q, 0, 1, 2, 1, 4, 5, 2, 5, 7);
        let mid = [(a.p[0] + b.p[0]) * 0.5, (a.p[1] + b.p[1]) * 0.5, (a.p[2] + b.p[2]) * 0.5];
        if !border && d.abs() > 1e-10 {
            let p = [-det(&q, 1, 2, 3, 4, 5, 6, 5, 7, 8) / d, det(&q, 0, 2, 3, 1, 5, 6, 2, 7, 8) / d, -det(&q, 0, 1, 3, 1, 4, 6, 2, 5, 8) / d];
            let edge2 = dot(&sub(&a.p, &b.p), &sub(&a.p, &b.p));
            if p.iter().all(|v| v.is_finite()) && dot(&sub(&p, &mid), &sub(&p, &mid)) <= 4.0 * edge2 {
                return (quadric_error(&q, &p).max(0.0), p);
            }
        }
        let mut best = (f64::INFINITY, mid);
        for p in [a.p, b.p, mid] {
            let e = quadric_error(&q, &p).max(0.0);
            if e < best.0 {
                best = (e, p);
            }
        }
        best
    }

    fn triangle_normal(&self, v: &[u32; 3]) -> [f64; 3] {
        let p: [[f64; 3]; 3] = std::array::from_fn(|k| self.verts[v[k] as usize].p);
        unit(&cross(&sub(&p[1], &p[0]), &sub(&p[2], &p[0])))
    }

    /// Would moving vertex `i0` to `p` (when collapsing it with `i1`) fold a neighbouring face?
    /// Marks in `deleted` the faces of `i0` that the collapse removes.
    fn flipped(&self, p: &[f64; 3], i0: u32, i1: u32, deleted: &mut Vec<bool>) -> bool {
        let v0 = &self.verts[i0 as usize];
        deleted.clear();
        for k in 0..v0.tcount {
            let r = self.refs[(v0.tstart + k) as usize];
            let t = &self.tris[r.tid as usize];
            if t.deleted {
                deleted.push(false);
                continue;
            }
            let s = r.tvertex as usize;
            let (id1, id2) = (t.v[(s + 1) % 3], t.v[(s + 2) % 3]);
            if id1 == i1 || id2 == i1 {
                deleted.push(true);
                continue;
            }
            deleted.push(false);
            let d1 = unit(&sub(&self.verts[id1 as usize].p, p));
            let d2 = unit(&sub(&self.verts[id2 as usize].p, p));
            if dot(&d1, &d2).abs() > 0.999 {
                return true;
            }
            if dot(&unit(&cross(&d1, &d2)), &t.n) < 0.2 {
                return true;
            }
        }
        false
    }

    /// Number of vertices adjacent to both ends of the edge. A collapse keeps the surface
    /// manifold only when these are exactly the apexes of the faces on the edge.
    fn common_neighbours(&mut self, i0: u32, i1: u32) -> usize {
        self.epoch += 2;
        let e = self.epoch;
        let v0 = self.verts[i0 as usize].clone();
        for k in 0..v0.tcount {
            let r = self.refs[(v0.tstart + k) as usize];
            let t = &self.tris[r.tid as usize];
            if t.deleted {
                continue;
            }
            for &u in &t.v {
                self.stamp[u as usize] = e;
            }
        }
        let v1 = self.verts[i1 as usize].clone();
        let mut common = 0;
        for k in 0..v1.tcount {
            let r = self.refs[(v1.tstart + k) as usize];
            let t = &self.tris[r.tid as usize];
            if t.deleted {
                continue;
            }
            for &u in &t.v {
                if u != i0 && u != i1 && self.stamp[u as usize] == e {
                    self.stamp[u as usize] = e + 1;
                    common += 1;
                }
            }
        }
        common
    }

    fn update_triangles(&mut self, i0: u32, from: u32, deleted: &[bool], removed: &mut usize) {
        let (tstart, tcount) = (self.verts[from as usize].tstart, self.verts[from as usize].tcount);
        for k in 0..tcount {
            let r = self.refs[(tstart + k) as usize];
            if self.tris[r.tid as usize].deleted {
                continue;
            }
            if deleted[k as usize] {
                self.tris[r.tid as usize].deleted = true;
                *removed += 1;
                continue;
            }
            let mut v = self.tris[r.tid as usize].v;
            v[r.tvertex as usize] = i0;
            let e0 = self.edge_error(v[0], v[1]).0;
            let e1 = self.edge_error(v[1], v[2]).0;
            let e2 = self.edge_error(v[2], v[0]).0;
            let n = self.triangle_normal(&v);
            let t = &mut self.tris[r.tid as usize];
            t.v = v;
            t.dirty = true;
            t.err = [e0, e1, e2, e0.min(e1).min(e2)];
            t.n = n;
            self.refs.push(r);
        }
    }

    /// Drop deleted faces and rebuild the vertex -> face references.
    fn rebuild(&mut self) {
        self.tris.retain(|t| !t.deleted);
        for v in &mut self.verts {
            v.tstart = 0;
            v.tcount = 0;
        }
        for t in &self.tris {
            for &v in &t.v {
                self.verts[v as usize].tcount += 1;
            }
        }
        let mut start = 0;
        for v in &mut self.verts {
            v.tstart = start;
            start += v.tcount;
            v.tcount = 0;
        }
        self.refs.clear();
        self.refs.resize(start as usize, Ref { tid: 0, tvertex: 0 });
        for (i, t) in self.tris.iter().enumerate() {
            for (j, &vi) in t.v.iter().enumerate() {
                let v = &mut self.verts[vi as usize];
                self.refs[(v.tstart + v.tcount) as usize] = Ref { tid: i as u32, tvertex: j as u8 };
                v.tcount += 1;
            }
        }
    }

    fn init(&mut self) {
        for i in 0..self.tris.len() {
            let v = self.tris[i].v;
            let n = self.triangle_normal(&v);
            self.tris[i].n = n;
            let d = -dot(&n, &self.verts[v[0] as usize].p);
            let q = plane_quadric(n[0], n[1], n[2], d, 1.0);
            for &k in &v {
                self.verts[k as usize].q = add(&self.verts[k as usize].q, &q);
            }
        }
        self.rebuild();
        // An edge seen from one face only is on the open boundary: flag its ends and pin them to
        // the plane through the edge, perpendicular to that face.
        let mut seen: Vec<(u32, u32, u32)> = vec![];
        for i in 0..self.verts.len() {
            let (tstart, tcount) = (self.verts[i].tstart, self.verts[i].tcount);
            seen.clear();
            for k in 0..tcount {
                let r = self.refs[(tstart + k) as usize];
                for &u in &self.tris[r.tid as usize].v {
                    if u as usize == i {
                        continue;
                    }
                    match seen.iter_mut().find(|s| s.0 == u) {
                        Some(s) => s.1 += 1,
                        None => seen.push((u, 1, r.tid)),
                    }
                }
            }
            for &(u, count, tid) in &seen {
                if count != 1 {
                    continue;
                }
                self.verts[i].border = true;
                let edge = sub(&self.verts[u as usize].p, &self.verts[i].p);
                let m = unit(&cross(&edge, &self.tris[tid as usize].n));
                if m == [0.0; 3] {
                    continue;
                }
                let d = -dot(&m, &self.verts[i].p);
                self.verts[i].q = add(&self.verts[i].q, &plane_quadric(m[0], m[1], m[2], d, 8.0));
            }
        }
        for i in 0..self.tris.len() {
            let v = self.tris[i].v;
            let e0 = self.edge_error(v[0], v[1]).0;
            let e1 = self.edge_error(v[1], v[2]).0;
            let e2 = self.edge_error(v[2], v[0]).0;
            self.tris[i].err = [e0, e1, e2, e0.min(e1).min(e2)];
        }
    }

    fn run(&mut self, target: usize) {
        self.init();
        let start_count = self.tris.len();
        let mut removed = 0usize;
        let mut deleted0: Vec<bool> = vec![];
        let mut deleted1: Vec<bool> = vec![];
        for iter in 0..120 {
            if start_count - removed <= target {
                break;
            }
            if iter > 0 && iter % 4 == 0 {
                self.rebuild();
            }
            for t in &mut self.tris {
                t.dirty = false;
            }
            let threshold = 1e-6 * ((iter + 3) as f64).powi(5);
            let before = removed;
            'faces: for i in 0..self.tris.len() {
                let t = &self.tris[i];
                if t.err[3] > threshold || t.deleted || t.dirty {
                    continue;
                }
                for j in 0..3 {
                    if self.tris[i].err[j] >= threshold {
                        continue;
                    }
                    let (i0, i1) = (self.tris[i].v[j], self.tris[i].v[(j + 1) % 3]);
                    let (b0, b1) = (self.verts[i0 as usize].border, self.verts[i1 as usize].border);
                    if b0 != b1 {
                        continue;
                    }
                    let (_, p) = self.edge_error(i0, i1);
                    if self.flipped(&p, i0, i1, &mut deleted0) || self.flipped(&p, i1, i0, &mut deleted1) {
                        continue;
                    }
                    let shared = deleted0.iter().filter(|d| **d).count();
                    if shared != if b0 { 1 } else { 2 } || self.common_neighbours(i0, i1) != shared {
                        continue;
                    }
                    let (pa, pb) = (self.verts[i0 as usize].p, self.verts[i1 as usize].p);
                    let ab = sub(&pb, &pa);
                    let along = (dot(&sub(&p, &pa), &ab) / dot(&ab, &ab).max(1e-30)).clamp(0.0, 1.0) as f32;
                    let cb = self.verts[i1 as usize].color;
                    let nb = self.verts[i1 as usize].normal;
                    let qb = self.verts[i1 as usize].q;
                    let v0 = &mut self.verts[i0 as usize];
                    v0.p = p;
                    v0.q = add(&v0.q, &qb);
                    for k in 0..3 {
                        v0.color[k] += along * (cb[k] - v0.color[k]);
                        v0.normal[k] += along * (nb[k] - v0.normal[k]);
                    }
                    let tstart = self.refs.len();
                    self.update_triangles(i0, i0, &deleted0, &mut removed);
                    self.update_triangles(i0, i1, &deleted1, &mut removed);
                    let tcount = self.refs.len() - tstart;
                    let v0 = &mut self.verts[i0 as usize];
                    if tcount as u32 <= v0.tcount {
                        let dst = v0.tstart as usize;
                        self.refs.copy_within(tstart..tstart + tcount, dst);
                        self.refs.truncate(tstart);
                    } else {
                        v0.tstart = tstart as u32;
                    }
                    v0.tcount = tcount as u32;
                    if start_count - removed <= target {
                        break 'faces;
                    }
                    break;
                }
            }
            // Past the point where thresholds stop mattering, a pass that removes nothing means
            // every remaining collapse is refused: stop instead of spinning.
            if removed == before && threshold > 1e3 {
                break;
            }
        }
        self.rebuild();
    }
}

/// Reduce `mesh` to about `target_triangles` faces by quadric-error edge collapses. Vertex colours
/// and normals are interpolated along each collapsed edge; a mesh without normals gets smooth
/// face-averaged ones.
pub fn decimate(mesh: &mut Mesh, target_triangles: usize) {
    if mesh.triangles.len() <= target_triangles || mesh.positions.is_empty() {
        return;
    }
    // Work in a centred frame with the mean edge as unit, so error thresholds are scale-free.
    let n = mesh.positions.len() as f64;
    let mut centre = [0.0f64; 3];
    for p in &mesh.positions {
        for k in 0..3 {
            centre[k] += p[k] as f64 / n;
        }
    }
    let mut edge_sum = 0.0;
    for t in &mesh.triangles {
        for k in 0..3 {
            let (a, b) = (mesh.positions[t[k] as usize], mesh.positions[t[(k + 1) % 3] as usize]);
            edge_sum += (0..3).map(|c| ((a[c] - b[c]) as f64).powi(2)).sum::<f64>().sqrt();
        }
    }
    let scale = edge_sum / (3.0 * mesh.triangles.len() as f64);
    if !(scale > 0.0) || !scale.is_finite() {
        return;
    }
    let verts: Vec<Vert> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, p)| Vert {
            p: std::array::from_fn(|k| (p[k] as f64 - centre[k]) / scale),
            q: [0.0; 10],
            color: mesh.colors.get(i).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).unwrap_or([200.0; 3]),
            normal: mesh.normals.get(i).copied().unwrap_or([0.0; 3]),
            tstart: 0,
            tcount: 0,
            border: false,
        })
        .collect();
    let tris: Vec<Tri> = mesh.triangles.iter().filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]).map(|t| Tri { v: *t, err: [0.0; 4], n: [0.0; 3], deleted: false, dirty: false }).collect();
    let mut s = Simplifier { stamp: vec![0; verts.len()], tris, verts, refs: vec![], epoch: 0 };
    s.run(target_triangles);
    mesh.positions = s.verts.iter().map(|v| std::array::from_fn(|k| (v.p[k] * scale + centre[k]) as f32)).collect();
    mesh.colors = s.verts.iter().map(|v| std::array::from_fn(|k| v.color[k].round().clamp(0.0, 255.0) as u8)).collect();
    let had_normals = mesh.normals.len() == s.verts.len();
    mesh.normals = if had_normals { s.verts.iter().map(|v| v.normal).collect() } else { vec![] };
    mesh.triangles = s.tris.iter().map(|t| t.v).collect();
    crate::mesh::compact(mesh);
    if had_normals {
        // Interpolated normals are renormalised; where they cancelled, fall back to the faces.
        let mut faces = Mesh { positions: mesh.positions.clone(), triangles: mesh.triangles.clone(), ..Default::default() };
        crate::mesh::compute_normals(&mut faces);
        for (n, f) in mesh.normals.iter_mut().zip(&faces.normals) {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            *n = if l > 0.3 { [n[0] / l, n[1] / l, n[2] / l] } else { *f };
        }
    } else {
        crate::mesh::compute_normals(mesh);
    }
}
