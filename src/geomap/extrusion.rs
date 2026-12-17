//! Triangulate profiles and extrude walls, openings and columns.

use super::*;

// =============================================================================
// Watertight 3D Architectural Mesh Synthesis (Extruded Footprints, Walls w/ Openings, Columns)
// =============================================================================

fn push_tri(mesh: &mut Mesh, a: V3, b: V3, c: V3, color: [u8; 3]) {
    let e1 = sub(&b, &a);
    let e2 = sub(&c, &a);
    let n = cross(&e1, &e2);
    let nl = norm(&n);
    if nl < 1e-12 {
        return;
    }
    let nu = [(n[0] / nl) as f32, (n[1] / nl) as f32, (n[2] / nl) as f32];
    let base = mesh.positions.len() as u32;
    for p in [a, b, c] {
        mesh.positions.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        mesh.normals.push(nu);
        mesh.colors.push(color);
    }
    mesh.triangles.push([base, base + 1, base + 2]);
}

fn push_quad(mesh: &mut Mesh, a: V3, b: V3, c: V3, d: V3, color: [u8; 3]) {
    push_tri(mesh, a, b, c, color);
    push_tri(mesh, a, c, d, color);
}

fn ear_clip_triangulate(poly: &[V2]) -> Vec<[usize; 3]> {
    let n = poly.len();
    if n < 3 {
        return vec![];
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    let mut idx: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n - 2);
    let cross2 = |a: V2, b: V2, c: V2| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let in_tri = |p: V2, a: V2, b: V2, c: V2| {
        let c1 = cross2(a, b, p);
        let c2 = cross2(b, c, p);
        let c3 = cross2(c, a, p);
        c1 >= -1e-9 && c2 >= -1e-9 && c3 >= -1e-9
    };
    let mut guard = 0;
    while idx.len() > 3 && guard < n * n + 8 {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let i0 = idx[(i + m - 1) % m];
            let i1 = idx[i];
            let i2 = idx[(i + 1) % m];
            let (a, b, c) = (poly[i0], poly[i1], poly[i2]);
            if cross2(a, b, c) <= 1e-10 {
                continue;
            }
            let any_inside = idx.iter().any(|&k| k != i0 && k != i1 && k != i2 && in_tri(poly[k], a, b, c));
            if !any_inside {
                tris.push([i0, i1, i2]);
                idx.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback fan for slightly self-touching polygons
            for i in 1..idx.len() - 1 {
                tris.push([idx[0], idx[i], idx[i + 1]]);
            }
            return tris;
        }
    }
    if idx.len() == 3 {
        tris.push([idx[0], idx[1], idx[2]]);
    }
    tris
}

fn extrude_footprint(mesh: &mut Mesh, fp: &Footprint) {
    let poly = ensure_ccw(fp.polygon.clone());
    if poly.len() < 3 || fp.height_m <= 1e-4 {
        return;
    }
    let z0 = fp.base_z;
    let z1 = fp.base_z + fp.height_m;
    let roof_col = [
        ((fp.color[0] as u16 * 85) / 100) as u8,
        ((fp.color[1] as u16 * 85) / 100) as u8,
        ((fp.color[2] as u16 * 92) / 100) as u8,
    ];
    // Side walls (CCW outer -> outward normals)
    for i in 0..poly.len() {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % poly.len()];
        push_quad(
            mesh,
            [p0[0], p0[1], z0],
            [p1[0], p1[1], z0],
            [p1[0], p1[1], z1],
            [p0[0], p0[1], z1],
            fp.color,
        );
    }
    // Roof & floor caps via ear-clipping (handles non-convex L/U/T floorplans cleanly!)
    let tris = ear_clip_triangulate(&poly);
    for [i0, i1, i2] in tris {
        let (a, b, c) = (poly[i0], poly[i1], poly[i2]);
        push_tri(mesh, [a[0], a[1], z1], [b[0], b[1], z1], [c[0], c[1], z1], roof_col);
        push_tri(mesh, [a[0], a[1], z0], [c[0], c[1], z0], [b[0], b[1], z0], [90, 96, 108]);
    }
}

fn push_wall_box(mesh: &mut Mesh, a: V2, b: V2, half_t: f64, z0: f64, z1: f64, col: [u8; 3]) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if len < 1e-4 || z1 <= z0 + 1e-4 {
        return;
    }
    let nx = -dy / len * half_t;
    let ny = dx / len * half_t;
    let poly =
        vec![[a[0] - nx, a[1] - ny], [b[0] - nx, b[1] - ny], [b[0] + nx, b[1] + ny], [a[0] + nx, a[1] + ny]];
    extrude_footprint(
        mesh,
        &Footprint {
            id: String::new(),
            name: String::new(),
            kind: "wall".into(),
            polygon: poly,
            base_z: z0,
            height_m: z1 - z0,
            sigma_m: None,
            color: col,
        },
    );
}

fn extrude_wall(mesh: &mut Mesh, w: &WallSeg) {
    let dx = w.b[0] - w.a[0];
    let dy = w.b[1] - w.a[1];
    let len = dx.hypot(dy);
    if len < 1e-4 {
        return;
    }
    let half_t = 0.5 * w.thickness_m.max(0.04);
    let wall_col = [212, 218, 228];
    let pt_at = |s: f64| -> V2 {
        let t = (s / len).clamp(0.0, 1.0);
        [w.a[0] + dx * t, w.a[1] + dy * t]
    };
    if w.openings.is_empty() {
        push_wall_box(mesh, w.a, w.b, half_t, w.base_z, w.base_z + w.height_m, wall_col);
        return;
    }
    let mut ops = w.openings.clone();
    ops.sort_by(|a, b| a.offset_m.total_cmp(&b.offset_m));
    let mut cursor = 0.0;
    for op in &ops {
        let s0 = op.offset_m.clamp(cursor, len);
        let s1 = (op.offset_m + op.width_m).clamp(s0, len);
        if s0 > cursor + 1e-3 {
            push_wall_box(mesh, pt_at(cursor), pt_at(s0), half_t, w.base_z, w.base_z + w.height_m, wall_col);
        }
        // Sill below opening (for windows)
        if op.sill_m > 1e-3 {
            push_wall_box(mesh, pt_at(s0), pt_at(s1), half_t, w.base_z, w.base_z + op.sill_m, wall_col);
        }
        // Header lintel above opening
        let top_op = w.base_z + op.sill_m + op.height_m;
        if top_op < w.base_z + w.height_m - 1e-3 {
            push_wall_box(mesh, pt_at(s0), pt_at(s1), half_t, top_op, w.base_z + w.height_m, wall_col);
        }
        cursor = s1;
    }
    if cursor < len - 1e-3 {
        push_wall_box(mesh, pt_at(cursor), w.b, half_t, w.base_z, w.base_z + w.height_m, wall_col);
    }
}

fn extrude_column(mesh: &mut Mesh, c: &ColumnSpec) {
    let segs = 24usize;
    let poly: Vec<V2> = (0..segs)
        .map(|i| {
            let a = 2.0 * PI * i as f64 / segs as f64;
            [c.center[0] + c.radius_m * a.cos(), c.center[1] + c.radius_m * a.sin()]
        })
        .collect();
    extrude_footprint(
        mesh,
        &Footprint {
            id: c.id.clone(),
            name: c.id.clone(),
            kind: "column".into(),
            polygon: poly,
            base_z: c.base_z,
            height_m: c.height_m,
            sigma_m: None,
            color: c.color,
        },
    );
}

pub fn build_3d_mesh(plan: &GeoModelPlan) -> Mesh {
    let mut mesh = Mesh::default();
    for fp in &plan.footprints {
        extrude_footprint(&mut mesh, fp);
    }
    for w in &plan.walls {
        extrude_wall(&mut mesh, w);
    }
    for c in &plan.columns {
        extrude_column(&mut mesh, c);
    }
    mesh
}
