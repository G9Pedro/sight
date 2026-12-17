//! Filter connected components and rebuild indexed vertex attributes.

use super::*;

pub(super) fn find_root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

pub fn remove_small_components(
    triangles: &mut Vec<[u32; 3]>,
    vertex_count: usize,
    min_triangles: usize,
) -> usize {
    let mut parent: Vec<u32> = (0..vertex_count as u32).collect();
    for t in triangles.iter() {
        let a = find_root(&mut parent, t[0]);
        for &vertex in &t[1..3] {
            let b = find_root(&mut parent, vertex);
            if a != b {
                parent[b as usize] = a;
            }
        }
    }
    let mut count = vec![0u32; vertex_count];
    for t in triangles.iter() {
        let r = find_root(&mut parent, t[0]);
        count[r as usize] += 1;
    }
    let largest = count.iter().copied().max().unwrap_or(0);
    let limit = (min_triangles.min(u32::MAX as usize) as u32).min(largest);
    let before = triangles.len();
    triangles.retain(|t| count[find_root(&mut parent, t[0]) as usize] >= limit);
    before - triangles.len()
}

pub fn compact(mesh: &mut Mesh) {
    let mut remap = vec![u32::MAX; mesh.positions.len()];
    let mut next = 0u32;
    for t in &mesh.triangles {
        for &v in t {
            if remap[v as usize] == u32::MAX {
                remap[v as usize] = next;
                next += 1;
            }
        }
    }
    let keep = |src: &[[f32; 3]]| {
        let mut dst = vec![[0.0f32; 3]; next as usize];
        for (i, &r) in remap.iter().enumerate() {
            if r != u32::MAX && i < src.len() {
                dst[r as usize] = src[i];
            }
        }
        dst
    };
    let mut colors = vec![[0u8; 3]; next as usize];
    for (i, &r) in remap.iter().enumerate() {
        if r != u32::MAX && i < mesh.colors.len() {
            colors[r as usize] = mesh.colors[i];
        }
    }
    mesh.positions = keep(&mesh.positions);
    mesh.normals = if mesh.normals.is_empty() { vec![] } else { keep(&mesh.normals) };
    mesh.colors = colors;
    for t in &mut mesh.triangles {
        *t = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
    }
}

pub fn compute_normals(mesh: &mut Mesh) {
    let mut acc = vec![[0.0f64; 3]; mesh.positions.len()];
    for t in &mesh.triangles {
        let p: [[f64; 3]; 3] = std::array::from_fn(|k| mesh.positions[t[k] as usize].map(f64::from));
        let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        for &v in t {
            for k in 0..3 {
                acc[v as usize][k] += n[k];
            }
        }
    }
    mesh.normals = acc
        .iter()
        .map(|n| {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l > 0.0 && l.is_finite() {
                [(n[0] / l) as f32, (n[1] / l) as f32, (n[2] / l) as f32]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();
}
