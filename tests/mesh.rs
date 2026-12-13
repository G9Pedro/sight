use sight::auto_types::{write_ply, AutoMesh, DensePoint};
use sight::mesh::{decimate, reconstruct, Mesh, MeshOptions};
use sight::mesh_io::{glb_bytes, parse_ply, stl_bytes, write_mesh, write_ply_mesh};
use std::collections::HashMap;
use std::path::PathBuf;

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn gauss(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }
}

fn point(p: [f64; 3], n: [f64; 3], rgb: [u8; 3]) -> DensePoint {
    DensePoint { xyz: p.map(|v| v as f32), normal: n.map(|v| v as f32), rgb, sigma_m: 0.0 }
}

/// Noisy samples of the unit sphere, red where x > 0 and blue elsewhere.
fn sphere_cloud(count: usize, noise: f64, seed: u64) -> Vec<DensePoint> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|_| {
            let z = 2.0 * rng.unit() - 1.0;
            let a = std::f64::consts::TAU * rng.unit();
            let r = (1.0 - z * z).sqrt();
            let n = [r * a.cos(), r * a.sin(), z];
            let d = 1.0 + noise * rng.gauss();
            point([n[0] * d, n[1] * d, n[2] * d], n, if n[0] > 0.0 { [220, 40, 30] } else { [30, 40, 220] })
        })
        .collect()
}

const BOX_HALF: [f64; 3] = [1.0, 0.6, 0.4];

/// A fixed rotation, so the box faces are not parallel to the reconstruction grid.
fn box_to_world(p: [f64; 3]) -> [f64; 3] {
    let (a, b) = (0.6f64, 0.35f64);
    let q = [p[0] * a.cos() - p[1] * a.sin(), p[0] * a.sin() + p[1] * a.cos(), p[2]];
    [q[0], q[1] * b.cos() - q[2] * b.sin(), q[1] * b.sin() + q[2] * b.cos()]
}

fn world_to_box(p: [f32; 3]) -> [f32; 3] {
    let (a, b) = (0.6f64, 0.35f64);
    let p = p.map(|v| v as f64);
    let q = [p[0], p[1] * b.cos() + p[2] * b.sin(), -p[1] * b.sin() + p[2] * b.cos()];
    [(q[0] * a.cos() + q[1] * a.sin()) as f32, (-q[0] * a.sin() + q[1] * a.cos()) as f32, q[2] as f32]
}

fn box_cloud(count: usize, noise: f64, seed: u64) -> Vec<DensePoint> {
    let mut rng = Rng(seed);
    let h = BOX_HALF;
    let areas = [h[1] * h[2], h[0] * h[2], h[0] * h[1]];
    let total: f64 = areas.iter().sum();
    (0..count)
        .map(|_| {
            let pick = rng.unit() * total;
            let axis = if pick < areas[0] { 0 } else if pick < areas[0] + areas[1] { 1 } else { 2 };
            let sign = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
            let mut p = [0.0; 3];
            let mut n = [0.0; 3];
            for k in 0..3 {
                p[k] = if k == axis { sign * h[k] + noise * rng.gauss() } else { (2.0 * rng.unit() - 1.0) * h[k] };
            }
            n[axis] = sign;
            point(box_to_world(p), box_to_world(n), [180, 170, 150])
        })
        .collect()
}

fn box_distance(p: [f32; 3]) -> f64 {
    let p = world_to_box(p);
    let q: [f64; 3] = std::array::from_fn(|k| (p[k] as f64).abs() - BOX_HALF[k]);
    let outside = q.iter().map(|v| v.max(0.0).powi(2)).sum::<f64>().sqrt();
    let inside = q[0].max(q[1]).max(q[2]).min(0.0);
    (outside + inside).abs()
}

/// How many triangles use each undirected edge, and whether every directed edge is unique.
fn edge_use(mesh: &Mesh) -> (HashMap<(u32, u32), u32>, bool) {
    let mut undirected: HashMap<(u32, u32), u32> = HashMap::new();
    let mut directed: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &mesh.triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *undirected.entry((a.min(b), a.max(b))).or_default() += 1;
            *directed.entry((a, b)).or_default() += 1;
        }
    }
    let consistent = directed.values().all(|&c| c == 1);
    (undirected, consistent)
}

fn assert_closed(mesh: &Mesh) {
    let (edges, consistent) = edge_use(mesh);
    let open = edges.values().filter(|&&c| c != 2).count();
    assert_eq!(open, 0, "{open} of {} edges are not shared by exactly two triangles", edges.len());
    assert!(consistent, "neighbouring triangles disagree on orientation");
}

fn signed_volume(mesh: &Mesh) -> f64 {
    mesh.triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| mesh.positions[v as usize].map(|x| x as f64));
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum()
}

fn area(mesh: &Mesh) -> f64 {
    mesh.triangles.iter().map(|t| face_normal(mesh, t).iter().map(|v| v * v).sum::<f64>().sqrt() * 0.5).sum()
}

fn face_normal(mesh: &Mesh, t: &[u32; 3]) -> [f64; 3] {
    let [a, b, c] = t.map(|v| mesh.positions[v as usize].map(|x| x as f64));
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
}

fn nearest_vertex(mesh: &Mesh, p: [f32; 3]) -> f64 {
    mesh.positions.iter().map(|q| (0..3).map(|k| ((q[k] - p[k]) as f64).powi(2)).sum::<f64>()).fold(f64::INFINITY, f64::min).sqrt()
}

fn assert_well_formed(mesh: &Mesh) {
    assert_eq!(mesh.normals.len(), mesh.positions.len());
    assert_eq!(mesh.colors.len(), mesh.positions.len());
    let n = mesh.positions.len() as u32;
    assert!(mesh.triangles.iter().all(|t| t.iter().all(|&v| v < n) && t[0] != t[1] && t[1] != t[2] && t[0] != t[2]));
    assert!(mesh.positions.iter().flatten().all(|v| v.is_finite()));
    for nrm in &mesh.normals {
        let l = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
        assert!((l - 1.0).abs() < 1e-3, "normal length {l}");
    }
    let mut used = vec![false; mesh.positions.len()];
    for t in &mesh.triangles {
        for &v in t {
            used[v as usize] = true;
        }
    }
    assert!(used.iter().all(|u| *u), "unreferenced vertices");
}

#[test]
fn noisy_sphere_becomes_a_closed_outward_mesh() {
    let cloud = sphere_cloud(60_000, 0.004, 7);
    let (mesh, stats) = reconstruct(&cloud, &MeshOptions::default()).unwrap();
    let h = stats.voxel;
    assert!(h > 0.01 && h < 0.08, "automatic voxel {h}");
    assert!(mesh.triangles.len() > 3_000, "{} triangles", mesh.triangles.len());
    assert_well_formed(&mesh);
    assert_closed(&mesh);

    // Mesh to surface: every vertex is near the sphere. Surface to mesh: every sample has a
    // vertex nearby. Together a Hausdorff-style bound of about one voxel.
    let errors: Vec<f64> = mesh.positions.iter().map(|p| ((p[0] as f64).powi(2) + (p[1] as f64).powi(2) + (p[2] as f64).powi(2)).sqrt() - 1.0).collect();
    let worst = errors.iter().fold(0.0f64, |m, e| m.max(e.abs()));
    let mean = errors.iter().map(|e| e.abs()).sum::<f64>() / errors.len() as f64;
    assert!(worst < 0.6 * h, "worst vertex error {worst} at voxel {h}");
    assert!(mean < 0.1 * h, "mean vertex error {mean} at voxel {h}");
    for p in cloud.iter().step_by(400) {
        let d = nearest_vertex(&mesh, p.xyz);
        assert!(d < 1.5 * h, "sample {:?} is {d} from the mesh", p.xyz);
    }

    let volume = signed_volume(&mesh);
    let truth = 4.0 / 3.0 * std::f64::consts::PI;
    assert!((volume - truth).abs() < 0.02 * truth, "volume {volume} vs {truth}");
    for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let radial = (p[0] * n[0] + p[1] * n[1] + p[2] * n[2]) / l;
        assert!(radial > 0.95, "normal {n:?} at {p:?} is not outward ({radial})");
    }
    for (p, c) in mesh.positions.iter().zip(&mesh.colors) {
        if p[0] as f64 > 3.0 * h {
            assert!(c[0] > 180 && c[2] < 80, "colour {c:?} at {p:?}");
        } else if (p[0] as f64) < -3.0 * h {
            assert!(c[2] > 180 && c[0] < 80, "colour {c:?} at {p:?}");
        }
    }
}

#[test]
fn noisy_box_is_closed_and_close_to_the_faces() {
    let cloud = box_cloud(80_000, 0.003, 11);
    let (mesh, stats) = reconstruct(&cloud, &MeshOptions::default()).unwrap();
    let h = stats.voxel;
    assert_well_formed(&mesh);
    assert_closed(&mesh);
    let worst = mesh.positions.iter().map(|p| box_distance(*p)).fold(0.0f64, f64::max);
    // Edges and corners are rounded by the kernel; faces are much closer than that.
    assert!(worst < 1.2 * h, "worst vertex distance {worst} at voxel {h}");
    let mean = mesh.positions.iter().map(|p| box_distance(*p)).sum::<f64>() / mesh.positions.len() as f64;
    assert!(mean < 0.15 * h, "mean vertex distance {mean} at voxel {h}");
    for p in cloud.iter().step_by(500) {
        let d = nearest_vertex(&mesh, p.xyz);
        assert!(d < 1.8 * h, "sample {:?} is {d} from the mesh", p.xyz);
    }
    let truth = 8.0 * BOX_HALF[0] * BOX_HALF[1] * BOX_HALF[2];
    let volume = signed_volume(&mesh);
    assert!((volume - truth).abs() < 0.05 * truth, "volume {volume} vs {truth}");
}

#[test]
fn noisy_plane_stays_open_and_faces_its_normals() {
    let mut rng = Rng(3);
    let cloud: Vec<DensePoint> = (0..40_000).map(|_| point([rng.unit(), rng.unit(), 0.002 * rng.gauss()], [0.0, 0.0, 1.0], [90, 160, 60])).collect();
    let (mesh, stats) = reconstruct(&cloud, &MeshOptions::default()).unwrap();
    let h = stats.voxel;
    assert_well_formed(&mesh);
    let (edges, consistent) = edge_use(&mesh);
    assert!(consistent);
    assert!(edges.values().all(|&c| c <= 2), "non-manifold edge");
    let border = edges.values().filter(|&&c| c == 1).count();
    assert!(border > 20, "a sampled square must keep its border, found {border} border edges");
    // The surface is not extended past the samples and no back side is invented.
    for p in &mesh.positions {
        assert!((p[2] as f64).abs() < 0.5 * h, "vertex {p:?} off the plane at voxel {h}");
        assert!((0..2).all(|k| (p[k] as f64) > -2.5 * h && (p[k] as f64) < 1.0 + 2.5 * h), "vertex {p:?} outside the samples");
    }
    let a = area(&mesh);
    assert!(a > 0.9 && a < 1.15, "area {a}");
    assert!(mesh.normals.iter().all(|n| n[2] > 0.95));
    assert!(mesh.triangles.iter().all(|t| face_normal(&mesh, t)[2] > 0.0), "a face points away from the input normals");
    for p in cloud.iter().step_by(400) {
        assert!(nearest_vertex(&mesh, p.xyz) < 1.5 * h);
    }
}

#[test]
fn floaters_are_removed_and_voxel_and_depth_set_the_resolution() {
    let mut cloud = sphere_cloud(60_000, 0.003, 5);
    let mut rng = Rng(9);
    // A speck of 200 points far from the object.
    for _ in 0..200 {
        let n = [0.0, 0.0, 1.0];
        cloud.push(point([3.0 + 0.05 * rng.unit(), 0.05 * rng.unit(), 0.001 * rng.gauss()], n, [255, 255, 255]));
    }
    let (mesh, _) = reconstruct(&cloud, &MeshOptions::default()).unwrap();
    assert!(mesh.positions.iter().all(|p| p[0] < 1.5), "the speck survived");
    assert_closed(&mesh);

    let (coarse, stats) = reconstruct(&cloud, &MeshOptions { voxel: Some(0.1), ..Default::default() }).unwrap();
    assert_eq!(stats.voxel, 0.1);
    assert!(coarse.triangles.len() < mesh.triangles.len() / 2);
    let (by_depth, stats) = reconstruct(&cloud, &MeshOptions { depth: Some(5), ..Default::default() }).unwrap();
    assert!(stats.voxel > 0.05 && stats.voxel < 0.08, "depth 5 voxel {}", stats.voxel);
    assert!(!by_depth.triangles.is_empty());

    assert!(reconstruct(&cloud[..4], &MeshOptions::default()).is_err());
    let flat: Vec<DensePoint> = cloud.iter().map(|p| DensePoint { normal: [0.0; 3], ..*p }).collect();
    assert!(reconstruct(&flat, &MeshOptions::default()).is_err(), "points without normals cannot be meshed");
}

#[test]
fn decimation_reaches_the_target_and_keeps_the_shape() {
    let cloud = sphere_cloud(60_000, 0.003, 21);
    let (full, _) = reconstruct(&cloud, &MeshOptions::default()).unwrap();
    let target = 2_000;
    assert!(full.triangles.len() > 4 * target);
    let mut mesh = full.clone();
    decimate(&mut mesh, target);
    assert!(mesh.triangles.len() <= target + target / 20, "{} triangles for a target of {target}", mesh.triangles.len());
    assert!(mesh.triangles.len() >= target / 2, "{} triangles for a target of {target}", mesh.triangles.len());
    assert_well_formed(&mesh);
    assert_closed(&mesh);
    for p in &mesh.positions {
        let r = ((p[0] as f64).powi(2) + (p[1] as f64).powi(2) + (p[2] as f64).powi(2)).sqrt();
        assert!((r - 1.0).abs() < 0.03, "vertex radius {r}");
    }
    let truth = 4.0 / 3.0 * std::f64::consts::PI;
    assert!((signed_volume(&mesh) - truth).abs() < 0.03 * truth);
    for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
        assert!(p[0] * n[0] + p[1] * n[1] + p[2] * n[2] > 0.8);
    }
    assert!(mesh.positions.iter().zip(&mesh.colors).filter(|(p, _)| p[0] > 0.3).all(|(_, c)| c[0] > c[2]));

    // Through the options, as the CLI does it.
    let (via_options, stats) = reconstruct(&cloud, &MeshOptions { target_triangles: Some(target), ..Default::default() }).unwrap();
    assert_eq!(stats.decimated_from, Some(full.triangles.len()));
    assert_eq!(stats.triangles, via_options.triangles.len());
    assert!(via_options.triangles.len() <= target + target / 20);

    // An open sheet keeps its outline.
    let mut rng = Rng(4);
    let plane: Vec<DensePoint> = (0..40_000).map(|_| point([rng.unit(), rng.unit(), 0.0], [0.0, 0.0, 1.0], [128; 3])).collect();
    let (mut sheet, _) = reconstruct(&plane, &MeshOptions::default()).unwrap();
    let before = area(&sheet);
    decimate(&mut sheet, 400);
    assert!(sheet.triangles.len() <= 440);
    assert!((area(&sheet) - before).abs() < 0.03 * before, "area {} from {before}", area(&sheet));
    assert!(sheet.triangles.iter().all(|t| face_normal(&sheet, t)[2] > 0.0));
}

fn small_mesh() -> Mesh {
    let cloud = sphere_cloud(20_000, 0.002, 13);
    reconstruct(&cloud, &MeshOptions { voxel: Some(0.08), ..Default::default() }).unwrap().0
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn f32_at(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// A minimal GLB reader: container, JSON chunk, then accessors resolved through bufferViews.
fn parse_glb(bytes: &[u8]) -> (serde_json::Value, Vec<u8>) {
    assert_eq!(&bytes[0..4], b"glTF");
    assert_eq!(u32_at(bytes, 4), 2);
    assert_eq!(u32_at(bytes, 8) as usize, bytes.len());
    let json_len = u32_at(bytes, 12) as usize;
    assert_eq!(&bytes[16..20], b"JSON");
    assert_eq!(json_len % 4, 0);
    let json: serde_json::Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
    let bin_at = 20 + json_len;
    let bin_len = u32_at(bytes, bin_at) as usize;
    assert_eq!(&bytes[bin_at + 4..bin_at + 8], b"BIN\0");
    assert_eq!(bin_len % 4, 0);
    assert_eq!(bin_at + 8 + bin_len, bytes.len());
    (json, bytes[bin_at + 8..].to_vec())
}

fn accessor<'a>(json: &serde_json::Value, bin: &'a [u8], index: u64, component: u64, kind: &str, width: usize) -> (&'a [u8], usize) {
    let a = &json["accessors"][index as usize];
    assert_eq!(a["componentType"].as_u64(), Some(component));
    assert_eq!(a["type"].as_str(), Some(kind));
    let count = a["count"].as_u64().unwrap() as usize;
    let view = &json["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
    assert_eq!(view["buffer"].as_u64(), Some(0));
    let offset = view["byteOffset"].as_u64().unwrap() as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize;
    let length = view["byteLength"].as_u64().unwrap() as usize;
    assert_eq!(offset % 4, 0);
    assert!(count * width <= length && offset + length <= bin.len());
    (&bin[offset..offset + count * width], count)
}

fn linear_to_srgb(v: u16) -> f64 {
    let l = v as f64 / 65535.0;
    255.0 * if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
}

#[test]
fn glb_round_trips_through_a_small_parser() {
    let mesh = small_mesh();
    let bytes = glb_bytes(&mesh).unwrap();
    let (json, bin) = parse_glb(&bytes);
    assert_eq!(json["asset"]["version"], "2.0");
    assert_eq!(json["buffers"][0]["byteLength"].as_u64(), Some(bin.len() as u64));
    assert_eq!(json["scenes"][json["scene"].as_u64().unwrap() as usize]["nodes"][0], 0);
    let primitive = &json["meshes"][json["nodes"][0]["mesh"].as_u64().unwrap() as usize]["primitives"][0];
    assert_eq!(primitive["mode"].as_u64().unwrap_or(4), 4);
    let attributes = &primitive["attributes"];

    let (pos, nv) = accessor(&json, &bin, attributes["POSITION"].as_u64().unwrap(), 5126, "VEC3", 12);
    assert_eq!(nv, mesh.positions.len());
    let positions: Vec<[f32; 3]> = (0..nv).map(|i| std::array::from_fn(|k| f32_at(pos, i * 12 + k * 4))).collect();
    assert_eq!(positions, mesh.positions);
    let bounds = &json["accessors"][attributes["POSITION"].as_u64().unwrap() as usize];
    for k in 0..3 {
        let lo = positions.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
        let hi = positions.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(bounds["min"][k].as_f64().unwrap() as f32, lo);
        assert_eq!(bounds["max"][k].as_f64().unwrap() as f32, hi);
    }

    let (nrm, count) = accessor(&json, &bin, attributes["NORMAL"].as_u64().unwrap(), 5126, "VEC3", 12);
    assert_eq!(count, nv);
    let normals: Vec<[f32; 3]> = (0..nv).map(|i| std::array::from_fn(|k| f32_at(nrm, i * 12 + k * 4))).collect();
    assert!(normals.iter().flatten().zip(mesh.normals.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-5));

    let color_index = attributes["COLOR_0"].as_u64().unwrap();
    assert_eq!(json["accessors"][color_index as usize]["normalized"], true);
    let (col, count) = accessor(&json, &bin, color_index, 5123, "VEC4", 8);
    assert_eq!(count, nv);
    for i in 0..nv {
        for k in 0..3 {
            let back = linear_to_srgb(u16::from_le_bytes([col[i * 8 + k * 2], col[i * 8 + k * 2 + 1]]));
            assert!((back - mesh.colors[i][k] as f64).abs() <= 1.0, "colour {back} vs {}", mesh.colors[i][k]);
        }
        assert_eq!(u16::from_le_bytes([col[i * 8 + 6], col[i * 8 + 7]]), u16::MAX);
    }

    let (idx, count) = accessor(&json, &bin, primitive["indices"].as_u64().unwrap(), 5125, "SCALAR", 4);
    assert_eq!(count, mesh.triangles.len() * 3);
    let triangles: Vec<[u32; 3]> = (0..count / 3).map(|i| std::array::from_fn(|k| u32_at(idx, (i * 3 + k) * 4))).collect();
    assert_eq!(triangles, mesh.triangles);
    assert_eq!(json["materials"][primitive["material"].as_u64().unwrap() as usize]["doubleSided"], true);
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sight-mesh-test-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A minimal binary PLY reader for the layout a mesh file must have.
fn parse_ply_mesh(bytes: &[u8]) -> Mesh {
    let end = bytes.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
    let header = std::str::from_utf8(&bytes[..end]).unwrap();
    let lines: Vec<&str> = header.lines().collect();
    assert_eq!(lines[0], "ply");
    assert_eq!(lines[1], "format binary_little_endian 1.0");
    let count = |element: &str| -> usize { lines.iter().find_map(|l| l.strip_prefix(&format!("element {element} "))).unwrap().parse().unwrap() };
    let properties: Vec<&str> = lines.iter().filter(|l| l.starts_with("property ")).copied().collect();
    assert_eq!(properties, ["property float x", "property float y", "property float z", "property float nx", "property float ny", "property float nz", "property uchar red", "property uchar green", "property uchar blue", "property list uchar int vertex_indices"]);
    let (nv, nf) = (count("vertex"), count("face"));
    let body = &bytes[end..];
    assert_eq!(body.len(), nv * 27 + nf * 13);
    let mut mesh = Mesh::default();
    for i in 0..nv {
        let at = i * 27;
        mesh.positions.push(std::array::from_fn(|k| f32_at(body, at + k * 4)));
        mesh.normals.push(std::array::from_fn(|k| f32_at(body, at + 12 + k * 4)));
        mesh.colors.push([body[at + 24], body[at + 25], body[at + 26]]);
    }
    for i in 0..nf {
        let at = nv * 27 + i * 13;
        assert_eq!(body[at], 3);
        mesh.triangles.push(std::array::from_fn(|k| u32_at(body, at + 1 + k * 4)));
    }
    mesh
}

#[test]
fn ply_stl_and_obj_exports_hold_the_mesh() {
    let mesh = small_mesh();
    let dir = temp_dir("io");

    let ply = dir.join("mesh.ply");
    write_ply_mesh(&ply, &mesh).unwrap();
    let bytes = std::fs::read(&ply).unwrap();
    let back = parse_ply_mesh(&bytes);
    assert_eq!(back.positions, mesh.positions);
    assert_eq!(back.colors, mesh.colors);
    assert_eq!(back.triangles, mesh.triangles);
    assert!(back.normals.iter().flatten().zip(mesh.normals.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-5));
    // And through sight's own reader, the one `sight mesh` uses for its input.
    let cloud = parse_ply(&bytes).unwrap();
    assert_eq!(cloud.faces, mesh.triangles);
    assert_eq!(cloud.points.len(), mesh.positions.len());
    assert!(cloud.points.iter().zip(&mesh.positions).all(|(p, q)| p.xyz == *q));
    assert!(cloud.points.iter().zip(&mesh.colors).all(|(p, c)| p.rgb == *c));

    let stl = stl_bytes(&mesh);
    assert_eq!(stl.len(), 84 + 50 * mesh.triangles.len());
    assert_eq!(u32_at(&stl, 80) as usize, mesh.triangles.len());
    let first = mesh.triangles[0].map(|v| mesh.positions[v as usize]);
    for (corner, p) in first.iter().enumerate() {
        for k in 0..3 {
            assert_eq!(f32_at(&stl, 84 + 12 + corner * 12 + k * 4), p[k]);
        }
    }
    let n = face_normal(&mesh, &mesh.triangles[0]);
    let facet: [f64; 3] = std::array::from_fn(|k| f32_at(&stl, 84 + k * 4) as f64);
    assert!(n[0] * facet[0] + n[1] * facet[1] + n[2] * facet[2] > 0.0);

    for (name, format) in [("a.glb", "glb"), ("a.ply", "ply"), ("a.stl", "stl"), ("a.obj", "obj")] {
        assert_eq!(write_mesh(&dir.join(name), &mesh).unwrap(), format);
        assert!(std::fs::metadata(dir.join(name)).unwrap().len() > 1000);
    }
    assert!(write_mesh(&dir.join("a.xyz"), &mesh).is_err());
    let obj = std::fs::read_to_string(dir.join("a.obj")).unwrap();
    assert_eq!(obj.lines().filter(|l| l.starts_with("v ")).count(), mesh.positions.len());
    assert_eq!(obj.lines().filter(|l| l.starts_with("f ")).count(), mesh.triangles.len());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn mesh_command_reads_a_cloud_and_writes_the_requested_format() {
    let dir = temp_dir("cli");
    let cloud = dir.join("cloud.ply");
    write_ply(&cloud, &sphere_cloud(30_000, 0.003, 17), &[]).unwrap();
    let out = dir.join("mesh.glb");
    let mut flags: indexmap::IndexMap<String, Option<String>> = indexmap::IndexMap::new();
    flags.insert("out".into(), Some(out.to_string_lossy().into_owned()));
    flags.insert("target-tris".into(), Some("1500".into()));
    let report = sight::mesh::run_cli(cloud.to_str().unwrap(), &flags).unwrap();
    assert_eq!(report["ok"], true);
    assert_eq!(report["format"], "glb");
    assert_eq!(report["points"].as_u64(), Some(30_000));
    let triangles = report["triangles"].as_u64().unwrap() as usize;
    assert!(triangles > 700 && triangles <= 1_575, "{triangles} triangles");
    let bytes = std::fs::read(&out).unwrap();
    assert_eq!(report["bytes"].as_u64(), Some(bytes.len() as u64));
    let (json, _) = parse_glb(&bytes);
    assert_eq!(json["accessors"][3]["count"].as_u64(), Some(triangles as u64 * 3));
    assert_eq!(json["accessors"][0]["count"].as_u64(), report["vertices"].as_u64());

    flags.shift_remove("out");
    assert!(sight::mesh::run_cli(cloud.to_str().unwrap(), &flags).is_err(), "--out is required");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn auto_result_mesh_entry_is_additive() {
    let entry = AutoMesh { path: "mesh.glb".into(), kind: "surface mesh".into(), vertices: 10, triangles: 20 };
    assert_eq!(serde_json::to_value(&entry).unwrap(), serde_json::json!({ "path": "mesh.glb", "kind": "surface mesh", "vertices": 10, "triangles": 20 }));
    let result = sight::auto_types::AutoResult::default();
    assert!(serde_json::to_value(&result).unwrap().get("mesh").is_none(), "no mesh key unless --mesh produced one");
}
