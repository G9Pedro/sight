use super::*;
use crate::auto_types::{write_ply, DensePoint};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}

fn cloud(n: usize) -> Vec<DensePoint> {
    let mut r = Rng(7);
    (0..n)
        .map(|i| {
            let (u, v) = (r.next() * 8.0 - 4.0, r.next() * 6.0 - 3.0);
            let xyz = match i % 5 {
                0 | 1 => [u, (u * 1.3).sin() * 0.4 + (v * 0.9).cos() * 0.3, v],
                2 | 3 => [u * 0.5, v, (u * 2.0).cos() * 0.2 + 1.0],
                _ => [2.0 + r.next() * 0.05, 1.0 + r.next() * 0.05, -1.0 + r.next() * 0.05],
            };
            let nz = r.next() * 2.0 - 1.0;
            let a = r.next() * 6.283;
            let s = (1.0 - nz * nz).sqrt();
            DensePoint {
                xyz,
                normal: [s * a.cos(), s * a.sin(), nz],
                rgb: [(i & 255) as u8, ((i >> 8) & 255) as u8, ((i >> 16) & 255) as u8],
                sigma_m: 0.0,
            }
        })
        .collect()
}

fn temp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sight-tiles-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn small_opts(dir: &Path, sub: &str) -> TileOptions {
    let mut o = TileOptions::new(dir.join("cloud.ply"), dir.join(sub));
    o.node_points = 1500;
    o.grid = 32;
    o.chunk_points = 9000;
    o.max_file_bytes = 200_000;
    o.memory_mb = 1;
    o
}

#[test]
fn every_point_is_stored_exactly_once_within_the_quantisation_bound() {
    let dir = temp("roundtrip");
    let pts = cloud(60_000);
    write_ply(&dir.join("cloud.ply"), &pts, &[]).unwrap();
    let mut o = small_opts(&dir, "tiles");
    o.normals = true;
    let summary = tile(&o).unwrap();
    assert_eq!(summary["points"], 60_000);
    assert!(summary["chunks"].as_u64().unwrap() > 4, "the chunked path must be exercised: {summary}");
    assert!(!dir.join("tiles").join("tiling.tmp").exists());
    let ts = read_tileset(&dir.join("tiles")).unwrap();
    assert_eq!(ts.points, 60_000);
    assert!(ts.has_normals && ts.bytes_per_point == 11);
    assert!(ts.files.len() > 2, "several payload files");
    let mut seen = vec![0u8; pts.len()];
    let mut worst_ratio = 0.0f64;
    let mut worst_normal = 0.0f32;
    let (mut inner, mut leaves) = (0, 0);
    for (i, node) in ts.nodes.iter().enumerate() {
        let d = decode_node(&ts, i).unwrap();
        assert_eq!(d.xyz.len() as u64, node.points);
        let c = ts.cube.node(node.level, node.cell);
        let bound = c.size / 65535.0 / 2.0;
        for k in 0..d.xyz.len() {
            let id = d.rgb[k][0] as usize | (d.rgb[k][1] as usize) << 8 | (d.rgb[k][2] as usize) << 16;
            seen[id] += 1;
            let src = &pts[id];
            for a in 0..3 {
                assert!(
                    src.xyz[a] as f64 >= c.min[a] - 1e-6 && src.xyz[a] as f64 <= c.min[a] + c.size + 1e-6,
                    "point outside its node"
                );
                let e = (d.xyz[k][a] as f64 - src.xyz[a] as f64).abs();
                assert!(
                    e <= bound + (src.xyz[a].abs() as f64 + c.size) * 1.2e-7,
                    "quantisation error {e} over {bound} at level {}",
                    node.level
                );
                worst_ratio = worst_ratio.max(e / (ts.cube.size / 65535.0 / 2.0));
            }
            let dot: f32 = (0..3).map(|a| d.normal[k][a] * src.normal[a]).sum();
            worst_normal = worst_normal.max(dot.clamp(-1.0, 1.0).acos());
        }
        if node.child_mask != 0 {
            inner += 1;
            assert!(node.points as usize <= o.node_points, "inner node over budget");
            let mut cells = std::collections::HashSet::new();
            for id in d.rgb.iter().map(|c| c[0] as usize | (c[1] as usize) << 8 | (c[2] as usize) << 16) {
                let l = ts.cube.lattice(&pts[id].xyz);
                let s = COORD_BITS - node.level - 5;
                assert!(cells.insert([l[0] >> s, l[1] >> s, l[2] >> s]), "two points in one lattice cell");
            }
        } else {
            leaves += 1;
            assert!(node.points as usize <= o.node_points, "leaf over budget");
        }
    }
    assert!(seen.iter().all(|&c| c == 1), "every input point exactly once");
    assert!(inner > 8 && leaves > 8);
    assert!(worst_ratio <= 1.001, "worst error is {worst_ratio} of half a root step");
    assert!(worst_normal < 0.02, "octahedral normal error {worst_normal} rad");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn byte_ranges_tile_the_payload_files() {
    let dir = temp("ranges");
    write_ply(&dir.join("cloud.ply"), &cloud(40_000), &[]).unwrap();
    tile(&small_opts(&dir, "tiles")).unwrap();
    let ts = read_tileset(&dir.join("tiles")).unwrap();
    assert_eq!(ts.bytes_per_point, 9);
    assert_eq!(ts.files[0].0, "top.bin");
    assert_eq!((ts.nodes[0].file, ts.nodes[0].offset), (0, 0), "the root is the first thing in top.bin");
    let mut ranges: Vec<Vec<(u64, u64)>> = vec![vec![]; ts.files.len()];
    for n in &ts.nodes {
        assert_eq!(n.byte_length, n.points * 9);
        ranges[n.file].push((n.offset, n.offset + n.byte_length));
    }
    for (f, r) in ranges.iter_mut().enumerate() {
        r.sort();
        let mut at = 0;
        for (a, b) in r.iter() {
            assert_eq!(*a, at, "gap or overlap in {}", ts.files[f].0);
            at = *b;
        }
        assert_eq!(at, ts.files[f].1);
        assert_eq!(std::fs::metadata(ts.dir.join(&ts.files[f].0)).unwrap().len(), at);
    }
    assert_eq!(ts.nodes.iter().map(|n| n.points).sum::<u64>(), 40_000);
    for (i, n) in ts.nodes.iter().enumerate() {
        let kids = n.child_mask.count_ones() as usize;
        for k in 0..kids {
            assert_eq!(ts.nodes[n.first_child + k].parent, Some(i));
            assert_eq!(ts.nodes[n.first_child + k].level, n.level + 1);
        }
    }
    let spacing = ts.json["spacing"].as_array().unwrap();
    assert_eq!(spacing.len() as u32, ts.nodes.iter().map(|n| n.level).max().unwrap() + 1);
    assert!((spacing[1].as_f64().unwrap() * 2.0 - spacing[0].as_f64().unwrap()).abs() < 1e-12);
    for n in &ts.nodes {
        let level = spacing[n.level as usize].as_f64().unwrap();
        if n.child_mask != 0 {
            assert!((n.spacing - level).abs() < level * 1e-6, "an inner node has its level's spacing");
        } else {
            assert!(
                n.spacing > 0.0 && n.spacing <= level * 1.000001,
                "a leaf is at least as dense as its level"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn chunking_does_not_change_the_tree() {
    let dir = temp("chunks");
    write_ply(&dir.join("cloud.ply"), &cloud(50_000), &[]).unwrap();
    let a = small_opts(&dir, "a");
    let mut b = small_opts(&dir, "b");
    b.chunk_points = 10_000_000;
    b.memory_mb = 1024;
    let (sa, sb) = (tile(&a).unwrap(), tile(&b).unwrap());
    assert!(sa["chunks"].as_u64().unwrap() > 1);
    assert_eq!(sb["chunks"], 1);
    let (ta, tb) = (read_tileset(&dir.join("a")).unwrap(), read_tileset(&dir.join("b")).unwrap());
    let shape =
        |t: &Tileset| t.nodes.iter().map(|n| (n.level, n.cell, n.points, n.child_mask)).collect::<Vec<_>>();
    assert_eq!(shape(&ta), shape(&tb));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ply_header_is_read_not_assumed() {
    let dir = temp("header");
    let path = dir.join("odd.ply");
    let mut bytes = b"ply\nformat binary_little_endian 1.0\ncomment made by hand\nelement vertex 3\nproperty uchar red\nproperty double x\nproperty float confidence\nproperty double y\nproperty uchar green\nproperty double z\nproperty uchar blue\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n".to_vec();
    let src = [[1.0f64, 2.0, 3.0], [-4.0, 5.5, 6.25], [f64::NAN, 0.0, 0.0]];
    for (i, p) in src.iter().enumerate() {
        bytes.push(10 + i as u8);
        bytes.extend_from_slice(&p[0].to_le_bytes());
        bytes.extend_from_slice(&0.5f32.to_le_bytes());
        bytes.extend_from_slice(&p[1].to_le_bytes());
        bytes.push(20 + i as u8);
        bytes.extend_from_slice(&p[2].to_le_bytes());
        bytes.push(30 + i as u8);
    }
    std::fs::write(&path, &bytes).unwrap();
    let ply = read_ply_layout(&path).unwrap();
    assert_eq!((ply.vertices, ply.stride), (3, 31));
    assert!(ply.has_colors() && !ply.has_normals());
    std::fs::write(
        dir.join("result.json"),
        r#"{"frame":"local","up":[0,0,1],"view":{"focus":[1,2,3],"radius":4.5},"cameras":[]}"#,
    )
    .unwrap();
    let mut o = TileOptions::new(&path, dir.join("tiles"));
    o.normals = true;
    let summary = tile(&o).unwrap();
    assert_eq!(summary["points"], 2);
    assert_eq!(summary["droppedNonFinite"], 1);
    assert_eq!(summary["normals"], false);
    let ts = read_tileset(&dir.join("tiles")).unwrap();
    assert_eq!(
        ts.json["scene"],
        json!({ "up": [0, 0, 1], "frame": "local", "focus": [1, 2, 3], "radius": 4.5 })
    );
    assert!(ts.json["scene"].get("cameras").is_none());
    let d = decode_node(&ts, 0).unwrap();
    let mut got: Vec<([f32; 3], [u8; 3])> = d.xyz.iter().cloned().zip(d.rgb.iter().cloned()).collect();
    got.sort_by(|a, b| a.1.cmp(&b.1));
    assert_eq!(got[0].1, [10, 20, 30]);
    assert_eq!(got[1].1, [11, 21, 31]);
    for a in 0..3 {
        assert!(
            (got[0].0[a] as f64 - src[0][a]).abs() < 1e-4 && (got[1].0[a] as f64 - src[1][a]).abs() < 1e-4
        );
    }
    std::fs::write(&path, b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n").unwrap();
    assert!(read_ply_layout(&path).unwrap_err().to_string().contains("binary_little_endian"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn normal_codec_round_trips() {
    assert_eq!(encode_normal([0.0; 3]), [0, 0]);
    assert_eq!(decode_normal([0, 0]), [0.0; 3]);
    let mut r = Rng(3);
    let mut worst = 0.0f32;
    for i in 0..20_000 {
        let mut n = [r.next() * 2.0 - 1.0, r.next() * 2.0 - 1.0, r.next() * 2.0 - 1.0];
        if i < 6 {
            n = [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ][i];
        }
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len < 0.1 {
            continue;
        }
        let e = encode_normal(n);
        assert_ne!(e, [0, 0]);
        assert!(e[0] >= 1 && e[1] >= 1);
        let d = decode_normal(e);
        let dot: f32 = (0..3).map(|a| d[a] * n[a] / len).sum();
        worst = worst.max(dot.clamp(-1.0, 1.0).acos());
    }
    assert!(worst < 0.02, "{worst}");
}
