//! Prints what `src/tiles_tests.blood` asserts: digests of every file `tile` writes, the
//! decoded nodes, the report without its timings and the refusals.
use sight::auto_types::{write_ply, DensePoint};
use sight::tiles::{decode_node, decode_normal, encode_normal, parse_args, read_tileset, tile, TileOptions};
use std::path::{Path, PathBuf};

const DIR: &str = "/tmp/sight-tiles-oracle";

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(14695981039346656037u64, |h, &c| (h ^ c as u64).wrapping_mul(1099511628211))
}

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
            let u = r.next() * 8.0 - 4.0;
            let v = r.next() * 6.0 - 3.0;
            let xyz = match i % 5 {
                0 | 1 => [u, u * u * 0.1 - v * 0.2, v],
                2 | 3 => [u * 0.5, v, u * v * 0.05 + 1.0],
                _ => {
                    let a = 2.0 + r.next() * 0.05;
                    let b = 1.0 + r.next() * 0.05;
                    let c = -1.0 + r.next() * 0.05;
                    [a, b, c]
                }
            };
            let nx = r.next() * 2.0 - 1.0;
            let ny = r.next() * 2.0 - 1.0;
            let nz = r.next() * 2.0 - 1.0;
            DensePoint {
                xyz,
                normal: [nx, ny, nz],
                rgb: [(i & 255) as u8, ((i >> 8) & 255) as u8, ((i >> 16) & 255) as u8],
                sigma_m: 0.0,
            }
        })
        .collect()
}

fn path(name: &str) -> PathBuf {
    Path::new(DIR).join(name)
}

fn opts(input: &str, out: &str, node: usize, grid: u32, chunk: usize, file: u64, memory: usize, normals: bool) -> TileOptions {
    let mut o = TileOptions::new(path(input), path(out));
    o.node_points = node;
    o.grid = grid;
    o.chunk_points = chunk;
    o.max_file_bytes = file;
    o.memory_mb = memory;
    o.normals = normals;
    o
}

fn run(name: &str, o: TileOptions) {
    let s = tile(&o).unwrap();
    let keys = [
        "ok", "tileset", "lod", "points", "droppedNonFinite", "nodes", "levels", "chunks", "normals", "files",
        "inputBytes", "outputBytes", "hierarchyBytes",
    ];
    let line: Vec<String> = keys.iter().map(|k| format!("{k}={}", s[*k])).collect();
    println!("{name} {}", line.join(" "));
    let mut files: Vec<String> = std::fs::read_dir(&o.out)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    for f in &files {
        let b = std::fs::read(o.out.join(f)).unwrap();
        println!("{name} {f} {} {}", b.len(), fnv(&b));
    }
    let ts = read_tileset(&o.out).unwrap();
    let mut shape = Vec::new();
    let mut decoded = Vec::new();
    for (i, n) in ts.nodes.iter().enumerate() {
        for v in [n.level as u64, n.cell[0] as u64, n.cell[1] as u64, n.cell[2] as u64, n.points, n.file as u64,
            n.offset, n.byte_length, n.spacing.to_bits(), n.child_mask as u64, n.first_child as u64,
            n.parent.map_or(u64::MAX, |p| p as u64)]
        {
            shape.extend_from_slice(&v.to_le_bytes());
        }
        let d = decode_node(&ts, i).unwrap();
        for p in &d.xyz {
            for c in p {
                decoded.extend_from_slice(&c.to_bits().to_le_bytes());
            }
        }
        for c in &d.rgb {
            decoded.extend_from_slice(c);
        }
        for p in &d.normal {
            for c in p {
                decoded.extend_from_slice(&c.to_bits().to_le_bytes());
            }
        }
    }
    println!("{name} shape {} decoded {}", fnv(&shape), fnv(&decoded));
}

fn refusal(r: sight::error::Result<impl Sized>) -> String {
    match r {
        Ok(_) => "accepted".into(),
        Err(e) => format!("{} {e}", e.code()),
    }
}

fn odd_ply() -> Vec<u8> {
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
    bytes
}

/// Double coordinates far from the origin, 16-bit colours and float normals.
fn wide_ply(n: usize) -> Vec<u8> {
    let mut bytes = format!("ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty double x\nproperty double y\nproperty double z\nproperty ushort red\nproperty ushort green\nproperty ushort blue\nproperty float nx\nproperty float ny\nproperty float nz\nend_header\n").into_bytes();
    let mut r = Rng(11);
    for i in 0..n {
        for _ in 0..3 {
            let v = 100000.0 + r.next() as f64 * 25.0;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for a in 0..3 {
            bytes.extend_from_slice(&(((i * (a + 1) * 257) & 65535) as u16).to_le_bytes());
        }
        for _ in 0..3 {
            let v = r.next() * 2.0 - 1.0;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    bytes
}

fn main() {
    let _ = std::fs::remove_dir_all(DIR);
    std::fs::create_dir_all(DIR).unwrap();
    write_ply(&path("cloud.ply"), &cloud(60_000), &[]).unwrap();
    println!("input {}", fnv(&std::fs::read(path("cloud.ply")).unwrap()));
    run("normals", opts("cloud.ply", "normals", 1500, 32, 9000, 200_000, 1, true));
    run("plain", opts("cloud.ply", "plain", 64, 16, 500, 1 << 28, 1024, false));
    run("whole", opts("cloud.ply", "whole", 1000, 128, 10_000_000, 1, 1024, true));

    std::fs::write(path("odd.ply"), odd_ply()).unwrap();
    std::fs::write(path("result.json"), r#"{"frame":"local","up":[0,0,1],"view":{"focus":[1,2,3],"radius":4.5,"up":null},"scene":{"radius":9,"units":"m"},"cameras":[]}"#).unwrap();
    run("odd", opts("odd.ply", "odd", 1500, 32, 9000, 200_000, 1, true));

    let same = vec![
        DensePoint { xyz: [1.25, -2.0, 3.5], normal: [0.0, 0.0, -1.0], rgb: [1, 2, 3], sigma_m: 0.0 };
        300
    ];
    write_ply(&path("same.ply"), &same, &[]).unwrap();
    run("same", opts("same.ply", "same", 64, 256, 100, 1000, 0, true));

    std::fs::write(path("wide-dense.ply"), wide_ply(5000)).unwrap();
    std::fs::write(path("wide-result.json"), "not json").unwrap();
    std::fs::write(path("wide-dense.result.json"), r#"{"geometry":{"transform":[1,0.5,-2e-7],"scale":1.5},"viewer":{"center":[0,0,0]}}"#).unwrap();
    std::fs::remove_file(path("result.json")).unwrap();
    run("wide", opts("wide-dense.ply", "wide", 300, 64, 700, 20_000, 1, true));
    let mut o = opts("wide-dense.ply", "hinted", 6000, 64, 700, 20_000, 1, false);
    o.result = Some(path("wide-dense.result.json"));
    run("hinted", o);

    for (i, n) in [[0.0f32; 3], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [0.3, -0.4, -0.5],
        [1e-13, 0.0, 0.0], [f32::NAN, 1.0, 1.0], [-2.0, 3.0, 7.0]].iter().enumerate()
    {
        let e = encode_normal(*n);
        let d = decode_normal(e);
        println!("normal {i} {} {} {} {} {}", e[0], e[1], d[0].to_bits(), d[1].to_bits(), d[2].to_bits());
    }

    let good = || opts("cloud.ply", "refused", 1500, 32, 9000, 200_000, 1, false);
    let mut o = good();
    o.grid = 48;
    println!("{}", refusal(tile(&o)));
    o.grid = 8;
    println!("{}", refusal(tile(&o)));
    let mut o = good();
    o.node_points = 63;
    println!("{}", refusal(tile(&o)));
    let mut o = good();
    o.input = path("absent.ply");
    println!("{}", refusal(tile(&o)));
    let header = "element vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
    let bad: [(&str, Vec<u8>); 4] = [
        ("ascii.ply", format!("ply\nformat ascii 1.0\n{header}0 0 0\n").into_bytes()),
        ("short.ply", {
            let mut b = format!("ply\nformat binary_little_endian 1.0\n{header}").into_bytes();
            b.extend_from_slice(&[0; 13]);
            b
        }),
        ("nan.ply", {
            let mut b = format!("ply\nformat binary_little_endian 1.0\n{header}").into_bytes();
            for _ in 0..6 {
                b.extend_from_slice(&f32::NAN.to_le_bytes());
            }
            b
        }),
        ("junk.ply", b"not a ply\n".to_vec()),
    ];
    for (name, bytes) in bad {
        std::fs::write(path(name), bytes).unwrap();
        o = good();
        o.input = path(name);
        println!("{}", refusal(tile(&o)));
    }
    println!("tmp {}", path("refused").join("tiling.tmp").exists());

    println!("{}", refusal(read_tileset(&path("absent"))));
    std::fs::create_dir_all(path("broken")).unwrap();
    let whole = std::fs::read_to_string(path("odd").join("tileset.json")).unwrap();
    for (from, to) in [
        ("sight-tiles", "other"),
        ("\"version\":1", "\"version\":2"),
        ("\"cube\":{\"min\"", "\"cube\":{\"mine\""),
        ("\"size\":", "\"sizes\":"),
        ("\"bytesPerPoint\"", "\"bytes\""),
        ("\"files\":[", "\"file\":["),
        ("\"childMask\":[", "\"childMask\":[-1,"),
        ("\"childMask\":[0]", "\"childMask\":[1]"),
        ("\"childMask\":[0]", "\"childMask\":[0,0]"),
        ("\"offset\":", "\"offsets\":"),
        ("\"spacing\":[", "\"spacing\":[null,"),
        ("\"count\":1", "\"count\":2"),
        ("\"points\":2,\"bounds\"", "\"point\":2,\"bounds\""),
    ] {
        std::fs::write(path("broken").join("tileset.json"), whole.replace(from, to)).unwrap();
        println!("{}", refusal(read_tileset(&path("broken"))));
    }

    let flags = |pairs: &[(&str, Option<&str>)]| {
        pairs.iter().map(|(k, v)| (k.to_string(), v.map(str::to_string))).collect::<sight::json::IndexMap<_, _>>()
    };
    println!("{}", refusal(parse_args(&flags(&[("out", Some("o"))]))));
    println!("{}", refusal(parse_args(&flags(&[("input", Some("i"))]))));
    println!("{}", refusal(parse_args(&flags(&[("input", Some("i")), ("out", Some("o")), ("grid", Some("-4"))]))));
    let o = parse_args(&flags(&[("input", Some("i")), ("out", Some("o")), ("normals", None), ("node-points", Some("100")),
        ("grid", Some("4294967360")), ("chunk-points", Some("+7")), ("max-file-mb", Some("3")), ("memory-mb", None),
        ("result", Some("r.json"))])).unwrap();
    println!("{} {} {} {} {} {} {} {}", o.normals, o.node_points, o.grid, o.chunk_points, o.max_file_bytes, o.memory_mb,
        o.input.display(), o.result.unwrap().display());
}
