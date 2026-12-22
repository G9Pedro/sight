//! Prints the lines and digests that `src/mesh_io_tests.blood` asserts.
use sight::mesh::Mesh;
use sight::mesh_io::*;

fn fnv(h: u64, b: &[u8]) -> u64 {
    b.iter().fold(h, |h, &c| (h ^ c as u64).wrapping_mul(1099511628211))
}
const SEED: u64 = 14695981039346656037;

fn unit(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

fn mesh() -> Mesh {
    let mut s = 7u64;
    let mut m = Mesh::default();
    for i in 0..300usize {
        let scale = [1.0, 1e-7, 1e9][i % 3];
        m.positions.push([0; 3].map(|_| ((unit(&mut s) - 0.5) * scale) as f32));
        let n = [0; 3].map(|_| (unit(&mut s) - 0.5) as f32);
        m.normals.push(if i % 17 == 0 { [0.0; 3] } else { n });
        m.colors.push([(i % 256) as u8, ((i * 7) % 256) as u8, (255 - i % 256) as u8]);
    }
    m.positions[0] = [0.0, -0.0, 1.0];
    for i in 0..400u32 {
        m.triangles.push([i % 300, (i * 7 + 1) % 300, (i * 13 + 2) % 300]);
    }
    m
}

fn header(format: &str, count: &str, extra: &str) -> String {
    format!("ply\nformat {format} 1.0\ncomment end_header in a comment is data\n{extra}element vertex {count}\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n")
}

fn corpus() -> Vec<Vec<u8>> {
    let mut all: Vec<Vec<u8>> = Vec::new();
    let text = |s: String| s.into_bytes();
    let max = "18446744073709551615";
    let body = "0 0 0\n1 0 0\n0 1 0\n";
    for face in ["3 0 1 2", "3 0 1 -1", "3 0 1 3", "3 0 1 1.5", "3 0 1 NaN", "4 0 1 2", "2 0 1", "3.1 0 1 2", "", "0"] {
        all.push(text(header("ascii", "3", "") + body + face));
    }
    all.push(text(header("ascii", "3", "") + "0 0 0\n\n  \n1 NaN 0\n0 1 0\n3 0 1 2\n"));
    all.push(text(header("ascii", "3", "") + "0 0\n1 0 0\n0 1 0\n3 0 1 2\n"));
    all.push(text(header("ascii", "3", "") + "0 x 0\n1 0 0\n0 1 0\n3 0 1 2\n"));
    all.push(text(header("ascii", "3", "") + "+1 1e3 .5\n1\u{a0}0 0\r\n0 1 0\n3 0 1 2\n"));
    all.push(text(header("ascii", max, "")));
    all.push(text(header("binary_little_endian", max, "")));
    all.push(text(header("binary_little_endian", "1", &format!("element padding {max}\nproperty double w\n"))));
    all.push(text(header("binary_big_endian", "1", "")));
    all.push(text(header("binary_little_endian", "3", "")));
    for ids in [[0i32, 1, 2], [0, 1, 3], [0, -1, 2]] {
        for cut in [0usize, 1, 5, 14] {
            let mut raw = text(header("binary_little_endian", "3", ""));
            for k in 0..9 {
                raw.extend((k as f32 * 0.25).to_le_bytes());
            }
            raw.push(3);
            for id in ids {
                raw.extend(id.to_le_bytes());
            }
            raw.truncate(raw.len() - cut);
            all.push(raw);
        }
    }
    let full = "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face 1\nproperty list uchar int vertex_index\nend_header\n0 0 0 0 0 1 7 11 19\n1 0 0 0 0 1 7 11 19\n1 1 0 0 0 1 7 300 -4\n0 1 0 0 0 1 7.5 11 19\n4 0 1 2 3\n";
    all.push(text(full.into()));
    all.push(text(full.replace("property uchar", "property float")));
    all.push(text(full.replace("uchar int vertex_index", "uchar float vertex_index")));
    all.push(text(full.replace("uchar int vertex_index", "float int vertex_index")));
    all.push(text(full.replace("uchar int vertex_index", "wat int vertex_index")));
    all.push(text(full.replace("uchar int vertex_index", "uchar int indices")));
    all.push(text(full.replace("vertex_index\n", "vertex_index\nproperty uchar flags\n")));
    all.push(text(full.replace("property float nz", "property list uchar int nz")));
    all.push(text(full.replace("property float nz", "property half nz")));
    all.push(text(full.replace("property float nz", "property float")));
    all.push(text(full.replace("property float x", "property float u")));
    all.push(text(full.replace("element vertex 4", "element vertex four")));
    all.push(text(full.replace("element vertex 4", "element vertex +4")));
    all.push(text(full.replace("element vertex 4", "element")));
    all.push(text(full.replace("element vertex 4", "element point 4")));
    all.push(text(full.replace("format ascii 1.0", "format")));
    all.push(text(full.replace("format ascii 1.0\n", "")));
    all.push(text(full.replace("ply\n", "plx\n")));
    all.push(text(full.replace("ply\n", "ply extra\n")));
    all.push(text(full.replace("ply\n", " ply \r\n")));
    all.push(text(full.replace("end_header\n", "end_header x\n")));
    all.push(text(full.replace("element vertex 4\n", "property float q\nelement vertex 4\n")));
    all.push(text("ply\nformat ascii 1.0\nelement vertex 1".into()));
    all.push(text(String::new()));
    all.push(b"ply\n\xff\nend_header\n".to_vec());
    all.push(b"\xff".to_vec());
    let mut bad = text(header("ascii", "1", ""));
    bad.extend(b"0 0 \xff\n");
    all.push(bad);
    all.push(text(header("ascii", "1", "element extra 2\nproperty list uchar int stuff\n") + "1 0\n1 0\n0 0 0\n"));
    let mut extra = text("ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty double x\nproperty short y\nproperty uint z\nproperty char red\nproperty ushort green\nproperty int blue\nelement strip 1\nproperty list uchar int s\nend_header\n".into());
    extra.extend(1.5f64.to_le_bytes());
    extra.extend((-3i16).to_le_bytes());
    extra.extend(4000000000u32.to_le_bytes());
    extra.push(200);
    extra.extend(60000u16.to_le_bytes());
    extra.extend((-7i32).to_le_bytes());
    all.push(extra.clone());
    let tail = String::from_utf8_lossy(&extra).find("element strip").unwrap();
    let mut mid = extra.clone();
    mid.splice(tail..tail, b"element empty 0\nproperty list uchar int e\n".iter().copied());
    all.push(mid);
    all
}

fn outcome(raw: &[u8]) -> String {
    match parse_ply(raw) {
        Ok(c) => {
            let mut h = SEED;
            for p in &c.points {
                for v in p.xyz.iter().chain(&p.normal) {
                    h = fnv(h, &v.to_bits().to_le_bytes());
                }
                h = fnv(h, &p.rgb);
            }
            for f in &c.faces {
                for v in f {
                    h = fnv(h, &v.to_le_bytes());
                }
            }
            format!("ok {} {} {h}", c.points.len(), c.faces.len())
        }
        Err(e) => format!("err {e}"),
    }
}

fn main() {
    let mut h = SEED;
    for (i, raw) in corpus().iter().enumerate() {
        let line = outcome(raw);
        println!("case {i}: {line}");
        h = fnv(h, line.as_bytes());
        h = fnv(h, b"\n");
    }
    println!("PLY {h}");
    let mut texts = SEED;
    for i in 0..60000u32 {
        let spread = i.wrapping_mul(2654435761);
        // Magnitudes 2^18 to 2^30, where two shortest texts are often equally near.
        let large = 0x4880_0000u32 + (spread >> 5);
        for bits in [spread, large, large | 0x8000_0000] {
            texts = fnv(texts, format!("{}\n", f32::from_bits(bits)).as_bytes());
        }
    }
    println!("TEXT {texts}");
    let m = mesh();
    println!("GLB {}", fnv(SEED, &glb_bytes(&m).unwrap()));
    println!("STL {}", fnv(SEED, &stl_bytes(&m)));
    let dir = std::env::temp_dir().join(format!("sight-oracle-io-{}", std::process::id()));
    for ext in ["glb", "ply", "stl", "obj"] {
        let path = dir.join(format!("m.{ext}"));
        write_mesh(&path, &m).unwrap();
        println!("FILE {ext} {}", fnv(SEED, &std::fs::read(&path).unwrap()));
    }
    let back = read_ply(&dir.join("m.ply")).unwrap();
    println!("BACK {} {}", back.points.len(), back.faces.len());
    std::fs::remove_dir_all(&dir).unwrap();
    for p in ["a.GLB", "a.Obj", "d/.ply", "a.ply.gz", "noext", "a.", "x.stl/", "y/..", ".hidden.ply"] {
        println!("FORMAT {p} {}", match format_of(std::path::Path::new(p)) { Ok(f) => f.to_string(), Err(e) => e.to_string() });
    }
    println!("MISSING {}", read_ply(std::path::Path::new("/nonexistent/x.ply")).unwrap_err());
    println!("EMPTY {}", glb_bytes(&Mesh::default()).unwrap_err());
}
