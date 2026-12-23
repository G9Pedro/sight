//! Prints what `src/splat_tests.blood` asserts: the options, the order of equal depths, the
//! Gaussian PLY, and whole runs on the processor with digests of every file they write.
use sight::auto_types::{write_ply, DensePoint};
use sight::image::{save_png, Img};
use sight::json::IndexMap;
use sight::splat::{parse_args, run, write_3dgs_ply, SplatArgs};
use std::path::{Path, PathBuf};

const DIR: &str = "/tmp/sight-splat-oracle";

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(14695981039346656037u64, |h, &c| (h ^ c as u64).wrapping_mul(1099511628211))
}

fn path(name: &str) -> PathBuf {
    Path::new(DIR).join(name)
}

fn options() {
    let cases: &[&[&str]] = &[
        &["splat"],
        &["splat", "cloud.ply"],
        &["splat", "--input", "cloud.ply", "--out", "o", "--frames", "f"],
        &["splat", "c.ply", "--max-gaussians", "1e9", "--steps", "-3", "--width", "nan", "--lr", "inf"],
        &["splat", "c.ply", "--max-gaussians", "12.9", "--steps", "900", "--width", "333.7", "--lr", "0.1"],
        &["splat", "c.ply", "--max-gaussians", "70000.5"],
        &["splat", "c.ply", "--steps", "x"],
        &["splat", "c.ply", "--lr", ""],
    ];
    for c in cases {
        let mut pos = vec![];
        let mut flags: IndexMap<String, Option<String>> = IndexMap::new();
        let mut i = 0;
        while i < c.len() {
            if let Some(k) = c[i].strip_prefix("--") {
                flags.insert(k.to_string(), Some(c[i + 1].to_string()));
                i += 2;
            } else {
                pos.push(c[i].to_string());
                i += 1;
            }
        }
        match parse_args(&pos, &flags) {
            Ok(a) => println!(
                "args {}|{}|{}|{}|{}|{}|{}",
                a.input.display(),
                a.out.display(),
                a.frames.map(|f| f.display().to_string()).unwrap_or_default(),
                a.max_gaussians,
                a.steps,
                a.render_width,
                a.lr.to_bits()
            ),
            Err(e) => println!("error {e}"),
        }
    }
}

fn order() {
    for n in [0usize, 1, 2, 3, 20, 21, 32, 33, 40, 63, 64, 100, 257, 1000, 5000, 20000] {
        for shape in 0..7u64 {
            let mut s = 12345u64 + n as u64;
            let mut v: Vec<(f32, f32, f32, f32, f32, [f32; 3])> = (0..n)
                .map(|i| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r = s >> 33;
                    let key = match shape {
                        0 => 1,
                        1 => r % 2,
                        2 => r % 7,
                        3 => r % 1_000_000,
                        4 => (i / 3) as u64,
                        5 => ((n - i) / 3) as u64,
                        _ => (i as u64 % 50) * 2 + r % 2,
                    };
                    (key as f32 - 3.0, i as f32, 0.0, 0.0, 0.0, [0.0; 3])
                })
                .collect();
            v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let bytes: Vec<u8> = v.iter().flat_map(|e| (e.1 as u32).to_le_bytes()).collect();
            println!("order {n} {shape} {}", fnv(&bytes));
        }
    }
}

fn surfels() {
    let normals: Vec<[f32; 3]> = vec![
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -2.0],
        [1.0, 0.0, 0.0],
        [0.3, -0.4, 0.5],
        [1e-5, 0.0, 0.0],
        [0.001, 0.002, -1.0],
    ];
    let n = normals.len() + 2;
    let pos: Vec<f32> = (0..n * 3).map(|i| i as f32 * 0.37 - 1.0).collect();
    let col: Vec<f32> = (0..n * 3).map(|i| i as f32 * 0.5 - 4.0).collect();
    let opa: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 1.0).collect();
    let sc: Vec<f32> = (0..n).map(|i| -(i as f32) * 0.5).collect();
    let out = path("surfels/deep/s.ply");
    write_3dgs_ply(&out, &pos, &normals, &col, &opa, &sc).unwrap();
    println!("surfels {}", fnv(&std::fs::read(&out).unwrap()));
}

fn cloud() -> Vec<DensePoint> {
    (0..3600usize)
        .map(|i| {
            let x = (i % 20) as f32 * 0.2 - 2.0;
            let y = ((i / 20) % 20) as f32 * 0.15 - 1.5;
            let z = ((i / 400) % 3) as f32 * 0.25;
            let normal = match i % 4 {
                0 => [0.0, 0.0, 0.0],
                1 => [0.0, 0.0, -1.0],
                2 => [x, y, 1.0],
                _ => [0.0, 0.0, 1.0],
            };
            let rgb = [(i * 7 % 256) as u8, (i * 13 % 256) as u8, (i / 16) as u8];
            DensePoint { xyz: [x, y, z], normal, rgb, sigma_m: 0.0 }
        })
        .collect()
}

fn photo(name: &str, w: usize, h: usize, seed: usize) {
    let mut img = Img::new(w, h, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            let c = [((x + seed) % 256) as u8, ((y * 2 + seed) % 256) as u8, ((x * y / 7) % 256) as u8];
            img.set(x as i64, y as i64, c);
        }
    }
    save_png(&img, &path(name).to_string_lossy()).unwrap();
}

fn put(name: &str, text: &str) {
    std::fs::create_dir_all(path(name).parent().unwrap()).unwrap();
    std::fs::write(path(name), text).unwrap();
}

const CAMERAS: &str = r#"{"scene":{"radius":2.5},"cameras":[
{"id":"a","center":[0,0,-6],"qxyzw":[0,0,0,1]},
{"id":"b","center":[0.5,-0.25,-5],"qxyzw":[0.02,-0.04,0.01,0.999]},
{"id":"gone","center":[0,0,-6],"qxyzw":[0,0,0,1]},
{"id":"short","center":[0,0],"qxyzw":[0,0,0,1]},
{"id":"broken","center":[0,0,-6],"qxyzw":[0,0,0,1]},
{"center":[0,0,-6],"qxyzw":[0,0,0,1]},
{"id":"c","center":[-0.5,"x",-7],"qxyzw":[0,0,0,null]}
]}"#;

fn job(name: &str, input: &str, frames: Option<&str>, max: usize, steps: usize, width: usize) {
    let out = path(&format!("out-{name}"));
    let args = SplatArgs {
        input: path(input),
        out: out.clone(),
        frames: frames.map(path),
        max_gaussians: max,
        steps,
        render_width: width,
        lr: 0.035,
    };
    match run(&args) {
        Ok(mut v) => {
            v["seconds"] = sight::json::Value::Null;
            println!("run {name} {}", sight::json::to_string(&v).unwrap().replace(DIR, ""));
            for f in ["splats.ply", "splat-hero.png", "splat-eval.png"] {
                if let Ok(b) = std::fs::read(out.join(f)) {
                    println!("file {name}/{f} {}", fnv(&b));
                }
            }
        }
        Err(e) => println!("run {name} error {}", e.to_string().replace(DIR, "")),
    }
}

fn main() {
    std::env::set_var("SIGHT_DEVICE", "cpu");
    let _ = std::fs::remove_dir_all(DIR);
    std::fs::create_dir_all(DIR).unwrap();
    exp32(if std::env::args().any(|a| a == "all") { 1 } else { 4099 });
    options();
    order();
    surfels();
    write_ply(&path("cloud.ply"), &cloud(), &[]).unwrap();
    job("plain", "cloud.ply", None, 1000, 0, 320);

    put("run/result.json", CAMERAS);
    write_ply(&path("run/sparse.ply"), &cloud(), &[]).unwrap();
    photo("run/frames/a.png", 320, 240, 0);
    photo("run/frames/b.png", 100, 90, 40);
    photo("run/frames/c.png", 320, 240, 90);
    put("run/frames/broken.png", "not a picture");
    put("run/intrinsics.json", r#"{"size":[640,480],"focal":700,"principal":[322,236]}"#);
    job("run", "run", Some("run"), 4000, 3, 200);
    job("nosteps", "run", Some("run/frames"), 500, 0, 200);

    put("bare/result.json", CAMERAS);
    write_ply(&path("bare/dense.ply"), &cloud(), &[]).unwrap();
    photo("shots/a.png", 40, 30, 5);
    job("bare", "bare/dense.ply", Some("shots"), 700, 2, 160);
    put("inner/pics/intrinsics.json", "{}");
    photo("inner/pics/b.png", 200, 150, 9);
    job("inner", "bare", Some("inner/pics"), 700, 1, 160);
    put("junk/result.json", "{");
    write_ply(&path("junk/dense.ply"), &cloud(), &[]).unwrap();
    job("junk", "junk", Some("run"), 700, 1, 160);
    job("missing", "nowhere", None, 700, 1, 160);
    write_ply(&path("empty.ply"), &[], &[]).unwrap();
    job("empty", "empty.ply", None, 700, 1, 160);
}

/// `f32::exp` over every `step`-th bit pattern: the values a splat's size and fall-off go through.
fn exp32(step: u64) {
    let mut h = 14695981039346656037u64;
    for bits in (0..=u32::MAX as u64).step_by(step as usize) {
        let y = std::hint::black_box(f32::from_bits(bits as u32)).exp();
        let y = if y.is_nan() { 0x7fc00000 } else { y.to_bits() };
        h = (h ^ y as u64).wrapping_mul(1099511628211);
    }
    println!("expf {h}");
}
