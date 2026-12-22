//! Values for blood/src/render_tests.blood: hashes of the pictures the Rust release draws.
use sight::auto_types::{write_ply, DensePoint};
use sight::render::*;

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(14695981039346656037u64, |a, &v| (a ^ v as u64).wrapping_mul(1099511628211))
}

fn cloud(n: usize, normals: bool) -> Vec<DensePoint> {
    let mut out = vec![];
    for i in 0..n {
        for j in 0..n {
            let u = i as f32 / (n - 1) as f32 - 0.5;
            let v = j as f32 / (n - 1) as f32 - 0.5;
            let k = if normals { 1.0f32 } else { 0.0 };
            out.push(DensePoint { xyz: [u, v, 0.5], normal: [0.0, 0.0, k], rgb: [90, 180, 240], sigma_m: 0.002 });
            out.push(DensePoint { xyz: [u, 0.5, v], normal: [0.0, k, 0.0], rgb: [230, 160, 80], sigma_m: 0.002 });
            out.push(DensePoint { xyz: [0.5, u, v], normal: [k, 0.0, 0.0], rgb: [110, 220, 130], sigma_m: 0.002 });
        }
    }
    out
}

const RESULT: &str = r#"{"frame":"local","runtime":{"denseQuality":"standard","meanReprojPx":0.4375},"geometry":{"path":"main.ply"},"scene":{"toUpright":{"rotation":[1,0,0,0,0,1,0,-1,0],"translation":[0.25,0,0]},"focus":[0.1,0,0.1],"radius":0.7},"cameras":[{"id":"a","center":[1,-1,0.6],"qxyzw":[0.5,0.5,0.5,0.5]},{"id":"b","center":[-1,-1.2,0.5]},{"center":[0.2,1.3,0.9],"qxyzw":[0.1,0.7,0.2,0.3]}]}"#;
const CAD: &str = r#"{"units":"mm","primitives":[{"id":"b","type":"box","center":[0,0,0],"axes":[[1,0,0],[0,1,0],[0,0,1]],"size":[0.8,0.6,0.4]},{"type":"cylinder","base":[0.2,0.2,-0.3],"top":[0.2,0.2,0.4],"axis":[0,0,1],"radius":0.2},{"type":"sphere","center":[-0.3,0,0.2],"radius":0.25},{"type":"plane","outline3d":{"outer":[[-0.6,-0.6,-0.5],[0.6,-0.6,-0.5],[0.6,0.6,-0.5]]},"color":[10,200,90]},{"type":"plane","partOf":"b","outline3d":{"outer":[[0,0,0],[1,0,0],[1,1,0]]}}],"dimensions":[{"value":0.8,"sigma":0.0021,"line":[[-0.4,-0.3,0.2],[0.4,-0.3,0.2]]},{"value":1.25,"line":[[0,0,0],[0,0,1]]}]}"#;

fn main() {
    let dir = std::env::temp_dir().join(format!("sight-oracle-render-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("run")).unwrap();
    std::fs::create_dir_all(dir.join("bare")).unwrap();
    std::env::set_current_dir(&dir).unwrap();
    write_ply("run/main.ply".as_ref(), &cloud(20, true), &[]).unwrap();
    write_ply("run/dense.ply".as_ref(), &cloud(4, true), &[]).unwrap();
    std::fs::write("run/result.json", RESULT).unwrap();
    std::fs::write("run/cad.json", CAD).unwrap();
    write_ply("bare/box.ply".as_ref(), &cloud(140, false), &[]).unwrap();

    let cases: &[(&str, &[(&str, Option<&str>)])] = &[
        ("run", &[("width", Some("640")), ("height", Some("460")), ("splat", Some("2"))]),
        ("run", &[("views", Some("modes")), ("width", Some("700")), ("height", Some("500"))]),
        ("run", &[("views", Some("hero")), ("color", Some("cad")), ("az", Some("-71.5")), ("el", Some("89"))]),
        ("run", &[("views", Some("top")), ("color", Some("height")), ("width", Some("400")), ("height", Some("300")), ("zoom", Some("2.5"))]),
        ("run", &[("views", Some("front")), ("color", Some("normal")), ("width", Some("400")), ("height", Some("300"))]),
        ("run", &[("views", Some("side")), ("color", Some("rgb")), ("width", Some("400")), ("height", Some("300")), ("splat", Some("0"))]),
        ("run", &[("views", Some("turntable")), ("width", Some("320")), ("height", Some("240")), ("frames", Some("3"))]),
        ("bare/box.ply", &[("width", Some("640")), ("height", Some("480"))]),
        ("bare/box.ply", &[("views", Some("hero")), ("color", Some("height")), ("width", Some("321")), ("height", Some("241")), ("no-grid", None), ("title", Some("plain ß"))]),
    ];
    for (i, (input, flags)) in cases.iter().enumerate() {
        let mut map: sight::json::IndexMap<String, Option<String>> = Default::default();
        for (k, v) in flags.iter() {
            map.insert(k.to_string(), v.map(String::from));
        }
        let args = parse_args(&["render".into(), input.to_string()], &map).unwrap();
        let mut result = run(&args).unwrap();
        result["seconds"] = 0.into();
        println!("case {i} {}", sight::json::to_string(&result).unwrap());
        for out in result["outputs"].as_array().unwrap() {
            let bytes = std::fs::read(out.as_str().unwrap()).unwrap();
            println!("hash {} {} {}", out.as_str().unwrap(), bytes.len(), fnv(&bytes));
        }
    }
    for flags in [&[("views", "x")][..], &[("color", "y")], &[("width", "nan")], &[("splat", "1.5")]] {
        let map = flags.iter().map(|(k, v)| (k.to_string(), Some(v.to_string()))).collect();
        println!("error {}", parse_args(&["render".into(), "run".into()], &map).unwrap_err());
    }
    let none = Default::default();
    println!("error {}", parse_args(&["render".into()], &none).unwrap_err());
    println!("error {}", run(&parse_args(&["render".into(), "nothing".into()], &none).unwrap()).unwrap_err());
    println!("error {}", run(&parse_args(&["render".into(), "bare".into()], &none).unwrap()).map(|_| ()).err().map(|e| e.to_string()).unwrap_or_default());
    std::fs::remove_dir_all(&dir).unwrap();
}
