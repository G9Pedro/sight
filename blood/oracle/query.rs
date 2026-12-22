//! Values for blood/src/query_tests.blood: the answers of the Rust release.
use sight::auto_types::{write_ply, DensePoint};
use sight::json::IndexMap;
use sight::priors::Priors;

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(14695981039346656037u64, |a, &v| (a ^ v as u64).wrapping_mul(1099511628211))
}

/// Two sheets of an 11 by 11 grid, as in `src/query/tests.rs`.
fn cube(lift: f32) -> Vec<DensePoint> {
    let mut out = vec![];
    for i in 0..11 {
        for j in 0..11 {
            let x = i as f32 * 0.1;
            let y = j as f32 * 0.1;
            out.push(DensePoint { xyz: [x, y, lift], normal: [0.0, 0.0, 1.0], rgb: [120, 180, 220], sigma_m: 0.001 });
            out.push(DensePoint { xyz: [x, y, 1.0 + lift], normal: [0.0, 0.0, 1.0], rgb: [220, 180, 120], sigma_m: 0.001 });
        }
    }
    out
}

/// Scattered points from a linear congruence, some without normal or colour.
fn scatter(n: u32) -> Vec<DensePoint> {
    let mut s = 12345u32;
    let mut next = move || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (s >> 8) as f32 / 16777216.0
    };
    (0..n)
        .map(|i| {
            let (a, b, c) = (next(), next(), next());
            let k = if i % 5 == 0 { 0.0 } else { 1.0 };
            let rgb = if i % 7 == 0 { [0, 0, 0] } else { [(i % 200) as u8, 90, 30] };
            DensePoint { xyz: [a * 3.0 - 1.0, b * 2.0, c * c * 0.75 - 0.25], normal: [0.0, k * 0.6, k * 0.8], rgb, sigma_m: 0.003 }
        })
        .collect()
}

const RESULT: &str = r#"{"frame":"local","scene":{"up":[0,0.1,1],"focus":[0.5,1,"x"],"radius":1.5,"groundHeight":-0.2,"toUpright":{"rotation":[1,0,0,0,1,0,0,0,1],"translation":[0.25,0,-1]}},"cameras":[{"id":"a","center":[1,-1,0.6]},{"id":"b"},null]}"#;
const CAD: &str = r#"{"units":"mm","primitives":[{"id":"p1","type":"plane","point":[0,0,0],"normal":[0,0,1],"sigma":{"offset":0.002}},{"id":"p2","type":"plane","point":[0.1,0.2,0.75],"normal":[0,0,-2]},{"id":"c1","type":"cylinder","center":[0,0,0],"axis":[0,0,1],"radius":0.1,"sigma":{"position":0.004}},{"id":"c2","type":"cylinder","center":[0.6,0.8,0.3],"axis":[0,0,1],"radius":0.15},{"id":"s1","type":"sphere","center":[1,1,1],"radius":0.2,"sigma":{"center":0.001}},{"id":"s2","type":"sphere","center":[2,1,1],"radius":0.3},{"id":"b1","type":"box","center":[0.5,0.5,0.5]},{"id":"w","type":"torus","center":[0,0,0]}]}"#;

fn show(args: &[&str], flags: &[(&str, &str)]) {
    let pos: Vec<String> = std::iter::once("query").chain(args.iter().copied()).map(String::from).collect();
    let map: IndexMap<String, Option<String>> = flags.iter().map(|(k, v)| (k.to_string(), Some(v.to_string()))).collect();
    let priors = Priors::load(&[]).unwrap();
    let label = format!("{} |{}", args.join(" "), flags.iter().map(|(k, v)| format!(" {k}={v}")).collect::<String>());
    match sight::query::run(&pos, &map, &priors) {
        Ok(mut v) => {
            if v.get("seconds").is_some() {
                v["seconds"] = sight::json!(0);
            }
            println!("{label}\n{v}");
        }
        Err(e) => println!("{label}\nerror {e}"),
    }
}

fn file(path: &str) {
    let b = std::fs::read(path).unwrap();
    println!("file {path} {} {}", b.len(), fnv(&b));
}

fn main() {
    let dir = std::env::temp_dir().join(format!("sight-oracle-query-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("run")).unwrap();
    std::env::set_current_dir(&dir).unwrap();
    write_ply("a.ply".as_ref(), &cube(0.0), &[]).unwrap();
    write_ply("b.ply".as_ref(), &cube(0.01), &[]).unwrap();
    write_ply("run/dense.ply".as_ref(), &scatter(3000), &[]).unwrap();
    std::fs::write("run/result.json", RESULT).unwrap();
    std::fs::write("run/cad.json", CAD).unwrap();

    show(&["a.ply"], &[]);
    show(&["run", "info"], &[]);
    show(&["run", "measure", "0,0,0", "1,0,1"], &[]);
    for (a, b) in [("p1", "p2"), ("c1", "c2"), ("s1", "s2"), ("b1", "p1"), ("c1", " 1, 2 ,3"), ("w", "p1"), ("p1", "nope")] {
        show(&["run", "dist", a, b], &[]);
    }
    show(&["a.ply", "nearest", "0.05,0.05,0"], &[]);
    show(&["a.ply", "nn", "0.5,0.5,0.5"], &[("k", "7")]);
    show(&["run", "nearest", "0,1,0"], &[("k", "0")]);
    show(&["a.ply", "nearest", "0,0,0"], &[("k", "x")]);
    show(&["a.ply", "slice", "z=0.0"], &[("svg", "a.svg")]);
    file("a.svg");
    show(&["run", "section", "up=0.3"], &[("svg", "out/r.svg"), ("thickness", "0.2")]);
    file("out/r.svg");
    show(&["run", "slice", "X=0.5"], &[]);
    show(&["run", "slice", "n=1,2,3,0.4"], &[]);
    show(&["run", "slice", "n=0,0,0,1"], &[]);
    show(&["run", "slice", "n=1,0,1"], &[]);
    show(&["run", "slice", "y=99"], &[]);
    show(&["run", "slice", "x=inf"], &[]);
    show(&["run", "slice", "q=1"], &[]);
    show(&["run", "slice", "z"], &[]);
    show(&["run", "crop"], &[("min", "0,0,0"), ("max", "1,1,1"), ("out", "c.ply")]);
    file("c.ply");
    show(&["run", "region"], &[("above", "0.1"), ("below", "0.3")]);
    show(&["run", "crop"], &[("above", "z")]);
    show(&["a.ply", "diff", "b.ply"], &[("out-heatmap", "d.ply")]);
    file("d.ply");
    show(&["run", "compare", "a.ply"], &[("thresholds", "0.1, 0.4,1"), ("max-points", "500"), ("out-heatmap", "e.ply")]);
    file("e.ply");
    show(&["a.ply", "diff", "b.ply"], &[("max-points", "0")]);
    show(&["a.ply", "diff", "b.ply"], &[("max-points", "-1")]);
    show(&["a.ply", "diff", "b.ply"], &[("thresholds", "a")]);
    show(&["a.ply", "calibrate"], &[("scale", "2")]);
    show(&["run", "calibrate"], &[]);
    show(&["run", "scale"], &[("scale", "-1")]);
    show(&["run", "calibrate"], &[("from", "0,0,0"), ("to", "0,0,0"), ("length", "1")]);
    show(&["run", "calibrate"], &[("from", "0,0,0"), ("to", "2,0,0"), ("length", "36in"), ("out", "scaled")]);
    file("scaled/dense.ply");
    println!("{}", std::fs::read_to_string("scaled/result.json").unwrap());
    show(&["a.ply", "wat"], &[]);
    show(&[], &[]);
    show(&["a.ply", "measure", "0,0,0"], &[]);
    show(&["a.ply", "nearest"], &[]);
    show(&["a.ply", "slice"], &[]);
    show(&["a.ply", "diff"], &[]);
    let _ = std::fs::remove_dir_all(&dir);
}
