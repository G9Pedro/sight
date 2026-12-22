//! Values for blood/src/report_tests.blood: the pages the Rust release writes.
use sight::auto_types::{write_ply, DensePoint};
use sight::json::IndexMap;
use sight::report::*;

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(14695981039346656037u64, |a, &v| (a ^ v as u64).wrapping_mul(1099511628211))
}

fn cloud(n: usize) -> Vec<DensePoint> {
    let mut out = vec![];
    for i in 0..n {
        for j in 0..n {
            let u = i as f32 / (n - 1) as f32 - 0.5;
            let v = j as f32 / (n - 1) as f32 - 0.5;
            out.push(DensePoint { xyz: [u, v, 0.5], normal: [0.0, 0.0, 1.0], rgb: [90, 180, 240], sigma_m: 0.002 });
            out.push(DensePoint { xyz: [u, 0.5, v], normal: [0.3, -1.5, 0.004], rgb: [230, 160, 80], sigma_m: 0.002 });
        }
    }
    out
}

const RESULT: &str = r#"{"frame":"local","runtime":{"denseQuality":"standard","meanReprojPx":0.4375,"stageSeconds":{"sfm":1.23456,"dense":2,"note":"x","ingest":0.0005}},"cost":{"wallSeconds":12.5},"warnings":["low <overlap> & \"blur\""],"geometry":{"path":"main.ply"},"scene":{"toUpright":{"rotation":[1,0,0,0,0,1,0,-1,0],"translation":[0.25,0,0]},"focus":[0.1,0,0.1],"radius":0.7},"cameras":[{"id":"a","center":[1,-1,0.6],"qxyzw":[0.5,0.5,0.5,0.5]},{"id":"b","center":[-1,-1.2,0.5]},{"center":[0.2,1.3,0.9],"qxyzw":[0.1,0.7,0.2,0.3]}]}"#;
const CAD: &str = r#"{"units":"mm","primitives":[{"id":"b","type":"box","center":[0,0,0],"axes":[[1,0,0],[0,1,0],[0,0,1]],"size":[0.8,0.6,0.4],"inliers":12},{"type":"cylinder","base":[0.2,0.2,-0.3],"top":[0.2,0.2,0.4],"axis":[0,0,1],"radius":0.2,"height":0.7},{"id":"s","type":"sphere","center":[-0.3,0,0.2],"radius":0.25},{"type":"plane","area":1.44,"rms":0.00123,"outline3d":{"outer":[[-0.6,-0.6,-0.5],[0.6,-0.6,-0.5],[0.6,0.6,-0.5]]},"color":[10,200,90]},{"type":"box","size":[1,2]},{"type":"torus<"}],"dimensions":[{"value":0.8,"sigma":0.0021,"kind":"len","line":[[-0.4,-0.3,0.2],[0.4,-0.3,0.2]]},{"value":1.25,"line":[[0,0,0],[0,0,1]]}]}"#;
/// The same without round primitives, whose outlines go through sine and cosine.
const FLAT: &str = r#"{"units":"mm","primitives":[{"id":"b","type":"box","center":[0,0,0],"axes":[[1,0,0],[0,1,0],[0,0,1]],"size":[0.8,0.6,0.4],"inliers":12},{"type":"plane","area":1.44,"rms":0.00123,"outline3d":{"outer":[[-0.6,-0.6,-0.5],[0.6,-0.6,-0.5],[0.6,0.6,-0.5]]}}],"dimensions":[{"value":0.8,"line":[[-0.4,-0.3,0.2],[0.4,-0.3,0.2]]}]}"#;

fn show(pos: &[&str], flags: &[(&str, &str)]) {
    let pos: Vec<String> = pos.iter().map(|s| s.to_string()).collect();
    let map: IndexMap<String, Option<String>> = flags.iter().map(|(k, v)| (k.to_string(), Some(v.to_string()))).collect();
    match parse_args(&pos, &map) {
        Ok(a) => println!("args {} {} {} {:?}", a.input.display(), a.out.display(), a.max_points, a.title),
        Err(e) => println!("error {e}"),
    }
}

fn page(pos: &[&str], flags: &[(&str, &str)]) {
    let pos: Vec<String> = pos.iter().map(|s| s.to_string()).collect();
    let map: IndexMap<String, Option<String>> = flags.iter().map(|(k, v)| (k.to_string(), Some(v.to_string()))).collect();
    let args = parse_args(&pos, &map).unwrap();
    let mut res = run(&args).unwrap();
    res["seconds"] = sight::json!(0);
    let html = std::fs::read(&args.out).unwrap();
    println!("{res}\nhash {} {}", html.len(), fnv(&html));
    let text = String::from_utf8(html).unwrap();
    let line = text.lines().find(|l| l.starts_with("const D = ")).unwrap();
    println!("payload {} {}", line.len(), fnv(line.as_bytes()));
}

/// `v` with every float at nine decimals: the outlines of round primitives go through sine and
/// cosine, whose last bits are the math library's.
fn coarse(v: &mut sight::json::Value) {
    use sight::json::Value;
    if let Some(a) = v.as_array_mut() {
        a.iter_mut().for_each(coarse);
    } else if let Some(m) = v.as_object_mut() {
        m.iter_mut().for_each(|(_, x)| coarse(x));
    } else if let Value::Number(n) = v {
        if n.is_f64() {
            *v = sight::json!((n.as_f64().unwrap() * 1e9).round() / 1e9 + 0.0);
        }
    }
}

fn curved(pos: &[&str]) {
    let pos: Vec<String> = pos.iter().map(|s| s.to_string()).collect();
    let args = parse_args(&pos, &Default::default()).unwrap();
    let res = run(&args).unwrap();
    println!("curved {} {} {} {}", res["points"], res["cameras"], res["cadPrimitives"], res["cadDimensions"]);
    let text = std::fs::read_to_string(&args.out).unwrap();
    let line = text.lines().find(|l| l.starts_with("const D = ")).unwrap();
    let mut v: sight::json::Value = sight::json::from_str(&line[10..line.len() - 1]).unwrap();
    coarse(&mut v);
    let shown = v.to_string();
    println!("coarse {} {}", shown.len(), fnv(shown.as_bytes()));
}

fn main() {
    let dir = std::env::temp_dir().join(format!("sight-oracle-report-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("run")).unwrap();
    std::fs::create_dir_all(dir.join("flat")).unwrap();
    std::env::set_current_dir(&dir).unwrap();
    write_ply("run/main.ply".as_ref(), &cloud(30), &[]).unwrap();
    write_ply("flat/dense.ply".as_ref(), &cloud(6), &[]).unwrap();
    write_ply("a.b.ply".as_ref(), &cloud(30), &[]).unwrap();
    std::fs::write("run/result.json", RESULT).unwrap();
    std::fs::write("run/cad.json", CAD).unwrap();
    std::fs::write("flat/result.json", RESULT).unwrap();
    std::fs::write("flat/cad.json", FLAT).unwrap();

    show(&["report", "run"], &[]);
    show(&["report", "a.b.ply"], &[("max-points", "5")]);
    show(&["report", "./a.b.ply"], &[("max-points", "999999999")]);
    show(&["report", "run/main.ply"], &[("title", "T")]);
    show(&["report", ".hidden"], &[]);
    show(&["report"], &[("input", "x.ply"), ("out", "o/p.html")]);
    show(&["report"], &[]);
    show(&["report", "run"], &[("max-points", "many")]);
    page(&["report", "flat"], &[]);
    page(&["report", "a.b.ply"], &[("max-points", "1000"), ("out", "deep/er/x.html"), ("title", "a<b>&\"c\" @@PAYLOAD@@")]);
    curved(&["report", "run"]);
    let _ = std::fs::remove_dir_all(&dir);
}
