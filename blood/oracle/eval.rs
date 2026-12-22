//! Prints the case files and reports that `src/eval_tests.blood` holds. One `key<TAB>json` per line.
use sight::geom::Camera;
use sight::json::{to_string, Value};
use sight::priors::Priors;

const WORLD: &[(&str, [f64; 3])] = &[
    ("G0", [-4.0, -3.0, 0.0]),
    ("G1", [4.0, -3.0, 0.0]),
    ("G2", [4.0, 3.0, 0.0]),
    ("G3", [-4.0, 3.0, 0.0]),
    ("G4", [0.0, -3.5, 0.0]),
    ("G5", [0.0, 3.5, 0.0]),
    ("G6", [-2.0, 0.5, 0.0]),
    ("G7", [2.0, -0.5, 0.0]),
    ("T0", [-4.0, -3.0, 2.5]),
    ("T1", [4.0, -3.0, 2.5]),
    ("T2", [4.0, 3.0, 2.5]),
];
const EYES: &[(&str, [f64; 3])] = &[("a", [3.0, -13.0, 8.0]), ("b", [-11.0, -6.0, 7.0]), ("c", [10.0, 7.0, 9.0])];
const ORIGIN: [f64; 2] = [-97.62, 30.22];

fn pixel(v: usize, i: usize, x: &[f64; 3]) -> String {
    let cam = Camera::look_at(EYES[v].1, [0.0, 0.0, 0.5], 1100.0, 800.0, 600.0);
    let (q, _) = cam.project(x);
    let ripple = |k: usize| ((i * 7 + v * 3 + k * 5) % 11) as f64 * 0.08 - 0.4;
    format!("[{:.3},{:.3}]", q[0] + ripple(0), q[1] + ripple(1))
}
fn at(name: &str) -> String {
    let i = WORLD.iter().position(|(n, _)| *n == name).unwrap();
    pixel(0, i, &WORLD[i].1)
}
fn lnglat(name: &str) -> String {
    let x = WORLD.iter().find(|(n, _)| *n == name).unwrap().1;
    let q = sight::problem::lnglat(&ORIGIN, &[x[0], x[1]]);
    format!("[{:.9},{:.9}]", q[0], q[1])
}
fn scene_body(views: usize) -> String {
    let points: Vec<String> = WORLD
        .iter()
        .enumerate()
        .map(|(i, (name, x))| {
            let marks: Vec<String> =
                (0..views).map(|v| format!("\"{}\":{}", EYES[v].0, pixel(v, i, x))).collect();
            format!("\"{name}\":{{{}}}", marks.join(","))
        })
        .collect();
    let views: Vec<String> =
        (0..views).map(|v| format!("\"{}\":{{\"size\":[1600,1200]}}", EYES[v].0)).collect();
    format!(
        r#""views":{{{}}},"points":{{{}}},"bars":[{{"a":"G0","b":"G1","length":8}},{{"a":"G0","b":"T0","length":2.5}}],"level":{{"ground":["G0","G1","G2","G3","G4","G5","G6","G7"]}},"vertical":[["G0","T0"],["G1","T1"],["G2","T2"]]"#,
        views.join(","),
        points.join(",")
    )
}
fn scene_case() -> String {
    format!(
        r#"{{"name":"scene",{},"measures":[{{"name":"width","kind":"distance","a":"G1","b":"G2"}},{{"name":"tall","kind":"rise","a":"G2","b":"T2"}}],"checks":[{{"measure":"width","kind":"distance","truth":6}},{{"measure":"tall","truth":2.5,"truthSigmaM":0.05}},{{"measure":"nothing","truth":1}}]}}"#,
        scene_body(2)
    )
}
fn map_case() -> String {
    let control: Vec<String> = ["G0", "G1", "G2", "G3"]
        .iter()
        .map(|n| format!(r#"{{"point":"{n}","lngLat":{},"sigma":0.05}}"#, lnglat(n)))
        .collect();
    let rim: Vec<String> = (0..10)
        .map(|k| {
            let a = k as f64 * 0.6283185307179586;
            pixel(0, k, &[0.5 + a.cos(), 0.5 + a.sin(), 0.0])
        })
        .collect();
    format!(
        r#"{{{},"control":[{}],"checks":[{{"name":"post","kind":"position","image":{},"lngLat":{},"truthSigmaM":0.1}},{{"kind":"position","image":{},"truthLngLat":{},"z":0}},{{"kind":"position","measure":"blank","image":{}}},{{"name":"span","kind":"distance","a":{},"b":{},"truth":{}}},{{"name":"edge","kind":"short","a":{},"b":{},"truth":8,"z":0}},{{"name":"pole","kind":"height","base":{},"top":{},"truth":2.5}},{{"name":"disc","kind":"diameter","rim":[{}],"truth":2}}]}}"#,
        scene_body(1),
        control.join(","),
        at("G4"),
        lnglat("G4"),
        at("G5"),
        lnglat("G5"),
        at("G6"),
        at("G6"),
        at("G7"),
        17f64.sqrt(),
        at("G0"),
        at("G1"),
        at("G0"),
        at("T0"),
        rim.join(",")
    )
}
fn points_file() -> String {
    let points: Vec<String> = ["G0", "G1", "G2", "G3", "G6", "G7"]
        .iter()
        .map(|n| format!(r#"{{"name":"{n}","image":{},"lngLat":{}}}"#, at(n), lnglat(n)))
        .collect();
    format!(
        r#"{{"points":{{"size":[1600,1200],"mapSigmaM":0.1,"points":[{}],"knowns":[{{"name":"post","base":{},"top":{},"height":2.5}}]}},"checks":[{{"kind":"position","image":{},"lngLat":[0,0]}},{{"kind":"distance","a":{},"b":{},"truth":5}},{{"kind":"height","base":{},"top":{}}}]}}"#,
        points.join(","),
        at("G0"),
        at("T0"),
        at("G4"),
        at("G6"),
        at("G7"),
        at("G1"),
        at("T1")
    )
}

fn without_ms(mut v: Value) -> Value {
    if let Some(o) = v.as_object_mut() {
        o.remove("ms");
    }
    if let Some(cases) = v.get("cases").and_then(|c| c.as_array()).cloned() {
        let list: Vec<Value> = cases.into_iter().map(without_ms).collect();
        v.as_object_mut().unwrap().insert("cases".into(), Value::Array(list));
    }
    v
}
fn show(key: &str, r: sight::error::Result<Value>) {
    match r {
        Ok(v) => println!("{key}\t{}", to_string(&without_ms(v)).unwrap()),
        Err(e) => println!("{key}\terror: {e}"),
    }
}

fn main() {
    let priors = Priors::load(&[]).expect("priors");
    let dir = std::env::temp_dir().join("sight-oracle-eval");
    std::fs::create_dir_all(&dir).unwrap();
    std::env::set_current_dir(&dir).unwrap();
    let inputs = [
        ("scene", scene_case()),
        ("map", map_case()),
        ("points", points_file()),
        ("unsolved", r#"{"views":{"a":{"size":[100,100]}},"points":{},"checks":[{"measure":"x","truth":1}]}"#.into()),
        ("kind", r#"{"views":{},"checks":[{"kind":"volume"}]}"#.into()),
        ("image", r#"{"views":{},"checks":[{"kind":"position","name":"p"}]}"#.into()),
        ("uncontrolled", r#"{"views":{},"checks":[{"kind":"position","image":[1,2]}]}"#.into()),
        ("rim", r#"{"views":{},"checks":[{"kind":"diameter"}]}"#.into()),
        ("top", r#"{"views":{},"checks":[{"kind":"height","base":[1,2]}]}"#.into()),
        ("pointless", r#"{"points":[1]}"#.into()),
    ];
    for (name, text) in &inputs {
        std::fs::write(name, text).unwrap();
        println!("input {name}\t{text}");
    }
    for (name, _) in &inputs {
        show(&format!("case {name}"), sight::eval::case(name, &priors));
    }
    show("points", sight::eval::points_case("points", &priors));
    show("points pointless", sight::eval::points_case("pointless", &priors));
    let files: Vec<String> = ["scene", "map", "unsolved"].iter().map(|s| s.to_string()).collect();
    show("run", sight::eval::run(&files, &priors));
    show("run unsolved", sight::eval::run(&files[2..], &priors));
    show("run empty", sight::eval::run(&[], &priors));
}
