//! Prints the lines that `src/motion_tests.blood` asserts.
use sight::json::{Map, Value};
use sight::motion::run;
use sight::geom::Camera;

const BASE: &str = r#"{"timesS":[0,1],"cameras":[{"camera":{"f":800,"cx":640,"cy":360,"r":[1,0,0,0,1,0,0,0,1],"t":[0,0,0]},"height":720},{"camera":{"f":800,"cx":640,"cy":360,"r":[1,0,0,0,1,0,0,0,1],"t":[-1,0,0]},"height":720}],"tracks":[{"id":"mark","observations":[{"camera":0,"timeS":0,"px":[640,360],"sigmaPx":0.25},{"camera":1,"timeS":0,"px":[480,360],"sigmaPx":0.25},{"camera":0,"timeS":1,"px":[720,360],"sigmaPx":0.25},{"camera":1,"timeS":1,"px":[560,360],"sigmaPx":0.25}]}]}"#;

const EDITS: &[(&str, &[(&str, &str)])] = &[
    ("example", &[]),
    ("times", &[(r#""timesS":[0,1]"#, r#""timesS":[1,0]"#)]),
    ("oneknot", &[(r#""timesS":[0,1]"#, r#""timesS":[0]"#)]),
    ("anchor", &[(r#""t":[0,0,0]},"height":720"#, r#""t":[0,0,0]},"height":720,"fitOffset":true"#)]),
    ("rotation", &[(r#""t":[0,0,0]},"height":720"#, r#""t":[0,0,0]},"height":1"#)]),
    ("skew", &[(r#""r":[1,0,0,0,1,0,0,0,1],"t":[0,0,0]"#, r#""r":[1,0,0,0,1,0,0,0,-1],"t":[0,0,0]"#)]),
    ("noid", &[(r#""id":"mark""#, r#""id":"""#)]),
    ("few", &[(r#""timesS":[0,1]"#, r#""timesS":[0,1,2]"#)]),
    ("row", &[(r#"[640,360],"sigmaPx""#, r#"[640,720],"sigmaPx""#)]),
    ("sigma", &[(r#""camera":0,"timeS":0,"px":[640,360],"sigmaPx":0.25"#, r#""camera":0,"timeS":0,"px":[640,360],"sigmaPx":0"#)]),
    ("camera", &[(r#""camera":0,"timeS":0,"px":[640,360],"sigmaPx":0.25"#, r#""camera":2,"timeS":0,"px":[640,360],"sigmaPx":0.25"#)]),
    ("accel", &[(r#""id":"mark""#, r#""id":"mark","accelerationMps2":[0,0,0],"sigmaAccelMps2":1"#)]),
    ("halfaccel", &[(r#""id":"mark""#, r#""id":"mark","sigmaAccelMps2":1"#)]),
    ("link", &[(r#""timesS""#, r#""links":[{"tracks":[0,0],"lengthM":1,"sigmaM":1}],"timesS""#)]),
    ("linkseries", &[(r#""timesS""#, r#""links":[{"tracks":[0,1],"lengthM":1,"sigmaM":1,"alphaPerK":1}],"timesS""#)]),
    ("span", &[(r#""timesS""#, r#""spans":[{"tracks":[0,1,2],"knot":0,"sigmaM":1}],"timesS""#)]),
    ("shadow", &[(r#""timesS""#, r#""shadows":[{"tracks":[0,1],"knot":0,"sunDirection":[0,0,1],"sigmaM":1}],"timesS""#)]),
    ("unknown", &[(r#""timesS""#, r#""extra":1,"timesS""#)]),
    ("unknownpick", &[(r#""camera":0,"timeS":0,"px":[640,360],"sigmaPx":0.25"#, r#""camera":0,"timeS":0,"px":[640,360],"sigmaPx":0.25,"z":1"#)]),
    ("missing", &[(r#""timesS":[0,1],"#, r#""#)]),
    ("missingpx", &[(r#""px":[640,360],"#, r#""#)]),
    ("type", &[(r#""height":720},"#, r#""height":"x"},"#)]),
    ("coverage", &[(r#""timeS":1,"px":[720"#, r#""timeS":9,"px":[720"#)]),
    ("rank", &[(r#""t":[-1,0,0]"#, r#""t":[0,0,0]"#), (r#"[480,360]"#, r#"[640,360]"#), (r#"[560,360]"#, r#"[720,360]"#)]),
    ("behind", &[(r#"[480,360]"#, r#"[800,360]"#), (r#"[560,360]"#, r#"[880,360]"#)]),
    ("exact", &[(r#""t":[-1,0,0]},"height":720"#, r#""t":[-1,0,0]},"height":720,"fitOffset":true,"fitReadout":true"#)]),
];

fn map(entries: Vec<(&str, Value)>) -> Value {
    let mut m = Map::new();
    for (k, v) in entries {
        m.insert(k.to_string(), v);
    }
    Value::Object(m)
}
fn num(v: f64) -> Value {
    Value::from(v)
}
fn nums(v: &[f64]) -> Value {
    Value::Array(v.iter().map(|&v| num(v)).collect())
}
fn camera(x: f64) -> Camera {
    Camera { f: 800., cx: 640., cy: 360., r: [1., 0., 0., 0., 1., 0., 0., 0., 1.], t: [x, 0., 0.], k1: 0. }
}
fn sensor(x: f64, k1: f64, fit: bool) -> Value {
    let mut c = camera(x);
    c.k1 = k1;
    map(vec![
        ("camera", sight::json::to_value(&c).unwrap()),
        ("height", Value::from(720u64)),
        ("fitOffset", Value::from(fit)),
        ("fitReadout", Value::from(fit)),
    ])
}
fn pick(camera: usize, t: f64, px: [f64; 2], sigma: f64) -> Value {
    map(vec![("camera", Value::from(camera as u64)), ("timeS", num(t)), ("px", nums(&px)), ("sigmaPx", num(sigma))])
}
fn track(id: String, picks: Vec<Value>) -> Vec<(&'static str, Value)> {
    vec![("id", Value::from(id)), ("observations", Value::Array(picks))]
}

/// The three camera scene of the Rust tests, with a lens, a pixel nudge and curvature to vary.
fn scene(knots: &[f64], k1: f64, nudge: f64, curve: f64, accel: bool, still: bool) -> Value {
    let mut picks = Vec::new();
    let mut cameras = Vec::new();
    for i in 0..3 {
        let mut c = camera(i as f64 - 1.);
        c.k1 = k1;
        cameras.push(sensor(i as f64 - 1., k1, i == 1));
        for k in 1..10 {
            let t = k as f64 / 10.;
            let mut p = c.project(&[t, 2. * t - 1. + curve * (t * t), 5.]).0;
            let timestamp = if i == 1 { t - 0.03 - 0.014 * ((p[1] + 0.5) / 720. - 0.5) } else { t };
            if i == 2 && k == 5 {
                p[0] += nudge;
            }
            if still {
                p = [480. + 160. * i as f64, 360.];
            }
            picks.push(pick(i, timestamp, p, 0.1));
        }
    }
    let mut t = track("corner".to_string(), picks);
    if accel {
        t.push(("accelerationMps2", nums(&[0., 2. * curve, 0.])));
        t.push(("sigmaAccelMps2", num(0.5)));
    }
    map(vec![("timesS", nums(knots)), ("cameras", Value::Array(cameras)), ("tracks", Value::Array(vec![map(t)]))])
}

fn coupled(warming: f64) -> Value {
    let mut tracks = Vec::new();
    for i in 0..3 {
        let mut picks = Vec::new();
        for k in 0..2 {
            let length = 2. + 0.02 * k as f64;
            let sag = if k == 0 { 0.01 } else { 10. * ((length / 20_f64).cosh() - 1.) };
            let p = [(i as f64 - 1.) * length / 2., 0., if i == 1 { 5. - sag } else { 5. }];
            for j in 0..3 {
                picks.push(pick(j, k as f64, camera(j as f64 - 1.).project(&p).0, 0.01));
            }
        }
        tracks.push(map(track(format!("track-{i}"), picks)));
    }
    let n = |v: u64| Value::from(v);
    let ids = |v: &[u64]| Value::Array(v.iter().map(|&v| Value::from(v)).collect());
    let link = map(vec![
        ("tracks", ids(&[0, 2])),
        ("lengthM", num(2.)),
        ("sigmaM", num(0.0001)),
        ("alphaPerK", num(0.001)),
        ("deltaK", nums(&[0., warming])),
    ]);
    let beam = map(vec![("tracks", ids(&[0, 1, 2])), ("knot", n(0)), ("loadOverEi", num(0.048)), ("sigmaM", num(0.0001))]);
    let hung = map(vec![("tracks", ids(&[0, 1, 2])), ("knot", n(1)), ("catenaryAM", num(10.)), ("sigmaM", num(0.0001))]);
    let shadow = map(vec![
        ("tracks", ids(&[1, 2])),
        ("knot", n(0)),
        ("sunDirection", nums(&[1., 0., 0.01])),
        ("sigmaM", num(0.0001)),
    ]);
    map(vec![
        ("timesS", nums(&[0., 1.])),
        ("cameras", Value::Array((0..3).map(|i| sensor(i as f64 - 1., 0., false)).collect())),
        ("tracks", Value::Array(tracks)),
        ("links", Value::Array(vec![link])),
        ("spans", Value::Array(vec![beam, hung])),
        ("shadows", Value::Array(vec![shadow])),
    ])
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(14695981039346656037, |h, &c| (h ^ c as u64).wrapping_mul(1099511628211))
}

fn line(name: &str, input: Value) {
    match run(input) {
        Ok(v) => {
            let text = v.to_string();
            let reason = v.get("reason").and_then(|r| r.as_str()).unwrap_or("ok");
            println!("{name} {reason} {} {}", text.len(), fnv(text.as_bytes()));
        }
        Err(e) => println!("{name} err {e}"),
    }
}

fn main() {
    for (name, edits) in EDITS {
        let mut text = BASE.to_string();
        for (a, b) in *edits {
            assert!(text.contains(a), "{a}");
            text = text.replacen(a, b, 1);
        }
        line(name, sight::json::from_str(&text).unwrap());
    }
    let two = [0., 1.];
    let three = [0., 0.5, 1.];
    line("timing", scene(&two, 0., 0., 0., false, false));
    line("lens", scene(&two, -0.05, 0.03, 0., false, false));
    line("outlier", scene(&two, 0., 1000., 0., false, false));
    line("conflict", scene(&two, 0., 1.5, 0., false, false));
    line("still", scene(&two, 0., 0., 0., false, true));
    line("knots", scene(&three, 0., 0.05, 0.001, false, false));
    line("accel", scene(&three, 0., 0., 0.001, true, false));
    for (name, warming) in [("coupled", 10.), ("hot", 100.)] {
        line(name, coupled(warming));
    }
    println!("{}", run(scene(&two, 0., 0., 0., false, false)).unwrap().to_string());
    println!("{}", run(coupled(10.)).unwrap().to_string());
}
