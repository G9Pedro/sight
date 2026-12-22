//! Prints the digests that `src/scene_tests.blood`, `points_tests.blood` and `priors_tests.blood` assert.
use sight::json::{from_str, to_string, Value};
use sight::priors::Priors;
use sight::scene::Scene;

const GOOD: &[&str] = &[
    r#####"{"views": {"a": {"size": [1280, 960], "fovDeg": 73.955193, "tiltDeg": 67.010232, "k1": 0}, "b": {"size": [1280, 960], "fovDeg": 73.955193, "tiltDeg": 62.290389, "k1": 0}, "c": {"size": [1280, 960], "fovDeg": 73.955193, "tiltDeg": 74.206831, "k1": 0}}, "points": {"p0": {"a": [397.016752, 617.079472], "b": [499.759279, 497.556703], "c": [532.274889, 714.552493]}, "p1": {"a": [742.592927, 644.729691], "b": [583.522968, 640.85038], "c": [797.740341, 587.328708]}, "p2": {"a": [748.627805, 536.568542], "b": [769.744534, 591.610468], "c": [640, 534.640069]}, "p3": {"a": [470.938416, 518.940669], "b": [650.106416, 468.25153], "c": [380.192379, 621.421356]}, "p4": {"a": [368.430488, 397.504209], "b": [485.908344, 339.453485], "c": [520.628931, 415.02262]}, "p5": {"a": [755.417043, 414.887251], "b": [575.992697, 446.51686], "c": [809.874214, 364.415238]}, "p6": {"a": [678.019732, 411.410642], "b": [771.383412, 446.51686], "c": [553.959814, 429.262793]}, "p7": {"a": [518.020784, 320.99557], "c": [483.247594, 334.445243]}}, "clickPx": 0.5, "rects": [{"points": ["p0", "p1", "p2", "p3"], "width": 3, "height": 2, "orientation": "horizontal", "sigma": 0.002}], "vertical": [["p0", "p4"], ["p1", "p5"]], "measures": [{"name": "diagonal", "kind": "distance", "a": "p4", "b": "p6"}]}"#####,
    r#####"{"views": {"a": {"size": [1280, 960], "fovDeg": 73.955193, "tiltDeg": 67.010232, "k1": 0}, "b": {"size": [1280, 960], "fovDeg": 73.955193, "tiltDeg": 62.290389, "k1": 0}, "c": {"size": [1280, 960], "fovDeg": 73.955193, "tiltDeg": 74.206831, "k1": 0}}, "points": {"p0": {"a": [397.016752, 617.079472], "b": [499.759279, 497.556703], "c": [532.274889, 714.552493]}, "p1": {"a": [742.592927, 644.729691], "b": [583.522968, 640.85038], "c": [797.740341, 587.328708]}, "p2": {"a": [748.627805, 536.568542], "b": [769.744534, 591.610468], "c": [640, 534.640069]}, "p3": {"a": [470.938416, 518.940669], "b": [650.106416, 468.25153], "c": [380.192379, 621.421356]}, "p4": {"a": [368.430488, 397.504209], "b": [485.908344, 339.453485], "c": [520.628931, 415.02262]}, "p5": {"a": [755.417043, 414.887251], "b": [575.992697, 446.51686], "c": [809.874214, 364.415238]}, "p6": {"a": [678.019732, 411.410642], "b": [771.383412, 446.51686], "c": [553.959814, 429.262793]}, "p7": {"a": [518.020784, 320.99557], "c": [483.247594, 334.445243]}}, "clickPx": 0.5, "rects": [{"points": ["p0", "p1", "p2", "p3"], "width": 3, "height": 2, "orientation": "horizontal", "sigma": 0.002}], "vertical": [["p0", "p4"], ["p1", "p5"]], "measures": [{"name": "diagonal", "kind": "distance", "a": "p4", "b": "p6"}]}"#####,
    r#####"{"version":1,"site":"yard \"one\"","note":"n\u00e9","clickPx":1,
"views":{"b":{"frame":"b.jpg","size":[640,480],"video":"v.mp4","t":1.5,"utc":"2026-01-01T00:00:00Z","rangeM":10,"rangeSigma":0.5,"fovDeg":60,"fovSigmaDeg":2,"tiltDeg":80,"tiltSigmaDeg":1,"up":[[1,2],[3,4]],"horizon":[[0,1],[2,3]],"horizonSigmaDeg":0.3,"lens":"wide","lensSigma":0.1,"k1":"auto","extra":1},"a":{"size":null,"k1":{"value":0.1,"sigma":0.2}}},
"points":{"p":{"a":[1,2],"b":{"xy":[3,4],"normal":[1,0],"sigmaNormalPx":0.5},"sigmaPx":2,"snap":true},"q":{}},
"circles":{"c":{"rim":{"a":[[1,2],[3,4],[5,6]]},"diameter":2.5,"sigma":0.01,"orientation":"horizontal"}},
"level":{"g":["p","q"],"h":{"points":["p"],"sigma":0.1,"z":0,"zSigma":0.2},"i":{"points":["q"]}},
"vertical":[["p","q"],{"points":["p","q"],"sigma":0.1},{"points":["q","p"]}],
"bars":[{"name":"b","a":"p","b":"q","length":"container-20.length","sigma":0.1}],
"rects":[{"name":"r","points":["p","q","p","q"],"width":1,"height":"x","orientation":"vertical","sigma":0.1}],
"coplanar":[{"name":"k","points":["p","q"],"sigma":0.1}],
"rightAngles":[["p","q","p"]],"rightAngles3d":[["q","p","q"]],"angleSigmaDeg":0.5,
"planes":[{"name":"pl","through":"p","along":["p","q"],"points":["p"],"sigma":0.1}],
"parallel":[{"a":["p","q"],"b":["q","p"]}],"equal":[{"name":"e","a":["p","q"],"b":["q","p"],"sigma":1e-7}],
"control":[{"point":"p","xy":[1,2],"datum":"gps","lngLat":[-97.62,30.22],"z":1,"sigma":2,"zSigma":3,"source":"s"}],
"reject":false,"snap":true,
"shadows":[{"top":"p","tip":"q","view":"a","sigmaDeg":1,"group":"g"}],
"curves":[{"name":"c","kind":"arc","points":["p","q"],"plane":["p","q","p"],"sigma":0.1}],
"bays":[{"name":"y","points":["p","q"],"indices":[0,1],"pitch":2.5,"sigma":0.1}],
"cylinders":{"y":{"limbs":{"a":[[[0,1],[2,3]],[[4,5],[6,7]]]},"diameter":"pipe.diameter","sigma":0.1,"axis_point":"p"}},
"datums":{"gps":3,"rtk":0.02},"geoOrigin":[-97.6,30.2],"origin":"p","datum":"gps","xAxis":"q",
"measures":[{"name":"m","kind":"distance","a":"p","b":"q","c":"p","truth":2},{"kind":"height","a":"p","b":"q"},{"kind":"area","a":"p","c":"q"},{"kind":"angle","a":"p","b":"q","c":"r"}],
"robust":"huber",
"state":{"solves":3,"cameras":{"a":{"f":800,"cx":320,"cy":240,"r":[1,0,0,0,1,0,0,0,1],"t":[0,0,5]}},"positions":{"p":[1,2,3]},"radii":{"c":1.25},"circleAzimuths":{"c":-0.0},"reprojSigmaPx":{"p":{"a":[0.5,0.25]}},"measures":{"m":{"value":2,"errorM":0.1,"history":[[1,2,3]]}},"geo":{"k":[1,-2,3.5,null]},"journal":["solved"]},
"unknownKey":1}"#####,
    r#####"{}"#####,
    r#####"{"circleAzimuths":1,"state":{"solves":0},"views":{},"level":{},"bars":[],"datums":{}}"#####,
    r#####"{"state":{"solves":18446744073709551615,"geo":null,"circleAzimuths":{},"reprojSigmaPx":{}},"version":4294967295}"#####,
];
const BAD: &[&str] = &[
    r#####"[]"#####,
    r#####"{"version":-1}"#####,
    r#####"{"version":4294967296}"#####,
    r#####"{"version":1.0}"#####,
    r#####"{"views":[]}"#####,
    r#####"{"views":{"a":1}}"#####,
    r#####"{"views":{"a":{"size":[1]}}}"#####,
    r#####"{"views":{"a":{"fovDeg":"x"}}}"#####,
    r#####"{"views":{"a":{"up":[[1,2]]}}}"#####,
    r#####"{"views":{"a":{"horizon":[[1,2],[3]]}}}"#####,
    r#####"{"points":{"p":1}}"#####,
    r#####"{"circles":{"c":{}}}"#####,
    r#####"{"circles":{"c":{"rim":{"a":[[1,"x"]]}}}}"#####,
    r#####"{"level":{"g":1}}"#####,
    r#####"{"level":{"g":[1]}}"#####,
    r#####"{"level":{"g":{}}}"#####,
    r#####"{"level":{"g":{"points":["a"],"z":"x"}}}"#####,
    r#####"{"vertical":[["a"]]}"#####,
    r#####"{"vertical":["a"]}"#####,
    r#####"{"vertical":[{"sigma":1}]}"#####,
    r#####"{"bars":[{"a":"p","b":"q"}]}"#####,
    r#####"{"bars":[{"b":"q","length":1}]}"#####,
    r#####"{"rects":[{"points":["a"],"width":1,"height":1}]}"#####,
    r#####"{"rightAngles":[["a","b"]]}"#####,
    r#####"{"control":[{"point":"p"}]}"#####,
    r#####"{"shadows":[{"top":"a","tip":"b"}]}"#####,
    r#####"{"curves":[{"points":[]}]}"#####,
    r#####"{"cylinders":{"y":{"limbs":{},"axisPoint":"a","axis_point":"b"}}}"#####,
    r#####"{"cylinders":{"y":{"limbs":{"a":[[[0,1],[2,3]]]}}}}"#####,
    r#####"{"datums":{"g":"x"}}"#####,
    r#####"{"measures":[{"kind":1,"a":"x"}]}"#####,
    r#####"{"reject":1}"#####,
    r#####"{"note":5}"#####,
    r#####"{"state":1}"#####,
    r#####"{"state":{}}"#####,
    r#####"{"state":{"solves":-1}}"#####,
    r#####"{"state":{"solves":"3"}}"#####,
    r#####"{"state":{"solves":1,"cameras":{"a":{"cx":1}}}}"#####,
    r#####"{"state":{"solves":1,"positions":{"p":[1,2]}}}"#####,
    r#####"{"state":{"solves":1,"measures":{"m":{"value":1}}}}"#####,
    r#####"{"state":{"solves":1,"journal":[null]}}"#####,
    r#####"{"state":{"solves":1,"reprojSigmaPx":{"p":{"a":[1]}}}}"#####,
    r#####"{"version":1,}"#####,
    r#####"{"clickPx":1e999}"#####,
    r#####""#####,
];
const POINTS: &[&str] = &[
    r#####"{"points":[]}"#####,
    r#####"{"reject":true,"clickPx":2,"mapSigmaM":0.5,"frame":"a.jpg","size":[1280,720],"fovDeg":70,"fovSigmaDeg":5,"horizon":[[0,1],[2,3],[4],"x"],"horizonSigmaDeg":0.7,"lens":"none","note":"hi","datums":{"gps":{"sigmaM":3},"rtk":{"sigmaM":0.02}},"points":[{"name":"a","image":[1,2],"lngLat":[-97.6,30.2],"sigma":2,"z":1,"datum":"rtk","ref":"R1"},{"ref":"R2","image":[3,4],"lngLat":[-97.7,30.3]},{"image":[5,6]},{"name":"a","image":[7,8],"lngLat":[1]}],"knowns":[{"name":"w","a":[1,1],"b":[2,2],"length":3,"sigma":0.1,"z":1.5},{"base":[3,3],"top":[4,4],"height":"2.5m"},{"a":[1,1],"b":[2,2]},{"name":"skip","a":[1,1]},{"name":"w","a":[9,9],"b":[8,8],"length":[1]}]}"#####,
    r#####"{"lens":{"k1":0.1,"sigma":0.02},"fovDeg":40,"points":[{"image":[1,2]}]}"#####,
    r#####"{"lens":{},"points":[{"image":[1,2],"lngLat":[1,2]}],"frame":1,"size":"x","horizon":1}"#####,
    r#####"{"lens":"other","points":[]}"#####,
    r#####"{}"#####,
    r#####"{"points":1}"#####,
    r#####"{"points":[{}]}"#####,
    r#####"{"points":[{"image":[1,2]},{"image":[1]}]}"#####,
    r#####"{"datums":{"gps":{}},"points":[]}"#####,
    r#####"{"datums":{"gps":1},"points":[]}"#####,
];
const EXTRA: &str = r#####"{"objects":{"mine":{"dims":{"length":9,"gap":0.5,"b":1,"a":2},"height":3,"sigma":{"gap":0.1,"height":"x"}},"pipe":{"diameter":1,"sigma":0.25,"basis":"typical","source":"u"},"container-20":{"length":1}}}"#####;
const BAD_PRIORS: &[&str] = &[
    r#####"{"objects":1}"#####,
    r#####"{"objects":{"x":{"length":"a"}}}"#####,
    r#####"{"objects":{"x":{"dims":{"a":null}}}}"#####,
    r#####"["#####,
    r#####"{"objects":{"x":{"category":1}}}"#####,
];
const VALUES: &[&str] = &[
    r#####""2.5""#####,
    r#####"" 36in ""#####,
    r#####""1200mm""#####,
    r#####""  7 CM""#####,
    r#####""3 ft""#####,
    r#####""+4""#####,
    r#####"".5""#####,
    r#####""5.""#####,
    r#####""1e3mm""#####,
    r#####""inf""#####,
    r#####""-inf""#####,
    r#####""nan""#####,
    r#####""infinity""#####,
    r#####""1e999""#####,
    r#####""infm""#####,
    r#####""nanmm""#####,
    r#####""2m""#####,
    r#####""2 m ""#####,
    r#####""\u00a02.5\u00a0""#####,
    r#####""\u20033 \u3000m""#####,
    r#####""1_0""#####,
    r#####""0x10""#####,
    r#####""- 1""#####,
    r#####""m""#####,
    r#####""""#####,
    r#####""abc""#####,
    r#####""unit:container-20.length""#####,
    r#####""container-20.width""#####,
    r#####""container-20.nothing""#####,
    r#####""nope.length""#####,
    r#####""unit:abc""#####,
    r#####""mine.gap""#####,
    r#####""mine.height""#####,
    r#####""mine.a""#####,
    r#####""mine.length""#####,
    r#####""mine.diameter""#####,
    r#####""pipe.diameter""#####,
    r#####""container-20.length""#####,
    r#####""a.b.c""#####,
    r#####""unit:2.5""#####,
    r#####"2"#####,
    r#####"-3"#####,
    r#####"2.5"#####,
    r#####"null"#####,
    r#####"true"#####,
    r#####"[1]"#####,
    r#####"{}"#####,
];

fn digest(name: &str, lines: &[String]) {
    let mut h = 14695981039346656037u64;
    for b in lines.join("\n").bytes() {
        h = (h ^ b as u64).wrapping_mul(1099511628211);
    }
    if std::env::args().any(|a| a == "show") {
        lines.iter().for_each(|l| println!("  {l}"));
    }
    println!("{name} {h}");
}

fn main() {
    let scenes: Vec<String> = GOOD
        .iter()
        .map(|s| to_string(&from_str::<Scene>(s).unwrap()).unwrap())
        .collect();
    digest("SCENES", &scenes);
    let refused: Vec<String> = BAD
        .iter()
        .map(|s| match from_str::<Scene>(s) {
            Ok(x) => format!("ok {}", to_string(&x).unwrap()),
            Err(e) => e.to_string(),
        })
        .collect();
    digest("REFUSED", &refused);
    let mut queries = vec![];
    for s in GOOD {
        let sc: Scene = from_str(s).unwrap();
        queries.push(format!("click {:?}", sc.click()));
        for p in sc.points.keys() {
            for v in sc.views.keys() {
                queries.push(format!("{p} {v} {:?}", sc.point_pixel(p, v)));
            }
        }
        for n in ["p", "p0", "c", "y", "c.center", "y.center", "nope", ".center"] {
            queries.push(format!("{n} {}", sc.has_ref(n)));
        }
        for m in &sc.measures {
            queries.push(m.label());
        }
        for (n, v) in &sc.views {
            queries.push(format!("{n} {:?}", v.firm_fov()));
        }
        for v in &sc.vertical {
            let (a, b, s) = v.pair();
            queries.push(format!("{a} {b} {s:?}"));
        }
        for (n, l) in &sc.level {
            queries.push(format!("{n} {}", l.points().join(",")));
        }
    }
    digest("QUERIES", &queries);
    let points: Vec<String> = POINTS
        .iter()
        .map(|s| {
            let v: Value = from_str(s).unwrap();
            let head = format!("{} ", sight::points::is_points_file(&v));
            head + &match sight::points::to_scene(&v) {
                Ok(sc) => to_string(&sc).unwrap(),
                Err(e) => e.to_string(),
            }
        })
        .collect();
    digest("POINTS", &points);
    let mut priors = Priors::load(&[]).unwrap();
    digest("BUILTIN", &[to_string(&priors).unwrap()]);
    priors.objects.extend(Priors::from_json(EXTRA).unwrap().objects);
    let mut known: Vec<String> = VALUES
        .iter()
        .map(|s| match priors.length(&from_str::<Value>(s).unwrap()) {
            Ok(k) => format!("{:?} {:?} {}", k.meters, k.sigma, k.source),
            Err(e) => e.to_string(),
        })
        .collect();
    for (id, o) in &priors.objects {
        let dims: Vec<String> =
            o.all_dims().iter().map(|(k, v)| format!("{k}={v:?}:{:?}", o.sigma_for(k))).collect();
        known.push(format!("{id} {}", dims.join(" ")));
    }
    for s in BAD_PRIORS {
        known.push(match Priors::from_json(s) {
            Ok(p) => format!("ok {}", to_string(&p).unwrap()),
            Err(e) => e.to_string(),
        });
    }
    let missing = Priors::load(&["/nonexistent/p.json".to_string()]).unwrap_err().to_string();
    known.push(missing);
    known.push(format!("{}", to_string(&Priors::from_json("\u{feff}{}").unwrap()).unwrap()));
    digest("PRIORS", &known);
}
