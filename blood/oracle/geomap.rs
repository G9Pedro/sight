//! Prints what `src/geomap_tests.blood` asserts: digests of every file `map` and `model` write.
const CAMPUS: &str = r##"{"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"name": "Tower A", "building": "yes", "height": 18.5}, "geometry": {"type": "Polygon", "coordinates": [[[-122.4194, 37.7749], [-122.41928, 37.7749], [-122.41928, 37.775], [-122.4194, 37.775], [-122.4194, 37.7749]]]}}, {"type": "Feature", "id": "annex", "properties": {"height": "12.5 m", "min_height": 1.5}, "geometry": {"type": "MultiPolygon", "coordinates": [[[[-122.4192, 37.7749], [-122.4192, 37.77497], [-122.4191, 37.77497], [-122.4191, 37.77493], [-122.41915, 37.77493], [-122.41915, 37.7749]]], [[[-122.419, 37.7749], [-122.41895, 37.7749], [-122.41895, 37.77494]]]]}}, {"type": "Feature", "properties": {"building:levels": "4", "kind": "parcel", "id": "lot"}, "geometry": {"type": "Polygon", "coordinates": [[[-122.4195, 37.7748], [-122.4189, 37.7748], [-122.4189, 37.7751], [-122.4195, 37.7751]]]}}, {"type": "Feature", "properties": {"thickness": 0.4, "height": 2.2}, "geometry": {"type": "LineString", "coordinates": [[-122.4195, 37.77478], [-122.4189, 37.77478], [-122.4189, 37.77512]]}}, {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [1, 2]}}]}"##;
const FLAT: &str = r##"{"name": "Flat", "walls": [{"a": [0, 0], "b": [8, 0], "heightM": 3.0, "thicknessM": 0.2, "openings": [{"kind": "window", "offsetM": 4.5, "widthM": 1.8, "sillM": 0.9, "heightM": 1.3}, {"kind": "door", "offsetM": 1.2, "widthM": 0.9, "sillM": 0.0, "heightM": 2.1}, {"widthM": 1}]}, {"a": [8, 0], "b": [8, 6]}, {"id": "north", "a": [8, 6], "b": [0, 6], "heightM": 3.0}, {"a": [0, 6], "b": [0, 0], "thicknessM": 0.01}, {"a": [1], "b": [2, 2]}], "rooms": [{"polygon": [[0, 0], [0, 6], [3, 6], [3, 3], [8, 3], [8, 0]], "name": "Hall ß", "sigmaM": 0.012345678}, {"kind": "building", "polygon": [[9, 0], [12, 0], [12, 2], [9, 2], [9, 0]], "height": 4.25, "baseZ": 0.5}, {"polygon": [[0, 0], [1, 1]]}], "columns": [{"center": [4, 3], "radiusM": 0.25, "heightM": 3.0}, {"center": [5.5, 4.25]}, {"center": [1]}], "defaultHeightM": 2.75, "origin": {"latDeg": 48.8584, "lonDeg": 2.2945, "altM": 33.0}}"##;
const LOCAL: &str = r##"{"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 7.5], [4, 7.5], [4, 3], [0, 3], [0, 0]]]}"##;
const RESULT: &str = r##"{"frame": "local", "scene": {"toUpright": {"rotation": [1, 0, 0, 0, 0, 1, 0, -1, 0], "translation": [0.25, 1.5, -0.75]}}, "geometry": {"path": "dense.ply"}}"##;
const CAD: &str = r##"{"primitives": [{"id": "b1", "type": "box", "center": [1, 2, 1.5], "size": [2, 1.5, 3], "axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "sigma": {"size": [0.02, 0.03, 0.04]}}, {"id": "c1", "type": "cylinder", "base": [4, 1, 0], "top": [4, 1, 2.5], "radius": 0.4, "height": 2.0}, {"id": "w1", "type": "plane", "normal": [0, 1, 0], "outline3d": {"outer": [[0, 5, 0], [6, 5, 0], [6, 5, 2.5], [0, 5, 2.5]]}}, {"id": "r1", "type": "plane", "normal": [0, 0, 1], "sigma": {"offset": 0.011}, "outline3d": {"outer": [[5, 0, 2.8], [8, 0, 2.8], [8, 3, 2.8], [5, 3, 2.8]]}}, {"id": "skip", "type": "plane", "partOf": "b1", "normal": [0, 0, 1]}, {"id": "s", "type": "sphere"}]}"##;
const CLOUD: &str = r##"ply
format ascii 1.0
element vertex 60
property float x
property float y
property float z
end_header
0.0 0.0 0.0
0.5 0.0 0.0
1.0 0.0 0.0
1.5 0.0 0.0
2.0 0.0 0.0
2.5 0.0 0.0
3.0 0.0 0.0
3.5 0.0 0.0
4.0 0.0 0.0
4.5 0.0 0.0
0.0 0.5 0.0
0.5 0.5 0.0
1.0 0.5 0.0
1.5 0.5 0.0
2.0 0.5 0.0
2.5 0.5 0.0
3.0 0.5 0.0
3.5 0.5 0.0
4.0 0.5 0.0
4.5 0.5 0.0
0.0 1.0 2.5
0.5 1.0 1.0
1.0 1.0 1.25
1.5 1.0 1.5
2.0 1.0 1.75
2.5 1.0 2.0
3.0 1.0 2.25
3.5 1.0 2.5
4.0 1.0 1.0
4.5 1.0 1.25
0.0 1.5 1.5
0.5 1.5 1.75
1.0 1.5 2.0
1.5 1.5 2.25
2.0 1.5 2.5
2.5 1.5 1.0
3.0 1.5 1.25
3.5 1.5 1.5
4.0 1.5 1.75
4.5 1.5 2.0
0.0 2.0 2.25
0.5 2.0 2.5
1.0 2.0 1.0
1.5 2.0 1.25
2.0 2.0 1.5
2.5 2.0 1.75
3.0 2.0 2.0
3.5 2.0 2.25
4.0 2.0 2.5
4.5 2.0 1.0
0.0 2.5 1.25
0.5 2.5 1.5
1.0 2.5 1.75
1.5 2.5 2.0
2.0 2.5 2.25
2.5 2.5 2.5
3.0 2.5 1.0
3.5 2.5 1.25
4.0 2.5 1.5
4.5 2.5 1.75
"##;

use sight::geomap::{run_map, run_model, GeoOrigin};
use sight::json::{IndexMap, Value};
use std::path::Path;

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(14695981039346656037u64, |h, &c| (h ^ c as u64).wrapping_mul(1099511628211))
}

fn flags(pairs: &[(&str, &str)]) -> IndexMap<String, Option<String>> {
    pairs.iter().map(|(k, v)| (k.to_string(), Some(v.to_string()))).collect()
}

fn summary(v: &Value) -> String {
    let mut o = v.as_object().unwrap().clone();
    for k in ["seconds", "outputs", "exports", "importGuide"] {
        o.shift_remove(k);
    }
    sight::json::to_string(&Value::Object(o)).unwrap()
}

fn files(dir: &str) {
    let mut names: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name()).collect();
    names.sort();
    for n in names {
        let b = std::fs::read(Path::new(dir).join(&n)).unwrap();
        println!("{dir} {} {} {}", n.to_string_lossy(), b.len(), fnv(&b));
    }
}

fn model(name: &str, src: &str) {
    let out = format!("{name}-model");
    let r = run_model(&["model".into(), src.into()], &flags(&[("out", &out)])).unwrap();
    println!("{name} model {}", summary(&r));
    files(&out);
}

fn draw(name: &str, src: &str) {
    let out = format!("{name}-draw");
    let r = run_map(&["map".into(), "draw".into(), src.into()], &flags(&[("out", &out)])).unwrap();
    println!("{name} draw {}", summary(&r));
    files(&out);
    let r = run_map(&["map".into(), "inspect".into(), src.into()], &flags(&[])).unwrap();
    println!("{name} inspect {}", summary(&r));
}

fn main() {
    let dir = std::env::temp_dir().join("sight-oracle-geomap");
    let _ = std::fs::remove_dir_all(&dir);
    for d in ["run", "mass"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    std::env::set_current_dir(&dir).unwrap();
    for (p, t) in [
        ("campus.geojson", CAMPUS),
        ("flat.json", FLAT),
        ("local.geojson", LOCAL),
        ("run/result.json", RESULT),
        ("run/cad.json", CAD),
        ("run/dense.ply", CLOUD),
        ("mass/dense.ply", CLOUD),
    ] {
        std::fs::write(p, t).unwrap();
    }
    for (name, src) in [
        ("campus", "campus.geojson"),
        ("flat", "flat.json"),
        ("local", "local.geojson"),
        ("run", "run"),
        ("mass", "mass/dense.ply"),
    ] {
        draw(name, src);
        model(name, src);
    }
    for (name, map) in [("near", "campus.geojson"), ("far", "local.geojson")] {
        let out = format!("{name}-align");
        let r = run_map(
            &["map".into(), "align".into(), "run".into()],
            &flags(&[("footprints", map), ("out", &out)]),
        )
        .unwrap();
        println!("{name} align {}", summary(&r));
        files(&out);
    }
    let origin = GeoOrigin { lat_deg: 37.7749, lon_deg: -122.4194, alt_m: 10.0 };
    let enu = origin.to_enu(-122.4184, 37.7759);
    let back = origin.to_lon_lat(enu[0], enu[1]);
    println!("enu {:?} {:?}", enu, back);
    std::fs::write("bad.json", "{\"type\":\"Nope\"}").unwrap();
    std::fs::write("broken.json", "{").unwrap();
    std::fs::write("empty.json", "{\"walls\":[]}").unwrap();
    for (pos, f) in [
        (vec!["map"], vec![]),
        (vec!["map", "draw", "gone.json"], vec![]),
        (vec!["map", "inspect", "bad.json"], vec![]),
        (vec!["map", "inspect", "broken.json"], vec![]),
        (vec!["map", "align", "run"], vec![]),
        (vec!["map", "paint", "flat.json"], vec![]),
    ] {
        let pos: Vec<String> = pos.iter().map(|s| s.to_string()).collect();
        println!("error {}", run_map(&pos, &flags(&f)).unwrap_err());
    }
    for (pos, f) in [
        (vec!["model"], vec![]),
        (vec!["model", "empty.json"], vec![("out", "e")]),
        (vec!["model", "flat.json"], vec![("out", "e"), ("formats", " OBJ, ,ply")]),
    ] {
        let pos: Vec<String> = pos.iter().map(|s| s.to_string()).collect();
        println!("error {}", run_model(&pos, &flags(&f)).unwrap_err());
    }
}
