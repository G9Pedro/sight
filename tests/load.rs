use serde_json::json;

fn write(name: &str, v: &serde_json::Value) -> String {
    let p = std::env::temp_dir().join(format!("sight-load-{}-{name}.json", std::process::id()));
    std::fs::write(&p, v.to_string()).unwrap();
    p.to_string_lossy().into_owned()
}

fn bundle() -> serde_json::Value {
    json!({
        "views": { "a": { "size": [640, 480] }, "b": { "size": [640, 480] } },
        "points": { "p0": { "a": [100, 100], "b": [120, 110] }, "p1": { "a": [300, 200], "b": [320, 190] } },
        "bars": [{ "a": "p0", "b": "p1", "length": 1.0 }]
    })
}

#[test]
fn plain_bundle_keeps_its_views() {
    let sc = sight::cli::load(&write("plain", &bundle())).unwrap();
    assert_eq!(sc.views.len(), 2);
    assert_eq!(sc.points.len(), 2);
}

#[test]
fn wrapped_bundle_matches_plain() {
    let plain = sight::cli::load(&write("p2", &bundle())).unwrap();
    let wrapped = sight::cli::load(&write("w", &json!({ "bundle": bundle() }))).unwrap();
    assert_eq!(plain.views.len(), wrapped.views.len());
    assert_eq!(plain.points.len(), wrapped.points.len());
}

#[test]
fn points_file_with_repeated_names_keeps_every_point() {
    let pf = json!({ "points": { "size": [640, 480], "points": [
        { "name": "corner", "image": [100, 100], "lngLat": [-97.62, 30.22] },
        { "name": "corner", "image": [300, 200], "lngLat": [-97.619, 30.221] }
    ] } });
    let sc = sight::cli::load(&write("pf", &pf)).unwrap();
    assert_eq!(sc.points.len(), 2);
    assert_eq!(sc.control.len(), 2);
}
