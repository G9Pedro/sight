use sight::json::json;

fn write(name: &str, v: &sight::json::Value) -> String {
    let p = std::env::temp_dir().join(format!("sight-load-{}-{name}.json", std::process::id()));
    std::fs::write(&p, v.to_string()).unwrap();
    p.to_string_lossy().into_owned()
}

fn bundle() -> sight::json::Value {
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
fn applying_edge_pair_preserves_tangential_picks_and_other_views() {
    use sight::{cli, image, snap};
    let path = std::env::temp_dir().join(format!("sight-fit-{}.png", std::process::id()));
    let mut img = image::Img::new(160, 200, [35; 3]);
    for y in 0..200 {
        for x in 60..84 {
            img.set(x, y, [220; 3]);
        }
    }
    image::save_png(&img, path.to_str().unwrap()).unwrap();
    let scene = write(
        "edge",
        &json!({
            "views": { "a": { "frame": path }, "b": { "size": [160, 200] } },
            "points": {
                "left": { "a": [60, 99], "b": [30, 50], "sigmaPx": 2.0, "snap": true },
                "right": { "a": [83, 100], "b": [41, 50] }
            }
        }),
    );
    let args = ["edge-pair", &scene, "a", "left", "right", "--along", "120", "--apply", "--no-solve"];
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_sight")).args(args).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: sight::json::Value = sight::json::from_slice(&output.stdout).unwrap();
    assert!((report["separationPx"].as_f64().unwrap() - 24.0).abs() < 0.05);
    let sc = cli::load(&scene).unwrap();
    let left = sc.point_pixel("left", "a").unwrap();
    assert!((left[0] - 59.5).abs() < 0.05 && (left[1] - 99.0).abs() < 0.05);
    assert!((sc.point_pixel("right", "a").unwrap()[1] - 100.0).abs() < 0.05);
    assert_eq!(sc.point_pixel("left", "b"), Some([30.0, 50.0]));
    assert_eq!(sc.points["left"]["sigmaPx"], 2.0);
    assert_eq!(sc.points["left"]["snap"], true);
    assert!(sc.points["left"]["a"]["sigmaNormalPx"].as_f64().unwrap() < 0.1);
    assert_eq!(snap::auto(&sc, &scene).1, None);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(scene).unwrap();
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
