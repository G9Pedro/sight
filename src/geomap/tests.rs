use super::*;

#[test]
fn wgs84_enu_roundtrip_is_sub_millimeter() {
    let origin = GeoOrigin { lat_deg: 37.7749, lon_deg: -122.4194, alt_m: 10.0 };
    let enu = origin.to_enu(-122.4184, 37.7759);
    assert!(enu[0] > 80.0 && enu[0] < 95.0);
    assert!(enu[1] > 105.0 && enu[1] < 115.0);
    let back = origin.to_lon_lat(enu[0], enu[1]);
    assert!((back[0] - (-122.4184)).abs() < 1e-8);
    assert!((back[1] - 37.7759).abs() < 1e-8);
}

#[test]
fn geojson_and_floorplan_build_all_3d_formats_and_blueprints() {
    let dir = std::env::temp_dir().join(format!("sight-geomap-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. GeoJSON WGS84 OSM-style building footprint -> all 6 3D/CAD/GIS formats
    let geo_p = dir.join("campus.geojson");
    std::fs::write(
        &geo_p,
        crate::json::to_string_pretty(&json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": { "name": "Tower A", "building": "yes", "height": 18.5 },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-122.41940, 37.77490],
                        [-122.41928, 37.77490],
                        [-122.41928, 37.77500],
                        [-122.41940, 37.77500],
                        [-122.41940, 37.77490]
                    ]]
                }
            }]
        }))
        .unwrap(),
    )
    .unwrap();

    let out_m = dir.join("export");
    let mut flags = IndexMap::new();
    flags.insert("out".into(), Some(out_m.to_string_lossy().into()));
    let res = run_model(&["model".into(), geo_p.to_string_lossy().into()], &flags).unwrap();
    assert_eq!(res["ok"], true);
    assert!(res["triangles"].as_u64().unwrap() >= 12);
    for f in [
        "model.glb",
        "model.obj",
        "model.mtl",
        "model.stl",
        "model.usda",
        "model.dxf",
        "model.geojson",
        "floorplan.svg",
        "elevations.svg",
    ] {
        assert!(out_m.join(f).is_file(), "missing exported file {f}");
    }

    // 2. Floor plan JSON with walls + door & window openings -> watertight 3D mesh
    let fp_p = dir.join("apartment.json");
    std::fs::write(
        &fp_p,
        crate::json::to_string_pretty(&json!({
            "name": "Studio",
            "walls": [
                { "a": [0, 0], "b": [8, 0], "heightM": 3.0, "thicknessM": 0.2, "openings": [
                    { "kind": "door", "offsetM": 1.2, "widthM": 0.9, "sillM": 0.0, "heightM": 2.1 },
                    { "kind": "window", "offsetM": 4.5, "widthM": 1.8, "sillM": 0.9, "heightM": 1.3 }
                ]},
                { "a": [8, 0], "b": [8, 6], "heightM": 3.0 },
                { "a": [8, 6], "b": [0, 6], "heightM": 3.0 },
                { "a": [0, 6], "b": [0, 0], "heightM": 3.0 }
            ],
            "columns": [{ "center": [4, 3], "radiusM": 0.25, "heightM": 3.0 }]
        }))
        .unwrap(),
    )
    .unwrap();
    let out_fp = dir.join("fp-export");
    let mut flags2 = IndexMap::new();
    flags2.insert("out".into(), Some(out_fp.to_string_lossy().into()));
    let res2 = run_model(&["model".into(), fp_p.to_string_lossy().into()], &flags2).unwrap();
    assert_eq!(res2["ok"], true);
    assert!(res2["triangles"].as_u64().unwrap() > 80);

    let _ = std::fs::remove_dir_all(&dir);
}
