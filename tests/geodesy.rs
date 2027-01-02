//! Every ENU path against stored PROJ 9.4.0 output (`cart` + `topocentric`, WGS84).

use sight::auto_types::*;
use sight::fusion::{footprint_frame, fuse_multimodal};
use sight::geom::geodesy::{from_ecef, mean_lng_lat, to_ecef, EnuFrame};
use sight::geom::{add, dist2, norm, sub, Camera, V2, V3};
use sight::geomap::{load_plan_or_geojson, load_plan_with, Crs, GeoInput, GeoOrigin};
use sight::json::{json, IndexMap, Value};
use sight::priors::Priors;
use sight::problem::geo::{curvature_warning, SceneFrame};
use sight::problem::Compiled;
use sight::scene::{LevelSpec, Scene};
use std::path::PathBuf;

const MM: f64 = 1e-3;
const ORIGIN: V3 = [-119.44, 39.54, 1500.0];

/// (origin, geodetic point, PROJ east-north-up). Most points are 10 km out.
const REFERENCE: &[(V3, V3, V3)] = &[
    (ORIGIN, [-119.44, 39.6300471431, 1500.0], [0.0, 9999.9876494, -7.8581079]),
    (ORIGIN, [-119.357688099, 39.6036439608, 1500.0], [7071.0591332, 7071.0590972, -7.8424384]),
    (ORIGIN, [-119.3236998381, 39.5399418193, 1500.0], [9999.9877456, 0.0000016, -7.8267855]),
    (ORIGIN, [-119.479728804, 39.4553752956, 1500.0], [-3420.1972241, -9396.9146039, -7.8545180]),
    (ORIGIN, [-119.5407840467, 39.5849800693, 1500.0], [-8660.2434162, 4999.9938445, -7.8346060]),
    (ORIGIN, [-119.3509827963, 39.4820839734, 1850.0], [7660.8547253, -6428.2217635, 342.1597997]),
    (ORIGIN, [-119.5492381422, 39.5091504007, 1100.0], [-9396.3263077, -3419.9822153, -407.8299777]),
    (
        [-97.157, 25.997, -20.0],
        [-97.1070268438, 26.0751607653, -20.0],
        [4999.9938383, 8660.2433084, -7.8662095],
    ),
    (
        [-97.157, 25.997, -20.0],
        [-97.1467538951, 25.971553805, 80.0],
        [1026.0763928, -2819.1219567, 99.2915147],
    ),
    (
        [179.97, -33.9, 1500.0],
        [-179.9235707044, -33.8843025309, 1500.0],
        [9848.0654597, 1736.4796382, -7.8303616],
    ),
    ([15.6, 78.2, 1500.0], [15.9805362601, 78.2445213899, 1500.0], [8660.2434651, 4999.9938960, -7.8127934]),
];

/// ([lng, lat, z above ORIGIN], PROJ east-north-up) for a cluster 10 km northeast.
const CLUSTER: &[(V3, V3)] = &[
    ([-119.35838765228, 39.60328463633, 0.0], [7010.9998133, 7031.1002769, -7.7319617]),
    ([-119.35687195351, 39.60319480521, 0.0], [7141.2167438, 7021.2434228, -7.8653138]),
    ([-119.35675536129, 39.60404820083, 0.0], [7151.1449582, 7116.0249004, -7.9817147]),
    ([-119.35827106007, 39.6041829475, 0.0], [7020.9250766, 7130.8695995, -7.8538918]),
    ([-119.357688099, 39.6036439608, 0.0], [7071.0591332, 7071.0590972, -7.8424384]),
    ([-119.35803787564, 39.60355412968, 25.0], [7041.0480081, 7061.0833945, 17.2018184]),
    ([-119.35722173015, 39.60382362303, 35.0], [7111.1434189, 7091.0868938, 27.0908226]),
    ([-119.35757150679, 39.60332955189, 15.0], [7081.1237065, 7036.1687709, 7.1851100]),
    ([-119.35792128343, 39.60391345415, 40.0], [7051.0441005, 7101.0135128, 32.1463747]),
];

/// A building outline 10 km northeast of ORIGIN at its height.
const OUTLINE: &[(V2, V2)] = &[
    ([-119.3576066357, 39.60362589368], [7078.0591272, 7069.0590911]),
    ([-119.35754843242, 39.60362585239], [7083.0591211, 7069.0590848]),
    ([-119.35753675977, 39.60365285818], [7084.0591159, 7072.0590799]),
    ([-119.35757166043, 39.60367089233], [7081.0591170, 7074.0590815]),
    ([-119.35760660373, 39.60365290773], [7078.0591235, 7072.0590874]),
];

fn gap(a: V3, b: V3) -> f64 {
    norm(&sub(&a, &b))
}

fn plan(v: V3) -> V2 {
    [v[0], v[1]]
}

/// Distance between two geodetic positions, measured in ECEF.
fn geo_gap(a: V3, b: V3) -> f64 {
    gap(to_ecef(a), to_ecef(b))
}

struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("sight-geodesy-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn write(&self, name: &str, v: &Value) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, v.to_string()).unwrap();
        path
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn frame_matches_proj_in_both_directions() {
    for &(o, g, want) in REFERENCE {
        let f = EnuFrame::new(o);
        assert!(gap(f.to_enu(g), want) < 1e-5, "{g:?}: {:?}", f.to_enu(g));
        assert!(geo_gap(f.to_geo(want), g) < 1e-5, "{g:?}");
        assert!(geo_gap(f.to_geo_at_height(want[0], want[1], g[2]), g) < 1e-5, "{g:?}");
    }
    // Constant height 10 km out lies 7.86 m below the tangent plane.
    let drop = -EnuFrame::new(ORIGIN).to_enu(REFERENCE[0].1)[2];
    assert!((drop - 7.8581079).abs() < 1e-5);
}

#[test]
fn inverse_holds_at_the_poles_and_far_from_the_origin() {
    for g in [[0.0, 90.0, 100.0], [30.0, -90.0, 2800.0], [-70.0, 0.0, -400.0], [10.0, 45.0, 400_000.0]] {
        assert!(geo_gap(from_ecef(to_ecef(g)), g) < 1e-6, "{g:?}");
    }
    let f = EnuFrame::new(ORIGIN);
    let g = f.to_geo_at_height(900_000.0, -600_000.0, 200.0);
    let back = f.to_enu(g);
    assert!(dist2(&plan(back), &[900_000.0, -600_000.0]) < 1e-5);
    assert!(f.to_geo_at_height(9e6, 0.0, 0.0)[0].is_nan());
    let m = mean_lng_lat(&[[179.9, 10.0], [-179.9, 12.0]]).unwrap();
    assert!((m[0].abs() - 180.0).abs() < 1e-9 && (m[1] - 11.0).abs() < 1e-12);
}

fn scene(v: Value) -> Scene {
    sight::json::from_value(v).unwrap()
}

fn sizes() -> IndexMap<String, V2> {
    ["a", "b", "c"].into_iter().map(|k| (k.to_string(), [3840.0, 2160.0])).collect()
}

fn compile(sc: &Scene) -> sight::error::Result<Compiled> {
    Compiled::new(sc, &sizes(), &Priors::load(&[]).unwrap())
}

fn camera(offset: V3) -> Camera {
    let target = CLUSTER[4].1;
    let f = 1920.0 / 25f64.to_radians().tan();
    Camera::look_at(add(&target, &offset, 1.0), target, f, 1920.0, 1080.0)
}

fn cluster_scene(origin: Value) -> Scene {
    let cams = [
        ("a", camera([-120., -160., 140.])),
        ("b", camera([150., -130., 120.])),
        ("c", camera([60., 170., 160.])),
    ];
    let views: IndexMap<String, Value> = cams
        .iter()
        .map(|(k, _)| (k.to_string(), json!({"size": [3840, 2160], "fovDeg": 50, "fovSigmaDeg": 1})))
        .collect();
    let points: IndexMap<String, Value> = CLUSTER
        .iter()
        .enumerate()
        .map(|(i, (_, p))| {
            let picks: IndexMap<String, V2> =
                cams.iter().map(|(k, c)| (k.to_string(), c.project(p).0)).collect();
            (format!("p{i}"), json!(picks))
        })
        .collect();
    let control: Vec<Value> = CLUSTER
        .iter()
        .enumerate()
        .map(|(i, (g, _))| json!({"point": format!("p{i}"), "lngLat": plan(*g), "z": g[2], "sigma": 0.001}))
        .collect();
    scene(json!({"clickPx": 0.5, "snap": false, "robust": "none", "reject": false,
        "geoOrigin": origin, "views": views, "points": points, "control": control}))
}

#[test]
fn control_with_declared_height_matches_proj() {
    for &(o, g, want) in REFERENCE {
        let sc = scene(json!({"geoOrigin": o, "views": {"a": {"size": [3840, 2160]}},
            "points": {"p": {"a": [100, 100]}, "q": {"a": [900, 700]}},
            "control": [
                {"point": "p", "lngLat": plan(g), "z": g[2] - o[2], "sigma": 0.01},
                {"point": "q", "xy": [1.0, 2.0], "z": 3.0, "sigma": 0.01}]}));
        let c = compile(&sc).unwrap();
        let (k, fixed) = (&c.controls[0], &c.controls[1]);
        let [e, n] = k.xy.unwrap();
        assert!(gap([e, n, k.z.unwrap()], want) < MM, "{g:?}");
        assert_eq!((fixed.xy, fixed.z), (Some([1.0, 2.0]), Some(3.0)));
        assert_eq!(curvature_warning(&sc), None);
        let back = SceneFrame::new(c.geo_origin.unwrap()).lng_lat(plan(want), g[2] - o[2]);
        assert!(geo_gap([back[0], back[1], g[2]], g) < MM);
        assert_eq!(sight::json::to_value(&sc).unwrap()["geoOrigin"], json!(o));
    }
}

#[test]
fn solved_points_land_on_proj_coordinates() {
    let sc = cluster_scene(json!(ORIGIN));
    let report = sight::solve::report(&sc, &sizes(), &Priors::load(&[]).unwrap(), false).unwrap();
    for (i, (_, want)) in CLUSTER.iter().enumerate() {
        let got = report.state.positions[&format!("p{i}")];
        assert!(gap(got, *want) < MM, "p{i}: {got:?} vs {want:?}");
    }
}

#[test]
fn two_element_origin_keeps_z_and_cautions_about_curvature() {
    let origin = json!([ORIGIN[0], ORIGIN[1]]);
    let mut sc = cluster_scene(origin.clone());
    let c = compile(&sc).unwrap();
    assert_eq!(c.controls[5].z, Some(25.0));
    assert_eq!(sight::json::to_value(&sc).unwrap()["geoOrigin"], origin);
    let report = sight::solve::report(&sc, &sizes(), &Priors::load(&[]).unwrap(), false).unwrap();
    let cautions = report.json["reliability"]["cautions"].as_array().unwrap();
    assert!(cautions.contains(&json!("earthCurvature")), "{cautions:?}");
    for k in &mut sc.control {
        k.z_sigma = Some(10.0);
    }
    assert_eq!(curvature_warning(&sc), None);
}

#[test]
fn malformed_geographic_input_is_refused() {
    for bad in [json!([1.0]), json!([1.0, 2.0, 3.0, 4.0]), json!([10.0, 95.0])] {
        assert!(sight::json::from_value::<Scene>(json!({"geoOrigin": bad})).is_err());
    }
    let mut sc = cluster_scene(json!(ORIGIN));
    sc.control[0].lng_lat = Some([500_000.0, 4_000_000.0]);
    assert!(compile(&sc).is_err());
}

#[test]
fn eval_checks_follow_the_declared_frame() {
    let cam = camera([-60., -180., 220.]);
    let ground = &CLUSTER[..5];
    let points: Vec<Value> = ground
        .iter()
        .map(|(g, p)| json!({"image": cam.project(p).0, "lngLat": plan(*g), "sigma": 0.01}))
        .collect();
    let file = json!({"size": [3840, 2160], "fovDeg": 50, "fovSigmaDeg": 0.5, "lens": "none",
        "geoOrigin": ORIGIN, "points": points});
    let (g, want) = CLUSTER[2];
    let check = json!({"kind": "position", "image": cam.project(&want).0, "lngLat": plan(g)});

    let mut sc = sight::points::to_scene(&file).unwrap();
    let checks = sight::eval::map_checks(&mut sc, std::slice::from_ref(&check)).unwrap();
    assert!(dist2(&checks[0].truth_xy.unwrap(), &plan(want)) < MM);
    let level = |sc: &Scene| match &sc.level["chk0"] {
        LevelSpec::Full { z: Some(z), .. } => *z,
        other => panic!("no level: {other:?}"),
    };
    // The fitted constraint must not depend on the held-out truth.
    let mut other = sight::points::to_scene(&file).unwrap();
    let moved = json!({"kind": "position", "image": cam.project(&want).0, "lngLat": plan(ORIGIN)});
    sight::eval::map_checks(&mut other, &[moved]).unwrap();
    assert_eq!(level(&sc), level(&other));

    let dir = Scratch::new("eval");
    let priors = Priors::load(&[]).unwrap();
    let blind = json!({"kind": "position", "image": cam.project(&want).0});
    let path = dir.write("blind.json", &json!({"points": file, "checks": [blind]}));
    let out = sight::eval::points_case(path.to_str().unwrap(), &priors).unwrap();
    let ll: V2 = sight::json::from_value(out["checks"][0]["lngLat"].clone()).unwrap();
    // `eval` reads coordinates rounded to 1 mm.
    assert!(geo_gap([ll[0], ll[1], ORIGIN[2]], [g[0], g[1], ORIGIN[2]]) < 2.0 * MM, "{out}");
    let path = dir.write("scored.json", &json!({"points": file, "checks": [check]}));
    let out = sight::eval::case(path.to_str().unwrap(), &priors).unwrap();
    assert!(out["checks"][0]["miss"].as_f64().unwrap() <= MM, "{out}");
}

#[test]
fn footprint_fusion_uses_the_declared_height() {
    let dir = Scratch::new("fusion");
    dir.write("inputs.json", &json!({"location": {"lngLat": plan(ORIGIN), "originHeightM": ORIGIN[2]}}));
    let ring: Vec<V2> = OUTLINE.iter().map(|o| o.0).collect();
    dir.write(
        "footprints.geojson",
        &json!({"type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [ring]}}),
    );
    let packet =
        sight::ingest::ingest_packet(&AutoArgs { input: Some(dir.0.clone()), ..Default::default() }).unwrap();
    let frame = footprint_frame(packet.location.as_ref().unwrap()).unwrap();
    for &(g, want) in OUTLINE {
        assert!(dist2(&frame.to_en(g), &want) < MM);
    }

    let mut truth = vec![];
    for i in 0..OUTLINE.len() {
        let (a, b) = (OUTLINE[i].1, OUTLINE[(i + 1) % OUTLINE.len()].1);
        for j in 0..=30 {
            let t = j as f64 / 30.0;
            for k in 0..=16 {
                truth.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, k as f64 * 0.25]);
            }
        }
    }
    let cov = [1e-6, 0., 0., 0., 1e-6, 0., 0., 0., 1e-6];
    let mut model = SparseModel {
        tracks: truth
            .iter()
            .map(|p| Track3D {
                xyz: [(p[0] - 7070.0) / 2.0, (p[1] - 7070.0) / 2.0, p[2] / 2.0],
                cov,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    fuse_multimodal(&packet, &mut model).unwrap();
    assert_eq!(model.frame, FrameKind::Local, "{:?}", model.notes);
    let worst =
        model.tracks.iter().zip(&truth).map(|(t, p)| dist2(&plan(t.xyz), &plan(*p))).fold(0.0, f64::max);
    assert!(worst < MM, "{worst}");
}

fn outline_geojson() -> Value {
    let ring: Vec<V2> = OUTLINE.iter().map(|o| o.0).collect();
    json!({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [ring]}}]})
}

#[test]
fn map_import_and_export_match_proj() {
    for &(o, g, want) in REFERENCE.iter().filter(|(o, g, _)| o[2] == g[2]) {
        let origin = GeoOrigin { lon_deg: o[0], lat_deg: o[1], alt_m: o[2] };
        assert!(dist2(&origin.to_enu(g[0], g[1]), &plan(want)) < MM);
        let back = origin.to_lon_lat(want[0], want[1]);
        assert!(geo_gap([back[0], back[1], g[2]], g) < MM);
    }

    let dir = Scratch::new("map");
    let input = dir.write("in.geojson", &outline_geojson());
    let mut flags = IndexMap::new();
    flags.insert("out".to_string(), Some(dir.0.join("out").to_string_lossy().into_owned()));
    flags.insert("origin".to_string(), Some("-119.44,39.54".to_string()));
    flags.insert("origin-height".to_string(), Some("1500".to_string()));
    let args = ["map", "draw", input.to_str().unwrap()].map(String::from);
    sight::geomap::run_map(&args, &flags).unwrap();

    let drawn = load_plan_or_geojson(&dir.0.join("out/plan.json")).unwrap();
    let exported = dir.0.join("out/floorplan.geojson");
    let again = load_plan_or_geojson(&exported).unwrap();
    assert_eq!(again.origin.unwrap().alt_m, 1500.0);
    for loaded in [&drawn, &again] {
        for (got, &(_, want)) in loaded.footprints[0].polygon.iter().zip(OUTLINE) {
            assert!(dist2(got, &want) < MM, "{got:?} vs {want:?}");
        }
    }
    let raw: Value = sight::json::from_str(&std::fs::read_to_string(exported).unwrap()).unwrap();
    let first = &raw["features"][0]["geometry"]["coordinates"][0][0];
    let ll: V2 = sight::json::from_value(first.clone()).unwrap();
    assert!(geo_gap([ll[0], ll[1], 0.0], [OUTLINE[0].0[0], OUTLINE[0].0[1], 0.0]) < MM);
}

#[test]
fn map_reads_the_declared_crs() {
    let dir = Scratch::new("crs");
    let load = |doc: &Value, geo: GeoInput| load_plan_with(&dir.write("m.geojson", doc), &geo);
    let local = GeoInput { crs: Some(Crs::Local), ..Default::default() };

    // Small coordinates near (0, 0) are still WGS84 unless declared local.
    let mut doc = json!({"type": "Polygon", "coordinates": [[[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]]});
    assert!(load(&doc, GeoInput::default()).unwrap().origin.is_some());
    assert!(load(&doc, local).unwrap().origin.is_none());
    doc["crs"] = json!("local");
    assert_eq!(load(&doc, GeoInput::default()).unwrap().footprints[0].polygon[0], [0.1, 0.1]);
    assert!(load(&doc, GeoInput { origin_height_m: Some(5.0), ..Default::default() }).is_err());

    doc["crs"] = json!({"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}});
    doc["originHeightM"] = json!(250.0);
    assert_eq!(load(&doc, GeoInput::default()).unwrap().origin.unwrap().alt_m, 250.0);
    doc["crs"] = json!({"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32611"}});
    assert!(load(&doc, GeoInput::default()).is_err());

    let metres = json!({"type": "Polygon", "coordinates": [[[500000, 4000000], [500010, 4000000], [500010, 4000010]]]});
    let err = load(&metres, GeoInput::default()).unwrap_err().to_string();
    assert!(err.contains("--crs local"), "{err}");
    assert!(load(&metres, local).unwrap().origin.is_none());

    assert_eq!(Crs::parse("urn:ogc:def:crs:EPSG::4326").unwrap(), Crs::Wgs84);
    assert_eq!(Crs::parse("local-metric").unwrap(), Crs::Local);
    assert!(Crs::parse("EPSG:3857").is_err());
}
