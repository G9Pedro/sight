use super::fixture::{grid_site, Site, Thing};
use super::util::{dist, dot2, heading, perp, to_frame};
use super::*;
use crate::geom::{add, cross, dot, mv3, norm, rodrigues, sub, tr3, unit};
use std::f64::consts::TAU;

fn request() -> Request<'static> {
    Request {
        up: [0., 0., 1.],
        up_unsigned: false,
        views: &[],
        half_view: None,
        focus: None,
        roi: None,
        min_points: None,
        seed: 1,
    }
}

fn list(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}
fn num(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn v3(v: &Value) -> V3 {
    crate::json::from_value(v.clone()).unwrap()
}
fn face<'a>(c: &'a Value, name: &str) -> &'a Value {
    list(&c["faces"]).iter().find(|f| f["name"].as_str() == Some(name)).unwrap()
}
fn param(c: &Value, name: &str) -> (f64, f64) {
    let p = &c["params"];
    let names = list(&p["names"]);
    let i = names.iter().position(|n| n.as_str() == Some(name)).unwrap();
    (num(&p["values"][i]), num(&p["cov"][i * names.len() + i]).sqrt())
}
fn nearest<'a>(out: &'a Value, at: V3) -> &'a Value {
    list(&out["candidates"])
        .iter()
        .min_by(|a, b| {
            let d = |c: &Value| norm(&sub(&v3(&face(c, "base")["center"]), &at));
            d(a).total_cmp(&d(b))
        })
        .unwrap()
}
fn derived_sides(c: &Value) -> Vec<V3> {
    list(&c["faces"])
        .iter()
        .filter(|f| {
            f["status"].as_str() == Some("derived") && !matches!(f["name"].as_str(), Some("top" | "base"))
        })
        .map(|f| v3(&f["normal"]))
        .collect()
}

fn pair() -> Site {
    Site::new(
        36.,
        vec![
            Thing::Block { c: [10., 12.], size: [9., 6., 6.], yaw: 0.3 },
            Thing::Tank { c: [25., 22.], r: 3., h: 10. },
        ],
    )
}

#[test]
fn unseen_sides_are_flagged_with_and_without_roofs() {
    for roofs in [true, false] {
        let mut site = pair();
        site.view = Some((0.9, 200f64.to_radians()));
        site.roofs = roofs;
        let out = fit(&site.cloud(2), &request());
        assert_eq!(list(&out["candidates"]).len(), 2, "{}", brief(&out));
        let viewer = [0.9f64.cos(), 0.9f64.sin(), 0.];

        let b = nearest(&out, [10., 12., 0.]);
        assert_eq!(b["shape"]["type"].as_str(), Some("box"));
        assert_eq!(b["fidelity"].as_str(), Some("derived"));
        assert!(b["basis"].as_str().is_some());
        let hidden = derived_sides(b);
        assert_eq!(hidden.len(), 2);
        assert!(hidden.iter().all(|n| dot(n, &viewer) < 0.));
        let (w, l) = (param(b, "width").0, param(b, "length").0);
        assert!((w.max(l) - 9.).abs() < 0.4 && (w.min(l) - 6.).abs() < 0.4, "{w} {l}");
        assert_eq!(face(b, "base")["basis"].as_str(), Some("ground"));
        assert_eq!(face(b, "top")["status"].as_str(), Some(if roofs { "observed" } else { "derived" }));
        assert!((param(b, "height").0 - 6.).abs() < 0.2);
        assert!(num(&b["quality"]["splitHalfM"]["h"]) > 0.);
        assert_eq!(b["quality"]["measuredAxis"].as_str(), if roofs { None } else { Some("h") });

        let t = nearest(&out, [25., 22., 0.]);
        assert_eq!(t["shape"]["type"].as_str(), Some("cylinder"));
        assert!((param(t, "radius").0 - 3.).abs() < 0.05);
        assert!((num(&t["quality"]["arcDeg"]) - 200.).abs() <= 20.);
        let hidden = derived_sides(t);
        assert_eq!(hidden.len(), 1);
        assert!(dot(&hidden[0], &viewer) < -0.95);
    }
}

#[test]
fn a_tilted_cloud_reports_shapes_in_its_own_frame() {
    let mut site = pair();
    site.rot = rodrigues(&[1.2, -0.5, 0.4]);
    let turn = |p: V3| mv3(&site.rot, &p);
    let out = fit(&site.cloud(3), &Request { up: turn([0., 0., 1.]), ..request() });
    assert_eq!(list(&out["candidates"]).len(), 2, "{}", brief(&out));
    let b = nearest(&out, turn([10., 12., 0.]));
    assert_eq!(b["fidelity"].as_str(), Some("measured"));
    assert!(norm(&sub(&v3(&b["shape"]["center"]), &turn([10., 12., 3.]))) < 0.05);

    // Parameters live in the reported frame.
    let q: [f64; 4] = crate::json::from_value(out["frame"]["quat"].clone()).unwrap();
    let [x, y, z, w] = q;
    let rot = [
        1. - 2. * (y * y + z * z),
        2. * (x * y - z * w),
        2. * (x * z + y * w),
        2. * (x * y + z * w),
        1. - 2. * (x * x + z * z),
        2. * (y * z - x * w),
        2. * (x * z - y * w),
        2. * (y * z + x * w),
        1. - 2. * (x * x + y * y),
    ];
    let local = [param(b, "x").0, param(b, "y").0, param(b, "base").0];
    let world = add(&v3(&out["frame"]["at"]), &mv3(&rot, &local), 1.);
    assert!(norm(&sub(&world, &turn([10., 12., 0.]))) < 0.05);
    assert!(dot(&v3(&out["ground"]["normal"]), &turn([0., 0., 1.])) > 0.9999);
    let back = mv3(&tr3(&site.rot), &v3(&face(b, "+x")["normal"]));
    assert!(to_frame([back[0], back[1]], 0.3).iter().any(|c| c.abs() > 0.999));
}

#[test]
fn an_upside_down_cloud_without_normals_is_righted() {
    let mut site = pair();
    site.normals = false;
    let out = fit(&site.cloud(4), &Request { up: [0., 0., -1.], up_unsigned: true, ..request() });
    assert_eq!(list(&out["candidates"]).len(), 2, "{}", brief(&out));
    let t = nearest(&out, [25., 22., 0.]);
    assert!(v3(&t["shape"]["to"])[2] > 9.8);
}

#[test]
fn a_lone_wall_is_a_panel_and_bare_ground_holds_nothing() {
    let mut site = Site::new(30., vec![Thing::Block { c: [15., 15.], size: [12., 0.3, 3.], yaw: 0.2 }]);
    site.view = Some((0.2 + TAU / 4., 3.));
    site.roofs = false;
    let out = fit(&site.cloud(5), &request());
    let all = list(&out["candidates"]);
    assert_eq!(all.len(), 1, "{}", brief(&out));
    assert_eq!(all[0]["shape"]["type"].as_str(), Some("panel"));
    assert_eq!(all[0]["status"].as_str(), Some("weak"));
    assert!((param(&all[0], "width").0 - 12.).abs() < 0.5);

    let out = fit(&Site::new(30., vec![]).cloud(5), &request());
    assert!(list(&out["candidates"]).is_empty());
    assert!(num(&out["unexplained"]) < 0.05);
    assert!(num(&out["ground"]["sigmaM"]) > 0.);
}

#[test]
fn regions_keep_distant_clutter_out() {
    let mut cloud = pair().cloud(6);
    let far = Thing::Tank { c: [400., 400.], r: 20., h: 40. };
    let mut other = Site::new(0., vec![far]);
    other.density = 4.;
    cloud.extend(other.cloud(7));
    assert_eq!(parse_roi("0,0,-1,36,36,20").unwrap(), ([0., 0., -1.], [36., 36., 20.]));
    assert!(parse_roi("0,0,0,1,1").is_err() && parse_roi("1,0,0,0,1,1").is_err());

    let out = fit(&cloud, &Request { roi: Some(([0., 0., -1.], [36., 36., 20.])), ..request() });
    assert_eq!(out["region"]["source"].as_str(), Some("given"));
    assert_eq!(list(&out["candidates"]).len(), 2);

    let views: Vec<View> = (0..12)
        .map(|i| {
            let d = heading(0.08 * i as f64);
            let (c, at) = ([18. + 50. * d[0], 18. + 50. * d[1], 25.], [18., 18., 3.]);
            let fwd = unit(&sub(&at, &c));
            let right = unit(&cross(&fwd, &[0., 0., 1.]));
            View { r_w2c: [right, cross(&fwd, &right), fwd].concat().try_into().unwrap(), center: c }
        })
        .collect();
    let out = fit(&cloud, &Request { views: &views, ..request() });
    assert_eq!(out["region"]["source"].as_str(), Some("cameras"));
    assert_eq!(list(&out["candidates"]).len(), 2, "{}", brief(&out));

    // A known lens sizes the region, and axes that meet far behind the subject do not widen it.
    let world: Vec<V3> = cloud.iter().map(sample::xyz).collect();
    let radius = |focus| match sample::camera_region(&world, &views, Some(0.5), focus) {
        Region::Cameras { radius, .. } => radius,
        other => panic!("{other:?}"),
    };
    let r = radius(None);
    assert!((20.0..40.).contains(&r), "{r}");
    assert_eq!(radius(Some([-400., 18., -150.])), r);

    let empty = fit(&cloud, &Request { roi: Some(([900., 900., 0.], [901., 901., 1.])), ..request() });
    assert!(list(&empty["candidates"]).is_empty() && empty["note"].as_str().is_some());
    assert_eq!(brief(&empty)["counts"]["box"].as_u64(), Some(0));
}

/// Standardized errors of wall offsets, box widths and radii.
fn standardized(site: &Site, out: &Value, z: &mut Vec<f64>) {
    for t in &site.things {
        let c = t.centre();
        let got = nearest(out, [c[0], c[1], 0.]);
        assert!(dist([param(got, "x").0, param(got, "y").0], c) < 0.5);
        match *t {
            Thing::Tank { r, .. } => {
                let (v, s) = param(got, "radius");
                z.push((v - r) / s);
            }
            Thing::Block { size, yaw, .. } => {
                let axes = [heading(yaw), perp(heading(yaw))];
                let along = |n: V2| usize::from(dot2(n, axes[1]).abs() > dot2(n, axes[0]).abs());
                let k = along(heading(param(got, "yawRad").0));
                for (name, k) in [("width", k), ("length", 1 - k)] {
                    let (v, s) = param(got, name);
                    z.push((v - size[k]) / s);
                }
                for f in ["-x", "+x", "-y", "+y"].map(|f| face(got, f)) {
                    let (n, p) = (v3(&f["normal"]), v3(&f["center"]));
                    let k = along([n[0], n[1]]);
                    let sign = dot2([n[0], n[1]], axes[k]).signum();
                    let off = sign * dot2([p[0] - c[0], p[1] - c[1]], axes[k]) - 0.5 * size[k];
                    z.push(off / num(&f["sigmaM"]));
                }
            }
        }
    }
}

fn coverage(seeds: u64, view: Option<(f64, f64)>) -> f64 {
    let mut site = grid_site();
    site.corr = (0.03, 2.5);
    site.view = view;
    let mut z = vec![];
    for seed in 0..seeds {
        let out = fit(&site.cloud(100 + seed), &request());
        assert_ne!(out["noise"]["kernel"].as_str(), Some("white"));
        standardized(&site, &out, &mut z);
    }
    let share = z.iter().filter(|v| v.abs() < 2.).count() as f64 / z.len() as f64;
    println!("{} values, rmsZ {:.2}, within 2 sigma {:.3}", z.len(), rms(z.iter().copied()), share);
    share
}

#[test]
fn sigma_covers_errors_under_correlated_noise() {
    assert!(coverage(4, None) >= 0.9);
}

#[test]
#[ignore = "sixteen sites per case"]
fn full_solids_coverage() {
    assert!(coverage(16, None) >= 0.9);
    assert!(coverage(16, Some((0.5, 200f64.to_radians()))) >= 0.9);
}
