use super::anchor::{resolve, Resolved};
use super::region::Region;
use super::*;
use crate::auto_types::FrameEntry;
use crate::geom::{add, cross, norm, sub, unit};

fn spec(text: &str) -> Result<RoiSpec> {
    RoiSpec::from_json(crate::json::from_str(text).unwrap())
}

fn look_at(i: usize, eye: V3, target: V3) -> CameraPose {
    let f = unit(&sub(&target, &eye));
    let r = unit(&cross(&f, &[0., 0., 1.]));
    let d = cross(&f, &r);
    let r_w2c = [r[0], r[1], r[2], d[0], d[1], d[2], f[0], f[1], f[2]];
    CameraPose {
        frame_idx: i,
        id: format!("f{i}"),
        r_w2c,
        t_w2c: mv3(&r_w2c, &eye).map(|v| -v),
        focal: 800.,
        cx: 499.5,
        cy: 374.5,
        registered: true,
        ..Default::default()
    }
}

fn orbit(n: usize, arc_deg: f64, radius: f64) -> Vec<CameraPose> {
    (0..n)
        .map(|i| {
            let (s, c) = (arc_deg * i as f64 / n as f64).to_radians().sin_cos();
            look_at(i, [radius * c, radius * s, 0.5 * radius], [0.; 3])
        })
        .collect()
}

fn scene(poses: Vec<CameraPose>, seen_by: impl Fn(usize) -> bool) -> (IngestedPacket, SparseModel) {
    let frames = poses
        .iter()
        .map(|p| FrameEntry {
            id: p.id.clone(),
            width: 1000,
            height: 750,
            timestamp_s: Some(p.frame_idx as f64),
            ..Default::default()
        })
        .collect();
    let obs: Vec<_> = (0..poses.len()).filter(|&i| seen_by(i)).map(|i| (i, 0)).collect();
    let tracks = Region::from_box([-1.; 3], [1.; 3])
        .lattice(5)
        .into_iter()
        .map(|xyz| Track3D { xyz, obs: obs.clone(), ..Default::default() })
        .collect();
    let packet = IngestedPacket { frames, masks: vec![None; poses.len()], ..Default::default() };
    (packet, SparseModel { poses, tracks, ..Default::default() })
}

fn cameras<'a>(packet: &'a IngestedPacket, model: &'a SparseModel) -> Vec<Camera<'a>> {
    model.poses.iter().filter_map(|p| Camera::new(packet, p)).collect()
}

fn cube() -> Resolved {
    Resolved { region: Region::from_box([-1.5; 3], [1.5; 3]), spacing: None, picked: vec![] }
}

fn chosen(packet: &IngestedPacket, model: &SparseModel, limit: usize) -> Vec<usize> {
    let cams = cameras(packet, model);
    let tracks: Vec<_> = model.tracks.iter().collect();
    let r = cube();
    let s = select::samples(&r.region, &tracks);
    select::select(&cams, &r, &tracks, &s, limit).unwrap().0.iter().map(|c| c.camera.pose.frame_idx).collect()
}

#[test]
fn parses_both_forms_and_rejects_mixtures() {
    let b = spec(r#"{"min":[0,0,0],"max":[1,2,3],"gsd":0.1}"#).unwrap();
    assert_eq!(b.shape, RoiShape::Box { min: [0.; 3], max: [1., 2., 3.] });
    assert_eq!(b.spacing, Some(RoiSpacing::Model(0.1)));
    let p = spec(
        r#"{"seen":[{"frame":"a","px":[1,2]},{"at":3.5,"px":[4,5],"size":[10,8]}],"radiusPx":50,"gsdPx":2}"#,
    )
    .unwrap();
    let RoiShape::Picked { seen, radius_px } = p.shape else { panic!("expected picks") };
    assert_eq!(radius_px, 50.);
    assert_eq!(seen[0].frame, PickFrame::Id("a".into()));
    assert_eq!(seen[1].frame, PickFrame::At(3.5));
    for bad in [
        r#"{}"#,
        r#"{"min":[0,0,0]}"#,
        r#"{"min":[0,0,0],"max":[1,0,1]}"#,
        r#"{"min":[0,0,0],"max":[1,1,1],"gsd":0}"#,
        r#"{"min":[0,0,0],"max":[1,1,1],"gsdPx":2}"#,
        r#"{"min":[0,0,0],"max":[1,1,1],"radius":2}"#,
        r#"{"min":[0,0,0],"max":[1,1,1],"seen":[{"frame":"a","px":[1,2]}],"radiusPx":5}"#,
        r#"{"seen":[],"radiusPx":5}"#,
        r#"{"seen":[{"px":[1,2]}],"radiusPx":5}"#,
        r#"{"seen":[{"frame":"a","at":1,"px":[1,2]}],"radiusPx":5}"#,
        r#"{"seen":[{"frame":"a","px":[1,2]}],"radiusPx":-5}"#,
    ] {
        assert_eq!(spec(bad).unwrap_err().code(), "invalid_input", "{bad}");
    }
}

#[test]
fn rays_cross_boxes_and_cylinders() {
    let b = Region::from_box([0., 0., 0.], [2., 2., 2.]);
    let (t0, t1) = b.caster(&[1., 1., -3.]).cast(&[0., 0., 1.], 0.1).unwrap();
    assert!((t0 - 3.).abs() < 1e-12 && (t1 - 5.).abs() < 1e-12);
    assert!(b.caster(&[3., 1., -3.]).cast(&[0., 0., 1.], 0.1).is_none());
    assert!(b.caster(&[1., 1., -3.]).cast(&[0., 0., -1.], 0.1).is_none());
    assert_eq!(b.caster(&[1., 1., 1.]).cast(&[1., 0., 0.], 0.25), Some((0.25, 1.)));

    let up = unit(&[0.3, -0.5, 0.8]);
    let c = Region::cylinder([5., 6., 7.], up, 2.);
    let side = crate::geom::row(&c.axes, 0);
    let (t0, t1) = c.caster(&add(&c.center, &side, -10.)).cast(&side, 0.1).unwrap();
    assert!((t0 - 8.).abs() < 1e-9 && (t1 - 12.).abs() < 1e-9);
    let (t0, t1) = c.caster(&add(&c.center, &up, -10.)).cast(&up, 0.1).unwrap();
    assert!((t0 - 8.).abs() < 1e-9 && (t1 - 12.).abs() < 1e-9);
    let (lo, hi) = c.bounds();
    for p in c.lattice(7) {
        assert!(c.contains(&p) && (0..3).all(|k| lo[k] <= p[k] && p[k] <= hi[k]));
    }
    let other = crate::geom::row(&c.axes, 1);
    assert!(!c.contains(&add(&add(&c.center, &side, 1.8), &other, 1.8)));
}

#[test]
fn picks_resolve_from_tracks_or_triangulation() {
    let (packet, mut model) = scene(orbit(12, 120., 10.), |_| true);
    let target = [0.4, -0.3, 0.2];
    let pick = |i: usize| {
        let [u, v] = model.poses[i].project(&target).unwrap();
        format!(r#"{{"frame":"f{i}","px":[{},{}],"size":[2000,1500]}}"#, 2. * u + 0.5, 2. * v + 0.5)
    };
    let two = spec(&format!(r#"{{"seen":[{},{}],"radiusPx":200,"gsdPx":4}}"#, pick(0), pick(6))).unwrap();
    let cams = cameras(&packet, &model);
    let r = resolve(&two, &cams, &model).unwrap();
    assert!(norm(&sub(&r.region.center, &target)) < 1e-6);
    let pitch = model.poses[0].to_camera(&target)[2] / 1600.;
    assert!((r.region.half[0] - 200. * pitch).abs() < 1e-6);
    assert!((r.spacing.unwrap() - 4. * pitch).abs() < 1e-9);
    assert!(crate::geom::row(&r.region.axes, 2)[2] > 0.99);

    let one = spec(r#"{"seen":[{"at":2.2,"px":[499.5,374.5]}],"radiusPx":100}"#).unwrap();
    let r = resolve(&one, &cams, &model).unwrap();
    assert!(norm(&r.region.center) < 0.6);
    assert_eq!(r.picked, [2]);

    for bad in [
        r#"{"seen":[{"frame":"nope","px":[1,2]}],"radiusPx":50}"#,
        r#"{"seen":[{"at":40,"px":[1,2]}],"radiusPx":50}"#,
        r#"{"seen":[{"frame":"f0","px":[1500,2]}],"radiusPx":50}"#,
        r#"{"seen":[{"frame":"f0","px":[5,5]}],"radiusPx":20}"#,
        r#"{"seen":[{"frame":"f0","px":[5,5],"size":[100,100]}],"radiusPx":20}"#,
        r#"{"seen":[{"frame":"f0","px":[500,100]},{"frame":"f3","px":[500,700]}],"radiusPx":50}"#,
    ] {
        assert!(resolve(&spec(bad).unwrap(), &cams, &model).is_err(), "{bad}");
    }
    model.tracks.clear();
    let cams = cameras(&packet, &model);
    assert!(resolve(&two, &cams, &model).is_ok());
    assert!(resolve(&one, &cams, &model).is_err());
}

#[test]
fn selection_drops_views_that_miss_or_cannot_see_the_region() {
    let mut poses = orbit(10, 90., 10.);
    for i in 10..14 {
        poses.push(look_at(i, [30., 0., 5.], [60., 0., 0.])); // facing away
    }
    for i in 14..18 {
        poses.push(look_at(i, [60., i as f64, 30.], [0.; 3])); // too far
    }
    for i in 18..22 {
        poses.push(look_at(i, [-10., i as f64 - 20., 5.], [0.; 3])); // occluded
    }
    let (packet, model) = scene(poses, |i| i < 10);
    assert_eq!(chosen(&packet, &model, 24), (0..10).collect::<Vec<_>>());
}

#[test]
fn selection_keeps_enough_views_and_spreads_over_the_arc() {
    let (packet, model) = scene(orbit(8, 80., 10.), |i| i < 3);
    assert_eq!(chosen(&packet, &model, 24).len(), 5);

    let (packet, model) = scene(orbit(60, 360., 10.), |_| true);
    let kept = chosen(&packet, &model, 12);
    assert_eq!(kept.len(), 12);
    let widest = (0..12).map(|k| (kept[(k + 1) % 12] + 60 - kept[k]) % 60).max().unwrap();
    assert!(widest <= 8, "{kept:?}");
}

#[test]
fn spacing_follows_the_request_within_native_detail_and_budget() {
    let (packet, model) = scene(orbit(8, 80., 10.), |_| true);
    let cams = cameras(&packet, &model);
    let r = cube();
    let s = select::samples(&r.region, &[]);
    let (views, _) = select::select(&cams, &r, &[], &s, 24).unwrap();
    let native = views[0].pitch;
    let (_, [_, _, fine]) = views[0].layout(select::spacing(&views, None, 100, 1e9), None).unwrap();
    assert!((100..=125).contains(&fine), "{fine}");
    assert!((select::spacing(&views, Some(2. * native), 100, 1e9) - 2. * native).abs() < 1e-12);
    assert!(select::spacing(&views, Some(1e-6), 100, 1e9) > 0.9 * native);
    let tight = select::spacing(&views, Some(native), 100, 8. * 60. * 60.);
    let total: usize = views
        .iter()
        .map(|v| {
            let (c, w) = v.layout(tight, None).unwrap();
            let k = (w[2] - 1) as f64 / (c[2] - c[0]).max(c[3] - c[1]);
            ((c[2] - c[0]) * k * (c[3] - c[1]) * k) as usize
        })
        .sum();
    assert!(total <= 8 * 60 * 60, "{total}");

    // Clipping the crop to a mask keeps the same shrink factor.
    let (full, [_, _, wide]) = views[0].layout(2.0 * native, None).unwrap();
    let half = [full[0], full[1], 0.5 * (full[0] + full[2]), 0.5 * (full[1] + full[3])];
    let (clipped, [_, _, narrow]) = views[0].layout(2.0 * native, Some(half)).unwrap();
    assert_eq!(clipped, half);
    assert!((wide as f64 / narrow as f64 - 2.0).abs() < 0.05, "{wide} {narrow}");
    assert!(views[0].layout(native, Some([0.0, 0.0, 4.0, 4.0])).is_none());
}
