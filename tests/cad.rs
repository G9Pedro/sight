use sight::auto_types::DensePoint;
use sight::cad::dxf::{check_dxf, write_dxf};
use sight::cad::step::{check_step, write_step};
use sight::cad::{
    dxf_lines, export, fit_cloud, section_dxf_lines, to_json, CadFit, CadOptions, ExportOptions, Primitive,
};
use sight::geom::{add, cross, dot, mv3, norm, rodrigues, sub, unit, Rng, M3, V3};

const NOISE: f64 = 0.002;

struct Scene {
    points: Vec<DensePoint>,
    rng: Rng,
    rot: M3,
    shift: V3,
}

impl Scene {
    fn new(seed: u64) -> Scene {
        Scene {
            points: vec![],
            rng: Rng::new(seed),
            rot: rodrigues(&[0.3, -0.2, 0.5]),
            shift: [2., -1., 0.5],
        }
    }
    fn place(&self, p: &V3) -> V3 {
        add(&mv3(&self.rot, p), &self.shift, 1.)
    }
    fn turn(&self, d: &V3) -> V3 {
        mv3(&self.rot, d)
    }
    fn push(&mut self, p: V3, n: V3) {
        let p = add(&p, &n, NOISE * self.rng.gauss());
        let (p, n) = (self.place(&p), self.turn(&n));
        self.points.push(DensePoint {
            xyz: [p[0] as f32, p[1] as f32, p[2] as f32],
            normal: [n[0] as f32, n[1] as f32, n[2] as f32],
            rgb: [180, 170, 160],
            sigma_m: 0.,
        });
    }
    fn patch(&mut self, origin: V3, a: V3, b: V3, step: f64, skip: impl Fn(&V3) -> bool) {
        let n = unit(&cross(&a, &b));
        let (na, nb) = ((norm(&a) / step) as usize, (norm(&b) / step) as usize);
        for i in 0..na {
            for j in 0..nb {
                let (s, t) = (
                    (i as f64 + self.rng.next_f64()) / na as f64,
                    (j as f64 + self.rng.next_f64()) / nb as f64,
                );
                let p = add(&add(&origin, &a, s), &b, t);
                if !skip(&p) {
                    self.push(p, n);
                }
            }
        }
    }
    fn outliers(&mut self, count: usize, lo: V3, hi: V3) {
        for _ in 0..count {
            let p =
                [self.rng.range(lo[0], hi[0]), self.rng.range(lo[1], hi[1]), self.rng.range(lo[2], hi[2])];
            let n = unit(&[self.rng.gauss(), self.rng.gauss(), self.rng.gauss()]);
            self.push(p, n);
        }
    }
}

fn fit(scene: &Scene, sections: &[&str]) -> CadFit {
    let opts = CadOptions {
        sections: sections.iter().map(|s| s.to_string()).collect(),
        units: "m".into(),
        frame_kind: "local".into(),
        ..Default::default()
    };
    fit_cloud(&scene.points, &opts).expect("fit")
}

fn within(what: &str, got: f64, want: f64, sigma: f64, k: f64) {
    assert!(sigma > 0. && sigma.is_finite(), "{what}: sigma {sigma}");
    assert!(
        (got - want).abs() <= k * sigma,
        "{what}: got {got}, want {want}, stated sigma {sigma} ({:.1} sigma off)",
        (got - want).abs() / sigma
    );
}

fn angle_deg(a: &V3, b: &V3) -> f64 {
    dot(a, b).abs().min(1.).acos().to_degrees()
}

fn box_scene() -> Scene {
    let mut s = Scene::new(11);
    let (l, w, h) = (1.0, 0.6, 0.4);
    let on_box = move |p: &V3| p[0] > 0. && p[0] < l && p[1] > 0. && p[1] < w;
    s.patch([-1.5, -1.7, 0.], [4., 0., 0.], [0., 4., 0.], 0.008, on_box);
    s.patch([0., 0., h], [l, 0., 0.], [0., w, 0.], 0.006, |_| false);
    s.patch([0., 0., 0.], [l, 0., 0.], [0., 0., h], 0.006, |_| false);
    s.patch([0., w, 0.], [0., 0., h], [l, 0., 0.], 0.006, |_| false);
    s.patch([0., 0., 0.], [0., 0., h], [0., w, 0.], 0.006, |_| false);
    s.patch([l, 0., 0.], [0., w, 0.], [0., 0., h], 0.006, |_| false);
    let n = s.points.len() / 30;
    s.outliers(n, [-1.5, -1.7, -0.3], [2.5, 2.3, 1.2]);
    s
}

#[test]
fn box_on_ground_is_recovered_within_its_sigmas() {
    let scene = box_scene();
    let f = fit(&scene, &[]);
    let boxes: Vec<_> = f
        .model
        .primitives
        .iter()
        .filter_map(|p| if let Primitive::Box(b) = p { Some(b) } else { None })
        .collect();
    assert_eq!(boxes.len(), 1, "{:?}", f.model.primitives.iter().map(|p| p.id()).collect::<Vec<_>>());
    let b = boxes[0];
    for (m, want) in [1.0, 0.6, 0.4].iter().enumerate() {
        within(&format!("box size {m}"), b.size[m], *want, b.sigma.size[m], 4.);
        assert!(b.sigma.size[m] < 0.01, "sigma {m} is {}", b.sigma.size[m]);
    }
    let centre = scene.place(&[0.5, 0.3, 0.2]);
    assert!(
        norm(&sub(&b.center, &centre)) <= 4. * b.sigma.center + 1e-4,
        "centre off by {}, sigma {}",
        norm(&sub(&b.center, &centre)),
        b.sigma.center
    );
    assert!(angle_deg(&b.axes[2], &scene.turn(&[0., 0., 1.])) < 0.5);
    assert!(angle_deg(&b.axes[0], &scene.turn(&[1., 0., 0.])) < 0.5);
    assert!(b.squareness_deg < 0.5 && b.rms < 2. * NOISE);
    assert_eq!(b.faces.len(), 5);
    assert!(b.bounds[2][0].starts_with("support:"), "{:?}", b.bounds);
    let ground = f
        .model
        .primitives
        .iter()
        .find_map(|p| if let Primitive::Plane(p) = p { p.part_of.is_none().then_some(p) } else { None })
        .expect("ground");
    assert_eq!(ground.outline.holes.len(), 1);
    assert!((ground.area - (16. - 0.6)).abs() < 0.3, "ground area {}", ground.area);
    within(
        "ground offset",
        ground.offset,
        dot(&ground.normal, &scene.place(&[0., 0., 0.])),
        ground.sigma.offset,
        4.,
    );
    assert!(angle_deg(&ground.normal, &scene.turn(&[0., 0., 1.])) <= 4. * ground.sigma.normal_deg);
    let kinds: Vec<&str> = f.model.dimensions.iter().map(|d| d.kind.as_str()).collect();
    for kind in ["boxLength", "boxWidth", "boxHeight"] {
        assert!(kinds.contains(&kind), "{kinds:?}");
    }
    assert!(f.model.relationships.iter().any(|r| r.kind == "perpendicular"));
    assert!(f.model.relationships.iter().any(|r| r.kind == "parallel"));

    let text = write_step(&f.model, "box");
    let check = check_step(&text).expect("step");
    assert_eq!(check.solids, 1);
    assert_eq!(check.open_shells, 1);
    assert_eq!(check.counts["CLOSED_SHELL"], 1);
    assert_eq!(check.counts["ADVANCED_FACE"], 7);
    assert_eq!(check.counts["FACE_BOUND"], 1);
}

fn cylinder_scene() -> Scene {
    let mut s = Scene::new(5);
    let (r, h) = (0.5, 1.5);
    s.patch([-2., -2., 0.], [4., 0., 0.], [0., 4., 0.], 0.008, move |p| p[0].hypot(p[1]) < r);
    let (rings, around) = ((h / 0.006) as usize, (std::f64::consts::TAU * r / 0.006) as usize);
    for i in 0..rings {
        for j in 0..around {
            let a = (j as f64 + s.rng.next_f64()) / around as f64 * std::f64::consts::TAU;
            let z = (i as f64 + s.rng.next_f64()) / rings as f64 * h;
            s.push([r * a.cos(), r * a.sin(), z], [a.cos(), a.sin(), 0.]);
        }
    }
    let n = s.points.len() / 30;
    s.outliers(n, [-2., -2., -0.3], [2., 2., 2.]);
    s
}

#[test]
fn cylinder_on_plane_is_recovered_within_its_sigmas() {
    let scene = cylinder_scene();
    let f = fit(&scene, &["up=0.75"]);
    let cylinders: Vec<_> = f
        .model
        .primitives
        .iter()
        .filter_map(|p| if let Primitive::Cylinder(c) = p { Some(c) } else { None })
        .collect();
    assert_eq!(cylinders.len(), 1, "{:?}", f.model.primitives.iter().map(|p| p.id()).collect::<Vec<_>>());
    let c = cylinders[0];
    within("radius", c.radius, 0.5, c.sigma.radius, 4.);
    assert!(c.sigma.radius < 0.002, "radius sigma {}", c.sigma.radius);
    within("height", c.height, 1.5, c.sigma.height, 4.);
    let axis = scene.turn(&[0., 0., 1.]);
    assert!(
        angle_deg(&c.axis, &axis) <= 4. * c.sigma.axis_deg,
        "axis off {} deg, sigma {}",
        angle_deg(&c.axis, &axis),
        c.sigma.axis_deg
    );
    let d = sub(&c.center, &scene.place(&[0., 0., 0.75]));
    let across = norm(&add(&d, &axis, -dot(&d, &axis)));
    assert!(across <= 4. * c.sigma.position, "axis position off {across}, sigma {}", c.sigma.position);
    assert!(c.solid && c.arc_deg >= 350. && c.rms < 2. * NOISE);
    assert!(f.model.relationships.iter().any(|r| r.kind == "perpendicular" && r.b == c.id));
    let diameter = f.model.dimensions.iter().find(|d| d.kind == "cylinderDiameter").expect("diameter");
    within("diameter", diameter.value, 1.0, diameter.sigma, 4.);

    let s = &f.model.sections[0];
    let model: Vec<_> = s
        .polylines
        .iter()
        .filter(|l| l.source == "model" && l.primitive.as_deref() == Some(c.id.as_str()))
        .collect();
    assert_eq!(model.len(), 1);
    assert!(model[0].closed);
    let centre = scene.place(&[0., 0., 0.75]);
    for p in &model[0].points {
        assert!((norm(&sub(p, &centre)) - 0.5).abs() < 0.005);
    }
    let cloud: Vec<_> = s.polylines.iter().filter(|l| l.source == "cloud" && l.closed).collect();
    assert_eq!(
        cloud.len(),
        1,
        "{} cloud polylines",
        s.polylines.iter().filter(|l| l.source == "cloud").count()
    );
    for p in &cloud[0].points {
        assert!(
            (norm(&sub(p, &centre)) - 0.5).abs() < 0.02,
            "cloud section point {} from the axis",
            norm(&sub(p, &centre))
        );
    }

    let text = write_step(&f.model, "cylinder");
    let check = check_step(&text).expect("step");
    assert_eq!((check.solids, check.open_shells), (1, 1));
    assert_eq!(check.counts["CYLINDRICAL_SURFACE"], 1);
    assert_eq!(check.counts["CIRCLE"], 2);
    let flat = write_dxf(&section_dxf_lines(s));
    assert_eq!(check_dxf(&flat).expect("section dxf").polylines, s.polylines.len());
}

fn sphere_scene() -> Scene {
    let mut s = Scene::new(23);
    let r = 0.7;
    s.patch([-2., -2., 0.], [4., 0., 0.], [0., 4., 0.], 0.008, |_| false);
    let count = (4. * std::f64::consts::PI * r * r / (0.006 * 0.006)) as usize;
    for _ in 0..count {
        let n = unit(&[s.rng.gauss(), s.rng.gauss(), s.rng.gauss()]);
        if n[2] > -0.6 {
            s.push(add(&[0.2, -0.1, 1.0], &n, r), n);
        }
    }
    let n = s.points.len() / 30;
    s.outliers(n, [-2., -2., -0.3], [2., 2., 2.]);
    s
}

#[test]
fn sphere_is_recovered_within_its_sigmas() {
    let scene = sphere_scene();
    let f = fit(&scene, &[]);
    let spheres: Vec<_> = f
        .model
        .primitives
        .iter()
        .filter_map(|p| if let Primitive::Sphere(s) = p { Some(s) } else { None })
        .collect();
    assert_eq!(spheres.len(), 1, "{:?}", f.model.primitives.iter().map(|p| p.id()).collect::<Vec<_>>());
    let s = spheres[0];
    within("radius", s.radius, 0.7, s.sigma.radius, 4.);
    assert!(s.sigma.radius < 0.002, "radius sigma {}", s.sigma.radius);
    let off = norm(&sub(&s.center, &scene.place(&[0.2, -0.1, 1.0])));
    assert!(off <= 4. * s.sigma.center, "centre off {off}, sigma {}", s.sigma.center);
    assert!(s.coverage > 0.6 && s.rms < 2. * NOISE);
    assert!(!f.model.primitives.iter().any(|p| matches!(p, Primitive::Cylinder(_) | Primitive::Box(_))));
    let check = check_step(&write_step(&f.model, "sphere")).expect("step");
    assert_eq!(check.solids, 1);
    assert_eq!(check.counts["SPHERICAL_SURFACE"], 1);
    assert_eq!(check.counts["VERTEX_LOOP"], 1);
}

#[test]
fn clutter_is_rejected_not_fitted() {
    let mut s = Scene::new(3);
    s.outliers(150_000, [-1., -1., -1.], [1., 1., 1.]);
    for _ in 0..60_000 {
        let n = unit(&[s.rng.gauss(), s.rng.gauss(), s.rng.gauss()]);
        let r = 0.5 * (1. + 0.15 * (7. * n[0]).sin() * (5. * n[1]).cos() + 0.1 * (9. * n[2]).sin());
        s.push(add(&[3., 0., 0.], &n, r), n);
    }
    let f = fit(&s, &[]);
    assert!(
        f.model.primitives.is_empty(),
        "{:?}",
        f.model.primitives.iter().map(|p| p.id()).collect::<Vec<_>>()
    );
    assert!(f.model.unassigned_fraction > 0.999);
    check_step(&write_step(&f.model, "empty")).expect("step");
    check_dxf(&write_dxf(&dxf_lines(&f.model))).expect("dxf");
}

#[test]
fn exported_files_are_well_formed() {
    let scene = box_scene();
    let mut f = fit(&scene, &["up=0.2", "n=0,0,1,0.9"]);
    let dir = std::env::temp_dir().join(format!("sight-cad-test-{}", std::process::id()));
    export(&mut f, &dir, &ExportOptions { step: true, dxf: true, ply: true }).expect("export");

    let v: sight::json::Value =
        sight::json::from_str(&std::fs::read_to_string(dir.join("cad.json")).unwrap()).unwrap();
    assert_eq!(v["schema"], "sight.cad/1");
    assert_eq!(v["units"], "m");
    assert_eq!(v["frame"]["kind"], "local");
    assert_eq!(v["frame"]["up"].as_array().unwrap().len(), 3);
    assert_eq!(v["exports"]["step"]["path"], "cad.step");
    assert_eq!(v["exports"]["dxf"]["path"], "cad.dxf");
    let prims = v["primitives"].as_array().unwrap();
    let ids: Vec<&str> = prims.iter().map(|p| p["id"].as_str().unwrap()).collect();
    for p in prims {
        assert!(["plane", "cylinder", "sphere", "box"].contains(&p["type"].as_str().unwrap()));
        assert!(p["inliers"].as_u64().unwrap() > 0 && p["rms"].as_f64().unwrap() > 0.);
        assert!(p["sigma"].is_object());
        if p["type"] == "plane" {
            assert!(p["outline"]["outer"].as_array().unwrap().len() >= 3);
            assert_eq!(
                p["outline"]["outer"].as_array().unwrap().len(),
                p["outline3d"]["outer"].as_array().unwrap().len()
            );
        }
    }
    for r in v["relationships"].as_array().unwrap() {
        assert!(ids.contains(&r["a"].as_str().unwrap()) && ids.contains(&r["b"].as_str().unwrap()));
        assert!(r["deviation"].as_f64().unwrap() <= r["tolerance"].as_f64().unwrap());
    }
    for d in v["dimensions"].as_array().unwrap() {
        assert!(d["refs"].as_array().unwrap().iter().all(|r| ids.contains(&r.as_str().unwrap())));
        assert!(d["sigma"].as_f64().unwrap() > 0.);
    }
    assert_eq!(v["sections"].as_array().unwrap().len(), 2);
    let cut = v["sections"][0]["polylines"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["primitive"] == "box-1")
        .expect("box cut");
    assert_eq!(cut["closed"], true);
    assert_eq!(cut["points"].as_array().unwrap().len(), 4);
    assert_eq!(
        v["primitives"].as_array().unwrap().len(),
        to_json(&f.model).unwrap()["primitives"].as_array().unwrap().len()
    );

    let step = std::fs::read_to_string(dir.join("cad.step")).unwrap();
    let check = check_step(&step).expect("step");
    assert_eq!(check.solids, 1);
    assert_eq!(v["exports"]["step"]["entities"], check.entities);
    let last = check.entities;
    assert!(check_step(&step.replacen("#1)", &format!("#{})", last + 50), 1))
        .unwrap_err()
        .to_string()
        .contains("not defined"));
    let edge_loop = step.lines().find(|l| l.contains("EDGE_LOOP")).unwrap();
    let first = edge_loop.split("',(").nth(1).unwrap().split(',').next().unwrap();
    let broken = edge_loop.replacen(first, "#1", 1);
    assert!(check_step(&step.replace(edge_loop, &broken)).is_err());
    let dropped = edge_loop.replacen(&format!("{first},"), "", 1);
    assert!(check_step(&step.replace(edge_loop, &dropped)).unwrap_err().to_string().contains("not closed"));
    assert!(check_step(&step.replace("ENDSEC;\nEND-ISO-10303-21;", "END-ISO-10303-21;")).is_err());

    let dxf = std::fs::read_to_string(dir.join("cad.dxf")).unwrap();
    let check = check_dxf(&dxf).expect("dxf");
    assert!(
        check.polylines >= 8
            && check.layers.contains_key("BOX-1")
            && check.layers.contains_key("SECTION-1-MODEL")
    );
    assert!(check_dxf(&dxf.replacen("SEQEND", "VERTEX", 1)).is_err());
    assert!(check_dxf(&dxf[..dxf.len() - 8]).is_err());
    for s in v["exports"]["sectionDxf"].as_array().unwrap() {
        check_dxf(&std::fs::read_to_string(dir.join(s["path"].as_str().unwrap())).unwrap())
            .expect("section dxf");
    }
    let ply = std::fs::read(dir.join("cad-segments.ply")).unwrap();
    assert!(ply.starts_with(b"ply"));
    std::fs::remove_dir_all(&dir).ok();
}
