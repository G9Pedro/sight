//! Prints what `src/cad_tests.blood` asserts.
use sight::auto_types::DensePoint;
use sight::cad::dxf::{check_dxf, write_dxf};
use sight::cad::step::{check_step, write_edge_box, write_step};
use sight::cad::{dxf_lines, export, fit_cloud, to_json, BoxPrim, BoxSigma, CadOptions, ExportOptions};
use sight::geom::{add, cross, mv3, norm, rodrigues, unit, Rng, M3, V3};
use sight::json::Value;

const DIR: &str = "/tmp/sight_cad_tests";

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

fn clutter_scene() -> Scene {
    let mut s = Scene::new(3);
    s.outliers(150_000, [-1., -1., -1.], [1., 1., 1.]);
    for _ in 0..60_000 {
        let n = unit(&[s.rng.gauss(), s.rng.gauss(), s.rng.gauss()]);
        let r = 0.5 * (1. + 0.15 * (7. * n[0]).sin() * (5. * n[1]).cos() + 0.1 * (9. * n[2]).sin());
        s.push(add(&[3., 0., 0.], &n, r), n);
    }
    s
}
fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}
fn pairs<K: std::fmt::Display, V: std::fmt::Display>(it: impl Iterator<Item = (K, V)>) -> String {
    it.map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(",")
}
fn line(name: &str, value: String) {
    println!("{name}\t{value}");
}
/// The STEP header carries the wall clock.
fn untimed(step: &str) -> String {
    step.lines().filter(|l| !l.starts_with("FILE_NAME")).map(|l| format!("{l}\n")).collect()
}
fn keep(name: &str, text: &str) {
    std::fs::write(format!("{DIR}/{name}"), text).unwrap();
    line(name, format!("{} {}", text.len(), fnv(text.as_bytes())));
}
fn without_timings(mut v: Value) -> String {
    v.as_object_mut().unwrap().remove("timings");
    sight::json::to_string(&v).unwrap()
}
fn scene(name: &str, s: Scene, sections: &[&str]) {
    let bits: Vec<u8> = s
        .points
        .iter()
        .flat_map(|p| p.xyz.iter().chain(&p.normal).flat_map(|v| v.to_bits().to_le_bytes()))
        .collect();
    line(&format!("{name}.points"), format!("{} {}", s.points.len(), fnv(&bits)));
    let opts = CadOptions {
        sections: sections.iter().map(|s| s.to_string()).collect(),
        units: "m".into(),
        frame_kind: "local".into(),
        ..Default::default()
    };
    let mut f = fit_cloud(&s.points, &opts).expect("fit");
    let dir = std::path::PathBuf::from(format!("{DIR}/{name}"));
    export(&mut f, &dir, &ExportOptions { step: true, dxf: true, ply: true }).expect("export");
    keep(&format!("{name}.model"), &without_timings(to_json(&f.model).unwrap()));
    let step = write_step(&f.model, name);
    keep(&format!("{name}.step"), &untimed(&step));
    let c = check_step(&step).unwrap();
    line(&format!("{name}.check"), format!("{} {} {} {}", c.entities, c.solids, c.open_shells, pairs(c.counts.iter())));
    keep(&format!("{name}.dxf"), &write_dxf(&dxf_lines(&f.model)));
    let d = check_dxf(&write_dxf(&dxf_lines(&f.model))).unwrap();
    line(&format!("{name}.dxfcheck"), format!("{} {} {} {}", d.polylines, d.vertices, d.closed, pairs(d.layers.iter())));
    let v: Value = sight::json::from_str(&std::fs::read_to_string(dir.join("cad.json")).unwrap()).unwrap();
    for s in v["exports"]["sectionDxf"].as_array().into_iter().flatten() {
        let p = s["path"].as_str().unwrap();
        keep(&format!("{name}.{p}"), &std::fs::read_to_string(dir.join(p)).unwrap());
    }
    let ply = std::fs::read(dir.join("cad-segments.ply")).unwrap();
    line(&format!("{name}.ply"), format!("{} {}", ply.len(), fnv(&ply)));
    let mut v = v;
    v.as_object_mut().unwrap().remove("timings");
    let text = sight::json::to_string(&v).unwrap();
    std::fs::write(format!("{DIR}/{name}.json"), &text).unwrap();
    line(&format!("{name}.json"), format!("{} {}", text.len(), fnv(text.as_bytes())));
}
fn edge_box() {
    let part = BoxPrim {
        id: "edge-fit".into(),
        inliers: 360,
        source_points: 0,
        rms: 0.,
        color: [160; 3],
        center: [0.001, -0.002, 0.0005],
        axes: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        size: [0.24, 0.18, 0.08],
        faces: vec![],
        bounds: Default::default(),
        squareness_deg: 0.,
        sigma: BoxSigma { size: [0.0005, 0.0006, 0.0015], center: 0.0004, axes_deg: 0. },
    };
    keep("bored.step", &untimed(&write_edge_box(part.clone(), Some(0.032))));
    keep("solid.step", &untimed(&write_edge_box(part, None)));
}

fn main() {
    let _ = std::fs::remove_dir_all(DIR);
    std::fs::create_dir(DIR).unwrap();
    for x in [0.0001220703125f64, 1.000000005, 0.0002441406250, -2.5, 123456.7890625] {
        line("e8", format!("{x} {:.8e}", x));
    }
    line("plus", format!("{:?}", "+5".parse::<usize>()));
    edge_box();
    let start = std::time::Instant::now();
    scene("box", box_scene(), &[]);
    eprintln!("box {:?}", start.elapsed());
    scene("boxcut", box_scene(), &["up=0.2", "n=0,0,1,0.9"]);
    scene("cylinder", cylinder_scene(), &["up=0.75"]);
    scene("sphere", sphere_scene(), &[]);
    scene("clutter", clutter_scene(), &[]);
    eprintln!("all {:?}", start.elapsed());
}
