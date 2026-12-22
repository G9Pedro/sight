//! Prints the lines that `src/mesh_tests.blood` asserts.
use sight::auto_types::{DenseCloud, DensePoint};
use sight::mesh::*;
use sight::mesh_simplify::decimate;

fn eat(h: &mut u64, v: u32) {
    *h = (*h ^ v as u64).wrapping_mul(1099511628211);
}

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn gauss(&mut self) -> f64 {
        let mut s = 0.0;
        for _ in 0..12 {
            s += self.unit();
        }
        s - 6.0
    }
}

fn point(p: [f64; 3], n: [f64; 3], rgb: [u8; 3]) -> DensePoint {
    DensePoint { xyz: p.map(|v| v as f32), normal: n.map(|v| v as f32), rgb, sigma_m: 0.0 }
}

fn sphere(count: usize, noise: f64, seed: u64) -> Vec<DensePoint> {
    let mut rng = Rng(seed);
    let mut out = Vec::new();
    while out.len() < count {
        let q = [0; 3].map(|_| 2.0 * rng.unit() - 1.0);
        let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        if l > 1.0 || l < 0.1 {
            continue;
        }
        let n = [q[0] / l, q[1] / l, q[2] / l];
        let d = 1.0 + noise * rng.gauss();
        out.push(point([n[0] * d, n[1] * d, n[2] * d], n, if n[0] > 0.0 { [220, 40, 30] } else { [30, 40, 220] }));
    }
    out
}

fn turned(p: [f64; 3]) -> [f64; 3] {
    let q = [p[0] * 0.8 - p[1] * 0.6, p[0] * 0.6 + p[1] * 0.8, p[2]];
    [q[0], q[1] * 0.96 - q[2] * 0.28, q[1] * 0.28 + q[2] * 0.96]
}

fn boxed(count: usize, noise: f64, seed: u64) -> Vec<DensePoint> {
    let mut rng = Rng(seed);
    let h = [1.0, 0.6, 0.4];
    (0..count)
        .map(|i| {
            let axis = i % 3;
            let sign = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
            let mut p = [0.0; 3];
            let mut n = [0.0; 3];
            for k in 0..3 {
                p[k] = if k == axis { sign * h[k] + noise * rng.gauss() } else { (2.0 * rng.unit() - 1.0) * h[k] };
            }
            n[axis] = sign;
            point(turned(p), turned(n), [180, 170, 150])
        })
        .collect()
}

fn plane(count: usize, noise: f64, seed: u64) -> Vec<DensePoint> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|_| point([rng.unit(), rng.unit(), noise * rng.gauss()], [0.0, 0.0, 1.0], [90, 160, 60]))
        .collect()
}

fn digest(m: &Mesh) -> String {
    let mut h = 14695981039346656037u64;
    for v in &m.positions {
        v.iter().for_each(|x| eat(&mut h, x.to_bits()));
    }
    let p = h;
    for v in &m.normals {
        v.iter().for_each(|x| eat(&mut h, x.to_bits()));
    }
    for v in &m.colors {
        v.iter().for_each(|x| eat(&mut h, *x as u32));
    }
    let a = h;
    for v in &m.triangles {
        v.iter().for_each(|x| eat(&mut h, *x));
    }
    format!("{} {} {p} {a} {h}", m.positions.len(), m.triangles.len())
}

fn run(name: &str, cloud: &[DensePoint], opt: MeshOptions) -> Option<Mesh> {
    match reconstruct(cloud, &opt) {
        Ok((mesh, stats)) => {
            let mut v = stats.to_json();
            v.as_object_mut().unwrap().remove("seconds");
            println!("{name} {}", digest(&mesh));
            println!("{name} stats {v}");
            Some(mesh)
        }
        Err(e) => {
            println!("{name} err {e}");
            None
        }
    }
}

fn main() {
    let ball = sphere(20_000, 0.004, 7);
    let full = run("sphere", &ball, MeshOptions::default()).unwrap();
    for target in [2000usize, 300, 4] {
        let mut m = full.clone();
        decimate(&mut m, target);
        println!("decimate{target} {}", digest(&m));
    }
    let mut bare = full.clone();
    bare.normals.clear();
    bare.colors.clear();
    decimate(&mut bare, 1000);
    println!("bare {}", digest(&bare));
    run("target", &ball, MeshOptions { target_triangles: Some(2000), ..Default::default() });
    run("box", &boxed(30_000, 0.003, 11), MeshOptions::default());
    let sheet = run("plane", &plane(15_000, 0.002, 3), MeshOptions::default()).unwrap();
    let mut m = sheet.clone();
    decimate(&mut m, 400);
    println!("sheet400 {}", digest(&m));
    let mut specks = sphere(15_000, 0.003, 5);
    let mut rng = Rng(9);
    for _ in 0..200 {
        specks.push(point([3.0 + 0.05 * rng.unit(), 0.05 * rng.unit(), 0.001 * rng.gauss()], [0.0, 0.0, 1.0], [255; 3]));
    }
    specks.push(point([f64::NAN, 0.0, 0.0], [0.0, 0.0, 1.0], [1, 2, 3]));
    run("specks", &specks, MeshOptions::default());
    run("voxel", &specks, MeshOptions { voxel: Some(0.1), ..Default::default() });
    run("depth", &specks, MeshOptions { depth: Some(5), ..Default::default() });
    run("tuned", &specks, MeshOptions { points_per_voxel: 2.0, levels: 2, min_density: 0.5, min_component: 4, ..Default::default() });
    run("four", &ball[..4], MeshOptions::default());
    let flat: Vec<DensePoint> = ball.iter().map(|p| DensePoint { normal: [0.0; 3], ..*p }).collect();
    run("flat", &flat, MeshOptions::default());
    run("none", &[], MeshOptions::default());
    run("tiny", &ball, MeshOptions { voxel: Some(1e-7), ..Default::default() });
    run("huge", &ball, MeshOptions { voxel: Some(100.0), ..Default::default() });

    let cloud = DenseCloud {
        points: full.positions.iter().take(50).map(|&xyz| DensePoint { xyz, normal: [0.0; 3], rgb: [9, 8, 7], sigma_m: 0.0 }).collect(),
        faces: (0..80u32).map(|i| [i % 50, (i * 3 + 1) % 50, (i * 7 + 2) % 53]).collect(),
        kind: "ply".into(),
    };
    println!("faces {}", digest(&from_faces(&cloud)));

    let cases: &[&[(&str, Option<&str>)]] = &[
        &[],
        &[("voxel", Some("0.05")), ("levels", Some("99")), ("target-tris", Some("10")), ("density", Some("3")), ("trim", Some("0")), ("min-component", Some("5"))],
        &[("depth", Some("7")), ("levels", Some("0"))],
        &[("voxel", Some("0"))],
        &[("voxel", Some("-1"))],
        &[("voxel", Some("inf"))],
        &[("voxel", Some("1")), ("depth", Some("3"))],
        &[("depth", Some("x"))],
        &[("target-tris", Some("-3"))],
        &[("density", Some("nan"))],
        &[("trim", None)],
    ];
    for case in cases {
        let flags = case.iter().map(|(k, v)| (k.to_string(), v.map(str::to_string))).collect();
        match options_from_flags(&flags) {
            Ok(o) => println!(
                "flags {:?} {:?} {} {} {} {} {:?}",
                o.voxel, o.depth, o.points_per_voxel, o.levels, o.min_density, o.min_component, o.target_triangles
            ),
            Err(e) => println!("flags err {e}"),
        }
    }
    let flags = [("out".to_string(), None)].into_iter().collect();
    println!("cli err {}", run_cli("x.ply", &flags).unwrap_err());
}
