//! Prints what `src/dense_tests.blood` asserts: digests of dense clouds reconstructed from scenes
//! drawn with arithmetic only, so both programs see the same pictures.
use sight::auto_types::{
    CameraPose, DenseCloud, DensePoint, FrameEntry, IngestedPacket, MaskImage, SparseModel, Track3D,
    VisualHull,
};
use sight::dense::{reconstruct_dense, reconstruct_dense_with_hull, DenseQuality};
use sight::geom::{cross, dot, mv3, sub, tr3, unit, V3};
use sight::image::{save_png, Img};
use std::time::Instant;

const CENTER: V3 = [0.0, 0.0, 2.7];
const RADIUS: f64 = 0.83;

fn tri(t: f64) -> f64 {
    let t = t * 0.159;
    (t - t.floor() - 0.5).abs() * 4.0 - 1.0
}

fn texture([x, y, z]: V3) -> [u8; 3] {
    let v = 125.0
        + 24.0 * tri(51.0 * x + 12.0 * y + 48.0 * z)
        + 30.0 * tri(17.0 * x - 34.0 * y + 32.0 * z)
        + 23.0 * tri(38.0 * x - 56.0 * y + 28.0 * z)
        + 22.0 * tri(19.0 * x + 11.0 * y - 13.0 * z)
        + 14.0 * tri(124.0 * (x * x + 0.6 * y * y + 0.1 * z * z));
    let g = v + 20.0 * tri(27.0 * x + 43.0 * y - 35.0 * z);
    let b = v - 15.0 * tri(37.0 * x + 13.0 * y + 49.0 * z);
    [v.clamp(0.0, 255.0) as u8, g.clamp(0.0, 255.0) as u8, b.clamp(0.0, 255.0) as u8]
}

fn camera(i: usize, center: V3, size: (usize, usize)) -> CameraPose {
    let forward = unit(&sub(&CENTER, &center));
    let right = unit(&cross(&[0.0, 1.0, 0.0], &forward));
    let down = cross(&forward, &right);
    let r_w2c = std::array::from_fn(|k| [right, down, forward][k / 3][k % 3]);
    CameraPose {
        frame_idx: i,
        id: i.to_string(),
        r_w2c,
        t_w2c: mv3(&r_w2c, &center).map(|v| -v),
        focal: 520.0 * ((size.0 - 1) as f64 / 479.0),
        cx: (size.0 - 1) as f64 * 0.5,
        cy: (size.1 - 1) as f64 * 0.5,
        registered: true,
        ..CameraPose::default()
    }
}

fn render(sphere: bool, size: (usize, usize)) -> (IngestedPacket, SparseModel) {
    let mut packet = IngestedPacket { has_masks: sphere, ..IngestedPacket::default() };
    let mut model = SparseModel::default();
    let dir = std::env::temp_dir().join(format!("sight-oracle-dense-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let rig = [(-0.63, 0.09), (-0.41, -0.10), (-0.19, 0.07), (0.02, -0.13), (0.22, 0.11), (0.45, -0.08), (0.66, 0.06)];
    for (i, (x, y)) in rig.into_iter().enumerate() {
        let center = [x, y, 0.0];
        let camera = camera(i, center, size);
        let inverse = tr3(&camera.r_w2c);
        let mut image = Img::new(size.0, size.1, [12, 54, 120]);
        let mut foreground = vec![0; size.0 * size.1];
        for y in 0..size.1 {
            for x in 0..size.0 {
                let ray = mv3(
                    &inverse,
                    &[(x as f64 - camera.cx) / camera.focal, (y as f64 - camera.cy) / camera.focal, 1.0],
                );
                let depth = if sphere {
                    let offset = sub(&center, &CENTER);
                    let b = dot(&offset, &ray);
                    let a = dot(&ray, &ray);
                    let d = b * b - a * (dot(&offset, &offset) - RADIUS * RADIUS);
                    if d <= 0.0 {
                        continue;
                    }
                    (-b - d.sqrt()) / a
                } else {
                    (2.7 + 0.23 * center[0] - 0.13 * center[1] - center[2])
                        / (ray[2] - 0.23 * ray[0] + 0.13 * ray[1])
                };
                if depth > 0.0 {
                    let p: V3 = std::array::from_fn(|k| center[k] + depth * ray[k]);
                    image.set(x as i64, y as i64, texture(p));
                    foreground[y * size.0 + x] = 1;
                }
            }
        }
        let path = dir.join(format!("{}-{i}-{}.png", size.0, sphere));
        save_png(&image, path.to_str().unwrap()).unwrap();
        packet.frames.push(FrameEntry {
            id: camera.id.clone(),
            path,
            width: size.0 as u32,
            height: size.1 as u32,
            ..FrameEntry::default()
        });
        packet.masks.push(sphere.then_some(MaskImage {
            width: size.0 as u32,
            height: size.1 as u32,
            foreground,
        }));
        model.poses.push(camera);
    }
    if !sphere {
        for (i, x) in [-0.76, -0.58, -0.31, -0.13, 0.14, 0.34, 0.58, 0.76].into_iter().enumerate() {
            let y = 0.26 * if i % 2 == 0 { 1.0 } else { -1.0 };
            model.tracks.push(Track3D {
                xyz: [x, y, 2.7 + 0.23 * x - 0.13 * y],
                obs: (0..model.poses.len()).map(|view| (view, i)).collect(),
                ..Track3D::default()
            });
        }
    }
    (packet, model)
}

/// A cube of `n` x `n` cells a face, pushed out to the sphere.
fn ball(n: usize) -> VisualHull {
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for face in 0..6 {
        let axis = face / 2;
        let side = if face % 2 == 0 { -1.0 } else { 1.0 };
        let base = points.len() as u32;
        for j in 0..=n {
            for i in 0..=n {
                let mut q = [0.0; 3];
                q[axis] = side;
                q[(axis + 1) % 3] = 2.0 * i as f64 / n as f64 - 1.0;
                q[(axis + 2) % 3] = 2.0 * j as f64 / n as f64 - 1.0;
                let u = unit(&q);
                points.push(DensePoint {
                    xyz: std::array::from_fn(|k| (CENTER[k] + RADIUS * u[k]) as f32),
                    normal: std::array::from_fn(|k| u[k] as f32),
                    rgb: [128; 3],
                    sigma_m: 0.01,
                });
            }
        }
        for j in 0..n as u32 {
            for i in 0..n as u32 {
                let a = base + j * (n as u32 + 1) + i;
                let b = a + n as u32 + 1;
                faces.push([a, a + 1, b + 1]);
                faces.push([a, b + 1, b]);
            }
        }
    }
    VisualHull {
        cloud: DenseCloud { points, faces, kind: "visual hull".into() },
        silhouette_iou: 0.97,
        voxel_size_m: 2.0 * RADIUS / n as f64,
    }
}

fn digest(cloud: &DenseCloud) -> String {
    let mut h: u64 = 14695981039346656037;
    let mut eat = |w: u32| h = (h ^ u64::from(w)).wrapping_mul(1099511628211);
    for p in &cloud.points {
        for v in p.xyz.iter().chain(&p.normal) {
            eat(v.to_bits());
        }
        for v in p.rgb {
            eat(u32::from(v));
        }
        eat(p.sigma_m.to_bits());
    }
    for f in &cloud.faces {
        for &v in f {
            eat(v);
        }
    }
    format!("{} {} {h} {}", cloud.points.len(), cloud.faces.len(), cloud.kind)
}

/// Sines and cosines at the angles the refinement draws, then over every reduction quadrant.
fn angles() -> u64 {
    let mut h: u64 = 14695981039346656037;
    let mut eat = |a: f32| {
        for v in [a.sin(), a.cos()] {
            h = (h ^ u64::from(std::hint::black_box(v).to_bits())).wrapping_mul(1099511628211);
        }
    };
    let mut rng = sight::geom::Rng::new(5);
    for _ in 0..2_000_000 {
        eat((rng.next_f64() * std::f64::consts::PI) as f32);
    }
    h
}

fn main() {
    println!("angles {}", angles());
    let bench = std::env::args().nth(1).as_deref() == Some("bench");
    let size = if bench { (480, 384) } else { (192, 160) };
    for sphere in [false, true] {
        let (packet, model) = render(sphere, size);
        let at = Instant::now();
        let cloud = reconstruct_dense(&packet, &model, DenseQuality::Standard).unwrap();
        eprintln!("sphere={sphere} {:?}", at.elapsed());
        println!("sphere={sphere} {}", digest(&cloud));
        if sphere {
            let at = Instant::now();
            let (cloud, note) =
                reconstruct_dense_with_hull(&packet, &model, &ball(24), DenseQuality::Standard).unwrap();
            eprintln!("hull {:?}", at.elapsed());
            println!("hull {} | {note}", digest(&cloud));
        }
    }
}
