use sight::auto_types::{
    CameraPose, DenseCloud, FrameEntry, IngestedPacket, MaskImage, SparseModel, Track3D,
};
use sight::dense::reconstruct_dense;
use sight::geom::{cross, dot, mv3, norm, sub, tr3, unit, V3};
use sight::image::{save_png, Img};
use std::path::PathBuf;

const CENTER: V3 = [0.0, 0.0, 2.7];
const SPHERE_RADIUS: f64 = 0.83;

#[derive(Clone, Copy)]
enum Surface {
    Plane,
    Sphere,
}

impl Surface {
    fn hit(self, center: V3, ray: V3) -> Option<V3> {
        let depth = match self {
            Self::Plane => {
                (2.7 + 0.23 * center[0] - 0.13 * center[1] - center[2])
                    / (ray[2] - 0.23 * ray[0] + 0.13 * ray[1])
            }
            Self::Sphere => {
                let offset = sub(&center, &CENTER);
                let b = dot(&offset, &ray);
                let a = dot(&ray, &ray);
                let discriminant = b * b - a * (dot(&offset, &offset) - SPHERE_RADIUS.powi(2));
                if discriminant <= 0.0 {
                    return None;
                }
                (-b - discriminant.sqrt()) / a
            }
        };
        (depth > 0.0).then(|| std::array::from_fn(|k| center[k] + depth * ray[k]))
    }

    fn error(self, point: V3) -> f64 {
        match self {
            Self::Plane => {
                (point[2] - 2.7 - 0.23 * point[0] + 0.13 * point[1]).abs()
                    / (1.0_f64 + 0.23_f64.powi(2) + 0.13_f64.powi(2)).sqrt()
            }
            Self::Sphere => (norm(&sub(&point, &CENTER)) - SPHERE_RADIUS).abs(),
        }
    }
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn camera(frame_idx: usize, center: V3, size: (usize, usize), scale: f64) -> CameraPose {
    let forward = unit(&sub(&CENTER, &center));
    let right = unit(&cross(&[0.0, 1.0, 0.0], &forward));
    let down = cross(&forward, &right);
    let r_w2c = std::array::from_fn(|k| [right, down, forward][k / 3][k % 3]);
    CameraPose {
        frame_idx,
        id: frame_idx.to_string(),
        r_w2c,
        t_w2c: mv3(&r_w2c, &center).map(|v| -v),
        focal: 520.0 * scale,
        cx: (size.0 - 1) as f64 * 0.5,
        cy: (size.1 - 1) as f64 * 0.5,
        registered: true,
        ..CameraPose::default()
    }
}

fn texture([x, y, z]: V3) -> [u8; 3] {
    let value = 125.0
        + 24.0 * (51.0 * x + 12.0 * y + 48.0 * z).sin()
        + 30.0 * (17.0 * x - 34.0 * y + 32.0 * z).cos()
        + 23.0 * (38.0 * x - 56.0 * y + 28.0 * z).sin()
        + 22.0 * (19.0 * x + 11.0 * y - 13.0 * z).cos()
        + 14.0 * (124.0 * (x * x + 0.6 * y * y + 0.1 * z * z)).sin();
    [value.clamp(0.0, 255.0) as u8; 3]
}

fn render(surface: Surface, size: (usize, usize), root: &Scratch) -> (IngestedPacket, SparseModel) {
    let has_masks = matches!(surface, Surface::Sphere);
    let mut packet = IngestedPacket {
        has_masks,
        ..IngestedPacket::default()
    };
    let mut model = SparseModel::default();
    let scale = (size.0 - 1) as f64 / 479.0;
    for (i, (x, y)) in [
        (-0.63, 0.09),
        (-0.41, -0.10),
        (-0.19, 0.07),
        (0.02, -0.13),
        (0.22, 0.11),
        (0.45, -0.08),
        (0.66, 0.06),
    ]
    .into_iter()
    .enumerate()
    {
        let center = [x, y, 0.0];
        let camera = camera(i, center, size, scale);
        let inverse = tr3(&camera.r_w2c);
        let mut image = Img::new(size.0, size.1, [12, 54, 120]);
        let mut foreground = vec![0; size.0 * size.1];
        for y in 0..size.1 {
            for x in 0..size.0 {
                let ray = mv3(
                    &inverse,
                    &[
                        (x as f64 - camera.cx) / camera.focal,
                        (y as f64 - camera.cy) / camera.focal,
                        1.0,
                    ],
                );
                if let Some(point) = surface.hit(center, ray) {
                    image.set(x as i64, y as i64, texture(point));
                    foreground[y * size.0 + x] = 1;
                }
            }
        }
        let path = root.0.join(format!("{}-{i}.png", size.0));
        save_png(&image, path.to_str().unwrap()).unwrap();
        packet.frames.push(FrameEntry {
            id: camera.id.clone(),
            path,
            width: size.0 as u32,
            height: size.1 as u32,
            ..FrameEntry::default()
        });
        packet.masks.push(has_masks.then_some(MaskImage {
            width: size.0 as u32,
            height: size.1 as u32,
            foreground,
        }));
        model.poses.push(camera);
    }
    if !has_masks {
        for (i, x) in [-0.76, -0.58, -0.31, -0.13, 0.14, 0.34, 0.58, 0.76]
            .into_iter()
            .enumerate()
        {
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

fn accuracy(
    cloud: &DenseCloud,
    surface: Surface,
    packet: &IngestedPacket,
    model: &SparseModel,
) -> (f64, f64) {
    assert!(
        cloud.points.len() > 500,
        "only {} points",
        cloud.points.len()
    );
    let mut errors = Vec::with_capacity(cloud.points.len());
    for p in &cloud.points {
        assert!(p.sigma_m.is_finite() && p.sigma_m > 0.0);
        assert!((norm(&p.normal.map(f64::from)) - 1.0).abs() < 1e-5);
        let xyz = p.xyz.map(f64::from);
        if packet.has_masks {
            for (pose, mask) in model.poses.iter().zip(&packet.masks) {
                let mask = mask.as_ref().unwrap();
                if let Some([u, v]) = pose.project(&xyz) {
                    let (x, y) = (u.round() as i64, v.round() as i64);
                    if (0..i64::from(mask.width)).contains(&x)
                        && (0..i64::from(mask.height)).contains(&y)
                    {
                        assert!(mask.is_foreground(x, y));
                    }
                }
            }
        }
        errors.push(surface.error(xyz));
    }
    errors.sort_unstable_by(f64::total_cmp);
    (errors[errors.len() / 2], errors[errors.len() * 9 / 10])
}

fn compare(surface: Surface, name: &str, p90_limit: f64) {
    let root =
        Scratch(std::env::temp_dir().join(format!("sight-mvs-{name}-{}", std::process::id())));
    std::fs::create_dir_all(&root.0).unwrap();
    let (coarse_packet, coarse_model) = render(surface, (160, 128), &root);
    let coarse = reconstruct_dense(&coarse_packet, &coarse_model).unwrap();
    let (packet, model) = render(surface, (480, 384), &root);
    let full = reconstruct_dense(&packet, &model).unwrap();
    let a = accuracy(&coarse, surface, &coarse_packet, &coarse_model);
    let b = accuracy(&full, surface, &packet, &model);
    eprintln!(
        "{name}, coarse {} {:?}, full {} {:?}",
        coarse.points.len(),
        a,
        full.points.len(),
        b
    );
    assert!(full.points.len() > coarse.points.len() * 2);
    assert!(
        b.0 < a.0 && b.1 < a.1 && b.1 < p90_limit,
        "coarse {a:?}, full {b:?}"
    );
}

#[test]
fn finer_levels_improve_textured_plane() {
    compare(Surface::Plane, "plane", 0.012);
}

#[test]
fn finer_levels_improve_masked_sphere_without_sparse_tracks() {
    compare(Surface::Sphere, "sphere", 0.015);
}
