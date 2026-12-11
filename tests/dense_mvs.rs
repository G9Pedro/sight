use sight::auto_types::{
    CameraPose, DenseCloud, FrameEntry, IngestedPacket, MaskImage, SparseModel, Track3D,
};
use sight::dense::{reconstruct_dense, reconstruct_dense_with_hull};
use sight::geom::{cross, dot, mv3, norm, sub, tr3, unit, V3};
use sight::hull::solve_silhouette_poses_and_hull;
use sight::image::{save_png, Img};
use std::f64::consts::TAU;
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

fn bowl_hit(center: V3, ray: V3) -> Option<(V3, bool)> {
    let r_out = 0.24_f64;
    let rim_y = 0.06_f64;
    let cav_center = [0.0, 0.20, 0.0];
    let cav_r = 0.26_f64;
    let aa = dot(&ray, &ray);
    let b = dot(&center, &ray);
    let c = dot(&center, &center) - r_out * r_out;
    let disc = b * b - aa * c;
    if disc <= 0.0 {
        return None;
    }
    let sd = disc.sqrt();
    let t0 = (-b - sd) / aa;
    let t1 = (-b + sd) / aa;
    if t1 <= 0.0 {
        return None;
    }
    let mut best_t = f64::INFINITY;
    let mut best_cav = false;
    for t in [t0, t1] {
        if t > 0.0 {
            let p = std::array::from_fn(|k| center[k] + t * ray[k]);
            if p[1] <= rim_y + 1e-6 && norm(&sub(&p, &cav_center)) >= cav_r - 1e-6 {
                if t < best_t {
                    best_t = t;
                    best_cav = false;
                }
            }
        }
    }
    let oc = sub(&center, &cav_center);
    let bc = dot(&oc, &ray);
    let cc = dot(&oc, &oc) - cav_r * cav_r;
    let dc = bc * bc - aa * cc;
    if dc > 0.0 {
        let sdc = dc.sqrt();
        for t in [(-bc - sdc) / aa, (-bc + sdc) / aa] {
            if t > 0.0 {
                let p = std::array::from_fn(|k| center[k] + t * ray[k]);
                if p[1] <= rim_y + 1e-6 && norm(&p) <= r_out + 1e-6 {
                    if t < best_t {
                        best_t = t;
                        best_cav = true;
                    }
                }
            }
        }
    }
    if best_t.is_finite() {
        Some((
            std::array::from_fn(|k| center[k] + best_t * ray[k]),
            best_cav,
        ))
    } else {
        None
    }
}

fn dome_camera(frame_idx: usize, az: f64, elev: f64, size: (usize, usize)) -> CameraPose {
    let (sa, ca) = az.sin_cos();
    let (se, ce) = elev.sin_cos();
    let center = [ce * sa, se, ce * ca];
    let forward = unit(&sub(&[0.0, 0.0, 0.0], &center));
    let right = unit(&cross(&forward, &[0.0, 1.0, 0.0]));
    let down = cross(&forward, &right);
    let r_w2c = std::array::from_fn(|k| [right, down, forward][k / 3][k % 3]);
    CameraPose {
        frame_idx,
        id: format!("{frame_idx:03}"),
        r_w2c,
        t_w2c: mv3(&r_w2c, &center).map(|v| -v),
        focal: 520.0,
        cx: (size.0 - 1) as f64 * 0.5,
        cy: (size.1 - 1) as f64 * 0.5,
        registered: true,
        ..CameraPose::default()
    }
}

fn render_specimen(
    root: &Scratch,
    textured: bool,
) -> (IngestedPacket, SparseModel) {
    let size = (360usize, 300usize);
    let mut packet = IngestedPacket {
        has_masks: true,
        ..IngestedPacket::default()
    };
    let mut model = SparseModel::default();
    let mut idx = 0usize;
    for elev in [0.35_f64, 0.85_f64] {
        for k in 0..14 {
            let az = k as f64 * TAU / 14.0 + if elev > 0.5 { 0.12 } else { 0.0 };
            let cam = dome_camera(idx, az, elev, size);
            let center = cam.center();
            let inv = tr3(&cam.r_w2c);
            let mut image = Img::new(size.0, size.1, [0, 0, 0]);
            let mut foreground = vec![0u8; size.0 * size.1];
            for y in 0..size.1 {
                for x in 0..size.0 {
                    let ray = mv3(
                        &inv,
                        &[
                            (x as f64 - cam.cx) / cam.focal,
                            (y as f64 - cam.cy) / cam.focal,
                            1.0,
                        ],
                    );
                    if let Some((pt, _)) = bowl_hit(center, ray) {
                        let rgb = if textured {
                            texture(pt.map(|v| v * 3.0))
                        } else {
                            [110, 110, 110]
                        };
                        image.set(x as i64, y as i64, rgb);
                        foreground[y * size.0 + x] = 1;
                    }
                }
            }
            let path = root.0.join(format!("s-{idx:03}.png"));
            save_png(&image, path.to_str().unwrap()).unwrap();
            packet.frames.push(FrameEntry {
                id: cam.id.clone(),
                path,
                width: size.0 as u32,
                height: size.1 as u32,
                ..FrameEntry::default()
            });
            packet.masks.push(Some(MaskImage {
                width: size.0 as u32,
                height: size.1 as u32,
                foreground,
            }));
            model.poses.push(cam);
            idx += 1;
        }
    }
    (packet, model)
}

#[test]
fn specimen_hull_guided_mvs_recovers_textured_concavity() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "sight-specimen-cavity-{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&root.0).unwrap();
    let (packet, mut model) = render_specimen(&root, true);
    let hull = solve_silhouette_poses_and_hull(&packet, &mut model, None)
        .unwrap()
        .unwrap();
    let (cloud, note) = reconstruct_dense_with_hull(&packet, &model, &hull).unwrap();
    assert!(!note.is_empty());
    assert!(cloud.points.len() > 2_000, "only {} points", cloud.points.len());
    assert_eq!(cloud.kind, "dense MVS");
    let cav_center = [0.0, 0.20, 0.0];
    let cav_r = 0.26_f64;
    let rim_y = 0.06_f64;
    let mut interior_pts = 0usize;
    let mut sil_ok_pts = 0usize;
    let mut cav_errors = Vec::new();
    for p in &cloud.points {
        assert!(p.xyz.iter().all(|v| v.is_finite()));
        assert!(p.sigma_m.is_finite() && p.sigma_m > 0.0);
        let n_len = norm(&p.normal.map(f64::from));
        assert!((n_len - 1.0).abs() < 1e-3, "normal len {n_len}");
        let xyz = p.xyz.map(f64::from);
        let mut in_frame = 0usize;
        let mut in_mask = 0usize;
        for (pose, mask) in model.poses.iter().zip(&packet.masks) {
            let mask = mask.as_ref().unwrap();
            if let Some([u, v]) = pose.project(&xyz) {
                let x = u.round() as i64;
                let y = v.round() as i64;
                if x >= 0 && y >= 0 && x < i64::from(mask.width) && y < i64::from(mask.height) {
                    in_frame += 1;
                    let mut hit = false;
                    for dy in -2..=2 {
                        for dx in -2..=2 {
                            if mask.is_foreground(x + dx, y + dy) {
                                hit = true;
                            }
                        }
                    }
                    if hit {
                        in_mask += 1;
                    }
                }
            }
        }
        if in_frame > 0 && in_mask * 100 >= in_frame * 95 {
            sil_ok_pts += 1;
        }
        let rad_xz = xyz[0].hypot(xyz[2]);
        if rad_xz < 0.16 && xyz[1] < rim_y - 0.02 && xyz[1] > -0.10 {
            interior_pts += 1;
            cav_errors.push((norm(&sub(&xyz, &cav_center)) - cav_r).abs());
        }
    }
    let sil_frac = sil_ok_pts as f64 / cloud.points.len() as f64;
    assert!(sil_frac >= 0.99, "silhouette consistency {sil_frac}");
    assert!(
        interior_pts > cloud.points.len() / 20,
        "too few interior cavity points: {interior_pts}/{}",
        cloud.points.len()
    );
    cav_errors.sort_unstable_by(f64::total_cmp);
    let med_err = cav_errors[cav_errors.len() / 2];
    assert!(med_err < 0.015, "cavity median error {med_err}");
}

#[test]
fn specimen_hull_guided_mvs_falls_back_on_textureless_object() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "sight-specimen-fallback-{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&root.0).unwrap();
    let (packet, mut model) = render_specimen(&root, false);
    let hull = solve_silhouette_poses_and_hull(&packet, &mut model, None)
        .unwrap()
        .unwrap();
    let (cloud, note) = reconstruct_dense_with_hull(&packet, &model, &hull).unwrap();
    assert!(!note.is_empty());
    assert_eq!(cloud.points.len(), hull.cloud.points.len());
}
