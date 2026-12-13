use sight::auto_types::{
    CameraPose, DenseCloud, FrameEntry, IngestedPacket, MaskImage, SparseModel, Track3D,
};
use sight::dense::{DenseQuality, reconstruct_dense, reconstruct_dense_with_hull};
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
    let coarse = reconstruct_dense(&coarse_packet, &coarse_model, DenseQuality::Standard).unwrap();
    let (packet, model) = render(surface, (480, 384), &root);
    let full = reconstruct_dense(&packet, &model, DenseQuality::Standard).unwrap();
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
fn quality_presets_trade_detail_for_work() {
    let root = Scratch(std::env::temp_dir().join(format!("sight-mvs-quality-{}", std::process::id())));
    std::fs::create_dir_all(&root.0).unwrap();
    let (packet, model) = render(Surface::Plane, (960, 768), &root);
    let clouds = [DenseQuality::Draft, DenseQuality::Standard, DenseQuality::High]
        .map(|quality| reconstruct_dense(&packet, &model, quality).unwrap());
    let counts = clouds.each_ref().map(|cloud| cloud.points.len());
    let errors = clouds.each_ref().map(|cloud| accuracy(cloud, Surface::Plane, &packet, &model));
    eprintln!("draft, standard, high: {counts:?} {errors:?}");
    assert!(counts[0] * 5 < counts[1] * 4 && counts[1] * 5 < counts[2] * 4, "{counts:?}");
    assert!(errors.iter().all(|e| e.1 < 0.012), "{errors:?}");
    assert!(errors[2].1 <= errors[0].1, "{errors:?}");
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
    let (cloud, note) = reconstruct_dense_with_hull(&packet, &model, &hull, DenseQuality::Standard).unwrap();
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
    let (cloud, note) = reconstruct_dense_with_hull(&packet, &model, &hull, DenseQuality::Standard).unwrap();
    assert_eq!(parse_specimen_fallback(&note), hull.cloud.points.len());
    assert_eq!(hull.cloud.kind, "visual hull");
    assert_eq!(cloud.kind, "visual hull");
    assert_eq!(cloud.points.len(), hull.cloud.points.len());
    assert_eq!(cloud.faces, hull.cloud.faces);
}

fn rgb_texture([x, y, z]: V3) -> [u8; 3] {
    let lum = 126.0
        + 22.0 * (47.0 * x + 19.0 * y + 41.0 * z).sin()
        + 24.0 * (21.0 * x - 37.0 * y + 29.0 * z).cos()
        + 14.0 * (97.0 * (x * x + 0.7 * y * y + 0.3 * z * z)).sin();
    let r = lum
        + 34.0 * (31.0 * x - 53.0 * y + 17.0 * z).sin()
        + 18.0 * (63.0 * x + 23.0 * y - 11.0 * z).cos();
    let g = lum
        + 32.0 * (27.0 * x + 43.0 * y - 35.0 * z).cos()
        + 16.0 * (-41.0 * x + 59.0 * y + 19.0 * z).sin();
    let b = lum
        - 30.0 * (37.0 * x + 13.0 * y + 49.0 * z).sin()
        + 20.0 * (53.0 * x - 29.0 * y + 31.0 * z).cos();
    [
        r.clamp(8.0, 248.0) as u8,
        g.clamp(8.0, 248.0) as u8,
        b.clamp(8.0, 248.0) as u8,
    ]
}

fn cloud_diagonal(cloud: &DenseCloud) -> f64 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &cloud.points {
        for k in 0..3 {
            let v = f64::from(p.xyz[k]);
            lo[k] = lo[k].min(v);
            hi[k] = hi[k].max(v);
        }
    }
    norm(&sub(&hi, &lo))
}

fn parse_specimen_fallback(note: &str) -> usize {
    let after_plus = note.split(" + ").nth(1).unwrap_or("");
    after_plus
        .split_whitespace()
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(usize::MAX)
}

fn silhouette_consistency(
    cloud: &DenseCloud,
    packet: &IngestedPacket,
    model: &SparseModel,
) -> f64 {
    let mut ok = 0usize;
    for p in &cloud.points {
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
            ok += 1;
        }
    }
    ok as f64 / cloud.points.len().max(1) as f64
}

fn dome_camera_focal(
    frame_idx: usize,
    az: f64,
    elev: f64,
    size: (usize, usize),
    focal: f64,
) -> CameraPose {
    let mut cam = dome_camera(frame_idx, az, elev, size);
    cam.focal = focal;
    cam
}

#[test]
fn sub_inch_steep_slanted_plane_precision() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "sight-subinch-plane-{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&root.0).unwrap();
    let size = (480usize, 384usize);
    let sx = 0.58_f64;
    let sy = -0.36_f64;
    let z0 = 2.5_f64;
    let inv_norm = 1.0 / (1.0 + sx * sx + sy * sy).sqrt();
    let n_true = [-sx * inv_norm, -sy * inv_norm, inv_norm];
    let mut packet = IngestedPacket::default();
    let mut model = SparseModel::default();
    for (i, (cx, cy)) in [
        (-0.62, 0.10),
        (-0.40, -0.09),
        (-0.18, 0.08),
        (0.01, -0.11),
        (0.21, 0.09),
        (0.43, -0.07),
        (0.64, 0.07),
    ]
    .into_iter()
    .enumerate()
    {
        let center = [cx, cy, 0.0];
        let forward = unit(&sub(&[0.0, 0.0, z0], &center));
        let right = unit(&cross(&[0.0, 1.0, 0.0], &forward));
        let down = cross(&forward, &right);
        let r_w2c = std::array::from_fn(|k| [right, down, forward][k / 3][k % 3]);
        let cam = CameraPose {
            frame_idx: i,
            id: i.to_string(),
            r_w2c,
            t_w2c: mv3(&r_w2c, &center).map(|v| -v),
            focal: 520.0,
            cx: (size.0 - 1) as f64 * 0.5,
            cy: (size.1 - 1) as f64 * 0.5,
            registered: true,
            ..CameraPose::default()
        };
        let inv = tr3(&cam.r_w2c);
        let mut image = Img::new(size.0, size.1, [16, 24, 32]);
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
                let denom = ray[2] - sx * ray[0] - sy * ray[1];
                if denom.abs() > 1e-9 {
                    let depth = (z0 + sx * center[0] + sy * center[1] - center[2]) / denom;
                    if depth > 0.2 {
                        let pt = std::array::from_fn(|k| center[k] + depth * ray[k]);
                        image.set(x as i64, y as i64, rgb_texture(pt));
                    }
                }
            }
        }
        let path = root.0.join(format!("p-{i}.png"));
        save_png(&image, path.to_str().unwrap()).unwrap();
        packet.frames.push(FrameEntry {
            id: cam.id.clone(),
            path,
            width: size.0 as u32,
            height: size.1 as u32,
            ..FrameEntry::default()
        });
        packet.masks.push(None);
        model.poses.push(cam);
    }
    for (i, x) in [-0.72, -0.52, -0.32, -0.12, 0.12, 0.32, 0.52, 0.72]
        .into_iter()
        .enumerate()
    {
        let y = 0.28 * if i % 2 == 0 { 1.0 } else { -1.0 };
        model.tracks.push(Track3D {
            xyz: [x, y, z0 + sx * x + sy * y],
            obs: (0..model.poses.len()).map(|v| (v, i)).collect(),
            ..Track3D::default()
        });
    }
    let cloud = reconstruct_dense(&packet, &model, DenseQuality::Standard).unwrap();
    assert!(
        cloud.points.len() > 80_000,
        "only {} points",
        cloud.points.len()
    );
    let diag = cloud_diagonal(&cloud);
    let mut dists = Vec::with_capacity(cloud.points.len());
    let mut angles = Vec::with_capacity(cloud.points.len());
    for p in &cloud.points {
        let xyz = p.xyz.map(f64::from);
        let n = p.normal.map(f64::from);
        assert!((norm(&n) - 1.0).abs() < 1e-5);
        dists.push((xyz[2] - z0 - sx * xyz[0] - sy * xyz[1]).abs() * inv_norm);
        angles.push(dot(&n, &n_true).abs().clamp(0.0, 1.0).acos().to_degrees());
    }
    dists.sort_unstable_by(f64::total_cmp);
    angles.sort_unstable_by(f64::total_cmp);
    let med_d = dists[dists.len() / 2];
    let p90_d = dists[dists.len() * 9 / 10];
    let med_a = angles[angles.len() / 2];
    eprintln!(
        "steep_plane: {} pts, diag={diag:.3}, med={med_d:.6} ({:.4}%), p90={p90_d:.6}, norm_med={med_a:.2}deg",
        cloud.points.len(),
        100.0 * med_d / diag
    );
    assert!(med_d / diag < 0.0002, "med/diag={}", med_d / diag);
    assert!(med_d < 0.0005, "med_d={med_d}");
    assert!(p90_d < 0.0012, "p90_d={p90_d}");
    assert!(med_a < 2.0, "med_a={med_a}");
}

#[test]
fn sub_inch_curved_surface_zero_shrinkage() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "sight-subinch-sphere-{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&root.0).unwrap();
    let size = (480usize, 384usize);
    let s_center = [0.0, 0.0, 2.6];
    let s_radius = 0.80_f64;
    let mut packet = IngestedPacket {
        has_masks: true,
        ..IngestedPacket::default()
    };
    let mut model = SparseModel::default();
    for (i, (cx, cy)) in [
        (-0.62, 0.09),
        (-0.40, -0.10),
        (-0.18, 0.07),
        (0.02, -0.12),
        (0.22, 0.10),
        (0.44, -0.08),
        (0.65, 0.06),
    ]
    .into_iter()
    .enumerate()
    {
        let center = [cx, cy, 0.0];
        let forward = unit(&sub(&s_center, &center));
        let right = unit(&cross(&[0.0, 1.0, 0.0], &forward));
        let down = cross(&forward, &right);
        let r_w2c = std::array::from_fn(|k| [right, down, forward][k / 3][k % 3]);
        let cam = CameraPose {
            frame_idx: i,
            id: i.to_string(),
            r_w2c,
            t_w2c: mv3(&r_w2c, &center).map(|v| -v),
            focal: 520.0,
            cx: (size.0 - 1) as f64 * 0.5,
            cy: (size.1 - 1) as f64 * 0.5,
            registered: true,
            ..CameraPose::default()
        };
        let inv = tr3(&cam.r_w2c);
        let mut image = Img::new(size.0, size.1, [10, 30, 80]);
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
                let off = sub(&center, &s_center);
                let a = dot(&ray, &ray);
                let b = dot(&off, &ray);
                let disc = b * b - a * (dot(&off, &off) - s_radius * s_radius);
                if disc > 0.0 {
                    let t = (-b - disc.sqrt()) / a;
                    if t > 0.0 {
                        let pt = std::array::from_fn(|k| center[k] + t * ray[k]);
                        image.set(x as i64, y as i64, rgb_texture(pt));
                        foreground[y * size.0 + x] = 1;
                    }
                }
            }
        }
        let path = root.0.join(format!("c-{i}.png"));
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
    }
    let cloud = reconstruct_dense(&packet, &model, DenseQuality::Standard).unwrap();
    assert!(
        cloud.points.len() > 60_000,
        "only {} points",
        cloud.points.len()
    );
    let mut abs_errs = Vec::with_capacity(cloud.points.len());
    let mut signed_errs = Vec::with_capacity(cloud.points.len());
    let mut angles = Vec::with_capacity(cloud.points.len());
    for p in &cloud.points {
        let xyz = p.xyz.map(f64::from);
        let n = p.normal.map(f64::from);
        assert!((norm(&n) - 1.0).abs() < 1e-5);
        let rel = sub(&xyz, &s_center);
        let r = norm(&rel);
        let err = r - s_radius;
        abs_errs.push(err.abs());
        signed_errs.push(err);
        angles.push(
            dot(&n, &unit(&rel))
                .abs()
                .clamp(0.0, 1.0)
                .acos()
                .to_degrees(),
        );
    }
    abs_errs.sort_unstable_by(f64::total_cmp);
    signed_errs.sort_unstable_by(f64::total_cmp);
    angles.sort_unstable_by(f64::total_cmp);
    let med_abs = abs_errs[abs_errs.len() / 2];
    let p90_abs = abs_errs[abs_errs.len() * 9 / 10];
    let med_signed = signed_errs[signed_errs.len() / 2];
    let med_ang = angles[angles.len() / 2];
    let diam = 2.0 * s_radius;
    eprintln!(
        "curved_sphere: {} pts, med_abs={med_abs:.6} ({:.4}% diam), p90={p90_abs:.6}, signed_bias={med_signed:+.6}, norm_med={med_ang:.2}deg",
        cloud.points.len(),
        100.0 * med_abs / diam
    );
    assert!(med_abs / diam < 0.0003, "med_abs/diam={}", med_abs / diam);
    assert!(med_abs < 0.0005, "med_abs={med_abs}");
    assert!(p90_abs < 0.0012, "p90_abs={p90_abs}");
    assert!(
        med_signed.abs() < 0.00035,
        "radial shrinkage bias {med_signed}"
    );
    assert!(med_ang < 2.0, "med_ang={med_ang}");
}

#[test]
fn sub_inch_concave_bowl_precision() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "sight-subinch-bowl-{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&root.0).unwrap();
    let size = (420usize, 350usize);
    let focal = 620.0_f64;
    let mut packet = IngestedPacket {
        has_masks: true,
        ..IngestedPacket::default()
    };
    let mut model = SparseModel::default();
    let mut idx = 0usize;
    for elev in [0.35_f64, 0.85_f64] {
        for k in 0..14 {
            let az = k as f64 * TAU / 14.0 + if elev > 0.5 { 0.12 } else { 0.0 };
            let cam = dome_camera_focal(idx, az, elev, size, focal);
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
                        image.set(x as i64, y as i64, rgb_texture(pt.map(|v| v * 3.2)));
                        foreground[y * size.0 + x] = 1;
                    }
                }
            }
            let path = root.0.join(format!("b-{idx:03}.png"));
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
    let hull = solve_silhouette_poses_and_hull(&packet, &mut model, None)
        .unwrap()
        .unwrap();
    let (cloud, note) = reconstruct_dense_with_hull(&packet, &model, &hull, DenseQuality::Standard).unwrap();
    let fallback = parse_specimen_fallback(&note);
    let r_out = 0.24_f64;
    let cav_center = [0.0, 0.20, 0.0];
    let cav_r = 0.26_f64;
    let rim_y = 0.06_f64;
    let mut all_errs = Vec::with_capacity(cloud.points.len());
    let mut cav_errs = Vec::new();
    for p in &cloud.points {
        let xyz = p.xyz.map(f64::from);
        let d_out = (norm(&xyz) - r_out).abs();
        let d_cav = (norm(&sub(&xyz, &cav_center)) - cav_r).abs();
        all_errs.push(d_out.min(d_cav));
        let rad_xz = xyz[0].hypot(xyz[2]);
        if rad_xz < 0.16 && xyz[1] < rim_y - 0.02 && xyz[1] > -0.10 {
            cav_errs.push(d_cav);
        }
    }
    all_errs.sort_unstable_by(f64::total_cmp);
    cav_errs.sort_unstable_by(f64::total_cmp);
    let med_all = all_errs[all_errs.len() / 2];
    let p90_all = all_errs[all_errs.len() * 9 / 10];
    let med_cav = cav_errs[cav_errs.len() / 2];
    let p90_cav = cav_errs[cav_errs.len() * 9 / 10];
    let sil = silhouette_consistency(&cloud, &packet, &model);
    let fb_frac = fallback as f64 / cloud.points.len().max(1) as f64;
    eprintln!(
        "concave_bowl: {} pts ({fallback} fb={:.1}%), cav_pts={}, med_all={med_all:.6}, p90_all={p90_all:.6}, med_cav={med_cav:.6}, p90_cav={p90_cav:.6}, sil={sil:.4} | {note}",
        cloud.points.len(),
        100.0 * fb_frac,
        cav_errs.len()
    );
    assert!(cloud.points.len() > 20_000, "only {} pts", cloud.points.len());
    assert!(cav_errs.len() > cloud.points.len() / 12, "too few cavity pts {}", cav_errs.len());
    assert!(sil >= 0.99, "sil={sil}");
    assert!(med_all < 0.0005, "med_all={med_all}");
    assert!(med_cav < 0.0005, "med_cav={med_cav}");
    assert!(p90_cav < 0.0010, "p90_cav={p90_cav}");
    assert!(fb_frac < 0.12, "fallback frac {fb_frac}");
}

#[derive(Clone, Copy)]
struct Aabb {
    lo: V3,
    hi: V3,
}

impl Aabb {
    fn ray_hit(self, o: V3, d: V3) -> Option<f64> {
        let mut tmin = 0.0_f64;
        let mut tmax = f64::INFINITY;
        for k in 0..3 {
            if d[k].abs() < 1e-12 {
                if o[k] < self.lo[k] || o[k] > self.hi[k] {
                    return None;
                }
            } else {
                let inv = 1.0 / d[k];
                let mut t0 = (self.lo[k] - o[k]) * inv;
                let mut t1 = (self.hi[k] - o[k]) * inv;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                tmin = tmin.max(t0);
                tmax = tmax.min(t1);
                if tmin > tmax {
                    return None;
                }
            }
        }
        (tmin > 1e-6).then_some(tmin)
    }

    fn contains_strict(self, p: V3, eps: f64) -> bool {
        p[0] > self.lo[0] + eps
            && p[0] < self.hi[0] - eps
            && p[1] > self.lo[1] + eps
            && p[1] < self.hi[1] - eps
            && p[2] > self.lo[2] + eps
            && p[2] < self.hi[2] - eps
    }

    fn outside_dist(self, p: V3) -> f64 {
        let dx = (self.lo[0] - p[0]).max(0.0).max(p[0] - self.hi[0]);
        let dy = (self.lo[1] - p[1]).max(0.0).max(p[1] - self.hi[1]);
        let dz = (self.lo[2] - p[2]).max(0.0).max(p[2] - self.hi[2]);
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

fn lattice_boxes() -> Vec<Aabb> {
    let l = 0.21_f64;
    let t = 0.028_f64;
    let m = 0.011_f64;
    let mut boxes = Vec::with_capacity(16);
    for &sy in &[-1.0_f64, 1.0] {
        for &sz in &[-1.0_f64, 1.0] {
            let (y0, y1) = if sy < 0.0 { (-l, -l + t) } else { (l - t, l) };
            let (z0, z1) = if sz < 0.0 { (-l, -l + t) } else { (l - t, l) };
            boxes.push(Aabb { lo: [-l, y0, z0], hi: [l, y1, z1] });
        }
    }
    for &sx in &[-1.0_f64, 1.0] {
        for &sz in &[-1.0_f64, 1.0] {
            let (x0, x1) = if sx < 0.0 { (-l, -l + t) } else { (l - t, l) };
            let (z0, z1) = if sz < 0.0 { (-l, -l + t) } else { (l - t, l) };
            boxes.push(Aabb { lo: [x0, -l, z0], hi: [x1, l, z1] });
        }
    }
    for &sx in &[-1.0_f64, 1.0] {
        for &sy in &[-1.0_f64, 1.0] {
            let (x0, x1) = if sx < 0.0 { (-l, -l + t) } else { (l - t, l) };
            let (y0, y1) = if sy < 0.0 { (-l, -l + t) } else { (l - t, l) };
            boxes.push(Aabb { lo: [x0, y0, -l], hi: [x1, y1, l] });
        }
    }
    for &s in &[-1.0_f64, 1.0] {
        let (a0, a1) = if s < 0.0 { (-l, -l + t) } else { (l - t, l) };
        boxes.push(Aabb { lo: [-m, -l, a0], hi: [m, l, a1] });
        boxes.push(Aabb { lo: [a0, -l, -m], hi: [a1, l, m] });
    }
    boxes
}

fn lattice_hit(center: V3, ray: V3, boxes: &[Aabb]) -> Option<V3> {
    let mut best = f64::INFINITY;
    for b in boxes {
        if let Some(t) = b.ray_hit(center, ray) {
            if t < best {
                best = t;
            }
        }
    }
    best.is_finite()
        .then(|| std::array::from_fn(|k| center[k] + best * ray[k]))
}

fn lattice_surface_error(p: V3, boxes: &[Aabb]) -> f64 {
    let mut min_out = f64::INFINITY;
    let mut inside_any = false;
    for b in boxes {
        let d = b.outside_dist(p);
        if d == 0.0 {
            inside_any = true;
            break;
        }
        if d < min_out {
            min_out = d;
        }
    }
    if !inside_any {
        return min_out;
    }
    let mut best = f64::INFINITY;
    for (idx, b) in boxes.iter().enumerate() {
        if b.outside_dist(p) > 0.0 {
            continue;
        }
        for axis in 0..3 {
            for &face in &[b.lo[axis], b.hi[axis]] {
                let d = (p[axis] - face).abs();
                if d >= best {
                    continue;
                }
                let mut q = p;
                q[axis] = face;
                let occluded = boxes
                    .iter()
                    .enumerate()
                    .any(|(j, other)| j != idx && other.contains_strict(q, 1e-6));
                if !occluded {
                    best = d;
                }
            }
        }
    }
    best
}

#[test]
fn sub_inch_thin_open_lattice_precision() {
    let root = Scratch(std::env::temp_dir().join(format!(
        "sight-subinch-lattice-{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&root.0).unwrap();
    let boxes = lattice_boxes();
    let size = (420usize, 350usize);
    let focal = 620.0_f64;
    let mut packet = IngestedPacket {
        has_masks: true,
        ..IngestedPacket::default()
    };
    let mut model = SparseModel::default();
    let mut idx = 0usize;
    for elev in [0.28_f64, 0.78_f64] {
        for k in 0..14 {
            let az = k as f64 * TAU / 14.0 + if elev > 0.5 { 0.11 } else { 0.0 };
            let cam = dome_camera_focal(idx, az, elev, size, focal);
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
                    if let Some(pt) = lattice_hit(center, ray, &boxes) {
                        image.set(x as i64, y as i64, rgb_texture(pt.map(|v| v * 3.5)));
                        foreground[y * size.0 + x] = 1;
                    }
                }
            }
            let path = root.0.join(format!("l-{idx:03}.png"));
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
    let hull = solve_silhouette_poses_and_hull(&packet, &mut model, None)
        .unwrap()
        .unwrap();
    let (cloud, note) = reconstruct_dense_with_hull(&packet, &model, &hull, DenseQuality::Standard).unwrap();
    let fallback = parse_specimen_fallback(&note);
    let void_half = 0.145_f64;
    let mut errs = Vec::with_capacity(cloud.points.len());
    let mut void_pts = 0usize;
    for p in &cloud.points {
        let xyz = p.xyz.map(f64::from);
        errs.push(lattice_surface_error(xyz, &boxes));
        if xyz[0].abs() < void_half && xyz[1].abs() < void_half && xyz[2].abs() < void_half {
            void_pts += 1;
        }
    }
    errs.sort_unstable_by(f64::total_cmp);
    let med = errs[errs.len() / 2];
    let p90 = errs[errs.len() * 9 / 10];
    let sil = silhouette_consistency(&cloud, &packet, &model);
    let void_frac = void_pts as f64 / cloud.points.len().max(1) as f64;
    let fb_frac = fallback as f64 / cloud.points.len().max(1) as f64;
    eprintln!(
        "thin_lattice: {} pts ({fallback} fb={:.1}%), med={med:.6}, p90={p90:.6}, void={void_pts} ({:.2}%), sil={sil:.4} | {note}",
        cloud.points.len(),
        100.0 * fb_frac,
        100.0 * void_frac
    );
    assert!(cloud.points.len() > 8_000, "only {} pts", cloud.points.len());
    assert!(sil >= 0.99, "sil={sil}");
    assert!(med < 0.0008, "med={med}");
    assert!(p90 < 0.0025, "p90={p90}");
    assert!(void_frac < 0.002, "open void leak {void_frac}");
    assert!(fb_frac < 0.10, "fallback frac {fb_frac}");
}
