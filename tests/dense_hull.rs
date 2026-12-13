use sight::auto_types::{
    mask_candidates, CameraPose, FrameEntry, IngestedPacket, Intrinsics, MaskImage, SparseModel,
    Track3D,
};
use sight::dense::{DenseQuality, reconstruct_dense};
use sight::geom::{add, cross, dot, mul3, mv3, norm, rodrigues, sub, tr3, unit, V3};
use sight::hull::solve_silhouette_poses_and_hull;
use sight::image::{load, save_png, Img};
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn pose(frame: usize, center: V3, target: V3, f: f64, cx: f64, cy: f64) -> CameraPose {
    let look = unit(&sub(&target, &center));
    let right = unit(&cross(&look, &[0.0, 1.0, 0.0]));
    let down = cross(&look, &right);
    let r_w2c = std::array::from_fn(|k| [right, down, look][k / 3][k % 3]);
    CameraPose {
        frame_idx: frame,
        id: frame.to_string(),
        r_w2c,
        t_w2c: mv3(&r_w2c, &center).map(|v| -v),
        focal: f,
        cx,
        cy,
        registered: true,
        ..CameraPose::default()
    }
}

fn frame_entry(camera: &CameraPose, width: u32, height: u32) -> FrameEntry {
    FrameEntry {
        id: camera.id.clone(),
        width,
        height,
        ..FrameEntry::default()
    }
}

fn ray(camera: &CameraPose, x: u32, y: u32) -> V3 {
    mv3(
        &tr3(&camera.r_w2c),
        &[
            (f64::from(x) - camera.cx) / camera.focal,
            (f64::from(y) - camera.cy) / camera.focal,
            1.0,
        ],
    )
}

fn sphere_hit(center: V3, ray: V3, radius: f64) -> bool {
    let c = dot(&center, &center) - radius * radius;
    let b = dot(&center, &ray);
    b < 0.0 && b * b >= dot(&ray, &ray) * c
}

fn box_hit(center: V3, ray: V3, half: V3) -> bool {
    let mut first: f64 = 0.0;
    let mut last = f64::INFINITY;
    for k in 0..3 {
        if ray[k].abs() < 1e-12 {
            if center[k].abs() > half[k] {
                return false;
            }
            continue;
        }
        let a = (-half[k] - center[k]) / ray[k];
        let b = (half[k] - center[k]) / ray[k];
        first = first.max(a.min(b));
        last = last.min(a.max(b));
    }
    first <= last
}

fn masked_ring(
    count: usize,
    elevation: impl Fn(usize) -> f64,
    hit: impl Fn(V3, V3) -> bool,
) -> (IngestedPacket, SparseModel) {
    let (w, h) = (670, 590);
    let cameras: Vec<_> = (0..count)
        .map(|i| {
            let (s, c) = (i as f64 * TAU / count as f64).sin_cos();
            let elevation = elevation(i);
            pose(
                i,
                [s * elevation.cos(), elevation.sin(), c * elevation.cos()],
                [0.0; 3],
                860.0,
                333.2,
                292.8,
            )
        })
        .collect();
    let masks = cameras
        .iter()
        .map(|camera| {
            let center = camera.center();
            let foreground = (0..h)
                .flat_map(|y| (0..w).map(move |x| (x, y)))
                .map(|(x, y)| u8::from(hit(center, ray(camera, x, y))))
                .collect();
            Some(MaskImage {
                width: w,
                height: h,
                foreground,
            })
        })
        .collect();
    let packet = IngestedPacket {
        frames: cameras
            .iter()
            .map(|camera| frame_entry(camera, w, h))
            .collect(),
        masks,
        has_masks: true,
        ..IngestedPacket::default()
    };
    (
        packet,
        SparseModel {
            poses: cameras,
            ..SparseModel::default()
        },
    )
}

fn envelope(cloud: &sight::auto_types::DenseCloud) -> (f64, f64) {
    let mut y: Vec<_> = cloud.points.iter().map(|p| f64::from(p.xyz[1])).collect();
    y.sort_unstable_by(f64::total_cmp);
    let h = y[y.len() - 1 - y.len() / 1000] - y[y.len() / 1000];
    let mut span: f64 = 0.0;
    for i in 0..180 {
        let (s, c) = (i as f64 * TAU / 360.0).sin_cos();
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for p in &cloud.points {
            let x = c * f64::from(p.xyz[0]) + s * f64::from(p.xyz[2]);
            lo = lo.min(x);
            hi = hi.max(x);
        }
        span = span.max(hi - lo);
    }
    (h, span)
}

#[test]
fn silhouette_only_orbit_recovers_sphere() {
    let radius = 0.115;
    let (packet, expected) = masked_ring(36, |_| 0.0, |c, d| sphere_hit(c, d, radius));
    let intrinsics = &expected.poses[0];
    let mut estimated = SparseModel {
        poses: expected
            .poses
            .iter()
            .map(|p| CameraPose {
                frame_idx: p.frame_idx,
                id: p.id.clone(),
                focal: intrinsics.focal,
                cx: intrinsics.cx,
                cy: intrinsics.cy,
                ..CameraPose::default()
            })
            .collect(),
        ..SparseModel::default()
    };
    let hull = solve_silhouette_poses_and_hull(&packet, &mut estimated, None)
        .unwrap()
        .unwrap();
    assert_eq!(estimated.registered_count(), expected.poses.len());
    let origin = expected.poses[0].center();
    assert!(norm(&estimated.poses[0].center()) < 1e-9);
    for (result, truth) in estimated.poses.iter().zip(&expected.poses) {
        let center_error = norm(&sub(&result.center(), &sub(&truth.center(), &origin)));
        let trace: f64 = result
            .r_w2c
            .iter()
            .zip(&truth.r_w2c)
            .map(|(a, b)| a * b)
            .sum();
        let degrees = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            center_error < 0.012 && degrees < 1.0,
            "{}: {center_error}, {degrees}",
            result.frame_idx
        );
    }
    let (height, span) = envelope(&hull.cloud);
    assert!((height / (radius * 2.0) - 1.0).abs() < 0.01, "{height}");
    assert!((span / (radius * 2.0) - 1.0).abs() < 0.01, "{span}");
    assert!(hull.silhouette_iou > 0.95, "{}", hull.silhouette_iou);
    assert!(
        hull.cloud.points.len() >= 50_000,
        "{}",
        hull.cloud.points.len()
    );
    let center = [0.0, 0.0, -1.0];
    assert!(
        hull.cloud
            .points
            .iter()
            .filter(|p| {
                dot(
                    &sub(&p.xyz.map(f64::from), &center),
                    &p.normal.map(f64::from),
                ) > 0.0
            })
            .count()
            > hull.cloud.points.len() * 98 / 100
    );
}

#[test]
fn calibrated_box_with_small_mask_damage_keeps_crisp_dimensions() {
    let half = [0.195, 0.225, 0.147];
    let (mut packet, mut model) = masked_ring(
        24,
        |i| {
            if i % 2 == 0 {
                f64::asin(half[1])
            } else {
                -f64::asin(half[1])
            }
        },
        |c, d| box_hit(c, d, half),
    );
    let damaged = packet.masks[3].as_mut().unwrap();
    for y in 285..290 {
        for x in 330..335 {
            damaged.foreground[y * damaged.width as usize + x] = 0;
        }
    }
    let before = model.poses.clone();
    let hull = solve_silhouette_poses_and_hull(&packet, &mut model, None)
        .unwrap()
        .unwrap();
    for (actual, expected) in model.poses.iter().zip(&before) {
        assert_eq!(actual.r_w2c, expected.r_w2c);
        assert_eq!(actual.center(), expected.center());
    }
    let (height, span) = envelope(&hull.cloud);
    assert!((height / (2.0 * half[1]) - 1.0).abs() < 0.01, "{height}");
    assert!(
        (span / (2.0 * half[0].hypot(half[2])) - 1.0).abs() < 0.01,
        "{span}"
    );
    assert!(hull.silhouette_iou > 0.95, "{}", hull.silhouette_iou);
    assert!(
        hull.cloud.points.len() >= 50_000,
        "{}",
        hull.cloud.points.len()
    );
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn rotation_degrees(a: &CameraPose, b: &CameraPose) -> f64 {
    let trace: f64 = a.r_w2c.iter().zip(&b.r_w2c).map(|(x, y)| x * y).sum();
    ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees()
}

#[test]
fn partially_registered_orbit_aligns_recovered_views_to_sfm_frame() {
    let radius = 0.115;
    let (packet, truth) = masked_ring(36, |_| 0.0, |c, d| sphere_hit(c, d, radius));
    let scale = 2.3;
    let turn = rodrigues(&[0.31, -0.82, 0.47]);
    let shift = [0.4, -1.1, 2.7];
    let moved: Vec<_> = truth
        .poses
        .iter()
        .map(|p| {
            let center = add(&shift, &mv3(&turn, &p.center()), scale);
            let r_w2c = mul3(&p.r_w2c, &tr3(&turn));
            CameraPose {
                t_w2c: mv3(&r_w2c, &center).map(|v| -v),
                r_w2c,
                ..p.clone()
            }
        })
        .collect();
    let missing = [5, 6, 7, 19, 20, 31, 32];
    let mut estimated = SparseModel {
        poses: moved
            .iter()
            .map(|p| {
                if missing.contains(&p.frame_idx) {
                    CameraPose {
                        frame_idx: p.frame_idx,
                        id: p.id.clone(),
                        focal: p.focal,
                        cx: p.cx,
                        cy: p.cy,
                        ..CameraPose::default()
                    }
                } else {
                    p.clone()
                }
            })
            .collect(),
        ..SparseModel::default()
    };
    let hull = solve_silhouette_poses_and_hull(&packet, &mut estimated, None)
        .unwrap()
        .unwrap();
    assert_eq!(estimated.registered_count(), moved.len());
    for (result, expected) in estimated.poses.iter().zip(&moved) {
        let center_error = norm(&sub(&result.center(), &expected.center())) / scale;
        let degrees = rotation_degrees(result, expected);
        if missing.contains(&result.frame_idx) {
            assert!(
                center_error < 0.02 && degrees < 1.5,
                "{}: {center_error}, {degrees}",
                result.frame_idx
            );
        } else {
            assert!(
                center_error < 1e-9 && degrees < 1e-6,
                "{}: {center_error}, {degrees}",
                result.frame_idx
            );
        }
    }
    assert!(hull.silhouette_iou > 0.95, "{}", hull.silhouette_iou);
    assert!(estimated
        .notes
        .iter()
        .any(|n| n.starts_with("hull audit: 100.0%")));
}

#[test]
fn silhouette_only_tilted_orbit_keeps_its_elevation() {
    let tilt: f64 = 0.55;
    let (packet, expected) = masked_ring(36, |_| tilt, |c, d| box_hit(c, d, [0.07, 0.13, 0.05]));
    let mut estimated = SparseModel {
        poses: expected
            .poses
            .iter()
            .map(|p| CameraPose {
                frame_idx: p.frame_idx,
                id: p.id.clone(),
                focal: p.focal,
                cx: p.cx,
                cy: p.cy,
                ..CameraPose::default()
            })
            .collect(),
        ..SparseModel::default()
    };
    let hull = solve_silhouette_poses_and_hull(&packet, &mut estimated, None)
        .unwrap()
        .unwrap();
    assert_eq!(estimated.registered_count(), expected.poses.len());
    let centers: Vec<_> = estimated.poses.iter().map(|p| p.center()).collect();
    let mut normal = [0.0; 3];
    for k in 0..centers.len() {
        let a = sub(&centers[k], &centers[0]);
        let b = sub(&centers[(k + 9) % centers.len()], &centers[0]);
        let n = cross(&a, &b);
        let n = if dot(&n, &normal) < 0.0 {
            n.map(|v| -v)
        } else {
            n
        };
        normal = add(&normal, &n, 1.0);
    }
    let normal = unit(&normal);
    let mut elevations: Vec<_> = estimated
        .poses
        .iter()
        .map(|p| dot(&row_of(&p.r_w2c, 2), &normal).abs().asin())
        .collect();
    elevations.sort_unstable_by(f64::total_cmp);
    let median = elevations[elevations.len() / 2];
    assert!((median - tilt).abs() < 0.1, "{median}");
    assert!(hull.silhouette_iou > 0.9, "{}", hull.silhouette_iou);
}

fn row_of(m: &[f64; 9], k: usize) -> V3 {
    [m[3 * k], m[3 * k + 1], m[3 * k + 2]]
}

#[test]
fn patchmatch_recovers_masked_slanted_plane() {
    let tmp = Scratch(std::env::temp_dir().join(format!("sight-stereo-{}", std::process::id())));
    std::fs::create_dir_all(&tmp.0).unwrap();
    let mut packet = IngestedPacket {
        has_masks: true,
        ..IngestedPacket::default()
    };
    let mut model = SparseModel::default();
    let (w, h) = (150, 116);
    for (i, center_x) in [-0.38, 0.0, 0.41].into_iter().enumerate() {
        let camera = pose(
            i,
            [center_x, 0.0, 0.0],
            [center_x, 0.0, 1.0],
            160.0,
            75.3,
            55.2,
        );
        let center = camera.center();
        let mut image = Img::new(w as usize, h as usize, [90; 3]);
        let mut foreground = vec![0; w as usize * h as usize];
        for y in 0..h {
            for x in 0..w {
                let d = ray(&camera, x, y);
                let t = (3.0 + 0.16 * center[0]) / (d[2] - 0.16 * d[0]);
                let u = center[0] + d[0] * t;
                let v = center[1] + d[1] * t;
                if u.abs() < 0.88 && v.abs() < 0.72 {
                    let luminance = 125.0
                        + 34.0 * (u * 52.0 + v * 17.0).sin()
                        + 28.0 * (v * 38.0 - u * 10.0).cos()
                        + 40.0 * (u * 14.0 + v * 22.0).sin()
                        + 24.0 * ((u * u + v * v) * 90.0).cos();
                    image.set(
                        i64::from(x),
                        i64::from(y),
                        [luminance.clamp(0.0, 255.0) as u8; 3],
                    );
                    foreground[(y * w + x) as usize] = 1;
                }
            }
        }
        let path = tmp.0.join(format!("{i}.png"));
        save_png(&image, path.to_str().unwrap()).unwrap();
        packet.frames.push(FrameEntry {
            path,
            ..frame_entry(&camera, w, h)
        });
        packet.masks.push(Some(MaskImage {
            width: w,
            height: h,
            foreground,
        }));
        model.poses.push(camera);
    }
    for j in 0..8 {
        let x = j as f64 * 0.16 - 0.5;
        model.tracks.push(Track3D {
            xyz: [x, 0.0, 3.0 + 0.16 * x],
            obs: vec![(0, j), (1, j), (2, j)],
            ..Track3D::default()
        });
    }
    let cloud = reconstruct_dense(&packet, &model, DenseQuality::Standard).unwrap();
    assert!(cloud.points.len() > 900, "{}", cloud.points.len());
    let mut errors: Vec<_> = cloud
        .points
        .iter()
        .map(|p| {
            assert!(p.sigma_m.is_finite() && p.sigma_m > 0.0);
            for (pose, mask) in model.poses.iter().zip(&packet.masks) {
                let [u, v] = pose.project(&p.xyz.map(f64::from)).unwrap();
                assert!(mask
                    .as_ref()
                    .unwrap()
                    .is_foreground(u.round() as i64, v.round() as i64));
            }
            (f64::from(p.xyz[2]) - 3.0 - 0.16 * f64::from(p.xyz[0])).abs()
        })
        .collect();
    errors.sort_unstable_by(f64::total_cmp);
    assert!(
        errors[errors.len() / 2] < 0.012,
        "{}",
        errors[errors.len() / 2]
    );
    assert!(
        errors[errors.len() * 9 / 10] < 0.035,
        "{}",
        errors[errors.len() * 9 / 10]
    );
}

#[test]
#[ignore = "requires an optical packet directory in SIGHT_DEV_PACKET"]
fn dev_specimen() {
    let paths = std::env::var_os("SIGHT_DEV_PACKET").expect("set SIGHT_DEV_PACKET");
    for root in std::env::split_paths(&paths) {
        check_specimen(&root);
    }
}

fn check_specimen(root: &Path) {
    let raw = std::fs::read(root.join("intrinsics.json")).unwrap();
    let intrinsics =
        Intrinsics::from_contract_json(&serde_json::from_slice(&raw).unwrap()).unwrap();
    let mut paths: Vec<_> = std::fs::read_dir(root.join("frames"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.extension()
                .and_then(|v| v.to_str())
                .is_some_and(|v| matches!(v, "png" | "jpg" | "jpeg"))
        })
        .collect();
    paths.sort_unstable();
    let mut packet = IngestedPacket {
        has_masks: true,
        intrinsics: Some(intrinsics.clone()),
        ..IngestedPacket::default()
    };
    let mut model = SparseModel::default();
    for (i, path) in paths.into_iter().enumerate() {
        let id = path.file_stem().unwrap().to_string_lossy().into_owned();
        let mask = mask_candidates(&root.join("masks"), &path)
            .into_iter()
            .find(|p| p.is_file())
            .map(|path| {
                let img = load(path.to_str().unwrap()).unwrap();
                MaskImage {
                    width: img.w as u32,
                    height: img.h as u32,
                    foreground: img
                        .px
                        .chunks_exact(3)
                        .map(|rgb| u8::from(rgb.iter().any(|&v| v > 0)))
                        .collect(),
                }
            });
        packet.frames.push(FrameEntry {
            id: id.clone(),
            path,
            width: intrinsics.width,
            height: intrinsics.height,
            ..FrameEntry::default()
        });
        packet.masks.push(mask);
        model.poses.push(CameraPose {
            frame_idx: i,
            id,
            ..CameraPose::default()
        });
    }
    let start = Instant::now();
    let hull = solve_silhouette_poses_and_hull(&packet, &mut model, None)
        .unwrap()
        .expect("no hull");
    let wall = start.elapsed().as_secs_f64();
    let (height, span) = envelope(&hull.cloud);
    println!(
        "{} registered {}/{}; IoU {:.5}; vertices {}; wall {:.3} s; height {:.6}; span {:.6}",
        root.file_name().unwrap().to_string_lossy(),
        model.registered_count(),
        packet.frames.len(),
        hull.silhouette_iou,
        hull.cloud.points.len(),
        wall,
        height,
        span,
    );
    assert_eq!(
        model.registered_count(),
        packet.masks.iter().filter(|m| m.is_some()).count()
    );
    assert!(hull.cloud.points.len() >= 50_000);
    if std::env::var_os("SIGHT_DEV_STEREO").is_some() {
        let start = Instant::now();
        let stereo = reconstruct_dense(&packet, &model, DenseQuality::Standard).unwrap();
        println!(
            "stereo after silhouette registration, {} points in {:.3} s",
            stereo.points.len(),
            start.elapsed().as_secs_f64(),
        );
    }
}
