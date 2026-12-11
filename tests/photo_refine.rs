use sight::auto_types::{CameraPose, FeatureSet, FrameEntry, IngestedPacket, MaskImage};
use sight::features::{detect, load_gray};
use sight::geom::{cross, dot, mul3, mv3, norm, rodrigues, sub, tr3, unit, M3, V3};
use sight::image::{save_png, Img};
use sight::photo::refine_silhouette_poses;
use std::f64::consts::{PI, TAU};
use std::path::PathBuf;

fn make_pose(frame: usize, center: V3, target: V3, f: f64, cx: f64, cy: f64) -> CameraPose {
    let look = unit(&sub(&target, &center));
    let up_ref = [0.0, 0.0, 1.0];
    let right = unit(&cross(&look, &up_ref));
    let down = cross(&look, &right);
    let r_w2c = std::array::from_fn(|k| [right, down, look][k / 3][k % 3]);
    CameraPose {
        frame_idx: frame,
        id: format!("{frame:03}"),
        r_w2c,
        t_w2c: mv3(&r_w2c, &center).map(|v| -v),
        focal: f,
        cx,
        cy,
        registered: true,
        ..CameraPose::default()
    }
}

fn rotate_about(pose: &CameraPose, axis: &V3, angle: f64) -> CameraPose {
    let r_rot = rodrigues(&[axis[0] * angle, axis[1] * angle, axis[2] * angle]);
    let c_new = mv3(&r_rot, &pose.center());
    let r_new = mul3(&pose.r_w2c, &tr3(&r_rot));
    let mut out = pose.clone();
    out.r_w2c = r_new;
    out.t_w2c = mv3(&r_new, &c_new).map(|v| -v);
    out
}

fn texture_at(p: V3) -> u8 {
    let (x, y, z) = (p[0], p[1], p[2]);
    let mut val = 0.5_f64;
    let freqs = [
        (17.0, 23.0, 19.0, 0.22),
        (31.0, -29.0, 37.0, 0.18),
        (-47.0, 41.0, 53.0, 0.15),
        (67.0, 71.0, -61.0, 0.12),
        (97.0, -89.0, 83.0, 0.08),
    ];
    for &(fx, fy, fz, amp) in &freqs {
        val += amp * (fx * x + fy * y + fz * z).sin() * (fy * x - fz * y + fx * z).cos();
    }
    let gx = ((x * 24.0).floor() as i32).wrapping_mul(73856093);
    let gy = ((y * 24.0).floor() as i32).wrapping_mul(19349663);
    let gz = ((z * 24.0).floor() as i32).wrapping_mul(83492791);
    let h = ((gx ^ gy ^ gz) & 255) as f64 / 255.0 - 0.5;
    val += 0.28 * h;
    (val.clamp(0.05, 0.95) * 255.0).round() as u8
}

fn ellipsoid_hit(origin: V3, dir: V3, radii: V3) -> Option<(V3, V3)> {
    let o = [origin[0] / radii[0], origin[1] / radii[1], origin[2] / radii[2]];
    let d = [dir[0] / radii[0], dir[1] / radii[1], dir[2] / radii[2]];
    let a = dot(&d, &d);
    let b = dot(&o, &d);
    let c = dot(&o, &o) - 1.0;
    let disc = b * b - a * c;
    if disc < 0.0 {
        return None;
    }
    let t = (-b - disc.sqrt()) / a;
    if t <= 1e-6 {
        return None;
    }
    let p = [origin[0] + t * dir[0], origin[1] + t * dir[1], origin[2] + t * dir[2]];
    let n = unit(&[
        p[0] / (radii[0] * radii[0]),
        p[1] / (radii[1] * radii[1]),
        p[2] / (radii[2] * radii[2]),
    ]);
    Some((p, n))
}

fn box_hit(origin: V3, dir: V3, half: V3) -> Option<(V3, V3)> {
    let mut tmin = 1e-6_f64;
    let mut tmax = f64::INFINITY;
    let mut hit_axis = 0usize;
    let mut hit_sign = 1.0_f64;
    for k in 0..3 {
        if dir[k].abs() < 1e-12 {
            if origin[k].abs() > half[k] {
                return None;
            }
            continue;
        }
        let inv = 1.0 / dir[k];
        let mut t1 = (-half[k] - origin[k]) * inv;
        let mut t2 = (half[k] - origin[k]) * inv;
        let mut s = -1.0;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
            s = 1.0;
        }
        if t1 > tmin {
            tmin = t1;
            hit_axis = k;
            hit_sign = s;
        }
        tmax = tmax.min(t2);
        if tmin > tmax {
            return None;
        }
    }
    let p = [
        origin[0] + tmin * dir[0],
        origin[1] + tmin * dir[1],
        origin[2] + tmin * dir[2],
    ];
    let mut n = [0.0; 3];
    n[hit_axis] = hit_sign;
    Some((p, n))
}

fn render_scene(
    tag: &str,
    gt_poses: &[CameraPose],
    w: u32,
    h: u32,
    hit_fn: impl Fn(V3, V3) -> Option<(V3, V3)>,
) -> (PathBuf, IngestedPacket) {
    let dir = std::env::temp_dir().join(format!(
        "sight_photo_test_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut frames = Vec::with_capacity(gt_poses.len());
    let mut masks = Vec::with_capacity(gt_poses.len());
    for (i, cam) in gt_poses.iter().enumerate() {
        let c = cam.center();
        let rc2w = tr3(&cam.r_w2c);
        let mut data = vec![240_u8; (w * h * 3) as usize];
        let mut fg = vec![0_u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let d_cam = [
                    (f64::from(x) - cam.cx) / cam.focal,
                    (f64::from(y) - cam.cy) / cam.focal,
                    1.0,
                ];
                let d_world = unit(&mv3(&rc2w, &d_cam));
                if let Some((p, n)) = hit_fn(c, d_world) {
                    let idx = (y * w + x) as usize;
                    fg[idx] = 1;
                    let shade = (0.55 + 0.45 * dot(&n, &unit(&[0.3, 0.2, 0.9])).max(0.0)).min(1.0);
                    let tex = (f64::from(texture_at(p)) * shade).clamp(0.0, 255.0) as u8;
                    data[idx * 3] = tex;
                    data[idx * 3 + 1] = tex;
                    data[idx * 3 + 2] = tex;
                }
            }
        }
        let img_path = dir.join(format!("{i:03}.png"));
        save_png(
            &Img {
                w: w as usize,
                h: h as usize,
                px: data,
            },
            img_path.to_str().unwrap(),
        )
        .unwrap();
        frames.push(FrameEntry {
            id: cam.id.clone(),
            path: img_path,
            width: w,
            height: h,
            ..FrameEntry::default()
        });
        masks.push(Some(MaskImage {
            width: w,
            height: h,
            foreground: fg,
        }));
    }
    let packet = IngestedPacket {
        frames,
        masks,
        has_masks: true,
        ..IngestedPacket::default()
    };
    (dir, packet)
}

fn aligned_rotation_errors_deg(est: &[CameraPose], gt: &[CameraPose]) -> Vec<f64> {
    let mut best_med = f64::INFINITY;
    let mut best_errs = Vec::new();
    for i in 0..est.len() {
        let r_align: M3 = mul3(&tr3(&gt[i].r_w2c), &est[i].r_w2c);
        let mut errs = Vec::with_capacity(est.len());
        for j in 0..est.len() {
            let r_est_aligned = mul3(&est[j].r_w2c, &tr3(&r_align));
            let r_err = mul3(&r_est_aligned, &tr3(&gt[j].r_w2c));
            let c = ((r_err[0] + r_err[4] + r_err[8] - 1.0) * 0.5).clamp(-1.0, 1.0);
            errs.push(c.acos().to_degrees());
        }
        let mut sorted = errs.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let med = sorted[sorted.len() / 2];
        if med < best_med {
            best_med = med;
            best_errs = errs;
        }
    }
    best_errs
}

fn median_and_max(vals: &[f64]) -> (f64, f64) {
    let mut s = vals.to_vec();
    s.sort_unstable_by(f64::total_cmp);
    (s[s.len() / 2], *s.last().unwrap_or(&0.0))
}

const ELLIPSOID_RADII: V3 = [0.28, 0.28, 0.16];

struct EllipsoidTrial {
    dir: PathBuf,
    packet: IngestedPacket,
    surface: Vec<(V3, V3)>,
    gt: Vec<CameraPose>,
    poses: Vec<CameraPose>,
}

fn ellipsoid_trial(tag: &str) -> EllipsoidTrial {
    let (w, h) = (320, 240);
    let (f, cx, cy) = (440.0, 160.0, 120.0);
    let radii = ELLIPSOID_RADII;
    let dist = 2.0;

    let mut gt = Vec::new();
    let rings = [(12usize, 22.0_f64, 0.0_f64), (12usize, 46.0_f64, 15.0_f64)];
    for &(cnt, el_deg, az_off) in &rings {
        let el = el_deg.to_radians();
        for k in 0..cnt {
            let az = (k as f64 * TAU / cnt as f64) + az_off.to_radians();
            let c = [
                dist * el.cos() * az.cos(),
                dist * el.cos() * az.sin(),
                dist * el.sin(),
            ];
            gt.push(make_pose(gt.len(), c, [0.0; 3], f, cx, cy));
        }
    }

    let mut surface = Vec::new();
    for k in 0..1600 {
        let z = 1.0 - 2.0 * (k as f64 + 0.5) / 1600.0;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = k as f64 * PI * (3.0 - 5.0_f64.sqrt());
        let p = [radii[0] * r * phi.cos(), radii[1] * r * phi.sin(), radii[2] * z];
        let n = unit(&[
            p[0] / (radii[0] * radii[0]),
            p[1] / (radii[1] * radii[1]),
            p[2] / (radii[2] * radii[2]),
        ]);
        surface.push((p, n));
    }

    let (dir, packet) = render_scene(tag, &gt, w, h, |o, d| ellipsoid_hit(o, d, radii));

    let poses: Vec<CameraPose> = gt
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let daz = (4.2 * ((i as f64 * 1.7 + 0.3).sin())).to_radians();
            let del = (1.4 * ((i as f64 * 2.3 + 0.8).cos())).to_radians();
            let right_ax = [p.r_w2c[0], p.r_w2c[1], p.r_w2c[2]];
            let p1 = rotate_about(p, &right_ax, del);
            let mut p2 = rotate_about(&p1, &[0.0, 0.0, 1.0], daz);
            let scale = 1.0 + 0.02 * (i as f64 * 1.3).sin();
            let c_scaled = p2.center().map(|v| v * scale);
            p2.t_w2c = mv3(&p2.r_w2c, &c_scaled).map(|v| -v);
            p2
        })
        .collect();

    EllipsoidTrial { dir, packet, surface, gt, poses }
}

fn anchored_scores(
    poses: &[CameraPose],
    gt: &[CameraPose],
    locked: &[bool],
    packet: &IngestedPacket,
) -> (f64, f64, f64) {
    let mut angles = Vec::new();
    let mut center_sq = 0.0;
    let mut intersection = 0;
    let mut union = 0;
    for (i, p) in poses.iter().enumerate() {
        if locked[i] {
            assert_eq!(p.r_w2c, gt[i].r_w2c);
            assert_eq!(p.t_w2c, gt[i].t_w2c);
            continue;
        }
        let c = p.center();
        center_sq += norm(&sub(&c, &gt[i].center())).powi(2);
        let r = mul3(&p.r_w2c, &tr3(&gt[i].r_w2c));
        angles.push(((r[0] + r[4] + r[8] - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees());
        let mask = packet.masks[i].as_ref().unwrap();
        let inv = tr3(&p.r_w2c);
        for (k, &fg) in mask.foreground.iter().enumerate() {
            let x = (k % mask.width as usize) as f64;
            let y = (k / mask.width as usize) as f64;
            let ray = mv3(&inv, &[(x - p.cx) / p.focal, (y - p.cy) / p.focal, 1.0]);
            let hit = ellipsoid_hit(c, ray, ELLIPSOID_RADII).is_some();
            intersection += usize::from(hit && fg != 0);
            union += usize::from(hit || fg != 0);
        }
    }
    angles.sort_unstable_by(f64::total_cmp);
    let n = angles.len();
    let median = (angles[(n - 1) / 2] + angles[n / 2]) / 2.0;
    (median, (center_sq / n as f64).sqrt(), intersection as f64 / union as f64)
}

#[test]
fn anchored_ellipsoid_converges_with_reordered_features() {
    let EllipsoidTrial { dir, packet, surface, gt, mut poses } = ellipsoid_trial("anchored");
    let locked: Vec<_> = (0..gt.len()).map(|i| i % 6 == 0).collect();
    for (i, &fixed) in locked.iter().enumerate() {
        if fixed {
            poses[i] = gt[i].clone();
        }
    }
    let mut features: Vec<_> = packet.frames.iter().enumerate().map(|(frame_idx, frame)| {
        let (_, gray) = load_gray(&frame.path).unwrap();
        let keypoints = detect(&gray, packet.masks[frame_idx].as_ref(), 1200);
        assert!(!keypoints.is_empty());
        FeatureSet { frame_idx, keypoints }
    }).collect();
    let before = anchored_scores(&poses, &gt, &locked, &packet);
    let mut ordered = poses.clone();
    for (i, trial) in [&mut ordered, &mut poses].into_iter().enumerate() {
        if i == 1 {
            features.reverse();
        }
        assert!(refine_silhouette_poses(
            &packet, trial, &locked, &surface, Some(&features), &mut Vec::new(),
        ));
    }
    let _ = std::fs::remove_dir_all(&dir);
    let after = anchored_scores(&poses, &gt, &locked, &packet);
    eprintln!("anchored 20 free views (median deg, center RMS, IoU): {before:?} -> {after:?}");
    for (a, b) in ordered.iter().zip(&poses) {
        assert!(norm(&sub(&a.center(), &b.center())) < 1e-8);
        assert!(a.r_w2c.iter().zip(b.r_w2c).all(|(x, y)| (x - y).abs() < 1e-8));
    }
    assert!(after.0 < before.0 && after.0 < 0.25);
    assert!(after.1 < before.1 && after.1 < 0.01);
    assert!(after.2 > before.2 && after.2 >= 0.99);
}

#[test]
fn synthetic_symmetric_ellipsoid_recovers_azimuth_and_elevation() {
    let EllipsoidTrial { dir, packet, surface, gt, mut poses } = ellipsoid_trial("ellipsoid");
    let (init_med, init_max) = median_and_max(&aligned_rotation_errors_deg(&poses, &gt));
    let locked = vec![false; poses.len()];
    let mut notes = Vec::new();
    let ok = refine_silhouette_poses(&packet, &mut poses, &locked, &surface, None, &mut notes);
    let _ = std::fs::remove_dir_all(&dir);

    assert!(ok, "refine_silhouette_poses should succeed");
    assert!(notes.iter().any(|n| n.contains("photo refine:")));
    let (final_med, final_max) = median_and_max(&aligned_rotation_errors_deg(&poses, &gt));
    assert!(
        final_med < init_med * 0.35 && final_med < 0.8,
        "expected strong median rotation reduction: init={init_med:.2} final={final_med:.2}"
    );
    assert!(
        final_max < init_max * 0.45 && final_max < 2.0,
        "expected strong max rotation reduction: init={init_max:.2} final={final_max:.2}"
    );
}

#[test]
fn synthetic_thin_slab_rescues_large_edge_on_outlier() {
    let (w, h) = (320, 240);
    let (f, cx, cy) = (440.0, 160.0, 120.0);
    let half = [0.28, 0.045, 0.20];
    let dist = 2.0;

    let mut gt = Vec::new();
    let rings = [(12usize, 24.0_f64, 0.0_f64), (12usize, 48.0_f64, 15.0_f64)];
    for &(cnt, el_deg, az_off) in &rings {
        let el = el_deg.to_radians();
        for k in 0..cnt {
            let az = (k as f64 * TAU / cnt as f64) + az_off.to_radians();
            let c = [
                dist * el.cos() * az.cos(),
                dist * el.cos() * az.sin(),
                dist * el.sin(),
            ];
            gt.push(make_pose(gt.len(), c, [0.0; 3], f, cx, cy));
        }
    }

    let mut surface = Vec::new();
    let steps = 16;
    for a in 0..=steps {
        for b in 0..=steps {
            let u = -1.0 + 2.0 * a as f64 / steps as f64;
            let v = -1.0 + 2.0 * b as f64 / steps as f64;
            surface.push(([half[0], u * half[1], v * half[2]], [1.0, 0.0, 0.0]));
            surface.push(([-half[0], u * half[1], v * half[2]], [-1.0, 0.0, 0.0]));
            surface.push(([u * half[0], half[1], v * half[2]], [0.0, 1.0, 0.0]));
            surface.push(([u * half[0], -half[1], v * half[2]], [0.0, -1.0, 0.0]));
            surface.push(([u * half[0], v * half[1], half[2]], [0.0, 0.0, 1.0]));
            surface.push(([u * half[0], v * half[1], -half[2]], [0.0, 0.0, -1.0]));
        }
    }

    let (dir, packet) = render_scene("slab", &gt, w, h, |o, d| box_hit(o, d, half));

    let outlier_idx = 0usize;
    let mut poses: Vec<CameraPose> = gt
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let right_ax = [p.r_w2c[0], p.r_w2c[1], p.r_w2c[2]];
            if i == outlier_idx {
                let p1 = rotate_about(p, &right_ax, 10.0_f64.to_radians());
                let mut p2 = rotate_about(&p1, &[0.0, 0.0, 1.0], 3.0_f64.to_radians());
                let c_scaled = p2.center().map(|v| v * 1.05);
                p2.t_w2c = mv3(&p2.r_w2c, &c_scaled).map(|v| -v);
                p2
            } else {
                let daz = (1.5 * (i as f64 * 1.9).sin()).to_radians();
                let del = (1.0 * (i as f64 * 2.1).cos()).to_radians();
                let p1 = rotate_about(p, &right_ax, del);
                rotate_about(&p1, &[0.0, 0.0, 1.0], daz)
            }
        })
        .collect();

    let init_errs = aligned_rotation_errors_deg(&poses, &gt);
    let init_out = init_errs[outlier_idx];
    let locked = vec![false; poses.len()];
    let mut notes = Vec::new();
    let ok = refine_silhouette_poses(&packet, &mut poses, &locked, &surface, None, &mut notes);
    let _ = std::fs::remove_dir_all(&dir);

    assert!(ok, "refine_silhouette_poses should succeed");
    let final_errs = aligned_rotation_errors_deg(&poses, &gt);
    let (final_med, final_max) = median_and_max(&final_errs);
    let final_out = final_errs[outlier_idx];
    assert!(
        final_out < 3.0 && final_out < init_out * 0.35,
        "expected outlier rescue: init={init_out:.2} final={final_out:.2}"
    );
    assert!(
        final_med < 1.0 && final_max < 3.5,
        "expected accurate thin slab poses: med={final_med:.2} max={final_max:.2}"
    );
    assert!(poses.iter().all(|p| norm(&p.center()).is_finite()));
}

#[test]
fn locked_or_missing_images_is_noop() {
    let mut poses = vec![
        make_pose(0, [2.0, 0.0, 1.0], [0.0; 3], 400.0, 160.0, 120.0),
        make_pose(1, [0.0, 2.0, 1.0], [0.0; 3], 400.0, 160.0, 120.0),
        make_pose(2, [-2.0, 0.0, 1.0], [0.0; 3], 400.0, 160.0, 120.0),
        make_pose(3, [0.0, -2.0, 1.0], [0.0; 3], 400.0, 160.0, 120.0),
    ];
    let orig = poses.clone();
    let packet = IngestedPacket {
        frames: poses
            .iter()
            .map(|p| FrameEntry {
                id: p.id.clone(),
                path: PathBuf::from("nonexistent_photo_test_frame.png"),
                width: 320,
                height: 240,
                ..FrameEntry::default()
            })
            .collect(),
        masks: vec![None; 4],
        has_masks: true,
        ..IngestedPacket::default()
    };
    let surface = vec![([0.1, 0.0, 0.0], [1.0, 0.0, 0.0])];
    let mut notes = Vec::new();
    assert!(!refine_silhouette_poses(
        &packet,
        &mut poses,
        &[true; 4],
        &surface,
        None,
        &mut notes
    ));
    assert!(!refine_silhouette_poses(
        &packet,
        &mut poses,
        &[false; 4],
        &surface,
        None,
        &mut notes
    ));
    for (a, b) in poses.iter().zip(&orig) {
        assert_eq!(a.r_w2c, b.r_w2c);
        assert_eq!(a.t_w2c, b.t_w2c);
    }
}
