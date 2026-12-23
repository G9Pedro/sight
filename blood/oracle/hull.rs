use sight::auto_types::{CameraPose, FrameEntry, IngestedPacket, MaskImage};
use sight::geom::{cross, dot, mul3, mv3, norm, rodrigues, sub, tr3, unit, M3, V3};
use sight::image::{save_png, Img};
use sight::auto_types::{Intrinsics, SparseModel};
use sight::hull::solve_silhouette_poses_and_hull;
use std::f64::consts::{PI, TAU};
use std::path::PathBuf;

fn hash(poses: &[CameraPose]) -> u64 {
    let mut h = 14695981039346656037_u64;
    for p in poses {
        for v in p.r_w2c.iter().chain(&p.t_w2c) {
            h = (h ^ v.to_bits()).wrapping_mul(1099511628211);
        }
    }
    h
}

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
    let n = unit(&[p[0] / (radii[0] * radii[0]), p[1] / (radii[1] * radii[1]), p[2] / (radii[2] * radii[2])]);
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
    let p = [origin[0] + tmin * dir[0], origin[1] + tmin * dir[1], origin[2] + tmin * dir[2]];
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
    let dir = std::env::temp_dir().join(format!("sight_photo_test_{}_{}", tag, std::process::id()));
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
                let d_cam = [(f64::from(x) - cam.cx) / cam.focal, (f64::from(y) - cam.cy) / cam.focal, 1.0];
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
        save_png(&Img { w: w as usize, h: h as usize, px: data }, img_path.to_str().unwrap()).unwrap();
        frames.push(FrameEntry {
            id: cam.id.clone(),
            path: img_path,
            width: w,
            height: h,
            ..FrameEntry::default()
        });
        masks.push(Some(MaskImage { width: w, height: h, foreground: fg }));
    }
    let packet = IngestedPacket { frames, masks, has_masks: true, ..IngestedPacket::default() };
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


/// A box with an ellipsoid on one face: no rotational symmetry.
fn object_hit(o: V3, d: V3) -> Option<(V3, V3)> {
    let a = box_hit(o, d, [0.26, 0.12, 0.10]);
    let shifted = [o[0] - 0.12, o[1] - 0.05, o[2] - 0.12];
    let b = ellipsoid_hit(shifted, d, [0.10, 0.09, 0.13])
        .map(|(p, n)| ([p[0] + 0.12, p[1] + 0.05, p[2] + 0.12], n));
    match (a, b) {
        (Some(x), Some(y)) => Some(if norm(&sub(&x.0, &o)) <= norm(&sub(&y.0, &o)) { x } else { y }),
        (x, y) => x.or(y),
    }
}

fn cameras() -> Vec<CameraPose> {
    let mut gt = Vec::new();
    for &(el_deg, az_off) in &[(18.0_f64, 0.0_f64), (42.0, 18.0)] {
        let el = el_deg.to_radians();
        for k in 0..10 {
            let az = (k as f64 * TAU / 10.0) + az_off.to_radians();
            let c = [2.0 * el.cos() * az.cos(), 2.0 * el.cos() * az.sin(), 2.0 * el.sin()];
            gt.push(make_pose(gt.len(), c, [0.0; 3], 440.0, 160.0, 120.0));
        }
    }
    gt
}

fn run(name: &str, known: impl Fn(usize) -> bool) {
    let gt = cameras();
    let (dir, mut packet) = render_scene(name, &gt, 320, 240, object_hit);
    packet.intrinsics =
        Some(Intrinsics { width: 320, height: 240, focal: 440.0, cx: 160.0, cy: 120.0, ..Intrinsics::default() });
    let mut model = SparseModel::default();
    model.poses = gt.iter().filter(|p| known(p.frame_idx)).cloned().collect();
    let t = std::time::Instant::now();
    let hull = solve_silhouette_poses_and_hull(&packet, &mut model, None).unwrap();
    eprintln!("{name} time {:?}", t.elapsed());
    let _ = std::fs::remove_dir_all(&dir);
    for n in &model.notes {
        println!("{name} note={n}");
    }
    let Some(hull) = hull else {
        println!("{name} none");
        return;
    };
    let mut h = 14695981039346656037_u64;
    let mut word = |v: u64| h = (h ^ v).wrapping_mul(1099511628211);
    let mut sum = [0.0_f64; 3];
    for p in &hull.cloud.points {
        for k in 0..3 {
            word(u64::from(p.xyz[k].to_bits()));
            word(u64::from(p.normal[k].to_bits()));
            word(u64::from(p.rgb[k]));
            sum[k] += f64::from(p.xyz[k]).abs();
        }
        word(u64::from(p.sigma_m.to_bits()));
    }
    println!(
        "{name} iou={:?} voxel={:?} points={} faces={} hash={h} sum={sum:?} poses={}",
        hull.silhouette_iou,
        hull.voxel_size_m,
        hull.cloud.points.len(),
        hull.cloud.faces.len(),
        model.poses.len()
    );
    println!("{name} r={:?}", model.poses[1].r_w2c);
    println!("{name} t={:?}", model.poses[1].t_w2c);
    println!("{name} cov={:?}", model.poses[1].cov_center[0]);
}

/// Which silhouettes give a rim that `fit_rim` accepts.
fn rims() {
    let (dir, mut packet) = render_scene("o_rims", &cameras(), 320, 240, object_hit);
    packet.intrinsics =
        Some(Intrinsics { width: 320, height: 240, focal: 440.0, cx: 160.0, cy: 120.0, ..Intrinsics::default() });
    let _ = std::fs::remove_dir_all(&dir);
    let accepted: Vec<bool> = (0..20)
        .map(|i| {
            let outline = sight::hull::Outline::new(i, packet.masks[i].as_ref().unwrap()).unwrap();
            let base = sight::hull::template(&packet, &SparseModel::default(), i).unwrap();
            sight::hull::poses::fit_rim(&outline, &base).is_some()
        })
        .collect();
    println!("rims {accepted:?}");
}

fn main() {
    rims();
    run("o_known", |_| true);
    run("o_partial", |i| i % 4 == 0);
    run("o_half", |i| i % 2 == 0);
    run("o_blind", |_| false);
}
