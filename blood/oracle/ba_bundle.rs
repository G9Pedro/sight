//! Prints the values that `src/ba/bundle_oracle_tests.blood` asserts. The scene is built from
//! additions, products, quotients and square roots only, so both sides start from the same bits.
use sight::auto_types::{CameraPose, FrameEntry, IngestedPacket, SparseModel, Track3D};
use sight::features::{FrameSamples, Gray};
use sight::geom::{cross, mv3, sub, unit};

const W: usize = 320;
const H: usize = 240;
const F: f64 = 300.0;
const CX: f64 = 159.5;
const CY: f64 = 119.5;
const CAMS: usize = 8;

fn look_at(eye: [f64; 3], target: [f64; 3]) -> ([f64; 9], [f64; 3]) {
    let fwd = unit(&sub(&target, &eye));
    let right = unit(&cross(&fwd, &[0.0, 0.0, 1.0]));
    let down = cross(&fwd, &right);
    let r = [right[0], right[1], right[2], down[0], down[1], down[2], fwd[0], fwd[1], fwd[2]];
    let t = mv3(&r, &eye).map(|v| -v);
    (r, t)
}

fn eye(i: usize) -> [f64; 3] {
    let s = (i as f64 - 3.5) / 3.5;
    [2.4 * s, -2.6 + 0.9 * s * s, 2.2 + 0.25 * (i % 3) as f64]
}

fn hash(a: u64, b: u64) -> f64 {
    let x = a.wrapping_mul(0x9E3779B97F4A7C15) ^ b.wrapping_mul(0xC2B2AE3D27D4EB4F);
    let x = (x ^ (x >> 29)).wrapping_mul(0xBF58476D1CE4E5B9);
    let x = x ^ (x >> 32);
    (x % 100000) as f64 / 100000.0
}

fn texture(x: f64, y: f64, layer: u64) -> f64 {
    let mut sum = 0.0;
    for (scale, weight) in [(7.0, 0.55), (17.0, 0.45)] {
        let (u, v) = (x * scale + 100.0, y * scale + 100.0);
        let (iu, iv) = (u as u64, v as u64);
        let (fu, fv) = (u - iu as f64, v - iv as f64);
        let at = |i: u64, j: u64| hash(i + 1000 * layer, j);
        let top = at(iu, iv) * (1.0 - fu) + at(iu + 1, iv) * fu;
        let bottom = at(iu, iv + 1) * (1.0 - fu) + at(iu + 1, iv + 1) * fu;
        sum += weight * (top * (1.0 - fv) + bottom * fv);
    }
    sum
}

fn render(r: &[f64; 9], e: [f64; 3]) -> Gray {
    let mut v = vec![0.0f32; W * H];
    for y in 0..H {
        for x in 0..W {
            let a = (x as f64 - CX) / F;
            let b = (y as f64 - CY) / F;
            let d = [r[0] * a + r[3] * b + r[6], r[1] * a + r[4] * b + r[7], r[2] * a + r[5] * b + r[8]];
            let top = (0.5 - e[2]) / d[2];
            let (px, py) = (e[0] + top * d[0], e[1] + top * d[1]);
            let value = if px.abs() < 0.5 && py.abs() < 0.5 {
                texture(px, py, 1)
            } else {
                let s = -e[2] / d[2];
                texture(e[0] + s * d[0], e[1] + s * d[1], 0)
            };
            v[y * W + x] = value as f32;
        }
    }
    Gray { w: W, h: H, v }
}

fn scene() -> (IngestedPacket, SparseModel) {
    let mut packet = IngestedPacket::default();
    let mut model = SparseModel::default();
    let mut points = Vec::new();
    for j in 0..15 {
        for i in 0..20 {
            let x = -1.4 + 2.8 * i as f64 / 19.0 + 0.04 * hash(i, j);
            let y = -1.0 + 2.0 * j as f64 / 14.0 + 0.04 * hash(j, i + 50);
            let z = if x.abs() < 0.5 && y.abs() < 0.5 { 0.5 } else { 0.0 };
            points.push([x, y, z]);
        }
    }
    let mut samples: Vec<FrameSamples> = Vec::new();
    let mut tracks: Vec<Vec<(usize, usize)>> = vec![Vec::new(); points.len()];
    for i in 0..CAMS {
        let e = eye(i);
        let (r, t) = look_at(e, [0.0, 0.0, 0.0]);
        packet.frames.push(FrameEntry {
            id: format!("f{i}"),
            path: format!("f{i}.png").into(),
            width: W as u32,
            height: H as u32,
            ..Default::default()
        });
        let mut xy = Vec::new();
        for (k, p) in points.iter().enumerate() {
            let c = mv3(&r, p);
            let c = [c[0] + t[0], c[1] + t[1], c[2] + t[2]];
            let u = CX + F * c[0] / c[2];
            let v = CY + F * c[1] / c[2];
            if u < 12.0 || v < 12.0 || u > W as f64 - 13.0 || v > H as f64 - 13.0 {
                continue;
            }
            let n = k as u64 + 1000 * i as u64;
            let big = hash(n, 7) < 0.03;
            let amp = if big { 9.0 } else { 0.5 };
            let du = amp * (hash(n, 11) - 0.5);
            let dv = amp * (hash(n, 13) - 0.5);
            tracks[k].push((i, xy.len()));
            xy.push([(u + du) as f32, (v + dv) as f32]);
        }
        let rgb = vec![[100, 100, 100]; xy.len()];
        samples.push(FrameSamples { xy, rgb });
        // The model starts from perturbed poses and a focal length that is 5 % long.
        let j = i as u64;
        let e2 = [e[0] + 0.03 * (hash(j, 1) - 0.5), e[1] + 0.03 * (hash(j, 2) - 0.5), e[2] + 0.03 * (hash(j, 3) - 0.5)];
        let aim = [0.02 * (hash(j, 4) - 0.5), 0.02 * (hash(j, 5) - 0.5), 0.0];
        let (r2, t2) = look_at(e2, aim);
        model.poses.push(CameraPose {
            frame_idx: i,
            id: format!("f{i}"),
            r_w2c: r2,
            t_w2c: t2,
            focal: 315.0,
            cx: CX,
            cy: CY,
            registered: true,
            ..Default::default()
        });
    }
    for (k, p) in points.iter().enumerate() {
        let n = k as u64;
        model.tracks.push(Track3D {
            xyz: [p[0] + 0.02 * (hash(n, 21) - 0.5), p[1] + 0.02 * (hash(n, 22) - 0.5), p[2] + 0.02 * (hash(n, 23) - 0.5)],
            rgb: [(k % 251) as u8, 2, 3],
            obs: tracks[k].clone(),
            ..Default::default()
        });
    }
    for (i, s) in samples.into_iter().enumerate() {
        packet.remember_gray(i, render(&look_at(eye(i), [0.0; 3]).0, eye(i)), None);
        packet.remember_samples(i, s);
    }
    (packet, model)
}

fn run(tag: &str, frame_lenses: bool, drift: bool) {
    let (mut packet, mut model) = scene();
    packet.allow_intrinsics_drift = drift;
    sight::ba::bundle_adjust_with_frame_lenses(&packet, &mut model, frame_lenses).unwrap();
    println!("== {tag}");
    for n in &model.notes {
        println!("note {n:?}");
    }
    println!("tracks {} inliers {} obs {}", model.tracks.len(), model.inlier_tracks, model.tracks.iter().map(|t| t.obs.len()).sum::<usize>());
    let mut v = vec![model.mean_reproj_px];
    for i in [0, 3, 7] {
        let p = &model.poses[i];
        v.extend(p.r_w2c);
        v.extend(p.t_w2c);
        v.extend([p.focal, p.focal_y, p.cx, p.cy, p.k1, p.k2, p.p1, p.p2]);
        v.extend(p.cov_center);
    }
    for k in [0, 100, model.tracks.len() - 1] {
        let t = &model.tracks[k];
        v.extend(t.xyz);
        v.push(t.reproj_err_px);
        v.extend(t.cov);
    }
    println!("values {v:?}");
}

fn main() {
    let (packet, _) = scene();
    let mut h = 14695981039346656037u64;
    for i in 0..CAMS {
        for v in &packet.frame_gray(i).unwrap().v {
            h = (h ^ v.to_bits() as u64).wrapping_mul(1099511628211);
        }
    }
    println!("grays {h}");
    run("shared", false, false);
    run("frames", true, false);
    run("drift", false, true);
}
