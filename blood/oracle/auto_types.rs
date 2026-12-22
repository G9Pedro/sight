//! Prints the digests that `src/auto_types_tests.blood` asserts.
use sight::auto_types::*;
use sight::geom::{mul3, mv3, tr3, Rng};

struct Fnv(u64);
impl Fnv {
    fn new() -> Fnv {
        Fnv(14695981039346656037)
    }
    fn word(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(1099511628211);
    }
    fn all(&mut self, v: &[f64]) {
        v.iter().for_each(|x| self.word(x.to_bits()));
    }
}

fn rotation(rng: &mut Rng, spread: f64) -> [f64; 9] {
    let q = [rng.range(-spread, spread), rng.range(-spread, spread), rng.range(-spread, spread), 1.0 - 2.0 * spread * rng.next_f64()];
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    qxyzw_to_rot_c2w(&[q[0] / n, q[1] / n, q[2] / n, q[3] / n])
}

fn main() {
    let mut rng = Rng::new(7);
    let mut h = Fnv::new();
    for i in 0..300 {
        let c2w = rotation(&mut rng, 1.0);
        let t = [rng.range(-3.0, 3.0), rng.range(-3.0, 3.0), rng.range(-3.0, 3.0)];
        let pose = CameraPose {
            frame_idx: 0,
            id: String::new(),
            r_w2c: tr3(&c2w),
            t_w2c: t,
            focal: 900.0,
            focal_y: if i % 2 == 0 { 0.0 } else { 910.0 },
            cx: 479.5,
            cy: 299.5,
            k1: 0.01,
            k2: -0.002,
            p1: 0.001,
            p2: -0.0015,
            cov_center: [0.0; 9],
            registered: true,
        };
        h.all(&pose.center());
        h.all(&pose.qxyzw());
        h.all(&c2w);
        for _ in 0..4 {
            let x = [rng.range(-4.0, 4.0), rng.range(-4.0, 4.0), rng.range(-4.0, 4.0)];
            h.all(&pose.to_camera(&x));
            match pose.project(&x) {
                Some(p) => h.all(&p),
                None => h.word(1),
            }
        }
    }
    println!("POSE {}", h.0);

    let points: Vec<DensePoint> = (0..50)
        .map(|i| {
            let mut xyz = [rng.range(-2.0, 2.0) as f32, rng.range(-2.0, 2.0) as f32, rng.range(-2.0, 2.0) as f32];
            if i % 9 == 4 {
                xyz[i % 3] = f32::INFINITY;
            }
            DensePoint { xyz, normal: [0.6, 0.0, 0.8], rgb: [i as u8, 2 * i as u8, 255 - i as u8], sigma_m: 0.01 }
        })
        .collect();
    let faces: Vec<[u32; 3]> = (0..40).map(|i| [i, i + 3, i + 7]).collect();
    let path = std::env::temp_dir().join(format!("sight-oracle-{}.ply", std::process::id()));
    write_ply(&path, &points, &faces).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let mut h = Fnv::new();
    bytes.iter().for_each(|b| h.word(*b as u64));
    println!("PLY {} {}", bytes.len(), h.0);

    let mut h = Fnv::new();
    let mut angles = vec![];
    let mut found = 0u64;
    for i in 0..200 {
        let target = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)];
        let obs: Vec<_> = (0..2 + i % 4)
            .map(|_| {
                let r = tr3(&rotation(&mut rng, 0.15));
                let t = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(5.0, 7.0)];
                let c = mv3(&mul3(&r, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]), &target);
                let z = c[2] + t[2];
                let x = [(c[0] + t[0]) / z + rng.range(-1e-3, 1e-3), (c[1] + t[1]) / z + rng.range(-1e-3, 1e-3)];
                (r, t, x)
            })
            .collect();
        if let Some(x) = sight::sfm::two_view::triangulate(&obs) {
            found += 1;
            h.all(&x);
            if i < 4 {
                angles.push(sight::sfm::two_view::ray_angle(&obs[0].1, &obs[1].1, &x));
            }
        }
    }
    println!("TRIANGULATE {found} {}", h.0);
    println!("ANGLES {angles:?}");

    let k = Intrinsics { width: 1000, height: 750, focal: 812.3, cx: 501.2, cy: 371.9, k1: 0.02, k2: -0.01, p1: 0.001, p2: 0.002, fixed: false };
    let sizes = [(1000, 750), (500, 375), (1000, 750), (333, 249), (500, 375), (0, 0)];
    let frames: Vec<FrameEntry> = sizes.iter().map(|&(width, height)| FrameEntry { width, height, ..Default::default() }).collect();
    let mut packet = IngestedPacket { frames, ..Default::default() };
    for focals in [vec![], vec![700.0, 701.0, 702.0]] {
        packet.frame_focals_px = focals;
        let mut h = Fnv::new();
        sight::sfm::lens_groups(&packet).iter().for_each(|&g| h.word(g as u64));
        for i in 0..sizes.len() {
            h.all(&sight::sfm::frame_lens(&packet, &k, i));
        }
        println!("LENS {}", h.0);
    }
}
