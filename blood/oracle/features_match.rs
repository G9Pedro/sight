//! Prints the values that `src/features_match_tests.blood` asserts.
use sight::auto_types::*;
use sight::features::*;
use sight::geom::Rng;
use sight::sfm::two_view::*;

struct Fnv(u64);
impl Fnv {
    fn new() -> Fnv {
        Fnv(14695981039346656037)
    }
    fn word(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(1099511628211);
    }
    fn doubles(&mut self, v: &[f64]) {
        v.iter().for_each(|x| self.word(x.to_bits()));
    }
}

fn unit_descriptor(v: &mut [f32; 128]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= n);
}

/// Four views of one cloud of points; a quarter of each view's features are clutter.
fn views(seed: u64, points: usize, noise: f64) -> Vec<FeatureSet> {
    let mut rng = Rng::new(seed);
    let cloud: Vec<([f64; 3], [f32; 128], f32, f32)> = (0..points)
        .map(|_| {
            let p = [rng.range(-3.0, 3.0), rng.range(-2.0, 2.0), rng.range(6.0, 11.0)];
            let mut d = [0f32; 128];
            d.iter_mut().for_each(|x| *x = rng.next_f64() as f32);
            unit_descriptor(&mut d);
            (p, d, 1.6 + rng.next_f64() as f32 * 3.0, rng.next_f64() as f32 * 3.0 - 1.5)
        })
        .collect();
    (0..4usize)
        .map(|view| {
            let s = (view as f64 - 1.5) * 0.09;
            let c = (1.0 - s * s).sqrt();
            let t = [-(view as f64 - 1.5) * 0.9, (view as f64 - 1.5) * 0.05, 0.1 * view as f64];
            let mut keypoints = Vec::new();
            for &(p, d, scale, angle) in &cloud {
                let xc = c * p[0] + s * p[2] + t[0];
                let yc = p[1] + t[1];
                let zc = -s * p[0] + c * p[2] + t[2];
                let mut x = 576.0 * xc / zc + 320.0 + rng.range(-0.4, 0.4);
                let mut y = 576.0 * yc / zc + 240.0 + rng.range(-0.4, 0.4);
                if rng.next_f64() < 0.25 {
                    x = rng.range(0.0, 640.0);
                    y = rng.range(0.0, 480.0);
                }
                if rng.next_f64() < 0.15 || x < 0.0 || y < 0.0 || x >= 640.0 || y >= 480.0 {
                    continue;
                }
                let mut descriptor = d;
                descriptor.iter_mut().for_each(|v| *v += (rng.range(-noise, noise)) as f32);
                unit_descriptor(&mut descriptor);
                keypoints.push(Keypoint {
                    x: x as f32,
                    y: y as f32,
                    scale: scale * (1.0 + 0.03 * view as f32),
                    angle: angle + 0.02 * view as f32 + rng.next_f64() as f32 * 0.05,
                    response: 1.0,
                    descriptor,
                });
            }
            FeatureSet { frame_idx: view, keypoints }
        })
        .collect()
}

fn packet(n: usize) -> IngestedPacket {
    IngestedPacket {
        frames: (0..n)
            .map(|i| FrameEntry { id: format!("f{i}"), width: 640, height: 480, ..Default::default() })
            .collect(),
        ..Default::default()
    }
}

fn report(label: &str, out: &[MatchPair]) {
    println!("{label}: {} pairs", out.len());
    for m in out {
        let mut c = Fnv::new();
        for p in &m.correspondences {
            c.word(p[0] as u64);
            c.word(p[1] as u64);
        }
        let mut f = Fnv::new();
        if let Some(v) = &m.inlier_f {
            f.doubles(v);
        }
        if let Some(v) = &m.inlier_e {
            f.doubles(v);
        }
        println!("({}, {}, {}, {}, {}),", m.i, m.j, m.correspondences.len(), c.0, f.0);
    }
}

fn main() {
    let lens = Intrinsics { width: 640, height: 480, focal: 576.0, cx: 320.0, cy: 240.0, k1: 0.01, ..Default::default() };
    for (label, seed, points, noise) in [("clean", 9, 260, 0.01), ("noisy", 21, 90, 0.04)] {
        let feats = views(seed, points, noise);
        println!("counts {:?}", feats.iter().map(|f| f.keypoints.len()).collect::<Vec<_>>());
        let mut p = packet(4);
        report(&format!("{label} plain"), &match_features(&p, &feats));
        p.intrinsics = Some(lens.clone());
        report(&format!("{label} lens"), &match_features(&p, &feats));
        p.has_masks = true;
        p.masks = vec![Some(MaskImage { width: 640, height: 480, foreground: vec![255; 640 * 480] }); 4];
        report(&format!("{label} masked"), &match_features(&p, &feats));
    }
    // Pair selection over more views than are matched exhaustively.
    let mut rng = Rng::new(31);
    let base: Vec<[f32; 128]> = (0..60)
        .map(|_| {
            let mut d = [0f32; 128];
            d.iter_mut().for_each(|x| *x = rng.next_f64() as f32);
            unit_descriptor(&mut d);
            d
        })
        .collect();
    let previews: Vec<Vec<f32>> = (0..45)
        .map(|_| (0..12).flat_map(|_| base[(rng.next_f64() * 60.0) as usize]).collect())
        .collect();
    let mut p = packet(45);
    for (i, f) in p.frames.iter_mut().enumerate() {
        f.take = Some(format!("t{}", i / 15));
    }
    let pairs = verification::select_pairs(&p, 45, &previews);
    let mut h = Fnv::new();
    for (i, j) in &pairs {
        h.word(*i as u64);
        h.word(*j as u64);
    }
    println!("selected {} {}", pairs.len(), h.0);
    let p1: Vec<[f64; 2]> = (0..60).map(|_| [rng.range(0.0, 640.0), rng.range(0.0, 480.0)]).collect();
    let p2: Vec<[f64; 2]> =
        p1.iter().map(|a| [a[0] * 0.98 + 12.0 + rng.range(-0.5, 0.5), a[1] * 1.01 - 4.0 + rng.range(-0.5, 0.5)]).collect();
    for essential in [false, true] {
        let f = eight_point(&p1, &p2, essential).unwrap();
        println!("eight {f:?} sampson {:?}", sampson2(&f, &p1[3], &p2[3]));
    }
    let r = ransac_epipolar(&p1, &p2, 1.0, 17, false, 500).unwrap();
    println!("ransac {} {:?}", r.count, r.model);
}
