//! Rust reference values for src/sfm_tests.blood: the scenes of tests/sfm.rs, reconstructed.
use sight::auto_types::*;
use sight::ba;
use sight::geom::{cross, mv3, rodrigues, sub, unit, Rng};
use sight::sfm;
use std::path::PathBuf;
use std::time::Instant;

const W: u32 = 640;
const H: u32 = 480;
const F: f64 = 500.0;

fn look_at(eye: [f64; 3], target: [f64; 3]) -> ([f64; 9], [f64; 3]) {
    let fwd = unit(&sub(&target, &eye));
    let right = unit(&cross(&fwd, &[0.0, 0.0, 1.0]));
    let down = cross(&fwd, &right);
    let r = [right[0], right[1], right[2], down[0], down[1], down[2], fwd[0], fwd[1], fwd[2]];
    let t = mv3(&r, &eye).map(|v| -v);
    (r, t)
}

fn lens() -> [f64; 7] {
    [F, (W as f64 - 1.0) / 2.0, (H as f64 - 1.0) / 2.0, 0.0, 0.0, 0.0, 0.0]
}

struct Scene {
    cams: Vec<([f64; 9], [f64; 3])>,
    points: Vec<[f64; 3]>,
}

fn scene(ncam: usize, npts: usize, seed: u64) -> Scene {
    let mut rng = Rng::new(seed);
    let cams = (0..ncam)
        .map(|i| {
            let a = 0.9 * i as f64 / ncam as f64 * std::f64::consts::PI;
            look_at([4.0 * a.cos(), 4.0 * a.sin(), 0.8 + 0.3 * (i % 3) as f64], [0.0, 0.0, 0.0])
        })
        .collect();
    let points =
        (0..npts).map(|_| [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]).collect();
    Scene { cams, points }
}

fn synthetic_packet(
    sc: &Scene,
    tag: &str,
    noise: f64,
    seed: u64,
) -> (IngestedPacket, Vec<FeatureSet>, Vec<MatchPair>, Vec<Vec<Option<u32>>>) {
    let mut rng = Rng::new(seed);
    let l = lens();
    let mut frames = vec![];
    let mut feats = vec![];
    let mut kp_of: Vec<Vec<Option<u32>>> = vec![];
    for (i, (r, t)) in sc.cams.iter().enumerate() {
        frames.push(FrameEntry {
            id: format!("v{i:02}"),
            path: PathBuf::from(format!("synthetic-{tag}-{}/v{i:02}.png", std::process::id())),
            width: W,
            height: H,
            sharpness: 1.0,
            ..Default::default()
        });
        let mut kps = vec![];
        let mut map = vec![None; sc.points.len()];
        for (pi, x) in sc.points.iter().enumerate() {
            if let Some(q) = ba::project_px(r, t, &l, x) {
                if q[0] >= 0.0 && q[1] >= 0.0 && q[0] < W as f64 && q[1] < H as f64 {
                    map[pi] = Some(kps.len() as u32);
                    kps.push(Keypoint {
                        x: (q[0] + noise * rng.gauss()) as f32,
                        y: (q[1] + noise * rng.gauss()) as f32,
                        scale: 2.0,
                        angle: 0.0,
                        response: 1.0,
                        descriptor: [0.0; 128],
                    });
                }
            }
        }
        feats.push(FeatureSet { frame_idx: i, keypoints: kps });
        kp_of.push(map);
    }
    let mut matches = vec![];
    for i in 0..sc.cams.len() {
        for j in i + 1..sc.cams.len() {
            let corr: Vec<[u32; 2]> =
                (0..sc.points.len()).filter_map(|p| Some([kp_of[i][p]?, kp_of[j][p]?])).collect();
            if corr.len() >= 20 {
                matches.push(MatchPair { i, j, correspondences: corr, inlier_f: None, inlier_e: None });
            }
        }
    }
    let intr =
        Intrinsics { width: W, height: H, focal: F, cx: l[1], cy: l[2], fixed: true, ..Default::default() };
    let packet = IngestedPacket {
        frames,
        masks: vec![None; sc.cams.len()],
        intrinsics: Some(intr),
        ..Default::default()
    };
    (packet, feats, matches, kp_of)
}

fn rand_unit_desc(rng: &mut Rng) -> [f32; 128] {
    let mut d = [0.0f32; 128];
    let mut s = 0.0f32;
    for v in &mut d {
        let x = rng.range(0.0, 1.0) as f32;
        *v = x;
        s += x * x;
    }
    let inv = 1.0 / s.sqrt().max(1e-6);
    for v in &mut d {
        *v *= inv;
    }
    d
}

fn descent_packet(
    cams: &[([f64; 9], [f64; 3], &str, f64)],
    points: &[[f64; 3]],
    descs: &[[f32; 128]],
    tag: &str,
    noise: f64,
    seed: u64,
    cross_take_matches: bool,
) -> (IngestedPacket, Vec<FeatureSet>, Vec<MatchPair>) {
    let mut rng = Rng::new(seed);
    let l = lens();
    let mut frames = vec![];
    let mut feats = vec![];
    let mut kp_of: Vec<Vec<Option<u32>>> = vec![];
    for (i, (r, t, take, ts)) in cams.iter().enumerate() {
        frames.push(FrameEntry {
            id: format!("{take}-{i:02}"),
            path: PathBuf::from(format!("synthetic-{tag}-{}/{take}-{i:02}.png", std::process::id())),
            timestamp_s: Some(*ts),
            take: Some((*take).to_string()),
            width: W,
            height: H,
            sharpness: 1.0,
        });
        let mut kps = vec![];
        let mut map = vec![None; points.len()];
        for (pi, x) in points.iter().enumerate() {
            if let Some(q) = ba::project_px(r, t, &l, x) {
                if q[0] >= 4.0 && q[1] >= 4.0 && q[0] < W as f64 - 4.0 && q[1] < H as f64 - 4.0 {
                    map[pi] = Some(kps.len() as u32);
                    kps.push(Keypoint {
                        x: (q[0] + noise * rng.gauss()) as f32,
                        y: (q[1] + noise * rng.gauss()) as f32,
                        scale: 2.0,
                        angle: 0.0,
                        response: 1.0,
                        descriptor: descs[pi],
                    });
                }
            }
        }
        feats.push(FeatureSet { frame_idx: i, keypoints: kps });
        kp_of.push(map);
    }
    let mut matches = vec![];
    for i in 0..cams.len() {
        for j in i + 1..cams.len() {
            if !cross_take_matches && cams[i].2 != cams[j].2 {
                continue;
            }
            let corr: Vec<[u32; 2]> =
                (0..points.len()).filter_map(|p| Some([kp_of[i][p]?, kp_of[j][p]?])).collect();
            if corr.len() >= 20 {
                matches.push(MatchPair { i, j, correspondences: corr, inlier_f: None, inlier_e: None });
            }
        }
    }
    let intr =
        Intrinsics { width: W, height: H, focal: F, cx: l[1], cy: l[2], fixed: true, ..Default::default() };
    let packet = IngestedPacket {
        frames,
        masks: vec![None; cams.len()],
        intrinsics: Some(intr),
        ..Default::default()
    };
    (packet, feats, matches)
}


fn fnv(h: &mut u64, v: u64) {
    *h = (*h ^ v).wrapping_mul(1099511628211);
}

fn report(name: &str, model: &SparseModel) {
    let reg: String = model.poses.iter().map(|p| if p.registered { '1' } else { '0' }).collect();
    let mut h = 14695981039346656037u64;
    let mut xyz = [0.0f64; 3];
    let mut nobs = 0;
    for t in &model.tracks {
        fnv(&mut h, t.obs.len() as u64);
        for &(f, k) in &t.obs {
            fnv(&mut h, f as u64);
            fnv(&mut h, k as u64);
            nobs += 1;
        }
        for k in 0..3 {
            xyz[k] += t.xyz[k];
        }
    }
    println!("{name} reg {reg}");
    println!("{name} tracks {} inlier {} obs {nobs} digest {h}", model.tracks.len(), model.inlier_tracks);
    println!("{name} reproj {:?} focal {:?}", model.mean_reproj_px, model.poses[0].focal);
    println!("{name} xyzsum {xyz:?}");
    let centers: Vec<f64> =
        model.poses.iter().flat_map(|p| if p.registered { p.center() } else { [0.0; 3] }).collect();
    println!("{name} centers {centers:?}");
    for n in &model.notes {
        println!("{name} note {n:?}");
    }
}

fn inc() {
    let sc = scene(10, 500, 21);
    let (packet, feats, matches, _) = synthetic_packet(&sc, "inc", 0.3, 22);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    report("inc", &model);
}

fn disc() {
    let sc = scene(8, 400, 31);
    let (mut packet, mut feats, mut matches, _) = synthetic_packet(&sc, "disc", 0.2, 32);
    let mut rng = Rng::new(33);
    let lonely = (0..200)
        .map(|_| Keypoint {
            x: rng.range(0.0, 639.0) as f32,
            y: rng.range(0.0, 479.0) as f32,
            scale: 2.0,
            angle: 0.0,
            response: 1.0,
            descriptor: [0.0; 128],
        })
        .collect();
    packet.frames.push(FrameEntry {
        id: "lonely".into(),
        path: PathBuf::from(format!("synthetic-disc-{}/lonely.png", std::process::id())),
        width: W,
        height: H,
        sharpness: 1.0,
        ..Default::default()
    });
    packet.masks.push(None);
    feats.push(FeatureSet { frame_idx: 8, keypoints: lonely });
    matches.retain(|m| m.i != 8 && m.j != 8);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    report("disc", &model);
}

fn selfcal() {
    let sc = scene(10, 500, 41);
    let (mut packet, feats, mut matches, _) = synthetic_packet(&sc, "selfcal", 0.3, 42);
    packet.intrinsics = None;
    for m in matches.iter_mut() {
        let a: Vec<[f64; 2]> = m
            .correspondences
            .iter()
            .map(|c| {
                [feats[m.i].keypoints[c[0] as usize].x as f64, feats[m.i].keypoints[c[0] as usize].y as f64]
            })
            .collect();
        let b: Vec<[f64; 2]> = m
            .correspondences
            .iter()
            .map(|c| {
                [feats[m.j].keypoints[c[1] as usize].x as f64, feats[m.j].keypoints[c[1] as usize].y as f64]
            })
            .collect();
        m.inlier_f = sfm::eight_point(&a, &b, false);
    }
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    report("selfcal", &model);
}

fn complete() {
    let sc = scene(6, 280, 97);
    let (packet, mut features, mut matches, keys) = synthetic_packet(&sc, "complete", 0.1, 98);
    let last = keys.len() - 1;
    let visible: Vec<_> = (0..100).filter(|&p| keys.iter().all(|v| v[p].is_some())).collect();
    assert!(visible.len() > 30);
    for f in 0..keys.len() {
        for &p in &visible {
            features[f].keypoints[keys[f][p].unwrap() as usize].descriptor[p] = 1.0;
        }
    }
    let hidden: std::collections::HashSet<_> = visible.iter().map(|&p| keys[last][p].unwrap()).collect();
    for m in &mut matches {
        if m.j == last {
            m.correspondences.retain(|c| !hidden.contains(&c[1]));
        }
    }
    for (i, &p) in visible.iter().enumerate() {
        let keypoint = &mut features[last].keypoints[keys[last][p].unwrap() as usize];
        match i % 3 {
            0 => keypoint.descriptor = [0.0; 128],
            1 => keypoint.x += 9.0,
            _ => {}
        }
    }
    let model = sfm::reconstruct_sparse(&packet, &features, &matches).unwrap();
    report("complete", &model);
}

fn small() {
    let sc = scene(2, 24, 107);
    let (packet, features, matches, _) = synthetic_packet(&sc, "small", 0.03, 108);
    let model = sfm::reconstruct_sparse(&packet, &features, &matches).unwrap();
    report("small", &model);
}

fn nearbg() {
    let mut rng = Rng::new(201);
    let mut cams = vec![];
    for i in 0..8 {
        let z = 20.0 - 0.8 * i as f64;
        let (r, t) = look_at([0.05 * i as f64, -12.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-a", i as f64 * 0.5));
    }
    let mut points = vec![];
    for _ in 0..100 {
        points.push([rng.range(-2.5, 2.5), rng.range(-1.0, 1.0), rng.range(12.0, 22.0)]);
    }
    for _ in 0..350 {
        points.push([rng.range(-120.0, 120.0), rng.range(240.0, 320.0), rng.range(-30.0, 80.0)]);
    }
    let descs: Vec<[f32; 128]> = (0..points.len()).map(|_| rand_unit_desc(&mut rng)).collect();
    let (packet, feats, matches) = descent_packet(&cams, &points, &descs, "nearbg", 0.2, 202, true);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    report("nearbg", &model);
}

fn multitake() {
    let mut rng = Rng::new(301);
    let mut cams = vec![];
    for i in 0..8 {
        let z = 30.0 - 0.9 * i as f64;
        let (r, t) = look_at([0.04 * i as f64, -14.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-a", 1.0 + i as f64 * 0.5));
    }
    for i in 0..8 {
        let z = 19.0 - 0.9 * i as f64;
        let (r, t) = look_at([0.35 + 0.03 * i as f64, -14.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-b", 7.0 + i as f64 * 0.5));
    }
    let mut points = vec![];
    for _ in 0..160 {
        points.push([rng.range(-3.0, 3.0), rng.range(-1.5, 1.5), rng.range(10.0, 32.0)]);
    }
    for _ in 0..260 {
        points.push([rng.range(-140.0, 140.0), rng.range(260.0, 340.0), rng.range(-40.0, 90.0)]);
    }
    let descs: Vec<[f32; 128]> = (0..points.len()).map(|_| rand_unit_desc(&mut rng)).collect();
    let (packet, feats, matches) = descent_packet(&cams, &points, &descs, "multitake", 0.2, 302, true);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    report("multitake", &model);
}

fn sim3merge() {
    let mut rng = Rng::new(401);
    let mut cams = vec![];
    for i in 0..8 {
        let z = 24.0 - 0.8 * i as f64;
        let (r, t) = look_at([0.03 * i as f64, -12.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-a", 1.0 + i as f64 * 0.5));
    }
    for i in 0..8 {
        let z = 16.0 - 0.8 * i as f64;
        let (r, t) = look_at([0.24 + 0.03 * i as f64, -12.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-b", 6.0 + i as f64 * 0.5));
    }
    let mut points = vec![];
    for _ in 0..260 {
        points.push([rng.range(-4.5, 4.5), rng.range(-2.5, 4.5), rng.range(8.0, 26.0)]);
    }
    let descs: Vec<[f32; 128]> = (0..points.len()).map(|_| rand_unit_desc(&mut rng)).collect();
    let (packet, feats, matches) = descent_packet(&cams, &points, &descs, "sim3merge", 0.15, 402, false);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    report("sim3merge", &model);
}

fn disjoint() {
    let mut rng = Rng::new(501);
    let mut cams = vec![];
    for i in 0..8 {
        let z = 30.0 - 0.8 * i as f64;
        let (r, t) = look_at([0.02 * i as f64, -12.0, z], [0.0, 0.0, z]);
        cams.push((r, t, "take-a", 1.0 + i as f64 * 0.5));
    }
    for i in 0..6 {
        let z = -30.0 - 0.8 * i as f64;
        let (r, t) = look_at([100.0 + 0.02 * i as f64, -12.0, z], [100.0, 0.0, z]);
        cams.push((r, t, "take-b", 6.0 + i as f64 * 0.5));
    }
    let mut points = vec![];
    for _ in 0..160 {
        points.push([rng.range(-3.0, 3.0), rng.range(-1.5, 2.0), rng.range(22.0, 32.0)]);
    }
    for _ in 0..140 {
        points.push([rng.range(97.0, 103.0), rng.range(-1.5, 2.0), rng.range(-36.0, -28.0)]);
    }
    let descs: Vec<[f32; 128]> = (0..points.len()).map(|_| rand_unit_desc(&mut rng)).collect();
    let (packet, feats, matches) = descent_packet(&cams, &points, &descs, "disjoint", 0.15, 502, false);
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    report("disjoint", &model);
}

/// The end-to-end speed scene: `views` cameras on an arc around `points` points.
fn bench(views: usize, points: usize) {
    let sc = scene(views, points, 21);
    let (packet, feats, matches, _) = synthetic_packet(&sc, "bench", 0.3, 22);
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let start = Instant::now();
        let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
        best = best.min(start.elapsed().as_secs_f64());
        drop(model);
    }
    let model = sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    report("bench", &model);
    println!("bench {views} views {points} points: {best:.3} s");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 2 {
        bench(args[1].parse().unwrap(), args[2].parse().unwrap());
        return;
    }
    inc();
    disc();
    selfcal();
    complete();
    small();
    nearbg();
    multitake();
    sim3merge();
    disjoint();
}
