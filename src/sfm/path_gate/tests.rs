use super::*;
use crate::auto_types::{CameraPose, FrameEntry, IngestedPacket, SparseModel, Track3D};
use crate::geom::Rng;
use crate::sfm::IDENTITY;
use std::f64::consts::TAU;

// Steps along the bore, in median steps, solved by `sight auto` on a rendered
// tunnel with a 3.05 m period at 0.3, 0.8 and 1.6 m per frame.
const TUNNEL_SLOW: [f64; 21] = [
    1.02, 1.03, 1.04, 1.04, -7.74, 1.04, 1.04, 1.02, 1.01, 1.00, 0.99, 0.97, 0.95, 0.94, 0.92, 0.92, -8.03,
    0.89, 0.89, 0.89, 0.90,
];
const TUNNEL_MID: [f64; 23] = [
    0.99, 1.00, -2.59, 1.02, 1.02, 1.02, -2.58, 1.01, 1.00, -2.61, 0.98, 0.97, 0.94, -2.67, 0.92, 0.90, 0.89,
    -2.72, 0.88, 0.87, 0.87, 0.87, -2.72,
];
const TUNNEL_FAST: [f64; 23] = [
    1.12, -0.90, -0.88, 1.14, -0.87, -0.87, 1.13, -0.88, 1.12, -0.90, 1.09, -0.94, 1.06, -0.97, 1.03, -1.00,
    1.00, -1.03, 0.98, -1.04, 0.97, -1.04, 0.98,
];

fn walk(steps: &[V3]) -> Vec<V3> {
    let mut path = vec![[0.0; 3]];
    for s in steps {
        path.push(add(&path[path.len() - 1], s, 1.0));
    }
    path
}

fn line(steps: &[f64]) -> Vec<V3> {
    walk(&steps.iter().map(|&s| [0.48 * s, 0.6 * s, 0.64 * s]).collect::<Vec<_>>())
}

fn clock(n: usize) -> Vec<f64> {
    (0..n).map(|i| i as f64).collect()
}

fn run(path: &[V3]) -> PathCheck {
    check(path, &clock(path.len()), 0.0)
}

fn repeat(pattern: &[f64], times: usize) -> Vec<f64> {
    pattern.repeat(times)
}

fn legs(parts: &[(f64, usize)]) -> Vec<f64> {
    parts.iter().flat_map(|&(s, n)| vec![s; n]).collect()
}

#[test]
fn solved_tunnel_folds_are_caught() {
    let slow = run(&line(&TUNNEL_SLOW));
    assert_eq!(slow.verdict, Verdict::Folded);
    assert_eq!(slow.folds.iter().map(|f| (f.from, f.to)).collect::<Vec<_>>(), [(4, 5), (16, 17)]);
    assert!(slow.folds[0].extent > 7.0);
    for steps in [&TUNNEL_MID, &TUNNEL_FAST] {
        assert_eq!(run(&line(steps)).verdict, Verdict::Folded);
    }
}

#[test]
fn folds_across_a_dropped_frame_are_caught() {
    let mut times = clock(TUNNEL_SLOW.len() + 1);
    for (i, t) in times.iter_mut().enumerate() {
        *t += f64::from(u8::from(i > 4) + u8::from(i > 16));
    }
    assert_eq!(check(&line(&TUNNEL_SLOW), &times, 0.0).verdict, Verdict::Folded);
}

#[test]
fn alternating_and_split_folds_are_caught() {
    for steps in [
        repeat(&[1.0, -1.0], 8),
        repeat(&[1.0, 1.0, -2.0], 6),
        legs(&[(1.0, 6), (-3.0, 2), (1.0, 6), (-3.0, 2), (1.0, 5)]),
        legs(&[(1.0, 6), (-4.0, 1), (6.0, 1), (1.0, 6), (6.0, 1), (-4.0, 1), (1.0, 5)]),
    ] {
        assert_eq!(run(&line(&steps)).verdict, Verdict::Folded, "{steps:?}");
    }
}

#[test]
fn a_single_fold_or_folds_only_at_the_ends_are_suspect() {
    let one = run(&line(&legs(&[(1.0, 8), (-3.0, 1), (1.0, 8)])));
    assert_eq!(one.verdict, Verdict::Suspect);
    let ends = run(&line(&legs(&[(-1.0, 1), (1.0, 10), (-1.0, 1)])));
    assert_eq!(ends.folds.len(), 2);
    assert!(ends.folds.iter().all(|f| f.at_end));
    assert_eq!(ends.verdict, Verdict::Suspect);
}

#[test]
fn orbits_turns_and_survey_passes_are_plausible() {
    for n in [8, 24, 60] {
        let orbit: Vec<V3> = (0..n)
            .map(|i| {
                let a = TAU * i as f64 / n as f64;
                [40.0 * a.cos(), 40.0 * a.sin(), 25.0]
            })
            .collect();
        assert_eq!(run(&orbit).verdict, Verdict::Plausible);
    }
    let corner: Vec<V3> = [vec![[1.0, 0.0, 0.0]; 8], vec![[0.0, 1.0, 0.0]; 8]].concat();
    assert_eq!(run(&walk(&corner)).verdict, Verdict::Plausible);
    let eased = [vec![1.0; 6], vec![0.7, 0.4, 0.1, -0.1, -0.4, -0.7], vec![-1.0; 6]].concat();
    for steps in [
        legs(&[(1.0, 10), (-1.0, 10)]),
        legs(&[(1.0, 10), (-1.0, 3)]),
        legs(&[(-1.0, 3), (1.0, 10)]),
        legs(&[(1.0, 6), (-1.0, 6), (1.0, 6), (-1.0, 6)]),
        eased,
    ] {
        let r = run(&line(&steps));
        assert_eq!(r.verdict, Verdict::Plausible, "{steps:?}");
        assert!(r.reversals >= 1);
    }
}

#[test]
fn the_two_pass_yard_path_is_plausible() {
    // The camera path of the `yard` bench scene, over many sizes and phases.
    for n in [16, 24, 48, 100, 200] {
        for k in 0..12 {
            let (p1, p2) = (0.53 * k as f64, (1.7 * k as f64) % TAU);
            let half = n / 2;
            let path: Vec<V3> = (0..n)
                .map(|i| {
                    if i < half {
                        let t = i as f64 / (half - 1) as f64;
                        [-27.0 + 54.0 * t, -31.0 + 2.5 * (TAU * t + p1).sin(), 11.0 + 2.0 * t]
                    } else {
                        let t = (i - half) as f64 / (n - half - 1) as f64;
                        [27.0 - 54.0 * t, -23.0 + 2.0 * (TAU * t + p2).sin(), 21.0 - 1.5 * t]
                    }
                })
                .collect();
            assert_eq!(run(&path).verdict, Verdict::Plausible, "n={n} k={k}");
        }
    }
}

#[test]
fn speed_changes_and_uneven_sampling_are_plausible() {
    let ramp: Vec<f64> = (0..20).map(|i| 0.05 * 60f64.powf(i as f64 / 19.0)).collect();
    let stop_go =
        [vec![0.0; 5], (0..8).map(|i| i as f64 / 7.0).collect(), vec![1.0; 5], vec![0.0; 5]].concat();
    assert_eq!(run(&line(&ramp)).verdict, Verdict::Plausible);
    assert_eq!(run(&line(&stop_go)).verdict, Verdict::Plausible);
    assert_eq!(run(&vec![[3.0; 3]; 10]).verdict, Verdict::Plausible);

    let mut rng = Rng::new(5);
    let mut times = vec![0.0];
    for i in 0..30 {
        times.push(times[i] + if i % 7 == 3 { 0.01 } else { rng.range(0.3, 3.0) });
    }
    let path: Vec<V3> = times.iter().map(|t| [2.0 * t, 0.1 * t * t, 0.0]).collect();
    assert_eq!(check(&path, &times, 0.0).verdict, Verdict::Plausible);
}

#[test]
fn jitter_below_the_noise_floor_is_ignored() {
    let mut rng = Rng::new(11);
    let hover: Vec<V3> = (0..30).map(|_| [rng.gauss(), rng.gauss(), rng.gauss()]).collect();
    let times = clock(hover.len());
    assert_eq!(check(&hover, &times, 0.0).verdict, Verdict::Folded);
    assert_eq!(check(&hover, &times, 8.0).verdict, Verdict::Plausible);
}

#[test]
fn the_verdict_ignores_scale_and_orientation() {
    let base = run(&line(&TUNNEL_MID));
    for k in [1e-6, 1e6] {
        let moved: Vec<V3> = line(&TUNNEL_MID).iter().map(|c| [c[2] * k, -c[0] * k, c[1] * k]).collect();
        assert_eq!(run(&moved).folds.len(), base.folds.len());
    }
}

#[test]
fn short_or_unordered_paths_are_unknown() {
    assert_eq!(run(&line(&[1.0, -1.0, 1.0, -1.0])).verdict, Verdict::Unknown);
    let path = line(&TUNNEL_MID);
    assert_eq!(check(&path, &vec![1.0; path.len()], 0.0).verdict, Verdict::Unknown);
    assert_eq!(check(&path, &[0.0], 0.0).verdict, Verdict::Unknown);
}

fn solved(takes: &[(&str, &[V3])]) -> (IngestedPacket, SparseModel) {
    let mut packet = IngestedPacket::default();
    let mut model = SparseModel { mean_reproj_px: 0.5, ..Default::default() };
    for (name, path) in takes {
        for (i, c) in path.iter().enumerate() {
            let idx = packet.frames.len();
            packet.frames.push(FrameEntry {
                id: format!("{name}-{i}"),
                timestamp_s: Some(i as f64 / 30.0),
                take: Some(name.to_string()),
                width: 1000,
                height: 600,
                ..Default::default()
            });
            model.poses.push(CameraPose {
                frame_idx: idx,
                r_w2c: IDENTITY,
                t_w2c: c.map(|v| -v),
                focal: 800.0,
                registered: true,
                ..Default::default()
            });
            model.tracks.push(Track3D {
                xyz: add(c, &[0.0, 0.0, 20.0], 1.0),
                obs: vec![(idx, 0)],
                ..Default::default()
            });
        }
    }
    (packet, model)
}

#[test]
fn each_take_is_checked_on_its_own_clock() {
    let (out, back) = (line(&[1.0; 8]), line(&[-1.0; 8]));
    let (packet, model) = solved(&[("a", &out), ("b", &back)]);
    let mut warnings = vec![];
    let r = screen(&packet, &model, &mut warnings);
    assert_eq!(r["verdict"], "plausible");
    assert_eq!(r["takes"][1]["take"], "b");
    assert_eq!(r["takes"][1]["reversals"], 0);
    assert!(warnings.is_empty());
}

#[test]
fn a_folded_take_names_its_frames() {
    let (packet, model) = solved(&[("a", &line(&[1.0; 8])), ("b", &line(&TUNNEL_SLOW))]);
    let mut warnings = vec![];
    let r = screen(&packet, &model, &mut warnings);
    assert_eq!(r["verdict"], "folded");
    assert_eq!(r["folds"], 2);
    assert_eq!(r["takes"][1]["timing"], "timestamps");
    assert_eq!(r["takes"][1]["folds"][0]["from"], "b-4");
    assert_eq!(r["takes"][1]["folds"][0]["to"], "b-5");
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("b-4"));
}

#[test]
fn timestamps_override_file_order() {
    let (mut packet, mut model) = solved(&[("a", &line(&[1.0; 12]))]);
    packet.frames.swap(3, 8);
    model.poses[3].frame_idx = 8;
    model.poses[8].frame_idx = 3;
    let r = screen(&packet, &model, &mut vec![]);
    assert_eq!(r["verdict"], "plausible");
    for f in &mut packet.frames {
        f.timestamp_s = None;
    }
    let r = screen(&packet, &model, &mut vec![]);
    assert_eq!(r["takes"][0]["timing"], "order");
    assert_eq!(r["verdict"], "folded");
}

#[test]
fn untimed_or_sparse_captures_are_unknown() {
    let (mut packet, mut model) = solved(&[("a", &line(&TUNNEL_MID))]);
    for p in model.poses.iter_mut().skip(MIN_CAMERAS - 1) {
        p.registered = false;
    }
    let r = screen(&packet, &model, &mut vec![]);
    assert_eq!(r["verdict"], "unknown");
    assert_eq!(r["takes"][0]["cameras"], MIN_CAMERAS - 1);
    for f in &mut packet.frames {
        (f.timestamp_s, f.take) = (None, None);
    }
    let r = screen(&packet, &model, &mut vec![]);
    assert_eq!(r["verdict"], "unknown");
    assert!(r["reason"].as_str().is_some());
}

#[test]
fn scene_depth_sets_the_noise_floor() {
    // Steps of 0.01 at depth 20 and focal 800 move the image by 0.4 px.
    let tiny: Vec<f64> = TUNNEL_FAST.iter().map(|s| 0.01 * s).collect();
    let (packet, model) = solved(&[("a", &line(&tiny))]);
    assert_eq!(screen(&packet, &model, &mut vec![])["verdict"], "plausible");
}
