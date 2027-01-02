use sight::auto_types::*;
use sight::geom::{dot, sub, unit, Camera, Rng, V3};
use sight::image::{save_png, Img};
use sight::ingest::keyframes::{choose, AnalysisFrame, FocalSource, Options, Reason, Sample, Shot, Target};
use sight::json::{from_str, json, Value};
use sight::scheduler::prelude::*;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const W: usize = 320;
const H: usize = 240;
const F: f64 = 300.0;

fn hash(x: i64, y: i64, seed: u64) -> f64 {
    let mut z = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn noise(x: f64, y: f64, seed: u64) -> f64 {
    let (i, j) = (x.floor(), y.floor());
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (u, v) = (s(x - i), s(y - j));
    let (i, j) = (i as i64, j as i64);
    let top = hash(i, j, seed) * (1.0 - u) + hash(i + 1, j, seed) * u;
    let bot = hash(i, j + 1, seed) * (1.0 - u) + hash(i + 1, j + 1, seed) * u;
    top * (1.0 - v) + bot * v
}

fn texture(x: f64, y: f64, seed: u64) -> f64 {
    0.5 * noise(x * 1.3, y * 1.3, seed) + 0.5 * noise(x * 3.1, y * 3.1, seed + 1)
}

/// Ground at z = 0 with axis-aligned boxes `(min, max)`.
struct World {
    boxes: Vec<(V3, V3)>,
    seed: u64,
}

fn world(seed: u64) -> World {
    let mut rng = Rng::new(seed);
    let boxes = (0..14)
        .map(|i| {
            let a = i as f64 * 2.4;
            let r = 1.0 + 0.45 * i as f64;
            let (x, y, s) = (r * a.cos(), r * a.sin(), rng.range(0.6, 1.2));
            ([x - s, y - s, 0.0], [x + s, y + s, rng.range(1.0, 4.5)])
        })
        .collect();
    World { boxes, seed }
}

fn hit_box(o: &V3, d: &V3, b: &(V3, V3)) -> Option<(f64, usize)> {
    let (mut lo, mut hi, mut axis) = (0.0f64, f64::INFINITY, 0);
    for k in 0..3 {
        let (t0, t1) = ((b.0[k] - o[k]) / d[k], (b.1[k] - o[k]) / d[k]);
        let (a, z) = (t0.min(t1), t0.max(t1));
        if a > lo {
            lo = a;
            axis = k;
        }
        hi = hi.min(z);
    }
    (lo < hi).then_some((lo, axis))
}

fn render(w: &World, cam: &Camera) -> AnalysisFrame {
    let o = cam.center();
    let luma = (0..W * H)
        .into_par_iter()
        .map(|i| {
            let d = cam.ray(&[(i % W) as f64, (i / W) as f64]);
            let mut best = (if d[2] < 0.0 { -o[2] / d[2] } else { f64::INFINITY }, 2, 0u64);
            for (k, b) in w.boxes.iter().enumerate() {
                if let Some((t, axis)) = hit_box(&o, &d, b) {
                    if t < best.0 {
                        best = (t, axis, k as u64 + 1);
                    }
                }
            }
            if !best.0.is_finite() {
                return 200;
            }
            let p = [o[0] + best.0 * d[0], o[1] + best.0 * d[1], o[2] + best.0 * d[2]];
            let (u, v) = (p[(best.1 + 1) % 3], p[(best.1 + 2) % 3]);
            let shade = [0.7, 0.85, 1.0][best.1];
            (255.0 * shade * texture(u, v, w.seed * 1000 + best.2 * 10 + best.1 as u64)) as u8
        })
        .collect();
    AnalysisFrame { w: W, h: H, luma }
}

fn cam(eye: V3, at: V3) -> Camera {
    Camera::look_at(eye, at, F, (W as f64 - 1.0) / 2.0, (H as f64 - 1.0) / 2.0)
}

fn orbit(deg: f64) -> Camera {
    let a = deg.to_radians();
    cam([16.0 * a.cos(), 16.0 * a.sin(), 10.0], [0.0, 0.0, 1.5])
}

fn samples(frames: Vec<AnalysisFrame>) -> Vec<Sample> {
    frames
        .into_iter()
        .enumerate()
        .map(|(i, frame)| Sample { at: i as f64 * 0.25, sharpness: 100.0, frame })
        .collect()
}

/// 40 frames sweeping 39 degrees of azimuth.
fn orbit_frames() -> &'static Vec<AnalysisFrame> {
    static FRAMES: OnceLock<Vec<AnalysisFrame>> = OnceLock::new();
    FRAMES.get_or_init(|| {
        let w = world(1);
        (0..40).map(|i| render(&w, &orbit(i as f64))).collect()
    })
}

/// True angle swept around the look-at point.
fn swept(a: usize, b: usize) -> f64 {
    let t = [0.0, 0.0, 1.5];
    let (u, v) = (unit(&sub(&orbit(a as f64).center(), &t)), unit(&sub(&orbit(b as f64).center(), &t)));
    dot(&u, &v).clamp(-1.0, 1.0).acos().to_degrees()
}

fn known() -> Options {
    Options { focal: Some(F / W as f64), min_frames: 2, ..Default::default() }
}

fn only(shots: Vec<Shot>) -> Shot {
    assert_eq!(shots.len(), 1, "{shots:?}");
    shots.into_iter().next().unwrap()
}

#[test]
fn keyframes_follow_parallax() {
    let s = samples(orbit_frames().clone());
    let shot = only(choose(&s, &Options { parallax_deg: 4.0, min_overlap: 0.3, ..known() }).unwrap());
    let truth = swept(0, 39);
    assert!((shot.arc_deg / truth - 1.0).abs() < 0.15, "arc {} vs {truth}", shot.arc_deg);
    let want = (truth / 4.0).ceil() as usize + 1;
    assert!(shot.keyframes.len().abs_diff(want) <= 2, "{} keyframes, want {want}", shot.keyframes.len());
    assert_eq!(shot.keyframes[0].reason, Reason::Start);
    for k in &shot.keyframes[1..] {
        assert_eq!(k.reason, Reason::Parallax);
        assert!((2.5..5.0).contains(&k.parallax_deg), "{k:?}");
    }
    let wider = only(choose(&s, &Options { parallax_deg: 8.0, min_overlap: 0.3, ..known() }).unwrap());
    assert!(wider.keyframes.len() < shot.keyframes.len());
    assert_eq!(shot.focal_source, FocalSource::Supplied);
}

#[test]
fn a_pause_adds_no_keyframes() {
    let f = orbit_frames();
    let mut frames = f[..15].to_vec();
    frames.extend(std::iter::repeat_n(f[15].clone(), 20));
    frames.extend_from_slice(&f[16..]);
    let shot =
        only(choose(&samples(frames), &Options { parallax_deg: 4.0, min_overlap: 0.3, ..known() }).unwrap());
    let paused = shot.keyframes.iter().filter(|k| (15..35).contains(&k.sample)).count();
    assert!(paused <= 1, "{:?}", shot.keyframes);
}

#[test]
fn keyframes_keep_overlap() {
    let w = world(2);
    let frames = (0..40)
        .map(|i| {
            let x = -12.0 + 0.6 * i as f64;
            render(&w, &cam([x, 0.0, 14.0], [x, 0.5, 0.0]))
        })
        .collect();
    let shot =
        only(choose(&samples(frames), &Options { parallax_deg: 60.0, min_overlap: 0.7, ..known() }).unwrap());
    assert!(shot.keyframes.len() >= 5, "{shot:?}");
    for k in &shot.keyframes[1..] {
        assert_eq!(k.reason, Reason::Overlap);
        assert!((0.6..0.9).contains(&k.overlap), "{k:?}");
    }
}

#[test]
fn cuts_split_shots_and_stillness_gives_one_frame() {
    let w = world(3);
    let other = render(&w, &orbit(200.0));
    let mut frames = orbit_frames()[..24].to_vec();
    frames.extend(std::iter::repeat_n(other, 10));
    let shots = choose(&samples(frames), &Options::default()).unwrap();
    assert_eq!(shots.iter().map(|s| (s.first, s.last)).collect::<Vec<_>>(), [(0, 23), (24, 33)]);
    assert!(shots[0].keyframes.len() >= 8);
    assert_eq!(shots[0].focal_source, FocalSource::Estimated);
    assert!((shots[0].focal * W as f64 / F - 1.0).abs() < 0.2, "{:?}", shots[0]);
    assert_eq!(shots[1].keyframes.len(), 1);
}

#[test]
fn targets_pins_and_review() {
    let w = world(2);
    let frames = (0..40)
        .map(|i| {
            let x = -12.0 + 0.6 * i as f64;
            render(&w, &cam([x, 0.0, 14.0], [x, 0.5, 0.0]))
        })
        .collect();
    let s = samples(frames);
    let target = Target { id: "shed".into(), at: 0.0, rect: [0.4, 0.4, 0.2, 0.2] };
    let opts = Options { targets: vec![target.clone()], keep: vec![1.0], review: vec![2.0], ..known() };
    let shot = only(choose(&s, &opts).unwrap());
    assert_eq!(shot.target.as_deref(), Some("shed"));
    let last = shot.keyframes.last().unwrap();
    assert!(last.sample < 30, "target leaves the frame: {shot:?}");
    assert!(last.region.unwrap()[0] < 0.2);
    assert!(shot.keyframes.iter().any(|k| k.sample == 4 && k.reason == Reason::Pinned));
    assert_eq!(shot.review, [8]);
    assert!(shot.keyframes.iter().all(|k| k.sample != 8));

    let exact = Options { keep: vec![0.5, 1.5, 3.0], only_keep: true, ..known() };
    let shot = only(choose(&s, &exact).unwrap());
    assert_eq!(shot.keyframes.iter().map(|k| k.sample).collect::<Vec<_>>(), [2, 6, 12]);
    assert!(shot.keyframes[2].parallax_deg > shot.keyframes[1].parallax_deg);

    for bad in [
        Options { targets: vec![target.clone(), target.clone()], ..known() },
        Options { targets: vec![Target { at: 99.0, ..target }], ..known() },
        Options { keep: vec![1.0], review: vec![1.0], ..known() },
        Options { review: vec![50.0], ..known() },
        Options { min_overlap: 1.0, ..known() },
        Options { masks: vec![[0.0, 0.0, 0.0, 1.0]], ..known() },
    ] {
        assert!(choose(&s, &bad).is_err(), "{bad:?}");
    }
}

#[test]
fn pinned_frames_respect_the_maximum() {
    let s = samples(orbit_frames().clone());
    let opts = Options { keep: vec![3.25, 6.5], max_frames: 3, ..known() };
    let shot = only(choose(&s, &opts).unwrap());
    assert_eq!(shot.keyframes.len(), 3, "{shot:?}");
    let pinned: Vec<usize> =
        shot.keyframes.iter().filter(|k| k.reason == Reason::Pinned).map(|k| k.sample).collect();
    assert_eq!(pinned, [13, 26]);
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sight-keyframes-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn rgb(f: &AnalysisFrame) -> Vec<u8> {
    f.luma.iter().flat_map(|&v| [v; 3]).collect()
}

fn atom(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    [&((body.len() + 8) as u32).to_be_bytes()[..], name, body].concat()
}

fn ints(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|n| n.to_be_bytes()).collect()
}

/// A movie of PNG frames, four per second.
fn movie(frames: &[AnalysisFrame]) -> Vec<u8> {
    let data: Vec<Vec<u8>> =
        frames.iter().map(|f| sight::codec::encode_png(&rgb(f), f.w, f.h, 3).unwrap()).collect();
    let n = data.len() as u32;
    let mut sizes = vec![0, 0, n];
    sizes.extend(data.iter().map(|d| d.len() as u32));
    let table = [
        atom(b"stsd", &[ints(&[0, 1]), atom(b"png ", &[0; 78])].concat()),
        atom(b"stsc", &ints(&[0, 1, 1, n, 1])),
        atom(b"stco", &ints(&[0, 1, 8])),
        atom(b"stsz", &ints(&sizes)),
        atom(b"stts", &ints(&[0, 1, n, 250])),
    ]
    .concat();
    let header = ints(&[0, 0, 0, 1000, 250 * n]);
    let mdia = [
        atom(b"mdhd", &header),
        atom(b"hdlr", b"\0\0\0\0\0\0\0\0vide"),
        atom(b"minf", &atom(b"stbl", &table)),
    ]
    .concat();
    let moov = [atom(b"mvhd", &header), atom(b"trak", &atom(b"mdia", &mdia))].concat();
    [atom(b"mdat", &data.concat()), atom(b"moov", &moov)].concat()
}

fn sight(args: &[&str]) -> (bool, Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_sight")).args(args).output().unwrap();
    (out.status.success(), from_str(&String::from_utf8(out.stdout).unwrap()).unwrap())
}

fn keys(v: &Value) -> Vec<&str> {
    v.as_object().unwrap().keys().map(String::as_str).collect()
}

fn two_shots() -> Vec<AnalysisFrame> {
    let w = world(4);
    let mut frames = orbit_frames()[..24].to_vec();
    frames.extend((0..16).map(|i| render(&w, &orbit(150.0 + i as f64))));
    frames
}

#[test]
fn grab_writes_one_packet_per_shot() {
    let dir = temp_dir("movie");
    let clip = dir.join("clip.mov");
    std::fs::write(&clip, movie(&two_shots())).unwrap();
    let out = dir.join("out");
    let (clip, out_s) = (clip.to_str().unwrap(), out.to_str().unwrap());
    let (ok, res) = sight(&[
        "grab", clip, "--select", "parallax", "--offset", "70", "--focal", "300", "--review", "72.1",
        "--out", out_s,
    ]);
    assert!(ok, "{res}");
    let doc: Value = from_str(&std::fs::read_to_string(out.join("keyframes.json")).unwrap()).unwrap();
    let shots = doc["shots"].as_array().unwrap();
    assert_eq!(shots.len(), 2);
    assert_eq!(shots[0]["to"].as_f64(), Some(75.75));
    assert_eq!(shots[1]["from"].as_f64(), Some(76.0));
    let review = &shots[0]["review"][0];
    assert_eq!(review["at"].as_f64(), Some(72.0));
    assert!(out.join(review["file"].as_str().unwrap()).is_file());
    for shot in shots {
        let frames = shot["frames"].as_array().unwrap();
        assert_eq!(frames.len(), shot["steps"].as_array().unwrap().len());
        for f in frames {
            assert_eq!(keys(f), ["id", "at", "width", "height", "file", "sharpness"]);
            assert_eq!((f["width"].as_u64(), f["height"].as_u64()), (Some(320), Some(240)));
        }
        let packet_dir = out.join(shot["packet"].as_str().unwrap());
        let packet =
            sight::ingest::ingest_packet(&AutoArgs { input: Some(packet_dir), ..Default::default() })
                .unwrap();
        assert_eq!(packet.frames.len(), frames.len());
        assert_eq!(packet.frames[0].id, frames[0]["id"].as_str().unwrap());
        assert_eq!(packet.frames[0].timestamp_s, frames[0]["at"].as_f64());
        assert_eq!(packet.frames[0].take.as_deref(), shot["id"].as_str());
    }

    // A second run replaces the first one's packets.
    let spec = dir.join("spec.json");
    let body = json!({"id": "cap-1", "source": "src", "from": 70, "to": 75, "review": [73], "masks": [[0, 0, 40, 20]],
        "settings": {"offsetS": 70, "focalPx": 600, "size": [640, 480], "maxFrames": 6,
            "targets": [{"id": "s:tower", "at": 72, "rect": [240, 160, 160, 160]}]}});
    std::fs::write(&spec, body.to_string()).unwrap();
    let (ok, res) = sight(&[
        "grab",
        clip,
        "--select",
        "parallax",
        "--spec",
        spec.to_str().unwrap(),
        "--res",
        "120",
        "--out",
        out_s,
    ]);
    assert!(ok, "{res}");
    assert!(!out.join("clip-s01").exists());
    assert_eq!(res["capture"], "cap-1");
    let shot = &res["shots"][0];
    assert_eq!(shot["target"], "s:tower");
    assert_eq!(shot["focal"]["px"].as_f64(), Some(150.0));
    assert_eq!(shot["frames"][0]["width"].as_u64(), Some(160));
    assert!(shot["frames"].as_array().unwrap().len() <= 6);
    assert_eq!(shot["steps"][0]["region"].as_array().unwrap().len(), 4);

    for bad in [
        &["--select", "magic"][..],
        &["--select", "parallax", "--target", "500,0,0,10,10"],
        &["--select", "parallax", "--mask", "1,2"],
    ] {
        let args: Vec<&str> = ["grab", clip, "--out", out_s].into_iter().chain(bad.iter().copied()).collect();
        assert!(!sight(&args).0, "{bad:?}");
    }
    assert!(out.join("keyframes.json").is_file());
    std::fs::remove_dir_all(dir).unwrap();
}

fn write_frames(dir: &Path, frames: &[AnalysisFrame]) {
    std::fs::create_dir_all(dir.join("frames")).unwrap();
    let mut listed = vec![];
    for (i, f) in frames.iter().enumerate() {
        let file = format!("frames/{i:03}.png");
        save_png(&Img { w: f.w, h: f.h, px: rgb(f) }, dir.join(&file).to_str().unwrap()).unwrap();
        listed.push(json!({"id": format!("f{i}"), "file": file, "timestampS": 10.0 + i as f64 * 0.25}));
    }
    std::fs::write(dir.join("inputs.json"), json!({"frames": listed}).to_string()).unwrap();
}

#[test]
fn grab_reads_a_frame_directory() {
    let dir = temp_dir("stills");
    let src = dir.join("src");
    write_frames(&src, &two_shots());
    let out = dir.join("out");
    let (ok, res) = sight(&[
        "grab",
        src.to_str().unwrap(),
        "--select",
        "parallax",
        "--focal",
        "300",
        "--at",
        "12",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(ok, "{res}");
    assert_eq!(res["shotCount"].as_u64(), Some(2));
    assert_eq!(res["shots"][1]["frames"][0]["id"], "f24");
    let steps = res["shots"][0]["steps"].as_array().unwrap();
    assert!(steps.iter().any(|s| s["frame"] == "f8" && s["reason"] == "pinned"));
    assert!(
        !sight(&["grab", src.to_str().unwrap(), "--select", "parallax", "--out", dir.to_str().unwrap()]).0
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// Two takes of one point cloud through different lenses.
fn two_takes(focals: [f64; 2]) -> (IngestedPacket, Vec<FeatureSet>, Vec<MatchPair>) {
    let mut rng = Rng::new(7);
    let pts: Vec<V3> =
        (0..900).map(|_| [rng.range(-2.0, 2.0), rng.range(-2.0, 2.0), rng.range(-1.5, 1.5)]).collect();
    let (mut frames, mut feats, mut maps) = (vec![], vec![], vec![]);
    for (t, &f) in focals.iter().enumerate() {
        for i in 0..14 {
            let a = (t as f64 * 30.0 + i as f64 * 6.0).to_radians();
            let r = 7.0 * f / 600.0;
            let c = Camera::look_at(
                [r * a.cos(), r * a.sin(), 1.5 + (i % 3) as f64 * 0.6],
                [0.0; 3],
                f,
                319.5,
                239.5,
            );
            let (mut kps, mut map) = (vec![], vec![None; pts.len()]);
            for (p, x) in pts.iter().enumerate() {
                let (q, z) = c.project(x);
                if z > 0.0 && (0.0..640.0).contains(&q[0]) && (0.0..480.0).contains(&q[1]) {
                    map[p] = Some(kps.len() as u32);
                    let (x, y) = ((q[0] + 0.2 * rng.gauss()) as f32, (q[1] + 0.2 * rng.gauss()) as f32);
                    kps.push(Keypoint {
                        x,
                        y,
                        scale: 2.0,
                        angle: 0.0,
                        response: 1.0,
                        descriptor: [0.0; 128],
                    });
                }
            }
            feats.push(FeatureSet { frame_idx: frames.len(), keypoints: kps });
            frames.push(FrameEntry {
                id: format!("t{t}-{i}"),
                path: format!("none/t{t}-{i}.png").into(),
                timestamp_s: Some(i as f64),
                take: Some(format!("t{t}")),
                width: 640,
                height: 480,
                sharpness: 1.0,
            });
            maps.push(map);
        }
    }
    let px =
        |i: usize, k: u32| [feats[i].keypoints[k as usize].x as f64, feats[i].keypoints[k as usize].y as f64];
    let mut matches = vec![];
    for i in 0..frames.len() {
        for j in i + 1..frames.len() {
            let corr: Vec<[u32; 2]> =
                (0..pts.len()).filter_map(|p| Some([maps[i][p]?, maps[j][p]?])).collect();
            let a: Vec<_> = corr.iter().map(|c| px(i, c[0])).collect();
            let b: Vec<_> = corr.iter().map(|c| px(j, c[1])).collect();
            let inlier_f = sight::sfm::eight_point(&a, &b, false);
            matches.push(MatchPair { i, j, correspondences: corr, inlier_f, inlier_e: None });
        }
    }
    (IngestedPacket { masks: vec![None; frames.len()], frames, ..Default::default() }, feats, matches)
}

#[test]
fn each_take_recovers_its_own_focal_length() {
    let focals = [500.0, 900.0];
    let (mut packet, feats, matches) = two_takes(focals);
    let mut model = sight::sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    assert_eq!(model.registered_count(), 28, "{:?}", model.notes);
    sight::ba::bundle_adjust(&packet, &mut model).unwrap();
    for (t, f) in focals.iter().enumerate() {
        let got = model.poses[t * 14].focal;
        assert!((got / f - 1.0).abs() < 0.01, "take {t}: {got} vs {f} {:?}", model.notes);
    }
    packet.intrinsics = Some(Intrinsics { width: 640, height: 480, focal: 500.0, ..Default::default() });
    assert!(sight::sfm::lens_groups(&packet).iter().all(|&g| g == 0));
}

#[test]
fn a_weakly_bridged_take_keeps_its_own_lens() {
    let focals = [900.0, 500.0];
    let (packet, feats, mut matches) = two_takes(focals);
    matches.retain(|m| m.i / 14 == m.j / 14 || (m.i, m.j) == (13, 14) || (m.i, m.j) == (12, 15));
    let model = sight::sfm::reconstruct_sparse(&packet, &feats, &matches).unwrap();
    assert_eq!(model.registered_count(), 28, "{:?}", model.notes);
    for (t, f) in focals.iter().enumerate() {
        let got = model.poses[t * 14].focal;
        assert!((got / f - 1.0).abs() < 0.02, "take {t}: {got} vs {f}");
    }
}
