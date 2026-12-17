use super::grab::parse_res_height;
use super::*;

fn strip(seed: u64) -> Vec<f32> {
    let (w, h) = (6000usize, 72usize);
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) % 256) as f32
    };
    let blocks: Vec<f32> = (0..(w / 8) * (h / 8)).map(|_| next()).collect();
    (0..w * h).map(|i| blocks[(i / w / 8) * (w / 8) + (i % w) / 8]).collect()
}

fn frame(strip: &[f32], offset: usize) -> Thumb {
    let g: Vec<f32> =
        (0..72).flat_map(|y| strip[y * 6000 + offset..y * 6000 + offset + 128].iter().copied()).collect();
    thumbnail(&g, 128, 72, THUMB_W)
}

fn keys(takes: &[TakeSelection]) -> Vec<usize> {
    takes.iter().flat_map(|t| t.keys.iter().copied()).collect()
}

#[test]
fn budget_is_the_keyframe_count() {
    let s = strip(1);
    let thumbs: Vec<Thumb> = (0..300).map(|i| frame(&s, 4 * i)).collect();
    let sharp: Vec<f64> = (0..300).map(|i| 100.0 + (i % 7) as f64).collect();
    for budget in [20, 72, 150] {
        let takes = select_keyframes(&sharp, &thumbs, &[], budget);
        let k = keys(&takes);
        assert_eq!(k.len(), budget, "budget {budget}");
        assert!(k.windows(2).all(|w| w[0] < w[1]));
        let widest = k.windows(2).map(|w| w[1] - w[0]).max().unwrap();
        assert!(widest <= 2 * 300 / budget + 1, "budget {budget} widest gap {widest}");
    }
    assert_eq!(keys(&select_keyframes(&sharp[..30], &thumbs[..30], &[], 72)).len(), 30);
}

#[test]
fn sharpest_frame_of_each_slot_wins_and_blur_is_skipped() {
    let s = strip(2);
    let thumbs: Vec<Thumb> = (0..200).map(|i| frame(&s, 4 * i)).collect();
    let sharp: Vec<f64> = (0..200)
        .map(|i| {
            if i % 10 == 7 {
                300.0
            } else if i % 10 == 5 {
                5.0
            } else {
                100.0
            }
        })
        .collect();
    let takes = select_keyframes(&sharp, &thumbs, &[], 20);
    let k = keys(&takes);
    assert_eq!(k.len(), 20);
    assert!(k.iter().all(|i| i % 10 == 7), "{k:?}");
    assert_eq!(takes[0].blurred, 20);
    let k = keys(&select_keyframes(&sharp, &thumbs, &[], 200));
    assert!(k.iter().all(|i| i % 10 != 5) && k.len() == 180);
}

#[test]
fn near_duplicate_frames_are_dropped() {
    let s = strip(3);
    let offset = |i: usize| {
        if i < 100 {
            4 * i
        } else if i < 200 {
            400
        } else {
            400 + 4 * (i - 200)
        }
    };
    let thumbs: Vec<Thumb> = (0..300).map(|i| frame(&s, offset(i))).collect();
    let sharp = vec![100.0; 300];
    let takes = select_keyframes(&sharp, &thumbs, &[], 60);
    let k = keys(&takes);
    let hovering = k.iter().filter(|&&i| (101..200).contains(&i)).count();
    assert!(hovering <= 1, "{hovering} keyframes while hovering: {k:?}");
    assert!(k.len() > 54 && k.len() <= 60, "{}", k.len());
    assert!(takes[0].duplicates > 0 || hovering == 0);
    let still: Vec<Thumb> = (0..50).map(|_| frame(&s, 40)).collect();
    assert_eq!(keys(&select_keyframes(&sharp[..50], &still, &[], 20)).len(), 1);
}

#[test]
fn hard_cuts_split_takes_and_a_fast_pan_does_not() {
    let (a, b, c) = (strip(4), strip(5), strip(6));
    let mut thumbs: Vec<Thumb> = (0..120).map(|i| frame(&a, 4 * i)).collect();
    thumbs.extend((0..80).map(|i| frame(&b, 4 * i)));
    thumbs.extend((0..4).map(|i| frame(&c, 4 * i)));
    let cuts = detect_cuts(&thumbs);
    assert_eq!(cuts, vec![120, 200]);
    let sharp = vec![100.0; thumbs.len()];
    let takes = select_keyframes(&sharp, &thumbs, &cuts, 50);
    assert_eq!(
        takes.iter().map(|t| (t.start, t.end)).collect::<Vec<_>>(),
        vec![(0, 120), (120, 200), (200, 204)]
    );
    for t in &takes {
        assert!(t.keys.iter().all(|&i| i >= t.start && i < t.end));
    }
    assert_eq!(keys(&takes).len(), 50);
    assert!(
        (takes[0].keys.len() as i64 - 30).abs() <= 2 && (takes[1].keys.len() as i64 - 20).abs() <= 2,
        "{} {}",
        takes[0].keys.len(),
        takes[1].keys.len()
    );
    let pan: Vec<Thumb> =
        (0..60).map(|i| frame(&a, if i < 30 { 4 * i } else { 120 + 24 * (i - 30) })).collect();
    assert!(detect_cuts(&pan).is_empty());
}

#[test]
fn video_sources_and_local_only_policy() {
    assert!(is_url("https://example.com/watch?v=abc") && is_url("HTTP://example.com/a.mp4"));
    assert!(!is_url("C:/clips/a.mp4") && !is_url("clips/https.mp4"));
    assert!(
        url_has_credentials("https://me:secret@example.com/a")
            && !url_has_credentials("https://example.com/a?mail=me@example.com")
    );
    assert!(is_video(Path::new("a/B.MP4")) && !is_video(Path::new("a/b.png")));
    assert!(remote_error("https://me:secret@example.com/a").contains("password"));
    assert!(remote_error("https://example.com/video").contains("local"));
    let dir = std::env::temp_dir().join(format!("sight-ingest-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("clips")).unwrap();
    for name in ["b.mp4", "a.MOV", "notes.txt"] {
        std::fs::write(dir.join("clips").join(name), b"x").unwrap();
    }
    let found = resolve_videos(&[dir.join("clips")]).unwrap();
    assert_eq!(found, vec![dir.join("clips").join("a.MOV"), dir.join("clips").join("b.mp4")]);
    assert!(resolve_videos(&[dir.join("missing.mp4")]).unwrap_err().to_string().contains("not found"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn parse_timestamps_and_grab_schedule() {
    assert!((parse_timestamp_s("42.5").unwrap() - 42.5).abs() < 1e-9);
    assert!((parse_timestamp_s("02:15").unwrap() - 135.0).abs() < 1e-9);
    assert!((parse_timestamp_s("1:02:05.5").unwrap() - 3725.5).abs() < 1e-9);
    assert!(parse_timestamp_s("-5").is_err());
    assert!(parse_timestamp_s("1:2:3:4").is_err());

    let ts = build_grab_timestamps(Some("0:30, 1:45, 120.5"), None, None, 5.0, 10).unwrap();
    assert_eq!(ts, vec![30.0, 105.0, 120.5]);

    let win = build_grab_timestamps(None, Some(10.0), Some(20.0), 5.0, 10).unwrap();
    assert_eq!(win, vec![10.0, 15.0, 20.0]);
    assert!(build_grab_timestamps(None, Some(20.0), Some(10.0), 5.0, 10).is_err());
    assert_eq!(parse_res_height(Some("native")).unwrap(), None);
    assert_eq!(parse_res_height(Some("4k")).unwrap(), Some(2160));
    assert_eq!(parse_res_height(Some("1080p")).unwrap(), Some(1080));
}

#[test]
fn sensor_bytes_match_float_analysis() {
    let bytes: Vec<_> = (0..127 * 75).map(|i| (i * 43 + i / 79) as u8).collect();
    let floats: Vec<_> = bytes.iter().copied().map(f32::from).collect();
    assert_eq!(thumbnail_of(&bytes, 127, 75, 64).v, thumbnail(&floats, 127, 75, 64).v);
    assert_eq!(laplacian_variance_of(&bytes, 127, 75), laplacian_variance(&floats, 127, 75));
}

#[test]
fn calibrated_xmp_requires_an_explicit_contract_and_complete_tags() {
    let root = std::env::temp_dir().join(format!("sight-xmp-{}", std::process::id()));
    let frames = root.join("frames");
    std::fs::create_dir_all(&frames).unwrap();
    let args = AutoArgs { input: Some(root.clone()), out: root.join("out"), ..Default::default() };
    let jpg = crate::codec::encode_jpeg(&Img::new(64, 48, [33; 3]), 90).unwrap();
    for (i, f) in [70, 72].iter().enumerate() {
        let body = format!("http://ns.adobe.com/xap/1.0/\0<x drone-dji:CalibratedFocalLength=\"{f}\"/>");
        let len = ((body.len() + 2) as u16).to_be_bytes();
        let bytes = [&jpg[..2], &[255, 225], &len, body.as_bytes(), &jpg[2..]].concat();
        std::fs::write(frames.join(format!("{i}.jpg")), bytes).unwrap();
    }
    assert!(ingest_packet(&args).unwrap().frame_focals_px.is_empty());
    std::fs::write(
        root.join("intrinsics.json"),
        r#"{"size":[64,48],"principal":[31.5,23.5],"focal":71,"focalSource":"calibratedXmp"}"#,
    )
    .unwrap();
    let packet = ingest_packet(&args).unwrap();
    assert_eq!(packet.frame_focals_px, [70., 72.]);
    assert_eq!(crate::sfm::lens_groups(&packet), [0, 1]);
    assert_eq!(crate::sfm::frame_lens(&packet, packet.intrinsics.as_ref().unwrap(), 1)[0], 72.);
    std::fs::write(frames.join("1.jpg"), jpg).unwrap();
    assert!(ingest_packet(&args).unwrap_err().to_string().contains("missing calibrated"));
    std::fs::remove_dir_all(root).unwrap();
}
