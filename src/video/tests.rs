use super::*;
// Standalone synthetic 32x32 testsrc2, x264 CRF 28. Container and SEI
// stripped. Reference checksums cover the complete decoded YUV420 planes.
fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}
const BASELINE:(&str,&str,u64)=("0142c00affe100156742c00ad9096c0440000003004000000c83c4899201000568cb824b20","000000e26588840b70c600413a3e61838fe1ce8e4026dcf1f6124c8e84662f73ee237f7dc2cee83cb19ca1d964c761e9dd07a273c765919d43b2c0809845818143004d9c4438942ec17b71f9e2d115912413b3330fa228610c7e086dbf1b52e7110c9aec09ce001c4be98dbff1fe0d932509bfafb83bbcff641f768d6f3de931732ac2732b925aacceb9bc429a0600380c7473c8573e815b061f44dffce23b1a37ce1b65dbcf0df31525d4aba6375cc5b5ce3df9000f843ec3454f6fff38880a2045bcc1903983205aa0f0bc7540e17fc07ff41a29e0fafef12000527f9ae5b8f8585b70f0b1",14796044813371484142);
const HIGH:(&str,&str,u64)=("0164000affe100176764000aacd9496c0440000003004000000c83c489658001000668ebe24b22c0fdf8f800","000000e4658884002dffd427d41c6e32c2fb4377b94ce4735d01fb5c7a70d88b52339511abe9629e0e890ad089d9a6d3f2a0cdbaf5595d5e1796476d2c8c47a5b7c7e10eaae5bb67beda05e004e4f1d72ff92bbfff62722d16e7fdf904699ce0149952510c87b5f07ac7fbb308831f1fc313e0a09da3ba935ae0666e480656c6f1a8cbd8d1d3215a2d6289ed4414b606fb2733f9a8016f19a152b6b1227b7186f111fd6f835aa2df023cffeffffd84481e35fde8a77f29b19b78eba4e65bf8ffc90c9351e33168dc4ec7aa221e815c2d115c16d4093f26c8dcbadc2365801c938899a6be9e65f2f1",1287696270983562830);
fn atom(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    [&((body.len() + 8) as u32).to_be_bytes()[..], name, body].concat()
}
fn ints(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|n| n.to_be_bytes()).collect()
}
fn fixture(cfg: &[u8], nal: &[u8]) -> Vec<u8> {
    let entry = atom(b"avc1", &[vec![0; 78], atom(b"avcC", cfg)].concat());
    let table = atom(
        b"stbl",
        &[
            atom(b"stsd", &[ints(&[0, 1]), entry].concat()),
            atom(b"stsc", &ints(&[0, 1, 1, 3, 1])),
            atom(b"co64", &ints(&[0, 1, 0, 8])),
            atom(b"stsz", &ints(&[0, nal.len() as u32, 3])),
            atom(b"stts", &ints(&[0, 2, 2, 100, 1, 200])),
            atom(b"ctts", &ints(&[1 << 24, 3, 1, 100, 1, 100, 1, (-200i32) as u32])),
            atom(b"stss", &ints(&[0, 2, 1, 3])),
        ]
        .concat(),
    );
    let header = ints(&[0, 0, 0, 1000, 400]);
    let mdia = atom(
        b"mdia",
        &[atom(b"mdhd", &header), atom(b"hdlr", b"\0\0\0\0\0\0\0\0vide"), atom(b"minf", &table)].concat(),
    );
    let edit = atom(b"edts", &atom(b"elst", &ints(&[0, 2, 50, u32::MAX, 65536, 400, 0, 65536])));
    let moov = atom(b"moov", &[atom(b"mvhd", &header), atom(b"trak", &[edit, mdia].concat())].concat());
    [atom(b"mdat", &nal.repeat(3)), moov].concat()
}
#[test]
fn idr_planes_and_presentation_order() {
    for (cfg, nal, hash) in [HIGH, BASELINE] {
        let nal = hex(nal);
        let media = fixture(&hex(cfg), &nal);
        let mut movie = Movie::from_bytes(&media).unwrap();
        assert_eq!(movie.video.samples[0].offset, 8 + 2 * nal.len() as u64);
        assert!((movie.video.samples[0].pts - 0.05).abs() < 1e-9);
        assert_eq!(movie.select(0., 1., 5).unwrap(), vec![0, 1]);
        assert_eq!(movie.select(0.1, 0.2, 1).unwrap(), vec![1]);
        assert!(movie.decode(2, None).is_err());
        let yuv = movie.decode_yuv(0).unwrap();
        assert_eq!((yuv.width, yuv.height, yuv.luma().len()), (32, 32, 1024));
        assert_eq!(
            yuv.planes
                .iter()
                .flatten()
                .fold(14695981039346656037u64, |a, &v| (a ^ v as u64).wrapping_mul(1099511628211)),
            hash
        );
        let img = movie.decode(1, Some(16)).unwrap();
        assert_eq!((img.w, img.h), (16, 16));
    }
}
#[test]
fn truncated_and_out_of_range_tables() {
    let data = fixture(&hex(HIGH.0), &hex(HIGH.1));
    for i in 0..data.len() {
        assert!(Movie::from_bytes(&data[..i]).is_err())
    }
    for (key, delta) in
        [(b"co64", 12), (b"stsc", 16), (b"stts", 12), (b"ctts", 12), (b"stss", 12), (b"stsz", 12)]
    {
        let mut broken = data.clone();
        let pos = broken.windows(4).position(|s| s == key).unwrap() + delta;
        broken[pos..pos + 4].fill(255);
        assert!(Movie::from_bytes(&broken).is_err());
    }
    for (cfg, nal, _) in [HIGH, BASELINE] {
        let nal = hex(nal);
        let cfg = hex(cfg);
        for i in 0..nal.len() {
            assert!(avc::decode(&cfg, &nal[..i]).is_err())
        }
        for i in 4..nal.len() {
            let mut bad = nal.clone();
            bad[i] ^= 255;
            let _ = avc::decode(&cfg, &bad);
        }
    }
}
fn telemetry(codec: [u8; 4], config: Vec<u8>, body: &[u8]) -> R<Telemetry> {
    let tr = Track {
        codec,
        config,
        rotation: 0,
        samples: vec![Sample { size: body.len(), offset: 0, pts: 1., duration: 0.5, sync: true }],
    };
    let mut m = Movie {
        source: Cursor::new(body),
        video: Track { codec: *b"avc1", config: vec![], samples: vec![], rotation: 0 },
        duration: 2.,
        metadata: vec![tr],
    };
    m.telemetry()
}
#[test]
fn scaled_gpmf_and_truncated_packet() {
    let payload=b"SCALs\x02\0\x01\0\x02\0\0SIUNc\x05\0\x01rad/s\0\0\0ORINc\x03\0\x01ZxY\0GYROs\x06\0\x02\0\x04\xff\xfe\0\0\0\x02\0\x04\0\x06";
    let data = [b"STRM\0\x01".as_slice(), &(payload.len() as u16).to_be_bytes(), payload].concat();
    let t = telemetry(*b"gpmd", vec![], &data).unwrap();
    assert_eq!(t.gyro[0].value, [2., -1., 0.]);
    assert_eq!(t.gyro[1].time, 1.25);
    assert_eq!(t.gyro[0].orientation.as_deref(), Some("ZxY"));
    assert_eq!(t.gyro[0].units, "rad/s");
    assert!(telemetry(*b"gpmd", vec![], &data[..data.len() - 1]).is_err());
}
#[test]
fn timed_apple_and_dji_fields() {
    let key = atom(b"keyd", b"mdtacom.apple.quicktime.camera.identifier");
    let cfg = [vec![0; 8], atom(b"keys", &atom(&1u32.to_be_bytes(), &key))].concat();
    let t = telemetry(*b"mebx", cfg, &atom(&1u32.to_be_bytes(), b"camera")).unwrap();
    assert!(t.fields[0].key.ends_with("camera.identifier"));
    assert_eq!(t.fields[0].value, b"camera");
    let text = b"[focal_len: 24.0] [iso: 100]";
    let t = telemetry(*b"tx3g", vec![], &[&(text.len() as u16).to_be_bytes()[..], text].concat()).unwrap();
    assert_eq!(t.fields[0].value, b"24.0");
    assert_eq!(t.fields[1].time, 1.);
}
#[test]
fn signed_camera_motion() {
    let s = Shutter { focal: 1000., center: [500., 500.], readout_s: 0.02, omega: [0., 1., 0.] };
    assert_eq!(s.rectify([25., 500.], 1001).unwrap(), [25., 500.]);
    let a = s.rectify([500., 0.], 1001).unwrap();
    let b = s.rectify([500., 1000.], 1001).unwrap();
    assert!((a[0] + b[0] - 1000.).abs() < 1e-10 && (b[0] - 500. - 1000. * 0.01f64.tan()).abs() < 1e-10);
    assert!(s.rectify([f64::NAN, 0.], 1001).is_err());
}
#[test]
fn dji_declared_schema_only() {
    fn msg(id: u8, data: &[u8]) -> Vec<u8> {
        [&[id * 8 + 2, data.len() as u8][..], data].concat()
    }
    let head = msg(1, &msg(1, b"dvtm_wm169.proto"));
    let lens = msg(8, &[&[13][..], &455.5f32.to_le_bytes()].concat());
    let clip = msg(1, &[head, lens, msg(10, &[8, 100])].concat());
    let quat = msg(3, &[13, 0, 0, 128, 63]);
    let frame = msg(3, &msg(3, &msg(2, &quat)));
    assert!(telemetry(*b"djmd", vec![], &frame).is_err());
    let d = telemetry(*b"djmd", vec![], &[clip, frame].concat()).unwrap().dji.unwrap();
    assert_eq!(d.focal_pixels, Some(455.5));
    assert_eq!(d.imu_rate_hz, Some(100));
    assert_eq!(d.attitudes[0].wxyz, vec![[1., 0., 0., 0.]]);
}

#[test]
fn compact_sizes_and_rotation() {
    let mut data = fixture(&hex(HIGH.0), &[42; 15]);
    let p = data.windows(4).position(|v| v == b"stsz").unwrap();
    let replacement = atom(b"stz2", &[ints(&[0, 4, 3]), vec![255, 240]].concat());
    for key in [b"moov", b"trak", b"mdia", b"minf", b"stbl"] {
        let offset = data.windows(4).position(|v| v == key).unwrap() - 4;
        let size = num(&data, offset).unwrap() as u32 + 2;
        data[offset..offset + 4].copy_from_slice(&size.to_be_bytes());
    }
    data.splice(p - 4..p + 16, replacement);
    let movie = Movie::from_bytes(&data).unwrap();
    assert_eq!(movie.video.samples[0].offset, 38);
    let image = Img { w: 2, h: 1, px: vec![1, 2, 3, 4, 5, 6] };
    let rotated = display(image, 90, None);
    assert_eq!((rotated.w, rotated.h), (1, 2));
    assert_eq!(rotated.get(0, 1), [4, 5, 6]);
}

#[test]
fn auto_uses_planar_luma_without_staging_images() {
    use crate::auto_types::AutoArgs;
    let root = std::env::temp_dir().join(format!("sight-planar-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("source.mp4");
    let bytes = fixture(&hex(HIGH.0), &hex(HIGH.1));
    std::fs::write(&path, &bytes).unwrap();
    let expected = Movie::from_bytes(&bytes).unwrap().decode_yuv(0).unwrap().luma();
    let args = AutoArgs { video: Some(path.clone()), out: root.join("out"), ..Default::default() };
    let packet = crate::ingest::ingest_packet(&args).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(packet.frames.len(), 2);
    assert!(!args.out.exists());
    for packet in [&packet, &packet.clone()] {
        assert_eq!(packet.frame_gray(0).unwrap().v, expected);
        assert_eq!(packet.frame_rgb(0).unwrap().px.len(), 32 * 32 * 3);
        crate::features::frame_samples(packet, 0).unwrap();
        assert_eq!(packet.frame_gray(0).unwrap().v, expected);
    }
    std::fs::remove_dir(root).unwrap();
}

// libx264 testsrc2 and color, 80x64, 25 fps, CRF 32, bframes=0, threads=1.
// First P access units. Expected means from FFmpeg +export_mvs, summing
// w*h*hypot(motion_x,motion_y)/motion_scale over all reported partitions.
const P_CFG: &str =
    "0164000affe100186764000aacb20a4d8088000003000800000301907891324001000668ebc192c8b0fdf8f800";
const P_MOVING:&str="00000050419a3b10976b5ab85ca17e17a0f66658a6cd1bd982faae514894f6af17cc229c1b0def42fd4cc800e7f568e9c48f1e185bd76da1c342e472129603db424c72036a43d0061032904381e12bb3e44d4b18";
const P_STATIC: &str = "00000008419a3b10bf870c78";

#[test]
fn ffmpeg_p_vectors() {
    let vlc_cfg = P_CFG.replace("68eb", "68cb");
    let vlc = "00000006419a3b012e2e00000044411668ec043d679e2a57859b9fe79d819ef0794381e457173e3fc091e9b6b4a47f5c59c8bff0127f8fffcf143aef36dab24e7017195bb9ffcf016133583ca1c3c8573920";
    for (cfg, data, mean) in
        [(P_CFG, P_MOVING, 0.1939581023648307), (P_CFG, P_STATIC, 0.), (vlc_cfg.as_str(), vlc, 0.075)]
    {
        let bytes = hex(data);
        let m = avc::probe(&hex(cfg), &bytes).unwrap().unwrap();
        assert_eq!(m.inter_pixels, 5120);
        assert!((m.mean_pixels().unwrap() - mean).abs() < 1e-12);
        assert!(m.skip_pixels > 0);
        if mean == 0. {
            assert_eq!(m.skip_pixels, 5120);
        }
        for n in 0..bytes.len() {
            assert!(avc::probe(&hex(cfg), &bytes[..n]).is_err());
        }
    }
    // First of two CAVLC slices alone must not produce partial statistics.
    assert!(avc::probe(&hex(&vlc_cfg), &hex(vlc)[..10]).is_err());
}

#[test]
fn motion_budget_and_whole_interval_fallback() {
    let mut data = vec![];
    let mut samples = vec![];
    for i in 0..9 {
        let bytes = match i {
            1 => hex(P_MOVING),
            3 | 5 | 7 => hex(P_STATIC),
            _ => vec![],
        };
        samples.push(Sample {
            offset: data.len() as u64,
            size: bytes.len(),
            pts: i as f64,
            duration: 1.,
            sync: i % 2 == 0,
        });
        data.extend(bytes);
    }
    let mut m = Movie {
        source: Cursor::new(data),
        video: Track { samples, config: hex(P_CFG), codec: *b"avc1", rotation: 0 },
        metadata: vec![],
        duration: 9.,
    };
    let by_time = m.select(0., 9., 3).unwrap();
    assert_eq!(by_time, [0, 4, 8]);
    let result = m.select_motion(0., 9., 3).unwrap();
    assert_eq!(result.indices, [0, 2, 8]);
    assert_eq!(result.p_frames, 4);
    assert!(result.fallback.is_none());
    m.video.samples[5].size -= 1;
    let result = m.select_motion(0., 9., 3).unwrap();
    assert_eq!(result.indices, by_time);
    assert!(result.fallback.unwrap().contains("sample 5"));
    assert_eq!(m.select_motion(0., 9., 5).unwrap().p_frames, 0);
}

#[test]
fn fragments_inherit_defaults_and_bound_media_offsets() {
    let (cfg, nal) = (hex(BASELINE.0), hex(BASELINE.1));
    let entry = atom(b"avc1", &[vec![0; 78], atom(b"avcC", &cfg)].concat());
    let table = atom(
        b"stbl",
        &[
            atom(b"stsd", &[ints(&[0, 1]), entry].concat()),
            atom(b"stsc", &ints(&[0, 0])),
            atom(b"stco", &ints(&[0, 0])),
            atom(b"stsz", &ints(&[0, 0, 0])),
            atom(b"stts", &ints(&[0, 0])),
        ]
        .concat(),
    );
    let header = ints(&[0, 0, 0, 1000, 0]);
    let mdia = atom(
        b"mdia",
        &[atom(b"mdhd", &header), atom(b"hdlr", b"\0\0\0\0\0\0\0\0vide"), atom(b"minf", &table)].concat(),
    );
    let mut tkhd = vec![0; 15];
    tkhd[3] = 7;
    tkhd[10] = 65536;
    tkhd[14] = 65536;
    let track = atom(b"trak", &[atom(b"tkhd", &ints(&tkhd)), mdia].concat());
    let trex = atom(b"trex", &ints(&[0, 7, 1, 40, nal.len() as u32, 0x1010000]));
    let moov = atom(b"moov", &[atom(b"mvhd", &header), track, atom(b"mvex", &trex)].concat());
    let fragment = |ts, offset| {
        atom(
            b"moof",
            &atom(
                b"traf",
                &[
                    atom(b"tfhd", &ints(&[0x20000, 7])),
                    atom(b"tfdt", &ints(&[1 << 24, 0, ts])),
                    atom(b"trun", &ints(&[0x01000805, 2, offset, 0x2000000, 0, (-10i32) as u32])),
                ]
                .concat(),
            ),
        )
    };
    let offset = fragment(0, 0).len() as u32 + 8;
    let data = atom(b"mdat", &nal.repeat(2));
    let good = [moov.clone(), fragment(0, offset), data.clone(), fragment(80, offset), data.clone()].concat();
    let mut movie = Movie::from_bytes(&good).unwrap();
    assert_eq!(movie.select(0., 1., 10).unwrap(), [0, 2]);
    assert_eq!(movie.video.samples[1].pts, 0.03);
    assert_eq!(movie.decode_yuv(0).unwrap().planes, movie.decode_yuv(2).unwrap().planes);
    assert!(movie.decode_yuv(1).is_err());
    for invalid in [0, offset - 1, offset + 1, u32::MAX] {
        let bad = [moov.clone(), fragment(0, invalid), data.clone()].concat();
        assert!(Movie::from_bytes(&bad).is_err());
    }
}

#[test]
fn camera_up_needs_stationary_calibrated_coverage() {
    let samples = |units: &str, value| {
        (0..=100)
            .map(|i| MotionSample { time: i as f64 / 100., value, units: units.into(), orientation: None })
            .collect::<Vec<_>>()
    };
    let mut t = Telemetry {
        accel: samples("m/s²", [0., 0., 9.81]),
        gyro: samples("rad/s", [0.; 3]),
        ..Default::default()
    };
    let axes = [1., 0., 0., 0., 0., -1., 0., 1., 0.];
    assert_eq!(t.stationary_up(0., 1., axes).unwrap(), [0., -1., 0.]);
    assert!(t.stationary_up(0., 1., [0.; 9]).is_err());
    assert!(t.stationary_up(0., 1.1, axes).is_err());
    t.gyro[10].value[0] = 0.4;
    assert!(t.stationary_up(0., 1., axes).is_err());
    t.gyro[10].value[0] = 0.;
    t.accel[32].value[1] = 2.;
    assert!(t.stationary_up(0., 1., axes).is_err());
}
