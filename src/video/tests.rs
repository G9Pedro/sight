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
        assert_eq!(movie.select(0., 1., 5).unwrap(), vec![0, 1, 2]);
        assert_eq!(movie.select(0.1, 0.2, 1).unwrap(), vec![1]);
        assert!(movie.decode(3, None).is_err());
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
        seek: VideoSeek::default(),
        coded: vec![],
        presentation: vec![],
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
    let args = AutoArgs {
        max_frames: Some(2),
        video: Some(path.clone()),
        out: root.join("out"),
        ..Default::default()
    };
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
        seek: VideoSeek::default(),
        coded: vec![],
        presentation: vec![],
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
    assert_eq!(movie.select(0., 1., 10).unwrap(), [0, 1, 2, 3]);
    assert_eq!(movie.video.samples[1].pts, 0.03);
    assert_eq!(movie.decode_yuv(0).unwrap().planes, movie.decode_yuv(2).unwrap().planes);
    assert_eq!(movie.decode_yuv(1).unwrap().planes, movie.decode_yuv(0).unwrap().planes);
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

// Seven 64x48 libx264 testsrc2 frames, 12 fps, CRF 27, bframes=2,
// b-adapt=0, threads=1. SEI stripped. Checksums are FNV-1a over FFmpeg
// Y, Cb and Cr in display order, with High 10 rounded at the output only.
struct InterFixture {
    cfg: &'static str,
    packets: [&'static str; 7],
    hashes: [u64; 7],
}

impl InterFixture {
    fn movie(&self, trim: bool) -> Vec<u8> {
        let entry = atom(b"avc1", &[vec![0; 78], atom(b"avcC", &hex(self.cfg))].concat());
        let packets = self.packets.map(hex);
        let mut sizes = vec![0, 0, 7];
        sizes.extend(packets.iter().map(|v| v.len() as u32));
        let mut times = vec![1 << 24, 7];
        for offset in [0i32, 2, -1, -1, 2, -1, -1] {
            times.extend([1, offset as u32]);
        }
        let table = atom(
            b"stbl",
            &[
                atom(b"stsd", &[ints(&[0, 1]), entry].concat()),
                atom(b"stsc", &ints(&[0, 1, 1, 7, 1])),
                atom(b"stco", &ints(&[0, 1, 8])),
                atom(b"stsz", &ints(&sizes)),
                atom(b"stts", &ints(&[0, 1, 7, 1])),
                atom(b"ctts", &ints(&times)),
                atom(b"stss", &ints(&[0, 1, 1])),
            ]
            .concat(),
        );
        let header = ints(&[0, 0, 0, 12, 7]);
        let mdia = atom(
            b"mdia",
            &[atom(b"mdhd", &header), atom(b"hdlr", b"\0\0\0\0\0\0\0\0vide"), atom(b"minf", &table)].concat(),
        );
        let edit = if trim { atom(b"edts", &atom(b"elst", &ints(&[0, 1, 4, 1, 65536]))) } else { vec![] };
        let moov = atom(b"moov", &[atom(b"mvhd", &header), atom(b"trak", &[edit, mdia].concat())].concat());
        [atom(b"mdat", &packets.concat()), moov].concat()
    }
    fn verify(&self) {
        let data = self.movie(false);
        let mut movie = Movie::from_bytes(&data).unwrap();
        assert_eq!(movie.presentation, [0, 2, 3, 1, 5, 6, 4]);
        assert_eq!(movie.video.samples[3].pts, 0.25);
        assert_eq!(movie.decode_range(2).unwrap(), 0..=3);
        assert_eq!(movie.select(0., 1., 1).unwrap(), [0]);
        assert_eq!(movie.select(0., 1., 3).unwrap().last(), Some(&6));
        assert_eq!(movie.select_motion(0.08, 0.4, 10).unwrap().indices, [1, 2, 3, 4]);
        for i in [0, 1, 2, 3, 4, 5, 6, 5, 1, 6, 2, 4] {
            let frame = movie.decode_yuv(i).unwrap();
            assert_eq!(hash_planes(frame), self.hashes[i], "sample {i}");
        }
        batch_matches(&mut movie, &self.hashes);
        let trimmed = self.movie(true);
        let mut movie = Movie::from_bytes(&trimmed).unwrap();
        assert_eq!(movie.video.samples.len(), 4);
        for i in [3, 0, 2] {
            assert_eq!(hash_planes(movie.decode_yuv(i).unwrap()), self.hashes[i + 1]);
        }
        let mut bad = self.movie(false);
        let pos = movie.coded[1].offset as usize;
        bad[pos] = 0x7f;
        let mut movie = Movie::from_bytes(&bad).unwrap();
        assert!(movie.decode_yuv(1).is_err());
        assert_eq!(movie.decode_each(&[0, 4, 2], |_, p| Ok(p)).err().unwrap().0, 1);
        assert_eq!(hash_planes(movie.decode_yuv(0).unwrap()), self.hashes[0]);
    }
}
/// Repeat the group three times and decode a shuffled request in parallel.
fn batch_matches<T: Read + Seek + Send>(movie: &mut Movie<T>, hashes: &[u64; 7]) {
    let (coded, order) = (movie.coded.clone(), movie.presentation.clone());
    for g in 1..3 {
        movie.coded.extend(coded.iter().map(|s| Sample { pts: s.pts + g as f64, ..s.clone() }));
        movie.presentation.extend(order.iter().map(|i| i + 7 * g));
    }
    let request = [19, 7, 5, 0, 13, 5, 20, 2, 16, 9, 6];
    for threads in [1, 3] {
        let got = crate::scheduler::with_threads(threads, || {
            movie.decode_each(&request, |slot, p| Ok((slot, hash_planes(p)))).unwrap()
        });
        let want: Vec<_> = request.iter().enumerate().map(|(k, &i)| (k, hashes[i % 7])).collect();
        assert_eq!(got, want);
    }
    let only_sync = movie.decode_each(&[14, 0], |_, p| Ok(hash_planes(p))).unwrap();
    assert_eq!(only_sync, [hashes[0]; 2]);
    assert_eq!(movie.decode_costs(&[0, 3, 12]).unwrap(), [1, 2, 7]);
    assert_eq!(movie.decode_each(&[0, 99], |_, _| Ok(())).unwrap_err().0, 1);
    let failed = movie.decode_each(&[20, 3, 10], |k, _| if k > 0 { Err("no".into()) } else { Ok(()) });
    assert_eq!(failed.unwrap_err().0, 1);
}

fn hash_planes(frame: Yuv420) -> u64 {
    frame
        .planes
        .iter()
        .flatten()
        .fold(14695981039346656037u64, |a, &v| (a ^ v as u64).wrapping_mul(1099511628211))
}

#[test]
fn cabac_reordered_b_pictures_and_sync_budget() {
    InterFixture {
        cfg: "0164000affe100186764000aacd9447b011000000300100000030180f122596001000568ebe52c8bfdf8f800",
        packets: [
            concat!(
                "0000032865888400dfd2acfd78d9d39d8e00530ae2a3997d6aa3072aaa16ec4193b9c0d260df503c79ba7884",
                "08748603e9627d70bf4615fcdab2c5dd0cfe9e354a11c9842e45635d1c066a75d4ee1ba1ae139699190a52ec",
                "f59296072a10cc8aa2fc487a1eef470635418d5291512c5d269d3ca2d0ed7c60b5c52c8195c21e79b82c45cb",
                "88fd5ebc9b8e2febf099f632edd0ac486802c3d82c76596f8dcf9aee2ea0bd769ae8c094f47b2876301e5b82",
                "63acc59725fa7d70973db3031c9e173c85ee55212baa52d976984d490f39fcc666c2151bc673805d9e93ede8",
                "c63411363c92007498dfa9450194ad52cf07f27fdf38bc6d4cf3512b38b80d6b316f6dba815f7cbd82d763df",
                "07ee6847418247bd10acdedf6df59c99c10fdb40d9cc4836683e2553850b8fc1e91eceee4ba7f5df2b512026",
                "2284ef3ea19f589b56744e26616c923361dc66358bae10f049884f63592e37c40c0bb7d8239ffba1c0147b4c",
                "0751bd175ba96e5e0eee0d7391f29d3590b33642bcdf48715676aabf8125407a546d54499aa59da8f6b634cf",
                "90d68559163ee256c7728275a362ae98e1ce8120cb4debf9de5498349d51f024b3a710e828372071825ccfdc",
                "06021bd5f6a9284ca1df943ab587dc6926d378c11ab6cdd5c85891a88c3d5ca125e95e13c6881d9eaa88a58a",
                "985ab56d9d32afe746c2f0142078960c3b5347cdb4da949c6388db130a30540435cbf95b5f3b250525242b36",
                "ce6ea251aa38018560159d941cc502b8e6c08dec3a915344eeca88ad31ed4cd6d973c810207ede270df7bd54",
                "eea665ecc4dd07ab34573edf7be56b1f70b14f8cf555fd9993fa8210a5400db43bf6b2647a09a632bdb0fb84",
                "8b638f834cc0c24df9c0f2d4fa3381c9120b7cb5e866d00b4453d41048f54bd4d7efad751d133f039eefb95a",
                "d79b5d1da9234458d4cd8b2d1ae0b8dcb2b5229c2ba68aadd9a6b9973944faa92405eb14fa2f0e359ea657f0",
                "990305ece8ab3e5f9c5525eb908a72fc29e363cadf1a683688822eef0342151e4109ec21e210d84e528053d9",
                "c550fab7eed29dfacb900b92b5b35919225bae2e0aba80f300fba5a700984b2ef3212521ac27141ba9b7e3b3",
                "3842c07e41fb2703bdfc44f86255047c81d7899f"
            ),
            concat!(
                "0000002c419a236c447fca90f28b8bf924ecf9302e3a3f3c7f1171c7f63887420b05fdfd13544fab93d2c3cc",
                "3575af40"
            ),
            "00000009419e4178843ff94d99",
            "0000000e019e626a421ff1a3755c4b943d80",
            "00000015419a6649a84168994c0843ffe8b1906aa36c585515",
            "00000009419e8445112c6779c1",
            "00000008019ea56a421f8181",
        ],
        hashes: [
            1005365193476480988,
            1005365193476480988,
            10863304656159868033,
            1615366079616002075,
            5445065164321538773,
            2675209220281485037,
            18038946194687877651,
        ],
    }
    .verify();
}

#[test]
fn high10_temporal_direct_and_random_access() {
    InterFixture {
        cfg: "016e000affe10018676e000aa6cd9447b011000003000100000300180f12259601000568ebe52c8bfdfafa00",
        packets: [
            concat!(
                "0000032965888400dfd2acfd78d9d39d8e00530ae2a3997d6aa3072aaa16fb19f5a3f64c1be811c7372dd523",
                "0d7dd6778e2a3a7acf0cf5311eb86dd0dd93a06e4b59305d68d2f5c843e68f249fbf2286a925440dd5a88b2a",
                "de6f72ca643322a8bf121e87bbd1c18d506354a4544b1749a74f28b43b5f182d714b206570879e6e0b1172e2",
                "3f57af26e38bfafc267d8cbb742b121a00b0f60b1d965bee0a94b870a25db0a33aaf253b9d32e6fe2097d02a",
                "cf0e27e90e772a2de5f28a43ea9e0547afe17b94a1aaf7858f5f9e90d2101d308820623698e8538d170f3154",
                "561971f3ce24801d2637ea5140652b54b3c1fc9ff7ce2f1b533cd44ace2e035acc5bdb6ea057df2f60b5d8f7",
                "c1fb9a11d06091ef442b37bb9718926d1aef1adc1b36423af30cdce1dfe05684ba9f4952763b646fa6d03e97",
                "7967e557b20a7fc46efc5f07115e3519ae58583b517814a3dce6216af9fa443b1113de4eddefa2f1e0079767",
                "b667665fe0fa250cd2cc0a6e61cebdf10b336465f70af0cc37555fc092a03d2a36aa24cd52ced47b5b1a67c8",
                "6b42ac8b1f712b63b9413ad1b1574c70e7409065a6f5fcef2d1444cc94fee6b6707503dbe500a9236994e7c6",
                "6679ea07cbaf024b13fbdfee8374f7f1d84a77e8d9638f591667db4c7f374b182d0125c5f5e5a2a52f12717c",
                "9023651662518f4adf7a363b0383746948af27ebea938c711b6261460a8086b97f2b6be764a0a4a48566d9cd",
                "d44a35470030ac02b3b28398a0571cd811bd87522a689dd952f3c00fed4d7fc763568cb89d2ce3a9aedd4ccb",
                "d989ba0f5668ae7dbef7cad513ff00f2e36220fb2a07f504214a801b6872b21b8f99aad2a7691cff87983961",
                "20e8932155bf6899be7589314684f912a49bc0d534b35f6203892e7e898e46a1cfbd8fdc2ecddfcd330fb0bc",
                "68d598e841de27b72b4321fea988f31d0b1a0798b31ed9925c2143a22a380a1407f3c6e56f0a3a991c9e0e33",
                "75bf4fcc659c56bf06bf69d32846a151ad8e12fd2eab658774a42b2c2acc49421b77d72c7138593e5203f168",
                "6dde2167ffabcb3d78298b1c184aebdddaf41fd9dd4f3ba654c8cd2f521a36722d9fabe8fa8f46dda62108b7",
                "b140e004163038c07586e93b51358c358e4046efc1"
            ),
            concat!(
                "0000002a419a236c447fccd478bf924ecf9302e3a3f3c7f1171c7f63887420b05fdfd13544fab93d2c3cc357",
                "5af4"
            ),
            "00000009419e4138843ff94d99",
            "0000000e019e626a421ff1a3755c4b943d80",
            "00000011419a6634b44c0421ffd7a641aa8bde5e8b",
            "00000009419e8405112c6779c1",
            "00000008019ea56a421f8181",
        ],
        hashes: [
            7854367634587930813,
            1676846092702924979,
            3360649221488696309,
            9097279540896790355,
            14648084778918430952,
            18106840366036653609,
            13804805500196715604,
        ],
    }
    .verify();
}

#[test]
fn cavlc_inter_and_trimmed_preroll() {
    InterFixture {
        cfg: "0164000affe100186764000aacd9447b011000000300100000030180f122596001000568cbe52c8bfdf8f800",
        packets: [
            concat!(
                "0000035e65888400de8844540181087e02ea4001d57f80072ccd10a2e2a9bbfca0744332ee5a4cb3f97ff6e4",
                "4e45387dbbfcb8a9d21eca897fd078ae3417357f7aa5d1848aa2e6af566c79399757a41c8894601abfbff687",
                "34ed816bfdf02000831cf03800b0040027d9243c635e3f583b992f3f9071fffb0a1710a0d150262afd00fee1",
                "56af04ab2a121310fcfcc4f959c3b13fba115011dfbb53e021b21b56a00a5a4cb7ee81307b800822e4a70fa7",
                "7fa69092ecff46529a355cd20e92a607dfdffae94c9b483a835ca6e7a739a238a8e76b899241d503738559fc",
                "eb03518430311a9d06efcf12360cf36187d0bbff9c475e3938f7e5dcce627e7f79347b1a8dcd3d839bffde56",
                "ccac57fffbf28a988a813656f078000805e7dc9a23155fe2fffb95e63c8d171d44fff40e88665fcb49967fc8",
                "3a5d1824751e357b124e90f654d7fd41d444d142eeff7ca0e2a2eaa1337fbe52e8c123a8f9abc1994c8d1ad5",
                "ea1b91281d2ffee9c9968cd20ea0a0002005c0018210fe2885be041b530ac565a88303fec015c436a36a7825",
                "932902d2afef8e3d0e54c24fd41a429a605663b06d4e3c3367bff9f846c22aef142ff010da1b56a81444e453",
                "43fbbfc339ef05265bdcb7f80a227229c3eddfe0c6653e32d8a9d4726457fce26688c9a0ea815c682a47f3ae",
                "b562cbcfb57ab363c9ccbabd20e92a607dfdffb439a76c0b7fef805010e10010570d8654f409059a4af0436a",
                "7674dbd0395bffdc602b98928da9eae2c90d0a64867e6a01f3871b53ad578964f7f718014e53d836a70007c2",
                "1f60b0fe7878802009100081e204f02c0e80e13c0703a0fe02009207e0380921787ff82b2fda53381c0f1028",
                "0d0b8ae7aab99090ee78748773178f004c700010354c03023003840041d79fc5fcb83620f06c5187ffa057f6",
                "049071087100004000000fda1ee84809c4b9e1c2712e7061807c361a1580994d2ad5d5c1808cc82412070804",
                "520c20aac494cb73b12b8f9600027cdaf422d89985cf488ea440867b85802008c580601ff0d7c098b1b2097b",
                "e420161048410549c2378c928410c496c2573019e936c9189c674804426e770c3fefc1d59e07831193befe07",
                "0003780060834f838842cb01e3788f2d6f960da01af38937f6a59006c580601fec35f013531b56af7c8481a0",
                "304000548019e2dc87302b72d855cc07a6de4531e54208624b20021ceb9c"
            ),
            "00000024419a236c08fe7840023b561059900060b48c68e3ae0c050fd69c8011fb8b4123818cb319",
            "00000008419e4178087ae320",
            "00000009019e626a043deb1464",
            "00000013419a6649a84168994c0087f9e2fa9cb037f190",
            "00000010419e84451128cf9e2d72334776bbf190",
            "00000007019ea56a0438d8",
        ],
        hashes: [
            17747135891581086105,
            17747135891581086105,
            106544825063100685,
            16184791246379698479,
            15064791111546108434,
            8062890777793900619,
            12905181980888504515,
        ],
    }
    .verify();
}

#[test]
fn weighted_skip_and_reference_marking() {
    // Hand-coded 16x16 Main Profile, with POC types 1 and 2. A grey IDR
    // becomes long-term reference 0. Each weighted P_Skip changes its selected
    // reference by a known offset. Expected luma also verified with FFmpeg.
    for config in
        ["014d000affe10009674d000ad5d908de4001000468cf3c80", "014d000affe10006674d000adb7901000468cf3c80"]
    {
        let mut decoder = avc::Decoder::new(&hex(config)).unwrap();
        for (data, y) in [
            ("0000000565b85a2780", 128),
            ("0000000641e2740a0a50", 148),
            ("0000000741e4b93a14ae94", 133), // RPLM selects long 0, MMCO 1 removes frame 1
            ("0000000741e67435727a50", 127), // MMCO 2,3 replace long 0 with frame 2
            ("0000000941e8b93a0c2547e940", 145), // MMCO 4,6 make this frame long 0
            ("0000000741eab93aa6d280", 145), // MMCO 5 resets frame_num and DPB
            ("0000000541e2744294", 147),
            ("0000000541e4744294", 149),
            ("0000000541e6744294", 151), // sliding window
        ] {
            let f = decoder.decode(&hex(data), true, true).unwrap().unwrap();
            assert_eq!(f.planes[0], [y; 256]);
            assert_eq!(f.planes[1], [128; 64]);
            assert_eq!(f.planes[2], [128; 64]);
        }
    }
}

#[test]
fn high10_low_qp_dc_range() {
    // 16x16 libx264 yuv420p10le -qp 1. The DC levels exceed the former 8-bit bound.
    let cfg =
        hex("016e000affe10017676e000aa6cd95ec0440000003004000000603c489658001000768ebe025cb22c0fdfafa00");
    for (nal, luma) in
        [("0000000f65888401affef7d4b7ccb2fb587cc9", 235), ("0000000f65888401affef7d4b7ccb2fb8547f9", 16)]
    {
        let f = avc::decode(&cfg, &hex(nal)).unwrap();
        assert_eq!(f.planes[0], [luma; 256]);
        assert_eq!(f.planes[1], [128; 64]);
        assert_eq!(f.planes[2], [128; 64]);
    }
}
