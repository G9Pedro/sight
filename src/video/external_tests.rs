use super::*;
use std::io::Cursor;

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn hash(frame: &Yuv420) -> u64 {
    frame
        .planes
        .iter()
        .flatten()
        .fold(14695981039346656037u64, |a, &v| (a ^ v as u64).wrapping_mul(1099511628211))
}

// Four 16x16 BT.709 frames of rising grey from libvpx-vp9 and libaom-av1,
// with FNV-1a checksums of FFmpeg's decoded planes.
const VP9: [&str; 4] = [
    "824983424000f000f60038241c188c00003060000010bffff82a8000",
    "86004092f0015000000c60000000c9fc5b8000",
    "86004092f0014b80000c60000000c86e0000",
    "86004092f0015000000c60000000c9ff800000",
];
const VP9_HASH: [u64; 4] =
    [10018402038541992229, 16951221264511247653, 16348230678455385381, 8942868193633776165];
const AV1: [&str; 4] = [
    "12000a0d000000019ff9b5f22040402080320e1000d000000280000000a98e5bf0",
    "120032143003c080000006d0000002800020001853c68380",
    "120032133005c10400003b4000000a000080000005a5c0",
    "1200321330060204040006d00000028000200040a1783c",
];
const AV1_HASH: [u64; 4] =
    [6932135264541016613, 16951221264511247653, 16348230678455385381, 14673909699438070309];

fn header(width: usize, height: usize, full_range: bool, matrix: usize) -> Header {
    Header { width, height, full_range, matrix }
}

#[test]
fn opt_in_is_required() {
    let env = |v: &str, on| configured(Some(OsStr::new(v)), on);
    assert_eq!(configured(None, false), None);
    assert_eq!(configured(None, true), Some("ffmpeg".into()));
    assert_eq!(env("0", false), None);
    assert_eq!(env("off", false), None);
    assert_eq!(env("1", false), Some("ffmpeg".into()));
    assert_eq!(env("/opt/FFmpeg/bin/ffmpeg", false), Some("/opt/FFmpeg/bin/ffmpeg".into()));
}

#[test]
fn vp9_headers() {
    assert_eq!(headers::vp9(&hex(VP9[0])).unwrap(), header(16, 16, false, 1));
    assert_eq!(headers::vp9(&hex("92498342580108008b001c12")).unwrap(), header(34, 18, true, 9));
    assert_eq!(headers::vp9(&hex("a24983426000420022c28704")).unwrap(), header(34, 18, false, 6));
    assert_eq!(headers::vp9(&hex("a2498342e002100116103824")).unwrap(), header(34, 18, true, 2));
    assert!(headers::vp9(&hex(VP9[1])).is_err());
    let key = hex(VP9[0]);
    for n in 0..9 {
        assert!(headers::vp9(&key[..n]).is_err());
    }
}

#[test]
fn av1_headers() {
    for (data, want) in [
        (AV1[0], header(16, 16, false, 1)),
        ("12000a0d00000002a43136be5408082610", header(34, 18, true, 9)),
        ("12000a0a00000002a43136be4a80", header(34, 18, true, 2)),
        ("12000a091815218b4408080610", header(34, 18, true, 1)),
        ("12000a0e000000043cfecc4af91020201840", header(320, 180, true, 1)),
        ("12000a0c20000002a43136be48086801", header(34, 18, true, 0)),
    ] {
        let data = hex(data);
        assert_eq!(headers::av1(&data).unwrap(), Some(want));
        for n in 3..data.len().min(16) {
            assert!(headers::av1(&data[..n]).is_err());
        }
    }
    assert_eq!(headers::av1(&hex(AV1[1])).unwrap(), None);
}

fn el(id: u32, body: &[u8]) -> Vec<u8> {
    let id: Vec<u8> = id.to_be_bytes().into_iter().skip_while(|&b| b == 0).collect();
    [id, (0x1000_0000 | body.len() as u32).to_be_bytes().to_vec(), body.to_vec()].concat()
}

fn block(track: u8, ms: i16, flags: u8, data: &[u8]) -> Vec<u8> {
    [&[0x80 | track][..], &ms.to_be_bytes(), &[flags], data].concat()
}

/// Two groups of the given frames at 10 fps, starting 5 s into the clock.
fn webm(codec: &str, frames: &[&str], live: bool) -> Vec<u8> {
    let open = |id: u32, body: Vec<u8>| {
        if live {
            [&id.to_be_bytes()[..], &[0xff], &body].concat()
        } else {
            el(id, &body)
        }
    };
    let entry = |n: u8, kind: u8, name: &str| {
        el(0xAE, &[el(0xD7, &[n]), el(0x83, &[kind]), el(0x86, name.as_bytes())].concat())
    };
    let mut seg = el(0x1549A966, &el(0x2AD7B1, &1_000_000u32.to_be_bytes()));
    seg.extend(el(0x1654AE6B, &[entry(1, 2, "A_OPUS"), entry(2, 1, codec)].concat()));
    for g in 0..2u16 {
        let mut c = el(0xE7, &(5000 + 400 * g).to_be_bytes());
        for (i, f) in frames.iter().enumerate() {
            let data = hex(f);
            c.extend(el(0xA3, &block(1, i as i16 * 100, 0x80, b"audio")));
            if g == 1 && i > 0 {
                let group = [el(0xA1, &block(2, i as i16 * 100, 0, &data)), el(0xFB, &[0x9c])].concat();
                c.extend(el(0xA0, &group));
            } else {
                c.extend(el(0xA3, &block(2, i as i16 * 100, if i == 0 { 0x80 } else { 0 }, &data)));
            }
        }
        seg.extend(open(0x1F43B675, c));
    }
    [el(0x1A45DFA3, &el(0x4282, b"webm")), open(0x18538067, seg)].concat()
}

#[test]
fn webm_index() {
    for live in [false, true] {
        let data = webm("V_VP9", &VP9, live);
        let mut movie = Movie::from_bytes(&data).unwrap();
        assert_eq!(&movie.video.codec, b"vp09");
        assert!((movie.duration - 0.8).abs() < 1e-9);
        let sync: Vec<bool> = movie.video.samples.iter().map(|s| s.sync).collect();
        assert_eq!(sync, [true, false, false, false, true, false, false, false]);
        assert_eq!(movie.decode_range(6).unwrap(), 4..=6);
        assert_eq!(movie.select(0., 0.8, 8).unwrap().len(), 8);
        let s = movie.video.samples[6].clone();
        assert!((s.pts - 0.6).abs() < 1e-9);
        assert_eq!(movie.sample_data(&s).unwrap(), hex(VP9[2]));
        for n in 0..data.len() {
            let _ = Movie::from_bytes(&data[..n]);
        }
        for n in (4..data.len()).step_by(3) {
            let mut bad = data.clone();
            bad[n] ^= 0xff;
            let _ = Movie::from_bytes(&bad);
        }
    }
    let err = Movie::from_bytes(&webm("V_VP8", &VP9, false)).err().unwrap().to_string();
    assert!(err.contains("V_VP8"), "{err}");
}

#[test]
fn y4m_output_is_cropped_to_even_size() {
    let mut out = b"YUV4MPEG2 W3 H3 F25:1 Ip A1:1 C420jpeg XYSCSS=420JPEG\nFRAME\n".to_vec();
    out.extend(1..=9);
    out.extend([10, 11, 12, 13, 20, 21, 22, 23]);
    let h = header(3, 3, true, 1);
    let mut got = vec![];
    read_frames(&mut &out[..], h, &[7], &mut |n, p| {
        got.push((n, p));
        Ok(())
    })
    .unwrap();
    let (n, p) = &got[0];
    assert_eq!((*n, p.width, p.height, p.full_range), (7, 2, 2, true));
    assert_eq!(p.planes, [vec![1, 2, 4, 5], vec![10], vec![20]]);
    assert!(read_frames(&mut &out[..], h, &[0, 1], &mut |_, _| Ok(())).is_err());
    assert!(read_frames(&mut &out[..out.len() - 1], h, &[0], &mut |_, _| Ok(())).is_err());
    assert!(stream_size("YUV4MPEG2 W99999 H99999 C420").is_err());
}

fn decoder(codec: Codec, program: &str) -> External {
    External { program: program.into(), codec, config: vec![] }
}

#[test]
fn missing_executable_is_reported() {
    let d = decoder(Codec::Vp9, "/nonexistent/ffmpeg");
    let err = d.decode(vec![hex(VP9[0])], &[0], 1, |_, _| Ok(())).unwrap_err().to_string();
    assert!(err.contains("cannot start"), "{err}");
}

#[test]
fn av1_sequence_header_falls_back_to_config() {
    let key = hex(AV1[0]);
    let mut d = decoder(Codec::Av1, "ffmpeg");
    assert!(d.open(&key[17..]).is_err());
    d.config = [&[0x81, 0, 0x0c, 0][..], &key[2..17]].concat();
    let (h, prefix) = d.open(&key[17..]).unwrap();
    assert_eq!((h, prefix), (header(16, 16, false, 1), &key[2..17]));
}

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success())
}

#[test]
fn real_ffmpeg_returns_exact_pictures() {
    if !have_ffmpeg() {
        eprintln!("ffmpeg not installed; skipping");
        return;
    }
    for (codec, frames, hashes) in [(Codec::Vp9, VP9, VP9_HASH), (Codec::Av1, AV1, AV1_HASH)] {
        let d = decoder(codec, "ffmpeg");
        let mut got = vec![];
        d.decode(frames.map(hex).to_vec(), &[0, 2, 3], 2, |n, p| {
            assert_eq!((p.full_range, p.matrix_coefficients), (false, 1));
            got.push((n, hash(&p)));
            Ok(())
        })
        .unwrap();
        assert_eq!(got, [0, 2, 3].map(|n| (n, hashes[n])));
        let err = d.decode(frames.map(hex).to_vec(), &[1], 1, |_, _| Err("stop here".into()));
        assert!(err.unwrap_err().to_string().contains("stop here"));
    }
    let broken = vec![hex(VP9[0])[..12].to_vec(), vec![0xff; 64]];
    assert!(decoder(Codec::Vp9, "ffmpeg").decode(broken, &[1], 1, |_, _| Ok(())).is_err());
    // Many selections in one request must parse and keep their count.
    let long: Vec<Vec<u8>> = (0..300).map(|_| hex(VP9[0])).collect();
    let wanted: Vec<usize> = (0..300).collect();
    let mut n = 0;
    decoder(Codec::Vp9, "ffmpeg")
        .decode(long, &wanted, 2, |_, _| {
            n += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(n, 300);
}

#[test]
fn movie_paths_follow_opt_in() {
    let data = webm("V_AV1", &AV1, false);
    let mut movie = Movie::read(Cursor::new(&data[..])).unwrap();
    if !ffmpeg_enabled() {
        let err = movie.decode_yuv(2).err().unwrap().to_string();
        assert!(err.contains("--ffmpeg"), "{err}");
    }
    if !have_ffmpeg() {
        return;
    }
    enable_ffmpeg();
    for i in [1, 2, 3, 6, 0] {
        assert_eq!(hash(&movie.decode_yuv(i).unwrap()), AV1_HASH[i % 4]);
    }
    let order = [7, 0, 2, 5, 2, 3];
    let got = movie.decode_each(&order, |_, p| Ok(hash(&p))).unwrap();
    assert_eq!(got, order.map(|i| AV1_HASH[i % 4]));
}
