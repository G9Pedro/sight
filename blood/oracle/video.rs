//! Digests for blood/src/video/container_tests.blood.
use sight::auto_types::Intrinsics;
use sight::image::Img;
use sight::json::json;
use sight::video::*;

fn mix(h: &mut u64, v: u64) {
    *h = (*h ^ v).wrapping_mul(1099511628211);
}
fn text(h: &mut u64, s: &[u8]) {
    mix(h, s.len() as u64);
    for &b in s {
        mix(h, b as u64);
    }
}
struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) % n
    }
}
const START: u64 = 14695981039346656037;

fn atom(name: &[u8], body: &[u8]) -> Vec<u8> {
    [&((body.len() + 8) as u32).to_be_bytes()[..], name, body].concat()
}
fn ints(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|n| n.to_be_bytes()).collect()
}
fn matrix(version: u8, id: u32, m: [u32; 4]) -> Vec<u8> {
    let mut b = vec![0u8; if version == 1 { 96 } else { 84 }];
    b[0] = version;
    let at = if version == 1 { 20 } else { 12 };
    b[at..at + 4].copy_from_slice(&id.to_be_bytes());
    let p = if version == 1 { 52 } else { 40 };
    for (i, o) in [0, 4, 12, 16].iter().enumerate() {
        b[p + o..p + o + 4].copy_from_slice(&m[i].to_be_bytes());
    }
    atom(b"tkhd", &b)
}
fn mdia(handler: &[u8], header: &[u8], stbl: Vec<u8>) -> Vec<u8> {
    let hdlr = [&[0u8; 8][..], handler].concat();
    atom(b"mdia", &[atom(b"mdhd", header), atom(b"hdlr", &hdlr), atom(b"minf", &atom(b"stbl", &stbl))].concat())
}
fn entry(codec: &[u8], child: &[u8]) -> Vec<u8> {
    atom(codec, &[vec![0; 78], atom(child, &[1, 2, 3, 4, 5])].concat())
}
fn stsd(e: Vec<u8>) -> Vec<u8> {
    atom(b"stsd", &[ints(&[0, 1]), e].concat())
}
fn payload() -> Vec<u8> {
    (0..45u8).collect()
}
fn plain() -> Vec<u8> {
    let header = ints(&[0, 0, 0, 1000, 400]);
    let video = [
        stsd(entry(b"avc1", b"avcC")),
        atom(b"stsc", &ints(&[0, 1, 1, 3, 1])),
        atom(b"co64", &ints(&[0, 1, 0, 8])),
        atom(b"stsz", &ints(&[0, 0, 3, 15, 14, 16])),
        atom(b"stts", &ints(&[0, 2, 2, 100, 1, 200])),
        atom(b"ctts", &ints(&[1 << 24, 3, 1, 100, 1, 100, 1, (-200i32) as u32])),
        atom(b"stss", &ints(&[0, 2, 1, 3])),
    ]
    .concat();
    let data = [
        stsd(atom(b"gpmd", &[9, 8, 7])),
        atom(b"stsc", &ints(&[0, 1, 1, 2, 1])),
        atom(b"stco", &ints(&[0, 1, 8])),
        atom(b"stsz", &ints(&[0, 5, 2])),
        atom(b"stts", &ints(&[0, 1, 2, 150])),
    ]
    .concat();
    let edit = atom(b"edts", &atom(b"elst", &ints(&[0, 2, 50, u32::MAX, 65536, 400, 0, 65536])));
    let first = atom(b"trak", &[matrix(0, 1, [0, 65536, 0xFFFF0000, 0]), edit, mdia(b"vide", &header, video)].concat());
    let second = atom(b"trak", &[matrix(0, 2, [65536, 0, 0, 65536]), mdia(b"meta", &header, data)].concat());
    let moov = atom(b"moov", &[atom(b"mvhd", &header), first, second].concat());
    [atom(b"mdat", &payload()), moov].concat()
}
fn compact(bits: u32) -> Vec<u8> {
    let header = [ints(&[1 << 24, 0, 0, 0, 0]), ints(&[600, 0, 4000])].concat();
    let sizes: Vec<u8> = match bits {
        4 => vec![0x9a, 0xb0],
        8 => vec![9, 10, 11],
        _ => vec![0, 9, 0, 10, 0, 11],
    };
    let video = [
        stsd(entry(b"hvc1", b"hvcC")),
        atom(b"stsc", &ints(&[0, 2, 1, 2, 1, 2, 1, 1])),
        atom(b"stco", &ints(&[0, 2, 8, 30])),
        atom(b"stz2", &[ints(&[0, bits, 3]), sizes].concat()),
        atom(b"stts", &ints(&[0, 1, 3, 20])),
    ]
    .concat();
    let edit = atom(b"edts", &atom(b"elst", &[ints(&[1 << 24, 1]), ints(&[0, 90, 0, 10]), ints(&[65536])].concat()));
    let trak = atom(b"trak", &[matrix(1, 1, [0xFFFF0000, 0, 0, 0xFFFF0000]), edit, mdia(b"vide", &header, video)].concat());
    let moov = atom(b"moov", &[atom(b"mvhd", &header), trak].concat());
    [atom(b"mdat", &payload()), moov].concat()
}
fn fragmented() -> Vec<u8> {
    let header = ints(&[0, 0, 0, 1000, 400]);
    let empty = [
        stsd(entry(b"avc3", b"avcC")),
        atom(b"stsc", &ints(&[0, 0])),
        atom(b"stco", &ints(&[0, 0])),
        atom(b"stsz", &ints(&[0, 0, 0])),
        atom(b"stts", &ints(&[0, 0])),
    ]
    .concat();
    let trak = atom(b"trak", &[matrix(0, 7, [0, 0xFFFF0000, 65536, 0]), mdia(b"vide", &header, empty)].concat());
    let mvex = atom(b"mvex", &atom(b"trex", &ints(&[0, 7, 1, 100, 5, 0x10000])));
    let moov = atom(b"moov", &[atom(b"mvhd", &header), mvex, trak].concat());
    let mut out = [moov, atom(b"mdat", &payload())].concat();
    let data = out.len() - 45;
    for (k, tick) in [(0u32, 0u32), (1, 1000)] {
        let at = out.len() as u64;
        let tfhd = atom(b"tfhd", &[ints(&[0x000001 | 0x000002 | 0x000020, 7]), (data as u64).to_be_bytes().to_vec(), ints(&[1, 0x10000])].concat());
        let tfdt = atom(b"tfdt", &ints(&[0, tick]));
        let run = atom(b"trun", &ints(&[0x000001 | 0x000004 | 0x000200 | 0x000800 | 0x01000000, 2, k * 10, 0, 4, 20, 5, (-10i32) as u32]));
        let more = atom(b"trun", &ints(&[0x000100 | 0x000400, 2, 90, 0x10000, 80, 0]));
        out.extend(atom(b"moof", &atom(b"traf", &[tfhd, tfdt, run, more].concat())));
        let _ = at;
    }
    let tfhd = atom(b"tfhd", &ints(&[0x020000 | 0x000008 | 0x000010, 7, 50, 3]));
    let run = atom(b"trun", &ints(&[0x000001, 2, 0]));
    out.extend(atom(b"moof", &atom(b"traf", &[tfhd, run].concat())));
    out
}
fn track(h: &mut u64, t: &Track) {
    text(h, &t.codec);
    text(h, &t.config);
    mix(h, t.rotation as u64);
    mix(h, t.samples.len() as u64);
    for s in &t.samples {
        sample(h, s);
    }
}
fn sample(h: &mut u64, s: &Sample) {
    mix(h, s.offset);
    mix(h, s.size as u64);
    mix(h, s.pts.to_bits());
    mix(h, s.duration.to_bits());
    mix(h, s.sync as u64);
}
fn picks(h: &mut u64, r: Result<Vec<usize>, sight::Error>) {
    match r {
        Ok(v) => {
            mix(h, v.len() as u64);
            for i in v {
                mix(h, i as u64);
            }
        }
        Err(e) => text(h, e.to_string().as_bytes()),
    }
}
fn movie(h: &mut u64, data: &[u8]) {
    match Movie::from_bytes(data) {
        Err(e) => text(h, e.to_string().as_bytes()),
        Ok(m) => {
            track(h, &m.video);
            mix(h, m.metadata.len() as u64);
            for t in &m.metadata {
                track(h, t);
            }
            mix(h, m.duration.to_bits());
            picks(h, m.select(0., 10., 2));
            picks(h, m.select(0.05, 0.2, 1));
            picks(h, m.select(0., 0.3, 40));
        }
    }
}
fn containers() {
    for (name, data) in [("plain", plain()), ("four", compact(4)), ("eight", compact(8)), ("sixteen", compact(16)), ("fragmented", fragmented())] {
        let mut whole = START;
        movie(&mut whole, &data);
        let mut cut = START;
        for i in 0..data.len() {
            movie(&mut cut, &data[..i]);
        }
        let mut changed = START;
        for i in 0..data.len() {
            for v in [0u8, 1, 2, 255, data[i] ^ 128, data[i].wrapping_add(1)] {
                let mut bad = data.clone();
                bad[i] = v;
                movie(&mut changed, &bad);
            }
        }
        println!("{name} {} {whole} {cut} {changed}", data.len());
    }
}

fn with_metadata(codec: [u8; 4], config: &[u8], bodies: &[&[u8]]) -> Vec<u8> {
    let header = ints(&[0, 0, 0, 1000, 400]);
    let table = |e: Vec<u8>, at: u32, sizes: Vec<u32>| {
        let n = sizes.len() as u32;
        [
            stsd(e),
            atom(b"stsc", &ints(&[0, 1, 1, n, 1])),
            atom(b"stco", &ints(&[0, 1, at])),
            atom(b"stsz", &[ints(&[0, 0, n]), ints(&sizes)].concat()),
            atom(b"stts", &ints(&[0, 1, n, 500])),
        ]
        .concat()
    };
    let all: Vec<u8> = bodies.concat();
    let video = atom(b"trak", &mdia(b"vide", &header, table(entry(b"avc1", b"avcC"), 8, vec![1])));
    let sizes = bodies.iter().map(|b| b.len() as u32).collect();
    let data = atom(b"trak", &mdia(b"meta", &header, table(atom(&codec, config), 9, sizes)));
    let moov = atom(b"moov", &[atom(b"mvhd", &header), video, data].concat());
    [atom(b"mdat", &[vec![0], all, vec![0]].concat()), moov].concat()
}
fn telemetry_of(codec: [u8; 4], config: &[u8], bodies: &[&[u8]]) -> (u64, String) {
    let data = with_metadata(codec, config, bodies);
    let mut m = Movie::from_bytes(&data).unwrap();
    let mut h = START;
    let mut summary = String::new();
    match m.telemetry() {
        Err(e) => {
            summary = e.to_string();
            text(&mut h, summary.as_bytes());
        }
        Ok(t) => {
            for list in [&t.gyro, &t.accel] {
                mix(&mut h, list.len() as u64);
                for s in list {
                    mix(&mut h, s.time.to_bits());
                    for v in s.value {
                        mix(&mut h, v.to_bits());
                    }
                    text(&mut h, s.units.as_bytes());
                    mix(&mut h, s.orientation.is_some() as u64);
                    text(&mut h, s.orientation.clone().unwrap_or_default().as_bytes());
                }
            }
            mix(&mut h, t.fields.len() as u64);
            for f in &t.fields {
                mix(&mut h, f.time.to_bits());
                text(&mut h, f.key.as_bytes());
                text(&mut h, &f.value);
            }
            if let Some(d) = &t.dji {
                mix(&mut h, d.focal_pixels.map_or(1, |v| v.to_bits() as u64));
                mix(&mut h, d.readout_ticks.map_or(1, |v| v + 2));
                mix(&mut h, d.imu_rate_hz.map_or(1, |v| v + 2));
                mix(&mut h, d.attitudes.len() as u64);
                for a in &d.attitudes {
                    mix(&mut h, a.pts.to_bits());
                    mix(&mut h, a.timestamp.map_or(1, |v| v.wrapping_add(2)));
                    mix(&mut h, a.vsync.map_or(1, |v| v.wrapping_add(2)));
                    mix(&mut h, a.offset.map_or(1, |v| v.to_bits() as u64));
                    for q in &a.wxyz {
                        for v in q {
                            mix(&mut h, v.to_bits() as u64);
                        }
                    }
                }
            }
            summary = t.summary();
            text(&mut h, summary.as_bytes());
        }
    }
    (h, summary)
}
fn mutations(name: &str, codec: [u8; 4], config: &[u8], first: &[u8], rest: &[u8]) {
    let run = |config: &[u8], a: &[u8], b: &[u8]| {
        if b.is_empty() {
            telemetry_of(codec, config, &[a]).0
        } else {
            telemetry_of(codec, config, &[a, b]).0
        }
    };
    let mut h = START;
    mix(&mut h, run(config, first, rest));
    for which in 0..3 {
        let data: &[u8] = [first, rest, config][which];
        for i in 0..data.len() {
            let mut variants = vec![data[..i].to_vec()];
            for v in [0u8, 1, 2, 8, 127, 255, data[i] ^ 128, data[i].wrapping_add(1), data[i] ^ 4] {
                let mut bad = data.to_vec();
                bad[i] = v;
                variants.push(bad);
            }
            for bad in variants {
                let mut parts = [first, rest, config];
                parts[which] = &bad;
                mix(&mut h, run(parts[2], parts[0], parts[1]));
            }
        }
    }
    println!("{name} {h}");
}
fn record(key: &[u8], ty: u8, stride: u8, n: u16, data: &[u8]) -> Vec<u8> {
    let mut out = [key, &[ty, stride], &n.to_be_bytes()[..], data].concat();
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out
}
fn gpmf_sample() -> Vec<u8> {
    let stream = [
        record(b"SCAL", b's', 2, 3, &[0, 1, 0, 2, 255, 252]),
        record(b"SIUN", b'c', 5, 1, b"m/s\xb2\0"),
        record(b"ORIN", b'c', 3, 1, b"ZxY"),
        record(b"ACCL", b's', 6, 2, &[0, 4, 255, 254, 0, 0, 0, 2, 0, 4, 128, 6]),
        record(b"SCAL", b'f', 4, 1, &2.5f32.to_be_bytes()),
        record(b"UNIT", b'c', 6, 1, b"rad/s\0"),
        record(b"GYRO", b'l', 12, 1, &ints(&[5, u32::MAX, 100])),
        record(b"SCAL", b'B', 1, 1, &[200]),
        record(b"GYRO", b'd', 24, 1, &[1.5f64.to_be_bytes(), (-2.25f64).to_be_bytes(), 1e300f64.to_be_bytes()].concat()),
        record(b"SCAL", b'b', 1, 1, &[250]),
        record(b"ACCL", b'S', 6, 1, &[255, 255, 0, 1, 128, 0]),
        record(b"ACCL", b'L', 12, 1, &ints(&[1, u32::MAX, 7])),
        record(b"SHUT", b'f', 4, 2, &[0; 8]),
        record(b"STMP", b'J', 8, 1, &[0; 8]),
    ]
    .concat();
    record(b"DEVC", 0, 1, (stream.len() + 8) as u16, &record(b"STRM", 0, 1, stream.len() as u16, &stream))
}
fn msg(id: u8, data: &[u8]) -> Vec<u8> {
    [&[id * 8 + 2, data.len() as u8][..], data].concat()
}
fn telemetry_cases() {
    mutations("gpmf", *b"gpmd", &[], &gpmf_sample(), &[]);
    let line = "x[focal_len: 24.0] [iso : 100] [bogus: 1] [latitude:\u{a0}1.5\u{3000}] [abs_alt: a: b] [shutter [fnum] [gb_yaw:\u{85} 2";
    let timed = [&(line.len() as u16).to_be_bytes()[..], line.as_bytes()].concat();
    mutations("text", *b"tx3g", &[], &timed, &[]);
    let key = |id: u32, name: &[u8]| atom(&id.to_be_bytes(), &atom(b"keyd", name));
    let cfg = [
        vec![0; 8],
        atom(b"keys", &[key(1, b"mdtacom.apple.quicktime.camera.identifier"), key(2, b"mdtaa\0"), key(1, b"mdtasecond")].concat()),
    ]
    .concat();
    let data = [atom(&1u32.to_be_bytes(), b"camera"), atom(&2u32.to_be_bytes(), b"lens")].concat();
    mutations("apple", *b"mebx", &cfg, &data, &[]);
    let head = msg(1, &msg(1, b"dvtm_WM169.proto"));
    let lens = msg(8, &[&[13][..], &455.5f32.to_le_bytes()].concat());
    let clip = msg(1, &[head, msg(4, &[8, 200, 3]), lens, msg(10, &[8, 100])].concat());
    let float = |id: u8, v: f32| [&[id * 8 + 5][..], &v.to_le_bytes()].concat();
    let quat = msg(3, &[float(1, 0.6), float(2, 0.8), float(3, 0.0), float(4, 0.0), float(5, 9.0)].concat());
    let other = [&[17u8][..], &[0; 8]].concat();
    let frame = msg(3, &msg(3, &msg(2, &[vec![8, 5, 16, 255, 255, 255, 255, 255, 255, 255, 255, 255, 1], float(4, 0.25), other, quat.clone(), quat].concat())));
    mutations("dji", *b"djmd", &[], &[clip, frame.clone()].concat(), &frame);
    for codec in [*b"abcd", [0, b'"', b'\\', 7], [b' ', 0xc2, 0xa0, b' '], [0xc3, 0xa9, b'\t', b'x'], [255, b'\'', 127, b'\n']] {
        let (h, summary) = telemetry_of(codec, &[], &[b"z"]);
        println!("codec {h} {summary}");
    }
}
fn sensors(r: &mut Rng) {
    let mut h = START;
    for case in 0..300 {
        let mut gyro = vec![];
        let mut accel = vec![];
        let noise = |r: &mut Rng, span: f64| (r.next(2001) as f64 - 1000.) / 1000. * span;
        let gap = if case % 5 == 0 { 0.06 } else { 0.04 };
        let mut t = -0.02;
        while t < 1.05 {
            t += 0.01 + r.next(1000) as f64 / 1000. * if case % 3 == 0 { gap } else { 0.02 };
            let g = if case % 7 == 0 { 0.04 } else { 0.015 };
            gyro.push(MotionSample { time: t, value: [noise(r, g), noise(r, g), noise(r, g)], units: if case % 11 == 3 { "deg/s" } else { "rad/s" }.into(), orientation: None });
            let spread = if case % 13 == 5 { 0.5 } else { 0.1 };
            accel.push(MotionSample { time: t, value: [1.0 + noise(r, spread), -2.0 + noise(r, spread), 9.5 + noise(r, spread)], units: ["m/s²", "m/s2", "m/s^2", "g"][if case % 17 == 4 { 3 } else { case % 3 }].into(), orientation: if case % 4 == 1 { Some("ZXY".into()) } else { None } });
        }
        if case % 19 == 7 {
            accel[3].orientation = Some("YXZ".into());
        }
        if case % 23 == 9 {
            gyro.swap(3, 4);
        }
        let axes = [[1., 0., 0., 0., 1., 0., 0., 0., 1.], [0., 1., 0., 0., 0., 1., 1., 0., 0.], [1., 0., 0., 0., 1., 0., 0., 0., -1.]][if case % 29 == 8 { 2 } else { case % 2 }];
        let telemetry = Telemetry { gyro, accel, ..Default::default() };
        let start = r.next(30) as f64 / 100.;
        match telemetry.stationary_up(start, start + 0.45 + r.next(20) as f64 / 100., axes) {
            Ok(v) => {
                for x in v {
                    mix(&mut h, x.to_bits());
                }
            }
            Err(e) => text(&mut h, e.to_string().as_bytes()),
        }
    }
    println!("stationary {h}");
}
fn with_table(codec: &[u8], samples: &[Sample]) -> Vec<u8> {
    let header = ints(&[0, 0, 0, 1000, 400]);
    let n = samples.len() as u32;
    let sizes: Vec<u32> = samples.iter().map(|s| s.size as u32).collect();
    let mut stts = vec![0, n];
    for (i, s) in samples.iter().enumerate() {
        let next = samples.get(i + 1).map_or(s.pts + 0.125, |x| x.pts);
        stts.extend([1, ((next - s.pts) * 1000.) as u32]);
    }
    let sync: Vec<u32> = (0..n).filter(|&i| samples[i as usize].sync).map(|i| i + 1).collect();
    let first = (samples[0].pts * 1000.) as u32;
    let stbl = [
        stsd(entry(codec, b"avcC")),
        atom(b"stsc", &ints(&[0, 1, 1, n, 1])),
        atom(b"stco", &ints(&[0, 1, 8])),
        atom(b"stsz", &[ints(&[0, 0, n]), ints(&sizes)].concat()),
        atom(b"stts", &ints(&stts)),
        atom(b"ctts", &ints(&[0, 1, n, first])),
        atom(b"stss", &[ints(&[0, sync.len() as u32]), ints(&sync)].concat()),
    ]
    .concat();
    let trak = atom(b"trak", &mdia(b"vide", &header, stbl));
    let moov = atom(b"moov", &[atom(b"mvhd", &header), trak].concat());
    [atom(b"mdat", &[0; 256]), moov].concat()
}
fn frames(r: &mut Rng) {
    let mut h = START;
    for case in 0..3000 {
        let n = 1 + r.next(40) as usize;
        let mut t = 0.0;
        let samples: Vec<Sample> = (0..n)
            .map(|_| {
                t += r.next(4) as f64 * 0.125;
                Sample { offset: 0, size: r.next(5) as usize, pts: t, duration: 0.125, sync: r.next(3) == 0 }
            })
            .collect();
        let data = with_table(if case % 4 == 0 { b"jpeg" } else { b"avc1" }, &samples);
        let m = Movie::from_bytes(&data).unwrap();
        let start = r.next(9) as f64 * 0.125 - 0.125;
        let end = start + r.next(40) as f64 * 0.25;
        let want = r.next(12) as usize;
        picks(&mut h, m.select(start, end, want));
    }
    println!("select {h}");
}
fn turned(r: &mut Rng) {
    let mut h = START;
    for case in 0..200 {
        let (w, ht) = (1 + r.next(24) as usize, 1 + r.next(24) as usize);
        let mut img = Img::new(w, ht, [0; 3]);
        for v in &mut img.px {
            *v = r.next(256) as u8;
        }
        let max = if case % 5 == 0 { None } else { Some(r.next(30) as u32) };
        let out = display(img, [0, 90, 180, 270][case % 4], max);
        mix(&mut h, out.w as u64);
        mix(&mut h, out.h as u64);
        for v in out.px {
            mix(&mut h, v as u64);
        }
    }
    println!("display {h}");
}
fn shutters(r: &mut Rng) {
    let s = Shutter { focal: 700., center: [319.5, 239.5], readout_s: 0.024, omega: [1.2, -0.7, 0.2] };
    for p in [[42., 18.], [274., 233.], [555., 442.]] {
        let q = s.rectify(p, 480).unwrap();
        println!("rectify {} {}", q[0].to_bits(), q[1].to_bits());
    }
    let k = Intrinsics { width: 64, height: 48, cx: 31.5, cy: 23.5, focal: 50., ..Default::default() };
    let calibration = sight::shutter::Calibration::parse(
        &json!({"readoutS":0.024,"gyroTimeOffsetS":0.01,"gyroToCamera":[0,1,0,-1,0,0,0,0,1]}),
        k.clone(),
    )
    .unwrap();
    let gyro: Vec<MotionSample> = (0..8)
        .map(|i| MotionSample { time: i as f64 * 0.04, value: [3.0 - i as f64, 0.5 * i as f64, -1.0], units: "rad/s".into(), orientation: None })
        .collect();
    let mut h = START;
    for i in 0..30 {
        let mut img = Img::new(64, 48, [0; 3]);
        for v in &mut img.px {
            *v = r.next(256) as u8;
        }
        match calibration.correct(img, &gyro, i as f64 * 0.01) {
            Ok(out) => {
                for v in out.px {
                    mix(&mut h, v as u64);
                }
            }
            Err(e) => text(&mut h, e.to_string().as_bytes()),
        }
    }
    println!("shutter {h}");
    let mut h = START;
    for bad in [
        json!({}),
        json!({"readoutS":"a"}),
        json!({"readoutS":0.02}),
        json!({"readoutS":0.02,"gyroTimeOffsetS":0}),
        json!({"readoutS":0.02,"gyroTimeOffsetS":0,"gyroToCamera":[1,0,0]}),
        json!({"readoutS":0.02,"gyroTimeOffsetS":0,"gyroToCamera":[1,0,0,0,1,0,0,0,"1"]}),
        json!({"readoutS":0.02,"gyroTimeOffsetS":0,"gyroToCamera":[1,0,0,0,1,0,0,0,-1]}),
        json!({"readoutS":0,"gyroTimeOffsetS":0,"gyroToCamera":[1,0,0,0,1,0,0,0,1]}),
        json!({"readoutS":2,"gyroTimeOffsetS":0,"gyroToCamera":[1,0,0,0,1,0,0,0,1]}),
    ] {
        match sight::shutter::Calibration::parse(&bad, k.clone()) {
            Ok(_) => mix(&mut h, 1),
            Err(e) => text(&mut h, e.to_string().as_bytes()),
        }
    }
    println!("parse {h}");
}
fn main() {
    let mut r = Rng(0x9e3779b97f4a7c15);
    containers();
    telemetry_cases();
    sensors(&mut r);
    frames(&mut r);
    turned(&mut r);
    shutters(&mut r);
}
