//! Values for blood/src/ingest_tests.blood: the same synthetic inputs, ingested by the Rust release.
use sight::auto_types::{AutoArgs, IngestedPacket};
use sight::image::Img;
use sight::ingest::*;
use std::fmt::Write;
use std::path::PathBuf;

fn texture(seed: u64, w: usize) -> Vec<u8> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) % 256) as u8
    };
    (0..(w / 6) * 9).map(|_| next()).collect()
}
fn frame(t: &[u8], offset: usize, blur: bool) -> Img {
    let (w, h) = (96usize, 54usize);
    let cols = t.len() / 9;
    let mut img = Img::new(w, h, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            let v = if blur {
                t[(y / 6) * cols + (x + offset) / 6] / 8 + 100
            } else {
                t[(y / 6) * cols + (x + offset) / 6]
            };
            img.set(x as i64, y as i64, [v, v.wrapping_add(40), 255 - v]);
        }
    }
    img
}
fn atom(name: &[u8], body: &[u8]) -> Vec<u8> {
    [&((body.len() + 8) as u32).to_be_bytes()[..], name, body].concat()
}
fn ints(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|n| n.to_be_bytes()).collect()
}
/// Still pictures as a movie at 10 per second, every sample a sync sample.
fn png_movie(samples: &[Vec<u8>]) -> Vec<u8> {
    let n = samples.len() as u32;
    let entry = atom(b"png ", &[0; 78]);
    let mut sizes = vec![0, 0, n];
    sizes.extend(samples.iter().map(|s| s.len() as u32));
    let table = atom(
        b"stbl",
        &[
            atom(b"stsd", &[ints(&[0, 1]), entry].concat()),
            atom(b"stsc", &ints(&[0, 1, 1, n, 1])),
            atom(b"co64", &ints(&[0, 1, 0, 8])),
            atom(b"stsz", &ints(&sizes)),
            atom(b"stts", &ints(&[0, 1, n, 100])),
        ]
        .concat(),
    );
    let header = ints(&[0, 0, 0, 1000, 100 * n]);
    let mdia = atom(
        b"mdia",
        &[atom(b"mdhd", &header), atom(b"hdlr", b"\0\0\0\0\0\0\0\0vide"), atom(b"minf", &table)].concat(),
    );
    let moov = atom(b"moov", &[atom(b"mvhd", &header), atom(b"trak", &mdia)].concat());
    [atom(b"mdat", &samples.concat()), moov].concat()
}

fn dump(p: &IngestedPacket) -> String {
    let mut s = String::new();
    for (i, f) in p.frames.iter().enumerate() {
        let ts = f.timestamp_s.map(|v| format!("{v}")).unwrap_or("-".into());
        let take = f.take.clone().unwrap_or("-".into());
        let mask = p.masks[i]
            .as_ref()
            .map(|m| format!("{}x{}:{}", m.width, m.height, m.foreground.iter().map(|&v| v as u64).sum::<u64>()))
            .unwrap_or("-".into());
        writeln!(s, "{} {} {ts} {take} {}x{} {} {mask}", f.id, f.path.display(), f.width, f.height, f.sharpness)
            .unwrap();
    }
    if let Some(k) = &p.intrinsics {
        writeln!(s, "lens {}x{} {} {} {}", k.width, k.height, k.focal, k.cx, k.cy).unwrap();
    }
    for f in &p.footprints {
        writeln!(
            s,
            "footprint {} {:?} {:?} {:?}",
            f.id.clone().unwrap_or_default(),
            f.rings.iter().map(Vec::len).collect::<Vec<_>>(),
            f.height_m,
            f.kind
        )
        .unwrap();
    }
    for r in &p.requests {
        writeln!(s, "request {} [{}]", r.id, r.definition).unwrap();
    }
    for h in &p.scale_hints {
        writeln!(s, "hint {} {} {}", h.kind, h.value_m, h.sigma_m).unwrap();
    }
    if let Some(l) = &p.location {
        writeln!(
            s,
            "location {:?} {:?} {}",
            l.lng_lat,
            l.footprints_path.as_ref().map(|p| p.display().to_string()),
            l.ortho_meta.is_some()
        )
        .unwrap();
    }
    writeln!(s, "flags {} {} {}", p.full_optical, p.has_masks, p.allow_intrinsics_drift).unwrap();
    for w in &p.warnings {
        writeln!(s, "warning {w}").unwrap();
    }
    s
}

fn write(path: &str, bytes: &[u8]) {
    std::fs::create_dir_all(std::path::Path::new(path).parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}
fn png(img: &Img) -> Vec<u8> {
    sight::codec::encode_png(&img.px, img.w, img.h, 3).unwrap()
}

fn main() {
    let dir = std::env::temp_dir().join(format!("sight-oracle-ingest-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::env::set_current_dir(&dir).unwrap();

    let t = texture(7, 600);
    for (i, name) in
        ["frames/a/1.png", "frames/a/2.png", "frames/a-b.png", "frames/3.png", "frames/10.png", "extra.png"]
            .iter()
            .enumerate()
    {
        write(&format!("in/{name}"), &png(&frame(&t, 3 * i, i == 3)));
    }
    write("in/frames/broken.png", b"not a picture");
    write("in/frames/notes.txt", b"x");
    write("in/masks/1.png", &png(&frame(&t, 0, false)));
    write("in/masks/10.png.png", &png(&Img::new(48, 27, [1, 0, 0])));
    write("in/inputs.json", "\u{feff}{\"clips\":[{\"take\":\"a\",\"startS\":1.5,\"sampleFramesPerSecond\":2,\"frames\":[\"frames/a/1.png\",{\"file\":\"./frames/a/2.png\",\"id\":\"two\"}]}],\"frames\":[{\"file\":\"frames/3.png\",\"timestamp\":\" 7 \",\"take\":\"b\"},\"extra.png\",{\"path\":\"frames/10.png\",\"id\":12}],\"location\":{\"lngLat\":[4.5,52.1]},\"scaleHints\":[{\"kind\":\"door\",\"valueM\":2.1},{\"kind\":\"bad\",\"valueM\":-1},{\"kind\":\"rail\",\"value_m\":\"0.5\",\"sigma_m\":0.01}],\"measurementRequests\":[\"w\",{\"id\":\"h\",\"definition\":\" height \"},{\"nothing\":1}]}".as_bytes());
    write("in/intrinsics.json", br#"{"size":[192,108],"principal":[95.5,53.5],"focal":150,"fixed":true}"#);
    write("in/footprints.geojson", br#"{"type":"FeatureCollection","features":[{"type":"Feature","id":7,"properties":{"height":" 12.5 m","building":"yes"},"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,0]],[[0,0],[1,0]]]}},{"type":"Feature","properties":{"@id":"way/9","building:levels":"3","buildingPart":"yes"},"geometry":{"type":"MultiPolygon","coordinates":[[[[0,0],[1,0],[1,1]]],[[[2,2],[3,2],[3,3]]]]}},{"type":"Feature","properties":{},"geometry":{"type":"Point","coordinates":[1,2]}},{"type":"Feature","geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1]]]}}]}"#);
    write("in/orthoscene.json", br#"{"gsd":0.1}"#);
    let args = AutoArgs { input: Some("in".into()), out: "out".into(), ..Default::default() };
    println!("== still\n{}", dump(&ingest_packet(&args).unwrap()));
    let subset = AutoArgs { max_frames: Some(3), ..args.clone() };
    println!("== subset\n{}", dump(&ingest_packet(&subset).unwrap()));

    // A pan, a hard cut to other content, then a hover.
    let (a, b) = (texture(11, 1200), texture(12, 1200));
    let samples: Vec<Vec<u8>> = (0..48)
        .map(|i| {
            if i < 24 {
                png(&frame(&a, 4 * i, i % 7 == 3))
            } else if i < 40 {
                png(&frame(&b, 4 * (i - 24), false))
            } else {
                png(&frame(&b, 60, false))
            }
        })
        .collect();
    let movie = png_movie(&samples);
    write("clips/My walk.mp4", &movie);
    let args = AutoArgs { video: Some("clips/My walk.mp4".into()), out: "out".into(), max_frames: Some(14), ..Default::default() };
    let packet = ingest_packet(&args).unwrap();
    println!("== video\n{}", dump(&packet));
    let two = AutoArgs { videos: vec![PathBuf::from("clips"), PathBuf::from("clips/My walk.mp4")], out: "out".into(), max_frames: Some(10), video_start_s: Some(0.5), video_end_s: Some(2.0), ..Default::default() };
    println!("== two\n{}", dump(&ingest_packet(&two).unwrap()));

    let mut flags: sight::json::IndexMap<String, Option<String>> = Default::default();
    for (k, v) in [("out", "grab"), ("at", "0:00.25, 2.0, 99"), ("res", "40p"), ("prefix", "a b")] {
        flags.insert(k.into(), Some(v.into()));
    }
    let result = run_grab_cli("clips/My walk.mp4", &flags).unwrap();
    println!("== grab\n{}", sight::json::to_string_pretty(&result).unwrap());
    println!("== manifest\n{}", std::fs::read_to_string("grab/inputs.json").unwrap());

    for raw in ["42.5", " 02:15s", "1:02:05.5", "x", "1:2:3:4", "-5", "", "inf"] {
        match parse_timestamp_s(raw) {
            Ok(v) => println!("time {raw:?} {v}"),
            Err(e) => println!("time {raw:?} {e}"),
        }
    }
    println!("{:?}", build_grab_timestamps(None, Some(1.0), Some(2.0), 0.3, 10).unwrap());
    println!("{}", build_grab_timestamps(None, Some(3.0), Some(2.0), 1.0, 10).unwrap_err());
    println!("{}", build_grab_timestamps(None, None, Some(2.0), 1.0, 10).unwrap_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
