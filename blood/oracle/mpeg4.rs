//! Prints what Rust's MPEG-4 Visual decoder makes of a set of streams, for
//! `src/video/mpeg4_tests.blood`. `./oracle.sh mpeg4 MODE FILE...` takes MP4 files and raw
//! `.h263` streams: `frames` decodes in order, `anchors` exports every third sample only, `fuzz`
//! decodes damaged samples, `bench` times a stream and `fixtures` needs no file: it prints the
//! Rust test streams and digests of damaged copies of them. Each stream is also written next to
//! itself as `FILE.bin` (u32 config length, config, u32 sample count, length-prefixed samples).
use sight::video::mpeg4::Decoder;
use sight::video::{Movie, Yuv420};

fn fnv(h: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(1099511628211))
}

fn picture(y: &Yuv420) -> String {
    let h = y.planes.iter().fold(14695981039346656037, |h, p| fnv(h, p));
    format!("{}x{} {} {} {h}", y.width, y.height, u8::from(y.full_range), y.matrix_coefficients)
}

fn refusal(e: &sight::Error) -> String {
    format!("{} {e}", e.code())
}

fn decode(d: &mut Decoder, data: &[u8], export: bool) -> String {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.decode(data, export))) {
        Ok(Ok(Some(y))) => picture(&y),
        Ok(Ok(None)) => "none".into(),
        Ok(Err(e)) => refusal(&e),
        Err(_) => "panic".into(),
    }
}

/// Splits a short video stream at its picture start codes.
fn pictures(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut at: Vec<usize> =
        (0..bytes.len() - 2).filter(|&i| bytes[i] == 0 && bytes[i + 1] == 0 && bytes[i + 2] & 0xfc == 0x80).collect();
    at.push(bytes.len());
    at.windows(2).map(|w| bytes[w[0]..w[1]].to_vec()).collect()
}

fn load(path: &str) -> (Vec<u8>, Vec<Vec<u8>>) {
    if path.ends_with(".h263") {
        return (vec![], pictures(&std::fs::read(path).unwrap()));
    }
    let mut movie = Movie::open(std::path::Path::new(path)).unwrap();
    // Offsets follow decode order; `samples` is sorted for presentation.
    let mut samples = movie.video.samples.clone();
    samples.sort_by_key(|s| s.offset);
    let data = samples.iter().map(|s| movie.sample_data(s).unwrap()).collect();
    (movie.video.config.clone(), data)
}

/// Folds what the decoder makes of every cut and every inverted byte of the Rust test streams,
/// each sample after its undamaged predecessors.
fn damage(label: &str, config: &[u8], data: &[Vec<u8>]) {
    let mut h = 14695981039346656037;
    for k in 0..data.len() {
        let mut outcome = |bad: &[u8]| {
            let mut decoder = Decoder::new(config).unwrap();
            for d in &data[..k] {
                let _ = decoder.decode(d, false);
            }
            h = fnv(h, decode(&mut decoder, bad, true).as_bytes());
        };
        for n in 0..data[k].len() {
            outcome(&data[k][..n]);
        }
        for n in 0..data[k].len() {
            let mut bad = data[k].clone();
            bad[n] ^= 255;
            outcome(&bad);
        }
    }
    println!("{label} damage: {h}");
}

/// The test streams of `src/video/mpeg4.rs`: its MP4 and its two short video pictures.
fn fixtures() {
    let clip = include_bytes!("../src/video/mpeg4/seek.mp4");
    let movie = Movie::from_bytes(clip).unwrap();
    let mut samples = movie.video.samples.clone();
    samples.sort_by_key(|s| s.offset);
    let data: Vec<Vec<u8>> =
        samples.iter().map(|s| clip[s.offset as usize..s.offset as usize + s.size].to_vec()).collect();
    let at = clip.windows(4).position(|w| w == b"esds").unwrap();
    let size = u32::from_be_bytes(clip[at - 4..at].try_into().unwrap()) as usize;
    let hex = |b: &[u8]| b.iter().map(|b| format!("{b:02x}")).collect::<String>();
    println!("esds: {}", hex(&clip[at + 4..at - 4 + size]));
    println!("config: {}", hex(&movie.video.config));
    let mut decoder = Decoder::new(&movie.video.config).unwrap();
    for (k, d) in data.iter().enumerate() {
        println!("sample {k}: {}", hex(d));
        println!("picture {k}: {}", decode(&mut decoder, d, true));
    }
    let short = include_bytes!("../src/video/mpeg4/short.h263");
    println!("short: {}", hex(short));
    damage("seek", &movie.video.config, &data);
    damage("short", &[], &[short[..325].to_vec(), short[325..].to_vec()]);
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap();
    if mode == "fixtures" {
        return fixtures();
    }
    for path in args {
        let (config, data) = load(&path);
        let name = std::path::Path::new(&path).file_name().unwrap().to_string_lossy().replace(".mp4", "");
        let mut dump = (config.len() as u32).to_le_bytes().to_vec();
        dump.extend(&config);
        dump.extend((data.len() as u32).to_le_bytes());
        for d in &data {
            dump.extend((d.len() as u32).to_le_bytes());
            dump.extend(d);
        }
        std::fs::write(format!("{}.bin", path.trim_end_matches(".mp4")), dump).unwrap();
        let mut decoder = match Decoder::new(&config) {
            Ok(d) => d,
            Err(e) => {
                println!("{name} config: {}", refusal(&e));
                continue;
            }
        };
        match mode.as_str() {
            "frames" | "anchors" => {
                for (k, d) in data.iter().enumerate() {
                    println!("{name} {k}: {}", decode(&mut decoder, d, mode == "frames" || k % 3 == 0));
                }
            }
            "bench" => {
                for _ in 0..3 {
                    let mut decoder = Decoder::new(&config).unwrap();
                    let start = std::time::Instant::now();
                    for d in &data {
                        let _ = decoder.decode(d, true);
                    }
                    println!("bench {name} {} frames {} ms", data.len(), start.elapsed().as_millis());
                }
            }
            _ => {
                let mut s = 2463534242u64;
                for trial in 0..400 {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let k = trial % data.len().min(8);
                    let mut bad = data[k].clone();
                    let at = (s >> 33) as usize % bad.len();
                    // Every third trial cuts the sample short, the rest flip one bit.
                    if trial % 3 == 0 {
                        bad.truncate(at);
                    } else {
                        bad[at] ^= 1 << ((s >> 20) & 7);
                    }
                    let mut decoder = Decoder::new(&config).unwrap();
                    for d in &data[..k] {
                        let _ = decoder.decode(d, false);
                    }
                    println!("{name} {trial}: {}", decode(&mut decoder, &bad, true));
                }
            }
        }
    }
}
