//! Prints what Rust's H.264 decoder makes of a set of streams, for `src/video/avc_tests.blood`.
//! `./oracle.sh avc MODE FILE.mp4...`: `frames` decodes in order, `probe` reads P statistics,
//! `fuzz` decodes damaged access units,
//! `raw` writes the first picture's planes to `FILE.rust.yuv`, `damage` needs no file and
//! digests the outcomes of damaged copies of the Rust test streams. Each stream is also written next to itself as
//! `FILE.bin` (u32 config length, config, u32 sample count, then length-prefixed samples).
use sight::video::avc::{probe, Decoder};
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

fn decode(d: &mut Decoder, data: &[u8]) -> String {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.decode(data, true, true))) {
        Ok(Ok(Some(y))) => picture(&y),
        Ok(Ok(None)) => "none".into(),
        Ok(Err(e)) => refusal(&e),
        Err(_) => "panic".into(),
    }
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// Folds what `decode` makes of every cut and every inverted byte of the two Rust test streams.
fn damage() {
    let tests = include_str!("../src/video/tests.rs");
    for name in ["HIGH", "BASELINE"] {
        let at = tests.find(&format!("const {name}:")).unwrap();
        let parts: Vec<&str> = tests[at..].split('"').skip(1).step_by(2).take(2).collect();
        let (config, unit) = (hex(parts[0]), hex(parts[1]));
        let outcome = |data: &[u8]| match sight::video::avc::decode(&config, data) {
            Ok(y) => picture(&y).rsplit(' ').next().unwrap().to_owned(),
            Err(e) => refusal(&e),
        };
        let mut h = 14695981039346656037;
        for i in 0..unit.len() {
            h = fnv(h, outcome(&unit[..i]).as_bytes());
        }
        for i in 4..unit.len() {
            let mut bad = unit.clone();
            bad[i] ^= 255;
            h = fnv(h, outcome(&bad).as_bytes());
        }
        println!("{name} damage: {h}");
    }
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap();
    if mode == "damage" {
        return damage();
    }
    for path in args {
        let mut movie = Movie::open(std::path::Path::new(&path)).unwrap();
        let config = movie.video.config.clone();
        // Offsets follow decode order; `samples` is sorted for presentation.
        let mut samples = movie.video.samples.clone();
        samples.sort_by_key(|s| s.offset);
        let data: Vec<Vec<u8>> = samples.iter().map(|s| movie.sample_data(s).unwrap()).collect();
        let mut dump = (config.len() as u32).to_le_bytes().to_vec();
        dump.extend(&config);
        dump.extend((data.len() as u32).to_le_bytes());
        for d in &data {
            dump.extend((d.len() as u32).to_le_bytes());
            dump.extend(d);
        }
        std::fs::write(format!("{}.bin", path.trim_end_matches(".mp4")), dump).unwrap();
        let name = std::path::Path::new(&path).file_stem().unwrap().to_string_lossy().into_owned();
        let mut decoder = match Decoder::new(&config) {
            Ok(d) => d,
            Err(e) => {
                println!("{name} config: {}", refusal(&e));
                continue;
            }
        };
        match mode.as_str() {
            "raw" => {
                let y = decoder.decode(&data[0], true, true).unwrap().unwrap();
                std::fs::write(format!("{}.rust.yuv", path.trim_end_matches(".mp4")), y.planes.concat()).unwrap();
            }
            "frames" => {
                for (k, d) in data.iter().enumerate() {
                    println!("{name} {k}: {}", decode(&mut decoder, d));
                }
            }
            "probe" => {
                for (k, d) in data.iter().enumerate() {
                    let line = match probe(&config, d) {
                        Ok(Some(m)) => format!(
                            "{} {} {} {}",
                            m.inter_pixels,
                            m.intra_pixels,
                            m.skip_pixels,
                            m.displacement_sum.to_bits()
                        ),
                        Ok(None) => "none".into(),
                        Err(e) => refusal(&e),
                    };
                    println!("{name} {k}: {line}");
                }
            }
            _ => {
                let mut s = 2463534242u64;
                for trial in 0..400 {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let k = trial % data.len().min(8);
                    let mut bad = data[k].clone();
                    let at = 4 + (s >> 33) as usize % (bad.len() - 4);
                    // Every third trial cuts the first unit short, the rest flip one bit.
                    if trial % 3 == 0 {
                        let first = u32::from_be_bytes(bad[..4].try_into().unwrap()) as usize;
                        let keep = 1 + (s >> 33) as usize % first;
                        bad = (keep as u32).to_be_bytes().iter().chain(&bad[4..4 + keep]).copied().collect();
                    } else {
                        bad[at] ^= 1 << ((s >> 20) & 7);
                    }
                    let mut decoder = Decoder::new(&config).unwrap();
                    for d in &data[..k] {
                        let _ = decoder.decode(d, false, true);
                    }
                    println!("{name} {trial}: {}", decode(&mut decoder, &bad));
                }
            }
        }
    }
}
