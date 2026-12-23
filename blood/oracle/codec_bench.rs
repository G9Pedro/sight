//! The Rust side of `codec_bench.sh`: the same modes and digest as `src/codec_bench.blood`.
use sight::codec::{self, png};
use sight::video::{avc, hevc, mpeg4, Movie, Yuv420};
use std::time::Instant;

fn add(h: &mut u64, s: &[u8]) {
    for &x in s {
        *h = (*h ^ x as u64).wrapping_mul(1099511628211);
    }
}

enum Decoder {
    Avc(Box<avc::Decoder>),
    Hevc(Box<hevc::Decoder>),
    Mpeg4(Box<mpeg4::Decoder>),
}
impl Decoder {
    fn new(codec: &[u8; 4], config: &[u8]) -> Self {
        match codec {
            b"avc1" | b"avc3" => Self::Avc(Box::new(avc::Decoder::new(config).unwrap())),
            b"hvc1" | b"hev1" => Self::Hevc(Box::new(hevc::Decoder::new(config).unwrap())),
            _ => Self::Mpeg4(Box::new(mpeg4::Decoder::new(config).unwrap())),
        }
    }
    fn decode(&mut self, data: &[u8]) -> Option<Yuv420> {
        match self {
            Self::Avc(d) => d.decode(data, true, true).unwrap(),
            Self::Hevc(d) => d.decode(data, true).unwrap(),
            Self::Mpeg4(d) => d.decode(data, true).unwrap(),
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mode, path) = (args[1].as_str(), args[2].as_str());
    let iters: usize = args[3].parse().unwrap();
    let mut best = f64::MAX;
    let mut h = 14695981039346656037u64;
    let mut time = |start: Instant| best = best.min(start.elapsed().as_secs_f64() * 1e3);
    match mode {
        "img" | "luma" => {
            let bytes = std::fs::read(path).unwrap();
            for it in 0..iters {
                let start = Instant::now();
                let (img, luma) = codec::decode(&bytes, mode == "luma").unwrap();
                time(start);
                if it == 0 {
                    add(&mut h, &img.px);
                    for v in luma {
                        h = (h ^ v.to_bits() as u64).wrapping_mul(1099511628211);
                    }
                }
            }
        }
        "pngenc" | "jpgenc" => {
            let (img, _) = codec::decode(&std::fs::read(path).unwrap(), false).unwrap();
            for it in 0..iters {
                let start = Instant::now();
                let out = if mode == "pngenc" {
                    png::encode(&img.px, img.w, img.h, 3).unwrap()
                } else {
                    codec::jpeg::encode(&img, 90).unwrap()
                };
                time(start);
                if it == 0 {
                    add(&mut h, &out);
                }
            }
        }
        "video" => {
            let mut movie = Movie::open(std::path::Path::new(path)).unwrap();
            let mut samples = movie.video.samples.clone();
            samples.sort_by_key(|s| s.offset);
            let data: Vec<Vec<u8>> = samples.iter().map(|s| movie.sample_data(s).unwrap()).collect();
            for it in 0..iters {
                let mut d = Decoder::new(&movie.video.codec, &movie.video.config);
                let start = Instant::now();
                for x in &data {
                    let picture = d.decode(x);
                    if it == 0 {
                        if let Some(p) = picture {
                            for plane in &p.planes {
                                add(&mut h, plane);
                            }
                        }
                    }
                }
                if it > 0 || iters == 1 {
                    time(start);
                }
            }
        }
        _ => panic!("unknown mode"),
    }
    println!("{best:.3} {h}");
}
