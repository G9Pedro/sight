//! Times Rust's H.264 decoder on an MP4, for comparison with the Blood port:
//! `./oracle.sh avc_bench FILE.mp4`.
use sight::video::avc::Decoder;
use sight::video::Movie;

fn main() {
    for path in std::env::args().skip(1) {
        let mut movie = Movie::open(std::path::Path::new(&path)).unwrap();
        let mut samples = movie.video.samples.clone();
        samples.sort_by_key(|s| s.offset);
        let data: Vec<Vec<u8>> = samples.iter().map(|s| movie.sample_data(s).unwrap()).collect();
        for _ in 0..3 {
            let mut d = Decoder::new(&movie.video.config).unwrap();
            let start = std::time::Instant::now();
            for x in &data {
                d.decode(x, true, true).unwrap();
            }
            println!("bench {} frames {} ms", data.len(), start.elapsed().as_millis());
        }
    }
}
