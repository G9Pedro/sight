//! Standalone comparison with the pre-migration RGB PNG loader.
#![allow(dead_code, unused_imports)]
mod codec;
mod image;
mod scheduler;
use std::hint::black_box;
use std::time::Instant;

fn legacy(data: &[u8]) -> (Vec<u8>, Vec<f32>) {
    let mut decoder = png::Decoder::new(std::io::BufReader::new(std::io::Cursor::new(data)));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    assert_eq!(info.color_type, png::ColorType::Rgb);
    let mut pixels = Vec::with_capacity(buf.len());
    for rgb in buf.chunks_exact(3) {
        pixels.extend_from_slice(rgb);
    }
    let gray = pixels
        .chunks_exact(3)
        .map(|c| (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.)
        .collect();
    (pixels, gray)
}

fn main() {
    let files: Vec<_> = std::env::args().skip(1).collect();
    assert!(!files.is_empty(), "expected RGB PNG paths");
    for path in files {
        let data = std::fs::read(&path).unwrap();
        let (pixels, gray) = legacy(&data);
        let (img, y) = codec::decode(&data, true).unwrap();
        assert!(img.px == pixels && gray == y, "RGB or luma mismatch");
        let mut samples = [vec![], vec![]];
        for side in [0, 1, 1, 0].repeat(7) {
            let start = Instant::now();
            if side == 0 {
                black_box(legacy(&data));
            } else {
                black_box(codec::decode(&data, true).unwrap());
            }
            samples[side].push(start.elapsed().as_micros());
        }
        let [a, b] = samples.map(|mut v| {
            v.sort_unstable();
            (v[6] + v[7]) as f64 / 2.
        });
        println!("{path} workers {} median us legacy {a} native {b}", scheduler::current_num_threads());
    }
}
