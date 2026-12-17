//! Standalone old-vs-new JPEG decode comparison, no production dependencies.
//! Copy this file alongside src/{image.rs,scheduler.rs,codec.rs,codec/} in a temporary directory.
//! Supply the legacy release rlibs from the same compiler, then run with a JPEG path.
//! rustc --edition=2021 -O -Clto=thin -Ccodegen-units=1 perf.rs -L dependency=DEPS
//!     --extern zune_core=CORE_RLIB --extern zune_jpeg=JPEG_RLIB
//! Optionally add -Ctarget-cpu=native for both paths. Timings include output drops.
//! Both paths decode RGB8 and return normalized float luma, with the legacy path
//! computing it from RGB8 and the native path retaining unrounded JPEG luma.
#![allow(dead_code, unused_imports)]
mod codec;
mod image;
mod scheduler;
use std::hint::black_box;
use std::time::Instant;

fn legacy(bytes: &[u8]) -> (Vec<u8>, Vec<f32>) {
    use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let px = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), opts).decode().unwrap();
    let y = px
        .chunks_exact(3)
        .map(|c| (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.)
        .collect();
    (px, y)
}

fn main() {
    let path = std::env::args_os().nth(1).expect("provide a JPEG path");
    let bytes = std::fs::read(path).unwrap();
    assert!(bytes.starts_with(&[255, 216]));
    let mut samples = [vec![], vec![]];
    for i in 0..100 {
        let k = [0, 1, 1, 0][i % 4];
        let t = Instant::now();
        if k == 0 {
            black_box(legacy(&bytes));
        } else {
            black_box(codec::decode(&bytes, true).unwrap());
        }
        if i >= 2 {
            samples[k].push(t.elapsed().as_micros());
        }
    }
    for v in &mut samples {
        v.sort_unstable();
    }
    println!("49 samples each, median us: zune {} native {}", samples[0][24], samples[1][24]);
}
