//! Digest of Rust's MPEG-4 inverse DCT over pseudo-random sparse and dense blocks, asserted by
//! `src/video/mpeg4_idct_tests.blood`.
use sight::video::mpeg4::texture::idct;

fn main() {
    let mut seed = 88172645463325252u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut h = 14695981039346656037u64;
    for n in 0..20000u64 {
        let mut v = [0i32; 64];
        for _ in 0..1 + n % 64 {
            v[(next() % 64) as usize] = (next() % 4096) as i32 - 2048;
        }
        for x in idct(&v) {
            for b in x.to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(1099511628211);
            }
        }
    }
    println!("{h}");
}
