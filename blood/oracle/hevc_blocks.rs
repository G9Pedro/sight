//! Digests of the HEVC block operations (transforms, intra and inter prediction) on fixed
//! pseudo-random inputs.
use sight::video::hevc::inter::{self, McScratch};
use sight::video::hevc::intra::{self, Refs};
use sight::video::hevc::picture::{ColMv, Frame, FrameRow, Sample};
use sight::video::hevc::transform;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn fold(h: u64, v: i64) -> u64 {
    (h ^ v as u64).wrapping_mul(1099511628211)
}

const SEED: u64 = 14695981039346656037;

fn transforms() -> u64 {
    let mut rng = Rng(1);
    let mut h = SEED;
    for case in 0..600 {
        let log2 = 2 + (rng.next() % 4) as u32;
        let n = 1usize << log2;
        let dst = n == 4 && rng.next() % 2 == 0;
        let (max_x, max_y) = ((rng.next() as usize) % n, (rng.next() as usize) % n);
        let mut c = vec![0i32; n * n];
        for y in 0..=max_y {
            for x in 0..=max_x {
                if rng.next() % 100 < 40 {
                    c[y * n + x] = (rng.next() % 65536) as i32 - 32768;
                }
            }
        }
        let bd_shift = [12u32, 10, 8][case % 3];
        let mut skipped = c.clone();
        transform::inverse_transform(&mut c, n, dst, max_x, max_y, bd_shift);
        transform::transform_skip(&mut skipped, n, bd_shift);
        for v in c.iter().chain(&skipped) {
            h = fold(h, *v as i64);
        }
        h = fold(h, transform::inverse_dc((rng.next() % 65536) as i32 - 32768, bd_shift) as i64);
    }
    h
}

fn intra_cases() -> u64 {
    let mut rng = Rng(2);
    let mut h = SEED;
    for _ in 0..4000 {
        let n = 4usize << (rng.next() % 4);
        let bd = [8u32, 10, 12][(rng.next() % 3) as usize];
        let mode = (rng.next() % 35) as u32;
        let flat = rng.next() % 3 == 0;
        let base = rng.next() % (1 << bd);
        let mut r = Refs::default();
        for i in 0..129 {
            let mut v = || {
                if flat {
                    (base + rng.next() % 3).min((1 << bd) - 1) as u16
                } else {
                    (rng.next() % (1 << bd)) as u16
                }
            };
            r.left[i] = v();
            r.top[i] = v();
        }
        r.top[0] = r.left[0];
        let mut al = [false; 129];
        let mut at = [false; 129];
        let density = [0u64, 30, 70, 100][(rng.next() % 4) as usize];
        for i in 0..129 {
            al[i] = rng.next() % 100 < density;
            at[i] = rng.next() % 100 < density;
        }
        let strong = rng.next() % 2 == 0;
        let luma = rng.next() % 2 == 0;
        let edges = rng.next() % 2 == 0;
        intra::substitute(&mut r, &al, &at, n, bd);
        if luma {
            intra::filter(&mut r, mode, n, strong, true, bd);
        }
        for i in 0..=2 * n {
            h = fold(fold(h, r.left[i] as i64), r.top[i] as i64);
        }
        let mut out = vec![0u16; 64 * 64];
        intra::predict(&r, mode, n, edges, bd, &mut out, 64);
        for y in 0..n {
            for x in 0..n {
                h = fold(h, out[y * 64 + x] as i64);
            }
        }
    }
    h
}

const WIDTHS: [usize; 10] = [2, 4, 6, 8, 12, 16, 24, 32, 48, 64];

fn inter_cases<S: Sample>(bd: u32, seed: u64) -> u64 {
    let mut rng = Rng(seed);
    let mut h = SEED;
    let (width, height) = (88usize, 72usize);
    let frame = Frame::new(1, 0, width, height, 4, bd, bd);
    for r in 0..height.div_ceil(16) {
        let rows = (height - r * 16).min(16);
        let mut plane = |n: usize| -> Box<[S]> {
            (0..n).map(|_| S::from_u16((rng.next() % (1 << bd)) as u16)).collect()
        };
        let y = plane(width * rows);
        let cb = plane(width / 2 * rows / 2);
        let cr = plane(width / 2 * rows / 2);
        frame.publish(r, FrameRow { y, cb, cr, col: vec![ColMv::default(); 6].into() });
    }
    let mut sc = McScratch::default();
    for _ in 0..3000 {
        let w = WIDTHS[1 + (rng.next() % 9) as usize];
        let ht = WIDTHS[1 + (rng.next() % 9) as usize];
        let chroma = rng.next() % 3;
        let (w, ht) = if chroma > 0 { (w / 2, ht / 2) } else { (w, ht) };
        let mut preds = [vec![0i16; 64 * 64], vec![0i16; 64 * 64]];
        for p in preds.iter_mut() {
            let x = (rng.next() % 100) as i32 - 10;
            let y = (rng.next() % 90) as i32 - 10;
            let far = if rng.next() % 8 == 0 { 2000 } else { 64 };
            let mut mv = [0i16; 2];
            for m in mv.iter_mut() {
                *m = (rng.next() % (2 * far + 1)) as i16 - far as i16;
                if rng.next() % 4 == 0 {
                    *m &= !7;
                }
            }
            if chroma == 0 {
                inter::mc_luma::<S>(&frame, x, y, mv, w, ht, p, &mut sc);
            } else {
                inter::mc_chroma::<S>(&frame, chroma as usize - 1, x, y, mv, w, ht, p, &mut sc);
            }
            for v in &p[..w * ht] {
                h = fold(h, *v as i64);
            }
        }
        let [p0, p1] = &preds;
        let log2wd = (rng.next() % 8) as u32 + 14 - bd;
        let w0 = (rng.next() % 256) as i32 - 127;
        let w1 = (rng.next() % 256) as i32 - 127;
        let o0 = ((rng.next() % 256) as i32 - 128) << (bd - 8);
        let o1 = ((rng.next() % 256) as i32 - 128) << (bd - 8);
        for kind in 0..4 {
            let mut dst = vec![S::default(); 64 * 64];
            match kind {
                0 => inter::put_uni(p0, w, ht, bd, &mut dst, 64),
                1 => inter::put_bi(p0, p1, w, ht, bd, &mut dst, 64),
                2 => inter::put_weighted_uni(p0, w, ht, bd, log2wd, w0, o0, &mut dst, 64),
                _ => inter::put_weighted_bi(p0, p1, w, ht, bd, log2wd, w0, w1, o0, o1, &mut dst, 64),
            }
            for y in 0..ht {
                for x in 0..w {
                    h = fold(h, dst[y * 64 + x].to_i32() as i64);
                }
            }
        }
        let c = (rng.next() % 3) as usize;
        let x = (rng.next() % 120) as i32 - 30;
        let y = (rng.next() % 110) as i32 - 30;
        let mut dst = vec![S::default(); 64 * 64];
        frame.copy_block(c, x, y, w, ht, &mut dst, 64);
        for v in &dst {
            h = fold(h, v.to_i32() as i64);
        }
    }
    h
}

fn main() {
    println!("transforms {}", transforms());
    println!("intra {}", intra_cases());
    println!("inter8 {}", inter_cases::<u8>(8, 3));
    println!("inter10 {}", inter_cases::<u16>(10, 4));
    println!("inter12 {}", inter_cases::<u16>(12, 5));
}
