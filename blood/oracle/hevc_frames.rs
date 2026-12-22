// Digests of decoded pictures over the fixtures, and of the outcome of decoding damaged copies.
//   hevc_frames DIR
use sight::video::hevc::Decoder;
use std::panic::{catch_unwind, AssertUnwindSafe};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}
fn mix(h: u64, s: &str) -> u64 {
    s.bytes().fold(h, |h, b| (h ^ u64::from(b)).wrapping_mul(1099511628211))
}
fn fold(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(1099511628211)
}
const SEED: u64 = 14695981039346656037;
fn damage(rng: &mut Rng, data: &[u8]) -> Vec<u8> {
    let mut d = data.to_vec();
    if rng.next() % 5 == 0 {
        let n = rng.next() as usize % (d.len() + 1);
        d.truncate(n);
    }
    if !d.is_empty() {
        for _ in 0..rng.next() % 4 + 1 {
            let at = rng.next() as usize % d.len();
            d[at] ^= 1 << (rng.next() % 8);
        }
    }
    d
}
fn parts(d: &[u8]) -> Vec<&[u8]> {
    let mut at = 4;
    let mut out = Vec::new();
    while at < d.len() {
        let n = u32::from_be_bytes(d[at..at + 4].try_into().unwrap()) as usize;
        out.push(&d[at + 4..at + 4 + n]);
        at += 4 + n;
    }
    out
}

/// One access unit: the exported raster and, for a stored 10-bit picture, its full depth planes.
fn step(d: &mut Decoder, data: &[u8]) -> (String, bool) {
    let r = catch_unwind(AssertUnwindSafe(|| d.decode(data, true)));
    match r {
        Err(_) => ("panic".into(), true),
        Ok(Err(e)) => (e.to_string(), false),
        Ok(Ok(None)) => ("none".into(), false),
        Ok(Ok(Some(f))) => {
            let mut h = SEED;
            for p in &f.planes {
                for &v in p.iter() {
                    h = fold(h, u64::from(v));
                }
            }
            (
                format!("{}x{} {} {} {h}", f.width, f.height, u8::from(f.full_range), f.matrix_coefficients),
                false,
            )
        }
    }
}

fn deep(d: &Decoder) -> u64 {
    let Some(r) = d.refs.pictures.last() else { return 0 };
    let f = &r.frame;
    let (y, cb, cr) = f.copy_cropped::<u16, u16>((0, 0, f.width, f.height), |v| v);
    let mut h = SEED;
    for v in y.into_iter().chain(cb).chain(cr) {
        h = fold(h, u64::from(v));
    }
    h
}

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    std::panic::set_hook(Box::new(|_| {}));
    for name in ["seek", "bframes", "ten", "slices", "lossless", "lists", "fades", "intra", "full"] {
        let file = std::fs::read(format!("{dir}/{name}.bin")).unwrap();
        let all = parts(&file);
        let config = all[0];
        let mut d = match Decoder::new(config) {
            Ok(d) => d,
            Err(e) => {
                println!("{name} {e}");
                continue;
            }
        };
        // Every picture, in decode order.
        let mut h = SEED;
        let mut wide = SEED;
        let mut first = String::new();
        for (i, sample) in all[1..].iter().enumerate() {
            let (s, _) = step(&mut d, sample);
            if i == 0 {
                first = s.clone();
            }
            h = mix(h, &s);
            if name == "ten" || name == "fades" {
                wide = fold(wide, deep(&d));
            }
        }
        // Damaged access units after a clean prefix, then the next clean one.
        let mut rng = Rng(0x9e3779b97f4a7c15);
        let mut bad = SEED;
        let mut panics = Vec::new();
        for trial in 0..250 {
            let k = rng.next() as usize % (all.len() - 1);
            let damaged = damage(&mut rng, all[1 + k]);
            let mut d = Decoder::new(config).unwrap();
            for sample in &all[1..1 + k] {
                step(&mut d, sample);
            }
            let (s, panicked) = step(&mut d, &damaged);
            if panicked {
                panics.push(trial);
                continue;
            }
            bad = mix(bad, &s);
            if k + 2 < all.len() {
                let (s, panicked) = step(&mut d, all[2 + k]);
                if panicked {
                    panics.push(trial);
                    continue;
                }
                bad = mix(bad, &s);
            }
        }
        // Damaged hvcC records.
        let mut records = SEED;
        for _ in 0..1000 {
            let damaged = damage(&mut rng, config);
            let s = match catch_unwind(|| Decoder::new(&damaged).map(|_| ())) {
                Err(_) => "panic".into(),
                Ok(Err(e)) => e.to_string(),
                Ok(Ok(())) => "ok".into(),
            };
            assert!(s != "panic", "{name}: hvcC panic");
            records = mix(records, &s);
        }
        println!("{name} [{first}] {h} {wide} {bad} {records} {panics:?}");
    }
}
