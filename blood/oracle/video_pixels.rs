//! Digests for blood/src/video/pixels_tests.blood.
use sight::video::avc::pixels::{chroma_qp, hadamard, EdgeSpan, Plane, PredictionNeighbors};
use sight::video::{PictureMotion, Yuv420};

fn mix(h: &mut u64, v: u64) {
    *h = (*h ^ v).wrapping_mul(1099511628211);
}
struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) % n
    }
    fn signed(&mut self, span: i64) -> i32 {
        (self.next(2 * span as u64 + 1) as i64 - span) as i32
    }
}
fn plane(r: &mut Rng, depth: usize) -> Plane {
    let mut p = Plane::new(48, 48, depth);
    let max = (1u64 << depth) - 1;
    let limit = if r.next(2) == 0 { 12 } else { max + 1 };
    let spread = 1 + r.next(limit);
    let base = r.next(max + 1);
    for v in p.p.iter_mut() {
        *v = (base + r.next(spread)).min(max) as u16;
    }
    p
}
fn coefficients<const N: usize>(r: &mut Rng) -> [i32; N] {
    let kind = r.next(4);
    let span = if r.next(8) == 0 { 32768 } else { 60 };
    let mut c = [0; N];
    for (i, v) in c.iter_mut().enumerate() {
        if i == 0 || (kind > 0 && r.next(kind + 1) == 0) {
            *v = r.signed(span);
        }
    }
    c
}
fn digest(h: &mut u64, p: &Plane) {
    for &v in &p.p {
        mix(h, v as u64);
    }
}
fn main() {
    let mut r = Rng(0x9e3779b97f4a7c15);
    let mut h = [14695981039346656037u64; 8];
    for _ in 0..400 {
        let depth = if r.next(2) == 0 { 8 } else { 10 };
        let mut p = plane(&mut r, depth);
        for _ in 0..8 {
            let (x, y) = (4 * r.next(12) as usize, 4 * r.next(12) as usize);
            let c = coefficients::<16>(&mut r);
            let qp = r.next(52) as i32;
            let dc = r.next(2) == 0;
            p.add(x, y, c, qp, dc);
        }
        digest(&mut h[0], &p);
        for _ in 0..4 {
            let (x, y) = (8 * r.next(6) as usize, 8 * r.next(6) as usize);
            let c = coefficients::<64>(&mut r);
            let qp = r.next(52) as i32;
            p.add8(x, y, &c, qp);
        }
        digest(&mut h[1], &p);
    }
    for _ in 0..6000 {
        let depth = if r.next(2) == 0 { 8 } else { 10 };
        let mut p = plane(&mut r, depth);
        let n = [4usize, 8, 16][r.next(3) as usize];
        let eight = n == 8 && r.next(2) == 0;
        let (x, y) = (4 + 4 * r.next(4) as usize, 4 + 4 * r.next(4) as usize);
        let mode = r.next(10) as usize;
        let near = PredictionNeighbors {
            left: r.next(4) != 0,
            top: r.next(4) != 0,
            top_left: r.next(4) != 0,
            top_right: r.next(2) == 0,
        };
        match p.predict(x, y, n, mode, near, eight) {
            Ok(()) => digest(&mut h[2], &p),
            Err(e) => {
                for b in e.to_string().bytes() {
                    mix(&mut h[2], b as u64);
                }
            }
        }
    }
    for _ in 0..4000 {
        let depth = if r.next(2) == 0 { 8 } else { 10 };
        let mut p = plane(&mut r, depth);
        let (x, y) = (4 + r.next(24) as usize, 4 + r.next(24) as usize);
        let vertical = r.next(2) == 0;
        let span = EdgeSpan {
            base: y * 48 + x,
            stride: if vertical { 1 } else { 48 },
            along: if vertical { 48 } else { 1 },
            length: if r.next(3) == 0 { 8 } else { 16 },
        };
        let mut strengths = [0usize; 4];
        for s in &mut strengths {
            *s = r.next(5) as usize;
        }
        let q = r.next(52) as i32;
        let off = [r.signed(12), r.signed(12)];
        p.edge(span, strengths, q, off);
        digest(&mut h[3], &p);
    }
    for _ in 0..300 {
        let depth = if r.next(2) == 0 { 8 } else { 10 };
        let p = plane(&mut r, depth);
        for _ in 0..200 {
            let (a, b) = (r.signed(260), r.signed(260));
            mix(&mut h[4], p.chroma(a * 2, b * 2) as u64);
            mix(&mut h[4], p.qpel(a, b) as u64);
        }
    }
    for _ in 0..2000 {
        let mut v = coefficients::<16>(&mut r);
        let q = r.next(52) as i32;
        let chroma = r.next(2) == 0;
        hadamard(&mut v, q, chroma);
        for x in v {
            mix(&mut h[5], x as u32 as u64);
        }
    }
    for q in 0..52 {
        mix(&mut h[5], chroma_qp(q) as u64);
    }
    for i in 0..16 {
        let (w, ht) = (16usize, 12usize);
        let mut planes = [vec![0u8; w * ht], vec![0u8; w * ht / 4], vec![0u8; w * ht / 4]];
        for plane in &mut planes {
            for v in plane {
                *v = r.next(256) as u8;
            }
        }
        let y = Yuv420 { width: w, height: ht, planes, full_range: i & 1 == 1, matrix_coefficients: (i / 2) % 4 };
        for v in y.luma() {
            mix(&mut h[6], v.to_bits() as u64);
        }
        for v in y.rgb().px {
            mix(&mut h[7], v as u64);
        }
    }
    for (i, v) in h.iter().enumerate() {
        println!("h{i} {v}");
    }
    let m = PictureMotion { inter_pixels: 3, displacement_sum: 1.0, ..Default::default() };
    println!("mean {} {:?}", m.mean_pixels().unwrap().to_bits(), PictureMotion::default().mean_pixels());
}
