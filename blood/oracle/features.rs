//! Prints the values that `src/features_tests.blood` asserts.
use sight::auto_types::*;
use sight::features::*;
use sight::geom::Rng;

struct Fnv(u64);
impl Fnv {
    fn new() -> Fnv {
        Fnv(14695981039346656037)
    }
    fn word(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(1099511628211);
    }
    fn floats(&mut self, v: &[f32]) {
        v.iter().for_each(|x| self.word(x.to_bits() as u64));
    }
    fn doubles(&mut self, v: &[f64]) {
        v.iter().for_each(|x| self.word(x.to_bits()));
    }
}

fn hash(v: &[f32]) -> u64 {
    let mut h = Fnv::new();
    h.floats(v);
    h.0
}

fn scene(w: usize, h: usize, shapes: usize, seed: u64) -> Gray {
    let mut rng = Rng::new(seed);
    let mut v = vec![0.5f32; w * h];
    for i in 0..shapes {
        let cx = (rng.next_f64() * w as f64) as i64;
        let cy = (rng.next_f64() * h as f64) as i64;
        let r = 2 + (rng.next_f64() * 14.0) as i64;
        let val = rng.next_f64() as f32;
        for y in (cy - r).max(0)..(cy + r + 1).min(h as i64) {
            for x in (cx - r).max(0)..(cx + r + 1).min(w as i64) {
                if i % 2 == 0 && (x - cx) * (x - cx) + (y - cy) * (y - cy) > r * r {
                    continue;
                }
                let p = &mut v[y as usize * w + x as usize];
                *p = *p * 0.25 + val * 0.75;
            }
        }
    }
    for p in v.iter_mut() {
        *p = *p * 0.96 + rng.next_f64() as f32 * 0.04;
    }
    Gray { w, h, v }
}

fn disc_mask(w: usize, h: usize) -> MaskImage {
    let mut foreground = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx = x as i64 - w as i64 / 2;
            let dy = y as i64 - h as i64 / 2;
            if dx * dx + dy * dy < (h as i64 * 2 / 5).pow(2) {
                foreground[y * w + x] = 255;
            }
        }
    }
    MaskImage { width: w as u32, height: h as u32, foreground }
}

fn keypoints(label: &str, kps: &[Keypoint]) {
    let mut p = Fnv::new();
    for k in kps {
        p.floats(&[k.x, k.y, k.response]);
    }
    // Angles, scales and descriptors go through `atan2f`, `powf`, `expf`, `cosf`, `sinf`: sums.
    let scales: f64 = kps.iter().map(|k| k.scale as f64).sum();
    let weighted: f64 = kps
        .iter()
        .enumerate()
        .map(|(n, k)| k.descriptor.iter().enumerate().map(|(i, &v)| v as f64 * ((n + 3 * i) % 7) as f64).sum::<f64>())
        .sum();
    let angles: f64 = kps.iter().map(|k| k.angle as f64).sum();
    println!("{label}: n={} points={} angles={angles} scales={scales} weighted={weighted}", kps.len(), p.0);
}

fn gray_ops() {
    let g = scene(203, 157, 260, 11);
    println!("scene {}", hash(&g.v));
    for s in [0.8f32, 1.6, 3.1] {
        println!("blur {s} {}", hash(&blur(&g, s).v));
    }
    println!("downsample {}", hash(&downsample(&g).v));
    println!("upsample {}", hash(&upsample_bicubic(&g).v));
    println!("clahe {}", hash(&clahe(&g, 8, 2.0).v));
    let mask = disc_mask(203, 157);
    println!("masked_clahe {}", hash(&gray::masked_clahe(&g, 4, 2.0, Some(&mask)).v));
    println!("roi {:?}", mask_roi_bounds(&mask, 203, 157, 12));
    let mut rng = Rng::new(5);
    let mut h = Fnv::new();
    for _ in 0..500 {
        let x = rng.range(-3.0, 206.0);
        let y = rng.range(-3.0, 160.0);
        h.floats(&[g.sample_bilinear(x as f32, y as f32)]);
        h.doubles(&[g.sample_bicubic(x, y)]);
        let (a, b, c) = g.sample_bicubic_with_grad(x, y);
        h.doubles(&[a, b, c]);
    }
    println!("samples {}", h.0);
    println!("sharpness {}", laplacian_sharpness(&g).to_bits());
    println!("deblur {}", hash(&deblur_and_compress_specular(&g).v));
    for phi in [0.0f32, 60.0, 120.0] {
        let (t, p) = affine_tilt_gray(&g, 1.75, phi);
        println!("tilt {phi} {}x{} {} {}", t.w, t.h, hash(&t.v), hash(&p));
    }
}

fn detection() {
    let g = scene(320, 240, 420, 3);
    let all = detect(&g, None, 4000);
    keypoints("detect", &all);
    for k in all.iter().take(4) {
        println!("kp {} {} {} {} {} {} {}", k.x, k.y, k.scale, k.angle, k.response, k.descriptor[0], k.descriptor[77]);
    }
    keypoints("capped", &detect(&g, None, 150));
    keypoints("masked", &detect(&g, Some(&disc_mask(320, 240)), 900));
    // A shifted, scaled copy of the scene.
    let mut v = vec![0.0f32; 320 * 240];
    for y in 0..240 {
        for x in 0..320 {
            v[y * 320 + x] = g.sample_bilinear(x as f32 * 0.93 + 9.25, y as f32 * 0.93 + 4.5);
        }
    }
    let warped = detect(&Gray { w: 320, h: 240, v }, None, 4000);
    keypoints("warped", &warped);
    let flat = |k: &[Keypoint]| k.iter().flat_map(|k| k.descriptor).collect::<Vec<f32>>();
    let m = mutual_ratio_matches(&flat(&all), &flat(&warped), 0.82);
    let mut h = Fnv::new();
    for c in &m {
        h.word(c[0] as u64);
        h.word(c[1] as u64);
    }
    println!("matches {} {}", m.len(), h.0);
}

fn main() {
    gray_ops();
    detection();
}
