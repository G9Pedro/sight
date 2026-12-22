use sight::features::*;
use sight::geom::Rng;
use std::time::Instant;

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

fn time<T>(label: &str, n: u32, mut f: impl FnMut() -> T) -> T {
    let t = Instant::now();
    let mut out = f();
    for _ in 1..n {
        out = f();
    }
    println!("{label}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3 / n as f64);
    out
}

fn main() {
    let g = scene(1600, 1200, 9000, 3);
    time("blur", 20, || blur(&g, 1.6));
    time("clahe", 10, || clahe(&g, 8, 2.0));
    let kps = time("detect", 5, || detect(&g, None, 4000));
    let mut v = vec![0.0f32; g.v.len()];
    for y in 0..g.h {
        for x in 0..g.w {
            v[y * g.w + x] = g.sample_bilinear(x as f32 * 0.93 + 9.25, y as f32 * 0.93 + 4.5);
        }
    }
    let other = detect(&Gray { w: g.w, h: g.h, v }, None, 4000);
    let flat = |k: &[sight::auto_types::Keypoint]| k.iter().flat_map(|k| k.descriptor).collect::<Vec<f32>>();
    let (a, b) = (flat(&kps), flat(&other));
    let m = time("match", 5, || mutual_ratio_matches(&a, &b, 0.82));
    println!("keypoints {} {} matches {}", kps.len(), other.len(), m.len());
}
