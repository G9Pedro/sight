//! Prints the values that `src/features_extract_tests.blood` asserts: the whole pass over files.
use sight::auto_types::*;
use sight::features::*;
use sight::geom::Rng;
use sight::image::{save_png, Img};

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

fn picture(g: &Gray, k: f32, shear: f32, dx: f32, dy: f32) -> Img {
    let mut img = Img::new(g.w, g.h, [0, 0, 0]);
    for y in 0..g.h {
        for x in 0..g.w {
            let u = x as f32 * k + y as f32 * shear + dx;
            let v = y as f32 * k + dy;
            let p = (g.sample_bilinear(u, v) * 255.0) as u8;
            let at = (y * g.w + x) * 3;
            img.px[at..at + 3].copy_from_slice(&[p, (p / 2) + 40, 255 - p]);
        }
    }
    img
}

fn main() {
    let g = scene(320, 240, 420, 3);
    let pictures = [
        picture(&g, 1.0, 0.0, 0.0, 0.0),
        picture(&g, 0.93, 0.0, 9.25, 4.5),
        picture(&g, 0.97, 0.04, 2.0, 3.0),
        picture(&scene(320, 240, 420, 77), 1.0, 0.0, 0.0, 0.0),
    ];
    let dir = std::env::temp_dir().join(format!("sight-extract-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let frames = pictures
        .iter()
        .enumerate()
        .map(|(i, img)| {
            let path = dir.join(format!("v{i}.png"));
            save_png(img, &path.to_string_lossy()).unwrap();
            FrameEntry { id: format!("v{i}"), path, width: 320, height: 240, ..Default::default() }
        })
        .collect();
    let packet = IngestedPacket { frames, ..Default::default() };
    let (feats, matches) = extract_and_match(&packet).unwrap();
    for (i, f) in feats.iter().enumerate() {
        let samples = frame_samples(&packet, i).unwrap();
        let (mut xy, mut rgb) = (0f64, 0u64);
        for p in &samples.xy {
            xy += p[0] as f64 + p[1] as f64;
        }
        for c in &samples.rgb {
            rgb += c[0] as u64 + 3 * c[1] as u64 + 7 * c[2] as u64;
        }
        println!("view {} {} {xy} {rgb}", f.keypoints.len(), samples.xy.len());
    }
    for m in &matches {
        let mut h = 14695981039346656037u64;
        for p in &m.correspondences {
            for v in p {
                h = (h ^ *v as u64).wrapping_mul(1099511628211);
            }
        }
        println!("pair {} {} {} {h}", m.i, m.j, m.correspondences.len());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
