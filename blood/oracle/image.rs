//! Prints the digests that `src/image_tests.blood` asserts.
use sight::image::*;

fn digest(x: &[u8]) -> u64 {
    x.iter().fold(14695981039346656037, |h, v| (h ^ *v as u64).wrapping_mul(1099511628211))
}

fn main() {
    let mut img = Img::new(97, 61, [20, 40, 60]);
    for y in 0..61i64 {
        for x in 0..97i64 {
            img.set(x, y, [(x * 7 % 256) as u8, (y * 11 % 256) as u8, (x * y % 256) as u8]);
        }
    }
    let mut out = vec![digest(&img.px)];
    text(&mut img, 3, 5, "Ab 9.7m é!", 2, [250, 250, 250], [0, 0, 0]);
    rect_fill(&mut img, -4, 40, 30, 90, [10, 200, 30], 0.4);
    line(&mut img, [1.2, 3.4], [90.7, 58.1], [255, 0, 0], 0.7);
    thick_line(&mut img, [80.0, -3.0], [12.0, 50.0], 2, [0, 0, 255], 0.5);
    dashed_line(&mut img, [5.0, 30.0], [95.0, 33.0], 6.0, 3.0, [255, 255, 0], 1.0);
    arrow(&mut img, [20.0, 20.0], [70.0, 45.0], [9, 8, 7], 0.9);
    crosshair(&mut img, [48.0, 30.0], 3.0, 9.0, [1, 2, 3], 1.0);
    ellipse_outline(&mut img, [50.0, 30.0], 21.0, 13.0, [77, 88, 99], 0.8);
    out.push(digest(&img.px));
    let mut seen = vec![];
    for i in 0..400 {
        let (x, y) = (i as f64 * 0.37 - 9.0, i as f64 * 0.21 - 5.0);
        seen.extend(img.sample(x, y));
        seen.extend(img.sample_bicubic(x, y));
        seen.push(img.gray(x, y) as u8);
    }
    out.push(digest(&seen));
    out.push(img.mean_luma().to_bits());
    println!("IMAGE {out:?}");
}
