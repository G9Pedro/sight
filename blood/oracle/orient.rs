//! Prints the frame that `src/orient_tests.blood` asserts.
use sight::auto_types::qxyzw_to_rot_c2w;
use sight::geom::{tr3, Rng};
use sight::orient::{estimate, View};

fn main() {
    let mut rng = Rng::new(5);
    let mut views = vec![];
    for i in 0..40 {
        let a = i as f64 / 40.0 * 2.0 - 1.0;
        let q = [rng.range(-0.05, 0.05), 0.7 * a + rng.range(-0.02, 0.02), rng.range(-0.05, 0.05), 1.0];
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        let c2w = qxyzw_to_rot_c2w(&[q[0] / n, q[1] / n, q[2] / n, q[3] / n]);
        let back = 8.0 + rng.range(-0.5, 0.5);
        let center = [-back * c2w[2], -back * c2w[5] + rng.range(-0.3, 0.3), -back * c2w[8]];
        views.push(View { r_w2c: tr3(&c2w), center });
    }
    let points: Vec<[f64; 3]> = (0..900)
        .map(|i| {
            let x = rng.range(-6.0, 6.0);
            let z = rng.range(-6.0, 6.0);
            let y = if i % 3 == 0 { rng.range(-2.0, 2.0) } else { 2.0 + rng.range(-0.02, 0.02) };
            [x, y, z]
        })
        .collect();
    for n in [900, 0] {
        let s = estimate(&views, &points[..n]).unwrap();
        println!("UP {:?} {} {}", s.up, s.up_confidence, s.up_method);
        println!("FOCUS {:?} {} radius {}", s.focus, s.focus_method, s.radius);
        println!("GROUND {:?} {:?}", s.ground_height, s.ground_confidence);
        println!("ROT {:?} {:?}", s.to_upright.rotation, s.to_upright.translation);
        println!("LOW {} NOTES {:?}", s.low_confidence, s.notes);
    }
}
