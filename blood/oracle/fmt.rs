//! Prints the digests that `src/fmt_tests.blood` asserts.
fn main() {
    let mut h = 14695981039346656037u64;
    let mut eat = |s: String| s.bytes().chain([10]).for_each(|b| h = (h ^ b as u64).wrapping_mul(1099511628211));
    // Exact binary ties at every precision, then a spread of ordinary values.
    for i in -400i64..400 {
        for k in 0..5 {
            let x = i as f64 / 32.0 * [1.0, 0.25, 8.0, 1e-3, 1e17][k];
            for p in 0..6 { eat(format!("{x:.p$}")); }
            eat(format!("{x} {x:?}"));
            eat(format!("{} {:?}", x as f32 as f64, x as f32 as f64));
        }
    }
    let mut s = 1u64;
    for _ in 0..1000 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = f64::from_bits(s);
        if x.is_finite() { eat(format!("{x} {x:?}")); }
        let y = (s >> 40) as f64 / 65536.0;
        eat(format!("{y} {y:.3} {y:.7}"));
    }
    println!("FMT {h}");
    // Dyadic fractions of 15 to 19 digits, many of which stop half way above their shortest form.
    let mut h = 14695981039346656037u64;
    for i in 0..60000u32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = (s >> (11 + i % 32)) as f64 / 2f64.powi((i % 41) as i32);
        format!("{x:?} {:?}", -x).bytes().chain([10]).for_each(|b| h = (h ^ b as u64).wrapping_mul(1099511628211));
    }
    println!("DEBUG {h}");
    for x in [9007199254740993.0f64, 5e-324, 2f64.powi(60), 2f64.powi(-24), 1.5e300] { println!("{x:?} {x:.2}"); }
}
