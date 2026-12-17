use super::*;

#[test]
fn idct_matches_double_precision_basis() {
    let cosine = |k: usize, x: usize| {
        if k == 0 {
            std::f64::consts::FRAC_1_SQRT_2 * 0.5
        } else {
            0.5 * ((2 * x + 1) as f64 * k as f64 * std::f64::consts::PI / 16.).cos()
        }
    };
    let q = std::array::from_fn(|i| (i + 1) as f32);
    for k in 0..=64 {
        let mut block = [0; 64];
        if k == 64 {
            block = std::array::from_fn(|i| (i * 17 % 31) as i16 - 15);
        } else {
            block[k] = 37;
        }
        for (y, row) in idct(&block, &q).iter().enumerate() {
            for (x, &actual) in row.iter().enumerate() {
                let expected: f64 = (0..64)
                    .map(|i| block[i] as f64 * q[i] as f64 * cosine(i % 8, x) * cosine(i / 8, y))
                    .sum();
                assert!((actual as f64 - expected).abs() < 0.001, "{k} {x} {y}: {actual} vs {expected}");
            }
        }
    }
}

#[test]
fn channel_rounding_and_saturation() {
    for i in -1..=256 {
        let half = i as f32 + 0.5;
        for bits in half.to_bits() - 1..=half.to_bits() + 1 {
            let v = f32::from_bits(bits);
            assert_eq!(channel(v), (v + 0.5) as u8);
        }
    }
}

#[test]
fn refill_respects_stuffing_and_marker_boundaries() {
    for offset in 0..16 {
        let mut bytes = vec![31; offset];
        bytes.extend_from_slice(&[255, 0, 255, 208, 1, 2, 3, 4, 5, 6, 7, 8]);
        let mut b = Bits { s: &bytes, bits: 0, n: 0 };
        for _ in 0..offset {
            assert_eq!(b.read(8), Ok(31));
        }
        assert_eq!(b.read(8), Ok(255));
        assert!(b.read(1).is_err());
        assert_eq!(marker(&mut b.s), Ok(208));
    }
}

#[test]
fn sequential_scan_rejects_extra_or_missing_entropy() {
    let img = Img { w: 16, h: 16, px: vec![128; 16 * 16 * 3] };
    let mut data = encode(&img, 90).unwrap();
    let end = data.len() - 2;
    assert_eq!(&data[end..], &[255, 217]);
    assert!(super::decode(&data[2..], true).is_ok());
    data.insert(end, 0);
    assert!(super::decode(&data[2..], true).is_err());
    data.drain(end - 1..=end);
    assert!(super::decode(&data[2..], true).is_err());
}

#[test]
fn parallel_bands_match_single_worker_through_odd_edges() {
    let mut img = Img::new(1025, 513, [0; 3]);
    for (i, c) in img.px.iter_mut().enumerate() {
        *c = ((i / 91) ^ (i / 17)) as u8;
    }
    let data = encode(&img, 90).unwrap();
    for luma in [true, false] {
        let run = |n| crate::scheduler::with_threads(n, || super::super::decode(&data, luma).unwrap());
        let (a, u) = run(1);
        let (b, v) = run(2);
        assert_eq!(a.px, b.px);
        assert_eq!(u, v);
    }
}
