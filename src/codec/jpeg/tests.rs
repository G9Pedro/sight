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
fn component_idct_rounds_like_the_legacy_decoder_and_bounds_extremes() {
    // The second sample is close enough to a half level that rounding a
    // floating-point IDCT would give 2 instead of the Q12 decoder's 3.
    let mut block = [0; 64];
    block[1] = 17;
    assert_eq!(samples::idct(&block, &[1; 64]), [[3., 3., 2., 1., -1., -2., -2., -3.]; 8]);
    for (dc, expected) in [(-4, 0.), (4, 1.), (-2048, -128.), (2048, 127.)] {
        let mut block = [0; 64];
        block[0] = dc;
        assert_eq!(samples::idct(&block, &[1; 64]), [[expected; 8]; 8]);
    }
    for (coefficient, quantizer) in [(2048, 1), (i16::MIN, u16::MAX)] {
        let samples = samples::idct(&[coefficient; 64], &[quantizer; 64]);
        assert!(samples.iter().flatten().all(|x| (-128.0..=127.0).contains(x) && x.fract() == 0.));
    }
}

#[test]
fn ycbcr_matches_integer_color_conversion_and_rgb_luma() {
    for cb in -128..128 {
        for cr in -128..128 {
            for y in [0, 128, 255] {
                let channel = |v: i32| (y + ((v + 32768) >> 16)).clamp(0, 255) as u8;
                let rgb = [channel(91881 * cr), channel(-22554 * cb - 46802 * cr), channel(116130 * cb)];
                let (word, luma) = samples::pixel((y - 128) as f32, cb as f32, cr as f32);
                assert_eq!(word.to_le_bytes()[..3], rgb);
                let [r, g, b] = rgb.map(f32::from);
                assert_eq!(luma, (0.299 * r + 0.587 * g + 0.114 * b) / 255.);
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
