use super::*;
// 19x17 RGB gradient encoded by Pillow 12.3 (quality 93, 4:2:0, restart
// interval 2). The reference RGB is its libjpeg decode, not the source.
const JPEG: &[u8] = include_bytes!("fixtures/progressive.jpg");
// Python zlib, split IDAT, Adam7, verified against Pillow.
const PNG: &[u8] = include_bytes!("fixtures/adam7.png");
const GRAY16: &[u8] = include_bytes!("fixtures/gray16.png");

#[test]
fn progressive_matches_reference_and_uses_the_same_pixels_for_features() {
    let (img, luma) = decode(JPEG, true).unwrap();
    assert_eq!((img.w, img.h), (19, 17));
    let reference = include_bytes!("fixtures/progressive.rgb");
    let errors: Vec<_> = img.px.iter().zip(reference).map(|(a, b)| a.abs_diff(*b) as usize).collect();
    assert!(errors.iter().all(|&e| e <= 3));
    assert!(errors.iter().sum::<usize>() < reference.len() / 10);
    assert!(luma.iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(luma.iter().any(|&v| (v * 255.).fract() > 0.1));
    for (rgb, y) in img.px.chunks_exact(3).zip(luma) {
        let expected = (0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32) / 255.;
        assert_eq!(y, expected);
    }
    let (plain, none) = decode(JPEG, false).unwrap();
    assert_eq!(img.px, plain.px);
    assert!(none.is_empty());
}
#[test]
fn focal_length_units_and_priority() {
    let m = metadata(JPEG);
    assert_eq!(m.focal_mm, Some(4.3));
    assert_eq!(m.focal_35mm, Some(24.));
    assert_eq!(m.focal_px(19, 17), Some(918.25));
    let le = metadata(b"II*\0\x08\0\0\0\x01\0\x05\xa4\x03\0\x01\0\0\0\x18\0\0\0\0\0\0\0");
    assert_eq!(le.focal_px(3600, 2400), Some(2400.));
    assert_eq!(Metadata { focal_mm: Some(5.), ..Default::default() }.focal_px(3600, 2400), None)
}
#[test]
fn interlace_and_sample_precision() {
    let (img, _) = decode(PNG, false).unwrap();
    assert_eq!((img.w, img.h), (19, 17));
    for y in 0..17u8 {
        for x in 0..19u8 {
            assert_eq!(img.get(x as usize, y as usize), [x * 10, y * 13, (x + y) * 7]);
        }
    }
    let (img, l) = decode(GRAY16, true).unwrap();
    assert_eq!(img.px, [128, 128, 128, 128, 128, 128, 255, 255, 255]);
    assert!((l[0] - 32768. / 65535.).abs() < 1e-6);
    assert!((l[1] - 33023. / 65535.).abs() < 1e-6);
}
#[test]
fn round_trips_and_odd_edges() {
    let (img, _) = decode(PNG, false).unwrap();
    let data = encode_png(&img.px, img.w, img.h, 3).unwrap();
    assert_eq!(decode(&data, false).unwrap().0.px, img.px);
    let mask = vec![255; 123 * 67];
    let data = encode_png(&mask, 123, 67, 1).unwrap();
    assert!(data.len() < 500);
    assert_eq!(decode(&data, false).unwrap().0.px, vec![255; mask.len() * 3]);
    for q in [1, 90, 100] {
        let jpg = encode_jpeg(&img, q).unwrap();
        let (decoded, _) = decode(&jpg, false).unwrap();
        assert_eq!((decoded.w, decoded.h), (19, 17));
        let error: usize = img.px.iter().zip(decoded.px).map(|(a, b)| a.abs_diff(b) as usize).sum();
        if q >= 90 {
            assert!(error < 3 * img.px.len())
        }
    }
}
#[test]
fn malformed_lengths_tables_and_checksums() {
    for data in [JPEG, PNG, GRAY16, include_bytes!("fixtures/ink.jpg")] {
        for i in 0..data.len() {
            assert!(decode(&data[..i], false).is_err());
            let _ = metadata(&data[..i]);
        }
        let mut mutated = data.to_vec();
        for i in 0..data.len() {
            mutated[i] ^= 255;
            let _ = decode(&mutated, true);
            let _ = metadata(&mutated);
            mutated[i] ^= 255
        }
    }
    let mut bad = PNG.to_vec();
    bad[29] ^= 1;
    assert!(decode(&bad, false).is_err());
    assert!(encode_png(&[], usize::MAX, 16, 3).is_err());
    assert!(encode_jpeg(&Img { w: 65536, h: 1, px: vec![] }, 80).is_err());
    let mut stream = deflate::compress(&vec![42; 65536]);
    assert!(deflate::inflate(&stream, 100).is_err());
    *stream.last_mut().unwrap() ^= 1;
    assert!(deflate::inflate(&stream, 65536).is_err());
}

#[test]
fn adobe_grayscale_keeps_fractional_luma() {
    let jpeg = include_bytes!("fixtures/gray.jpg");
    let mut bytes = b"\xff\xd8\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x00".to_vec();
    bytes.extend_from_slice(&jpeg[2..]);
    let (img, lum) = decode(&bytes, true).unwrap();
    assert!(img.px.chunks_exact(3).all(|p| p[0] == p[1] && p[1] == p[2]));
    assert!(lum.iter().zip(img.px.chunks_exact(3)).any(|(&l, p)| (l * 255. - p[0] as f32).abs() > 0.1))
}

#[test]
fn adobe_ink_matches_libjpeg() {
    // Pillow CMYK, odd dimensions and restart markers in both scan modes.
    // Interpret the same four planes as YCCK via the Adobe transform
    // flag. The reference comes from decoding those bytes with libjpeg.
    let mut ycck = *include_bytes!("fixtures/ink.jpg");
    assert_eq!(&ycck[6..11], b"Adobe");
    ycck[17] = 1;
    assert!(decode(&ycck, false).is_err());
    ycck[17] = 2;
    for (data, expected) in [
        (&ycck[..], include_bytes!("fixtures/ycck.rgb")),
        (&include_bytes!("fixtures/ink.jpg")[..], include_bytes!("fixtures/ink.rgb")),
        (&include_bytes!("fixtures/ink-sequential.jpg")[..], include_bytes!("fixtures/ink.rgb")),
    ] {
        let (image, luma) = decode(data, true).unwrap();
        assert_eq!((image.w, image.h), (19, 17));
        assert_eq!(image.px.len(), expected.len());
        assert!(image.px.iter().zip(expected).all(|(a, b)| a.abs_diff(*b) <= 2));
        assert_eq!(luma.len(), 19 * 17);
        assert!(luma.iter().all(|v| (0.0..=1.0).contains(v)));
        let (plain, empty) = decode(data, false).unwrap();
        assert!(empty.is_empty());
        assert_eq!(plain.px, image.px);
    }
}
