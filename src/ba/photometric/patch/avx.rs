//! Four independent bicubic samples per vector. The horizontal and vertical
//! reductions follow Gray::sample_bicubic in the original f64 order.
use super::{PATCH_N, PATCH_R};
use crate::features::Gray;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
unsafe fn coefficients(f: __m256d) -> [__m256d; 4] {
    let sq = _mm256_mul_pd(f, f);
    let cube = _mm256_mul_pd(sq, f);
    let scale = |v, k| _mm256_mul_pd(v, _mm256_set1_pd(k));
    [
        _mm256_sub_pd(_mm256_add_pd(scale(f, -0.5), sq), scale(cube, 0.5)),
        _mm256_add_pd(_mm256_sub_pd(_mm256_set1_pd(1.), scale(sq, 2.5)), scale(cube, 1.5)),
        _mm256_sub_pd(_mm256_add_pd(scale(f, 0.5), scale(sq, 2.)), scale(cube, 1.5)),
        _mm256_add_pd(scale(sq, -0.5), scale(cube, 0.5)),
    ]
}

const _: () = assert!(PATCH_N == 49 && PATCH_R == 3);

const fn offsets(axis: usize) -> [f64; PATCH_N] {
    let mut v = [0.; PATCH_N];
    let mut i = 0;
    while i < PATCH_N {
        v[i] = ((i / axis % 7) as isize - PATCH_R) as f64;
        i += 1;
    }
    v
}

/// # Safety
/// Requires AVX2 and a dense image fitting i32 indices. The caller checks
/// the warped patch lies inside the image with two pixels of margin.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn sample(g: &Gray, u: [f64; 2], a: [f64; 4], stride: f64) -> [f64; PATCH_N] {
    const X: [f64; PATCH_N] = offsets(1);
    const Y: [f64; PATCH_N] = offsets(7);
    let mut out = [0.; PATCH_N];
    // SAFETY: called after AVX2 detection. Each vector reads or writes a
    // complete group of four. The caller verifies the full warped footprint
    // has a two-pixel margin. Image loads additionally check slice lengths.
    unsafe {
        for i in (0..PATCH_N - 1).step_by(4) {
            let dx = _mm256_mul_pd(_mm256_loadu_pd(X[i..].as_ptr()), _mm256_set1_pd(stride));
            let dy = _mm256_mul_pd(_mm256_loadu_pd(Y[i..].as_ptr()), _mm256_set1_pd(stride));
            let axis = |k: usize| {
                let b = _mm256_add_pd(_mm256_set1_pd(u[k]), _mm256_mul_pd(dx, _mm256_set1_pd(a[k * 2])));
                let t = _mm256_add_pd(b, _mm256_mul_pd(dy, _mm256_set1_pd(a[k * 2 + 1])));
                let index = _mm256_cvttpd_epi32(t);
                (index, coefficients(_mm256_sub_pd(t, _mm256_cvtepi32_pd(index))))
            };
            let (ix, wx) = axis(0);
            let (iy, wy) = axis(1);
            let indices = _mm_add_epi32(ix, _mm_mullo_epi32(iy, _mm_set1_epi32(g.w as i32)));
            let mut ids = [0i32; 4];
            _mm_storeu_si128(ids.as_mut_ptr().cast(), indices);
            let mut sum = _mm256_setzero_pd();
            for (j, weight) in wy.into_iter().enumerate() {
                let load = |id: i32| {
                    let start = id as usize - g.w - 1 + j * g.w;
                    _mm_loadu_ps(g.v[start..start + 4].as_ptr())
                };
                let [mut p, mut q, mut r, mut s] = ids.map(load);
                _MM_TRANSPOSE4_PS(&mut p, &mut q, &mut r, &mut s);
                let term = |v, w| _mm256_mul_pd(_mm256_cvtps_pd(v), w);
                let row = _mm256_add_pd(
                    _mm256_add_pd(_mm256_add_pd(term(p, wx[0]), term(q, wx[1])), term(r, wx[2])),
                    term(s, wx[3]),
                );
                sum = _mm256_add_pd(sum, _mm256_mul_pd(weight, row));
            }
            _mm256_storeu_pd(out[i..].as_mut_ptr(), sum);
        }
    }
    let d = PATCH_R as f64 * stride;
    out[PATCH_N - 1] = g.sample_bicubic(u[0] + a[0] * d + a[1] * d, u[1] + a[2] * d + a[3] * d);
    out
}

#[test]
fn warped_grid_matches_scalar_interpolation() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    let g = Gray { w: 127, h: 91, v: (0..127 * 91).map(|i| ((i * 1171) % 271) as f32 / 271.).collect() };
    for a in [[1., 0., 0., 1.], [1.11, -0.132, 0.215, 0.931], [-0.6, 0.5, -0.92, -0.2]] {
        for i in 0..512 {
            let u = [12.01 + (i % 211) as f64 * 0.47, 12.02 + (i % 73) as f64 * 0.9];
            let stride = 1. + (i % 4) as f64 * 0.5;
            let expected = std::array::from_fn(|k| {
                let x = (k % 7) as f64 - 3.;
                let y = (k / 7) as f64 - 3.;
                g.sample_bicubic(
                    u[0] + a[0] * (x * stride) + a[1] * (y * stride),
                    u[1] + a[2] * (x * stride) + a[3] * (y * stride),
                )
            });
            // SAFETY: AVX2 detected above and every patch has a full margin.
            let actual = unsafe { sample(&g, u, a, stride) };
            assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        }
    }
}

#[test]
fn edge_sizes_and_odd_rows_match_scalar_bicubic() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    let weights = super::patch_weights();
    for w in [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33] {
        let h = w + 2;
        let g = Gray { w, h, v: (0..w * h).map(|k| (k % 37) as f32 / 37.).collect() };
        let a = [1., 0., 0., 1.];
        let u = [w as f64 - 6., h as f64 - 6.];
        let result = super::sample_warped_patch_norm(&g, u, a, 1., &weights);
        if w < 11 {
            assert!(result.is_none());
            continue;
        }
        assert!(result.is_some());
        let expected = std::array::from_fn(|k| {
            g.sample_bicubic(u[0] + (k % 7) as f64 - 3., u[1] + (k / 7) as f64 - 3.).to_bits()
        });
        // SAFETY: AVX2 detected, exact dense rows, and the last sample is two pixels from each far edge.
        let actual = unsafe { sample(&g, u, a, 1.) };
        assert_eq!(actual.map(f64::to_bits), expected);
    }
}
