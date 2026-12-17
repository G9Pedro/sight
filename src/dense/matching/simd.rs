//! Process the twelve off-center taps of a complete patch in three groups.
//! Interpolate in channel order, transpose into sample order, then accumulate
//! each statistic left to right so plane ranking is unchanged.
use super::{finish_cost, Level, PatchData, PATCH};
use crate::dense::Texel;
use std::arch::x86_64::*;

const _: () = assert!(PATCH.len() == 13);

#[inline]
pub(super) fn full_patch<const MONO: bool>(
    image: &Level,
    pd: &PatchData,
    min_variance: f32,
    [u0, v0]: [f32; 2],
    [j00, j01, j10, j11]: [f32; 4],
) -> f32 {
    if image.width < 2
        || image.height < 2
        || image.width.checked_mul(image.height) != Some(image.tex.len())
        || !(u0 >= 0. && v0 >= 0. && u0 < (image.width - 1) as f32 && v0 < (image.height - 1) as f32)
        || pd.count == 0
        || pd.count > PATCH.len()
    {
        return super::MAX_COST;
    }
    if !is_x86_feature_detected!("sse2")
        || pd.count != PATCH.len()
        || image.width.max(image.height) > i32::MAX as usize
    {
        return super::interior_cost::<MONO>(image, pd, min_variance, [u0, v0], [j00, j01, j10, j11]);
    }
    let t0 = image.sample_texel_fast(u0, v0);
    let s0 = pd.samples[0];
    let w = s0.weight;
    let gsx0 = j00 * t0.gx + j10 * t0.gy;
    let gsy0 = j01 * t0.gx + j11 * t0.gy;
    let mut by = w * t0.y;
    let mut bb = w * (t0.y * t0.y + t0.c1 * t0.c1 + t0.c2 * t0.c2);
    let mut ab = w * (s0.y * t0.y + s0.c1 * t0.c1 + s0.c2 * t0.c2);
    let mut gbb = w * (gsx0 * gsx0 + gsy0 * gsy0);
    let mut gab = w * (s0.gx * gsx0 + s0.gy * gsy0);
    let mut census_acc = 0.;
    let (mut bc1, mut bc2) = (w * t0.c1, w * t0.c2);
    debug_assert!(!MONO || image.achromatic);
    // SAFETY: SSE2 detected, 13 taps present. Each integer lane is checked
    // before indexing dense rows. Texel's repr(C) prefix and chroma each
    // contain four f32s. Loads are unaligned and bit casts preserve all 128 bits.
    unsafe {
        let splat = |x| _mm_set1_ps(x);
        let add = |x, y| _mm_add_ps(x, y);
        let mul = |x, y| _mm_mul_ps(x, y);
        let sub = |x, y| _mm_sub_ps(x, y);
        let one = splat(1.);
        // A horizontal tree would round in a different order.
        let reduce = |acc: f32, v: __m128| {
            let a: [f32; 4] = std::mem::transmute::<__m128, [f32; 4]>(v);
            acc + a[0] + a[1] + a[2] + a[3]
        };
        for i in [1usize, 5, 9] {
            // Gather the same reference field from four adjacent taps.
            macro_rules! field {
                ($f:ident) => {
                    _mm_setr_ps(
                        pd.samples[i].$f,
                        pd.samples[i + 1].$f,
                        pd.samples[i + 2].$f,
                        pd.samples[i + 3].$f,
                    )
                };
            }
            let dx = field!(dx);
            let dy = field!(dy);
            let u = add(add(splat(u0), mul(splat(j00), dx)), mul(splat(j01), dy));
            let v = add(add(splat(v0), mul(splat(j10), dx)), mul(splat(j11), dy));
            let x = _mm_cvttps_epi32(u);
            let y = _mm_cvttps_epi32(v);
            // A negative lane (including cvtt overflow) or missing +1 neighbor
            // makes the entire patch invalid. Check all four lanes together.
            let xmax = _mm_set1_epi32(image.width as i32 - 2);
            let ymax = _mm_set1_epi32(image.height as i32 - 2);
            let past_end = _mm_or_si128(_mm_cmpgt_epi32(x, xmax), _mm_cmpgt_epi32(y, ymax));
            let invalid = _mm_or_si128(past_end, _mm_or_si128(x, y));
            if _mm_movemask_ps(_mm_castsi128_ps(invalid)) != 0 {
                return super::MAX_COST;
            }
            let fx = sub(u, _mm_cvtepi32_ps(x));
            let fy = sub(v, _mm_cvtepi32_ps(y));
            let w00 = mul(sub(one, fx), sub(one, fy));
            let w10 = mul(fx, sub(one, fy));
            let w01 = mul(sub(one, fx), fy);
            let w11 = mul(fx, fy);
            let xx: [i32; 4] = std::mem::transmute::<__m128i, [i32; 4]>(x);
            let yy: [i32; 4] = std::mem::transmute::<__m128i, [i32; 4]>(y);
            let mut chroma = [0f32; 4];
            // Broadcast the chosen weight to Y, Gx, Gy and C1. Only color
            // images need a separate fifth channel.
            macro_rules! point {
                ($k:literal,$mask:literal) => {{
                    let idx = yy[$k] as usize * image.width + xx[$k] as usize;
                    let t = &image.tex[idx..idx + 2];
                    let b = &image.tex[idx + image.width..idx + image.width + 2];
                    if !MONO {
                        let pick = |v: __m128| _mm_cvtss_f32(_mm_shuffle_ps::<$mask>(v, v));
                        chroma[$k] = pick(w00) * t[0].c2
                            + pick(w10) * t[1].c2
                            + pick(w01) * b[0].c2
                            + pick(w11) * b[1].c2;
                    }
                    let load = |t: &Texel| _mm_loadu_ps(std::ptr::from_ref(t).cast());
                    let a = mul(load(&t[0]), _mm_shuffle_ps::<$mask>(w00, w00));
                    let a = add(a, mul(load(&t[1]), _mm_shuffle_ps::<$mask>(w10, w10)));
                    let a = add(a, mul(load(&b[0]), _mm_shuffle_ps::<$mask>(w01, w01)));
                    add(a, mul(load(&b[1]), _mm_shuffle_ps::<$mask>(w11, w11)))
                }};
            }
            let mut lum = point!(0, 0);
            let mut gx = point!(1, 85);
            let mut gy = point!(2, 170);
            let mut c1 = point!(3, 255);
            _MM_TRANSPOSE4_PS(&mut lum, &mut gx, &mut gy, &mut c1);
            let weight = field!(weight);
            let gsx = add(mul(splat(j00), gx), mul(splat(j10), gy));
            let gsy = add(mul(splat(j01), gx), mul(splat(j11), gy));
            by = reduce(by, mul(weight, lum));
            if !MONO {
                let c2 = _mm_loadu_ps(chroma.as_ptr());
                bc1 = reduce(bc1, mul(weight, c1));
                bc2 = reduce(bc2, mul(weight, c2));
                bb = reduce(bb, mul(weight, add(add(mul(lum, lum), mul(c1, c1)), mul(c2, c2))));
                ab = reduce(
                    ab,
                    mul(weight, add(add(mul(field!(y), lum), mul(field!(c1), c1)), mul(field!(c2), c2))),
                );
            } else {
                bb = reduce(bb, mul(weight, mul(lum, lum)));
                ab = reduce(ab, mul(weight, mul(field!(y), lum)));
            }
            gbb = reduce(gbb, mul(weight, add(mul(gsx, gsx), mul(gsy, gsy))));
            gab = reduce(gab, mul(weight, add(mul(field!(gx), gsx), mul(field!(gy), gsy))));
            let ss = _mm_max_ps(splat(-1.), _mm_min_ps(one, mul(sub(lum, splat(t0.y)), splat(11.55))));
            let dc = sub(field!(sr), ss);
            census_acc = reduce(census_acc, mul(mul(weight, dc), dc));
        }
    }
    finish_cost(pd, min_variance, [by, bc1, bc2, bb, ab, gbb, gab, census_acc])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::matching::{build_patch, interior_cost};

    #[test]
    fn full_patch_preserves_plane_scores() {
        compare::<true>();
        compare::<false>();
    }

    fn compare<const MONO: bool>() {
        let (width, height) = (63, 41);
        let n = width * height;
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as f32 / u32::MAX as f32 - 0.5
        };
        let tex = (0..n)
            .map(|_| Texel {
                y: next() + 0.5,
                gx: next(),
                gy: next(),
                c1: if MONO { 0. } else { next() },
                c2: if MONO { 0. } else { next() },
            })
            .collect();
        let image = Level {
            width,
            height,
            tex,
            valid: vec![1; n],
            edge_dist: vec![6; n],
            bilinear: vec![],
            focal: 1.,
            cx: 0.,
            cy: 0.,
            unmasked_full: true,
            achromatic: MONO,
        };
        let patch = build_patch(&image, 8, 8, 1);
        for width in [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33] {
            let height = width + 1;
            let n = width * height;
            let small = Level {
                width,
                height,
                tex: image.tex[..n].to_vec(),
                valid: vec![1; n],
                edge_dist: vec![6; n],
                bilinear: vec![],
                focal: 1.,
                cx: 0.,
                cy: 0.,
                unmasked_full: true,
                achromatic: MONO,
            };
            let center = [(width as f32 - 1.) * 0.5, (height as f32 - 1.) * 0.5];
            let scale = (width as f32 / 16.).min(1.);
            let jac = [scale, 0., 0., scale];
            let packed = full_patch::<MONO>(&small, &patch, 1e-5, center, jac);
            let scalar = if width < 2 {
                super::super::MAX_COST
            } else {
                interior_cost::<MONO>(&small, &patch, 1e-5, center, jac)
            };
            assert_eq!(packed.to_bits(), scalar.to_bits());
            assert_eq!(
                full_patch::<MONO>(&small, &patch, 1e-5, center, [f32::MAX; 4]),
                super::super::MAX_COST
            );
        }
        for i in 0..4096 {
            let patch = build_patch(&image, 8 + i % 47, 8 + i % 25, 1 + (i % 2) as i32);
            let center = [31. + next() * 42., 20. + next() * 20.];
            let jac = [1. + next(), next(), next(), 1. + next()];
            let scalar = interior_cost::<MONO>(&image, &patch, 1e-5, center, jac);
            let packed = full_patch::<MONO>(&image, &patch, 1e-5, center, jac);
            assert_eq!(scalar.to_bits(), packed.to_bits());
        }
    }
}
