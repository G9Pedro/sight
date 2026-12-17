//! Compute nearest-neighbor tables using the available GPU, SIMD or scalar backend.

use super::RowBest;
use crate::auto_types::Keypoint;

pub(super) fn flat(kps: &[Keypoint], n: usize) -> Vec<f32> {
    let n = n.min(kps.len());
    let mut v = Vec::with_capacity(n * 128);
    for k in &kps[..n] {
        v.extend_from_slice(&k.descriptor);
    }
    v
}

#[inline]
pub(crate) fn dot128(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for k in (0..128).step_by(8) {
        for l in 0..8 {
            acc[l] += a[k + l] * b[k + l];
        }
    }
    acc.iter().sum()
}

#[inline]
fn update(rows: &mut [RowBest], cols: &mut [RowBest], i: usize, j: usize, s: f32) {
    let r = &mut rows[i];
    if s > r.s1 {
        r.s2 = r.s1;
        r.s1 = s;
        r.j = j as u32;
    } else if s > r.s2 {
        r.s2 = s;
    }
    let c = &mut cols[j];
    if s > c.s1 {
        c.s2 = c.s1;
        c.s1 = s;
        c.j = i as u32;
    } else if s > c.s2 {
        c.s2 = s;
    }
}

fn match_scalar(a: &[f32], na: usize, b: &[f32], nb: usize, rows: &mut [RowBest], cols: &mut [RowBest]) {
    for i in 0..na {
        let ai = &a[i * 128..(i + 1) * 128];
        for j in 0..nb {
            let s = dot128(ai, &b[j * 128..(j + 1) * 128]);
            update(rows, cols, i, j, s);
        }
    }
}

#[cfg(target_arch = "x86_64")]
/// # Safety
/// The current CPU must support AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn match_avx2(a: &[f32], b: &[f32], rows: &mut [RowBest], cols: &mut [RowBest]) {
    use std::arch::x86_64::*;
    // Only load full 128-element descriptors. Each block contains four rows.
    let na = a.len() / 128;
    let nb = b.len() / 128;
    let blocks = na / 4;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    // 32 targets occupy 16 KiB. Keep them hot while sweeping query rows.
    // Independently accumulate two targets to hide FMA latency. Each row and
    // column still visits candidates in ascending index order (ties matter).
    for start in (0..nb).step_by(32) {
        let end = (start + 32).min(nb);
        for bi in 0..blocks {
            let i = bi * 4;
            let q = pa.add(i * 128);
            for j in (start..end).step_by(2) {
                let t = pb.add(j * 128);
                // Duplicate the last target for an odd tail, never read past b.
                let next = if j + 1 < end { t.add(128) } else { t };
                let mut left = [_mm256_setzero_ps(); 4];
                let mut right = left;
                for k in (0..128).step_by(8) {
                    let x = _mm256_loadu_ps(t.add(k));
                    let y = _mm256_loadu_ps(next.add(k));
                    for lane in 0..4 {
                        let v = _mm256_loadu_ps(q.add(lane * 128 + k));
                        left[lane] = _mm256_fmadd_ps(v, x, left[lane]);
                        right[lane] = _mm256_fmadd_ps(v, y, right[lane]);
                    }
                }
                for (col, c) in [(j, left), (j + 1, right)] {
                    if col == end {
                        break;
                    }
                    let lo = _mm256_hadd_ps(c[0], c[1]);
                    let hi = _mm256_hadd_ps(c[2], c[3]);
                    let s = _mm256_hadd_ps(lo, hi);
                    let r = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
                    let mut out = [0f32; 4];
                    _mm_storeu_ps(out.as_mut_ptr(), r);
                    for (lane, &score) in out.iter().enumerate() {
                        update(rows, cols, i + lane, col, score);
                    }
                }
            }
        }
    }
    for i in blocks * 4..na {
        let ai = &a[i * 128..(i + 1) * 128];
        for j in 0..nb {
            let s = dot128(ai, &b[j * 128..(j + 1) * 128]);
            update(rows, cols, i, j, s);
        }
    }
}

pub(super) fn match_tables(a: &[f32], b: &[f32]) -> (Vec<RowBest>, Vec<RowBest>) {
    let na = a.len() / 128;
    let nb = b.len() / 128;
    if na == 0 || nb == 0 {
        return (vec![], vec![]);
    }
    if na.saturating_mul(nb) >= 80_000 {
        if let Some(gpu) = crate::gpu::GpuContext::global() {
            if let Ok((gr, gc)) = gpu.match_descriptors_128(a, b) {
                let rows = gr.into_iter().map(|(s1, s2, j)| RowBest { s1, s2, j }).collect();
                let cols = gc.into_iter().map(|(s1, s2, j)| RowBest { s1, s2, j }).collect();
                return (rows, cols);
            }
        }
    }
    let init = RowBest { s1: -2.0, s2: -2.0, j: 0 };
    let mut rows = vec![init; na];
    let mut cols = vec![init; nb];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: Both target features were checked above.
            unsafe { match_avx2(a, b, &mut rows, &mut cols) };
        } else {
            match_scalar(a, na, b, nb, &mut rows, &mut cols);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    match_scalar(a, na, b, nb, &mut rows, &mut cols);
    (rows, cols)
}

pub fn mutual_ratio_matches(a: &[f32], b: &[f32], ratio: f32) -> Vec<[u32; 2]> {
    let nb = b.len() / 128;
    let (rows, cols) = match_tables(a, b);
    if rows.is_empty() || cols.is_empty() {
        return vec![];
    }
    let r2 = ratio * ratio;
    let mut out = vec![];
    for (i, r) in rows.iter().enumerate() {
        let j = r.j as usize;
        if cols[j].j as usize != i {
            continue;
        }
        let d1a = (2.0 - 2.0 * r.s1).max(0.0);
        let d2a = (2.0 - 2.0 * r.s2).max(0.0);
        if nb == 1 || d1a < r2 * d2a {
            out.push([i as u32, j as u32]);
        }
    }
    out
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn tiled_match_preserves_ties_boundaries_and_scalar_tail() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return;
    }
    let init = RowBest { s1: -2., s2: -2., j: 0 };
    for (m, n) in [(3, 1), (4, 2), (7, 31), (8, 32), (9, 33), (13, 67)] {
        // Dyadic inputs have identical FMA and scalar sums. Repeated rows exercise ties.
        let values = |len| (0..len * 128).map(|i| (i % 11) as f32 / 16.).collect::<Vec<_>>();
        let (a, b) = (values(m), values(n));
        let (mut rows, mut cols) = (vec![init; m], vec![init; n]);
        let (mut want_r, mut want_c) = (rows.clone(), cols.clone());
        match_scalar(&a, m, &b, n, &mut want_r, &mut want_c);
        // SAFETY: Both CPU features were checked before the loop.
        unsafe { match_avx2(&a, &b, &mut rows, &mut cols) };
        for (x, y) in rows.iter().chain(&cols).zip(want_r.iter().chain(&want_c)) {
            assert_eq!((x.s1, x.s2, x.j), (y.s1, y.s2, y.j));
        }
    }
}
