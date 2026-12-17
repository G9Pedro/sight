//! Compare the same two directional top-two searches on the device and one CPU thread.
use super::*;

type Match = (f32, f32, u32);

fn reference(a: &[f32], b: &[f32]) -> Vec<Match> {
    a.chunks_exact(128)
        .map(|query| {
            let mut best = (-2.0, -2.0, 0);
            for (j, candidate) in b.chunks_exact(128).enumerate() {
                let score = crate::features::dot128(query, candidate);
                if score > best.0 {
                    best = (score, best.0, j as u32);
                } else if score > best.1 {
                    best.1 = score;
                }
            }
            best
        })
        .collect()
}

fn compare(actual: &[Match], expected: &[Match]) -> crate::error::Result<f32> {
    if actual.len() != expected.len() {
        return Err("incomplete GPU match table".into());
    }
    let mut max_err = 0f32;
    for (&(first, second, index), &(best, next, winner)) in actual.iter().zip(expected) {
        if !first.is_finite() || !second.is_finite() || index as usize >= expected.len() {
            return Err("invalid GPU match".into());
        }
        // These synthetic descriptors repeat. Equivalent maxima can differ in their index.
        if best - next > 2e-4 && winner != index {
            return Err("GPU selected a different unique match".into());
        }
        max_err = max_err.max((first - best).abs()).max((second - next).abs());
    }
    Ok(max_err)
}

#[cfg(test)]
#[test]
fn rejects_damaged_match_tables() {
    let expected = [(1., 0.25, 0)];
    assert!(compare(&[], &expected).is_err());
    assert!(compare(&[(f32::NAN, 0.25, 0)], &expected).is_err());
    assert!(compare(&[(1., 0.25, 1)], &expected).is_err());
    assert!(matches!(compare(&[(1., 0., 0)], &expected), Ok(0.25)));
}

impl GpuContext {
    /// Quick GPU vs CPU microbenchmark for `sight doctor` / `sight gpu-bench`.
    pub fn benchmark_matcher(&self, n: usize) -> crate::error::Result<Value> {
        if !(1..=8192).contains(&n) {
            return Err("GPU benchmark requires 1 to 8192 descriptors".into());
        }
        // The fixed limit bounds every synthetic descriptor index and the warm-up slice.
        let mut a = vec![0.0f32; n * 128];
        let mut b = vec![0.0f32; n * 128];
        for i in 0..n {
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            for k in 0..128 {
                let va = ((i * 31 + k * 17) % 97) as f32 * 0.01;
                let vb = (((i + 3) * 29 + k * 13) % 89) as f32 * 0.01;
                a[i * 128 + k] = va;
                b[i * 128 + k] = vb;
                s1 += va * va;
                s2 += vb * vb;
            }
            let ia = s1.sqrt().max(1e-6);
            let ib = s2.sqrt().max(1e-6);
            for k in 0..128 {
                a[i * 128 + k] /= ia;
                b[i * 128 + k] /= ib;
            }
        }
        // Warmup
        let _ = self.match_descriptors_128(&a[..128 * 64.min(n)], &b[..128 * 64.min(n)])?;
        let t_gpu = Instant::now();
        let (rows_g, cols_g) = self.match_descriptors_128(&a, &b)?;
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

        // CPU reference timing
        let t_cpu = Instant::now();
        let rows_c = reference(&a, &b);
        let cols_c = reference(&b, &a);
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;
        let max_err = compare(&rows_g, &rows_c)?.max(compare(&cols_g, &cols_c)?);
        let ops = 2.0 * (n as f64) * (n as f64) * 128.0 * 2.0; // both directions
        let gflops = ops / (gpu_ms * 1e6).max(1e-9);

        Ok(json!({
            "ok": max_err < 1e-4,
            "device": self.info.name,
            "descriptorsPerView": n,
            "gpuMs": (gpu_ms * 100.0).round() / 100.0,
            "cpuSingleThreadMs": (cpu_ms * 100.0).round() / 100.0,
            "speedupVsCpuSingle": (cpu_ms / gpu_ms.max(1e-6) * 10.0).round() / 10.0,
            "effectiveGflops": (gflops * 10.0).round() / 10.0,
            "maxAbsError": max_err,
        }))
    }
}
