use super::*;

#[test]
fn gpu_runtime_probes_and_matches_exact_cpu_results() {
    if let Some(gpu) = GpuContext::global() {
        let buf = gpu.alloc_copy(&[11u8], CL_MEM_READ_ONLY).unwrap();
        let mut value = [0u8];
        gpu.read_buf(&buf, &mut value).unwrap();
        assert_eq!(value, [11]);
        assert!(gpu.match_descriptors_128(&[1.0; 129], &[0.0; 128]).is_err());
        let descriptors = vec![vec![1f32; 256], vec![0.5f32; 384]];
        let batch = gpu.match_pairs_batch_128(&descriptors, &[(0, 1)]).unwrap();
        assert_eq!(batch[0], gpu.match_descriptors_128(&descriptors[0], &descriptors[1]).unwrap());
        let res = gpu.benchmark_matcher(512).unwrap();
        assert_eq!(res["ok"], true);
        assert!(res["maxAbsError"].as_f64().unwrap() < 1e-4, "gpu error: {res}");
        eprintln!("GPU MATCHER BENCH: {res}");
    } else {
        eprintln!("No OpenCL GPU present on this host; CPU fallback active");
    }
}

#[test]
fn rejects_invalid_patchmatch_offsets_before_dispatch() {
    let mut job = PmViewJob {
        ref_off: 0,
        rw: 2,
        rh: 2,
        rfocal: 2.,
        rcx: 1.,
        rcy: 1.,
        src_params: vec![0.; 18],
        n_src: 1,
        d_min: 1.,
        d_max: 2.,
        init_steps: 1,
        iters: 1,
        dil: 1,
        seed: 0,
        init_planes: None,
    };
    job.src_params[15..].copy_from_slice(&[2., 2., 4.]);
    assert!(job.validate(48).is_ok());
    for invalid in [5., 0.1, -1., f32::NAN] {
        job.src_params[17] = invalid;
        assert!(job.validate(48).is_err());
    }
    job.src_params[17] = 4.;
    job.rw = usize::MAX;
    assert!(job.validate(48).is_err());
}
