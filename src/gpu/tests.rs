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
    for (w, h) in [(0, 2), (2, 0), (usize::MAX, 0), (usize::MAX, 2), (2, usize::MAX)] {
        (job.rw, job.rh) = (w, h);
        assert!(job.validate(48).is_err());
    }
    (job.rw, job.rh) = (2, 2);
    for len in [0, 23, 47, 49, usize::MAX] {
        assert!(job.validate(len).is_err());
    }
    for dil in [0, -1, i32::MAX] {
        job.dil = dil;
        assert!(job.validate(48).is_err());
    }
    job.dil = 1;
    job.init_planes = Some(&[[0.; 4]; 3]);
    assert!(job.validate(48).is_err());
    job.init_planes = None;
    for invalid in [0., -1., 0.5, f32::INFINITY, f32::MAX, i32::MAX as f32] {
        job.src_params[15] = invalid;
        assert!(job.validate(48).is_err());
    }
    job.src_params[15] = 2.;
    job.src_params = job.src_params.repeat(9);
    job.n_src = 9;
    assert!(job.validate(48).is_err());
    job.n_src = usize::MAX;
    assert!(job.validate(48).is_err());
}

#[test]
fn odd_image_patchmatch_and_splat_dispatches() {
    let Some(gpu) = GpuContext::global() else { return };
    let (w, h) = (17, 15);
    let rotation = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
    let mut src = rotation.to_vec();
    src.extend([0., 0., 0., 12., 8., 7., w as f32, h as f32, 0.]);
    let texels: Vec<_> =
        (0..w * h).flat_map(|i| [((i * 71) % 103) as f32 / 103., 0., 0., 0., 0., 1.]).collect();
    let (planes, costs) =
        gpu.solve_patchmatch_view(&texels, 0, w, h, 12., 8., 7., &src, 1, 0.1, 1., 3, 1, 1, 7, None).unwrap();
    assert_eq!((planes.len(), costs.len()), (w * h, w * h));
    assert!(planes.iter().flatten().chain(&costs).all(|x| x.is_finite()));
    assert!(costs[7 * w + 8] < 0.1);
    let pixels = gpu
        .splat_render_and_optionally_step(
            &[0., 0., 1.],
            &mut [-1.],
            &mut [1.],
            &mut [0.; 3],
            &mut [0.; 3],
            &mut [0.; 3],
            &mut [0.],
            &mut [0.],
            &mut [0.],
            &mut [0.],
            &rotation,
            &[0.; 3],
            12.,
            12.,
            8.,
            7.,
            w,
            h,
            Some(&vec![0.; w * h * 3]),
            0,
            0.01,
        )
        .unwrap();
    assert_eq!(pixels.len(), w * h);
    assert!(pixels.iter().flatten().all(|x| x.is_finite()));
    assert!(pixels[7 * w + 8][3] < 1.);
}

#[test]
fn explicit_cpu_preference_skips_gpu_probe() {
    if !gpu_enabled() {
        assert!(GpuContext::global().is_none());
        assert_eq!(GpuContext::probe_status()["disabledBy"], "SIGHT_DEVICE=cpu");
    }
}
