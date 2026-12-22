//! Prints the values that `src/gpu_tests.blood` asserts. Run it from a copy of the checkout whose
//! `gpu.rs` asks for `0xFFFFFFFF` (every device type) instead of `CL_DEVICE_TYPE_GPU`, with pocl.
use sight::geom::Rng;
use sight::gpu::*;

struct Fnv(u64);
impl Fnv {
    fn new() -> Fnv {
        Fnv(14695981039346656037)
    }
    fn word(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(1099511628211);
    }
    fn floats(&mut self, v: &[f32]) {
        v.iter().for_each(|x| self.word(x.to_bits() as u64));
    }
}

fn descriptors(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut out = vec![0f32; n * 128];
    for d in out.chunks_exact_mut(128) {
        d.iter_mut().for_each(|x| *x = rng.next_f64() as f32);
        let n = d.iter().map(|x| x * x).sum::<f32>().sqrt();
        d.iter_mut().for_each(|x| *x /= n);
    }
    out
}

fn table(f: &mut Fnv, t: &[(f32, f32, u32)]) {
    for &(a, b, i) in t {
        f.floats(&[a, b]);
        f.word(i as u64);
    }
}

fn texels(w: usize, h: usize, shift: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let u = x + shift;
            let v = ((u * 71 + y * 37 + (u * y) % 29) % 103) as f32 / 103.0;
            out.extend([v, 0.0, 0.0, 0.0, 0.0, 1.0]);
        }
    }
    out
}

fn source(t: [f32; 3], w: usize, h: usize, off: usize) -> Vec<f32> {
    let mut s = vec![1., 0., 0., 0., 1., 0., 0., 0., 1.];
    s.extend(t);
    s.extend([40., w as f32 / 2., h as f32 / 2., w as f32, h as f32, off as f32]);
    s
}

fn maps(label: &str, maps: &[(Vec<[f32; 4]>, Vec<f32>)]) {
    for (i, (planes, costs)) in maps.iter().enumerate() {
        let mut p = Fnv::new();
        planes.iter().for_each(|x| p.floats(x));
        let mut c = Fnv::new();
        c.floats(costs);
        let good = costs.iter().filter(|&&c| c < 0.5).count();
        println!("{label} {i} {} {} {good}", p.0, c.0);
    }
}

fn main() {
    let gpu = GpuContext::global().expect("no device");
    eprintln!("{}", GpuContext::probe_status());

    let (a, b) = (descriptors(3, 300), descriptors(4, 400));
    let m = gpu.match_descriptors_128(&a, &b).unwrap();
    let mut f = Fnv::new();
    table(&mut f, &m.0);
    table(&mut f, &m.1);
    println!("match {} {} {}", m.0.len(), m.1.len(), f.0);

    let views = vec![descriptors(5, 200), descriptors(6, 350), Vec::new()];
    let batch = gpu.match_pairs_batch_128(&views, &[(0, 1), (1, 2), (1, 0), (0, 0)]).unwrap();
    for (i, m) in batch.iter().enumerate() {
        let mut f = Fnv::new();
        table(&mut f, &m.0);
        table(&mut f, &m.1);
        println!("batch {i} {} {} {}", m.0.len(), m.1.len(), f.0);
    }

    let bench = gpu.benchmark_matcher(512).unwrap();
    println!("bench {} {}", bench["ok"], bench["maxAbsError"].as_f64().unwrap() as f32);

    let (w, h) = (64usize, 48usize);
    let mut tex = texels(w, h, 0);
    tex.extend(texels(w, h, 2));
    tex.extend(texels(w, h, 4));
    let mut src = source([-0.25, 0., 0.], w, h, w * h);
    src.extend(source([-0.5, 0., 0.], w, h, 2 * w * h));
    let job = |n_src: usize, seed: u32, init: Option<&'static [[f32; 4]]>, src: &[f32]| PmViewJob {
        ref_off: 0,
        rw: w,
        rh: h,
        rfocal: 40.,
        rcx: w as f32 / 2.,
        rcy: h as f32 / 2.,
        src_params: src[..n_src * 18].to_vec(),
        n_src,
        d_min: 1.,
        d_max: 20.,
        init_steps: 4,
        iters: 3,
        dil: 1,
        seed,
        init_planes: init,
    };
    let first = gpu
        .solve_patchmatch_level(&tex, &[job(2, 7, None, &src), job(0, 0, None, &src), job(1, 11, None, &src)], true)
        .unwrap();
    maps("level", &first);
    let prior: &'static [[f32; 4]] = Vec::leak(first[0].0.clone());
    let second = gpu.solve_patchmatch_level(&tex, &[job(2, 9, Some(prior), &src)], false).unwrap();
    maps("warm", &second);

    let mut rng = Rng::new(17);
    let n = 40;
    let mut pos = Vec::new();
    let (mut scl, mut opa, mut col) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        pos.extend([rng.range(-1.5, 1.5) as f32, rng.range(-1.0, 1.0) as f32, rng.range(3.0, 6.0) as f32]);
        scl.push(rng.range(0.05, 0.3) as f32);
        opa.push(rng.range(0.2, 0.9) as f32);
        col.extend([rng.next_f64() as f32, rng.next_f64() as f32, rng.next_f64() as f32]);
    }
    let mut mom: Vec<Vec<f32>> = [3 * n, 3 * n, n, n, n, n].iter().map(|&l| vec![0.0; l]).collect();
    let (sw, sh) = (40usize, 33usize);
    let target: Vec<f32> = (0..sw * sh * 3).map(|i| (i % 17) as f32 / 17.0).collect();
    let rotation = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
    for step in 0..6usize {
        let [m_col, v_col, m_opa, v_opa, m_scl, v_scl] = &mut mom[..] else { unreachable!() };
        let goal = if step < 5 { Some(&target[..]) } else { None };
        let px = gpu
            .splat_render_and_optionally_step(
                &pos, &mut scl, &mut opa, &mut col, m_col, v_col, m_opa, v_opa, m_scl, v_scl, &rotation,
                &[0.1, -0.05, 0.2], 30., 31., 20., 16., sw, sh, goal, step, 0.02,
            )
            .unwrap();
        let mut p = Fnv::new();
        px.iter().for_each(|x| p.floats(x));
        let mut s = Fnv::new();
        for v in [&scl, &opa, &col] {
            s.floats(v);
        }
        mom.iter().for_each(|v| s.floats(v));
        println!("splat {step} {} {}", p.0, s.0);
    }
}
