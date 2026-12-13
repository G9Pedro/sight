//! Test-data generator for the tiler and the streaming renderer: densifies a real engine cloud.
//!
//!   cargo run --release --example synth_cloud -- <in.ply> <out.ply> <factor> [jitter]
//!
//! Every input point is written `factor` times: once as it is, then jittered within its tangent
//! plane (by `jitter` times the cloud's mean point spacing, default 0.7) with a little noise along
//! the normal and in colour. The output is SYNTHETIC: it has the surfaces and the layout of the
//! real cloud at many times its density, and no more real detail than the input.
//! Input and output are the engine's PLY layout: x y z nx ny nz float32, red green blue uchar.

use std::io::{BufWriter, Write};

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
    fn gauss(&mut self) -> f32 {
        let (a, b) = (self.unit().max(1e-7), self.unit());
        (-2.0 * a.ln()).sqrt() * (6.2831855 * b).cos()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: synth_cloud <in.ply> <out.ply> <factor> [jitter]");
        std::process::exit(2);
    }
    let factor: usize = args[2].parse().expect("factor");
    let jitter: f32 = args.get(3).map(|s| s.parse().expect("jitter")).unwrap_or(0.7);
    let bytes = std::fs::read(&args[0]).expect("read input");
    let end = bytes.windows(11).position(|w| w == b"end_header\n").expect("ply header") + 11;
    let header = String::from_utf8_lossy(&bytes[..end]).into_owned();
    assert!(header.contains("property float nz") && header.contains("property uchar blue") && !header.contains("double"), "expects the engine's x y z nx ny nz rgb layout");
    let n: usize = header.lines().find_map(|l| l.strip_prefix("element vertex ")).expect("vertex count").trim().parse().unwrap();
    let recs = &bytes[end..end + n * 27];
    let f = |r: &[u8], i: usize| f32::from_le_bytes([r[i * 4], r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3]]);
    // mean spacing from the middle 90% of the cloud: its footprint over the point count
    let mut axes: [Vec<f32>; 3] = [vec![], vec![], vec![]];
    for r in recs.chunks_exact(27).step_by(97) {
        for a in 0..3 {
            axes[a].push(f(r, a));
        }
    }
    let mut ext = [0f32; 3];
    for a in 0..3 {
        axes[a].sort_by(|x, y| x.total_cmp(y));
        ext[a] = axes[a][axes[a].len() * 95 / 100] - axes[a][axes[a].len() * 5 / 100];
    }
    ext.sort_by(|x, y| y.total_cmp(x));
    let spacing = (ext[0] * ext[1] * 2.0 / n as f32).sqrt();
    let sigma = spacing * jitter;
    let mut out = BufWriter::with_capacity(1 << 22, std::fs::File::create(&args[1]).expect("create output"));
    write!(out, "ply\nformat binary_little_endian 1.0\ncomment SYNTHETIC: {} densified x{} by sight's synth_cloud example\nelement vertex {}\n", args[0].replace('\\', "/"), factor, n * factor).unwrap();
    out.write_all(b"property float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").unwrap();
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for r in recs.chunks_exact(27) {
        out.write_all(r).unwrap();
        let p = [f(r, 0), f(r, 1), f(r, 2)];
        let mut nrm = [f(r, 3), f(r, 4), f(r, 5)];
        let len = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
        if len > 1e-6 {
            nrm = [nrm[0] / len, nrm[1] / len, nrm[2] / len];
        } else {
            nrm = [0.0, 0.0, 1.0];
        }
        let h = if nrm[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let mut t = [nrm[1] * h[2] - nrm[2] * h[1], nrm[2] * h[0] - nrm[0] * h[2], nrm[0] * h[1] - nrm[1] * h[0]];
        let tl = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        t = [t[0] / tl, t[1] / tl, t[2] / tl];
        let b = [nrm[1] * t[2] - nrm[2] * t[1], nrm[2] * t[0] - nrm[0] * t[2], nrm[0] * t[1] - nrm[1] * t[0]];
        for _ in 1..factor {
            let (u, v, w) = (rng.gauss() * sigma, rng.gauss() * sigma, rng.gauss() * sigma * 0.08);
            let mut rec = [0u8; 27];
            for a in 0..3 {
                rec[a * 4..a * 4 + 4].copy_from_slice(&(p[a] + t[a] * u + b[a] * v + nrm[a] * w).to_le_bytes());
            }
            rec[12..24].copy_from_slice(&r[12..24]);
            let shade = rng.gauss() * 6.0;
            for c in 0..3 {
                rec[24 + c] = (r[24 + c] as f32 + shade).round().clamp(0.0, 255.0) as u8;
            }
            out.write_all(&rec).unwrap();
        }
    }
    out.flush().unwrap();
    println!("{{\"ok\":true,\"synthetic\":true,\"points\":{},\"meanSpacing\":{},\"jitterSigma\":{}}}", n * factor, spacing, sigma);
}
