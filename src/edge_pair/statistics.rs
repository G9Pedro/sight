//! Shared robust summaries and transect association for both fitters.
use super::{Peak, GAUSS_SIGMA};

pub(super) fn quad_cov2(g: [f64; 2], cov: [f64; 3]) -> f64 {
    g[0] * g[0] * cov[0] + 2.0 * g[0] * g[1] * cov[1] + g[1] * g[1] * cov[2]
}

pub(super) fn median_f64(xs: &mut [f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

pub(super) fn kernel_vif(du: f64) -> f64 {
    if du.is_nan() || du <= 1e-6 {
        return 12.0;
    }
    let denom = 4.0 * GAUSS_SIGMA * GAUSS_SIGMA;
    let mut s = 0.0;
    for k in 1..=16 {
        let d = k as f64 * du;
        let r = (-d * d / denom).exp();
        if r < 1e-5 {
            break;
        }
        s += r;
    }
    (1.0 + 2.0 * s).clamp(1.0, 16.0)
}

pub(super) fn empirical_vif(res_by_t: &[(usize, f64)]) -> f64 {
    if res_by_t.len() < 12 {
        return 1.0;
    }
    let mut num = 0.0;
    let mut den = 0.0;
    let mut pairs = 0usize;
    for i in 0..res_by_t.len() - 1 {
        if res_by_t[i + 1].0 == res_by_t[i].0 + 1 {
            num += res_by_t[i].1 * res_by_t[i + 1].1;
            den += 0.5 * (res_by_t[i].1 * res_by_t[i].1 + res_by_t[i + 1].1 * res_by_t[i + 1].1);
            pairs += 1;
        }
    }
    if pairs < 10 || (den.is_nan() || den <= 1e-12) {
        return 1.0;
    }
    let r1 = (num / den).clamp(0.0, 0.85);
    ((1.0 + r1) / (1.0 - r1)).clamp(1.0, 16.0)
}

pub(super) fn associate_per_transect(
    peaks: &[Peak],
    sign: i8,
    n: [f64; 2],
    o: [f64; 2],
    d: f64,
    gate: f64,
    n_samples: usize,
) -> Vec<Peak> {
    let mut best: Vec<Option<(f64, Peak)>> = vec![None; n_samples];
    for &pk in peaks {
        if pk.sign != sign {
            continue;
        }
        let r = ((pk.p[0] - o[0]) * n[0] + (pk.p[1] - o[1]) * n[1] - d).abs();
        if r > gate {
            continue;
        }
        let sc = pk.contrast * pk.align.max(0.2) / (1.0 + (r / 0.6).powi(2));
        if best[pk.transect].is_none_or(|(bs, _)| sc > bs) {
            best[pk.transect] = Some((sc, pk));
        }
    }
    best.into_iter().filter_map(|x| x.map(|(_, pk)| pk)).collect()
}
