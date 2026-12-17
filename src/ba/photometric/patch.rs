//! Normalized patch sampling and inverse-compositional Lucas-Kanade updates.

pub struct TemplateGradients<'a> {
    pub tmpl: &'a [f64; PATCH_N],
    pub gx: &'a [f64; PATCH_N],
    pub gy: &'a [f64; PATCH_N],
    pub inv_h: [f64; 3],
    pub w: &'a [f64; PATCH_N],
}

pub struct AlignmentLimits {
    pub max_shift: f64,
    pub min_zncc0: f64,
    pub min_zncc_final: f64,
    pub iters: usize,
    pub check_peak: bool,
}

pub(super) type PatchTemplate = ([f64; PATCH_N], [f64; PATCH_N], [f64; PATCH_N], [f64; 3]);

const PATCH_R: isize = 3;
pub(super) const PATCH_N: usize = 49;

pub(super) fn patch_weights() -> [f64; PATCH_N] {
    let mut w = [0.0; PATCH_N];
    let mut sum = 0.0;
    let mut k = 0usize;
    for dy in -PATCH_R..=PATCH_R {
        for dx in -PATCH_R..=PATCH_R {
            let v = (-((dx * dx + dy * dy) as f64) / (2.0 * 2.0 * 2.0)).exp();
            w[k] = v;
            sum += v;
            k += 1;
        }
    }
    for v in &mut w {
        *v /= sum;
    }
    w
}

pub(super) fn project_template_grads(
    tmpl: &[f64; PATCH_N],
    gx_in: &[f64; PATCH_N],
    gy_in: &[f64; PATCH_N],
    w: &[f64; PATCH_N],
) -> Option<([f64; PATCH_N], [f64; PATCH_N], [f64; 3])> {
    let (mut mgx, mut mgy, mut tgx, mut tgy) = (0.0, 0.0, 0.0, 0.0);
    for k in 0..PATCH_N {
        mgx += w[k] * gx_in[k];
        mgy += w[k] * gy_in[k];
        tgx += w[k] * gx_in[k] * tmpl[k];
        tgy += w[k] * gy_in[k] * tmpl[k];
    }
    let mut gx = [0.0; PATCH_N];
    let mut gy = [0.0; PATCH_N];
    let (mut h00, mut h01, mut h11) = (0.0, 0.0, 0.0);
    for k in 0..PATCH_N {
        let vx = gx_in[k] - mgx - tgx * tmpl[k];
        let vy = gy_in[k] - mgy - tgy * tmpl[k];
        gx[k] = vx;
        gy[k] = vy;
        h00 += w[k] * vx * vx;
        h01 += w[k] * vx * vy;
        h11 += w[k] * vy * vy;
    }
    let det = h00 * h11 - h01 * h01;
    let tr = h00 + h11;
    if det <= 1e-5 || !det.is_finite() || tr * tr > 18.0 * det {
        return None;
    }
    Some((gx, gy, [h11 / det, -h01 / det, h00 / det]))
}

pub(super) fn extract_patch_template_stride(
    g: &crate::features::Gray,
    u: [f64; 2],
    stride: f64,
    w: &[f64; PATCH_N],
) -> Option<PatchTemplate> {
    if g.w.checked_mul(g.h) != Some(g.v.len())
        || !stride.is_finite()
        || stride <= 0.
        || !u.iter().all(|x| x.is_finite())
    {
        return None;
    }
    let margin = PATCH_R as f64 * stride + 2.0;
    if u[0] < margin || u[1] < margin || u[0] > g.w as f64 - 1.0 - margin || u[1] > g.h as f64 - 1.0 - margin
    {
        return None;
    }
    let mut vals = [0.0; PATCH_N];
    let mut raw_gx = [0.0; PATCH_N];
    let mut raw_gy = [0.0; PATCH_N];
    let mut mu = 0.0;
    let mut k = 0usize;
    for dy in -PATCH_R..=PATCH_R {
        for dx in -PATCH_R..=PATCH_R {
            let (v, gx, gy) =
                g.sample_bicubic_with_grad(u[0] + dx as f64 * stride, u[1] + dy as f64 * stride);
            vals[k] = v;
            raw_gx[k] = gx;
            raw_gy[k] = gy;
            mu += w[k] * v;
            k += 1;
        }
    }
    let mut var = 0.0;
    for k in 0..PATCH_N {
        let d = vals[k] - mu;
        vals[k] = d;
        var += w[k] * d * d;
    }
    let std = var.sqrt();
    if std < 0.012 || !std.is_finite() {
        return None;
    }
    let inv_s = 1.0 / std;
    let mut tmpl = [0.0; PATCH_N];
    for k in 0..PATCH_N {
        tmpl[k] = vals[k] * inv_s;
        raw_gx[k] *= inv_s;
        raw_gy[k] *= inv_s;
    }
    let (mut mgx, mut mgy, mut tgx, mut tgy) = (0.0, 0.0, 0.0, 0.0);
    for k in 0..PATCH_N {
        mgx += w[k] * raw_gx[k];
        mgy += w[k] * raw_gy[k];
        tgx += w[k] * raw_gx[k] * tmpl[k];
        tgy += w[k] * raw_gy[k] * tmpl[k];
    }
    let mut gx = [0.0; PATCH_N];
    let mut gy = [0.0; PATCH_N];
    let (mut h00, mut h01, mut h11) = (0.0, 0.0, 0.0);
    for k in 0..PATCH_N {
        let vx = raw_gx[k] - mgx - tgx * tmpl[k];
        let vy = raw_gy[k] - mgy - tgy * tmpl[k];
        gx[k] = vx;
        gy[k] = vy;
        h00 += w[k] * vx * vx;
        h01 += w[k] * vx * vy;
        h11 += w[k] * vy * vy;
    }
    let det = h00 * h11 - h01 * h01;
    let tr = h00 + h11;
    let aniso = if stride <= 1.1 { 16.0 } else { 22.0 };
    if det <= 1e-5 || !det.is_finite() || tr * tr > aniso * det {
        return None;
    }
    Some((tmpl, gx, gy, [h11 / det, -h01 / det, h00 / det]))
}

#[cfg(target_arch = "x86_64")]
mod avx;

pub(super) fn sample_warped_patch_norm(
    g: &crate::features::Gray,
    u: [f64; 2],
    a: [f64; 4],
    stride: f64,
    w: &[f64; PATCH_N],
) -> Option<[f64; PATCH_N]> {
    let rx = PATCH_R as f64 * stride * (a[0].abs() + a[1].abs()) + 2.0;
    let ry = PATCH_R as f64 * stride * (a[2].abs() + a[3].abs()) + 2.0;
    // Positive comparisons reject NaN, infinity and a non-finite warped footprint.
    if !(stride > 0.
        && u[0] >= rx
        && u[1] >= ry
        && u[0] <= g.w as f64 - 1.0 - rx
        && u[1] <= g.h as f64 - 1.0 - ry
        && g.w.checked_mul(g.h) == Some(g.v.len()))
    {
        return None;
    }
    let scalar = || {
        let mut s = [0.; PATCH_N];
        let mut k = 0;
        for dy in -PATCH_R..=PATCH_R {
            let dfy = dy as f64 * stride;
            for dx in -PATCH_R..=PATCH_R {
                let dfx = dx as f64 * stride;
                s[k] = g.sample_bicubic(u[0] + a[0] * dfx + a[1] * dfy, u[1] + a[2] * dfx + a[3] * dfy);
                k += 1;
            }
        }
        s
    };
    #[cfg(target_arch = "x86_64")]
    let mut s = if is_x86_feature_detected!("avx2") && g.v.len() <= i32::MAX as usize {
        // SAFETY: AVX2 detected. The dense image fits signed lanes, and the
        // entire warp has two pixels of margin for the four-tap bicubic reads.
        unsafe { avx::sample(g, u, a, stride) }
    } else {
        scalar()
    };
    #[cfg(not(target_arch = "x86_64"))]
    let mut s = scalar();
    let mut mu = 0.;
    for k in 0..PATCH_N {
        mu += w[k] * s[k];
    }
    let mut var = 0.0;
    for k in 0..PATCH_N {
        let d = s[k] - mu;
        s[k] = d;
        var += w[k] * d * d;
    }
    let std = var.sqrt();
    if std < 0.010 || !std.is_finite() {
        return None;
    }
    let inv_s = 1.0 / std;
    for v in &mut s {
        *v *= inv_s;
    }
    Some(s)
}

pub fn align_patch(
    g: &crate::features::Gray,
    u_anchor: [f64; 2],
    u_init: [f64; 2],
    a: [f64; 4],
    stride: f64,
    TemplateGradients { tmpl, gx, gy, inv_h, w }: TemplateGradients<'_>,
    AlignmentLimits { max_shift, min_zncc0, min_zncc_final, iters, check_peak }: AlignmentLimits,
) -> Option<([f64; 2], [f64; PATCH_N], f64)> {
    let mut cur_s = sample_warped_patch_norm(g, u_init, a, stride, w)?;
    let mut cur_z = 0.0;
    for k in 0..PATCH_N {
        cur_z += w[k] * tmpl[k] * cur_s[k];
    }
    if cur_z < min_zncc0 {
        return None;
    }
    let z0 = cur_z;
    let mut u = u_init;
    for _ in 0..iters {
        let (mut bx, mut by) = (0.0, 0.0);
        for k in 0..PATCH_N {
            let r = cur_s[k] - tmpl[k];
            bx += w[k] * gx[k] * r;
            by += w[k] * gy[k] * r;
        }
        let dpr0 = inv_h[0] * bx + inv_h[1] * by;
        let dpr1 = inv_h[1] * bx + inv_h[2] * by;
        let mut du0 = a[0] * dpr0 + a[1] * dpr1;
        let mut du1 = a[2] * dpr0 + a[3] * dpr1;
        let step = du0.hypot(du1);
        if !step.is_finite() || step < 5e-4 {
            break;
        }
        if step > 0.5 * stride {
            let sc = 0.5 * stride / step;
            du0 *= sc;
            du1 *= sc;
        }
        let mut improved = false;
        for alpha in [1.0, 0.5, 0.25] {
            let cand = [u[0] - alpha * du0, u[1] - alpha * du1];
            if (cand[0] - u_anchor[0]).hypot(cand[1] - u_anchor[1]) > max_shift {
                continue;
            }
            if let Some(ns) = sample_warped_patch_norm(g, cand, a, stride, w) {
                let mut nz = 0.0;
                for k in 0..PATCH_N {
                    nz += w[k] * tmpl[k] * ns[k];
                }
                if nz > cur_z + 1e-7 {
                    u = cand;
                    cur_s = ns;
                    cur_z = nz;
                    improved = true;
                    break;
                }
            }
        }
        if !improved {
            break;
        }
    }
    if cur_z < min_zncc_final || cur_z < z0 - 1e-6 {
        return None;
    }
    if check_peak {
        let probe = 1.5 * stride;
        let mut max_nbr = f64::NEG_INFINITY;
        for off in [[probe, 0.0], [-probe, 0.0], [0.0, probe], [0.0, -probe]] {
            let ns = sample_warped_patch_norm(g, [u[0] + off[0], u[1] + off[1]], a, stride, w)?;
            let mut nz = 0.0;
            for k in 0..PATCH_N {
                nz += w[k] * tmpl[k] * ns[k];
            }
            if nz > max_nbr {
                max_nbr = nz;
            }
        }
        if cur_z - max_nbr < 0.022 {
            return None;
        }
    }
    Some((u, cur_s, cur_z))
}

/// Compatibility entry point for existing callers. New code should use [align_patch].
#[expect(clippy::too_many_arguments, reason = "Keep the public positional API source-compatible")]
pub fn align_patch_iclk(
    g: &crate::features::Gray,
    u_anchor: [f64; 2],
    u_init: [f64; 2],
    a: [f64; 4],
    stride: f64,
    tmpl: &[f64; PATCH_N],
    gx: &[f64; PATCH_N],
    gy: &[f64; PATCH_N],
    inv_h: [f64; 3],
    w: &[f64; PATCH_N],
    max_shift: f64,
    min_zncc0: f64,
    min_zncc_final: f64,
    iters: usize,
    check_peak: bool,
) -> Option<([f64; 2], [f64; PATCH_N], f64)> {
    align_patch(
        g,
        u_anchor,
        u_init,
        a,
        stride,
        TemplateGradients { tmpl, gx, gy, inv_h, w },
        AlignmentLimits { max_shift, min_zncc0, min_zncc_final, iters, check_peak },
    )
}

#[test]
fn rejects_invalid_warped_patch_storage_and_geometry() {
    use crate::features::Gray;
    let weights = patch_weights();
    let mut g = Gray { w: 17, h: 17, v: vec![0.; 17 * 17 - 1] };
    let sample =
        |image: &Gray, u, stride| sample_warped_patch_norm(image, u, [1., 0., 0., 1.], stride, &weights);
    assert!(sample(&g, [8.; 2], 1.).is_none());
    g.v.push(0.);
    for bad in [0., -1., f64::INFINITY, f64::NAN, f64::MAX] {
        assert!(sample(&g, [8.; 2], bad).is_none());
        assert!(sample(&g, [bad; 2], 1.).is_none());
    }
    g.w = usize::MAX;
    assert!(sample(&g, [8.; 2], 1.).is_none());
}
