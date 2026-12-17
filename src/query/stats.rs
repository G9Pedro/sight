//! Cloud bounds, principal axes and sample spacing.

use super::kdtree::KdTree;
use super::{percentile, r4, r6, CloudContext};
use crate::geom::{cross, dot, norm, sub, unit};
use crate::json::{json, Value};
use crate::linalg::sym_eig;
use crate::scheduler::prelude::*;

pub(super) fn compute_stats(ctx: &CloudContext) -> Value {
    let n = ctx.points.len();
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut sum = [0.0f64; 3];
    let mut n_normals = 0usize;
    let mut n_colored = 0usize;
    for p in &ctx.points {
        for k in 0..3 {
            let v = p.xyz[k] as f64;
            bmin[k] = bmin[k].min(v);
            bmax[k] = bmax[k].max(v);
            sum[k] += v;
        }
        let nl = (p.normal[0] as f64).hypot(p.normal[1] as f64).hypot(p.normal[2] as f64);
        if nl > 1e-4 && nl.is_finite() {
            n_normals += 1;
        }
        if p.rgb != [0, 0, 0] && p.rgb != [255, 255, 255] {
            n_colored += 1;
        }
    }
    let centroid = [sum[0] / n as f64, sum[1] / n as f64, sum[2] / n as f64];
    let aabb_size = sub(&bmax, &bmin);
    let diag = norm(&aabb_size);

    // PCA covariance for Oriented Bounding Box (OBB)
    let stride = (n / 25_000).max(1);
    let mut cov = vec![vec![0.0; 3]; 3];
    let mut cnt = 0.0_f64;
    for p in ctx.points.iter().step_by(stride) {
        let d = [p.xyz[0] as f64 - centroid[0], p.xyz[1] as f64 - centroid[1], p.xyz[2] as f64 - centroid[2]];
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
        cnt += 1.0;
    }
    for value in cov.iter_mut().flatten() {
        *value /= cnt.max(1.0);
    }
    let (_vals, vecs) = sym_eig(&cov);
    // Order principal axes largest to smallest variance
    let ax = [
        unit(&[vecs[2][0], vecs[2][1], vecs[2][2]]),
        unit(&[vecs[1][0], vecs[1][1], vecs[1][2]]),
        unit(&[vecs[0][0], vecs[0][1], vecs[0][2]]),
    ];
    let mut obb_min = [f64::INFINITY; 3];
    let mut obb_max = [f64::NEG_INFINITY; 3];
    let mut elev: Vec<f64> = Vec::with_capacity(n);
    for p in &ctx.points {
        let v = [p.xyz[0] as f64, p.xyz[1] as f64, p.xyz[2] as f64];
        let d = sub(&v, &centroid);
        for k in 0..3 {
            let proj = dot(&d, &ax[k]);
            obb_min[k] = obb_min[k].min(proj);
            obb_max[k] = obb_max[k].max(proj);
        }
        elev.push(dot(&v, &ctx.up));
    }
    let obb_size = [obb_max[0] - obb_min[0], obb_max[1] - obb_min[1], obb_max[2] - obb_min[2]];
    let obb_vol = obb_size[0] * obb_size[1] * obb_size[2];

    let e_min = percentile(&mut elev, 0.0);
    let e_p01 = percentile(&mut elev, 0.01);
    let e_p10 = percentile(&mut elev, 0.10);
    let e_p50 = percentile(&mut elev, 0.50);
    let e_p90 = percentile(&mut elev, 0.90);
    let e_p99 = percentile(&mut elev, 0.99);
    let e_max = percentile(&mut elev, 1.0);

    // Upright frame bounding box (width, depth, height along up)
    let (u_right, u_fwd) = {
        let ref_v = if ctx.up[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let r = unit(&cross(&ctx.up, &ref_v));
        let f = unit(&cross(&ctx.up, &r));
        (r, f)
    };
    let mut u_min = [f64::INFINITY; 2];
    let mut u_max = [f64::NEG_INFINITY; 2];
    for p in &ctx.points {
        let v = [p.xyz[0] as f64, p.xyz[1] as f64, p.xyz[2] as f64];
        let x = dot(&v, &u_right);
        let y = dot(&v, &u_fwd);
        u_min[0] = u_min[0].min(x);
        u_max[0] = u_max[0].max(x);
        u_min[1] = u_min[1].min(y);
        u_max[1] = u_max[1].max(y);
    }
    let upright_w = u_max[0] - u_min[0];
    let upright_d = u_max[1] - u_min[1];
    let upright_h = e_max - e_min;

    // Sampled nearest-neighbor spacing (surface resolution)
    let sample_cap = n.min(20_000);
    let s_step = (n / sample_cap).max(1);
    let sample_pts: Vec<[f32; 3]> = ctx.points.iter().step_by(s_step).map(|p| p.xyz).collect();
    let tree = KdTree::build(&sample_pts);
    let probe_step = (sample_pts.len() / 2000).max(1);
    let mut nn_dists: Vec<f64> = (0..sample_pts.len())
        .step_by(probe_step)
        .collect::<Vec<_>>()
        .into_par_iter()
        .filter_map(|i| {
            let (_, d2) = tree.nearest_sq(sample_pts[i], Some(i as u32));
            d2.is_finite().then(|| (d2 as f64).sqrt())
        })
        .collect();
    // Adjust spacing if subsampled
    let spacing_scale = (s_step as f64).sqrt();
    let median_spacing =
        if nn_dists.is_empty() { 0.0 } else { percentile(&mut nn_dists, 0.5) / spacing_scale };
    let p90_spacing = if nn_dists.is_empty() { 0.0 } else { percentile(&mut nn_dists, 0.9) / spacing_scale };
    let approx_surface_density =
        if median_spacing > 1e-9 { 1.0 / (median_spacing * median_spacing) } else { 0.0 };

    json!({
        "ok": true,
        "query": "stats",
        "path": ctx.ply_path.to_string_lossy(),
        "frame": ctx.frame,
        "units": ctx.units,
        "points": n,
        "normalCoverage": r4(n_normals as f64 / n as f64),
        "colorCoverage": r4(n_colored as f64 / n as f64),
        "aabb": {
            "min": bmin.map(r6),
            "max": bmax.map(r6),
            "size": aabb_size.map(r6),
            "centroid": centroid.map(r6),
            "diagonal": r6(diag),
        },
        "obb": {
            "size": obb_size.map(r6),
            "volume": r6(obb_vol),
            "axes": [ax[0].map(r6), ax[1].map(r6), ax[2].map(r6)],
        },
        "upright": {
            "up": ctx.up.map(r6),
            "width": r6(upright_w),
            "depth": r6(upright_d),
            "height": r6(upright_h),
            "footprintArea": r6(upright_w * upright_d),
            "elevation": {
                "min": r6(e_min),
                "p01": r6(e_p01),
                "p10": r6(e_p10),
                "p50": r6(e_p50),
                "p90": r6(e_p90),
                "p99": r6(e_p99),
                "max": r6(e_max),
            }
        },
        "resolution": {
            "medianPointSpacing": r6(median_spacing),
            "p90PointSpacing": r6(p90_spacing),
            "approxSurfaceDensityPerUnit2": r4(approx_surface_density),
        }
    })
}
