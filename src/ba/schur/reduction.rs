//! Dense or sparse Schur elimination and back-substitution into point updates.
use super::{CompactLayout, LinearizedSystem, BA_CHUNKS, LENS_FULL};
use crate::ba::{damped_inv_sym3, BaProblem};
use crate::geom::{mul3, rodrigues};
use crate::linalg::{
    chol_solve, chol_solve_lower, cholesky_lower_inplace, cholesky_ridged, Mat, SparseBlockSym,
};
use crate::scheduler::prelude::*;

pub(super) const DENSE_LIMIT: usize = 640;
pub(super) type DensePart = (Vec<f64>, Vec<f64>);

pub(super) fn dense_part(
    pts: &[super::PointLin],
    nf: usize,
    lambda: f64,
    (mut s, mut b): DensePart,
) -> DensePart {
    s.clear();
    s.resize(nf * nf, 0.0);
    b.clear();
    b.resize(nf, 0.0);
    for pt in pts {
        if pt.cols.is_empty() {
            continue;
        }
        let Some(vi) = damped_inv_sym3(&pt.v, lambda) else { continue };
        // Consecutive columns map to a contiguous lower-triangle row.
        // Keep the original i,j orientation even for unsorted tracks.
        let mut run = 0;
        vi.eliminate(pt.couplings(), pt.g, Some(&mut b), |i, row| {
            let gi = row.column;
            if i > 0 && pt.cols[i - 1] + 1 != gi {
                run = i;
            }
            for (&gj, w) in pt.cols[..run].iter().zip(&pt.w) {
                let idx = gi.max(gj) * nf + gi.min(gj);
                s[idx] -= row.contribution(*w);
            }
            let contiguous = &mut s[gi * nf + pt.cols[run]..=gi * nf + gi];
            for (out, w) in contiguous.iter_mut().zip(&pt.w[run..=i]) {
                *out -= row.contribution(*w);
            }
        });
    }
    (s, b)
}

pub(super) fn build_dense_schur(
    p: &BaProblem,
    lay: &CompactLayout,
    lin: &mut LinearizedSystem,
    lambda: f64,
) -> DensePart {
    let nf = lay.n_free;
    if lin.parts.is_empty() || lin.damping != lambda {
        // A retry changes the inverse point blocks. Release stale matrices
        // before rebuilding to keep peak memory bounded.
        lin.parts.clear();
        let chunk = lin.points.len().div_ceil(BA_CHUNKS).max(1);
        lin.parts =
            lin.points.par_chunks(chunk).map(|pts| dense_part(pts, nf, lambda, Default::default())).collect();
        lin.damping = lambda;
    }

    let mut s = vec![0.0; nf * nf];
    let mut b = lin.g_c.clone();

    for ci in 0..p.cameras.len() {
        let cc = &lay.cam_col[ci];
        let lc = &lay.lens_col[p.cameras[ci].lens];
        for a in 0..6 {
            let ga = cc[a];
            if ga == usize::MAX {
                continue;
            }
            for (bb, &camera_column) in cc[..=a].iter().enumerate() {
                let gb = camera_column;
                if gb != usize::MAX {
                    let (r, c) = if ga >= gb { (ga, gb) } else { (gb, ga) };
                    s[r * nf + c] += lin.u_cc[ci][a * 6 + bb];
                }
            }
            for (bb, &lens_column) in lc.iter().enumerate() {
                let gb = lens_column;
                if gb != usize::MAX {
                    let (r, c) = if ga >= gb { (ga, gb) } else { (gb, ga) };
                    s[r * nf + c] += lin.u_cl[ci][a * LENS_FULL + bb];
                }
            }
        }
    }
    for li in 0..p.lenses.len() {
        let lc = &lay.lens_col[li];
        for a in 0..LENS_FULL {
            let ga = lc[a];
            if ga == usize::MAX {
                continue;
            }
            for (bb, &lens_column) in lc[..=a].iter().enumerate() {
                let gb = lens_column;
                if gb != usize::MAX {
                    let (r, c) = if ga >= gb { (ga, gb) } else { (gb, ga) };
                    s[r * nf + c] += lin.u_ll[li][a * LENS_FULL + bb];
                }
            }
        }
    }

    for (ps, pb) in &lin.parts {
        for i in 0..nf {
            b[i] += pb[i];
            let base = i * nf;
            for (dst, src) in s[base..=base + i].iter_mut().zip(&ps[base..=base + i]) {
                *dst += src;
            }
        }
    }

    for i in 0..nf {
        let d = lin.diag_c[i].max(1e-12);
        s[i * nf + i] += lambda * d + 1e-12;
        for j in 0..i {
            s[j * nf + i] = s[i * nf + j];
        }
    }
    (s, b)
}

fn solve_sparse_schur_pcg(
    p: &BaProblem,
    lay: &CompactLayout,
    lin: &LinearizedSystem,
    lambda: f64,
) -> Option<Vec<f64>> {
    let nf = lay.n_free;
    let mut sp = SparseBlockSym::new(&lay.block_dims);
    let mut b = lin.g_c.clone();

    for ci in 0..p.cameras.len() {
        let cc = &lay.cam_col[ci];
        let lc = &lay.lens_col[p.cameras[ci].lens];
        let mut bi_opt = None;
        for &camera_column in cc {
            if camera_column != usize::MAX {
                bi_opt = Some(lay.block_of_col[camera_column]);
                break;
            }
        }
        if let Some(bi) = bi_opt {
            let di = lay.block_dims[bi];
            let mut blk = vec![0.0; di * di];
            for a in 0..6 {
                let ga = cc[a];
                if ga == usize::MAX {
                    continue;
                }
                let ra = lay.col_in_block[ga];
                for (bb, &camera_column) in cc.iter().enumerate() {
                    let gb = camera_column;
                    if gb != usize::MAX {
                        blk[ra * di + lay.col_in_block[gb]] += lin.u_cc[ci][a * 6 + bb];
                    }
                }
            }
            sp.add_block(bi, bi, &blk);

            let mut bl_opt = None;
            for &lens_column in lc {
                if lens_column != usize::MAX {
                    bl_opt = Some(lay.block_of_col[lens_column]);
                    break;
                }
            }
            if let Some(bl) = bl_opt {
                let dl = lay.block_dims[bl];
                let mut blk_cl = vec![0.0; di * dl];
                for (a, &camera_column) in cc.iter().enumerate() {
                    let ga = camera_column;
                    if ga == usize::MAX {
                        continue;
                    }
                    let ra = lay.col_in_block[ga];
                    for (bb, &lens_column) in lc.iter().enumerate() {
                        let gb = lens_column;
                        if gb != usize::MAX {
                            blk_cl[ra * dl + lay.col_in_block[gb]] += lin.u_cl[ci][a * LENS_FULL + bb];
                        }
                    }
                }
                sp.add_block(bi, bl, &blk_cl);
            }
        }
    }
    for li in 0..p.lenses.len() {
        let lc = &lay.lens_col[li];
        let mut bl_opt = None;
        for &lens_column in lc {
            if lens_column != usize::MAX {
                bl_opt = Some(lay.block_of_col[lens_column]);
                break;
            }
        }
        if let Some(bl) = bl_opt {
            let dl = lay.block_dims[bl];
            let mut blk = vec![0.0; dl * dl];
            for a in 0..LENS_FULL {
                let ga = lc[a];
                if ga == usize::MAX {
                    continue;
                }
                let ra = lay.col_in_block[ga];
                for (bb, &lens_column) in lc.iter().enumerate() {
                    let gb = lens_column;
                    if gb != usize::MAX {
                        blk[ra * dl + lay.col_in_block[gb]] += lin.u_ll[li][a * LENS_FULL + bb];
                    }
                }
            }
            sp.add_block(bl, bl, &blk);
        }
    }

    for pt in &lin.points {
        if pt.cols.is_empty() {
            continue;
        }
        let Some(vi) = damped_inv_sym3(&pt.v, lambda) else { continue };
        vi.eliminate(pt.couplings(), pt.g, Some(&mut b), |_, row| {
            let gi = row.column;
            let bi = lay.block_of_col[gi];
            let ri = lay.col_in_block[gi];
            let di = lay.block_dims[bi];
            for (gj, other) in pt.couplings() {
                let bj = lay.block_of_col[gj];
                if bi > bj {
                    continue;
                }
                let cj = lay.col_in_block[gj];
                let dj = lay.block_dims[bj];
                let v_sub = row.contribution(other);
                let entry = sp.blocks.entry((bi, bj)).or_insert_with(|| vec![0.0; di * dj]);
                entry[ri * dj + cj] -= v_sub;
            }
        });
    }

    for i in 0..nf {
        let bi = lay.block_of_col[i];
        let ri = lay.col_in_block[i];
        let di = lay.block_dims[bi];
        let d = lin.diag_c[i].max(1e-12);
        let entry = sp.blocks.entry((bi, bi)).or_insert_with(|| vec![0.0; di * di]);
        entry[ri * di + ri] += lambda * d + 1e-12;
    }

    let neg_b: Vec<f64> = b.iter().map(|v| -v).collect();
    sp.pcg_solve(&neg_b, 350, 1e-8)
}

pub(super) fn solve_step(
    p: &BaProblem,
    lay: &CompactLayout,
    lin: &mut LinearizedSystem,
    lambda: f64,
) -> Option<Vec<f64>> {
    let nf = lay.n_free;
    if nf == 0 {
        return Some(vec![]);
    }
    if nf > DENSE_LIMIT {
        return solve_sparse_schur_pcg(p, lay, lin, lambda);
    }
    let (mut s, b) = build_dense_schur(p, lay, lin, lambda);
    let neg_b: Vec<f64> = b.iter().map(|v| -v).collect();
    if cholesky_lower_inplace(nf, &mut s) {
        let dc = chol_solve_lower(nf, &s, &neg_b);
        return dc.iter().all(|v| v.is_finite()).then_some(dc);
    }
    let (s2, _) = build_dense_schur(p, lay, lin, lambda);
    let (l, _) = cholesky_ridged(&Mat { n: nf, a: s2 })?;
    let dc = chol_solve(&l, &neg_b);
    dc.iter().all(|v| v.is_finite()).then_some(dc)
}

pub(super) fn apply_compact_step(
    p: &BaProblem,
    lay: &CompactLayout,
    lin: &LinearizedSystem,
    dc: &[f64],
    lambda: f64,
) -> (BaProblem, f64) {
    let mut q = p.clone();
    for (ci, c) in q.cameras.iter_mut().enumerate() {
        if c.fixed {
            continue;
        }
        let cc = &lay.cam_col[ci];
        let w = [
            if cc[0] != usize::MAX { dc[cc[0]] } else { 0.0 },
            if cc[1] != usize::MAX { dc[cc[1]] } else { 0.0 },
            if cc[2] != usize::MAX { dc[cc[2]] } else { 0.0 },
        ];
        c.r = mul3(&rodrigues(&w), &c.r);
        for k in 0..3 {
            if cc[3 + k] != usize::MAX {
                c.t[k] += dc[cc[3 + k]];
            }
        }
    }
    for (li, lens) in q.lenses.iter_mut().enumerate() {
        let lc = &lay.lens_col[li];
        if let Some(physical) = lens.physical {
            let delta = std::array::from_fn(|k| if lc[k] != usize::MAX { dc[lc[k]] } else { 0.0 });
            lens.p = physical.step(&lens.p, &lens.free, &delta);
            if lc[7] != usize::MAX {
                let lim = crate::ba::physical_lens::ASPECT_LIMIT;
                lens.aspect = (lens.aspect + dc[lc[7]]).clamp(1.0 - lim, 1.0 + lim);
            }
            continue;
        }
        for k in 0..7 {
            if lc[k] != usize::MAX {
                lens.p[k] += dc[lc[k]];
            }
        }
        if lc[7] != usize::MAX {
            lens.aspect = (lens.aspect + dc[lc[7]]).clamp(0.5, 2.0);
        }
        if lens.p[0].is_nan() || lens.p[0] <= 1.0 {
            lens.p[0] = p.lenses[li].p[0];
        }
    }

    let mut pred_c = 0.0;
    for (i, &increment) in dc[..lay.n_free].iter().enumerate() {
        let d = lin.diag_c[i].max(1e-12);
        pred_c += increment * ((lambda * d + 1e-12) * increment - lin.g_c[i]);
    }

    let pt_out: Vec<(Option<[f64; 3]>, f64)> = lin
        .points
        .par_iter_min(1024)
        .map(|pt| {
            let Some(vi) = damped_inv_sym3(&pt.v, lambda) else {
                return (None, 0.0);
            };
            let dp = vi.recover(pt.g.map(|value| -value), pt.couplings(), dc);
            if !dp.iter().all(|v| v.is_finite()) {
                return (None, 0.0);
            }
            let scale = (pt.v[0] + pt.v[3] + pt.v[5]).abs().max(1e-12);
            let d0 = lambda * pt.v[0].max(1e-9) + 1e-11 * scale;
            let d1 = lambda * pt.v[3].max(1e-9) + 1e-11 * scale;
            let d2 = lambda * pt.v[5].max(1e-9) + 1e-11 * scale;
            let pred_p = dp[0] * (d0 * dp[0] - pt.g[0])
                + dp[1] * (d1 * dp[1] - pt.g[1])
                + dp[2] * (d2 * dp[2] - pt.g[2]);
            (Some(dp), pred_p)
        })
        .collect();

    let mut pred = pred_c;
    for (pt, (dp, pp)) in q.points.iter_mut().zip(pt_out) {
        if let Some(d) = dp {
            pt[0] += d[0];
            pt[1] += d[1];
            pt[2] += d[2];
            pred += pp;
        }
    }
    (q, pred)
}
