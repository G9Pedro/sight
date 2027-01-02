//! Compact parameter layout and point-parallel assembly of the normal equations.
struct LinearizationInput<'a> {
    p: &'a BaProblem,
    lay: &'a CompactLayout,
    csr: &'a PointCsr,
    loss: RobustLoss,
    weights: Option<&'a [f64]>,
    lambda: f64,
}

mod covariance;
mod lens_covariance;
mod optimizer;
mod pose_covariance;
mod pose_datum;
mod pose_spread;
mod reduction;
pub(crate) use pose_covariance::pose_uncertainty;

use super::projection::linearize_obs;
use super::{BaProblem, PointCsr, RobustLoss};
use crate::geom::{Pixel, WorldPoint};
pub use covariance::{covariances, Covariances};
pub use lens_covariance::{lens_covariance, LensCovariance};
pub(crate) use lens_covariance::{posterior_sigma, MAX_UNKNOWNS};
pub use optimizer::{fix_gauge, obs_errors, solve, solve_robust, solve_robust_weighted};

const LENS_FULL: usize = 8;

const BA_CHUNKS: usize = 32;

struct CompactLayout {
    n_free: usize,
    cam_col: Vec<[usize; 6]>,
    lens_col: Vec<[usize; LENS_FULL]>,
    block_of_col: Vec<usize>,
    block_dims: Vec<usize>,
    col_in_block: Vec<usize>,
}

fn compact_layout(p: &BaProblem) -> CompactLayout {
    let nc = p.cameras.len();
    let nl = p.lenses.len();
    let mut cam_col = vec![[usize::MAX; 6]; nc];
    let mut lens_col = vec![[usize::MAX; LENS_FULL]; nl];
    let mut block_dims = Vec::with_capacity(nc + nl);
    let mut block_of_col = Vec::new();
    let mut col_in_block = Vec::new();
    let mut cur = 0usize;
    for (ci, c) in p.cameras.iter().enumerate() {
        if c.fixed {
            continue;
        }
        let bi = block_dims.len();
        let mut d = 0usize;
        for (k, column) in cam_col[ci].iter_mut().enumerate() {
            let ok = k < 3 || !c.fixed_t[k - 3];
            if ok {
                *column = cur;
                block_of_col.push(bi);
                col_in_block.push(d);
                cur += 1;
                d += 1;
            }
        }
        if d > 0 {
            block_dims.push(d);
        }
    }
    for (li, l) in p.lenses.iter().enumerate() {
        let bi = block_dims.len();
        let mut d = 0usize;
        for (k, column) in lens_col[li].iter_mut().enumerate() {
            if l.is_free(k) {
                *column = cur;
                block_of_col.push(bi);
                col_in_block.push(d);
                cur += 1;
                d += 1;
            }
        }
        if d > 0 {
            block_dims.push(d);
        }
    }
    CompactLayout { n_free: cur, cam_col, lens_col, block_of_col, block_dims, col_in_block }
}

#[derive(Default)]
struct PointLin {
    v: [f64; 6],
    g: [f64; 3],
    cols: Vec<usize>,
    w: Vec<[f64; 3]>,
}

impl PointLin {
    #[inline]
    fn couplings(&self) -> impl Iterator<Item = (usize, [f64; 3])> + '_ {
        debug_assert_eq!(self.cols.len(), self.w.len());
        self.cols.iter().copied().zip(self.w.iter().copied())
    }
}

struct LinearizedSystem {
    damping: f64,
    parts: Vec<reduction::DensePart>,
    u_cc: Vec<[f64; 36]>,
    u_cl: Vec<[f64; 6 * LENS_FULL]>,
    u_ll: Vec<[f64; LENS_FULL * LENS_FULL]>,
    g_c: Vec<f64>,
    diag_c: Vec<f64>,
    points: Vec<PointLin>,
    valid_obs: usize,
    weighted_sq: f64,
}

struct ChunkOut {
    part: Option<reduction::DensePart>,
    u_cc: Vec<[f64; 36]>,
    u_cl: Vec<[f64; 6 * LENS_FULL]>,
    u_ll: Vec<[f64; LENS_FULL * LENS_FULL]>,
    g_c: Vec<f64>,
    valid_obs: usize,
    weighted_sq: f64,
}

// Hold a read guard only while assembling a lane. Between rounds the
// optimizer has exclusive access to replace the accepted problem.
fn with_linearizer<P, T>(
    problem: &std::sync::RwLock<P>,
    lay: &CompactLayout,
    csr: &PointCsr,
    loss: RobustLoss,
    weights: Option<&[f64]>,
    body: impl FnOnce(&mut dyn FnMut(f64, Vec<PointLin>, Vec<reduction::DensePart>) -> LinearizedSystem) -> T,
) -> T
where
    P: std::ops::Deref<Target = BaProblem> + Send + Sync,
{
    let read = || problem.read().unwrap_or_else(std::sync::PoisonError::into_inner);
    let np = read().points.len();
    let chunk = np.div_ceil(BA_CHUNKS).max(1);
    let count = np.div_ceil(chunk);
    let lanes = crate::scheduler::current_num_threads().min(count.max(1));
    type Lane = (usize, f64, Vec<PointLin>, Vec<reduction::DensePart>);
    let work = |(base, lambda, mut points, parts): Lane| {
        let guard = read();
        let p = &**guard;
        let chunks: Vec<_> = points
            .chunks_mut(chunk)
            .enumerate()
            .zip(parts)
            .map(|((i, pts), scratch)| {
                assemble_chunk(
                    LinearizationInput { p, lay, csr, loss, weights, lambda },
                    base + i * chunk,
                    pts,
                    scratch,
                )
            })
            .collect();
        (points, chunks)
    };
    crate::scheduler::with_team(lanes, work, |dispatch| {
        body(&mut |lambda, mut points, mut parts| {
            parts.resize_with(count, Default::default);
            points.resize_with(np, PointLin::default);
            let mut jobs = Vec::with_capacity(lanes);
            for i in (0..lanes).rev() {
                let base = (i * (count / lanes) + i.min(count % lanes)) * chunk;
                let part = if i == 0 { std::mem::take(&mut points) } else { points.split_off(base) };
                jobs.push((base, lambda, part, parts.split_off(base / chunk)));
            }
            jobs.reverse();
            let mut outputs = dispatch(jobs).into_iter();
            let (mut points, mut chunks) = outputs.next().unwrap_or_default();
            for (pts, parts) in outputs {
                points.extend(pts);
                chunks.extend(parts);
            }
            merge_chunks(&read(), lay, lambda, points, chunks)
        })
    })
}

fn assemble_chunk(
    LinearizationInput { p, lay, csr, loss, weights, lambda }: LinearizationInput<'_>,
    start: usize,
    points: &mut [PointLin],
    scratch: reduction::DensePart,
) -> ChunkOut {
    let nc = p.cameras.len();
    let nl = p.lenses.len();
    let nf = lay.n_free;
    let mut u_cc = vec![[0.0; 36]; nc];
    let mut u_cl = vec![[0.0; 6 * LENS_FULL]; nc];
    let mut u_ll = vec![[0.0; LENS_FULL * LENS_FULL]; nl];
    let mut g_c = vec![0.0; nf];
    let mut valid_obs = 0usize;
    let mut weighted_sq = 0.0;

    // The slot from an earlier point is valid only if this point has
    // already inserted the same column there. Keep first-seen order.
    let mut slots = vec![usize::MAX; nf];
    for (offset, point) in points.iter_mut().enumerate() {
        let pt_idx = start + offset;
        let s_off = csr.off[pt_idx];
        let e_off = csr.off[pt_idx + 1];
        let mut v = [0.0; 6];
        let mut g = [0.0; 3];
        let cols = &mut point.cols;
        let wloc = &mut point.w;
        cols.clear();
        wloc.clear();
        let capacity = (e_off - s_off) * 6 + LENS_FULL;
        cols.reserve(capacity);
        wloc.reserve(capacity);
        let x = &p.points[pt_idx];

        for &oi in &csr.obs[s_off..e_off] {
            let o = &p.obs[oi];
            let cam = &p.cameras[o.cam];
            let lens = &p.lenses[cam.lens];
            let Some(super::projection::ObservationJacobian {
                residual: res,
                weight: w_rob,
                pose: jc,
                lens: jl,
                point: jp,
            }) = linearize_obs(cam, lens, WorldPoint(*x), Pixel(o.px), loss)
            else {
                continue;
            };
            let ow = weights.and_then(|ws| ws.get(oi).copied()).unwrap_or(1.0);
            let w = ow * w_rob;
            valid_obs += 1;
            weighted_sq += w * (res[0] * res[0] + res[1] * res[1]);

            v[0] += w * (jp[0][0] * jp[0][0] + jp[1][0] * jp[1][0]);
            v[1] += w * (jp[0][0] * jp[0][1] + jp[1][0] * jp[1][1]);
            v[2] += w * (jp[0][0] * jp[0][2] + jp[1][0] * jp[1][2]);
            v[3] += w * (jp[0][1] * jp[0][1] + jp[1][1] * jp[1][1]);
            v[4] += w * (jp[0][1] * jp[0][2] + jp[1][1] * jp[1][2]);
            v[5] += w * (jp[0][2] * jp[0][2] + jp[1][2] * jp[1][2]);
            for a in 0..3 {
                g[a] += w * (jp[0][a] * res[0] + jp[1][a] * res[1]);
            }

            let cc = &lay.cam_col[o.cam];
            let lc = &lay.lens_col[cam.lens];
            let ucc = &mut u_cc[o.cam];
            let ucl = &mut u_cl[o.cam];
            let ull = &mut u_ll[cam.lens];

            for a in 0..6 {
                let ga = cc[a];
                if ga == usize::MAX {
                    continue;
                }
                let j0a = jc[0][a];
                let j1a = jc[1][a];
                g_c[ga] += w * (j0a * res[0] + j1a * res[1]);
                for b in a..6 {
                    if cc[b] != usize::MAX {
                        let val = w * (j0a * jc[0][b] + j1a * jc[1][b]);
                        ucc[a * 6 + b] += val;
                        if a != b {
                            ucc[b * 6 + a] += val;
                        }
                    }
                }
                for b in 0..LENS_FULL {
                    if lc[b] != usize::MAX {
                        ucl[a * LENS_FULL + b] += w * (j0a * jl[0][b] + j1a * jl[1][b]);
                    }
                }
                let wrow = [
                    w * (j0a * jp[0][0] + j1a * jp[1][0]),
                    w * (j0a * jp[0][1] + j1a * jp[1][1]),
                    w * (j0a * jp[0][2] + j1a * jp[1][2]),
                ];
                let pos = slots[ga];
                if cols.get(pos) == Some(&ga) {
                    wloc[pos][0] += wrow[0];
                    wloc[pos][1] += wrow[1];
                    wloc[pos][2] += wrow[2];
                } else {
                    slots[ga] = cols.len();
                    cols.push(ga);
                    wloc.push(wrow);
                }
            }

            for a in 0..LENS_FULL {
                let ga = lc[a];
                if ga == usize::MAX {
                    continue;
                }
                let j0a = jl[0][a];
                let j1a = jl[1][a];
                g_c[ga] += w * (j0a * res[0] + j1a * res[1]);
                for b in a..LENS_FULL {
                    if lc[b] != usize::MAX {
                        let val = w * (j0a * jl[0][b] + j1a * jl[1][b]);
                        ull[a * LENS_FULL + b] += val;
                        if a != b {
                            ull[b * LENS_FULL + a] += val;
                        }
                    }
                }
                let wrow = [
                    w * (j0a * jp[0][0] + j1a * jp[1][0]),
                    w * (j0a * jp[0][1] + j1a * jp[1][1]),
                    w * (j0a * jp[0][2] + j1a * jp[1][2]),
                ];
                let pos = slots[ga];
                if cols.get(pos) == Some(&ga) {
                    wloc[pos][0] += wrow[0];
                    wloc[pos][1] += wrow[1];
                    wloc[pos][2] += wrow[2];
                } else {
                    slots[ga] = cols.len();
                    cols.push(ga);
                    wloc.push(wrow);
                }
            }
        }
        point.v = v;
        point.g = g;
    }

    // Fuse the first dense elimination with assembly. Damping retries
    // still use the same fixed boundaries and point order.
    let part = (1..=reduction::DENSE_LIMIT)
        .contains(&nf)
        .then(|| reduction::dense_part(points, nf, lambda, scratch));
    ChunkOut { part, u_cc, u_cl, u_ll, g_c, valid_obs, weighted_sq }
}

fn merge_chunks(
    p: &BaProblem,
    lay: &CompactLayout,
    lambda: f64,
    points: Vec<PointLin>,
    chunks: Vec<ChunkOut>,
) -> LinearizedSystem {
    let nc = p.cameras.len();
    let nl = p.lenses.len();
    let nf = lay.n_free;
    let mut u_cc = vec![[0.0; 36]; nc];
    let mut u_cl = vec![[0.0; 6 * LENS_FULL]; nc];
    let mut u_ll = vec![[0.0; LENS_FULL * LENS_FULL]; nl];
    let mut g_c = vec![0.0; nf];
    let mut valid_obs = 0usize;
    let mut weighted_sq = 0.0;

    // Indexed collection preserves input order across worker counts.
    let mut parts = Vec::with_capacity(chunks.len());
    for ch in chunks {
        if let Some(part) = ch.part {
            parts.push(part);
        }
        add_blocks(&mut u_cc, &ch.u_cc);
        add_blocks(&mut u_cl, &ch.u_cl);
        add_blocks(&mut u_ll, &ch.u_ll);
        for (value, delta) in g_c.iter_mut().zip(ch.g_c) {
            *value += delta;
        }
        valid_obs += ch.valid_obs;
        weighted_sq += ch.weighted_sq;
    }

    for (li, lens) in p.lenses.iter().enumerate() {
        for k in 0..LENS_FULL {
            let ga = lay.lens_col[li][k];
            if ga != usize::MAX {
                if let Some((w, r)) = lens.prior_term(k) {
                    u_ll[li][k * LENS_FULL + k] += w;
                    g_c[ga] += w * r;
                }
            }
        }
    }

    let mut diag_c = vec![0.0; nf];
    for (ci, camera_block) in u_cc[..nc].iter().enumerate() {
        for a in 0..6 {
            let ga = lay.cam_col[ci][a];
            if ga != usize::MAX {
                diag_c[ga] = camera_block[a * 6 + a];
            }
        }
    }
    for (li, block) in u_ll.iter().enumerate() {
        for a in 0..LENS_FULL {
            let ga = lay.lens_col[li][a];
            if ga != usize::MAX {
                diag_c[ga] = block[a * LENS_FULL + a];
            }
        }
    }

    LinearizedSystem { damping: lambda, parts, u_cc, u_cl, u_ll, g_c, diag_c, points, valid_obs, weighted_sq }
}

/// Accumulate in chunk order so worker scheduling never changes rounding.
fn add_blocks<const N: usize>(blocks: &mut [[f64; N]], delta: &[[f64; N]]) {
    debug_assert_eq!(blocks.len(), delta.len());
    for (block, change) in blocks.iter_mut().zip(delta) {
        for (value, increment) in block.iter_mut().zip(change) {
            *value += increment;
        }
    }
}
