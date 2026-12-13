//! Surface reconstruction: oriented coloured point cloud -> coloured triangle mesh.
//!
//! Method: an implicit signed distance `f(x) = sum w_i n_i.(x - p_i) / sum w_i` (compactly
//! supported moving least squares over the oriented points) is sampled on a sparse voxel grid.
//! The grid is never held in memory: space is cut into 16^3 blocks, each block gathers the points
//! of its 27-neighbourhood, evaluates its corners and is contoured at once with surface nets
//! (one vertex per sign-changing cell, one quad per sign-changing edge). Only cells whose eight
//! corners are all within reach of points are contoured, so unobserved regions stay open, and
//! faces whose point support is too thin for the voxel size are trimmed.
//!
//! Resolution adapts to the cloud: the finest voxel is set from the density of the densest part,
//! and the same contouring is repeated at 2x, 4x, ... the voxel. Each coarser level only fills in
//! where no finer level had the density to hold a surface, so a dense subject keeps its detail
//! while sparse surroundings become a coarse surface instead of speckle.

use crate::auto_types::{DenseCloud, DensePoint};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;

pub use crate::mesh_io::{read_ply, write_glb, write_mesh, write_obj, write_stl};
pub use crate::mesh_simplify::decimate;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeshOptions {
    /// Finest voxel edge in cloud units. Wins over `depth`.
    pub voxel: Option<f64>,
    /// Finest voxel edge = longest side of the robust bounding box / 2^depth.
    pub depth: Option<u32>,
    /// Automatic resolution: the finest voxel is the one at which the densest quarter of the
    /// points share their voxel with at least this many points.
    pub points_per_voxel: f64,
    /// Resolution levels: level k contours at voxel * 2^k where finer levels lack density.
    pub levels: u32,
    /// A face needs this many points per voxel-sized patch of surface, or it is trimmed.
    pub min_density: f64,
    /// Connected components with fewer triangles than this are removed as floaters.
    pub min_component: usize,
    /// Quadric decimation target; `None` keeps the contoured mesh.
    pub target_triangles: Option<usize>,
}

impl Default for MeshOptions {
    fn default() -> MeshOptions {
        MeshOptions { voxel: None, depth: None, points_per_voxel: 6.0, levels: 4, min_density: 2.0, min_component: 300, target_triangles: None }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LevelStats {
    pub voxel: f64,
    pub samples: usize,
    pub contoured_triangles: usize,
    pub trimmed_triangles: usize,
    pub floater_triangles: usize,
    pub covered_triangles: usize,
    pub filled_holes: usize,
    pub triangles: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshStats {
    pub points: usize,
    pub points_used: usize,
    pub voxel: f64,
    pub levels: Vec<LevelStats>,
    pub decimated_from: Option<usize>,
    pub vertices: usize,
    pub triangles: usize,
    pub seconds_prepare: f64,
    pub seconds_contour: f64,
    pub seconds_decimate: f64,
}

impl MeshStats {
    pub fn to_json(&self) -> Value {
        json!({
            "points": self.points,
            "pointsUsed": self.points_used,
            "voxel": self.voxel,
            "levels": self.levels.iter().map(|l| json!({
                "voxel": l.voxel,
                "samples": l.samples,
                "contouredTriangles": l.contoured_triangles,
                "trimmedTriangles": l.trimmed_triangles,
                "floaterTriangles": l.floater_triangles,
                "coveredTriangles": l.covered_triangles,
                "filledHoles": l.filled_holes,
                "triangles": l.triangles,
            })).collect::<Vec<_>>(),
            "decimatedFrom": self.decimated_from,
            "vertices": self.vertices,
            "triangles": self.triangles,
            "seconds": { "prepare": self.seconds_prepare, "contour": self.seconds_contour, "decimate": self.seconds_decimate },
        })
    }
}

const B: i32 = 16;
const G: usize = 18;
const C: usize = 17;
const MARGIN_CELLS: f32 = 32.0;
const MAX_GRID: f64 = 1_000_000.0;
const KERNEL_R2: f32 = 4.0;
const MIN_WEIGHT: f32 = 1e-6;
/// Kernel mass a vertex collects per unit of surface density (points per voxel^2): the integral
/// of the kernel over the surface, less the usual offset of the nearest corner from the surface.
const SUPPORT_PER_DENSITY: f32 = 3.77;
/// A coarse vertex this close (in its own voxels) to a finer level's surface is already covered.
const COVER_RADIUS: f32 = 0.6;
/// Hysteresis of the support trim: weak faces reach down to this fraction of the floor, and a
/// connected patch of them survives up to `WEAK_PATCH` faces.
const WEAK_SUPPORT: f32 = 0.2;
const WEAK_PATCH: u32 = 96;
/// Border loops up to this many edges are closed as pinholes.
const PINHOLE_EDGES: usize = 12;
/// A vertex further than this (in voxels, along the surface) from the centroid of the samples
/// under its kernel lies beyond the edge of the data and is trimmed.
const EDGE_REACH: f32 = 1.0;

/// An oriented, coloured, weighted sample. `p` is in finest-voxel units from the cloud minimum.
#[derive(Clone, Copy)]
struct Splat {
    p: [f32; 3],
    n: [f32; 3],
    w: f32,
    rgb: [u8; 3],
}

fn pack(x: i32, y: i32, z: i32) -> u64 {
    ((z as u64) << 42) | ((y as u64) << 21) | x as u64
}

fn unpack(key: u64) -> [i32; 3] {
    [(key & 0x1f_ffff) as i32, ((key >> 21) & 0x1f_ffff) as i32, (key >> 42) as i32]
}

fn percentile(values: &mut [f32], q: f64) -> f32 {
    let k = ((values.len() - 1) as f64 * q).round() as usize;
    *values.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1
}

/// Robust box (0.5 .. 99.5 percentile per axis) of the cloud; far speckle does not stretch it.
fn robust_box(points: &[DensePoint], valid: &[u32]) -> ([f64; 3], [f64; 3]) {
    let step = (valid.len() / 400_000).max(1);
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for k in 0..3 {
        let mut v: Vec<f32> = valid.iter().step_by(step).map(|&i| points[i as usize].xyz[k]).collect();
        lo[k] = percentile(&mut v, 0.005) as f64;
        hi[k] = percentile(&mut v, 0.995) as f64;
    }
    (lo, hi)
}

/// For voxel edge `h`: how many points share a voxel with the point at quantile `q` of that count.
fn voxel_occupancy(rel: &[[f32; 3]], h: f64, q: f64) -> f64 {
    let inv = 1.0 / h;
    let mut keys: Vec<u64> = rel.par_iter().map(|p| pack((p[0] as f64 * inv) as i32, (p[1] as f64 * inv) as i32, (p[2] as f64 * inv) as i32)).collect();
    keys.par_sort_unstable();
    let mut runs: Vec<u32> = vec![];
    let mut start = 0;
    for i in 1..=keys.len() {
        if i == keys.len() || keys[i] != keys[start] {
            runs.push((i - start) as u32);
            start = i;
        }
    }
    runs.sort_unstable();
    let rank = (keys.len() as f64 * q) as u64;
    let mut seen = 0u64;
    for r in runs {
        seen += r as u64;
        if seen >= rank {
            return r as f64;
        }
    }
    1.0
}

/// The voxel at which the densest quarter of the points reach `target` points per voxel.
fn auto_voxel(rel: &[[f32; 3]], longest: f64, target: f64) -> f64 {
    let mut h = longest / 256.0;
    for _ in 0..8 {
        let c = voxel_occupancy(rel, h, 0.75);
        if (c - target).abs() <= (0.15 * target).max(1.0) {
            break;
        }
        h *= (target / c).sqrt().clamp(0.2, 5.0);
    }
    h
}

/// Merge samples that fall in the same cell of edge `cell` and face the same way (dominant
/// normal axis and sign), so the two faces of a thin wall are never averaged together.
fn aggregate(samples: &[Splat], cell: f32) -> Vec<Splat> {
    let inv = 1.0 / cell;
    let mut order: Vec<(u64, u32)> = samples
        .par_iter()
        .enumerate()
        .map(|(i, s)| {
            let a = (0..3).fold(0, |a, k| if s.n[k].abs() > s.n[a].abs() { k } else { a });
            let facing = (2 * a + (s.n[a] < 0.0) as usize) as u64;
            ((facing << 60) | (((s.p[2] * inv) as u64) << 40) | (((s.p[1] * inv) as u64) << 20) | (s.p[0] * inv) as u64, i as u32)
        })
        .collect();
    order.par_sort_unstable();
    let mut starts: Vec<usize> = vec![0];
    for i in 1..order.len() {
        if order[i].0 != order[i - 1].0 {
            starts.push(i);
        }
    }
    starts.push(order.len());
    starts
        .par_windows(2)
        .filter_map(|r| {
            let (mut p, mut n, mut c, mut w) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3], 0.0f64);
            for &(_, i) in &order[r[0]..r[1]] {
                let s = &samples[i as usize];
                let sw = s.w as f64;
                w += sw;
                for k in 0..3 {
                    p[k] += sw * s.p[k] as f64;
                    n[k] += sw * s.n[k] as f64;
                    c[k] += sw * s.rgb[k] as f64;
                }
            }
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if !(w > 0.0) || !(l > 0.0) {
                return None;
            }
            Some(Splat { p: std::array::from_fn(|k| (p[k] / w) as f32), n: std::array::from_fn(|k| (n[k] / l) as f32), w: w as f32, rgb: std::array::from_fn(|k| (c[k] / w).round() as u8) })
        })
        .collect()
}

struct Scratch {
    w: Vec<f32>,
    d: Vec<f32>,
    cw: Vec<f32>,
    col: Vec<[f32; 3]>,
    off: Vec<[f32; 3]>,
    cell: Vec<i32>,
    vpos: Vec<[f32; 3]>,
    vnrm: Vec<[f32; 3]>,
    vrgb: Vec<[u8; 3]>,
    vsup: Vec<f32>,
}

impl Scratch {
    fn new() -> Scratch {
        Scratch { w: vec![0.0; G * G * G], d: vec![0.0; G * G * G], cw: vec![0.0; G * G * G], col: vec![[0.0; 3]; G * G * G], off: vec![[0.0; 3]; G * G * G], cell: vec![-1; C * C * C], vpos: vec![], vnrm: vec![], vrgb: vec![], vsup: vec![] }
    }
    fn clear(&mut self) {
        self.w.fill(0.0);
        self.d.fill(0.0);
        self.cw.fill(0.0);
        self.col.fill([0.0; 3]);
        self.off.fill([0.0; 3]);
    }
}

#[derive(Clone, Copy)]
struct VertRec {
    key: u64,
    pos: [f32; 3],
    normal: [f32; 3],
    rgb: [u8; 3],
    support: f32,
}

#[derive(Default)]
struct BlockOut {
    verts: Vec<VertRec>,
    tris: Vec<[u64; 3]>,
}

struct Runs {
    keys: Vec<u64>,
    spans: Vec<(u32, u32)>,
}

impl Runs {
    fn find(&self, key: u64) -> Option<(usize, usize)> {
        self.keys.binary_search(&key).ok().map(|i| (self.spans[i].0 as usize, self.spans[i].1 as usize))
    }
}

const CELL_EDGES: [(usize, usize); 12] = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];

fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Splat the points around one block onto its corner lattice, then contour it with surface nets.
/// Every sum runs over the same points in the same order whichever block evaluates a corner, so
/// values on shared corners, and therefore vertices of shared cells, agree bit for bit.
fn process_block(block: [i32; 3], runs: &Runs, splats: &[Splat], s: &mut Scratch) -> BlockOut {
    let mut out = BlockOut::default();
    let org = [(block[0] * B) as f32, (block[1] * B) as f32, (block[2] * B) as f32];
    let mut any = false;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let Some((a, b)) = runs.find(pack(block[0] + dx, block[1] + dy, block[2] + dz)) else { continue };
                for sp in &splats[a..b] {
                    let q = [sp.p[0] - org[0], sp.p[1] - org[1], sp.p[2] - org[2]];
                    let c = [q[0].floor() as i32, q[1].floor() as i32, q[2].floor() as i32];
                    let (x0, x1) = ((c[0] - 1).max(-1), (c[0] + 2).min(B));
                    let (y0, y1) = ((c[1] - 1).max(-1), (c[1] + 2).min(B));
                    let (z0, z1) = ((c[2] - 1).max(-1), (c[2] + 2).min(B));
                    if x0 > x1 || y0 > y1 || z0 > z1 {
                        continue;
                    }
                    if !any {
                        s.clear();
                        any = true;
                    }
                    let rgb = [sp.rgb[0] as f32, sp.rgb[1] as f32, sp.rgb[2] as f32];
                    for z in z0..=z1 {
                        let ez = z as f32 - q[2];
                        for y in y0..=y1 {
                            let ey = y as f32 - q[1];
                            let row = ((z + 1) as usize * G + (y + 1) as usize) * G;
                            for x in x0..=x1 {
                                let ex = x as f32 - q[0];
                                let r2 = ex * ex + ey * ey + ez * ez;
                                if r2 >= KERNEL_R2 {
                                    continue;
                                }
                                let t = 1.0 - r2 / KERNEL_R2;
                                let wk = sp.w * t * t;
                                let i = row + (x + 1) as usize;
                                s.w[i] += wk;
                                s.d[i] += wk * (sp.n[0] * ex + sp.n[1] * ey + sp.n[2] * ez);
                                let off = &mut s.off[i];
                                off[0] -= wk * ex;
                                off[1] -= wk * ey;
                                off[2] -= wk * ez;
                                let ck = wk * t * t;
                                s.cw[i] += ck;
                                let col = &mut s.col[i];
                                col[0] += ck * rgb[0];
                                col[1] += ck * rgb[1];
                                col[2] += ck * rgb[2];
                            }
                        }
                    }
                }
            }
        }
    }
    if !any {
        return out;
    }
    s.vpos.clear();
    s.vnrm.clear();
    s.vrgb.clear();
    s.vsup.clear();
    let corner_offsets: [usize; 8] = std::array::from_fn(|k| (k & 1) + ((k >> 1) & 1) * G + ((k >> 2) & 1) * G * G);
    for cz in 0..C {
        for cy in 0..C {
            for cx in 0..C {
                let ci = (cz * C + cy) * C + cx;
                s.cell[ci] = -1;
                let base = (cz * G + cy) * G + cx;
                let mut f = [0.0f32; 8];
                let mut mask = 0u32;
                let mut valid = true;
                for k in 0..8 {
                    let w = s.w[base + corner_offsets[k]];
                    if w <= MIN_WEIGHT {
                        valid = false;
                        break;
                    }
                    f[k] = s.d[base + corner_offsets[k]] / w;
                    if f[k] < 0.0 {
                        mask |= 1 << k;
                    }
                }
                if !valid || mask == 0 || mask == 255 {
                    continue;
                }
                let mut pos = [0.0f32; 3];
                let mut rgb = [0.0f32; 3];
                let mut support = 0.0f32;
                let mut n = 0.0f32;
                for &(a, b) in &CELL_EDGES {
                    if ((mask >> a) & 1) == ((mask >> b) & 1) {
                        continue;
                    }
                    let t = f[a] / (f[a] - f[b]);
                    let (ia, ib) = (base + corner_offsets[a], base + corner_offsets[b]);
                    for k in 0..3 {
                        let pa = ((a >> k) & 1) as f32;
                        let pb = ((b >> k) & 1) as f32;
                        pos[k] += pa + t * (pb - pa);
                        let ca = s.col[ia][k] / s.cw[ia];
                        let cb = s.col[ib][k] / s.cw[ib];
                        rgb[k] += ca + t * (cb - ca);
                    }
                    support += s.w[ia].max(s.w[ib]);
                    n += 1.0;
                }
                let local = [cx as f32 - 1.0, cy as f32 - 1.0, cz as f32 - 1.0];
                // Outward normal: the gradient of the signed distance across the cell.
                let g = [f[1] - f[0] + f[3] - f[2] + f[5] - f[4] + f[7] - f[6], f[2] - f[0] + f[3] - f[1] + f[6] - f[4] + f[7] - f[5], f[4] - f[0] + f[5] - f[1] + f[6] - f[2] + f[7] - f[3]];
                let gl = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                let normal = if gl > 0.0 { [g[0] / gl, g[1] / gl, g[2] / gl] } else { [0.0, 0.0, 1.0] };
                s.vnrm.push(normal);
                // Where the samples that carry this vertex all lie to one side of it, the surface
                // is being extrapolated past the edge of the data: no support.
                let mut lean = [-pos[0] / n, -pos[1] / n, -pos[2] / n];
                for (k, &o) in corner_offsets.iter().enumerate() {
                    let w = s.w[base + o];
                    for a in 0..3 {
                        lean[a] += (((k >> a) & 1) as f32 + s.off[base + o][a] / w) / 8.0;
                    }
                }
                let along = lean[0] * normal[0] + lean[1] * normal[1] + lean[2] * normal[2];
                let across2 = lean[0] * lean[0] + lean[1] * lean[1] + lean[2] * lean[2] - along * along;
                if across2 > EDGE_REACH * EDGE_REACH {
                    support = 0.0;
                }
                s.cell[ci] = s.vpos.len() as i32;
                s.vpos.push([org[0] + local[0] + pos[0] / n, org[1] + local[1] + pos[1] / n, org[2] + local[2] + pos[2] / n]);
                s.vrgb.push([(rgb[0] / n).round().clamp(0.0, 255.0) as u8, (rgb[1] / n).round().clamp(0.0, 255.0) as u8, (rgb[2] / n).round().clamp(0.0, 255.0) as u8]);
                s.vsup.push(support / n);
            }
        }
    }
    if s.vpos.is_empty() {
        return out;
    }
    let cell_key = |cx: usize, cy: usize, cz: usize| pack(block[0] * B + cx as i32 - 1, block[1] * B + cy as i32 - 1, block[2] * B + cz as i32 - 1);
    for cz in 1..C {
        for cy in 1..C {
            for cx in 1..C {
                let v = s.cell[(cz * C + cy) * C + cx];
                if v >= 0 {
                    out.verts.push(VertRec { key: cell_key(cx, cy, cz), pos: s.vpos[v as usize], normal: s.vnrm[v as usize], rgb: s.vrgb[v as usize], support: s.vsup[v as usize] });
                }
            }
        }
    }
    // Owned edges start at corners 0..B-1 (array index 1..=B); the four cells round an edge along
    // axis `a` are offset by 0 or -1 along the two other axes `u`, `v` with a = u x v.
    for z in 1..=B as usize {
        for y in 1..=B as usize {
            for x in 1..=B as usize {
                let i = (z * G + y) * G + x;
                if s.w[i] <= MIN_WEIGHT {
                    continue;
                }
                let fa = s.d[i] / s.w[i];
                let p = [x, y, z];
                for axis in 0..3 {
                    let j = i + [1, G, G * G][axis];
                    if s.w[j] <= MIN_WEIGHT {
                        continue;
                    }
                    let fb = s.d[j] / s.w[j];
                    if (fa < 0.0) == (fb < 0.0) {
                        continue;
                    }
                    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                    let mut ids = [0i32; 4];
                    let mut keys = [0u64; 4];
                    let mut ok = true;
                    for (k, (du, dv)) in [(1usize, 1usize), (0, 1), (0, 0), (1, 0)].into_iter().enumerate() {
                        let mut c = p;
                        c[u] -= du;
                        c[v] -= dv;
                        let id = s.cell[(c[2] * C + c[1]) * C + c[0]];
                        if id < 0 {
                            ok = false;
                            break;
                        }
                        ids[k] = id;
                        keys[k] = cell_key(c[0], c[1], c[2]);
                    }
                    if !ok {
                        continue;
                    }
                    if fa >= 0.0 {
                        ids.reverse();
                        keys.reverse();
                    }
                    let q: [[f32; 3]; 4] = std::array::from_fn(|k| s.vpos[ids[k] as usize]);
                    if dist2(q[0], q[2]) <= dist2(q[1], q[3]) {
                        out.tris.push([keys[0], keys[1], keys[2]]);
                        out.tris.push([keys[0], keys[2], keys[3]]);
                    } else {
                        out.tris.push([keys[0], keys[1], keys[3]]);
                        out.tris.push([keys[1], keys[2], keys[3]]);
                    }
                }
            }
        }
    }
    out
}

fn find_root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

/// Drop connected components with fewer than `min_triangles` faces; the largest always stays.
/// Returns the number of triangles removed.
pub fn remove_small_components(triangles: &mut Vec<[u32; 3]>, vertex_count: usize, min_triangles: usize) -> usize {
    let mut parent: Vec<u32> = (0..vertex_count as u32).collect();
    for t in triangles.iter() {
        let a = find_root(&mut parent, t[0]);
        for k in 1..3 {
            let b = find_root(&mut parent, t[k]);
            if a != b {
                parent[b as usize] = a;
            }
        }
    }
    let mut count = vec![0u32; vertex_count];
    for t in triangles.iter() {
        let r = find_root(&mut parent, t[0]);
        count[r as usize] += 1;
    }
    let largest = count.iter().copied().max().unwrap_or(0);
    let limit = (min_triangles.min(u32::MAX as usize) as u32).min(largest);
    let before = triangles.len();
    triangles.retain(|t| count[find_root(&mut parent, t[0]) as usize] >= limit);
    before - triangles.len()
}

/// Remove vertices no triangle uses and renumber.
pub fn compact(mesh: &mut Mesh) {
    let mut remap = vec![u32::MAX; mesh.positions.len()];
    let mut next = 0u32;
    for t in &mesh.triangles {
        for &v in t {
            if remap[v as usize] == u32::MAX {
                remap[v as usize] = next;
                next += 1;
            }
        }
    }
    let keep = |src: &[[f32; 3]]| {
        let mut dst = vec![[0.0f32; 3]; next as usize];
        for (i, &r) in remap.iter().enumerate() {
            if r != u32::MAX && i < src.len() {
                dst[r as usize] = src[i];
            }
        }
        dst
    };
    let mut colors = vec![[0u8; 3]; next as usize];
    for (i, &r) in remap.iter().enumerate() {
        if r != u32::MAX && i < mesh.colors.len() {
            colors[r as usize] = mesh.colors[i];
        }
    }
    mesh.positions = keep(&mesh.positions);
    mesh.normals = if mesh.normals.is_empty() { vec![] } else { keep(&mesh.normals) };
    mesh.colors = colors;
    for t in &mut mesh.triangles {
        *t = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
    }
}

/// Smooth per-vertex normals: face normals weighted by face area, pointing out of the
/// counter-clockwise side.
pub fn compute_normals(mesh: &mut Mesh) {
    let mut acc = vec![[0.0f64; 3]; mesh.positions.len()];
    for t in &mesh.triangles {
        let p: [[f64; 3]; 3] = std::array::from_fn(|k| mesh.positions[t[k] as usize].map(f64::from));
        let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        for &v in t {
            for k in 0..3 {
                acc[v as usize][k] += n[k];
            }
        }
    }
    mesh.normals = acc
        .iter()
        .map(|n| {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l > 0.0 && l.is_finite() {
                [(n[0] / l) as f32, (n[1] / l) as f32, (n[2] / l) as f32]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();
}

/// Reconstruct a triangle mesh from oriented points. Points without a finite position or a usable
/// normal are skipped; `sigma_m`, when present, down-weights uncertain points.
struct LevelSurface {
    /// Vertex positions in finest-voxel units from the cloud minimum.
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<[u8; 3]>,
    triangles: Vec<[u32; 3]>,
}

/// Contour `samples` at a voxel of `scale` finest voxels: bucket them into blocks, drop the ones
/// too isolated to hold a surface at this scale, contour every block, weld, trim and clean.
fn contour_level(samples: &[Splat], scale: f32, opt: &MeshOptions, stats: &mut LevelStats) -> LevelSurface {
    let inv = 1.0 / scale;
    // Sort by block, then by the 4-voxel cell inside the block; the weight of a 4-voxel cell
    // tells whether its samples are part of a surface this level can resolve.
    let mut order: Vec<(u64, u8, u32)> = samples
        .par_iter()
        .enumerate()
        .map(|(i, s)| {
            let c: [i32; 3] = std::array::from_fn(|k| (s.p[k] * inv + MARGIN_CELLS) as i32);
            let sub = ((c[0] & 15) >> 2) | (((c[1] & 15) >> 2) << 2) | (((c[2] & 15) >> 2) << 4);
            (pack(c[0] / B, c[1] / B, c[2] / B), sub as u8, i as u32)
        })
        .collect();
    order.par_sort_unstable();
    let min_cell_weight = (4.0 * opt.min_density) as f32;
    let mut keep = vec![false; order.len()];
    let mut start = 0;
    for i in 1..=order.len() {
        if i == order.len() || (order[i].0, order[i].1) != (order[start].0, order[start].1) {
            let weight: f32 = order[start..i].iter().map(|o| samples[o.2 as usize].w).sum();
            if weight >= min_cell_weight {
                keep[start..i].fill(true);
            }
            start = i;
        }
    }
    let kept: Vec<(u64, u32)> = order.iter().zip(&keep).filter(|(_, k)| **k).map(|(o, _)| (o.0, o.2)).collect();
    drop(order);
    stats.samples = kept.len();
    let splats: Vec<Splat> = kept
        .par_iter()
        .map(|&(_, i)| {
            let s = samples[i as usize];
            Splat { p: std::array::from_fn(|k| s.p[k] * inv + MARGIN_CELLS), ..s }
        })
        .collect();
    let mut runs = Runs { keys: vec![], spans: vec![] };
    let mut start = 0;
    for i in 1..=kept.len() {
        if i == kept.len() || kept[i].0 != kept[start].0 {
            runs.keys.push(kept[start].0);
            runs.spans.push((start as u32, i as u32));
            start = i;
        }
    }
    drop(kept);
    let mut active: Vec<u64> = runs
        .keys
        .par_iter()
        .flat_map_iter(|&key| {
            let b = unpack(key);
            (0..27).map(move |k| pack(b[0] + k % 3 - 1, b[1] + (k / 3) % 3 - 1, b[2] + k / 9 - 1))
        })
        .collect();
    active.par_sort_unstable();
    active.dedup();
    let outs: Vec<BlockOut> = active.par_iter().map_init(Scratch::new, |s, &key| process_block(unpack(key), &runs, &splats, s)).filter(|o| !o.verts.is_empty() || !o.tris.is_empty()).collect();
    drop(splats);
    let mut verts: Vec<VertRec> = Vec::with_capacity(outs.iter().map(|o| o.verts.len()).sum());
    let mut tri_keys: Vec<[u64; 3]> = Vec::with_capacity(outs.iter().map(|o| o.tris.len()).sum());
    for o in outs {
        verts.extend(o.verts);
        tri_keys.extend(o.tris);
    }
    verts.par_sort_unstable_by_key(|v| v.key);
    let keys: Vec<u64> = verts.iter().map(|v| v.key).collect();
    let floor = opt.min_density as f32 * SUPPORT_PER_DENSITY;
    // Trim with hysteresis: faces on well-supported vertices stay; a patch of weakly supported
    // faces stays only when it is small, i.e. a pinhole in a surface rather than a sparse region.
    let low = floor * WEAK_SUPPORT;
    let index = |key: u64| keys.binary_search(&key).ok().filter(|&i| verts[i].support >= low);
    let mut triangles: Vec<[u32; 3]> = tri_keys.par_iter().filter_map(|t| Some([index(t[0])? as u32, index(t[1])? as u32, index(t[2])? as u32])).collect();
    {
        let weak = |t: &[u32; 3]| t.iter().any(|&v| verts[v as usize].support < floor);
        let mut parent: Vec<u32> = (0..verts.len() as u32).collect();
        for t in triangles.iter().filter(|t| weak(t)) {
            let a = find_root(&mut parent, t[0]);
            for &v in &t[1..] {
                let b = find_root(&mut parent, v);
                parent[b as usize] = a;
            }
        }
        let mut size = vec![0u32; verts.len()];
        for t in triangles.iter().filter(|t| weak(t)) {
            size[find_root(&mut parent, t[0]) as usize] += 1;
        }
        let roots: Vec<u32> = (0..verts.len() as u32).map(|v| find_root(&mut parent, v)).collect();
        triangles.retain(|t| !weak(t) || size[roots[t[0] as usize] as usize] <= WEAK_PATCH);
    }
    stats.contoured_triangles = tri_keys.len();
    stats.trimmed_triangles = tri_keys.len() - triangles.len();
    drop(tri_keys);
    stats.floater_triangles = remove_small_components(&mut triangles, verts.len(), opt.min_component);
    let mut surface = LevelSurface { positions: verts.iter().map(|v| std::array::from_fn(|k| (v.pos[k] - MARGIN_CELLS) * scale)).collect(), normals: verts.iter().map(|v| v.normal).collect(), colors: verts.iter().map(|v| v.rgb).collect(), triangles };
    stats.filled_holes = fill_pinholes(&mut surface);
    surface
}

/// Close border loops of at most `PINHOLE_EDGES` edges with a fan around their centroid: a cell
/// the contouring skipped at a sharp corner, or one the trim took out of an otherwise sound
/// surface. Larger openings are unobserved surface and stay open. Returns the loops closed.
fn fill_pinholes(surface: &mut LevelSurface) -> usize {
    let mut edges: Vec<u64> = surface.triangles.par_iter().flat_map_iter(|t| (0..3).map(move |k| ((t[k] as u64) << 32) | t[(k + 1) % 3] as u64)).collect();
    edges.par_sort_unstable();
    let border: Vec<u64> = edges.par_iter().copied().filter(|&e| edges.binary_search(&((e << 32) | (e >> 32))).is_err()).collect();
    drop(edges);
    // Follow each border edge to the one leaving its end vertex; a vertex with two ways out is
    // a pinch, and loops through it are left alone.
    let mut next: std::collections::HashMap<u32, u32> = std::collections::HashMap::with_capacity(border.len());
    let mut pinched: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for &e in &border {
        if next.insert((e >> 32) as u32, e as u32).is_some() {
            pinched.insert((e >> 32) as u32);
        }
    }
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut filled = 0;
    for &e in &border {
        let start = (e >> 32) as u32;
        if seen.contains(&start) {
            continue;
        }
        let mut ring = vec![start];
        let mut at = e as u32;
        while at != start && ring.len() <= PINHOLE_EDGES && !ring.contains(&at) {
            ring.push(at);
            match next.get(&at) {
                Some(&n) => at = n,
                None => break,
            }
        }
        seen.extend(ring.iter().copied());
        if at != start || ring.len() < 3 || ring.len() > PINHOLE_EDGES || ring.iter().any(|v| pinched.contains(v)) {
            continue;
        }
        let n = ring.len() as f32;
        let mut pos = [0.0f32; 3];
        let mut nrm = [0.0f32; 3];
        let mut rgb = [0.0f32; 3];
        for &v in &ring {
            for k in 0..3 {
                pos[k] += surface.positions[v as usize][k] / n;
                nrm[k] += surface.normals[v as usize][k];
                rgb[k] += surface.colors[v as usize][k] as f32 / n;
            }
        }
        let l = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
        let centre = surface.positions.len() as u32;
        surface.positions.push(pos);
        surface.normals.push(if l > 1e-6 { [nrm[0] / l, nrm[1] / l, nrm[2] / l] } else { surface.normals[ring[0] as usize] });
        surface.colors.push(rgb.map(|c| c.round() as u8));
        // The border runs with its triangles, so the fan runs against it.
        for i in 0..ring.len() {
            surface.triangles.push([ring[(i + 1) % ring.len()], ring[i], centre]);
        }
        filled += 1;
    }
    filled
}

/// Remove from `surface` the faces whose three vertices all lie within `radius` of a vertex in
/// `finer`: that part of space already has a surface at a better resolution.
fn remove_covered(surface: &mut LevelSurface, finer: &[[f32; 3]], scale: f32) -> usize {
    if finer.is_empty() || surface.triangles.is_empty() {
        return 0;
    }
    let inv = 1.0 / scale;
    let cell = |p: &[f32; 3]| -> [i32; 3] { std::array::from_fn(|k| (p[k] * inv + MARGIN_CELLS) as i32) };
    let mut order: Vec<(u64, u32)> = finer
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let c = cell(p);
            (pack(c[0], c[1], c[2]), i as u32)
        })
        .collect();
    order.par_sort_unstable();
    let mut runs = Runs { keys: vec![], spans: vec![] };
    let mut start = 0;
    for i in 1..=order.len() {
        if i == order.len() || order[i].0 != order[start].0 {
            runs.keys.push(order[start].0);
            runs.spans.push((start as u32, i as u32));
            start = i;
        }
    }
    let r2 = (COVER_RADIUS * scale).powi(2);
    let covered: Vec<bool> = surface
        .positions
        .par_iter()
        .map(|p| {
            let c = cell(p);
            for k in 0..27 {
                let Some((a, b)) = runs.find(pack(c[0] + k % 3 - 1, c[1] + (k / 3) % 3 - 1, c[2] + k / 9 - 1)) else { continue };
                if order[a..b].iter().any(|&(_, i)| dist2(finer[i as usize], *p) <= r2) {
                    return true;
                }
            }
            false
        })
        .collect();
    // Erode by one ring: a face goes only when its vertices and all their neighbours are covered,
    // so this level laps under the edge of the finer one instead of leaving a crack.
    let mut deep = covered.clone();
    for t in &surface.triangles {
        if !t.iter().all(|&v| covered[v as usize]) {
            for &v in t {
                deep[v as usize] = false;
            }
        }
    }
    let before = surface.triangles.len();
    surface.triangles.retain(|t| !t.iter().all(|&v| deep[v as usize]));
    before - surface.triangles.len()
}

/// Reconstruct a triangle mesh from oriented points. Points without a finite position or a usable
/// normal are skipped; `sigma_m`, when present, down-weights uncertain points.
pub fn reconstruct(points: &[DensePoint], opt: &MeshOptions) -> Result<(Mesh, MeshStats), String> {
    let t0 = Instant::now();
    let mut stats = MeshStats { points: points.len(), ..Default::default() };
    let valid: Vec<u32> = (0..points.len() as u32)
        .into_par_iter()
        .filter(|&i| {
            let p = &points[i as usize];
            let n2 = p.normal[0] * p.normal[0] + p.normal[1] * p.normal[1] + p.normal[2] * p.normal[2];
            p.xyz.iter().all(|v| v.is_finite()) && n2.is_finite() && n2 > 1e-12
        })
        .collect();
    if valid.len() < 16 {
        return Err(format!("surface reconstruction needs oriented points: {} of {} points have a position and a normal", valid.len(), points.len()));
    }
    let (lo, hi) = robust_box(points, &valid);
    let longest = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max);
    if !(longest > 0.0) || !longest.is_finite() {
        return Err("surface reconstruction: the cloud has no extent".into());
    }
    // Points far outside the robust box are distant speckle; they could only become floaters.
    let reach = 2.0 * longest;
    let inside: Vec<u32> = valid.into_par_iter().filter(|&i| (0..3).all(|k| (points[i as usize].xyz[k] as f64) >= lo[k] - reach && (points[i as usize].xyz[k] as f64) <= hi[k] + reach)).collect();
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for &i in &inside {
        for k in 0..3 {
            min[k] = min[k].min(points[i as usize].xyz[k] as f64);
            max[k] = max[k].max(points[i as usize].xyz[k] as f64);
        }
    }
    let rel: Vec<[f32; 3]> = inside.par_iter().map(|&i| std::array::from_fn(|k| (points[i as usize].xyz[k] as f64 - min[k]) as f32)).collect();
    let h = match (opt.voxel, opt.depth) {
        (Some(v), _) => v,
        (None, Some(d)) => longest / 2f64.powi(d.min(24) as i32),
        (None, None) => auto_voxel(&rel, longest, opt.points_per_voxel.max(1.0)),
    };
    drop(rel);
    if !(h > 0.0) || !h.is_finite() {
        return Err(format!("surface reconstruction: voxel size {h} is not usable"));
    }
    let widest = (0..3).map(|k| max[k] - min[k]).fold(0.0f64, f64::max);
    if widest / h > MAX_GRID {
        return Err(format!("surface reconstruction: voxel {h:.6} is too small for a cloud {widest:.3} wide; give a larger --voxel or a smaller --depth"));
    }
    stats.voxel = h;
    stats.points_used = inside.len();
    let mut sigmas: Vec<f32> = inside.iter().step_by((inside.len() / 200_000).max(1)).map(|&i| points[i as usize].sigma_m).filter(|s| s.is_finite() && *s > 0.0).collect();
    let sigma_ref = if sigmas.len() > 8 { percentile(&mut sigmas, 0.5) } else { 0.0 };
    let inv = 1.0 / h;
    let mut samples: Vec<Splat> = inside
        .par_iter()
        .map(|&i| {
            let src = &points[i as usize];
            let n = src.normal;
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let w = if sigma_ref > 0.0 && src.sigma_m.is_finite() && src.sigma_m > 0.0 { 2.0 / (1.0 + (src.sigma_m / sigma_ref).powi(2)) } else { 1.0 };
            Splat { p: std::array::from_fn(|k| ((src.xyz[k] as f64 - min[k]) * inv) as f32), n: [n[0] / l, n[1] / l, n[2] / l], w, rgb: src.rgb }
        })
        .collect();
    drop(inside);
    stats.seconds_prepare = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut mesh = Mesh::default();
    let mut scale = 1.0f32;
    for level in 0..opt.levels.clamp(1, 12) {
        if level > 0 {
            // Coarser levels see the cloud averaged to half their voxel.
            samples = aggregate(&samples, scale * 0.5);
        }
        let mut ls = LevelStats { voxel: h * scale as f64, ..Default::default() };
        let mut surface = contour_level(&samples, scale, opt, &mut ls);
        ls.covered_triangles = remove_covered(&mut surface, &mesh.positions, scale);
        ls.triangles = surface.triangles.len();
        stats.levels.push(ls);
        let base = mesh.positions.len() as u32;
        let mut part = Mesh { positions: surface.positions, normals: surface.normals, colors: surface.colors, triangles: surface.triangles };
        compact(&mut part);
        mesh.positions.extend(part.positions);
        mesh.normals.extend(part.normals);
        mesh.colors.extend(part.colors);
        mesh.triangles.extend(part.triangles.iter().map(|t| [t[0] + base, t[1] + base, t[2] + base]));
        scale *= 2.0;
    }
    drop(samples);
    if mesh.triangles.is_empty() {
        return Err(format!("surface reconstruction: no surface at voxel {h:.6}; the cloud is too sparse for this resolution"));
    }
    for p in &mut mesh.positions {
        *p = std::array::from_fn(|k| (min[k] + p[k] as f64 * h) as f32);
    }
    stats.seconds_contour = t1.elapsed().as_secs_f64();

    if let Some(target) = opt.target_triangles {
        if target > 0 && mesh.triangles.len() > target {
            let t3 = Instant::now();
            stats.decimated_from = Some(mesh.triangles.len());
            decimate(&mut mesh, target);
            stats.seconds_decimate = t3.elapsed().as_secs_f64();
        }
    }
    stats.vertices = mesh.positions.len();
    stats.triangles = mesh.triangles.len();
    Ok((mesh, stats))
}

/// The mesh of a cloud that already carries faces (the visual hull), with smooth normals.
pub fn from_faces(cloud: &DenseCloud) -> Mesh {
    let n = cloud.points.len() as u32;
    let mut mesh = Mesh {
        positions: cloud.points.iter().map(|p| p.xyz).collect(),
        normals: vec![],
        colors: cloud.points.iter().map(|p| p.rgb).collect(),
        triangles: cloud.faces.iter().copied().filter(|f| f.iter().all(|&v| v < n) && f.iter().all(|&v| cloud.points[v as usize].xyz.iter().all(|c| c.is_finite()))).collect(),
    };
    compact(&mut mesh);
    compute_normals(&mut mesh);
    mesh
}

pub fn options_from_flags(flags: &indexmap::IndexMap<String, Option<String>>) -> Result<MeshOptions, String> {
    let get = |k: &str| flags.get(k).and_then(|v| v.as_deref());
    let float = |k: &str| get(k).map(|s| s.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0).ok_or_else(|| format!("--{k} \"{s}\" is not a positive number"))).transpose();
    let count = |k: &str| get(k).map(|s| s.parse::<usize>().map_err(|_| format!("--{k} \"{s}\" is not a count"))).transpose();
    let mut opt = MeshOptions { voxel: float("voxel")?.filter(|v| *v > 0.0), depth: count("depth")?.map(|d| d as u32), target_triangles: count("target-tris")?, ..Default::default() };
    if get("voxel").is_some() && opt.voxel.is_none() {
        return Err("--voxel must be above zero".into());
    }
    if opt.voxel.is_some() && opt.depth.is_some() {
        return Err("give --voxel or --depth, not both".into());
    }
    if let Some(v) = float("density")? {
        opt.points_per_voxel = v;
    }
    if let Some(v) = float("trim")? {
        opt.min_density = v;
    }
    if let Some(v) = count("levels")? {
        opt.levels = v.clamp(1, 12) as u32;
    }
    if let Some(v) = count("min-component")? {
        opt.min_component = v;
    }
    Ok(opt)
}

/// `sight mesh <cloud.ply> --out <mesh.glb|.ply|.stl|.obj>`
pub fn run_cli(input: &str, flags: &indexmap::IndexMap<String, Option<String>>) -> Result<Value, String> {
    let out = flags.get("out").and_then(|v| v.as_deref()).ok_or("sight mesh: give --out <mesh.glb|.ply|.stl|.obj>")?;
    let opt = options_from_flags(flags)?;
    crate::mesh_io::format_of(Path::new(out))?;
    let t0 = Instant::now();
    let cloud = read_ply(Path::new(input))?;
    let read_s = t0.elapsed().as_secs_f64();
    let (mesh, stats) = reconstruct(&cloud.points, &opt)?;
    drop(cloud);
    let t1 = Instant::now();
    let format = write_mesh(Path::new(out), &mesh)?;
    let write_s = t1.elapsed().as_secs_f64();
    let mut v = stats.to_json();
    v["seconds"]["read"] = json!(read_s);
    v["seconds"]["write"] = json!(write_s);
    v["seconds"]["total"] = json!(t0.elapsed().as_secs_f64());
    v["ok"] = json!(true);
    v["out"] = json!(out);
    v["format"] = json!(format);
    v["bytes"] = json!(std::fs::metadata(out).map(|m| m.len()).unwrap_or(0));
    Ok(v)
}
