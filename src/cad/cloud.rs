use crate::auto_types::DensePoint;
use crate::geom::{add, dot, norm, sub, unit, V3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;

#[derive(Default, Clone, Copy)]
pub struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ *b as u64).wrapping_mul(0x100000001B3);
        }
    }
    fn write_u64(&mut self, v: u64) {
        let x = v.wrapping_mul(0x9E3779B97F4A7C15);
        self.0 = x ^ (x >> 29);
    }
}

pub type KeyMap<V> = HashMap<u64, V, BuildHasherDefault<KeyHasher>>;

fn spread(x: u64) -> u64 {
    let mut x = x & 0x1F_FFFF;
    x = (x | x << 32) & 0x1F00000000FFFF;
    x = (x | x << 16) & 0x1F0000FF0000FF;
    x = (x | x << 8) & 0x100F00F00F00F00F;
    x = (x | x << 4) & 0x10C30C30C30C30C3;
    (x | x << 2) & 0x1249249249249249
}

pub fn morton(c: [i32; 3]) -> u64 {
    spread(c[0] as u64) | spread(c[1] as u64) << 1 | spread(c[2] as u64) << 2
}

pub const GRID_MAX: i32 = (1 << 21) - 3;

pub fn in_grid(c: [i32; 3]) -> bool {
    c.iter().all(|v| *v >= 2 && *v < GRID_MAX)
}

/// Voxel-averaged working cloud, stored in Morton order.
pub struct Work {
    pub p: Vec<V3>,
    pub n: Vec<V3>,
    pub rgb: Vec<[u8; 3]>,
    pub count: Vec<u32>,
    pub ijk: Vec<[i32; 3]>,
    pub key: Vec<u64>,
    pub index: KeyMap<u32>,
    pub cell: f64,
    pub oriented: bool,
    pub noise: f64,
    pub extent: f64,
    pub lo: V3,
    pub hi: V3,
    pub source_points: usize,
}

impl Work {
    pub fn len(&self) -> usize {
        self.p.len()
    }
    pub fn find(&self, c: [i32; 3]) -> Option<u32> {
        if !in_grid(c) {
            return None;
        }
        self.index.get(&morton(c)).copied()
    }
}

pub fn eig3(m: [[f64; 3]; 3]) -> ([f64; 3], [V3; 3]) {
    let mut a = m;
    let mut v = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for _ in 0..24 {
        let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        let diag = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
        if off <= 1e-26 * diag || off < 1e-300 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2. * a[p][q]);
            let t = if theta == 0. { 1. } else { theta.signum() / (theta.abs() + (theta * theta + 1.).sqrt()) };
            let c = 1. / (t * t + 1.).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|x, y| a[*x][*x].total_cmp(&a[*y][*y]));
    (
        [a[order[0]][order[0]], a[order[1]][order[1]], a[order[2]][order[2]]],
        std::array::from_fn(|i| [v[0][order[i]], v[1][order[i]], v[2][order[i]]]),
    )
}

/// Mean, principal axes (rows, ascending eigenvalue) and eigenvalues of the scatter matrix.
pub fn pca(points: impl Iterator<Item = V3> + Clone) -> (V3, [V3; 3], [f64; 3], usize) {
    let mut c = [0.; 3];
    let mut n = 0usize;
    for p in points.clone() {
        c = add(&c, &p, 1.);
        n += 1;
    }
    if n == 0 {
        return (c, [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], [0.; 3], 0);
    }
    c = [c[0] / n as f64, c[1] / n as f64, c[2] / n as f64];
    let mut m = [[0.; 3]; 3];
    for p in points {
        let d = sub(&p, &c);
        for i in 0..3 {
            for j in i..3 {
                m[i][j] += d[i] * d[j];
            }
        }
    }
    m[1][0] = m[0][1];
    m[2][0] = m[0][2];
    m[2][1] = m[1][2];
    let (vals, vecs) = eig3(m);
    (c, vecs, vals, n)
}

fn quantile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.;
    }
    values.sort_unstable_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * q).round() as usize]
}

struct Voxels {
    p: Vec<V3>,
    n: Vec<V3>,
    rgb: Vec<[u8; 3]>,
    count: Vec<u32>,
    key: Vec<u64>,
    ijk: Vec<[i32; 3]>,
}

fn voxelise(points: &[DensePoint], origin: &V3, hi: &V3, cell: f64) -> Voxels {
    let mut keyed: Vec<(u64, u32)> = points
        .par_iter()
        .enumerate()
        .filter_map(|(i, pt)| {
            let mut c = [0i32; 3];
            for k in 0..3 {
                let x = pt.xyz[k] as f64;
                if !x.is_finite() || x < origin[k] || x > hi[k] {
                    return None;
                }
                c[k] = ((x - origin[k]) / cell) as i32 + 2;
            }
            in_grid(c).then(|| (morton(c), i as u32))
        })
        .collect();
    keyed.par_sort_unstable();
    let mut v = Voxels { p: vec![], n: vec![], rgb: vec![], count: vec![], key: vec![], ijk: vec![] };
    let mut start = 0;
    while start < keyed.len() {
        let key = keyed[start].0;
        let mut end = start;
        let (mut sp, mut sn, mut sc) = ([0f64; 3], [0f64; 3], [0f64; 3]);
        while end < keyed.len() && keyed[end].0 == key {
            let pt = &points[keyed[end].1 as usize];
            for k in 0..3 {
                sp[k] += pt.xyz[k] as f64;
                let nk = pt.normal[k] as f64;
                sn[k] += if nk.is_finite() { nk } else { 0. };
                sc[k] += pt.rgb[k] as f64;
            }
            end += 1;
        }
        let m = (end - start) as f64;
        let first = &points[keyed[start].1 as usize];
        let c: [i32; 3] = std::array::from_fn(|k| ((first.xyz[k] as f64 - origin[k]) / cell) as i32 + 2);
        v.p.push([sp[0] / m, sp[1] / m, sp[2] / m]);
        v.n.push(sn);
        v.rgb.push([(sc[0] / m) as u8, (sc[1] / m) as u8, (sc[2] / m) as u8]);
        v.count.push((end - start) as u32);
        v.key.push(key);
        v.ijk.push(c);
        start = end;
    }
    v
}

/// Voxel-average the cloud, drop far-field speckle and isolated voxels, and estimate a normal per voxel
/// from the local covariance (sign taken from the input normals when the cloud has them).
pub fn build(points: &[DensePoint], voxel: Option<f64>, max_points: usize) -> Result<Work, String> {
    let finite: Vec<&DensePoint> = points.iter().filter(|p| p.xyz.iter().all(|v| v.is_finite())).collect();
    if finite.len() < 50 {
        return Err(format!("cloud has {} finite points; at least 50 are needed", finite.len()));
    }
    let stride = (finite.len() / 200_000).max(1);
    let (mut lo, mut hi) = ([0.; 3], [0.; 3]);
    for k in 0..3 {
        let mut axis: Vec<f64> = finite.iter().step_by(stride).map(|p| p.xyz[k] as f64).collect();
        lo[k] = quantile(&mut axis, 0.005);
        hi[k] = quantile(&mut axis, 0.995);
    }
    let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0., f64::max);
    if !(extent > 0.) {
        return Err("cloud has no spatial extent".into());
    }
    let pad = 0.5 * extent;
    let origin = [lo[0] - pad, lo[1] - pad, lo[2] - pad];
    let top = [hi[0] + pad, hi[1] + pad, hi[2] + pad];
    let with_normals = finite.iter().step_by(stride).filter(|p| p.normal.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() > 0.25).count();
    let oriented = with_normals * 2 > finite.len() / stride;
    let mut cell = voxel.filter(|v| *v > 0.).unwrap_or(extent / 256.).max(extent * 4. / GRID_MAX as f64);
    let mut vox = voxelise(points, &origin, &top, cell);
    if voxel.is_none() {
        // Surfaces fill voxels as 1/cell^2: step the cell until the count sits just under the cap,
        // without refining past about four source points per voxel.
        for _ in 0..5 {
            let n = vox.p.len();
            let dense = finite.len() as f64 / n.max(1) as f64;
            if n <= max_points && (n as f64 >= 0.6 * max_points as f64 || dense < 6.) {
                break;
            }
            let ratio = (n as f64 / (0.8 * max_points as f64)).sqrt().max((4. / dense).sqrt());
            cell = (cell * ratio).max(extent * 4. / GRID_MAX as f64);
            vox = voxelise(points, &origin, &top, cell);
        }
    }
    let lookup: KeyMap<u32> = vox.key.iter().enumerate().map(|(i, k)| (*k, i as u32)).collect();
    let locals: Vec<Option<(V3, f64)>> = (0..vox.p.len())
        .into_par_iter()
        .map(|i| {
            let c = vox.ijk[i];
            let mut near: Vec<u32> = Vec::with_capacity(48);
            let mut close = 0;
            for dx in -2i32..=2 {
                for dy in -2i32..=2 {
                    for dz in -2i32..=2 {
                        let q = [c[0] + dx, c[1] + dy, c[2] + dz];
                        if !in_grid(q) {
                            continue;
                        }
                        if let Some(j) = lookup.get(&morton(q)) {
                            near.push(*j);
                            if dx.abs() <= 1 && dy.abs() <= 1 && dz.abs() <= 1 {
                                close += 1;
                            }
                        }
                    }
                }
            }
            if near.len() < 8 || close < 3 {
                return None;
            }
            let (_, axes, vals, m) = pca(near.iter().map(|j| vox.p[*j as usize]));
            let mut normal = axes[0];
            if oriented {
                let mut hint = [0.; 3];
                for j in &near {
                    hint = add(&hint, &vox.n[*j as usize], 1.);
                }
                if dot(&hint, &normal) < 0. {
                    normal = [-normal[0], -normal[1], -normal[2]];
                }
            }
            if !(norm(&normal) > 0.5) {
                return None;
            }
            Some((unit(&normal), (vals[0].max(0.) / m as f64).sqrt()))
        })
        .collect();
    let mut w = Work {
        p: vec![],
        n: vec![],
        rgb: vec![],
        count: vec![],
        ijk: vec![],
        key: vec![],
        index: KeyMap::default(),
        cell,
        oriented,
        noise: 0.,
        extent,
        lo,
        hi,
        source_points: finite.len(),
    };
    let mut rough = vec![];
    for (i, local) in locals.iter().enumerate() {
        let Some((normal, r)) = local else { continue };
        w.index.insert(vox.key[i], w.p.len() as u32);
        w.p.push(vox.p[i]);
        w.n.push(*normal);
        w.rgb.push(vox.rgb[i]);
        w.count.push(vox.count[i]);
        w.ijk.push(vox.ijk[i]);
        w.key.push(vox.key[i]);
        rough.push(*r);
    }
    if w.p.len() < 30 {
        return Err(format!("only {} voxels survive the density filter at cell size {cell:.4}; the cloud is too sparse", w.p.len()));
    }
    w.noise = quantile(&mut rough, 0.5);
    Ok(w)
}

fn scalar_size(kind: &str) -> Option<usize> {
    Some(match kind {
        "char" | "uchar" | "int8" | "uint8" => 1,
        "short" | "ushort" | "int16" | "uint16" => 2,
        "int" | "uint" | "float" | "int32" | "uint32" | "float32" => 4,
        "double" | "float64" => 8,
        _ => return None,
    })
}

fn scalar_at(bytes: &[u8], kind: &str) -> f64 {
    match kind {
        "char" | "int8" => bytes[0] as i8 as f64,
        "uchar" | "uint8" => bytes[0] as f64,
        "short" | "int16" => i16::from_le_bytes([bytes[0], bytes[1]]) as f64,
        "ushort" | "uint16" => u16::from_le_bytes([bytes[0], bytes[1]]) as f64,
        "int" | "int32" => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        "uint" | "uint32" => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        "float" | "float32" => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64,
        _ => f64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]]),
    }
}

const FIELDS: [&str; 9] = ["x", "y", "z", "nx", "ny", "nz", "red", "green", "blue"];

/// Read the vertex element of a PLY file (binary little-endian or ASCII). Normals and colours are optional.
pub fn read_ply(path: &Path) -> Result<Vec<DensePoint>, String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let marker = b"end_header";
    let at = data.windows(marker.len()).position(|w| w == marker).ok_or_else(|| format!("{}: not a PLY file (no end_header)", path.display()))?;
    let body_start = data[at..].iter().position(|b| *b == b'\n').map(|i| at + i + 1).ok_or("PLY header is not terminated")?;
    let header = String::from_utf8_lossy(&data[..at]);
    if !header.starts_with("ply") {
        return Err(format!("{}: not a PLY file", path.display()));
    }
    let mut binary = None;
    let mut vertices = None;
    let mut props: Vec<(String, String)> = vec![];
    let mut in_vertex = false;
    let mut elements = 0;
    for line in header.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["format", "binary_little_endian", ..] => binary = Some(true),
            ["format", "ascii", ..] => binary = Some(false),
            ["format", other, ..] => return Err(format!("PLY format {other} is not supported (binary_little_endian or ascii)")),
            ["element", name, count] => {
                elements += 1;
                in_vertex = *name == "vertex";
                if in_vertex {
                    if elements != 1 {
                        return Err("PLY vertex element must come first".into());
                    }
                    vertices = Some(count.parse::<usize>().map_err(|_| "PLY vertex count is not a number")?);
                }
            }
            ["property", "list", ..] if in_vertex => return Err("PLY vertex list properties are not supported".into()),
            ["property", kind, name] if in_vertex => {
                scalar_size(kind).ok_or_else(|| format!("PLY property type {kind} is not supported"))?;
                props.push((name.to_string(), kind.to_string()));
            }
            _ => {}
        }
    }
    let binary = binary.ok_or("PLY header has no format line")?;
    let count = vertices.ok_or("PLY file has no vertex element")?;
    let slot: Vec<Option<usize>> = props.iter().map(|(name, _)| FIELDS.iter().position(|f| f == name)).collect();
    if (0..3).any(|k| !slot.contains(&Some(k))) {
        return Err("PLY vertex element needs x, y and z".into());
    }
    let make = |v: [f64; 9]| DensePoint {
        xyz: [v[0] as f32, v[1] as f32, v[2] as f32],
        normal: [v[3] as f32, v[4] as f32, v[5] as f32],
        rgb: [v[6] as u8, v[7] as u8, v[8] as u8],
        sigma_m: 0.,
    };
    let blank = || {
        let mut v = [0.; 9];
        v[6..].fill(160.);
        v
    };
    if binary {
        let mut offsets = vec![];
        let mut stride = 0;
        for (_, kind) in &props {
            offsets.push(stride);
            stride += scalar_size(kind).unwrap_or(0);
        }
        let body = &data[body_start..];
        if body.len() < stride * count {
            return Err(format!("PLY body is truncated: {} bytes for {count} vertices of {stride} bytes", body.len()));
        }
        Ok(body[..stride * count]
            .par_chunks(stride)
            .map(|rec| {
                let mut v = blank();
                for (i, (_, kind)) in props.iter().enumerate() {
                    if let Some(s) = slot[i] {
                        v[s] = scalar_at(&rec[offsets[i]..], kind);
                    }
                }
                make(v)
            })
            .collect())
    } else {
        let text = String::from_utf8_lossy(&data[body_start..]);
        let mut out = Vec::with_capacity(count);
        for line in text.lines().take(count) {
            let mut v = blank();
            for (i, word) in line.split_whitespace().enumerate().take(props.len()) {
                if let Some(s) = slot[i] {
                    v[s] = word.parse::<f64>().map_err(|_| format!("PLY vertex value \"{word}\" is not a number"))?;
                }
            }
            out.push(make(v));
        }
        Ok(out)
    }
}
