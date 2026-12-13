//! Out-of-core octree tiler for point clouds: `sight tile`.
//!
//! Turns a binary PLY into an additive level-of-detail octree that a browser can stream with
//! HTTP Range requests. The on-disk format is specified in docs/tiles.md; `read_tileset` and
//! `decode_node` here are a second reader of it, used by the tests.
//!
//! Build, all stages parallel over rayon:
//!   1. bounds   stream the PLY in blocks, take the bounding box
//!   2. count    stream again, count points per cell of a 128^3 grid, cut the top of the octree
//!               into chunks of at most `chunk_points`
//!   3. scatter  stream again, write each point's compact record into its chunk's region of
//!               one temporary file
//!   4. build    per chunk, in memory: split to leaves of at most `node_points`, then bottom up
//!               every inner node takes one point per cell of its `grid`^3 lattice from its
//!               children (the one closest to the cell centre), so each point is stored once
//!   5. top      the same sampling over the chunk roots, then hierarchy and tileset.json
//! Memory is bounded by the block size, the chunks in flight (`memory_mb`) and the chunk roots.

use rayon::prelude::*;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

pub const TILESET_FILE: &str = "tileset.json";
pub const FORMAT_NAME: &str = "sight-tiles";
pub const FORMAT_VERSION: u32 = 1;

/// Integer lattice the octree is cut on: 2^24 steps across the root cube (f32 has 24 mantissa bits).
const COORD_BITS: u32 = 24;
/// Level of the counting grid that the chunks are cut from (128^3 cells).
const COUNT_LEVEL: u32 = 7;
const BLOCK_POINTS: u64 = 1 << 17;

#[derive(Clone, Debug, PartialEq)]
pub struct TileOptions {
    pub input: PathBuf,
    pub out: PathBuf,
    /// Keep normals, octahedral-encoded in 2 bytes per point.
    pub normals: bool,
    /// Point budget of a node: a cell with at most this many points is a leaf, and an inner node's sample is thinned to it.
    pub node_points: usize,
    /// Sampling lattice of an inner node, cells per axis (power of two, 16..=256).
    pub grid: u32,
    /// Largest subtree built in memory at once.
    pub chunk_points: usize,
    /// Payload files are closed once they pass this size.
    pub max_file_bytes: u64,
    /// Budget for the chunks built concurrently.
    pub memory_mb: usize,
    /// result.json to take scene hints from (default: next to the PLY).
    pub result: Option<PathBuf>,
}

impl TileOptions {
    pub fn new(input: impl Into<PathBuf>, out: impl Into<PathBuf>) -> TileOptions {
        TileOptions { input: input.into(), out: out.into(), normals: false, node_points: 65536, grid: 128, chunk_points: 1 << 20, max_file_bytes: 256 << 20, memory_mb: 1024, result: None }
    }
}

pub fn parse_args(flags: &indexmap::IndexMap<String, Option<String>>) -> Result<TileOptions, String> {
    let get = |k: &str| flags.get(k).and_then(|v| v.as_deref());
    let count = |k: &str| -> Result<Option<usize>, String> {
        match get(k) {
            Some(s) => s.parse::<usize>().map(Some).map_err(|_| format!("--{k} \"{s}\" is not a count")),
            None => Ok(None),
        }
    };
    let input = get("input").ok_or("sight tile: give --input <cloud.ply>")?;
    let out = get("out").ok_or("sight tile: give --out <dir>")?;
    let mut o = TileOptions::new(input, out);
    o.normals = flags.contains_key("normals");
    if let Some(v) = count("node-points")? {
        o.node_points = v;
    }
    if let Some(v) = count("grid")? {
        o.grid = v as u32;
    }
    if let Some(v) = count("chunk-points")? {
        o.chunk_points = v;
    }
    if let Some(v) = count("max-file-mb")? {
        o.max_file_bytes = (v as u64) << 20;
    }
    if let Some(v) = count("memory-mb")? {
        o.memory_mb = v;
    }
    o.result = get("result").map(PathBuf::from);
    Ok(o)
}

// ---------------------------------------------------------------------------------------------
// PLY input
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn parse(s: &str) -> Option<Scalar> {
        Some(match s {
            "char" | "int8" => Scalar::I8,
            "uchar" | "uint8" => Scalar::U8,
            "short" | "int16" => Scalar::I16,
            "ushort" | "uint16" => Scalar::U16,
            "int" | "int32" => Scalar::I32,
            "uint" | "uint32" => Scalar::U32,
            "float" | "float32" => Scalar::F32,
            "double" | "float64" => Scalar::F64,
            _ => return None,
        })
    }
    fn size(self) -> usize {
        match self {
            Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::F64 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Field {
    off: usize,
    ty: Scalar,
}

impl Field {
    #[inline]
    fn f64(self, rec: &[u8]) -> f64 {
        let b = &rec[self.off..];
        match self.ty {
            Scalar::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            Scalar::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            Scalar::I8 => b[0] as i8 as f64,
            Scalar::U8 => b[0] as f64,
            Scalar::I16 => i16::from_le_bytes([b[0], b[1]]) as f64,
            Scalar::U16 => u16::from_le_bytes([b[0], b[1]]) as f64,
            Scalar::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            Scalar::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        }
    }
    /// A colour channel as 0..=255: integers by their high byte, floats as 0..1.
    #[inline]
    fn color(self, rec: &[u8]) -> u8 {
        let b = &rec[self.off..];
        match self.ty {
            Scalar::U8 | Scalar::I8 => b[0],
            Scalar::U16 | Scalar::I16 => b[1],
            Scalar::F32 | Scalar::F64 => (self.f64(rec) * 255.0).round().clamp(0.0, 255.0) as u8,
            Scalar::I32 | Scalar::U32 => self.f64(rec).clamp(0.0, 255.0) as u8,
        }
    }
}

/// The vertex element of a binary little-endian PLY.
#[derive(Clone, Debug, PartialEq)]
pub struct PlyLayout {
    pub vertices: u64,
    pub data_offset: u64,
    pub stride: usize,
    xyz: [Field; 3],
    normal: Option<[Field; 3]>,
    rgb: Option<[Field; 3]>,
}

impl PlyLayout {
    pub fn has_normals(&self) -> bool {
        self.normal.is_some()
    }
    pub fn has_colors(&self) -> bool {
        self.rgb.is_some()
    }
}

pub fn read_ply_layout(path: &Path) -> Result<PlyLayout, String> {
    let err = |m: String| format!("{}: {m}", path.display());
    let mut file = File::open(path).map_err(|e| err(e.to_string()))?;
    let mut head = Vec::new();
    let mut buf = [0u8; 4096];
    let end = loop {
        let n = file.read(&mut buf).map_err(|e| err(e.to_string()))?;
        if n == 0 {
            return Err(err("not a PLY file: no end_header".into()));
        }
        head.extend_from_slice(&buf[..n]);
        if let Some(p) = head.windows(10).position(|w| w == b"end_header") {
            match head[p + 10..].iter().position(|&c| c == b'\n') {
                Some(nl) => break p + 10 + nl + 1,
                None => continue,
            }
        }
        if head.len() > 1 << 20 {
            return Err(err("not a PLY file: header is over 1 MB".into()));
        }
    };
    let text = String::from_utf8_lossy(&head[..end]).into_owned();
    let mut lines = text.lines().map(str::trim);
    if lines.next() != Some("ply") {
        return Err(err("not a PLY file".into()));
    }
    let mut format_ok = false;
    // (name, count, fixed stride or None when it has list properties, properties)
    let mut elements: Vec<(String, u64, Option<usize>, Vec<(String, Field)>)> = vec![];
    for line in lines {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            ["format", f, ..] => {
                if *f != "binary_little_endian" {
                    return Err(err(format!("PLY format {f} is not supported: write it as binary_little_endian")));
                }
                format_ok = true;
            }
            ["element", name, n] => {
                let n = n.parse::<u64>().map_err(|_| err(format!("bad element count \"{n}\"")))?;
                elements.push((name.to_string(), n, Some(0), vec![]));
            }
            ["property", "list", ..] => {
                if let Some(e) = elements.last_mut() {
                    e.2 = None;
                }
            }
            ["property", ty, name] => {
                let ty = Scalar::parse(ty).ok_or_else(|| err(format!("unknown property type \"{ty}\"")))?;
                let e = elements.last_mut().ok_or_else(|| err("property before any element".into()))?;
                if let Some(stride) = e.2.as_mut() {
                    e.3.push((name.to_string(), Field { off: *stride, ty }));
                    *stride += ty.size();
                }
            }
            _ => {}
        }
    }
    if !format_ok {
        return Err(err("PLY header has no format line".into()));
    }
    let mut data_offset = end as u64;
    for (name, n, stride, props) in &elements {
        if name != "vertex" {
            match stride {
                Some(s) => data_offset += n * *s as u64,
                None => return Err(err(format!("element \"{name}\" with list properties comes before the vertices"))),
            }
            continue;
        }
        let stride = stride.ok_or_else(|| err("vertex element has list properties".into()))?;
        let find = |names: &[&str]| props.iter().find(|(n, _)| names.contains(&n.as_str())).map(|(_, f)| *f);
        let three = |a: &[&str], b: &[&str], c: &[&str]| match (find(a), find(b), find(c)) {
            (Some(a), Some(b), Some(c)) => Some([a, b, c]),
            _ => None,
        };
        let xyz = three(&["x"], &["y"], &["z"]).ok_or_else(|| err("vertex element has no x, y, z".into()))?;
        let layout = PlyLayout {
            vertices: *n,
            data_offset,
            stride,
            xyz,
            normal: three(&["nx", "normal_x"], &["ny", "normal_y"], &["nz", "normal_z"]),
            rgb: three(&["red", "r", "diffuse_red"], &["green", "g", "diffuse_green"], &["blue", "b", "diffuse_blue"]),
        };
        let need = data_offset + layout.vertices * stride as u64;
        let have = file.metadata().map_err(|e| err(e.to_string()))?.len();
        if have < need {
            return Err(err(format!("truncated: {} vertices need {need} bytes, the file has {have}", layout.vertices)));
        }
        return Ok(layout);
    }
    Err(err("PLY has no vertex element".into()))
}

/// Runs `f(block index, records)` over the vertex records in parallel, `BLOCK_POINTS` at a time.
fn for_each_block<F>(path: &Path, ply: &PlyLayout, f: F) -> Result<(), String>
where
    F: Fn(u64, &[u8]) -> Result<(), String> + Sync,
{
    let blocks = ply.vertices.div_ceil(BLOCK_POINTS);
    (0..blocks).into_par_iter().try_for_each_init(
        || (None::<File>, Vec::<u8>::new()),
        |(file, buf), b| {
            if file.is_none() {
                *file = Some(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
            }
            let file = file.as_mut().unwrap();
            let first = b * BLOCK_POINTS;
            let n = BLOCK_POINTS.min(ply.vertices - first) as usize;
            buf.resize(n * ply.stride, 0);
            file.seek(SeekFrom::Start(ply.data_offset + first * ply.stride as u64)).and_then(|_| file.read_exact(buf)).map_err(|e| format!("{}: {e}", path.display()))?;
            f(b, buf)
        },
    )
}

// ---------------------------------------------------------------------------------------------
// Points, lattice, encoding
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Pt {
    xyz: [f32; 3],
    rgb: [u8; 3],
    oct: [u8; 2],
}

/// The root cube and the map from positions to its 2^24 integer lattice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cube {
    pub min: [f64; 3],
    pub size: f64,
}

impl Cube {
    #[inline]
    fn lattice(&self, p: &[f32; 3]) -> [u32; 3] {
        let k = (1u32 << COORD_BITS) as f64 / self.size;
        let q = |i: usize| (((p[i] as f64 - self.min[i]) * k) as i64).clamp(0, (1 << COORD_BITS) - 1) as u32;
        [q(0), q(1), q(2)]
    }
    /// Cube of the node at `level` whose integer cell is `cell`.
    pub fn node(&self, level: u32, cell: [u32; 3]) -> Cube {
        let size = self.size / (1u64 << level) as f64;
        Cube { min: [self.min[0] + cell[0] as f64 * size, self.min[1] + cell[1] as f64 * size, self.min[2] + cell[2] as f64 * size], size }
    }
}

#[inline]
fn child_cell(cell: [u32; 3], c: usize) -> [u32; 3] {
    [cell[0] * 2 + (c as u32 & 1), cell[1] * 2 + ((c as u32 >> 1) & 1), cell[2] * 2 + ((c as u32 >> 2) & 1)]
}

/// Octahedral normal in 2 bytes: each byte is round(v * 127) + 128, so 128 is zero and byte 0 is
/// never produced by a direction. (0, 0) means "no normal".
pub fn encode_normal(n: [f32; 3]) -> [u8; 2] {
    let s = n[0].abs() + n[1].abs() + n[2].abs();
    if !(s > 1e-12) || !s.is_finite() {
        return [0, 0];
    }
    let (mut x, mut y) = (n[0] / s, n[1] / s);
    if n[2] < 0.0 {
        let (ox, oy) = (x, y);
        x = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        y = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
    }
    [((x * 127.0).round() + 128.0) as u8, ((y * 127.0).round() + 128.0) as u8]
}

pub fn decode_normal(e: [u8; 2]) -> [f32; 3] {
    if e == [0, 0] {
        return [0.0; 3];
    }
    let x = (e[0] as f32 - 128.0) / 127.0;
    let y = (e[1] as f32 - 128.0) / 127.0;
    let z = 1.0 - x.abs() - y.abs();
    let t = (-z).max(0.0);
    let x = x + if x >= 0.0 { -t } else { t };
    let y = y + if y >= 0.0 { -t } else { t };
    let n = (x * x + y * y + z * z).sqrt();
    [x / n, y / n, z / n]
}

/// Payload of one node: u16 x, y, z per point, then r, g, b per point, then 2 normal bytes per point.
fn encode_node(points: &[Pt], cube: &Cube, normals: bool, out: &mut Vec<u8>) {
    let k = 65535.0 / cube.size;
    out.reserve(points.len() * if normals { 11 } else { 9 });
    for p in points {
        for a in 0..3 {
            let q = ((p.xyz[a] as f64 - cube.min[a]) * k).round().clamp(0.0, 65535.0) as u16;
            out.extend_from_slice(&q.to_le_bytes());
        }
    }
    for p in points {
        out.extend_from_slice(&p.rgb);
    }
    if normals {
        for p in points {
            out.extend_from_slice(&p.oct);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// In-memory subtree build
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Default)]
struct BuildNode {
    points: Vec<Pt>,
    children: Vec<(u8, BuildNode)>,
}

struct BuildCtx {
    cube: Cube,
    node_points: usize,
    grid_bits: u32,
}

impl BuildCtx {
    fn max_inner_level(&self) -> u32 {
        COORD_BITS - self.grid_bits
    }
}

fn partition_by<F: Fn(&Pt) -> bool>(pts: &mut [Pt], hi: F) -> usize {
    let (mut i, mut j) = (0, pts.len());
    while i < j {
        if hi(&pts[i]) {
            j -= 1;
            pts.swap(i, j);
        } else {
            i += 1;
        }
    }
    i
}

/// Reorders `pts` by octant at `level` and returns the 9 bounds of the 8 runs.
fn partition_octants(pts: &mut [Pt], cube: &Cube, level: u32) -> [usize; 9] {
    let s = COORD_BITS - 1 - level;
    let bit = |p: &Pt, a: usize| (cube.lattice(&p.xyz)[a] >> s) & 1 == 1;
    let mut b = [0usize; 9];
    b[8] = pts.len();
    b[4] = partition_by(pts, |p| bit(p, 2));
    for h in [0, 4] {
        b[h + 2] = b[h] + partition_by(&mut pts[b[h]..b[h + 4]], |p| bit(p, 1));
        for q in [h, h + 2] {
            b[q + 1] = b[q] + partition_by(&mut pts[b[q]..b[q + 2]], |p| bit(p, 0));
        }
    }
    b
}

thread_local! {
    static SLOTS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn mix(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^ (h >> 33)
}

/// Moves into `parent` one point per occupied cell of the parent's lattice: the one closest to
/// the cell centre. If that is over the node budget, cells are dropped by a hash of the cell, so
/// the choice does not depend on point order.
fn sample_children(ctx: &BuildCtx, level: u32, children: &mut [(u8, BuildNode)]) -> Vec<Pt> {
    let cell_shift = COORD_BITS - level - ctx.grid_bits;
    let half = ctx.grid_bits - 1;
    let half_mask = (1u32 << half) - 1;
    let slot_of = |l: [u32; 3]| -> usize { (((l[0] >> cell_shift) & half_mask) | (((l[1] >> cell_shift) & half_mask) << half) | (((l[2] >> cell_shift) & half_mask) << (2 * half))) as usize };
    // offset from the cell centre, in 1/256ths of a cell, doubled to stay integral
    let dist_of = |l: [u32; 3]| -> u64 {
        let mut d = 0u64;
        for a in 0..3 {
            let f = if cell_shift >= 8 { (l[a] >> (cell_shift - 8)) & 255 } else { (l[a] << (8 - cell_shift)) & 255 };
            let e = 2 * f as i64 - 255;
            d += (e * e) as u64;
        }
        d
    };
    let mut winners: Vec<Vec<u32>> = Vec::with_capacity(children.len());
    SLOTS.with(|slots| {
        let mut slots = slots.borrow_mut();
        slots.resize(1usize << (3 * half), u64::MAX);
        for (_, child) in children.iter() {
            for (j, p) in child.points.iter().enumerate() {
                let l = ctx.cube.lattice(&p.xyz);
                let key = (dist_of(l) << 32) | j as u64;
                let s = &mut slots[slot_of(l)];
                if key < *s {
                    *s = key;
                }
            }
            let mut w = Vec::new();
            for (j, p) in child.points.iter().enumerate() {
                let s = &mut slots[slot_of(ctx.cube.lattice(&p.xyz))];
                if *s as u32 == j as u32 && *s != u64::MAX {
                    w.push(j as u32);
                    *s = u64::MAX;
                }
            }
            winners.push(w);
        }
    });
    let total: usize = winners.iter().map(Vec::len).sum();
    if total > ctx.node_points {
        let hash_of = |p: &Pt| -> u64 {
            let l = ctx.cube.lattice(&p.xyz);
            let cell = ((l[0] >> cell_shift) as u64) | (((l[1] >> cell_shift) as u64) << 21) | (((l[2] >> cell_shift) as u64) << 42);
            mix(cell ^ ((level as u64) << 58))
        };
        let mut hashes: Vec<u64> = children.iter().zip(&winners).flat_map(|((_, child), w)| w.iter().map(|&j| hash_of(&child.points[j as usize]))).collect();
        let (_, cut, _) = hashes.select_nth_unstable(ctx.node_points);
        let cut = *cut;
        for ((_, child), w) in children.iter().zip(winners.iter_mut()) {
            w.retain(|&j| hash_of(&child.points[j as usize]) < cut);
        }
    }
    let mut parent = Vec::with_capacity(winners.iter().map(Vec::len).sum());
    for ((_, child), w) in children.iter_mut().zip(&winners) {
        if w.is_empty() {
            continue;
        }
        let mut next = 0;
        let mut kept = 0;
        for j in 0..child.points.len() {
            if next < w.len() && w[next] as usize == j {
                parent.push(child.points[j]);
                next += 1;
            } else {
                child.points[kept] = child.points[j];
                kept += 1;
            }
        }
        child.points.truncate(kept);
        child.points.shrink_to_fit();
    }
    parent
}

fn drop_empty(children: &mut Vec<(u8, BuildNode)>) {
    children.retain(|(_, c)| !c.points.is_empty() || !c.children.is_empty());
}

fn build_subtree(ctx: &BuildCtx, pts: &mut [Pt], level: u32) -> BuildNode {
    if pts.len() <= ctx.node_points || level >= ctx.max_inner_level() {
        return BuildNode { points: pts.to_vec(), children: vec![] };
    }
    let b = partition_octants(pts, &ctx.cube, level);
    let mut parts: Vec<(u8, &mut [Pt])> = Vec::with_capacity(8);
    let mut rest = pts;
    for c in 0..8 {
        let (head, tail) = rest.split_at_mut(b[c + 1] - b[c]);
        rest = tail;
        if !head.is_empty() {
            parts.push((c as u8, head));
        }
    }
    let mut children: Vec<(u8, BuildNode)> = parts.into_par_iter().map(|(c, part)| (c, build_subtree(ctx, part, level + 1))).collect();
    let points = sample_children(ctx, level, &mut children);
    drop_empty(&mut children);
    BuildNode { points, children }
}

// ---------------------------------------------------------------------------------------------
// Hierarchy
// ---------------------------------------------------------------------------------------------

/// A node as it is laid out on disk.
#[derive(Clone, Debug, Default)]
struct MetaNode {
    points: u64,
    spacing: f64,
    file: u32,
    offset: u64,
    children: Vec<(u8, MetaNode)>,
}

/// Typical distance between neighbouring points of a node. An inner node has one point per
/// lattice cell, so that is the cell size. A leaf holds whatever is left in its cube: with `n`
/// points over `c` occupied cells of size `h` on a surface, about h * sqrt(c / n).
fn node_spacing(ctx: &BuildCtx, points: &[Pt], level: u32, leaf: bool) -> f64 {
    let h = ctx.cube.size / (1u64 << (level + ctx.grid_bits)) as f64;
    if !leaf || points.is_empty() || level > ctx.max_inner_level() {
        return h;
    }
    let shift = COORD_BITS - level - ctx.grid_bits;
    let mask = (1u32 << ctx.grid_bits) - 1;
    let mut keys: Vec<u32> = points
        .iter()
        .map(|p| {
            let l = ctx.cube.lattice(&p.xyz);
            ((l[0] >> shift) & mask) | (((l[1] >> shift) & mask) << ctx.grid_bits) | (((l[2] >> shift) & mask) << (2 * ctx.grid_bits))
        })
        .collect();
    keys.sort_unstable();
    keys.dedup();
    h * (keys.len() as f64 / points.len() as f64).sqrt()
}

/// Encodes every node under `node` (not `node` itself) breadth first into `out`; offsets are relative to `out`.
fn encode_descendants(ctx: &BuildCtx, node: &BuildNode, level: u32, cell: [u32; 3], normals: bool, out: &mut Vec<u8>) -> Vec<(u8, MetaNode)> {
    // breadth-first over (node, level, cell, path of child indices from `node`)
    let mut metas: Vec<(u8, MetaNode)> = vec![];
    let mut queue: std::collections::VecDeque<(&BuildNode, u32, [u32; 3], Vec<usize>)> = std::collections::VecDeque::new();
    queue.push_back((node, level, cell, vec![]));
    while let Some((n, lv, cl, path)) = queue.pop_front() {
        for (i, (c, child)) in n.children.iter().enumerate() {
            let ccell = child_cell(cl, *c as usize);
            let offset = out.len() as u64;
            encode_node(&child.points, &ctx.cube.node(lv + 1, ccell), normals, out);
            let spacing = node_spacing(ctx, &child.points, lv + 1, child.children.is_empty());
            let meta = MetaNode { points: child.points.len() as u64, spacing, file: 0, offset, children: Vec::with_capacity(child.children.len()) };
            let mut slot = &mut metas;
            for &k in &path {
                slot = &mut slot[k].1.children;
            }
            slot.push((*c, meta));
            let mut p = path.clone();
            p.push(i);
            queue.push_back((child, lv + 1, ccell, p));
        }
    }
    metas
}

fn shift_meta(nodes: &mut [(u8, MetaNode)], file: u32, base: u64) {
    for (_, n) in nodes {
        n.file = file;
        n.offset += base;
        shift_meta(&mut n.children, file, base);
    }
}

/// Top of the octree, above the chunks.
enum Top {
    Inner { children: Vec<(u8, Top)> },
    Chunk { id: usize },
}

struct ChunkInfo {
    level: u32,
    cell: [u32; 3],
    points: u64,
}

struct PayloadWriter {
    dir: PathBuf,
    max_file_bytes: u64,
    files: Vec<(String, u64)>,
    current: Option<File>,
}

impl PayloadWriter {
    fn append(&mut self, bytes: &[u8]) -> Result<(u32, u64), String> {
        let full = self.files.last().map_or(true, |(_, len)| *len > 0 && *len + bytes.len() as u64 > self.max_file_bytes);
        if self.current.is_none() || full {
            let name = format!("data-{:03}.bin", self.files.iter().filter(|(n, _)| n.starts_with("data-")).count());
            let path = self.dir.join(&name);
            self.current = Some(File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?);
            self.files.push((name, 0));
        }
        let idx = self.files.len() - 1;
        let offset = self.files[idx].1;
        self.current.as_mut().unwrap().write_all(bytes).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        self.files[idx].1 += bytes.len() as u64;
        Ok((idx as u32, offset))
    }
}

#[cfg(windows)]
fn write_at(file: &File, buf: &[u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut buf = buf;
    while !buf.is_empty() {
        let n = file.seek_write(buf, offset)?;
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn write_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut buf = buf;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

/// Peak resident memory of this process, where the platform tells us.
pub fn peak_memory_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Counters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(process: *mut std::ffi::c_void, counters: *mut Counters, cb: u32) -> i32;
        }
        let mut c: Counters = unsafe { std::mem::zeroed() };
        c.cb = std::mem::size_of::<Counters>() as u32;
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        return (ok != 0).then_some(c.peak_working_set_size as u64);
    }
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
        let kb = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
        return Some(kb * 1024);
    }
    #[allow(unreachable_code)]
    None
}

/// Viewer hints from the engine's result.json, passed through as found: `up`, `focus`, `radius`
/// and friends at the top level or under `view`, `viewer`, `scene` or `geometry`.
fn scene_hints(opts: &TileOptions) -> Option<Value> {
    const KEYS: [&str; 8] = ["up", "focus", "radius", "center", "transform", "scale", "units", "frame"];
    let mut candidates: Vec<PathBuf> = vec![];
    if let Some(p) = &opts.result {
        candidates.push(p.clone());
    } else {
        let dir = opts.input.parent().map(Path::to_path_buf).unwrap_or_default();
        candidates.push(dir.join(crate::auto::RESULT_FILE));
        if let Some(stem) = opts.input.file_stem().and_then(|s| s.to_str()) {
            for suffix in ["-dense", "-sparse", "_dense", "_sparse"] {
                if let Some(base) = stem.strip_suffix(suffix) {
                    candidates.push(dir.join(format!("{base}-result.json")));
                }
            }
            candidates.push(dir.join(format!("{stem}.result.json")));
        }
    }
    let v: Value = candidates.iter().find_map(|p| serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok())?;
    let mut out = serde_json::Map::new();
    let scopes = [Some(&v), v.get("view"), v.get("viewer"), v.get("scene"), v.get("geometry")];
    for scope in scopes.into_iter().flatten() {
        for k in KEYS {
            if let Some(x) = scope.get(k) {
                if !x.is_null() && !out.contains_key(k) {
                    out.insert(k.to_string(), x.clone());
                }
            }
        }
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

// ---------------------------------------------------------------------------------------------
// The tiler
// ---------------------------------------------------------------------------------------------

fn io_err(path: &Path) -> impl Fn(std::io::Error) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

pub fn tile(opts: &TileOptions) -> Result<Value, String> {
    let t_start = Instant::now();
    if !opts.grid.is_power_of_two() || !(16..=256).contains(&opts.grid) {
        return Err("--grid must be a power of two from 16 to 256".into());
    }
    if opts.node_points < 64 {
        return Err("--node-points must be at least 64".into());
    }
    let grid_bits = opts.grid.trailing_zeros();
    let chunk_points = opts.chunk_points.max(opts.node_points) as u64;
    let ply = read_ply_layout(&opts.input)?;
    let input_bytes = std::fs::metadata(&opts.input).map_err(io_err(&opts.input))?.len();
    let normals = opts.normals && ply.has_normals();
    std::fs::create_dir_all(&opts.out).map_err(io_err(&opts.out))?;
    let mut seconds = serde_json::Map::new();
    let mut lap = Instant::now();
    let mut mark = |name: &str, lap: &mut Instant| {
        seconds.insert(name.into(), json!((lap.elapsed().as_secs_f64() * 1000.0).round() / 1000.0));
        *lap = Instant::now();
    };
    let finite = |rec: &[u8]| -> Option<[f32; 3]> {
        let p = [ply.xyz[0].f64(rec) as f32, ply.xyz[1].f64(rec) as f32, ply.xyz[2].f64(rec) as f32];
        (p[0].is_finite() && p[1].is_finite() && p[2].is_finite()).then_some(p)
    };

    // 1. bounds
    let bounds = std::sync::Mutex::new(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]));
    for_each_block(&opts.input, &ply, |_, recs| {
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for rec in recs.chunks_exact(ply.stride) {
            if let Some(p) = finite(rec) {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
        }
        let mut b = bounds.lock().unwrap();
        for a in 0..3 {
            b.0[a] = b.0[a].min(lo[a]);
            b.1[a] = b.1[a].max(hi[a]);
        }
        Ok(())
    })?;
    let (lo, hi) = bounds.into_inner().unwrap();
    if !(lo[0] <= hi[0]) {
        return Err(format!("{}: no finite points", opts.input.display()));
    }
    let extent = (0..3).map(|a| hi[a] as f64 - lo[a] as f64).fold(0.0f64, f64::max);
    let size = if extent > 0.0 { extent * (1.0 + 1e-6) } else { 1.0 };
    let cube = Cube { min: [0, 1, 2].map(|a| (lo[a] as f64 + hi[a] as f64) / 2.0 - size / 2.0), size };
    mark("bounds", &mut lap);

    // 2. count per cell of the 128^3 grid, then cut the top of the tree into chunks
    let cl = COUNT_LEVEL;
    let cells = 1usize << (3 * cl);
    let cell_of = |l: [u32; 3]| -> usize {
        let s = COORD_BITS - cl;
        ((l[0] >> s) as usize) | (((l[1] >> s) as usize) << cl) | (((l[2] >> s) as usize) << (2 * cl))
    };
    let counts: Vec<AtomicU32> = (0..cells).map(|_| AtomicU32::new(0)).collect();
    for_each_block(&opts.input, &ply, |_, recs| {
        for rec in recs.chunks_exact(ply.stride) {
            if let Some(p) = finite(rec) {
                counts[cell_of(cube.lattice(&p))].fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    })?;
    // pyramid[l][cell] = points in the level-l node
    let mut pyramid: Vec<Vec<u64>> = vec![counts.iter().map(|c| c.load(Ordering::Relaxed) as u64).collect()];
    drop(counts);
    for l in (0..cl).rev() {
        let fine = &pyramid[0];
        let (n, fb) = (1usize << l, l + 1);
        let mut coarse = vec![0u64; n * n * n];
        for z in 0..n * 2 {
            for y in 0..n * 2 {
                for x in 0..n * 2 {
                    coarse[(x / 2) | ((y / 2) << l) | ((z / 2) << (2 * l))] += fine[x | (y << fb) | (z << (2 * fb))];
                }
            }
        }
        pyramid.insert(0, coarse);
    }
    let total: u64 = pyramid[0][0];
    let mut chunks: Vec<ChunkInfo> = vec![];
    let mut chunk_of_cell = vec![u32::MAX; cells];
    fn cut(pyramid: &[Vec<u64>], level: u32, cell: [u32; 3], cap: u64, chunks: &mut Vec<ChunkInfo>, chunk_of_cell: &mut [u32]) -> Option<Top> {
        let n = pyramid[level as usize][(cell[0] as usize) | ((cell[1] as usize) << level) | ((cell[2] as usize) << (2 * level))];
        if n == 0 {
            return None;
        }
        if n <= cap || level == COUNT_LEVEL {
            let id = chunks.len();
            chunks.push(ChunkInfo { level, cell, points: n });
            let (span, s) = (1u32 << (COUNT_LEVEL - level), COUNT_LEVEL - level);
            for z in 0..span {
                for y in 0..span {
                    for x in 0..span {
                        let (cx, cy, cz) = (((cell[0] << s) + x) as usize, ((cell[1] << s) + y) as usize, ((cell[2] << s) + z) as usize);
                        chunk_of_cell[cx | (cy << COUNT_LEVEL) | (cz << (2 * COUNT_LEVEL))] = id as u32;
                    }
                }
            }
            return Some(Top::Chunk { id });
        }
        let children = (0..8).filter_map(|c| cut(pyramid, level + 1, child_cell(cell, c), cap, chunks, chunk_of_cell).map(|t| (c as u8, t))).collect();
        Some(Top::Inner { children })
    }
    let top = cut(&pyramid, 0, [0; 3], chunk_points, &mut chunks, &mut chunk_of_cell).ok_or("no points")?;
    drop(pyramid);
    mark("count", &mut lap);

    // 3. scatter compact records into one temporary file, a contiguous region per chunk
    let rec_len = if normals { 17usize } else { 15 };
    let mut chunk_base = Vec::with_capacity(chunks.len());
    let mut acc = 0u64;
    for c in &chunks {
        chunk_base.push(acc);
        acc += c.points * rec_len as u64;
    }
    let tmp_path = opts.out.join("tiling.tmp");
    let tmp = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&tmp_path).map_err(io_err(&tmp_path))?;
    tmp.set_len(acc).map_err(io_err(&tmp_path))?;
    let cursors: Vec<AtomicU64> = chunks.iter().map(|_| AtomicU64::new(0)).collect();
    let scatter = for_each_block(&opts.input, &ply, |_, recs| {
        let mut ids: Vec<u32> = Vec::with_capacity(recs.len() / ply.stride);
        let mut pts: Vec<[f32; 3]> = Vec::with_capacity(ids.capacity());
        let mut per: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
        for rec in recs.chunks_exact(ply.stride) {
            match finite(rec) {
                Some(p) => {
                    let id = chunk_of_cell[cell_of(cube.lattice(&p))];
                    *per.entry(id).or_insert(0) += 1;
                    ids.push(id);
                    pts.push(p);
                }
                None => {
                    ids.push(u32::MAX);
                    pts.push([0.0; 3]);
                }
            }
        }
        // local offsets per chunk, then fill and flush each run
        let mut start: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
        let mut at = 0usize;
        for (id, n) in &per {
            start.insert(*id, at);
            at += n * rec_len;
        }
        let mut buf = vec![0u8; at];
        let mut fill = start.clone();
        for (i, rec) in recs.chunks_exact(ply.stride).enumerate() {
            if ids[i] == u32::MAX {
                continue;
            }
            let o = fill.get_mut(&ids[i]).unwrap();
            let dst = &mut buf[*o..*o + rec_len];
            *o += rec_len;
            for a in 0..3 {
                dst[a * 4..a * 4 + 4].copy_from_slice(&pts[i][a].to_le_bytes());
            }
            if let Some(c) = &ply.rgb {
                dst[12] = c[0].color(rec);
                dst[13] = c[1].color(rec);
                dst[14] = c[2].color(rec);
            } else {
                dst[12..15].copy_from_slice(&[200, 200, 200]);
            }
            if normals {
                let n = ply.normal.as_ref().unwrap();
                dst[15..17].copy_from_slice(&encode_normal([n[0].f64(rec) as f32, n[1].f64(rec) as f32, n[2].f64(rec) as f32]));
            }
        }
        for (id, n) in &per {
            let bytes = n * rec_len;
            let pos = cursors[*id as usize].fetch_add(bytes as u64, Ordering::Relaxed);
            let s = start[id];
            write_at(&tmp, &buf[s..s + bytes], chunk_base[*id as usize] + pos).map_err(io_err(&tmp_path))?;
        }
        Ok(())
    });
    if let Err(e) = scatter {
        drop(tmp);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    mark("scatter", &mut lap);

    // 4. build chunk subtrees in batches that fit the memory budget; write them in chunk order
    let ctx = BuildCtx { cube, node_points: opts.node_points, grid_bits };
    let batch_points = ((opts.memory_mb as u64) << 20) / 64;
    let mut writer = PayloadWriter { dir: opts.out.clone(), max_file_bytes: opts.max_file_bytes.max(1), files: vec![("top.bin".into(), 0)], current: None };
    // per chunk: its root's points (still open to sampling from above) and its finished descendants
    let mut roots: Vec<Option<(Vec<Pt>, Vec<(u8, MetaNode)>)>> = Vec::with_capacity(chunks.len());
    let mut next = 0;
    let built: Result<(), String> = (|| {
        while next < chunks.len() {
            let mut end = next;
            let mut sum = 0u64;
            while end < chunks.len() && (end == next || sum + chunks[end].points <= batch_points) {
                sum += chunks[end].points;
                end += 1;
            }
            let batch: Vec<Result<(Vec<Pt>, Vec<(u8, MetaNode)>, Vec<u8>), String>> = (next..end)
                .into_par_iter()
                .map(|id| {
                    let c = &chunks[id];
                    let mut raw = vec![0u8; c.points as usize * rec_len];
                    read_at(&tmp, &mut raw, chunk_base[id]).map_err(io_err(&tmp_path))?;
                    let mut pts: Vec<Pt> = raw
                        .chunks_exact(rec_len)
                        .map(|r| Pt {
                            xyz: [f32::from_le_bytes([r[0], r[1], r[2], r[3]]), f32::from_le_bytes([r[4], r[5], r[6], r[7]]), f32::from_le_bytes([r[8], r[9], r[10], r[11]])],
                            rgb: [r[12], r[13], r[14]],
                            oct: if normals { [r[15], r[16]] } else { [0, 0] },
                        })
                        .collect();
                    drop(raw);
                    // the scatter wrote this chunk's points in whatever order its threads got there: fix the order, so the output is reproducible
                    pts.sort_unstable_by_key(|p| (p.xyz.map(f32::to_bits), p.rgb, p.oct));
                    let mut node = build_subtree(&ctx, &mut pts, c.level);
                    drop(pts);
                    let mut bytes = Vec::new();
                    let metas = encode_descendants(&ctx, &node, c.level, c.cell, normals, &mut bytes);
                    Ok((std::mem::take(&mut node.points), metas, bytes))
                })
                .collect();
            for r in batch {
                let (points, mut metas, bytes) = r?;
                if !bytes.is_empty() {
                    let (file, base) = writer.append(&bytes)?;
                    shift_meta(&mut metas, file, base);
                }
                roots.push(Some((points, metas)));
            }
            next = end;
        }
        Ok(())
    })();
    drop(tmp);
    let _ = std::fs::remove_file(&tmp_path);
    built?;
    writer.current = None;
    mark("build", &mut lap);

    // 5. the top of the tree samples from the chunk roots; its nodes and the roots go to top.bin
    fn assemble(t: &Top, level: u32, cell: [u32; 3], ctx: &BuildCtx, normals: bool, roots: &mut [Option<(Vec<Pt>, Vec<(u8, MetaNode)>)>], top_nodes: &mut Vec<(u32, [u32; 3], Vec<Pt>)>) -> (usize, Vec<(u8, TopMeta)>, Option<Vec<(u8, MetaNode)>>) {
        match t {
            Top::Chunk { id } => {
                let (points, metas) = roots[*id].take().unwrap();
                top_nodes.push((level, cell, points));
                (top_nodes.len() - 1, vec![], Some(metas))
            }
            Top::Inner { children } => {
                let mut kids: Vec<(u8, TopMeta)> = vec![];
                let mut sample_from: Vec<(u8, BuildNode)> = vec![];
                for (c, child) in children {
                    let (idx, sub, metas) = assemble(child, level + 1, child_cell(cell, *c as usize), ctx, normals, roots, top_nodes);
                    sample_from.push((*c, BuildNode { points: std::mem::take(&mut top_nodes[idx].2), children: vec![] }));
                    kids.push((*c, TopMeta { idx, children: sub, below: metas }));
                }
                let points = sample_children(ctx, level, &mut sample_from);
                for ((_, k), (_, n)) in kids.iter().zip(sample_from) {
                    top_nodes[k.idx].2 = n.points;
                }
                top_nodes.push((level, cell, points));
                (top_nodes.len() - 1, kids, None)
            }
        }
    }
    let mut top_nodes: Vec<(u32, [u32; 3], Vec<Pt>)> = vec![];
    let (root_idx, root_kids, root_below) = assemble(&top, 0, [0; 3], &ctx, normals, &mut roots, &mut top_nodes);
    let root_meta = TopMeta { idx: root_idx, children: root_kids, below: root_below };

    // top.bin, breadth first from the root
    let mut top_bytes: Vec<u8> = Vec::new();
    let mut top_offsets = vec![0u64; top_nodes.len()];
    {
        let mut queue: std::collections::VecDeque<&TopMeta> = std::collections::VecDeque::new();
        queue.push_back(&root_meta);
        while let Some(m) = queue.pop_front() {
            let (level, cell, points) = &top_nodes[m.idx];
            top_offsets[m.idx] = top_bytes.len() as u64;
            encode_node(points, &cube.node(*level, *cell), normals, &mut top_bytes);
            for (_, k) in &m.children {
                queue.push_back(k);
            }
        }
    }
    let top_path = opts.out.join("top.bin");
    std::fs::write(&top_path, &top_bytes).map_err(io_err(&top_path))?;
    writer.files[0].1 = top_bytes.len() as u64;
    fn to_meta(m: TopMeta, ctx: &BuildCtx, top_nodes: &[(u32, [u32; 3], Vec<Pt>)], top_offsets: &[u64]) -> MetaNode {
        let mut children: Vec<(u8, MetaNode)> = m.children.into_iter().map(|(c, k)| (c, to_meta(k, ctx, top_nodes, top_offsets))).collect();
        if let Some(below) = m.below {
            children.extend(below);
        }
        let (level, _, points) = &top_nodes[m.idx];
        MetaNode { points: points.len() as u64, spacing: node_spacing(ctx, points, *level, children.is_empty()), file: 0, offset: top_offsets[m.idx], children }
    }
    let mut root = to_meta(root_meta, &ctx, &top_nodes, &top_offsets);
    drop(top_nodes);
    fn prune(n: &mut MetaNode) {
        for (_, c) in &mut n.children {
            prune(c);
        }
        n.children.retain(|(_, c)| c.points > 0 || !c.children.is_empty());
    }
    prune(&mut root);

    // hierarchy, breadth first
    let bpp = if normals { 11u64 } else { 9 };
    let (mut child_mask, mut n_points, mut n_file, mut n_offset, mut n_spacing) = (vec![], vec![], vec![], vec![], vec![]);
    let mut depth = 0u32;
    {
        let mut queue: std::collections::VecDeque<(&MetaNode, u32)> = std::collections::VecDeque::new();
        queue.push_back((&root, 0));
        while let Some((n, level)) = queue.pop_front() {
            depth = depth.max(level);
            child_mask.push(n.children.iter().fold(0u32, |m, (c, _)| m | (1 << c)));
            n_points.push(n.points);
            n_file.push(n.file);
            n_offset.push(n.offset);
            n_spacing.push(n.spacing as f32);
            let mut kids: Vec<&(u8, MetaNode)> = n.children.iter().collect();
            kids.sort_by_key(|(c, _)| *c);
            for (_, k) in kids {
                queue.push_back((k, level + 1));
            }
        }
    }
    let stored: u64 = n_points.iter().sum();
    if stored != total {
        return Err(format!("internal error: {stored} points stored of {total} read"));
    }
    let output_bytes: u64 = writer.files.iter().map(|(_, len)| *len).sum();
    let spacing: Vec<f64> = (0..=depth).map(|l| cube.size / opts.grid as f64 / (1u64 << l) as f64).collect();
    let mut tileset = json!({
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "generator": format!("sight {}", env!("CARGO_PKG_VERSION")),
        "lod": "additive",
        "points": total,
        "bounds": { "min": lo, "max": hi },
        "cube": { "min": cube.min, "size": cube.size },
        "grid": opts.grid,
        "nodePoints": opts.node_points,
        "spacing": spacing,
        "encoding": { "position": "u16", "color": "rgb8", "colorSpace": "srgb", "normal": if normals { json!("oct16") } else { Value::Null }, "bytesPerPoint": bpp },
        "files": writer.files.iter().map(|(name, len)| json!({ "name": name, "bytes": len })).collect::<Vec<_>>(),
        "nodes": { "count": n_points.len(), "order": "breadth-first", "childMask": child_mask, "points": n_points, "file": n_file, "offset": n_offset, "spacing": n_spacing },
        "source": { "file": opts.input.file_name().map(|s| s.to_string_lossy().into_owned()), "bytes": input_bytes, "vertices": ply.vertices },
    });
    if let Some(scene) = scene_hints(opts) {
        tileset["scene"] = scene;
    }
    let tileset_path = opts.out.join(TILESET_FILE);
    let text = serde_json::to_string(&tileset).map_err(|e| e.to_string())?;
    std::fs::write(&tileset_path, &text).map_err(io_err(&tileset_path))?;
    mark("top", &mut lap);
    let wall = t_start.elapsed().as_secs_f64();
    Ok(json!({
        "ok": true,
        "tileset": tileset_path.to_string_lossy(),
        "lod": "additive",
        "points": total,
        "droppedNonFinite": ply.vertices - total,
        "nodes": child_mask.len(),
        "levels": depth + 1,
        "chunks": chunks.len(),
        "normals": normals,
        "files": writer.files.len(),
        "inputBytes": input_bytes,
        "outputBytes": output_bytes + text.len() as u64,
        "hierarchyBytes": text.len(),
        "wallSeconds": (wall * 1000.0).round() / 1000.0,
        "pointsPerSecond": (total as f64 / wall).round(),
        "stageSeconds": seconds,
        "threads": rayon::current_num_threads(),
        "peakMemoryBytes": peak_memory_bytes(),
    }))
}

struct TopMeta {
    idx: usize,
    children: Vec<(u8, TopMeta)>,
    below: Option<Vec<(u8, MetaNode)>>,
}

// ---------------------------------------------------------------------------------------------
// Reader (the format as a second implementation sees it)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct TileNode {
    pub level: u32,
    pub cell: [u32; 3],
    pub points: u64,
    pub file: usize,
    pub offset: u64,
    pub byte_length: u64,
    pub spacing: f64,
    pub child_mask: u8,
    /// Index of the first child; the others follow in ascending octant order.
    pub first_child: usize,
    pub parent: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tileset {
    pub dir: PathBuf,
    pub json: Value,
    pub cube: Cube,
    pub points: u64,
    pub bytes_per_point: u64,
    pub has_normals: bool,
    pub files: Vec<(String, u64)>,
    pub nodes: Vec<TileNode>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodedNode {
    pub xyz: Vec<[f32; 3]>,
    pub rgb: Vec<[u8; 3]>,
    pub normal: Vec<[f32; 3]>,
}

pub fn read_tileset(dir: &Path) -> Result<Tileset, String> {
    let path = dir.join(TILESET_FILE);
    let json: Value = serde_json::from_str(&std::fs::read_to_string(&path).map_err(io_err(&path))?).map_err(|e| format!("{}: {e}", path.display()))?;
    if json["format"] != FORMAT_NAME || json["version"] != FORMAT_VERSION {
        return Err(format!("{}: not a {FORMAT_NAME} version {FORMAT_VERSION} tile set", path.display()));
    }
    let bad = |what: &str| format!("{}: missing or invalid {what}", path.display());
    let f3 = |v: &Value| -> Option<[f64; 3]> { Some([v.get(0)?.as_f64()?, v.get(1)?.as_f64()?, v.get(2)?.as_f64()?]) };
    let cube = Cube { min: f3(&json["cube"]["min"]).ok_or_else(|| bad("cube.min"))?, size: json["cube"]["size"].as_f64().ok_or_else(|| bad("cube.size"))? };
    let bytes_per_point = json["encoding"]["bytesPerPoint"].as_u64().ok_or_else(|| bad("encoding.bytesPerPoint"))?;
    let has_normals = json["encoding"]["normal"] == "oct16";
    let files: Vec<(String, u64)> = json["files"].as_array().ok_or_else(|| bad("files"))?.iter().filter_map(|f| Some((f["name"].as_str()?.to_string(), f["bytes"].as_u64()?))).collect();
    let column = |k: &str| -> Result<Vec<u64>, String> { json["nodes"][k].as_array().ok_or_else(|| bad(k))?.iter().map(|v| v.as_u64().ok_or_else(|| bad(k))).collect() };
    let (mask, points, file, offset) = (column("childMask")?, column("points")?, column("file")?, column("offset")?);
    let spacing: Vec<f64> = json["nodes"]["spacing"].as_array().ok_or_else(|| bad("spacing"))?.iter().filter_map(Value::as_f64).collect();
    let n = mask.len();
    if spacing.len() != n || points.len() != n || file.len() != n || offset.len() != n || json["nodes"]["count"].as_u64() != Some(n as u64) || n == 0 {
        return Err(bad("nodes"));
    }
    let mut nodes: Vec<TileNode> = (0..n)
        .map(|i| TileNode { level: 0, cell: [0; 3], points: points[i], file: file[i] as usize, offset: offset[i], byte_length: points[i] * bytes_per_point, spacing: spacing[i], child_mask: mask[i] as u8, first_child: 0, parent: None })
        .collect();
    let mut next = 1;
    for i in 0..n {
        nodes[i].first_child = next;
        let (level, cell) = (nodes[i].level, nodes[i].cell);
        for c in 0..8 {
            if nodes[i].child_mask & (1 << c) != 0 {
                let k = nodes.get_mut(next).ok_or_else(|| bad("nodes.childMask"))?;
                k.level = level + 1;
                k.cell = child_cell(cell, c);
                k.parent = Some(i);
                next += 1;
            }
        }
    }
    if next != n {
        return Err(bad("nodes.childMask"));
    }
    Ok(Tileset { dir: dir.to_path_buf(), cube, points: json["points"].as_u64().ok_or_else(|| bad("points"))?, bytes_per_point, has_normals, files, nodes, json })
}

pub fn decode_node(ts: &Tileset, index: usize) -> Result<DecodedNode, String> {
    let node = &ts.nodes[index];
    let path = ts.dir.join(&ts.files[node.file].0);
    let file = File::open(&path).map_err(io_err(&path))?;
    let mut buf = vec![0u8; node.byte_length as usize];
    read_at(&file, &mut buf, node.offset).map_err(io_err(&path))?;
    let n = node.points as usize;
    let c = ts.cube.node(node.level, node.cell);
    let mut out = DecodedNode::default();
    for i in 0..n {
        let q = |a: usize| u16::from_le_bytes([buf[i * 6 + a * 2], buf[i * 6 + a * 2 + 1]]) as f64;
        out.xyz.push([0, 1, 2].map(|a| (c.min[a] + q(a) / 65535.0 * c.size) as f32));
        out.rgb.push([buf[n * 6 + i * 3], buf[n * 6 + i * 3 + 1], buf[n * 6 + i * 3 + 2]]);
        if ts.has_normals {
            out.normal.push(decode_normal([buf[n * 9 + i * 2], buf[n * 9 + i * 2 + 1]]));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_types::{write_ply, DensePoint};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }
    }

    /// Two crossing wavy sheets and a dense blob; the colour is the point's index, so every point is identifiable.
    fn cloud(n: usize) -> Vec<DensePoint> {
        let mut r = Rng(7);
        (0..n)
            .map(|i| {
                let (u, v) = (r.next() * 8.0 - 4.0, r.next() * 6.0 - 3.0);
                let xyz = match i % 5 {
                    0 | 1 => [u, (u * 1.3).sin() * 0.4 + (v * 0.9).cos() * 0.3, v],
                    2 | 3 => [u * 0.5, v, (u * 2.0).cos() * 0.2 + 1.0],
                    _ => [2.0 + r.next() * 0.05, 1.0 + r.next() * 0.05, -1.0 + r.next() * 0.05],
                };
                let nz = r.next() * 2.0 - 1.0;
                let a = r.next() * 6.283;
                let s = (1.0 - nz * nz).sqrt();
                DensePoint { xyz, normal: [s * a.cos(), s * a.sin(), nz], rgb: [(i & 255) as u8, ((i >> 8) & 255) as u8, ((i >> 16) & 255) as u8], sigma_m: 0.0 }
            })
            .collect()
    }

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sight-tiles-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn small_opts(dir: &Path, sub: &str) -> TileOptions {
        let mut o = TileOptions::new(dir.join("cloud.ply"), dir.join(sub));
        o.node_points = 1500;
        o.grid = 32;
        o.chunk_points = 9000;
        o.max_file_bytes = 200_000;
        o.memory_mb = 1;
        o
    }

    #[test]
    fn every_point_is_stored_exactly_once_within_the_quantisation_bound() {
        let dir = temp("roundtrip");
        let pts = cloud(60_000);
        write_ply(&dir.join("cloud.ply"), &pts, &[]).unwrap();
        let mut o = small_opts(&dir, "tiles");
        o.normals = true;
        let summary = tile(&o).unwrap();
        assert_eq!(summary["points"], 60_000);
        assert!(summary["chunks"].as_u64().unwrap() > 4, "the chunked path must be exercised: {summary}");
        assert!(!dir.join("tiles").join("tiling.tmp").exists());
        let ts = read_tileset(&dir.join("tiles")).unwrap();
        assert_eq!(ts.points, 60_000);
        assert!(ts.has_normals && ts.bytes_per_point == 11);
        assert!(ts.files.len() > 2, "several payload files");
        let mut seen = vec![0u8; pts.len()];
        let mut worst_ratio = 0.0f64;
        let mut worst_normal = 0.0f32;
        let (mut inner, mut leaves) = (0, 0);
        for (i, node) in ts.nodes.iter().enumerate() {
            let d = decode_node(&ts, i).unwrap();
            assert_eq!(d.xyz.len() as u64, node.points);
            let c = ts.cube.node(node.level, node.cell);
            let bound = c.size / 65535.0 / 2.0;
            for k in 0..d.xyz.len() {
                let id = d.rgb[k][0] as usize | (d.rgb[k][1] as usize) << 8 | (d.rgb[k][2] as usize) << 16;
                seen[id] += 1;
                let src = &pts[id];
                for a in 0..3 {
                    assert!(src.xyz[a] as f64 >= c.min[a] - 1e-6 && src.xyz[a] as f64 <= c.min[a] + c.size + 1e-6, "point outside its node");
                    // half a quantum, plus the f32 rounding of the decoded value
                    let e = (d.xyz[k][a] as f64 - src.xyz[a] as f64).abs();
                    assert!(e <= bound + (src.xyz[a].abs() as f64 + c.size) * 1.2e-7, "quantisation error {e} over {bound} at level {}", node.level);
                    worst_ratio = worst_ratio.max(e / (ts.cube.size / 65535.0 / 2.0));
                }
                let dot: f32 = (0..3).map(|a| d.normal[k][a] * src.normal[a]).sum();
                worst_normal = worst_normal.max(dot.clamp(-1.0, 1.0).acos());
            }
            if node.child_mask != 0 {
                inner += 1;
                assert!(node.points as usize <= o.node_points, "inner node over budget");
                // an inner node holds at most one point per cell of its lattice
                let mut cells = std::collections::HashSet::new();
                for id in d.rgb.iter().map(|c| c[0] as usize | (c[1] as usize) << 8 | (c[2] as usize) << 16) {
                    let l = ts.cube.lattice(&pts[id].xyz);
                    let s = COORD_BITS - node.level - 5;
                    assert!(cells.insert([l[0] >> s, l[1] >> s, l[2] >> s]), "two points in one lattice cell");
                }
            } else {
                leaves += 1;
                assert!(node.points as usize <= o.node_points, "leaf over budget");
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "every input point exactly once");
        assert!(inner > 8 && leaves > 8);
        assert!(worst_ratio <= 1.001, "worst error is {worst_ratio} of half a root step");
        assert!(worst_normal < 0.02, "octahedral normal error {worst_normal} rad");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn byte_ranges_tile_the_payload_files() {
        let dir = temp("ranges");
        write_ply(&dir.join("cloud.ply"), &cloud(40_000), &[]).unwrap();
        tile(&small_opts(&dir, "tiles")).unwrap();
        let ts = read_tileset(&dir.join("tiles")).unwrap();
        assert_eq!(ts.bytes_per_point, 9);
        assert_eq!(ts.files[0].0, "top.bin");
        assert_eq!((ts.nodes[0].file, ts.nodes[0].offset), (0, 0), "the root is the first thing in top.bin");
        let mut ranges: Vec<Vec<(u64, u64)>> = vec![vec![]; ts.files.len()];
        for n in &ts.nodes {
            assert_eq!(n.byte_length, n.points * 9);
            ranges[n.file].push((n.offset, n.offset + n.byte_length));
        }
        for (f, r) in ranges.iter_mut().enumerate() {
            r.sort();
            let mut at = 0;
            for (a, b) in r.iter() {
                assert_eq!(*a, at, "gap or overlap in {}", ts.files[f].0);
                at = *b;
            }
            assert_eq!(at, ts.files[f].1);
            assert_eq!(std::fs::metadata(ts.dir.join(&ts.files[f].0)).unwrap().len(), at);
        }
        assert_eq!(ts.nodes.iter().map(|n| n.points).sum::<u64>(), 40_000);
        // children follow their parent and siblings are adjacent in the file
        for (i, n) in ts.nodes.iter().enumerate() {
            let kids = n.child_mask.count_ones() as usize;
            for k in 0..kids {
                assert_eq!(ts.nodes[n.first_child + k].parent, Some(i));
                assert_eq!(ts.nodes[n.first_child + k].level, n.level + 1);
            }
        }
        let spacing = ts.json["spacing"].as_array().unwrap();
        assert_eq!(spacing.len() as u32, ts.nodes.iter().map(|n| n.level).max().unwrap() + 1);
        assert!((spacing[1].as_f64().unwrap() * 2.0 - spacing[0].as_f64().unwrap()).abs() < 1e-12);
        for n in &ts.nodes {
            let level = spacing[n.level as usize].as_f64().unwrap();
            if n.child_mask != 0 {
                assert!((n.spacing - level).abs() < level * 1e-6, "an inner node has its level's spacing");
            } else {
                assert!(n.spacing > 0.0 && n.spacing <= level * 1.000001, "a leaf is at least as dense as its level");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunking_does_not_change_the_tree() {
        let dir = temp("chunks");
        write_ply(&dir.join("cloud.ply"), &cloud(50_000), &[]).unwrap();
        let a = small_opts(&dir, "a");
        let mut b = small_opts(&dir, "b");
        b.chunk_points = 10_000_000;
        b.memory_mb = 1024;
        let (sa, sb) = (tile(&a).unwrap(), tile(&b).unwrap());
        assert!(sa["chunks"].as_u64().unwrap() > 1);
        assert_eq!(sb["chunks"], 1);
        let (ta, tb) = (read_tileset(&dir.join("a")).unwrap(), read_tileset(&dir.join("b")).unwrap());
        let shape = |t: &Tileset| t.nodes.iter().map(|n| (n.level, n.cell, n.points, n.child_mask)).collect::<Vec<_>>();
        assert_eq!(shape(&ta), shape(&tb));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ply_header_is_read_not_assumed() {
        let dir = temp("header");
        let path = dir.join("odd.ply");
        let mut bytes = b"ply\nformat binary_little_endian 1.0\ncomment made by hand\nelement vertex 3\nproperty uchar red\nproperty double x\nproperty float confidence\nproperty double y\nproperty uchar green\nproperty double z\nproperty uchar blue\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n".to_vec();
        let src = [[1.0f64, 2.0, 3.0], [-4.0, 5.5, 6.25], [f64::NAN, 0.0, 0.0]];
        for (i, p) in src.iter().enumerate() {
            bytes.push(10 + i as u8);
            bytes.extend_from_slice(&p[0].to_le_bytes());
            bytes.extend_from_slice(&0.5f32.to_le_bytes());
            bytes.extend_from_slice(&p[1].to_le_bytes());
            bytes.push(20 + i as u8);
            bytes.extend_from_slice(&p[2].to_le_bytes());
            bytes.push(30 + i as u8);
        }
        std::fs::write(&path, &bytes).unwrap();
        let ply = read_ply_layout(&path).unwrap();
        assert_eq!((ply.vertices, ply.stride), (3, 31));
        assert!(ply.has_colors() && !ply.has_normals());
        std::fs::write(dir.join("result.json"), r#"{"frame":"local","up":[0,0,1],"view":{"focus":[1,2,3],"radius":4.5},"cameras":[]}"#).unwrap();
        let mut o = TileOptions::new(&path, dir.join("tiles"));
        o.normals = true;
        let summary = tile(&o).unwrap();
        assert_eq!(summary["points"], 2);
        assert_eq!(summary["droppedNonFinite"], 1);
        assert_eq!(summary["normals"], false);
        let ts = read_tileset(&dir.join("tiles")).unwrap();
        assert_eq!(ts.json["scene"], json!({ "up": [0, 0, 1], "frame": "local", "focus": [1, 2, 3], "radius": 4.5 }));
        assert!(ts.json["scene"].get("cameras").is_none());
        let d = decode_node(&ts, 0).unwrap();
        let mut got: Vec<([f32; 3], [u8; 3])> = d.xyz.iter().cloned().zip(d.rgb.iter().cloned()).collect();
        got.sort_by(|a, b| a.1.cmp(&b.1));
        assert_eq!(got[0].1, [10, 20, 30]);
        assert_eq!(got[1].1, [11, 21, 31]);
        for a in 0..3 {
            assert!((got[0].0[a] as f64 - src[0][a]).abs() < 1e-4 && (got[1].0[a] as f64 - src[1][a]).abs() < 1e-4);
        }
        std::fs::write(&path, b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n").unwrap();
        assert!(read_ply_layout(&path).unwrap_err().contains("binary_little_endian"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn normal_codec_round_trips() {
        assert_eq!(encode_normal([0.0; 3]), [0, 0]);
        assert_eq!(decode_normal([0, 0]), [0.0; 3]);
        let mut r = Rng(3);
        let mut worst = 0.0f32;
        for i in 0..20_000 {
            let mut n = [r.next() * 2.0 - 1.0, r.next() * 2.0 - 1.0, r.next() * 2.0 - 1.0];
            if i < 6 {
                n = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]][i];
            }
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if len < 0.1 {
                continue;
            }
            let e = encode_normal(n);
            assert_ne!(e, [0, 0]);
            assert!(e[0] >= 1 && e[1] >= 1);
            let d = decode_normal(e);
            let dot: f32 = (0..3).map(|a| d[a] * n[a] / len).sum();
            worst = worst.max(dot.clamp(-1.0, 1.0).acos());
        }
        assert!(worst < 0.02, "{worst}");
    }
}
