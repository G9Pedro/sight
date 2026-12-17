type ChildMetadata = Vec<(u8, MetaNode)>;
type SubtreeRoot = (Vec<Pt>, ChildMetadata);
type EncodedSubtree = (Vec<Pt>, ChildMetadata, Vec<u8>);
type TopBranch = (usize, Vec<(u8, TopMeta)>, Option<ChildMetadata>);

use crate::json::{json, Value};
use crate::scheduler::prelude::*;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

pub const TILESET_FILE: &str = "tileset.json";
pub const FORMAT_NAME: &str = "sight-tiles";
pub const FORMAT_VERSION: u32 = 1;

const COORD_BITS: u32 = 24;
const COUNT_LEVEL: u32 = 7;
const BLOCK_POINTS: u64 = 1 << 17;

#[derive(Clone, Debug, PartialEq)]
pub struct TileOptions {
    pub input: PathBuf,
    pub out: PathBuf,
    pub normals: bool,
    pub node_points: usize,
    pub grid: u32,
    pub chunk_points: usize,
    pub max_file_bytes: u64,
    pub memory_mb: usize,
    pub result: Option<PathBuf>,
}

impl TileOptions {
    pub fn new(input: impl Into<PathBuf>, out: impl Into<PathBuf>) -> TileOptions {
        TileOptions {
            input: input.into(),
            out: out.into(),
            normals: false,
            node_points: 65536,
            grid: 128,
            chunk_points: 1 << 20,
            max_file_bytes: 256 << 20,
            memory_mb: 1024,
            result: None,
        }
    }
}

pub fn parse_args(
    flags: &crate::json::IndexMap<String, Option<String>>,
) -> crate::error::Result<TileOptions> {
    let get = |k: &str| flags.get(k).and_then(|v| v.as_deref());
    let count = |k: &str| -> crate::error::Result<Option<usize>> {
        match get(k) {
            Some(s) => {
                Ok(s.parse::<usize>().map(Some).map_err(|_| format!("--{k} \"{s}\" is not a count"))?)
            }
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

mod layout;
pub use layout::{read_ply_layout, PlyLayout};

fn for_each_block<F>(path: &Path, ply: &PlyLayout, f: F) -> crate::error::Result<()>
where
    F: Fn(u64, &[u8]) -> crate::error::Result<()> + Sync,
{
    let blocks = ply.vertices.div_ceil(BLOCK_POINTS);
    (0..blocks).into_par_iter().try_for_each_init(
        || (None::<File>, Vec::<u8>::new()),
        |(file, buf), b| {
            let file = match file {
                Some(handle) => handle,
                slot => slot.insert(File::open(path).map_err(io_err(path))?),
            };
            let first = b * BLOCK_POINTS;
            let n = BLOCK_POINTS.min(ply.vertices - first) as usize;
            buf.resize(n * ply.stride, 0);
            file.seek(SeekFrom::Start(ply.data_offset + first * ply.stride as u64))
                .and_then(|_| file.read_exact(buf))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            f(b, buf)
        },
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Pt {
    xyz: [f32; 3],
    rgb: [u8; 3],
    oct: [u8; 2],
}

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
    pub fn node(&self, level: u32, cell: [u32; 3]) -> Cube {
        let size = self.size / (1u64 << level) as f64;
        Cube {
            min: [
                self.min[0] + cell[0] as f64 * size,
                self.min[1] + cell[1] as f64 * size,
                self.min[2] + cell[2] as f64 * size,
            ],
            size,
        }
    }
}

#[inline]
fn child_cell(cell: [u32; 3], c: usize) -> [u32; 3] {
    [cell[0] * 2 + (c as u32 & 1), cell[1] * 2 + ((c as u32 >> 1) & 1), cell[2] * 2 + ((c as u32 >> 2) & 1)]
}

pub fn encode_normal(n: [f32; 3]) -> [u8; 2] {
    let s = n[0].abs() + n[1].abs() + n[2].abs();
    if s <= 1e-12 || !s.is_finite() {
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

mod octree;
use octree::{build_subtree, sample_children, BuildCtx, BuildNode};

#[derive(Clone, Debug, Default)]
struct MetaNode {
    points: u64,
    spacing: f64,
    file: u32,
    offset: u64,
    children: ChildMetadata,
}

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
            ((l[0] >> shift) & mask)
                | (((l[1] >> shift) & mask) << ctx.grid_bits)
                | (((l[2] >> shift) & mask) << (2 * ctx.grid_bits))
        })
        .collect();
    keys.sort_unstable();
    keys.dedup();
    h * (keys.len() as f64 / points.len() as f64).sqrt()
}

fn encode_descendants(
    ctx: &BuildCtx,
    node: &BuildNode,
    level: u32,
    cell: [u32; 3],
    normals: bool,
    out: &mut Vec<u8>,
) -> ChildMetadata {
    let mut metas: ChildMetadata = vec![];
    let mut queue: std::collections::VecDeque<(&BuildNode, u32, [u32; 3], Vec<usize>)> =
        std::collections::VecDeque::new();
    queue.push_back((node, level, cell, vec![]));
    while let Some((n, lv, cl, path)) = queue.pop_front() {
        for (i, (c, child)) in n.children.iter().enumerate() {
            let ccell = child_cell(cl, *c as usize);
            let offset = out.len() as u64;
            encode_node(&child.points, &ctx.cube.node(lv + 1, ccell), normals, out);
            let spacing = node_spacing(ctx, &child.points, lv + 1, child.children.is_empty());
            let meta = MetaNode {
                points: child.points.len() as u64,
                spacing,
                file: 0,
                offset,
                children: Vec::with_capacity(child.children.len()),
            };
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
    fn append(&mut self, bytes: &[u8]) -> crate::error::Result<(u32, u64)> {
        let full = self
            .files
            .last()
            .is_none_or(|(_, len)| *len > 0 && *len + bytes.len() as u64 > self.max_file_bytes);
        if self.current.is_none() || full {
            let name =
                format!("data-{:03}.bin", self.files.iter().filter(|(n, _)| n.starts_with("data-")).count());
            let path = self.dir.join(&name);
            self.current = Some(File::create(&path).map_err(|e| crate::Error::io(path, e))?);
            self.files.push((name, 0));
        }
        let idx = self.files.len() - 1;
        let offset = self.files[idx].1;
        self.current
            .as_mut()
            .ok_or("tile payload file was not opened")?
            .write_all(bytes)
            .map_err(|e| format!("{}: {e}", self.dir.display()))?;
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
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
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

pub fn peak_memory_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        #[derive(Default)]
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
            fn K32GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                counters: *mut Counters,
                cb: u32,
            ) -> i32;
        }
        const SIZE: u32 = std::mem::size_of::<Counters>() as u32;
        const _: () = assert!(SIZE as usize == 8 + 8 * std::mem::size_of::<usize>());
        let mut c = Counters { cb: SIZE, ..Counters::default() };
        // SAFETY: GetCurrentProcess returns a valid pseudo-handle requiring no close.
        // Counters matches PROCESS_MEMORY_COUNTERS (two DWORDs, eight SIZE_Ts).
        // The API writes at most SIZE bytes synchronously into this exclusive borrow.
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, SIZE) };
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
    let v: Value =
        candidates.iter().find_map(|p| crate::json::from_str(&std::fs::read_to_string(p).ok()?).ok())?;
    let mut out = crate::json::Map::new();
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

fn io_err(path: &Path) -> impl Fn(std::io::Error) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

pub fn tile(opts: &TileOptions) -> crate::error::Result<Value> {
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
    let normal_fields = ply.normal.as_ref().filter(|_| opts.normals);
    let normals = normal_fields.is_some();
    std::fs::create_dir_all(&opts.out).map_err(io_err(&opts.out))?;
    let mut seconds = crate::json::Map::<String, Value>::new();
    let mut lap = Instant::now();
    let mut mark = |name: &str, lap: &mut Instant| {
        seconds.insert(name.into(), json!((lap.elapsed().as_secs_f64() * 1000.0).round() / 1000.0));
        *lap = Instant::now();
    };
    let finite = |rec: &[u8]| -> Option<[f32; 3]> {
        let p = [ply.xyz[0].f64(rec) as f32, ply.xyz[1].f64(rec) as f32, ply.xyz[2].f64(rec) as f32];
        (p[0].is_finite() && p[1].is_finite() && p[2].is_finite()).then_some(p)
    };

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
        let mut b = bounds.lock().map_err(|_| "tile bounds worker failed")?;
        for a in 0..3 {
            b.0[a] = b.0[a].min(lo[a]);
            b.1[a] = b.1[a].max(hi[a]);
        }
        Ok(())
    })?;
    let (lo, hi) = bounds.into_inner().map_err(|_| "tile bounds worker failed")?;
    if !(lo[0]).le(&(hi[0])) {
        return Err(crate::Error::InvalidInput(format!("{}: no finite points", opts.input.display())));
    }
    let extent = (0..3).map(|a| hi[a] as f64 - lo[a] as f64).fold(0.0f64, f64::max);
    let size = if extent > 0.0 { extent * (1.0 + 1e-6) } else { 1.0 };
    let cube = Cube { min: [0, 1, 2].map(|a| (lo[a] as f64 + hi[a] as f64) / 2.0 - size / 2.0), size };
    mark("bounds", &mut lap);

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
    let mut pyramid: Vec<Vec<u64>> = vec![counts.iter().map(|c| c.load(Ordering::Relaxed) as u64).collect()];
    drop(counts);
    for l in (0..cl).rev() {
        let fine = &pyramid[0];
        let (n, fb) = (1usize << l, l + 1);
        let mut coarse = vec![0u64; n * n * n];
        for z in 0..n * 2 {
            for y in 0..n * 2 {
                for x in 0..n * 2 {
                    coarse[(x / 2) | ((y / 2) << l) | ((z / 2) << (2 * l))] +=
                        fine[x | (y << fb) | (z << (2 * fb))];
                }
            }
        }
        pyramid.insert(0, coarse);
    }
    let total: u64 = pyramid[0][0];
    let mut chunks: Vec<ChunkInfo> = vec![];
    let mut chunk_of_cell = vec![u32::MAX; cells];
    fn cut(
        pyramid: &[Vec<u64>],
        level: u32,
        cell: [u32; 3],
        cap: u64,
        chunks: &mut Vec<ChunkInfo>,
        chunk_of_cell: &mut [u32],
    ) -> Option<Top> {
        let n = pyramid[level as usize]
            [(cell[0] as usize) | ((cell[1] as usize) << level) | ((cell[2] as usize) << (2 * level))];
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
                        let (cx, cy, cz) = (
                            ((cell[0] << s) + x) as usize,
                            ((cell[1] << s) + y) as usize,
                            ((cell[2] << s) + z) as usize,
                        );
                        chunk_of_cell[cx | (cy << COUNT_LEVEL) | (cz << (2 * COUNT_LEVEL))] = id as u32;
                    }
                }
            }
            return Some(Top::Chunk { id });
        }
        let children = (0..8)
            .filter_map(|c| {
                cut(pyramid, level + 1, child_cell(cell, c), cap, chunks, chunk_of_cell).map(|t| (c as u8, t))
            })
            .collect();
        Some(Top::Inner { children })
    }
    let top = cut(&pyramid, 0, [0; 3], chunk_points, &mut chunks, &mut chunk_of_cell).ok_or("no points")?;
    drop(pyramid);
    mark("count", &mut lap);

    let rec_len = if normals { 17usize } else { 15 };
    let mut chunk_base = Vec::with_capacity(chunks.len());
    let mut acc = 0u64;
    for c in &chunks {
        chunk_base.push(acc);
        acc += c.points * rec_len as u64;
    }
    let tmp_path = opts.out.join("tiling.tmp");
    let tmp = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)
        .map_err(io_err(&tmp_path))?;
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
            let o = fill.get_mut(&ids[i]).ok_or("point assigned to unknown tile")?;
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
            if let Some(n) = normal_fields {
                dst[15..17].copy_from_slice(&encode_normal([
                    n[0].f64(rec) as f32,
                    n[1].f64(rec) as f32,
                    n[2].f64(rec) as f32,
                ]));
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

    let ctx = BuildCtx { cube, node_points: opts.node_points, grid_bits };
    let batch_points = ((opts.memory_mb as u64) << 20) / 64;
    let mut writer = PayloadWriter {
        dir: opts.out.clone(),
        max_file_bytes: opts.max_file_bytes.max(1),
        files: vec![("top.bin".into(), 0)],
        current: None,
    };
    let mut roots: Vec<Option<SubtreeRoot>> = Vec::with_capacity(chunks.len());
    let mut next = 0;
    let built: crate::error::Result<()> = (|| {
        while next < chunks.len() {
            let mut end = next;
            let mut sum = 0u64;
            while end < chunks.len() && (end == next || sum + chunks[end].points <= batch_points) {
                sum += chunks[end].points;
                end += 1;
            }
            let batch: Vec<crate::error::Result<EncodedSubtree>> = (next..end)
                .into_par_iter()
                .map(|id| {
                    let c = &chunks[id];
                    let mut raw = vec![0u8; c.points as usize * rec_len];
                    read_at(&tmp, &mut raw, chunk_base[id]).map_err(io_err(&tmp_path))?;
                    let mut pts: Vec<Pt> = raw
                        .chunks_exact(rec_len)
                        .map(|r| Pt {
                            xyz: [
                                f32::from_le_bytes([r[0], r[1], r[2], r[3]]),
                                f32::from_le_bytes([r[4], r[5], r[6], r[7]]),
                                f32::from_le_bytes([r[8], r[9], r[10], r[11]]),
                            ],
                            rgb: [r[12], r[13], r[14]],
                            oct: if normals { [r[15], r[16]] } else { [0, 0] },
                        })
                        .collect();
                    drop(raw);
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

    fn assemble(
        t: &Top,
        level: u32,
        cell: [u32; 3],
        ctx: &BuildCtx,
        roots: &mut [Option<SubtreeRoot>],
        top_nodes: &mut Vec<(u32, [u32; 3], Vec<Pt>)>,
    ) -> crate::error::Result<TopBranch> {
        match t {
            Top::Chunk { id } => {
                let (points, metas) =
                    roots.get_mut(*id).and_then(Option::take).ok_or("missing or duplicate tile chunk")?;
                top_nodes.push((level, cell, points));
                Ok((top_nodes.len() - 1, vec![], Some(metas)))
            }
            Top::Inner { children } => {
                let mut kids: Vec<(u8, TopMeta)> = vec![];
                let mut sample_from: Vec<(u8, BuildNode)> = vec![];
                for (c, child) in children {
                    let (idx, sub, metas) =
                        assemble(child, level + 1, child_cell(cell, *c as usize), ctx, roots, top_nodes)?;
                    sample_from.push((
                        *c,
                        BuildNode { points: std::mem::take(&mut top_nodes[idx].2), children: vec![] },
                    ));
                    kids.push((*c, TopMeta { idx, children: sub, below: metas }));
                }
                let points = sample_children(ctx, level, &mut sample_from);
                for ((_, k), (_, n)) in kids.iter().zip(sample_from) {
                    top_nodes[k.idx].2 = n.points;
                }
                top_nodes.push((level, cell, points));
                Ok((top_nodes.len() - 1, kids, None))
            }
        }
    }
    let mut top_nodes: Vec<(u32, [u32; 3], Vec<Pt>)> = vec![];
    let (root_idx, root_kids, root_below) = assemble(&top, 0, [0; 3], &ctx, &mut roots, &mut top_nodes)?;
    let root_meta = TopMeta { idx: root_idx, children: root_kids, below: root_below };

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
    fn to_meta(
        m: TopMeta,
        ctx: &BuildCtx,
        top_nodes: &[(u32, [u32; 3], Vec<Pt>)],
        top_offsets: &[u64],
    ) -> MetaNode {
        let mut children: ChildMetadata =
            m.children.into_iter().map(|(c, k)| (c, to_meta(k, ctx, top_nodes, top_offsets))).collect();
        if let Some(below) = m.below {
            children.extend(below);
        }
        let (level, _, points) = &top_nodes[m.idx];
        MetaNode {
            points: points.len() as u64,
            spacing: node_spacing(ctx, points, *level, children.is_empty()),
            file: 0,
            offset: top_offsets[m.idx],
            children,
        }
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

    let bpp = if normals { 11u64 } else { 9 };
    let (mut child_mask, mut n_points, mut n_file, mut n_offset, mut n_spacing) =
        (vec![], vec![], vec![], vec![], vec![]);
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
        return Err(crate::Error::InvalidInput(format!(
            "internal error: {stored} points stored of {total} read"
        )));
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
    let text = crate::json::to_string(&tileset)?;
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
        "threads": crate::scheduler::current_num_threads(),
        "peakMemoryBytes": peak_memory_bytes(),
    }))
}

struct TopMeta {
    idx: usize,
    children: Vec<(u8, TopMeta)>,
    below: Option<ChildMetadata>,
}

mod decode;
pub use decode::{decode_node, read_tileset, DecodedNode, TileNode, Tileset};

#[cfg(test)]
mod tests;

#[cfg(all(test, windows))]
#[test]
fn process_peak_memory_is_positive_and_monotone() {
    let before = peak_memory_bytes().unwrap();
    assert!(before > 0);
    assert!(peak_memory_bytes().unwrap() >= before);
}
