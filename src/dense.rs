use crate::auto_types::{
    CameraPose, DenseCloud, DensePoint, IngestedPacket, MaskImage, SparseModel,
};
use crate::geom::{dot, mul3, mv3, norm, row, sub, tr3, unit, Rng, V3};
use crate::image::{load, Img};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const MAX_SOURCES: usize = 6;
const MAX_COST: f32 = 2.0;
const PATCH: [(i32, i32); 21] = [
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
    (-2, -1),
    (2, -1),
    (-2, 1),
    (2, 1),
    (-1, -2),
    (1, -2),
    (-1, 2),
    (1, 2),
];

type F3 = [f32; 3];

/// Detail presets for the dense stage. Each one sets a depth-map width and a view count from the
/// source image size, the registered view count and the available cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseQuality {
    Draft,
    Standard,
    High,
    Ultra,
}

impl DenseQuality {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "draft" => Self::Draft,
            "standard" => Self::Standard,
            "high" => Self::High,
            "ultra" => Self::Ultra,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Standard => "standard",
            Self::High => "high",
            Self::Ultra => "ultra",
        }
    }

    /// (share of the source width, widest depth map, most views, megapixel-views per core).
    fn limits(self) -> (f64, usize, usize, f64) {
        match self {
            Self::Draft => (0.25, 480, 24, 0.3),
            Self::Standard => (0.5, 960, 48, 1.1),
            Self::High => (0.75, 1440, 72, 3.6),
            Self::Ultra => (1.0, 2560, 120, f64::INFINITY),
        }
    }
}

/// What the caller asks of the dense stage. `None` everywhere is the adaptive default: `standard`
/// for open scenes, `draft` for masked specimens, where the visual hull carries the shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseOptions {
    pub quality: Option<DenseQuality>,
    pub width: Option<usize>,
    pub views: Option<usize>,
}

pub const MIN_DENSE_WIDTH: usize = 96;

impl DenseOptions {
    /// Depth-map width (long side, pixels) and view count for a source of `source` pixels on its
    /// long side and `aspect` = short / long, with `registered` usable views on `cores` threads.
    pub fn plan(&self, source: usize, aspect: f64, registered: usize, cores: usize, masked: bool) -> (DenseQuality, usize, usize) {
        let quality = self.quality.unwrap_or(if masked { DenseQuality::Draft } else { DenseQuality::Standard });
        let (share, widest, most, budget) = quality.limits();
        let source = source.max(480);
        let mut width = ((source as f64 * share).round() as usize).clamp(480, widest.min(source));
        let mut views = registered.min(most);
        let megapixels = |width: usize, views: usize| (width * width) as f64 * aspect.clamp(0.2, 1.0) * views as f64 / 1e6;
        let budget = budget * cores.max(1) as f64;
        if megapixels(width, views) > budget {
            let floor = views.min(24);
            views = ((budget / megapixels(width, 1)) as usize).clamp(floor, views);
            if megapixels(width, views) > budget {
                let scale = (budget / megapixels(width, views)).sqrt();
                width = ((width as f64 * scale) as usize).max(480);
            }
        }
        (
            quality,
            self.width.map_or(width, |w| w.clamp(MIN_DENSE_WIDTH, source)),
            self.views.map_or(views, |v| v.clamp(2, registered.max(2))),
        )
    }
}

/// What the dense stage did, for the run report.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DenseStats {
    pub quality: String,
    pub width: usize,
    pub views: usize,
    pub registered: usize,
    /// Depth-map pixels inside the image (and mask) over all reference views.
    pub pixels: usize,
    /// Of those, pixels with a photometric depth below the matching cost limit.
    pub matched: usize,
    /// Of those, pixels confirmed by other views and emitted before merging.
    pub consistent: usize,
    /// Points after fusion. With a streamed PLY this is the count in the file.
    pub points: usize,
    /// Points returned in memory: all of them, or an even sample when the cloud was streamed.
    pub sampled: usize,
    /// Fused points by the number of views that agree on them: two, three, four or more.
    pub confirmed: [usize; 3],
    /// Depth-map widths, coarse to fine.
    pub levels: Vec<usize>,
    /// Wall seconds per phase.
    pub seconds: Vec<(&'static str, f64)>,
    /// Processor seconds over all threads, where the system reports them.
    pub cpu_seconds: Option<f64>,
    /// Peak resident memory of the process when the stage ended, in bytes.
    pub peak_memory: Option<u64>,
}

impl DenseStats {
    /// Fraction of depth-map pixels that became multi-view-consistent points.
    pub fn coverage(&self) -> f64 {
        self.consistent as f64 / self.pixels.max(1) as f64
    }
}

/// Depth-map widths, coarse to fine: thirds up to 480 px, then halvings (four levels from 1200 px).
fn level_widths(top: usize) -> Vec<usize> {
    if top <= 480 {
        vec![top / 3, top * 2 / 3, top]
    } else if top < 1200 {
        vec![top / 4, top / 2, top]
    } else {
        vec![top / 8, top / 4, top / 2, top]
    }
}

/// Pinhole geometry of one depth map.
#[derive(Clone, Copy)]
struct Grid {
    width: usize,
    height: usize,
    focal: f32,
    cx: f32,
    cy: f32,
}

impl Grid {
    /// The grid over `bounds` whose longer side has at most `limit` pixels, and its pixel size in
    /// source pixels.
    fn fit(pose: &CameraPose, [left, top, right, bottom]: [f64; 4], limit: usize) -> (Self, f64) {
        let shrink = ((right - left).max(bottom - top) / (limit - 1) as f64).max(1.0);
        let grid = Self {
            width: ((right - left) / shrink).floor() as usize + 1,
            height: ((bottom - top) / shrink).floor() as usize + 1,
            focal: (pose.focal / shrink) as f32,
            cx: ((pose.cx - left) / shrink) as f32,
            cy: ((pose.cy - top) / shrink) as f32,
        };
        (grid, shrink)
    }

    fn ray(&self, x: f32, y: f32) -> F3 {
        [(x - self.cx) / self.focal, (y - self.cy) / self.focal, 1.0]
    }

    fn ray_at(&self, i: usize) -> F3 {
        self.ray((i % self.width) as f32, (i / self.width) as f32)
    }

    fn pixel(&self, ray: F3) -> [f32; 2] {
        let scale = self.focal / ray[2];
        [self.cx + scale * ray[0], self.cy + scale * ray[1]]
    }

    fn index(&self, u: f32, v: f32) -> Option<usize> {
        if u >= 0.0 && v >= 0.0 && u < self.width as f32 && v < self.height as f32 {
            Some(v as usize * self.width + u as usize)
        } else {
            None
        }
    }
}

struct Level {
    grid: Grid,
    gray: Vec<f32>,
    valid: Vec<bool>,
    bilinear: Vec<bool>,
    /// Every pixel is inside the image and the mask, so sampling needs only a bounds check.
    solid: bool,
}

fn image_bounds(img: &Img, mask: Option<&MaskImage>, pose: &CameraPose) -> Option<[f64; 4]> {
    let Some(mask) = mask else {
        return Some([0.0, 0.0, (img.w - 1) as f64, (img.h - 1) as f64]);
    };
    let (mut left, mut top, mut right, mut bottom) = (img.w, img.h, 0, 0);
    for (y, line) in mask
        .foreground
        .chunks_exact(mask.width as usize)
        .enumerate()
    {
        if let Some(x) = line.iter().position(|&m| m != 0) {
            left = left.min(x);
            top = top.min(y);
            right = right.max(line.iter().rposition(|&m| m != 0).unwrap());
            bottom = y;
        }
    }
    if left > right || top > bottom {
        return None;
    }
    let lens = [
        pose.focal, pose.cx, pose.cy, pose.k1, pose.k2, pose.p1, pose.p2,
    ];
    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for i in 0..=32 {
        let x = left as f64 + (right - left) as f64 * i as f64 / 32.0;
        let y = top as f64 + (bottom - top) as f64 * i as f64 / 32.0;
        for p in [
            [x, top as f64],
            [x, bottom as f64],
            [left as f64, y],
            [right as f64, y],
        ] {
            let [u, v] = crate::ba::undistort(&lens, p);
            let u = u * pose.focal + pose.cx;
            let v = v * pose.focal + pose.cy;
            bounds[0] = bounds[0].min(u);
            bounds[1] = bounds[1].min(v);
            bounds[2] = bounds[2].max(u);
            bounds[3] = bounds[3].max(v);
        }
    }
    let margin = 2.0 + 0.01 * (bounds[2] - bounds[0]).max(bounds[3] - bounds[1]);
    Some([
        (bounds[0] - margin).floor(),
        (bounds[1] - margin).floor(),
        (bounds[2] + margin).ceil(),
        (bounds[3] + margin).ceil(),
    ])
}

impl Level {
    fn new(
        img: &Img,
        mask: Option<&MaskImage>,
        pose: &CameraPose,
        bounds: [f64; 4],
        limit: usize,
    ) -> Self {
        let (grid, shrink) = Grid::fit(pose, bounds, limit);
        let (left, top, width, height) = (bounds[0], bounds[1], grid.width, grid.height);
        let mut gray = Vec::with_capacity(width * height);
        let mut valid = Vec::with_capacity(width * height);
        let blur = (shrink - 1.0) * 0.36;
        for y in 0..height {
            for x in 0..width {
                let u = (left + x as f64 * shrink - pose.cx) / pose.focal;
                let v = (top + y as f64 * shrink - pose.cy) / pose.focal;
                let [a, b] = pose.distort_normalized(u, v);
                let px = pose.cx + pose.focal * a;
                let py = pose.cy + pose.focal * b;
                let inside = px >= 0.0
                    && py >= 0.0
                    && px < img.w as f64
                    && py < img.h as f64
                    && mask.is_none_or(|m| m.is_foreground(px.round() as i64, py.round() as i64));
                valid.push(inside);
                let mut value = 0.0;
                if inside {
                    value = img.gray(px, py);
                    if blur > 0.0 {
                        let mut sum = value;
                        let mut count = 1;
                        for (dx, dy) in [(-blur, -blur), (blur, -blur), (-blur, blur), (blur, blur)]
                        {
                            let (sx, sy) = (px + dx, py + dy);
                            if mask.is_none_or(|m| {
                                m.is_foreground(sx.round() as i64, sy.round() as i64)
                            }) {
                                sum += img.gray(sx, sy);
                                count += 1;
                            }
                        }
                        value = sum / f64::from(count);
                    }
                }
                gray.push((value / 255.0) as f32);
            }
        }
        let mut bilinear = vec![false; gray.len()];
        for y in 0..height - 1 {
            for x in 0..width - 1 {
                let i = y * width + x;
                bilinear[i] = valid[i] && valid[i + 1] && valid[i + width] && valid[i + width + 1];
            }
        }
        Self {
            solid: valid.iter().all(|&v| v),
            grid,
            gray,
            valid,
            bilinear,
        }
    }

    #[inline]
    fn sample(&self, u: f32, v: f32) -> Option<f32> {
        let i = self.index(u, v)?;
        if !self.bilinear[i] {
            return None;
        }
        let j = i + self.width;
        let x = u - u.trunc();
        let y = v - v.trunc();
        let a = self.gray[i] + x * (self.gray[i + 1] - self.gray[i]);
        let b = self.gray[j] + x * (self.gray[j + 1] - self.gray[j]);
        Some(a + y * (b - a))
    }
}

impl std::ops::Deref for Level {
    type Target = Grid;

    fn deref(&self) -> &Grid {
        &self.grid
    }
}

struct View<'a> {
    pose: &'a CameraPose,
    path: &'a Path,
    mask: Option<&'a MaskImage>,
    bounds: [f64; 4],
    /// Every level below the finest; the finest is built per batch.
    levels: Vec<Level>,
    /// Geometry of the finest level.
    top: Grid,
    center: V3,
    inverse: [f64; 9],
}

impl View<'_> {
    fn finest(&self, width: usize) -> Option<(Level, Img)> {
        let img = load(self.path.to_str()?).ok()?;
        Some((Level::new(&img, self.mask, self.pose, self.bounds, width), img))
    }
}

struct Source {
    index: usize,
    rotation: [f32; 9],
    inverse: [f32; 9],
    translation: F3,
}

impl Source {
    fn to_source(&self, ray: F3, inverse_depth: f32) -> F3 {
        let rotated = rotate(&self.rotation, ray);
        std::array::from_fn(|k| rotated[k] + self.translation[k] * inverse_depth)
    }
}

#[derive(Clone, Copy)]
struct Plane {
    inverse_depth: f32,
    normal: F3,
    cost: f32,
}

impl Plane {
    const INVALID: Self = Self {
        inverse_depth: 0.0,
        normal: [0.0, 0.0, 1.0],
        cost: MAX_COST,
    };

    fn at(self, from: F3, to: F3) -> f32 {
        let denom = dot32(self.normal, from);
        if denom < 0.15 {
            return 0.0;
        }
        self.inverse_depth * dot32(self.normal, to) / denom
    }
}

/// The reference patch around one pixel: ray offsets, grey values and bilateral weights, with the
/// weighted sums every comparison needs.
struct Patch {
    dx: [f32; PATCH.len()],
    dy: [f32; PATCH.len()],
    value: [f32; PATCH.len()],
    weight: [f32; PATCH.len()],
    count: usize,
    w: f32,
    a: f32,
    aa: f32,
}

/// Hasher for integer cell keys: one multiply-rotate round per word.
#[derive(Default)]
struct CellHasher(u64);

impl std::hash::Hasher for CellHasher {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(27) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn write_i64(&mut self, v: i64) {
        self.write_u64(v as u64);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
}

/// Processor seconds used so far and peak resident memory in bytes, for this whole process.
pub fn process_usage() -> (Option<f64>, Option<u64>) {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct FileTime(u32, u32);
        #[repr(C)]
        #[derive(Default)]
        struct Counters {
            size: u32,
            page_faults: u32,
            peak_working_set: usize,
            rest: [usize; 7],
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn GetProcessTimes(process: isize, created: *mut FileTime, exited: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
            fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, size: u32) -> i32;
        }
        let mut times: [FileTime; 4] = Default::default();
        let mut counters = Counters { size: std::mem::size_of::<Counters>() as u32, ..Counters::default() };
        // SAFETY: both calls only fill the plain structs passed to them, sized as the API documents.
        let (timed, counted) = unsafe {
            let process = GetCurrentProcess();
            let [created, exited, kernel, user] = &mut times;
            (GetProcessTimes(process, created, exited, kernel, user) != 0, K32GetProcessMemoryInfo(process, &mut counters, counters.size) != 0)
        };
        let ticks = |t: &FileTime| (u64::from(t.1) << 32 | u64::from(t.0)) as f64 * 1e-7;
        (timed.then(|| ticks(&times[2]) + ticks(&times[3])), counted.then_some(counters.peak_working_set as u64))
    }
    #[cfg(not(windows))]
    {
        let field = |file: &str, key: &str| {
            let text = std::fs::read_to_string(file).ok()?;
            text.lines().find_map(|l| l.strip_prefix(key)?.split_whitespace().next()?.parse::<f64>().ok())
        };
        let cpu = std::fs::read_to_string("/proc/self/stat").ok().and_then(|t| {
            let tail: Vec<_> = t.rsplit(')').next()?.split_whitespace().collect();
            Some((tail.get(11)?.parse::<f64>().ok()? + tail.get(12)?.parse::<f64>().ok()?) / 100.0)
        });
        (cpu, field("/proc/self/status", "VmHWM:").map(|kb| (kb * 1024.0) as u64))
    }
}

fn knob(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn dot32(a: F3, b: F3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normal_cos(a: F3, b: F3) -> f32 {
    dot32(a, b) / (dot32(a, a) * dot32(b, b)).sqrt()
}

fn rotate(m: &[f32; 9], v: F3) -> F3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn patch(level: &Level, x: usize, y: usize, dilation: i32) -> Patch {
    let mut patch = Patch {
        dx: [0.0; PATCH.len()],
        dy: [0.0; PATCH.len()],
        value: [0.0; PATCH.len()],
        weight: [0.0; PATCH.len()],
        count: 0,
        w: 0.0,
        a: 0.0,
        aa: 0.0,
    };
    let center = level.gray[y * level.width + x];
    let pitch = dilation as f32 / level.focal;
    for (dx, dy) in PATCH {
        let u = x as i32 + dx * dilation;
        let v = y as i32 + dy * dilation;
        if u < 0 || v < 0 || u as usize >= level.width || v as usize >= level.height {
            continue;
        }
        let i = v as usize * level.width + u as usize;
        if !level.valid[i] {
            continue;
        }
        let value = level.gray[i];
        let contrast = (value - center) * 3.0;
        let weight = 1.0 / (1.0 + (dx * dx + dy * dy) as f32 * 0.16 + contrast * contrast);
        let k = patch.count;
        patch.dx[k] = dx as f32 * pitch;
        patch.dy[k] = dy as f32 * pitch;
        patch.value[k] = value;
        patch.weight[k] = weight;
        patch.w += weight;
        patch.a += weight * value;
        patch.aa += weight * value * value;
        patch.count += 1;
    }
    patch
}

#[inline]
fn photo_cost(
    image: &Level,
    source: &Source,
    center: F3,
    plane: Plane,
    plane_scale: f32,
    patch: &Patch,
) -> f32 {
    if center[2] <= 0.0 {
        return MAX_COST;
    }
    let [u, v] = image.pixel(center);
    if !image.index(u, v).is_some_and(|i| image.bilinear[i]) {
        return MAX_COST;
    }
    let scale_x = plane.normal[0] * plane_scale;
    let scale_y = plane.normal[1] * plane_scale;
    // Homogeneous pixel coordinates in the source are linear in the patch offsets.
    let to_pixels = |q: F3| [image.focal * q[0] + image.cx * q[2], image.focal * q[1] + image.cy * q[2], q[2]];
    let origin = to_pixels(center);
    let dx = to_pixels(std::array::from_fn(|k| source.rotation[k * 3] + source.translation[k] * scale_x));
    let dy = to_pixels(std::array::from_fn(|k| source.rotation[k * 3 + 1] + source.translation[k] * scale_y));
    let mut us = [0.0f32; PATCH.len()];
    let mut vs = [0.0f32; PATCH.len()];
    for k in 0..PATCH.len() {
        let z = origin[2] + dx[2] * patch.dx[k] + dy[2] * patch.dy[k];
        let inverse = 1.0 / z;
        let front = if z > 0.0 { 1.0 } else { -1.0 };
        us[k] = (origin[0] + dx[0] * patch.dx[k] + dy[0] * patch.dy[k]) * inverse * front + (front - 1.0);
        vs[k] = (origin[1] + dx[1] * patch.dx[k] + dy[1] * patch.dy[k]) * inverse;
    }
    let count = patch.count;
    let (right, bottom) = ((image.width - 1) as f32, (image.height - 1) as f32);
    let [mut b, mut bb, mut ab] = [0.0; 3];
    let mut support = 0;
    if image.solid && (0..count).all(|k| us[k] >= 0.0 && vs[k] >= 0.0 && us[k] < right && vs[k] < bottom) {
        for k in 0..count {
            let (u, v) = (us[k], vs[k]);
            let i = v as usize * image.width + u as usize;
            let j = i + image.width;
            let (x, y) = (u - u.trunc(), v - v.trunc());
            let top = image.gray[i] + x * (image.gray[i + 1] - image.gray[i]);
            let low = image.gray[j] + x * (image.gray[j + 1] - image.gray[j]);
            let value = top + y * (low - top);
            let wb = patch.weight[k] * value;
            b += wb;
            bb += wb * value;
            ab += wb * patch.value[k];
        }
        support = count;
    }
    let (w, a, aa) = if support == count {
        (patch.w, patch.a, patch.aa)
    } else {
        let [mut w, mut a, mut aa] = [0.0; 3];
        for k in 0..count {
            let Some(value) = image.sample(us[k], vs[k]) else {
                continue;
            };
            let wa = patch.weight[k] * patch.value[k];
            let wb = patch.weight[k] * value;
            w += patch.weight[k];
            a += wa;
            b += wb;
            aa += wa * patch.value[k];
            bb += wb * value;
            ab += wa * value;
            support += 1;
        }
        (w, a, aa)
    };
    if support < 8 || support * 3 < count * 2 {
        return MAX_COST;
    }
    let va = aa - a * a / w;
    let vb = bb - b * b / w;
    if va.min(vb) < 0.00018 * w {
        return MAX_COST;
    }
    let zncc = ((ab - a * b / w) / (va * vb).sqrt()).clamp(-1.0, 1.0);
    1.0 - zncc + 0.16 * (1.0 - support as f32 / count as f32)
}

struct Evidence {
    inverse_depth: f32,
    source_ray: F3,
    normal: F3,
    cost: f32,
    depth_error: f32,
    /// Above zero when the point lies in front of the surface this view sees there.
    depth_ratio: f32,
}

fn evidence(level: &Grid, map: &[Plane], q: F3, inverse_depth: f32) -> Option<Evidence> {
    if q[2] <= 0.0 {
        return None;
    }
    let [u, v] = level.pixel(q);
    let at = level.index(u.round(), v.round())?;
    let observed = *map.get(at)?;
    if observed.cost > 0.42 {
        return None;
    }
    let source_ray = level.ray(u, v);
    let depth = observed.at(level.ray_at(at), source_ray);
    if depth <= 0.0 {
        return None;
    }
    Some(Evidence {
        inverse_depth: depth,
        source_ray,
        normal: observed.normal,
        cost: observed.cost,
        depth_error: ((inverse_depth / q[2]) / depth - 1.0).abs(),
        depth_ratio: (inverse_depth / q[2]) / depth - 1.0,
    })
}

fn back_projection(reference: &Grid, source: &Source, observed: &Evidence, x: f32, y: f32) -> f32 {
    let shifted = std::array::from_fn(|k| {
        observed.source_ray[k] - source.translation[k] * observed.inverse_depth
    });
    let back = rotate(&source.inverse, shifted);
    if back[2] <= 0.0 {
        return f32::INFINITY;
    }
    let [bx, by] = reference.pixel(back);
    (bx - x).hypot(by - y)
}

/// Experiment switches, read once from `SIGHT_*` environment variables.
struct Tuning {
    early: f32,
    subpixel: usize,
    depth_tol: f32,
    reproj_tol: f32,
    support: usize,
    speckle: f32,
    violations: usize,
    cell: f64,
    mean: bool,
    rescue: i32,
    rescue_accept: f32,
    dilation_fine: i32,
    angle_peak: f64,
    rel_sigma: f64,
    sigma_floor: f64,
    batch: usize,
}

fn tuning() -> &'static Tuning {
    static TUNING: OnceLock<Tuning> = OnceLock::new();
    TUNING.get_or_init(|| Tuning {
        early: knob("SIGHT_EARLY", 9.0),
        subpixel: knob("SIGHT_SUBPIXEL", 0.0) as usize,
        depth_tol: knob("SIGHT_DEPTH_TOL", 0.01),
        reproj_tol: knob("SIGHT_REPROJ_TOL", 1.0),
        support: knob("SIGHT_SUPPORT", 0.0) as usize,
        speckle: knob("SIGHT_SPECKLE", 0.0),
        violations: knob("SIGHT_VIOLATIONS", 0.0) as usize,
        cell: f64::from(knob("SIGHT_CELL", 0.8)),
        mean: knob("SIGHT_MEAN", 0.0) > 0.0,
        rescue: knob("SIGHT_RESCUE", 0.0) as i32,
        rescue_accept: knob("SIGHT_RESCUE_ACCEPT", 0.30),
        dilation_fine: knob("SIGHT_DILATION_FINE", 2.0) as i32,
        angle_peak: f64::from(knob("SIGHT_ANGLE_PEAK", 12.0)),
        rel_sigma: f64::from(knob("SIGHT_REL_SIGMA", f32::INFINITY)),
        sigma_floor: f64::from(knob("SIGHT_SIGMA_FLOOR", 0.35)),
        batch: knob("SIGHT_BATCH", 0.0) as usize,
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Role {
    Coarsest,
    Middle,
    Finest,
}

/// The depth maps one level down, used as a geometric prior at the finest level.
#[derive(Clone, Copy)]
struct Prior<'a> {
    grids: &'a [Grid],
    maps: &'a [Vec<Plane>],
}

struct Matcher<'a> {
    images: &'a [Option<&'a Level>],
    sources: &'a [Source],
    reference: &'a Level,
    role: Role,
    prior: Option<Prior<'a>>,
}

struct Pixel<'a> {
    x: usize,
    y: usize,
    ray: F3,
    patch: &'a Patch,
    sources: &'a [u8],
    /// A candidate whose best-ranked source already costs more than this cannot win.
    limit: f32,
}

impl Matcher<'_> {
    fn select(&self, ray: F3, seed: Plane) -> ([u8; MAX_SOURCES], u8) {
        let mut ranked = [(0.0, 0); MAX_SOURCES];
        for (i, source) in self.sources.iter().enumerate() {
            let q = source.to_source(ray, seed.inverse_depth);
            let valid = self.images[source.index].is_some_and(|image| {
                let [u, v] = image.pixel(q);
                q[2] > 0.0 && image.index(u, v).is_some_and(|j| image.bilinear[j])
            });
            let mut cost = if valid { 0.4 } else { 1.0 };
            if valid {
                if let Some(prior) = self.prior {
                    if let Some(found) = evidence(
                        &prior.grids[source.index],
                        &prior.maps[source.index],
                        q,
                        seed.inverse_depth,
                    ) {
                        cost = (found.depth_error * 10.0).min(0.7) + 0.25 * found.cost;
                    }
                }
            }
            ranked[i] = (cost, i as u8);
        }
        let count = self.sources.len();
        ranked[..count].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let used = if self.role == Role::Coarsest { count } else { count.min(3) };
        (ranked.map(|(_, i)| i), used as u8)
    }

    fn score(&self, plane: Plane, pixel: &Pixel<'_>) -> f32 {
        let denominator = dot32(plane.normal, pixel.ray);
        if denominator < 0.15 {
            return MAX_COST;
        }
        let plane_scale = plane.inverse_depth / denominator;
        let mut best = [MAX_COST; 3];
        for (rank, &i) in pixel.sources.iter().enumerate() {
            let source = &self.sources[usize::from(i)];
            let Some(image) = self.images[source.index] else {
                continue;
            };
            let q = source.to_source(pixel.ray, plane.inverse_depth);
            let mut cost = photo_cost(image, source, q, plane, plane_scale, pixel.patch);
            if rank == 0 && cost > pixel.limit {
                return MAX_COST;
            }
            if cost >= MAX_COST {
                continue;
            }
            if let Some(prior) = self.prior {
                cost += if let Some(found) = evidence(
                    &prior.grids[source.index],
                    &prior.maps[source.index],
                    q,
                    plane.inverse_depth,
                ) {
                    let angle = normal_cos(rotate(&source.rotation, plane.normal), found.normal);
                    let back = back_projection(
                        self.reference,
                        source,
                        &found,
                        pixel.x as f32,
                        pixel.y as f32,
                    );
                    0.12 * (found.depth_error / 0.018).min(1.0)
                        + 0.06 * (back / 2.0).min(1.0)
                        + 0.06 * (1.0 - angle.clamp(0.0, 1.0))
                } else {
                    0.09
                };
            }
            if cost < best[2] {
                best[2] = cost;
                if best[2] < best[1] {
                    best.swap(1, 2);
                }
                if best[1] < best[0] {
                    best.swap(0, 1);
                }
            }
        }
        if best[2] < MAX_COST {
            0.52 * best[0] + 0.32 * best[1] + 0.16 * best[2]
        } else if best[1] < MAX_COST {
            0.64 * best[0] + 0.36 * best[1] + 0.012
        } else if best[0] < MAX_COST {
            best[0] + if self.sources.len() > 1 { 0.10 } else { 0.0 }
        } else {
            MAX_COST
        }
    }

    /// Scores one hypothesis, keeps it in `best` if it wins, and returns its cost.
    fn attempt(&self, pixel: &mut Pixel<'_>, best: &mut Plane, range: [f32; 2], slack: f32, depth: f32, normal: F3) -> f32 {
        if !(depth >= range[0] && depth <= range[1]) {
            return MAX_COST;
        }
        pixel.limit = best.cost + slack;
        let mut plane = Plane {
            inverse_depth: depth,
            normal,
            cost: MAX_COST,
        };
        plane.cost = self.score(plane, pixel);
        if plane.cost < best.cost {
            *best = plane;
        }
        plane.cost
    }
}

fn transferred(coarse: &Grid, previous: &[Plane], ray: F3) -> [Plane; 4] {
    let [u, v] = coarse.pixel(ray);
    [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(dx, dy)| {
        let Some(i) = coarse.index(u.floor() + dx, v.floor() + dy) else {
            return Plane::INVALID;
        };
        let p = previous[i];
        Plane {
            inverse_depth: p.at(coarse.ray_at(i), ray),
            ..p
        }
    })
}

struct Job<'a> {
    images: &'a [Option<&'a Level>],
    index: usize,
    sources: &'a [Source],
    role: Role,
    seed: u64,
    range: ([f32; 2], f32),
    /// This view's grid and depth map one level down.
    previous: Option<(&'a Grid, &'a [Plane])>,
    prior: Option<Prior<'a>>,
}

/// PatchMatch over one view at one level. The second result marks pixels whose depth came from the
/// wide low-texture patch.
fn solve_level(job: &Job<'_>) -> (Vec<Plane>, Vec<u8>) {
    let tuning = tuning();
    let Some(image) = job.images[job.index] else {
        return (Vec::new(), Vec::new());
    };
    let role = job.role;
    let (range, seed) = job.range;
    let matcher = Matcher {
        images: job.images,
        sources: job.sources,
        reference: image,
        role,
        prior: job.prior,
    };
    let mut rng = Rng::new(job.seed);
    let mut planes = vec![Plane::INVALID; image.valid.len()];
    let mut wide = vec![0u8; image.valid.len()];
    let mut selected = vec![([0u8; MAX_SOURCES], 0u8); image.valid.len()];
    let span = range[1] - range[0];
    let baseline = job
        .sources
        .iter()
        .map(|s| dot32(s.translation, s.translation).sqrt())
        .sum::<f32>()
        / job.sources.len() as f32;
    let disparity_step = 1.0 / (image.focal * baseline);
    let sweeps = match role {
        Role::Coarsest => 5,
        Role::Middle => 2,
        Role::Finest => 1,
    };
    let coarsest = role == Role::Coarsest;
    let slack = if coarsest { MAX_COST } else { tuning.early };
    let long = image.width.max(image.height);
    let dilation = if coarsest || long < 220 {
        1
    } else if role == Role::Finest && long >= 1200 {
        tuning.dilation_fine
    } else {
        2
    };
    for sweep in 0..=sweeps {
        let reverse = sweep % 2 == 0;
        for yi in 0..image.height {
            let y = if reverse { image.height - 1 - yi } else { yi };
            for xi in 0..image.width {
                let x = if reverse { image.width - 1 - xi } else { xi };
                let i = y * image.width + x;
                if !image.valid[i] {
                    continue;
                }
                let patch = patch(image, x, y, dilation);
                if patch.count < 8 {
                    continue;
                }
                let ray = image.ray(x as f32, y as f32);
                let mut candidates = [Plane::INVALID; 4];
                if sweep == 0 {
                    if let Some((grid, previous)) = job.previous {
                        candidates = transferred(grid, previous, ray);
                        candidates.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
                    }
                    let select_seed = if candidates[0].inverse_depth > 0.0 {
                        candidates[0]
                    } else {
                        Plane {
                            inverse_depth: seed,
                            ..Plane::INVALID
                        }
                    };
                    selected[i] = matcher.select(ray, select_seed);
                }
                let (selected_sources, count_sources) = &selected[i];
                let mut pixel = Pixel {
                    x,
                    y,
                    ray,
                    patch: &patch,
                    sources: &selected_sources[..usize::from(*count_sources)],
                    limit: MAX_COST,
                };
                let mut best = planes[i];
                if sweep == 0 {
                    let mut last = Plane::INVALID;
                    for p in candidates.into_iter().take(if role == Role::Middle { 4 } else { 2 }) {
                        if p.inverse_depth > 0.0
                            && ((p.inverse_depth - last.inverse_depth).abs()
                                > disparity_step * 0.15
                                || normal_cos(p.normal, last.normal) < 0.98)
                        {
                            matcher.attempt(&mut pixel, &mut best, range, slack, p.inverse_depth, p.normal);
                            last = p;
                        }
                    }
                    if best.cost > 0.32 || coarsest {
                        matcher.attempt(&mut pixel, &mut best, range, slack, seed, Plane::INVALID.normal);
                        let steps = if coarsest { 5 } else { 2 };
                        for step in 0..steps {
                            let t = (step as f32 + rng.next_f64() as f32) / steps as f32;
                            matcher.attempt(&mut pixel, &mut best, range, slack, range[0] + span * t, Plane::INVALID.normal);
                        }
                    }
                } else {
                    let delta = if reverse { 1.0 } else { -1.0 };
                    for (u, v) in [(x as f32 + delta, y as f32), (x as f32, y as f32 + delta)] {
                        if let Some(j) = image.index(u, v) {
                            let p = planes[j];
                            let depth = p.at(image.ray(u, v), ray);
                            if (depth - best.inverse_depth).abs() > disparity_step * 0.09
                                || normal_cos(p.normal, best.normal) < 0.99
                            {
                                matcher.attempt(&mut pixel, &mut best, range, slack, depth, p.normal);
                            }
                        }
                    }
                    if best.inverse_depth > 0.0 {
                        let perturb = |rng: &mut Rng| rng.range(-1.0, 1.0) as f32;
                        let radius = if coarsest {
                            span * 0.40_f32.powi(sweep) + 0.5 * disparity_step
                        } else {
                            disparity_step * 0.7_f32.powi(sweep - 1)
                        };
                        let d = best.inverse_depth;
                        let n = best.normal;
                        let slope = match role {
                            Role::Coarsest => 0.5,
                            Role::Middle => 0.22,
                            Role::Finest => 0.10,
                        } * 0.73_f32.powi(sweep - 1);
                        let tilted = [
                            (n[0] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                            (n[1] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                            1.0,
                        ];
                        matcher.attempt(&mut pixel, &mut best, range, slack, d - radius, n);
                        matcher.attempt(&mut pixel, &mut best, range, slack, d + radius, n);
                        if role != Role::Finest {
                            let depth = best.inverse_depth + radius * 0.45 * perturb(&mut rng);
                            matcher.attempt(&mut pixel, &mut best, range, slack, depth, tilted);
                        } else if sweep == sweeps {
                            // Sub-pixel depth: fit a parabola through the cost at three depths.
                            let mut half = 0.5 * radius;
                            for _ in 0..tuning.subpixel {
                                let (d, n, at) = (best.inverse_depth, best.normal, best.cost);
                                let below = matcher.attempt(&mut pixel, &mut best, range, MAX_COST, d - half, n);
                                let above = matcher.attempt(&mut pixel, &mut best, range, MAX_COST, d + half, n);
                                let curvature = below + above - 2.0 * at;
                                if below < MAX_COST && above < MAX_COST && curvature > 1e-6 {
                                    let offset = (0.5 * half * (below - above) / curvature).clamp(-half, half);
                                    matcher.attempt(&mut pixel, &mut best, range, MAX_COST, d + offset, n);
                                }
                                half *= 0.5;
                            }
                        }
                    }
                }
                planes[i] = best;
            }
        }
    }
    if tuning.rescue > 1 && !coarsest {
        // Low texture: where the small patch found nothing, carry neighbouring planes in and test
        // them over a wider patch. Other views still have to confirm what is kept.
        for pass in 0..2 {
            let reverse = pass == 0;
            for yi in 0..image.height {
                let y = if reverse { image.height - 1 - yi } else { yi };
                for xi in 0..image.width {
                    let x = if reverse { image.width - 1 - xi } else { xi };
                    let i = y * image.width + x;
                    if !image.valid[i] || planes[i].cost <= 0.35 {
                        continue;
                    }
                    let patch = patch(image, x, y, dilation * tuning.rescue);
                    if patch.count < 12 {
                        continue;
                    }
                    let ray = image.ray(x as f32, y as f32);
                    let (selected_sources, count_sources) = &selected[i];
                    let mut pixel = Pixel {
                        x,
                        y,
                        ray,
                        patch: &patch,
                        sources: &selected_sources[..usize::from(*count_sources)],
                        limit: MAX_COST,
                    };
                    let mut best = Plane::INVALID;
                    if planes[i].inverse_depth > 0.0 {
                        matcher.attempt(&mut pixel, &mut best, range, MAX_COST, planes[i].inverse_depth, planes[i].normal);
                    }
                    let delta = if reverse { 1.0 } else { -1.0 };
                    for (u, v) in [(x as f32 + delta, y as f32), (x as f32, y as f32 + delta), (x as f32 - delta, y as f32), (x as f32, y as f32 - delta)] {
                        if let Some(j) = image.index(u, v) {
                            let p = planes[j];
                            if p.cost <= 0.35 {
                                matcher.attempt(&mut pixel, &mut best, range, MAX_COST, p.at(image.ray(u, v), ray), p.normal);
                            }
                        }
                    }
                    if best.cost < tuning.rescue_accept {
                        planes[i] = best;
                        wide[i] = 1;
                    }
                }
            }
        }
    }
    (planes, wide)
}

fn foreground_depth(view: &View<'_>, views: &[View<'_>]) -> Option<f64> {
    let sight = |v: &View<'_>| {
        let level = &v.levels[0];
        let ray = level.ray(
            (level.width - 1) as f32 * 0.5,
            (level.height - 1) as f32 * 0.5,
        );
        mv3(&v.inverse, &ray.map(f64::from))
    };
    let a = sight(view);
    let aa = dot(&a, &a);
    let mut depths = Vec::new();
    for other in views {
        let b = sight(other);
        let bb = dot(&b, &b);
        let ab = dot(&a, &b);
        let determinant = aa * bb - ab * ab;
        if determinant < 0.015 * aa * bb {
            continue;
        }
        let delta = sub(&other.center, &view.center);
        let ad = dot(&a, &delta);
        let bd = dot(&b, &delta);
        let depth = (ad * bb - bd * ab) / determinant;
        let other_depth = (ad * ab - bd * aa) / determinant;
        if depth > 0.0 && other_depth > 0.0 {
            let gap = std::array::from_fn(|k| depth * a[k] - other_depth * b[k] - delta[k]);
            if norm(&gap) < 0.2 * depth.min(other_depth) {
                depths.push(depth);
            }
        }
    }
    depths.sort_unstable_by(f64::total_cmp);
    depths.get(depths.len() / 2).copied()
}

fn depth_range(
    view: &View<'_>,
    views: &[View<'_>],
    model: &SparseModel,
    masked: bool,
) -> Option<([f32; 2], f32)> {
    let pose = view.pose;
    let mut seen = Vec::new();
    let mut visible = Vec::new();
    let level = &view.levels[0];
    for t in &model.tracks {
        let c = pose.to_camera(&t.xyz);
        if !(c[2] > 1e-8 && c[2].is_finite()) {
            continue;
        }
        let [u, v] = level.pixel(c.map(|v| v as f32));
        if !level
            .index(u.round(), v.round())
            .is_some_and(|i| level.valid[i])
        {
            continue;
        }
        if t.obs.iter().any(|&(i, _)| i == pose.frame_idx) {
            seen.push(c[2]);
        } else {
            visible.push(c[2]);
        }
    }
    if seen.len() < 6 {
        seen.extend(visible);
    }
    seen.sort_unstable_by(f64::total_cmp);
    if !seen.is_empty() {
        let last = seen.len() - 1;
        return Some((
            [
                (1.0 / (1.35 * seen[last * 98 / 100])) as f32,
                (1.0 / (0.7 * seen[last * 2 / 100])) as f32,
            ],
            (1.0 / seen[seen.len() / 2]) as f32,
        ));
    }
    if masked {
        if let Some(depth) = foreground_depth(view, views) {
            let radius = (0.85 * level.width.max(level.height) as f64 / f64::from(level.focal))
                .clamp(0.20, 0.69);
            return Some((
                [
                    (1.0 / (depth * (1.0 + radius))) as f32,
                    (1.0 / (depth * (1.0 - radius))) as f32,
                ],
                (1.0 / depth) as f32,
            ));
        }
    }
    let baseline = views
        .iter()
        .map(|v| norm(&sub(&v.center, &view.center)))
        .filter(|b| *b > 1e-8)
        .min_by(f64::total_cmp)?;
    Some((
        [(0.008 / baseline) as f32, (0.85 / baseline) as f32],
        (0.16 / baseline) as f32,
    ))
}

fn frustum_overlap(view: &View<'_>, other: &View<'_>, z: f64) -> (f64, f64) {
    let level = &view.levels[0];
    let destination = &other.levels[0];
    let mut valid = 0;
    let mut common = 0;
    let mut angles = 0.0;
    for y in 0..7 {
        for x in 0..7 {
            let u = (level.width - 1) * (2 * x + 1) / 14;
            let v = (level.height - 1) * (2 * y + 1) / 14;
            if !level.valid[v * level.width + u] {
                continue;
            }
            valid += 1;
            let target = world_point(view, level.ray(u as f32, v as f32), z);
            let in_camera = other.pose.to_camera(&target);
            if in_camera[2] <= 0.0 {
                continue;
            }
            let [u, v] = destination.pixel(in_camera.map(|p| p as f32));
            if destination
                .index(u.round(), v.round())
                .is_some_and(|i| destination.valid[i])
            {
                let a = unit(&sub(&target, &view.center));
                let b = unit(&sub(&target, &other.center));
                common += 1;
                angles += dot(&a, &b).clamp(-1.0, 1.0).acos();
            }
        }
    }
    if common > 0 {
        (common as f64 / valid as f64, angles / common as f64)
    } else {
        (0.0, 0.0)
    }
}

fn neighbours(
    views: &[View<'_>],
    index: usize,
    inverse_depth: f32,
    shared: &[Vec<usize>],
) -> Vec<Source> {
    let view = &views[index];
    let z = 1.0 / inverse_depth as f64;
    let forward = row(&view.pose.r_w2c, 2);
    let target = std::array::from_fn(|k| view.center[k] + z * forward[k]);
    let mut ranked = Vec::new();
    for (j, other) in views.iter().enumerate() {
        let delta = sub(&view.center, &other.center);
        let baseline = norm(&delta);
        if index == j || baseline < z * 0.0005 {
            continue;
        }
        let (overlap, mut angle) = frustum_overlap(view, other, z);
        let tracks = shared[index][j];
        if overlap == 0.0 {
            if tracks == 0 {
                continue;
            }
            angle = dot(&forward, &unit(&sub(&target, &other.center)))
                .clamp(-1.0, 1.0)
                .acos();
        }
        let degrees = angle.to_degrees();
        let below = (5.0 - degrees).max(0.0);
        let above = (degrees - 45.0).max(0.0);
        let angle_weight =
            1.0 / (1.0 + 0.055 * (degrees - tuning().angle_peak).abs() + 0.21 * below + 0.22 * above);
        let merit = angle_weight * (0.08 + overlap).sqrt() * (1.0 + 0.22 * (tracks as f64).ln_1p());
        ranked.push((merit, j, delta));
    }
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(MAX_SOURCES)
        .map(|(_, j, delta)| {
            let other = views[j].pose;
            let rotation = mul3(&other.r_w2c, &view.inverse);
            Source {
                index: j,
                rotation: rotation.map(|v| v as f32),
                inverse: tr3(&rotation).map(|v| v as f32),
                translation: mv3(&other.r_w2c, &delta).map(|v| v as f32),
            }
        })
        .collect()
}

fn shared_tracks(views: &[View<'_>], model: &SparseModel) -> Vec<Vec<usize>> {
    let by_frame: HashMap<_, _> = views
        .iter()
        .enumerate()
        .map(|(i, v)| (v.pose.frame_idx, i))
        .collect();
    let mut counts = vec![vec![0; views.len()]; views.len()];
    for track in &model.tracks {
        let members = track.obs.iter().fold(0u32, |bits, (frame, _)| {
            bits | by_frame.get(frame).map_or(0, |&i| 1 << i)
        });
        let mut remaining = members;
        while remaining != 0 {
            let i = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let mut others = remaining;
            while others != 0 {
                let j = others.trailing_zeros() as usize;
                others &= others - 1;
                counts[i][j] += 1;
                counts[j][i] += 1;
            }
        }
    }
    counts
}

fn median_filter(image: &Grid, map: &[Plane]) -> Vec<Plane> {
    map.iter()
        .enumerate()
        .map(|(i, &p)| {
            if p.cost > 0.40 {
                return Plane::INVALID;
            }
            let (x, y) = (i % image.width, i / image.width);
            let ray = image.ray_at(i);
            let mut local = [Plane::INVALID; 9];
            let mut count = 0;
            for v in y.saturating_sub(1)..=(y + 1).min(image.height - 1) {
                for u in x.saturating_sub(1)..=(x + 1).min(image.width - 1) {
                    let j = v * image.width + u;
                    let q = map[j];
                    if q.cost <= 0.40 {
                        let depth = q.at(image.ray_at(j), ray);
                        if depth > 0.0 {
                            local[count] = Plane {
                                inverse_depth: depth,
                                ..q
                            };
                            count += 1;
                        }
                    }
                }
            }
            if count < 4 {
                return Plane::INVALID;
            }
            let (_, median, _) = local[..count].select_nth_unstable_by(count / 2, |a, b| {
                a.inverse_depth.total_cmp(&b.inverse_depth)
            });
            let median = *median;
            if (p.inverse_depth - median.inverse_depth).abs() > 0.025 * median.inverse_depth {
                if local[..count]
                    .iter()
                    .filter(|q| (p.inverse_depth - q.inverse_depth).abs() < 0.012 * p.inverse_depth)
                    .count()
                    < 3
                {
                    return Plane::INVALID;
                }
                return p;
            }
            if median.cost <= p.cost + 0.045 {
                median
            } else {
                p
            }
        })
        .collect()
}

fn center_variance(pose: &CameraPose, direction: &V3) -> f64 {
    dot(direction, &mv3(&pose.cov_center, direction)).max(0.0)
}

fn world_point(view: &View<'_>, ray: F3, depth: f64) -> V3 {
    let delta = mv3(&view.inverse, &ray.map(|r| f64::from(r) * depth));
    std::array::from_fn(|k| view.center[k] + delta[k])
}

fn foreground_visible(xyz: &V3, masks: &[(&CameraPose, &MaskImage)]) -> bool {
    masks.iter().all(|(pose, mask)| {
        pose.project(xyz).is_none_or(|[u, v]| {
            let x = u.round() as i64;
            let y = v.round() as i64;
            x < 0
                || y < 0
                || x >= i64::from(mask.width)
                || y >= i64::from(mask.height)
                || mask.is_foreground(x, y)
        })
    })
}

/// Drops depth-map islands of fewer than `least` pixels: small patches that agree with nothing
/// around them are almost always wrong matches.
fn remove_speckles(grid: &Grid, map: &mut [Plane], least: usize) {
    let mut seen = vec![false; map.len()];
    let mut stack = Vec::new();
    let mut island = Vec::new();
    for start in 0..map.len() {
        if seen[start] || map[start].cost > 0.40 {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        island.clear();
        while let Some(i) = stack.pop() {
            island.push(i);
            let (x, y) = (i % grid.width, i / grid.width);
            let depth = map[i].inverse_depth;
            let mut visit = |j: usize| {
                if !seen[j] && map[j].cost <= 0.40 && (map[j].inverse_depth - depth).abs() < 0.01 * depth {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < grid.width {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - grid.width);
            }
            if y + 1 < grid.height {
                visit(i + grid.width);
            }
        }
        if island.len() < least {
            for &i in &island {
                map[i] = Plane::INVALID;
            }
        }
    }
}

/// One depth sample that other views confirmed, before fusion.
#[derive(Clone, Copy)]
struct Candidate {
    point: DensePoint,
    /// Size of the reference pixel at the point, in scene units.
    pitch: f32,
    /// Views that agree on the point, the reference included.
    views: u8,
}

const RECORD: usize = 36;
const VERTEX: usize = 27;
const SHARDS: usize = 128;

impl Candidate {
    fn write(&self, out: &mut Vec<u8>) {
        write_vertex(&self.point, out);
        out.push(self.views);
        out.extend_from_slice(&self.point.sigma_m.to_le_bytes());
        out.extend_from_slice(&self.pitch.to_le_bytes());
    }

    fn read(bytes: &[u8]) -> Self {
        let float = |at: usize| f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        Self {
            point: DensePoint {
                xyz: [float(0), float(4), float(8)],
                normal: [float(12), float(16), float(20)],
                rgb: [bytes[24], bytes[25], bytes[26]],
                sigma_m: float(28),
            },
            pitch: float(32),
            views: bytes[27],
        }
    }

    /// The octave of the pixel footprint and the cell of that size holding the point.
    fn cell(&self, top_band: i32) -> (i32, [i64; 3]) {
        let band = ((tuning().cell * std::f64::consts::SQRT_2 * f64::from(self.pitch)).log2().floor() as i32).min(top_band);
        let size = 2f64.powi(band);
        (band, self.point.xyz.map(|v| (f64::from(v) / size).floor() as i64))
    }

    fn shard(&self, top_band: i32) -> usize {
        let (band, cell) = self.cell(top_band);
        let mut hasher = CellHasher::default();
        for v in cell {
            std::hash::Hasher::write_i64(&mut hasher, v >> (top_band - band).min(62));
        }
        (std::hash::Hasher::finish(&hasher) % SHARDS as u64) as usize
    }
}

/// A PLY vertex as `write_ply` lays it out: position, normal, colour.
fn write_vertex(point: &DensePoint, out: &mut Vec<u8>) {
    for v in point.xyz.into_iter().chain(point.normal) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&point.rgb);
}

/// Merges the candidates of one shard. A cell is as large as the pixel footprint of the samples in
/// it, so near surfaces keep their detail and far ones are not over-counted; where samples of
/// different footprints overlap, the finer ones stay.
fn fuse(candidates: &[Candidate], top_band: i32) -> Vec<(DensePoint, u8)> {
    struct Cell {
        best: Candidate,
        anchor: [f32; 3],
        weight: f64,
        offset: [f64; 3],
        normal: [f64; 3],
        views: u8,
    }
    let mean = tuning().mean;
    let mut index = HashMap::with_capacity_and_hasher(candidates.len() / 2, std::hash::BuildHasherDefault::<CellHasher>::default());
    let mut cells: Vec<Cell> = Vec::new();
    let mut bands = std::collections::BTreeSet::new();
    for candidate in candidates {
        let key = candidate.cell(top_band);
        let weight = 1.0 / f64::from(candidate.point.sigma_m).powi(2).max(1e-30);
        let at = *index.entry(key).or_insert_with(|| {
            bands.insert(key.0);
            cells.push(Cell {
                best: *candidate,
                anchor: candidate.point.xyz,
                weight: 0.0,
                offset: [0.0; 3],
                normal: [0.0; 3],
                views: 0,
            });
            cells.len() - 1
        });
        let cell = &mut cells[at];
        cell.weight += weight;
        for k in 0..3 {
            cell.offset[k] += weight * f64::from(candidate.point.xyz[k] - cell.anchor[k]);
            cell.normal[k] += weight * f64::from(candidate.point.normal[k]);
        }
        cell.views = cell.views.max(candidate.views);
        if candidate.point.sigma_m < cell.best.point.sigma_m {
            cell.best = *candidate;
        }
    }
    let mut covered = vec![false; cells.len()];
    if bands.len() > 1 {
        for &(band, cell) in index.keys() {
            for &coarser in bands.range(band + 1..=band + 3) {
                let up = coarser - band;
                if let Some(&at) = index.get(&(coarser, cell.map(|v| v >> up))) {
                    covered[at] = true;
                }
            }
        }
    }
    cells
        .into_iter()
        .zip(covered)
        .filter(|(_, covered)| !covered)
        .map(|(cell, _)| {
            let mut point = cell.best.point;
            if mean {
                point.xyz = std::array::from_fn(|k| cell.anchor[k] + (cell.offset[k] / cell.weight) as f32);
                point.normal = unit(&cell.normal).map(|v| v as f32);
            }
            (point, cell.views)
        })
        .collect()
}

/// Where candidates wait for fusion: in memory, or in shard files beside a streamed PLY.
enum Sink {
    Memory(Vec<Vec<Candidate>>),
    Disk(PathBuf, Vec<std::fs::File>),
}

impl Sink {
    fn new(ply: Option<&Path>) -> Result<Self, String> {
        let Some(ply) = ply else {
            return Ok(Self::Memory(vec![Vec::new(); SHARDS]));
        };
        let mut name = ply.as_os_str().to_owned();
        name.push(".parts");
        let dir = PathBuf::from(name);
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let files = (0..SHARDS)
            .map(|s| {
                let path = dir.join(format!("{s:03}.candidates"));
                std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self::Disk(dir, files))
    }

    fn push(&mut self, per_view: Vec<Vec<Candidate>>, top_band: i32) -> Result<(), String> {
        let sorted: Vec<Vec<Vec<Candidate>>> = per_view
            .into_par_iter()
            .map(|candidates| {
                let mut shards = vec![Vec::new(); SHARDS];
                for candidate in candidates {
                    shards[candidate.shard(top_band)].push(candidate);
                }
                shards
            })
            .collect();
        match self {
            Self::Memory(shards) => {
                shards.par_iter_mut().enumerate().for_each(|(s, shard)| {
                    for view in &sorted {
                        shard.extend_from_slice(&view[s]);
                    }
                });
                Ok(())
            }
            Self::Disk(dir, files) => files.par_iter_mut().enumerate().try_for_each(|(s, file)| {
                let mut bytes = Vec::with_capacity(sorted.iter().map(|v| v[s].len()).sum::<usize>() * RECORD);
                for candidate in sorted.iter().flat_map(|v| &v[s]) {
                    candidate.write(&mut bytes);
                }
                file.write_all(&bytes).map_err(|e| format!("{}: {e}", dir.display()))
            }),
        }
    }

    /// Fuses every shard. Returns the points kept in memory, the fused count and the counts by
    /// agreeing views; with a PLY path the full cloud goes to that file and every `stride`-th point
    /// is kept in memory.
    fn finish(self, ply: Option<&Path>, top_band: i32, stride: usize) -> Result<(Vec<DensePoint>, usize, [usize; 3]), String> {
        let tally = |fused: &[(DensePoint, u8)]| {
            let mut confirmed = [0; 3];
            for (_, views) in fused {
                confirmed[usize::from((*views).clamp(2, 4)) - 2] += 1;
            }
            confirmed
        };
        let total = |parts: &[[usize; 3]]| std::array::from_fn(|k| parts.iter().map(|p| p[k]).sum());
        match self {
            Self::Memory(shards) => {
                let fused: Vec<_> = shards.into_par_iter().map(|shard| fuse(&shard, top_band)).collect();
                let confirmed: Vec<_> = fused.iter().map(|f| tally(f)).collect();
                let points: Vec<_> = fused.into_iter().flatten().map(|(point, _)| point).collect();
                let count = points.len();
                Ok((points, count, total(&confirmed)))
            }
            Self::Disk(dir, files) => {
                drop(files);
                let ply = ply.ok_or("dense: no file to stream to")?;
                let failed = |e: std::io::Error| format!("{}: {e}", dir.display());
                let parts: Vec<_> = (0..SHARDS)
                    .into_par_iter()
                    .map(|s| {
                        let source = dir.join(format!("{s:03}.candidates"));
                        let bytes = std::fs::read(&source).map_err(failed)?;
                        let candidates: Vec<_> = bytes.chunks_exact(RECORD).map(Candidate::read).collect();
                        drop(bytes);
                        let fused = fuse(&candidates, top_band);
                        drop(candidates);
                        let mut body = Vec::with_capacity(fused.len() * VERTEX);
                        for (point, _) in &fused {
                            write_vertex(point, &mut body);
                        }
                        std::fs::write(dir.join(format!("{s:03}.vertices")), &body).map_err(failed)?;
                        std::fs::remove_file(&source).map_err(failed)?;
                        let sample: Vec<_> = fused.iter().step_by(stride).map(|(point, _)| *point).collect();
                        Ok((sample, fused.len(), tally(&fused)))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let count = parts.iter().map(|p| p.1).sum();
                let wrote = |e: std::io::Error| format!("{}: {e}", ply.display());
                let mut out = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(ply).map_err(wrote)?);
                out.write_all(ply_header(count).as_bytes()).map_err(wrote)?;
                let mut buffer = vec![0u8; 1 << 22];
                for s in 0..SHARDS {
                    let mut part = std::fs::File::open(dir.join(format!("{s:03}.vertices"))).map_err(failed)?;
                    loop {
                        let read = part.read(&mut buffer).map_err(failed)?;
                        if read == 0 {
                            break;
                        }
                        out.write_all(&buffer[..read]).map_err(wrote)?;
                    }
                }
                out.flush().map_err(wrote)?;
                std::fs::remove_dir_all(&dir).map_err(failed)?;
                let confirmed: Vec<_> = parts.iter().map(|p| p.2).collect();
                Ok((parts.into_iter().flat_map(|p| p.0).collect(), count, total(&confirmed)))
            }
        }
    }
}

/// The header `write_ply` writes for a cloud without faces.
fn ply_header(count: usize) -> String {
    let mut header = format!("ply\nformat binary_little_endian 1.0\nelement vertex {count}\n");
    for name in ["x", "y", "z", "nx", "ny", "nz"] {
        header.push_str(&format!("property float {name}\n"));
    }
    for name in ["red", "green", "blue"] {
        header.push_str(&format!("property uchar {name}\n"));
    }
    header.push_str("end_header\n");
    header
}

fn consistent_points(
    views: &[View<'_>],
    sources: &[Source],
    maps: &[Vec<Plane>],
    wide: &[u8],
    index: usize,
    masks: &[(&CameraPose, &MaskImage)],
    img: &Img,
) -> Vec<Candidate> {
    let tuning = tuning();
    let view = &views[index];
    let image = &view.top;
    let mut points = Vec::new();
    let required = if tuning.support > 0 {
        tuning.support
    } else if sources.len() >= 5 {
        3
    } else {
        2
    };
    for (i, &plane) in maps[index].iter().enumerate() {
        if plane.cost > 0.35 {
            continue;
        }
        let (x, y) = ((i % image.width) as f32, (i / image.width) as f32);
        let ray = image.ray(x, y);
        let depth = 1.0 / f64::from(plane.inverse_depth);
        let world = world_point(view, ray, depth);
        let reference_normal = mv3(&view.inverse, &unit(&plane.normal.map(f64::from)));
        let direction = unit(&sub(&world, &view.center));
        let reference_variance = center_variance(view.pose, &direction);
        let pitch = depth / f64::from(image.focal);
        let mut weight_sum = 0.0;
        let mut position = [0.0; 3];
        let mut normal = [0.0; 3];
        let mut uncertainty = 0.0;
        let mut support = 0;
        let mut violations = 0;
        for source in sources {
            let other = &views[source.index];
            let q = source.to_source(ray, plane.inverse_depth);
            let Some(found) = evidence(&other.top, &maps[source.index], q, plane.inverse_depth) else {
                continue;
            };
            if found.depth_ratio > 0.03 {
                violations += 1;
            }
            if found.depth_error >= tuning.depth_tol
                || back_projection(image, source, &found, x, y) >= tuning.reproj_tol
            {
                continue;
            }
            let other_normal = mv3(&other.inverse, &unit(&found.normal.map(f64::from)));
            if dot(&reference_normal, &other_normal) <= 0.6 {
                continue;
            }
            let other_point = world_point(
                other,
                found.source_ray,
                1.0 / f64::from(found.inverse_depth),
            );
            let offset = sub(&other_point, &world);
            let cosine = dot(&direction, &unit(&sub(&world, &other.center))).clamp(-1.0, 1.0);
            let sine_squared = (1.0 - cosine * cosine).max(1e-5);
            let variance = (pitch * (0.15 + f64::from(plane.cost + found.cost))).powi(2)
                / sine_squared
                + reference_variance
                + center_variance(other.pose, &direction);
            let weight = 1.0 / variance.max(1e-18);
            for k in 0..3 {
                position[k] += weight * offset[k];
                normal[k] += weight * other_normal[k];
            }
            uncertainty += weight * dot(&offset, &offset);
            weight_sum += weight;
            support += 1;
        }
        if support < required || (tuning.violations > 0 && violations >= tuning.violations) {
            continue;
        }
        let covariance = support as f64 / weight_sum;
        let reference_weight = weight_sum / support as f64;
        weight_sum += reference_weight;
        let mean_offset = position.map(|v| v / weight_sum);
        let xyz = std::array::from_fn(|k| (world[k] + mean_offset[k]) as f32);
        let stored = xyz.map(f64::from);
        if !foreground_visible(&stored, masks) {
            continue;
        }
        let normal = unit(&std::array::from_fn(|k| {
            normal[k] + reference_weight * reference_normal[k]
        }));
        let Some([u, v]) = view.pose.project(&stored) else {
            continue;
        };
        let spread = (uncertainty / weight_sum - dot(&mean_offset, &mean_offset)).max(0.0);
        let floor = if wide[i] != 0 { 2.0 * tuning.sigma_floor } else { tuning.sigma_floor };
        let sigma = (spread + covariance + (floor * pitch).powi(2)).sqrt();
        if sigma > tuning.rel_sigma * pitch || !(sigma.is_finite() && pitch > 0.0) || xyz.iter().any(|v| !v.is_finite()) {
            continue;
        }
        points.push(Candidate {
            point: DensePoint {
                xyz,
                normal: normal.map(|v| -v as f32),
                rgb: img.sample(u, v),
                sigma_m: sigma as f32,
            },
            pitch: pitch as f32,
            views: (support + 1).min(255) as u8,
        });
    }
    points
}

pub fn reconstruct_dense(
    packet: &IngestedPacket,
    model: &SparseModel,
) -> Result<DenseCloud, String> {
    reconstruct_dense_with(packet, model, &DenseOptions::default()).map(|(cloud, _)| cloud)
}

pub fn reconstruct_dense_with(
    packet: &IngestedPacket,
    model: &SparseModel,
    options: &DenseOptions,
) -> Result<(DenseCloud, DenseStats), String> {
    reconstruct_dense_to(packet, model, options, None)
}

/// Most points handed back in memory when the cloud itself is streamed to a file.
const SAMPLE: usize = 4_000_000;

/// The dense stage. With `ply`, candidates wait in shard files beside it, the fused cloud is
/// written there in the layout of `write_ply`, and the returned cloud is an even sample of it, so
/// memory stays bounded however many points there are.
pub fn reconstruct_dense_to(
    packet: &IngestedPacket,
    model: &SparseModel,
    options: &DenseOptions,
    ply: Option<&Path>,
) -> Result<(DenseCloud, DenseStats), String> {
    let tuning = tuning();
    let registered: Vec<_> = model
        .poses
        .iter()
        .filter(|p| {
            p.registered
                && p.focal.is_finite()
                && p.focal > 0.0
                && p.frame_idx < packet.frames.len()
                && (!packet.has_masks || packet.masks.get(p.frame_idx).is_some_and(Option::is_some))
        })
        .collect();
    if registered.len() < 2 {
        return Err("dense: need at least two usable registered views".into());
    }
    let (long, short) = registered
        .iter()
        .map(|p| &packet.frames[p.frame_idx])
        .map(|f| (f.width.max(f.height) as usize, f.width.min(f.height) as usize))
        .max()
        .unwrap_or((0, 0));
    let (quality, width, count) = options.plan(
        if long == 0 { 1 << 20 } else { long },
        if long == 0 { 0.75 } else { short as f64 / long as f64 },
        registered.len(),
        rayon::current_num_threads(),
        packet.has_masks,
    );
    let widths = level_widths(width);
    let (&top_width, lower) = widths.split_last().unwrap();
    let cpu_start = process_usage().0;
    let mut clock = std::time::Instant::now();
    let mut seconds: Vec<(&'static str, f64)> = Vec::new();
    let mut lap = |name: &'static str| {
        let spent = clock.elapsed().as_secs_f64();
        clock = std::time::Instant::now();
        match seconds.iter_mut().find(|(n, _)| *n == name) {
            Some(entry) => entry.1 += spent,
            None => seconds.push((name, spent)),
        }
    };
    let mask_for = |pose: &CameraPose| packet.masks.get(pose.frame_idx).and_then(Option::as_ref);
    let masks: Vec<_> = registered
        .iter()
        .filter_map(|&pose| mask_for(pose).map(|mask| (pose, mask)))
        .collect();
    let views: Vec<_> = (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let pose = registered[i * (registered.len() - 1) / (count - 1)];
            let path = packet.frames[pose.frame_idx].path.as_path();
            let img = load(path.to_str()?).ok()?;
            let mask = mask_for(pose);
            let bounds = image_bounds(&img, mask, pose)?;
            Some(View {
                pose,
                path,
                mask,
                bounds,
                levels: lower.iter().map(|&width| Level::new(&img, mask, pose, bounds, width)).collect(),
                top: Grid::fit(pose, bounds, top_width).0,
                center: pose.center(),
                inverse: tr3(&pose.r_w2c),
            })
        })
        .collect();
    if views.len() < 2 {
        return Err("dense: fewer than two registered images could be decoded".into());
    }
    lap("pyramids");
    let ranges: Vec<_> = views
        .iter()
        .map(|v| depth_range(v, &views, model, packet.has_masks))
        .collect();
    let shared = shared_tracks(&views, model);
    let sources: Vec<_> = (0..views.len())
        .map(|i| ranges[i].map_or_else(Vec::new, |(_, seed)| neighbours(&views, i, seed, &shared)))
        .collect();
    let solvable: Vec<_> = (0..views.len()).map(|i| ranges[i].is_some() && !sources[i].is_empty()).collect();
    let seed = |i: usize, level: usize| (i * widths.len() + level + 1) as u64;

    // Every level below the finest, for all views at once.
    let mut maps: Vec<Vec<Plane>> = Vec::new();
    for level in 0..lower.len() {
        let images: Vec<_> = views.iter().map(|v| Some(&v.levels[level])).collect();
        let grids: Vec<_> = views.iter().map(|v| v.levels[level.saturating_sub(1)].grid).collect();
        maps = (0..views.len())
            .into_par_iter()
            .map(|i| {
                if !solvable[i] {
                    return vec![Plane::INVALID; views[i].levels[level].valid.len()];
                }
                solve_level(&Job {
                    images: &images,
                    index: i,
                    sources: &sources[i],
                    role: if level == 0 { Role::Coarsest } else { Role::Middle },
                    seed: seed(i, level),
                    range: ranges[i].unwrap(),
                    previous: (level > 0).then(|| (&grids[i], maps[i].as_slice())),
                    prior: None,
                })
                .0
            })
            .collect();
        lap(["level 0", "level 1", "level 2"][level.min(2)]);
    }

    // The finest level, a batch of reference views at a time: only the images and depth maps a
    // batch needs are alive, and its confirmed points leave for the sink before the next starts.
    let below: Vec<_> = views.iter().map(|v| v.levels[lower.len() - 1].grid).collect();
    let mut users = vec![Vec::new(); views.len()];
    let mut last_reader: Vec<_> = (0..views.len()).collect();
    for (i, list) in sources.iter().enumerate().filter(|(i, _)| solvable[*i]) {
        users[i].push(i);
        for source in list {
            users[source.index].push(i);
            last_reader[source.index] = last_reader[source.index].max(i);
        }
    }
    let mut pitches: Vec<_> = (0..views.len())
        .filter_map(|i| ranges[i].map(|(_, seed)| 1.0 / f64::from(seed * views[i].top.focal)))
        .collect();
    pitches.sort_unstable_by(f64::total_cmp);
    let top_band = pitches.get(pitches.len() / 2).map_or(0, |p| p.log2().floor() as i32) + 8;
    let mut sink = Sink::new(ply)?;
    let mut stats = DenseStats {
        quality: quality.as_str().into(),
        width: views.iter().map(|v| v.top.width.max(v.top.height)).max().unwrap_or(0),
        views: views.len(),
        registered: registered.len(),
        levels: widths.clone(),
        ..DenseStats::default()
    };
    let mut solved = vec![false; views.len()];
    let mut tops: Vec<Option<Level>> = views.iter().map(|_| None).collect();
    let mut finals: Vec<Vec<Plane>> = vec![Vec::new(); views.len()];
    let mut wides: Vec<Vec<u8>> = vec![Vec::new(); views.len()];
    let batch = if tuning.batch > 0 { tuning.batch } else { rayon::current_num_threads().max(2) };
    let least = (f64::from(tuning.speckle) * (top_width as f64 / 960.0).powi(2)).round() as usize;
    for start in (0..views.len()).step_by(batch) {
        let end = (start + batch).min(views.len());
        let mut todo: Vec<_> = (start..end)
            .flat_map(|i| sources[i].iter().map(|s| s.index).chain([i]))
            .filter(|&i| solvable[i] && !solved[i])
            .collect();
        todo.sort_unstable();
        todo.dedup();
        let mut wanted: Vec<_> = todo
            .iter()
            .flat_map(|&i| sources[i].iter().map(|s| s.index).chain([i]))
            .filter(|&i| tops[i].is_none())
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        let built: Vec<_> = wanted
            .par_iter()
            .map(|&i| views[i].finest(top_width).map(|(level, _)| level))
            .collect();
        for (i, level) in wanted.into_iter().zip(built) {
            tops[i] = level;
        }
        let images: Vec<_> = tops.iter().map(Option::as_ref).collect();
        let prior = Prior {
            grids: &below,
            maps: &maps,
        };
        let done: Vec<_> = todo
            .par_iter()
            .map(|&i| {
                let (map, wide) = solve_level(&Job {
                    images: &images,
                    index: i,
                    sources: &sources[i],
                    role: Role::Finest,
                    seed: seed(i, lower.len()),
                    range: ranges[i].unwrap(),
                    previous: Some((&below[i], maps[i].as_slice())),
                    prior: Some(prior),
                });
                let mut map = median_filter(&views[i].top, &map);
                if least > 1 {
                    remove_speckles(&views[i].top, &mut map, least);
                }
                let pixels = images[i].map_or(0, |image| image.valid.iter().filter(|&&v| v).count());
                (map, wide, pixels)
            })
            .collect();
        for (i, (map, wide, pixels)) in todo.into_iter().zip(done) {
            stats.pixels += pixels;
            stats.matched += map.iter().filter(|p| p.cost <= 0.35).count();
            finals[i] = map;
            wides[i] = wide;
            solved[i] = true;
        }
        for i in 0..views.len() {
            if users[i].iter().all(|&u| solved[u]) {
                tops[i] = None;
                maps[i] = Vec::new();
            }
        }
        lap("finest level");
        let confirmed: Vec<_> = (start..end)
            .into_par_iter()
            .map(|i| {
                if finals[i].is_empty() {
                    return Vec::new();
                }
                let Some(img) = views[i].path.to_str().and_then(|p| load(p).ok()) else {
                    return Vec::new();
                };
                consistent_points(&views, &sources[i], &finals, &wides[i], i, &masks, &img)
            })
            .collect();
        stats.consistent += confirmed.iter().map(Vec::len).sum::<usize>();
        lap("consistency");
        sink.push(confirmed, top_band)?;
        for i in 0..views.len() {
            if last_reader[i] < end {
                finals[i] = Vec::new();
                wides[i] = Vec::new();
            }
        }
        lap("fusion");
    }
    let stride = if ply.is_some() { stats.consistent.div_ceil(SAMPLE).max(1) } else { 1 };
    let (points, fused, confirmed) = sink.finish(ply, top_band, stride)?;
    stats.points = fused;
    stats.sampled = points.len();
    stats.confirmed = confirmed;
    lap("fusion");
    stats.seconds = seconds;
    let (cpu, peak) = process_usage();
    stats.cpu_seconds = cpu.zip(cpu_start).map(|(end, start)| end - start);
    stats.peak_memory = peak;
    Ok((
        DenseCloud {
            points,
            faces: Vec::new(),
            kind: "dense MVS".into(),
        },
        stats,
    ))
}
