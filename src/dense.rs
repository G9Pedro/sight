use crate::auto_types::{
    CameraPose, DenseCloud, DensePoint, IngestedPacket, MaskImage, SparseModel,
};
use crate::geom::{dot, mul3, mv3, norm, row, sub, tr3, unit, Rng, V3};
use crate::image::{load, Img};
use rayon::prelude::*;
use std::collections::HashMap;

const LEVELS: usize = 3;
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
    pub points: usize,
    /// Wall seconds per phase: image pyramids, each PatchMatch level, filtering, consistency, merging.
    pub seconds: Vec<(&'static str, f64)>,
}

impl DenseStats {
    /// Fraction of depth-map pixels that became multi-view-consistent points.
    pub fn coverage(&self) -> f64 {
        self.consistent as f64 / self.pixels.max(1) as f64
    }
}

fn level_widths(top: usize) -> [usize; LEVELS] {
    if top <= 480 {
        [top / 3, top * 2 / 3, top]
    } else {
        [top / 4, top / 2, top]
    }
}

struct Level {
    width: usize,
    height: usize,
    focal: f32,
    cx: f32,
    cy: f32,
    gray: Vec<f32>,
    valid: Vec<bool>,
    bilinear: Vec<bool>,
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
        [left, top, right, bottom]: [f64; 4],
        limit: usize,
    ) -> Self {
        let shrink = ((right - left).max(bottom - top) / (limit - 1) as f64).max(1.0);
        let width = ((right - left) / shrink).floor() as usize + 1;
        let height = ((bottom - top) / shrink).floor() as usize + 1;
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
            width,
            height,
            focal: (pose.focal / shrink) as f32,
            cx: ((pose.cx - left) / shrink) as f32,
            cy: ((pose.cy - top) / shrink) as f32,
            gray,
            valid,
            bilinear,
        }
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

struct View<'a> {
    pose: &'a CameraPose,
    img: Img,
    levels: [Level; LEVELS],
    center: V3,
    inverse: [f64; 9],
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

#[derive(Clone, Copy, Default)]
struct Sample {
    dx: f32,
    dy: f32,
    value: f32,
    weight: f32,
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

fn patch(level: &Level, x: usize, y: usize, dilation: i32) -> ([Sample; PATCH.len()], usize) {
    let mut samples = [Sample::default(); PATCH.len()];
    let mut count = 0;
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
        samples[count] = Sample {
            dx: dx as f32 * pitch,
            dy: dy as f32 * pitch,
            value,
            weight: 1.0 / (1.0 + (dx * dx + dy * dy) as f32 * 0.16 + contrast * contrast),
        };
        count += 1;
    }
    (samples, count)
}

#[inline]
fn photo_cost(
    image: &Level,
    source: &Source,
    center: F3,
    plane: Plane,
    plane_scale: f32,
    patch: &[Sample],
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
    let dx: F3 = std::array::from_fn(|k| source.rotation[k * 3] + source.translation[k] * scale_x);
    let dy: F3 =
        std::array::from_fn(|k| source.rotation[k * 3 + 1] + source.translation[k] * scale_y);
    let [mut w, mut a, mut b, mut aa, mut bb, mut ab] = [0.0; 6];
    let mut support = 0;
    for sample in patch {
        let q: F3 = std::array::from_fn(|k| center[k] + dx[k] * sample.dx + dy[k] * sample.dy);
        if q[2] <= 0.0 {
            continue;
        }
        let [u, v] = image.pixel(q);
        let Some(value) = image.sample(u, v) else {
            continue;
        };
        let wa = sample.weight * sample.value;
        let wb = sample.weight * value;
        w += sample.weight;
        a += wa;
        b += wb;
        aa += wa * sample.value;
        bb += wb * value;
        ab += wa * value;
        support += 1;
    }
    if support < 8 || support * 3 < patch.len() * 2 {
        return MAX_COST;
    }
    let va = aa - a * a / w;
    let vb = bb - b * b / w;
    if va.min(vb) < 0.00018 * w {
        return MAX_COST;
    }
    let zncc = ((ab - a * b / w) / (va * vb).sqrt()).clamp(-1.0, 1.0);
    1.0 - zncc + 0.16 * (1.0 - support as f32 / patch.len() as f32)
}

struct Evidence {
    inverse_depth: f32,
    source_ray: F3,
    normal: F3,
    cost: f32,
    depth_error: f32,
}

fn evidence(level: &Level, map: &[Plane], q: F3, inverse_depth: f32) -> Option<Evidence> {
    if q[2] <= 0.0 {
        return None;
    }
    let [u, v] = level.pixel(q);
    let at = level.index(u.round(), v.round())?;
    let observed = map[at];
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
    })
}

fn back_projection(reference: &Level, source: &Source, observed: &Evidence, x: f32, y: f32) -> f32 {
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

struct Matcher<'a, 'b> {
    views: &'a [View<'b>],
    sources: &'a [Source],
    reference: &'a Level,
    level: usize,
    prior: Option<&'a [Vec<Plane>]>,
}

struct Pixel<'a> {
    x: usize,
    y: usize,
    ray: F3,
    samples: &'a [Sample],
    sources: &'a [usize],
}

impl Matcher<'_, '_> {
    fn select(&self, ray: F3, seed: Plane) -> ([usize; MAX_SOURCES], usize) {
        let mut ranked = [(0.0, 0); MAX_SOURCES];
        for (i, source) in self.sources.iter().enumerate() {
            let q = source.to_source(ray, seed.inverse_depth);
            let image = &self.views[source.index].levels[self.level];
            let [u, v] = image.pixel(q);
            let valid = q[2] > 0.0 && image.index(u, v).is_some_and(|j| image.bilinear[j]);
            let mut cost = if valid { 0.4 } else { 1.0 };
            if valid {
                if let Some(prior) = self.prior {
                    let coarse = &self.views[source.index].levels[self.level - 1];
                    if let Some(found) =
                        evidence(coarse, &prior[source.index], q, seed.inverse_depth)
                    {
                        cost = (found.depth_error * 10.0).min(0.7) + 0.25 * found.cost;
                    }
                }
            }
            ranked[i] = (cost, i);
        }
        let count = self.sources.len();
        ranked[..count].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let used = if self.level == 0 { count } else { count.min(3) };
        (ranked.map(|(_, i)| i), used)
    }

    fn score(&self, plane: Plane, pixel: &Pixel<'_>) -> f32 {
        let denominator = dot32(plane.normal, pixel.ray);
        if denominator < 0.15 {
            return MAX_COST;
        }
        let plane_scale = plane.inverse_depth / denominator;
        let mut best = [MAX_COST; 3];
        for &i in pixel.sources {
            let source = &self.sources[i];
            let image = &self.views[source.index].levels[self.level];
            let q = source.to_source(pixel.ray, plane.inverse_depth);
            let mut cost = photo_cost(image, source, q, plane, plane_scale, pixel.samples);
            if cost >= MAX_COST {
                continue;
            }
            if let Some(prior) = self.prior {
                let coarse = &self.views[source.index].levels[self.level - 1];
                cost += if let Some(found) =
                    evidence(coarse, &prior[source.index], q, plane.inverse_depth)
                {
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
}

fn transferred(coarse: &Level, previous: &[Plane], ray: F3) -> [Plane; 4] {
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

fn solve_level(
    views: &[View<'_>],
    index: usize,
    sources: &[Source],
    level: usize,
    (range, seed): ([f32; 2], f32),
    previous: Option<&[Vec<Plane>]>,
) -> Vec<Plane> {
    let image = &views[index].levels[level];
    let matcher = Matcher {
        views,
        sources,
        reference: image,
        level,
        prior: previous.filter(|_| level + 1 == LEVELS),
    };
    let mut rng = Rng::new((index * LEVELS + level + 1) as u64);
    let mut planes = vec![Plane::INVALID; image.valid.len()];
    let mut selected = vec![([0; MAX_SOURCES], 0); image.valid.len()];
    let span = range[1] - range[0];
    let baseline = sources
        .iter()
        .map(|s| dot32(s.translation, s.translation).sqrt())
        .sum::<f32>()
        / sources.len() as f32;
    let disparity_step = 1.0 / (image.focal * baseline);
    let sweeps = [5, 2, 1][level];
    for sweep in 0..=sweeps {
        let reverse = sweep % 2 == 0;
        let dilation = if level > 0 && image.width.max(image.height) >= 220 {
            2
        } else {
            1
        };
        for yi in 0..image.height {
            let y = if reverse { image.height - 1 - yi } else { yi };
            for xi in 0..image.width {
                let x = if reverse { image.width - 1 - xi } else { xi };
                let i = y * image.width + x;
                if !image.valid[i] {
                    continue;
                }
                let (samples, count) = patch(image, x, y, dilation);
                if count < 8 {
                    continue;
                }
                let ray = image.ray(x as f32, y as f32);
                let mut candidates = [Plane::INVALID; 4];
                if sweep == 0 {
                    if let Some(previous) = previous {
                        candidates =
                            transferred(&views[index].levels[level - 1], &previous[index], ray);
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
                let pixel = Pixel {
                    x,
                    y,
                    ray,
                    samples: &samples[..count],
                    sources: &selected_sources[..*count_sources],
                };
                let mut best = planes[i];
                let mut try_plane = |depth: f32, normal: F3| {
                    if depth >= range[0] && depth <= range[1] {
                        let mut p = Plane {
                            inverse_depth: depth,
                            normal,
                            cost: MAX_COST,
                        };
                        p.cost = matcher.score(p, &pixel);
                        if p.cost < best.cost {
                            best = p;
                        }
                    }
                    best
                };
                if sweep == 0 {
                    let mut current = Plane::INVALID;
                    let mut last = Plane::INVALID;
                    for p in candidates.into_iter().take(if level == 1 { 4 } else { 2 }) {
                        if p.inverse_depth > 0.0
                            && ((p.inverse_depth - last.inverse_depth).abs()
                                > disparity_step * 0.15
                                || normal_cos(p.normal, last.normal) < 0.98)
                        {
                            current = try_plane(p.inverse_depth, p.normal);
                            last = p;
                        }
                    }
                    if current.cost > 0.32 || level == 0 {
                        try_plane(seed, Plane::INVALID.normal);
                        let steps = if level == 0 { 5 } else { 2 };
                        for step in 0..steps {
                            let t = (step as f32 + rng.next_f64() as f32) / steps as f32;
                            try_plane(range[0] + span * t, Plane::INVALID.normal);
                        }
                    }
                } else {
                    let delta = if reverse { 1.0 } else { -1.0 };
                    let mut current = planes[i];
                    for (u, v) in [(x as f32 + delta, y as f32), (x as f32, y as f32 + delta)] {
                        if let Some(j) = image.index(u, v) {
                            let p = planes[j];
                            let depth = p.at(image.ray(u, v), ray);
                            if (depth - current.inverse_depth).abs() > disparity_step * 0.09
                                || normal_cos(p.normal, current.normal) < 0.99
                            {
                                current = try_plane(depth, p.normal);
                            }
                        }
                    }
                    if current.inverse_depth > 0.0 {
                        let perturb = |rng: &mut Rng| rng.range(-1.0, 1.0) as f32;
                        let radius = if level == 0 {
                            span * 0.40_f32.powi(sweep) + 0.5 * disparity_step
                        } else {
                            disparity_step * 0.7_f32.powi(sweep - 1)
                        };
                        let d = current.inverse_depth;
                        let n = current.normal;
                        let slope = [0.5, 0.22, 0.10][level] * 0.73_f32.powi(sweep - 1);
                        let tilted = [
                            (n[0] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                            (n[1] + slope * perturb(&mut rng)).clamp(-2.5, 2.5),
                            1.0,
                        ];
                        try_plane(d - radius, n);
                        let current = try_plane(d + radius, n);
                        if level < 2 {
                            try_plane(
                                current.inverse_depth + radius * 0.45 * perturb(&mut rng),
                                tilted,
                            );
                        }
                    }
                }
                planes[i] = best;
            }
        }
    }
    planes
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
            1.0 / (1.0 + 0.055 * (degrees - 12.0).abs() + 0.21 * below + 0.22 * above);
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

fn median_filter(image: &Level, map: &[Plane]) -> Vec<Plane> {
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

fn consistent_points(
    views: &[View<'_>],
    sources: &[Source],
    maps: &[Vec<Plane>],
    level: usize,
    index: usize,
    masks: &[(&CameraPose, &MaskImage)],
) -> Vec<(DensePoint, f64)> {
    let view = &views[index];
    let image = &view.levels[level];
    let mut points = Vec::new();
    let required = if sources.len() >= 5 { 3 } else { 2 };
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
        for source in sources {
            let other = &views[source.index];
            let q = source.to_source(ray, plane.inverse_depth);
            let Some(found) = evidence(
                &other.levels[level],
                &maps[source.index],
                q,
                plane.inverse_depth,
            ) else {
                continue;
            };
            if found.depth_error >= 0.01 || back_projection(image, source, &found, x, y) >= 1.0 {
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
        if support < required {
            continue;
        }
        let covariance = f64::from(support) / weight_sum;
        let reference_weight = weight_sum / f64::from(support);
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
        let sigma_m = (spread + covariance + (0.35 * pitch).powi(2)).sqrt() as f32;
        points.push((
            DensePoint {
                xyz,
                normal: normal.map(|v| -v as f32),
                rgb: view.img.sample(u, v),
                sigma_m,
            },
            pitch,
        ));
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
    let last_level = LEVELS - 1;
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
    let mut clock = std::time::Instant::now();
    let mut seconds = Vec::new();
    let mut lap = |name: &'static str| {
        seconds.push((name, clock.elapsed().as_secs_f64()));
        clock = std::time::Instant::now();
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
            let img = load(packet.frames[pose.frame_idx].path.to_str()?).ok()?;
            let mask = mask_for(pose);
            let bounds = image_bounds(&img, mask, pose)?;
            let levels = widths.map(|width| Level::new(&img, mask, pose, bounds, width));
            Some(View {
                pose,
                img,
                levels,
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
    let mut maps = None;
    for level in 0..=last_level {
        maps = Some(
            (0..views.len())
                .into_par_iter()
                .map(|i| match ranges[i] {
                    Some(range) if !sources[i].is_empty() => {
                        solve_level(&views, i, &sources[i], level, range, maps.as_deref())
                    }
                    _ => vec![Plane::INVALID; views[i].levels[level].valid.len()],
                })
                .collect::<Vec<_>>(),
        );
        lap(["level 0", "level 1", "level 2"][level]);
    }
    let maps: Vec<_> = maps
        .unwrap()
        .into_par_iter()
        .enumerate()
        .map(|(i, map)| median_filter(&views[i].levels[last_level], &map))
        .collect();
    lap("filter");
    let per_view: Vec<_> = (0..views.len())
        .into_par_iter()
        .map(|i| consistent_points(&views, &sources[i], &maps, last_level, i, &masks))
        .collect();
    let mut stats = DenseStats {
        quality: quality.as_str().into(),
        width: views.iter().map(|v| v.levels[last_level].width.max(v.levels[last_level].height)).max().unwrap_or(0),
        views: views.len(),
        registered: registered.len(),
        pixels: views.iter().map(|v| v.levels[last_level].valid.iter().filter(|&&v| v).count()).sum(),
        matched: maps.iter().map(|m| m.iter().filter(|p| p.cost <= 0.35).count()).sum(),
        consistent: per_view.iter().map(Vec::len).sum(),
        points: 0,
        seconds: Vec::new(),
    };
    lap("consistency");
    let mut pitches: Vec<_> = per_view
        .iter()
        .filter_map(|p| p.get(p.len() / 2).map(|t| t.1))
        .collect();
    pitches.sort_unstable_by(f64::total_cmp);
    let cell = (pitches.get(pitches.len() / 2).copied().unwrap_or(1.0) * 0.8).max(1e-9);
    let mut voxels = HashMap::new();
    let mut points: Vec<DensePoint> = Vec::new();
    for (point, _) in per_view.into_iter().flatten() {
        let key = point.xyz.map(|v| (f64::from(v) / cell).floor() as i64);
        let i = *voxels.entry(key).or_insert_with(|| {
            points.push(point);
            points.len() - 1
        });
        if point.sigma_m < points[i].sigma_m {
            points[i] = point;
        }
    }
    stats.points = points.len();
    lap("merge");
    stats.seconds = seconds;
    Ok((
        DenseCloud {
            points,
            faces: Vec::new(),
            kind: "dense MVS".into(),
        },
        stats,
    ))
}
