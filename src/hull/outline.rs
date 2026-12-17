//! Mask boundary extraction and signed distance sampling.

use super::{Outline, SUPPORT_DIRECTIONS};
use crate::auto_types::MaskImage;
use crate::geom::V2;
use std::f64::consts::TAU;

pub(super) fn turn(a: V2, b: V2, c: V2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn convex_hull(mut points: Vec<V2>) -> Vec<V2> {
    points.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let mut hull = Vec::new();
    for dir in 0..2 {
        let start = hull.len();
        for j in 0..points.len() {
            let p = points[if dir == 0 { j } else { points.len() - 1 - j }];
            while hull.len() >= start + 2 && turn(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

pub(super) fn support(points: &[V2], dir: V2) -> f64 {
    points.iter().map(|p| p[0] * dir[0] + p[1] * dir[1]).fold(f64::NEG_INFINITY, f64::max)
}

impl Outline {
    pub(super) fn new(frame: usize, mask: &MaskImage) -> Option<Self> {
        let w = mask.width as usize;
        let h = mask.height as usize;
        if w < 3 || h < 3 || w.checked_mul(h) != Some(mask.foreground.len()) {
            return None;
        }
        let mut outline = Vec::new();
        let mut upper = vec![h; w];
        let mut min = [w, h];
        let mut max = [0, 0];
        let mut sum = [0, 0];
        let mut area = 0;
        for (y, scan) in mask.foreground.chunks_exact(w).enumerate() {
            let mut left = w;
            let mut right = 0;
            for (x, &value) in scan.iter().enumerate() {
                if value != 0 {
                    area += 1;
                    sum[0] += x;
                    sum[1] += y;
                    left = left.min(x);
                    right = x;
                    upper[x] = upper[x].min(y);
                }
            }
            if left <= right {
                outline.push([left as f64 - 0.5, y as f64]);
                outline.push([right as f64 + 0.5, y as f64]);
                min = [min[0].min(left), min[1].min(y)];
                max = [max[0].max(right), y];
            }
        }
        if area < 24 {
            return None;
        }
        let step = ((max[0] - min[0]) / 90).max(1);
        let upper = (min[0]..=max[0])
            .step_by(step)
            .filter(|&x| upper[x] < h)
            .map(|x| [x as f64, upper[x] as f64 - 0.5])
            .collect();
        let centroid = sum.map(|v| v as f64 / area as f64);
        Some(Self { frame, polygon: convex_hull(outline), upper, centroid, min, max, area })
    }

    pub(super) fn extent(&self) -> V2 {
        std::array::from_fn(|i| (self.max[i] - self.min[i] + 1) as f64)
    }

    pub(super) fn directions() -> [V2; SUPPORT_DIRECTIONS] {
        std::array::from_fn(|k| {
            let (s, c) = (k as f64 * TAU / SUPPORT_DIRECTIONS as f64).sin_cos();
            [c, s]
        })
    }

    pub(super) fn quadrilateral(&self) -> Option<[V2; 4]> {
        let mut v = self.polygon.clone();
        while v.len() > 4 {
            let k = (0..v.len()).min_by(|&i, &j| {
                let area = |k| turn(v[(k + v.len() - 1) % v.len()], v[k], v[(k + 1) % v.len()]).abs();
                area(i).total_cmp(&area(j))
            })?;
            v.remove(k);
        }
        if v.len() != 4 {
            return None;
        }
        v.sort_unstable_by(|a, b| a[1].total_cmp(&b[1]));
        v[..2].sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
        v[2..].sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
        Some([v[0], v[1], v[3], v[2]])
    }
}

pub(crate) struct MaskField {
    first: [i32; 2],
    size: [usize; 2],
    distance: Vec<i16>,
}

impl MaskField {
    pub(crate) fn from_mask(mask: &MaskImage) -> Option<Self> {
        let outline = Outline::new(0, mask)?;
        Some(Self::new(mask, &outline, true, 0.0))
    }
    pub(super) fn new(mask: &MaskImage, outline: &Outline, repair: bool, thin_margin: f64) -> Self {
        let padding = 9;
        let first = outline.min.map(|v| v as i32 - padding);
        let size = std::array::from_fn(|k| outline.max[k] - outline.min[k] + 1 + 2 * padding as usize);
        let [w, h] = size;
        let mut bits: Vec<_> = (0..w * h)
            .map(|i| {
                mask.is_foreground(
                    i as i64 % w as i64 + first[0] as i64,
                    i as i64 / w as i64 + first[1] as i64,
                )
            })
            .collect();
        if repair {
            let mut seen = vec![false; bits.len()];
            let mut component = Vec::new();
            for i in 0..bits.len() {
                if bits[i] || seen[i] {
                    continue;
                }
                component.clear();
                component.push(i);
                seen[i] = true;
                let mut cursor = 0;
                while cursor < component.len() {
                    let p = component[cursor];
                    let x = p % w;
                    let y = p / w;
                    for q in [
                        (x > 0).then(|| p - 1),
                        (x + 1 < w).then(|| p + 1),
                        (y > 0).then(|| p - w),
                        (y + 1 < h).then(|| p + w),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if !bits[q] && !seen[q] {
                            seen[q] = true;
                            component.push(q);
                        }
                    }
                    cursor += 1;
                }
                if component.len() <= 36 {
                    for &p in &component {
                        bits[p] = true;
                    }
                }
            }
        }
        let mut distance = vec![16000_i16; bits.len()];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                if [i - 1, i + 1, i - w, i + w].iter().any(|&k| bits[k] != bits[i]) {
                    distance[i] = 4;
                }
            }
        }
        for y in 1..h {
            for x in 0..w {
                let i = y * w + x;
                let mut d = distance[i].min(distance[i - w] + 8);
                if x > 0 {
                    d = d.min(distance[i - 1] + 8).min(distance[i - w - 1] + 11);
                }
                if x + 1 < w {
                    d = d.min(distance[i - w + 1] + 11);
                }
                distance[i] = d;
            }
        }
        for y in (0..h - 1).rev() {
            for x in (0..w).rev() {
                let i = y * w + x;
                let mut d = distance[i].min(distance[i + w] + 8);
                if x + 1 < w {
                    d = d.min(distance[i + 1] + 8).min(distance[i + w + 1] + 11);
                }
                if x > 0 {
                    d = d.min(distance[i + w - 1] + 11);
                }
                distance[i] = d;
            }
        }
        for (d, b) in distance.iter_mut().zip(bits) {
            if !b {
                *d = -*d;
            }
        }
        if thin_margin > 0.0 {
            let reach = 5;
            let mut rows = vec![0_i16; distance.len()];
            for y in 0..h {
                for x in 0..w {
                    rows[y * w + x] = (x.saturating_sub(reach)..=(x + reach).min(w - 1))
                        .map(|k| distance[y * w + k].max(0))
                        .max()
                        .unwrap_or(0);
                }
            }
            let add = (thin_margin * 8.0).round() as i16;
            for y in 0..h {
                for x in 0..w {
                    let thickest = (y.saturating_sub(reach)..=(y + reach).min(h - 1))
                        .map(|k| rows[k * w + x])
                        .max()
                        .unwrap_or(0);
                    if thickest > 0 && thickest < 24 {
                        distance[y * w + x] += add;
                    }
                }
            }
        }
        Self { first, size, distance }
    }

    pub(crate) fn at(&self, u: f64, v: f64) -> f64 {
        let [w, h] = self.size;
        let u = u - self.first[0] as f64;
        let v = v - self.first[1] as f64;
        if !(u >= 0.0 && v >= 0.0 && u < (w - 1) as f64 && v < (h - 1) as f64) {
            let x = (-u).max(u - (w - 1) as f64).max(0.0);
            let y = (-v).max(v - (h - 1) as f64).max(0.0);
            return -7.0 - x.hypot(y);
        }
        let x = u as usize;
        let y = v as usize;
        let i = y * w + x;
        let a = u - x as f64;
        let b = v - y as f64;
        let value = |i| f64::from(self.distance[i]);
        let top = value(i) + a * (value(i + 1) - value(i));
        let bottom = value(i + w) + a * (value(i + w + 1) - value(i + w));
        (top + b * (bottom - top)) * 0.125
    }

    pub(crate) fn at_and_grad(&self, u: f64, v: f64) -> (f64, f64, f64) {
        let [w, h] = self.size;
        let lu = u - self.first[0] as f64;
        let lv = v - self.first[1] as f64;
        if !(lu >= 0.0 && lv >= 0.0 && lu < (w - 1) as f64 && lv < (h - 1) as f64) {
            let dx = if lu < 0.0 {
                lu
            } else if lu > (w - 1) as f64 {
                lu - (w - 1) as f64
            } else {
                0.0
            };
            let dy = if lv < 0.0 {
                lv
            } else if lv > (h - 1) as f64 {
                lv - (h - 1) as f64
            } else {
                0.0
            };
            let r = dx.hypot(dy).max(1e-9);
            return (-7.0 - r, -dx / r, -dy / r);
        }
        let x = lu as usize;
        let y = lv as usize;
        let i = y * w + x;
        let a = lu - x as f64;
        let b = lv - y as f64;
        let v00 = f64::from(self.distance[i]);
        let v10 = f64::from(self.distance[i + 1]);
        let v01 = f64::from(self.distance[i + w]);
        let v11 = f64::from(self.distance[i + w + 1]);
        let top = v00 + a * (v10 - v00);
        let bottom = v01 + a * (v11 - v01);
        let val = (top + b * (bottom - top)) * 0.125;
        let du = ((1.0 - b) * (v10 - v00) + b * (v11 - v01)) * 0.125;
        let dv = (bottom - top) * 0.125;
        (val, du, dv)
    }
}
