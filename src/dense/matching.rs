//! Patch construction, photometric cost and source ranking.

struct PlaneSample {
    center: F3,
    plane: Plane,
    plane_scale: f32,
}

#[cfg(target_arch = "x86_64")]
mod simd;
mod solver;

pub(super) use solver::{refine_gc_level, solve_level, LevelTarget};

use super::evidence::{back_projection, evidence};
use super::{dot32, normal_cos, rotate, Level, MvsConfig, Plane, Source, View, F3, MAX_COST, MAX_SOURCES};

const PATCH: [(i32, i32); 13] = [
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
];

#[derive(Clone, Copy, Default)]
struct Sample {
    dx: f32,
    dy: f32,
    y: f32,
    c1: f32,
    c2: f32,
    gx: f32,
    gy: f32,
    sr: f32,
    weight: f32,
}

struct PatchData {
    samples: [Sample; PATCH.len()],
    count: usize,
    max_r: f32,
    w_sum: f32,
    ay: f32,
    ac1: f32,
    ac2: f32,
    va: f32,
    gaa: f32,
}

fn build_patch(level: &Level, x: usize, y: usize, prefer_dilation: i32) -> PatchData {
    let mut samples = [Sample::default(); PATCH.len()];
    let mut count = 0;
    let center_idx = y * level.width + x;
    let c = level.tex[center_idx];
    let dilation = if prefer_dilation >= 2 && level.edge_dist[center_idx] >= 4 { 2 } else { 1 };
    let mut w_sum = 0.0_f32;
    let (mut ay, mut ac1, mut ac2, mut aa, mut gaa) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for (dx, dy) in PATCH {
        let u = x as i32 + dx * dilation;
        let v = y as i32 + dy * dilation;
        if u < 0 || v < 0 || u as usize >= level.width || v as usize >= level.height {
            continue;
        }
        let i = v as usize * level.width + u as usize;
        if level.valid[i] == 0 {
            continue;
        }
        let t = level.tex[i];
        let dy_o = t.y - c.y;
        let dc1 = t.c1 - c.c1;
        let dc2 = t.c2 - c.c2;
        let cd2 = dy_o * dy_o + dc1 * dc1 + dc2 * dc2;
        let sr = (dy_o * 11.55).clamp(-1.0, 1.0);
        let sw = 1.0 / (1.0 + (dx * dx + dy * dy) as f32 * 0.14 + cd2 * 12.0);
        w_sum += sw;
        ay += sw * t.y;
        ac1 += sw * t.c1;
        ac2 += sw * t.c2;
        aa += sw * (t.y * t.y + t.c1 * t.c1 + t.c2 * t.c2);
        gaa += sw * (t.gx * t.gx + t.gy * t.gy);
        samples[count] = Sample {
            dx: (dx * dilation) as f32,
            dy: (dy * dilation) as f32,
            y: t.y,
            c1: t.c1,
            c2: t.c2,
            gx: t.gx,
            gy: t.gy,
            sr,
            weight: sw,
        };
        count += 1;
    }
    let va = if w_sum > 0.0 { aa - (ay * ay + ac1 * ac1 + ac2 * ac2) / w_sum } else { 0.0 };
    PatchData { samples, count, max_r: (2 * dilation) as f32, w_sum, ay, ac1, ac2, va, gaa }
}

#[inline(always)]
fn view_geom_weight(rotated_ray: F3, q: F3, n_src: F3) -> f32 {
    let r2 = dot32(rotated_ray, rotated_ray);
    let q2 = dot32(q, q);
    let rq_inv = 1.0 / (r2 * q2).sqrt().max(1e-12);
    let cos_par = (dot32(rotated_ray, q) * rq_inv).clamp(-1.0, 1.0);
    if cos_par <= 0.0 {
        return 0.0;
    }
    let n2 = dot32(n_src, n_src);
    let cos_inc = dot32(n_src, q) / (n2 * q2).sqrt().max(1e-12);
    if cos_inc <= 0.12 {
        return 0.0;
    }
    let sin_par = (1.0 - cos_par * cos_par).max(0.0).sqrt();
    let w_lo = 0.16 + 0.84 * (sin_par / 0.16).clamp(0.0, 1.0);
    let w_hi = ((0.88 - sin_par) / 0.30).clamp(0.15, 1.0);
    let w_fore = ((cos_inc - 0.12) / 0.38).clamp(0.25, 1.0);
    w_lo * w_hi * w_fore
}

// For an achromatic source the chroma cross terms vanish even if the
// reference is colored. Keep its full variance and the same summation order.
#[inline]
fn interior_cost<const MONO: bool>(
    image: &Level,
    pd: &PatchData,
    min_variance: f32,
    [u0, v0]: [f32; 2],
    [j00, j01, j10, j11]: [f32; 4],
) -> f32 {
    let patch = &pd.samples[..pd.count];
    let sample_at = |x, y| {
        let mut t = image.sample_texel_fast(x, y);
        if MONO {
            t.c1 = 0.0;
            t.c2 = 0.0;
        }
        t
    };
    let t0 = sample_at(u0, v0);
    let s0 = patch[0];
    let w0 = s0.weight;
    let mut by = w0 * t0.y;
    let mut bc1 = w0 * t0.c1;
    let mut bc2 = w0 * t0.c2;
    let mut bb = w0 * (t0.y * t0.y + t0.c1 * t0.c1 + t0.c2 * t0.c2);
    let mut ab = w0 * (s0.y * t0.y + s0.c1 * t0.c1 + s0.c2 * t0.c2);
    let gsx0 = j00 * t0.gx + j10 * t0.gy;
    let gsy0 = j01 * t0.gx + j11 * t0.gy;
    let mut gbb = w0 * (gsx0 * gsx0 + gsy0 * gsy0);
    let mut gab = w0 * (s0.gx * gsx0 + s0.gy * gsy0);
    let mut census_acc = 0.0_f32;
    for sample in &patch[1..] {
        let u = u0 + j00 * sample.dx + j01 * sample.dy;
        let v = v0 + j10 * sample.dx + j11 * sample.dy;
        let t = sample_at(u, v);
        let sw = sample.weight;
        by += sw * t.y;
        bc1 += sw * t.c1;
        bc2 += sw * t.c2;
        bb += sw * (t.y * t.y + t.c1 * t.c1 + t.c2 * t.c2);
        ab += sw * (sample.y * t.y + sample.c1 * t.c1 + sample.c2 * t.c2);
        let gsx = j00 * t.gx + j10 * t.gy;
        let gsy = j01 * t.gx + j11 * t.gy;
        gbb += sw * (gsx * gsx + gsy * gsy);
        gab += sw * (sample.gx * gsx + sample.gy * gsy);
        let ss = ((t.y - t0.y) * 11.55).clamp(-1.0, 1.0);
        let dc = sample.sr - ss;
        census_acc += sw * dc * dc;
    }
    finish_cost(pd, min_variance, [by, bc1, bc2, bb, ab, gbb, gab, census_acc])
}

#[inline(always)]
fn finish_cost(
    pd: &PatchData,
    min_variance: f32,
    [by, bc1, bc2, bb, ab, gbb, gab, census_acc]: [f32; 8],
) -> f32 {
    let inv_w = 1.0 / pd.w_sum;
    let vb = bb - (by * by + bc1 * bc1 + bc2 * bc2) * inv_w;
    if vb < 3.0 * min_variance * pd.w_sum {
        return MAX_COST;
    }
    let zncc =
        ((ab - (pd.ay * by + pd.ac1 * bc1 + pd.ac2 * bc2) * inv_w) / (pd.va * vb).sqrt()).clamp(-1.0, 1.0);
    let zncc_cost = 1.0 - zncc;
    let grad_denom = (pd.gaa * gbb).sqrt();
    let grad_raw = if grad_denom > 1e-8 { 1.0 - (gab / grad_denom).clamp(-1.0, 1.0) } else { zncc_cost };
    let g_conf = grad_denom / (grad_denom + 0.0003 * pd.w_sum);
    let grad_cost = g_conf * grad_raw + (1.0 - g_conf) * zncc_cost;
    let census_cost = (0.5 * census_acc * inv_w).clamp(0.0, 2.0);
    0.66 * zncc_cost + 0.22 * grad_cost + 0.12 * census_cost
}

#[inline]
fn photo_cost(
    image: &Level,
    ref_focal: f32,
    source: &Source,
    PlaneSample { center, plane, plane_scale }: PlaneSample,
    pd: &PatchData,
    min_variance: f32,
) -> f32 {
    if center[2] <= 0.0 {
        return MAX_COST;
    }
    let inv_z = 1.0 / center[2];
    let sc0 = image.focal * inv_z;
    let u0 = image.cx + sc0 * center[0];
    let v0 = image.cy + sc0 * center[1];
    let scale_x = plane.normal[0] * plane_scale;
    let scale_y = plane.normal[1] * plane_scale;
    let dx0 = source.rotation[0] + source.translation[0] * scale_x;
    let dx1 = source.rotation[3] + source.translation[1] * scale_x;
    let dx2 = source.rotation[6] + source.translation[2] * scale_x;
    let dy0 = source.rotation[1] + source.translation[0] * scale_y;
    let dy1 = source.rotation[4] + source.translation[1] * scale_y;
    let dy2 = source.rotation[7] + source.translation[2] * scale_y;
    let jf = (sc0 * inv_z) / ref_focal;
    let j00 = jf * (dx0 * center[2] - center[0] * dx2);
    let j10 = jf * (dx1 * center[2] - center[1] * dx2);
    let j01 = jf * (dy0 * center[2] - center[0] * dy2);
    let j11 = jf * (dy1 * center[2] - center[1] * dy2);
    let det_j = (j00 * j11 - j01 * j10).abs();
    if !(0.06..=16.0).contains(&det_j) {
        return MAX_COST;
    }
    let du_max = pd.max_r * (j00.abs() + j01.abs());
    let dv_max = pd.max_r * (j10.abs() + j11.abs());
    let fast_box = u0 - du_max >= 0.0
        && v0 - dv_max >= 0.0
        && u0 + du_max < (image.width - 1) as f32
        && v0 + dv_max < (image.height - 1) as f32;
    let can_fast = fast_box
        && (image.unmasked_full || {
            let l1_reach = pd.max_r * (j00.abs() + j10.abs()).max(j01.abs() + j11.abs());
            let need = l1_reach.ceil() as usize + 2;
            let ci = (v0 as usize) * image.width + (u0 as usize);
            usize::from(image.edge_dist[ci]) >= need
        });
    let patch = &pd.samples[..pd.count];
    if can_fast {
        let center = [u0, v0];
        let jac = [j00, j01, j10, j11];
        #[cfg(target_arch = "x86_64")]
        if pd.count == PATCH.len() {
            return if image.achromatic {
                simd::full_patch::<true>(image, pd, min_variance, center, jac)
            } else {
                simd::full_patch::<false>(image, pd, min_variance, center, jac)
            };
        }
        return if image.achromatic {
            interior_cost::<true>(image, pd, min_variance, center, jac)
        } else {
            interior_cost::<false>(image, pd, min_variance, center, jac)
        };
    }
    let Some(t0) = image.sample_texel(u0, v0) else {
        return MAX_COST;
    };
    let s0 = patch[0];
    let mut w = s0.weight;
    let mut ay = w * s0.y;
    let mut ac1 = w * s0.c1;
    let mut ac2 = w * s0.c2;
    let mut by = w * t0.y;
    let mut bc1 = w * t0.c1;
    let mut bc2 = w * t0.c2;
    let mut aa = w * (s0.y * s0.y + s0.c1 * s0.c1 + s0.c2 * s0.c2);
    let mut bb = w * (t0.y * t0.y + t0.c1 * t0.c1 + t0.c2 * t0.c2);
    let mut ab = w * (s0.y * t0.y + s0.c1 * t0.c1 + s0.c2 * t0.c2);
    let gsx0 = j00 * t0.gx + j10 * t0.gy;
    let gsy0 = j01 * t0.gx + j11 * t0.gy;
    let mut gaa = w * (s0.gx * s0.gx + s0.gy * s0.gy);
    let mut gbb = w * (gsx0 * gsx0 + gsy0 * gsy0);
    let mut gab = w * (s0.gx * gsx0 + s0.gy * gsy0);
    let mut census_acc = 0.0_f32;
    let mut support = 1usize;
    for sample in &patch[1..] {
        let u = u0 + j00 * sample.dx + j01 * sample.dy;
        let v = v0 + j10 * sample.dx + j11 * sample.dy;
        let Some(t) = image.sample_texel(u, v) else {
            continue;
        };
        let sw = sample.weight;
        w += sw;
        ay += sw * sample.y;
        ac1 += sw * sample.c1;
        ac2 += sw * sample.c2;
        by += sw * t.y;
        bc1 += sw * t.c1;
        bc2 += sw * t.c2;
        aa += sw * (sample.y * sample.y + sample.c1 * sample.c1 + sample.c2 * sample.c2);
        bb += sw * (t.y * t.y + t.c1 * t.c1 + t.c2 * t.c2);
        ab += sw * (sample.y * t.y + sample.c1 * t.c1 + sample.c2 * t.c2);
        let gsx = j00 * t.gx + j10 * t.gy;
        let gsy = j01 * t.gx + j11 * t.gy;
        gaa += sw * (sample.gx * sample.gx + sample.gy * sample.gy);
        gbb += sw * (gsx * gsx + gsy * gsy);
        gab += sw * (sample.gx * gsx + sample.gy * gsy);
        let ss = ((t.y - t0.y) * 11.55).clamp(-1.0, 1.0);
        let dc = sample.sr - ss;
        census_acc += sw * dc * dc;
        support += 1;
    }
    let min_sup = if patch.len() < 10 { 5 } else { 7 };
    if support < min_sup || support * 3 < patch.len() * 2 {
        return MAX_COST;
    }
    let inv_w = 1.0 / w;
    let va = aa - (ay * ay + ac1 * ac1 + ac2 * ac2) * inv_w;
    let vb = bb - (by * by + bc1 * bc1 + bc2 * bc2) * inv_w;
    if va.min(vb) < 3.0 * min_variance * w {
        return MAX_COST;
    }
    let zncc = ((ab - (ay * by + ac1 * bc1 + ac2 * bc2) * inv_w) / (va * vb).sqrt()).clamp(-1.0, 1.0);
    let zncc_cost = 1.0 - zncc;
    let grad_denom = (gaa * gbb).sqrt();
    let grad_raw = if grad_denom > 1e-8 { 1.0 - (gab / grad_denom).clamp(-1.0, 1.0) } else { zncc_cost };
    let g_conf = grad_denom / (grad_denom + 0.0003 * w);
    let grad_cost = g_conf * grad_raw + (1.0 - g_conf) * zncc_cost;
    let census_cost = (0.5 * census_acc * inv_w).clamp(0.0, 2.0);
    0.66 * zncc_cost
        + 0.22 * grad_cost
        + 0.12 * census_cost
        + 0.14 * (1.0 - support as f32 / patch.len() as f32)
}

struct Matcher<'a, 'b> {
    views: &'a [View<'b>],
    sources: &'a [Source],
    reference: &'a Level,
    level: usize,
    prior: Option<(&'a [Vec<Plane>], usize)>,
    gc_weight: f32,
    config: MvsConfig,
}

struct Pixel<'a> {
    x: usize,
    y: usize,
    ray: F3,
    patch: &'a PatchData,
    sources: &'a [usize],
}

impl Matcher<'_, '_> {
    fn select(&self, ray: F3, seed: Plane) -> ([usize; MAX_SOURCES], usize) {
        let mut ranked = [(f32::INFINITY, 0usize); MAX_SOURCES];
        let count = self.sources.len();
        for (i, source) in self.sources.iter().enumerate() {
            let (rot_ray, q) = source.to_source_with_rot(ray, seed.inverse_depth);
            let image = &self.views[source.index].levels[self.level];
            let [u, v] = image.pixel(q);
            let valid = q[2] > 0.0 && image.can_sample(u, v);
            let mut cost = if valid { 0.45 } else { 1.5 };
            if valid {
                let n_src = rotate(&source.rotation, seed.normal);
                let gw = view_geom_weight(rot_ray, q, n_src);
                if gw <= 0.0 {
                    cost = 1.25;
                } else {
                    cost = 0.55 - 0.35 * gw;
                    if let Some((prior, p_level)) = self.prior {
                        let p_img = &self.views[source.index].levels[p_level];
                        if let Some(found) = evidence(
                            p_img,
                            &prior[source.index],
                            q,
                            seed.inverse_depth,
                            self.config.max_evidence_cost,
                        ) {
                            cost =
                                (found.depth_error * 9.0).min(0.65) + 0.22 * found.cost + 0.18 * (1.0 - gw);
                        }
                    }
                }
            }
            ranked[i] = (cost, i);
        }
        ranked[..count].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let used = if self.level == 0 { count.min(4) } else { count.min(self.config.fine_sources) };
        (ranked.map(|(_, i)| i), used)
    }

    fn score(&self, plane: Plane, pixel: &Pixel<'_>) -> f32 {
        let denominator = dot32(plane.normal, pixel.ray);
        if denominator < 0.15 {
            return MAX_COST;
        }
        let plane_scale = plane.inverse_depth / denominator;
        let mut best = [(MAX_COST, 0.0_f32); 3];
        for &i in pixel.sources {
            let source = &self.sources[i];
            let image = &self.views[source.index].levels[self.level];
            let (rot_ray, q) = source.to_source_with_rot(pixel.ray, plane.inverse_depth);
            if q[2] <= 0.0 {
                continue;
            }
            let n_src = rotate(&source.rotation, plane.normal);
            let gw = view_geom_weight(rot_ray, q, n_src);
            if gw <= 0.0 {
                continue;
            }
            let mut cost = photo_cost(
                image,
                self.reference.focal,
                source,
                PlaneSample { center: q, plane, plane_scale },
                pixel.patch,
                self.config.min_variance,
            );
            if cost >= MAX_COST {
                continue;
            }
            if let Some((prior, p_level)) = self.prior {
                let p_img = &self.views[source.index].levels[p_level];
                let gc = if let Some(found) = evidence(
                    p_img,
                    &prior[source.index],
                    q,
                    plane.inverse_depth,
                    self.config.max_evidence_cost,
                ) {
                    let angle = normal_cos(n_src, found.normal);
                    let back =
                        back_projection(self.reference, source, &found, pixel.x as f32, pixel.y as f32);
                    0.13 * (found.depth_error / 0.014).min(1.0)
                        + 0.07 * (back / 1.8).min(1.0)
                        + 0.05 * (1.0 - angle.clamp(0.0, 1.0))
                } else {
                    0.09
                };
                cost += self.gc_weight * gc;
            }
            if cost < best[2].0 {
                best[2] = (cost, gw);
                if best[2].0 < best[1].0 {
                    best.swap(1, 2);
                }
                if best[1].0 < best[0].0 {
                    best.swap(0, 1);
                }
            }
        }
        if best[0].0 >= MAX_COST {
            return MAX_COST;
        }
        if best[2].0 < MAX_COST {
            let w0 = 0.50 * best[0].1;
            let w1 = 0.33 * best[1].1;
            let w2 = 0.17 * best[2].1;
            (w0 * best[0].0 + w1 * best[1].0 + w2 * best[2].0) / (w0 + w1 + w2)
        } else if best[1].0 < MAX_COST {
            let w0 = 0.62 * best[0].1;
            let w1 = 0.38 * best[1].1;
            (w0 * best[0].0 + w1 * best[1].0) / (w0 + w1) + 0.012
        } else {
            best[0].0 + if self.sources.len() > 1 { 0.10 } else { 0.0 }
        }
    }
}
