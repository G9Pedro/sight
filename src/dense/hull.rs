//! Rasterize a visual hull into per-level inverse-depth bounds.

use super::{rotate, HullBounds, Level, View, F3, LEVELS};
use crate::auto_types::VisualHull;

pub(super) fn rasterize_hull_bounds(view: &View<'_>, hull: &VisualHull) -> [HullBounds; LEVELS] {
    let last_level = LEVELS - 1;
    let fine = &view.levels[last_level];
    let fc = &view.fine_cam;
    let n = fine.width * fine.height;
    let mut z_min = vec![f32::INFINITY; n];
    let mut z_max = vec![0.0_f32; n];
    let mut front_n = vec![[0.0_f32, 0.0, 1.0]; n];
    let cam_verts: Vec<([f32; 3], F3)> = hull
        .cloud
        .points
        .iter()
        .map(|p| {
            let x = p.xyz[0];
            let y = p.xyz[1];
            let z_w = p.xyz[2];
            let cz = fc.r[6] * x + fc.r[7] * y + fc.r[8] * z_w + fc.t[2];
            let [u, v] = if cz > 1e-4 {
                let cx = fc.r[0] * x + fc.r[1] * y + fc.r[2] * z_w + fc.t[0];
                let cy = fc.r[3] * x + fc.r[4] * y + fc.r[5] * z_w + fc.t[1];
                let sc = fc.focal / cz;
                [fc.cx + sc * cx, fc.cy + sc * cy]
            } else {
                [-1e6, -1e6]
            };
            let nc = rotate(&fc.r, p.normal);
            let sign = if nc[2] <= 0.0 { -1.0_f32 } else { 1.0_f32 };
            let nz = (sign * nc[2]).max(0.25);
            let n_seed =
                [((sign * nc[0]) / nz).clamp(-2.5, 2.5), ((sign * nc[1]) / nz).clamp(-2.5, 2.5), 1.0_f32];
            ([u, v, cz], n_seed)
        })
        .collect();
    let w = fine.width;
    let h = fine.height;
    if !hull.cloud.faces.is_empty() {
        for &[ia, ib, ic] in &hull.cloud.faces {
            let (Some(&(p0, n0)), Some(&(p1, _)), Some(&(p2, _))) =
                (cam_verts.get(ia as usize), cam_verts.get(ib as usize), cam_verts.get(ic as usize))
            else {
                continue;
            };
            if p0[2] <= 1e-4 || p1[2] <= 1e-4 || p2[2] <= 1e-4 {
                continue;
            }
            let x_lo = p0[0].min(p1[0]).min(p2[0]);
            let x_hi = p0[0].max(p1[0]).max(p2[0]);
            let y_lo = p0[1].min(p1[1]).min(p2[1]);
            let y_hi = p0[1].max(p1[1]).max(p2[1]);
            if x_hi < 0.0 || y_hi < 0.0 || x_lo > (w - 1) as f32 || y_lo > (h - 1) as f32 {
                continue;
            }
            let min_x = x_lo.floor().max(0.0) as usize;
            let max_x = x_hi.ceil().min((w - 1) as f32) as usize;
            let min_y = y_lo.floor().max(0.0) as usize;
            let max_y = y_hi.ceil().min((h - 1) as f32) as usize;
            let denom = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
            if (max_x - min_x <= 1 && max_y - min_y <= 1) || denom.abs() < 1e-5 {
                let zlo = p0[2].min(p1[2]).min(p2[2]);
                let zhi = p0[2].max(p1[2]).max(p2[2]);
                for py in min_y..=max_y {
                    for px in min_x..=max_x {
                        let idx = py * w + px;
                        if zlo < z_min[idx] {
                            z_min[idx] = zlo;
                            front_n[idx] = n0;
                        }
                        if zhi > z_max[idx] {
                            z_max[idx] = zhi;
                        }
                    }
                }
            } else {
                let inv_d = 1.0 / denom;
                for py in min_y..=max_y {
                    let yf = py as f32;
                    for px in min_x..=max_x {
                        let xf = px as f32;
                        let w0 = ((p1[0] - xf) * (p2[1] - yf) - (p2[0] - xf) * (p1[1] - yf)) * inv_d;
                        let w1 = ((p2[0] - xf) * (p0[1] - yf) - (p0[0] - xf) * (p2[1] - yf)) * inv_d;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= -0.02 && w1 >= -0.02 && w2 >= -0.02 {
                            let z = (w0 * p0[2] + w1 * p1[2] + w2 * p2[2]).max(1e-4);
                            let idx = py * w + px;
                            if z < z_min[idx] {
                                z_min[idx] = z;
                                front_n[idx] = n0;
                            }
                            if z > z_max[idx] {
                                z_max[idx] = z;
                            }
                        }
                    }
                }
            }
        }
    } else {
        for &(p, n0) in &cam_verts {
            if p[2] <= 1e-4 {
                continue;
            }
            let cx = p[0].round() as i32;
            let cy = p[1].round() as i32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let px = cx + dx;
                    let py = cy + dy;
                    if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                        let idx = py as usize * w + px as usize;
                        if p[2] < z_min[idx] {
                            z_min[idx] = p[2];
                            front_n[idx] = n0;
                        }
                        if p[2] > z_max[idx] {
                            z_max[idx] = p[2];
                        }
                    }
                }
            }
        }
    }
    for _ in 0..3 {
        let prev_min = z_min.clone();
        let prev_max = z_max.clone();
        let prev_n = front_n.clone();
        for py in 0..h {
            for px in 0..w {
                let idx = py * w + px;
                if fine.valid[idx] == 0 || prev_min[idx].is_finite() {
                    continue;
                }
                let mut best_min = f32::INFINITY;
                let mut best_max = 0.0_f32;
                let mut best_n = [0.0_f32, 0.0, 1.0];
                for ny in py.saturating_sub(1)..=(py + 1).min(h - 1) {
                    for nx in px.saturating_sub(1)..=(px + 1).min(w - 1) {
                        let j = ny * w + nx;
                        if prev_min[j].is_finite() {
                            if prev_min[j] < best_min {
                                best_min = prev_min[j];
                                best_n = prev_n[j];
                            }
                            if prev_max[j] > best_max {
                                best_max = prev_max[j];
                            }
                        }
                    }
                }
                if best_min.is_finite() {
                    z_min[idx] = best_min;
                    z_max[idx] = best_max;
                    front_n[idx] = best_n;
                }
            }
        }
    }
    let pad = (hull.voxel_size_m * 2.5).max(1e-4) as f32;
    let mut inv_min_fine = vec![0.0_f32; n];
    let mut inv_max_fine = vec![0.0_f32; n];
    for i in 0..n {
        if z_min[i].is_finite() && z_max[i] > 0.0 {
            let zlo = (z_min[i] - pad).max(1e-4);
            let zhi = z_max[i] + pad;
            inv_min_fine[i] = 1.0 / zhi;
            inv_max_fine[i] = 1.0 / zlo;
        }
    }
    let fine_bounds =
        HullBounds { inv_min: inv_min_fine, inv_max: inv_max_fine, front_normal: front_n, on_surface: true };
    let downsample = |coarse: &Level| -> HullBounds {
        let m = coarse.width * coarse.height;
        let mut inv_min = vec![0.0_f32; m];
        let mut inv_max = vec![0.0_f32; m];
        let mut front_normal = vec![[0.0_f32, 0.0, 1.0]; m];
        let scale = fine.focal / coarse.focal;
        let r = (scale * 0.75).ceil().max(1.0) as i32;
        for py in 0..coarse.height {
            for px in 0..coarse.width {
                let idx = py * coarse.width + px;
                if coarse.valid[idx] == 0 {
                    continue;
                }
                let ray = coarse.ray(px as f32, py as f32);
                let [fu, fv] = fine.pixel(ray);
                let cx = fu.round() as i32;
                let cy = fv.round() as i32;
                let mut lo = f32::INFINITY;
                let mut hi = 0.0_f32;
                let mut best_n = [0.0_f32, 0.0, 1.0];
                for dy in -r..=r {
                    let ny = cy + dy;
                    if ny < 0 || ny as usize >= h {
                        continue;
                    }
                    for dx in -r..=r {
                        let nx = cx + dx;
                        if nx < 0 || nx as usize >= w {
                            continue;
                        }
                        let j = ny as usize * w + nx as usize;
                        let a = fine_bounds.inv_min[j];
                        let b = fine_bounds.inv_max[j];
                        if a > 0.0 && b >= a {
                            if a < lo {
                                lo = a;
                            }
                            if b > hi {
                                hi = b;
                                best_n = fine_bounds.front_normal[j];
                            }
                        }
                    }
                }
                if lo.is_finite() && hi >= lo {
                    inv_min[idx] = lo;
                    inv_max[idx] = hi;
                    front_normal[idx] = best_n;
                }
            }
        }
        HullBounds { inv_min, inv_max, front_normal, on_surface: true }
    };
    let b0 = downsample(&view.levels[0]);
    let b1 = downsample(&view.levels[1]);
    [b0, b1, fine_bounds]
}
