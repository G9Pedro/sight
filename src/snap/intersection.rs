//! Robust line fitting for two intersecting edges.
use super::{fields, Gray, Snapped};
use crate::geom::Rng;
use crate::image::Img;

struct LineFit {
    line: [f64; 3],
    rms: f64,
    inliers: usize,
}
#[derive(Clone, Copy)]
struct Edgel {
    x: f64,
    y: f64,
    ang: f64,
    mag: f64,
}

fn fit_line_weighted(pts: &[Edgel]) -> Option<LineFit> {
    if pts.len() < 4 {
        return None;
    }
    let mut rng = Rng::new(911);
    let mut best: Option<([f64; 3], f64)> = None;
    for _ in 0..64 {
        let i = ((rng.next_f64() * pts.len() as f64) as usize).min(pts.len() - 1);
        let j = ((rng.next_f64() * pts.len() as f64) as usize).min(pts.len() - 1);
        let dx = pts[j].x - pts[i].x;
        let dy = pts[j].y - pts[i].y;
        let l = dx.hypot(dy);
        if l < 2.0 {
            continue;
        }
        let nx = -dy / l;
        let ny = dx / l;
        let c = -(nx * pts[i].x + ny * pts[i].y);
        let sc: f64 = pts
            .iter()
            .map(|e| {
                let d = (nx * e.x + ny * e.y + c).abs();
                if d < 1.2 {
                    e.mag * (1.0 - (d / 1.2).powi(2))
                } else {
                    0.0
                }
            })
            .sum();
        if best.as_ref().is_none_or(|b| sc > b.1) {
            best = Some(([nx, ny, c], sc));
        }
    }
    let (mut line, _) = best?;
    let mut inliers: Vec<&Edgel> = vec![];
    for iter in 0..5 {
        let gate = if iter < 2 { 1.5 } else { 0.8 };
        inliers = pts.iter().filter(|e| (line[0] * e.x + line[1] * e.y + line[2]).abs() <= gate).collect();
        if inliers.len() < 4 {
            return None;
        }
        let mut wsum = 0.0;
        let (mut mx, mut my) = (0.0, 0.0);
        for e in &inliers {
            let d = (line[0] * e.x + line[1] * e.y + line[2]).abs();
            let rw = e.mag / (1.0 + (d / 0.3).powi(2));
            wsum += rw;
            mx += rw * e.x;
            my += rw * e.y;
        }
        mx /= wsum;
        my /= wsum;
        let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
        for e in &inliers {
            let d = (line[0] * e.x + line[1] * e.y + line[2]).abs();
            let rw = e.mag / (1.0 + (d / 0.3).powi(2));
            let dx = e.x - mx;
            let dy = e.y - my;
            sxx += rw * dx * dx;
            sxy += rw * dx * dy;
            syy += rw * dy * dy;
        }
        let th = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        let nx = -th.sin();
        let ny = th.cos();
        line = [nx, ny, -(nx * mx + ny * my)];
    }
    let rss: f64 = inliers.iter().map(|e| (line[0] * e.x + line[1] * e.y + line[2]).powi(2)).sum();
    let rms = (rss / (inliers.len() as f64 - 2.0).max(1.0)).sqrt();
    Some(LineFit { line, rms, inliers: inliers.len() })
}

pub fn snap_edge_intersect(img: &Img, from: [f64; 2], radius: f64) -> Snapped {
    let none = |w: String| Snapped::missed(from, w);
    let pad = radius.ceil() as i64 + 14;
    let (fx, fy) = (from[0].round() as i64, from[1].round() as i64);
    let x0 = (fx - pad).max(0) as usize;
    let y0 = (fy - pad).max(0) as usize;
    let x1 = ((fx + pad + 1) as usize).min(img.w);
    let y1 = ((fy + pad + 1) as usize).min(img.h);
    if x1 <= x0 + 16 || y1 <= y0 + 16 {
        return none("edge-intersect pick too close to image border".into());
    }
    let g = Gray::of(img, x0, y0, x1 - x0, y1 - y0);
    let f = fields(&g);
    let local = [from[0] - x0 as f64, from[1] - y0 as f64];
    let mag_gray = Gray { w: f.w, h: f.h, v: f.mag.clone() };
    let search_r = radius + 6.0;
    let mut max_m = 0.0f32;
    for y in 3..f.h - 3 {
        for x in 3..f.w - 3 {
            if (x as f64 - local[0]).hypot(y as f64 - local[1]) <= search_r {
                max_m = max_m.max(f.mag[y * f.w + x]);
            }
        }
    }
    let thr = (0.14 * max_m).max(3.5);
    let mut edgels = vec![];
    let mut hist = [0.0f64; 36];
    for y in 3..f.h - 3 {
        for x in 3..f.w - 3 {
            let d_loc = (x as f64 - local[0]).hypot(y as f64 - local[1]);
            if d_loc > search_r {
                continue;
            }
            let i = y * f.w + x;
            let m0 = f.mag[i] as f64;
            if m0 < thr as f64 {
                continue;
            }
            let gx = f.gx.v[i] as f64;
            let gy = f.gy.v[i] as f64;
            let nx = gx / m0;
            let ny = gy / m0;
            let mp = mag_gray.sample(x as f64 + nx, y as f64 + ny);
            let mm = mag_gray.sample(x as f64 - nx, y as f64 - ny);
            if m0 >= mp && m0 >= mm {
                let den = mm - 2.0 * m0 + mp;
                let off = if den < -1e-6 { (0.5 * (mm - mp) / den).clamp(-0.5, 0.5) } else { 0.0 };
                let sx = x as f64 + off * nx;
                let sy = y as f64 + off * ny;
                let ang = gy.atan2(gx).rem_euclid(std::f64::consts::PI);
                let b = ang / std::f64::consts::PI * 36.0;
                let (b0, fr) = (b.floor() as usize % 36, b - b.floor());
                hist[b0] += m0 * (1.0 - fr);
                hist[(b0 + 1) % 36] += m0 * fr;
                edgels.push(Edgel { x: sx, y: sy, ang, mag: m0 });
            }
        }
    }
    let sm: Vec<f64> =
        (0..36).map(|i| hist[(i + 35) % 36] * 0.25 + hist[i] * 0.5 + hist[(i + 1) % 36] * 0.25).collect();
    let mut peaks: Vec<(usize, f64)> = (0..36)
        .filter(|&i| sm[i] > sm[(i + 35) % 36] && sm[i] >= sm[(i + 1) % 36])
        .map(|i| (i, sm[i]))
        .collect();
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    if peaks.len() < 2 {
        return none("fewer than two distinct edge orientations found in search window".into());
    }
    let first = peaks[0];
    let Some(second) = peaks.iter().skip(1).find(|p| {
        let d = (p.0 as i64 - first.0 as i64).rem_euclid(36);
        d.min(36 - d) >= 4
    }) else {
        return none("only parallel edges found in search window".into());
    };
    let ang_of = |bin: usize| (bin as f64 + 0.5) / 36.0 * std::f64::consts::PI;
    let a1 = ang_of(first.0);
    let a2 = ang_of(second.0);
    let tol_rad = 16.0f64.to_radians();
    let adiff = |a: f64, b: f64| {
        let d = (a - b).abs();
        d.min(std::f64::consts::PI - d)
    };
    let c1: Vec<Edgel> = edgels.iter().copied().filter(|e| adiff(e.ang, a1) <= tol_rad).collect();
    let c2: Vec<Edgel> = edgels.iter().copied().filter(|e| adiff(e.ang, a2) <= tol_rad).collect();
    let (
        Some(LineFit { line: l1, rms: rms1, inliers: n1 }),
        Some(LineFit { line: l2, rms: rms2, inliers: n2 }),
    ) = (fit_line_weighted(&c1), fit_line_weighted(&c2))
    else {
        return none("could not fit two clean straight edges in window".into());
    };
    let det = l1[0] * l2[1] - l1[1] * l2[0];
    if det.abs() < 0.22 {
        return none("fitted edges are too close to parallel for reliable intersection".into());
    }
    let ix = (l1[1] * l2[2] - l2[1] * l1[2]) / det + x0 as f64;
    let iy = (l2[0] * l1[2] - l1[0] * l2[2]) / det + y0 as f64;
    let moved = (ix - from[0]).hypot(iy - from[1]);
    if moved > radius + 1.5 {
        return none(format!("edge intersection landed {:.1} px away (outside radius {radius} px)", moved));
    }
    let s1 = rms1 / (n1 as f64).sqrt().max(1.0);
    let s2 = rms2 / (n2 as f64).sqrt().max(1.0);
    let sig = (s1.hypot(s2) / det.abs()).hypot(0.035);
    Snapped {
        from,
        to: [ix, iy],
        moved,
        sharpness: det.abs().clamp(0.0, 1.0),
        sigma_px: sig,
        corner: true,
        kind: "edge-intersect".into(),
        alternatives: vec![],
        warning: None,
    }
}
