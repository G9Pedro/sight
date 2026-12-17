//! Subpixel rim picks constrained by an ellipse.
use crate::geom::{arc_covered, fit_ellipse, lm_small, Ellipse, V2};
use crate::image::Img;
#[derive(Clone, Debug)]
pub struct SnappedRim {
    pub from: Vec<V2>,
    pub to: Vec<V2>,
    pub ellipse: Ellipse,
    pub rms_px: f64,
    pub arc_deg: f64,
    pub moved_median_px: f64,
    pub polarity: i8,
}

fn refine_ellipse_geometric(e0: Ellipse, pts: &[V2]) -> Ellipse {
    let ang0 = e0.major[1].atan2(e0.major[0]);
    let start = [e0.center[0], e0.center[1], e0.a.max(1.0).ln(), e0.b.max(1.0).ln(), ang0];
    let res = |p: &[f64]| -> Vec<f64> {
        let (cx, cy, a, b) = (p[0], p[1], p[2].exp(), p[3].exp());
        let (st, ct) = p[4].sin_cos();
        pts.iter()
            .map(|q| {
                let dx = q[0] - cx;
                let dy = q[1] - cy;
                let u = (dx * ct + dy * st) / a;
                let v = (-dx * st + dy * ct) / b;
                let r = u.hypot(v).max(1e-12);
                let dist = (r - 1.0) * ((u / r) * a).hypot((v / r) * b);
                let h = 1.5;
                if dist.abs() <= h {
                    dist
                } else {
                    dist.signum() * (h * (2.0 * dist.abs() - h)).sqrt()
                }
            })
            .collect()
    };
    let (p, _) = lm_small(&start, &res, 40);
    let (a, b, ang) = (p[2].exp(), p[3].exp(), p[4]);
    let (a, b, major) = if a >= b { (a, b, [ang.cos(), ang.sin()]) } else { (b, a, [-ang.sin(), ang.cos()]) };
    let minor = [-major[1], major[0]];
    let ss: f64 = pts
        .iter()
        .map(|q| {
            let dx = q[0] - p[0];
            let dy = q[1] - p[1];
            let u = (dx * major[0] + dy * major[1]) / a;
            let v = (dx * minor[0] + dy * minor[1]) / b;
            let r = u.hypot(v).max(1e-12);
            ((r - 1.0) * ((u / r) * a).hypot((v / r) * b)).powi(2)
        })
        .sum();
    Ellipse { center: [p[0], p[1]], a, b, major, rms_px: (ss / pts.len().max(1) as f64).sqrt() }
}

pub fn snap_rim(img: &Img, pts: &[V2], search_r: f64) -> crate::error::Result<SnappedRim> {
    if pts.len() < 5 {
        return Err("rim snapping needs at least 5 points around the ellipse".into());
    }
    let e0 = fit_ellipse(pts).ok_or("could not fit initial ellipse to rim points")?;
    let minor = [-e0.major[1], e0.major[0]];
    let step = 0.5;
    let n_half = (search_r / step).ceil().max(4.0) as i64;
    let mut cands: Vec<Vec<(f64, f64, f64)>> = Vec::with_capacity(pts.len());
    let mut pos_votes = 0.0;
    let mut neg_votes = 0.0;
    let mut normals: Vec<V2> = Vec::with_capacity(pts.len());
    for p in pts {
        let dx = p[0] - e0.center[0];
        let dy = p[1] - e0.center[1];
        let u = (dx * e0.major[0] + dy * e0.major[1]) / (e0.a * e0.a).max(1.0);
        let v = (dx * minor[0] + dy * minor[1]) / (e0.b * e0.b).max(1.0);
        let nx0 = u * e0.major[0] + v * minor[0];
        let ny0 = u * e0.major[1] + v * minor[1];
        let nn = nx0.hypot(ny0).max(1e-9);
        let n = [nx0 / nn, ny0 / nn];
        normals.push(n);
        let mut prof = Vec::with_capacity((2 * n_half + 1) as usize);
        for k in -n_half..=n_half {
            let s = k as f64 * step;
            let sx = p[0] + s * n[0];
            let sy = p[1] + s * n[1];
            prof.push(img.gray(sx, sy));
        }
        let mut grad = vec![0.0; prof.len()];
        for i in 1..prof.len() - 1 {
            grad[i] = 0.5 * (prof[i + 1] - prof[i - 1]) / step;
        }
        let mut sm = vec![0.0; prof.len()];
        for i in 1..prof.len() - 1 {
            sm[i] = 0.25 * grad[i - 1] + 0.5 * grad[i] + 0.25 * grad[i + 1];
        }
        let mut best_p = (0.0, 0.0);
        let mut best_n = (0.0, 0.0);
        let mut peaks = vec![];
        for i in 2..sm.len() - 2 {
            let g0 = sm[i];
            if g0 > sm[i - 1] && g0 >= sm[i + 1] && g0 > 2.0 {
                let den = sm[i - 1] - 2.0 * g0 + sm[i + 1];
                let off = if den.abs() > 1e-9 {
                    (0.5 * (sm[i - 1] - sm[i + 1]) / den).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let s_at = ((i as i64 - n_half) as f64 + off) * step;
                peaks.push((s_at, g0, 1.0));
                if g0 > best_p.1 {
                    best_p = (s_at, g0);
                }
            } else if g0 < sm[i - 1] && g0 <= sm[i + 1] && g0 < -2.0 {
                let den = sm[i - 1] - 2.0 * g0 + sm[i + 1];
                let off = if den.abs() > 1e-9 {
                    (0.5 * (sm[i - 1] - sm[i + 1]) / den).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let s_at = ((i as i64 - n_half) as f64 + off) * step;
                peaks.push((s_at, -g0, -1.0));
                if -g0 > best_n.1 {
                    best_n = (s_at, -g0);
                }
            }
        }
        pos_votes += best_p.1 / (1.0 + (best_p.0 / (search_r * 0.5)).powi(2));
        neg_votes += best_n.1 / (1.0 + (best_n.0 / (search_r * 0.5)).powi(2));
        cands.push(peaks);
    }
    let pol = if pos_votes >= neg_votes { 1.0 } else { -1.0 };
    let mut snapped = Vec::with_capacity(pts.len());
    let mut moves = Vec::with_capacity(pts.len());
    for ((p, n), peaks) in pts.iter().zip(&normals).zip(&cands) {
        let best = peaks.iter().filter(|x| x.2 == pol).max_by(|a, b| {
            let sa = a.1 / (1.0 + (a.0 / (search_r * 0.6)).powi(2));
            let sb = b.1 / (1.0 + (b.0 / (search_r * 0.6)).powi(2));
            sa.total_cmp(&sb)
        });
        if let Some(&(s_at, _, _)) = best {
            let q = [p[0] + s_at * n[0], p[1] + s_at * n[1]];
            snapped.push(q);
            moves.push(s_at.abs());
        } else {
            snapped.push(*p);
            moves.push(0.0);
        }
    }
    let e_init = fit_ellipse(&snapped).unwrap_or(e0);
    let e_ref = refine_ellipse_geometric(e_init, &snapped);
    let arc_deg = arc_covered(&e_ref, &snapped);
    moves.sort_by(|a, b| a.total_cmp(b));
    let moved_median_px = moves.get(moves.len() / 2).copied().unwrap_or(0.0);
    Ok(SnappedRim {
        from: pts.to_vec(),
        to: snapped,
        ellipse: e_ref,
        rms_px: e_ref.rms_px,
        arc_deg,
        moved_median_px,
        polarity: pol as i8,
    })
}
