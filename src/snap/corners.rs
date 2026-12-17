//! Rank Förstner corner candidates and refine the winner photometrically.
use super::patch::{model_fit, PatchMatch};
use super::{fields, snap_edge_intersect, Fields, Gray, Snapped};
use crate::geom::V2;
use crate::image::Img;

struct Refinement {
    position: V2,
    step: f64,
    sigma_px: f64,
}

#[derive(Clone, Copy)]
struct Corner {
    at: V2,
    strength: f64,
    moved: f64,
    sigma_px: f64,
}
fn refine(f: &Fields, start: [f64; 2], win: f64) -> Option<Refinement> {
    let mut q = start;
    let mut step = f64::INFINITY;
    let n = win.ceil() as i64 + 1;
    let s2 = 2.0 * (win / 1.6).powi(2);
    let mut last = None;
    for _ in 0..40 {
        let (cx, cy) = (q[0].round(), q[1].round());
        let (mut a, mut b, mut c, mut bx, mut by, mut wsum) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut samples = Vec::with_capacity(((2 * n + 1) * (2 * n + 1)) as usize);
        for dy in -n..=n {
            for dx in -n..=n {
                let (x, y) = (cx + dx as f64, cy + dy as f64);
                if x < 2.0 || y < 2.0 || x > (f.w - 3) as f64 || y > (f.h - 3) as f64 {
                    continue;
                }
                let r2 = (x - q[0]).powi(2) + (y - q[1]).powi(2);
                if r2 > (win + 0.5).powi(2) {
                    continue;
                }
                let wt = (-r2 / s2).exp() * (1.0 - (-r2 / 1.2).exp());
                let ix = f.gx.v[y as usize * f.w + x as usize] as f64;
                let iy = f.gy.v[y as usize * f.w + x as usize] as f64;
                a += wt * ix * ix;
                b += wt * ix * iy;
                c += wt * iy * iy;
                bx += wt * (ix * ix * x + ix * iy * y);
                by += wt * (ix * iy * x + iy * iy * y);
                wsum += wt;
                samples.push((x, y, ix, iy, wt));
            }
        }
        let det = a * c - b * b;
        if !(det.abs()).gt(&(1e-9)) || wsum <= 0.0 {
            return None;
        }
        let nq = [(c * bx - b * by) / det, (a * by - b * bx) / det];
        step = ((nq[0] - q[0]).powi(2) + (nq[1] - q[1]).powi(2)).sqrt();
        if step > win {
            return None;
        }
        q = nq;
        let rss: f64 =
            samples.iter().map(|&(x, y, ix, iy, wt)| wt * (ix * (x - q[0]) + iy * (y - q[1])).powi(2)).sum();
        let dof = (samples.len() as f64 - 2.0).max(1.0);
        last = Some((rss / dof * (a + c) / det / 2.0).sqrt());
        if step < 0.0015 {
            break;
        }
    }
    Some(Refinement { position: q, step, sigma_px: last.unwrap_or(f64::NAN) })
}

pub fn snap_point(img: &Img, from: [f64; 2], radius: f64) -> Snapped {
    let none = |w: String| Snapped::missed(from, w);
    let pad = radius.ceil() as i64 + 11;
    let (fx, fy) = (from[0].round() as i64, from[1].round() as i64);
    let x0 = (fx - pad).max(0) as usize;
    let y0 = (fy - pad).max(0) as usize;
    let x1 = ((fx + pad + 1) as usize).min(img.w);
    let y1 = ((fy + pad + 1) as usize).min(img.h);
    if x1 <= x0 + 12 || y1 <= y0 + 12 {
        return none("the pick is at the edge of the image".into());
    }
    let g = Gray::of(img, x0, y0, x1 - x0, y1 - y0);
    let f = fields(&g);
    let local = [from[0] - x0 as f64, from[1] - y0 as f64];
    let mut peaks = vec![];
    for y in 3..f.h - 3 {
        for x in 3..f.w - 3 {
            if ((x as f64 - local[0]).powi(2) + (y as f64 - local[1]).powi(2)).sqrt() > radius {
                continue;
            }
            let v = f.resp[y * f.w + x];
            if v.is_nan() || v <= 0.0 {
                continue;
            }
            let mut top = true;
            'o: for dy in -2i64..=2 {
                for dx in -2i64..=2 {
                    if (dx != 0 || dy != 0)
                        && f.resp[((y as i64 + dy) as usize) * f.w + (x as i64 + dx) as usize] > v
                    {
                        top = false;
                        break 'o;
                    }
                }
            }
            if top {
                peaks.push((x as f64, y as f64, v as f64));
            }
        }
    }
    if peaks.is_empty() {
        let edge_try = snap_edge_intersect(img, from, radius);
        if edge_try.corner {
            return edge_try;
        }
        return none(format!("no corner within {radius} px: the pick is on a plain surface or along a straight edge. Pick where two edges meet, or keep the pick with a larger --sigma"));
    }
    let strongest = peaks.iter().map(|p| p.2).fold(0.0, f64::max);
    let win = (radius / 1.5).clamp(4.0, 7.0);
    let mut refined: Vec<Corner> = peaks
        .iter()
        .filter(|p| p.2 > 0.1 * strongest)
        .filter_map(|p| {
            let Refinement { position: q, step, sigma_px: s } = refine(&f, [p.0, p.1], win)?;
            let at = [q[0] + x0 as f64, q[1] + y0 as f64];
            let moved = ((at[0] - from[0]).powi(2) + (at[1] - from[1]).powi(2)).sqrt();
            (step < 0.5 && moved <= radius + 1.0).then_some(Corner {
                at,
                strength: p.2 / strongest,
                moved,
                sigma_px: s,
            })
        })
        .collect();
    if refined.is_empty() {
        let edge_try = snap_edge_intersect(img, from, radius);
        if edge_try.corner {
            return edge_try;
        }
        return none(format!("the corners within {radius} px did not settle to a point: blurred or a curve. Keep the pick with a larger --sigma"));
    }
    refined.sort_by(|a, b| b.strength.total_cmp(&a.strength));
    let mut distinct: Vec<Corner> = vec![];
    for p in refined {
        if !distinct.iter().any(|d| ((d.at[0] - p.at[0]).powi(2) + (d.at[1] - p.at[1]).powi(2)).sqrt() < 1.5)
        {
            distinct.push(p);
        }
    }
    let score = |p: &Corner| p.strength / (1.0 + (p.moved / (radius / 3.0).max(2.0)).powi(2));
    distinct.sort_by(|a, b| score(b).total_cmp(&score(a)));
    let mut best = distinct[0];
    let mut kind = "forstner";
    let local_best = [best.at[0] - x0 as f64, best.at[1] - y0 as f64];
    if let Some(PatchMatch { at: q, sigma_px: s, kind: k, .. }) = model_fit(&g, &f, local_best, win) {
        best.at = [q[0] + x0 as f64, q[1] + y0 as f64];
        best.moved = ((best.at[0] - from[0]).powi(2) + (best.at[1] - from[1]).powi(2)).sqrt();
        best.sigma_px = s;
        kind = k;
    }
    let rest = &distinct[1..];
    let rival = rest.iter().map(score).fold(0.0, f64::max) / score(&best);
    Snapped {
        from,
        to: best.at,
        moved: best.moved,
        sharpness: 1.0 - rival,
        sigma_px: best.sigma_px,
        corner: true,
        kind: kind.into(),
        alternatives: rest.iter().take(4).map(|p| (p.at, p.strength)).collect(),
        warning: (rival > 0.6).then(|| format!("another corner {:.1} px from the pick is nearly as good: look at the picture; if that one is meant, snap again from nearer to it with a smaller --r", rest[0].moved)),
    }
}
