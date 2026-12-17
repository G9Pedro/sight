//! Gaussian and difference pyramids, extrema and corner localization.

use super::gray::{blur, downsample, Gray};
use super::{Cand, Octave, CONTRAST};
use crate::sfm::M3;

const SCALES: usize = 3;
pub(super) const SIGMA0: f32 = 1.6;

const EDGE_R: f32 = 10.0;

pub(super) fn build_pyramid(base: &Gray, min_dim: usize) -> Vec<Octave> {
    let mut sig = vec![SIGMA0];
    for k in 1..SCALES + 3 {
        let prev = SIGMA0 * 2f32.powf((k - 1) as f32 / SCALES as f32);
        let total = prev * 2f32.powf(1.0 / SCALES as f32);
        sig.push((total * total - prev * prev).sqrt());
    }
    let mut octaves = vec![];
    let mut cur = base.clone();
    loop {
        let mut gauss = vec![cur.clone()];
        for k in 1..SCALES + 3 {
            let g = blur(&gauss[k - 1], sig[k]);
            gauss.push(g);
        }
        let dog = (0..SCALES + 2)
            .map(|k| Gray {
                w: gauss[k].w,
                h: gauss[k].h,
                v: gauss[k + 1].v.iter().zip(&gauss[k].v).map(|(a, b)| a - b).collect(),
            })
            .collect();
        let next = downsample(&gauss[SCALES]);
        octaves.push(Octave { gauss, dog });
        if next.w.min(next.h) < min_dim || octaves.len() >= 8 {
            break;
        }
        cur = next;
    }
    octaves
}

pub(super) fn dog_extrema(oct: &Octave, o: usize, threshold: f32, out: &mut Vec<Cand>) {
    let d = &oct.dog;
    let (w, h) = (d[0].w, d[0].h);
    let border = 5usize;
    if w <= 2 * border || h <= 2 * border {
        return;
    }
    let pre = 0.5 * threshold;
    for s in 1..=SCALES {
        let (dm, dc, dp) = (&d[s - 1].v, &d[s].v, &d[s + 1].v);
        for y in border..h - border {
            for x in border..w - border {
                let i = y * w + x;
                let v = dc[i];
                if v.abs() < pre {
                    continue;
                }
                let mut is_ext = true;
                'n: for img in [dm, dc, dp] {
                    for dy in [-(w as isize), 0, w as isize] {
                        for dx in [-1isize, 0, 1] {
                            let j = (i as isize + dy + dx) as usize;
                            if std::ptr::eq(img, dc) && j == i {
                                continue;
                            }
                            let u = img[j];
                            if (v > 0.0 && u >= v) || (v < 0.0 && u <= v) {
                                is_ext = false;
                                break 'n;
                            }
                        }
                    }
                }
                if !is_ext {
                    continue;
                }
                if let Some(c) = refine_dog(oct, o, x, y, s, threshold) {
                    out.push(c);
                }
            }
        }
    }
}

pub(super) fn refine_dog(
    oct: &Octave,
    o: usize,
    x0: usize,
    y0: usize,
    s0: usize,
    threshold: f32,
) -> Option<Cand> {
    let d = &oct.dog;
    let (w, h) = (d[0].w as isize, d[0].h as isize);
    let (mut x, mut y, mut s) = (x0 as isize, y0 as isize, s0 as isize);
    let mut off = [0f64; 3];
    let mut grad = [0f64; 3];
    let mut val = 0f64;
    let mut hm_last = [0f64; 9];
    let mut det_last = 0f64;
    let mut converged = false;
    for iter in 0..8 {
        let at = |ss: isize, xx: isize, yy: isize| d[ss as usize].v[(yy * w + xx) as usize] as f64;
        let c = at(s, x, y);
        let dx = 0.5 * (at(s, x + 1, y) - at(s, x - 1, y));
        let dy = 0.5 * (at(s, x, y + 1) - at(s, x, y - 1));
        let ds = 0.5 * (at(s + 1, x, y) - at(s - 1, x, y));
        let dxx = at(s, x + 1, y) + at(s, x - 1, y) - 2.0 * c;
        let dyy = at(s, x, y + 1) + at(s, x, y - 1) - 2.0 * c;
        let dss = at(s + 1, x, y) + at(s - 1, x, y) - 2.0 * c;
        let dxy =
            0.25 * (at(s, x + 1, y + 1) - at(s, x - 1, y + 1) - at(s, x + 1, y - 1) + at(s, x - 1, y - 1));
        let dxs =
            0.25 * (at(s + 1, x + 1, y) - at(s + 1, x - 1, y) - at(s - 1, x + 1, y) + at(s - 1, x - 1, y));
        let dys =
            0.25 * (at(s + 1, x, y + 1) - at(s + 1, x, y - 1) - at(s - 1, x, y + 1) + at(s - 1, x, y - 1));
        let hm = [dxx, dxy, dxs, dxy, dyy, dys, dxs, dys, dss];
        let det = crate::sfm::det3(&hm);
        if det.abs() < 1e-18 || !det.is_finite() {
            return None;
        }
        let inv = inv3(&hm, det);
        off = [
            -(inv[0] * dx + inv[1] * dy + inv[2] * ds),
            -(inv[3] * dx + inv[4] * dy + inv[5] * ds),
            -(inv[6] * dx + inv[7] * dy + inv[8] * ds),
        ];
        grad = [dx, dy, ds];
        val = c;
        hm_last = hm;
        det_last = det;
        let lim = if iter < 6 { 0.5 } else { 0.58 };
        if off.iter().all(|v| v.is_finite() && v.abs() < lim) {
            converged = true;
            break;
        }
        let sx = off[0].round().clamp(-1.0, 1.0) as isize;
        let sy = off[1].round().clamp(-1.0, 1.0) as isize;
        let ss = off[2].round().clamp(-1.0, 1.0) as isize;
        if sx == 0 && sy == 0 && ss == 0 {
            converged = off.iter().all(|v| v.is_finite() && v.abs() < 0.6);
            break;
        }
        x += sx;
        y += sy;
        s += ss;
        if s < 1 || s > SCALES as isize || x < 5 || y < 5 || x >= w - 5 || y >= h - 5 {
            return None;
        }
    }
    if !converged {
        return None;
    }
    let contrast = val + 0.5 * (grad[0] * off[0] + grad[1] * off[1] + grad[2] * off[2]);
    if !contrast.is_finite() || contrast.abs() < threshold as f64 {
        return None;
    }
    let sign = if contrast > 0.0 { -1.0 } else { 1.0 };
    let h00 = sign * hm_last[0];
    let h01 = sign * hm_last[1];
    let h11 = sign * hm_last[4];
    let h22 = sign * hm_last[8];
    let det2 = h00 * h11 - h01 * h01;
    let det3_s = sign * det_last;
    if !(h00 > 0.0 && h11 > 0.0 && h22 > 0.0 && det2 > 0.0 && det3_s > 0.0) {
        return None;
    }
    let tr = h00 + h11;
    let er = EDGE_R as f64;
    if tr * tr * er >= (er + 1.0) * (er + 1.0) * det2 {
        return None;
    }
    let ss = (s as f64 + off[2]) as f32;
    Some(Cand {
        o,
        s: s as usize,
        x: (x as f64 + off[0]) as f32,
        y: (y as f64 + off[1]) as f32,
        sigma_oct: SIGMA0 * 2f32.powf(ss / SCALES as f32),
        response: contrast.abs() as f32,
        harris: false,
        from_raw: false,
    })
}

fn inv3(m: &M3, det: f64) -> M3 {
    let id = 1.0 / det;
    [
        (m[4] * m[8] - m[5] * m[7]) * id,
        (m[2] * m[7] - m[1] * m[8]) * id,
        (m[1] * m[5] - m[2] * m[4]) * id,
        (m[5] * m[6] - m[3] * m[8]) * id,
        (m[0] * m[8] - m[2] * m[6]) * id,
        (m[2] * m[3] - m[0] * m[5]) * id,
        (m[3] * m[7] - m[4] * m[6]) * id,
        (m[1] * m[6] - m[0] * m[7]) * id,
        (m[0] * m[4] - m[1] * m[3]) * id,
    ]
}

fn tangent_corner_energy(g: &Gray, qx: f64, qy: f64) -> f64 {
    let inv2s2 = -0.5 / (1.6 * 1.6);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for dy in -3..=3 {
        for dx in -3..=3 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let dxf = dx as f64;
            let dyf = dy as f64;
            let (_, gx, gy) = g.sample_bicubic_with_grad(qx + dxf, qy + dyf);
            let g2 = gx * gx + gy * gy;
            let d2 = dxf * dxf + dyf * dyf;
            let wgt = (d2 * inv2s2).exp();
            let gd = gx * dxf + gy * dyf;
            num += wgt * gd * gd;
            den += wgt * g2 * d2;
        }
    }
    if den > 1e-18 {
        num / den
    } else {
        1.0
    }
}

pub(super) fn forstner_polish(g: &Gray, x0: f32, y0: f32) -> (f32, f32, bool) {
    let (w, h) = (g.w as f32, g.h as f32);
    if x0 < 5.0 || y0 < 5.0 || x0 >= w - 5.0 || y0 >= h - 5.0 {
        return (x0, y0, false);
    }
    let e0 = tangent_corner_energy(g, x0 as f64, y0 as f64);
    if e0 > 0.35 {
        return (x0, y0, false);
    }
    let (mut qx, mut qy) = (x0 as f64, y0 as f64);
    let mut e_cur = e0;
    let inv2s2 = -0.5 / (1.6 * 1.6);
    for _ in 0..8 {
        let mut a00 = 0.0f64;
        let mut a01 = 0.0f64;
        let mut a11 = 0.0f64;
        let mut b0 = 0.0f64;
        let mut b1 = 0.0f64;
        for dy in -3..=3 {
            for dx in -3..=3 {
                let dxf = dx as f64;
                let dyf = dy as f64;
                let (_, gx, gy) = g.sample_bicubic_with_grad(qx + dxf, qy + dyf);
                let wgt = ((dxf * dxf + dyf * dyf) * inv2s2).exp();
                let gd = gx * dxf + gy * dyf;
                a00 += wgt * gx * gx;
                a01 += wgt * gx * gy;
                a11 += wgt * gy * gy;
                b0 += wgt * gx * gd;
                b1 += wgt * gy * gd;
            }
        }
        let det = a00 * a11 - a01 * a01;
        let tr = a00 + a11;
        if (det.is_nan() || det <= 1e-12) || tr * tr > 12.0 * det {
            break;
        }
        let step_x = (a11 * b0 - a01 * b1) / det;
        let step_y = (-a01 * b0 + a00 * b1) / det;
        if !step_x.is_finite() || !step_y.is_finite() {
            break;
        }
        let sn = step_x.hypot(step_y);
        if sn > 0.75 {
            break;
        }
        let nx = qx + step_x;
        let ny = qy + step_y;
        if (nx - x0 as f64).hypot(ny - y0 as f64) > 1.25 {
            break;
        }
        let e_new = tangent_corner_energy(g, nx, ny);
        if e_new < e_cur {
            qx = nx;
            qy = ny;
            e_cur = e_new;
            if sn < 1e-3 {
                break;
            }
        } else {
            break;
        }
    }
    if e_cur < 0.28 {
        (qx as f32, qy as f32, true)
    } else {
        (x0, y0, false)
    }
}

pub(super) fn harris_laplace(oct: &Octave, o: usize, out: &mut Vec<Cand>) {
    if o > 1 {
        return;
    }
    let (w, h) = (oct.gauss[0].w, oct.gauss[0].h);
    let border = 6usize;
    if w <= 2 * border || h <= 2 * border {
        return;
    }
    let fine_img = &oct.gauss[0];
    for s in 1..=2.min(SCALES) {
        let g = &oct.gauss[s];
        let sigma = SIGMA0 * 2f32.powf(s as f32 / SCALES as f32);
        let mut ixx = Gray { w, h, v: vec![0.0; w * h] };
        let mut iyy = ixx.clone();
        let mut ixy = ixx.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let gx = 0.5 * (g.v[i + 1] - g.v[i - 1]);
                let gy = 0.5 * (g.v[i + w] - g.v[i - w]);
                ixx.v[i] = gx * gx;
                iyy.v[i] = gy * gy;
                ixy.v[i] = gx * gy;
            }
        }
        let si = 1.4 * sigma;
        let (ixx, iyy, ixy) = (blur(&ixx, si), blur(&iyy, si), blur(&ixy, si));
        let resp: Vec<f32> = (0..w * h)
            .map(|i| {
                let det = ixx.v[i] * iyy.v[i] - ixy.v[i] * ixy.v[i];
                let tr = ixx.v[i] + iyy.v[i];
                (det - 0.04 * tr * tr) * sigma.powi(4)
            })
            .collect();
        let maxr = resp.iter().copied().fold(0f32, f32::max);
        if maxr.is_nan() || maxr <= 0.0 {
            continue;
        }
        let thr = (0.005 * maxr).max(2e-8);
        let (dm, dc, dp) = (&oct.dog[s - 1].v, &oct.dog[s].v, &oct.dog[s + 1].v);
        for y in border..h - border {
            for x in border..w - border {
                let i = y * w + x;
                let r = resp[i];
                if r < thr {
                    continue;
                }
                let mut is_max = true;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if (dx != 0 || dy != 0) && resp[(i as isize + dy * w as isize + dx) as usize] >= r {
                            is_max = false;
                        }
                    }
                }
                if !is_max {
                    continue;
                }
                let lap = dc[i].abs();
                if lap < 0.5 * CONTRAST || lap < dm[i].abs() || lap < dp[i].abs() {
                    continue;
                }
                let rx = |dx: isize, dy: isize| resp[(i as isize + dy * w as isize + dx) as usize];
                let gx = 0.5 * (rx(1, 0) - rx(-1, 0));
                let gy = 0.5 * (rx(0, 1) - rx(0, -1));
                let hxx = rx(1, 0) + rx(-1, 0) - 2.0 * r;
                let hyy = rx(0, 1) + rx(0, -1) - 2.0 * r;
                let hxy = 0.25 * (rx(1, 1) - rx(-1, 1) - rx(1, -1) + rx(-1, -1));
                let det = hxx * hyy - hxy * hxy;
                let (mut ox, mut oy) = (0.0, 0.0);
                if det.abs() > 1e-20 {
                    ox = -(hyy * gx - hxy * gy) / det;
                    oy = -(hxx * gy - hxy * gx) / det;
                    if ox.abs() > 0.75 || oy.abs() > 0.75 {
                        ox = 0.0;
                        oy = 0.0;
                    }
                }
                let (px, py, ok) = forstner_polish(fine_img, x as f32 + ox, y as f32 + oy);
                if !ok {
                    continue;
                }
                out.push(Cand {
                    o,
                    s,
                    x: px,
                    y: py,
                    sigma_oct: sigma,
                    response: r / maxr,
                    harris: true,
                    from_raw: true,
                });
            }
        }
    }
}
