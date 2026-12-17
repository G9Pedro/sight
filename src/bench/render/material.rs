//! Deterministic procedural reflectance filtered by pixel footprint.
use super::Material;
use crate::geom::V3;

pub(super) fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(super) fn hash(ix: i64, iy: i64, iz: i64, seed: u64) -> f64 {
    let h = (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (iz as u64).wrapping_mul(0x1656_67B1_9E37_79F9)
        ^ seed;
    (mix(h) >> 11) as f64 / (1u64 << 53) as f64
}

fn vnoise(p: V3, seed: u64) -> f64 {
    let f = [p[0].floor(), p[1].floor(), p[2].floor()];
    let (ix, iy, iz) = (f[0] as i64, f[1] as i64, f[2] as i64);
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (ux, uy, uz) = (s(p[0] - f[0]), s(p[1] - f[1]), s(p[2] - f[2]));
    let h = |dx: i64, dy: i64, dz: i64| hash(ix + dx, iy + dy, iz + dz, seed);
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x00 = lerp(h(0, 0, 0), h(1, 0, 0), ux);
    let x10 = lerp(h(0, 1, 0), h(1, 1, 0), ux);
    let x01 = lerp(h(0, 0, 1), h(1, 0, 1), ux);
    let x11 = lerp(h(0, 1, 1), h(1, 1, 1), ux);
    2.0 * lerp(lerp(x00, x10, uy), lerp(x01, x11, uy), uz) - 1.0
}

fn fade(size: f64, fp: f64) -> f64 {
    ((size / fp - 1.0) / 1.5).clamp(0.0, 1.0)
}

fn fbm(p: V3, wavelength: f64, octaves: usize, fp: f64, seed: u64) -> f64 {
    let (mut sum, mut total, mut amp, mut wl) = (0.0, 0.0, 1.0, wavelength);
    for o in 0..octaves {
        let k = fade(wl, fp);
        if k > 0.0 {
            sum += amp * k * vnoise([p[0] / wl, p[1] / wl, p[2] / wl], seed.wrapping_add(o as u64 * 7919));
        }
        total += amp;
        amp *= 0.6;
        wl *= 0.5;
    }
    sum / total
}

fn fract(x: f64) -> f64 {
    x - x.floor()
}

pub(super) fn albedo(mat: Material, q: V3, uv: [f64; 2], fp: f64, seed: u64) -> [f64; 3] {
    let [u, v] = uv;
    let gray = |g: f64, tint: [f64; 3]| [g * tint[0], g * tint[1], g * tint[2]];
    match mat {
        Material::Paving => {
            let mut g = 0.50 + 0.34 * fbm(q, 3.0, 6, fp, seed);
            let (cu, cv) = ((u / 1.6).floor(), (v / 1.6).floor());
            g += (hash(cu as i64, cv as i64, 11, seed) - 0.5) * 0.12 * fade(1.6, fp);
            let edge = (fract(u / 1.6).min(1.0 - fract(u / 1.6)))
                .min(fract(v / 1.6).min(1.0 - fract(v / 1.6)))
                * 1.6;
            if edge < 0.02 {
                g -= 0.2 * fade(0.06, fp);
            }
            let (su, sv) = ((u / 0.5).floor(), (v / 0.5).floor());
            let (si, sj) = (su as i64, sv as i64);
            if hash(si, sj, 21, seed) < 0.6 {
                let cx = (su + 0.25 + 0.5 * hash(si, sj, 22, seed)) * 0.5;
                let cy = (sv + 0.25 + 0.5 * hash(si, sj, 23, seed)) * 0.5;
                let r = 0.04 + 0.07 * hash(si, sj, 24, seed);
                let d = ((u - cx).powi(2) + (v - cy).powi(2)).sqrt();
                if d < r {
                    g += (hash(si, sj, 25, seed) - 0.5) * 0.7 * (1.0 - (d / r).powi(4)) * fade(3.0 * r, fp);
                }
            }
            let warm = 0.04 * fbm(q, 5.0, 2, fp, seed ^ 0x51);
            let g = g.clamp(0.05, 0.95);
            [g * (1.0 + warm), g * 0.97, g * (0.92 - warm)]
        }
        Material::Lawn => {
            let k = 1.0 + 0.035 * fbm(q, 4.0, 3, fp, seed ^ 0x77) + 0.02 * fbm(q, 0.3, 2, fp, seed ^ 0x78);
            [0.24 * k, 0.40 * k, 0.17 * k]
        }
        Material::Stucco => {
            let k = 1.0
                + 0.26 * fbm(q, 2.0, 6, fp, seed ^ 0x31)
                + 0.08 * fbm([u / 0.3, v / 3.0, 0.0], 1.0, 2, fp, seed ^ 0x32);
            let (fu, fv) = (fract(u / 2.0) * 2.0, fract(v / 3.0) * 3.0);
            let wf = fade(0.8, fp);
            if wf > 0.0 && (0.6..1.4).contains(&fu) && (1.0..2.4).contains(&fv) {
                let frame =
                    !(0.66..=1.34).contains(&fu) || !(1.06..=2.34).contains(&fv) || (fu - 1.0).abs() < 0.03;
                let c = if frame {
                    [0.88, 0.88, 0.85]
                } else {
                    gray(1.0 + 0.5 * (fv - 1.0) / 1.4, [0.15, 0.20, 0.28])
                };
                let b = [0.78 * k, 0.70 * k, 0.58 * k];
                return [b[0] + (c[0] - b[0]) * wf, b[1] + (c[1] - b[1]) * wf, b[2] + (c[2] - b[2]) * wf];
            }
            [0.78 * k, 0.70 * k, 0.58 * k]
        }
        Material::Blocks => {
            let (bw, bh) = (0.7, 0.35);
            let row = (v / bh).floor();
            let uu = u + if (row as i64).rem_euclid(2) == 1 { 0.5 * bw } else { 0.0 };
            let col = (uu / bw).floor();
            let mut k = 1.0
                + (hash(col as i64, row as i64, 31, seed) - 0.5) * 0.36 * fade(bh, fp)
                + 0.2 * fbm(q, 0.5, 4, fp, seed ^ 0x41);
            let edge = (fract(uu / bw).min(1.0 - fract(uu / bw)) * bw)
                .min(fract(v / bh).min(1.0 - fract(v / bh)) * bh);
            if edge < 0.0125 {
                k -= 0.4 * fade(0.05, fp);
            }
            [0.62 * k, 0.40 * k, 0.30 * k]
        }
        Material::Tiles => {
            let (fu, fv) = (fract(u / 0.9), fract(v / 0.9));
            let k = fade(0.45, fp);
            let c = if (fu - 0.5).abs() + (fv - 0.5).abs() < 0.2 {
                [0.75, 0.30, 0.20]
            } else if (fu < 0.5) != (fv < 0.5) {
                [0.80, 0.80, 0.75]
            } else {
                [0.25, 0.35, 0.55]
            };
            let m = [0.56, 0.52, 0.55];
            [m[0] + (c[0] - m[0]) * k, m[1] + (c[1] - m[1]) * k, m[2] + (c[2] - m[2]) * k]
        }
        Material::Wood => {
            let plank = (u / 0.18).floor();
            let mut k = 1.0
                + (hash(plank as i64, 0, 41, seed) - 0.5) * 0.4 * fade(0.18, fp)
                + 0.22 * fbm([u / 0.05, v / 1.2, q[2]], 1.0, 3, fp / 0.05, seed ^ 0x61) * fade(0.1, fp)
                + 0.2 * fbm(q, 0.6, 4, fp, seed ^ 0x62);
            if fract(u / 0.18) * 0.18 < 0.012 {
                k -= 0.35 * fade(0.04, fp);
            }
            [0.60 * k, 0.45 * k, 0.27 * k]
        }
        Material::Metal => gray(1.0 + 0.2 * fbm(q, 0.5, 3, fp, seed ^ 0x71), [0.22, 0.23, 0.25]),
        Material::Roof => {
            let k =
                1.0 + 0.3 * (fract(v / 0.4) - 0.5) * fade(0.4, fp) + 0.25 * fbm(q, 1.0, 5, fp, seed ^ 0x81);
            [0.50 * k, 0.22 * k, 0.18 * k]
        }
    }
}
