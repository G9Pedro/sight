//! The resolved volume in model coordinates.

use crate::geom::{add, cross, mv3, row, sub, tr3, unit, M3, V3};
use crate::json::{json, Value};

/// A box, or the upright cylinder inscribed in it. Rows of `axes` are the
/// local axes in model coordinates; the third is up for a cylinder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Region {
    pub center: V3,
    pub axes: M3,
    pub half: V3,
    pub round: bool,
}

impl Region {
    pub fn from_box(min: V3, max: V3) -> Self {
        Self {
            center: std::array::from_fn(|k| 0.5 * min[k] + 0.5 * max[k]),
            axes: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            half: std::array::from_fn(|k| 0.5 * (max[k] - min[k])),
            round: false,
        }
    }

    pub fn cylinder(center: V3, up: V3, radius: f64) -> Self {
        let up = unit(&up);
        let least = (0..3).min_by(|&a, &b| up[a].abs().total_cmp(&up[b].abs())).unwrap_or(0);
        let mut seed = [0.0; 3];
        seed[least] = 1.0;
        let x = unit(&cross(&up, &seed));
        let y = cross(&up, &x);
        Self {
            center,
            axes: [x[0], x[1], x[2], y[0], y[1], y[2], up[0], up[1], up[2]],
            half: [radius; 3],
            round: true,
        }
    }

    pub fn padded(&self, margin: f64) -> Self {
        Self { half: self.half.map(|h| h + margin), ..*self }
    }

    pub fn extent(&self) -> f64 {
        self.half.iter().copied().fold(0.0, f64::max)
    }

    fn local(&self, p: &V3) -> V3 {
        mv3(&self.axes, &sub(p, &self.center))
    }

    fn world(&self, l: &V3) -> V3 {
        add(&self.center, &mv3(&tr3(&self.axes), l), 1.0)
    }

    pub fn contains(&self, p: &V3) -> bool {
        let l = self.local(p);
        if self.round {
            l[0].hypot(l[1]) <= self.half[0] && l[2].abs() <= self.half[2]
        } else {
            (0..3).all(|k| l[k].abs() <= self.half[k])
        }
    }

    /// Prepare repeated ray casts from one origin.
    pub fn caster(&self, origin: &V3) -> Caster {
        Caster { origin: self.local(origin), axes: self.axes, half: self.half, round: self.round }
    }

    /// Points on the boundary, joined pairwise into edges by `outline_edges`.
    pub fn outline(&self) -> Vec<V3> {
        let [a, b, c] = self.half;
        if self.round {
            (0..RIM)
                .flat_map(|i| {
                    let (s, k) = (std::f64::consts::TAU * i as f64 / RIM as f64).sin_cos();
                    // Circumscribe, so the polygon covers the circle.
                    let r = a / (std::f64::consts::PI / RIM as f64).cos();
                    [self.world(&[r * k, r * s, -c]), self.world(&[r * k, r * s, c])]
                })
                .collect()
        } else {
            (0..8)
                .map(|i| {
                    let pick = |bit: usize, h: f64| if i & bit == 0 { -h } else { h };
                    self.world(&[pick(1, a), pick(2, b), pick(4, c)])
                })
                .collect()
        }
    }

    pub fn outline_edges(&self) -> Vec<(usize, usize)> {
        if self.round {
            (0..RIM)
                .flat_map(|i| {
                    let (p, q) = (2 * i, 2 * ((i + 1) % RIM));
                    [(p, p + 1), (p, q), (p + 1, q + 1)]
                })
                .collect()
        } else {
            (0..8)
                .flat_map(|i| [1, 2, 4].into_iter().filter(move |b| i & b == 0).map(move |b| (i, i | b)))
                .collect()
        }
    }

    /// A regular lattice filling the volume.
    pub fn lattice(&self, n: usize) -> Vec<V3> {
        let at = |i: usize, k: usize| self.half[k] * ((i as f64 + 0.5) / n as f64 * 2.0 - 1.0);
        let mut out = Vec::with_capacity(n * n * n);
        for i in 0..n * n * n {
            let p = self.world(&[at(i % n, 0), at(i / n % n, 1), at(i / (n * n), 2)]);
            if self.contains(&p) {
                out.push(p);
            }
        }
        out
    }

    pub fn bounds(&self) -> (V3, V3) {
        let reach: V3 = std::array::from_fn(|k| {
            let [x, y, z] = [0, 1, 2].map(|a| self.axes[3 * a + k] * self.half[a]);
            if self.round {
                x.hypot(y) + z.abs()
            } else {
                x.abs() + y.abs() + z.abs()
            }
        });
        (sub(&self.center, &reach), add(&self.center, &reach, 1.0))
    }

    pub fn json(&self) -> Value {
        let (min, max) = self.bounds();
        if self.round {
            json!({
                "shape": "cylinder", "center": self.center, "up": row(&self.axes, 2),
                "radius": self.half[0], "halfHeight": self.half[2], "min": min, "max": max,
            })
        } else {
            json!({ "shape": "box", "center": self.center, "min": min, "max": max })
        }
    }
}

const RIM: usize = 24;

pub(super) struct Caster {
    origin: V3,
    axes: M3,
    half: V3,
    round: bool,
}

impl Caster {
    /// Entry and exit along `origin + t * dir`, with entry clipped at `near`.
    pub fn cast(&self, dir: &V3, near: f64) -> Option<(f64, f64)> {
        let d = mv3(&self.axes, dir);
        let o = &self.origin;
        let (mut t0, mut t1) = (near, f64::INFINITY);
        let first_slab = if self.round {
            let a = d[0] * d[0] + d[1] * d[1];
            let c = o[0] * o[0] + o[1] * o[1] - self.half[0] * self.half[0];
            if a < 1e-18 {
                if c > 0.0 {
                    return None;
                }
            } else {
                let b = o[0] * d[0] + o[1] * d[1];
                let disc = b * b - a * c;
                if disc <= 0.0 {
                    return None;
                }
                let s = disc.sqrt();
                t0 = t0.max((-b - s) / a);
                t1 = t1.min((-b + s) / a);
            }
            2
        } else {
            0
        };
        for k in first_slab..3 {
            let h = self.half[k];
            if d[k].abs() < 1e-12 {
                if o[k].abs() > h {
                    return None;
                }
                continue;
            }
            let (a, b) = ((-h - o[k]) / d[k], (h - o[k]) / d[k]);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        (t1 > t0 && t1.is_finite()).then_some((t0, t1))
    }
}
