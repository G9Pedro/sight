//! Synthetic sites with known solids for the tests.
use super::util::{add2, dist, from_frame, heading, perp, to_frame};
use crate::auto_types::DensePoint;
use crate::geom::{add, dot, mv3, Rng, M3, V2, V3};
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Debug)]
pub enum Thing {
    /// Centre, full size, yaw.
    Block {
        c: V2,
        size: V3,
        yaw: f64,
    },
    Tank {
        c: V2,
        r: f64,
        h: f64,
    },
}

impl Thing {
    pub fn centre(&self) -> V2 {
        match *self {
            Thing::Block { c, .. } | Thing::Tank { c, .. } => c,
        }
    }
    fn holds(&self, p: V2) -> bool {
        match *self {
            Thing::Block { c, size, yaw } => {
                let q = to_frame(add2(p, c, -1.), yaw);
                q[0].abs() < 0.5 * size[0] && q[1].abs() < 0.5 * size[1]
            }
            Thing::Tank { c, r, .. } => dist(p, c) < r,
        }
    }
}

pub struct Site {
    pub things: Vec<Thing>,
    pub side: f64,
    /// Points per square metre.
    pub density: f64,
    pub white: f64,
    /// Sigma and length of a Gaussian random field.
    pub corr: (f64, f64),
    /// Heading toward the viewer and the arc seen on tanks. Walls facing away are left out.
    pub view: Option<(f64, f64)>,
    pub roofs: bool,
    pub normals: bool,
    pub rot: M3,
}

impl Site {
    pub fn new(side: f64, things: Vec<Thing>) -> Self {
        Site {
            things,
            side,
            density: 30.,
            white: 0.02,
            corr: (0., 1.),
            view: None,
            roofs: true,
            normals: true,
            rot: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        }
    }

    fn faces_viewer(&self, n: V2) -> bool {
        self.view.is_none_or(|(a, _)| {
            let v = heading(a);
            n[0] * v[0] + n[1] * v[1] > 0.
        })
    }

    pub fn cloud(&self, seed: u64) -> Vec<DensePoint> {
        let mut rng = Rng::new(seed);
        let mut out: Vec<(V3, V3)> = vec![];
        let count = |area: f64| (area * self.density) as usize;
        for _ in 0..count(self.side * self.side) {
            let p = [rng.range(0., self.side), rng.range(0., self.side)];
            if !self.things.iter().any(|t| t.holds(p)) {
                out.push(([p[0], p[1], 0.], [0., 0., 1.]));
            }
        }
        for t in &self.things {
            match *t {
                Thing::Block { c, size, yaw } => {
                    for f in 0..4 {
                        let k = f / 2;
                        let sign = if f % 2 == 0 { -1. } else { 1. };
                        let axis = if k == 0 { heading(yaw) } else { perp(heading(yaw)) };
                        let n = [sign * axis[0], sign * axis[1]];
                        if !self.faces_viewer(n) {
                            continue;
                        }
                        for _ in 0..count(size[1 - k] * size[2]) {
                            let mut q = [0.; 2];
                            q[k] = 0.5 * sign * size[k];
                            q[1 - k] = rng.range(-0.5, 0.5) * size[1 - k];
                            let p = add2(c, from_frame(q, yaw), 1.);
                            out.push(([p[0], p[1], rng.range(0., size[2])], [n[0], n[1], 0.]));
                        }
                    }
                    if self.roofs {
                        for _ in 0..count(size[0] * size[1]) {
                            let q = [rng.range(-0.5, 0.5) * size[0], rng.range(-0.5, 0.5) * size[1]];
                            let p = add2(c, from_frame(q, yaw), 1.);
                            out.push(([p[0], p[1], size[2]], [0., 0., 1.]));
                        }
                    }
                }
                Thing::Tank { c, r, h } => {
                    let (mid, arc) = self.view.unwrap_or((0., TAU));
                    for _ in 0..count(arc * r * h) {
                        let n = heading(mid + rng.range(-0.5, 0.5) * arc);
                        let p = add2(c, n, r);
                        out.push(([p[0], p[1], rng.range(0., h)], [n[0], n[1], 0.]));
                    }
                    if self.roofs {
                        for _ in 0..count(PI * r * r) {
                            let p = add2(c, heading(rng.range(0., TAU)), r * rng.next_f64().sqrt());
                            out.push(([p[0], p[1], h], [0., 0., 1.]));
                        }
                    }
                }
            }
        }
        let (sigma, len) = self.corr;
        let waves: Vec<(V3, f64)> = if sigma > 0. {
            (0..64).map(|_| ([0.; 3].map(|_| rng.gauss() / len), rng.range(0., TAU))).collect()
        } else {
            vec![]
        };
        let gain = sigma * (2. / waves.len().max(1) as f64).sqrt();
        out.into_iter()
            .map(|(p, n)| {
                let field: f64 = waves.iter().map(|(w, ph)| (dot(w, &p) + ph).cos()).sum();
                let q = add(&p, &n, self.white * rng.gauss() + gain * field)
                    .map(|x| x + 0.3 * self.white * rng.gauss());
                let n = if self.normals { mv3(&self.rot, &n) } else { [0.; 3] };
                DensePoint {
                    xyz: mv3(&self.rot, &q).map(|x| x as f32),
                    normal: n.map(|x| x as f32),
                    rgb: [150; 3],
                    sigma_m: 0.,
                }
            })
            .collect()
    }
}

/// Five boxes and four tanks on a 60 m square.
pub fn grid_site() -> Site {
    let mut rng = Rng::new(11);
    let mut things = vec![];
    for i in 0..9 {
        let c = [10. + 20. * (i / 3) as f64, 10. + 20. * (i % 3) as f64];
        things.push(if i % 2 == 0 {
            Thing::Block {
                c,
                size: [rng.range(8., 12.), rng.range(5., 7.), rng.range(4., 7.)],
                yaw: rng.range(-1., 1.),
            }
        } else {
            Thing::Tank { c, r: rng.range(2., 4.), h: rng.range(6., 12.) }
        });
    }
    Site::new(60., things)
}
