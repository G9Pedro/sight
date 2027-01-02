//! Solve up jointly from fitted structure when the camera rig alone cannot fix it.
//! Level planes and upright cylinders run along up; walls and camera right vectors cross it.
use crate::cad::fit::frame;
use crate::geom::{add, cross, dot, norm, row, unit, V3};
use crate::linalg::solve_small;
use crate::orient::{self, SceneFrame, View};

/// Pairs of planes are only formed among the best supported ones.
const PAIRED: usize = 48;
const ROLL_DEG: f64 = 8.;

#[derive(Clone, Copy, Debug)]
pub(super) struct Evidence {
    dir: V3,
    weight: f64,
    /// Angular tolerance in radians.
    tol: f64,
    /// Whether `dir` may also lie across up, as a wall normal does.
    wall: bool,
}

impl Evidence {
    fn new(dir: V3, weight: f64, sigma_deg: f64, wall: bool) -> Self {
        let tol = (3. * sigma_deg).clamp(4., 8.);
        Evidence { dir: unit(&dir), weight, tol: (if tol.is_finite() { tol } else { 8. }).to_radians(), wall }
    }
    pub(super) fn plane(normal: V3, weight: f64, sigma_deg: f64) -> Self {
        Self::new(normal, weight, sigma_deg, true)
    }
    pub(super) fn axis(axis: V3, weight: f64, sigma_deg: f64) -> Self {
        Self::new(axis, weight, sigma_deg, false)
    }

    /// Whether `dir` runs along `g`, and the kernel weight of that agreement.
    fn agree(&self, g: &V3) -> (bool, f64) {
        let c = dot(&self.dir, g).abs().min(1.);
        let along = c > std::f64::consts::FRAC_1_SQRT_2;
        if !along && !self.wall {
            return (false, 0.);
        }
        let dev = if along { c.acos() } else { c.asin() };
        (along, kernel(dev / self.tol))
    }
}

fn kernel(x: f64) -> f64 {
    (1. - x * x).max(0.)
}

pub(super) struct Joint {
    pub up: V3,
    pub confidence: f64,
    pub level: usize,
    pub walls: usize,
}

struct Prior {
    up: V3,
    /// Direction in which a downward camera pitch displaces true up from the prior.
    pitch: Option<V3>,
    sigma: f64,
    pitch_sigma: f64,
    reach: f64,
    rights: Vec<V3>,
}

impl Prior {
    fn new(up: &V3, s: &SceneFrame, views: &[View]) -> Self {
        let rights: Vec<V3> = views.iter().map(|v| row(&v.r_w2c, 0)).collect();
        let c = s.up_confidence.clamp(0., 1.);
        let mut prior = Prior {
            up: *up,
            pitch: None,
            sigma: (30. - 25. * c).to_radians(),
            pitch_sigma: 0.,
            reach: 50f64.to_radians(),
            rights,
        };
        if s.up_method == orient::UP_CAMERA {
            // Mean camera up trails true up by the pitch of a downward-looking camera.
            let fwd = views.iter().fold([0.; 3], |a, v| add(&a, &row(&v.r_w2c, 2), 1.));
            let back = add(&[0.; 3], &fwd, -1.);
            let across = add(&back, up, -dot(&back, up));
            if norm(&across) > 0.3 * views.len() as f64 && !views.is_empty() {
                prior.pitch = Some(unit(&across));
                prior.pitch_sigma = 50f64.to_radians();
                prior.reach = 85f64.to_radians();
            }
        }
        prior
    }

    /// Squared normalized distance from the prior, or None outside its reach.
    fn distance(&self, g: &V3) -> Option<f64> {
        let angle = dot(&self.up, g).clamp(-1., 1.).acos();
        if angle > self.reach {
            return None;
        }
        let Some(pitch) = &self.pitch else { return Some((angle / self.sigma).powi(2)) };
        let side = cross(&self.up, pitch);
        let z = dot(&self.up, g);
        let (a, b) = (dot(pitch, g).atan2(z), dot(&side, g).atan2(z));
        let width = if a > 0. { self.pitch_sigma } else { 0.6 * self.sigma };
        if a < -self.sigma || b.abs() > 1.5 * self.sigma {
            return None;
        }
        Some((a / width).powi(2) + (b / self.sigma).powi(2))
    }

    fn roll(&self, g: &V3) -> f64 {
        if self.rights.is_empty() {
            return 1.;
        }
        let tol = ROLL_DEG.to_radians();
        let sum: f64 = self.rights.iter().map(|r| kernel(dot(r, g).abs().min(1.).asin() / tol)).sum();
        // Soft, because handheld and banked cameras do roll.
        0.4 + 0.6 * sum / self.rights.len() as f64
    }
}

fn signed(v: V3, toward: &V3) -> V3 {
    if dot(&v, toward) < 0. {
        v.map(|x| -x)
    } else {
        v
    }
}

fn candidates(prior: &Prior, evidence: &[Evidence]) -> Vec<V3> {
    let mut out = vec![prior.up];
    let top = &evidence[..evidence.len().min(PAIRED)];
    for (i, e) in top.iter().enumerate() {
        out.push(signed(e.dir, &prior.up));
        if !e.wall {
            continue;
        }
        let within = add(&prior.up, &e.dir, -dot(&prior.up, &e.dir));
        if norm(&within) > 0.2 {
            out.push(unit(&within));
        }
        for f in &top[..i] {
            let axis = cross(&e.dir, &f.dir);
            if f.wall && norm(&axis) > 0.4 {
                out.push(signed(unit(&axis), &prior.up));
            }
        }
    }
    out
}

fn support(g: &V3, evidence: &[Evidence]) -> f64 {
    evidence.iter().map(|e| e.weight * e.agree(g).1).sum()
}

/// Gauss-Newton on the tangent plane. Returns the refined up and the weaker eigenvalue
/// of the structural information, in units of total weight.
fn refine(start: V3, prior: &Prior, evidence: &[Evidence]) -> (V3, f64) {
    let mut g = start;
    let mut weakest = 0.;
    for _ in 0..20 {
        let (e1, e2) = frame(&g);
        let (mut a, mut b, mut c) = (0., 0., 0.);
        let mut rhs = [0., 0.];
        let mut pull = |j: [f64; 2], r: f64, w: f64, structural: bool, info: &mut [f64; 3]| {
            let (aa, bb, cc) = (w * j[0] * j[0], w * j[0] * j[1], w * j[1] * j[1]);
            a += aa;
            b += bb;
            c += cc;
            rhs[0] -= w * j[0] * r;
            rhs[1] -= w * j[1] * r;
            if structural {
                info[0] += aa;
                info[1] += bb;
                info[2] += cc;
            }
        };
        let mut info = [0.; 3];
        let scale = 1. / 6f64.to_radians().powi(2);
        for e in evidence {
            let (along, k) = e.agree(&g);
            if k <= 0. {
                continue;
            }
            let (x, y) = (dot(&e.dir, &e1), dot(&e.dir, &e2));
            let w = e.weight * k * scale;
            if along {
                let s = dot(&e.dir, &g).signum();
                pull([1., 0.], -s * x, w, true, &mut info);
                pull([0., 1.], -s * y, w, true, &mut info);
            } else {
                pull([x, y], dot(&e.dir, &g), w, true, &mut info);
            }
        }
        // Cameras and the prior only settle directions that structure leaves free.
        let roll = 1. / ROLL_DEG.to_radians().powi(2);
        for r in &prior.rights {
            let res = dot(r, &g);
            let k = kernel(res.abs().min(1.).asin() * roll.sqrt());
            let w = 0.01 * k * roll / prior.rights.len() as f64;
            pull([dot(r, &e1), dot(r, &e2)], res, w, false, &mut info);
        }
        let hold = 1e-3 / prior.sigma.powi(2);
        pull([1., 0.], -dot(&prior.up, &e1), hold, false, &mut info);
        pull([0., 1.], -dot(&prior.up, &e2), hold, false, &mut info);
        let mid = 0.5 * (info[0] + info[2]);
        weakest = (mid - (0.5 * (info[0] - info[2])).hypot(info[1])) / scale;
        let Some(mut step) = solve_small(&[vec![a, b], vec![b, c]], &rhs) else { break };
        let len = step[0].hypot(step[1]);
        if len > 0.1 {
            step.iter_mut().for_each(|x| *x *= 0.1 / len);
        }
        g = unit(&add(&add(&g, &e1, step[0]), &e2, step[1]));
        if step[0].hypot(step[1]) < 1e-10 {
            break;
        }
    }
    (g, weakest.max(0.))
}

pub(super) fn solve(up: &V3, s: &SceneFrame, views: &[View], evidence: &[Evidence]) -> Option<Joint> {
    let total: f64 = evidence.iter().map(|e| e.weight).sum();
    if total <= 0. {
        return None;
    }
    let mut evidence: Vec<Evidence> =
        evidence.iter().map(|e| Evidence { weight: e.weight / total, ..*e }).collect();
    evidence.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    let prior = Prior::new(up, s, views);
    let score =
        |g: &V3| prior.distance(g).map_or(0., |d| support(g, &evidence) * (-0.5 * d).exp() * prior.roll(g));
    let best = candidates(&prior, &evidence)
        .into_iter()
        .map(|g| (score(&g), g))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|(sc, _)| *sc > 0.)?
        .1;
    let (g, weakest) = refine(best, &prior, &evidence);
    let (mut level, mut walls, mut explained) = (0, 0, 0.);
    for e in &evidence {
        let (along, k) = e.agree(&g);
        if k > 0. {
            explained += e.weight;
            if along {
                level += 1;
            } else {
                walls += 1;
            }
        }
    }
    if level + walls == 0 {
        return None;
    }
    // One wall family leaves a free tilt, which only the prior holds.
    let held = if weakest > 0.05 { 0.9 } else { 0.4 };
    Some(Joint { up: g, confidence: held * (explained / 0.5).min(1.), level, walls })
}
