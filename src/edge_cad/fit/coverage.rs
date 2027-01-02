//! Accuracy and sigma calibration on the pose fixtures of the edge-fitting study.
use super::models::{model_for, ModelOptions};
use super::synth::*;
use super::*;
use crate::geom::Rng;
use std::collections::HashMap;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Tank,
    Box,
}

impl Kind {
    pub fn truth(self) -> Vec<f64> {
        match self {
            Kind::Tank => vec![0.0, 0.0, 4.5, 14.0],
            Kind::Box => vec![0.0, 0.0, 18.0, 11.0, 8.0, 0.35],
        }
    }

    pub fn shape(self, p: &[f64]) -> Shape {
        match self {
            Kind::Tank => {
                Shape::Cylinder { from: [p[0], p[1], 0.0], to: [p[0], p[1], p[3]], radius: p[2], inner: None }
            }
            Kind::Box => Shape::Box {
                center: [p[0], p[1], p[4] / 2.0],
                size: [p[2], p[3], p[4]],
                quat: [0.0, 0.0, (p[5] / 2.0).sin(), (p[5] / 2.0).cos()],
            },
        }
    }

    pub fn extent(self) -> f64 {
        if self == Kind::Tank {
            10.0
        } else {
            13.0
        }
    }

    fn lever(self, i: usize) -> f64 {
        if i == 5 {
            9.0
        } else {
            1.0
        }
    }

    fn sizes(self) -> &'static [usize] {
        if self == Kind::Tank {
            &[2]
        } else {
            &[2, 3]
        }
    }

    fn height(self) -> usize {
        if self == Kind::Tank {
            3
        } else {
            4
        }
    }

    pub fn jitter(self, rng: &mut Rng) -> Vec<f64> {
        let t = self.truth();
        (0..t.len())
            .map(|i| match i {
                0 | 1 => rng.range(-2.0, 2.0),
                5 => rng.range(-0.7, 0.7),
                _ => t[i] * rng.range(0.97, 1.03),
            })
            .collect()
    }

    /// Every parameter 10 to 30 cm off.
    pub fn seed(self, truth: &[f64], rng: &mut Rng) -> Vec<f64> {
        truth
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let sign = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
                v + sign * rng.range(0.1, 0.3) / self.lever(i)
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
pub struct Case {
    pub name: &'static str,
    pub pose: f64,
    pub arc: f64,
    pub drift: bool,
    pub look: Look,
    pub encoding: Encoding,
}

const fn case(name: &'static str, pose: f64, arc: f64) -> Case {
    Case { name, pose, arc, drift: false, look: Look::Nominal, encoding: Encoding::Srgb }
}

pub const CASES: [Case; 8] = [
    case("pose-0.5", 0.5, 360.0),
    case("pose-1", 1.0, 360.0),
    case("pose-2", 2.0, 360.0),
    case("pose-8", 8.0, 360.0),
    case("arc-90", 1.0, 90.0),
    Case { drift: true, ..case("drift-60", 1.0, 60.0) },
    Case { look: Look::Harsh, ..case("harsh", 1.0, 360.0) },
    // The study's gamma fixture: sRGB values probed as if they were linear.
    Case { encoding: Encoding::Linear, ..case("gamma", 0.0, 360.0) },
];

pub fn find(name: &str) -> Case {
    *CASES.iter().find(|c| c.name == name).unwrap()
}

pub struct Trial {
    pub case: &'static str,
    pub kind: Kind,
    pub status: Status,
    pub reason: Option<String>,
    pub errors: Vec<f64>,
    pub z: Vec<f64>,
    pub ms: f64,
}

pub fn fit(kind: Kind, seed: &[f64], views: &[EdgeView], pose: f64) -> EdgeSolution {
    let model = model_for(&kind.shape(seed), &ModelOptions::default()).unwrap();
    solve(model.as_ref(), views, &EdgeOptions { pose_sigma_px: Some(pose), ..Default::default() }).unwrap()
}

pub fn run(cases: &[Case], kinds: &[Kind], trials: usize, nviews: usize) -> Vec<Trial> {
    let mut out = Vec::new();
    for (ki, &kind) in kinds.iter().enumerate() {
        for t in 0..trials {
            let seed = 1000 * ki as u64 + t as u64 + 1;
            let truth = kind.jitter(&mut Rng::new(seed));
            let target = [truth[0], truth[1], 5.0];
            let mut renders: HashMap<(u64, bool), Vec<Shot>> = HashMap::new();
            for (ci, c) in cases.iter().enumerate() {
                let harsh = c.look == Look::Harsh;
                let mut cap = Capture::new(target, kind.extent(), nviews, seed * 31 + c.arc as u64);
                cap.arc_deg = c.arc;
                if harsh {
                    (cap.blur, cap.sharpen) = (1.3, 0.5);
                }
                let shots = renders.entry((c.arc as u64, harsh)).or_insert_with(|| {
                    shots(&Scene::new(&[kind.shape(&truth)], c.look, cap.seed, target), &cap)
                });
                let mut rng = Rng::new(seed * 977 + ci as u64);
                let posed = perturb(&views(shots, &cap.lens, c.encoding), c.pose, c.drift, &mut rng);
                let start = kind.seed(&truth, &mut rng);
                let t0 = Instant::now();
                let s = fit(kind, &start, &posed, c.pose);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let n = s.values.len();
                let (mut errors, mut z) = (Vec::new(), Vec::new());
                if s.status != Status::Failed {
                    for (i, v) in truth.iter().enumerate() {
                        errors.push((s.values[i] - v) * kind.lever(i));
                        z.push((s.values[i] - v) / s.cov[i * n + i].sqrt());
                    }
                }
                out.push(Trial { case: c.name, kind, status: s.status, reason: s.reason, errors, z, ms });
            }
        }
    }
    out
}

pub fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

pub fn zs(trials: &[&Trial]) -> Vec<f64> {
    trials.iter().flat_map(|t| t.z.iter().copied()).collect()
}

pub fn coverage(z: &[f64]) -> f64 {
    z.iter().filter(|v| v.abs() < 2.0).count() as f64 / z.len() as f64
}

pub fn size_rms(trials: &[&Trial]) -> f64 {
    let e: Vec<f64> = trials
        .iter()
        .filter(|t| !t.errors.is_empty())
        .flat_map(|t| t.kind.sizes().iter().map(|&i| t.errors[i]))
        .collect();
    rms(&e)
}

pub fn table(trials: &[Trial]) -> String {
    let mut s =
        String::from("case      shape     pos    size  height    bias   rmsZ    2σ  fail  weak     ms\n");
    let tail = |g: &[&Trial]| {
        let z = zs(g);
        let count = |st| g.iter().filter(|t| t.status == st).count();
        let mut ms: Vec<f64> = g.iter().map(|t| t.ms).collect();
        format!(
            "{:6.2} {:4.0}% {:5} {:5} {:6.0}",
            rms(&z),
            100.0 * coverage(&z),
            count(Status::Failed),
            count(Status::Weak),
            super::math::median(&mut ms)
        )
    };
    let mut notes = Vec::new();
    for c in CASES {
        for kind in [Kind::Tank, Kind::Box] {
            let g: Vec<&Trial> = trials.iter().filter(|t| t.case == c.name && t.kind == kind).collect();
            if g.is_empty() {
                continue;
            }
            let pick = |idx: &[usize]| -> Vec<f64> {
                g.iter()
                    .filter(|t| !t.errors.is_empty())
                    .flat_map(|t| idx.iter().map(|&i| 1000.0 * t.errors[i]))
                    .collect()
            };
            let size = pick(kind.sizes());
            s += &format!(
                "{:9} {:5} {:7.1} {:7.1} {:7.1} {:7.1} {}\n",
                c.name,
                format!("{kind:?}").to_lowercase(),
                rms(&pick(&[0, 1])),
                rms(&size),
                rms(&pick(&[kind.height()])),
                size.iter().sum::<f64>() / size.len() as f64,
                tail(&g)
            );
            for t in &g {
                if let Some(r) = &t.reason {
                    notes.push(format!("  {} {kind:?} {:?}: {r}", c.name, t.status));
                }
            }
        }
    }
    s += &format!("{:48}{}\n", "pooled", tail(&trials.iter().collect::<Vec<_>>()));
    notes.dedup();
    s + &notes.join("\n")
}

/// Full run: `cargo test --release --lib full_coverage -- --ignored --nocapture`.
#[test]
#[ignore]
fn full_coverage() {
    let trials = std::env::var("EDGEFIT_TRIALS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    let cases: Vec<Case> = match std::env::var("EDGEFIT_CASES") {
        Ok(list) => list.split(',').map(find).collect(),
        Err(_) => CASES.to_vec(),
    };
    println!("{}", table(&run(&cases, &[Kind::Tank, Kind::Box], trials, 16)));
}
