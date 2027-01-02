//! Family-wise false alarms of the outlier tests on clean synthetic orbits.
use sight::geom::{dist2, Camera, Rng, V2, V3};
use sight::json::{json, IndexMap};
use sight::linalg::{SchurCov, SchurSystem, SparseRow};
use sight::priors::Priors;
use sight::problem::{Class, Compiled, Problem, Start};
use sight::scene::*;
use sight::solve::statistics::{analyze, ResidualStatistics};
use sight::solve::{lm_sparse, tails::scalar_gate};

const SIZE: [f64; 2] = [3840.0, 2160.0];
const VIEWS: usize = 6;
const NOISE_PX: f64 = 0.7;

struct Orbit {
    c: Compiled,
    prob: Problem,
    clean: Vec<V2>,
}

/// Six 4K cameras around a 60 x 40 x 20 m box, as in the solver study.
fn orbit(ties: usize) -> Orbit {
    let f = SIZE[0] / 2.0 / 30f64.to_radians().tan();
    let cams: Vec<Camera> = (0..VIEWS)
        .map(|i| {
            let az = 0.3 + i as f64 * std::f64::consts::TAU / VIEWS as f64;
            let el = (25.0 + 5.0 * ((i * 7) % 5) as f64).to_radians();
            let eye = [130.0 * el.cos() * az.cos(), 130.0 * el.cos() * az.sin(), 10.0 + 130.0 * el.sin()];
            Camera::look_at(eye, [0.0, 0.0, 10.0], f, SIZE[0] / 2.0, SIZE[1] / 2.0)
        })
        .collect();
    let mut sc =
        Scene { version: Some(1), click_px: Some(NOISE_PX), snap: Some(false), ..Default::default() };
    let mut sizes = IndexMap::new();
    for i in 0..VIEWS {
        let spec = ViewSpec {
            size: Some(SIZE),
            fov_deg: Some(60.0),
            fov_sigma_deg: Some(3.0),
            ..Default::default()
        };
        sc.views.insert(format!("v{i}"), spec);
        sizes.insert(format!("v{i}"), SIZE);
    }
    let mut pts: Vec<(String, V3)> = vec![];
    let (mut floor, mut roof) = (vec![], vec![]);
    for (i, (x, y)) in [(-30.0, -20.0), (30.0, -20.0), (30.0, 20.0), (-30.0, 20.0)].into_iter().enumerate() {
        pts.push((format!("g{i}"), [x, y, 0.0]));
        pts.push((format!("t{i}"), [x, y, 20.0]));
        floor.push(format!("g{i}"));
        roof.push(format!("t{i}"));
        sc.vertical.push(VerticalSpec::Pair([format!("g{i}"), format!("t{i}")]));
    }
    sc.level.insert("floor".into(), LevelSpec::List(floor));
    sc.level.insert("roof".into(), LevelSpec::List(roof));
    sc.datum = Some("floor".into());
    let mut g = Rng::new(12345);
    for k in 0..ties {
        pts.push((format!("p{k}"), [g.range(-30.0, 30.0), g.range(-20.0, 20.0), g.range(0.0, 25.0)]));
    }
    for (name, p) in &pts {
        let picks = cams.iter().enumerate().map(|(i, cam)| (format!("v{i}"), json!(cam.project(p).0)));
        sc.points.insert(name.clone(), picks.collect());
    }
    for (a, b, l) in [("g0", "g1", 60.0), ("g1", "g2", 40.0)] {
        sc.bars.push(BarSpec {
            name: None,
            a: a.into(),
            b: b.into(),
            length: json!(l),
            sigma: Some(0.0005 * l),
        });
    }
    let start = Start {
        wps: vec![],
        x: pts.iter().map(|p| p.1).collect(),
        radii: vec![],
        orphans: Default::default(),
        loose: Default::default(),
        notes: vec![],
        ranges: None,
        cams: Some(cams),
    };
    let c = Compiled::new(&sc, &sizes, &Priors::load(&[]).unwrap()).unwrap();
    let prob = Problem::build(&c, &start, None);
    let clean = c.obs.iter().map(|o| o.q).collect();
    Orbit { c, prob, clean }
}

struct Trial {
    stats: ResidualStatistics,
    rows: Vec<SparseRow>,
    old_alarm: bool,
}

impl Orbit {
    /// Draw fresh noise and refit from truth with the solver's Huber schedule.
    fn trial(&mut self, seed: u64, blunder: Option<(usize, f64)>) -> Trial {
        let mut rng = Rng::new(seed);
        for (o, q) in self.c.obs.iter_mut().zip(&self.clean) {
            o.q = [q[0] + NOISE_PX * rng.gauss(), q[1] + NOISE_PX * rng.gauss()];
        }
        if let Some((i, px)) = blunder {
            self.c.obs[i].q[0] += px;
        }
        for b in &mut self.c.bars {
            b.l = if b.l > 50.0 { 60.0 } else { 40.0 } + b.sigma * rng.gauss();
        }
        self.prob.weights.clear();
        let (mut p, _) = lm_sparse(&self.c, &self.prob, &self.prob.start, 12);
        for _ in 0..3 {
            let mut plain = self.prob.clone();
            plain.weights.clear();
            let r = plain.residuals(&self.c, &p, None);
            let mut w = vec![1.0; r.len()];
            for i in 0..self.c.obs.len() {
                let e = r[2 * i].hypot(r[2 * i + 1]);
                if e > 2.8 {
                    w[2 * i] = (2.8 / e).sqrt();
                    w[2 * i + 1] = w[2 * i];
                }
            }
            if w.iter().all(|&x| x == 1.0) {
                break;
            }
            self.prob.weights = w;
            p = lm_sparse(&self.c, &self.prob, &p, 8).0;
        }
        let (mut rows, labels, n) = self.prob.linearize_sparse(&self.c, &p, true);
        let cov = SchurCov::build(&SchurSystem::assemble(self.prob.partition.clone(), &rows), false).unwrap();
        rows.truncate(n);
        let dof = (n + labels.len() - n - self.prob.p) as f64;
        let vf = (rows.iter().map(|r| (r.res * r.weight).powi(2)).sum::<f64>() / dof).max(1.0);
        let cams: Vec<Camera> = (0..VIEWS).map(|v| self.prob.cam(&self.c, &p, v)).collect();
        let miss = |i: usize| {
            let o = &self.c.obs[i];
            dist2(&cams[o.v].project(&self.prob.at(&p, o.r)).0, &o.q)
        };
        let old_alarm = (0..self.c.obs.len()).any(|i| {
            rows[2 * i].res.hypot(rows[2 * i + 1].res) > (3.0 * vf.sqrt()).max(3.5) && miss(i) > 3.0
        });
        let stats = analyze(&cov, &rows, &labels[..n], self.c.obs.len(), vf, &miss);
        Trial { stats, rows, old_alarm }
    }
}

fn trials(default: u64) -> u64 {
    std::env::var("SIGHT_ALARM_TRIALS").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn false_alarms(ties: usize, count: u64) -> f64 {
    let mut scene = orbit(ties);
    let (mut new, mut old, mut proof, mut old_proof) = (0, 0, 0, 0);
    for seed in 1..=count {
        let t = scene.trial(1000 + seed, None);
        let worst = t.rows.iter().map(|r| r.res.abs()).fold(0.0, f64::max);
        new += usize::from(!t.stats.outliers.is_empty());
        old += usize::from(t.old_alarm);
        proof += usize::from(worst > scalar_gate(t.rows.len(), 4.0));
        old_proof += usize::from(worst > 4.0);
        let click = t.stats.components.iter().find(|c| c.class == Class::Click).unwrap();
        assert!((0.8..1.2).contains(&click.factor()), "click variance factor {}", click.factor());
    }
    println!(
        "{ties} ties, {count} trials: pick alarms {old} -> {new}, proof refusals {old_proof} -> {proof}"
    );
    new.max(proof) as f64 / count as f64
}

#[test]
fn clean_ties_rarely_alarm() {
    assert!(false_alarms(400, trials(40)) < 0.05);
}

#[test]
fn clean_ties_rarely_alarm_at_scale() {
    assert!(false_alarms(6400, trials(4)) < 0.05);
}

#[test]
fn a_real_blunder_is_still_found() {
    let mut scene = orbit(400);
    let target = 8 * VIEWS + 100;
    let t = scene.trial(7, Some((target, 8.0)));
    assert!(t.stats.outliers.iter().any(|o| o.obs == target), "{:?}", t.stats.outliers);
}
