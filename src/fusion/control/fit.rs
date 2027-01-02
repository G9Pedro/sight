//! Weighted least-squares similarity fit over the directions the evidence determines.
use super::evidence::Item;
use super::factor::Frame;
use super::math::*;
use super::score::{dot7, Score, Spread, White, Whitener};
use std::cmp::Ordering;

const MAX_ITERATIONS: usize = 100;
/// Directions this far below the strongest carry no information.
const NULL_RATIO: f64 = 1e-12;

#[derive(Clone, Copy)]
pub(super) struct Setup {
    pub frame: Frame,
    /// Hold directions the evidence leaves open instead of refusing.
    pub hold: bool,
}

/// Normal equations in perturbation units.
#[derive(Clone)]
pub(super) struct System {
    pub h: M7,
    pub g: Row,
    pub cost: f64,
}

impl System {
    pub fn new() -> Self {
        System { h: [0.; DOF * DOF], g: [0.; DOF], cost: 0. }
    }
    pub fn add(&mut self, w: &White, weight: f64) {
        for (a, b) in self.h.iter_mut().zip(&w.h) {
            *a += weight * b;
        }
        axpy(&mut self.g, &w.g, weight);
        self.cost += weight * w.chi2;
    }
}

/// Spectrum of the information with rotation and log scale expressed as meters at the extent.
pub(super) struct Spectrum {
    unit: Row,
    values: Vec<f64>,
    vectors: Vec<Vec<f64>>,
    open_below: f64,
}

impl Spectrum {
    pub fn new(h: &M7, extent: f64) -> Spectrum {
        let unit: Row = std::array::from_fn(|i| if i < 3 { 1. } else { 1. / extent });
        let a: M7 = std::array::from_fn(|k| h[k] * unit[k / DOF] * unit[k % DOF]);
        let (values, vectors) = eig(&a, DOF);
        let top = values[DOF - 1].max(0.);
        // A direction known no better than the size of the evidence itself is open.
        let open_below = (1. / (extent * extent)).max(NULL_RATIO * top);
        Spectrum { unit, values, vectors, open_below }
    }
    fn is_open(&self, i: usize) -> bool {
        self.values[i].partial_cmp(&self.open_below) != Some(Ordering::Greater)
    }
    pub fn rank(&self) -> usize {
        (0..DOF).filter(|&i| !self.is_open(i)).count()
    }
    /// Names of the parts of the transform left open. Judged per axis, since several open directions
    /// of equal weight have no particular basis.
    pub fn open(&self) -> Vec<&'static str> {
        const NAMES: [&str; DOF] =
            ["east-west position", "north-south position", "height", "tilt", "tilt", "heading", "scale"];
        let mut axes: Vec<usize> = (0..DOF).filter(|&k| self.leaves_open(k)).collect();
        if axes.is_empty() && self.rank() < DOF {
            axes.extend((0..DOF).max_by(|&a, &b| self.open_share(a).total_cmp(&self.open_share(b))));
        }
        let mut names = vec![];
        for k in axes {
            if !names.contains(&NAMES[k]) {
                names.push(NAMES[k]);
            }
        }
        names
    }
    fn open_share(&self, axis: usize) -> f64 {
        (0..DOF).filter(|&i| self.is_open(i)).map(|i| self.vectors[i][axis].powi(2)).sum()
    }
    /// Whether the given perturbation axis lies mostly in open directions.
    pub fn leaves_open(&self, axis: usize) -> bool {
        self.open_share(axis) > 0.5
    }
    /// Whether a whitened block constrains any open direction.
    pub fn touches_open(&self, w: &White) -> bool {
        (0..DOF).filter(|&i| self.is_open(i)).any(|i| {
            let d: Row = std::array::from_fn(|k| self.vectors[i][k] * self.unit[k]);
            let info: f64 = (0..DOF).map(|r| d[r] * dot7(&w.h[r * DOF..(r + 1) * DOF], &d)).sum();
            info > self.open_below
        })
    }
    /// The open directions, in perturbation units.
    pub fn open_directions(&self) -> Vec<Row> {
        (0..DOF)
            .filter(|&i| self.is_open(i))
            .map(|i| std::array::from_fn(|k| self.vectors[i][k] * self.unit[k]))
            .collect()
    }
    /// Inverse over the determined directions.
    pub fn covariance(&self) -> M7 {
        let mut c = [0.; DOF * DOF];
        for i in (0..DOF).filter(|&i| !self.is_open(i)) {
            let d: Row = std::array::from_fn(|k| self.vectors[i][k] * self.unit[k]);
            for a in 0..DOF {
                for b in 0..DOF {
                    c[a * DOF + b] += d[a] * d[b] / self.values[i];
                }
            }
        }
        c
    }
    /// Damped Gauss-Newton step. `floor` is the weakest direction allowed to move.
    fn step(&self, g: &Row, damping: f64, floor: f64) -> Row {
        let gs: Row = std::array::from_fn(|k| g[k] * self.unit[k]);
        let top = self.values[DOF - 1].max(1e-300);
        let mut step = [0.; DOF];
        for (v, e) in self.values.iter().zip(&self.vectors) {
            if *v <= floor.max(NULL_RATIO * top) {
                continue;
            }
            let k = -dot7(e, &gs) / (v * (1. + damping) + damping * 1e-9 * top);
            for i in 0..DOF {
                step[i] += k * e[i] * self.unit[i];
            }
        }
        step
    }
}

pub(super) struct Fit {
    pub setup: Setup,
    pub t: Similarity,
    /// Indices of the items fitted.
    pub used: Vec<usize>,
    pub blocks: Vec<White>,
    pub spectrum: Spectrum,
    pub cov: M7,
    pub spread: Spread,
    pub chi2: f64,
    pub dof: usize,
    pub converged: bool,
}

pub(super) fn evaluate(item: &Item, t: &Similarity, f: &Frame) -> Option<White> {
    White::of(&item.factor.evaluate(t, f)?).map(|(_, w)| w)
}

pub(super) fn system(items: &[Item], used: &[usize], t: &Similarity, f: &Frame) -> System {
    let mut s = System::new();
    for &i in used {
        if let Some(w) = evaluate(&items[i], t, f) {
            s.add(&w, 1.);
        }
    }
    s
}

/// How each item is weighted during a robust warm-up.
pub(super) type Weigh<'a> = &'a dyn Fn(&[White]) -> Vec<f64>;

/// Levenberg-Marquardt over the transform. Weights are frozen within each step, so the minimum is
/// that of the joint maximum-likelihood problem and scale cannot shrink to flatter the weights.
pub(super) fn descend(
    items: &[Item],
    used: &[usize],
    start: Similarity,
    setup: &Setup,
    weigh: Option<Weigh>,
    iterations: usize,
) -> Option<(Similarity, bool)> {
    let f = &setup.frame;
    let mut t = start;
    let mut damping = 1e-4;
    for _ in 0..iterations {
        let mut frozen: Vec<(usize, Whitener)> = Vec::with_capacity(used.len());
        let mut blocks = Vec::with_capacity(used.len());
        for &i in used {
            let (w, b) = White::of(&items[i].factor.evaluate(&t, f)?)?;
            frozen.push((i, w));
            blocks.push(b);
        }
        let weights = weigh.map_or_else(|| vec![1.; blocks.len()], |w| w(&blocks));
        let mut s = System::new();
        for (b, w) in blocks.iter().zip(&weights) {
            s.add(b, *w);
        }
        let spectrum = Spectrum::new(&s.h, f.extent);
        let floor = if setup.hold { spectrum.open_below } else { 0. };
        let cost_at = |c: &Similarity| -> Option<f64> {
            let mut total = 0.;
            for ((i, w), weight) in frozen.iter().zip(&weights) {
                let mut r = items[*i].factor.evaluate(c, f)?.r;
                w.apply(&mut r);
                total += weight * r.iter().map(|v| v * v).sum::<f64>();
            }
            total.is_finite().then_some(total)
        };
        let mut moved = false;
        while damping < 1e8 {
            let step = limit_step(spectrum.step(&s.g, damping, floor), f.extent);
            let next = t.perturbed(&f.pivot, &step);
            let size = step_size(&step, f.extent);
            match cost_at(&next) {
                Some(c) if c <= s.cost => {
                    let gain = s.cost - c;
                    t = next;
                    damping = (damping / 5.).max(1e-10);
                    if size < 1e-9 * f.extent || (gain <= 1e-12 * (1. + c) && size < 1e-5 * f.extent) {
                        return Some((t, true));
                    }
                    moved = true;
                    break;
                }
                _ if size < 1e-8 * f.extent => return Some((t, true)),
                _ => damping *= 8.,
            }
        }
        if !moved {
            return Some((t, true));
        }
    }
    Some((t, false))
}

fn step_size(d: &Row, extent: f64) -> f64 {
    (0..DOF).map(|i| d[i].abs() * if i < 3 { 1. } else { extent }).fold(0., f64::max)
}

fn limit_step(d: Row, extent: f64) -> Row {
    let turn = (d[3] * d[3] + d[4] * d[4] + d[5] * d[5]).sqrt().max(d[6].abs());
    let shift = step_size(&[d[0], d[1], d[2], 0., 0., 0., 0.], extent) / (20. * extent);
    let k = (turn / 0.5).max(shift).max(1.);
    d.map(|v| v / k)
}

impl Fit {
    pub fn run(items: &[Item], used: &[usize], start: Similarity, setup: &Setup) -> Result<Fit, String> {
        if used.is_empty() {
            return Err("no usable control".into());
        }
        let (t, converged) = descend(items, used, start, setup, None, MAX_ITERATIONS)
            .ok_or("control cannot be compared with the cameras from this alignment")?;
        let mut s = System::new();
        let mut blocks = Vec::with_capacity(used.len());
        let mut rows = 0;
        for &i in used {
            let b = evaluate(&items[i], &t, &setup.frame)
                .ok_or_else(|| format!("{} cannot be compared with the cameras", items[i].id))?;
            rows += b.r.len();
            s.add(&b, 1.);
            blocks.push(b);
        }
        let spectrum = Spectrum::new(&s.h, setup.frame.extent);
        if !setup.hold && spectrum.rank() < DOF {
            return Err(undetermined(&spectrum));
        }
        if setup.hold && spectrum.leaves_open(6) {
            return Err("scale bars do not determine scale".into());
        }
        let cov = spectrum.covariance();
        Ok(Fit {
            setup: *setup,
            t,
            used: used.to_vec(),
            blocks,
            dof: rows.saturating_sub(spectrum.rank()),
            spectrum,
            spread: Spread::new(&cov),
            cov,
            chi2: s.cost,
            converged,
        })
    }

    pub fn refit(&self, items: &[Item], used: &[usize]) -> Result<Fit, String> {
        Fit::run(items, used, self.t, &self.setup)
    }

    pub fn in_sample(&self, k: usize) -> Score {
        self.spread.in_sample(&self.blocks[k])
    }

    /// Score of an item outside this fit. `None` when it measures a direction the fit left open.
    pub fn predict(&self, item: &Item) -> Option<Score> {
        let w = evaluate(item, &self.t, &self.setup.frame)?;
        if self.setup.hold && self.spectrum.touches_open(&w) {
            return None;
        }
        Some(self.spread.predictive(&w))
    }

    /// Whitened block of an item, whether or not this fit used it.
    pub fn block(&self, item: &Item) -> Option<White> {
        evaluate(item, &self.t, &self.setup.frame)
    }

    /// Like `predict`, scoring an item on open directions against its own sigma alone.
    pub fn outside(&self, item: &Item) -> Option<Score> {
        let w = evaluate(item, &self.t, &self.setup.frame)?;
        Some(self.spread.predictive(&w))
    }
}

pub(super) fn undetermined(s: &Spectrum) -> String {
    let open = s.open();
    let hint =
        if open.contains(&"height") { "; add a control plane or a point with known height" } else { "" };
    format!("control does not determine {}{hint}", open.join(", "))
}
