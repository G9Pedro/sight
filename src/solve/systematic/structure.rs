//! Score tests for smooth image-space patterns left out of the camera model.
//!
//! For a candidate displacement `b` of the picks, the fit moves by
//! `C J^T b` and only `(I - J C J^T) b` stays in the residuals. Regressing
//! the residuals on that visible part recovers the full amplitude, and the
//! same response carries it back into every parameter.

use super::stats::{axpy, chi2_limit, dot, inverse, posterior, solve};
use super::{accumulate, project, Linear, Pattern};
use crate::geom::V2;
use crate::linalg::{mat_sym_eig, Mat};
use crate::scheduler::prelude::*;

/// Family-wise false alarm rate for the secondary patterns and for warnings.
const FALSE_ALARM: f64 = 0.01;
/// Largest plausible prior spread of an undeclared pattern, as a fraction
/// of the half diagonal. Bounds what a barely observable pattern can claim.
const PRIOR_LIMIT: f64 = 0.1;
/// A pattern with less of its energy left in the residuals is unobservable.
const MIN_VISIBLE: f64 = 1e-5;
/// Share of a column's information that accepted patterns must leave open.
const MIN_FRESH: f64 = 1e-3;
const MIN_GROUP_SAMPLES: usize = 12;
/// Leading directions of the posterior spread carried into the parameters.
const MAX_SPREAD_MODES: usize = 6;

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Radial,
    Radial2,
    DecentreX,
    DecentreY,
    Aspect,
    Shear,
}

use Shape::{Aspect, DecentreX, DecentreY, Radial, Radial2, Shear};

impl Shape {
    /// Displacement at `at`, both in half diagonals. `Radial` follows the
    /// sign of the survey lens coefficient k1.
    fn at(self, [x, y]: V2) -> V2 {
        let r2 = x * x + y * y;
        match self {
            Shape::Radial => [-x * r2, -y * r2],
            Shape::Radial2 => [-x * r2 * r2, -y * r2 * r2],
            Shape::DecentreX => [(r2 + 2.0 * x * x) / 3.0, 2.0 * x * y / 3.0],
            Shape::DecentreY => [2.0 * x * y / 3.0, (r2 + 2.0 * y * y) / 3.0],
            Shape::Aspect => [x, -y],
            Shape::Shear => [y, x],
        }
    }
}

struct Family {
    name: &'static str,
    group: usize,
    columns: Vec<usize>,
    primary: bool,
}

struct Column {
    /// Parameter shift per unit coefficient.
    response: Vec<f64>,
    /// Part of the pattern left in the residuals.
    visible: Vec<f64>,
}

struct Group {
    views: Vec<usize>,
    declared: bool,
}

#[derive(Default)]
pub(super) struct Found {
    pub patterns: Vec<Pattern>,
    pub modes: Vec<Vec<f64>>,
    pub explained: Vec<f64>,
}

/// Views that plausibly share optics: same frame size and source video,
/// joined further by declared shared lenses.
fn groups(lin: &Linear, order: &[usize]) -> Vec<Group> {
    let c = &lin.fit.c;
    let mut root: Vec<usize> = (0..c.nv()).collect();
    fn find(root: &mut [usize], mut v: usize) -> usize {
        while root[v] != v {
            root[v] = root[root[v]];
            v = root[v];
        }
        v
    }
    let join = |root: &mut Vec<usize>, a: usize, b: usize| {
        let (a, b) = (find(root, a), find(root, b));
        root[a.max(b)] = a.min(b);
    };
    for v in 0..c.nv() {
        if let Some(u) = (0..v).find(|&u| c.sizes[u] == c.sizes[v] && c.specs[u].video == c.specs[v].video) {
            join(&mut root, u, v);
        }
    }
    for &(v, u, _) in &c.same_lens {
        join(&mut root, u, v);
    }
    let mut slot = vec![usize::MAX; c.nv()];
    let mut out: Vec<Group> = vec![];
    for &v in order {
        let r = find(&mut root, v);
        if slot[r] == usize::MAX {
            slot[r] = out.len();
            out.push(Group { views: vec![], declared: true });
        }
        let g = &mut out[slot[r]];
        g.views.push(v);
        g.declared &= c.specs[v].k1.is_some();
    }
    out
}

struct Spec {
    shape: Shape,
    /// Weight of the pattern in each view.
    gain: Vec<f64>,
}

fn candidates(lin: &Linear, groups: &mut Vec<Group>) -> (Vec<Spec>, Vec<Family>) {
    let nv = lin.fit.c.nv();
    let mut count = vec![0usize; nv];
    for s in &lin.samples {
        count[s.view] += 1;
    }
    groups.retain(|g| g.views.iter().map(|&v| count[v]).sum::<usize>() >= MIN_GROUP_SAMPLES);
    let (mut specs, mut families) = (vec![], vec![]);
    // Several clips from one camera share their distortion, which no single
    // group may show clearly.
    let separate = groups.len();
    if groups.iter().filter(|g| !g.declared).count() > 1 {
        let views: Vec<usize> =
            groups.iter().filter(|g| !g.declared).flat_map(|g| g.views.iter().copied()).collect();
        let mut gain = vec![0.0; nv];
        views.iter().for_each(|&v| gain[v] = 1.0);
        specs.push(Spec { shape: Radial, gain });
        families.push(Family {
            name: "shared radial distortion",
            group: separate,
            columns: vec![0],
            primary: true,
        });
        groups.push(Group { views, declared: false });
    }
    for (gi, g) in groups[..separate].iter().enumerate() {
        let mut flat = vec![0.0; nv];
        let mut ramp = vec![0.0; nv];
        let last = (g.views.len() - 1).max(1) as f64;
        for (i, &v) in g.views.iter().enumerate() {
            flat[v] = 1.0;
            ramp[v] = 2.0 * i as f64 / last - 1.0;
        }
        let mut add = |name, shapes: &[Shape], gain: &[f64], primary| {
            let first = specs.len();
            specs.extend(shapes.iter().map(|&shape| Spec { shape, gain: gain.to_vec() }));
            families.push(Family { name, group: gi, columns: (first..specs.len()).collect(), primary });
        };
        add("radial distortion", &[Radial], &flat, !g.declared);
        add("higher-order radial distortion", &[Radial2], &flat, false);
        add("decentring distortion", &[DecentreX, DecentreY], &flat, false);
        add("aspect or skew", &[Aspect, Shear], &flat, false);
        if g.views.len() >= 3 {
            add("drifting radial distortion", &[Radial], &ramp, false);
            add("drifting aspect or skew", &[Aspect, Shear], &ramp, false);
        }
    }
    (specs, families)
}

fn column(lin: &Linear, spec: &Spec) -> Option<Column> {
    let mut b = vec![0.0; lin.rows.len()];
    let mut pull = vec![0.0; lin.fit.p.len()];
    for s in &lin.samples {
        let gain = spec.gain[s.view];
        if gain == 0.0 {
            continue;
        }
        let d = s.whiten(spec.shape.at(s.at));
        for (k, dk) in d.into_iter().enumerate() {
            let row = &lin.rows[s.row + k];
            b[s.row + k] = gain * dk * row.weight;
            accumulate(row, b[s.row + k], &mut pull);
        }
    }
    let energy = dot(&b, &b);
    if energy <= 0.0 || !energy.is_finite() {
        return None;
    }
    let response = lin.cov().mul_vec(&pull);
    let visible: Vec<f64> = lin.rows.iter().zip(&b).map(|(row, bi)| bi - project(row, &response)).collect();
    let left = dot(&visible, &visible);
    (left.is_finite() && left > MIN_VISIBLE * energy).then_some(Column { response, visible })
}

struct Model {
    columns: Vec<Column>,
    info: Mat,
    score: Vec<f64>,
}

impl Model {
    fn new(columns: Vec<Column>, residual: &[f64]) -> Model {
        let n = columns.len();
        let mut info = Mat::zeros(n);
        for i in 0..n {
            for j in i..n {
                let v = dot(&columns[i].visible, &columns[j].visible);
                info.set(i, j, v);
                info.set(j, i, v);
            }
        }
        // Residuals are prediction minus pick, so a displaced pick lowers them.
        let score = columns.iter().map(|c| -dot(&c.visible, residual)).collect();
        Model { columns, info, score }
    }

    fn subset(&self, set: &[usize], noise: f64) -> (Mat, Vec<f64>) {
        let mut m = Mat::zeros(set.len());
        for (i, &a) in set.iter().enumerate() {
            for (j, &b) in set.iter().enumerate() {
                m.set(i, j, self.info.at(a, b) / noise);
            }
        }
        (m, set.iter().map(|&a| self.score[a] / noise).collect())
    }

    /// Parameter shift for coefficients of the columns in `set`.
    fn response(&self, set: &[usize], x: &[f64], p: usize) -> Vec<f64> {
        let mut out = vec![0.0; p];
        for (&c, &v) in set.iter().zip(x) {
            axpy(v, &self.columns[c].response, &mut out);
        }
        out
    }
}

/// Prior variance of a family's coefficients: the excess of the squared
/// estimate over what noise explains, bounded by `PRIOR_LIMIT`.
fn prior_variance(x: &[f64], stat: f64, dof: usize) -> f64 {
    let excess = (1.0 - dof as f64 / stat).max(0.0);
    (excess * dot(x, x) / x.len() as f64).min(PRIOR_LIMIT * PRIOR_LIMIT)
}

struct Chosen {
    family: usize,
    stat: f64,
    dof: usize,
    significant: bool,
    /// Coefficients when the family entered, before later ones share them.
    entered: Vec<f64>,
}

struct Trial {
    stat: f64,
    dof: usize,
    x: Vec<f64>,
}

/// Patterns accepted so far, with the inverse information among them.
struct Selection {
    chosen: Vec<Chosen>,
    set: Vec<usize>,
    inverse: Mat,
    x: Vec<f64>,
    noise: f64,
}

impl Selection {
    /// Gain from adding `f`, scored on what the accepted patterns leave.
    fn trial(&self, model: &Model, f: &Family) -> Option<Trial> {
        let (mut info, mut score) = model.subset(&f.columns, self.noise);
        let cross: Vec<Vec<f64>> = f
            .columns
            .iter()
            .map(|&c| self.set.iter().map(|&a| model.info.at(c, a) / self.noise).collect())
            .collect();
        for (i, ci) in cross.iter().enumerate() {
            let solved = self.inverse.mul_vec(ci);
            score[i] -= dot(ci, &self.x);
            for (j, cj) in cross.iter().enumerate() {
                info.add(i, j, -dot(&solved, cj));
            }
        }
        // A column the accepted patterns already explain adds nothing.
        let fresh = (0..info.n)
            .all(|i| info.at(i, i) * self.noise > MIN_FRESH * model.info.at(f.columns[i], f.columns[i]));
        if !fresh {
            return None;
        }
        let solved = solve(&info, &score)?;
        (solved.rank > 0).then_some(Trial { stat: solved.gain.max(0.0), dof: solved.rank, x: solved.x })
    }

    fn accept(&mut self, model: &Model, families: &[Family], family: usize, t: Trial, significant: bool) {
        self.set.extend(&families[family].columns);
        self.chosen.push(Chosen { family, stat: t.stat, dof: t.dof, significant, entered: t.x });
        let (info, score) = model.subset(&self.set, self.noise);
        self.inverse = inverse(&info).0;
        self.x = self.inverse.mul_vec(&score);
    }
}

/// Undeclared radial distortion enters whenever it exceeds noise. Every
/// other pattern must pass a family-wise test, strongest first.
fn select(model: &Model, families: &[Family], noise: f64) -> Selection {
    let tail = FALSE_ALARM / families.len() as f64;
    let margin = |t: &Trial| t.stat / chi2_limit(t.dof as f64, tail);
    let mut sel = Selection { chosen: vec![], set: vec![], inverse: Mat::zeros(0), x: vec![], noise };
    for (i, f) in families.iter().enumerate().filter(|(_, f)| f.primary) {
        if let Some(t) = sel.trial(model, f) {
            if t.stat > t.dof as f64 {
                let significant = margin(&t) > 1.0;
                sel.accept(model, families, i, t, significant);
            }
        }
    }
    let mut open: Vec<usize> = (0..families.len()).filter(|&i| !families[i].primary).collect();
    while let Some((i, t)) = open
        .iter()
        .filter_map(|&i| Some((i, sel.trial(model, &families[i])?)))
        .filter(|(_, t)| margin(t) > 1.0)
        .max_by(|a, b| margin(&a.1).total_cmp(&margin(&b.1)))
    {
        open.retain(|&j| j != i);
        sel.accept(model, families, i, t, true);
    }
    sel
}

/// Columns of the candidate patterns, with families reindexed onto them.
fn build(lin: &Linear, specs: &[Spec], families: &mut Vec<Family>) -> Vec<Column> {
    let built: Vec<Option<Column>> = specs.par_iter().map(|s| column(lin, s)).collect();
    let mut index = vec![None; built.len()];
    let mut columns = vec![];
    for (i, c) in built.into_iter().enumerate() {
        if let Some(c) = c {
            index[i] = Some(columns.len());
            columns.push(c);
        }
    }
    for f in families.iter_mut() {
        f.columns = f.columns.iter().filter_map(|&i| index[i]).collect();
    }
    families.retain(|f| !f.columns.is_empty());
    columns
}

pub(super) fn detect(lin: &Linear, order: &[usize]) -> Found {
    let mut groups = groups(lin, order);
    let (specs, mut families) = candidates(lin, &mut groups);
    let columns = build(lin, &specs, &mut families);
    if families.is_empty() {
        return Found::default();
    }
    let model = Model::new(columns, &lin.residual);
    let sel = select(&model, &families, lin.noise);
    if sel.set.is_empty() {
        return Found::default();
    }
    // One joint posterior keeps correlated patterns from cancelling apart.
    let prior: Vec<f64> = sel
        .chosen
        .iter()
        .flat_map(|c| vec![prior_variance(&c.entered, c.stat, c.dof); c.entered.len()])
        .collect();
    if prior.iter().any(|t| *t <= 0.0 || !t.is_finite()) {
        return Found::default();
    }
    let (info, score) = model.subset(&sel.set, lin.noise);
    let Some((mean, cov)) = posterior(&info, &score, &prior) else { return Found::default() };

    // Second moment of the coefficients: mean outer mean plus covariance.
    let p = lin.fit.p.len();
    let mut modes = vec![model.response(&sel.set, &mean, p)];
    let (values, vectors) = mat_sym_eig(&cov);
    for (value, u) in values.iter().zip(&vectors).rev().take(MAX_SPREAD_MODES) {
        if *value > 0.0 {
            let x: Vec<f64> = u.iter().map(|v| v * value.sqrt()).collect();
            modes.push(model.response(&sel.set, &x, p));
        }
    }
    let mut explained = vec![0.0; lin.rows.len()];
    for (&c, &v) in sel.set.iter().zip(&mean) {
        axpy(-v, &model.columns[c].visible, &mut explained);
    }
    let patterns = sel
        .chosen
        .iter()
        .map(|c| {
            let f = &families[c.family];
            let g = &groups[f.group];
            Pattern {
                name: f.name,
                view: lin.fit.c.views[g.views[0]].clone(),
                views: g.views.len(),
                chi2: c.stat,
                dof: c.dof,
                corner: dot(&c.entered, &c.entered).sqrt(),
                significant: c.significant,
            }
        })
        .collect();
    Found { patterns, modes, explained }
}
