//! Which landmarks the fit's own constraints already tie together.
use super::subject::{Axes, Shape, Subject};
use crate::geom::sub;
use crate::problem::Compiled;
use crate::scene::Scene;
use crate::solve::Fit;

/// Disjoint sets.
pub(super) struct Sets(Vec<usize>);

impl Sets {
    pub fn new(n: usize) -> Self {
        Self((0..n).collect())
    }
    pub fn root(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }
    pub fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a.max(b)] = a.min(b);
    }
    pub fn join_all(&mut self, members: &[usize]) {
        for w in members.windows(2) {
            self.join(w[0], w[1]);
        }
    }
    pub fn same(&mut self, a: usize, b: usize) -> bool {
        self.root(a) == self.root(b)
    }
}

pub(super) struct Ties {
    /// Joined by stated lengths.
    length: Sets,
    /// Joined in plan, through stated lengths or plumb lines.
    plan: Sets,
    /// Joined in height, through stated lengths or levels.
    height: Sets,
    world: usize,
}

impl Ties {
    pub fn of(scene: &Scene, c: &Compiled) -> Self {
        let world = c.n();
        let mut t = Self {
            length: Sets::new(world + 1),
            plan: Sets::new(world + 1),
            height: Sets::new(world + 1),
            world,
        };
        for b in &c.bars {
            t.fix(&[b.a, b.b]);
        }
        for r in &c.rects {
            t.fix(&r.pts);
        }
        for bay in c.bays.iter().filter(|b| b.pitch.is_some()) {
            t.fix(&bay.refs);
        }
        for &(a, b, _) in &c.verticals {
            t.plan.join_all(&[a, b]);
        }
        // Read controls from the scene: one the fit rejected was still offered to it.
        for k in &scene.control {
            let Some(&r) = c.ref_index.get(&k.point) else { continue };
            if k.xy.is_some() || k.lng_lat.is_some() {
                t.plan.join_all(&[world, r]);
            }
            if k.z.is_some() {
                t.height.join_all(&[world, r]);
            }
        }
        let datum = if c.abs_z { world } else { c.datum_ref };
        for l in &c.levels {
            t.height.join_all(&l.refs);
            if l.z.is_some() {
                t.height.join_all(&[datum, l.refs[0]]);
            }
        }
        t.spread_equal(c);
        t
    }

    fn fix(&mut self, members: &[usize]) {
        for sets in [&mut self.length, &mut self.plan, &mut self.height] {
            sets.join_all(members);
        }
    }

    /// An edge held equal to a fixed edge is fixed too.
    fn spread_equal(&mut self, c: &Compiled) {
        let mut changed = true;
        while changed {
            changed = false;
            for pair in &c.equal {
                for (from, to) in [(pair.a, pair.b), (pair.b, pair.a)] {
                    if self.fixed(from) && !self.fixed(to) {
                        self.fix(&to);
                        changed = true;
                    }
                }
            }
        }
    }

    fn fixed(&mut self, [a, b]: [usize; 2]) -> bool {
        self.length.same(a, b) || (self.plan.same(a, b) && self.height.same(a, b))
    }

    fn tied(&mut self, a: usize, b: usize, axes: Axes, d: [f64; 3]) -> bool {
        let (plan, height) = (self.plan.same(a, b), self.height.same(a, b));
        match axes {
            Axes::Plan => plan,
            Axes::Vertical => height,
            Axes::All => {
                let flat = d[0] * d[0] + d[1] * d[1];
                let up = d[2] * d[2];
                let held = if plan { flat } else { 0.0 } + if height { up } else { 0.0 };
                self.length.same(a, b) || (plan && height) || ((plan || height) && held >= 0.5 * (flat + up))
            }
        }
    }

    /// Whether the fit was given this quantity, directly or through a chain.
    pub fn leaks(&mut self, fit: &Fit, s: &Subject) -> bool {
        let c = &fit.c;
        match s.shape {
            Shape::Span { a, b, axes } => self.tied(a, b, axes, sub(&fit.at(b), &fit.at(a))),
            Shape::Place { a, axes } => {
                let origin = if c.abs_z || axes == Axes::Plan { self.world } else { c.datum_ref };
                self.tied(a, origin, axes, [0.0; 3])
            }
            Shape::Circle(i) => c.circles[i].diameter.is_some(),
            Shape::Cylinder(i) => c.cylinders[i].diameter.is_some(),
        }
    }
}

/// Landmarks whose spacing the fit couples without stating it.
pub(super) fn couplings(c: &Compiled) -> Sets {
    let mut sets = Sets::new(c.n());
    for bay in &c.bays {
        sets.join_all(&bay.refs);
    }
    for pair in &c.equal {
        sets.join_all(&[pair.a[0], pair.a[1], pair.b[0], pair.b[1]]);
    }
    sets
}
