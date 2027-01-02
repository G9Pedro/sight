//! A sparse factor graph over camera poses, lenses, points and any other parameters.
//!
//! Sightings of points are the bulk of the evidence and take a fast path with analytic derivatives.
//! Everything else is a [`Factor`] with its own sigma, source and group. Points that no factor ties
//! to another point are eliminated; the rest is solved by sparse direct factorization.
mod assemble;
mod covariance;
mod factor;
mod gauge;
mod layout;
mod lens;
mod linearize;
mod measures;
mod optimize;
mod place;
mod small;
mod spread;
mod state;
#[cfg(test)]
mod tests;

pub use covariance::{Covariance, Gradient};
pub use factor::{Class, Factor, Loss, Measure, Measured, Node, Role, Seen, Track};
pub use gauge::{Gauge, MODES};
pub use lens::{parse_terms, terms_name, LensGroup, LensTerm, LENS_TERMS};
pub use measures::*;
pub use optimize::{Outcome, Settings};
pub use state::{GroupedLens, Pose, State, Var};

use crate::error::{Error, Result};

#[derive(Clone, Default)]
pub struct Graph {
    pub state: State,
    pub classes: Vec<Class>,
    pub factors: Vec<Factor>,
    pub gauge: Option<Gauge>,
    tracks: Vec<Track>,
    seen: Vec<Seen>,
}

impl Graph {
    pub fn new(state: State) -> Graph {
        Graph { state, ..Graph::default() }
    }

    pub fn add_class(&mut self, class: Class) -> usize {
        self.classes.push(class);
        self.classes.len() - 1
    }

    pub fn add_track(&mut self, point: usize, class: usize, seen: &[Seen]) {
        let start = self.seen.len();
        self.seen.extend_from_slice(seen);
        self.tracks.push(Track { point, class, start, end: self.seen.len() });
    }

    pub fn add_factor(&mut self, f: Factor) -> usize {
        self.factors.push(f);
        self.factors.len() - 1
    }

    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    pub fn seen(&self, t: &Track) -> &[Seen] {
        &self.seen[t.start..t.end]
    }

    /// Switches every factor and class of `group` on or off.
    pub fn set_group(&mut self, group: &str, active: bool) {
        self.factors.iter_mut().filter(|f| f.group == group).for_each(|f| f.active = active);
        self.classes.iter_mut().filter(|c| c.group == group).for_each(|c| c.active = active);
    }

    /// Checks that every reference resolves and every sigma is usable.
    pub fn validate(&self) -> Result<()> {
        let bad = |what: String| Err(Error::InvalidInput(format!("graph: {what}")));
        let positive = |x: f64| x > 0. && x.is_finite();
        let s = &self.state;
        if s.lenses.iter().any(|l| l.group >= s.groups.len()) {
            return bad("a lens names an unknown group".into());
        }
        if s.cameras.iter().any(|c| c.lens >= s.lenses.len()) {
            return bad("a camera names an unknown lens".into());
        }
        if s.points.iter().flatten().chain(s.cameras.iter().flat_map(|c| &c.center)).any(|v| !v.is_finite()) {
            return bad("a position is not finite".into());
        }
        if let Some(v) = s.vars.iter().find(|v| !positive(v.scale) || v.value.iter().any(|x| !x.is_finite()))
        {
            return bad(format!("variable {} is not usable", v.name));
        }
        if let Some(c) = self.classes.iter().find(|c| !positive(c.scale)) {
            return bad(format!("class {} has no usable scale", c.source));
        }
        for t in &self.tracks {
            if t.point >= s.points.len() || t.class >= self.classes.len() {
                return bad("a track names an unknown point or class".into());
            }
        }
        if self.seen.iter().any(|o| o.camera as usize >= s.cameras.len() || !positive(o.sigma_px)) {
            return bad("a sighting has an unknown camera or no usable sigma".into());
        }
        for f in &self.factors {
            let m = &f.measure;
            if f.sigma.len() != m.dim() || m.dim() == 0 || !f.sigma.iter().all(|&x| positive(x)) {
                return bad(format!("factor {} needs one positive sigma per residual", f.id));
            }
            if f.source.is_empty() || f.group.is_empty() {
                return bad(format!("factor {} needs a source and a group", f.id));
            }
            if m.nodes().iter().any(|&n| !s.has(n)) {
                return bad(format!("factor {} names an unknown node", f.id));
            }
        }
        Ok(())
    }
}
