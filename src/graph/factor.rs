//! Evidence in the graph. Every factor states its sigma, its source and its group.
use super::state::State;
use crate::geom::V2;
use std::sync::Arc;

/// A part of the state that a factor depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Node {
    Camera(usize),
    /// A lens group.
    Lens(usize),
    Point(usize),
    Var(usize),
}

/// How large residuals, in sigmas, are weighted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Loss {
    Squared,
    Huber(f64),
    Cauchy(f64),
}

impl Loss {
    /// Cost of a residual of squared size `s`.
    pub fn cost(self, s: f64) -> f64 {
        match self {
            Loss::Squared => s,
            Loss::Huber(k) if s > k * k => 2. * k * s.sqrt() - k * k,
            Loss::Huber(_) => s,
            Loss::Cauchy(k) => k * k * (s / (k * k)).ln_1p(),
        }
    }

    /// Second derivative of the cost with respect to `s`.
    pub fn curvature(self, s: f64) -> f64 {
        match self {
            Loss::Huber(k) if s > k * k => -0.5 * k / (s * s.sqrt()),
            Loss::Squared | Loss::Huber(_) => 0.,
            Loss::Cauchy(k) => -1. / (k * k * (1. + s / (k * k)).powi(2)),
        }
    }

    /// Derivative of the cost with respect to `s`.
    pub fn weight(self, s: f64) -> f64 {
        match self {
            Loss::Squared => 1.,
            Loss::Huber(k) if s > k * k => k / s.sqrt(),
            Loss::Huber(_) => 1.,
            Loss::Cauchy(k) => 1. / (1. + s / (k * k)),
        }
    }
}

/// What a factor measures. Derivatives come from central differences.
pub trait Measure: Send + Sync {
    /// Every node the residual depends on. A camera's lens group is added when it is free.
    fn nodes(&self) -> &[Node];
    fn dim(&self) -> usize;
    /// Writes `dim()` residuals in the units of the factor's sigma. `false` when undefined here.
    fn residual(&self, s: &State, out: &mut [f64]) -> bool;
}

type Closure = dyn Fn(&State, &mut [f64]) -> bool + Send + Sync;

/// A measure given by a closure.
pub struct Measured {
    nodes: Vec<Node>,
    dim: usize,
    f: Box<Closure>,
}

impl Measured {
    pub fn shared(
        nodes: Vec<Node>,
        dim: usize,
        f: impl Fn(&State, &mut [f64]) -> bool + Send + Sync + 'static,
    ) -> Arc<dyn Measure> {
        Arc::new(Measured { nodes, dim, f: Box::new(f) })
    }
}

impl Measure for Measured {
    fn nodes(&self) -> &[Node] {
        &self.nodes
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn residual(&self, s: &State, out: &mut [f64]) -> bool {
        (self.f)(s, out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A measurement.
    Evidence,
    /// A stated prior. Reported, and compared with the evidence to judge what determined a value.
    Prior,
}

#[derive(Clone)]
pub struct Factor {
    pub id: String,
    pub source: String,
    /// Factors of one group are held out together.
    pub group: String,
    /// One sigma per residual.
    pub sigma: Vec<f64>,
    pub loss: Loss,
    pub role: Role,
    pub measure: Arc<dyn Measure>,
    pub active: bool,
}

impl Factor {
    pub fn new(id: &str, source: &str, group: &str, sigma: Vec<f64>, measure: Arc<dyn Measure>) -> Factor {
        Factor {
            id: id.into(),
            source: source.into(),
            group: group.into(),
            sigma,
            loss: Loss::Squared,
            role: Role::Evidence,
            measure,
            active: true,
        }
    }

    pub fn prior(mut self) -> Factor {
        self.role = Role::Prior;
        self
    }

    pub fn with_loss(mut self, loss: Loss) -> Factor {
        self.loss = loss;
        self
    }

    /// Residuals in sigmas.
    pub fn whitened(&self, s: &State) -> Option<Vec<f64>> {
        let mut r = vec![0.; self.measure.dim()];
        if !self.measure.residual(s, &mut r) {
            return None;
        }
        for (v, sigma) in r.iter_mut().zip(&self.sigma) {
            *v /= sigma;
        }
        r.iter().all(|v| v.is_finite()).then_some(r)
    }
}

/// Where one point was seen in one camera.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub camera: u32,
    pub px: V2,
    pub sigma_px: f64,
}

/// Sightings that share provenance, loss and weight.
#[derive(Clone, Debug)]
pub struct Class {
    pub source: String,
    pub group: String,
    pub loss: Loss,
    /// Multiplies every sigma of the class.
    pub scale: f64,
    /// Whether the class's weight is estimated from its own residuals.
    pub estimated: bool,
    pub active: bool,
}

impl Class {
    pub fn new(source: &str, group: &str, loss: Loss) -> Class {
        Class { source: source.into(), group: group.into(), loss, scale: 1., estimated: false, active: true }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Track {
    pub point: usize,
    pub class: usize,
    pub(super) start: usize,
    pub(super) end: usize,
}
