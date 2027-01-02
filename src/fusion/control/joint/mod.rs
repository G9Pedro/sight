//! Joint adjustment of poses, lenses, tracks and control, starting from the rigid registration.
mod build;
mod check;
mod input;
mod output;
mod report;
mod score;
#[cfg(test)]
mod tests;

pub use input::{JointOptions, Tie, TiedModel, Verdict};
pub use output::register_joint_file;
pub(crate) use output::triangulate;
pub use report::{LensReport, Summary};

use super::evidence::{self, Item};
use super::factor::Frame;
use super::fit::{system, Fit, Setup, Spectrum};
use super::math::*;
use super::robust::Policy;
use super::{frame_at, register, CameraModel, Control, Kind, Mode, Refusal, Registration, View};
use crate::geom::V3;
use crate::graph::{Gauge, Graph, Settings, State};
use std::collections::HashMap;

/// Result of a joint solve.
#[derive(Clone, Debug)]
pub struct Joint {
    /// The registration as the rigid fit alone found it.
    pub rigid: Registration,
    /// `transform` is the best rigid approximation; `covariance` describes the placement of the
    /// whole solve.
    pub registration: Registration,
    /// Adjusted cameras in the site frame.
    pub cameras: CameraModel,
    /// 6x6 covariance of each camera's [rotation, centre] in the site frame.
    pub camera_cov: Vec<Option<Vec<f64>>>,
    /// Adjusted position of each tie of the model, or `None` when it was left out.
    pub ties: Vec<Option<V3>>,
    pub reproj: Vec<Option<f64>>,
    pub summary: Summary,
}

fn refuse(r: &Registration, reason: String) -> Refusal {
    Refusal { reason, rejected: r.rejected.clone(), ignored: r.ignored.clone() }
}

/// Registers `model` to `control` and then adjusts cameras, lenses and tracks against it.
pub fn register_joint(model: &TiedModel, control: &Control, o: &JointOptions) -> Result<Joint, Refusal> {
    let rigid = register(&model.cameras, control)?;
    adjust(model, control, o, &rigid).map_err(|why| refuse(&rigid, format!("joint solve failed: {why}")))
}

struct Context<'a> {
    pub items: Vec<Item>,
    pub control: &'a Control,
    pub rigid: &'a Registration,
    pub frame: Frame,
    /// The same frame for items seen through adjusted cameras.
    pub site: Frame,
    pub policy: Policy,
}

impl Context<'_> {
    /// Whether these items alone determine the placement the registration claims.
    pub fn stands(&self, used: &[usize]) -> Result<(), String> {
        if !self.policy.enough(&self.items, used) {
            return Err(format!("too few {} items remain", self.policy.kind.as_str()));
        }
        let setup = Setup { frame: self.frame, hold: self.rigid.mode == Mode::Relative };
        Fit::run(&self.items, used, self.rigid.transform, &setup).map(|_| ())
    }

    pub fn gauge(&self, used: &[usize]) -> Option<Gauge> {
        if self.rigid.mode == Mode::Absolute {
            return None;
        }
        let h = system(&self.items, used, &self.rigid.transform, &self.frame).h;
        let held = Spectrum::new(&h, self.frame.extent).open_directions();
        (!held.is_empty()).then_some(Gauge { pivot: self.frame.pivot, held })
    }
}

fn settle(g: &mut Graph, pivot: V3) -> Result<f64, String> {
    g.gauge = Some(Gauge::all(pivot));
    g.calibrate();
    g.solve(&Settings { max_iterations: 40, tolerance: 1e-6, settled: 0.5 }).map_err(|e| e.to_string())?;
    g.calibrate();
    let cov = g.covariance().map_err(|e| e.to_string())?;
    let inflation = g.cluster_inflation(&cov);
    g.gauge = None;
    Ok(inflation)
}

fn adjust(
    model: &TiedModel,
    control: &Control,
    o: &JointOptions,
    rigid: &Registration,
) -> Result<Joint, String> {
    let g = evidence::gather(&model.cameras, control);
    let t = rigid.transform;
    let frame = frame_at(&g, &t);
    let s = &control.settings;
    let policy = match rigid.mode {
        Mode::Absolute => Policy { limit: s.outlier_sigma, kind: Kind::Point, keep: s.min_control_points },
        Mode::Relative => Policy { limit: s.outlier_sigma, kind: Kind::ScaleBar, keep: s.min_scale_bars },
    };
    let candidates: Vec<(Item, bool)> = g
        .items
        .into_iter()
        .filter_map(|i| {
            let r = rigid.residuals.iter().find(|r| r.control == i.id)?;
            Some((i, r.used))
        })
        .collect();
    let (items, used): (Vec<Item>, Vec<bool>) = candidates.into_iter().unzip();

    let mut built = build::scene(model, &t, o);
    if built.ties.is_empty() {
        return Err("no track lies in front of its cameras".into());
    }
    let cluster = settle(&mut built.graph, frame.pivot)?;
    built.graph.classes[0].scale *= cluster.sqrt();

    let sources: HashMap<&str, _> = control.items.iter().map(|c| (c.id.as_str(), c)).collect();
    built.add_control(&items, &sources, &t, o);
    for (k, &on) in used.iter().enumerate() {
        built.enable(k, on);
    }
    let ctx = Context { items, control, rigid, frame, site: Frame { focus: frame.pivot, ..frame }, policy };
    let start = built.graph.state.clone();
    let solved = check::solve(&ctx, &mut built, used, &start)?;
    let held = if o.holdout {
        check::hold_out(&ctx, &built, &solved.used)
    } else {
        check::unchecked(&ctx, &solved.used)
    };
    report::finish(model, &ctx, built, solved, held, cluster)
}

fn views(model: &CameraModel, s: &State) -> Vec<View> {
    model
        .views
        .iter()
        .enumerate()
        .map(|(i, v)| View {
            center: s.cameras[i].center,
            r_w2c: orthonormal(&s.cameras[i].r_w2c),
            lens: *s.camera_lens(i),
            pose_sigma_px: None,
            ..v.clone()
        })
        .collect()
}

fn active(used: &[bool]) -> Vec<usize> {
    (0..used.len()).filter(|&i| used[i]).collect()
}
