//! What each Jacobian row of a fit contributes as evidence.

use super::system::{gauge, Units};
use crate::linalg::SparseRow;
use crate::problem::{Class, RectOrient};
use crate::solve::Fit;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    /// A pick of point `r` in view `v`.
    Pick { v: usize, r: usize },
    /// A rim sample of circle `i` in view `v`.
    Rim { v: usize, i: usize },
    /// A limb sample of cylinder `i` in view `v`.
    Limb { v: usize, i: usize },
    /// A sample of edge `i` in one view.
    Edge { i: usize },
    /// Image evidence or a stated relation between parts of the scene.
    Shape,
    /// A known dimension, which gives the solve its metric scale.
    Dimension,
    /// A stated value for a camera's lens, range or tilt.
    CameraPrior,
    /// A stated position or height.
    PlacePrior,
    /// A guess the solver added on its own.
    Guess,
    /// Fixes the arbitrary origin, datum or heading.
    Gauge,
}

impl Role {
    pub fn is_prior(self) -> bool {
        matches!(self, Role::CameraPrior | Role::PlacePrior)
    }
}

/// Role of every row, in the order `Problem::linearize_sparse` emits them.
pub(super) fn classify(fit: &Fit) -> Vec<Role> {
    let mut fixed = ordered_roles(fit).into_iter();
    fit.rows
        .iter()
        .zip(&fit.labels)
        .map(|(row, label)| match label.class {
            Class::Click | Class::Rim | Class::Cylinder | Class::Edge | Class::Level | Class::Rect => {
                fixed.next().unwrap_or(Role::Shape)
            }
            Class::Lens => lens_role(fit, row),
            Class::Tilt => Role::CameraPrior,
            Class::Control | Class::Datum => Role::PlacePrior,
            Class::Scale => Role::Dimension,
            Class::Depth => Role::Guess,
            Class::Gauge => Role::Gauge,
            Class::Vertical
            | Class::Coplanar
            | Class::Angle
            | Class::Plane
            | Class::Parallel
            | Class::Equal
            | Class::Shadow
            | Class::Curve
            | Class::Bay
            | Class::Bound
            | Class::Horizon => Role::Shape,
        })
        .collect()
}

/// Roles of the classes whose rows differ in meaning, in emission order.
fn ordered_roles(fit: &Fit) -> Vec<Role> {
    let c = &fit.c;
    let mut out: Vec<Role> = Vec::with_capacity(fit.rows.len());
    for o in &c.obs {
        out.extend([Role::Pick { v: o.v, r: o.r }; 2]);
    }
    for (i, circle) in c.circles.iter().enumerate() {
        for rim in &circle.rims {
            let count = 2 * rim.pts.len() + usize::from(rim.arc >= 200.0);
            out.extend(std::iter::repeat_n(Role::Rim { v: rim.v, i }, count));
        }
    }
    for level in &c.levels {
        out.extend(std::iter::repeat_n(Role::Shape, level.refs.len().saturating_sub(1)));
        if level.z.is_some() && (c.abs_z || Some(&level.name) != c.datum_name.as_ref()) {
            out.push(Role::PlacePrior);
        }
    }
    for rect in &c.rects {
        out.extend([Role::Dimension; 6]);
        let oriented = match rect.orient {
            RectOrient::Horizontal => 3,
            RectOrient::Vertical => 6,
            RectOrient::Any => 0,
        };
        out.extend(std::iter::repeat_n(Role::Shape, oriented));
    }
    for (i, cylinder) in c.cylinders.iter().enumerate() {
        for limb in &cylinder.limbs {
            out.extend([Role::Limb { v: limb.v, i }; 4]);
        }
    }
    for (i, edge) in c.factors.edges.iter().enumerate() {
        let count = edge.seen.iter().map(|o| o.px.len()).sum();
        out.extend(std::iter::repeat_n(Role::Edge { i }, count));
    }
    for (i, cylinder) in c.cylinders.iter().enumerate() {
        for s in &cylinder.silhouettes {
            out.extend(std::iter::repeat_n(Role::Limb { v: s.obs.v, i }, s.obs.px.len()));
        }
    }
    out
}

fn lens_role(fit: &Fit, row: &SparseRow) -> Role {
    let xo = fit.prob.xo;
    let view = |k: usize| (k < xo).then_some(k / 7);
    let Some(&(first, _)) = row.entries.first() else { return Role::CameraPrior };
    let Some(v) = view(first) else { return Role::CameraPrior };
    if row.entries.iter().any(|&(k, _)| view(k) != Some(v)) {
        return Role::Shape;
    }
    match fit.prob.prior.get(v) {
        Some(prior) if prior.lf.is_none() && !prior.has_explicit_range => Role::Guess,
        _ => Role::CameraPrior,
    }
}

/// Name of a row's source, in the form `limitedBy` uses.
pub(super) fn source(fit: &Fit, index: usize) -> String {
    let Some(label) = fit.labels.get(index) else { return String::new() };
    // An explicit range without a lens prior is labelled as a guess.
    let item = match label.item.strip_prefix("range guess ") {
        Some(view) if label.class == Class::Lens => format!("range {view}"),
        _ => label.item.clone(),
    };
    format!("{}: {item}", label.class.name())
}

/// The evidence rows whose role `keep` accepts.
pub(super) fn select(
    fit: &Fit,
    roles: &[Role],
    units: &Units,
    keep: impl Fn(Role) -> bool,
) -> Vec<SparseRow> {
    fit.rows
        .iter()
        .zip(roles)
        .filter(|(_, &r)| r != Role::Guess && keep(r))
        .map(|(row, &r)| if r == Role::Gauge { gauge(row, units) } else { row.clone() })
        .collect()
}
