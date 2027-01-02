//! Choose the up axis of a CAD model from the capture that produced the cloud.
use super::cloud::Work;
use super::detect::Found;
use super::fit::Shape;
use super::PlanePrim;
use crate::auto_types::{qxyzw_to_rot_c2w, AutoCamera};
use crate::geom::{add, dot, norm, tr3, unit, V3};
use crate::json::{Decode, Value};
use crate::orient::{self, SceneFrame, View};

mod joint;

pub const UP_GIVEN: &str = "given";
pub const UP_JOINT: &str = "joint-structure";
pub const UP_LARGEST_PLANE: &str = "largest-plane";
pub const UP_DEFAULT: &str = "default";

/// Same threshold at which `orient` stops calling its estimate low confidence.
const TRUSTED: f64 = 0.5;
/// A plane this close to level can serve as the origin of `up=` sections.
const LEVEL_DEG: f64 = 10.;

/// What the capture says about the cloud's orientation. All values are in the cloud's frame.
#[derive(Clone, Debug, Default)]
pub struct SceneContext {
    pub scene: Option<SceneFrame>,
    pub views: Vec<View>,
    /// Tangent of half the horizontal field of view.
    pub half_view: Option<f64>,
}

impl SceneContext {
    pub fn new(scene: Option<SceneFrame>, cameras: &[AutoCamera]) -> Self {
        let views = cameras.iter().filter_map(|c| view(c.center, c.qxyzw?)).collect();
        SceneContext { scene, views, half_view: None }
    }

    /// Take the field of view from the lens records of `runtime.captureDiagnostics`.
    pub fn with_lens(mut self, diagnostics: &Value) -> Self {
        self.half_view = super::solids::half_width(diagnostics);
        self
    }

    /// Read `scene` and `cameras` from a `result.json`. Missing or malformed parts are skipped.
    pub fn from_result(result: &Value) -> Self {
        let views = result["cameras"]
            .as_array()
            .map(|cams| cams.iter().filter_map(|c| view(read(&c["center"])?, read(&c["qxyzw"])?)).collect())
            .unwrap_or_default();
        SceneContext { scene: read_scene(&result["scene"]), views, half_view: None }
            .with_lens(&result["runtime"]["captureDiagnostics"])
    }

    pub fn is_empty(&self) -> bool {
        self.scene.is_none() && self.views.is_empty()
    }

    fn prior(&self, w: &Work) -> Option<SceneFrame> {
        let given = self.scene.clone().filter(|s| direction(&s.up).is_some());
        given.or_else(|| {
            let stride = (w.len() / 4000).max(1);
            let points: Vec<V3> = w.p.iter().step_by(stride).copied().collect();
            orient::estimate(&self.views, &points)
        })
    }
}

fn read<T: Decode>(v: &Value) -> Option<T> {
    T::decode(v).ok()
}

fn finite(v: &V3) -> bool {
    v.iter().all(|x| x.is_finite())
}

pub(super) fn direction(v: &V3) -> Option<V3> {
    let n = norm(v);
    (finite(v) && n.is_finite() && n > 1e-9).then(|| v.map(|x| x / n))
}

fn view(center: V3, q: [f64; 4]) -> Option<View> {
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    (finite(&center) && n.is_finite() && n > 0.5).then(|| View { r_w2c: tr3(&qxyzw_to_rot_c2w(&q)), center })
}

fn read_scene(v: &Value) -> Option<SceneFrame> {
    let up = direction(&read::<V3>(&v["up"])?)?;
    let confidence = v["upConfidence"].as_f64().filter(|c| c.is_finite()).unwrap_or(0.).clamp(0., 1.);
    Some(SceneFrame {
        up,
        up_confidence: confidence,
        up_method: v["upMethod"].as_str().unwrap_or("").into(),
        low_confidence: v["lowConfidence"].as_bool().unwrap_or(confidence < TRUSTED),
        focus: read::<V3>(&v["focus"]).filter(finite).unwrap_or_default(),
        focus_method: v["focusMethod"].as_str().unwrap_or("").into(),
        radius: v["radius"].as_f64().filter(|r| r.is_finite()).unwrap_or(0.),
        ground_height: v["groundHeight"].as_f64().filter(|h| h.is_finite()),
        ground_confidence: v["groundConfidence"].as_f64().filter(|c| c.is_finite()),
        ..Default::default()
    })
}

/// Parse `--up x,y,z`.
pub(super) fn parse_up(s: &str) -> crate::error::Result<V3> {
    let parts: Option<Vec<f64>> = s.split(',').map(|p| p.trim().parse().ok()).collect();
    parts
        .and_then(|p| <V3>::try_from(p).ok())
        .and_then(|v| direction(&v))
        .ok_or_else(|| crate::Error::InvalidInput(format!("--up \"{s}\": give a nonzero direction x,y,z")))
}

pub(super) struct Frame {
    pub up: V3,
    pub source: String,
    pub method: String,
    pub confidence: Option<f64>,
    /// Origin of `up=` sections.
    pub ground: Option<V3>,
}

/// Only an up measured from the camera rig outranks the fitted structure.
fn trusted(s: &SceneFrame) -> bool {
    !s.low_confidence
        && s.up_confidence >= TRUSTED
        && s.up_method != orient::UP_PLANE
        && s.up_method != orient::UP_CAMERA
}

fn method_of(s: &SceneFrame) -> String {
    if s.up_method.is_empty() {
        "scene".into()
    } else {
        s.up_method.clone()
    }
}

/// `planes` must be sorted with the largest first.
pub(super) fn choose(
    given: Option<V3>,
    context: Option<&SceneContext>,
    planes: &[&PlanePrim],
    found: &[Found],
    w: &Work,
) -> Frame {
    let prior = context.and_then(|c| c.prior(w));
    let (up, source, method, confidence) = if let Some(up) = given.as_ref().and_then(direction) {
        (up, "given by the caller".to_string(), UP_GIVEN.to_string(), None)
    } else if let Some(s) = &prior {
        let up = unit(&s.up);
        let method = method_of(s);
        if trusted(s) {
            (up, format!("scene up ({method})"), method, Some(s.up_confidence))
        } else {
            let views = context.map_or(&[][..], |c| c.views.as_slice());
            match joint::solve(&up, s, views, &evidence(planes, found)) {
                Some(j) => (
                    j.up,
                    format!(
                        "joint fit of {} level and {} vertical surfaces near scene up ({method}, confidence {:.2})",
                        j.level, j.walls, s.up_confidence
                    ),
                    UP_JOINT.to_string(),
                    Some(j.confidence),
                ),
                None => (
                    up,
                    format!("low-confidence scene up ({method}): no fitted surface settles it"),
                    method,
                    Some(s.up_confidence),
                ),
            }
        }
    } else {
        return match planes.first() {
            Some(p) => Frame {
                up: p.normal,
                source: format!("normal of {}", p.id),
                method: UP_LARGEST_PLANE.into(),
                confidence: None,
                ground: Some(p.point),
            },
            None => Frame {
                up: [0., 0., 1.],
                source: "default +z: no plane was fitted".into(),
                method: UP_DEFAULT.into(),
                confidence: None,
                ground: None,
            },
        };
    };
    let ground = ground(&up, planes, prior.as_ref(), w);
    Frame { up, source, method, confidence, ground: Some(ground) }
}

fn evidence(planes: &[&PlanePrim], found: &[Found]) -> Vec<joint::Evidence> {
    let mut out: Vec<joint::Evidence> = planes
        .iter()
        .map(|p| joint::Evidence::plane(p.normal, p.inliers as f64, p.sigma.normal_deg))
        .collect();
    out.extend(found.iter().filter_map(|f| match f.fit.shape {
        Shape::Cylinder { a, .. } => {
            Some(joint::Evidence::axis(a, f.idx.len() as f64, (f.fit.sigma_angle * f.inflation).to_degrees()))
        }
        _ => None,
    }));
    out
}

/// The largest level plane, else the capture's ground height when it lies near this cloud,
/// else the lower edge of the cloud.
fn ground(up: &V3, planes: &[&PlanePrim], prior: Option<&SceneFrame>, w: &Work) -> V3 {
    let level = LEVEL_DEG.to_radians().cos();
    if let Some(p) = planes.iter().find(|p| dot(&p.normal, up).abs() >= level) {
        return p.point;
    }
    let stride = (w.len() / 20_000).max(1);
    let mut heights: Vec<f64> = w.p.iter().step_by(stride).map(|p| dot(p, up)).collect();
    heights.sort_unstable_by(f64::total_cmp);
    let at = |q: f64| heights.get(((heights.len().max(1) - 1) as f64 * q) as usize).copied().unwrap_or(0.);
    let (lo, hi) = (at(0.01), at(0.99));
    let centre =
        w.p.iter().step_by(stride).fold([0.; 3], |c, p| add(&c, p, 1. / heights.len().max(1) as f64));
    let captured = prior.and_then(|s| captured_ground(up, s)).filter(|h| *h >= lo - (hi - lo) && *h <= hi);
    add(&centre, up, captured.unwrap_or(lo) - dot(&centre, up))
}

/// Height along `up` of the capture's ground beneath its focus. A ground measured along a
/// markedly different axis says nothing about this one.
fn captured_ground(up: &V3, s: &SceneFrame) -> Option<f64> {
    let h = s.ground_height?;
    let axis = unit(&s.up);
    if s.ground_confidence.unwrap_or(0.) < TRUSTED || dot(&axis, up) < LEVEL_DEG.to_radians().cos() {
        return None;
    }
    // groundHeight is measured along the capture's own up.
    let on_ground = add(&s.focus, &axis, h - dot(&s.focus, &axis));
    Some(dot(&on_ground, up))
}
