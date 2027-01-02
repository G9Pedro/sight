//! The control document: what is known about the site and where it was picked in the frames.
use super::math::direction;
use super::read::Fields;
use crate::error::{Error, Result};
use crate::geom::{V2, V3};
use crate::json::Value;
use std::collections::HashSet;
use std::path::Path;

/// Provenance carried by contract control records. Accepted and left to the caller.
const PROVENANCE: &[&str] = &["what", "lineage", "evidence", "validFrom", "validTo", "record"];
const BASE: &[&str] = &["id", "group", "sources"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Point,
    Plane,
    ScaleBar,
    Plumb,
    Horizon,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Point => "point",
            Kind::Plane => "plane",
            Kind::ScaleBar => "scale-bar",
            Kind::Plumb => "plumb",
            Kind::Horizon => "horizon",
        }
    }
}

/// Which frame a pick was made on.
#[derive(Clone, Debug, PartialEq)]
pub enum FrameRef {
    Id(String),
    /// Seconds on the capture's clock.
    At(f64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pick {
    pub frame: FrameRef,
    pub px: V2,
    pub sigma_px: f64,
    /// Frame size `px` refers to, when it may differ from the solved frame.
    pub size: Option<V2>,
    pub capture: Option<String>,
}

pub type Observation = Vec<Pick>;

#[derive(Clone, Debug, PartialEq)]
pub enum Evidence {
    Point { at: V3, sigma_h: f64, sigma_v: f64, plan_only: bool, seen: Observation },
    Plane { origin: V3, normal: V3, sigma_m: f64, polygon: Vec<V2>, seen: Vec<Observation> },
    ScaleBar { length_m: f64, sigma_m: f64, a: Observation, b: Observation },
    Plumb { sigma_rad: f64, bottom: Observation, top: Observation },
    Horizon { sigma_rad: f64, level_z: f64, seen: Observation },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ControlItem {
    pub id: String,
    /// Items sharing a group are held out together.
    pub group: String,
    pub sources: Vec<String>,
    pub evidence: Evidence,
}

impl Evidence {
    /// Every pick of this item.
    pub(super) fn picks(&self) -> Vec<&Pick> {
        match self {
            Evidence::Point { seen, .. } | Evidence::Horizon { seen, .. } => seen.iter().collect(),
            Evidence::Plane { seen, .. } => seen.iter().flatten().collect(),
            Evidence::ScaleBar { a, b, .. } | Evidence::Plumb { bottom: a, top: b, .. } => {
                a.iter().chain(b).collect()
            }
        }
    }
}

impl ControlItem {
    pub fn kind(&self) -> Kind {
        match self.evidence {
            Evidence::Point { .. } => Kind::Point,
            Evidence::Plane { .. } => Kind::Plane,
            Evidence::ScaleBar { .. } => Kind::ScaleBar,
            Evidence::Plumb { .. } => Kind::Plumb,
            Evidence::Horizon { .. } => Kind::Horizon,
        }
    }
}

/// Where a relative registration goes when control does not place it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Placement {
    pub at: Option<V3>,
    /// Clockwise from north.
    pub heading_deg: f64,
    pub sigma_m: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub pick_tolerance_s: f64,
    /// Pick sigma for picks that state none.
    pub sigma_px: f64,
    pub pose_sigma_px: Option<f64>,
    pub outlier_sigma: f64,
    pub min_control_points: usize,
    pub min_scale_bars: usize,
    pub min_parallax_deg: f64,
    pub placement: Placement,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            pick_tolerance_s: 0.05,
            sigma_px: 1.5,
            pose_sigma_px: None,
            outlier_sigma: 4.,
            min_control_points: 3,
            min_scale_bars: 1,
            min_parallax_deg: 15.,
            placement: Placement::default(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Control {
    pub capture: Option<String>,
    pub items: Vec<ControlItem>,
    /// Accept scale-only output when control cannot place the solve.
    pub relative_only: bool,
    pub settings: Settings,
}

pub(super) fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
    crate::json::from_str(crate::priors::strip_bom(&text)).map_err(|e| Error::json(path, e))
}

impl Control {
    pub fn load(path: &Path) -> Result<Control> {
        Control::parse(&read_json(path)?).map_err(|e| e.context(path.display().to_string()))
    }

    pub fn parse(v: &Value) -> Result<Control> {
        let lists = ["points", "planes", "scaleBars", "plumb", "horizon"];
        let f = Fields::strict(
            v,
            "control",
            &[
                &lists,
                &["schema", "site", "lineage", "localShift", "capture", "relativeOnly", "settings", "joint"],
            ],
        )?;
        let settings = match f.get("settings") {
            Some(s) => parse_settings(s)?,
            None => Settings::default(),
        };
        let mut items = Vec::new();
        let mut ids = HashSet::new();
        for (list, kind) in
            lists.iter().zip([Kind::Point, Kind::Plane, Kind::ScaleBar, Kind::Plumb, Kind::Horizon])
        {
            for (i, raw) in f.list(list)?.iter().enumerate() {
                let item = parse_item(raw, kind, format!("{list}[{i}]"), settings.sigma_px)?;
                if !ids.insert(item.id.clone()) {
                    return Err(f.error(&format!("duplicate id `{}`", item.id)));
                }
                items.push(item);
            }
        }
        if items.is_empty() {
            return Err(f.error("no control items given"));
        }
        Ok(Control {
            capture: f.opt("capture")?,
            items,
            relative_only: f.or("relativeOnly", false)?,
            settings,
        })
    }
}

fn parse_settings(v: &Value) -> Result<Settings> {
    let f = Fields::strict(
        v,
        "control.settings",
        &[&[
            "pickToleranceS",
            "sigmaPx",
            "poseSigmaPx",
            "outlierSigma",
            "minControlPoints",
            "minScaleBars",
            "minParallaxDeg",
            "placement",
        ]],
    )?;
    let d = Settings::default();
    let outlier_sigma = f.num_or("outlierSigma", d.outlier_sigma)?;
    let placement = match f.get("placement") {
        None => Placement::default(),
        Some(p) => {
            let p = Fields::strict(p, f.path("placement"), &[&["at", "headingDeg", "sigmaM"]])?;
            Placement {
                at: p.get("at").map(|_| p.vec("at")).transpose()?,
                heading_deg: p.num_or("headingDeg", 0.)?,
                sigma_m: p.positive_opt("sigmaM")?,
            }
        }
    };
    Ok(Settings {
        pick_tolerance_s: f.non_negative_opt("pickToleranceS")?.unwrap_or(d.pick_tolerance_s),
        sigma_px: f.positive_opt("sigmaPx")?.unwrap_or(d.sigma_px),
        pose_sigma_px: f.non_negative_opt("poseSigmaPx")?,
        outlier_sigma: f.check("outlierSigma", outlier_sigma, |x| x >= 2., "at least 2")?,
        min_control_points: f.or("minControlPoints", d.min_control_points)?,
        min_scale_bars: f.or("minScaleBars", d.min_scale_bars)?.max(1),
        min_parallax_deg: f.non_negative_opt("minParallaxDeg")?.unwrap_or(d.min_parallax_deg),
        placement,
    })
}

fn parse_item(v: &Value, kind: Kind, at: String, sigma_px: f64) -> Result<ControlItem> {
    let at = match v["id"].as_str() {
        Some(id) if !id.is_empty() => format!("{at} ({id})"),
        _ => at,
    };
    let own: &[&str] = match kind {
        Kind::Point => &["at", "sigmaM", "planOnly", "seen"],
        Kind::Plane => &["origin", "normal", "sigmaM", "polygon", "seen"],
        Kind::ScaleBar => &["lengthM", "sigmaM", "a", "b"],
        Kind::Plumb => &["sigmaRad", "bottom", "top"],
        Kind::Horizon => &["sigmaRad", "levelZ", "seen"],
    };
    let f = Fields::strict(v, at, &[BASE, PROVENANCE, own])?;
    let id = f.text("id")?;
    let group = f.text("group")?;
    let seen = |key: &str| observation(f.nonempty(key)?, &f.path(key), sigma_px);
    let evidence = match kind {
        Kind::Point => {
            let (sigma_h, sigma_v) = sigma(&f)?;
            Evidence::Point {
                at: f.vec("at")?,
                sigma_h,
                sigma_v,
                plan_only: f.or("planOnly", false)?,
                seen: seen("seen")?,
            }
        }
        Kind::Plane => {
            let sigma_m = f.positive("sigmaM")?;
            let normal = direction(&f.vec("normal")?).ok_or_else(|| f.error("`normal` has no direction"))?;
            let polygon: Vec<V2> = f.or("polygon", Vec::new())?;
            if !polygon.is_empty() && polygon.len() < 3 {
                return Err(f.error("`polygon` needs at least three corners"));
            }
            let mut samples = Vec::new();
            for (i, s) in f.nonempty("seen")?.iter().enumerate() {
                let path = format!("{}[{i}]", f.path("seen"));
                let picks = s.as_array().filter(|a| !a.is_empty()).ok_or_else(|| {
                    Error::InvalidInput(format!("{path}: expected a nonempty list of picks of one point"))
                })?;
                samples.push(observation(picks, &path, sigma_px)?);
            }
            Evidence::Plane { origin: f.vec("origin")?, normal, sigma_m, polygon, seen: samples }
        }
        Kind::ScaleBar => Evidence::ScaleBar {
            sigma_m: f.positive("sigmaM")?,
            length_m: f.positive("lengthM")?,
            a: seen("a")?,
            b: seen("b")?,
        },
        Kind::Plumb => {
            Evidence::Plumb { sigma_rad: f.positive("sigmaRad")?, bottom: seen("bottom")?, top: seen("top")? }
        }
        Kind::Horizon => Evidence::Horizon {
            sigma_rad: f.positive("sigmaRad")?,
            level_z: f.num_or("levelZ", 0.)?,
            seen: seen("seen")?,
        },
    };
    Ok(ControlItem { id, group, sources: f.or("sources", Vec::new())?, evidence })
}

fn sigma(f: &Fields) -> Result<(f64, f64)> {
    let raw = f.need("sigmaM")?;
    if raw.is_object() {
        let s = Fields::strict(raw, f.path("sigmaM"), &[&["h", "v"]])?;
        Ok((s.positive("h")?, s.positive("v")?))
    } else {
        let s = f.positive("sigmaM")?;
        Ok((s, s))
    }
}

fn observation(list: &[Value], at: &str, sigma_px: f64) -> Result<Observation> {
    list.iter()
        .enumerate()
        .map(|(i, v)| {
            let f = Fields::strict(
                v,
                format!("{at}[{i}]"),
                &[&["frame", "at", "px", "sigmaPx", "size", "capture"]],
            )?;
            let frame = match (f.get("frame"), f.non_negative_opt("at")?) {
                (Some(_), None) => FrameRef::Id(f.text("frame")?),
                (None, Some(t)) => FrameRef::At(t),
                _ => return Err(f.error("give exactly one of `frame` and `at`")),
            };
            let size = match f.get("size") {
                Some(_) => {
                    let s: V2 = f.vec("size")?;
                    if s[0] < 1. || s[1] < 1. {
                        return Err(f.error("`size` must be positive"));
                    }
                    Some(s)
                }
                None => None,
            };
            Ok(Pick {
                frame,
                px: f.vec("px")?,
                sigma_px: f.positive_opt("sigmaPx")?.unwrap_or(sigma_px),
                size,
                capture: f.opt("capture")?,
            })
        })
        .collect()
}
