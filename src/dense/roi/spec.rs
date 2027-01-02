//! The region of interest as a caller states it, before or after the solve.

use crate::error::{Error, Result};
use crate::geom::{V2, V3};
use crate::json::Value;
use std::path::Path;

/// File read from the input directory when `--roi` is absent.
pub const ROI_FILE: &str = "roi.json";

/// One pixel on the target, in the pixels of `size` or of the decoded frame.
#[derive(Clone, Debug, PartialEq)]
pub struct RoiPick {
    pub frame: PickFrame,
    pub px: V2,
    pub size: Option<V2>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PickFrame {
    Id(String),
    /// Seconds on the frames' own clock. The nearest registered frame is used.
    At(f64),
}

#[derive(Clone, Debug, PartialEq)]
pub enum RoiShape {
    /// Axis-aligned box in the coordinates of the solved model.
    Box { min: V3, max: V3 },
    /// Upright cylinder around one picked point. `radius_px` is measured in
    /// the first pick's frame, so it needs no knowledge of the model's scale.
    Picked { seen: Vec<RoiPick>, radius_px: f64 },
}

/// Requested spacing of the working pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RoiSpacing {
    /// Model units per working pixel.
    Model(f64),
    /// Pixels of the first pick's frame per working pixel.
    Pixels(f64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct RoiSpec {
    pub shape: RoiShape,
    pub spacing: Option<RoiSpacing>,
}

#[derive(Default)]
struct Wire {
    min: Option<V3>,
    max: Option<V3>,
    seen: Option<Vec<WirePick>>,
    radius_px: Option<f64>,
    gsd: Option<f64>,
    gsd_px: Option<f64>,
}
crate::json::record!(strict Wire {
    min: "min" optional some,
    max: "max" optional some,
    seen: "seen" optional some,
    radius_px: "radiusPx" optional some,
    gsd: "gsd" optional some,
    gsd_px: "gsdPx" optional some,
});

#[derive(Default)]
struct WirePick {
    frame: Option<String>,
    at: Option<f64>,
    px: V2,
    size: Option<V2>,
}
crate::json::record!(strict WirePick {
    frame: "frame" optional some,
    at: "at" optional some,
    px: "px" field always,
    size: "size" optional some,
});

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!("roi: {message}"))
}

fn positive(value: f64, name: &str) -> Result<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(invalid(format!("{name} must be a positive number")))
    }
}

fn finite(values: &[f64], name: &str) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(invalid(format!("{name} must hold finite numbers")))
    }
}

impl TryFrom<WirePick> for RoiPick {
    type Error = Error;
    fn try_from(w: WirePick) -> Result<Self> {
        let frame = match (w.frame, w.at) {
            (Some(id), None) if !id.is_empty() => PickFrame::Id(id),
            (None, Some(at)) => PickFrame::At(at),
            _ => return Err(invalid("each pick in seen needs exactly one of frame or at")),
        };
        Ok(Self { frame, px: w.px, size: w.size })
    }
}

impl RoiPick {
    fn validate(&self) -> Result<()> {
        finite(&self.px, "px")?;
        if let PickFrame::At(at) = self.frame {
            finite(&[at], "at")?;
        }
        if let Some([w, h]) = self.size {
            positive(w, "size[0]")?;
            positive(h, "size[1]")?;
        }
        Ok(())
    }
}

impl RoiSpec {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        let value: Value =
            crate::json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| Error::json(path, e))?;
        Self::from_json(value).map_err(|e| e.context(path.display().to_string()))
    }

    pub fn from_json(value: Value) -> Result<Self> {
        let w: Wire = crate::json::from_value(value).map_err(invalid)?;
        let shape = match (w.min, w.max, w.seen, w.radius_px) {
            (Some(min), Some(max), None, None) => RoiShape::Box { min, max },
            (None, None, Some(seen), Some(radius_px)) => RoiShape::Picked {
                seen: seen.into_iter().map(RoiPick::try_from).collect::<Result<_>>()?,
                radius_px,
            },
            _ => return Err(invalid("give either min and max, or seen and radiusPx")),
        };
        let spacing = match (w.gsd, w.gsd_px) {
            (None, None) => None,
            (Some(g), None) => Some(RoiSpacing::Model(g)),
            (None, Some(g)) => Some(RoiSpacing::Pixels(g)),
            (Some(_), Some(_)) => return Err(invalid("give gsd or gsdPx, not both")),
        };
        let spec = Self { shape, spacing };
        spec.validate()?;
        Ok(spec)
    }

    /// Library callers build the struct directly, so every entry checks it.
    pub(super) fn validate(&self) -> Result<()> {
        match &self.shape {
            RoiShape::Box { min, max } => {
                finite(min, "min")?;
                finite(max, "max")?;
                if (0..3).any(|k| max[k] <= min[k] || !(max[k] - min[k]).is_finite()) {
                    return Err(invalid("max must exceed min on every axis"));
                }
                if matches!(self.spacing, Some(RoiSpacing::Pixels(_))) {
                    return Err(invalid("gsdPx needs a picked region; use gsd with min and max"));
                }
            }
            RoiShape::Picked { seen, radius_px } => {
                positive(*radius_px, "radiusPx")?;
                if seen.is_empty() {
                    return Err(invalid("seen needs at least one pick"));
                }
                seen.iter().try_for_each(RoiPick::validate)?;
            }
        }
        match self.spacing {
            Some(RoiSpacing::Model(g)) => positive(g, "gsd").map(drop),
            Some(RoiSpacing::Pixels(g)) => positive(g, "gsdPx").map(drop),
            None => Ok(()),
        }
    }
}
