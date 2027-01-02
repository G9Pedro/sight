//! The `model.json` document: its records, projection and file layout.
use crate::auto_types::evidence::{transform_covariance, CalibrationRecord, PoseCovariance};
use crate::auto_types::qxyzw_to_rot_c2w;
use crate::ba::distort;
use crate::geom::{mv3, sub, tr3, M3, V2, V3};
use crate::json::{Encode, Value};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

pub const MODEL_FILE: &str = "model.json";
pub const MODEL_SCHEMA: &str = "sight.model/1";
const IDENTITY: M3 = [1., 0., 0., 0., 1., 0., 0., 0., 1.];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Space {
    #[default]
    Arbitrary,
    Metric,
    Site,
}
crate::json::strings!(Space { Arbitrary: "arbitrary", Metric: "metric", Site: "site" });

/// Brown-Conrady lens on normalized coordinates.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lens {
    pub id: String,
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub p1: f64,
    pub p2: f64,
}
crate::json::record!(both Lens {
    id: "id" field always,
    width: "width" field always,
    height: "height" field always,
    fx: "fx" field always,
    fy: "fy" field always,
    cx: "cx" field always,
    cy: "cy" field always,
    k1: "k1" optional always,
    k2: "k2" optional always,
    p1: "p1" optional always,
    p2: "p2" optional always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Camera {
    pub frame: String,
    /// Seconds into the source video.
    pub at: Option<f64>,
    pub lens: String,
    pub center: V3,
    /// Camera-to-world rotation as `[x, y, z, w]`.
    pub quat: [f64; 4],
    pub reproj_px: Option<f64>,
    pub pose_sigma_px: Option<f64>,
    pub cov: Option<PoseCovariance>,
}
crate::json::record!(both Camera {
    frame: "frame" field always,
    at: "at" optional some,
    lens: "lens" field always,
    center: "center" field always,
    quat: "quat" field always,
    reproj_px: "reprojPx" optional some,
    pose_sigma_px: "poseSigmaPx" optional some,
    cov: "cov" optional some,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Seen {
    pub frame: String,
    pub px: V2,
    pub sigma_px: Option<f64>,
}
crate::json::record!(both Seen {
    frame: "frame" field always,
    px: "px" field always,
    sigma_px: "sigmaPx" optional some,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    pub id: String,
    pub at: V3,
    pub seen: Vec<Seen>,
}
crate::json::record!(both Track {
    id: "id" field always,
    at: "at" field always,
    seen: "seen" field always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Producer {
    pub tool: String,
    pub version: String,
}
crate::json::record!(both Producer {
    tool: "tool" field always,
    version: "version" field always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reliability {
    pub status: String,
    pub blockers: Vec<String>,
    pub cautions: Vec<String>,
}
crate::json::record!(both Reliability {
    status: "status" field always,
    blockers: "blockers" field always,
    cautions: "cautions" field always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelDocument {
    pub schema: String,
    pub space: Space,
    pub lenses: Vec<Lens>,
    pub calibration: Vec<CalibrationRecord>,
    pub cameras: Vec<Camera>,
    pub offered: usize,
    pub reproj_px: f64,
    pub arc_deg: Option<f64>,
    pub up: Option<V3>,
    pub focus: Option<V3>,
    pub producer: Producer,
    pub reliability: Reliability,
    pub tracks: Vec<Track>,
}
crate::json::record!(both ModelDocument {
    schema: "schema" field always,
    space: "space" field always,
    lenses: "lenses" field always,
    calibration: "calibration" optional nonempty,
    cameras: "cameras" field always,
    offered: "offered" field always,
    reproj_px: "reprojPx" field always,
    arc_deg: "arcDeg" optional some,
    up: "up" optional some,
    focus: "focus" optional some,
    producer: "producer" field always,
    reliability: "reliability" field always,
    tracks: "tracks" field always,
});

/// One camera ready to project world points.
#[derive(Clone, Copy, Debug)]
pub struct Projector {
    r_w2c: M3,
    center: V3,
    lens: [f64; 7],
    fy: f64,
}

impl Projector {
    pub fn new(camera: &Camera, lens: &Lens) -> Self {
        Self {
            r_w2c: tr3(&qxyzw_to_rot_c2w(&camera.quat)),
            center: camera.center,
            lens: [lens.fx, lens.cx, lens.cy, lens.k1, lens.k2, lens.p1, lens.p2],
            fy: lens.fy,
        }
    }

    pub fn project(&self, point: &V3) -> Option<V2> {
        let [x, y, z] = mv3(&self.r_w2c, &sub(point, &self.center));
        if z <= 1e-9 || !z.is_finite() {
            return None;
        }
        let [u, v] = distort(&self.lens, x / z, y / z);
        let px = [self.lens[1] + self.lens[0] * u, self.lens[2] + self.fy * v];
        px.iter().all(|c| c.is_finite()).then_some(px)
    }

    pub fn error(&self, point: &V3, px: &V2) -> Option<f64> {
        let q = self.project(point)?;
        Some((q[0] - px[0]).hypot(q[1] - px[1])).filter(|e| e.is_finite())
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Mean {
    sum: f64,
    count: usize,
}

impl Mean {
    pub fn add(&mut self, v: f64) {
        self.sum += v;
        self.count += 1;
    }

    pub fn get(&self) -> Option<f64> {
        (self.count > 0).then_some(self.sum / self.count as f64)
    }
}

impl ModelDocument {
    /// Mean reprojection error over all observations and per camera, computed
    /// from the records of this document alone.
    pub fn reprojection(&self) -> (Option<f64>, Vec<Option<f64>>) {
        let lenses: HashMap<&str, &Lens> = self.lenses.iter().map(|l| (l.id.as_str(), l)).collect();
        let views: HashMap<&str, (usize, Projector)> = self
            .cameras
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                Some((c.frame.as_str(), (i, Projector::new(c, lenses.get(c.lens.as_str())?))))
            })
            .collect();
        let mut total = Mean::default();
        let mut each = vec![Mean::default(); self.cameras.len()];
        for t in &self.tracks {
            for s in &t.seen {
                let Some((i, view)) = views.get(s.frame.as_str()) else { continue };
                if let Some(e) = view.error(&t.at, &s.px) {
                    total.add(e);
                    each[*i].add(e);
                }
            }
        }
        (total.get(), each.iter().map(Mean::get).collect())
    }

    /// Apply a metric scale about the origin.
    pub fn rescale(&mut self, scale: f64) {
        let scaled = |v: V3| v.map(|x| x * scale);
        self.space = Space::Metric;
        self.focus = self.focus.map(scaled);
        for c in &mut self.cameras {
            c.center = scaled(c.center);
            c.cov = c.cov.map(|cov| transform_covariance(&cov, &IDENTITY, scale));
        }
        for t in &mut self.tracks {
            t.at = scaled(t.at);
        }
    }

    /// JSON with one record per line.
    pub fn to_text(&self) -> String {
        let head = Self {
            schema: self.schema.clone(),
            space: self.space,
            lenses: self.lenses.clone(),
            calibration: self.calibration.clone(),
            cameras: self.cameras.clone(),
            offered: self.offered,
            reproj_px: self.reproj_px,
            arc_deg: self.arc_deg,
            up: self.up,
            focus: self.focus,
            tracks: Vec::new(),
            producer: self.producer.clone(),
            reliability: self.reliability.clone(),
        }
        .encode();
        let mut out = String::from("{");
        for (i, (key, value)) in head.as_object().into_iter().flatten().enumerate() {
            out.push_str(if i == 0 { "\n" } else { ",\n" });
            let _ = write!(out, "{}:", Value::from(key.as_str()));
            match value {
                _ if key == "tracks" => lines(&mut out, self.tracks.iter().map(Encode::encode)),
                Value::Array(items) if items.first().is_some_and(Value::is_object) => {
                    lines(&mut out, items.iter().cloned())
                }
                _ => {
                    let _ = write!(out, "{value}");
                }
            }
        }
        out.push_str("\n}\n");
        out
    }

    pub fn read(path: &Path) -> crate::error::Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| crate::Error::io(path, e))?;
        let value: Value = crate::json::from_slice(&bytes).map_err(|e| crate::Error::json(path, e))?;
        if value["schema"] != MODEL_SCHEMA {
            return Err(format!("{}: expected schema {MODEL_SCHEMA}", path.display()).into());
        }
        crate::json::from_value(value).map_err(|e| crate::Error::json(path, e))
    }

    /// Replace `path` in one step, so readers never see a partial file.
    pub fn write(&self, path: &Path) -> crate::error::Result<()> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| crate::Error::io(dir, e))?;
        }
        let partial = path.with_extension("json.partial");
        std::fs::write(&partial, self.to_text()).map_err(|e| crate::Error::io(&partial, e))?;
        std::fs::rename(&partial, path).map_err(|e| crate::Error::io(path, e))
    }
}

fn lines(out: &mut String, records: impl Iterator<Item = Value>) {
    out.push('[');
    let mut any = false;
    for r in records {
        out.push_str(if any { ",\n" } else { "\n" });
        any = true;
        let _ = write!(out, "{r}");
    }
    out.push_str(if any { "\n]" } else { "]" });
}
