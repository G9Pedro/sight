use crate::geom::{Camera, V2, V3};
use crate::json::IndexMap;
use crate::json::Value;

#[path = "scene/model.rs"]
mod model;
pub use model::ModelSpec;

#[path = "scene/holdout.rs"]
pub mod holdout;
pub use holdout::HoldoutSpec;

#[path = "scene/factors.rs"]
pub mod factors;
use factors::{BoundSpec, EdgeSpec, SilhouetteSpec};

#[derive(Clone, Copy, Debug)]
pub struct EdgePick {
    pub xy: V2,
    pub normal: V2,
    pub sigma_normal_px: f64,
}
crate::json::record!(both EdgePick {
    xy: "xy" field always,
    normal: "normal" field always,
    sigma_normal_px: "sigmaNormalPx" field always,
});

impl EdgePick {
    pub fn from_fit(pick: V2, midpoint: V2, normal: V2, sigma_normal_px: f64) -> Self {
        let d = (midpoint[0] - pick[0]) * normal[0] + (midpoint[1] - pick[1]) * normal[1];
        let xy = [pick[0] + d * normal[0], pick[1] + d * normal[1]];
        Self { xy, normal, sigma_normal_px }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ViewSpec {
    pub frame: Option<String>,
    pub size: Option<[f64; 2]>,
    pub video: Option<String>,
    pub t: Option<f64>,
    pub utc: Option<String>,
    pub range_m: Option<f64>,
    pub range_sigma: Option<f64>,
    pub fov_deg: Option<f64>,
    pub fov_sigma_deg: Option<f64>,
    pub tilt_deg: Option<f64>,
    pub tilt_sigma_deg: Option<f64>,
    pub up: Option<[V2; 2]>,
    pub horizon: Option<Vec<V2>>,
    pub horizon_sigma_deg: Option<f64>,
    pub lens: Option<String>,
    pub lens_sigma: Option<f64>,
    pub k1: Option<Value>,
}
crate::json::record!(both ViewSpec {
    frame: "frame" optional some,
    size: "size" optional some,
    video: "video" optional some,
    t: "t" optional some,
    utc: "utc" optional some,
    range_m: "rangeM" optional some,
    range_sigma: "rangeSigma" optional some,
    fov_deg: "fovDeg" optional some,
    fov_sigma_deg: "fovSigmaDeg" optional some,
    tilt_deg: "tiltDeg" optional some,
    tilt_sigma_deg: "tiltSigmaDeg" optional some,
    up: "up" optional some,
    horizon: "horizon" optional some,
    horizon_sigma_deg: "horizonSigmaDeg" optional some,
    lens: "lens" optional some,
    lens_sigma: "lensSigma" optional some,
    k1: "k1" optional some,
});

impl ViewSpec {
    pub fn firm_fov(&self) -> Option<f64> {
        self.fov_deg.filter(|f| self.fov_sigma_deg.is_none_or(|s| s / f < 0.3))
    }
}

#[derive(Clone, Debug)]
pub enum LevelSpec {
    List(Vec<String>),
    Full { points: Vec<String>, sigma: Option<f64>, z: Option<f64>, z_sigma: Option<f64> },
}
impl crate::json::Encode for LevelSpec {
    fn encode(&self) -> Value {
        match self {
            Self::List(p) => p.encode(),
            Self::Full { points, sigma, z, z_sigma } => {
                let mut out = crate::json!({"points": points});
                if sigma.is_some() {
                    out["sigma"] = sigma.encode();
                }
                if z.is_some() {
                    out["z"] = z.encode();
                }
                if z_sigma.is_some() {
                    out["zSigma"] = z_sigma.encode();
                }
                out
            }
        }
    }
}
impl crate::json::Decode for LevelSpec {
    fn decode(v: &Value) -> crate::json::Result<Self> {
        if v.is_array() {
            return crate::json::Decode::decode(v).map(Self::List);
        }
        let m = crate::json::object(v)?;
        Ok(Self::Full {
            points: crate::json::field(m, "points")?,
            sigma: crate::json::optional(m, "sigma")?,
            z: crate::json::optional(m, "z")?,
            z_sigma: crate::json::optional(m, "zSigma")?,
        })
    }
}
impl LevelSpec {
    pub fn points(&self) -> &Vec<String> {
        match self {
            LevelSpec::List(p) => p,
            LevelSpec::Full { points, .. } => points,
        }
    }
    pub fn points_mut(&mut self) -> &mut Vec<String> {
        match self {
            LevelSpec::List(p) => p,
            LevelSpec::Full { points, .. } => points,
        }
    }
}

#[derive(Clone, Debug)]
pub enum VerticalSpec {
    Pair([String; 2]),
    Full { points: [String; 2], sigma: Option<f64> },
}
impl crate::json::Encode for VerticalSpec {
    fn encode(&self) -> Value {
        match self {
            Self::Pair(p) => p.encode(),
            Self::Full { points, sigma } => {
                let mut out = crate::json!({"points": points});
                if sigma.is_some() {
                    out["sigma"] = sigma.encode();
                }
                out
            }
        }
    }
}
impl crate::json::Decode for VerticalSpec {
    fn decode(v: &Value) -> crate::json::Result<Self> {
        if v.is_array() {
            return crate::json::Decode::decode(v).map(Self::Pair);
        }
        let m = crate::json::object(v)?;
        Ok(Self::Full { points: crate::json::field(m, "points")?, sigma: crate::json::optional(m, "sigma")? })
    }
}
impl VerticalSpec {
    pub fn pair(&self) -> (&String, &String, Option<f64>) {
        match self {
            VerticalSpec::Pair([a, b]) => (a, b, None),
            VerticalSpec::Full { points: [a, b], sigma } => (a, b, *sigma),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CircleSpec {
    pub rim: IndexMap<String, Vec<V2>>,
    pub diameter: Option<Value>,
    pub sigma: Option<f64>,
    pub orientation: Option<String>,
}
crate::json::record!(both CircleSpec {
    rim: "rim" field always,
    diameter: "diameter" optional some,
    sigma: "sigma" optional some,
    orientation: "orientation" optional some,
});

#[derive(Clone, Debug)]
pub struct RectSpec {
    pub name: Option<String>,
    pub points: [String; 4],
    pub width: Value,
    pub height: Value,
    pub orientation: Option<String>,
    pub sigma: Option<f64>,
}
crate::json::record!(both RectSpec {
    name: "name" optional some,
    points: "points" field always,
    width: "width" field always,
    height: "height" field always,
    orientation: "orientation" optional some,
    sigma: "sigma" optional some,
});

#[derive(Clone, Debug)]
pub struct CoplanarSpec {
    pub name: Option<String>,
    pub points: Vec<String>,
    pub sigma: Option<f64>,
}
crate::json::record!(both CoplanarSpec {
    name: "name" optional some,
    points: "points" field always,
    sigma: "sigma" optional some,
});

#[derive(Clone, Debug)]
pub struct BarSpec {
    pub name: Option<String>,
    pub a: String,
    pub b: String,
    pub length: Value,
    pub sigma: Option<f64>,
}
crate::json::record!(both BarSpec {
    name: "name" optional some,
    a: "a" field always,
    b: "b" field always,
    length: "length" field always,
    sigma: "sigma" optional some,
});

#[derive(Clone, Debug)]
pub struct PlaneSpec {
    pub name: Option<String>,
    pub through: String,
    pub along: [String; 2],
    pub points: Vec<String>,
    pub sigma: Option<f64>,
}
crate::json::record!(both PlaneSpec {
    name: "name" optional some,
    through: "through" field always,
    along: "along" field always,
    points: "points" field always,
    sigma: "sigma" optional some,
});

#[derive(Clone, Debug)]
pub struct PairSpec {
    pub name: Option<String>,
    pub a: [String; 2],
    pub b: [String; 2],
    pub sigma: Option<f64>,
}
crate::json::record!(both PairSpec {
    name: "name" optional some,
    a: "a" field always,
    b: "b" field always,
    sigma: "sigma" optional some,
});

#[derive(Clone, Debug)]
pub struct ControlSpec {
    pub point: String,
    pub xy: Option<V2>,
    pub datum: Option<String>,
    pub lng_lat: Option<V2>,
    pub z: Option<f64>,
    pub sigma: f64,
    pub z_sigma: Option<f64>,
    pub source: Option<String>,
}
crate::json::record!(both ControlSpec {
    point: "point" field always,
    xy: "xy" optional some,
    datum: "datum" optional some,
    lng_lat: "lngLat" optional some,
    z: "z" optional some,
    sigma: "sigma" field always,
    z_sigma: "zSigma" optional some,
    source: "source" optional some,
});

/// `geoOrigin`: `[lng, lat]` or `[lng, lat, ellipsoidal height in metres]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeoOriginSpec {
    pub lng_lat: V2,
    pub height_m: Option<f64>,
}
impl crate::json::Encode for GeoOriginSpec {
    fn encode(&self) -> Value {
        let [lng, lat] = self.lng_lat;
        match self.height_m {
            Some(h) => [lng, lat, h].encode(),
            None => self.lng_lat.encode(),
        }
    }
}
impl crate::json::Decode for GeoOriginSpec {
    fn decode(v: &Value) -> crate::json::Result<Self> {
        let origin = match Vec::<f64>::decode(v)?[..] {
            [lng, lat] => Self { lng_lat: [lng, lat], height_m: None },
            [lng, lat, h] => Self { lng_lat: [lng, lat], height_m: Some(h) },
            _ => return Err("expected [lng, lat] or [lng, lat, ellipsoidalHeightM]".into()),
        };
        if !crate::geom::geodesy::is_lng_lat(origin.lng_lat) {
            return Err("expected longitude in [-180, 180] and latitude in [-90, 90]".into());
        }
        Ok(origin)
    }
}

#[derive(Clone, Debug)]
pub struct ShadowSpec {
    pub top: String,
    pub tip: String,
    pub view: String,
    pub sigma_deg: Option<f64>,
    pub group: Option<String>,
}
crate::json::record!(both ShadowSpec {
    top: "top" field always,
    tip: "tip" field always,
    view: "view" field always,
    sigma_deg: "sigmaDeg" optional some,
    group: "group" optional some,
});

#[derive(Clone, Debug)]
pub struct CurveSpec {
    pub name: Option<String>,
    pub kind: String,
    pub points: Vec<String>,
    pub plane: Option<[String; 3]>,
    pub sigma: Option<f64>,
}
crate::json::record!(both CurveSpec {
    name: "name" optional some,
    kind: "kind" field always,
    points: "points" field always,
    plane: "plane" optional some,
    sigma: "sigma" optional some,
});

#[derive(Clone, Debug)]
pub struct BaySpec {
    pub name: Option<String>,
    pub points: Vec<String>,
    pub indices: Option<Vec<f64>>,
    pub pitch: Option<Value>,
    pub sigma: Option<f64>,
}
crate::json::record!(both BaySpec {
    name: "name" optional some,
    points: "points" field always,
    indices: "indices" optional some,
    pitch: "pitch" optional some,
    sigma: "sigma" optional some,
});

#[derive(Clone, Debug, Default)]
pub struct CylinderSpec {
    pub limbs: IndexMap<String, [[V2; 2]; 2]>,
    pub diameter: Option<Value>,
    pub sigma: Option<f64>,
    pub axis_point: Option<String>,
    pub axis_ends: Option<[String; 2]>,
    pub silhouettes: IndexMap<String, Vec<SilhouetteSpec>>,
}
crate::json::record!(write CylinderSpec {
    limbs: "limbs" field always,
    diameter: "diameter" optional some,
    sigma: "sigma" optional some,
    axis_point: "axisPoint" alias some "axis_point",
    axis_ends: "axisEnds" optional some,
    silhouettes: "silhouettes" optional nonempty,
});

#[derive(Clone, Debug)]
pub struct MeasureSpec {
    pub name: Option<String>,
    pub kind: String,
    pub a: String,
    pub b: Option<String>,
    pub c: Option<String>,
    pub truth: Option<f64>,
}
crate::json::record!(both MeasureSpec {
    name: "name" optional some,
    kind: "kind" field always,
    a: "a" field always,
    b: "b" optional some,
    c: "c" optional some,
    truth: "truth" optional some,
});
impl MeasureSpec {
    pub fn label(&self) -> String {
        self.name.clone().unwrap_or_else(|| match (&self.b, &self.c) {
            (Some(b), Some(c)) => format!("{} {}-{}-{}", self.kind, self.a, b, c),
            (Some(b), None) => format!("{} {}-{}", self.kind, self.a, b),
            _ => format!("{} {}", self.kind, self.a),
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub version: Option<u32>,
    pub site: Option<String>,
    pub note: Option<String>,
    pub click_px: Option<f64>,
    pub views: IndexMap<String, ViewSpec>,
    pub points: IndexMap<String, IndexMap<String, Value>>,
    pub circles: IndexMap<String, CircleSpec>,
    pub level: IndexMap<String, LevelSpec>,
    pub vertical: Vec<VerticalSpec>,
    pub bars: Vec<BarSpec>,
    pub rects: Vec<RectSpec>,
    pub coplanar: Vec<CoplanarSpec>,
    pub right_angles: Vec<[String; 3]>,
    pub right_angles_3d: Vec<[String; 3]>,
    pub angle_sigma_deg: Option<f64>,
    pub planes: Vec<PlaneSpec>,
    pub parallel: Vec<PairSpec>,
    pub equal: Vec<PairSpec>,
    pub control: Vec<ControlSpec>,
    pub reject: Option<bool>,
    pub snap: Option<bool>,
    pub model: Option<ModelSpec>,
    pub shadows: Vec<ShadowSpec>,
    pub curves: Vec<CurveSpec>,
    pub bays: Vec<BaySpec>,
    pub cylinders: IndexMap<String, CylinderSpec>,
    pub edges: Vec<EdgeSpec>,
    pub bounds: Vec<BoundSpec>,
    pub datums: IndexMap<String, f64>,
    pub geo_origin: Option<GeoOriginSpec>,
    pub origin: Option<String>,
    pub datum: Option<String>,
    pub x_axis: Option<String>,
    pub measures: Vec<MeasureSpec>,
    pub holdout: Option<HoldoutSpec>,
    pub robust: Option<String>,
    pub state: Option<State>,
}
crate::json::record!(both Scene {
    version: "version" optional some,
    site: "site" optional some,
    note: "note" optional some,
    click_px: "clickPx" optional some,
    views: "views" optional always,
    points: "points" optional always,
    circles: "circles" optional nonempty,
    level: "level" optional nonempty,
    vertical: "vertical" optional nonempty,
    bars: "bars" optional nonempty,
    rects: "rects" optional nonempty,
    coplanar: "coplanar" optional nonempty,
    right_angles: "rightAngles" optional nonempty,
    right_angles_3d: "rightAngles3d" optional nonempty,
    angle_sigma_deg: "angleSigmaDeg" optional some,
    planes: "planes" optional nonempty,
    parallel: "parallel" optional nonempty,
    equal: "equal" optional nonempty,
    control: "control" optional nonempty,
    reject: "reject" optional some,
    snap: "snap" optional some,
    model: "model" optional some,
    shadows: "shadows" optional nonempty,
    curves: "curves" optional nonempty,
    bays: "bays" optional nonempty,
    cylinders: "cylinders" optional nonempty,
    edges: "edges" optional nonempty,
    bounds: "bounds" optional nonempty,
    datums: "datums" optional nonempty,
    geo_origin: "geoOrigin" optional some,
    origin: "origin" optional some,
    datum: "datum" optional some,
    x_axis: "xAxis" optional some,
    measures: "measures" optional nonempty,
    holdout: "holdout" optional some,
    robust: "robust" optional some,
    state: "state" optional some,
});

#[derive(Clone, Debug, Default)]
pub struct MeasureState {
    pub value: f64,
    pub error_m: f64,
    pub history: Vec<[f64; 3]>,
}
crate::json::record!(both MeasureState {
    value: "value" field always,
    error_m: "errorM" field always,
    history: "history" optional always,
});

#[derive(Clone, Debug, Default)]
pub struct State {
    pub solves: u64,
    pub cameras: IndexMap<String, Camera>,
    pub positions: IndexMap<String, V3>,
    pub radii: IndexMap<String, f64>,
    pub circle_azimuths: IndexMap<String, f64>,
    pub reproj_sigma_px: IndexMap<String, IndexMap<String, [f64; 2]>>,
    pub measures: IndexMap<String, MeasureState>,
    pub geo: Option<Value>,
    pub journal: Vec<String>,
}
crate::json::record!(both State {
    solves: "solves" field always,
    cameras: "cameras" optional always,
    positions: "positions" optional always,
    radii: "radii" optional always,
    circle_azimuths: "circleAzimuths" optional nonempty,
    reproj_sigma_px: "reprojSigmaPx" optional nonempty,
    measures: "measures" optional always,
    geo: "geo" optional some,
    journal: "journal" optional always,
});

impl Scene {
    pub fn click(&self) -> f64 {
        self.click_px.unwrap_or(1.5)
    }
    pub fn point_pixel(&self, name: &str, view: &str) -> Option<V2> {
        let v = self.points.get(name)?.get(view)?;
        if v.is_object() {
            return crate::json::from_value::<EdgePick>(v.clone()).ok().map(|p| p.xy);
        }
        crate::json::from_value(v.clone()).ok()
    }
    pub fn has_ref(&self, n: &str) -> bool {
        self.points.contains_key(n)
            || self.circles.contains_key(n)
            || self.cylinders.contains_key(n)
            || n.strip_suffix(".center").is_some_and(|c| self.circles.contains_key(c))
    }
}
