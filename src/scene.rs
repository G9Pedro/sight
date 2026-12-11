
use crate::geom::{Camera, V2, V3};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EdgePick {
    pub xy: V2,
    pub normal: V2,
    pub sigma_normal_px: f64,
}

impl EdgePick {
    pub fn from_fit(pick: V2, midpoint: V2, normal: V2, sigma_normal_px: f64) -> Self {
        let d = (midpoint[0] - pick[0]) * normal[0] + (midpoint[1] - pick[1]) * normal[1];
        let xy = [pick[0] + d * normal[0], pick[1] + d * normal[1]];
        Self { xy, normal, sigma_normal_px }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub utc: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range_sigma: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fov_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fov_sigma_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tilt_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tilt_sigma_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub up: Option<[V2; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub horizon: Option<Vec<V2>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub horizon_sigma_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lens: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lens_sigma: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub k1: Option<Value>,
}

impl ViewSpec {
    pub fn firm_fov(&self) -> Option<f64> {
        self.fov_deg.filter(|f| self.fov_sigma_deg.map_or(true, |s| s / f < 0.3))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LevelSpec {
    List(Vec<String>),
    Full {
        points: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        sigma: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        z: Option<f64>,
        #[serde(rename = "zSigma", skip_serializing_if = "Option::is_none")]
        z_sigma: Option<f64>,
    },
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

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum VerticalSpec {
    Pair([String; 2]),
    Full {
        points: [String; 2],
        #[serde(skip_serializing_if = "Option::is_none")]
        sigma: Option<f64>,
    },
}
impl VerticalSpec {
    pub fn pair(&self) -> (&String, &String, Option<f64>) {
        match self {
            VerticalSpec::Pair([a, b]) => (a, b, None),
            VerticalSpec::Full { points: [a, b], sigma } => (a, b, *sigma),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CircleSpec {
    pub rim: IndexMap<String, Vec<V2>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diameter: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RectSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub points: [String; 4],
    pub width: Value,
    pub height: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CoplanarSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub points: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BarSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub a: String,
    pub b: String,
    pub length: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlaneSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub through: String,
    pub along: [String; 2],
    pub points: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PairSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub a: [String; 2],
    pub b: [String; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ControlSpec {
    pub point: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xy: Option<V2>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datum: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lng_lat: Option<V2>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z: Option<f64>,
    pub sigma: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z_sigma: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShadowSpec {
    pub top: String,
    pub tip: String,
    pub view: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CurveSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub kind: String,
    pub points: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plane: Option<[String; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BaySpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub points: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indices: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CylinderSpec {
    pub limbs: IndexMap<String, [[V2; 2]; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diameter: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    #[serde(default, alias = "axis_point", skip_serializing_if = "Option::is_none")]
    pub axis_point: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeasureSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub kind: String,
    pub a: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub c: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truth: Option<f64>,
}
impl MeasureSpec {
    pub fn label(&self) -> String {
        self.name.clone().unwrap_or_else(|| match (&self.b, &self.c) {
            (Some(b), Some(c)) => format!("{} {}-{}-{}", self.kind, self.a, b, c),
            (Some(b), None) => format!("{} {}-{}", self.kind, self.a, b),
            _ => format!("{} {}", self.kind, self.a),
        })
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Scene {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub click_px: Option<f64>,
    #[serde(default)]
    pub views: IndexMap<String, ViewSpec>,
    #[serde(default)]
    pub points: IndexMap<String, IndexMap<String, Value>>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub circles: IndexMap<String, CircleSpec>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub level: IndexMap<String, LevelSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vertical: Vec<VerticalSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bars: Vec<BarSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rects: Vec<RectSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coplanar: Vec<CoplanarSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub right_angles: Vec<[String; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub right_angles_3d: Vec<[String; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angle_sigma_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub planes: Vec<PlaneSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parallel: Vec<PairSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub equal: Vec<PairSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub control: Vec<ControlSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reject: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snap: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shadows: Vec<ShadowSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub curves: Vec<CurveSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bays: Vec<BaySpec>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub cylinders: IndexMap<String, CylinderSpec>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub datums: IndexMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo_origin: Option<V2>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datum: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_axis: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measures: Vec<MeasureSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub robust: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<State>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MeasureState {
    pub value: f64,
    pub error_m: f64,
    #[serde(default)]
    pub history: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct State {
    pub solves: u64,
    #[serde(default)]
    pub cameras: IndexMap<String, Camera>,
    #[serde(default)]
    pub positions: IndexMap<String, V3>,
    #[serde(default)]
    pub radii: IndexMap<String, f64>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub circle_azimuths: IndexMap<String, f64>,
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub reproj_sigma_px: IndexMap<String, IndexMap<String, [f64; 2]>>,
    #[serde(default)]
    pub measures: IndexMap<String, MeasureState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo: Option<Value>,
    #[serde(default)]
    pub journal: Vec<String>,
}

impl Scene {
    pub fn click(&self) -> f64 {
        self.click_px.unwrap_or(1.5)
    }
    pub fn point_pixel(&self, name: &str, view: &str) -> Option<V2> {
        let v = self.points.get(name)?.get(view)?;
        if v.is_object() {
            return serde_json::from_value::<EdgePick>(v.clone()).ok().map(|p| p.xy);
        }
        serde_json::from_value(v.clone()).ok()
    }
    pub fn has_ref(&self, n: &str) -> bool {
        self.points.contains_key(n)
            || self.circles.contains_key(n)
            || self.cylinders.contains_key(n)
            || n.strip_suffix(".center").is_some_and(|c| self.circles.contains_key(c))
    }
}
