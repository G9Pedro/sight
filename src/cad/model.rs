//! CAD document types and their stable JSON representation.
use super::reject::{Histogram, Reason, SearchStop};
use crate::geom::{V2, V3};
use crate::json::{Map, Value};

#[derive(Clone, Debug)]
pub struct PlaneSigma {
    pub offset: f64,
    pub normal_deg: f64,
    pub outline: f64,
}
crate::json::record!(write PlaneSigma {
    offset: "offset" field always,
    normal_deg: "normalDeg" field always,
    outline: "outline" field always,
});

#[derive(Clone, Debug)]
pub struct PlaneOutline {
    pub outer: Vec<V2>,
    pub holes: Vec<Vec<V2>>,
}
crate::json::record!(write PlaneOutline {
    outer: "outer" field always,
    holes: "holes" field always,
});

#[derive(Clone, Debug)]
pub struct PlaneOutline3 {
    pub outer: Vec<V3>,
    pub holes: Vec<Vec<V3>>,
}
crate::json::record!(write PlaneOutline3 {
    outer: "outer" field always,
    holes: "holes" field always,
});

#[derive(Clone, Debug)]
pub struct PlanePrim {
    pub id: String,
    pub inliers: usize,
    pub source_points: usize,
    /// Additional working samples used to trace the outline, excluded from the plane fit.
    pub boundary_points: Option<usize>,
    pub rms: f64,
    pub residual_correlation: f64,
    pub contrast: f64,
    pub normal_spread_deg: f64,
    pub color: [u8; 3],
    pub point: V3,
    pub normal: V3,
    pub offset: f64,
    pub u: V3,
    pub v: V3,
    pub sigma: PlaneSigma,
    pub area: f64,
    pub size: [f64; 2],
    pub outline: PlaneOutline,
    pub outline3d: PlaneOutline3,
    pub part_of: Option<String>,
}
crate::json::record!(write PlanePrim {
    id: "id" field always,
    inliers: "inliers" field always,
    source_points: "sourcePoints" field always,
    boundary_points: "boundaryPoints" optional some,
    rms: "rms" field always,
    residual_correlation: "residualCorrelation" field always,
    contrast: "contrast" field always,
    normal_spread_deg: "normalSpreadDeg" field always,
    color: "color" field always,
    point: "point" field always,
    normal: "normal" field always,
    offset: "offset" field always,
    u: "u" field always,
    v: "v" field always,
    sigma: "sigma" field always,
    area: "area" field always,
    size: "size" field always,
    outline: "outline" field always,
    outline3d: "outline3d" field always,
    part_of: "partOf" optional some,
});

#[derive(Clone, Debug)]
pub struct CylinderSigma {
    pub radius: f64,
    pub axis_deg: f64,
    pub position: f64,
    pub height: f64,
}
crate::json::record!(write CylinderSigma {
    radius: "radius" field always,
    axis_deg: "axisDeg" field always,
    position: "position" field always,
    height: "height" field always,
});

#[derive(Clone, Debug)]
pub struct CylinderPrim {
    pub id: String,
    pub inliers: usize,
    pub source_points: usize,
    pub rms: f64,
    pub residual_correlation: f64,
    pub contrast: f64,
    pub normal_spread_deg: f64,
    pub color: [u8; 3],
    pub center: V3,
    pub axis: V3,
    pub base: V3,
    pub top: V3,
    pub radius: f64,
    pub height: f64,
    pub arc_deg: f64,
    pub solid: bool,
    pub sigma: CylinderSigma,
}
crate::json::record!(write CylinderPrim {
    id: "id" field always,
    inliers: "inliers" field always,
    source_points: "sourcePoints" field always,
    rms: "rms" field always,
    residual_correlation: "residualCorrelation" field always,
    contrast: "contrast" field always,
    normal_spread_deg: "normalSpreadDeg" field always,
    color: "color" field always,
    center: "center" field always,
    axis: "axis" field always,
    base: "base" field always,
    top: "top" field always,
    radius: "radius" field always,
    height: "height" field always,
    arc_deg: "arcDeg" field always,
    solid: "solid" field always,
    sigma: "sigma" field always,
});

#[derive(Clone, Debug)]
pub struct SphereSigma {
    pub center: f64,
    pub radius: f64,
}
crate::json::record!(write SphereSigma {
    center: "center" field always,
    radius: "radius" field always,
});

#[derive(Clone, Debug)]
pub struct SpherePrim {
    pub id: String,
    pub inliers: usize,
    pub source_points: usize,
    pub rms: f64,
    pub residual_correlation: f64,
    pub contrast: f64,
    pub normal_spread_deg: f64,
    pub color: [u8; 3],
    pub center: V3,
    pub radius: f64,
    pub coverage: f64,
    pub sigma: SphereSigma,
}
crate::json::record!(write SpherePrim {
    id: "id" field always,
    inliers: "inliers" field always,
    source_points: "sourcePoints" field always,
    rms: "rms" field always,
    residual_correlation: "residualCorrelation" field always,
    contrast: "contrast" field always,
    normal_spread_deg: "normalSpreadDeg" field always,
    color: "color" field always,
    center: "center" field always,
    radius: "radius" field always,
    coverage: "coverage" field always,
    sigma: "sigma" field always,
});

#[derive(Clone, Debug)]
pub struct BoxSigma {
    pub size: [f64; 3],
    pub center: f64,
    pub axes_deg: f64,
}
crate::json::record!(write BoxSigma {
    size: "size" field always,
    center: "center" field always,
    axes_deg: "axesDeg" field always,
});

#[derive(Clone, Debug)]
pub struct BoxPrim {
    pub id: String,
    pub inliers: usize,
    pub source_points: usize,
    pub rms: f64,
    pub color: [u8; 3],
    pub center: V3,
    pub axes: [V3; 3],
    pub size: [f64; 3],
    pub faces: Vec<String>,
    pub bounds: [[String; 2]; 3],
    pub squareness_deg: f64,
    pub sigma: BoxSigma,
}
crate::json::record!(write BoxPrim {
    id: "id" field always,
    inliers: "inliers" field always,
    source_points: "sourcePoints" field always,
    rms: "rms" field always,
    color: "color" field always,
    center: "center" field always,
    axes: "axes" field always,
    size: "size" field always,
    faces: "faces" field always,
    bounds: "bounds" field always,
    squareness_deg: "squarenessDeg" field always,
    sigma: "sigma" field always,
});

#[derive(Clone, Debug)]
pub enum Primitive {
    Plane(PlanePrim),
    Cylinder(CylinderPrim),
    Sphere(SpherePrim),
    Box(BoxPrim),
}
impl crate::json::Encode for Primitive {
    fn encode(&self) -> Value {
        let (tag, fields) = match self {
            Self::Plane(p) => ("plane", p.encode()),
            Self::Cylinder(p) => ("cylinder", p.encode()),
            Self::Sphere(p) => ("sphere", p.encode()),
            Self::Box(p) => ("box", p.encode()),
        };
        let mut out = Map::from([("type".into(), Value::from(tag))]);
        if let Value::Object(fields) = fields {
            for (key, value) in fields {
                out.insert(key, value);
            }
        }
        Value::Object(out)
    }
}

impl Primitive {
    pub fn id(&self) -> &str {
        match self {
            Primitive::Plane(p) => &p.id,
            Primitive::Cylinder(c) => &c.id,
            Primitive::Sphere(s) => &s.id,
            Primitive::Box(b) => &b.id,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Relationship {
    pub kind: String,
    pub a: String,
    pub b: String,
    pub deviation: f64,
    pub tolerance: f64,
    pub unit: String,
}
crate::json::record!(write Relationship {
    kind: "kind" field always,
    a: "a" field always,
    b: "b" field always,
    deviation: "deviation" field always,
    tolerance: "tolerance" field always,
    unit: "unit" field always,
});

#[derive(Clone, Debug)]
pub struct Dimension {
    pub id: String,
    pub kind: String,
    pub value: f64,
    pub sigma: f64,
    pub refs: Vec<String>,
    pub line: [V3; 2],
}
crate::json::record!(write Dimension {
    id: "id" field always,
    kind: "kind" field always,
    value: "value" field always,
    sigma: "sigma" field always,
    refs: "refs" field always,
    line: "line" field always,
});

#[derive(Clone, Debug)]
pub struct Polyline {
    pub source: String,
    pub primitive: Option<String>,
    pub closed: bool,
    pub points: Vec<V3>,
    pub uv: Vec<V2>,
}
crate::json::record!(write Polyline {
    source: "source" field always,
    primitive: "primitive" optional some,
    closed: "closed" field always,
    points: "points" field always,
    uv: "uv" field always,
});

#[derive(Clone, Debug)]
pub struct Section {
    pub id: String,
    pub label: String,
    pub point: V3,
    pub normal: V3,
    pub u: V3,
    pub v: V3,
    pub thickness: f64,
    pub polylines: Vec<Polyline>,
}
crate::json::record!(write Section {
    id: "id" field always,
    label: "label" field always,
    point: "point" field always,
    normal: "normal" field always,
    u: "u" field always,
    v: "v" field always,
    thickness: "thickness" field always,
    polylines: "polylines" field always,
});

#[derive(Clone, Debug)]
pub struct RejectedFit {
    pub kind: String,
    pub code: Reason,
    pub reason: String,
    pub inliers: usize,
    pub rms: f64,
}
crate::json::record!(write RejectedFit {
    kind: "kind" field always,
    code: "code" field always,
    reason: "reason" field always,
    inliers: "inliers" field always,
    rms: "rms" field always,
});

#[derive(Clone, Debug)]
pub struct FrameInfo {
    pub kind: String,
    pub up: V3,
    pub up_source: String,
    pub up_method: String,
    pub up_confidence: Option<f64>,
}
crate::json::record!(write FrameInfo {
    kind: "kind" field always,
    up: "up" field always,
    up_source: "upSource" field always,
    up_method: "upMethod" field always,
    up_confidence: "upConfidence" optional some,
});

#[derive(Clone, Debug)]
pub struct Bounds {
    pub min: V3,
    pub max: V3,
}
crate::json::record!(write Bounds {
    min: "min" field always,
    max: "max" field always,
});

#[derive(Clone, Debug)]
pub struct SourceInfo {
    pub path: String,
    pub points: usize,
    pub working_points: usize,
    pub voxel_size: f64,
    pub noise_sigma: f64,
    pub oriented_normals: bool,
    pub bounds: Bounds,
}
crate::json::record!(write SourceInfo {
    path: "path" field always,
    points: "points" field always,
    working_points: "workingPoints" field always,
    voxel_size: "voxelSize" field always,
    noise_sigma: "noiseSigma" field always,
    oriented_normals: "orientedNormals" field always,
    bounds: "bounds" field always,
});

#[derive(Clone, Debug)]
pub struct Tolerances {
    pub distance: f64,
    pub min_inliers: usize,
    pub angle_deg: f64,
}
crate::json::record!(write Tolerances {
    distance: "distance" field always,
    min_inliers: "minInliers" field always,
    angle_deg: "angleDeg" field always,
});

#[derive(Clone, Debug)]
pub struct CadModel {
    pub schema: String,
    pub generator: String,
    pub units: String,
    pub frame: FrameInfo,
    pub source: SourceInfo,
    pub tolerances: Tolerances,
    pub primitives: Vec<Primitive>,
    pub relationships: Vec<Relationship>,
    pub dimensions: Vec<Dimension>,
    pub sections: Vec<Section>,
    pub rejected: Vec<RejectedFit>,
    pub rejected_count: usize,
    pub rejected_by_reason: Histogram,
    pub search_stop: SearchStop,
    pub unassigned_fraction: f64,
    pub solids: Value,
    pub exports: Map<String, Value>,
    pub timings: Map<String, Value>,
}
crate::json::record!(write CadModel {
    schema: "schema" field always,
    generator: "generator" field always,
    units: "units" field always,
    frame: "frame" field always,
    source: "source" field always,
    tolerances: "tolerances" field always,
    primitives: "primitives" field always,
    relationships: "relationships" field always,
    dimensions: "dimensions" field always,
    sections: "sections" field always,
    rejected: "rejected" field always,
    rejected_count: "rejectedCount" field always,
    rejected_by_reason: "rejectedByReason" field always,
    search_stop: "searchStop" field always,
    unassigned_fraction: "unassignedFraction" field always,
    solids: "solids" field always,
    exports: "exports" field always,
    timings: "timings" field always,
});
