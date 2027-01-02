use crate::json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};

pub mod evidence;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoArgs {
    pub input: Option<PathBuf>,
    pub out: PathBuf,
    pub requests: Option<PathBuf>,
    pub footprints: Option<PathBuf>,
    pub control: Option<PathBuf>,
    pub masks: Option<PathBuf>,
    pub intrinsics: Option<PathBuf>,
    pub video: Option<PathBuf>,
    pub max_frames: Option<usize>,
    pub mesh: bool,
    pub cad: bool,
    pub videos: Vec<PathBuf>,
    pub video_height: Option<u32>,
    pub video_start_s: Option<f64>,
    pub video_end_s: Option<f64>,
    pub quality: crate::dense::DenseQuality,
    pub progress: bool,
    pub frame_lenses: bool,
    /// Stop after the cameras and sparse tracks are solved.
    pub sparse_only: bool,
    /// Region of interest for dense reconstruction. Defaults to `roi.json` in `input`.
    pub roi: Option<PathBuf>,
    pub focal_prior: Option<crate::ba::FocalPrior>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameEntry {
    pub id: String,
    pub path: PathBuf,
    pub timestamp_s: Option<f64>,
    pub take: Option<String>,
    pub width: u32,
    pub height: u32,
    pub sharpness: f64,
}
crate::json::record!(both FrameEntry {
    id: "id" field always,
    path: "path" field always,
    timestamp_s: "timestampS" optional always,
    take: "take" optional always,
    width: "width" field always,
    height: "height" field always,
    sharpness: "sharpness" field always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MaskImage {
    pub width: u32,
    pub height: u32,
    pub foreground: Vec<u8>,
}

impl MaskImage {
    pub fn is_foreground(&self, x: i64, y: i64) -> bool {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return false;
        }
        self.foreground[y as usize * self.width as usize + x as usize] != 0
    }

    pub fn foreground_count(&self) -> usize {
        self.foreground.iter().filter(|&&v| v != 0).count()
    }
}

pub fn mask_candidates(masks_dir: &Path, frame_path: &Path) -> [PathBuf; 2] {
    let file = frame_path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = frame_path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    [masks_dir.join(format!("{file}.png")), masks_dir.join(format!("{stem}.png"))]
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Intrinsics {
    pub width: u32,
    pub height: u32,
    pub focal: f64,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub p1: f64,
    pub p2: f64,
    pub fixed: bool,
}
crate::json::record!(both Intrinsics {
    width: "width" field always,
    height: "height" field always,
    focal: "focal" field always,
    cx: "cx" field always,
    cy: "cy" field always,
    k1: "k1" field always,
    k2: "k2" field always,
    p1: "p1" field always,
    p2: "p2" field always,
    fixed: "fixed" field always,
});

impl Intrinsics {
    /// Absence of a lock allows small, evidence-backed departures from a nominal lens.
    /// Pixel-by-pixel corrections already applied to a video need the original calibration.
    pub(crate) fn allows_drift(contract: &Value) -> crate::error::Result<bool> {
        let locked = match contract.get("fixed") {
            None => false,
            Some(value) => value.as_bool().ok_or("intrinsics: fixed must be true or false")?,
        };
        Ok(!locked && contract.get("focalSource").is_none() && contract.get("rollingShutter").is_none())
    }

    pub fn from_contract_json(v: &Value) -> crate::error::Result<Intrinsics> {
        let num = |x: Option<&Value>, what: &str| {
            x.and_then(Value::as_f64)
                .filter(|f| f.is_finite())
                .ok_or_else(|| format!("intrinsics: missing or invalid {what}"))
        };
        let size =
            v.get("size").and_then(Value::as_array).ok_or("intrinsics: missing size [width, height]")?;
        let principal =
            v.get("principal").and_then(Value::as_array).ok_or("intrinsics: missing principal [cx, cy]")?;
        let width = num(size.first(), "size[0]")?;
        let height = num(size.get(1), "size[1]")?;
        let focal = num(v.get("focal"), "focal")?;
        if focal <= 0.0 || width < 1.0 || height < 1.0 {
            return Err("intrinsics: focal and size must be positive".into());
        }
        let opt = |k: &str| v.get(k).and_then(Value::as_f64).filter(|f| f.is_finite()).unwrap_or(0.0);
        Ok(Intrinsics {
            width: width as u32,
            height: height as u32,
            focal,
            cx: num(principal.first(), "principal[0]")?,
            cy: num(principal.get(1), "principal[1]")?,
            k1: opt("k1"),
            k2: opt("k2"),
            p1: opt("p1"),
            p2: opt("p2"),
            fixed: true,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeoLocation {
    pub lng_lat: Option<[f64; 2]>,
    /// Ellipsoidal height of the local frame at `lng_lat`.
    pub origin_height_m: Option<f64>,
    pub footprints_path: Option<PathBuf>,
    pub ortho_path: Option<PathBuf>,
    pub ortho_meta: Option<Value>,
}
crate::json::record!(both GeoLocation {
    lng_lat: "lngLat" optional always,
    origin_height_m: "originHeightM" optional some,
    footprints_path: "footprintsPath" optional always,
    ortho_path: "orthoPath" optional always,
    ortho_meta: "orthoMeta" optional always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FootprintPolygon {
    pub id: Option<String>,
    pub rings: Vec<Vec<[f64; 2]>>,
    pub height_m: Option<f64>,
    pub kind: Option<String>,
}
crate::json::record!(both FootprintPolygon {
    id: "id" optional always,
    rings: "rings" field always,
    height_m: "heightM" optional always,
    kind: "kind" optional always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeasurementRequest {
    pub id: String,
    pub definition: String,
}
crate::json::record!(both MeasurementRequest {
    id: "id" field always,
    definition: "definition" field always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScaleHint {
    pub kind: String,
    pub value_m: f64,
    pub sigma_m: f64,
}
crate::json::record!(both ScaleHint {
    kind: "kind" field always,
    value_m: "valueM" field always,
    sigma_m: "sigmaM" field always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct IngestedPacket {
    /// Derived data owned by this job. Start a new packet if inputs change.
    pub feature_cache: crate::features::FeatureCache,
    /// Whether to test nominal intrinsics against reserved multiview observations.
    /// Default packets created by library callers retain their hard calibration.
    pub allow_intrinsics_drift: bool,
    /// Optional fixed XMP calibration indexed by frame, in decoded pixels.
    pub frame_focals_px: Vec<f64>,
    pub frames: Vec<FrameEntry>,
    pub masks: Vec<Option<MaskImage>>,
    pub intrinsics: Option<Intrinsics>,
    /// Independent knowledge of the focal length when intrinsics are unknown.
    pub focal_prior: Option<crate::ba::FocalPrior>,
    pub location: Option<GeoLocation>,
    pub footprints: Vec<FootprintPolygon>,
    pub requests: Vec<MeasurementRequest>,
    pub scale_hints: Vec<ScaleHint>,
    pub full_optical: bool,
    pub has_masks: bool,
    pub gsd_floor_m: Option<f64>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub scale: f32,
    pub angle: f32,
    pub response: f32,
    pub descriptor: [f32; 128],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FeatureSet {
    pub frame_idx: usize,
    pub keypoints: Vec<Keypoint>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MatchPair {
    pub i: usize,
    pub j: usize,
    pub correspondences: Vec<[u32; 2]>,
    pub inlier_f: Option<[f64; 9]>,
    pub inlier_e: Option<[f64; 9]>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraPose {
    pub frame_idx: usize,
    pub id: String,
    pub r_w2c: [f64; 9],
    pub t_w2c: [f64; 3],
    pub focal: f64,
    pub focal_y: f64,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub p1: f64,
    pub p2: f64,
    pub cov_center: [f64; 9],
    pub registered: bool,
}

impl CameraPose {
    #[inline]
    pub fn fy(&self) -> f64 {
        if self.focal_y > 0.0 && self.focal_y.is_finite() {
            self.focal_y
        } else {
            self.focal
        }
    }

    pub fn center(&self) -> [f64; 3] {
        camera_center_from_w2c(&self.r_w2c, &self.t_w2c)
    }

    pub fn qxyzw(&self) -> [f64; 4] {
        rot_w2c_to_c2w_qxyzw(&self.r_w2c)
    }

    pub fn extrinsics(&self) -> crate::geom::WorldToCamera<'_> {
        crate::geom::WorldToCamera { rotation: &self.r_w2c, translation: &self.t_w2c }
    }

    pub fn to_camera(&self, xyz: &[f64; 3]) -> [f64; 3] {
        self.extrinsics().transform(crate::geom::WorldPoint(*xyz)).0
    }

    #[inline]
    pub fn distort_normalized(&self, x: f64, y: f64) -> [f64; 2] {
        crate::ba::distort(&[self.focal, self.cx, self.cy, self.k1, self.k2, self.p1, self.p2], x, y)
    }

    /// Project a world-space point, excluding non-finite and behind-camera samples.
    /// Visibility here refers to depth, not viewport clipping or occlusion.
    pub fn project_visible(&self, point: crate::geom::WorldPoint) -> Option<crate::geom::Pixel> {
        let [x, y] = self.extrinsics().transform(point).ray(1e-12)?.0;
        let [u, v] = self.distort_normalized(x, y);
        let pixel = [self.cx + self.focal * u, self.cy + self.fy() * v];
        (self.focal > 0. && pixel.iter().all(|v| v.is_finite())).then_some(crate::geom::Pixel(pixel))
    }

    pub fn project(&self, xyz: &[f64; 3]) -> Option<[f64; 2]> {
        self.project_visible(crate::geom::WorldPoint(*xyz)).map(|p| p.0)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track3D {
    pub xyz: [f64; 3],
    pub rgb: [u8; 3],
    pub cov: [f64; 9],
    pub reproj_err_px: f64,
    pub obs: Vec<(usize, usize)>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrameKind {
    #[default]
    ArbitraryScale,
    Local,
    Reference,
}
crate::json::strings!(FrameKind {
    ArbitraryScale: "arbitrary_scale",
    Local: "local",
    Reference: "reference"
});

impl FrameKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            FrameKind::ArbitraryScale => "arbitrary_scale",
            FrameKind::Local => "local",
            FrameKind::Reference => "reference",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseModel {
    pub poses: Vec<CameraPose>,
    pub tracks: Vec<Track3D>,
    /// Fitted observations and pose uncertainty behind `poses` and `tracks`.
    pub evidence: evidence::SolveEvidence,
    pub frame: FrameKind,
    pub mean_reproj_px: f64,
    pub inlier_tracks: usize,
    pub notes: Vec<String>,
    /// Evidence per self-calibrated lens. Empty when intrinsics were supplied.
    pub calibration: Vec<crate::ba::LensCalibration>,
}

impl SparseModel {
    pub fn registered_count(&self) -> usize {
        self.poses.iter().filter(|p| p.registered).count()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DensePoint {
    pub xyz: [f32; 3],
    pub normal: [f32; 3],
    pub rgb: [u8; 3],
    pub sigma_m: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DenseCloud {
    pub points: Vec<DensePoint>,
    pub faces: Vec<[u32; 3]>,
    pub kind: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct VisualHull {
    pub cloud: DenseCloud,
    pub silhouette_iou: f64,
    pub voxel_size_m: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoCamera {
    pub id: String,
    pub center: [f64; 3],
    pub qxyzw: Option<[f64; 4]>,
}
crate::json::record!(both AutoCamera {
    id: "id" field always,
    center: "center" field always,
    qxyzw: "qxyzw" optional some,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoControl {
    pub id: String,
    pub center: [f64; 3],
}
crate::json::record!(both AutoControl {
    id: "id" field always,
    center: "center" field always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoDimension {
    pub id: String,
    pub value_m: f64,
    pub error_m: Option<f64>,
}
crate::json::record!(both AutoDimension {
    id: "id" field always,
    value_m: "valueM" field always,
    error_m: "errorM" optional some,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoElement {
    pub id: String,
    pub kind: String,
    pub center_m: [f64; 3],
}
crate::json::record!(both AutoElement {
    id: "id" field always,
    kind: "kind" field always,
    center_m: "centerM" field always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoGeometry {
    pub path: String,
    pub kind: String,
}
crate::json::record!(both AutoGeometry {
    path: "path" field always,
    kind: "kind" field always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoMesh {
    pub path: String,
    pub kind: String,
    pub vertices: usize,
    pub triangles: usize,
}
crate::json::record!(both AutoMesh {
    path: "path" field always,
    kind: "kind" field always,
    vertices: "vertices" field always,
    triangles: "triangles" field always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoCost {
    pub wall_seconds: Option<f64>,
    pub tool_wall_seconds: Option<f64>,
    pub guidance_wall_seconds: Option<f64>,
    pub agent_turns: Option<u64>,
    pub agent_output_tokens: Option<u64>,
}
crate::json::record!(both AutoCost {
    wall_seconds: "wallSeconds" optional some,
    tool_wall_seconds: "toolWallSeconds" optional some,
    guidance_wall_seconds: "guidanceWallSeconds" optional some,
    agent_turns: "agentTurns" optional always,
    agent_output_tokens: "agentOutputTokens" optional always,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoResult {
    pub frame: FrameKind,
    pub cameras: Option<Vec<AutoCamera>>,
    pub controls: Option<Vec<AutoControl>>,
    pub dimensions: Option<Vec<AutoDimension>>,
    pub elements: Option<Vec<AutoElement>>,
    pub geometry: Option<AutoGeometry>,
    pub mesh: Option<AutoMesh>,
    pub cost: Option<AutoCost>,
    pub measurement_protocol: Option<String>,
    pub full_optical: Option<bool>,
    pub binary_sha256: Option<String>,
    pub warnings: Option<Vec<String>>,
    pub runtime: Option<Value>,
    pub cad: Option<Value>,
    pub scene: Option<crate::orient::SceneFrame>,
}
crate::json::record!(both AutoResult {
    frame: "frame" field always,
    cameras: "cameras" optional some,
    controls: "controls" optional some,
    dimensions: "dimensions" optional some,
    elements: "elements" optional some,
    geometry: "geometry" optional some,
    mesh: "mesh" optional some,
    cost: "cost" optional some,
    measurement_protocol: "measurementProtocol" optional some,
    full_optical: "fullOptical" optional some,
    binary_sha256: "binarySha256" optional some,
    warnings: "warnings" optional some,
    runtime: "runtime" optional some,
    cad: "cad" optional some,
    scene: "scene" optional some,
});

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoUnavailable {
    pub status: String,
    pub reason: String,
    pub cost: Option<AutoCost>,
    pub runtime: Option<Value>,
}
crate::json::record!(both AutoUnavailable {
    status: "status" field always,
    reason: "reason" field always,
    cost: "cost" optional some,
    runtime: "runtime" optional some,
});

impl AutoUnavailable {
    pub fn new(reason: impl Into<String>) -> AutoUnavailable {
        AutoUnavailable { status: "unavailable".into(), reason: reason.into(), cost: None, runtime: None }
    }
}

pub fn camera_center_from_w2c(r_w2c: &[f64; 9], t_w2c: &[f64; 3]) -> [f64; 3] {
    let r = r_w2c;
    let t = t_w2c;
    [
        -(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]),
        -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]),
        -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]),
    ]
}

pub fn rot_w2c_to_c2w_qxyzw(r_w2c: &[f64; 9]) -> [f64; 4] {
    let w = r_w2c;
    let m = |i: usize, j: usize| w[3 * j + i];
    let trace = m(0, 0) + m(1, 1) + m(2, 2);
    let decision = [m(0, 0), m(1, 1), m(2, 2), trace];
    let mut choice = 0;
    for c in 1..4 {
        if decision[c] > decision[choice] {
            choice = c;
        }
    }
    let mut q = [0.0; 4];
    if choice != 3 {
        let i = choice;
        let j = (i + 1) % 3;
        let k = (j + 1) % 3;
        q[i] = 1.0 - decision[3] + 2.0 * m(i, i);
        q[j] = m(j, i) + m(i, j);
        q[k] = m(k, i) + m(i, k);
        q[3] = m(k, j) - m(j, k);
    } else {
        q[0] = m(2, 1) - m(1, 2);
        q[1] = m(0, 2) - m(2, 0);
        q[2] = m(1, 0) - m(0, 1);
        q[3] = 1.0 + trace;
    }
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n <= 0.0 || !n.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

pub fn qxyzw_to_rot_c2w(qxyzw: &[f64; 4]) -> [f64; 9] {
    let n = (qxyzw[0] * qxyzw[0] + qxyzw[1] * qxyzw[1] + qxyzw[2] * qxyzw[2] + qxyzw[3] * qxyzw[3]).sqrt();
    let (x, y, z, w) = if n > 0.0 && n.is_finite() {
        (qxyzw[0] / n, qxyzw[1] / n, qxyzw[2] / n, qxyzw[3] / n)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

fn point_is_finite(p: &DensePoint) -> bool {
    p.xyz.iter().all(|v| v.is_finite())
}

pub fn write_ply(path: &Path, points: &[DensePoint], faces: &[[u32; 3]]) -> crate::error::Result<()> {
    let mut remap: Vec<Option<u32>> = Vec::with_capacity(points.len());
    let mut kept: Vec<&DensePoint> = Vec::with_capacity(points.len());
    for p in points {
        if point_is_finite(p) {
            remap.push(Some(kept.len() as u32));
            kept.push(p);
        } else {
            remap.push(None);
        }
    }
    let kept_faces: Vec<[u32; 3]> = faces
        .iter()
        .filter_map(|f| {
            let a = remap.get(f[0] as usize).copied().flatten()?;
            let b = remap.get(f[1] as usize).copied().flatten()?;
            let c = remap.get(f[2] as usize).copied().flatten()?;
            Some([a, b, c])
        })
        .collect();
    let mut header = String::new();
    header.push_str("ply\nformat binary_little_endian 1.0\n");
    header.push_str(&format!("element vertex {}\n", kept.len()));
    for name in ["x", "y", "z", "nx", "ny", "nz"] {
        header.push_str(&format!("property float {name}\n"));
    }
    for name in ["red", "green", "blue"] {
        header.push_str(&format!("property uchar {name}\n"));
    }
    if !kept_faces.is_empty() {
        header.push_str(&format!("element face {}\n", kept_faces.len()));
        header.push_str("property list uchar int vertex_indices\n");
    }
    header.push_str("end_header\n");
    let mut buf: Vec<u8> = Vec::with_capacity(header.len() + kept.len() * 27 + kept_faces.len() * 13);
    buf.extend_from_slice(header.as_bytes());
    for p in &kept {
        for v in p.xyz {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in p.normal {
            let v = if v.is_finite() { v } else { 0.0 };
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&p.rgb);
    }
    for f in &kept_faces {
        buf.push(3);
        for v in f {
            buf.extend_from_slice(&(*v as i32).to_le_bytes());
        }
    }
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| crate::Error::io(dir, e))?;
        }
    }
    let mut file = std::fs::File::create(path).map_err(|e| crate::Error::io(path, e))?;
    Ok(file.write_all(&buf).map_err(|e| format!("{}: {e}", path.display()))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rot_xyz(ax: f64, ay: f64, az: f64) -> [f64; 9] {
        let (sx, cx) = ax.sin_cos();
        let (sy, cy) = ay.sin_cos();
        let (sz, cz) = az.sin_cos();
        let rx = [1.0, 0.0, 0.0, 0.0, cx, -sx, 0.0, sx, cx];
        let ry = [cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy];
        let rz = [cz, -sz, 0.0, sz, cz, 0.0, 0.0, 0.0, 1.0];
        crate::geom::mul3(&rz, &crate::geom::mul3(&ry, &rx))
    }

    fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < tol)
    }

    #[test]
    fn center_is_minus_rt_t() {
        let r = rot_xyz(0.3, -0.7, 1.1);
        let c = [1.5, -2.0, 0.25];
        let rc = crate::geom::mv3(&r, &c);
        let t = [-rc[0], -rc[1], -rc[2]];
        assert!(close(&camera_center_from_w2c(&r, &t), &c, 1e-12));
    }

    #[test]
    fn identity_quaternion() {
        let q = rot_w2c_to_c2w_qxyzw(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert!(close(&q, &[0.0, 0.0, 0.0, 1.0], 1e-15));
    }

    #[test]
    fn quaternion_matches_scipy_reference() {
        let r_c2w = rot_xyz(0.0, 0.0, std::f64::consts::FRAC_PI_2);
        let r_w2c = crate::geom::tr3(&r_c2w);
        let q = rot_w2c_to_c2w_qxyzw(&r_w2c);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        assert!(close(&q, &[0.0, 0.0, h, h], 1e-12));
        let r_c2w = rot_xyz(std::f64::consts::PI, 0.0, 0.0);
        let q = rot_w2c_to_c2w_qxyzw(&crate::geom::tr3(&r_c2w));
        assert!(close(&q, &[1.0, 0.0, 0.0, 0.0], 1e-12));
        let r_c2w = rot_xyz(0.2, 0.0, 0.0);
        let q = rot_w2c_to_c2w_qxyzw(&crate::geom::tr3(&r_c2w));
        assert!(close(&q, &[(0.1f64).sin(), 0.0, 0.0, (0.1f64).cos()], 1e-12));
    }

    #[test]
    fn quaternion_round_trip_all_branches() {
        let angles = [
            (0.1, 0.2, 0.3),
            (3.0, 0.1, -0.2),
            (0.1, 3.0, 0.4),
            (-0.3, 0.2, 3.1),
            (2.0, -1.0, 2.5),
            (1.4, 1.5, -1.6),
        ];
        for (ax, ay, az) in angles {
            let r_c2w = rot_xyz(ax, ay, az);
            let r_w2c = crate::geom::tr3(&r_c2w);
            let q = rot_w2c_to_c2w_qxyzw(&r_w2c);
            let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((n - 1.0).abs() < 1e-12);
            assert!(close(&qxyzw_to_rot_c2w(&q), &r_c2w, 1e-12), "{ax} {ay} {az}");
        }
    }

    #[test]
    fn optical_axis_is_c2w_third_column() {
        let r_c2w = rot_xyz(0.4, -0.9, 0.6);
        let pose = CameraPose {
            r_w2c: crate::geom::tr3(&r_c2w),
            t_w2c: [0.0; 3],
            focal: 500.0,
            cx: 0.0,
            cy: 0.0,
            ..Default::default()
        };
        let fwd = [r_c2w[2], r_c2w[5], r_c2w[8]];
        let p = pose.project(&fwd).unwrap();
        assert!(close(&p, &[0.0, 0.0], 1e-9));
        let back = [-fwd[0], -fwd[1], -fwd[2]];
        assert!(pose.project(&back).is_none());
    }

    #[test]
    fn pixel_center_convention_has_no_half_offset() {
        let pose = CameraPose {
            r_w2c: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            focal: 100.0,
            cx: 0.0,
            cy: 0.0,
            ..Default::default()
        };
        let p = pose.project(&[0.0, 0.0, 2.0]).unwrap();
        assert_eq!(p, [0.0, 0.0]);
        let p = pose.project(&[0.02, -0.04, 2.0]).unwrap();
        assert!(close(&p, &[1.0, -2.0], 1e-12));
    }

    #[test]
    fn contract_intrinsics_parse() {
        let v: Value =
            crate::json::json!({"size": [1196, 797], "focal": 1000.5, "principal": [597.5, 398.0]});
        let k = Intrinsics::from_contract_json(&v).unwrap();
        assert_eq!((k.width, k.height), (1196, 797));
        assert_eq!((k.focal, k.cx, k.cy), (1000.5, 597.5, 398.0));
        assert!(k.fixed);
        assert!(Intrinsics::from_contract_json(&crate::json::json!({"focal": 1.0})).is_err());
    }

    #[test]
    fn nominal_lens_cannot_override_explicit_calibration() {
        use crate::json::json;
        assert!(Intrinsics::allows_drift(&json!({})).unwrap());
        assert!(!Intrinsics::allows_drift(&json!({"fixed":true})).unwrap());
        assert!(!Intrinsics::allows_drift(&json!({"focalSource":"calibratedXmp"})).unwrap());
        assert!(!Intrinsics::allows_drift(&json!({"rollingShutter":{}})).unwrap());
        assert!(Intrinsics::allows_drift(&json!({"fixed":"true"})).is_err());
    }

    #[test]
    fn mask_lookup_order() {
        let c = mask_candidates(Path::new("m"), Path::new("frames/000.png"));
        assert_eq!(c[0], Path::new("m").join("000.png.png"));
        assert_eq!(c[1], Path::new("m").join("000.png"));
    }

    #[test]
    fn result_serializes_contract_names() {
        let r = AutoResult {
            frame: FrameKind::ArbitraryScale,
            cameras: Some(vec![AutoCamera {
                id: "a".into(),
                center: [1.0, 2.0, 3.0],
                qxyzw: Some([0.0, 0.0, 0.0, 1.0]),
            }]),
            dimensions: Some(vec![AutoDimension { id: "d".into(), value_m: 0.5, error_m: Some(0.01) }]),
            elements: Some(vec![AutoElement { id: "e".into(), kind: "plane".into(), center_m: [0.0; 3] }]),
            geometry: Some(AutoGeometry { path: "dense.ply".into(), kind: "dense MVS".into() }),
            cost: Some(AutoCost {
                wall_seconds: Some(1.0),
                tool_wall_seconds: Some(1.0),
                ..Default::default()
            }),
            measurement_protocol: Some("specimen-envelope".into()),
            full_optical: Some(true),
            ..Default::default()
        };
        let v = crate::json::to_value(&r).unwrap();
        assert_eq!(v["frame"], "arbitrary_scale");
        assert_eq!(v["dimensions"][0]["valueM"], 0.5);
        assert_eq!(v["dimensions"][0]["errorM"], 0.01);
        assert_eq!(v["elements"][0]["centerM"][0], 0.0);
        assert_eq!(v["measurementProtocol"], "specimen-envelope");
        assert_eq!(v["fullOptical"], true);
        assert_eq!(v["cost"]["wallSeconds"], 1.0);
        assert!(v["cost"]["agentTurns"].is_null());
        assert!(v.get("controls").is_none());
        assert_eq!(crate::json::to_value(FrameKind::Local).unwrap(), "local");
        assert_eq!(FrameKind::Reference.as_str(), "reference");
        let u = crate::json::to_value(AutoUnavailable::new("no frames")).unwrap();
        assert_eq!(u["status"], "unavailable");
    }

    fn parse_ply(bytes: &[u8]) -> (Vec<String>, Vec<[f32; 3]>, Vec<[u8; 3]>, Vec<[i32; 3]>) {
        let end = bytes.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
        let header: Vec<String> =
            std::str::from_utf8(&bytes[..end]).unwrap().lines().map(String::from).collect();
        let count = |name: &str| {
            header
                .iter()
                .find_map(|l| {
                    l.strip_prefix(&format!("element {name} ")).map(|n| n.parse::<usize>().unwrap())
                })
                .unwrap_or(0)
        };
        let (nv, nf) = (count("vertex"), count("face"));
        let mut off = end;
        let f32_at = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let mut xyz = vec![];
        let mut rgb = vec![];
        for _ in 0..nv {
            xyz.push([f32_at(off), f32_at(off + 4), f32_at(off + 8)]);
            off += 24;
            rgb.push([bytes[off], bytes[off + 1], bytes[off + 2]]);
            off += 3;
        }
        let mut faces = vec![];
        for _ in 0..nf {
            assert_eq!(bytes[off], 3);
            let i = |o: usize| i32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
            faces.push([i(off + 1), i(off + 5), i(off + 9)]);
            off += 13;
        }
        assert_eq!(off, bytes.len());
        (header, xyz, rgb, faces)
    }

    #[test]
    fn ply_binary_round_trip_drops_non_finite() {
        let dir = std::env::temp_dir().join(format!("sight-ply-{}", std::process::id()));
        let path = dir.join("cloud.ply");
        let p = |x: f32, c: u8| DensePoint {
            xyz: [x, x * 2.0, -x],
            normal: [0.0, 0.0, 1.0],
            rgb: [c, c + 1, c + 2],
            sigma_m: 0.001,
        };
        let mut bad = p(9.0, 9);
        bad.xyz[1] = f32::NAN;
        let points = vec![p(1.0, 10), bad, p(2.0, 20), p(3.0, 30)];
        let faces = vec![[0, 2, 3], [0, 1, 2]];
        write_ply(&path, &points, &faces).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let (header, xyz, rgb, f) = parse_ply(&bytes);
        assert_eq!(header[1], "format binary_little_endian 1.0");
        assert!(header.contains(&"property float nx".to_string()));
        assert!(header.contains(&"property uchar red".to_string()));
        assert!(header.contains(&"property list uchar int vertex_indices".to_string()));
        assert_eq!(xyz, vec![[1.0, 2.0, -1.0], [2.0, 4.0, -2.0], [3.0, 6.0, -3.0]]);
        assert_eq!(rgb[2], [30, 31, 32]);
        assert_eq!(f, vec![[0, 1, 2]]);
        write_ply(&path, &points[..1], &[]).unwrap();
        let (header, xyz, _, f) = parse_ply(&std::fs::read(&path).unwrap());
        assert!(!header.iter().any(|l| l.starts_with("element face")));
        assert_eq!(xyz.len(), 1);
        assert!(f.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
